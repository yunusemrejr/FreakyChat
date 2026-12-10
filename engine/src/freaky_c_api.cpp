#include "freaky_engine.h"
#include "basil_engine.hpp"
#include "simd_kernels.hpp"
#include "transformer_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

struct FreakyEngine {
    bool is_basil = false;
    std::unique_ptr<freaky::TransformerEngine> ar;
    std::unique_ptr<freaky::BasilEngine> basil;
};

namespace {

void copy_err(const std::string& msg, char* buf, size_t len) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg.c_str());
}

void read_linux_ram(uint64_t& total_b, uint64_t& avail_b) {
    total_b = 0;
    avail_b = 0;
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            uint64_t kb = 0;
            std::sscanf(line.c_str(), "MemTotal: %lu kB", &kb);
            total_b = kb * 1024ULL;
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            uint64_t kb = 0;
            std::sscanf(line.c_str(), "MemAvailable: %lu kB", &kb);
            avail_b = kb * 1024ULL;
        }
    }
}

std::string read_cpu_model_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto p = line.find(':');
            if (p != std::string::npos) {
                std::string s = line.substr(p + 1);
                while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
                return s;
            }
        }
    }
    return "x86_64 CPU";
}

} // namespace

extern "C" {

void freaky_detect_cpu(FreakyCpuInfo* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    std::string name = read_cpu_model_name();
    std::snprintf(out->model_name, sizeof(out->model_name), "%s", name.c_str());
    out->physical_cores = freaky::detect_physical_cores();
    out->logical_cores = static_cast<int32_t>(std::thread::hardware_concurrency());
    out->recommended_threads = out->physical_cores;
#if defined(__x86_64__)
    __builtin_cpu_init();
    out->has_avx2   = __builtin_cpu_supports("avx2") ? 1 : 0;
    out->has_fma    = __builtin_cpu_supports("fma") ? 1 : 0;
    out->has_f16c   = __builtin_cpu_supports("f16c") ? 1 : 0;
    out->has_avx512 = __builtin_cpu_supports("avx512f") ? 1 : 0;
#endif
    read_linux_ram(out->total_ram_bytes, out->avail_ram_bytes);
}

void freaky_set_num_threads(int32_t n_threads) {
    freaky::set_engine_threads(n_threads);
}

int32_t freaky_get_num_threads(void) {
    return freaky::get_engine_threads();
}

FreakyEngine* freaky_load_gguf(
    const char* gguf_path,
    int32_t n_ctx,
    int32_t kv_quant,
    int32_t n_threads,
    char* err_buf,
    size_t err_buf_len
) {
    try {
        if (!gguf_path) { copy_err("Null gguf_path", err_buf, err_buf_len); return nullptr; }
        freaky::set_engine_threads(n_threads);
        auto eng = std::make_unique<FreakyEngine>();
        eng->is_basil = false;
        eng->ar = std::make_unique<freaky::TransformerEngine>();
        std::string err;
        if (!eng->ar->load(gguf_path, n_ctx, static_cast<FreakyKvQuant>(kv_quant), err)) {
            copy_err(err, err_buf, err_buf_len);
            return nullptr;
        }
        return eng.release();
    } catch (const std::exception& e) {
        copy_err(e.what(), err_buf, err_buf_len);
        return nullptr;
    } catch (...) {
        copy_err("Unknown C++ exception in freaky_load_gguf", err_buf, err_buf_len);
        return nullptr;
    }
}

FreakyEngine* freaky_load_basil(
    const char* model_dir,
    int32_t n_ctx,
    int32_t basil_quant,
    int32_t n_threads,
    FreakyProgressCallback progress_cb,
    void* progress_user_data,
    char* err_buf,
    size_t err_buf_len
) {
    try {
        if (!model_dir) { copy_err("Null model_dir", err_buf, err_buf_len); return nullptr; }
        freaky::set_engine_threads(n_threads);
        auto eng = std::make_unique<FreakyEngine>();
        eng->is_basil = true;
        eng->basil = std::make_unique<freaky::BasilEngine>();
        std::string err;
        if (!eng->basil->load(model_dir, n_ctx, static_cast<FreakyBasilQuant>(basil_quant), progress_cb, progress_user_data, err)) {
            copy_err(err, err_buf, err_buf_len);
            return nullptr;
        }
        return eng.release();
    } catch (const std::exception& e) {
        copy_err(e.what(), err_buf, err_buf_len);
        return nullptr;
    } catch (...) {
        copy_err("Unknown C++ exception in freaky_load_basil", err_buf, err_buf_len);
        return nullptr;
    }
}

void freaky_free(FreakyEngine* engine) {
    delete engine;
}

void freaky_get_model_info(const FreakyEngine* engine, FreakyModelInfo* out) {
    if (!engine || !out) return;
    if (engine->is_basil && engine->basil) {
        *out = engine->basil->info;
    } else if (engine->ar) {
        *out = engine->ar->info;
    }
}

char* freaky_gguf_export_tokenizer_json(const FreakyEngine* engine) {
    if (!engine || engine->is_basil || !engine->ar) return nullptr;
    std::string json = engine->ar->gguf.export_tokenizer_json();
    char* out = static_cast<char*>(std::malloc(json.size() + 1));
    if (!out) return nullptr;
    std::memcpy(out, json.data(), json.size() + 1);
    return out;
}

void freaky_free_string(char* s) {
    std::free(s);
}

void freaky_kv_clear(FreakyEngine* engine) {
    if (!engine) return;
    if (engine->is_basil && engine->basil) engine->basil->clear_kv();
    else if (engine->ar) engine->ar->kv.clear();
}

int32_t freaky_kv_used(const FreakyEngine* engine) {
    if (!engine) return 0;
    if (engine->is_basil && engine->basil) return engine->basil->x0_kv.used;
    if (engine->ar) return engine->ar->kv.used;
    return 0;
}

int32_t freaky_kv_capacity(const FreakyEngine* engine) {
    if (!engine) return 0;
    if (engine->is_basil && engine->basil) return engine->basil->x0_kv.max_ctx;
    if (engine->ar) return engine->ar->kv.max_ctx;
    return 0;
}

uint64_t freaky_kv_bytes(const FreakyEngine* engine) {
    if (!engine) return 0;
    if (engine->is_basil && engine->basil) return engine->basil->x0_kv.bytes();
    if (engine->ar) return engine->ar->kv.bytes();
    return 0;
}

int32_t freaky_kv_compact(FreakyEngine* engine, int32_t sink_tokens, int32_t keep_recent) {
    if (!engine) return -1;
    if (engine->is_basil && engine->basil) {
        // Basil clean-stream cache resets on next turn or compacts by block boundary
        return engine->basil->x0_kv.used;
    }
    if (engine->ar) return engine->ar->compact_kv(sink_tokens, keep_recent);
    return -1;
}

int32_t freaky_kv_resize(FreakyEngine* engine, int32_t new_ctx, int32_t kv_quant) {
    if (!engine) return -1;
    if (engine->is_basil && engine->basil) {
        int aligned = (std::max(256, new_ctx) / engine->basil->block_size) * engine->basil->block_size;
        engine->basil->x0_kv.allocate(engine->basil->info.n_logical_layers, aligned,
                                      engine->basil->n_heads, engine->basil->head_dim,
                                      static_cast<FreakyKvQuant>(kv_quant));
        engine->basil->build_rope_table(aligned);
        engine->basil->info.active_context = aligned;
        engine->basil->info.kv_quant = kv_quant;
        engine->basil->info.kv_cache_bytes = engine->basil->x0_kv.bytes();
        return aligned;
    }
    if (engine->ar) {
        engine->ar->resize_kv(new_ctx, static_cast<FreakyKvQuant>(kv_quant));
        return engine->ar->kv.max_ctx;
    }
    return -1;
}

int32_t freaky_generate_ar(
    FreakyEngine* engine,
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    int32_t kv_prefix_keep,
    const FreakyGenParams* params,
    FreakyTokenCallback cb,
    void* user_data,
    FreakyGenStats* out_stats
) {
    try {
        if (!engine || engine->is_basil || !engine->ar || !params) return -1;
        return engine->ar->generate(prompt_tokens, n_prompt, kv_prefix_keep, *params, cb, user_data, out_stats);
    } catch (...) {
        return -1;
    }
}

int32_t freaky_generate_basil(
    FreakyEngine* engine,
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    const FreakyGenParams* params,
    FreakyTokenCallback commit_cb,
    FreakyDiffusionCallback diff_cb,
    void* user_data,
    FreakyGenStats* out_stats
) {
    try {
        if (!engine || !engine->is_basil || !engine->basil || !params) return -1;
        return engine->basil->generate(prompt_tokens, n_prompt, *params, commit_cb, diff_cb, user_data, out_stats);
    } catch (...) {
        return -1;
    }
}

double freaky_benchmark_simd(int32_t n_threads) {
    freaky::set_engine_threads(n_threads);
    const int t_used = freaky::get_engine_threads();

    // 1. Q4_0 AVX2 int8 matvec (OUT=3072, IN=3072)
    constexpr int OUT = 3072;
    constexpr int IN  = 3072;
    constexpr int ITERS = 40;

    std::vector<float> x(IN);
    for (int i = 0; i < IN; ++i) x[i] = std::sin(static_cast<float>(i) * 0.01f);
    std::vector<freaky::BlockQ8Act> xq(IN / 32);
    freaky::quantize_act_q8(x.data(), xq.data(), IN);

    std::vector<freaky::BlockQ4_0> W(static_cast<size_t>(OUT) * (IN / 32));
    for (size_t i = 0; i < W.size(); ++i) {
        W[i].d = freaky::fp32_to_fp16(0.05f);
        for (int j = 0; j < 16; ++j) W[i].qs[j] = static_cast<uint8_t>((i + j) & 0xFF);
    }
    std::vector<float> y(OUT);

    freaky::matvec(W.data(), freaky::GGML_TYPE_Q4_0, x.data(), xq.data(), nullptr, y.data(), OUT, IN);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        freaky::matvec(W.data(), freaky::GGML_TYPE_Q4_0, x.data(), xq.data(), nullptr, y.data(), OUT, IN);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec_q4_0 = std::chrono::duration<double>(t1 - t0).count();
    double flops_q4_0 = 2.0 * static_cast<double>(OUT) * static_cast<double>(IN) * ITERS;
    double gflops_q4_0 = (sec_q4_0 > 1e-9) ? (flops_q4_0 / sec_q4_0 / 1e9) : 0.0;

    // 2. Repacked Q4_0x8 32-tok GEMM (M=32, OUT=2048, IN=2048)
    double gflops_repack_q4 = 0.0;
    {
        constexpr int M = 32;
        constexpr int R_OUT = 2048;
        constexpr int R_IN  = 2048;
        constexpr int R_ITERS = 20;
        std::vector<freaky::BlockQ4_0> W_src(static_cast<size_t>(R_OUT) * (R_IN / 32));
        for (size_t i = 0; i < W_src.size(); ++i) {
            W_src[i].d = freaky::fp32_to_fp16(0.04f);
            for (int j = 0; j < 16; ++j) W_src[i].qs[j] = static_cast<uint8_t>((i * 3 + j) & 0xFF);
        }
        freaky::RepackedMatrix W_rep;
        freaky::repack_q4_0_8x(W_src.data(), R_OUT, R_IN, W_rep);

        std::vector<float> X(static_cast<size_t>(M) * R_IN);
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::cos(static_cast<float>(i) * 0.007f);
        std::vector<freaky::BlockQ8Act> Xq(static_cast<size_t>(M) * (R_IN / 32));
        for (int m = 0; m < M; ++m) {
            freaky::quantize_act_q8(X.data() + static_cast<size_t>(m) * R_IN,
                                    Xq.data() + static_cast<size_t>(m) * (R_IN / 32), R_IN);
        }
        std::vector<float> Y(static_cast<size_t>(M) * R_OUT);

        auto run_once = [&]() {
#if defined(_OPENMP)
            #pragma omp parallel num_threads(t_used)
            {
                const int tid  = omp_get_thread_num();
                const int nthr = omp_get_num_threads();
                const int n_rb = W_rep.rows_padded / 8;
                const int r0 = ((n_rb * tid) / nthr) * 8;
                const int r1 = ((n_rb * (tid + 1)) / nthr) * 8;
                freaky::matmul_repacked_range(W_rep, Xq.data(), nullptr, Y.data(), M, r0, r1);
            }
#else
            freaky::matmul_repacked_range(W_rep, Xq.data(), nullptr, Y.data(), M, 0, W_rep.rows_padded);
#endif
        };
        run_once();
        auto rt0 = std::chrono::steady_clock::now();
        for (int it = 0; it < R_ITERS; ++it) run_once();
        auto rt1 = std::chrono::steady_clock::now();
        double rsec = std::chrono::duration<double>(rt1 - rt0).count();
        double rflops = 2.0 * static_cast<double>(M) * static_cast<double>(R_OUT) * static_cast<double>(R_IN) * R_ITERS;
        gflops_repack_q4 = (rsec > 1e-9) ? (rflops / rsec / 1e9) : 0.0;
    }

    // 3. Q4_K & Q6_K Q8_K decode matvec (OUT=3072, IN=3072)
    double gflops_q4k = 0.0;
    double gflops_q6k = 0.0;
    {
        std::vector<freaky::BlockQ8_K> xqk(IN / 256);
        freaky::quantize_act_q8_k(x.data(), xqk.data(), IN);

        std::vector<freaky::BlockQ4_K> W4k(static_cast<size_t>(OUT) * (IN / 256));
        std::memset(W4k.data(), 0, W4k.size() * sizeof(freaky::BlockQ4_K));
        for (size_t i = 0; i < W4k.size(); ++i) {
            W4k[i].d = freaky::fp32_to_fp16(0.03f);
            W4k[i].dmin = freaky::fp32_to_fp16(0.02f);
            for (int j = 0; j < 12; ++j) W4k[i].scales[j] = static_cast<uint8_t>((i + j * 13) & 0xFF);
            for (int j = 0; j < 128; ++j) W4k[i].qs[j] = static_cast<uint8_t>((i + j * 7) & 0xFF);
        }
        auto run_q4k = [&]() {
#if defined(_OPENMP)
            #pragma omp parallel num_threads(t_used)
            {
                const int tid  = omp_get_thread_num();
                const int nthr = omp_get_num_threads();
                const int r0 = (((OUT / 2) * tid) / nthr) * 2;
                const int r1 = (((OUT / 2) * (tid + 1)) / nthr) * 2;
                freaky::matvec_rows_range(W4k.data(), freaky::GGML_TYPE_Q4_K, x.data(), nullptr, xqk.data(),
                                          nullptr, y.data(), r0, r1, IN);
            }
#else
            freaky::matvec_rows_range(W4k.data(), freaky::GGML_TYPE_Q4_K, x.data(), nullptr, xqk.data(),
                                      nullptr, y.data(), 0, OUT, IN);
#endif
        };
        run_q4k();
        auto k4t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) run_q4k();
        auto k4t1 = std::chrono::steady_clock::now();
        double k4sec = std::chrono::duration<double>(k4t1 - k4t0).count();
        gflops_q4k = (k4sec > 1e-9) ? (flops_q4_0 / k4sec / 1e9) : 0.0;

        std::vector<freaky::BlockQ6_K> W6k(static_cast<size_t>(OUT) * (IN / 256));
        std::memset(W6k.data(), 0, W6k.size() * sizeof(freaky::BlockQ6_K));
        for (size_t i = 0; i < W6k.size(); ++i) {
            W6k[i].d = freaky::fp32_to_fp16(0.01f);
            for (int j = 0; j < 128; ++j) W6k[i].ql[j] = static_cast<uint8_t>((i + j * 11) & 0xFF);
            for (int j = 0; j < 64; ++j)  W6k[i].qh[j] = static_cast<uint8_t>((i + j * 17) & 0xFF);
            for (int j = 0; j < 16; ++j)  W6k[i].scales[j] = static_cast<int8_t>((j * 5) - 35);
        }
        auto run_q6k = [&]() {
#if defined(_OPENMP)
            #pragma omp parallel num_threads(t_used)
            {
                const int tid  = omp_get_thread_num();
                const int nthr = omp_get_num_threads();
                const int r0 = (((OUT / 2) * tid) / nthr) * 2;
                const int r1 = (((OUT / 2) * (tid + 1)) / nthr) * 2;
                freaky::matvec_rows_range(W6k.data(), freaky::GGML_TYPE_Q6_K, x.data(), nullptr, xqk.data(),
                                          nullptr, y.data(), r0, r1, IN);
            }
#else
            freaky::matvec_rows_range(W6k.data(), freaky::GGML_TYPE_Q6_K, x.data(), nullptr, xqk.data(),
                                      nullptr, y.data(), 0, OUT, IN);
#endif
        };
        run_q6k();
        auto k6t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) run_q6k();
        auto k6t1 = std::chrono::steady_clock::now();
        double k6sec = std::chrono::duration<double>(k6t1 - k6t0).count();
        gflops_q6k = (k6sec > 1e-9) ? (flops_q4_0 / k6sec / 1e9) : 0.0;
    }

    std::printf("Zen3 Repacked Q4_0x8 32-tok GEMM (%d threads): %.2f GFLOP/s\n", t_used, gflops_repack_q4);
    std::printf("Zen3 Q4_K Q8_K decode matvec (%d threads): %.2f GFLOP/s\n", t_used, gflops_q4k);
    std::printf("Zen3 Q6_K Q8_K decode matvec (%d threads): %.2f GFLOP/s\n", t_used, gflops_q6k);
    std::fflush(stdout);

    return gflops_q4_0;
}

int32_t freaky_run_self_tests(char* report_buf, size_t report_buf_len) {
    using namespace freaky;
    std::ostringstream oss;
    int fails = 0;

    constexpr int N = 512;
    std::vector<float> w_f32(N), x_f32(N), deq(N);
    for (int i = 0; i < N; ++i) {
        w_f32[i] = std::sin(static_cast<float>(i) * 0.17f) * 1.5f;
        x_f32[i] = std::cos(static_cast<float>(i) * 0.13f) * 0.8f;
    }
    std::vector<BlockQ8Act> xq(N / 32);
    quantize_act_q8(x_f32.data(), xq.data(), N);

    // 1. Q4_0 AVX2 dot vs FP32 reference dequant
    {
        std::vector<BlockQ4_0> bq(N / 32);
        quantize_row_q4_0(w_f32.data(), bq.data(), N);
        dequantize_row(bq.data(), GGML_TYPE_Q4_0, deq.data(), N);
        float ref = vec_dot_f32_f32(deq.data(), x_f32.data(), N);
        float got = vec_dot_q4_0_q8(bq.data(), xq.data(), N);
        float err = std::fabs(ref - got) / std::max(1.0f, std::fabs(ref));
        if (err > 0.015f) { fails++; oss << "FAIL Q4_0 dot err=" << err << "\n"; }
        else oss << "PASS Q4_0 AVX2 dot (rel_err=" << err << ")\n";
    }

    // 2. Q8_0 AVX2 signed dot (including -128 edge case!)
    {
        std::vector<BlockQ8_0> bq(N / 32);
        quantize_row_q8_0(w_f32.data(), bq.data(), N);
        bq[0].qs[0] = -128; // Explicitly stress-test -128 int8!
        bq[0].qs[7] = -128;
        dequantize_row(bq.data(), GGML_TYPE_Q8_0, deq.data(), N);
        float ref = vec_dot_f32_f32(deq.data(), x_f32.data(), N);
        float got = vec_dot_q8_0_q8(bq.data(), xq.data(), N);
        float err = std::fabs(ref - got) / std::max(1.0f, std::fabs(ref));
        if (err > 0.01f) { fails++; oss << "FAIL Q8_0 dot err=" << err << "\n"; }
        else oss << "PASS Q8_0 AVX2 dot incl -128 (rel_err=" << err << ")\n";
    }

    // 3. Q4_K, Q5_K, Q6_K AVX2 dot vs exact dequant reference
    {
        BlockQ4_K b4[2];
        BlockQ5_K b5[2];
        BlockQ6_K b6[2];
        std::memset(b4, 0, sizeof(b4));
        std::memset(b5, 0, sizeof(b5));
        std::memset(b6, 0, sizeof(b6));
        for (int b = 0; b < 2; ++b) {
            b4[b].d = fp32_to_fp16(0.03f); b4[b].dmin = fp32_to_fp16(0.02f);
            b5[b].d = fp32_to_fp16(0.02f); b5[b].dmin = fp32_to_fp16(0.015f);
            b6[b].d = fp32_to_fp16(0.01f);
            for (int i = 0; i < 12; ++i) { b4[b].scales[i] = static_cast<uint8_t>((i * 19 + b * 7) & 0xFF); b5[b].scales[i] = b4[b].scales[i]; }
            for (int i = 0; i < 128; ++i) { b4[b].qs[i] = static_cast<uint8_t>((i * 37 + b * 11) & 0xFF); b5[b].qs[i] = b4[b].qs[i]; b6[b].ql[i] = b4[b].qs[i]; }
            for (int i = 0; i < 32; ++i) b5[b].qh[i] = static_cast<uint8_t>((i * 53 + b) & 0xFF);
            for (int i = 0; i < 64; ++i) b6[b].qh[i] = static_cast<uint8_t>((i * 29 + b) & 0xFF);
            for (int i = 0; i < 16; ++i) b6[b].scales[i] = static_cast<int8_t>((i * 7 - 40));
        }

        dequantize_row(b4, GGML_TYPE_Q4_K, deq.data(), N);
        float r4 = vec_dot_f32_f32(deq.data(), x_f32.data(), N);
        float g4 = vec_dot_q4_k_q8(b4, xq.data(), N);
        float e4 = std::fabs(r4 - g4) / std::max(1.0f, std::fabs(r4));
        if (e4 > 0.015f) { fails++; oss << "FAIL Q4_K err=" << e4 << " (ref=" << r4 << " got=" << g4 << ")\n"; }
        else oss << "PASS Q4_K AVX2 dot (rel_err=" << e4 << ")\n";

        dequantize_row(b5, GGML_TYPE_Q5_K, deq.data(), N);
        float r5 = vec_dot_f32_f32(deq.data(), x_f32.data(), N);
        float g5 = vec_dot_q5_k_q8(b5, xq.data(), N);
        float e5 = std::fabs(r5 - g5) / std::max(1.0f, std::fabs(r5));
        if (e5 > 0.015f) { fails++; oss << "FAIL Q5_K err=" << e5 << " (ref=" << r5 << " got=" << g5 << ")\n"; }
        else oss << "PASS Q5_K AVX2 dot (rel_err=" << e5 << ")\n";

        dequantize_row(b6, GGML_TYPE_Q6_K, deq.data(), N);
        float r6 = vec_dot_f32_f32(deq.data(), x_f32.data(), N);
        float g6 = vec_dot_q6_k_q8(b6, xq.data(), N);
        float e6 = std::fabs(r6 - g6) / std::max(1.0f, std::fabs(r6));
        if (e6 > 0.015f) { fails++; oss << "FAIL Q6_K err=" << e6 << " (ref=" << r6 << " got=" << g6 << ")\n"; }
        else oss << "PASS Q6_K AVX2 dot (rel_err=" << e6 << ")\n";

        // 3b. Q4_K, Q5_K, Q6_K pure-integer Q8_K AVX2 dot vs FP32 dequant reference (rel_err < 1e-2)
        // Use a well-conditioned activation vector (non-zero mean + oscillation) to avoid artificial cancellation,
        // and verify BOTH end-to-end FP32 accuracy (< 1e-2) and exact Q8_K kernel equivalence (< 1e-4).
        std::vector<float> xk_f32(N), xk_deq(N);
        for (int i = 0; i < N; ++i) xk_f32[i] = 0.35f + std::cos(static_cast<float>(i) * 0.13f) * 0.7f;
        std::vector<BlockQ8_K> xqk(N / 256);
        quantize_act_q8_k(xk_f32.data(), xqk.data(), N);
        for (int blk = 0; blk < N / 256; ++blk) {
            for (int i = 0; i < 256; ++i) xk_deq[blk * 256 + i] = xqk[blk].d * static_cast<float>(xqk[blk].qs[i]);
        }

        dequantize_row(b4, GGML_TYPE_Q4_K, deq.data(), N);
        float r4k = vec_dot_f32_f32(deq.data(), xk_f32.data(), N);
        float r4k_q = vec_dot_f32_f32(deq.data(), xk_deq.data(), N);
        float g4k = vec_dot_q4_k_q8_k(b4, xqk.data(), N);
        float e4k = std::fabs(r4k - g4k) / std::max(1.0f, std::fabs(r4k));
        float e4k_q = std::fabs(r4k_q - g4k) / std::max(1.0f, std::fabs(r4k_q));
        if (e4k >= 1e-2f || e4k_q >= 1e-4f) { fails++; oss << "FAIL Q4_K_Q8_K err=" << e4k << " qerr=" << e4k_q << "\n"; }
        else oss << "PASS Q4_K_Q8_K AVX2 dot (rel_err=" << e4k << ", exact_err=" << e4k_q << ")\n";

        dequantize_row(b5, GGML_TYPE_Q5_K, deq.data(), N);
        float r5k = vec_dot_f32_f32(deq.data(), xk_f32.data(), N);
        float r5k_q = vec_dot_f32_f32(deq.data(), xk_deq.data(), N);
        float g5k = vec_dot_q5_k_q8_k(b5, xqk.data(), N);
        float e5k = std::fabs(r5k - g5k) / std::max(1.0f, std::fabs(r5k));
        float e5k_q = std::fabs(r5k_q - g5k) / std::max(1.0f, std::fabs(r5k_q));
        if (e5k >= 1e-2f || e5k_q >= 1e-4f) { fails++; oss << "FAIL Q5_K_Q8_K err=" << e5k << " qerr=" << e5k_q << "\n"; }
        else oss << "PASS Q5_K_Q8_K AVX2 dot (rel_err=" << e5k << ", exact_err=" << e5k_q << ")\n";

        dequantize_row(b6, GGML_TYPE_Q6_K, deq.data(), N);
        float r6k = vec_dot_f32_f32(deq.data(), xk_f32.data(), N);
        float r6k_q = vec_dot_f32_f32(deq.data(), xk_deq.data(), N);
        float g6k = vec_dot_q6_k_q8_k(b6, xqk.data(), N);
        float e6k = std::fabs(r6k - g6k) / std::max(1.0f, std::fabs(r6k));
        float e6k_q = std::fabs(r6k_q - g6k) / std::max(1.0f, std::fabs(r6k_q));
        if (e6k >= 1e-2f || e6k_q >= 1e-4f) { fails++; oss << "FAIL Q6_K_Q8_K err=" << e6k << " qerr=" << e6k_q << "\n"; }
        else oss << "PASS Q6_K_Q8_K AVX2 dot (rel_err=" << e6k << ", exact_err=" << e6k_q << ")\n";
    }

    // 4. Q8_0 KV Cache + RoPE-shifted Attention-Sink Compaction check
    {
        KvCache kv;
        kv.allocate(2, 64, 2, 64, FREAKY_KV_Q8_0);
        std::vector<float> k(128), v(128), q(64);
        for (int i = 0; i < 64; ++i) q[i] = std::sin(i * 0.2f);
        for (int pos = 0; pos < 20; ++pos) {
            for (int i = 0; i < 128; ++i) { k[i] = std::cos((pos + i) * 0.1f); v[i] = static_cast<float>(pos) * 0.1f; }
            apply_rope_single(k.data(), 2, 64, 64, pos, 10000.0f, true);
            kv.store(0, pos, k.data(), v.data());
            kv.store(1, pos, k.data(), v.data());
        }
        kv.used = 20;
        // Dot between q@pos=19 and k@pos=15 before compaction (distance=4)
        std::vector<float> q19 = q;
        apply_rope_single(q19.data(), 1, 64, 64, 19, 10000.0f, true);
        float dot_before = kv.dot_k(0, 15, 0, q19.data());

        // Compact: keep sink=4, recent=8 (old 12..19 moves to 4..11; old 15 -> new 7; old 19 -> new 11; distance still 4!)
        int new_len = kv.compact(4, 8, 64, 10000.0f, true);
        std::vector<float> q11 = q;
        apply_rope_single(q11.data(), 1, 64, 64, 11, 10000.0f, true);
        float dot_after = kv.dot_k(0, 7, 0, q11.data());
        float err = std::fabs(dot_before - dot_after) / std::max(1.0f, std::fabs(dot_before));
        if (new_len != 12 || err > 0.03f) {
            fails++;
            oss << "FAIL KV compact new_len=" << new_len << " err=" << err << "\n";
        } else {
            oss << "PASS Q8_0 KV RoPE-shifted sink compaction (new_len=" << new_len << ", rel_err=" << err << ")\n";
        }
    }

    // 5. RepackedQ4_0x8 and RepackedQ8_0x8 batched GEMM (M=32) vs scalar reference (rel_err < 1e-2)
    {
        constexpr int M = 32;
        constexpr int OUT = 43; // non-multiple of 8 to test full blocks + partial tail!
        constexpr int IN = 256;
        uint64_t seed = 0x123456789ABCDEF0ULL;
        auto next_f = [&]() -> float {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            return (static_cast<float>((seed >> 40) & 0xFFFFu) / 32768.0f) - 1.0f;
        };
        std::vector<float> X(static_cast<size_t>(M) * IN);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < IN; ++c) {
                X[static_cast<size_t>(m) * IN + c] = 0.25f + next_f() * 0.9f;
            }
        }
        std::vector<BlockQ8Act> Xq(static_cast<size_t>(M) * (IN / 32));
        for (int m = 0; m < M; ++m) {
            quantize_act_q8(X.data() + static_cast<size_t>(m) * IN,
                            Xq.data() + static_cast<size_t>(m) * (IN / 32), IN);
        }
        std::vector<float> bias(OUT);
        std::vector<float> W_f32(static_cast<size_t>(OUT) * IN);
        for (int r = 0; r < OUT; ++r) {
            bias[r] = next_f() * 0.5f;
            for (int c = 0; c < IN; ++c) {
                W_f32[static_cast<size_t>(r) * IN + c] = 0.2f + next_f() * 1.1f;
            }
        }

        // Q4_0x8
        {
            std::vector<BlockQ4_0> Wq(static_cast<size_t>(OUT) * (IN / 32));
            std::vector<float> W_deq(static_cast<size_t>(OUT) * IN);
            for (int r = 0; r < OUT; ++r) {
                quantize_row_q4_0(W_f32.data() + static_cast<size_t>(r) * IN,
                                  Wq.data() + static_cast<size_t>(r) * (IN / 32), IN);
                dequantize_row(Wq.data() + static_cast<size_t>(r) * (IN / 32), GGML_TYPE_Q4_0,
                               W_deq.data() + static_cast<size_t>(r) * IN, IN);
            }
            RepackedMatrix W_rep;
            repack_q4_0_8x(Wq.data(), OUT, IN, W_rep);
            std::vector<float> Y_got(static_cast<size_t>(M) * OUT, 0.0f);
            matmul_repacked_range(W_rep, Xq.data(), bias.data(), Y_got.data(), M, 0, W_rep.rows_padded);

            double num = 0.0, den = 0.0;
            float max_qerr = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < OUT; ++r) {
                    double ref = bias[r];
                    for (int c = 0; c < IN; ++c) {
                        ref += static_cast<double>(W_deq[static_cast<size_t>(r) * IN + c]) *
                               static_cast<double>(X[static_cast<size_t>(m) * IN + c]);
                    }
                    double got = static_cast<double>(Y_got[static_cast<size_t>(m) * OUT + r]);
                    double d = ref - got;
                    num += d * d;
                    den += ref * ref;
                    float qref = vec_dot_q4_0_q8(Wq.data() + static_cast<size_t>(r) * (IN / 32),
                                                 Xq.data() + static_cast<size_t>(m) * (IN / 32), IN) + bias[r];
                    float qe = std::fabs(qref - static_cast<float>(got)) / std::max(1.0f, std::fabs(qref));
                    if (qe > max_qerr) max_qerr = qe;
                }
            }
            float l2_rel = static_cast<float>(std::sqrt(num / std::max(1e-12, den)));
            if (l2_rel >= 1e-2f || max_qerr >= 1e-4f) {
                fails++;
                oss << "FAIL RepackedQ4_0x8 GEMM (M=32) l2_rel=" << l2_rel << " exact_err=" << max_qerr << "\n";
            } else {
                oss << "PASS RepackedQ4_0x8 GEMM (M=32, rel_err=" << l2_rel << ", exact_err=" << max_qerr << ")\n";
            }
        }

        // Q8_0x8 (include -128 edge case in weights!)
        {
            std::vector<BlockQ8_0> Wq(static_cast<size_t>(OUT) * (IN / 32));
            std::vector<float> W_deq(static_cast<size_t>(OUT) * IN);
            for (int r = 0; r < OUT; ++r) {
                quantize_row_q8_0(W_f32.data() + static_cast<size_t>(r) * IN,
                                  Wq.data() + static_cast<size_t>(r) * (IN / 32), IN);
                if (r == 0) { Wq[0].qs[0] = -128; Wq[0].qs[15] = -128; }
                dequantize_row(Wq.data() + static_cast<size_t>(r) * (IN / 32), GGML_TYPE_Q8_0,
                               W_deq.data() + static_cast<size_t>(r) * IN, IN);
            }
            RepackedMatrix W_rep;
            repack_q8_0_8x(Wq.data(), OUT, IN, W_rep);
            std::vector<float> Y_got(static_cast<size_t>(M) * OUT, 0.0f);
            matmul_repacked_range(W_rep, Xq.data(), bias.data(), Y_got.data(), M, 0, W_rep.rows_padded);

            double num = 0.0, den = 0.0;
            float max_qerr = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < OUT; ++r) {
                    double ref = bias[r];
                    for (int c = 0; c < IN; ++c) {
                        ref += static_cast<double>(W_deq[static_cast<size_t>(r) * IN + c]) *
                               static_cast<double>(X[static_cast<size_t>(m) * IN + c]);
                    }
                    double got = static_cast<double>(Y_got[static_cast<size_t>(m) * OUT + r]);
                    double d = ref - got;
                    num += d * d;
                    den += ref * ref;
                    float qref = vec_dot_q8_0_q8(Wq.data() + static_cast<size_t>(r) * (IN / 32),
                                                 Xq.data() + static_cast<size_t>(m) * (IN / 32), IN) + bias[r];
                    float qe = std::fabs(qref - static_cast<float>(got)) / std::max(1.0f, std::fabs(qref));
                    if (qe > max_qerr) max_qerr = qe;
                }
            }
            float l2_rel = static_cast<float>(std::sqrt(num / std::max(1e-12, den)));
            if (l2_rel >= 1e-2f || max_qerr >= 1e-4f) {
                fails++;
                oss << "FAIL RepackedQ8_0x8 GEMM (M=32) l2_rel=" << l2_rel << " exact_err=" << max_qerr << "\n";
            } else {
                oss << "PASS RepackedQ8_0x8 GEMM (M=32, rel_err=" << l2_rel << ", exact_err=" << max_qerr << ")\n";
            }
        }
    }

    // 6. matmul_batch on Q4_K and Q6_K (M=19) vs single-token matvec reference (rel_err < 1e-3)
    {
        constexpr int M = 19;
        constexpr int OUT = 32;
        constexpr int IN = 512;
        std::vector<float> X(static_cast<size_t>(M) * IN);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < IN; ++c) {
                X[static_cast<size_t>(m) * IN + c] = std::sin(static_cast<float>(m * 29 + c * 5) * 0.07f);
            }
        }
        std::vector<float> bias(OUT);
        for (int r = 0; r < OUT; ++r) bias[r] = std::cos(static_cast<float>(r) * 0.4f) * 0.25f;

        // Q4_K
        {
            std::vector<BlockQ4_K> W(static_cast<size_t>(OUT) * (IN / 256));
            std::memset(W.data(), 0, W.size() * sizeof(BlockQ4_K));
            for (size_t i = 0; i < W.size(); ++i) {
                W[i].d = fp32_to_fp16(0.025f);
                W[i].dmin = fp32_to_fp16(0.015f);
                for (int j = 0; j < 12; ++j) W[i].scales[j] = static_cast<uint8_t>((i * 17 + j * 11) & 0xFF);
                for (int j = 0; j < 128; ++j) W[i].qs[j] = static_cast<uint8_t>((i * 23 + j * 31) & 0xFF);
            }
            std::vector<float> Y_batch(static_cast<size_t>(M) * OUT, 0.0f);
            std::vector<float> Y_ref(static_cast<size_t>(M) * OUT, 0.0f);
            matmul_batch(W.data(), GGML_TYPE_Q4_K, X.data(), bias.data(), Y_batch.data(), M, OUT, IN);
            for (int m = 0; m < M; ++m) {
                matvec(W.data(), GGML_TYPE_Q4_K, X.data() + static_cast<size_t>(m) * IN, nullptr,
                       bias.data(), Y_ref.data() + static_cast<size_t>(m) * OUT, OUT, IN);
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < Y_ref.size(); ++i) {
                float e = std::fabs(Y_ref[i] - Y_batch[i]) / std::max(1.0f, std::fabs(Y_ref[i]));
                if (e > max_err) max_err = e;
            }
            if (max_err >= 1e-3f) {
                fails++;
                oss << "FAIL matmul_batch Q4_K (M=19) rel_err=" << max_err << "\n";
            } else {
                oss << "PASS matmul_batch Q4_K (M=19, rel_err=" << max_err << ")\n";
            }
        }

        // Q6_K
        {
            std::vector<BlockQ6_K> W(static_cast<size_t>(OUT) * (IN / 256));
            std::memset(W.data(), 0, W.size() * sizeof(BlockQ6_K));
            for (size_t i = 0; i < W.size(); ++i) {
                W[i].d = fp32_to_fp16(0.012f);
                for (int j = 0; j < 128; ++j) W[i].ql[j] = static_cast<uint8_t>((i * 19 + j * 29) & 0xFF);
                for (int j = 0; j < 64; ++j)  W[i].qh[j] = static_cast<uint8_t>((i * 13 + j * 37) & 0xFF);
                for (int j = 0; j < 16; ++j)  W[i].scales[j] = static_cast<int8_t>((static_cast<int>(i + j * 7) % 90) - 45);
            }
            std::vector<float> Y_batch(static_cast<size_t>(M) * OUT, 0.0f);
            std::vector<float> Y_ref(static_cast<size_t>(M) * OUT, 0.0f);
            matmul_batch(W.data(), GGML_TYPE_Q6_K, X.data(), bias.data(), Y_batch.data(), M, OUT, IN);
            for (int m = 0; m < M; ++m) {
                matvec(W.data(), GGML_TYPE_Q6_K, X.data() + static_cast<size_t>(m) * IN, nullptr,
                       bias.data(), Y_ref.data() + static_cast<size_t>(m) * OUT, OUT, IN);
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < Y_ref.size(); ++i) {
                float e = std::fabs(Y_ref[i] - Y_batch[i]) / std::max(1.0f, std::fabs(Y_ref[i]));
                if (e > max_err) max_err = e;
            }
            if (max_err >= 1e-3f) {
                fails++;
                oss << "FAIL matmul_batch Q6_K (M=19) rel_err=" << max_err << "\n";
            } else {
                oss << "PASS matmul_batch Q6_K (M=19, rel_err=" << max_err << ")\n";
            }
        }
    }

    // 7. AVX2 gelu_tanh, silu_mul, layer_norm_no_bias vs scalar double reference (rel_err < 1e-3)
    {
        constexpr int LEN = 263; // includes non-multiple-of-8 scalar tail
        std::vector<float> a(LEN), b(LEN), w(LEN);
        for (int i = 0; i < LEN; ++i) {
            a[i] = -7.5f + 15.0f * (static_cast<float>(i) / static_cast<float>(LEN - 1));
            b[i] = std::cos(static_cast<float>(i) * 0.23f) * 2.0f;
            w[i] = 0.5f + std::sin(static_cast<float>(i) * 0.11f) * 0.4f;
        }

        // gelu_tanh
        {
            std::vector<float> got = a;
            gelu_tanh(got.data(), LEN);
            constexpr double SQRT_2_OVER_PI = 0.7978845608028654;
            double max_err = 0.0;
            for (int i = 0; i < LEN; ++i) {
                double v = static_cast<double>(a[i]);
                double ref = 0.5 * v * (1.0 + std::tanh(SQRT_2_OVER_PI * (v + 0.044715 * v * v * v)));
                double e = std::fabs(ref - static_cast<double>(got[i])) / std::max(1.0, std::fabs(ref));
                if (e > max_err) max_err = e;
            }
            if (max_err >= 1e-3) { fails++; oss << "FAIL gelu_tanh rel_err=" << max_err << "\n"; }
            else oss << "PASS AVX2 gelu_tanh (rel_err=" << max_err << ")\n";
        }

        // silu_mul
        {
            std::vector<float> got = a;
            silu_mul(got.data(), b.data(), LEN);
            double max_err = 0.0;
            for (int i = 0; i < LEN; ++i) {
                double g = static_cast<double>(a[i]);
                double u = static_cast<double>(b[i]);
                double ref = (g / (1.0 + std::exp(-g))) * u;
                double e = std::fabs(ref - static_cast<double>(got[i])) / std::max(1.0, std::fabs(ref));
                if (e > max_err) max_err = e;
            }
            if (max_err >= 1e-3) { fails++; oss << "FAIL silu_mul rel_err=" << max_err << "\n"; }
            else oss << "PASS AVX2 silu_mul (rel_err=" << max_err << ")\n";
        }

        // layer_norm_no_bias
        {
            std::vector<float> got(LEN);
            constexpr float eps = 1e-5f;
            layer_norm_no_bias(got.data(), a.data(), w.data(), LEN, eps);
            double mean = 0.0;
            for (int i = 0; i < LEN; ++i) mean += static_cast<double>(a[i]);
            mean /= static_cast<double>(LEN);
            double var = 0.0;
            for (int i = 0; i < LEN; ++i) {
                double d = static_cast<double>(a[i]) - mean;
                var += d * d;
            }
            var /= static_cast<double>(LEN);
            double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
            double max_err = 0.0;
            for (int i = 0; i < LEN; ++i) {
                double ref = (static_cast<double>(a[i]) - mean) * inv * static_cast<double>(w[i]);
                double e = std::fabs(ref - static_cast<double>(got[i])) / std::max(1.0, std::fabs(ref));
                if (e > max_err) max_err = e;
            }
            if (max_err >= 1e-3) { fails++; oss << "FAIL layer_norm_no_bias rel_err=" << max_err << "\n"; }
            else oss << "PASS AVX2 layer_norm_no_bias (rel_err=" << max_err << ")\n";
        }
    }

    std::string rep = oss.str();
    copy_err(rep, report_buf, report_buf_len);
    return fails;
}

} // extern "C"
