#include "freaky_engine.h"
#include "basil_engine.hpp"
#include "simd_kernels.hpp"
#include "transformer_engine.hpp"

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

    // Warmup
    freaky::matvec(W.data(), freaky::GGML_TYPE_Q4_0, x.data(), xq.data(), nullptr, y.data(), OUT, IN);

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        freaky::matvec(W.data(), freaky::GGML_TYPE_Q4_0, x.data(), xq.data(), nullptr, y.data(), OUT, IN);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double flops = 2.0 * static_cast<double>(OUT) * static_cast<double>(IN) * ITERS;
    return (sec > 1e-9) ? (flops / sec / 1e9) : 0.0;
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

    std::string rep = oss.str();
    copy_err(rep, report_buf, report_buf_len);
    return fails;
}

} // extern "C"
