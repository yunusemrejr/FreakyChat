#include "freaky_engine.h"
#include "basil_engine.hpp"
#include "simd_kernels.hpp"
#include "transformer_engine.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

struct FreakyEngine {
    bool is_basil = false;
    std::unique_ptr<freaky::TransformerEngine> ar;
    std::unique_ptr<freaky::BasilEngine> basil;
};

namespace {

thread_local std::string last_error;
thread_local bool last_error_unavailable = false;

void copy_err(const char* msg, char* buf, size_t len) noexcept {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg);
}

void clear_error() noexcept {
    last_error.clear();
    last_error_unavailable = false;
}

void record_error(const char* msg, char* buf = nullptr, size_t len = 0) noexcept {
    copy_err(msg, buf, len);
    try {
        last_error = msg;
    } catch (...) {
        last_error_unavailable = true;
    }
}

void record_exception(char* buf = nullptr, size_t len = 0) noexcept {
    try {
        throw;
    } catch (const std::exception& e) {
        record_error(e.what(), buf, len);
    } catch (...) {
        record_error("Unknown C++ exception", buf, len);
    }
}

const freaky::TransformerEngine& require_ar(const FreakyEngine* engine) {
    if (!engine || engine->is_basil || !engine->ar) {
        throw std::invalid_argument("An autoregressive engine is required");
    }
    return *engine->ar;
}

void validate_kv_quant(int32_t quant) {
    if (quant != FREAKY_KV_F16 && quant != FREAKY_KV_Q8_0) {
        throw std::invalid_argument("Invalid KV quantization");
    }
}

using SnapshotHeader = std::array<uint8_t, 36>;

uint64_t read_le(const uint8_t* bytes, unsigned width) {
    uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i) value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
    return value;
}

void write_le(uint8_t* bytes, unsigned width, uint64_t value) {
    for (unsigned i = 0; i < width; ++i) bytes[i] = static_cast<uint8_t>(value >> (8 * i));
}

uint64_t model_fingerprint(const FreakyModelInfo& info) {
    uint64_t hash = 14695981039346656037ULL;
    auto append = [&](uint64_t value, unsigned width) {
        for (unsigned i = 0; i < width; ++i) {
            hash = (hash ^ static_cast<uint8_t>(value >> (i * 8))) * 1099511628211ULL;
        }
    };
    append(info.vocab_size, 4);
    append(info.hidden_size, 4);
    append(info.n_layers, 4);
    append(info.weights_bytes, 8);
    return hash;
}

SnapshotHeader snapshot_header(const freaky::TransformerEngine& ar, uint32_t used) {
    SnapshotHeader header{'F', 'C', 'K', 'V'};
    write_le(header.data() + 4, 4, 1);
    write_le(header.data() + 8, 4, ar.kv.n_layers);
    write_le(header.data() + 12, 4, ar.kv.n_kv_heads);
    write_le(header.data() + 16, 4, ar.kv.head_dim);
    write_le(header.data() + 20, 4, ar.kv.quant);
    write_le(header.data() + 24, 4, used);
    write_le(header.data() + 28, 8, model_fingerprint(ar.info));
    return header;
}

struct FileCloser {
    void operator()(std::FILE* file) const noexcept { std::fclose(file); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

[[noreturn]] void io_error(const char* msg, int code = errno) {
    throw std::system_error(code ? code : EIO, std::generic_category(), msg);
}

File file_stream(int fd, const char* mode) {
    std::FILE* stream = fdopen(fd, mode);
    if (!stream) {
        const int code = errno;
        close(fd);
        io_error("Open KV snapshot stream", code);
    }
    return File(stream);
}

void write_snapshot(std::FILE* file, const void* data, size_t len) {
    if (std::fwrite(data, 1, len, file) != len) io_error("Write KV snapshot");
}

void read_snapshot(std::FILE* file, void* data, size_t len) {
    if (std::fread(data, 1, len, file) != len) {
        if (std::ferror(file)) io_error("Read KV snapshot");
        throw std::runtime_error("Short read from KV snapshot");
    }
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

const char* freaky_last_error(void) {
    return last_error_unavailable ? "Unable to allocate storage for C++ error" : last_error.c_str();
}

void freaky_detect_cpu(FreakyCpuInfo* out) try {
    clear_error();
    if (!out) throw std::invalid_argument("Missing CPU info output");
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
} catch (...) {
    if (out) *out = {};
    record_exception();
}

void freaky_set_num_threads(int32_t n_threads) try {
    clear_error();
    freaky::set_engine_threads(n_threads);
} catch (...) {
    record_exception();
}

int32_t freaky_get_num_threads(void) try {
    clear_error();
    return freaky::get_engine_threads();
} catch (...) {
    record_exception();
    return -1;
}

FreakyEngine* freaky_load_gguf(
    const char* gguf_path,
    int32_t n_ctx,
    int32_t kv_quant,
    int32_t n_threads,
    char* err_buf,
    size_t err_buf_len
) try {
    clear_error();
    if (!gguf_path) throw std::invalid_argument("Null gguf_path");
    validate_kv_quant(kv_quant);
    freaky::set_engine_threads(n_threads);
    auto eng = std::make_unique<FreakyEngine>();
    eng->ar = std::make_unique<freaky::TransformerEngine>();
    std::string err;
    if (!eng->ar->load(gguf_path, n_ctx, static_cast<FreakyKvQuant>(kv_quant), err)) {
        record_error(err.c_str(), err_buf, err_buf_len);
        return nullptr;
    }
    return eng.release();
} catch (...) {
    record_exception(err_buf, err_buf_len);
    return nullptr;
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
) try {
    clear_error();
    if (!model_dir) throw std::invalid_argument("Null model_dir");
    if (basil_quant < FREAKY_BASIL_Q4_0 || basil_quant > FREAKY_BASIL_BF16) {
        throw std::invalid_argument("Invalid Basil weight quantization");
    }
    freaky::set_engine_threads(n_threads);
    auto eng = std::make_unique<FreakyEngine>();
    eng->is_basil = true;
    eng->basil = std::make_unique<freaky::BasilEngine>();
    std::string err;
    if (!eng->basil->load(model_dir, n_ctx, static_cast<FreakyBasilQuant>(basil_quant), progress_cb, progress_user_data, err)) {
        record_error(err.c_str(), err_buf, err_buf_len);
        return nullptr;
    }
    return eng.release();
} catch (...) {
    record_exception(err_buf, err_buf_len);
    return nullptr;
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

char* freaky_gguf_export_tokenizer_json(const FreakyEngine* engine) try {
    clear_error();
    const std::string json = require_ar(engine).gguf.export_tokenizer_json();
    char* out = static_cast<char*>(std::malloc(json.size() + 1));
    if (!out) throw std::bad_alloc();
    std::memcpy(out, json.c_str(), json.size() + 1);
    return out;
} catch (...) {
    record_exception();
    return nullptr;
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

int32_t freaky_kv_remove_range(FreakyEngine* engine, int32_t start, int32_t end) try {
    clear_error();
    const auto& ar = require_ar(engine);
    return engine->ar->kv.remove_range(start, end, ar.rope_dim, ar.rope_theta, ar.rope_norm_interleaved);
} catch (...) {
    record_exception();
    return -1;
}

int32_t freaky_kv_resize(FreakyEngine* engine, int32_t new_ctx, int32_t kv_quant) try {
    clear_error();
    if (!engine) throw std::invalid_argument("Null engine");
    validate_kv_quant(kv_quant);
    const auto quant = static_cast<FreakyKvQuant>(kv_quant);
    if (engine->is_basil && engine->basil) {
        auto& basil = *engine->basil;
        if (new_ctx < 256 || new_ctx > basil.info.max_context) {
            throw std::invalid_argument("KV capacity must be between 256 and " + std::to_string(basil.info.max_context));
        }
        const int aligned = new_ctx - new_ctx % basil.block_size;
        if (aligned != basil.x0_kv.max_ctx || quant != basil.x0_kv.quant) {
            // Basil grows its RoPE table in ensure_workspace before its next forward.
            basil.x0_kv = basil.x0_kv.resized(aligned, quant);
            basil.info.active_context = aligned;
            basil.info.kv_quant = kv_quant;
            basil.info.kv_cache_bytes = basil.x0_kv.bytes();
        }
        return aligned;
    }
    require_ar(engine);
    return engine->ar->resize_kv(new_ctx, quant);
} catch (...) {
    record_exception();
    return -1;
}

int32_t freaky_kv_save(const FreakyEngine* engine, const char* path) try {
    clear_error();
    const auto& ar = require_ar(engine);
    if (!path || !*path) throw std::invalid_argument("Missing KV snapshot path");
    const std::string tmp = std::string(path) + ".tmp";
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) io_error("Create temporary KV snapshot");
    try {
        auto file = file_stream(fd, "wb");
        const auto header = snapshot_header(ar, ar.kv.used);
        write_snapshot(file.get(), header.data(), header.size());
        const size_t len = ar.kv.used * ar.kv.slot_bytes();
        if (len != 0) {
            for (int l = 0; l < ar.kv.n_layers; ++l) {
                const auto [k, v] = ar.kv.layer_data(l);
                write_snapshot(file.get(), k, len);
                write_snapshot(file.get(), v, len);
            }
        }
        if (std::fclose(file.release()) != 0) io_error("Close KV snapshot");
        if (std::rename(tmp.c_str(), path) != 0) io_error("Rename KV snapshot");
    } catch (...) {
        unlink(tmp.c_str());
        throw;
    }
    return 0;
} catch (...) {
    record_exception();
    return -1;
}

int32_t freaky_kv_load(FreakyEngine* engine, const char* path) try {
    clear_error();
    const auto& ar = require_ar(engine);
    if (!path || !*path) throw std::invalid_argument("Missing KV snapshot path");
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) io_error("Open KV snapshot");
    auto file = file_stream(fd, "rb");
    struct stat st{};
    if (fstat(fd, &st) != 0) io_error("Stat KV snapshot");
    if (!S_ISREG(st.st_mode)) throw std::invalid_argument("KV snapshot must be a regular file");

    SnapshotHeader header{};
    read_snapshot(file.get(), header.data(), header.size());
    const auto used = static_cast<uint32_t>(read_le(header.data() + 24, 4));
    if (used > static_cast<uint32_t>(ar.kv.max_ctx) || header != snapshot_header(ar, used)) {
        throw std::runtime_error("KV snapshot header does not match the model or available capacity");
    }

    // The allocated cache bounds both payload products; validate before allocating.
    const size_t len = used * ar.kv.slot_bytes();
    const size_t payload = len * ar.kv.n_layers * 2;
    if (st.st_size < static_cast<off_t>(header.size()) ||
        static_cast<uint64_t>(st.st_size) - header.size() != payload) {
        throw std::runtime_error("KV snapshot file size does not match its header");
    }
    std::vector<uint8_t> data(payload);
    if (payload != 0) read_snapshot(file.get(), data.data(), payload);
    if (std::fgetc(file.get()) != EOF || std::ferror(file.get())) {
        throw std::runtime_error("KV snapshot changed while being read");
    }
    if (std::fclose(file.release()) != 0) io_error("Close KV snapshot");

    auto& kv = engine->ar->kv;
    if (len != 0) {
        const uint8_t* src = data.data();
        for (int l = 0; l < kv.n_layers; ++l) {
            const auto [k, v] = kv.layer_data(l);
            std::memcpy(k, src, len);
            std::memcpy(v, src + len, len);
            src += len * 2;
        }
    }
    kv.used = static_cast<int32_t>(used);
    return kv.used;
} catch (...) {
    record_exception();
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
) try {
    clear_error();
    const auto& ar = require_ar(engine);
    if (!params || !prompt_tokens || n_prompt <= 0) {
        throw std::invalid_argument("AR generation requires parameters and a nonempty prompt");
    }
    if (n_prompt > ar.kv.max_ctx - 1) {
        throw std::invalid_argument("prompt of " + std::to_string(n_prompt) + " tokens does not fit the " +
                                    std::to_string(ar.kv.max_ctx) + "-token context");
    }
    for (int i = 0; i < n_prompt; ++i) {
        if (prompt_tokens[i] < 0 || prompt_tokens[i] >= ar.vocab_size) {
            throw std::invalid_argument("Prompt token ID out of range at index " + std::to_string(i));
        }
    }
    return engine->ar->generate(prompt_tokens, n_prompt, kv_prefix_keep, *params, cb, user_data, out_stats);
} catch (...) {
    if (engine && engine->ar) engine->ar->kv.clear();
    record_exception();
    return -1;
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
) try {
    clear_error();
    if (!engine || !engine->is_basil || !engine->basil || !params || !prompt_tokens || n_prompt <= 0) {
        throw std::invalid_argument("Basil generation requires a Basil engine, parameters and a nonempty prompt");
    }
    const int32_t result = engine->basil->generate(prompt_tokens, n_prompt, *params, commit_cb, diff_cb, user_data, out_stats);
    if (result < 0) record_error("Basil generation failed");
    return result;
} catch (...) {
    record_exception();
    return -1;
}

double freaky_benchmark_simd(int32_t n_threads) try {
    clear_error();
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
} catch (...) {
    record_exception();
    return -1.0;
}

int32_t freaky_run_self_tests(char* report_buf, size_t report_buf_len) try {
    clear_error();
    using namespace freaky;
    std::ostringstream oss;
    int fails = 0;

    // Compare bounded selection against sorting all candidates, including ties.
    {
        std::vector<float> logits(1031);
        std::vector<std::pair<float, int32_t>> got, ref;
        for (int i = 0; i < static_cast<int>(logits.size()); ++i) {
            logits[i] = static_cast<float>((i * 71) % 97 - 48);
            ref.emplace_back(logits[i], i);
        }
        std::sort(ref.begin(), ref.end(), [](auto a, auto b) {
            return a.first == b.first ? a.second < b.second : a.first > b.first;
        });
        bool ok = true;
        for (int k : {1, 20, 3, 78, 1031, 0}) {
            select_top_k(logits.data(), logits.size(), k, got);
            ok &= got.size() == static_cast<size_t>(k) && std::equal(got.begin(), got.end(), ref.begin());
        }
        if (!ok) ++fails;
        oss << (ok ? "PASS" : "FAIL") << " bounded top-k vs full sort with ties\n";
    }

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
        int new_len = kv.remove_range(4, 12, 64, 10000.0f, true);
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

    auto check = [&](bool ok, const char* name) {
        if (!ok) ++fails;
        oss << (ok ? "PASS " : "FAIL ") << name << '\n';
    };
    auto same_prefix = [](const KvCache& a, const KvCache& b, int length) {
        if (a.quant != b.quant || a.n_layers != b.n_layers || a.slot_bytes() != b.slot_bytes() ||
            a.used < length || b.used < length) return false;
        const size_t len = length * a.slot_bytes();
        for (int l = 0; l < a.n_layers; ++l) {
            const auto [ak, av] = a.layer_data(l);
            const auto [bk, bv] = b.layer_data(l);
            if (std::memcmp(ak, bk, len) || std::memcmp(av, bv, len)) return false;
        }
        return true;
    };

    {
        FreakyEngine engine;
        engine.ar = std::make_unique<TransformerEngine>();
        auto& ar = *engine.ar;
        ar.info.max_context = 512;
        ar.n_heads = 4;
        ar.rope_dim = 64;
        ar.rope_norm_interleaved = false;
        ar.vocab_size = ar.info.vocab_size = 32;
        auto& kv = ar.kv;
        kv.allocate(2, 320, 2, 64, FREAKY_KV_Q8_0);
        KvCache reference;
        reference.allocate(2, 320, 2, 64, FREAKY_KV_Q8_0);
        std::array<float, 128> k{}, v{}, ref_k{}, got_k{};
        constexpr int start = 19, end = 25, count = 286;
        for (int l = 0; l < kv.n_layers; ++l) {
            for (int p = 0; p < count; ++p) {
                for (int i = 0; i < 128; ++i) {
                    k[i] = std::sin((l + p + i) * 0.13f);
                    v[i] = std::cos((3 * l + p + i) * 0.08f);
                }
                if (p < start || p >= end) {
                    const int dst = p < start ? p : p - (end - start);
                    ref_k = k;
                    apply_rope_single(ref_k.data(), 2, 64, 64, dst, ar.rope_theta, false);
                    reference.store(l, dst, ref_k.data(), v.data());
                }
                apply_rope_single(k.data(), 2, 64, 64, p, ar.rope_theta, false);
                kv.store(l, p, k.data(), v.data());
            }
        }
        kv.used = count;
        reference.used = count - (end - start);
        const bool removed = freaky_kv_remove_range(&engine, start, end) == reference.used;
        bool values_equal = true;
        float max_error = 0.0f;
        constexpr size_t blocks = 4;
        for (int l = 0; l < kv.n_layers; ++l) {
            const size_t offset = static_cast<size_t>(l) * kv.max_ctx * blocks;
            for (int p = 0; p < reference.used; ++p) {
                const size_t slot = offset + p * blocks;
                kv_dequantize_q8_0(kv.k_q8.data() + slot, got_k.data(), 128);
                kv_dequantize_q8_0(reference.k_q8.data() + slot, ref_k.data(), 128);
                for (int i = 0; i < 128; ++i) max_error = std::max(max_error, std::fabs(got_k[i] - ref_k[i]));
                values_equal &= std::memcmp(kv.v_q8.data() + slot, reference.v_q8.data() + slot,
                                            blocks * sizeof(BlockQ8_0)) == 0;
            }
        }
        // Includes quantization of the original key, shifted key, and reference.
        check(removed && values_equal && max_error < 0.021f, "KV remove_range middle matches fresh RoPE and V");
        oss << "  Maximum Q8 key error: " << max_error << '\n';

        const auto original = kv;
        const bool no_op = freaky_kv_remove_range(&engine, start, start) == original.used &&
                           same_prefix(kv, original, original.used);
        const bool invalid = freaky_kv_remove_range(&engine, -1, 2) == -1 && *freaky_last_error() &&
                             freaky_kv_remove_range(&engine, 4, 3) == -1 &&
                             freaky_kv_remove_range(&engine, 0, original.used + 1) == -1 &&
                             kv.used == original.used && same_prefix(kv, original, original.used);
        const bool tail = freaky_kv_remove_range(&engine, original.used - 1, original.used) == original.used - 1 &&
                          same_prefix(kv, original, original.used - 1);
        check(no_op && invalid && tail, "KV remove_range empty, tail and invalid ranges");
        kv.used = original.used;

        const bool grow = freaky_kv_resize(&engine, 512, FREAKY_KV_Q8_0) == 512 &&
                          kv.used == original.used && same_prefix(kv, original, original.used);
        const bool shrink = freaky_kv_resize(&engine, 256, FREAKY_KV_Q8_0) == 256 &&
                            kv.used == 256 && same_prefix(kv, original, 256);
        const bool reject_resize = freaky_kv_resize(&engine, 255, FREAKY_KV_Q8_0) == -1 &&
                                   freaky_kv_resize(&engine, 513, FREAKY_KV_Q8_0) == -1 &&
                                   kv.max_ctx == 256 && kv.used == 256 && same_prefix(kv, original, 256);
        check(grow && shrink && reject_resize, "KV resize preserves prefix on grow and shrink");

        char dir[] = "/tmp/freakychat-kv-XXXXXX";
        if (!mkdtemp(dir)) io_error("Create KV self-test directory");
        struct TestFile {
            const char* dir;
            char path[64];
            ~TestFile() { unlink(path); rmdir(dir); }
        } test_file{dir, {}};
        std::snprintf(test_file.path, sizeof(test_file.path), "%s/cache.fckv", dir);
        const char* path = test_file.path;
        const bool saved = freaky_kv_save(&engine, path) == 0;
        freaky_kv_clear(&engine);
        std::fill(kv.k_q8.begin(), kv.k_q8.end(), BlockQ8_0{});
        std::fill(kv.v_q8.begin(), kv.v_q8.end(), BlockQ8_0{});
        check(saved && freaky_kv_load(&engine, path) == 256 && same_prefix(kv, original, 256),
              "KV snapshot save-clear-load byte equality");
        ++ar.info.weights_bytes;
        const bool wrong_model = freaky_kv_load(&engine, path) == -1 && *freaky_last_error();
        --ar.info.weights_bytes;
        const bool short_file = truncate(path, 39) == 0 && freaky_kv_load(&engine, path) == -1 && *freaky_last_error();
        check(wrong_model && short_file && kv.used == 256 && same_prefix(kv, original, 256),
              "KV snapshot mismatch and short file leave the cache unchanged");
        check(freaky_kv_resize(&engine, 256, FREAKY_KV_F16) == 256 && kv.used == 0 && kv.quant == FREAKY_KV_F16,
              "KV resize clears on quantization change");

        uint8_t cancel = 1;
        FreakyGenParams params{};
        params.cancel_flag = &cancel;
        FreakyGenStats stats{};
        int32_t token = 3;
        const bool cancelled = freaky_generate_ar(&engine, &token, 1, 0, &params, nullptr, nullptr, &stats) == 0 &&
                               stats.stop_reason == FREAKY_STOP_ABORTED && stats.kv_used_tokens == 0 &&
                               stats.kv_capacity_tokens == 256 && !*freaky_last_error();
        token = ar.vocab_size;
        const bool invalid_token = freaky_generate_ar(&engine, &token, 1, 0, &params, nullptr, nullptr, &stats) == -1 &&
                                   std::strstr(freaky_last_error(), "token ID out of range");
        const std::array<int32_t, 256> too_long{};
        const bool oversized = freaky_generate_ar(&engine, too_long.data(), 256, 0, &params, nullptr, nullptr, &stats) == -1 &&
                               std::strcmp(freaky_last_error(), "prompt of 256 tokens does not fit the 256-token context") == 0;
        check(cancelled && invalid_token && oversized && kv.used == 0, "AR prefill cancellation and prompt validation");
    }
    {
        KvCache kv;
        kv.allocate(44, 3000, 8, 128, FREAKY_KV_Q8_0);
        kv.used = 3000;
        std::fill(kv.k_q8.begin(), kv.k_q8.end(), BlockQ8_0{fp32_to_fp16(0.01f), {32, -32}});
        const auto t0 = std::chrono::steady_clock::now();
        const int used = kv.remove_range(1000, 2000, 128, 10000.0f, true);
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0);
        check(used == 2000, "KV remove_range 3000 -> 2000 at Nanbeige dimensions");
        oss << "  KV remove_range elapsed: " << elapsed.count() << " ms\n";
    }

    // 5. RepackedQ4_0x8 and RepackedQ8_0x8 batched GEMM (M=32 and M=12) vs dequantized reference (rel_err < 1e-4)
    {
        for (const auto dims : {std::pair<int, int>{32, 43}, std::pair<int, int>{12, 20}}) {
            const int M = dims.first;
            const int OUT = dims.second; // Full blocks and partial tail.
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
                                   static_cast<double>(Xq[static_cast<size_t>(m) * (IN / 32) + c / 32].d) *
                                   Xq[static_cast<size_t>(m) * (IN / 32) + c / 32].qs[c % 32];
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
                if (l2_rel >= 1e-4f || max_qerr >= 1e-4f) {
                    fails++;
                    oss << "FAIL RepackedQ4_0x8 GEMM (M=" << M << ", OUT=" << OUT << ") l2_rel=" << l2_rel << " exact_err=" << max_qerr << "\n";
                } else {
                    oss << "PASS RepackedQ4_0x8 GEMM (M=" << M << ", OUT=" << OUT << ", rel_err=" << l2_rel << ", exact_err=" << max_qerr << ")\n";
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
                                   static_cast<double>(Xq[static_cast<size_t>(m) * (IN / 32) + c / 32].d) *
                                   Xq[static_cast<size_t>(m) * (IN / 32) + c / 32].qs[c % 32];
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
                if (l2_rel >= 1e-4f || max_qerr >= 1e-4f) {
                    fails++;
                    oss << "FAIL RepackedQ8_0x8 GEMM (M=" << M << ", OUT=" << OUT << ") l2_rel=" << l2_rel << " exact_err=" << max_qerr << "\n";
                } else {
                    oss << "PASS RepackedQ8_0x8 GEMM (M=" << M << ", OUT=" << OUT << ", rel_err=" << l2_rel << ", exact_err=" << max_qerr << ")\n";
                }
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

    copy_err(oss.str().c_str(), report_buf, report_buf_len);
    if (fails != 0) record_error("One or more engine self-tests failed");
    return fails;
} catch (...) {
    record_exception(report_buf, report_buf_len);
    return -1;
}

} // extern "C"
