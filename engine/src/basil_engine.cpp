#include "basil_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace freaky {

namespace {

inline uint64_t xorshift64(uint64_t& s) {
    if (s == 0) s = 0xD1B54A32D192ED03ULL;
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
}

inline float rng_uniform(uint64_t& s) {
    return static_cast<float>((xorshift64(s) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

// Box-Muller Gaussian N(0, 1)
inline float rng_normal(uint64_t& s) {
    float u1 = std::max(1e-7f, rng_uniform(s));
    float u2 = rng_uniform(s);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

inline void split_range(int total, int tid, int nthr, int& b0, int& b1) {
    b0 = (total * tid) / nthr;
    b1 = (total * (tid + 1)) / nthr;
}

inline void split_rows_aligned(int rows, int align, int tid, int nthr, int& r0, int& r1) {
    const int n_blk = (rows + align - 1) / align;
    r0 = ((n_blk * tid) / nthr) * align;
    r1 = ((n_blk * (tid + 1)) / nthr) * align;
}

#if defined(__AVX2__)
inline float basil_hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
#endif

inline void vec_axpy_f32(float* dst, float a, const float* x, int n) {
    int i = 0;
#if defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(a);
    for (; i + 8 <= n; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, vx, vd));
    }
#endif
    for (; i < n; ++i) dst[i] += a * x[i];
}

inline void vec_add_inplace_f32(float* dst, const float* x, int n) {
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(x + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += x[i];
}

inline void vec_modulate_f32(float* dst, const float* src, const float* scale, const float* shift, int n) {
    int i = 0;
#if defined(__AVX2__)
    const __m256 vone = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(src + i);
        __m256 vs = _mm256_add_ps(vone, _mm256_loadu_ps(scale + i));
        __m256 vb = _mm256_loadu_ps(shift + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vx, vs, vb));
    }
#endif
    for (; i < n; ++i) dst[i] = src[i] * (1.0f + scale[i]) + shift[i];
}

inline void vec_gated_residual_f32(float* dst, const float* gate, const float* src, int n) {
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vg, vs, vd));
    }
#endif
    for (; i < n; ++i) dst[i] += gate[i] * src[i];
}

inline void vec_diag_write_f32(float* hs, const float* alpha, const float* delta, const float* ps, int n) {
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m256 vh = _mm256_loadu_ps(hs + i);
        __m256 va = _mm256_loadu_ps(alpha + i);
        __m256 vd = _mm256_loadu_ps(delta + i);
        __m256 vp = _mm256_loadu_ps(ps + i);
        _mm256_storeu_ps(hs + i, _mm256_fmadd_ps(vd, vp, _mm256_mul_ps(va, vh)));
    }
#endif
    for (; i < n; ++i) hs[i] = alpha[i] * hs[i] + delta[i] * ps[i];
}

inline float softplus(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

struct SafeTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

// Minimal, zero-dependency parser for safetensors JSON header
bool parse_safetensors_header(
    const uint8_t* data,
    size_t file_size,
    uint64_t& data_start,
    std::unordered_map<std::string, SafeTensorEntry>& entries,
    std::string& err
) {
    if (file_size < 16) { err = "Safetensors file too small"; return false; }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, data, 8);
    if (hdr_len == 0 || 8 + hdr_len > file_size) {
        err = "Invalid safetensors header length";
        return false;
    }
    data_start = 8 + hdr_len;
    std::string json(reinterpret_cast<const char*>(data + 8), static_cast<size_t>(hdr_len));

    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t')) ++pos;
    };
    auto parse_str = [&](std::string& out) -> bool {
        skip_ws();
        if (pos >= json.size() || json[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < json.size() && json[pos] != '"') {
            if (json[pos] == '\\' && pos + 1 < json.size()) { ++pos; out.push_back(json[pos++]); }
            else out.push_back(json[pos++]);
        }
        if (pos >= json.size()) return false;
        ++pos;
        return true;
    };
    auto parse_uint = [&](uint64_t& out) -> bool {
        skip_ws();
        if (pos >= json.size() || (json[pos] < '0' || json[pos] > '9')) return false;
        out = 0;
        while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
            out = out * 10 + static_cast<uint64_t>(json[pos++] - '0');
        }
        return true;
    };
    std::function<bool()> skip_val = [&]() -> bool {
        skip_ws();
        if (pos >= json.size()) return false;
        char c = json[pos];
        if (c == '"') { std::string tmp; return parse_str(tmp); }
        if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < json.size() && json[pos] == '}') { ++pos; return true; }
            while (pos < json.size()) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws(); if (pos >= json.size() || json[pos] != ':') return false; ++pos;
                if (!skip_val()) return false;
                skip_ws();
                if (pos < json.size() && json[pos] == ',') { ++pos; continue; }
                if (pos < json.size() && json[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < json.size() && json[pos] == ']') { ++pos; return true; }
            while (pos < json.size()) {
                if (!skip_val()) return false;
                skip_ws();
                if (pos < json.size() && json[pos] == ',') { ++pos; continue; }
                if (pos < json.size() && json[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        while (pos < json.size() && json[pos] != ',' && json[pos] != '}' && json[pos] != ']') ++pos;
        return true;
    };

    skip_ws();
    if (pos >= json.size() || json[pos] != '{') { err = "Malformed safetensors JSON"; return false; }
    ++pos;
    while (pos < json.size()) {
        skip_ws();
        if (pos < json.size() && json[pos] == '}') break;
        std::string key;
        if (!parse_str(key)) { err = "Expected key in safetensors header"; return false; }
        skip_ws(); if (pos >= json.size() || json[pos] != ':') return false; ++pos;

        if (key == "__metadata__") {
            if (!skip_val()) return false;
        } else {
            skip_ws(); if (pos >= json.size() || json[pos] != '{') return false; ++pos;
            SafeTensorEntry e;
            while (pos < json.size()) {
                skip_ws();
                if (json[pos] == '}') { ++pos; break; }
                std::string fk;
                if (!parse_str(fk)) return false;
                skip_ws(); if (pos >= json.size() || json[pos] != ':') return false; ++pos;
                if (fk == "dtype") {
                    if (!parse_str(e.dtype)) return false;
                } else if (fk == "shape") {
                    skip_ws(); if (json[pos] != '[') return false; ++pos;
                    while (pos < json.size()) {
                        skip_ws();
                        if (json[pos] == ']') { ++pos; break; }
                        uint64_t d = 0; if (!parse_uint(d)) return false;
                        e.shape.push_back(static_cast<int64_t>(d));
                        skip_ws(); if (pos < json.size() && json[pos] == ',') ++pos;
                    }
                } else if (fk == "data_offsets") {
                    skip_ws(); if (json[pos] != '[') return false; ++pos;
                    if (!parse_uint(e.off_begin)) return false;
                    skip_ws(); if (json[pos] != ',') return false; ++pos;
                    if (!parse_uint(e.off_end)) return false;
                    skip_ws(); if (json[pos] != ']') return false; ++pos;
                } else {
                    if (!skip_val()) return false;
                }
                skip_ws(); if (pos < json.size() && json[pos] == ',') ++pos;
            }
            entries[key] = std::move(e);
        }
        skip_ws(); if (pos < json.size() && json[pos] == ',') ++pos;
    }
    const uint64_t payload_size = static_cast<uint64_t>(file_size) - data_start;
    for (const auto& kv : entries) {
        const auto& e = kv.second;
        if (e.off_begin > e.off_end || e.off_end > payload_size) {
            err = "Safetensors data_offsets out of bounds for " + kv.first;
            return false;
        }
        size_t elem_sz = (e.dtype == "F32") ? 4 : ((e.dtype == "BF16" || e.dtype == "F16") ? 2 : 0);
        if (elem_sz == 0) {
            err = "Unsupported safetensors dtype '" + e.dtype + "' for " + kv.first;
            return false;
        }
        uint64_t n = 1;
        for (int64_t d : e.shape) {
            if (d < 0 || static_cast<uint64_t>(d) > (UINT64_MAX / std::max<uint64_t>(1, n))) {
                err = "Invalid tensor shape in safetensors for " + kv.first;
                return false;
            }
            n *= static_cast<uint64_t>(d);
        }
        if (n * elem_sz > (e.off_end - e.off_begin)) {
            err = "Truncated tensor data in safetensors for " + kv.first;
            return false;
        }
    }
    return true;
}

// Parse simple integer/float fields from config.json
int parse_json_int(const std::string& text, const std::string& key, int def) {
    std::string needle = "\"" + key + "\"";
    auto p = text.find(needle);
    if (p == std::string::npos) return def;
    p = text.find(':', p + needle.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
    try { return std::stoi(text.substr(p)); } catch (...) { return def; }
}

float parse_json_float(const std::string& text, const std::string& key, float def) {
    std::string needle = "\"" + key + "\"";
    auto p = text.find(needle);
    if (p == std::string::npos) return def;
    p = text.find(':', p + needle.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
    try { return std::stof(text.substr(p)); } catch (...) { return def; }
}

// FCQ binary cache header
#pragma pack(push, 1)
struct FcqHeader {
    char magic[4]; // "FCQ1"
    uint32_t version;
    uint64_t src_file_size;
    uint32_t quant_mode;
    uint32_t n_tensors;
};
struct FcqTensorDesc {
    char name[96];
    uint32_t type;
    int32_t rows;
    int32_t cols;
    uint64_t offset;
    uint64_t nbytes;
};
#pragma pack(pop)

void read_st_as_f32(const uint8_t* base, const SafeTensorEntry& e, std::vector<float>& out) {
    size_t n = 1;
    for (int64_t d : e.shape) n *= static_cast<size_t>(d);
    out.resize(n);
    const uint8_t* ptr = base + e.off_begin;
    if (e.dtype == "F32") {
        std::memcpy(out.data(), ptr, n * sizeof(float));
    } else if (e.dtype == "BF16") {
        const auto* p = reinterpret_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(p[i]);
    } else if (e.dtype == "F16") {
        const auto* p = reinterpret_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(p[i]);
    }
}

bool should_quantize_basil_tensor(const std::string& name, GgmlType& target, FreakyBasilQuant qmode) {
    if (qmode == FREAKY_BASIL_BF16) return false;
    // Keep embeddings & output head at Q8_0 for crisp math/code fidelity even when backbone is Q4_0!
    if (name == "backbone.tok_embeddings.embedding" || name == "backbone.output.weight") {
        target = GGML_TYPE_Q8_0;
        return true;
    }
    if (name.find(".attn_qkv.weight") != std::string::npos ||
        name.find(".attn_out.weight") != std::string::npos ||
        name.find(".mlp.0.weight") != std::string::npos ||
        name.find(".mlp.2.weight") != std::string::npos ||
        name == "backbone.loop_write.proj.weight") {
        target = (qmode == FREAKY_BASIL_Q4_0) ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
        return true;
    }
    return false;
}

} // namespace

bool MappedBlob::map_file(const std::string& path, std::string& err) {
    close();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "Failed to open file: " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { err = "Empty file: " + path; close(); return false; }
    size = static_cast<size_t>(st.st_size);
    ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) { ptr = nullptr; err = "mmap failed: " + path; close(); return false; }
#ifdef MADV_HUGEPAGE
    (void)madvise(ptr, size, MADV_HUGEPAGE);
#endif
    return true;
}

void MappedBlob::close() {
    if (ptr && ptr != MAP_FAILED) munmap(ptr, size);
    ptr = nullptr;
    size = 0;
    if (fd >= 0) { ::close(fd); fd = -1; }
}

// ============================================================================
// Fast On-Device .fcq Quantizer (BF16 safetensors -> Q4_0 / Q8_0 Zen 3 Cache)
// ============================================================================

bool BasilEngine::build_fcq_cache(
    const std::string& safetensors_path,
    const std::string& fcq_path,
    FreakyBasilQuant quant,
    FreakyProgressCallback progress_cb,
    void* progress_ud,
    std::string& err
) {
    MappedBlob src;
    if (!src.map_file(safetensors_path, err)) return false;

    uint64_t data_start = 0;
    std::unordered_map<std::string, SafeTensorEntry> entries;
    if (!parse_safetensors_header(static_cast<const uint8_t*>(src.ptr), src.size, data_start, entries, err)) {
        return false;
    }
    const uint8_t* data_base = static_cast<const uint8_t*>(src.ptr) + data_start;

    std::vector<std::string> names;
    names.reserve(entries.size());
    for (const auto& kv : entries) names.push_back(kv.first);
    std::sort(names.begin(), names.end());

    std::vector<FcqTensorDesc> descs;
    descs.reserve(names.size());
    std::vector<std::vector<uint8_t>> blobs;
    blobs.reserve(names.size());

    const int n_threads = get_engine_threads();
    for (size_t idx = 0; idx < names.size(); ++idx) {
        const std::string& name = names[idx];
        const auto& e = entries.at(name);
        if (progress_cb) {
            progress_cb(static_cast<float>(idx) / static_cast<float>(names.size()), "Quantizing Basil-1B to FCQ", progress_ud);
        }

        FcqTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        if (e.shape.size() == 2) {
            d.rows = static_cast<int32_t>(e.shape[0]);
            d.cols = static_cast<int32_t>(e.shape[1]);
        } else {
            d.rows = 1;
            d.cols = static_cast<int32_t>(e.shape.empty() ? 0 : e.shape[0]);
        }

        GgmlType qt = GGML_TYPE_F32;
        std::vector<uint8_t> out_blob;

        if (e.shape.size() == 2 && (d.cols % 32 == 0) && should_quantize_basil_tensor(name, qt, quant)) {
            d.type = qt;
            const size_t row_bytes = ggml_row_bytes(qt, static_cast<size_t>(d.cols));
            out_blob.resize(static_cast<size_t>(d.rows) * row_bytes);

#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
            for (int r = 0; r < d.rows; ++r) {
                std::vector<float> row_f32(static_cast<size_t>(d.cols));
                const uint8_t* rsrc = data_base + e.off_begin + static_cast<size_t>(r) * static_cast<size_t>(d.cols) * (e.dtype == "F32" ? 4 : 2);
                if (e.dtype == "BF16") {
                    const auto* p = reinterpret_cast<const uint16_t*>(rsrc);
                    for (int c = 0; c < d.cols; ++c) row_f32[c] = bf16_to_fp32(p[c]);
                } else if (e.dtype == "F16") {
                    const auto* p = reinterpret_cast<const uint16_t*>(rsrc);
                    for (int c = 0; c < d.cols; ++c) row_f32[c] = fp16_to_fp32(p[c]);
                } else {
                    std::memcpy(row_f32.data(), rsrc, static_cast<size_t>(d.cols) * sizeof(float));
                }
                uint8_t* rdst = out_blob.data() + static_cast<size_t>(r) * row_bytes;
                if (qt == GGML_TYPE_Q4_0) {
                    quantize_row_q4_0(row_f32.data(), reinterpret_cast<BlockQ4_0*>(rdst), d.cols);
                } else {
                    quantize_row_q8_0(row_f32.data(), reinterpret_cast<BlockQ8_0*>(rdst), d.cols);
                }
            }
        } else {
            // Store small tensors / norms / biases / adaLN as F32 for exact precision
            d.type = GGML_TYPE_F32;
            std::vector<float> f32;
            read_st_as_f32(data_base, e, f32);
            out_blob.resize(f32.size() * sizeof(float));
            std::memcpy(out_blob.data(), f32.data(), out_blob.size());
        }

        d.nbytes = out_blob.size();
        descs.push_back(d);
        blobs.push_back(std::move(out_blob));
    }

    const std::string tmp_path = fcq_path + ".tmp";
    std::ofstream fout(tmp_path, std::ios::binary);
    if (!fout) { err = "Failed to create FCQ cache file: " + tmp_path; return false; }

    FcqHeader hdr{};
    std::memcpy(hdr.magic, "FCQ1", 4);
    hdr.version = 1;
    hdr.src_file_size = src.size;
    hdr.quant_mode = static_cast<uint32_t>(quant);
    hdr.n_tensors = static_cast<uint32_t>(descs.size());

    size_t cur_off = sizeof(FcqHeader) + descs.size() * sizeof(FcqTensorDesc);
    cur_off = (cur_off + 31) & ~size_t(31);
    for (auto& d : descs) {
        d.offset = cur_off;
        cur_off = (cur_off + d.nbytes + 31) & ~size_t(31);
    }

    fout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    fout.write(reinterpret_cast<const char*>(descs.data()), static_cast<std::streamsize>(descs.size() * sizeof(FcqTensorDesc)));

    size_t written = sizeof(hdr) + descs.size() * sizeof(FcqTensorDesc);
    char zeros[32] = {0};
    for (size_t i = 0; i < descs.size(); ++i) {
        if (descs[i].offset > written) {
            fout.write(zeros, static_cast<std::streamsize>(descs[i].offset - written));
            written = descs[i].offset;
        }
        fout.write(reinterpret_cast<const char*>(blobs[i].data()), static_cast<std::streamsize>(blobs[i].size()));
        written += blobs[i].size();
    }
    fout.flush();
    if (!fout.good()) { err = "Write error saving FCQ cache"; return false; }
    fout.close();

    if (std::rename(tmp_path.c_str(), fcq_path.c_str()) != 0) {
        err = "Failed to rename FCQ cache into place";
        return false;
    }
    if (progress_cb) progress_cb(1.0f, "FCQ cache ready", progress_ud);
    return true;
}

bool BasilEngine::load_from_fcq(const std::string& fcq_path, uint64_t expected_src_size, std::string& err) {
    if (!weights_blob.map_file(fcq_path, err)) return false;
    if (weights_blob.size < sizeof(FcqHeader)) { err = "Truncated FCQ"; return false; }

    const auto* base = static_cast<const uint8_t*>(weights_blob.ptr);
    FcqHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    if (std::memcmp(hdr.magic, "FCQ1", 4) != 0 || hdr.version != 1 || hdr.n_tensors > 4096) {
        err = "Invalid FCQ magic/version/tensor count";
        return false;
    }
    if (expected_src_size > 0 && hdr.src_file_size != expected_src_size) {
        err = "Stale FCQ cache";
        return false;
    }
    const size_t table_bytes = static_cast<size_t>(hdr.n_tensors) * sizeof(FcqTensorDesc);
    if (sizeof(FcqHeader) + table_bytes > weights_blob.size) {
        err = "Truncated FCQ tensor table";
        return false;
    }

    std::unordered_map<std::string, FcqTensorDesc> map;
    const auto* darr = reinterpret_cast<const FcqTensorDesc*>(base + sizeof(FcqHeader));
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        if (darr[i].offset > weights_blob.size || darr[i].nbytes > weights_blob.size - darr[i].offset) {
            err = "FCQ tensor offset out of bounds";
            return false;
        }
        size_t nlen = strnlen(darr[i].name, sizeof(darr[i].name));
        map[std::string(darr[i].name, nlen)] = darr[i];
    }

    auto bind_w = [&](const std::string& name, BasilWeight& w) -> bool {
        auto it = map.find(name);
        if (it == map.end()) { err = "Missing FCQ tensor: " + name; return false; }
        w.data = base + it->second.offset;
        w.type = static_cast<GgmlType>(it->second.type);
        w.rows = it->second.rows;
        w.cols = it->second.cols;
        return true;
    };
    auto load_f = [&](const std::string& name, std::vector<float>& dst) -> bool {
        auto it = map.find(name);
        if (it == map.end()) { err = "Missing FCQ f32 tensor: " + name; return false; }
        size_t n = static_cast<size_t>(it->second.rows) * static_cast<size_t>(it->second.cols);
        dst.resize(n);
        dequantize_row(base + it->second.offset, static_cast<GgmlType>(it->second.type), dst.data(), static_cast<int>(n));
        return true;
    };

    if (!bind_w("backbone.tok_embeddings.embedding", tok_embeddings)) return false;
    if (!bind_w("backbone.output.weight", output_weight)) return false;
    if (!bind_w("backbone.loop_write.proj.weight", loop_write_proj)) return false;

    if (!load_f("backbone.rotary_emb.inv_freq", inv_freq)) return false;
    if (!load_f("backbone.sigma_map.mlp.0.weight", sigma_w0)) return false;
    if (!load_f("backbone.sigma_map.mlp.0.bias", sigma_b0)) return false;
    if (!load_f("backbone.sigma_map.mlp.2.weight", sigma_w2)) return false;
    if (!load_f("backbone.sigma_map.mlp.2.bias", sigma_b2)) return false;

    std::vector<float> gate_v, log_rate_v;
    if (!load_f("backbone.loop_write.gate", gate_v)) return false;
    if (!load_f("backbone.loop_write.log_rate", log_rate_v)) return false;
    if (static_cast<int>(gate_v.size()) < dim || static_cast<int>(log_rate_v.size()) < dim) {
        err = "Invalid loop_write gate/log_rate length";
        return false;
    }
    loop_delta.resize(dim);
    loop_alpha.resize(dim);
    for (int d = 0; d < dim; ++d) {
        float dl = softplus(gate_v[d]);
        loop_delta[d] = dl;
        loop_alpha[d] = std::exp(-dl * std::exp(log_rate_v[d]));
    }

    if (loophole) {
        if (!load_f("backbone.loophole_norm.weight", loophole_norm)) return false;
    }
    if (!load_f("backbone.norm.norm_final.weight", final_norm_w)) return false;
    if (!load_f("backbone.norm.adaLN_modulation.weight", final_adaln_w)) return false;
    if (!load_f("backbone.norm.adaLN_modulation.bias", final_adaln_b)) return false;

    layers.resize(static_cast<size_t>(n_layers));
    for (int i = 0; i < n_layers; ++i) {
        std::string p = "backbone.layers." + std::to_string(i) + ".";
        auto& L = layers[i];
        if (!load_f(p + "norm1.weight", L.norm1)) return false;
        if (!load_f(p + "norm2.weight", L.norm2)) return false;
        if (!bind_w(p + "attn_qkv.weight", L.attn_qkv)) return false;
        if (!bind_w(p + "attn_out.weight", L.attn_out)) return false;
        if (!bind_w(p + "mlp.0.weight", L.mlp0)) return false;
        if (!load_f(p + "mlp.0.bias", L.mlp0_bias)) return false;
        if (!bind_w(p + "mlp.2.weight", L.mlp2)) return false;
        if (!load_f(p + "mlp.2.bias", L.mlp2_bias)) return false;
        if (!load_f(p + "adaLN_modulation.weight", L.adaln_w)) return false;
        if (!load_f(p + "adaLN_modulation.bias", L.adaln_b)) return false;
    }
    return true;
}

bool BasilEngine::load_from_safetensors(const std::string& st_path, std::string& err) {
    if (!weights_blob.map_file(st_path, err)) return false;
    uint64_t data_start = 0;
    std::unordered_map<std::string, SafeTensorEntry> map;
    if (!parse_safetensors_header(static_cast<const uint8_t*>(weights_blob.ptr), weights_blob.size, data_start, map, err)) {
        return false;
    }
    const uint8_t* base = static_cast<const uint8_t*>(weights_blob.ptr) + data_start;

    auto bind_w = [&](const std::string& name, BasilWeight& w) -> bool {
        auto it = map.find(name);
        if (it == map.end() || it->second.shape.size() < 2) { err = "Missing or non-2D safetensors tensor: " + name; return false; }
        w.data = base + it->second.off_begin;
        w.type = (it->second.dtype == "F32") ? GGML_TYPE_F32 : (it->second.dtype == "F16" ? GGML_TYPE_F16 : GGML_TYPE_BF16);
        w.rows = static_cast<int>(it->second.shape[0]);
        w.cols = static_cast<int>(it->second.shape[1]);
        return true;
    };
    auto load_f = [&](const std::string& name, std::vector<float>& dst) -> bool {
        auto it = map.find(name);
        if (it == map.end()) { err = "Missing safetensors tensor: " + name; return false; }
        read_st_as_f32(base, it->second, dst);
        return true;
    };

    if (!bind_w("backbone.tok_embeddings.embedding", tok_embeddings)) return false;
    if (!bind_w("backbone.output.weight", output_weight)) return false;
    if (!bind_w("backbone.loop_write.proj.weight", loop_write_proj)) return false;
    if (!load_f("backbone.rotary_emb.inv_freq", inv_freq)) return false;
    if (!load_f("backbone.sigma_map.mlp.0.weight", sigma_w0)) return false;
    if (!load_f("backbone.sigma_map.mlp.0.bias", sigma_b0)) return false;
    if (!load_f("backbone.sigma_map.mlp.2.weight", sigma_w2)) return false;
    if (!load_f("backbone.sigma_map.mlp.2.bias", sigma_b2)) return false;

    std::vector<float> gate_v, log_rate_v;
    if (!load_f("backbone.loop_write.gate", gate_v)) return false;
    if (!load_f("backbone.loop_write.log_rate", log_rate_v)) return false;
    if (static_cast<int>(gate_v.size()) < dim || static_cast<int>(log_rate_v.size()) < dim) {
        err = "Invalid loop_write gate/log_rate length";
        return false;
    }
    loop_delta.resize(dim);
    loop_alpha.resize(dim);
    for (int d = 0; d < dim; ++d) {
        float dl = softplus(gate_v[d]);
        loop_delta[d] = dl;
        loop_alpha[d] = std::exp(-dl * std::exp(log_rate_v[d]));
    }
    if (loophole && !load_f("backbone.loophole_norm.weight", loophole_norm)) return false;
    if (!load_f("backbone.norm.norm_final.weight", final_norm_w)) return false;
    if (!load_f("backbone.norm.adaLN_modulation.weight", final_adaln_w)) return false;
    if (!load_f("backbone.norm.adaLN_modulation.bias", final_adaln_b)) return false;

    layers.resize(static_cast<size_t>(n_layers));
    for (int i = 0; i < n_layers; ++i) {
        std::string p = "backbone.layers." + std::to_string(i) + ".";
        auto& L = layers[i];
        if (!load_f(p + "norm1.weight", L.norm1)) return false;
        if (!load_f(p + "norm2.weight", L.norm2)) return false;
        if (!bind_w(p + "attn_qkv.weight", L.attn_qkv)) return false;
        if (!bind_w(p + "attn_out.weight", L.attn_out)) return false;
        if (!bind_w(p + "mlp.0.weight", L.mlp0)) return false;
        if (!load_f(p + "mlp.0.bias", L.mlp0_bias)) return false;
        if (!bind_w(p + "mlp.2.weight", L.mlp2)) return false;
        if (!load_f(p + "mlp.2.bias", L.mlp2_bias)) return false;
        if (!load_f(p + "adaLN_modulation.weight", L.adaln_w)) return false;
        if (!load_f(p + "adaLN_modulation.bias", L.adaln_b)) return false;
    }
    return true;
}

bool BasilEngine::load(
    const std::string& model_dir,
    int n_ctx,
    FreakyBasilQuant quant,
    FreakyProgressCallback progress_cb,
    void* progress_ud,
    std::string& err
) {
    // Parse config.json
    std::string cfg_path = model_dir + "/config.json";
    std::ifstream cf(cfg_path);
    if (!cf) { err = "Missing Basil config.json in " + model_dir; return false; }
    std::stringstream ss;
    ss << cf.rdbuf();
    std::string cfg = ss.str();

    vocab_size   = parse_json_int(cfg, "vocab_size", 65536);
    dim          = parse_json_int(cfg, "dim", 2048);
    n_layers     = parse_json_int(cfg, "n_layers", 14);
    n_heads      = parse_json_int(cfg, "n_heads", 32);
    cond_dim     = parse_json_int(cfg, "cond_dim", 128);
    mlp_dim      = dim * parse_json_int(cfg, "mlp_ratio", 4);
    block_size   = parse_json_int(cfg, "block_size", 32);
    max_seq_len  = parse_json_int(cfg, "max_seq_len", 16384);
    pad_token_id = parse_json_int(cfg, "pad_token_id", 1);
    rotary_base  = parse_json_float(cfg, "rotary_base", 500000.0f);
    noise_eps    = parse_json_float(cfg, "noise_eps", 1e-3f);
    default_loops = parse_json_int(cfg, "loop_inference_loops", 4);
    loophole     = (cfg.find("\"loophole\": false") == std::string::npos);

    if (vocab_size <= 0 || dim <= 0 || (dim % 32) != 0 || n_layers <= 0 || n_heads <= 0 ||
        (dim % n_heads) != 0 || cond_dim <= 0 || cond_dim > 128 || block_size <= 0 ||
        default_loops < 1 || default_loops > 8 || loop_end > n_layers) {
        err = "Invalid Basil-1B config.json dimensions";
        return false;
    }
    head_dim = dim / n_heads;

    std::string st_path = model_dir + "/model.safetensors";
    struct stat st{};
    uint64_t src_size = (stat(st_path.c_str(), &st) == 0) ? static_cast<uint64_t>(st.st_size) : 0;

    bool ok = false;
    const char* qlabel = "BF16";
    if (quant == FREAKY_BASIL_BF16) {
        ok = load_from_safetensors(st_path, err);
    } else {
        qlabel = (quant == FREAKY_BASIL_Q4_0) ? "FCQ-Q4_0" : "FCQ-Q8_0";
        std::string fcq_path = model_dir + (quant == FREAKY_BASIL_Q4_0 ? "/freaky_basil_q4_0.fcq" : "/freaky_basil_q8_0.fcq");
        std::string cache_err;
        if (load_from_fcq(fcq_path, src_size, cache_err)) {
            ok = true;
        } else {
            if (src_size == 0) {
                err = "Neither FCQ cache nor model.safetensors found in " + model_dir;
                return false;
            }
            if (!build_fcq_cache(st_path, fcq_path, quant, progress_cb, progress_ud, err)) {
                return false;
            }
            ok = load_from_fcq(fcq_path, src_size, err);
        }
    }
    if (!ok) return false;
    if (static_cast<int>(inv_freq.size()) < head_dim / 2) {
        err = "Invalid rotary_emb.inv_freq length";
        return false;
    }

    int active_ctx = (n_ctx > 0) ? std::min(n_ctx, max_seq_len) : std::min(4096, max_seq_len);
    active_ctx = (active_ctx / block_size) * block_size;
    if (active_ctx < 256) active_ctx = 256;

    const int n_logical = (n_layers - (loop_end - loop_start)) + (loop_end - loop_start) * default_loops;
    x0_kv.allocate(n_logical, active_ctx, n_heads, head_dim, FREAKY_KV_Q8_0);

    repack_weights();
    build_rope_table(active_ctx);
    ensure_workspace(block_size, get_engine_threads(), active_ctx);

    std::memset(&info, 0, sizeof(info));
    info.arch = FREAKY_ARCH_BASIL_DUODIT;
    std::snprintf(info.arch_name, sizeof(info.arch_name), "basil_duodit");
    std::string mname = (cfg.find("basil-1b-tsd") != std::string::npos) ? "Basil-1B-TSD" : "Basil-1B";
    std::snprintf(info.model_name, sizeof(info.model_name), "%s", mname.c_str());
    std::snprintf(info.quant_label, sizeof(info.quant_label), "%s", qlabel);
    info.vocab_size = vocab_size;
    info.hidden_size = dim;
    info.n_layers = n_layers;
    info.n_logical_layers = n_logical;
    info.n_loops = default_loops;
    info.n_heads = n_heads;
    info.n_kv_heads = n_heads;
    info.head_dim = head_dim;
    info.max_context = max_seq_len;
    info.active_context = active_ctx;
    info.block_size = block_size;
    info.bos_token_id = 2; // <|im_start|>
    info.eos_token_id = 3; // <|im_end|>
    info.pad_token_id = pad_token_id;
    info.kv_quant = FREAKY_KV_Q8_0;
    info.weights_bytes = weights_blob.size;
    info.kv_cache_bytes = x0_kv.bytes();
    info.is_diffusion = 1;
    info.supports_thinking = 1;
    return true;
}

// ============================================================================
// Exact DuoDiT Math (TimestepEmbedder, Rotary, DDiTBlock, DiagonalWrite, Loophole)
// ============================================================================

void BasilEngine::compute_sigma_cond(float sigma, float* out_cond) const {
    float feat[256];
    constexpr int half = 128;
    const float log_max = std::log(10000.0f);
    for (int i = 0; i < half; ++i) {
        float freq = std::exp(-log_max * static_cast<float>(i) / static_cast<float>(half));
        float arg = sigma * freq;
        feat[i]        = std::cos(arg);
        feat[i + half] = std::sin(arg);
    }
    float h[128];
    for (int r = 0; r < cond_dim; ++r) {
        float v = vec_dot_f32_f32(sigma_w0.data() + static_cast<size_t>(r) * 256, feat, 256) + sigma_b0[r];
        h[r] = v / (1.0f + std::exp(-v)); // SiLU
    }
    for (int r = 0; r < cond_dim; ++r) {
        float v = vec_dot_f32_f32(sigma_w2.data() + static_cast<size_t>(r) * cond_dim, h, cond_dim) + sigma_b2[r];
        // DiTBackbone::forward applies F.silu(cond) to produce base_cond
        out_cond[r] = v / (1.0f + std::exp(-v));
    }
}

void BasilEngine::repack_weights() {
    auto try_repack = [](BasilWeight& w) {
        w.repacked.data.reset();
        w.repacked.nbytes = 0;
        if (!w.data || w.rows <= 0 || w.cols <= 0 || (w.cols % 32) != 0) return;
        if (w.type == GGML_TYPE_Q4_0) {
            repack_q4_0_8x(w.data, w.rows, w.cols, w.repacked);
        } else if (w.type == GGML_TYPE_Q8_0) {
            repack_q8_0_8x(w.data, w.rows, w.cols, w.repacked);
        }
    };

    try_repack(output_weight);
    try_repack(loop_write_proj);
    for (auto& L : layers) {
        try_repack(L.attn_qkv);
        try_repack(L.attn_out);
        try_repack(L.mlp0);
        try_repack(L.mlp2);
    }
}

void BasilEngine::build_rope_table(int max_pos) {
    if (max_pos <= 0) return;
    const int half = head_dim / 2;
    rope_max_pos = max_pos;
    rope_cos.resize(static_cast<size_t>(max_pos) * static_cast<size_t>(half));
    rope_sin.resize(static_cast<size_t>(max_pos) * static_cast<size_t>(half));
    const int n_threads = get_engine_threads();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(n_threads) if(max_pos >= 256)
#endif
    for (int pos = 0; pos < max_pos; ++pos) {
        const float fpos = static_cast<float>(pos);
        float* cr = rope_cos.data() + static_cast<size_t>(pos) * static_cast<size_t>(half);
        float* sr = rope_sin.data() + static_cast<size_t>(pos) * static_cast<size_t>(half);
        for (int i = 0; i < half; ++i) {
            float ang = fpos * inv_freq[i];
            cr[i] = std::cos(ang);
            sr[i] = std::sin(ang);
        }
    }
}

void BasilEngine::ensure_workspace(int seq, int n_threads, int min_rope_pos, int n_nodes) {
    const int need_seq = std::max(seq, block_size);
    const int need_nodes = std::max(1, std::min(n_nodes, kMaxBatchNodes));
    const int nt = std::max(1, n_threads);

    if (min_rope_pos > rope_max_pos) {
        build_rope_table(min_rope_pos);
    }

    if (need_seq > ws_seq_cap) {
        ws_seq_cap = need_seq;
        const size_t s_dim  = static_cast<size_t>(ws_seq_cap) * static_cast<size_t>(dim);
        const size_t s_mlp  = static_cast<size_t>(ws_seq_cap) * static_cast<size_t>(mlp_dim);
        const size_t s_q8   = static_cast<size_t>(ws_seq_cap) * static_cast<size_t>(std::max(dim, mlp_dim) / 32);

        ws_hidden.resize(s_dim);
        ws_proj_v.resize(s_dim);
        ws_norm.resize(s_dim);
        ws_qkv.resize(static_cast<size_t>(ws_seq_cap) * 3 * static_cast<size_t>(dim));
        ws_q.resize(s_dim);
        ws_k.resize(s_dim);
        ws_v.resize(s_dim);
        ws_attn_out.resize(s_dim);
        ws_proj_out.resize(s_dim);
        ws_mlp_mid.resize(s_mlp);
        ws_act_q8.resize(s_q8);
    }

    const size_t need_lmods = static_cast<size_t>(need_nodes) * static_cast<size_t>(n_layers) * 6 * static_cast<size_t>(dim);
    if (ws_layer_mods.size() < need_lmods) ws_layer_mods.resize(need_lmods);
    const size_t need_fmod = static_cast<size_t>(need_nodes) * 2 * static_cast<size_t>(dim);
    if (ws_final_mod.size() < need_fmod) ws_final_mod.resize(need_fmod);

    const size_t one_blk_dim = static_cast<size_t>(block_size) * static_cast<size_t>(dim);
    const size_t need_blk_dim = static_cast<size_t>(need_nodes) * one_blk_dim;
    if (ws_open_hidden.size() < need_blk_dim) ws_open_hidden.resize(need_blk_dim);
    if (ws_latent_cur.size() < one_blk_dim)   ws_latent_cur.resize(one_blk_dim);
    if (ws_latent_next.size() < need_blk_dim) ws_latent_next.resize(need_blk_dim);

    const size_t need_open_logits = static_cast<size_t>(need_nodes) * static_cast<size_t>(block_size) * static_cast<size_t>(vocab_size);
    if (ws_open_logits.size() < need_open_logits) ws_open_logits.resize(need_open_logits);

    const size_t score_stride = static_cast<size_t>(std::max(1, x0_kv.max_ctx + ws_seq_cap));
    const size_t need_scores = static_cast<size_t>(nt) * score_stride;
    if (ws_attn_scores.size() < need_scores) ws_attn_scores.resize(need_scores);

    if (ws_schedule.capacity() < 128) ws_schedule.reserve(128);
    if (ws_open_pos.capacity() < static_cast<size_t>(block_size)) ws_open_pos.reserve(static_cast<size_t>(block_size));
    if (ws_drawn.size() < static_cast<size_t>(block_size))  ws_drawn.resize(static_cast<size_t>(block_size));
    if (ws_scores.size() < static_cast<size_t>(block_size)) ws_scores.resize(static_cast<size_t>(block_size));
    if (ws_ent.size() < static_cast<size_t>(block_size))    ws_ent.resize(static_cast<size_t>(block_size));
    if (ws_penalty_ids.capacity() < 256) ws_penalty_ids.reserve(256);
    if (ws_pen_stamp.size() < static_cast<size_t>(vocab_size)) ws_pen_stamp.assign(static_cast<size_t>(vocab_size), 0);

    if (static_cast<int>(ws_sample_cands.size()) < nt) {
        ws_sample_cands.resize(static_cast<size_t>(nt));
        for (auto& v : ws_sample_cands) {
            if (v.capacity() < 1024) v.reserve(1024);
        }
    }
}

void BasilEngine::run_backbone(
    float* hidden,
    int seq,
    int pos_offset,
    const float* sigmas,
    int n_nodes,
    int n_loops,
    bool collect_kv,
    const float* prev_latent,
    float* out_latent,
    uint64_t& rng_state
) {
    const int n_threads = get_engine_threads();
    ensure_workspace(seq, n_threads, pos_offset + (n_nodes > 1 ? block_size : seq), n_nodes);

    float base_cond[kMaxBatchNodes][128];
    for (int ni = 0; ni < n_nodes; ++ni) compute_sigma_cond(sigmas[ni], base_cond[ni]);

    // Build execution schedule: head [0..loop_start), body n_loops x [loop_start..loop_end), tail [loop_end..n_layers)
    ws_schedule.clear();
    for (int i = 0; i < loop_start; ++i) ws_schedule.emplace_back(i, -1);
    for (int it = 0; it < n_loops; ++it) {
        for (int i = loop_start; i < loop_end; ++i) ws_schedule.emplace_back(i, it);
    }
    for (int i = loop_end; i < n_layers; ++i) ws_schedule.emplace_back(i, -1);
    const int n_steps = static_cast<int>(ws_schedule.size());

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int past_len = x0_kv.used;
    const int half_hd = head_dim / 2;
    const int nb_dim = dim / 32;
    const int nb_mlp = mlp_dim / 32;
    const int six_dim = 6 * dim;
    const int total_mod_rows = n_nodes * n_layers * six_dim;
    const size_t score_stride = static_cast<size_t>(std::max(1, x0_kv.max_ctx + ws_seq_cap));

    const bool do_loophole = (prev_latent != nullptr && loophole && !loophole_norm.empty());
    const bool lw_use_repacked = !loop_write_proj.repacked.empty();
    const bool lw_need_q8 = lw_use_repacked || ggml_is_non_k_quant(loop_write_proj.type);

    // SINGLE persistent OpenMP parallel region across all 29 logical schedule steps + FinalNorm!
#if defined(_OPENMP)
    #pragma omp parallel num_threads(n_threads)
#endif
    {
#if defined(_OPENMP)
        const int tid  = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
#else
        const int tid  = 0;
        const int nthr = 1;
#endif
        int s0, s1, dr0, dr1, qr0, qr1, mr0, mr1, sh0, sh1, mod0, mod1, fm0, fm1;
        split_range(seq, tid, nthr, s0, s1);
        split_rows_aligned(dim, 8, tid, nthr, dr0, dr1);
        split_rows_aligned(3 * dim, 8, tid, nthr, qr0, qr1);
        split_rows_aligned(mlp_dim, 32, tid, nthr, mr0, mr1);
        split_range(seq * n_heads, tid, nthr, sh0, sh1);
        split_range(total_mod_rows, tid, nthr, mod0, mod1);
        split_range(n_nodes * 2 * dim, tid, nthr, fm0, fm1);

        const int dr1_c = std::min(dr1, dim);
        const int qr1_c = std::min(qr1, 3 * dim);
        const int mr1_c = std::min(mr1, mlp_dim);
        float* my_scores = ws_attn_scores.data() + static_cast<size_t>(tid) * score_stride;

        // 0a. Input-side LoopholeNorm: hidden += LayerNorm(prev_latent)
        if (do_loophole) {
            for (int s = s0; s < s1; ++s) {
                float* nb = ws_norm.data() + static_cast<size_t>(s) * dim;
                layer_norm_no_bias(nb, prev_latent + static_cast<size_t>(s % block_size) * dim, loophole_norm.data(), dim, 1e-5f);
                vec_add_inplace_f32(hidden + static_cast<size_t>(s) * dim, nb, dim);
            }
        }

        // 0b. Precompute adaLN modulation ONCE for all n_layers (14) unique physical layers in parallel!
        for (int idx = mod0; idx < mod1; ++idx) {
            const int ni = idx / (n_layers * six_dim);
            const int local = idx % (n_layers * six_dim);
            const int l = local / six_dim;
            const int r = local % six_dim;
            const auto& L = layers[l];
            ws_layer_mods[idx] = vec_dot_f32_f32(L.adaln_w.data() + static_cast<size_t>(r) * cond_dim, base_cond[ni], cond_dim) + L.adaln_b[r];
        }
        if (!collect_kv) {
            for (int idx = fm0; idx < fm1; ++idx) {
                const int ni = idx / (2 * dim);
                const int r = idx % (2 * dim);
                ws_final_mod[idx] = vec_dot_f32_f32(final_adaln_w.data() + static_cast<size_t>(r) * cond_dim, base_cond[ni], cond_dim) + final_adaln_b[r];
            }
        }

#if defined(_OPENMP)
        #pragma omp barrier
#endif

        for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
            const int layer_idx = ws_schedule[step_idx].first;
            const int iter = ws_schedule[step_idx].second;
            const int kv_slot = step_idx;

            // DiagonalWrite at loop entry (layer_idx == loop_start)
            if (iter >= 0 && layer_idx == loop_start) {
                if (iter == 0) {
                    if (lw_need_q8) {
                        for (int s = s0; s < s1; ++s) {
                            quantize_act_q8(hidden + static_cast<size_t>(s) * dim,
                                            ws_act_q8.data() + static_cast<size_t>(s) * nb_dim, dim);
                        }
#if defined(_OPENMP)
                        #pragma omp barrier
#endif
                    }
                    if (dr0 < dim) {
                        if (lw_use_repacked) {
                            matmul_repacked_range(loop_write_proj.repacked, ws_act_q8.data(), nullptr,
                                                  ws_proj_v.data(), seq, dr0, dr1);
                        } else {
                            matmul_batch_rows_range(loop_write_proj.data, loop_write_proj.type, hidden,
                                                    lw_need_q8 ? ws_act_q8.data() : nullptr, nullptr,
                                                    nullptr, ws_proj_v.data(), seq, dim, dim, dr0, dr1_c);
                        }
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif
                    if (loop_state_noise) {
#if defined(_OPENMP)
                        #pragma omp single
#endif
                        {
                            const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
                            const size_t total = static_cast<size_t>(seq) * static_cast<size_t>(dim);
                            for (size_t i = 0; i < total; ++i) {
                                hidden[i] = rng_normal(rng_state) * inv_sqrt_dim;
                            }
                        }
                    }
                }
                for (int s = s0; s < s1; ++s) {
                    vec_diag_write_f32(hidden + static_cast<size_t>(s) * dim,
                                       loop_alpha.data(), loop_delta.data(),
                                       ws_proj_v.data() + static_cast<size_t>(s) * dim, dim);
                }
                // No barrier needed: norm1 reads the exact same [s0, s1) tokens!
            }

            const auto& L = layers[layer_idx];
            const bool qkv_use_repacked = !L.attn_qkv.repacked.empty();
            const bool qkv_need_q8 = qkv_use_repacked || ggml_is_non_k_quant(L.attn_qkv.type);

            // 1. Parallel AVX2 norm1 + adaLN modulate + quantize_act_q8
            for (int s = s0; s < s1; ++s) {
                float* nb = ws_norm.data() + static_cast<size_t>(s) * dim;
                layer_norm_no_bias(nb, hidden + static_cast<size_t>(s) * dim, L.norm1.data(), dim, 1e-5f);
                const float* mod = ws_layer_mods.data() + static_cast<size_t>((n_nodes == 1 ? 0 : s / block_size) * n_layers + layer_idx) * six_dim;
                vec_modulate_f32(nb, nb, mod + dim, mod, dim);
                if (qkv_need_q8) {
                    quantize_act_q8(nb, ws_act_q8.data() + static_cast<size_t>(s) * nb_dim, dim);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            // 2. Parallel repacked QKV projection
            if (qr0 < 3 * dim) {
                if (qkv_use_repacked) {
                    matmul_repacked_range(L.attn_qkv.repacked, ws_act_q8.data(), nullptr,
                                          ws_qkv.data(), seq, qr0, qr1);
                } else {
                    matmul_batch_rows_range(L.attn_qkv.data, L.attn_qkv.type, ws_norm.data(),
                                            qkv_need_q8 ? ws_act_q8.data() : nullptr, nullptr,
                                            nullptr, ws_qkv.data(), seq, 3 * dim, dim, qr0, qr1_c);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            // 3. Parallel Q/K/V split + cached AVX2 RoPE + optional KV store
            for (int s = s0; s < s1; ++s) {
                const float* src = ws_qkv.data() + static_cast<size_t>(s) * 3 * dim;
                float* qs = ws_q.data() + static_cast<size_t>(s) * dim;
                float* ks = ws_k.data() + static_cast<size_t>(s) * dim;
                float* vs = ws_v.data() + static_cast<size_t>(s) * dim;
                std::memcpy(qs, src + 0 * dim, static_cast<size_t>(dim) * sizeof(float));
                std::memcpy(ks, src + 1 * dim, static_cast<size_t>(dim) * sizeof(float));
                std::memcpy(vs, src + 2 * dim, static_cast<size_t>(dim) * sizeof(float));

                const int pos = pos_offset + (n_nodes == 1 ? s : s % block_size);
                const float* cos_r = rope_cos.data() + static_cast<size_t>(pos) * half_hd;
                const float* sin_r = rope_sin.data() + static_cast<size_t>(pos) * half_hd;
                apply_rope_cached(qs, n_heads, head_dim, head_dim, cos_r, sin_r, false);
                apply_rope_cached(ks, n_heads, head_dim, head_dim, cos_r, sin_r, false);

                if (collect_kv) {
                    x0_kv.store(kv_slot, pos, ks, vs);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            // 4. Parallel 2-pass fast-exp AVX2 attention over [0..past_len) + [0..seq)
            for (int sh = sh0; sh < sh1; ++sh) {
                const int s = sh / n_heads;
                const int h = sh - s * n_heads;
                const float* qh = ws_q.data() + static_cast<size_t>(sh) * head_dim;
                float* oh = ws_attn_out.data() + static_cast<size_t>(sh) * head_dim;

                const int q_block = (pos_offset + s) / block_size;
                const int max_t_pos = (q_block + 1) * block_size;
                const int n_past = collect_kv ? std::min(past_len, max_t_pos) : past_len;
                const int n_cur  = collect_kv ? std::max(0, std::min(seq, max_t_pos - pos_offset)) : (n_nodes == 1 ? seq : block_size);
                const int cur_start = n_nodes == 1 ? 0 : (s / block_size) * block_size;
                const int total_k = n_past + n_cur;

                for (int t = 0; t < n_past; ++t) {
                    my_scores[t] = x0_kv.dot_k(kv_slot, t, h, qh) * inv_sqrt_d;
                }
                for (int t = 0; t < n_cur; ++t) {
                    const float* kh = ws_k.data() + (static_cast<size_t>(cur_start + t) * n_heads + h) * head_dim;
                    my_scores[n_past + t] = vec_dot_f32_f32(qh, kh, head_dim) * inv_sqrt_d;
                }

                softmax_inplace(my_scores, total_k);

                std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
                for (int t = 0; t < n_past; ++t) {
                    const float w = my_scores[t];
                    if (w > 1e-9f) x0_kv.accum_v(kv_slot, t, h, w, oh);
                }
                for (int t = 0; t < n_cur; ++t) {
                    const float w = my_scores[n_past + t];
                    if (w > 1e-9f) {
                        const float* vh = ws_v.data() + (static_cast<size_t>(cur_start + t) * n_heads + h) * head_dim;
                        vec_axpy_f32(oh, w, vh, head_dim);
                    }
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            // 5. Parallel quantize_act_q8 + repacked attn_out GEMM + fused gated residual add
            const bool ao_use_repacked = !L.attn_out.repacked.empty();
            const bool ao_need_q8 = ao_use_repacked || ggml_is_non_k_quant(L.attn_out.type);
            if (ao_need_q8) {
                for (int s = s0; s < s1; ++s) {
                    quantize_act_q8(ws_attn_out.data() + static_cast<size_t>(s) * dim,
                                    ws_act_q8.data() + static_cast<size_t>(s) * nb_dim, dim);
                }
#if defined(_OPENMP)
                #pragma omp barrier
#endif
            }
            if (dr0 < dim) {
                if (ao_use_repacked) {
                    matmul_repacked_range(L.attn_out.repacked, ws_act_q8.data(), nullptr,
                                          ws_proj_out.data(), seq, dr0, dr1);
                } else {
                    matmul_batch_rows_range(L.attn_out.data, L.attn_out.type, ws_attn_out.data(),
                                            ao_need_q8 ? ws_act_q8.data() : nullptr, nullptr,
                                            nullptr, ws_proj_out.data(), seq, dim, dim, dr0, dr1_c);
                }
                const int dlen = dr1_c - dr0;
                for (int s = 0; s < seq; ++s) {
                    vec_gated_residual_f32(hidden + static_cast<size_t>(s) * dim + dr0,
                                           ws_layer_mods.data() + static_cast<size_t>((n_nodes == 1 ? 0 : s / block_size) * n_layers + layer_idx) * six_dim + 2 * dim + dr0,
                                           ws_proj_out.data() + static_cast<size_t>(s) * dim + dr0, dlen);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            // 6. Parallel AVX2 norm2 + adaLN modulate + quantize_act_q8
            const bool m0_use_repacked = !L.mlp0.repacked.empty();
            const bool m0_need_q8 = m0_use_repacked || ggml_is_non_k_quant(L.mlp0.type);
            for (int s = s0; s < s1; ++s) {
                float* nb = ws_norm.data() + static_cast<size_t>(s) * dim;
                layer_norm_no_bias(nb, hidden + static_cast<size_t>(s) * dim, L.norm2.data(), dim, 1e-5f);
                const float* mod = ws_layer_mods.data() + static_cast<size_t>((n_nodes == 1 ? 0 : s / block_size) * n_layers + layer_idx) * six_dim;
                vec_modulate_f32(nb, nb, mod + 4 * dim, mod + 3 * dim, dim);
                if (m0_need_q8) {
                    quantize_act_q8(nb, ws_act_q8.data() + static_cast<size_t>(s) * nb_dim, dim);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            // 7. Parallel repacked mlp0 GEMM + fused AVX2 gelu_tanh
            if (mr0 < mlp_dim) {
                if (m0_use_repacked) {
                    matmul_repacked_range(L.mlp0.repacked, ws_act_q8.data(), L.mlp0_bias.data(),
                                          ws_mlp_mid.data(), seq, mr0, mr1);
                } else {
                    matmul_batch_rows_range(L.mlp0.data, L.mlp0.type, ws_norm.data(),
                                            m0_need_q8 ? ws_act_q8.data() : nullptr, nullptr,
                                            L.mlp0_bias.data(), ws_mlp_mid.data(), seq, mlp_dim, dim, mr0, mr1_c);
                }
                const int mlen = mr1_c - mr0;
                for (int s = 0; s < seq; ++s) {
                    gelu_tanh(ws_mlp_mid.data() + static_cast<size_t>(s) * mlp_dim + mr0, mlen);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            // 8. Parallel quantize_act_q8 -> repacked mlp2 GEMM + fused gated residual add
            const bool m2_use_repacked = !L.mlp2.repacked.empty();
            const bool m2_need_q8 = m2_use_repacked || ggml_is_non_k_quant(L.mlp2.type);
            if (m2_need_q8) {
                if (mr0 < mlp_dim) {
                    const int mlen = mr1_c - mr0;
                    const int b_off = mr0 / 32;
                    for (int s = 0; s < seq; ++s) {
                        quantize_act_q8(ws_mlp_mid.data() + static_cast<size_t>(s) * mlp_dim + mr0,
                                        ws_act_q8.data() + static_cast<size_t>(s) * nb_mlp + b_off, mlen);
                    }
                }
#if defined(_OPENMP)
                #pragma omp barrier
#endif
            }
            if (dr0 < dim) {
                if (m2_use_repacked) {
                    matmul_repacked_range(L.mlp2.repacked, ws_act_q8.data(), L.mlp2_bias.data(),
                                          ws_proj_out.data(), seq, dr0, dr1);
                } else {
                    matmul_batch_rows_range(L.mlp2.data, L.mlp2.type, ws_mlp_mid.data(),
                                            m2_need_q8 ? ws_act_q8.data() : nullptr, nullptr,
                                            L.mlp2_bias.data(), ws_proj_out.data(), seq, dim, mlp_dim, dr0, dr1_c);
                }
                const int dlen = dr1_c - dr0;
                for (int s = 0; s < seq; ++s) {
                    vec_gated_residual_f32(hidden + static_cast<size_t>(s) * dim + dr0,
                                           ws_layer_mods.data() + static_cast<size_t>((n_nodes == 1 ? 0 : s / block_size) * n_layers + layer_idx) * six_dim + 5 * dim + dr0,
                                           ws_proj_out.data() + static_cast<size_t>(s) * dim + dr0, dlen);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif
        }

        // Save pre-final-norm latent for LDDM loopholing before FinalNorm!
        if (out_latent) {
            for (int s = s0; s < s1; ++s) {
                std::memcpy(out_latent + static_cast<size_t>(s) * dim,
                            hidden + static_cast<size_t>(s) * dim,
                            static_cast<size_t>(dim) * sizeof(float));
            }
        }

        // Parallel FinalNorm + adaLN modulation when !collect_kv
        if (!collect_kv) {
            for (int s = s0; s < s1; ++s) {
                const float* fshift = ws_final_mod.data() + static_cast<size_t>(n_nodes == 1 ? 0 : s / block_size) * 2 * dim;
                const float* fscale = fshift + dim;
                float* hs = hidden + static_cast<size_t>(s) * dim;
                float* nb = ws_norm.data() + static_cast<size_t>(s) * dim;
                layer_norm_no_bias(nb, hs, final_norm_w.data(), dim, 1e-5f);
                vec_modulate_f32(hs, nb, fscale, fshift, dim);
            }
        }
    }

    if (collect_kv) {
        x0_kv.used = std::max(x0_kv.used, pos_offset + seq);
    }
}

// ============================================================================
// Block-diffusion generation. The decode loop follows the reference samplers of
// Rhine-AI-Lab/basil (src/basil_infer/samplers.py): stepwise and gated_of. The
// reference verifies all draft nodes in one batched GPU pass. A CPU pass costs
// time in proportion to its rows, so the nodes run one after another and
// evaluation stops at the first rejected draft; the nodes that run are exactly
// the ones the reference would use.
// ============================================================================

namespace {

// DECODE_PRESETS of the reference sampler.
struct BasilDecodePreset {
    int k_min;         // fewest drafts verified per iteration
    int k_max;         // most drafts verified per iteration (0: stepwise)
    float tau_of;      // entropy bound for accepting a draft
    float max_gap;     // confidence gap bound for accepting a draft
    float tau_draft;   // entropy bound that sizes the draft run
    float gamma_free;  // entropy budget of unverified commits
    float tau_free;    // per-token entropy bound of unverified commits
    int max_free;      // most unverified commits per pass
};

constexpr int kMaxDrafts = 11;
constexpr BasilDecodePreset kPresetStepwise      = {0, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0};
constexpr BasilDecodePreset kPresetGatedOf       = {2, 5, 0.80f, 0.25f, 1.20f, 0.15f, 0.15f, 6};
constexpr BasilDecodePreset kPresetGatedOfNoFree = {2, 5, 0.80f, 0.25f, 1.20f, 0.0f, 0.0f, 0};

} // namespace

int32_t BasilEngine::generate(
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    const FreakyGenParams& params,
    FreakyTokenCallback commit_cb,
    FreakyDiffusionCallback diff_cb,
    void* user_data,
    FreakyGenStats* out_stats
) {
    if (!prompt_tokens || n_prompt <= 0) return -1;

    FreakyGenStats st{};
    st.prompt_tokens = n_prompt;
    st.prefill_tokens = n_prompt;
    st.kv_capacity_tokens = x0_kv.max_ctx;

    const int n_loops = (params.basil_loops >= 1 && params.basil_loops <= 4) ? params.basil_loops : default_loops;
    const int n_logical_needed = (n_layers - (loop_end - loop_start)) + (loop_end - loop_start) * n_loops;
    if (x0_kv.n_layers != n_logical_needed) {
        x0_kv.allocate(n_logical_needed, x0_kv.max_ctx, n_heads, head_dim, FREAKY_KV_Q8_0);
    }
    x0_kv.clear();

    // Left-pad prompt to exact block_size alignment (exact Basil-1B training layout!)
    const int pad_n = (block_size - (n_prompt % block_size)) % block_size;
    std::vector<int32_t> x0;
    x0.reserve(static_cast<size_t>(x0_kv.max_ctx));
    for (int i = 0; i < pad_n; ++i) x0.push_back(pad_token_id);
    for (int i = 0; i < n_prompt; ++i) x0.push_back(prompt_tokens[i]);

    // Trim from left in block_size increments if prompt exceeds active context
    const int max_new = params.max_new_tokens > 0 ? params.max_new_tokens : 256;
    while (static_cast<int>(x0.size()) + block_size > x0_kv.max_ctx && static_cast<int>(x0.size()) > block_size) {
        x0.erase(x0.begin(), x0.begin() + block_size);
        st.kv_compactions++;
    }

    const int p_len = static_cast<int>(x0.size());
    const int budget = std::min(max_new, x0_kv.max_ctx - p_len);
    if (budget <= 0) return 0;

    const int n_threads = get_engine_threads();
    ensure_workspace(std::max(p_len, block_size), n_threads, std::max(x0_kv.max_ctx, p_len + budget + block_size));

    uint64_t rng = params.seed ? params.seed
                 : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

    const size_t emb_stride = ggml_row_bytes(tok_embeddings.type, static_cast<size_t>(dim));
    const int nb_dim = dim / 32;
    const bool lm_use_repacked = !output_weight.repacked.empty();
    const bool lm_need_q8 = lm_use_repacked || ggml_is_non_k_quant(output_weight.type);

    auto embed_tokens = [&](const int32_t* toks, int count, float* dst) {
        for (int i = 0; i < count; ++i) {
            int32_t tid = std::max(0, std::min(vocab_size - 1, toks[i]));
            dequantize_row(static_cast<const uint8_t*>(tok_embeddings.data) + static_cast<size_t>(tid) * emb_stride,
                           tok_embeddings.type, dst + static_cast<size_t>(i) * dim, dim);
        }
    };

    auto is_stop_id = [&](int32_t tid) -> bool {
        if (tid == stop_token_id || tid == info.eos_token_id) return true;
        for (int s = 0; s < params.n_stop_tokens && s < 8; ++s) {
            if (tid == params.stop_tokens[s]) return true;
        }
        return false;
    };

    // 1. Prefill clean prompt prefix into X0KVCache
    auto t0 = std::chrono::steady_clock::now();
    {
        embed_tokens(x0.data(), p_len, ws_hidden.data());
        const float sigma = 0.0f;
        run_backbone(ws_hidden.data(), p_len, 0, &sigma, 1, n_loops, true, nullptr, nullptr, rng);
        st.forward_passes++;
    }
    auto t1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Decode schedule: the reference samplers (stepwise, gated_of, gated_of_nofree).
    const BasilDecodePreset& preset =
        params.basil_mode == FREAKY_BASIL_MODE_FAST     ? kPresetGatedOf :
        params.basil_mode == FREAKY_BASIL_MODE_BALANCED ? kPresetGatedOfNoFree :
                                                          kPresetStepwise;

    // alpha_t of the log-linear schedule after `s` committed tokens: eps + (1 - eps) * s / block_size.
    std::vector<float> alphas(static_cast<size_t>(block_size) + 1);
    for (int s = 0; s <= block_size; ++s) {
        alphas[s] = noise_eps + (1.0f - noise_eps) * (static_cast<float>(s) / static_cast<float>(block_size));
    }

    std::vector<int32_t> xt(static_cast<size_t>(block_size));
    std::vector<int32_t> preview_xt(static_cast<size_t>(block_size));
    std::vector<float> conf(static_cast<size_t>(block_size), 0.0f);
    std::vector<uint8_t> frozen(static_cast<size_t>(block_size), 0);
    std::vector<int32_t> committed_tokens;
    committed_tokens.reserve(static_cast<size_t>(budget) + static_cast<size_t>(block_size));
    std::vector<int> ranked;
    ranked.reserve(static_cast<size_t>(block_size));

    auto td0 = std::chrono::steady_clock::now();
    const int n_gen_blocks = (budget + block_size - 1) / block_size;
    const bool use_sampling = (params.temperature > 1e-4f);
    const float inv_t = use_sampling ? (1.0f / params.temperature) : 1.0f;
    const float top_p = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 0.95f;
    const bool use_rep_pen = (params.repeat_penalty > 1.0f);

    bool hit_stop = false;
    bool aborted = false;
    int lo = 0;       // first position of the block being decoded
    int n_valid = 0;  // positions of the block inside the token budget
    int n_open = 0;   // valid positions not committed yet
    int step = 0;     // tokens committed in this block: indexes the noise schedule
    int emitted = 0;  // committed prefix already handed to the caller

    // One denoising pass over the block at noise step `at_step`. Draws a token for every
    // position that is not committed and records its probability and the entropy of its
    // distribution (ws_drawn, ws_scores, ws_ent). The pass's loophole latent goes to
    // ws_latent_next; its input latent is ws_latent_cur when `with_latent`.
    std::vector<int32_t> batch_drawn(static_cast<size_t>(kMaxBatchNodes) * block_size);
    std::vector<float> batch_scores(batch_drawn.size()), batch_ent(batch_drawn.size());
    auto denoise = [&](int at_step, bool with_latent, int n_nodes, const int* draft_pos, const int32_t* draft_tok) {
        ensure_workspace(n_nodes * block_size, n_threads, lo + block_size, n_nodes);
        float sigmas[kMaxBatchNodes];
        std::vector<int32_t> node_xt = xt;
        for (int ni = 0; ni < n_nodes; ++ni) {
            if (ni > 0) node_xt[draft_pos[ni - 1]] = draft_tok[ni - 1];
            sigmas[ni] = -std::log(std::max(alphas[std::min(at_step + ni, block_size - 1)], 1e-12f));
            embed_tokens(node_xt.data(), block_size, ws_hidden.data() + static_cast<size_t>(ni) * block_size * dim);
        }
        run_backbone(ws_hidden.data(), n_nodes * block_size, lo, sigmas, n_nodes, n_loops, false,
                     with_latent ? ws_latent_cur.data() : nullptr, ws_latent_next.data(), rng);
        st.forward_passes++;

        ws_open_pos.clear();
        for (int ni = 0; ni < n_nodes; ++ni) {
            for (int p = 0; p < n_valid; ++p) {
                bool open = !frozen[p];
                for (int j = 0; j < ni && open; ++j) if (draft_pos[j] == p) open = false;
                if (open) ws_open_pos.push_back(ni * block_size + p);
            }
        }
        const int m_open = static_cast<int>(ws_open_pos.size());

        // Repeat-penalty token list: recent committed tokens plus the block's committed tokens.
        ws_penalty_ids.clear();
        if (use_rep_pen) {
            if (++pen_epoch == 0) {
                std::fill(ws_pen_stamp.begin(), ws_pen_stamp.end(), 0u);
                pen_epoch = 1;
            }
            auto add_pen = [&](int32_t tid) {
                if (tid < 0 || tid >= vocab_size || tid == pad_token_id || is_stop_id(tid)) return;
                if (ws_pen_stamp[tid] != pen_epoch) {
                    ws_pen_stamp[tid] = pen_epoch;
                    ws_penalty_ids.push_back(tid);
                }
            };
            const size_t pen_start = committed_tokens.size() > 128 ? (committed_tokens.size() - 128) : 0;
            for (size_t i = pen_start; i < committed_tokens.size(); ++i) add_pen(committed_tokens[i]);
            for (int p = 0; p < n_valid; ++p) {
                if (frozen[p]) add_pen(xt[p]);
            }
        }

        const uint64_t step_seed = xorshift64(rng);

        // One parallel region: gather and quantize the open rows, lm_head GEMM over them,
        // then per-row argmax / softmax statistics / sampling.
#if defined(_OPENMP)
        #pragma omp parallel num_threads(n_threads)
#endif
        {
#if defined(_OPENMP)
            const int tid  = omp_get_thread_num();
            const int nthr = omp_get_num_threads();
#else
            const int tid  = 0;
            const int nthr = 1;
#endif
            int o0, o1, vr0, vr1;
            split_range(m_open, tid, nthr, o0, o1);
            split_rows_aligned(vocab_size, 8, tid, nthr, vr0, vr1);

            for (int oi = o0; oi < o1; ++oi) {
                const int p = ws_open_pos[oi];
                float* dst = ws_open_hidden.data() + static_cast<size_t>(oi) * dim;
                std::memcpy(dst, ws_hidden.data() + static_cast<size_t>(p) * dim,
                            static_cast<size_t>(dim) * sizeof(float));
                if (lm_need_q8) {
                    quantize_act_q8(dst, ws_act_q8.data() + static_cast<size_t>(oi) * nb_dim, dim);
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            if (vr0 < vocab_size) {
                if (lm_use_repacked) {
                    matmul_repacked_range(output_weight.repacked, ws_act_q8.data(), nullptr,
                                          ws_open_logits.data(), m_open, vr0, vr1);
                } else {
                    matmul_batch_rows_range(output_weight.data, output_weight.type, ws_open_hidden.data(),
                                            lm_need_q8 ? ws_act_q8.data() : nullptr, nullptr,
                                            nullptr, ws_open_logits.data(), m_open, vocab_size, dim,
                                            vr0, std::min(vr1, vocab_size));
                }
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            auto& cands = ws_sample_cands[static_cast<size_t>(tid)];
            for (int oi = o0; oi < o1; ++oi) {
                const int row = ws_open_pos[oi];
                const int ni = row / block_size;
                const int p = row % block_size;
                float* lv = ws_open_logits.data() + static_cast<size_t>(oi) * static_cast<size_t>(vocab_size);

                if (use_rep_pen) {
                    const float rp = params.repeat_penalty;
                    for (int32_t pid : ws_penalty_ids) {
                        if (lv[pid] > 0.0f) lv[pid] /= rp;
                        else lv[pid] *= rp;
                    }
                    for (int j = 0; j < ni; ++j) {
                        const int32_t pid = draft_tok[j];
                        if (pid < 0 || pid >= vocab_size || pid == pad_token_id || is_stop_id(pid)) continue;
                        if (std::find(ws_penalty_ids.begin(), ws_penalty_ids.end(), pid) != ws_penalty_ids.end()) continue;
                        bool duplicate = false;
                        for (int k = 0; k < j; ++k) if (draft_tok[k] == pid) duplicate = true;
                        if (!duplicate) { if (lv[pid] > 0.0f) lv[pid] /= rp; else lv[pid] *= rp; }
                    }
                }

                // Argmax (lowest index among ties, as torch.argmax)
                float mx = lv[0];
                int32_t best = 0;
#if defined(__AVX2__)
                {
                    __m256 vmx = _mm256_loadu_ps(lv);
                    int32_t v = 8;
                    for (; v + 8 <= vocab_size; v += 8) {
                        vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(lv + v));
                    }
                    mx = basil_hmax256_ps(vmx);
                    for (; v < vocab_size; ++v) {
                        if (lv[v] > mx) mx = lv[v];
                    }
                    const __m256 vtarget = _mm256_set1_ps(mx);
                    int32_t vi = 0;
                    bool found = false;
                    for (; vi + 8 <= vocab_size; vi += 8) {
                        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lv + vi), vtarget, _CMP_EQ_OQ));
                        if (mask != 0) {
                            best = vi + __builtin_ctz(mask);
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        for (; vi < vocab_size; ++vi) {
                            if (lv[vi] == mx) { best = vi; break; }
                        }
                    }
                }
#else
                for (int32_t v = 1; v < vocab_size; ++v) {
                    if (lv[v] > mx) { mx = lv[v]; best = v; }
                }
#endif

                // Softmax statistics over the logits within 18 nats of the maximum (the rest
                // adds less than 1e-4 of the mass): sum e^(x-mx) and sum (x-mx) e^(x-mx).
                const float cutoff = mx - 18.0f;
                float sum_e = 0.0f;
                float sum_de = 0.0f;
                int32_t v = 0;
#if defined(__AVX2__)
                {
                    const __m256 vcut = _mm256_set1_ps(cutoff);
                    for (; v + 8 <= vocab_size; v += 8) {
                        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lv + v), vcut, _CMP_GT_OQ));
                        while (mask) {
                            const int lane = __builtin_ctz(mask);
                            const float d = lv[v + lane] - mx;
                            const float e = std::exp(d);
                            sum_e += e;
                            sum_de += d * e;
                            mask &= mask - 1;
                        }
                    }
                }
#endif
                for (; v < vocab_size; ++v) {
                    if (lv[v] > cutoff) {
                        const float d = lv[v] - mx;
                        const float e = std::exp(d);
                        sum_e += e;
                        sum_de += d * e;
                    }
                }
                if (sum_e <= 0.0f) sum_e = 1.0f;

                int32_t chosen = best;
                float prob = 1.0f / sum_e;
                const float entropy = std::max(0.0f, std::log(sum_e) - sum_de / sum_e);

                if (use_sampling) {
                    cands.clear();
                    const float sc_cut = mx - 18.0f * params.temperature;
                    int32_t sv = 0;
#if defined(__AVX2__)
                    {
                        const __m256 vscut = _mm256_set1_ps(sc_cut);
                        for (; sv + 8 <= vocab_size; sv += 8) {
                            int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lv + sv), vscut, _CMP_GE_OQ));
                            while (mask) {
                                int lane = __builtin_ctz(mask);
                                cands.emplace_back(lv[sv + lane], sv + lane);
                                mask &= mask - 1;
                            }
                        }
                    }
#endif
                    for (; sv < vocab_size; ++sv) {
                        if (lv[sv] >= sc_cut) cands.emplace_back(lv[sv], sv);
                    }
                    if (cands.empty()) {
                        cands.emplace_back(mx, best);
                    }

                    if (params.top_k > 0 && static_cast<int>(cands.size()) > params.top_k) {
                        std::partial_sort(cands.begin(), cands.begin() + params.top_k, cands.end(),
                                          [](const auto& a, const auto& c) { return a.first > c.first; });
                        cands.resize(static_cast<size_t>(params.top_k));
                    } else {
                        std::sort(cands.begin(), cands.end(),
                                  [](const auto& a, const auto& c) { return a.first > c.first; });
                    }

                    const float cmx = cands[0].first;
                    float tsum = 0.0f;
                    for (auto& c : cands) {
                        c.first = std::exp((c.first - cmx) * inv_t);
                        tsum += c.first;
                    }
                    const float inv_tsum = 1.0f / (tsum > 0.0f ? tsum : 1.0f);
                    for (auto& c : cands) c.first *= inv_tsum;

                    float cum = 0.0f;
                    size_t cut = cands.size();
                    for (size_t ci = 0; ci < cands.size(); ++ci) {
                        cum += cands[ci].first;
                        if (cum >= top_p) { cut = ci + 1; break; }
                    }
                    cands.resize(std::max<size_t>(1, cut));

                    uint64_t pos_rng = step_seed ^ (static_cast<uint64_t>(p + 1) * 0x9E3779B97F4A7C15ULL);
                    float u = rng_uniform(pos_rng) * cum;
                    float acc = 0.0f;
                    chosen = cands.back().second;
                    for (const auto& c : cands) {
                        acc += c.first;
                        if (u <= acc) { chosen = c.second; break; }
                    }
                    const float diff = lv[chosen] - mx;
                    prob = (diff > -18.0f) ? (std::exp(diff) / sum_e) : 0.0f;
                }

                batch_drawn[row] = chosen;
                batch_scores[row] = prob;
                batch_ent[row] = entropy;
            }
        }

        if (n_nodes == 1 && !with_latent) {
            for (int p : ws_open_pos) {
                ws_drawn[p] = batch_drawn[p];
                ws_scores[p] = batch_scores[p];
                ws_ent[p] = batch_ent[p];
                preview_xt[p] = ws_drawn[p];
                conf[p] = ws_scores[p];
            }
        }
    };

    auto commit = [&](int p, int32_t tok, float score) {
        xt[p] = tok;
        preview_xt[p] = tok;
        conf[p] = score;
        frozen[p] = 1;
        ++step;
        --n_open;
    };

    // After commits: pad out everything behind the first committed stop token (the model
    // is trained to emit padding there, and nothing behind the stop is ever shown), then
    // hand the committed prefix to the caller; reaching a stop token ends the block.
    auto settle = [&]() {
        int stop_at = -1;
        for (int p = 0; p < n_valid; ++p) {
            if (frozen[p] && is_stop_id(xt[p])) { stop_at = p; break; }
        }
        if (stop_at >= 0) {
            for (int q = stop_at + 1; q < n_valid; ++q) {
                if (!frozen[q]) {
                    commit(q, pad_token_id, 1.0f);
                } else if (xt[q] != pad_token_id) {
                    xt[q] = pad_token_id;
                    preview_xt[q] = pad_token_id;
                }
            }
        }
        while (emitted < n_valid && frozen[emitted] && !hit_stop && !aborted) {
            const int32_t tid = xt[emitted++];
            if (is_stop_id(tid)) {
                hit_stop = true;
                break;
            }
            if (tid == pad_token_id) continue;
            committed_tokens.push_back(tid);
            st.generated_tokens++;
            if (commit_cb && commit_cb(tid, 0, user_data) != 0) {
                aborted = true;
                st.stop_reason = FREAKY_STOP_ABORTED;
                break;
            }
            if (st.generated_tokens >= budget) {
                st.stop_reason = budget < max_new ? FREAKY_STOP_CONTEXT_FULL : FREAKY_STOP_MAX_TOKENS;
                hit_stop = true;
                break;
            }
        }
    };

    // Live diffusion visualizer callback.
    auto notify = [&]() {
        if (!diff_cb || aborted) return;
        if (diff_cb(preview_xt.data(), conf.data(), frozen.data(), block_size, (lo - p_len) / block_size,
                    step, st.generated_tokens, user_data) != 0) {
            aborted = true;
            st.stop_reason = FREAKY_STOP_ABORTED;
        }
    };

    for (int b = 0; b < n_gen_blocks && !hit_stop && !aborted; ++b) {
        lo = p_len + b * block_size;
        if (lo + block_size > x0_kv.max_ctx) break;

        // Valid positions start as uniform random tokens; the tail past the budget is padding.
        n_valid = std::min(block_size, budget - b * block_size);
        n_open = n_valid;
        step = 0;
        emitted = 0;
        for (int i = 0; i < block_size; ++i) {
            if (i < n_valid) {
                xt[i] = static_cast<int32_t>(xorshift64(rng) % static_cast<uint64_t>(vocab_size));
                frozen[i] = 0;
            } else {
                xt[i] = pad_token_id;
                frozen[i] = 1;
            }
            preview_xt[i] = xt[i];
            conf[i] = 0.0f;
        }

        denoise(0, false, 1, nullptr, nullptr);
        std::swap(ws_latent_cur, ws_latent_next);
        notify();

        while (n_open > 0 && !hit_stop && !aborted) {
            // Rank the open positions by confidence (ties keep position order).
            ranked.clear();
            for (int p = 0; p < n_valid; ++p) {
                if (!frozen[p]) ranked.push_back(p);
            }
            std::stable_sort(ranked.begin(), ranked.end(),
                             [&](int a, int c) { return ws_scores[a] > ws_scores[c]; });
            const int k_scan = std::min(n_open, preset.max_free + preset.k_max + 2);

            // Unverified commits: the most confident token, plus the next ones while their
            // entropies stay within the free budget.
            int n_free = 1;
            if (preset.tau_free > 0.0f && preset.gamma_free > 0.0f && k_scan > 1 &&
                ws_ent[ranked[0]] <= preset.tau_free) {
                float h_sum = ws_ent[ranked[0]];
                float h_max = h_sum;
                for (int i = 1; i < std::min(k_scan, preset.max_free); ++i) {
                    const float hv = ws_ent[ranked[i]];
                    if (hv > preset.tau_free) break;
                    const float nh_sum = h_sum + hv;
                    const float nh_max = std::max(h_max, hv);
                    if (nh_sum - nh_max > preset.gamma_free) break;
                    ++n_free;
                    h_sum = nh_sum;
                    h_max = nh_max;
                }
            }

            // Draft the next most confident tokens from this state, before the passes below
            // overwrite it. The length follows the entropy of the candidates.
            int draft_pos[kMaxDrafts];
            int32_t draft_tok[kMaxDrafts];
            int m = 0;
            if (preset.k_max > 0 && n_open > n_free) {
                if (preset.tau_draft > 0.0f && preset.k_min < preset.k_max) {
                    int m_dyn = 0;
                    for (int i = n_free; i < std::min(k_scan, n_free + preset.k_max); ++i) {
                        if (ws_ent[ranked[i]] > preset.tau_draft) break;
                        ++m_dyn;
                    }
                    m = std::max(preset.k_min, std::min(preset.k_max, m_dyn + 1));
                } else {
                    m = preset.k_max;
                }
                m = std::min({m, kMaxDrafts, n_open - n_free});
                for (int j = 0; j < m; ++j) {
                    draft_pos[j] = ranked[n_free + j];
                    draft_tok[j] = ws_drawn[draft_pos[j]];
                }
            }

            for (int i = 0; i < n_free; ++i) {
                const int p = ranked[i];
                commit(p, ws_drawn[p], ws_scores[p]);
            }
            settle();
            notify();
            // A stop token among the free commits pads out later positions, drafts included.
            for (int j = 0; j < m; ++j) {
                if (frozen[draft_pos[j]]) { m = j; break; }
            }

            if (n_open == 0 || hit_stop || aborted) continue;
            const bool need_leaf = n_open > m;
            const int n_nodes = need_leaf ? m + 1 : m;
            denoise(step, true, n_nodes, draft_pos, draft_tok);
            bool matched_all = true;
            int next_node_idx = m;
            for (int j = 0; j < m && n_open > 0 && !hit_stop && !aborted; ++j) {
                const int offset = j * block_size;
                int pred = -1;
                float pred_score = -1.0f;
                for (int p = 0; p < n_valid; ++p) {
                    if (!frozen[p] && batch_scores[offset + p] > pred_score) {
                        pred_score = batch_scores[offset + p];
                        pred = p;
                    }
                }
                const int dp = draft_pos[j];
                if (frozen[dp]) { matched_all = false; next_node_idx = j; break; }
                const int32_t dt = draft_tok[j];
                const bool exact_ok = pred == dp && batch_drawn[offset + dp] == dt;
                const bool gated_ok = batch_drawn[offset + dp] == dt && batch_ent[offset + dp] <= preset.tau_of &&
                                      pred_score - batch_scores[offset + dp] <= preset.max_gap;
                if (!exact_ok && !gated_ok) { matched_all = false; next_node_idx = j; break; }
                commit(dp, dt, batch_scores[offset + dp]);
                settle();
                notify();
            }
            if (n_open == 0 || hit_stop || aborted || (matched_all && !need_leaf)) continue;
            const int offset = next_node_idx * block_size;
            for (int p = 0; p < n_valid; ++p) {
                if (!frozen[p]) {
                    ws_drawn[p] = batch_drawn[offset + p];
                    ws_scores[p] = batch_scores[offset + p];
                    ws_ent[p] = batch_ent[offset + p];
                    preview_xt[p] = ws_drawn[p];
                    conf[p] = ws_scores[p];
                }
            }
            std::memcpy(ws_latent_cur.data(), ws_latent_next.data() + static_cast<size_t>(offset) * dim,
                        static_cast<size_t>(block_size) * dim * sizeof(float));
            notify();
        }

        if (aborted || hit_stop) break;

        // Extend the clean X0 cache with the finished block when more blocks follow.
        if ((b + 1) < n_gen_blocks) {
            embed_tokens(xt.data(), block_size, ws_hidden.data());
            const float sigma = 0.0f;
            run_backbone(ws_hidden.data(), block_size, lo, &sigma, 1, n_loops, true, nullptr, nullptr, rng);
            st.forward_passes++;
        }
    }

    auto td1 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    st.tokens_per_sec = (st.decode_ms > 1.0) ? (static_cast<double>(st.generated_tokens) * 1000.0 / st.decode_ms) : 0.0;
    st.kv_used_tokens = x0_kv.used;
    st.kv_capacity_tokens = x0_kv.max_ctx;

    if (out_stats) *out_stats = st;
    return st.generated_tokens;
}

} // namespace freaky
