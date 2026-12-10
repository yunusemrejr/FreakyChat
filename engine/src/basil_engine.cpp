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

// Box-Muller Gaussian N(0, 1)
inline float rng_normal(uint64_t& s) {
    float u1 = std::max(1e-7f, static_cast<float>((xorshift64(s) >> 40) & 0xFFFFFFu) / 16777216.0f);
    float u2 = static_cast<float>((xorshift64(s) >> 40) & 0xFFFFFFu) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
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

    int active_ctx = (n_ctx > 0) ? std::min(n_ctx, max_seq_len) : std::min(4096, max_seq_len);
    active_ctx = (active_ctx / block_size) * block_size;
    if (active_ctx < 256) active_ctx = 256;

    const int n_logical = (n_layers - (loop_end - loop_start)) + (loop_end - loop_start) * default_loops;
    x0_kv.allocate(n_logical, active_ctx, n_heads, head_dim, FREAKY_KV_Q8_0);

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

void BasilEngine::apply_basil_rotary(float* qk, int seq, int pos_offset) const {
    const int half = head_dim / 2;
    for (int s = 0; s < seq; ++s) {
        const float pos = static_cast<float>(pos_offset + s);
        for (int h = 0; h < n_heads; ++h) {
            float* vh = qk + (static_cast<size_t>(s) * n_heads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                float ang = pos * inv_freq[i];
                float c = std::cos(ang);
                float sn = std::sin(ang);
                float x1 = vh[i];
                float x2 = vh[i + half];
                vh[i]        = x1 * c - x2 * sn;
                vh[i + half] = x1 * sn + x2 * c;
            }
        }
    }
}

void BasilEngine::run_backbone(
    std::vector<float>& hidden,
    int seq,
    int pos_offset,
    float sigma,
    int n_loops,
    bool collect_kv,
    const float* prev_latent,
    std::vector<float>* out_latent,
    uint64_t& rng_state
) {
    // Input-side LoopholeNorm: hidden += LayerNorm(prev_latent)
    if (prev_latent && loophole && !loophole_norm.empty()) {
        std::vector<float> lnorm(static_cast<size_t>(dim));
        for (int s = 0; s < seq; ++s) {
            layer_norm_no_bias(lnorm.data(), prev_latent + static_cast<size_t>(s) * dim, loophole_norm.data(), dim, 1e-5f);
            float* hs = hidden.data() + static_cast<size_t>(s) * dim;
            for (int d = 0; d < dim; ++d) hs[d] += lnorm[d];
        }
    }

    float base_cond[128];
    compute_sigma_cond(sigma, base_cond);

    // Build execution schedule: head [0..loop_start), body n_loops x [loop_start..loop_end), tail [loop_end..n_layers)
    std::vector<std::pair<int, int>> schedule; // (layer_idx, loop_iter or -1)
    for (int i = 0; i < loop_start; ++i) schedule.emplace_back(i, -1);
    for (int it = 0; it < n_loops; ++it) {
        for (int i = loop_start; i < loop_end; ++i) schedule.emplace_back(i, it);
    }
    for (int i = loop_end; i < n_layers; ++i) schedule.emplace_back(i, -1);

    std::vector<float> proj_v; // precomputed loop_write.proj(write_src) once per forward!
    std::vector<float> norm_buf(static_cast<size_t>(seq) * dim);
    std::vector<float> qkv_buf(static_cast<size_t>(seq) * 3 * dim);
    std::vector<float> q_buf(static_cast<size_t>(seq) * dim);
    std::vector<float> k_buf(static_cast<size_t>(seq) * dim);
    std::vector<float> v_buf(static_cast<size_t>(seq) * dim);
    std::vector<float> attn_out(static_cast<size_t>(seq) * dim);
    std::vector<float> proj_out(static_cast<size_t>(seq) * dim);
    std::vector<float> mlp_mid(static_cast<size_t>(seq) * mlp_dim);
    std::vector<float> mod(static_cast<size_t>(6) * dim);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int n_threads = get_engine_threads();
    const int past_len = x0_kv.used;

    for (size_t step_idx = 0; step_idx < schedule.size(); ++step_idx) {
        const int layer_idx = schedule[step_idx].first;
        const int iter = schedule[step_idx].second;
        const int kv_slot = static_cast<int>(step_idx);

        // DiagonalWrite at loop entry (layer_idx == loop_start)
        if (iter >= 0 && layer_idx == loop_start) {
            if (iter == 0) {
                proj_v.resize(static_cast<size_t>(seq) * dim);
                matmul_batch(loop_write_proj.data, loop_write_proj.type, hidden.data(), nullptr, proj_v.data(), seq, dim, dim);
                if (loop_state_noise) {
                    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
                    for (float& hv : hidden) hv = rng_normal(rng_state) * inv_sqrt_dim;
                }
            }
            for (int s = 0; s < seq; ++s) {
                float* hs = hidden.data() + static_cast<size_t>(s) * dim;
                const float* ps = proj_v.data() + static_cast<size_t>(s) * dim;
                for (int d = 0; d < dim; ++d) {
                    hs[d] = loop_alpha[d] * hs[d] + loop_delta[d] * ps[d];
                }
            }
        }

        const auto& L = layers[layer_idx];

        // Compute 6 adaLN modulation vectors from base_cond (identical across all tokens in the block!)
        for (int r = 0; r < 6 * dim; ++r) {
            mod[r] = vec_dot_f32_f32(L.adaln_w.data() + static_cast<size_t>(r) * cond_dim, base_cond, cond_dim) + L.adaln_b[r];
        }
        const float* shift_msa = mod.data() + 0 * dim;
        const float* scale_msa = mod.data() + 1 * dim;
        const float* gate_msa  = mod.data() + 2 * dim;
        const float* shift_mlp = mod.data() + 3 * dim;
        const float* scale_mlp = mod.data() + 4 * dim;
        const float* gate_mlp  = mod.data() + 5 * dim;

        // 1. norm1 + modulate
        for (int s = 0; s < seq; ++s) {
            float* nb = norm_buf.data() + static_cast<size_t>(s) * dim;
            layer_norm_no_bias(nb, hidden.data() + static_cast<size_t>(s) * dim, L.norm1.data(), dim, 1e-5f);
            for (int d = 0; d < dim; ++d) nb[d] = nb[d] * (1.0f + scale_msa[d]) + shift_msa[d];
        }

        // 2. Fused QKV projection -> split Q, K, V
        matmul_batch(L.attn_qkv.data, L.attn_qkv.type, norm_buf.data(), nullptr, qkv_buf.data(), seq, 3 * dim, dim);
        for (int s = 0; s < seq; ++s) {
            const float* src = qkv_buf.data() + static_cast<size_t>(s) * 3 * dim;
            std::memcpy(q_buf.data() + static_cast<size_t>(s) * dim, src + 0 * dim, static_cast<size_t>(dim) * sizeof(float));
            std::memcpy(k_buf.data() + static_cast<size_t>(s) * dim, src + 1 * dim, static_cast<size_t>(dim) * sizeof(float));
            std::memcpy(v_buf.data() + static_cast<size_t>(s) * dim, src + 2 * dim, static_cast<size_t>(dim) * sizeof(float));
        }

        apply_basil_rotary(q_buf.data(), seq, pos_offset);
        apply_basil_rotary(k_buf.data(), seq, pos_offset);

        // If extending clean-stream x0 cache, store new K/V into x0_kv
        if (collect_kv) {
            for (int s = 0; s < seq; ++s) {
                x0_kv.store(kv_slot, pos_offset + s,
                            k_buf.data() + static_cast<size_t>(s) * dim,
                            v_buf.data() + static_cast<size_t>(s) * dim);
            }
        }

        // 3. Multi-head attention over [0 .. past_len) (clean x0_kv) + current `seq` tokens
#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) num_threads(n_threads)
#endif
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < n_heads; ++h) {
                const float* qh = q_buf.data() + (static_cast<size_t>(s) * n_heads + h) * head_dim;
                float* oh = attn_out.data() + (static_cast<size_t>(s) * n_heads + h) * head_dim;
                std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));

                const int q_block = (pos_offset + s) / block_size;
                float max_score = -1e30f;
                float sum_exp = 0.0f;

                // Cached clean stream [0 .. past_len)
                for (int t = 0; t < past_len; ++t) {
                    if (collect_kv && (t / block_size) > q_block) break;
                    float sc = x0_kv.dot_k(kv_slot, t, h, qh) * inv_sqrt_d;
                    if (sc > max_score) {
                        float corr = std::exp(max_score - sc);
                        for (int d = 0; d < head_dim; ++d) oh[d] *= corr;
                        sum_exp *= corr;
                        max_score = sc;
                    }
                    float w = std::exp(sc - max_score);
                    sum_exp += w;
                    x0_kv.accum_v(kv_slot, t, h, w, oh);
                }

                // Current tokens [0 .. seq)
                for (int t = 0; t < seq; ++t) {
                    if (collect_kv && ((pos_offset + t) / block_size) > q_block) continue;
                    const float* kh = k_buf.data() + (static_cast<size_t>(t) * n_heads + h) * head_dim;
                    const float* vh = v_buf.data() + (static_cast<size_t>(t) * n_heads + h) * head_dim;
                    float sc = vec_dot_f32_f32(qh, kh, head_dim) * inv_sqrt_d;
                    if (sc > max_score) {
                        float corr = std::exp(max_score - sc);
                        for (int d = 0; d < head_dim; ++d) oh[d] *= corr;
                        sum_exp *= corr;
                        max_score = sc;
                    }
                    float w = std::exp(sc - max_score);
                    sum_exp += w;
                    for (int d = 0; d < head_dim; ++d) oh[d] += w * vh[d];
                }

                const float inv_sum = 1.0f / (sum_exp > 0.0f ? sum_exp : 1.0f);
                for (int d = 0; d < head_dim; ++d) oh[d] *= inv_sum;
            }
        }

        // 4. Attention output projection + gated residual
        matmul_batch(L.attn_out.data, L.attn_out.type, attn_out.data(), nullptr, proj_out.data(), seq, dim, dim);
        for (int s = 0; s < seq; ++s) {
            float* hs = hidden.data() + static_cast<size_t>(s) * dim;
            const float* po = proj_out.data() + static_cast<size_t>(s) * dim;
            for (int d = 0; d < dim; ++d) hs[d] += gate_msa[d] * po[d];
        }

        // 5. norm2 + modulate -> GELU-tanh MLP -> gated residual
        for (int s = 0; s < seq; ++s) {
            float* nb = norm_buf.data() + static_cast<size_t>(s) * dim;
            layer_norm_no_bias(nb, hidden.data() + static_cast<size_t>(s) * dim, L.norm2.data(), dim, 1e-5f);
            for (int d = 0; d < dim; ++d) nb[d] = nb[d] * (1.0f + scale_mlp[d]) + shift_mlp[d];
        }
        matmul_batch(L.mlp0.data, L.mlp0.type, norm_buf.data(), L.mlp0_bias.data(), mlp_mid.data(), seq, mlp_dim, dim);
        gelu_tanh(mlp_mid.data(), seq * mlp_dim);
        matmul_batch(L.mlp2.data, L.mlp2.type, mlp_mid.data(), L.mlp2_bias.data(), proj_out.data(), seq, dim, mlp_dim);
        for (int s = 0; s < seq; ++s) {
            float* hs = hidden.data() + static_cast<size_t>(s) * dim;
            const float* po = proj_out.data() + static_cast<size_t>(s) * dim;
            for (int d = 0; d < dim; ++d) hs[d] += gate_mlp[d] * po[d];
        }
    }

    if (collect_kv) {
        x0_kv.used = std::max(x0_kv.used, pos_offset + seq);
    }

    // Save pre-final-norm latent for LDDM loopholing before FinalNorm!
    if (out_latent) {
        *out_latent = hidden;
    }

    // FinalNorm + adaLN modulation
    if (!collect_kv) {
        std::vector<float> fmod(static_cast<size_t>(2) * dim);
        for (int r = 0; r < 2 * dim; ++r) {
            fmod[r] = vec_dot_f32_f32(final_adaln_w.data() + static_cast<size_t>(r) * cond_dim, base_cond, cond_dim) + final_adaln_b[r];
        }
        const float* fshift = fmod.data();
        const float* fscale = fmod.data() + dim;
        for (int s = 0; s < seq; ++s) {
            float* hs = hidden.data() + static_cast<size_t>(s) * dim;
            std::vector<float> tmp(static_cast<size_t>(dim));
            layer_norm_no_bias(tmp.data(), hs, final_norm_w.data(), dim, 1e-5f);
            for (int d = 0; d < dim; ++d) hs[d] = tmp[d] * (1.0f + fscale[d]) + fshift[d];
        }
    }
}

// ============================================================================
// Block-Diffusion Generation with Confidence-Gated Speculative Multi-Commit
// ============================================================================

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

    uint64_t rng = params.seed ? params.seed
                 : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

    // 1. Prefill clean prompt prefix into X0KVCache
    auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<float> hidden(static_cast<size_t>(p_len) * dim);
        const size_t emb_stride = ggml_row_bytes(tok_embeddings.type, static_cast<size_t>(dim));
        for (int i = 0; i < p_len; ++i) {
            int32_t tid = std::max(0, std::min(vocab_size - 1, x0[i]));
            dequantize_row(static_cast<const uint8_t*>(tok_embeddings.data) + static_cast<size_t>(tid) * emb_stride,
                           tok_embeddings.type, hidden.data() + static_cast<size_t>(i) * dim, dim);
        }
        run_backbone(hidden, p_len, 0, 0.0f, n_loops, true, nullptr, nullptr, rng);
        st.forward_passes++;
    }
    auto t1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Confidence threshold for fast multi-token parallel commit
    float conf_thresh = params.basil_conf_thresh;
    int max_commit_per_step = 1;
    if (params.basil_mode == FREAKY_BASIL_MODE_FAST) {
        if (conf_thresh <= 0.0f) conf_thresh = 0.86f;
        max_commit_per_step = 6;
    } else if (params.basil_mode == FREAKY_BASIL_MODE_BALANCED) {
        if (conf_thresh <= 0.0f) conf_thresh = 0.94f;
        max_commit_per_step = 3;
    } else {
        conf_thresh = 2.0f; // Stepwise: strictly 1 token per step
        max_commit_per_step = 1;
    }

    // Precompute noise schedule alpha_t for steps 0..block_size
    std::vector<float> alphas(static_cast<size_t>(block_size) + 1);
    for (int s = 0; s <= block_size; ++s) {
        float t = 1.0f - static_cast<float>(s) / static_cast<float>(block_size);
        alphas[s] = noise_eps + (1.0f - noise_eps) * (1.0f - t);
    }

    auto td0 = std::chrono::steady_clock::now();
    const int n_gen_blocks = (budget + block_size - 1) / block_size;
    std::vector<float> open_hidden;
    std::vector<float> open_logits;
    const size_t emb_stride = ggml_row_bytes(tok_embeddings.type, static_cast<size_t>(dim));

    bool hit_stop = false;
    bool aborted = false;

    for (int b = 0; b < n_gen_blocks && !hit_stop && !aborted; ++b) {
        const int lo = p_len + b * block_size;
        if (lo + block_size > x0_kv.max_ctx) break;

        // Initialize 32-token noisy block with uniform random token IDs
        std::vector<int32_t> xt(static_cast<size_t>(block_size));
        std::vector<int32_t> preview_xt(static_cast<size_t>(block_size));
        std::vector<float> conf(static_cast<size_t>(block_size), 0.0f);
        std::vector<uint8_t> frozen(static_cast<size_t>(block_size), 0);
        for (int i = 0; i < block_size; ++i) {
            xt[i] = static_cast<int32_t>(xorshift64(rng) % static_cast<uint64_t>(vocab_size));
            preview_xt[i] = xt[i];
        }

        std::vector<float> latent_cur;
        bool has_latent = false;
        int n_open = block_size;
        int step = 0;

        while (n_open > 0) {
            const int sched_idx = std::min(step, block_size);
            const float sigma = -std::log(std::max(alphas[sched_idx], 1e-12f));

            // Embed current noisy block
            std::vector<float> hidden(static_cast<size_t>(block_size) * dim);
            for (int i = 0; i < block_size; ++i) {
                int32_t tid = std::max(0, std::min(vocab_size - 1, xt[i]));
                dequantize_row(static_cast<const uint8_t*>(tok_embeddings.data) + static_cast<size_t>(tid) * emb_stride,
                               tok_embeddings.type, hidden.data() + static_cast<size_t>(i) * dim, dim);
            }

            std::vector<float> latent_next;
            run_backbone(hidden, block_size, lo, sigma, n_loops, false,
                         has_latent ? latent_cur.data() : nullptr, &latent_next, rng);
            latent_cur = std::move(latent_next);
            has_latent = true;
            st.forward_passes++;

            // Gather open (unfrozen) hidden states and run ONE batched lm_head projection!
            // Streams output.weight ONCE per step instead of N_open times (huge Zen3 DRAM speedup!)
            std::vector<int> open_pos;
            open_pos.reserve(static_cast<size_t>(n_open));
            for (int p = 0; p < block_size; ++p) if (!frozen[p]) open_pos.push_back(p);

            open_hidden.resize(open_pos.size() * static_cast<size_t>(dim));
            for (size_t oi = 0; oi < open_pos.size(); ++oi) {
                std::memcpy(open_hidden.data() + oi * dim,
                            hidden.data() + static_cast<size_t>(open_pos[oi]) * dim,
                            static_cast<size_t>(dim) * sizeof(float));
            }
            open_logits.resize(open_pos.size() * static_cast<size_t>(vocab_size));
            matmul_batch(output_weight.data, output_weight.type, open_hidden.data(), nullptr,
                         open_logits.data(), static_cast<int>(open_pos.size()), vocab_size, dim);

            std::vector<int32_t> drawn(static_cast<size_t>(block_size), 0);
            std::vector<float> scores(static_cast<size_t>(block_size), -1.0f);

            const int n_threads = get_engine_threads();
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(n_threads) if(open_pos.size() >= 4)
#endif
            for (size_t oi = 0; oi < open_pos.size(); ++oi) {
                const int p = open_pos[oi];
                const float* lv = open_logits.data() + oi * static_cast<size_t>(vocab_size);
                float mx = lv[0];
                int32_t best = 0;
                for (int32_t v = 1; v < vocab_size; ++v) {
                    if (lv[v] > mx) { mx = lv[v]; best = v; }
                }
                double sum_e = 0.0;
                for (int32_t v = 0; v < vocab_size; ++v) {
                    sum_e += std::exp(static_cast<double>(lv[v] - mx));
                }
                float prob = static_cast<float>(1.0 / (sum_e > 0.0 ? sum_e : 1.0));
                drawn[p] = best;
                scores[p] = prob;
                conf[p] = prob;
            }

            // Rank open positions by confidence descending
            std::sort(open_pos.begin(), open_pos.end(), [&](int a, int c) { return scores[a] > scores[c]; });

            // Commit top-1 + high-confidence peers up to max_commit_per_step.
            // CRITICAL: unfrozen positions KEEP their original noise in `xt` (exact DuoDiT training distribution!),
            // while `preview_xt` carries live argmax drafts for TUI crystallization visualization!
            int committed_this_step = 0;
            for (int p : open_pos) {
                preview_xt[p] = drawn[p];
                if (committed_this_step == 0 || (committed_this_step < max_commit_per_step && scores[p] >= conf_thresh)) {
                    xt[p] = drawn[p];
                    frozen[p] = 1;
                    conf[p] = std::max(conf[p], 0.99f);
                    committed_this_step++;
                    n_open--;
                }
            }
            step += committed_this_step;

            // Fire live diffusion visualizer callback!
            if (diff_cb) {
                int stop_req = diff_cb(preview_xt.data(), conf.data(), frozen.data(), block_size, b, step, st.generated_tokens, user_data);
                if (stop_req != 0) {
                    aborted = true;
                    st.stopped_by_user = 1;
                    break;
                }
            }
        }

        if (aborted) break;

        // Emit committed tokens in order, stopping on <|im_end|> or user stop tokens
        for (int p = 0; p < block_size; ++p) {
            int32_t tid = xt[p];
            bool is_stop = (tid == stop_token_id || tid == info.eos_token_id);
            for (int s = 0; s < params.n_stop_tokens && s < 8; ++s) {
                if (tid == params.stop_tokens[s]) { is_stop = true; break; }
            }
            if (is_stop) {
                hit_stop = true;
                break;
            }
            if (tid == pad_token_id) continue;
            st.generated_tokens++;
            if (commit_cb) {
                int stop_req = commit_cb(tid, 0, user_data);
                if (stop_req != 0) {
                    aborted = true;
                    st.stopped_by_user = 1;
                    break;
                }
            }
            if (st.generated_tokens >= budget) {
                hit_stop = true;
                break;
            }
        }

        // Extend clean X0KVCache with this finished block if more blocks remain
        if (!hit_stop && !aborted && (b + 1) < n_gen_blocks) {
            std::vector<float> hidden(static_cast<size_t>(block_size) * dim);
            for (int i = 0; i < block_size; ++i) {
                int32_t tid = std::max(0, std::min(vocab_size - 1, xt[i]));
                dequantize_row(static_cast<const uint8_t*>(tok_embeddings.data) + static_cast<size_t>(tid) * emb_stride,
                               tok_embeddings.type, hidden.data() + static_cast<size_t>(i) * dim, dim);
            }
            run_backbone(hidden, block_size, lo, 0.0f, n_loops, true, nullptr, nullptr, rng);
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
