#pragma once

#include "simd_kernels.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace freaky {

struct GgufTensor {
    std::string name;
    GgmlType type = GGML_TYPE_F32;
    std::vector<int64_t> dims;
    uint64_t offset = 0;
    const void* data = nullptr;
    size_t nbytes = 0;
};

struct GgufFile {
    int fd = -1;
    void* mmap_ptr = nullptr;
    size_t mmap_size = 0;
    uint32_t version = 0;
    uint64_t data_offset = 0;

    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, int64_t> kv_int;
    std::unordered_map<std::string, double> kv_float;
    std::unordered_map<std::string, bool> kv_bool;

    // Tokenizer arrays (if present in GGUF)
    std::vector<std::string> tok_tokens;
    std::vector<float> tok_scores;
    std::vector<int32_t> tok_types;
    std::vector<std::string> tok_merges;

    std::unordered_map<std::string, GgufTensor> tensors;

    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool load(const std::string& path, std::string& err);
    void close();

    const GgufTensor* find_tensor(const std::string& name) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    int64_t get_int(const std::string& key, int64_t def = 0) const;
    double get_float(const std::string& key, double def = 0.0) const;
    bool get_bool(const std::string& key, bool def = false) const;

    // Export embedded tokenizer metadata as JSON for the Rust harness
    std::string export_tokenizer_json() const;
};

} // namespace freaky
