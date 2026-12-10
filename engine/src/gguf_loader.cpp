#include "gguf_loader.hpp"

#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace freaky {

namespace {

enum GgufValType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

struct Cursor {
    const uint8_t* ptr;
    size_t size;
    size_t pos = 0;

    bool has(size_t n) const { return pos <= size && n <= (size - pos); }

    template <typename T>
    bool read(T& out) {
        if (!has(sizeof(T))) return false;
        std::memcpy(&out, ptr + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_str(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > size - pos) return false;
        out.assign(reinterpret_cast<const char*>(ptr + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip_scalar(uint32_t vt) {
        switch (vt) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:    if (!has(1)) return false; pos += 1; return true;
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:   if (!has(2)) return false; pos += 2; return true;
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32: if (!has(4)) return false; pos += 4; return true;
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64: if (!has(8)) return false; pos += 8; return true;
            case GGUF_TYPE_STRING: {
                uint64_t len = 0;
                if (!read(len) || !has(static_cast<size_t>(len))) return false;
                pos += static_cast<size_t>(len);
                return true;
            }
            default: return false;
        }
    }

    bool skip_val(uint32_t vt, int depth = 0) {
        if (depth > 8) return false;
        if (vt == GGUF_TYPE_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!read(et) || !read(cnt) || cnt > 10000000ULL) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_val(et, depth + 1)) return false;
            }
            return true;
        }
        return skip_scalar(vt);
    }
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

} // namespace

GgufFile::~GgufFile() { close(); }

void GgufFile::close() {
    if (mmap_ptr && mmap_ptr != MAP_FAILED) {
        munmap(mmap_ptr, mmap_size);
    }
    mmap_ptr = nullptr;
    mmap_size = 0;
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool GgufFile::load(const std::string& path, std::string& err) {
    close();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open GGUF file: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        err = "Invalid or empty GGUF file: " + path;
        close();
        return false;
    }
    mmap_size = static_cast<size_t>(st.st_size);
    mmap_ptr = mmap(nullptr, mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mmap_ptr == MAP_FAILED) {
        mmap_ptr = nullptr;
        err = "mmap failed for GGUF file: " + path;
        close();
        return false;
    }
    madvise(mmap_ptr, mmap_size, MADV_NORMAL);
#ifdef MADV_HUGEPAGE
    madvise(mmap_ptr, mmap_size, MADV_HUGEPAGE);
#endif

    Cursor cur{static_cast<const uint8_t*>(mmap_ptr), mmap_size, 0};
    if (!cur.has(4) || std::memcmp(cur.ptr, "GGUF", 4) != 0) {
        err = "Not a valid GGUF file (bad magic)";
        close();
        return false;
    }
    cur.pos = 4;

    uint64_t n_tensors = 0, n_kv = 0;
    if (!cur.read(version) || !cur.read(n_tensors) || !cur.read(n_kv)) {
        err = "Truncated GGUF header";
        close();
        return false;
    }
    if (version < 2 || version > 3) {
        err = "Unsupported GGUF version: " + std::to_string(version);
        close();
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!cur.read_str(key) || !cur.read(vt)) {
            err = "Corrupt GGUF KV metadata";
            close();
            return false;
        }
        if (vt == GGUF_TYPE_STRING) {
            std::string v;
            if (!cur.read_str(v)) { err = "Truncated string KV: " + key; close(); return false; }
            kv_str[key] = std::move(v);
        } else if (vt == GGUF_TYPE_BOOL) {
            uint8_t b = 0;
            if (!cur.read(b)) { err = "Truncated bool KV"; close(); return false; }
            kv_bool[key] = (b != 0);
        } else if (vt == GGUF_TYPE_UINT8) {
            uint8_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = v;
        } else if (vt == GGUF_TYPE_INT8) {
            int8_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = v;
        } else if (vt == GGUF_TYPE_UINT16) {
            uint16_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = v;
        } else if (vt == GGUF_TYPE_INT16) {
            int16_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = v;
        } else if (vt == GGUF_TYPE_UINT32) {
            uint32_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = v;
        } else if (vt == GGUF_TYPE_INT32) {
            int32_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = v;
        } else if (vt == GGUF_TYPE_UINT64) {
            uint64_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = static_cast<int64_t>(v);
        } else if (vt == GGUF_TYPE_INT64) {
            int64_t v = 0; if (!cur.read(v)) { close(); return false; }
            kv_int[key] = v;
        } else if (vt == GGUF_TYPE_FLOAT32) {
            float v = 0; if (!cur.read(v)) { close(); return false; }
            kv_float[key] = v;
        } else if (vt == GGUF_TYPE_FLOAT64) {
            double v = 0; if (!cur.read(v)) { close(); return false; }
            kv_float[key] = v;
        } else if (vt == GGUF_TYPE_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!cur.read(et) || !cur.read(cnt)) { err = "Truncated array KV: " + key; close(); return false; }
            if (key == "tokenizer.ggml.tokens" && et == GGUF_TYPE_STRING) {
                tok_tokens.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) {
                    std::string s;
                    if (!cur.read_str(s)) { close(); return false; }
                    tok_tokens.push_back(std::move(s));
                }
            } else if (key == "tokenizer.ggml.scores" && et == GGUF_TYPE_FLOAT32) {
                tok_scores.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) {
                    float f = 0;
                    if (!cur.read(f)) { close(); return false; }
                    tok_scores.push_back(f);
                }
            } else if (key == "tokenizer.ggml.token_type" && et == GGUF_TYPE_INT32) {
                tok_types.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) {
                    int32_t ti = 0;
                    if (!cur.read(ti)) { close(); return false; }
                    tok_types.push_back(ti);
                }
            } else if (key == "tokenizer.ggml.merges" && et == GGUF_TYPE_STRING) {
                tok_merges.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) {
                    std::string s;
                    if (!cur.read_str(s)) { close(); return false; }
                    tok_merges.push_back(std::move(s));
                }
            } else {
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!cur.skip_val(et)) { close(); return false; }
                }
            }
        } else {
            err = "Unknown GGUF KV type " + std::to_string(vt) + " for key " + key;
            close();
            return false;
        }
    }

    std::vector<GgufTensor> parsed;
    parsed.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t n_dims = 0;
        uint32_t ttype = 0;
        if (!cur.read_str(t.name) || !cur.read(n_dims) || n_dims > 8) {
            err = "Corrupt tensor header in GGUF";
            close();
            return false;
        }
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!cur.read(dim)) { close(); return false; }
            t.dims[d] = static_cast<int64_t>(dim);
        }
        if (!cur.read(ttype) || !cur.read(t.offset)) {
            err = "Corrupt tensor type/offset";
            close();
            return false;
        }
        t.type = static_cast<GgmlType>(ttype);
        size_t bs = ggml_block_size(t.type);
        size_t tb = ggml_type_bytes(t.type);
        if (bs == 0 || tb == 0) {
            err = "Unsupported GGUF tensor type " + std::to_string(ttype) + " for " + t.name;
            close();
            return false;
        }
        uint64_t n_elems = 1;
        for (int64_t d : t.dims) {
            if (d <= 0 || static_cast<uint64_t>(d) > (UINT64_MAX / n_elems)) {
                err = "Invalid/overflowing tensor dimension for " + t.name;
                close();
                return false;
            }
            n_elems *= static_cast<uint64_t>(d);
        }
        if (n_elems % bs != 0 || (n_elems / bs) > (UINT64_MAX / tb)) {
            err = "Invalid tensor block alignment/size for " + t.name;
            close();
            return false;
        }
        t.nbytes = static_cast<size_t>((n_elems / bs) * tb);
        parsed.push_back(std::move(t));
    }

    uint64_t alignment = static_cast<uint64_t>(get_int("general.alignment", 32));
    if (alignment == 0 || alignment > 65536) alignment = 32;
    if (cur.pos > UINT64_MAX - alignment) {
        err = "GGUF header alignment overflow";
        close();
        return false;
    }
    data_offset = ((cur.pos + alignment - 1) / alignment) * alignment;
    if (data_offset > mmap_size) {
        err = "GGUF data offset exceeds file size";
        close();
        return false;
    }

    const auto* base = static_cast<const uint8_t*>(mmap_ptr);
    const size_t avail = mmap_size - static_cast<size_t>(data_offset);
    for (auto& t : parsed) {
        if (t.offset > avail || t.nbytes > avail - static_cast<size_t>(t.offset)) {
            err = "Tensor out of file bounds: " + t.name;
            close();
            return false;
        }
        t.data = base + data_offset + t.offset;
        tensors[t.name] = std::move(t);
    }

    return true;
}

const GgufTensor* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

std::string GgufFile::get_str(const std::string& key, const std::string& def) const {
    auto it = kv_str.find(key);
    return it == kv_str.end() ? def : it->second;
}

int64_t GgufFile::get_int(const std::string& key, int64_t def) const {
    auto it = kv_int.find(key);
    return it == kv_int.end() ? def : it->second;
}

double GgufFile::get_float(const std::string& key, double def) const {
    auto it = kv_float.find(key);
    return it == kv_float.end() ? def : it->second;
}

bool GgufFile::get_bool(const std::string& key, bool def) const {
    auto it = kv_bool.find(key);
    return it == kv_bool.end() ? def : it->second;
}

std::string GgufFile::export_tokenizer_json() const {
    std::ostringstream oss;
    oss << "{";
    oss << "\"model\":\"" << json_escape(get_str("tokenizer.ggml.model", "llama")) << "\",";
    oss << "\"pre\":\"" << json_escape(get_str("tokenizer.ggml.pre", "default")) << "\",";
    oss << "\"bos_token_id\":" << get_int("tokenizer.ggml.bos_token_id", 1) << ",";
    oss << "\"eos_token_id\":" << get_int("tokenizer.ggml.eos_token_id", 2) << ",";
    oss << "\"pad_token_id\":" << get_int("tokenizer.ggml.padding_token_id", 0) << ",";
    oss << "\"unk_token_id\":" << get_int("tokenizer.ggml.unknown_token_id", 0) << ",";
    oss << "\"add_bos_token\":" << (get_bool("tokenizer.ggml.add_bos_token", false) ? "true" : "false") << ",";
    oss << "\"add_space_prefix\":" << (get_bool("tokenizer.ggml.add_space_prefix", true) ? "true" : "false") << ",";
    oss << "\"chat_template\":\"" << json_escape(get_str("tokenizer.chat_template", "")) << "\",";

    oss << "\"tokens\":[";
    for (size_t i = 0; i < tok_tokens.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << json_escape(tok_tokens[i]) << "\"";
    }
    oss << "],\"scores\":[";
    for (size_t i = 0; i < tok_scores.size(); ++i) {
        if (i > 0) oss << ",";
        oss << tok_scores[i];
    }
    oss << "],\"token_types\":[";
    for (size_t i = 0; i < tok_types.size(); ++i) {
        if (i > 0) oss << ",";
        oss << tok_types[i];
    }
    oss << "],\"merges\":[";
    for (size_t i = 0; i < tok_merges.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << json_escape(tok_merges[i]) << "\"";
    }
    oss << "]}";
    return oss.str();
}

} // namespace freaky
