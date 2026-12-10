#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

namespace freaky {

// GGML tensor type IDs matching upstream GGUF v2/v3 spec
enum GgmlType : uint32_t {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15,
    GGML_TYPE_BF16 = 30
};

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

struct BlockQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 must be 20 bytes");

struct BlockQ5_0 {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");

struct BlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 must be 24 bytes");

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");
#pragma pack(pop)

// Runtime fast activation block for AVX2 int8 dot products (32-element block, 64-byte cache-line aligned)
struct alignas(64) BlockQ8Act {
    int8_t qs[32];    // offset 0: 32-byte aligned! clamped to [-127, 127]
    float d;          // scale
    float sum_d;      // d * sum(qs[0..31])
    float sum_d_lo;   // d * sum(qs[0..15])  (for Q6_K 16-elem sub-blocks)
    float sum_d_hi;   // d * sum(qs[16..31]) (for Q6_K 16-elem sub-blocks)
};

inline size_t ggml_block_size(GgmlType t) {
    switch (t) {
        case GGML_TYPE_F32:  return 1;
        case GGML_TYPE_F16:  return 1;
        case GGML_TYPE_BF16: return 1;
        case GGML_TYPE_Q4_0: return 32;
        case GGML_TYPE_Q4_1: return 32;
        case GGML_TYPE_Q5_0: return 32;
        case GGML_TYPE_Q5_1: return 32;
        case GGML_TYPE_Q8_0: return 32;
        case GGML_TYPE_Q4_K: return 256;
        case GGML_TYPE_Q5_K: return 256;
        case GGML_TYPE_Q6_K: return 256;
        default: return 0;
    }
}

inline size_t ggml_type_bytes(GgmlType t) {
    switch (t) {
        case GGML_TYPE_F32:  return 4;
        case GGML_TYPE_F16:  return 2;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_Q4_0: return sizeof(BlockQ4_0);
        case GGML_TYPE_Q4_1: return sizeof(BlockQ4_1);
        case GGML_TYPE_Q5_0: return sizeof(BlockQ5_0);
        case GGML_TYPE_Q5_1: return sizeof(BlockQ5_1);
        case GGML_TYPE_Q8_0: return sizeof(BlockQ8_0);
        case GGML_TYPE_Q4_K: return sizeof(BlockQ4_K);
        case GGML_TYPE_Q5_K: return sizeof(BlockQ5_K);
        case GGML_TYPE_Q6_K: return sizeof(BlockQ6_K);
        default: return 0;
    }
}

inline size_t ggml_row_bytes(GgmlType t, size_t cols) {
    size_t bs = ggml_block_size(t);
    if (bs == 0) return 0;
    return (cols / bs) * ggml_type_bytes(t);
}

inline const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GGML_TYPE_F32:  return "F32";
        case GGML_TYPE_F16:  return "F16";
        case GGML_TYPE_BF16: return "BF16";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q4_1: return "Q4_1";
        case GGML_TYPE_Q5_0: return "Q5_0";
        case GGML_TYPE_Q5_1: return "Q5_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        default: return "UNKNOWN";
    }
}

// Fast FP16 / BF16 conversions
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline uint16_t fp32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round to nearest even
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Online activation quantization (FP32 -> BlockQ8Act, 32-elem blocks)
void quantize_act_q8(const float* x, BlockQ8Act* out, int n);

// Weight quantization helpers (for Basil-1B BF16 -> Q4_0 / Q8_0 FCQ cache)
void quantize_row_q4_0(const float* x, BlockQ4_0* out, int n);
void quantize_row_q8_0(const float* x, BlockQ8_0* out, int n);

// Row dequantization (embeddings, norms, reference checks)
void dequantize_row(const void* src, GgmlType type, float* dst, int n);

// Core AVX2+FMA+F16C dot products (pre-quantized Q8 activation or raw FP32)
float vec_dot_q4_0_q8(const BlockQ4_0* w, const BlockQ8Act* x, int n);
float vec_dot_q4_1_q8(const BlockQ4_1* w, const BlockQ8Act* x, int n);
float vec_dot_q5_0_q8(const BlockQ5_0* w, const BlockQ8Act* x, int n);
float vec_dot_q5_1_q8(const BlockQ5_1* w, const BlockQ8Act* x, int n);
float vec_dot_q8_0_q8(const BlockQ8_0* w, const BlockQ8Act* x, int n);
float vec_dot_q4_k_q8(const BlockQ4_K* w, const BlockQ8Act* x, int n);
float vec_dot_q5_k_q8(const BlockQ5_K* w, const BlockQ8Act* x, int n);
float vec_dot_q6_k_q8(const BlockQ6_K* w, const BlockQ8Act* x, int n);
float vec_dot_f16_f32(const uint16_t* w, const float* x, int n);
float vec_dot_bf16_f32(const uint16_t* w, const float* x, int n);
float vec_dot_f32_f32(const float* w, const float* x, int n);

// Matrix-vector multiply: y[out_dim] = W[out_dim, in_dim] * x[in_dim] (+ optional bias)
// Uses 2-row/4-row unrolling + OpenMP physical-core parallelism
void matvec(
    const void* W,
    GgmlType wtype,
    const float* x,
    const BlockQ8Act* x_q8, // optional pre-quantized x (computed if null and wtype is quantized)
    const float* bias,      // optional [out_dim]
    float* y,
    int out_dim,
    int in_dim
);

// Batched matrix-matrix multiply for prompt prefill & Basil 32-token blocks:
// Y[seq, out_dim] = X[seq, in_dim] * W^T (+ optional bias)
void matmul_batch(
    const void* W,
    GgmlType wtype,
    const float* X,
    const float* bias,
    float* Y,
    int seq_len,
    int out_dim,
    int in_dim
);

// Normalization & activation kernels
void rms_norm(float* out, const float* x, const float* weight, int n, float eps);
void layer_norm_no_bias(float* out, const float* x, const float* weight, int n, float eps);
void silu_mul(float* gate, const float* up, int n);
void gelu_tanh(float* x, int n);
void softmax_inplace(float* x, int n);

// RoPE: norm_interleaved=true (Llama/Nanbeige) vs false (NeoX/Qwen/Basil half-split)
void apply_rope_single(
    float* vec, int n_heads, int head_dim, int rope_dim,
    int pos, float freq_base, bool norm_interleaved
);

// Quantized KV cache dot & weighted-value accumulate (Q8_0 and F16)
void kv_quantize_q8_0(const float* src, BlockQ8_0* dst, int dim);
void kv_dequantize_q8_0(const BlockQ8_0* src, float* dst, int dim);
float kv_dot_q8_0(const float* q, const BlockQ8_0* k, int head_dim);
void kv_accum_q8_0(float* out, float weight, const BlockQ8_0* v, int head_dim);

void kv_quantize_f16(const float* src, uint16_t* dst, int dim);
float kv_dot_f16(const float* q, const uint16_t* k, int head_dim);
void kv_accum_f16(float* out, float weight, const uint16_t* v, int head_dim);

// Thread control & hardware detection
int detect_physical_cores();
void set_engine_threads(int n);
int get_engine_threads();

} // namespace freaky
