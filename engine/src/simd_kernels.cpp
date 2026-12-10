#include "simd_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace freaky {

static std::atomic<int> g_engine_threads{0};

int detect_physical_cores() {
    // Parse Linux /sys/devices/system/cpu/cpu*/topology/core_id for exact Zen 3 physical core count
    std::set<std::pair<int, int>> unique_cores;
    for (int cpu = 0; cpu < 256; ++cpu) {
        std::string pkg_path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id";
        std::string cid_path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id";
        std::ifstream fp(pkg_path), fc(cid_path);
        int pkg = 0, cid = 0;
        if (fp >> pkg && fc >> cid) {
            unique_cores.insert({pkg, cid});
        }
    }
    if (!unique_cores.empty()) {
        return static_cast<int>(unique_cores.size());
    }
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(1, hw / 2);
}

void set_engine_threads(int n) {
    if (n <= 0) {
        n = detect_physical_cores();
    }
    g_engine_threads.store(n, std::memory_order_relaxed);
#if defined(_OPENMP)
    omp_set_num_threads(n);
#endif
}

int get_engine_threads() {
    int t = g_engine_threads.load(std::memory_order_relaxed);
    if (t <= 0) {
        t = detect_physical_cores();
        g_engine_threads.store(t, std::memory_order_relaxed);
#if defined(_OPENMP)
        omp_set_num_threads(t);
#endif
    }
    return t;
}

// ============================================================================
// FP16 <-> FP32 Conversion (F16C hardware when available, IEEE-754 fallback)
// ============================================================================

float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

uint16_t fp32_to_fp16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp   = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

// ============================================================================
// Online Activation Quantization (FP32 -> BlockQ8Act)
// ============================================================================

void quantize_act_q8(const float* x, BlockQ8Act* out, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + i * 32;
        float amax = 0.0f;
#if defined(__AVX2__)
        __m256 sign_mask = _mm256_set1_ps(-0.0f);
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 0));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 24));
        __m256 vm = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 hi = _mm256_extractf128_ps(vm, 1);
        __m128 lo = _mm256_castps256_ps128(vm);
        __m128 m4 = _mm_max_ps(lo, hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        amax = _mm_cvtss_f32(m4);
#else
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
#endif
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = d;
        int sum_lo = 0;
        int sum_hi = 0;
        for (int j = 0; j < 16; ++j) {
            int q = static_cast<int>(std::lrintf(src[j] * id));
            q = std::max(-127, std::min(127, q));
            out[i].qs[j] = static_cast<int8_t>(q);
            sum_lo += q;
        }
        for (int j = 16; j < 32; ++j) {
            int q = static_cast<int>(std::lrintf(src[j] * id));
            q = std::max(-127, std::min(127, q));
            out[i].qs[j] = static_cast<int8_t>(q);
            sum_hi += q;
        }
        out[i].sum_d_lo = d * static_cast<float>(sum_lo);
        out[i].sum_d_hi = d * static_cast<float>(sum_hi);
        out[i].sum_d = out[i].sum_d_lo + out[i].sum_d_hi;
    }
}

// ============================================================================
// Weight Quantization (FP32 -> Q4_0 / Q8_0 for Basil-1B FCQ fast CPU format)
// ============================================================================

void quantize_row_q4_0(const float* x, BlockQ4_0* out, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + i * 32;
        float amax = 0.0f;
        float max_v = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float v = src[j];
            float av = std::fabs(v);
            if (av > amax) {
                amax = av;
                max_v = v;
            }
        }
        const float d = max_v / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = fp32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            int x0 = std::min(15, std::max(0, static_cast<int>(src[j] * id + 8.5f)));
            int x1 = std::min(15, std::max(0, static_cast<int>(src[j + 16] * id + 8.5f)));
            out[i].qs[j] = static_cast<uint8_t>(x0 | (x1 << 4));
        }
    }
}

void quantize_row_q8_0(const float* x, BlockQ8_0* out, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = std::fabs(src[j]);
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::lrintf(src[j] * id));
            out[i].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
}

// ============================================================================
// K-Quant Scale/Min Unpacking (exact GGML get_scale_min_k4)
// ============================================================================

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ============================================================================
// Row Dequantization (all formats -> FP32)
// ============================================================================

void dequantize_row(const void* src, GgmlType type, float* dst, int n) {
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            return;
        case GGML_TYPE_F16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int i = 0; i < n; ++i) dst[i] = fp16_to_fp32(p[i]);
            return;
        }
        case GGML_TYPE_BF16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int i = 0; i < n; ++i) dst[i] = bf16_to_fp32(p[i]);
            return;
        }
        case GGML_TYPE_Q4_0: {
            const auto* b = static_cast<const BlockQ4_0*>(src);
            const int nb = n / 32;
            for (int i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 16; ++j) {
                    int x0 = (b[i].qs[j] & 0x0F) - 8;
                    int x1 = (b[i].qs[j] >> 4) - 8;
                    dst[i * 32 + j]      = x0 * d;
                    dst[i * 32 + j + 16] = x1 * d;
                }
            }
            return;
        }
        case GGML_TYPE_Q4_1: {
            const auto* b = static_cast<const BlockQ4_1*>(src);
            const int nb = n / 32;
            for (int i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                float m = fp16_to_fp32(b[i].m);
                for (int j = 0; j < 16; ++j) {
                    int x0 = b[i].qs[j] & 0x0F;
                    int x1 = b[i].qs[j] >> 4;
                    dst[i * 32 + j]      = x0 * d + m;
                    dst[i * 32 + j + 16] = x1 * d + m;
                }
            }
            return;
        }
        case GGML_TYPE_Q5_0: {
            const auto* b = static_cast<const BlockQ5_0*>(src);
            const int nb = n / 32;
            for (int i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                uint32_t qh;
                std::memcpy(&qh, b[i].qh, sizeof(qh));
                for (int j = 0; j < 16; ++j) {
                    int xh0 = ((qh >> j) & 1u) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    int x0 = ((b[i].qs[j] & 0x0F) | xh0) - 16;
                    int x1 = ((b[i].qs[j] >> 4) | xh1) - 16;
                    dst[i * 32 + j]      = x0 * d;
                    dst[i * 32 + j + 16] = x1 * d;
                }
            }
            return;
        }
        case GGML_TYPE_Q5_1: {
            const auto* b = static_cast<const BlockQ5_1*>(src);
            const int nb = n / 32;
            for (int i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                float m = fp16_to_fp32(b[i].m);
                uint32_t qh;
                std::memcpy(&qh, b[i].qh, sizeof(qh));
                for (int j = 0; j < 16; ++j) {
                    int xh0 = ((qh >> j) & 1u) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    int x0 = (b[i].qs[j] & 0x0F) | xh0;
                    int x1 = (b[i].qs[j] >> 4) | xh1;
                    dst[i * 32 + j]      = x0 * d + m;
                    dst[i * 32 + j + 16] = x1 * d + m;
                }
            }
            return;
        }
        case GGML_TYPE_Q8_0: {
            const auto* b = static_cast<const BlockQ8_0*>(src);
            const int nb = n / 32;
            for (int i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 32; ++j) {
                    dst[i * 32 + j] = b[i].qs[j] * d;
                }
            }
            return;
        }
        case GGML_TYPE_Q4_K: {
            const auto* b = static_cast<const BlockQ4_K*>(src);
            const int nb = n / 256;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                const float dmin = fp16_to_fp32(b[i].dmin);
                const uint8_t* q = b[i].qs;
                float* y = dst + i * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, b[i].scales, sc1, m1);
                    get_scale_min_k4(is + 1, b[i].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) y[l]      = d1 * (q[l] & 0x0F) - min1;
                    for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (q[l] >> 4)   - min2;
                    q += 32;
                    y += 64;
                    is += 2;
                }
            }
            return;
        }
        case GGML_TYPE_Q5_K: {
            const auto* b = static_cast<const BlockQ5_K*>(src);
            const int nb = n / 256;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                const float dmin = fp16_to_fp32(b[i].dmin);
                const uint8_t* ql = b[i].qs;
                const uint8_t* qh = b[i].qh;
                float* y = dst + i * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, b[i].scales, sc1, m1);
                    get_scale_min_k4(is + 1, b[i].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        int q1 = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                        int q2 = (ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                        y[l]      = d1 * q1 - min1;
                        y[l + 32] = d2 * q2 - min2;
                    }
                    ql += 32;
                    y += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case GGML_TYPE_Q6_K: {
            const auto* b = static_cast<const BlockQ6_K*>(src);
            const int nb = n / 256;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                const uint8_t* ql = b[i].ql;
                const uint8_t* qh = b[i].qh;
                const int8_t* sc  = b[i].scales;
                float* y = dst + i * 256;
                for (int n128 = 0; n128 < 256; n128 += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            std::memset(dst, 0, static_cast<size_t>(n) * sizeof(float));
            return;
    }
}

// ============================================================================
// Hand-Tuned AVX2 + FMA + F16C Integer & Float Dot Products
// ============================================================================

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline int32_t hsum128_epi32(__m128i v) {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Unsigned u8[32] dot Signed i8[32] -> int32 using vpmaddubsw + vpmaddwd
static inline int32_t dot_u8_i8_32(__m256i u, __m256i s) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, ones);
    return hsum256_epi32(p32);
}

// Unsigned u8[32] dot Signed i8[32] returning separate 16-elem lo and hi sums (for Q6_K)
static inline void dot_u8_i8_16x2(__m256i u, __m256i s, int32_t& lo_sum, int32_t& hi_sum) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, ones);
    lo_sum = hsum128_epi32(_mm256_castsi256_si128(p32));
    hi_sum = hsum128_epi32(_mm256_extracti128_si256(p32, 1));
}
#endif

float vec_dot_q4_0_q8(const BlockQ4_0* w, const BlockQ8Act* x, int n) {
    const int nb = n / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        __m128i lo  = _mm_and_si128(raw, mask_lo);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        __m256i qw  = _mm256_set_m128i(hi, lo);
        __m256i qx  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        int32_t idot = dot_u8_i8_32(qw, qx);
        acc += dw * (x[i].d * static_cast<float>(idot) - 8.0f * x[i].sum_d);
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        int32_t idot = 0;
        for (int j = 0; j < 16; ++j) {
            idot += static_cast<int32_t>(w[i].qs[j] & 0x0F) * x[i].qs[j];
            idot += static_cast<int32_t>(w[i].qs[j] >> 4) * x[i].qs[j + 16];
        }
        acc += dw * (x[i].d * static_cast<float>(idot) - 8.0f * x[i].sum_d);
    }
#endif
    return acc;
}

float vec_dot_q4_1_q8(const BlockQ4_1* w, const BlockQ8Act* x, int n) {
    const int nb = n / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        const float mw = fp16_to_fp32(w[i].m);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        __m128i lo  = _mm_and_si128(raw, mask_lo);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        __m256i qw  = _mm256_set_m128i(hi, lo);
        __m256i qx  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        int32_t idot = dot_u8_i8_32(qw, qx);
        acc += dw * x[i].d * static_cast<float>(idot) + mw * x[i].sum_d;
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        const float mw = fp16_to_fp32(w[i].m);
        int32_t idot = 0;
        for (int j = 0; j < 16; ++j) {
            idot += static_cast<int32_t>(w[i].qs[j] & 0x0F) * x[i].qs[j];
            idot += static_cast<int32_t>(w[i].qs[j] >> 4) * x[i].qs[j + 16];
        }
        acc += dw * x[i].d * static_cast<float>(idot) + mw * x[i].sum_d;
    }
#endif
    return acc;
}

float vec_dot_q5_0_q8(const BlockQ5_0* w, const BlockQ8Act* x, int n) {
    const int nb = n / 32;
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        uint32_t qh;
        std::memcpy(&qh, w[i].qh, sizeof(qh));
        int32_t idot = 0;
        for (int j = 0; j < 16; ++j) {
            int q0 = (w[i].qs[j] & 0x0F) | (((qh >> j) & 1u) << 4);
            int q1 = (w[i].qs[j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4);
            idot += q0 * x[i].qs[j] + q1 * x[i].qs[j + 16];
        }
        acc += dw * (x[i].d * static_cast<float>(idot) - 16.0f * x[i].sum_d);
    }
    return acc;
}

float vec_dot_q5_1_q8(const BlockQ5_1* w, const BlockQ8Act* x, int n) {
    const int nb = n / 32;
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        const float mw = fp16_to_fp32(w[i].m);
        uint32_t qh;
        std::memcpy(&qh, w[i].qh, sizeof(qh));
        int32_t idot = 0;
        for (int j = 0; j < 16; ++j) {
            int q0 = (w[i].qs[j] & 0x0F) | (((qh >> j) & 1u) << 4);
            int q1 = (w[i].qs[j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4);
            idot += q0 * x[i].qs[j] + q1 * x[i].qs[j + 16];
        }
        acc += dw * x[i].d * static_cast<float>(idot) + mw * x[i].sum_d;
    }
    return acc;
}

float vec_dot_q8_0_q8(const BlockQ8_0* w, const BlockQ8Act* x, int n) {
    const int nb = n / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d) * x[i].d;
        __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qs));
        __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        // Exact signed x signed via |w| (0..128u) and sign(x, w) (|x| <= 127, zero overflow!)
        __m256i aw = _mm256_sign_epi8(qw, qw);
        __m256i sx = _mm256_sign_epi8(qx, qw);
        __m256i p16 = _mm256_maddubs_epi16(aw, sx);
        __m256i p32 = _mm256_madd_epi16(p16, ones);
        acc += d * static_cast<float>(hsum256_epi32(p32));
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d) * x[i].d;
        int32_t idot = 0;
        for (int j = 0; j < 32; ++j) {
            idot += static_cast<int32_t>(w[i].qs[j]) * x[i].qs[j];
        }
        acc += d * static_cast<float>(idot);
    }
#endif
    return acc;
}

float vec_dot_q4_k_q8(const BlockQ4_K* w, const BlockQ8Act* x, int n) {
    const int nb = n / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vsum = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const float dmin = fp16_to_fp32(w[i].dmin);
        const uint8_t* qs = w[i].qs;
        const BlockQ8Act* xb = x + i * 8;
        float sum_min = 0.0f;
        int is = 0;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w[i].scales, sc2, m2);

            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i qlo = _mm256_and_si256(raw, mask_lo);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 0].qs));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 1].qs));

            __m256 p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), ones16));
            __m256 p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), ones16));

            vsum = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc1) * xb[2 * g + 0].d), p0, vsum);
            vsum = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc2) * xb[2 * g + 1].d), p1, vsum);
            sum_min += static_cast<float>(m1) * xb[2 * g + 0].sum_d
                     + static_cast<float>(m2) * xb[2 * g + 1].sum_d;

            qs += 32;
            is += 2;
        }
        acc -= dmin * sum_min;
    }
    acc += hsum256_ps(vsum);
#else
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const float dmin = fp16_to_fp32(w[i].dmin);
        const uint8_t* qs = w[i].qs;
        const BlockQ8Act* xb = x + i * 8;
        float sum_pos = 0.0f, sum_min = 0.0f;
        int is = 0;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w[i].scales, sc2, m2);
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; ++l) {
                d0 += static_cast<int32_t>(qs[l] & 0x0F) * xb[2 * g + 0].qs[l];
                d1 += static_cast<int32_t>(qs[l] >> 4)   * xb[2 * g + 1].qs[l];
            }
            sum_pos += sc1 * xb[2 * g + 0].d * d0 + sc2 * xb[2 * g + 1].d * d1;
            sum_min += m1 * xb[2 * g + 0].sum_d + m2 * xb[2 * g + 1].sum_d;
            qs += 32;
            is += 2;
        }
        acc += d * sum_pos - dmin * sum_min;
    }
#endif
    return acc;
}

float vec_dot_q5_k_q8(const BlockQ5_K* w, const BlockQ8Act* x, int n) {
    const int nb = n / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit16   = _mm256_set1_epi8(16);
    const __m256i zero    = _mm256_setzero_si256();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const float dmin = fp16_to_fp32(w[i].dmin);
        const uint8_t* qs = w[i].qs;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qh));
        const BlockQ8Act* xb = x + i * 8;
        float sum_pos = 0.0f;
        float sum_min = 0.0f;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w[i].scales, sc2, m2);

            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8(static_cast<char>(u1))), zero), bit16);
            __m256i h2 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8(static_cast<char>(u2))), zero), bit16);

            __m256i qlo = _mm256_or_si256(_mm256_and_si256(raw, mask_lo), h1);
            __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo), h2);

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 0].qs));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 1].qs));

            int32_t d0 = dot_u8_i8_32(qlo, x0);
            int32_t d1 = dot_u8_i8_32(qhi, x1);

            sum_pos += static_cast<float>(sc1) * xb[2 * g + 0].d * static_cast<float>(d0)
                     + static_cast<float>(sc2) * xb[2 * g + 1].d * static_cast<float>(d1);
            sum_min += static_cast<float>(m1) * xb[2 * g + 0].sum_d
                     + static_cast<float>(m2) * xb[2 * g + 1].sum_d;

            qs += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        acc += d * sum_pos - dmin * sum_min;
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const float dmin = fp16_to_fp32(w[i].dmin);
        const uint8_t* qs = w[i].qs;
        const uint8_t* qh = w[i].qh;
        const BlockQ8Act* xb = x + i * 8;
        float sum_pos = 0.0f, sum_min = 0.0f;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w[i].scales, sc2, m2);
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; ++l) {
                int q1 = (qs[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                int q2 = (qs[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                d0 += q1 * xb[2 * g + 0].qs[l];
                d1 += q2 * xb[2 * g + 1].qs[l];
            }
            sum_pos += sc1 * xb[2 * g + 0].d * d0 + sc2 * xb[2 * g + 1].d * d1;
            sum_min += m1 * xb[2 * g + 0].sum_d + m2 * xb[2 * g + 1].sum_d;
            qs += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        acc += d * sum_pos - dmin * sum_min;
    }
#endif
    return acc;
}

float vec_dot_q6_k_q8(const BlockQ6_K* w, const BlockQ8Act* x, int n) {
    const int nb = n / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i mask_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i mask_hi2 = _mm256_set1_epi8(0x03);
    const __m256i ones16   = _mm256_set1_epi16(1);
    __m256 vsum = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t* sc  = w[i].scales;
        const BlockQ8Act* xb = x + i * 8;
        float bmin = 0.0f;
        for (int half = 0; half < 2; ++half) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

            __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo4),
                         _mm256_slli_epi16(_mm256_and_si256(qhv, mask_hi2), 4));
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo4),
                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo4),
                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_hi2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo4),
                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_hi2), 4));

            const __m256i qs_arr[4] = {q0, q1, q2, q3};
            for (int k = 0; k < 4; ++k) {
                const BlockQ8Act& xk = xb[half * 4 + k];
                __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs));
                __m256 p32 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qs_arr[k], xv), ones16));
                const float s_lo = d * static_cast<float>(sc[2 * k + 0]);
                const float s_hi = d * static_cast<float>(sc[2 * k + 1]);
                __m256 vs = _mm256_set_m128(_mm_set1_ps(s_hi * xk.d), _mm_set1_ps(s_lo * xk.d));
                vsum = _mm256_fmadd_ps(vs, p32, vsum);
                bmin += s_lo * xk.sum_d_lo + s_hi * xk.sum_d_hi;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        acc -= 32.0f * bmin;
    }
    acc += hsum256_ps(vsum);
#else
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t* sc  = w[i].scales;
        const BlockQ8Act* xb = x + i * 8;
        float bsum = 0.0f;
        for (int half = 0; half < 2; ++half) {
            for (int is = 0; is < 2; ++is) {
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int l = is * 16; l < is * 16 + 16; ++l) {
                    int q1 = static_cast<int>((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = static_cast<int>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = static_cast<int>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                    s0 += q1 * xb[half * 4 + 0].qs[l];
                    s1 += q2 * xb[half * 4 + 1].qs[l];
                    s2 += q3 * xb[half * 4 + 2].qs[l];
                    s3 += q4 * xb[half * 4 + 3].qs[l];
                }
                bsum += sc[is + 0] * xb[half * 4 + 0].d * s0
                      + sc[is + 2] * xb[half * 4 + 1].d * s1
                      + sc[is + 4] * xb[half * 4 + 2].d * s2
                      + sc[is + 6] * xb[half * 4 + 3].d * s3;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        acc += d * bsum;
    }
#endif
    return acc;
}

float vec_dot_f16_f32(const uint16_t* w, const float* x, int n) {
    float acc = 0.0f;
    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8)));
        sum0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), sum0);
        sum1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), sum1);
    }
    acc = hsum256_ps(_mm256_add_ps(sum0, sum1));
#endif
    for (; i < n; ++i) acc += fp16_to_fp32(w[i]) * x[i];
    return acc;
}

float vec_dot_bf16_f32(const uint16_t* w, const float* x, int n) {
    float acc = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256i b0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i))), 16);
        __m256i b1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8))), 16);
        sum0 = _mm256_fmadd_ps(_mm256_castsi256_ps(b0), _mm256_loadu_ps(x + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_castsi256_ps(b1), _mm256_loadu_ps(x + i + 8), sum1);
    }
    acc = hsum256_ps(_mm256_add_ps(sum0, sum1));
#endif
    for (; i < n; ++i) acc += bf16_to_fp32(w[i]) * x[i];
    return acc;
}

float vec_dot_f32_f32(const float* w, const float* x, int n) {
    float acc = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), sum1);
    }
    acc = hsum256_ps(_mm256_add_ps(sum0, sum1));
#endif
    for (; i < n; ++i) acc += w[i] * x[i];
    return acc;
}

static inline float vec_dot_dispatch(
    const uint8_t* row_ptr, GgmlType wtype, const float* x, const BlockQ8Act* x_q8, int in_dim
) {
    switch (wtype) {
        case GGML_TYPE_Q4_0: return vec_dot_q4_0_q8(reinterpret_cast<const BlockQ4_0*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q4_1: return vec_dot_q4_1_q8(reinterpret_cast<const BlockQ4_1*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q5_0: return vec_dot_q5_0_q8(reinterpret_cast<const BlockQ5_0*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q5_1: return vec_dot_q5_1_q8(reinterpret_cast<const BlockQ5_1*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8(reinterpret_cast<const BlockQ8_0*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q4_K: return vec_dot_q4_k_q8(reinterpret_cast<const BlockQ4_K*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q5_K: return vec_dot_q5_k_q8(reinterpret_cast<const BlockQ5_K*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q6_K: return vec_dot_q6_k_q8(reinterpret_cast<const BlockQ6_K*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_F16:  return vec_dot_f16_f32(reinterpret_cast<const uint16_t*>(row_ptr), x, in_dim);
        case GGML_TYPE_BF16: return vec_dot_bf16_f32(reinterpret_cast<const uint16_t*>(row_ptr), x, in_dim);
        case GGML_TYPE_F32:  return vec_dot_f32_f32(reinterpret_cast<const float*>(row_ptr), x, in_dim);
        default: return 0.0f;
    }
}

static inline bool is_quantized_type(GgmlType t) {
    return t != GGML_TYPE_F32 && t != GGML_TYPE_F16 && t != GGML_TYPE_BF16;
}

void matvec(
    const void* W,
    GgmlType wtype,
    const float* x,
    const BlockQ8Act* x_q8_in,
    const float* bias,
    float* y,
    int out_dim,
    int in_dim
) {
    std::vector<BlockQ8Act> local_q8;
    const BlockQ8Act* x_q8 = x_q8_in;
    if (is_quantized_type(wtype) && x_q8 == nullptr) {
        local_q8.resize(static_cast<size_t>(in_dim / 32));
        quantize_act_q8(x, local_q8.data(), in_dim);
        x_q8 = local_q8.data();
    }

    const size_t stride = ggml_row_bytes(wtype, static_cast<size_t>(in_dim));
    const auto* base = static_cast<const uint8_t*>(W);
    const int n_threads = get_engine_threads();

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(n_threads) if(out_dim >= 256)
#endif
    for (int r = 0; r < out_dim; ++r) {
        float val = vec_dot_dispatch(base + static_cast<size_t>(r) * stride, wtype, x, x_q8, in_dim);
        y[r] = bias ? (val + bias[r]) : val;
    }
}

void matmul_batch(
    const void* W,
    GgmlType wtype,
    const float* X,
    const float* bias,
    float* Y,
    int seq_len,
    int out_dim,
    int in_dim
) {
    if (seq_len <= 0) return;
    if (seq_len == 1) {
        matvec(W, wtype, X, nullptr, bias, Y, out_dim, in_dim);
        return;
    }

    const bool quant = is_quantized_type(wtype);
    const int nb = in_dim / 32;
    std::vector<BlockQ8Act> X_q8;
    if (quant) {
        X_q8.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(nb));
        for (int t = 0; t < seq_len; ++t) {
            quantize_act_q8(X + static_cast<size_t>(t) * in_dim, X_q8.data() + static_cast<size_t>(t) * nb, in_dim);
        }
    }

    const size_t stride = ggml_row_bytes(wtype, static_cast<size_t>(in_dim));
    const auto* base = static_cast<const uint8_t*>(W);
    const int n_threads = get_engine_threads();

    // Parallelize across output rows: each row weight stays hot in L1d across all `seq_len` tokens!
    // 4-token register-blocked AVX2 fast paths for Q4_0 & Q8_0 cut nibble-unpack work by 4x on Zen 3!
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(n_threads) if(out_dim >= 64)
#endif
    for (int r = 0; r < out_dim; ++r) {
        const uint8_t* row_ptr = base + static_cast<size_t>(r) * stride;
        const float b = bias ? bias[r] : 0.0f;

#if defined(__AVX2__)
        if (wtype == GGML_TYPE_Q4_0) {
            const auto* wb = reinterpret_cast<const BlockQ4_0*>(row_ptr);
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8Act* x0 = X_q8.data() + static_cast<size_t>(t + 0) * nb;
                const BlockQ8Act* x1 = X_q8.data() + static_cast<size_t>(t + 1) * nb;
                const BlockQ8Act* x2 = X_q8.data() + static_cast<size_t>(t + 2) * nb;
                const BlockQ8Act* x3 = X_q8.data() + static_cast<size_t>(t + 3) * nb;
                float a0 = b, a1 = b, a2 = b, a3 = b;
                for (int i = 0; i < nb; ++i) {
                    const float dw = fp16_to_fp32(wb[i].d);
                    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[i].qs));
                    __m256i qw = _mm256_set_m128i(
                        _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo),
                        _mm_and_si128(raw, mask_lo)
                    );
                    a0 += dw * (x0[i].d * static_cast<float>(dot_u8_i8_32(qw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs)))) - 8.0f * x0[i].sum_d);
                    a1 += dw * (x1[i].d * static_cast<float>(dot_u8_i8_32(qw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].qs)))) - 8.0f * x1[i].sum_d);
                    a2 += dw * (x2[i].d * static_cast<float>(dot_u8_i8_32(qw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2[i].qs)))) - 8.0f * x2[i].sum_d);
                    a3 += dw * (x3[i].d * static_cast<float>(dot_u8_i8_32(qw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3[i].qs)))) - 8.0f * x3[i].sum_d);
                }
                Y[static_cast<size_t>(t + 0) * out_dim + r] = a0;
                Y[static_cast<size_t>(t + 1) * out_dim + r] = a1;
                Y[static_cast<size_t>(t + 2) * out_dim + r] = a2;
                Y[static_cast<size_t>(t + 3) * out_dim + r] = a3;
            }
            for (; t < seq_len; ++t) {
                const BlockQ8Act* xqt = X_q8.data() + static_cast<size_t>(t) * nb;
                Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_q4_0_q8(wb, xqt, in_dim) + b;
            }
            continue;
        }
        if (wtype == GGML_TYPE_Q8_0) {
            const auto* wb = reinterpret_cast<const BlockQ8_0*>(row_ptr);
            const __m256i ones = _mm256_set1_epi16(1);
            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8Act* x0 = X_q8.data() + static_cast<size_t>(t + 0) * nb;
                const BlockQ8Act* x1 = X_q8.data() + static_cast<size_t>(t + 1) * nb;
                const BlockQ8Act* x2 = X_q8.data() + static_cast<size_t>(t + 2) * nb;
                const BlockQ8Act* x3 = X_q8.data() + static_cast<size_t>(t + 3) * nb;
                float a0 = b, a1 = b, a2 = b, a3 = b;
                for (int i = 0; i < nb; ++i) {
                    const float dw = fp16_to_fp32(wb[i].d);
                    __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[i].qs));
                    __m256i aw = _mm256_sign_epi8(qw, qw);
                    auto d_one = [&](const BlockQ8Act& xk) -> float {
                        __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs));
                        __m256i sx = _mm256_sign_epi8(qx, qw);
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                        return (dw * xk.d) * static_cast<float>(hsum256_epi32(p32));
                    };
                    a0 += d_one(x0[i]);
                    a1 += d_one(x1[i]);
                    a2 += d_one(x2[i]);
                    a3 += d_one(x3[i]);
                }
                Y[static_cast<size_t>(t + 0) * out_dim + r] = a0;
                Y[static_cast<size_t>(t + 1) * out_dim + r] = a1;
                Y[static_cast<size_t>(t + 2) * out_dim + r] = a2;
                Y[static_cast<size_t>(t + 3) * out_dim + r] = a3;
            }
            for (; t < seq_len; ++t) {
                const BlockQ8Act* xqt = X_q8.data() + static_cast<size_t>(t) * nb;
                Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_q8_0_q8(wb, xqt, in_dim) + b;
            }
            continue;
        }
#endif
        for (int t = 0; t < seq_len; ++t) {
            const float* xt = X + static_cast<size_t>(t) * in_dim;
            const BlockQ8Act* xqt = quant ? (X_q8.data() + static_cast<size_t>(t) * nb) : nullptr;
            Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_dispatch(row_ptr, wtype, xt, xqt, in_dim) + b;
        }
    }
}

// ============================================================================
// Norms, Activations, RoPE
// ============================================================================

void rms_norm(float* out, const float* x, const float* weight, int n, float eps) {
    float ss = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    ss = hsum256_ps(acc);
#endif
    for (; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    i = 0;
#if defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
#endif
    for (; i < n; ++i) out[i] = x[i] * inv * weight[i];
}

void layer_norm_no_bias(float* out, const float* x, const float* weight, int n, float eps) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= static_cast<double>(n);

    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = static_cast<double>(x[i]) - mean;
        var += d * d;
    }
    var /= static_cast<double>(n);
    const float inv = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
    const float mf = static_cast<float>(mean);
    for (int i = 0; i < n; ++i) {
        out[i] = (x[i] - mf) * inv * weight[i];
    }
}

void silu_mul(float* gate, const float* up, int n) {
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        float s = g / (1.0f + std::exp(-g));
        gate[i] = s * up[i];
    }
}

void gelu_tanh(float* x, int n) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        float c = SQRT_2_OVER_PI * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + std::tanh(c));
    }
}

void softmax_inplace(float* x, int n) {
    if (n <= 0) return;
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    float inv = static_cast<float>(1.0 / (sum > 0.0 ? sum : 1.0));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

void apply_rope_single(
    float* vec, int n_heads, int head_dim, int rope_dim,
    int pos, float freq_base, bool norm_interleaved
) {
    const int half = rope_dim / 2;
    const float fpos = static_cast<float>(pos);
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + static_cast<size_t>(h) * head_dim;
        if (norm_interleaved) {
            for (int i = 0; i < half; ++i) {
                float freq = 1.0f / std::pow(freq_base, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                float ang = fpos * freq;
                float c = std::cos(ang);
                float s = std::sin(ang);
                float x0 = vh[2 * i + 0];
                float x1 = vh[2 * i + 1];
                vh[2 * i + 0] = x0 * c - x1 * s;
                vh[2 * i + 1] = x0 * s + x1 * c;
            }
        } else {
            for (int i = 0; i < half; ++i) {
                float freq = 1.0f / std::pow(freq_base, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                float ang = fpos * freq;
                float c = std::cos(ang);
                float s = std::sin(ang);
                float x0 = vh[i];
                float x1 = vh[i + half];
                vh[i]        = x0 * c - x1 * s;
                vh[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

// ============================================================================
// Quantized KV Cache Kernels (Q8_0 and F16)
// ============================================================================

void kv_quantize_q8_0(const float* src, BlockQ8_0* dst, int dim) {
    quantize_row_q8_0(src, dst, dim);
}

void kv_dequantize_q8_0(const BlockQ8_0* src, float* dst, int dim) {
    dequantize_row(src, GGML_TYPE_Q8_0, dst, dim);
}

float kv_dot_q8_0(const float* q, const BlockQ8_0* k, int head_dim) {
    const int nb = head_dim / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    for (int i = 0; i < nb; ++i) {
        const float dk = fp16_to_fp32(k[i].d);
        const int8_t* ks = k[i].qs;
        const float* qp = q + i * 32;
        __m256 sum = _mm256_setzero_ps();
        for (int j = 0; j < 32; j += 8) {
            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks + j));
            __m256 kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
            sum = _mm256_fmadd_ps(kf, _mm256_loadu_ps(qp + j), sum);
        }
        acc += dk * hsum256_ps(sum);
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float dk = fp16_to_fp32(k[i].d);
        float s = 0.0f;
        for (int j = 0; j < 32; ++j) s += q[i * 32 + j] * k[i].qs[j];
        acc += dk * s;
    }
#endif
    return acc;
}

void kv_accum_q8_0(float* out, float weight, const BlockQ8_0* v, int head_dim) {
    const int nb = head_dim / 32;
#if defined(__AVX2__)
    for (int i = 0; i < nb; ++i) {
        const float s = weight * fp16_to_fp32(v[i].d);
        __m256 vs = _mm256_set1_ps(s);
        const int8_t* vp = v[i].qs;
        float* op = out + i * 32;
        for (int j = 0; j < 32; j += 8) {
            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(vp + j));
            __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
            __m256 cur = _mm256_loadu_ps(op + j);
            _mm256_storeu_ps(op + j, _mm256_fmadd_ps(vs, vf, cur));
        }
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float s = weight * fp16_to_fp32(v[i].d);
        for (int j = 0; j < 32; ++j) out[i * 32 + j] += s * v[i].qs[j];
    }
#endif
}

void kv_quantize_f16(const float* src, uint16_t* dst, int dim) {
    for (int i = 0; i < dim; ++i) dst[i] = fp32_to_fp16(src[i]);
}

float kv_dot_f16(const float* q, const uint16_t* k, int head_dim) {
    return vec_dot_f16_f32(k, q, head_dim);
}

void kv_accum_f16(float* out, float weight, const uint16_t* v, int head_dim) {
    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    __m256 vw = _mm256_set1_ps(weight);
    for (; i + 8 <= head_dim; i += 8) {
        __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i)));
        __m256 cur = _mm256_loadu_ps(out + i);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vw, vf, cur));
    }
#endif
    for (; i < head_dim; ++i) out[i] += weight * fp16_to_fp32(v[i]);
}

} // namespace freaky
