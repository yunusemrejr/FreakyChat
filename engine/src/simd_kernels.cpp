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
// AVX2 Helpers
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

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

// Quantize 32 floats -> 32 int8 clamped to [-127, 127], optionally computing lo/hi 16-elem sums
static inline void quantize_32_avx2(
    const float* src,
    __m256 vid,
    int8_t* dst_qs,
    int16_t* out_sum_lo,
    int16_t* out_sum_hi
) {
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 0),  vid));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 8),  vid));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 16), vid));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 24), vid));

    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    __m256i q8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    q8 = _mm256_max_epi8(q8, _mm256_set1_epi8(-127));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_qs), q8);

    if (out_sum_lo != nullptr) {
        __m256i s16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q8);
        __m256i s32 = _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
        __m128i lo = _mm256_castsi256_si128(s32);
        __m128i hi = _mm256_extracti128_si256(s32, 1);
        __m128i t0 = _mm_add_epi32(_mm_unpacklo_epi64(lo, hi), _mm_unpackhi_epi64(lo, hi));
        __m128i t1 = _mm_add_epi32(t0, _mm_shuffle_epi32(t0, _MM_SHUFFLE(2, 3, 0, 1)));
        *out_sum_lo = static_cast<int16_t>(_mm_cvtsi128_si32(t1));
        *out_sum_hi = static_cast<int16_t>(_mm_extract_epi32(t1, 2));
    }
}
#endif

// ============================================================================
// Online Activation Quantization (AVX2 vectorized, zero scalar lrintf)
// ============================================================================

void quantize_act_q8(const float* x, BlockQ8Act* out, int n) {
    const int nb = n / 32;
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * 32;
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 0));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 24));
        float amax = hmax256_ps(_mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3)));

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = d;

        int16_t sum_lo = 0, sum_hi = 0;
        quantize_32_avx2(src, _mm256_set1_ps(id), out[i].qs, &sum_lo, &sum_hi);
        out[i].sum_d_lo = d * static_cast<float>(sum_lo);
        out[i].sum_d_hi = d * static_cast<float>(sum_hi);
        out[i].sum_d = out[i].sum_d_lo + out[i].sum_d_hi;
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = d;
        int sum_lo = 0, sum_hi = 0;
        for (int j = 0; j < 16; ++j) {
            int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[j] * id))));
            out[i].qs[j] = static_cast<int8_t>(q);
            sum_lo += q;
        }
        for (int j = 16; j < 32; ++j) {
            int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[j] * id))));
            out[i].qs[j] = static_cast<int8_t>(q);
            sum_hi += q;
        }
        out[i].sum_d_lo = d * static_cast<float>(sum_lo);
        out[i].sum_d_hi = d * static_cast<float>(sum_hi);
        out[i].sum_d = out[i].sum_d_lo + out[i].sum_d_hi;
    }
#endif
}

void quantize_act_q8_k(const float* x, BlockQ8_K* out, int n) {
    const int nb = n / 256;
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * 256;
        __m256 m0 = _mm256_setzero_ps();
        __m256 m1 = _mm256_setzero_ps();
        __m256 m2 = _mm256_setzero_ps();
        __m256 m3 = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 32) {
            m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + j + 0)));
            m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + j + 8)));
            m2 = _mm256_max_ps(m2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + j + 16)));
            m3 = _mm256_max_ps(m3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + j + 24)));
        }
        float amax = hmax256_ps(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        for (int g = 0; g < 8; ++g) {
            quantize_32_avx2(src + g * 32, vid, out[i].qs + g * 32,
                             &out[i].bsums[2 * g], &out[i].bsums[2 * g + 1]);
        }
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * 256;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = d;
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int l = 0; l < 16; ++l) {
                int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[g * 16 + l] * id))));
                out[i].qs[g * 16 + l] = static_cast<int8_t>(q);
                s += q;
            }
            out[i].bsums[g] = static_cast<int16_t>(s);
        }
    }
#endif
}

// ============================================================================
// Weight Quantization (FP32 -> Q4_0 / Q8_0 for Basil-1B FCQ & KV Cache)
// ============================================================================

void quantize_row_q4_0(const float* x, BlockQ4_0* out, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * 32;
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
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * 32;
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 0));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 24));
        float amax = hmax256_ps(_mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3)));

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = fp32_to_fp16(d);
        quantize_32_avx2(src, _mm256_set1_ps(id), out[i].qs, nullptr, nullptr);
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * 32;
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
#endif
}

// ============================================================================
// K-Quant Scale/Min Unpacking (exact GGML get_scale_min_k4 + branchless)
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

static inline void unpack_scales_min_k4(const uint8_t* scales12, uint8_t sc[8], uint8_t m[8]) {
    uint32_t utmp[4];
    std::memcpy(utmp, scales12, 12);
    utmp[3] = ((utmp[2] >> 4) & 0x0F0F0F0Fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
    const uint32_t uaux = utmp[1] & 0x3F3F3F3Fu;
    utmp[1] = (utmp[2] & 0x0F0F0F0Fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3F3F3F3Fu;
    std::memcpy(sc, &utmp[0], 8);
    std::memcpy(m,  &utmp[2], 8);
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

float vec_dot_q4_0_q8(const BlockQ4_0* w, const BlockQ8Act* x, int n) {
    const int nb = n / 32;
#if defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    float smin = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        __m256i qw  = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo),
            _mm_and_si128(raw, mask_lo)
        );
        __m256i qx  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(dw * x[i].d), _mm256_cvtepi32_ps(p32), vacc);
        smin += dw * x[i].sum_d;
    }
    return hsum256_ps(vacc) - 8.0f * smin;
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        int32_t idot = 0;
        for (int j = 0; j < 16; ++j) {
            idot += static_cast<int32_t>(w[i].qs[j] & 0x0F) * x[i].qs[j];
            idot += static_cast<int32_t>(w[i].qs[j] >> 4) * x[i].qs[j + 16];
        }
        acc += dw * (x[i].d * static_cast<float>(idot) - 8.0f * x[i].sum_d);
    }
    return acc;
#endif
}

float vec_dot_q4_1_q8(const BlockQ4_1* w, const BlockQ8Act* x, int n) {
    const int nb = n / 32;
#if defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    float smin = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(w[i].d);
        const float mw = fp16_to_fp32(w[i].m);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        __m256i qw  = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo),
            _mm_and_si128(raw, mask_lo)
        );
        __m256i qx  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(dw * x[i].d), _mm256_cvtepi32_ps(p32), vacc);
        smin += mw * x[i].sum_d;
    }
    return hsum256_ps(vacc) + smin;
#else
    float acc = 0.0f;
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
    return acc;
#endif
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
#if defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d) * x[i].d;
        __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qs));
        __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        __m256i aw = _mm256_sign_epi8(qw, qw);
        __m256i sx = _mm256_sign_epi8(qx, qw);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32), vacc);
    }
    return hsum256_ps(vacc);
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d) * x[i].d;
        int32_t idot = 0;
        for (int j = 0; j < 32; ++j) {
            idot += static_cast<int32_t>(w[i].qs[j]) * x[i].qs[j];
        }
        acc += d * static_cast<float>(idot);
    }
    return acc;
#endif
}

// ============================================================================
// Pure-Integer-Inner-Loop K-Quant AVX2 Dot Products (with BlockQ8_K)
// Only ONE cvtepi32_ps + fmadd per 256-element superblock! Zero hsum in K loop!
// ============================================================================

float vec_dot_q4_k_q8_k(const BlockQ4_K* w, const BlockQ8_K* x, int n) {
    const int nb = n / 256;
#if defined(__AVX2__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256 vacc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d_w    = fp16_to_fp32(w[i].d);
        const float dmin_w = fp16_to_fp32(w[i].dmin);
        const float dx     = x[i].d;

        uint8_t sc[8], m[8];
        unpack_scales_min_k4(w[i].scales, sc, m);

        __m256i acc_i32 = _mm256_setzero_si256();
        const uint8_t* qs = w[i].qs;
        const int8_t*  qx = x[i].qs;

        for (int g = 0; g < 4; ++g) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i qlo = _mm256_and_si256(raw, mask_lo);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 0));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 32));

            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), _mm256_set1_epi16(sc[2 * g + 0]));
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), _mm256_set1_epi16(sc[2 * g + 1]));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(p0, p1));

            qs += 32;
            qx += 64;
        }

        // Exact integer min subtraction via bsums[16]
        __m128i m8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m)));
        __m256i m16 = _mm256_set_m128i(_mm_unpackhi_epi16(m8, m8), _mm_unpacklo_epi16(m8, m8));
        __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].bsums));
        __m256i min_p32 = _mm256_madd_epi16(m16, bs16);

        vacc = _mm256_fmadd_ps(_mm256_set1_ps(d_w * dx), _mm256_cvtepi32_ps(acc_i32), vacc);
        vacc = _mm256_fnmadd_ps(_mm256_set1_ps(dmin_w * dx), _mm256_cvtepi32_ps(min_p32), vacc);
    }
    return hsum256_ps(vacc);
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d_w    = fp16_to_fp32(w[i].d);
        const float dmin_w = fp16_to_fp32(w[i].dmin);
        const float dx     = x[i].d;
        uint8_t sc[8], m[8];
        unpack_scales_min_k4(w[i].scales, sc, m);
        int32_t sum_pos = 0, sum_min = 0;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* qs = w[i].qs + g * 32;
            const int8_t* qx0 = x[i].qs + g * 64;
            const int8_t* qx1 = qx0 + 32;
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; ++l) {
                d0 += static_cast<int32_t>(qs[l] & 0x0F) * qx0[l];
                d1 += static_cast<int32_t>(qs[l] >> 4)   * qx1[l];
            }
            sum_pos += static_cast<int32_t>(sc[2 * g + 0]) * d0 + static_cast<int32_t>(sc[2 * g + 1]) * d1;
            sum_min += static_cast<int32_t>(m[2 * g + 0]) * (x[i].bsums[4 * g + 0] + x[i].bsums[4 * g + 1])
                     + static_cast<int32_t>(m[2 * g + 1]) * (x[i].bsums[4 * g + 2] + x[i].bsums[4 * g + 3]);
        }
        acc += dx * (d_w * static_cast<float>(sum_pos) - dmin_w * static_cast<float>(sum_min));
    }
    return acc;
#endif
}

float vec_dot_q5_k_q8_k(const BlockQ5_K* w, const BlockQ8_K* x, int n) {
    const int nb = n / 256;
#if defined(__AVX2__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit0    = _mm256_set1_epi8(0x01);
    const __m256i bit1    = _mm256_set1_epi8(0x02);
    __m256 vacc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d_w    = fp16_to_fp32(w[i].d);
        const float dmin_w = fp16_to_fp32(w[i].dmin);
        const float dx     = x[i].d;

        uint8_t sc[8], m[8];
        unpack_scales_min_k4(w[i].scales, sc, m);

        __m256i qh_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qh));
        __m256i acc_i32 = _mm256_setzero_si256();
        const uint8_t* qs = w[i].qs;
        const int8_t*  qx = x[i].qs;

        for (int g = 0; g < 4; ++g) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i h1  = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit0), 4);
            __m256i h2  = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit1), 3);
            __m256i qlo = _mm256_or_si256(_mm256_and_si256(raw, mask_lo), h1);
            __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo), h2);

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 0));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 32));

            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), _mm256_set1_epi16(sc[2 * g + 0]));
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), _mm256_set1_epi16(sc[2 * g + 1]));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(p0, p1));

            qh_cur = _mm256_srli_epi16(qh_cur, 2);
            qs += 32;
            qx += 64;
        }

        __m128i m8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m)));
        __m256i m16 = _mm256_set_m128i(_mm_unpackhi_epi16(m8, m8), _mm_unpacklo_epi16(m8, m8));
        __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].bsums));
        __m256i min_p32 = _mm256_madd_epi16(m16, bs16);

        vacc = _mm256_fmadd_ps(_mm256_set1_ps(d_w * dx), _mm256_cvtepi32_ps(acc_i32), vacc);
        vacc = _mm256_fnmadd_ps(_mm256_set1_ps(dmin_w * dx), _mm256_cvtepi32_ps(min_p32), vacc);
    }
    return hsum256_ps(vacc);
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d_w    = fp16_to_fp32(w[i].d);
        const float dmin_w = fp16_to_fp32(w[i].dmin);
        const float dx     = x[i].d;
        uint8_t sc[8], m[8];
        unpack_scales_min_k4(w[i].scales, sc, m);
        int32_t sum_pos = 0, sum_min = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* qs = w[i].qs + g * 32;
            const int8_t* qx0 = x[i].qs + g * 64;
            const int8_t* qx1 = qx0 + 32;
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; ++l) {
                int q1 = (qs[l] & 0x0F) + ((w[i].qh[l] & u1) ? 16 : 0);
                int q2 = (qs[l] >> 4)   + ((w[i].qh[l] & u2) ? 16 : 0);
                d0 += q1 * qx0[l];
                d1 += q2 * qx1[l];
            }
            sum_pos += static_cast<int32_t>(sc[2 * g + 0]) * d0 + static_cast<int32_t>(sc[2 * g + 1]) * d1;
            sum_min += static_cast<int32_t>(m[2 * g + 0]) * (x[i].bsums[4 * g + 0] + x[i].bsums[4 * g + 1])
                     + static_cast<int32_t>(m[2 * g + 1]) * (x[i].bsums[4 * g + 2] + x[i].bsums[4 * g + 3]);
            u1 <<= 2;
            u2 <<= 2;
        }
        acc += dx * (d_w * static_cast<float>(sum_pos) - dmin_w * static_cast<float>(sum_min));
    }
    return acc;
#endif
}

float vec_dot_q6_k_q8_k(const BlockQ6_K* w, const BlockQ8_K* x, int n) {
    const int nb = n / 256;
#if defined(__AVX2__)
    const __m256i mask_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i mask_hi2 = _mm256_set1_epi8(0x03);
    __m256 vacc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d) * x[i].d;
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t*  sc = w[i].scales;
        const int8_t*  qx = x[i].qs;

        __m256i acc_i32 = _mm256_setzero_si256();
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

            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx +  0))),
                         _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0])));
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 32))),
                         _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2])));
            __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 64))),
                         _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4])));
            __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 96))),
                         _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6])));

            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));

            ql += 64;
            qh += 32;
            sc += 8;
            qx += 128;
        }

        // Subtract 32 * sum(sc[s] * bsums[s]) in INT32 -> ONLY ONE cvtepi32_ps + fmadd per 256 elems!
        __m256i vsc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].scales)));
        __m256i vbs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].bsums));
        __m256i off32 = _mm256_slli_epi32(_mm256_madd_epi16(vsc16, vbs16), 5);
        acc_i32 = _mm256_sub_epi32(acc_i32, off32);

        vacc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i32), vacc);
    }
    return hsum256_ps(vacc);
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d) * x[i].d;
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t*  sc = w[i].scales;
        const int8_t*  qx = x[i].qs;
        int32_t bsum = 0;
        for (int half = 0; half < 2; ++half) {
            for (int is = 0; is < 2; ++is) {
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int l = is * 16; l < is * 16 + 16; ++l) {
                    int q1 = static_cast<int>((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = static_cast<int>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = static_cast<int>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                    s0 += q1 * qx[l +  0];
                    s1 += q2 * qx[l + 32];
                    s2 += q3 * qx[l + 64];
                    s3 += q4 * qx[l + 96];
                }
                bsum += sc[is + 0] * s0 + sc[is + 2] * s1 + sc[is + 4] * s2 + sc[is + 6] * s3;
            }
            ql += 64;
            qh += 32;
            sc += 8;
            qx += 128;
        }
        acc += d * static_cast<float>(bsum);
    }
    return acc;
#endif
}

// Legacy BlockQ8Act K-quant dot products (kept for backwards compatibility)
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
        uint8_t sc[8], m[8];
        unpack_scales_min_k4(w[i].scales, sc, m);
        for (int g = 0; g < 4; ++g) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i qlo = _mm256_and_si256(raw, mask_lo);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 0].qs));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 1].qs));

            __m256 p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), ones16));
            __m256 p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), ones16));

            vsum = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[2 * g + 0]) * xb[2 * g + 0].d), p0, vsum);
            vsum = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[2 * g + 1]) * xb[2 * g + 1].d), p1, vsum);
            sum_min += static_cast<float>(m[2 * g + 0]) * xb[2 * g + 0].sum_d
                     + static_cast<float>(m[2 * g + 1]) * xb[2 * g + 1].sum_d;
            qs += 32;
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
    const __m256i bit0    = _mm256_set1_epi8(0x01);
    const __m256i bit1    = _mm256_set1_epi8(0x02);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vsum = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const float dmin = fp16_to_fp32(w[i].dmin);
        const uint8_t* qs = w[i].qs;
        __m256i qh_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qh));
        const BlockQ8Act* xb = x + i * 8;
        float sum_min = 0.0f;
        uint8_t sc[8], m[8];
        unpack_scales_min_k4(w[i].scales, sc, m);
        for (int g = 0; g < 4; ++g) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i h1  = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit0), 4);
            __m256i h2  = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit1), 3);
            __m256i qlo = _mm256_or_si256(_mm256_and_si256(raw, mask_lo), h1);
            __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo), h2);

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 0].qs));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[2 * g + 1].qs));

            __m256 p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), ones16));
            __m256 p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), ones16));

            vsum = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[2 * g + 0]) * xb[2 * g + 0].d), p0, vsum);
            vsum = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[2 * g + 1]) * xb[2 * g + 1].d), p1, vsum);
            sum_min += static_cast<float>(m[2 * g + 0]) * xb[2 * g + 0].sum_d
                     + static_cast<float>(m[2 * g + 1]) * xb[2 * g + 1].sum_d;
            qh_cur = _mm256_srli_epi16(qh_cur, 2);
            qs += 32;
        }
        acc -= dmin * sum_min;
    }
    acc += hsum256_ps(vsum);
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

// ============================================================================
// Multi-Row Unrolled AVX2 Dot Helpers (sharing activation registers across rows!)
// ============================================================================

#if defined(__AVX2__)
static inline void vec_dot_q4_k_q8_k_2row(
    const BlockQ4_K* w0, const BlockQ4_K* w1, const BlockQ8_K* x, int n,
    float& out0, float& out1
) {
    const int nb = n / 256;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 2), _MM_HINT_T0);
        }
        const float dx = x[i].d;
        uint8_t sc0[8], m0[8], sc1[8], m1[8];
        unpack_scales_min_k4(w0[i].scales, sc0, m0);
        unpack_scales_min_k4(w1[i].scales, sc1, m1);

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const uint8_t* qs0 = w0[i].qs;
        const uint8_t* qs1 = w1[i].qs;
        const int8_t*  qx  = x[i].qs;

        for (int g = 0; g < 4; ++g) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 0));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 32));

            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs0));
            __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(r0, mask_lo), x0),
                                           _mm256_set1_epi16(sc0[2 * g + 0]));
            __m256i b0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_lo), x1),
                                           _mm256_set1_epi16(sc0[2 * g + 1]));
            acc0 = _mm256_add_epi32(acc0, _mm256_add_epi32(a0, b0));

            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs1));
            __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(r1, mask_lo), x0),
                                           _mm256_set1_epi16(sc1[2 * g + 0]));
            __m256i b1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_lo), x1),
                                           _mm256_set1_epi16(sc1[2 * g + 1]));
            acc1 = _mm256_add_epi32(acc1, _mm256_add_epi32(a1, b1));

            qs0 += 32;
            qs1 += 32;
            qx  += 64;
        }

        __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].bsums));

        __m128i m0_8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m0)));
        __m256i m0_16 = _mm256_set_m128i(_mm_unpackhi_epi16(m0_8, m0_8), _mm_unpacklo_epi16(m0_8, m0_8));
        __m256i min0 = _mm256_madd_epi16(m0_16, bs16);
        vacc0 = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(w0[i].d) * dx), _mm256_cvtepi32_ps(acc0), vacc0);
        vacc0 = _mm256_fnmadd_ps(_mm256_set1_ps(fp16_to_fp32(w0[i].dmin) * dx), _mm256_cvtepi32_ps(min0), vacc0);

        __m128i m1_8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m1)));
        __m256i m1_16 = _mm256_set_m128i(_mm_unpackhi_epi16(m1_8, m1_8), _mm_unpacklo_epi16(m1_8, m1_8));
        __m256i min1 = _mm256_madd_epi16(m1_16, bs16);
        vacc1 = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(w1[i].d) * dx), _mm256_cvtepi32_ps(acc1), vacc1);
        vacc1 = _mm256_fnmadd_ps(_mm256_set1_ps(fp16_to_fp32(w1[i].dmin) * dx), _mm256_cvtepi32_ps(min1), vacc1);
    }
    out0 = hsum256_ps(vacc0);
    out1 = hsum256_ps(vacc1);
}

static inline void vec_dot_q5_k_q8_k_2row(
    const BlockQ5_K* w0, const BlockQ5_K* w1, const BlockQ8_K* x, int n,
    float& out0, float& out1
) {
    const int nb = n / 256;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit0    = _mm256_set1_epi8(0x01);
    const __m256i bit1    = _mm256_set1_epi8(0x02);
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 2), _MM_HINT_T0);
        }
        const float dx = x[i].d;
        uint8_t sc0[8], m0[8], sc1[8], m1[8];
        unpack_scales_min_k4(w0[i].scales, sc0, m0);
        unpack_scales_min_k4(w1[i].scales, sc1, m1);

        __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[i].qh));
        __m256i qh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1[i].qh));
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const uint8_t* qs0 = w0[i].qs;
        const uint8_t* qs1 = w1[i].qs;
        const int8_t*  qx  = x[i].qs;

        for (int g = 0; g < 4; ++g) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 0));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 32));

            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs0));
            __m256i q0l = _mm256_or_si256(_mm256_and_si256(r0, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh0, bit0), 4));
            __m256i q0h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh0, bit1), 3));
            acc0 = _mm256_add_epi32(acc0, _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(q0l, x0), _mm256_set1_epi16(sc0[2 * g + 0])),
                _mm256_madd_epi16(_mm256_maddubs_epi16(q0h, x1), _mm256_set1_epi16(sc0[2 * g + 1]))));

            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs1));
            __m256i q1l = _mm256_or_si256(_mm256_and_si256(r1, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh1, bit0), 4));
            __m256i q1h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh1, bit1), 3));
            acc1 = _mm256_add_epi32(acc1, _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(q1l, x0), _mm256_set1_epi16(sc1[2 * g + 0])),
                _mm256_madd_epi16(_mm256_maddubs_epi16(q1h, x1), _mm256_set1_epi16(sc1[2 * g + 1]))));

            qh0 = _mm256_srli_epi16(qh0, 2);
            qh1 = _mm256_srli_epi16(qh1, 2);
            qs0 += 32;
            qs1 += 32;
            qx  += 64;
        }

        __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].bsums));

        __m128i m0_8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m0)));
        __m256i m0_16 = _mm256_set_m128i(_mm_unpackhi_epi16(m0_8, m0_8), _mm_unpacklo_epi16(m0_8, m0_8));
        vacc0 = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(w0[i].d) * dx), _mm256_cvtepi32_ps(acc0), vacc0);
        vacc0 = _mm256_fnmadd_ps(_mm256_set1_ps(fp16_to_fp32(w0[i].dmin) * dx), _mm256_cvtepi32_ps(_mm256_madd_epi16(m0_16, bs16)), vacc0);

        __m128i m1_8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m1)));
        __m256i m1_16 = _mm256_set_m128i(_mm_unpackhi_epi16(m1_8, m1_8), _mm_unpacklo_epi16(m1_8, m1_8));
        vacc1 = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(w1[i].d) * dx), _mm256_cvtepi32_ps(acc1), vacc1);
        vacc1 = _mm256_fnmadd_ps(_mm256_set1_ps(fp16_to_fp32(w1[i].dmin) * dx), _mm256_cvtepi32_ps(_mm256_madd_epi16(m1_16, bs16)), vacc1);
    }
    out0 = hsum256_ps(vacc0);
    out1 = hsum256_ps(vacc1);
}

static inline void vec_dot_q6_k_q8_k_2row(
    const BlockQ6_K* w0, const BlockQ6_K* w1, const BlockQ8_K* x, int n,
    float& out0, float& out1
) {
    const int nb = n / 256;
    const __m256i mask_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i mask_hi2 = _mm256_set1_epi8(0x03);
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 2), _MM_HINT_T0);
        }
        const float dx = x[i].d;
        const uint8_t* ql0p = w0[i].ql; const uint8_t* qh0p = w0[i].qh; const int8_t* sc0 = w0[i].scales;
        const uint8_t* ql1p = w1[i].ql; const uint8_t* qh1p = w1[i].qh; const int8_t* sc1 = w1[i].scales;
        const int8_t* qx = x[i].qs;

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        for (int half = 0; half < 2; ++half) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx +  0));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 32));
            __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 64));
            __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + 96));

            auto accum_half = [&](const uint8_t* ql, const uint8_t* qh, const int8_t* sc, __m256i& acc) {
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

                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0])));
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2])));
                __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4])));
                __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6])));
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
            };

            accum_half(ql0p, qh0p, sc0, acc0);
            accum_half(ql1p, qh1p, sc1, acc1);

            ql0p += 64; qh0p += 32; sc0 += 8;
            ql1p += 64; qh1p += 32; sc1 += 8;
            qx += 128;
        }

        __m256i vbs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].bsums));

        __m256i vsc0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0[i].scales)));
        acc0 = _mm256_sub_epi32(acc0, _mm256_slli_epi32(_mm256_madd_epi16(vsc0, vbs16), 5));
        vacc0 = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(w0[i].d) * dx), _mm256_cvtepi32_ps(acc0), vacc0);

        __m256i vsc1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1[i].scales)));
        acc1 = _mm256_sub_epi32(acc1, _mm256_slli_epi32(_mm256_madd_epi16(vsc1, vbs16), 5));
        vacc1 = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(w1[i].d) * dx), _mm256_cvtepi32_ps(acc1), vacc1);
    }
    out0 = hsum256_ps(vacc0);
    out1 = hsum256_ps(vacc1);
}

static inline void vec_dot_q4_0_q8_4row(
    const BlockQ4_0* w0, const BlockQ4_0* w1, const BlockQ4_0* w2, const BlockQ4_0* w3,
    const BlockQ8Act* x, int n, float out[4]
) {
    const int nb = n / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        if (i + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + i + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + i + 4), _MM_HINT_T0);
        }
        const float xd = x[i].d;
        const float xsum = x[i].sum_d;
        __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));

        auto do_row = [&](const BlockQ4_0& wb, __m256& vacc, float& smin) {
            const float dw = fp16_to_fp32(wb.d);
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb.qs));
            __m256i qw  = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), _mm_and_si128(raw, mask_lo));
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dw * xd), _mm256_cvtepi32_ps(p32), vacc);
            smin += dw * xsum;
        };
        do_row(w0[i], v0, m0);
        do_row(w1[i], v1, m1);
        do_row(w2[i], v2, m2);
        do_row(w3[i], v3, m3);
    }
    out[0] = hsum256_ps(v0) - 8.0f * m0;
    out[1] = hsum256_ps(v1) - 8.0f * m1;
    out[2] = hsum256_ps(v2) - 8.0f * m2;
    out[3] = hsum256_ps(v3) - 8.0f * m3;
}

static inline void vec_dot_q8_0_q8_4row(
    const BlockQ8_0* w0, const BlockQ8_0* w1, const BlockQ8_0* w2, const BlockQ8_0* w3,
    const BlockQ8Act* x, int n, float out[4]
) {
    const int nb = n / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + i + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + i + 4), _MM_HINT_T0);
        }
        const float xd = x[i].d;
        __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));

        auto do_row = [&](const BlockQ8_0& wb, __m256& vacc) {
            __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb.qs));
            __m256i aw = _mm256_sign_epi8(qw, qw);
            __m256i sx = _mm256_sign_epi8(qx, qw);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(wb.d) * xd), _mm256_cvtepi32_ps(p32), vacc);
        };
        do_row(w0[i], v0);
        do_row(w1[i], v1);
        do_row(w2[i], v2);
        do_row(w3[i], v3);
    }
    out[0] = hsum256_ps(v0);
    out[1] = hsum256_ps(v1);
    out[2] = hsum256_ps(v2);
    out[3] = hsum256_ps(v3);
}
#endif

static inline float vec_dot_dispatch(
    const uint8_t* row_ptr, GgmlType wtype, const float* x,
    const BlockQ8Act* x_q8, const BlockQ8_K* x_q8k, int in_dim
) {
    switch (wtype) {
        case GGML_TYPE_Q4_0: return vec_dot_q4_0_q8(reinterpret_cast<const BlockQ4_0*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q4_1: return vec_dot_q4_1_q8(reinterpret_cast<const BlockQ4_1*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q5_0: return vec_dot_q5_0_q8(reinterpret_cast<const BlockQ5_0*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q5_1: return vec_dot_q5_1_q8(reinterpret_cast<const BlockQ5_1*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8(reinterpret_cast<const BlockQ8_0*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q4_K:
            return x_q8k ? vec_dot_q4_k_q8_k(reinterpret_cast<const BlockQ4_K*>(row_ptr), x_q8k, in_dim)
                         : vec_dot_q4_k_q8(reinterpret_cast<const BlockQ4_K*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q5_K:
            return x_q8k ? vec_dot_q5_k_q8_k(reinterpret_cast<const BlockQ5_K*>(row_ptr), x_q8k, in_dim)
                         : vec_dot_q5_k_q8(reinterpret_cast<const BlockQ5_K*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_Q6_K:
            return x_q8k ? vec_dot_q6_k_q8_k(reinterpret_cast<const BlockQ6_K*>(row_ptr), x_q8k, in_dim)
                         : vec_dot_q6_k_q8(reinterpret_cast<const BlockQ6_K*>(row_ptr), x_q8, in_dim);
        case GGML_TYPE_F16:  return vec_dot_f16_f32(reinterpret_cast<const uint16_t*>(row_ptr), x, in_dim);
        case GGML_TYPE_BF16: return vec_dot_bf16_f32(reinterpret_cast<const uint16_t*>(row_ptr), x, in_dim);
        case GGML_TYPE_F32:  return vec_dot_f32_f32(reinterpret_cast<const float*>(row_ptr), x, in_dim);
        default: return 0.0f;
    }
}

static inline bool is_quantized_type(GgmlType t) {
    return t != GGML_TYPE_F32 && t != GGML_TYPE_F16 && t != GGML_TYPE_BF16;
}

// ============================================================================
// Range Matvec & Fused Gate+Up+SiLU (callable inside #pragma omp parallel!)
// ============================================================================

void matvec_rows_range(
    const void* W,
    GgmlType wtype,
    const float* x,
    const BlockQ8Act* x_q8,
    const BlockQ8_K* x_q8k,
    const float* bias,
    float* y,
    int r_begin,
    int r_end,
    int in_dim
) {
    if (r_begin >= r_end) return;
    const size_t stride = ggml_row_bytes(wtype, static_cast<size_t>(in_dim));
    const auto* base = static_cast<const uint8_t*>(W);
    int r = r_begin;

#if defined(__AVX2__)
    if (wtype == GGML_TYPE_Q4_K && x_q8k) {
        for (; r + 2 <= r_end; r += 2) {
            float v0, v1;
            vec_dot_q4_k_q8_k_2row(
                reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 0) * stride),
                reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 1) * stride),
                x_q8k, in_dim, v0, v1);
            y[r + 0] = bias ? (v0 + bias[r + 0]) : v0;
            y[r + 1] = bias ? (v1 + bias[r + 1]) : v1;
        }
    } else if (wtype == GGML_TYPE_Q6_K && x_q8k) {
        for (; r + 2 <= r_end; r += 2) {
            float v0, v1;
            vec_dot_q6_k_q8_k_2row(
                reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 0) * stride),
                reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 1) * stride),
                x_q8k, in_dim, v0, v1);
            y[r + 0] = bias ? (v0 + bias[r + 0]) : v0;
            y[r + 1] = bias ? (v1 + bias[r + 1]) : v1;
        }
    } else if (wtype == GGML_TYPE_Q5_K && x_q8k) {
        for (; r + 2 <= r_end; r += 2) {
            float v0, v1;
            vec_dot_q5_k_q8_k_2row(
                reinterpret_cast<const BlockQ5_K*>(base + static_cast<size_t>(r + 0) * stride),
                reinterpret_cast<const BlockQ5_K*>(base + static_cast<size_t>(r + 1) * stride),
                x_q8k, in_dim, v0, v1);
            y[r + 0] = bias ? (v0 + bias[r + 0]) : v0;
            y[r + 1] = bias ? (v1 + bias[r + 1]) : v1;
        }
    } else if (wtype == GGML_TYPE_Q4_0 && x_q8) {
        for (; r + 4 <= r_end; r += 4) {
            float v[4];
            vec_dot_q4_0_q8_4row(
                reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 0) * stride),
                reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 1) * stride),
                reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 2) * stride),
                reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 3) * stride),
                x_q8, in_dim, v);
            for (int k = 0; k < 4; ++k) y[r + k] = bias ? (v[k] + bias[r + k]) : v[k];
        }
    } else if (wtype == GGML_TYPE_Q8_0 && x_q8) {
        for (; r + 4 <= r_end; r += 4) {
            float v[4];
            vec_dot_q8_0_q8_4row(
                reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 0) * stride),
                reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 1) * stride),
                reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 2) * stride),
                reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 3) * stride),
                x_q8, in_dim, v);
            for (int k = 0; k < 4; ++k) y[r + k] = bias ? (v[k] + bias[r + k]) : v[k];
        }
    }
#endif

    for (; r < r_end; ++r) {
        float val = vec_dot_dispatch(base + static_cast<size_t>(r) * stride, wtype, x, x_q8, x_q8k, in_dim);
        y[r] = bias ? (val + bias[r]) : val;
    }
}

void matvec_gate_up_silu_range(
    const void* Wg,
    GgmlType tg,
    const void* Wu,
    GgmlType tu,
    const float* x,
    const BlockQ8Act* x_q8,
    const BlockQ8_K* x_q8k,
    float* out,
    int r_begin,
    int r_end,
    int in_dim
) {
    if (r_begin >= r_end) return;

    // Sweep 1: stream W_gate contiguously for [r_begin, r_end) -> out[r_begin..r_end) (~7 KB/thread, stays hot in L1d).
    // Avoids DRAM row-buffer ping-ponging between W_gate and W_up matrices (~18 MB apart).
    matvec_rows_range(Wg, tg, x, x_q8, x_q8k, nullptr, out, r_begin, r_end, in_dim);

    // Sweep 2: stream W_up contiguously for [r_begin, r_end), computing silu(out[r]) * up[r] in-place.
    const size_t su = ggml_row_bytes(tu, static_cast<size_t>(in_dim));
    const auto* bu = static_cast<const uint8_t*>(Wu);
    int r = r_begin;

#if defined(__AVX2__)
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    const __m256 v_neg0 = _mm256_set1_ps(-0.0f);
    for (; r + 8 <= r_end; r += 8) {
        alignas(32) float uv[8];
        if (tu == GGML_TYPE_Q4_K && x_q8k) {
            for (int k = 0; k < 8; k += 2) {
                vec_dot_q4_k_q8_k_2row(
                    reinterpret_cast<const BlockQ4_K*>(bu + static_cast<size_t>(r + k + 0) * su),
                    reinterpret_cast<const BlockQ4_K*>(bu + static_cast<size_t>(r + k + 1) * su),
                    x_q8k, in_dim, uv[k + 0], uv[k + 1]);
            }
        } else if (tu == GGML_TYPE_Q6_K && x_q8k) {
            for (int k = 0; k < 8; k += 2) {
                vec_dot_q6_k_q8_k_2row(
                    reinterpret_cast<const BlockQ6_K*>(bu + static_cast<size_t>(r + k + 0) * su),
                    reinterpret_cast<const BlockQ6_K*>(bu + static_cast<size_t>(r + k + 1) * su),
                    x_q8k, in_dim, uv[k + 0], uv[k + 1]);
            }
        } else if (tu == GGML_TYPE_Q5_K && x_q8k) {
            for (int k = 0; k < 8; k += 2) {
                vec_dot_q5_k_q8_k_2row(
                    reinterpret_cast<const BlockQ5_K*>(bu + static_cast<size_t>(r + k + 0) * su),
                    reinterpret_cast<const BlockQ5_K*>(bu + static_cast<size_t>(r + k + 1) * su),
                    x_q8k, in_dim, uv[k + 0], uv[k + 1]);
            }
        } else if (tu == GGML_TYPE_Q4_0 && x_q8) {
            for (int k = 0; k < 8; k += 4) {
                vec_dot_q4_0_q8_4row(
                    reinterpret_cast<const BlockQ4_0*>(bu + static_cast<size_t>(r + k + 0) * su),
                    reinterpret_cast<const BlockQ4_0*>(bu + static_cast<size_t>(r + k + 1) * su),
                    reinterpret_cast<const BlockQ4_0*>(bu + static_cast<size_t>(r + k + 2) * su),
                    reinterpret_cast<const BlockQ4_0*>(bu + static_cast<size_t>(r + k + 3) * su),
                    x_q8, in_dim, uv + k);
            }
        } else if (tu == GGML_TYPE_Q8_0 && x_q8) {
            for (int k = 0; k < 8; k += 4) {
                vec_dot_q8_0_q8_4row(
                    reinterpret_cast<const BlockQ8_0*>(bu + static_cast<size_t>(r + k + 0) * su),
                    reinterpret_cast<const BlockQ8_0*>(bu + static_cast<size_t>(r + k + 1) * su),
                    reinterpret_cast<const BlockQ8_0*>(bu + static_cast<size_t>(r + k + 2) * su),
                    reinterpret_cast<const BlockQ8_0*>(bu + static_cast<size_t>(r + k + 3) * su),
                    x_q8, in_dim, uv + k);
            }
        } else {
            for (int k = 0; k < 8; ++k) {
                uv[k] = vec_dot_dispatch(bu + static_cast<size_t>(r + k) * su, tu, x, x_q8, x_q8k, in_dim);
            }
        }
        __m256 vg = _mm256_loadu_ps(out + r);
        __m256 vu = _mm256_load_ps(uv);
        __m256 vs = _mm256_div_ps(vg, _mm256_add_ps(v_one, fast_exp_avx2(_mm256_xor_ps(vg, v_neg0))));
        _mm256_storeu_ps(out + r, _mm256_mul_ps(vs, vu));
    }
#endif
    for (; r < r_end; ++r) {
        const float g = out[r];
        const float u = vec_dot_dispatch(bu + static_cast<size_t>(r) * su, tu, x, x_q8, x_q8k, in_dim);
        out[r] = (g / (1.0f + std::exp(-g))) * u;
    }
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
    std::vector<BlockQ8_K> local_q8k;
    const BlockQ8Act* x_q8 = x_q8_in;
    const BlockQ8_K* x_q8k = nullptr;

    if (ggml_is_k_quant(wtype) && x != nullptr && (in_dim % 256 == 0)) {
        local_q8k.resize(static_cast<size_t>(in_dim / 256));
        quantize_act_q8_k(x, local_q8k.data(), in_dim);
        x_q8k = local_q8k.data();
    } else if (is_quantized_type(wtype) && x_q8 == nullptr) {
        local_q8.resize(static_cast<size_t>(in_dim / 32));
        quantize_act_q8(x, local_q8.data(), in_dim);
        x_q8 = local_q8.data();
    }

    const int n_threads = get_engine_threads();
    if (out_dim < 256 || n_threads <= 1) {
        matvec_rows_range(W, wtype, x, x_q8, x_q8k, bias, y, 0, out_dim, in_dim);
        return;
    }

#if defined(_OPENMP)
    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        const int nt  = omp_get_num_threads();
        const int r0 = (out_dim * tid) / nt;
        const int r1 = (out_dim * (tid + 1)) / nt;
        matvec_rows_range(W, wtype, x, x_q8, x_q8k, bias, y, r0, r1, in_dim);
    }
#else
    matvec_rows_range(W, wtype, x, x_q8, x_q8k, bias, y, 0, out_dim, in_dim);
#endif
}

// ============================================================================
// Batched Prefill Matmul (4-token AVX2 fast paths for Q4_K, Q5_K, Q6_K, Q4_0, Q8_0)
// ============================================================================

void matmul_batch_rows_range(
    const void* W,
    GgmlType wtype,
    const float* X,
    const BlockQ8Act* X_q8,
    const BlockQ8_K* X_q8k,
    const float* bias,
    float* Y,
    int seq_len,
    int out_dim,
    int in_dim,
    int r_begin,
    int r_end
) {
    if (seq_len <= 0 || r_begin >= r_end) return;
    const size_t stride = ggml_row_bytes(wtype, static_cast<size_t>(in_dim));
    const auto* base = static_cast<const uint8_t*>(W);
    const int nb32  = in_dim / 32;
    const int nb256 = in_dim / 256;

    for (int r = r_begin; r < r_end; ++r) {
        const uint8_t* row_ptr = base + static_cast<size_t>(r) * stride;
        const float b = bias ? bias[r] : 0.0f;

#if defined(__AVX2__)
        if (wtype == GGML_TYPE_Q4_K && X_q8k) {
            const auto* wb = reinterpret_cast<const BlockQ4_K*>(row_ptr);
            const __m256i mask_lo = _mm256_set1_epi8(0x0F);
            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8_K* xt0 = X_q8k + static_cast<size_t>(t + 0) * nb256;
                const BlockQ8_K* xt1 = X_q8k + static_cast<size_t>(t + 1) * nb256;
                const BlockQ8_K* xt2 = X_q8k + static_cast<size_t>(t + 2) * nb256;
                const BlockQ8_K* xt3 = X_q8k + static_cast<size_t>(t + 3) * nb256;
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();

                for (int i = 0; i < nb256; ++i) {
                    const float dw = fp16_to_fp32(wb[i].d);
                    const float dm = fp16_to_fp32(wb[i].dmin);
                    uint8_t sc[8], m[8];
                    unpack_scales_min_k4(wb[i].scales, sc, m);

                    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                    const uint8_t* qs = wb[i].qs;

                    for (int g = 0; g < 4; ++g) {
                        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
                        __m256i qlo = _mm256_and_si256(raw, mask_lo);
                        __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                        __m256i vsc0 = _mm256_set1_epi16(sc[2 * g + 0]);
                        __m256i vsc1 = _mm256_set1_epi16(sc[2 * g + 1]);
                        const int off = g * 64;

                        auto do_tok = [&](const BlockQ8_K& xk, __m256i& acc) {
                            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off))), vsc0);
                            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off + 32))), vsc1);
                            acc = _mm256_add_epi32(acc, _mm256_add_epi32(p0, p1));
                        };
                        do_tok(xt0[i], a0);
                        do_tok(xt1[i], a1);
                        do_tok(xt2[i], a2);
                        do_tok(xt3[i], a3);
                        qs += 32;
                    }

                    __m128i m8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m)));
                    __m256i m16 = _mm256_set_m128i(_mm_unpackhi_epi16(m8, m8), _mm_unpacklo_epi16(m8, m8));

                    auto fin_tok = [&](const BlockQ8_K& xk, __m256i acc, __m256& v) {
                        __m256i mp = _mm256_madd_epi16(m16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.bsums)));
                        v = _mm256_fmadd_ps(_mm256_set1_ps(dw * xk.d), _mm256_cvtepi32_ps(acc), v);
                        v = _mm256_fnmadd_ps(_mm256_set1_ps(dm * xk.d), _mm256_cvtepi32_ps(mp), v);
                    };
                    fin_tok(xt0[i], a0, v0);
                    fin_tok(xt1[i], a1, v1);
                    fin_tok(xt2[i], a2, v2);
                    fin_tok(xt3[i], a3, v3);
                }
                Y[static_cast<size_t>(t + 0) * out_dim + r] = hsum256_ps(v0) + b;
                Y[static_cast<size_t>(t + 1) * out_dim + r] = hsum256_ps(v1) + b;
                Y[static_cast<size_t>(t + 2) * out_dim + r] = hsum256_ps(v2) + b;
                Y[static_cast<size_t>(t + 3) * out_dim + r] = hsum256_ps(v3) + b;
            }
            for (; t < seq_len; ++t) {
                Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_q4_k_q8_k(wb, X_q8k + static_cast<size_t>(t) * nb256, in_dim) + b;
            }
            continue;
        }
        if (wtype == GGML_TYPE_Q5_K && X_q8k) {
            const auto* wb = reinterpret_cast<const BlockQ5_K*>(row_ptr);
            const __m256i mask_lo = _mm256_set1_epi8(0x0F);
            const __m256i bit0    = _mm256_set1_epi8(0x01);
            const __m256i bit1    = _mm256_set1_epi8(0x02);
            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8_K* xt0 = X_q8k + static_cast<size_t>(t + 0) * nb256;
                const BlockQ8_K* xt1 = X_q8k + static_cast<size_t>(t + 1) * nb256;
                const BlockQ8_K* xt2 = X_q8k + static_cast<size_t>(t + 2) * nb256;
                const BlockQ8_K* xt3 = X_q8k + static_cast<size_t>(t + 3) * nb256;
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();

                for (int i = 0; i < nb256; ++i) {
                    const float dw = fp16_to_fp32(wb[i].d);
                    const float dm = fp16_to_fp32(wb[i].dmin);
                    uint8_t sc[8], m[8];
                    unpack_scales_min_k4(wb[i].scales, sc, m);

                    __m256i qh_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[i].qh));
                    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                    const uint8_t* qs = wb[i].qs;

                    for (int g = 0; g < 4; ++g) {
                        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
                        __m256i qlo = _mm256_or_si256(_mm256_and_si256(raw, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit0), 4));
                        __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit1), 3));
                        __m256i vsc0 = _mm256_set1_epi16(sc[2 * g + 0]);
                        __m256i vsc1 = _mm256_set1_epi16(sc[2 * g + 1]);
                        const int off = g * 64;

                        auto do_tok = [&](const BlockQ8_K& xk, __m256i& acc) {
                            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off))), vsc0);
                            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off + 32))), vsc1);
                            acc = _mm256_add_epi32(acc, _mm256_add_epi32(p0, p1));
                        };
                        do_tok(xt0[i], a0);
                        do_tok(xt1[i], a1);
                        do_tok(xt2[i], a2);
                        do_tok(xt3[i], a3);
                        qh_cur = _mm256_srli_epi16(qh_cur, 2);
                        qs += 32;
                    }

                    __m128i m8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m)));
                    __m256i m16 = _mm256_set_m128i(_mm_unpackhi_epi16(m8, m8), _mm_unpacklo_epi16(m8, m8));
                    auto fin_tok = [&](const BlockQ8_K& xk, __m256i acc, __m256& v) {
                        __m256i mp = _mm256_madd_epi16(m16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.bsums)));
                        v = _mm256_fmadd_ps(_mm256_set1_ps(dw * xk.d), _mm256_cvtepi32_ps(acc), v);
                        v = _mm256_fnmadd_ps(_mm256_set1_ps(dm * xk.d), _mm256_cvtepi32_ps(mp), v);
                    };
                    fin_tok(xt0[i], a0, v0);
                    fin_tok(xt1[i], a1, v1);
                    fin_tok(xt2[i], a2, v2);
                    fin_tok(xt3[i], a3, v3);
                }
                Y[static_cast<size_t>(t + 0) * out_dim + r] = hsum256_ps(v0) + b;
                Y[static_cast<size_t>(t + 1) * out_dim + r] = hsum256_ps(v1) + b;
                Y[static_cast<size_t>(t + 2) * out_dim + r] = hsum256_ps(v2) + b;
                Y[static_cast<size_t>(t + 3) * out_dim + r] = hsum256_ps(v3) + b;
            }
            for (; t < seq_len; ++t) {
                Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_q5_k_q8_k(wb, X_q8k + static_cast<size_t>(t) * nb256, in_dim) + b;
            }
            continue;
        }
        if (wtype == GGML_TYPE_Q6_K && X_q8k) {
            const auto* wb = reinterpret_cast<const BlockQ6_K*>(row_ptr);
            const __m256i mask_lo4 = _mm256_set1_epi8(0x0F);
            const __m256i mask_hi2 = _mm256_set1_epi8(0x03);
            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8_K* xt0 = X_q8k + static_cast<size_t>(t + 0) * nb256;
                const BlockQ8_K* xt1 = X_q8k + static_cast<size_t>(t + 1) * nb256;
                const BlockQ8_K* xt2 = X_q8k + static_cast<size_t>(t + 2) * nb256;
                const BlockQ8_K* xt3 = X_q8k + static_cast<size_t>(t + 3) * nb256;
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();

                for (int i = 0; i < nb256; ++i) {
                    const float dw = fp16_to_fp32(wb[i].d);
                    const uint8_t* ql = wb[i].ql;
                    const uint8_t* qh = wb[i].qh;
                    const int8_t*  sc = wb[i].scales;
                    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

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

                        __m256i s0 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
                        __m256i s1 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
                        __m256i s2 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
                        __m256i s3 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));
                        const int off = half * 128;

                        auto do_tok = [&](const BlockQ8_K& xk, __m256i& acc) {
                            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off +  0))), s0);
                            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off + 32))), s1);
                            __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off + 64))), s2);
                            __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs + off + 96))), s3);
                            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
                        };
                        do_tok(xt0[i], a0);
                        do_tok(xt1[i], a1);
                        do_tok(xt2[i], a2);
                        do_tok(xt3[i], a3);
                        ql += 64; qh += 32; sc += 8;
                    }

                    __m256i vsc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[i].scales)));
                    auto fin_tok = [&](const BlockQ8_K& xk, __m256i acc, __m256& v) {
                        __m256i off32 = _mm256_slli_epi32(_mm256_madd_epi16(vsc16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.bsums))), 5);
                        v = _mm256_fmadd_ps(_mm256_set1_ps(dw * xk.d), _mm256_cvtepi32_ps(_mm256_sub_epi32(acc, off32)), v);
                    };
                    fin_tok(xt0[i], a0, v0);
                    fin_tok(xt1[i], a1, v1);
                    fin_tok(xt2[i], a2, v2);
                    fin_tok(xt3[i], a3, v3);
                }
                Y[static_cast<size_t>(t + 0) * out_dim + r] = hsum256_ps(v0) + b;
                Y[static_cast<size_t>(t + 1) * out_dim + r] = hsum256_ps(v1) + b;
                Y[static_cast<size_t>(t + 2) * out_dim + r] = hsum256_ps(v2) + b;
                Y[static_cast<size_t>(t + 3) * out_dim + r] = hsum256_ps(v3) + b;
            }
            for (; t < seq_len; ++t) {
                Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_q6_k_q8_k(wb, X_q8k + static_cast<size_t>(t) * nb256, in_dim) + b;
            }
            continue;
        }
        if (wtype == GGML_TYPE_Q4_0 && X_q8) {
            const auto* wb = reinterpret_cast<const BlockQ4_0*>(row_ptr);
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i ones16  = _mm256_set1_epi16(1);
            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8Act* x0 = X_q8 + static_cast<size_t>(t + 0) * nb32;
                const BlockQ8Act* x1 = X_q8 + static_cast<size_t>(t + 1) * nb32;
                const BlockQ8Act* x2 = X_q8 + static_cast<size_t>(t + 2) * nb32;
                const BlockQ8Act* x3 = X_q8 + static_cast<size_t>(t + 3) * nb32;
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                for (int i = 0; i < nb32; ++i) {
                    const float dw = fp16_to_fp32(wb[i].d);
                    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[i].qs));
                    __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), _mm_and_si128(raw, mask_lo));
                    auto do_tok = [&](const BlockQ8Act& xk, __m256& v, float& sm) {
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs))), ones16);
                        v = _mm256_fmadd_ps(_mm256_set1_ps(dw * xk.d), _mm256_cvtepi32_ps(p32), v);
                        sm += dw * xk.sum_d;
                    };
                    do_tok(x0[i], v0, m0);
                    do_tok(x1[i], v1, m1);
                    do_tok(x2[i], v2, m2);
                    do_tok(x3[i], v3, m3);
                }
                Y[static_cast<size_t>(t + 0) * out_dim + r] = hsum256_ps(v0) - 8.0f * m0 + b;
                Y[static_cast<size_t>(t + 1) * out_dim + r] = hsum256_ps(v1) - 8.0f * m1 + b;
                Y[static_cast<size_t>(t + 2) * out_dim + r] = hsum256_ps(v2) - 8.0f * m2 + b;
                Y[static_cast<size_t>(t + 3) * out_dim + r] = hsum256_ps(v3) - 8.0f * m3 + b;
            }
            for (; t < seq_len; ++t) {
                Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_q4_0_q8(wb, X_q8 + static_cast<size_t>(t) * nb32, in_dim) + b;
            }
            continue;
        }
        if (wtype == GGML_TYPE_Q8_0 && X_q8) {
            const auto* wb = reinterpret_cast<const BlockQ8_0*>(row_ptr);
            const __m256i ones16 = _mm256_set1_epi16(1);
            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8Act* x0 = X_q8 + static_cast<size_t>(t + 0) * nb32;
                const BlockQ8Act* x1 = X_q8 + static_cast<size_t>(t + 1) * nb32;
                const BlockQ8Act* x2 = X_q8 + static_cast<size_t>(t + 2) * nb32;
                const BlockQ8Act* x3 = X_q8 + static_cast<size_t>(t + 3) * nb32;
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
                for (int i = 0; i < nb32; ++i) {
                    const float dw = fp16_to_fp32(wb[i].d);
                    __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[i].qs));
                    __m256i aw = _mm256_sign_epi8(qw, qw);
                    auto do_tok = [&](const BlockQ8Act& xk, __m256& v) {
                        __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xk.qs));
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qx, qw)), ones16);
                        v = _mm256_fmadd_ps(_mm256_set1_ps(dw * xk.d), _mm256_cvtepi32_ps(p32), v);
                    };
                    do_tok(x0[i], v0);
                    do_tok(x1[i], v1);
                    do_tok(x2[i], v2);
                    do_tok(x3[i], v3);
                }
                Y[static_cast<size_t>(t + 0) * out_dim + r] = hsum256_ps(v0) + b;
                Y[static_cast<size_t>(t + 1) * out_dim + r] = hsum256_ps(v1) + b;
                Y[static_cast<size_t>(t + 2) * out_dim + r] = hsum256_ps(v2) + b;
                Y[static_cast<size_t>(t + 3) * out_dim + r] = hsum256_ps(v3) + b;
            }
            for (; t < seq_len; ++t) {
                Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_q8_0_q8(wb, X_q8 + static_cast<size_t>(t) * nb32, in_dim) + b;
            }
            continue;
        }
#endif
        for (int t = 0; t < seq_len; ++t) {
            const float* xt = X ? (X + static_cast<size_t>(t) * in_dim) : nullptr;
            const BlockQ8Act* xqt  = X_q8  ? (X_q8  + static_cast<size_t>(t) * nb32)  : nullptr;
            const BlockQ8_K*  xqtK = X_q8k ? (X_q8k + static_cast<size_t>(t) * nb256) : nullptr;
            Y[static_cast<size_t>(t) * out_dim + r] = vec_dot_dispatch(row_ptr, wtype, xt, xqt, xqtK, in_dim) + b;
        }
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

    const bool use_q8k = ggml_is_k_quant(wtype) && (in_dim % 256 == 0);
    const bool use_q8  = !use_q8k && is_quantized_type(wtype);
    const int nb32  = in_dim / 32;
    const int nb256 = in_dim / 256;
    const int n_threads = get_engine_threads();

    std::vector<BlockQ8Act> X_q8;
    std::vector<BlockQ8_K>  X_q8k;
    if (use_q8k) {
        X_q8k.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(nb256));
    } else if (use_q8) {
        X_q8.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(nb32));
    }

#if defined(_OPENMP)
    #pragma omp parallel num_threads(n_threads) if(out_dim >= 64)
    {
        const int tid = omp_get_thread_num();
        const int nt  = omp_get_num_threads();
        if (use_q8k) {
            const int t0 = (seq_len * tid) / nt;
            const int t1 = (seq_len * (tid + 1)) / nt;
            for (int t = t0; t < t1; ++t) {
                quantize_act_q8_k(X + static_cast<size_t>(t) * in_dim,
                                  X_q8k.data() + static_cast<size_t>(t) * nb256, in_dim);
            }
            #pragma omp barrier
        } else if (use_q8) {
            const int t0 = (seq_len * tid) / nt;
            const int t1 = (seq_len * (tid + 1)) / nt;
            for (int t = t0; t < t1; ++t) {
                quantize_act_q8(X + static_cast<size_t>(t) * in_dim,
                                X_q8.data() + static_cast<size_t>(t) * nb32, in_dim);
            }
            #pragma omp barrier
        }
        const int r0 = (out_dim * tid) / nt;
        const int r1 = (out_dim * (tid + 1)) / nt;
        matmul_batch_rows_range(W, wtype, X,
                                use_q8 ? X_q8.data() : nullptr,
                                use_q8k ? X_q8k.data() : nullptr,
                                bias, Y, seq_len, out_dim, in_dim, r0, r1);
    }
#else
    if (use_q8k) {
        for (int t = 0; t < seq_len; ++t)
            quantize_act_q8_k(X + static_cast<size_t>(t) * in_dim, X_q8k.data() + static_cast<size_t>(t) * nb256, in_dim);
    } else if (use_q8) {
        for (int t = 0; t < seq_len; ++t)
            quantize_act_q8(X + static_cast<size_t>(t) * in_dim, X_q8.data() + static_cast<size_t>(t) * nb32, in_dim);
    }
    matmul_batch_rows_range(W, wtype, X,
                            use_q8 ? X_q8.data() : nullptr,
                            use_q8k ? X_q8k.data() : nullptr,
                            bias, Y, seq_len, out_dim, in_dim, 0, out_dim);
#endif
}

// ============================================================================
// Load-Time Weight Repacking & Zero-HSUM MR=8 x NR=4 Zen 3 AVX2 GEMM Microkernel
// ============================================================================

void repack_q4_0_8x(const void* src, int rows, int cols, RepackedMatrix& dst) {
    dst.type = GGML_TYPE_Q4_0;
    dst.rows = rows;
    dst.cols = cols;
    dst.rows_padded = ((rows + 7) / 8) * 8;
    const int nb_k = cols / 32;
    const int n_rb = dst.rows_padded / 8;
    constexpr size_t BLK_BYTES = 32 + 128; // float d[8] (32B) + uint8_t qs[128] (4x32B) = 160B
    dst.allocate(static_cast<size_t>(n_rb) * static_cast<size_t>(nb_k) * BLK_BYTES);
    if (!dst.data) return;

    const auto* src_b = static_cast<const BlockQ4_0*>(src);
    uint8_t* dst_base = dst.data.get();

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(get_engine_threads()) if(rows >= 256)
#endif
    for (int rb = 0; rb < n_rb; ++rb) {
        const int r0 = rb * 8;
        uint8_t* rb_ptr = dst_base + static_cast<size_t>(rb) * static_cast<size_t>(nb_k) * BLK_BYTES;
        for (int kb = 0; kb < nb_k; ++kb) {
            uint8_t* blk = rb_ptr + static_cast<size_t>(kb) * BLK_BYTES;
            float* d_out = reinterpret_cast<float*>(blk);
            uint8_t* q_out = blk + 32;
            uint8_t q32[8][32];

            for (int r = 0; r < 8; ++r) {
                if (r0 + r < rows) {
                    const BlockQ4_0& b = src_b[static_cast<size_t>(r0 + r) * nb_k + kb];
                    d_out[r] = fp16_to_fp32(b.d);
                    for (int j = 0; j < 16; ++j) {
                        q32[r][j]      = b.qs[j] & 0x0F;
                        q32[r][j + 16] = b.qs[j] >> 4;
                    }
                } else {
                    d_out[r] = 0.0f;
                    std::memset(q32[r], 0, 32);
                }
            }
            for (int p = 0; p < 4; ++p) {
                uint8_t* grp = q_out + p * 32;
                for (int r = 0; r < 8; ++r) {
                    for (int e = 0; e < 4; ++e) {
                        grp[4 * r + e] = static_cast<uint8_t>(q32[r][8 * p + e] | (q32[r][8 * p + 4 + e] << 4));
                    }
                }
            }
        }
    }
}

void repack_q8_0_8x(const void* src, int rows, int cols, RepackedMatrix& dst) {
    dst.type = GGML_TYPE_Q8_0;
    dst.rows = rows;
    dst.cols = cols;
    dst.rows_padded = ((rows + 7) / 8) * 8;
    const int nb_k = cols / 32;
    const int n_rb = dst.rows_padded / 8;
    constexpr size_t BLK_BYTES = 32 + 256; // float d[8] (32B) + int8_t qs[256] (8x32B) = 288B
    dst.allocate(static_cast<size_t>(n_rb) * static_cast<size_t>(nb_k) * BLK_BYTES);
    if (!dst.data) return;

    const auto* src_b = static_cast<const BlockQ8_0*>(src);
    uint8_t* dst_base = dst.data.get();

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(get_engine_threads()) if(rows >= 256)
#endif
    for (int rb = 0; rb < n_rb; ++rb) {
        const int r0 = rb * 8;
        uint8_t* rb_ptr = dst_base + static_cast<size_t>(rb) * static_cast<size_t>(nb_k) * BLK_BYTES;
        for (int kb = 0; kb < nb_k; ++kb) {
            uint8_t* blk = rb_ptr + static_cast<size_t>(kb) * BLK_BYTES;
            float* d_out = reinterpret_cast<float*>(blk);
            int8_t* q_out = reinterpret_cast<int8_t*>(blk + 32);

            for (int r = 0; r < 8; ++r) {
                if (r0 + r < rows) {
                    const BlockQ8_0& b = src_b[static_cast<size_t>(r0 + r) * nb_k + kb];
                    d_out[r] = fp16_to_fp32(b.d);
                    for (int g = 0; g < 8; ++g) {
                        std::memcpy(q_out + g * 32 + 4 * r, b.qs + 4 * g, 4);
                    }
                } else {
                    d_out[r] = 0.0f;
                    for (int g = 0; g < 8; ++g) {
                        std::memset(q_out + g * 32 + 4 * r, 0, 4);
                    }
                }
            }
        }
    }
}

void matmul_repacked_range(
    const RepackedMatrix& W,
    const BlockQ8Act* X_q8,
    const float* bias,
    float* Y,
    int seq_len,
    int r_begin,
    int r_end
) {
    if (W.empty() || !X_q8 || seq_len <= 0 || r_begin >= r_end) return;
    if (r_end > W.rows_padded) r_end = W.rows_padded;
    const int out_dim = W.rows;
    const int nb_k = W.cols / 32;
    const uint8_t* w_base = W.data.get();

#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);

    if (W.type == GGML_TYPE_Q4_0) {
        constexpr size_t BLK_BYTES = 160;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);

        for (int r = r_begin; r < r_end; r += 8) {
            if (r >= out_dim) break;
            const int valid_rows = std::min(8, std::min(out_dim, r_end) - r);
            const uint8_t* rb_ptr = w_base + static_cast<size_t>(r / 8) * static_cast<size_t>(nb_k) * BLK_BYTES;

            __m256 vbias = _mm256_setzero_ps();
            if (bias) {
                if (valid_rows == 8) {
                    vbias = _mm256_loadu_ps(bias + r);
                } else {
                    alignas(32) float btmp[8] = {0};
                    for (int rr = 0; rr < valid_rows; ++rr) btmp[rr] = bias[r + rr];
                    vbias = _mm256_load_ps(btmp);
                }
            }

            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8Act* x0 = X_q8 + static_cast<size_t>(t + 0) * nb_k;
                const BlockQ8Act* x1 = X_q8 + static_cast<size_t>(t + 1) * nb_k;
                const BlockQ8Act* x2 = X_q8 + static_cast<size_t>(t + 2) * nb_k;
                const BlockQ8Act* x3 = X_q8 + static_cast<size_t>(t + 3) * nb_k;

                __m256 acc0 = vbias, acc1 = vbias, acc2 = vbias, acc3 = vbias;
                const uint8_t* blk = rb_ptr;

                for (int kb = 0; kb < nb_k; ++kb, blk += BLK_BYTES) {
                    if (kb + 2 < nb_k) {
                        _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * BLK_BYTES), _MM_HINT_T0);
                    }
                    __m256i a0 = _mm256_setzero_si256();
                    __m256i a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256();
                    __m256i a3 = _mm256_setzero_si256();

                    const uint8_t* qp = blk + 32;
                    for (int p = 0; p < 4; ++p, qp += 32) {
                        __m256i raw  = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp));
                        __m256i w_lo = _mm256_and_si256(raw, mask_0f);
                        __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                        const int off = p * 8;

                        int32_t xl, xh;
                        std::memcpy(&xl, x0[kb].qs + off, 4);     std::memcpy(&xh, x0[kb].qs + off + 4, 4);
                        a0 = _mm256_add_epi16(a0, _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, _mm256_set1_epi32(xl)),
                                                                   _mm256_maddubs_epi16(w_hi, _mm256_set1_epi32(xh))));
                        std::memcpy(&xl, x1[kb].qs + off, 4);     std::memcpy(&xh, x1[kb].qs + off + 4, 4);
                        a1 = _mm256_add_epi16(a1, _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, _mm256_set1_epi32(xl)),
                                                                   _mm256_maddubs_epi16(w_hi, _mm256_set1_epi32(xh))));
                        std::memcpy(&xl, x2[kb].qs + off, 4);     std::memcpy(&xh, x2[kb].qs + off + 4, 4);
                        a2 = _mm256_add_epi16(a2, _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, _mm256_set1_epi32(xl)),
                                                                   _mm256_maddubs_epi16(w_hi, _mm256_set1_epi32(xh))));
                        std::memcpy(&xl, x3[kb].qs + off, 4);     std::memcpy(&xh, x3[kb].qs + off + 4, 4);
                        a3 = _mm256_add_epi16(a3, _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, _mm256_set1_epi32(xl)),
                                                                   _mm256_maddubs_epi16(w_hi, _mm256_set1_epi32(xh))));
                    }

                    __m256 vd = _mm256_load_ps(reinterpret_cast<const float*>(blk));
                    __m256 f0 = _mm256_fmsub_ps(_mm256_set1_ps(x0[kb].d), _mm256_cvtepi32_ps(_mm256_madd_epi16(a0, ones16)), _mm256_set1_ps(8.0f * x0[kb].sum_d));
                    __m256 f1 = _mm256_fmsub_ps(_mm256_set1_ps(x1[kb].d), _mm256_cvtepi32_ps(_mm256_madd_epi16(a1, ones16)), _mm256_set1_ps(8.0f * x1[kb].sum_d));
                    __m256 f2 = _mm256_fmsub_ps(_mm256_set1_ps(x2[kb].d), _mm256_cvtepi32_ps(_mm256_madd_epi16(a2, ones16)), _mm256_set1_ps(8.0f * x2[kb].sum_d));
                    __m256 f3 = _mm256_fmsub_ps(_mm256_set1_ps(x3[kb].d), _mm256_cvtepi32_ps(_mm256_madd_epi16(a3, ones16)), _mm256_set1_ps(8.0f * x3[kb].sum_d));
                    acc0 = _mm256_fmadd_ps(vd, f0, acc0);
                    acc1 = _mm256_fmadd_ps(vd, f1, acc1);
                    acc2 = _mm256_fmadd_ps(vd, f2, acc2);
                    acc3 = _mm256_fmadd_ps(vd, f3, acc3);
                }

                if (valid_rows == 8) {
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 0) * out_dim + r], acc0);
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 1) * out_dim + r], acc1);
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 2) * out_dim + r], acc2);
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 3) * out_dim + r], acc3);
                } else {
                    const __m256 arr[4] = {acc0, acc1, acc2, acc3};
                    alignas(32) float tmp[8];
                    for (int k = 0; k < 4; ++k) {
                        _mm256_store_ps(tmp, arr[k]);
                        for (int rr = 0; rr < valid_rows; ++rr) {
                            Y[static_cast<size_t>(t + k) * out_dim + r + rr] = tmp[rr];
                        }
                    }
                }
            }

            // Tail NR = 1..3 tokens
            for (; t < seq_len; ++t) {
                const BlockQ8Act* xt = X_q8 + static_cast<size_t>(t) * nb_k;
                __m256 acc = vbias;
                const uint8_t* blk = rb_ptr;
                for (int kb = 0; kb < nb_k; ++kb, blk += BLK_BYTES) {
                    __m256i a = _mm256_setzero_si256();
                    const uint8_t* qp = blk + 32;
                    for (int p = 0; p < 4; ++p, qp += 32) {
                        __m256i raw  = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp));
                        __m256i w_lo = _mm256_and_si256(raw, mask_0f);
                        __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                        int32_t xl, xh;
                        std::memcpy(&xl, xt[kb].qs + p * 8, 4);
                        std::memcpy(&xh, xt[kb].qs + p * 8 + 4, 4);
                        a = _mm256_add_epi16(a, _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, _mm256_set1_epi32(xl)),
                                                                 _mm256_maddubs_epi16(w_hi, _mm256_set1_epi32(xh))));
                    }
                    __m256 vd = _mm256_load_ps(reinterpret_cast<const float*>(blk));
                    __m256 f  = _mm256_fmsub_ps(_mm256_set1_ps(xt[kb].d), _mm256_cvtepi32_ps(_mm256_madd_epi16(a, ones16)), _mm256_set1_ps(8.0f * xt[kb].sum_d));
                    acc = _mm256_fmadd_ps(vd, f, acc);
                }
                if (valid_rows == 8) {
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t) * out_dim + r], acc);
                } else {
                    alignas(32) float tmp[8];
                    _mm256_store_ps(tmp, acc);
                    for (int rr = 0; rr < valid_rows; ++rr) Y[static_cast<size_t>(t) * out_dim + r + rr] = tmp[rr];
                }
            }
        }
        return;
    }

    if (W.type == GGML_TYPE_Q8_0) {
        constexpr size_t BLK_BYTES = 288;

        for (int r = r_begin; r < r_end; r += 8) {
            if (r >= out_dim) break;
            const int valid_rows = std::min(8, std::min(out_dim, r_end) - r);
            const uint8_t* rb_ptr = w_base + static_cast<size_t>(r / 8) * static_cast<size_t>(nb_k) * BLK_BYTES;

            __m256 vbias = _mm256_setzero_ps();
            if (bias) {
                if (valid_rows == 8) {
                    vbias = _mm256_loadu_ps(bias + r);
                } else {
                    alignas(32) float btmp[8] = {0};
                    for (int rr = 0; rr < valid_rows; ++rr) btmp[rr] = bias[r + rr];
                    vbias = _mm256_load_ps(btmp);
                }
            }

            int t = 0;
            for (; t + 4 <= seq_len; t += 4) {
                const BlockQ8Act* x0 = X_q8 + static_cast<size_t>(t + 0) * nb_k;
                const BlockQ8Act* x1 = X_q8 + static_cast<size_t>(t + 1) * nb_k;
                const BlockQ8Act* x2 = X_q8 + static_cast<size_t>(t + 2) * nb_k;
                const BlockQ8Act* x3 = X_q8 + static_cast<size_t>(t + 3) * nb_k;

                __m256 acc0 = vbias, acc1 = vbias, acc2 = vbias, acc3 = vbias;
                const uint8_t* blk = rb_ptr;

                for (int kb = 0; kb < nb_k; ++kb, blk += BLK_BYTES) {
                    if (kb + 2 < nb_k) {
                        _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * BLK_BYTES), _MM_HINT_T0);
                    }
                    __m256i a0 = _mm256_setzero_si256();
                    __m256i a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256();
                    __m256i a3 = _mm256_setzero_si256();

                    const uint8_t* qp = blk + 32;
                    for (int g = 0; g < 8; ++g, qp += 32) {
                        __m256i qw = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp));
                        __m256i aw = _mm256_sign_epi8(qw, qw);
                        const int off = g * 4;
                        int32_t xv;

                        std::memcpy(&xv, x0[kb].qs + off, 4);
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_set1_epi32(xv), qw)), ones16));
                        std::memcpy(&xv, x1[kb].qs + off, 4);
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_set1_epi32(xv), qw)), ones16));
                        std::memcpy(&xv, x2[kb].qs + off, 4);
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_set1_epi32(xv), qw)), ones16));
                        std::memcpy(&xv, x3[kb].qs + off, 4);
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_set1_epi32(xv), qw)), ones16));
                    }

                    __m256 vd = _mm256_load_ps(reinterpret_cast<const float*>(blk));
                    acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_set1_ps(x0[kb].d)), _mm256_cvtepi32_ps(a0), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_set1_ps(x1[kb].d)), _mm256_cvtepi32_ps(a1), acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_set1_ps(x2[kb].d)), _mm256_cvtepi32_ps(a2), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_set1_ps(x3[kb].d)), _mm256_cvtepi32_ps(a3), acc3);
                }

                if (valid_rows == 8) {
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 0) * out_dim + r], acc0);
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 1) * out_dim + r], acc1);
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 2) * out_dim + r], acc2);
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t + 3) * out_dim + r], acc3);
                } else {
                    const __m256 arr[4] = {acc0, acc1, acc2, acc3};
                    alignas(32) float tmp[8];
                    for (int k = 0; k < 4; ++k) {
                        _mm256_store_ps(tmp, arr[k]);
                        for (int rr = 0; rr < valid_rows; ++rr) {
                            Y[static_cast<size_t>(t + k) * out_dim + r + rr] = tmp[rr];
                        }
                    }
                }
            }

            // Tail NR = 1..3 tokens
            for (; t < seq_len; ++t) {
                const BlockQ8Act* xt = X_q8 + static_cast<size_t>(t) * nb_k;
                __m256 acc = vbias;
                const uint8_t* blk = rb_ptr;
                for (int kb = 0; kb < nb_k; ++kb, blk += BLK_BYTES) {
                    __m256i a = _mm256_setzero_si256();
                    const uint8_t* qp = blk + 32;
                    for (int g = 0; g < 8; ++g, qp += 32) {
                        __m256i qw = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp));
                        __m256i aw = _mm256_sign_epi8(qw, qw);
                        int32_t xv;
                        std::memcpy(&xv, xt[kb].qs + g * 4, 4);
                        a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_set1_epi32(xv), qw)), ones16));
                    }
                    __m256 vd = _mm256_load_ps(reinterpret_cast<const float*>(blk));
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_set1_ps(xt[kb].d)), _mm256_cvtepi32_ps(a), acc);
                }
                if (valid_rows == 8) {
                    _mm256_storeu_ps(&Y[static_cast<size_t>(t) * out_dim + r], acc);
                } else {
                    alignas(32) float tmp[8];
                    _mm256_store_ps(tmp, acc);
                    for (int rr = 0; rr < valid_rows; ++rr) Y[static_cast<size_t>(t) * out_dim + r + rr] = tmp[rr];
                }
            }
        }
        return;
    }
#else
    // Portable scalar fallback for repacked matrices
    for (int r = r_begin; r < r_end; r += 8) {
        if (r >= out_dim) break;
        const int valid_rows = std::min(8, std::min(out_dim, r_end) - r);
        const size_t blk_bytes = (W.type == GGML_TYPE_Q4_0) ? 160 : 288;
        const uint8_t* rb_ptr = w_base + static_cast<size_t>(r / 8) * static_cast<size_t>(nb_k) * blk_bytes;
        for (int t = 0; t < seq_len; ++t) {
            const BlockQ8Act* xt = X_q8 + static_cast<size_t>(t) * nb_k;
            float acc[8];
            for (int rr = 0; rr < valid_rows; ++rr) acc[rr] = bias ? bias[r + rr] : 0.0f;
            for (int kb = 0; kb < nb_k; ++kb) {
                const uint8_t* blk = rb_ptr + static_cast<size_t>(kb) * blk_bytes;
                const float* d = reinterpret_cast<const float*>(blk);
                if (W.type == GGML_TYPE_Q4_0) {
                    const uint8_t* qp = blk + 32;
                    for (int rr = 0; rr < valid_rows; ++rr) {
                        int32_t idot = 0;
                        for (int p = 0; p < 4; ++p) {
                            for (int e = 0; e < 4; ++e) {
                                uint8_t b = qp[p * 32 + 4 * rr + e];
                                idot += static_cast<int32_t>(b & 0x0F) * xt[kb].qs[8 * p + e];
                                idot += static_cast<int32_t>(b >> 4)   * xt[kb].qs[8 * p + 4 + e];
                            }
                        }
                        acc[rr] += d[rr] * (xt[kb].d * static_cast<float>(idot) - 8.0f * xt[kb].sum_d);
                    }
                } else {
                    const int8_t* qp = reinterpret_cast<const int8_t*>(blk + 32);
                    for (int rr = 0; rr < valid_rows; ++rr) {
                        int32_t idot = 0;
                        for (int g = 0; g < 8; ++g) {
                            for (int e = 0; e < 4; ++e) {
                                idot += static_cast<int32_t>(qp[g * 32 + 4 * rr + e]) * xt[kb].qs[4 * g + e];
                            }
                        }
                        acc[rr] += d[rr] * xt[kb].d * static_cast<float>(idot);
                    }
                }
            }
            for (int rr = 0; rr < valid_rows; ++rr) Y[static_cast<size_t>(t) * out_dim + r + rr] = acc[rr];
        }
    }
#endif
}

// ============================================================================
// Vectorized Norms, Activations & Cached RoPE
// ============================================================================

void rms_norm(float* out, const float* x, const float* weight, int n, float eps) {
    float ss = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    ss = hsum256_ps(_mm256_add_ps(acc0, acc1));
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
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(x + i));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(x + i + 8));
    }
    float sum = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) sum += x[i];
    const float mean = sum / static_cast<float>(n);
    const __m256 vmean = _mm256_set1_ps(mean);

    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vmean);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
        v1 = _mm256_fmadd_ps(d1, d1, v1);
    }
    float var = hsum256_ps(_mm256_add_ps(v0, v1));
    for (; i < n; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt(var / static_cast<float>(n) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        __m256 w = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(d, vinv), w));
    }
    for (; i < n; ++i) out[i] = (x[i] - mean) * inv * weight[i];
#else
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
#endif
}

void silu_mul(float* gate, const float* up, int n) {
    int i = 0;
#if defined(__AVX2__)
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    const __m256 v_neg0 = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vu = _mm256_loadu_ps(up + i);
        __m256 vs = _mm256_div_ps(vg, _mm256_add_ps(v_one, fast_exp_avx2(_mm256_xor_ps(vg, v_neg0))));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(vs, vu));
    }
#endif
    for (; i < n; ++i) {
        float g = gate[i];
        gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void gelu_tanh(float* x, int n) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    int i = 0;
#if defined(__AVX2__)
    // 0.5 * v * (1 + tanh(c)) == v / (1 + exp(-2*c))
    const __m256 v_k    = _mm256_set1_ps(-2.0f * SQRT_2_OVER_PI);
    const __m256 v_c3   = _mm256_set1_ps(0.044715f);
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 v  = _mm256_loadu_ps(x + i);
        __m256 v2 = _mm256_mul_ps(v, v);
        __m256 inner = _mm256_fmadd_ps(v_c3, v2, v_one);
        __m256 neg2c = _mm256_mul_ps(_mm256_mul_ps(v_k, v), inner);
        __m256 res   = _mm256_div_ps(v, _mm256_add_ps(v_one, fast_exp_avx2(neg2c)));
        _mm256_storeu_ps(x + i, res);
    }
#endif
    for (; i < n; ++i) {
        float v = x[i];
        float c = SQRT_2_OVER_PI * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + std::tanh(c));
    }
}

void softmax_inplace(float* x, int n) {
    if (n <= 0) return;
    float mx = x[0];
    int i = 0;
#if defined(__AVX2__)
    if (n >= 8) {
        __m256 vmx = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= n; i += 8) vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(x + i));
        mx = hmax256_ps(vmx);
    }
#endif
    for (; i < n; ++i) if (x[i] > mx) mx = x[i];

    float sum = 0.0f;
    i = 0;
#if defined(__AVX2__)
    __m256 vmx = _mm256_set1_ps(mx);
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmx));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum = hsum256_ps(vsum);
#endif
    for (; i < n; ++i) {
        float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    const float inv = 1.0f / (sum > 0.0f ? sum : 1.0f);
    i = 0;
#if defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    }
#endif
    for (; i < n; ++i) x[i] *= inv;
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

void apply_rope_cached(
    float* vec, int n_heads, int head_dim, int rope_dim,
    const float* cos_row, const float* sin_row, bool norm_interleaved
) {
    const int half = rope_dim / 2;
#if defined(__AVX2__)
    if (!norm_interleaved) {
        for (int h = 0; h < n_heads; ++h) {
            float* vh = vec + static_cast<size_t>(h) * head_dim;
            int i = 0;
            for (; i + 8 <= half; i += 8) {
                __m256 x0 = _mm256_loadu_ps(vh + i);
                __m256 x1 = _mm256_loadu_ps(vh + i + half);
                __m256 vc = _mm256_loadu_ps(cos_row + i);
                __m256 vs = _mm256_loadu_ps(sin_row + i);
                _mm256_storeu_ps(vh + i,        _mm256_fmsub_ps(x0, vc, _mm256_mul_ps(x1, vs)));
                _mm256_storeu_ps(vh + i + half, _mm256_fmadd_ps(x0, vs, _mm256_mul_ps(x1, vc)));
            }
            for (; i < half; ++i) {
                float x0 = vh[i], x1 = vh[i + half];
                float c = cos_row[i], s = sin_row[i];
                vh[i]        = x0 * c - x1 * s;
                vh[i + half] = x0 * s + x1 * c;
            }
        }
    } else {
        const __m256 sign_flip = _mm256_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f);
        for (int h = 0; h < n_heads; ++h) {
            float* vh = vec + static_cast<size_t>(h) * head_dim;
            int i = 0;
            for (; i + 4 <= half; i += 4) {
                __m128 c4 = _mm_loadu_ps(cos_row + i);
                __m128 s4 = _mm_loadu_ps(sin_row + i);
                __m256 cc = _mm256_set_m128(_mm_unpackhi_ps(c4, c4), _mm_unpacklo_ps(c4, c4));
                __m256 ss = _mm256_xor_ps(_mm256_set_m128(_mm_unpackhi_ps(s4, s4), _mm_unpacklo_ps(s4, s4)), sign_flip);
                __m256 v  = _mm256_loadu_ps(vh + 2 * i);
                __m256 vs = _mm256_permute_ps(v, 0xB1);
                _mm256_storeu_ps(vh + 2 * i, _mm256_fmadd_ps(vs, ss, _mm256_mul_ps(v, cc)));
            }
            for (; i < half; ++i) {
                float x0 = vh[2 * i + 0], x1 = vh[2 * i + 1];
                float c = cos_row[i], s = sin_row[i];
                vh[2 * i + 0] = x0 * c - x1 * s;
                vh[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
#else
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + static_cast<size_t>(h) * head_dim;
        if (norm_interleaved) {
            for (int i = 0; i < half; ++i) {
                float x0 = vh[2 * i + 0], x1 = vh[2 * i + 1];
                float c = cos_row[i], s = sin_row[i];
                vh[2 * i + 0] = x0 * c - x1 * s;
                vh[2 * i + 1] = x0 * s + x1 * c;
            }
        } else {
            for (int i = 0; i < half; ++i) {
                float x0 = vh[i], x1 = vh[i + half];
                float c = cos_row[i], s = sin_row[i];
                vh[i]        = x0 * c - x1 * s;
                vh[i + half] = x0 * s + x1 * c;
            }
        }
    }
#endif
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
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks +  0)))), _mm256_loadu_ps(qp +  0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks +  8)))), _mm256_loadu_ps(qp +  8), sum1);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks + 16)))), _mm256_loadu_ps(qp + 16), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks + 24)))), _mm256_loadu_ps(qp + 24), sum1);
        acc += dk * hsum256_ps(_mm256_add_ps(sum0, sum1));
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
    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= dim; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    }
#endif
    for (; i < dim; ++i) dst[i] = fp32_to_fp16(src[i]);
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
