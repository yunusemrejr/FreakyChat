#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FreakyEngine FreakyEngine;

typedef enum FreakyArch {
    FREAKY_ARCH_UNKNOWN = 0,
    FREAKY_ARCH_NANBEIGE = 1,
    FREAKY_ARCH_LLAMA = 2,
    FREAKY_ARCH_QWEN2 = 3,
    FREAKY_ARCH_QWEN3 = 4,
    FREAKY_ARCH_MISTRAL = 5,
    FREAKY_ARCH_PHI3 = 6,
    FREAKY_ARCH_GEMMA2 = 7,
    FREAKY_ARCH_BASIL_DUODIT = 100
} FreakyArch;

typedef enum FreakyKvQuant {
    FREAKY_KV_F16 = 0,
    FREAKY_KV_Q8_0 = 1
} FreakyKvQuant;

typedef enum FreakyBasilQuant {
    FREAKY_BASIL_Q4_0 = 0,
    FREAKY_BASIL_Q8_0 = 1,
    FREAKY_BASIL_BF16 = 2
} FreakyBasilQuant;

typedef enum FreakyBasilMode {
    FREAKY_BASIL_MODE_FAST = 0,      // Reference "gated_of": entropy-bounded free commits + verified drafts
    FREAKY_BASIL_MODE_BALANCED = 1,  // Reference "gated_of_nofree": verified drafts only
    FREAKY_BASIL_MODE_STEPWISE = 2   // Reference "stepwise": one token per pass
} FreakyBasilMode;

typedef struct FreakyCpuInfo {
    char model_name[128];
    int32_t physical_cores;
    int32_t logical_cores;
    int32_t has_avx2;
    int32_t has_fma;
    int32_t has_f16c;
    int32_t has_avx512;
    int32_t recommended_threads;
    uint64_t total_ram_bytes;
    uint64_t avail_ram_bytes;
} FreakyCpuInfo;

typedef struct FreakyModelInfo {
    int32_t arch;
    char arch_name[64];
    char model_name[128];
    char quant_label[32];
    int32_t vocab_size;
    int32_t hidden_size;
    int32_t n_layers;
    int32_t n_logical_layers;
    int32_t n_loops;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t max_context;
    int32_t active_context;
    int32_t block_size;      // 32 for Basil-1B diffusion, 1 for autoregressive
    int32_t bos_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;
    int32_t kv_quant;        // FreakyKvQuant
    uint64_t weights_bytes;
    uint64_t kv_cache_bytes;
    int32_t is_diffusion;
    int32_t supports_thinking;
} FreakyModelInfo;

typedef struct FreakyGenParams {
    int32_t max_new_tokens;
    float temperature;
    float top_p;
    int32_t top_k;
    float repeat_penalty;
    uint64_t seed;
    int32_t basil_mode;       // FreakyBasilMode
    int32_t basil_loops;      // 0 = model default (4), or 1..4 for turbo tuning
    float basil_conf_thresh;  // Unused: the reference samplers take no confidence threshold (keep 0.0)
    int32_t stop_tokens[8];
    int32_t n_stop_tokens;
    const uint8_t* cancel_flag; // Optional; nonzero aborts AR generation. Access atomically.
} FreakyGenParams;

typedef enum FreakyStopReason {
    FREAKY_STOP_EOS = 0,
    FREAKY_STOP_MAX_TOKENS = 1,
    FREAKY_STOP_ABORTED = 2,
    FREAKY_STOP_CONTEXT_FULL = 3
} FreakyStopReason;

typedef struct FreakyGenStats {
    int32_t prompt_tokens;
    int32_t generated_tokens;
    double prefill_ms;
    double decode_ms;
    double tokens_per_sec;
    int32_t kv_used_tokens;
    int32_t kv_capacity_tokens;
    int32_t kv_compactions;  // Basil prompt pruning; always zero for AR
    int32_t forward_passes;
    int32_t stop_reason;     // FreakyStopReason
    int32_t prefill_tokens;  // Prompt tokens computed this call (the rest came from the KV cache)
} FreakyGenStats;

// Callback for autoregressive token streaming. Return 0 to continue, non-zero to abort.
typedef int (*FreakyTokenCallback)(int32_t token_id, int32_t loop_phase, void* user_data);

// Callback for Basil-1B block diffusion live visualization.
// Gives current 32-token block draft IDs, per-slot confidence [0..1], frozen mask (0/1),
// step number, and block index. Return 0 to continue, non-zero to abort.
typedef int (*FreakyDiffusionCallback)(
    const int32_t* block_tokens,
    const float* block_conf,
    const uint8_t* block_frozen,
    int32_t block_len,
    int32_t block_index,
    int32_t step,
    int32_t committed_so_far,
    void* user_data
);

// Progress callback for quantization/conversion (0.0 .. 1.0)
typedef void (*FreakyProgressCallback)(float progress, const char* stage, void* user_data);

// Hardware detection & runtime tuning
void freaky_detect_cpu(FreakyCpuInfo* out);
void freaky_set_num_threads(int32_t n_threads);
int32_t freaky_get_num_threads(void);

// Model loading (GGUF autoregressive/looped OR Basil-1B safetensors / FCQ directory)
FreakyEngine* freaky_load_gguf(
    const char* gguf_path,
    int32_t n_ctx,
    int32_t kv_quant,
    int32_t n_threads,
    char* err_buf,
    size_t err_buf_len
);

FreakyEngine* freaky_load_basil(
    const char* model_dir,
    int32_t n_ctx,
    int32_t basil_quant,
    int32_t n_threads,
    FreakyProgressCallback progress_cb,
    void* progress_user_data,
    char* err_buf,
    size_t err_buf_len
);

void freaky_free(FreakyEngine* engine);
void freaky_get_model_info(const FreakyEngine* engine, FreakyModelInfo* out);

// GGUF embedded tokenizer metadata extraction (caller frees with freaky_free_string)
// Returns JSON string with tokens, scores, token_types, merges, model, bos/eos/pad, chat_template.
char* freaky_gguf_export_tokenizer_json(const FreakyEngine* engine);
void freaky_free_string(char* s);

// KV Cache & Harness-Level Dynamic Context Adjustments
void freaky_kv_clear(FreakyEngine* engine);
int32_t freaky_kv_used(const FreakyEngine* engine);
int32_t freaky_kv_capacity(const FreakyEngine* engine);
uint64_t freaky_kv_bytes(const FreakyEngine* engine);

// Remove [start, end) from the AR KV cache and re-rotate shifted keys.
// Returns the new used count, or -1 on error.
int32_t freaky_kv_remove_range(FreakyEngine* engine, int32_t start, int32_t end);

// Resize KV capacity; preserve the prefix up to the new capacity if quantization is unchanged.
// Returns the new capacity, or -1 on error.
int32_t freaky_kv_resize(FreakyEngine* engine, int32_t new_ctx, int32_t kv_quant);

// Save/restore an AR KV snapshot. Save returns 0; load returns the restored used count.
// On error either returns -1, and load leaves the cache unchanged.
int32_t freaky_kv_save(const FreakyEngine* engine, const char* path);
int32_t freaky_kv_load(FreakyEngine* engine, const char* path);

// Last error on this thread (empty if none); copy before another fallible API call.
const char* freaky_last_error(void);

// Autoregressive generation (Nanbeige4.3-3B, Llama, Qwen2/3, Mistral, etc.)
int32_t freaky_generate_ar(
    FreakyEngine* engine,
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    int32_t kv_prefix_keep,  // Number of prefix tokens already in KV cache to reuse (0 = full reset)
    const FreakyGenParams* params,
    FreakyTokenCallback cb,
    void* user_data,
    FreakyGenStats* out_stats
);

// Basil-1B DuoDiT block-diffusion generation
int32_t freaky_generate_basil(
    FreakyEngine* engine,
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    const FreakyGenParams* params,
    FreakyTokenCallback commit_cb,
    FreakyDiffusionCallback diff_cb,
    void* user_data,
    FreakyGenStats* out_stats
);

// Fast micro-benchmark of the SIMD AVX2/FMA kernel (returns GFLOP/s effective quantized throughput)
double freaky_benchmark_simd(int32_t n_threads);

// Self-test entry point (returns 0 on all math & kernel checks passing)
int32_t freaky_run_self_tests(char* report_buf, size_t report_buf_len);

#ifdef __cplusplus
}
#endif
