#pragma once

#include "freaky_engine.h"
#include "gguf_loader.hpp"
#include "simd_kernels.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace freaky {

struct TransformerLayer {
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> q_norm; // optional (Qwen3)
    std::vector<float> k_norm; // optional (Qwen3)

    const GgufTensor* wq = nullptr;
    const GgufTensor* wk = nullptr;
    const GgufTensor* wv = nullptr;
    const GgufTensor* wo = nullptr;
    std::vector<float> bq; // optional bias (Qwen2)
    std::vector<float> bk;
    std::vector<float> bv;

    const GgufTensor* w_gate = nullptr;
    const GgufTensor* w_up   = nullptr;
    const GgufTensor* w_down = nullptr;
};

struct KvCache {
    int n_layers = 0;
    int max_ctx = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int kv_dim = 0;
    FreakyKvQuant quant = FREAKY_KV_Q8_0;
    int used = 0;

    // Q8_0 storage: [n_layers * max_ctx * (kv_dim / 32)]
    std::vector<BlockQ8_0> k_q8;
    std::vector<BlockQ8_0> v_q8;

    // F16 storage: [n_layers * max_ctx * kv_dim]
    std::vector<uint16_t> k_f16;
    std::vector<uint16_t> v_f16;

    void allocate(int layers, int ctx, int kv_heads, int hdim, FreakyKvQuant q);
    void clear() { used = 0; }
    uint64_t bytes() const;

    void store(int layer, int pos, const float* k, const float* v);
    float dot_k(int layer, int pos, int kv_head, const float* q_head) const;
    void accum_v(int layer, int pos, int kv_head, float weight, float* out_head) const;

    // Attention-sink + sliding-window compaction with exact RoPE position-shift correction
    int compact(int sink_tokens, int keep_recent, int rope_dim, float rope_base, bool rope_norm);
};

class TransformerEngine {
public:
    static constexpr int PREFILL_CHUNK = 32;

    GgufFile gguf;
    FreakyModelInfo info{};

    int vocab_size = 0;
    int hidden_size = 0;
    int ffn_size = 0;
    int n_phys_layers = 0;
    int n_loops = 1;
    int n_logical_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool rope_norm_interleaved = true;
    bool skip_loop_final_norm = false;

    const GgufTensor* tok_embd = nullptr;
    const GgufTensor* lm_head  = nullptr;
    std::vector<float> output_norm;
    std::vector<TransformerLayer> layers;

    KvCache kv;
    int total_compactions = 0;

    // Precomputed RoPE cos/sin tables [rope_table_ctx * (rope_dim / 2)]
    int rope_table_ctx = 0;
    std::vector<float> rope_cos_table;
    std::vector<float> rope_sin_table;

    // Reusable decode scratch buffers
    std::vector<float> x_buf;
    std::vector<float> xb_buf;
    std::vector<float> q_buf;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> attn_out_buf;
    std::vector<float> gate_buf;
    std::vector<float> up_buf;
    std::vector<float> logits_buf;
    std::vector<float> attn_scores_buf; // [n_heads * kv.max_ctx]
    std::vector<BlockQ8Act> act_q8_buf;
    std::vector<BlockQ8Act> attn_q8_buf;
    std::vector<BlockQ8Act> ffn_q8_buf;
    std::vector<BlockQ8_K> act_q8k_buf;
    std::vector<BlockQ8_K> attn_q8k_buf;
    std::vector<BlockQ8_K> ffn_q8k_buf;

    // Persistent prefill chunk buffers (ZERO per-call heap allocations!)
    std::vector<float> pf_X;
    std::vector<float> pf_XB;
    std::vector<float> pf_Q;
    std::vector<float> pf_K;
    std::vector<float> pf_V;
    std::vector<float> pf_AO;
    std::vector<float> pf_G;
    std::vector<float> pf_U;
    std::vector<BlockQ8Act> pf_XB_q8;
    std::vector<BlockQ8_K>  pf_XB_q8k;
    std::vector<BlockQ8Act> pf_AO_q8;
    std::vector<BlockQ8_K>  pf_AO_q8k;
    std::vector<BlockQ8Act> pf_G_q8;
    std::vector<BlockQ8_K>  pf_G_q8k;
    std::vector<float> pf_attn_scores; // [n_threads * kv.max_ctx]

    // Reusable sampling buffer & PLD verify logits scratch [<=5 * vocab_size]
    std::vector<std::pair<float, int32_t>> sample_cand_buf;
    std::vector<float> pld_logits_buf;

    bool load(const std::string& path, int n_ctx, FreakyKvQuant kv_quant, std::string& err);

    // Forward single token at `pos`, writing into KV cache and optionally computing `logits_buf`
    void forward_token(int32_t token_id, int pos, bool compute_logits, int* loop_phase_out = nullptr);

    // Batched prefill for prompt tokens [0..n_tokens) starting at `start_pos`
    void prefill_batch(const int32_t* tokens, int n_tokens, int start_pos, bool compute_last_logits);

    // Batched forward writing [n_tokens, vocab_size] logits into `out_logits` (used by lossless PLD)
    void prefill_batch_all_logits(const int32_t* tokens, int n_tokens, int start_pos, float* out_logits);

    int32_t generate(
        const int32_t* prompt_tokens,
        int32_t n_prompt,
        int32_t kv_prefix_keep,
        const FreakyGenParams& params,
        FreakyTokenCallback cb,
        void* user_data,
        FreakyGenStats* out_stats
    );

    int compact_kv(int sink_tokens, int keep_recent);
    bool resize_kv(int new_ctx, FreakyKvQuant new_quant);

private:
    void alloc_scratch();
    void build_rope_table(int ctx);
    void apply_rope_at(float* vec, int heads, int pos) const;
    void prefill_batch_impl(const int32_t* tokens, int n_tokens, int start_pos, bool compute_last_logits, float* out_all_logits);
    void apply_repeat_penalty(float* logits, const FreakyGenParams& params, const std::vector<int32_t>& recent_tokens) const;
    void build_sample_distribution(float* logits, const FreakyGenParams& params, const std::vector<int32_t>& recent_tokens);
    int32_t sample_logits_from(float* logits, const FreakyGenParams& params, const std::vector<int32_t>& recent_tokens, uint64_t& rng_state);
    int32_t verify_or_sample_draft(float* logits, int32_t draft_tok, const FreakyGenParams& params, const std::vector<int32_t>& recent_tokens, uint64_t& rng_state, bool& accepted);
};

} // namespace freaky
