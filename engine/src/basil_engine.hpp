#pragma once

#include "freaky_engine.h"
#include "simd_kernels.hpp"
#include "transformer_engine.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace freaky {

constexpr int kMaxBatchNodes = 6;

struct BasilWeight {
    const void* data = nullptr;
    GgmlType type = GGML_TYPE_BF16;
    int rows = 0;
    int cols = 0;
    RepackedMatrix repacked;
};

struct BasilLayer {
    std::vector<float> norm1;
    std::vector<float> norm2;
    BasilWeight attn_qkv;   // [3*dim, dim]
    BasilWeight attn_out;   // [dim, dim]
    BasilWeight mlp0;       // [4*dim, dim]
    std::vector<float> mlp0_bias;
    BasilWeight mlp2;       // [dim, 4*dim]
    std::vector<float> mlp2_bias;
    std::vector<float> adaln_w; // [6*dim, cond_dim] F32
    std::vector<float> adaln_b; // [6*dim] F32
};

struct MappedBlob {
    int fd = -1;
    void* ptr = nullptr;
    size_t size = 0;

    MappedBlob() = default;
    ~MappedBlob() { close(); }
    MappedBlob(const MappedBlob&) = delete;
    MappedBlob& operator=(const MappedBlob&) = delete;

    bool map_file(const std::string& path, std::string& err);
    void close();
};

class BasilEngine {
public:
    FreakyModelInfo info{};

    // Config from config.json
    int vocab_size = 65536;
    int dim = 2048;
    int n_layers = 14;
    int n_heads = 32;
    int head_dim = 64;
    int cond_dim = 128;
    int mlp_dim = 8192;
    int block_size = 32;
    int max_seq_len = 16384;
    int pad_token_id = 1;
    int stop_token_id = 3; // <|im_end|>
    float rotary_base = 500000.0f;
    float noise_eps = 1e-3f;
    bool loophole = true;
    int loop_start = 2;
    int loop_end = 7; // exclusive (layers 2,3,4,5,6)
    int default_loops = 4;
    bool loop_state_noise = true;

    MappedBlob weights_blob;

    BasilWeight tok_embeddings; // [vocab, dim]
    BasilWeight output_weight;  // [vocab, dim]
    BasilWeight loop_write_proj; // [dim, dim]

    std::vector<float> inv_freq;       // [head_dim / 2]
    std::vector<float> sigma_w0, sigma_b0; // [128, 256], [128]
    std::vector<float> sigma_w2, sigma_b2; // [128, 128], [128]
    std::vector<float> loop_alpha;     // precomputed exp(-softplus(gate)*exp(log_rate))
    std::vector<float> loop_delta;     // precomputed softplus(gate)
    std::vector<float> loophole_norm;  // [dim]
    std::vector<float> final_norm_w;   // [dim]
    std::vector<float> final_adaln_w;  // [2*dim, cond_dim]
    std::vector<float> final_adaln_b;  // [2*dim]
    std::vector<BasilLayer> layers;

    KvCache x0_kv; // Clean-stream KV cache (Q8_0) across all logical schedule steps

    // Precomputed RoPE cos/sin tables [rope_max_pos * (head_dim / 2)]
    int rope_max_pos = 0;
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    // Persistent workspace buffers (lazily sized to max(seq, block_size), zero per-step allocs)
    int ws_seq_cap = 0;
    std::vector<float> ws_hidden;
    std::vector<float> ws_proj_v;
    std::vector<float> ws_norm;
    std::vector<float> ws_qkv;
    std::vector<float> ws_q;
    std::vector<float> ws_k;
    std::vector<float> ws_v;
    std::vector<float> ws_attn_out;
    std::vector<float> ws_proj_out;
    std::vector<float> ws_mlp_mid;
    std::vector<float> ws_layer_mods;  // [kMaxBatchNodes * n_layers * 6 * dim]
    std::vector<float> ws_final_mod;   // [kMaxBatchNodes * 2 * dim]
    std::vector<BlockQ8Act> ws_act_q8; // [ws_seq_cap * (max(dim, mlp_dim) / 32)]
    std::vector<float> ws_open_hidden; // [kMaxBatchNodes * block_size * dim]
    std::vector<float> ws_open_logits; // [kMaxBatchNodes * block_size * vocab_size]
    std::vector<float> ws_attn_scores; // [n_threads * (x0_kv.max_ctx + ws_seq_cap)]
    std::vector<float> ws_latent_cur;  // [block_size * dim]
    std::vector<float> ws_latent_next; // [n_nodes * block_size * dim]
    std::vector<std::pair<int, int>> ws_schedule;
    std::vector<int> ws_open_pos;
    std::vector<int32_t> ws_drawn;
    std::vector<float> ws_scores;
    std::vector<float> ws_ent;      // entropy of each position's distribution at the last pass
    std::vector<int32_t> ws_penalty_ids;
    std::vector<uint32_t> ws_pen_stamp;
    uint32_t pen_epoch = 0;
    std::vector<std::vector<std::pair<float, int32_t>>> ws_sample_cands;

    bool load(
        const std::string& model_dir,
        int n_ctx,
        FreakyBasilQuant quant,
        FreakyProgressCallback progress_cb,
        void* progress_ud,
        std::string& err
    );

    void clear_kv() { x0_kv.clear(); }
    void build_rope_table(int max_pos);

    int32_t generate(
        const int32_t* prompt_tokens,
        int32_t n_prompt,
        const FreakyGenParams& params,
        FreakyTokenCallback commit_cb,
        FreakyDiffusionCallback diff_cb,
        void* user_data,
        FreakyGenStats* out_stats
    );

private:
    bool build_fcq_cache(
        const std::string& safetensors_path,
        const std::string& fcq_path,
        FreakyBasilQuant quant,
        FreakyProgressCallback progress_cb,
        void* progress_ud,
        std::string& err
    );

    bool load_from_fcq(const std::string& fcq_path, uint64_t expected_src_size, std::string& err);
    bool load_from_safetensors(const std::string& st_path, std::string& err);
    void repack_weights();
    void ensure_workspace(int seq, int n_threads, int min_rope_pos, int n_nodes = 1);

    void compute_sigma_cond(float sigma, float* out_cond) const;

    // Run DiT backbone on a sequence [seq, dim] at positions [pos_offset .. pos_offset+seq)
    // If collect_kv == true: block-causal mask over x0_kv + current tokens, writes new K/V into x0_kv
    // If collect_kv == false: each node attends to the shared prefix and its own block.
    void run_backbone(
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
    );
};

} // namespace freaky
