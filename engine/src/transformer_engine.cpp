#include "transformer_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace freaky {

namespace {

inline uint64_t xorshift64(uint64_t& state) {
    if (state == 0) state = 0x9E3779B97F4A7C15ULL;
    uint64_t x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

inline float rng_uniform(uint64_t& state) {
    return static_cast<float>((xorshift64(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

void load_f32_vector(const GgufTensor* t, std::vector<float>& dst) {
    if (!t) return;
    size_t n = 1;
    for (int64_t d : t->dims) n *= static_cast<size_t>(d);
    dst.resize(n);
    dequantize_row(t->data, t->type, dst.data(), static_cast<int>(n));
}

FreakyArch parse_arch(const std::string& a, bool& norm_interleaved) {
    if (a == "nanbeige") { norm_interleaved = true;  return FREAKY_ARCH_NANBEIGE; }
    if (a == "llama")    { norm_interleaved = true;  return FREAKY_ARCH_LLAMA; }
    if (a == "mistral")  { norm_interleaved = true;  return FREAKY_ARCH_MISTRAL; }
    if (a == "qwen2")    { norm_interleaved = false; return FREAKY_ARCH_QWEN2; }
    if (a == "qwen3")    { norm_interleaved = false; return FREAKY_ARCH_QWEN3; }
    if (a == "phi3")     { norm_interleaved = false; return FREAKY_ARCH_PHI3; }
    if (a == "gemma2")   { norm_interleaved = false; return FREAKY_ARCH_GEMMA2; }
    norm_interleaved = true;
    return FREAKY_ARCH_UNKNOWN;
}

inline void split_range(int total, int tid, int nthr, int& r0, int& r1) {
    r0 = (total * tid) / nthr;
    r1 = (total * (tid + 1)) / nthr;
}

inline void split_range_aligned(int total, int align, int tid, int nthr, int& r0, int& r1) {
    const int nblk = (total + align - 1) / align;
    r0 = std::min(total, ((nblk * tid) / nthr) * align);
    r1 = std::min(total, ((nblk * (tid + 1)) / nthr) * align);
}

} // namespace

// ============================================================================
// Quantized KV Cache with Exact RoPE-Shifted Attention-Sink Compaction
// ============================================================================

void KvCache::allocate(int layers, int ctx, int kv_heads, int hdim, FreakyKvQuant q) {
    n_layers = layers;
    max_ctx = ctx;
    n_kv_heads = kv_heads;
    head_dim = hdim;
    kv_dim = kv_heads * hdim;
    quant = q;
    used = 0;

    k_q8.clear();
    v_q8.clear();
    k_f16.clear();
    v_f16.clear();

    const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(max_ctx);
    if (quant == FREAKY_KV_Q8_0) {
        const size_t blocks_per_pos = static_cast<size_t>(kv_dim / 32);
        k_q8.resize(total_slots * blocks_per_pos);
        v_q8.resize(total_slots * blocks_per_pos);
    } else {
        k_f16.resize(total_slots * static_cast<size_t>(kv_dim));
        v_f16.resize(total_slots * static_cast<size_t>(kv_dim));
    }
}

uint64_t KvCache::bytes() const {
    return static_cast<uint64_t>(k_q8.size() + v_q8.size()) * sizeof(BlockQ8_0)
         + static_cast<uint64_t>(k_f16.size() + v_f16.size()) * sizeof(uint16_t);
}

void KvCache::store(int layer, int pos, const float* k, const float* v) {
    if (layer < 0 || layer >= n_layers || pos < 0 || pos >= max_ctx) return;
    const size_t slot = static_cast<size_t>(layer) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
    if (quant == FREAKY_KV_Q8_0) {
        const size_t nb = static_cast<size_t>(kv_dim / 32);
        kv_quantize_q8_0(k, k_q8.data() + slot * nb, kv_dim);
        kv_quantize_q8_0(v, v_q8.data() + slot * nb, kv_dim);
    } else {
        kv_quantize_f16(k, k_f16.data() + slot * kv_dim, kv_dim);
        kv_quantize_f16(v, v_f16.data() + slot * kv_dim, kv_dim);
    }
}

float KvCache::dot_k(int layer, int pos, int kv_head, const float* q_head) const {
    if (layer < 0 || layer >= n_layers || pos < 0 || pos >= max_ctx || kv_head < 0 || kv_head >= n_kv_heads) return 0.0f;
    const size_t slot = static_cast<size_t>(layer) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
    if (quant == FREAKY_KV_Q8_0) {
        const size_t nb = static_cast<size_t>(kv_dim / 32);
        const size_t h_nb = static_cast<size_t>(head_dim / 32);
        return kv_dot_q8_0(q_head, k_q8.data() + slot * nb + static_cast<size_t>(kv_head) * h_nb, head_dim);
    }
    return kv_dot_f16(q_head, k_f16.data() + slot * kv_dim + static_cast<size_t>(kv_head) * head_dim, head_dim);
}

void KvCache::accum_v(int layer, int pos, int kv_head, float weight, float* out_head) const {
    if (layer < 0 || layer >= n_layers || pos < 0 || pos >= max_ctx || kv_head < 0 || kv_head >= n_kv_heads) return;
    const size_t slot = static_cast<size_t>(layer) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
    if (quant == FREAKY_KV_Q8_0) {
        const size_t nb = static_cast<size_t>(kv_dim / 32);
        const size_t h_nb = static_cast<size_t>(head_dim / 32);
        kv_accum_q8_0(out_head, weight, v_q8.data() + slot * nb + static_cast<size_t>(kv_head) * h_nb, head_dim);
    } else {
        kv_accum_f16(out_head, weight, v_f16.data() + slot * kv_dim + static_cast<size_t>(kv_head) * head_dim, head_dim);
    }
}

int KvCache::compact(int sink_tokens, int keep_recent, int rope_dim, float rope_base, bool rope_norm) {
    if (used > max_ctx) used = max_ctx;
    if (used <= sink_tokens + keep_recent || keep_recent <= 0) {
        return used;
    }
    sink_tokens = std::max(0, std::min(sink_tokens, used));
    const int src_start = used - keep_recent;
    if (src_start <= sink_tokens) return used;

    const int delta = -(src_start - sink_tokens); // Negative RoPE rotation shifts old pos -> new pos
    std::vector<float> tmp_k(static_cast<size_t>(kv_dim));

    for (int l = 0; l < n_layers; ++l) {
        const size_t lbase = static_cast<size_t>(l) * static_cast<size_t>(max_ctx);
        for (int i = 0; i < keep_recent; ++i) {
            const size_t src_slot = lbase + static_cast<size_t>(src_start + i);
            const size_t dst_slot = lbase + static_cast<size_t>(sink_tokens + i);
            if (quant == FREAKY_KV_Q8_0) {
                const size_t nb = static_cast<size_t>(kv_dim / 32);
                kv_dequantize_q8_0(k_q8.data() + src_slot * nb, tmp_k.data(), kv_dim);
                apply_rope_single(tmp_k.data(), n_kv_heads, head_dim, rope_dim, delta, rope_base, rope_norm);
                kv_quantize_q8_0(tmp_k.data(), k_q8.data() + dst_slot * nb, kv_dim);
                std::memcpy(v_q8.data() + dst_slot * nb, v_q8.data() + src_slot * nb, nb * sizeof(BlockQ8_0));
            } else {
                dequantize_row(k_f16.data() + src_slot * kv_dim, GGML_TYPE_F16, tmp_k.data(), kv_dim);
                apply_rope_single(tmp_k.data(), n_kv_heads, head_dim, rope_dim, delta, rope_base, rope_norm);
                kv_quantize_f16(tmp_k.data(), k_f16.data() + dst_slot * kv_dim, kv_dim);
                std::memcpy(v_f16.data() + dst_slot * kv_dim, v_f16.data() + src_slot * kv_dim, static_cast<size_t>(kv_dim) * sizeof(uint16_t));
            }
        }
    }
    used = sink_tokens + keep_recent;
    return used;
}

// ============================================================================
// Transformer Engine Load, RoPE Table & Scratch Preallocation
// ============================================================================

void TransformerEngine::build_rope_table(int ctx) {
    const int half = rope_dim / 2;
    rope_table_ctx = ctx;
    rope_cos_table.resize(static_cast<size_t>(ctx) * static_cast<size_t>(half));
    rope_sin_table.resize(static_cast<size_t>(ctx) * static_cast<size_t>(half));

    std::vector<float> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
    }
    for (int pos = 0; pos < ctx; ++pos) {
        const float fpos = static_cast<float>(pos);
        float* c_row = rope_cos_table.data() + static_cast<size_t>(pos) * half;
        float* s_row = rope_sin_table.data() + static_cast<size_t>(pos) * half;
        for (int i = 0; i < half; ++i) {
            float ang = fpos * inv_freq[i];
            c_row[i] = std::cos(ang);
            s_row[i] = std::sin(ang);
        }
    }
}

void TransformerEngine::apply_rope_at(float* vec, int heads, int pos) const {
    if (pos >= 0 && pos < rope_table_ctx) {
        const size_t half = static_cast<size_t>(rope_dim / 2);
        apply_rope_cached(vec, heads, head_dim, rope_dim,
                          rope_cos_table.data() + static_cast<size_t>(pos) * half,
                          rope_sin_table.data() + static_cast<size_t>(pos) * half,
                          rope_norm_interleaved);
    } else {
        apply_rope_single(vec, heads, head_dim, rope_dim, pos, rope_theta, rope_norm_interleaved);
    }
}

bool TransformerEngine::load(const std::string& path, int n_ctx, FreakyKvQuant kv_quant, std::string& err) {
    if (!gguf.load(path, err)) return false;

    const std::string arch_str = gguf.get_str("general.architecture", "llama");
    const FreakyArch arch = parse_arch(arch_str, rope_norm_interleaved);
    if (arch == FREAKY_ARCH_UNKNOWN) {
        err = "Unsupported GGUF architecture: " + arch_str;
        return false;
    }

    auto k = [&](const std::string& suffix) { return arch_str + "." + suffix; };

    hidden_size   = static_cast<int>(gguf.get_int(k("embedding_length"), 0));
    ffn_size      = static_cast<int>(gguf.get_int(k("feed_forward_length"), 0));
    n_phys_layers = static_cast<int>(gguf.get_int(k("block_count"), 0));
    n_heads       = static_cast<int>(gguf.get_int(k("attention.head_count"), 0));
    n_kv_heads    = static_cast<int>(gguf.get_int(k("attention.head_count_kv"), n_heads));
    head_dim      = static_cast<int>(gguf.get_int(k("attention.key_length"), n_heads > 0 ? hidden_size / n_heads : 0));
    rope_dim      = static_cast<int>(gguf.get_int(k("rope.dimension_count"), head_dim));
    rms_eps       = static_cast<float>(gguf.get_float(k("attention.layer_norm_rms_epsilon"), 1e-5));
    rope_theta    = static_cast<float>(gguf.get_float(k("rope.freq_base"), 10000.0));
    int max_ctx_model = static_cast<int>(gguf.get_int(k("context_length"), 4096));

    n_loops = static_cast<int>(gguf.get_int(k("num_loops"), 1));
    if (n_loops < 1) n_loops = 1;
    skip_loop_final_norm = gguf.get_bool(k("skip_loop_final_norm"), false);
    n_logical_layers = n_phys_layers * n_loops;

    tok_embd = gguf.find_tensor("token_embd.weight");
    lm_head  = gguf.find_tensor("output.weight");
    if (!lm_head) lm_head = tok_embd; // tied embeddings
    const GgufTensor* out_norm_t = gguf.find_tensor("output_norm.weight");

    if (!tok_embd || !lm_head || !out_norm_t || hidden_size <= 0 || ffn_size <= 0 ||
        n_phys_layers <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        (n_heads % n_kv_heads) != 0 || rope_dim <= 0 || rope_dim > head_dim ||
        (hidden_size % 32) != 0 || (head_dim % 32) != 0 || (ffn_size % 32) != 0 ||
        n_logical_layers > 512) {
        err = "GGUF invalid or unsupported model dimensions";
        return false;
    }

    vocab_size = static_cast<int>(gguf.get_int(k("vocab_size"), tok_embd->dims.size() >= 2 ? tok_embd->dims[1] : 0));
    if (vocab_size <= 0 && tok_embd->dims.size() >= 2) {
        vocab_size = static_cast<int>(tok_embd->dims[1]);
    }

    load_f32_vector(out_norm_t, output_norm);

    layers.resize(static_cast<size_t>(n_phys_layers));
    for (int i = 0; i < n_phys_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        auto& L = layers[i];
        const GgufTensor* an = gguf.find_tensor(p + "attn_norm.weight");
        const GgufTensor* fn = gguf.find_tensor(p + "ffn_norm.weight");
        if (!an || !fn) { err = "Missing norm tensor at layer " + std::to_string(i); return false; }
        load_f32_vector(an, L.attn_norm);
        load_f32_vector(fn, L.ffn_norm);
        load_f32_vector(gguf.find_tensor(p + "attn_q_norm.weight"), L.q_norm);
        load_f32_vector(gguf.find_tensor(p + "attn_k_norm.weight"), L.k_norm);

        L.wq = gguf.find_tensor(p + "attn_q.weight");
        L.wk = gguf.find_tensor(p + "attn_k.weight");
        L.wv = gguf.find_tensor(p + "attn_v.weight");
        L.wo = gguf.find_tensor(p + "attn_output.weight");
        load_f32_vector(gguf.find_tensor(p + "attn_q.bias"), L.bq);
        load_f32_vector(gguf.find_tensor(p + "attn_k.bias"), L.bk);
        load_f32_vector(gguf.find_tensor(p + "attn_v.bias"), L.bv);

        L.w_gate = gguf.find_tensor(p + "ffn_gate.weight");
        L.w_up   = gguf.find_tensor(p + "ffn_up.weight");
        L.w_down = gguf.find_tensor(p + "ffn_down.weight");

        if (!L.wq || !L.wk || !L.wv || !L.wo || !L.w_gate || !L.w_up || !L.w_down) {
            err = "Missing projection tensor at layer " + std::to_string(i);
            return false;
        }
    }

    int active_ctx = (n_ctx > 0) ? std::min(n_ctx, max_ctx_model) : std::min(8192, max_ctx_model);
    active_ctx = std::max(256, active_ctx);
    kv.allocate(n_logical_layers, active_ctx, n_kv_heads, head_dim, kv_quant);
    build_rope_table(active_ctx);
    alloc_scratch();

    // Populate FreakyModelInfo
    std::memset(&info, 0, sizeof(info));
    info.arch = arch;
    std::snprintf(info.arch_name, sizeof(info.arch_name), "%s", arch_str.c_str());
    std::string mname = gguf.get_str("general.name", arch_str);
    std::snprintf(info.model_name, sizeof(info.model_name), "%s", mname.c_str());
    std::snprintf(info.quant_label, sizeof(info.quant_label), "%s", ggml_type_name(layers[0].w_gate->type));
    info.vocab_size = vocab_size;
    info.hidden_size = hidden_size;
    info.n_layers = n_phys_layers;
    info.n_logical_layers = n_logical_layers;
    info.n_loops = n_loops;
    info.n_heads = n_heads;
    info.n_kv_heads = n_kv_heads;
    info.head_dim = head_dim;
    info.max_context = max_ctx_model;
    info.active_context = active_ctx;
    info.block_size = 1;
    info.bos_token_id = static_cast<int32_t>(gguf.get_int("tokenizer.ggml.bos_token_id", 1));
    info.eos_token_id = static_cast<int32_t>(gguf.get_int("tokenizer.ggml.eos_token_id", 2));
    info.pad_token_id = static_cast<int32_t>(gguf.get_int("tokenizer.ggml.padding_token_id", 0));
    info.kv_quant = kv_quant;
    info.weights_bytes = gguf.mmap_size;
    info.kv_cache_bytes = kv.bytes();
    info.is_diffusion = 0;
    std::string tmpl = gguf.get_str("tokenizer.chat_template", "");
    info.supports_thinking = (tmpl.find("<think>") != std::string::npos || arch == FREAKY_ARCH_NANBEIGE) ? 1 : 0;

    return true;
}

void TransformerEngine::alloc_scratch() {
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int n_thr = std::max(1, get_engine_threads());

    x_buf.resize(static_cast<size_t>(hidden_size));
    xb_buf.resize(static_cast<size_t>(hidden_size));
    q_buf.resize(static_cast<size_t>(q_dim));
    k_buf.resize(static_cast<size_t>(kv_dim));
    v_buf.resize(static_cast<size_t>(kv_dim));
    attn_out_buf.resize(static_cast<size_t>(q_dim));
    gate_buf.resize(static_cast<size_t>(ffn_size));
    up_buf.resize(static_cast<size_t>(ffn_size));
    logits_buf.resize(static_cast<size_t>(vocab_size));
    attn_scores_buf.resize(static_cast<size_t>(n_heads) * static_cast<size_t>(kv.max_ctx));

    act_q8_buf.resize(static_cast<size_t>(hidden_size / 32));
    attn_q8_buf.resize(static_cast<size_t>(q_dim / 32));
    ffn_q8_buf.resize(static_cast<size_t>(ffn_size / 32));

    if (hidden_size % 256 == 0) act_q8k_buf.resize(static_cast<size_t>(hidden_size / 256));
    if (q_dim % 256 == 0)       attn_q8k_buf.resize(static_cast<size_t>(q_dim / 256));
    if (ffn_size % 256 == 0)    ffn_q8k_buf.resize(static_cast<size_t>(ffn_size / 256));

    // Persistent prefill chunk buffers
    pf_X.resize(static_cast<size_t>(PREFILL_CHUNK) * hidden_size);
    pf_XB.resize(static_cast<size_t>(PREFILL_CHUNK) * hidden_size);
    pf_Q.resize(static_cast<size_t>(PREFILL_CHUNK) * q_dim);
    pf_K.resize(static_cast<size_t>(PREFILL_CHUNK) * kv_dim);
    pf_V.resize(static_cast<size_t>(PREFILL_CHUNK) * kv_dim);
    pf_AO.resize(static_cast<size_t>(PREFILL_CHUNK) * q_dim);
    pf_G.resize(static_cast<size_t>(PREFILL_CHUNK) * ffn_size);
    pf_U.resize(static_cast<size_t>(PREFILL_CHUNK) * ffn_size);
    pf_XB_q8.resize(static_cast<size_t>(PREFILL_CHUNK) * (hidden_size / 32));
    pf_AO_q8.resize(static_cast<size_t>(PREFILL_CHUNK) * (q_dim / 32));
    pf_G_q8.resize(static_cast<size_t>(PREFILL_CHUNK) * (ffn_size / 32));
    if (hidden_size % 256 == 0) pf_XB_q8k.resize(static_cast<size_t>(PREFILL_CHUNK) * (hidden_size / 256));
    if (q_dim % 256 == 0)       pf_AO_q8k.resize(static_cast<size_t>(PREFILL_CHUNK) * (q_dim / 256));
    if (ffn_size % 256 == 0)    pf_G_q8k.resize(static_cast<size_t>(PREFILL_CHUNK) * (ffn_size / 256));
    pf_attn_scores.resize(static_cast<size_t>(n_thr) * static_cast<size_t>(kv.max_ctx));
}

// ============================================================================
// Single-Token Decode: ONE Persistent OpenMP Parallel Region Across All Layers
// ============================================================================

void TransformerEngine::forward_token(int32_t token_id, int pos, bool compute_logits, int* loop_phase_out) {
    if (token_id < 0 || token_id >= vocab_size) token_id = 0;

    // 1. Token embedding lookup
    const size_t emb_stride = ggml_row_bytes(tok_embd->type, static_cast<size_t>(hidden_size));
    const auto* emb_ptr = static_cast<const uint8_t*>(tok_embd->data) + static_cast<size_t>(token_id) * emb_stride;
    dequantize_row(emb_ptr, tok_embd->type, x_buf.data(), hidden_size);

    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_mul = n_heads / n_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int n_threads = get_engine_threads();
    const int seq_len = pos + 1;

    if (attn_scores_buf.size() < static_cast<size_t>(n_heads) * static_cast<size_t>(seq_len)) {
        attn_scores_buf.resize(static_cast<size_t>(n_heads) * static_cast<size_t>(std::max(kv.max_ctx, seq_len)));
    }
    const size_t score_stride = attn_scores_buf.size() / static_cast<size_t>(n_heads);

    const bool h_div256 = (hidden_size % 256 == 0);
    const bool q_div256 = (q_dim % 256 == 0);
    const bool f_div256 = (ffn_size % 256 == 0);

    // 2. Persistent OpenMP parallel region across all n_loops * n_phys_layers + lm_head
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
        int q0, q1, k0, k1, v0, v1, h0, h1, hr0, hr1, fr0, fr1;
        split_range_aligned(q_dim, 2, tid, nthr, q0, q1);
        split_range_aligned(kv_dim, 2, tid, nthr, k0, k1);
        split_range_aligned(kv_dim, 2, tid, nthr, v0, v1);
        split_range(n_heads, tid, nthr, h0, h1);
        split_range_aligned(hidden_size, 4, tid, nthr, hr0, hr1);
        // Align FFN gate+up split to 256-elem (or 32-elem) blocks so each thread quantizes its own slice!
        split_range_aligned(ffn_size, f_div256 ? 256 : 32, tid, nthr, fr0, fr1);

        for (int loop_idx = 0; loop_idx < n_loops; ++loop_idx) {
            if (loop_phase_out && tid == 0) *loop_phase_out = loop_idx;

            for (int i = 0; i < n_phys_layers; ++i) {
                const int logical_l = loop_idx * n_phys_layers + i;
                const auto& L = layers[i];

                const bool qkv_k = h_div256 && (ggml_is_k_quant(L.wq->type) || ggml_is_k_quant(L.wk->type) || ggml_is_k_quant(L.wv->type));
                const bool qkv_q = ggml_is_non_k_quant(L.wq->type) || ggml_is_non_k_quant(L.wk->type) || ggml_is_non_k_quant(L.wv->type) ||
                                   (!h_div256 && (ggml_is_k_quant(L.wq->type) || ggml_is_k_quant(L.wk->type) || ggml_is_k_quant(L.wv->type)));

                // Pre-attention RMSNorm + single activation quantization
#if defined(_OPENMP)
                #pragma omp single
#endif
                {
                    rms_norm(xb_buf.data(), x_buf.data(), L.attn_norm.data(), hidden_size, rms_eps);
                    if (qkv_k) quantize_act_q8_k(xb_buf.data(), act_q8k_buf.data(), hidden_size);
                    if (qkv_q) quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);
                }

                const BlockQ8Act* xq8  = qkv_q ? act_q8_buf.data()  : nullptr;
                const BlockQ8_K*  xq8k = qkv_k ? act_q8k_buf.data() : nullptr;

                // Fused Q + K + V projection (ZERO barrier between Q, K, and V!)
                matvec_rows_range(L.wq->data, L.wq->type, xb_buf.data(), xq8, xq8k,
                                  L.bq.empty() ? nullptr : L.bq.data(), q_buf.data(), q0, q1, hidden_size);
                matvec_rows_range(L.wk->data, L.wk->type, xb_buf.data(), xq8, xq8k,
                                  L.bk.empty() ? nullptr : L.bk.data(), k_buf.data(), k0, k1, hidden_size);
                matvec_rows_range(L.wv->data, L.wv->type, xb_buf.data(), xq8, xq8k,
                                  L.bv.empty() ? nullptr : L.bv.data(), v_buf.data(), v0, v1, hidden_size);

#if defined(_OPENMP)
                #pragma omp barrier
#endif
                // K-norm + cached RoPE + KV store (tiny kv_dim, single thread)
#if defined(_OPENMP)
                #pragma omp single
#endif
                {
                    if (!L.k_norm.empty()) {
                        for (int h = 0; h < n_kv_heads; ++h) {
                            rms_norm(k_buf.data() + static_cast<size_t>(h) * head_dim,
                                     k_buf.data() + static_cast<size_t>(h) * head_dim,
                                     L.k_norm.data(), head_dim, rms_eps);
                        }
                    }
                    apply_rope_at(k_buf.data(), n_kv_heads, pos);
                    kv.store(logical_l, pos, k_buf.data(), v_buf.data());
                }

                // Parallel Q-norm + cached RoPE + 2-pass fast-exp GQA attention across heads
                for (int h = h0; h < h1; ++h) {
                    const int kvh = h / kv_mul;
                    float* qh = q_buf.data() + static_cast<size_t>(h) * head_dim;
                    float* oh = attn_out_buf.data() + static_cast<size_t>(h) * head_dim;
                    if (!L.q_norm.empty()) {
                        rms_norm(qh, qh, L.q_norm.data(), head_dim, rms_eps);
                    }
                    apply_rope_at(qh, 1, pos);

                    float* scores = attn_scores_buf.data() + static_cast<size_t>(h) * score_stride;
                    for (int t = 0; t < seq_len; ++t) {
                        scores[t] = kv.dot_k(logical_l, t, kvh, qh) * inv_sqrt_d;
                    }
                    softmax_inplace(scores, seq_len);

                    std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    for (int t = 0; t < seq_len; ++t) {
                        const float w = scores[t];
                        if (w > 1e-9f) kv.accum_v(logical_l, t, kvh, w, oh);
                    }
                }

#if defined(_OPENMP)
                #pragma omp barrier
#endif
                // Quantize attn_out_buf in parallel by block
                const bool wo_k = q_div256 && ggml_is_k_quant(L.wo->type);
                const bool wo_q = ggml_is_non_k_quant(L.wo->type) || (!q_div256 && ggml_is_k_quant(L.wo->type));
                if (wo_k) {
                    int b0, b1;
                    split_range(q_dim / 256, tid, nthr, b0, b1);
                    if (b0 < b1) {
                        quantize_act_q8_k(attn_out_buf.data() + static_cast<size_t>(b0) * 256,
                                          attn_q8k_buf.data() + b0, (b1 - b0) * 256);
                    }
                }
                if (wo_q) {
                    int b0, b1;
                    split_range(q_dim / 32, tid, nthr, b0, b1);
                    if (b0 < b1) {
                        quantize_act_q8(attn_out_buf.data() + static_cast<size_t>(b0) * 32,
                                        attn_q8_buf.data() + b0, (b1 - b0) * 32);
                    }
                }
                if (wo_k || wo_q) {
#if defined(_OPENMP)
                    #pragma omp barrier
#endif
                }

                // Output projection + fused residual add
                matvec_rows_range(L.wo->data, L.wo->type, attn_out_buf.data(),
                                  wo_q ? attn_q8_buf.data() : nullptr,
                                  wo_k ? attn_q8k_buf.data() : nullptr,
                                  nullptr, xb_buf.data(), hr0, hr1, q_dim);
                for (int d = hr0; d < hr1; ++d) x_buf[d] += xb_buf[d];

#if defined(_OPENMP)
                #pragma omp barrier
#endif
                // Pre-FFN RMSNorm + quantize
                const bool gu_k = h_div256 && (ggml_is_k_quant(L.w_gate->type) || ggml_is_k_quant(L.w_up->type));
                const bool gu_q = ggml_is_non_k_quant(L.w_gate->type) || ggml_is_non_k_quant(L.w_up->type) ||
                                  (!h_div256 && (ggml_is_k_quant(L.w_gate->type) || ggml_is_k_quant(L.w_up->type)));
#if defined(_OPENMP)
                #pragma omp single
#endif
                {
                    rms_norm(xb_buf.data(), x_buf.data(), L.ffn_norm.data(), hidden_size, rms_eps);
                    if (gu_k) quantize_act_q8_k(xb_buf.data(), act_q8k_buf.data(), hidden_size);
                    if (gu_q) quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);
                }

                // Fused Gate + Up + SiLU*Up + immediate in-L1 quantization of gate_buf slice!
                matvec_gate_up_silu_range(L.w_gate->data, L.w_gate->type,
                                          L.w_up->data, L.w_up->type,
                                          xb_buf.data(),
                                          gu_q ? act_q8_buf.data() : nullptr,
                                          gu_k ? act_q8k_buf.data() : nullptr,
                                          gate_buf.data(), fr0, fr1, hidden_size);

                const bool dn_k = f_div256 && ggml_is_k_quant(L.w_down->type);
                const bool dn_q = ggml_is_non_k_quant(L.w_down->type) || (!f_div256 && ggml_is_k_quant(L.w_down->type));
                if (fr0 < fr1) {
                    if (dn_k) {
                        quantize_act_q8_k(gate_buf.data() + fr0, ffn_q8k_buf.data() + (fr0 / 256), fr1 - fr0);
                    }
                    if (dn_q) {
                        quantize_act_q8(gate_buf.data() + fr0, ffn_q8_buf.data() + (fr0 / 32), fr1 - fr0);
                    }
                }

#if defined(_OPENMP)
                #pragma omp barrier
#endif
                // Down projection + fused residual add
                matvec_rows_range(L.w_down->data, L.w_down->type, gate_buf.data(),
                                  dn_q ? ffn_q8_buf.data() : nullptr,
                                  dn_k ? ffn_q8k_buf.data() : nullptr,
                                  nullptr, xb_buf.data(), hr0, hr1, ffn_size);
                for (int d = hr0; d < hr1; ++d) x_buf[d] += xb_buf[d];

#if defined(_OPENMP)
                #pragma omp barrier
#endif
            }

            // Between loops: apply output_norm if !skip_loop_final_norm (exact Nanbeige4.3-3B spec!)
            if (n_loops > 1 && (loop_idx + 1) < n_loops && !skip_loop_final_norm) {
#if defined(_OPENMP)
                #pragma omp single
#endif
                {
                    rms_norm(xb_buf.data(), x_buf.data(), output_norm.data(), hidden_size, rms_eps);
                    std::memcpy(x_buf.data(), xb_buf.data(), static_cast<size_t>(hidden_size) * sizeof(float));
                }
            }
        }

        // Final output_norm + lm_head inside the SAME parallel region!
        if (compute_logits) {
            const bool lm_k = h_div256 && ggml_is_k_quant(lm_head->type);
            const bool lm_q = ggml_is_non_k_quant(lm_head->type) || (!h_div256 && ggml_is_k_quant(lm_head->type));
#if defined(_OPENMP)
            #pragma omp single
#endif
            {
                rms_norm(xb_buf.data(), x_buf.data(), output_norm.data(), hidden_size, rms_eps);
                if (lm_k) quantize_act_q8_k(xb_buf.data(), act_q8k_buf.data(), hidden_size);
                if (lm_q) quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);
            }
            int vr0, vr1;
            split_range_aligned(vocab_size, 2, tid, nthr, vr0, vr1);
            matvec_rows_range(lm_head->data, lm_head->type, xb_buf.data(),
                              lm_q ? act_q8_buf.data() : nullptr,
                              lm_k ? act_q8k_buf.data() : nullptr,
                              nullptr, logits_buf.data(), vr0, vr1, hidden_size);
        }
    }

    kv.used = std::max(kv.used, pos + 1);
}

// ============================================================================
// Batched Prefill: Single Persistent OpenMP Region Per Chunk + Pre-Quantized X
// ============================================================================

void TransformerEngine::prefill_batch(const int32_t* tokens, int n_tokens, int start_pos, bool compute_last_logits) {
    prefill_batch_impl(tokens, n_tokens, start_pos, compute_last_logits, nullptr);
}

void TransformerEngine::prefill_batch_all_logits(const int32_t* tokens, int n_tokens, int start_pos, float* out_logits) {
    prefill_batch_impl(tokens, n_tokens, start_pos, false, out_logits);
}

void TransformerEngine::prefill_batch_impl(
    const int32_t* tokens,
    int n_tokens,
    int start_pos,
    bool compute_last_logits,
    float* out_all_logits
) {
    if (n_tokens <= 0) return;
    if (n_tokens == 1) {
        forward_token(tokens[0], start_pos, compute_last_logits || (out_all_logits != nullptr));
        if (out_all_logits) {
            std::memcpy(out_all_logits, logits_buf.data(), static_cast<size_t>(vocab_size) * sizeof(float));
        }
        return;
    }

    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_mul = n_heads / n_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int n_threads = get_engine_threads();

    const bool h_div256 = (hidden_size % 256 == 0);
    const bool q_div256 = (q_dim % 256 == 0);
    const bool f_div256 = (ffn_size % 256 == 0);
    const int nb_h32 = hidden_size / 32, nb_h256 = hidden_size / 256;
    const int nb_q32 = q_dim / 32,       nb_q256 = q_dim / 256;
    const int nb_f32 = ffn_size / 32,    nb_f256 = ffn_size / 256;

    const size_t max_score_len = static_cast<size_t>(std::max(kv.max_ctx, start_pos + n_tokens));
    if (pf_attn_scores.size() < static_cast<size_t>(n_threads) * max_score_len) {
        pf_attn_scores.resize(static_cast<size_t>(n_threads) * max_score_len);
    }

    const size_t emb_stride = ggml_row_bytes(tok_embd->type, static_cast<size_t>(hidden_size));

    for (int off = 0; off < n_tokens; off += PREFILL_CHUNK) {
        const int B = std::min(PREFILL_CHUNK, n_tokens - off);
        const int base_pos = start_pos + off;
        const bool is_last_chunk = (off + B == n_tokens);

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
            int b0, b1, q0, q1, k0, k1, v0, v1, hr0, hr1, fr0, fr1;
            split_range(B, tid, nthr, b0, b1);
            split_range(q_dim, tid, nthr, q0, q1);
            split_range(kv_dim, tid, nthr, k0, k1);
            split_range(kv_dim, tid, nthr, v0, v1);
            split_range(hidden_size, tid, nthr, hr0, hr1);
            split_range(ffn_size, tid, nthr, fr0, fr1);

            float* my_scores = pf_attn_scores.data() + static_cast<size_t>(tid) * max_score_len;

            // Parallel embedding dequantize
            for (int b = b0; b < b1; ++b) {
                int32_t tid_tok = tokens[off + b];
                if (tid_tok < 0 || tid_tok >= vocab_size) tid_tok = 0;
                const auto* emb_ptr = static_cast<const uint8_t*>(tok_embd->data) + static_cast<size_t>(tid_tok) * emb_stride;
                dequantize_row(emb_ptr, tok_embd->type, pf_X.data() + static_cast<size_t>(b) * hidden_size, hidden_size);
            }
#if defined(_OPENMP)
            #pragma omp barrier
#endif

            for (int loop_idx = 0; loop_idx < n_loops; ++loop_idx) {
                for (int i = 0; i < n_phys_layers; ++i) {
                    const int logical_l = loop_idx * n_phys_layers + i;
                    const auto& L = layers[i];

                    const bool qkv_k = h_div256 && (ggml_is_k_quant(L.wq->type) || ggml_is_k_quant(L.wk->type) || ggml_is_k_quant(L.wv->type));
                    const bool qkv_q = ggml_is_non_k_quant(L.wq->type) || ggml_is_non_k_quant(L.wk->type) || ggml_is_non_k_quant(L.wv->type) ||
                                       (!h_div256 && (ggml_is_k_quant(L.wq->type) || ggml_is_k_quant(L.wk->type) || ggml_is_k_quant(L.wv->type)));

                    // Parallel attn_norm + pre-quantize XB ONCE for Q+K+V
                    for (int b = b0; b < b1; ++b) {
                        float* xbb = pf_XB.data() + static_cast<size_t>(b) * hidden_size;
                        rms_norm(xbb, pf_X.data() + static_cast<size_t>(b) * hidden_size, L.attn_norm.data(), hidden_size, rms_eps);
                        if (qkv_k) quantize_act_q8_k(xbb, pf_XB_q8k.data() + static_cast<size_t>(b) * nb_h256, hidden_size);
                        if (qkv_q) quantize_act_q8(xbb, pf_XB_q8.data() + static_cast<size_t>(b) * nb_h32, hidden_size);
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    const BlockQ8Act* xq8  = qkv_q ? pf_XB_q8.data()  : nullptr;
                    const BlockQ8_K*  xq8k = qkv_k ? pf_XB_q8k.data() : nullptr;

                    // Fused Q+K+V batched matmul (no barrier between Q, K, V)
                    matmul_batch_rows_range(L.wq->data, L.wq->type, pf_XB.data(), xq8, xq8k,
                                            L.bq.empty() ? nullptr : L.bq.data(), pf_Q.data(), B, q_dim, hidden_size, q0, q1);
                    matmul_batch_rows_range(L.wk->data, L.wk->type, pf_XB.data(), xq8, xq8k,
                                            L.bk.empty() ? nullptr : L.bk.data(), pf_K.data(), B, kv_dim, hidden_size, k0, k1);
                    matmul_batch_rows_range(L.wv->data, L.wv->type, pf_XB.data(), xq8, xq8k,
                                            L.bv.empty() ? nullptr : L.bv.data(), pf_V.data(), B, kv_dim, hidden_size, v0, v1);
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    // Parallel Q/K norm + cached RoPE + KV store across tokens
                    for (int b = b0; b < b1; ++b) {
                        float* qb = pf_Q.data() + static_cast<size_t>(b) * q_dim;
                        float* kb = pf_K.data() + static_cast<size_t>(b) * kv_dim;
                        float* vb = pf_V.data() + static_cast<size_t>(b) * kv_dim;
                        if (!L.q_norm.empty()) {
                            for (int h = 0; h < n_heads; ++h)
                                rms_norm(qb + h * head_dim, qb + h * head_dim, L.q_norm.data(), head_dim, rms_eps);
                        }
                        if (!L.k_norm.empty()) {
                            for (int h = 0; h < n_kv_heads; ++h)
                                rms_norm(kb + h * head_dim, kb + h * head_dim, L.k_norm.data(), head_dim, rms_eps);
                        }
                        apply_rope_at(qb, n_heads, base_pos + b);
                        apply_rope_at(kb, n_kv_heads, base_pos + b);
                        kv.store(logical_l, base_pos + b, kb, vb);
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    // Parallel 2-pass fast-exp causal GQA attention across (b, h)
                    const int total_bh = B * n_heads;
                    int bh0, bh1;
                    split_range(total_bh, tid, nthr, bh0, bh1);
                    for (int bh = bh0; bh < bh1; ++bh) {
                        const int b = bh / n_heads;
                        const int h = bh % n_heads;
                        const int kvh = h / kv_mul;
                        const int seq_len = base_pos + b + 1;
                        const float* qh = pf_Q.data() + static_cast<size_t>(b) * q_dim + static_cast<size_t>(h) * head_dim;
                        float* oh = pf_AO.data() + static_cast<size_t>(b) * q_dim + static_cast<size_t>(h) * head_dim;

                        for (int t = 0; t < seq_len; ++t) {
                            my_scores[t] = kv.dot_k(logical_l, t, kvh, qh) * inv_sqrt_d;
                        }
                        softmax_inplace(my_scores, seq_len);

                        std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
                        for (int t = 0; t < seq_len; ++t) {
                            const float w = my_scores[t];
                            if (w > 1e-9f) kv.accum_v(logical_l, t, kvh, w, oh);
                        }
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    // Quantize AO for wo
                    const bool wo_k = q_div256 && ggml_is_k_quant(L.wo->type);
                    const bool wo_q = ggml_is_non_k_quant(L.wo->type) || (!q_div256 && ggml_is_k_quant(L.wo->type));
                    for (int b = b0; b < b1; ++b) {
                        const float* aob = pf_AO.data() + static_cast<size_t>(b) * q_dim;
                        if (wo_k) quantize_act_q8_k(aob, pf_AO_q8k.data() + static_cast<size_t>(b) * nb_q256, q_dim);
                        if (wo_q) quantize_act_q8(aob, pf_AO_q8.data() + static_cast<size_t>(b) * nb_q32, q_dim);
                    }
                    if (wo_k || wo_q) {
#if defined(_OPENMP)
                        #pragma omp barrier
#endif
                    }

                    matmul_batch_rows_range(L.wo->data, L.wo->type, pf_AO.data(),
                                            wo_q ? pf_AO_q8.data() : nullptr,
                                            wo_k ? pf_AO_q8k.data() : nullptr,
                                            nullptr, pf_XB.data(), B, hidden_size, q_dim, hr0, hr1);
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    // Fused residual add + ffn_norm + pre-quantize XB ONCE for Gate & Up!
                    const bool gu_k = h_div256 && (ggml_is_k_quant(L.w_gate->type) || ggml_is_k_quant(L.w_up->type));
                    const bool gu_q = ggml_is_non_k_quant(L.w_gate->type) || ggml_is_non_k_quant(L.w_up->type) ||
                                      (!h_div256 && (ggml_is_k_quant(L.w_gate->type) || ggml_is_k_quant(L.w_up->type)));
                    for (int b = b0; b < b1; ++b) {
                        float* xb_t = pf_X.data() + static_cast<size_t>(b) * hidden_size;
                        float* xbb  = pf_XB.data() + static_cast<size_t>(b) * hidden_size;
                        for (int d = 0; d < hidden_size; ++d) xb_t[d] += xbb[d];
                        rms_norm(xbb, xb_t, L.ffn_norm.data(), hidden_size, rms_eps);
                        if (gu_k) quantize_act_q8_k(xbb, pf_XB_q8k.data() + static_cast<size_t>(b) * nb_h256, hidden_size);
                        if (gu_q) quantize_act_q8(xbb, pf_XB_q8.data() + static_cast<size_t>(b) * nb_h32, hidden_size);
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    const BlockQ8Act* guq8  = gu_q ? pf_XB_q8.data()  : nullptr;
                    const BlockQ8_K*  guq8k = gu_k ? pf_XB_q8k.data() : nullptr;

                    // Gate + Up batched matmul (no barrier between Gate and Up)
                    matmul_batch_rows_range(L.w_gate->data, L.w_gate->type, pf_XB.data(), guq8, guq8k,
                                            nullptr, pf_G.data(), B, ffn_size, hidden_size, fr0, fr1);
                    matmul_batch_rows_range(L.w_up->data, L.w_up->type, pf_XB.data(), guq8, guq8k,
                                            nullptr, pf_U.data(), B, ffn_size, hidden_size, fr0, fr1);
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    // Parallel AVX2 silu_mul + quantize G for w_down
                    const bool dn_k = f_div256 && ggml_is_k_quant(L.w_down->type);
                    const bool dn_q = ggml_is_non_k_quant(L.w_down->type) || (!f_div256 && ggml_is_k_quant(L.w_down->type));
                    for (int b = b0; b < b1; ++b) {
                        float* gb = pf_G.data() + static_cast<size_t>(b) * ffn_size;
                        const float* ub = pf_U.data() + static_cast<size_t>(b) * ffn_size;
                        silu_mul(gb, ub, ffn_size);
                        if (dn_k) quantize_act_q8_k(gb, pf_G_q8k.data() + static_cast<size_t>(b) * nb_f256, ffn_size);
                        if (dn_q) quantize_act_q8(gb, pf_G_q8.data() + static_cast<size_t>(b) * nb_f32, ffn_size);
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    matmul_batch_rows_range(L.w_down->data, L.w_down->type, pf_G.data(),
                                            dn_q ? pf_G_q8.data() : nullptr,
                                            dn_k ? pf_G_q8k.data() : nullptr,
                                            nullptr, pf_XB.data(), B, hidden_size, ffn_size, hr0, hr1);
#if defined(_OPENMP)
                    #pragma omp barrier
#endif

                    for (int b = b0; b < b1; ++b) {
                        float* xb_t = pf_X.data() + static_cast<size_t>(b) * hidden_size;
                        const float* xbb = pf_XB.data() + static_cast<size_t>(b) * hidden_size;
                        for (int d = 0; d < hidden_size; ++d) xb_t[d] += xbb[d];
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif
                }

                if (n_loops > 1 && (loop_idx + 1) < n_loops && !skip_loop_final_norm) {
                    for (int b = b0; b < b1; ++b) {
                        float* xb_t = pf_X.data() + static_cast<size_t>(b) * hidden_size;
                        float* xbb  = pf_XB.data() + static_cast<size_t>(b) * hidden_size;
                        rms_norm(xbb, xb_t, output_norm.data(), hidden_size, rms_eps);
                        std::memcpy(xb_t, xbb, static_cast<size_t>(hidden_size) * sizeof(float));
                    }
#if defined(_OPENMP)
                    #pragma omp barrier
#endif
                }
            }

            if (out_all_logits != nullptr) {
                const bool lm_k = h_div256 && ggml_is_k_quant(lm_head->type);
                const bool lm_q = ggml_is_non_k_quant(lm_head->type) || (!h_div256 && ggml_is_k_quant(lm_head->type));
                for (int b = b0; b < b1; ++b) {
                    float* xbb = pf_XB.data() + static_cast<size_t>(b) * hidden_size;
                    rms_norm(xbb, pf_X.data() + static_cast<size_t>(b) * hidden_size, output_norm.data(), hidden_size, rms_eps);
                    if (lm_k) quantize_act_q8_k(xbb, pf_XB_q8k.data() + static_cast<size_t>(b) * nb_h256, hidden_size);
                    if (lm_q) quantize_act_q8(xbb, pf_XB_q8.data() + static_cast<size_t>(b) * nb_h32, hidden_size);
                }
#if defined(_OPENMP)
                #pragma omp barrier
#endif
                int vr0, vr1;
                split_range_aligned(vocab_size, 2, tid, nthr, vr0, vr1);
                matmul_batch_rows_range(lm_head->data, lm_head->type, pf_XB.data(),
                                        lm_q ? pf_XB_q8.data() : nullptr,
                                        lm_k ? pf_XB_q8k.data() : nullptr,
                                        nullptr,
                                        out_all_logits + static_cast<size_t>(off) * static_cast<size_t>(vocab_size),
                                        B, vocab_size, hidden_size, vr0, vr1);
            } else if (is_last_chunk && compute_last_logits) {
                const bool lm_k = h_div256 && ggml_is_k_quant(lm_head->type);
                const bool lm_q = ggml_is_non_k_quant(lm_head->type) || (!h_div256 && ggml_is_k_quant(lm_head->type));
#if defined(_OPENMP)
                #pragma omp single
#endif
                {
                    const float* last_x = pf_X.data() + static_cast<size_t>(B - 1) * hidden_size;
                    rms_norm(xb_buf.data(), last_x, output_norm.data(), hidden_size, rms_eps);
                    if (lm_k) quantize_act_q8_k(xb_buf.data(), act_q8k_buf.data(), hidden_size);
                    if (lm_q) quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);
                }
                int vr0, vr1;
                split_range_aligned(vocab_size, 2, tid, nthr, vr0, vr1);
                matvec_rows_range(lm_head->data, lm_head->type, xb_buf.data(),
                                  lm_q ? act_q8_buf.data() : nullptr,
                                  lm_k ? act_q8k_buf.data() : nullptr,
                                  nullptr, logits_buf.data(), vr0, vr1, hidden_size);
            }
        }

        kv.used = std::min(kv.max_ctx, std::max(kv.used, base_pos + B));
    }
}

// ============================================================================
// Sampling (Fixed top_k<=0 full-vocab top_p + Fast O(V) Greedy Path)
// ============================================================================

void TransformerEngine::apply_repeat_penalty(
    float* logits,
    const FreakyGenParams& params,
    const std::vector<int32_t>& recent_tokens
) const {
    if (params.repeat_penalty <= 1.0f || recent_tokens.empty()) return;
    const size_t start = recent_tokens.size() > 64 ? recent_tokens.size() - 64 : 0;
    int32_t seen[64];
    int n_seen = 0;
    for (size_t i = start; i < recent_tokens.size(); ++i) {
        int32_t tid = recent_tokens[i];
        if (tid < 0 || tid >= vocab_size) continue;
        bool dup = false;
        for (int s = 0; s < n_seen; ++s) {
            if (seen[s] == tid) { dup = true; break; }
        }
        if (dup) continue;
        seen[n_seen++] = tid;
        if (logits[tid] > 0.0f) logits[tid] /= params.repeat_penalty;
        else logits[tid] *= params.repeat_penalty;
    }
}

void TransformerEngine::build_sample_distribution(
    float* logits,
    const FreakyGenParams& params,
    const std::vector<int32_t>& recent_tokens
) {
    apply_repeat_penalty(logits, params, recent_tokens);

    const float inv_t = 1.0f / params.temperature;
    const float* lv = logits;
    sample_cand_buf.clear();

    if (params.top_k > 0 && params.top_k < vocab_size) {
        const int k = params.top_k;
        sample_cand_buf.reserve(static_cast<size_t>(vocab_size));
        for (int32_t i = 0; i < vocab_size; ++i) {
            sample_cand_buf.emplace_back(lv[i], i);
        }
        std::partial_sort(sample_cand_buf.begin(), sample_cand_buf.begin() + k, sample_cand_buf.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        sample_cand_buf.resize(static_cast<size_t>(k));
    } else {
        // top_k <= 0: allow full vocab for top_p sampling without forcing k=64
        float mx = lv[0];
        int32_t best_idx = 0;
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (lv[i] > mx) { mx = lv[i]; best_idx = i; }
        }
        const float thresh = mx - 18.0f * params.temperature;
        for (int32_t i = 0; i < vocab_size; ++i) {
            if (lv[i] >= thresh) {
                sample_cand_buf.emplace_back(lv[i], i);
            }
        }
        if (sample_cand_buf.empty()) {
            sample_cand_buf.emplace_back(mx, best_idx);
        }
        std::sort(sample_cand_buf.begin(), sample_cand_buf.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float mx = sample_cand_buf[0].first;
    double sum = 0.0;
    for (auto& c : sample_cand_buf) {
        c.first = std::exp((c.first - mx) * inv_t);
        sum += c.first;
    }
    const double inv_sum = 1.0 / (sum > 0.0 ? sum : 1.0);
    for (auto& c : sample_cand_buf) c.first = static_cast<float>(c.first * inv_sum);

    const float top_p = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 0.95f;
    float cum = 0.0f;
    size_t cut = sample_cand_buf.size();
    for (size_t i = 0; i < sample_cand_buf.size(); ++i) {
        cum += sample_cand_buf[i].first;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    sample_cand_buf.resize(std::max<size_t>(1, cut));
    const float inv_cum = 1.0f / (cum > 0.0f ? cum : 1.0f);
    for (auto& c : sample_cand_buf) c.first *= inv_cum;
}

int32_t TransformerEngine::sample_logits_from(
    float* logits,
    const FreakyGenParams& params,
    const std::vector<int32_t>& recent_tokens,
    uint64_t& rng_state
) {
    // Fast O(V) greedy path when temperature <= 0 (zero allocation, zero sorting!)
    if (params.temperature <= 1e-4f) {
        apply_repeat_penalty(logits, params, recent_tokens);
        const float* lv = logits;
        float best_val = lv[0];
        int32_t best_idx = 0;
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (lv[i] > best_val) {
                best_val = lv[i];
                best_idx = i;
            }
        }
        return best_idx;
    }

    build_sample_distribution(logits, params, recent_tokens);

    float r = rng_uniform(rng_state);
    float acc = 0.0f;
    for (const auto& c : sample_cand_buf) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return sample_cand_buf.back().second;
}

// Exact lossless speculative verification for deterministic draft token `draft_tok` (q(d)=1):
// - Greedy (temp <= 1e-4): accepts iff argmax == draft_tok.
// - Sampled (temp > 1e-4): accepts with exact target probability p_target(draft_tok);
//   on reject, samples from exact residual distribution norm(p_target \ {draft_tok}).
int32_t TransformerEngine::verify_or_sample_draft(
    float* logits,
    int32_t draft_tok,
    const FreakyGenParams& params,
    const std::vector<int32_t>& recent_tokens,
    uint64_t& rng_state,
    bool& accepted
) {
    if (params.temperature <= 1e-4f) {
        int32_t best = sample_logits_from(logits, params, recent_tokens, rng_state);
        accepted = (best == draft_tok);
        return best;
    }

    build_sample_distribution(logits, params, recent_tokens);

    float p_draft = 0.0f;
    size_t draft_idx = sample_cand_buf.size();
    for (size_t i = 0; i < sample_cand_buf.size(); ++i) {
        if (sample_cand_buf[i].second == draft_tok) {
            p_draft = sample_cand_buf[i].first;
            draft_idx = i;
            break;
        }
    }

    const float u = rng_uniform(rng_state);
    if (u < p_draft) {
        accepted = true;
        return draft_tok;
    }

    accepted = false;
    const float rem_mass = std::max(0.0f, 1.0f - p_draft);
    if (rem_mass <= 1e-7f || (sample_cand_buf.size() == 1 && draft_idx == 0)) {
        accepted = true;
        return draft_tok;
    }
    float r = rng_uniform(rng_state) * rem_mass;
    float acc = 0.0f;
    int32_t last_non_draft = sample_cand_buf[0].second;
    for (size_t i = 0; i < sample_cand_buf.size(); ++i) {
        if (i == draft_idx) continue;
        last_non_draft = sample_cand_buf[i].second;
        acc += sample_cand_buf[i].first;
        if (r <= acc) return sample_cand_buf[i].second;
    }
    return last_non_draft;
}

int TransformerEngine::compact_kv(int sink_tokens, int keep_recent) {
    int before = kv.used;
    int after = kv.compact(sink_tokens, keep_recent, rope_dim, rope_theta, rope_norm_interleaved);
    if (after < before) total_compactions++;
    return after;
}

bool TransformerEngine::resize_kv(int new_ctx, FreakyKvQuant new_quant) {
    if (new_ctx < 256) new_ctx = 256;
    if (new_ctx > info.max_context) new_ctx = info.max_context;
    kv.allocate(n_logical_layers, new_ctx, n_kv_heads, head_dim, new_quant);
    build_rope_table(new_ctx);
    attn_scores_buf.resize(static_cast<size_t>(n_heads) * static_cast<size_t>(new_ctx));
    pf_attn_scores.resize(static_cast<size_t>(std::max(1, get_engine_threads())) * static_cast<size_t>(new_ctx));
    info.active_context = new_ctx;
    info.kv_quant = new_quant;
    info.kv_cache_bytes = kv.bytes();
    return true;
}

int32_t TransformerEngine::generate(
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    int32_t kv_prefix_keep,
    const FreakyGenParams& params,
    FreakyTokenCallback cb,
    void* user_data,
    FreakyGenStats* out_stats
) {
    if (!prompt_tokens || n_prompt <= 0) return -1;

    FreakyGenStats st{};
    st.prompt_tokens = n_prompt;
    st.kv_capacity_tokens = kv.max_ctx;

    const int orig_keep = std::max(0, std::min(kv_prefix_keep, std::min(kv.used, n_prompt - 1)));
    int keep = orig_keep;
    kv.used = keep;

    // Auto-compact if appending new prompt tokens would overflow KV capacity.
    // Always preserve `prefill_ptr = prompt_tokens + orig_keep` and `new_tokens = n_prompt - orig_keep`
    // so compaction never duplicates retained prefix tokens or writes past `kv.max_ctx`.
    int new_tokens = n_prompt - orig_keep;
    const int32_t* prefill_ptr = prompt_tokens + orig_keep;
    if (keep + new_tokens + 4 >= kv.max_ctx) {
        const int sink = std::min(64, kv.max_ctx / 4);
        if (keep > sink + 64 && new_tokens + sink + 6 <= kv.max_ctx) {
            const int max_room = kv.max_ctx - new_tokens - 5 - sink;
            const int keep_rec = std::max(1, std::min(keep - sink, std::min(max_room, std::max(64, max_room / 2))));
            const int before = keep;
            keep = compact_kv(sink, keep_rec);
            if (keep < before) st.kv_compactions++;
        }
        if (keep + new_tokens + 4 >= kv.max_ctx) {
            kv.clear();
            keep = 0;
            st.kv_compactions++;
            const int max_prefill = std::max(1, kv.max_ctx - 64);
            if (n_prompt > max_prefill) {
                prefill_ptr = prompt_tokens + (n_prompt - max_prefill);
                new_tokens = max_prefill;
            } else {
                prefill_ptr = prompt_tokens;
                new_tokens = n_prompt;
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    prefill_batch(prefill_ptr, new_tokens, keep, true);
    auto t1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.forward_passes += new_tokens;

    uint64_t rng = params.seed ? params.seed : static_cast<uint64_t>(t1.time_since_epoch().count());
    const int max_new = params.max_new_tokens > 0 ? params.max_new_tokens : 512;

    std::vector<int32_t> recent;
    recent.reserve(static_cast<size_t>(std::min(max_new, 512)));
    std::vector<int32_t> history;
    history.reserve(static_cast<size_t>(n_prompt) + static_cast<size_t>(std::min(max_new, 512)));
    history.assign(prompt_tokens, prompt_tokens + n_prompt);

    auto is_stop_tok = [&](int32_t tok) -> bool {
        if (tok == info.eos_token_id) return true;
        for (int s = 0; s < params.n_stop_tokens && s < 8; ++s) {
            if (tok == params.stop_tokens[s]) return true;
        }
        return false;
    };

    // Lossless Prompt/History N-gram Speculative Decoding (PLD):
    // - Greedy (temp <= 1e-4): bit-for-bit exact argmax match.
    // - Sampled (temp > 1e-4): exact speculative rejection sampling (identical marginal distribution).
    constexpr int PLD_MAX_K = 4;
    const bool pld_enabled = true;

    auto find_ngram_draft = [&](int max_k, int32_t out_draft[PLD_MAX_K]) -> int {
        if (max_k < 2) return 0;
        const int H = static_cast<int>(history.size());
        const int32_t last_tok = history[H - 1];
        for (int n = 4; n >= 2; --n) {
            if (H < n + 2) continue;
            const int tail_start = H - n;
            for (int i = H - n - 2; i >= 0; --i) {
                if (history[i + n - 1] != last_tok) continue;
                bool match = true;
                for (int m = n - 2; m >= 0; --m) {
                    if (history[i + m] != history[tail_start + m]) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                const int avail = std::min(max_k, H - (i + n));
                int k = 0;
                for (; k < avail; ++k) {
                    const int32_t cand = history[i + n + k];
                    if (is_stop_tok(cand)) break;
                    out_draft[k] = cand;
                }
                if (k >= 2) return k;
            }
        }
        return 0;
    };

    auto td0 = std::chrono::steady_clock::now();

    // Sample & emit the first token from prefill logits
    int32_t cur_tok = sample_logits_from(logits_buf.data(), params, recent, rng);
    bool finished = false;
    if (is_stop_tok(cur_tok)) {
        finished = true;
    } else {
        recent.push_back(cur_tok);
        history.push_back(cur_tok);
        st.generated_tokens++;
        if (cb) {
            if (cb(cur_tok, n_loops > 1 ? 1 : 0, user_data) != 0) {
                st.stopped_by_user = 1;
                finished = true;
            }
        }
        if (st.generated_tokens >= max_new) {
            finished = true;
        }
    }

    while (!finished && st.generated_tokens < max_new) {
        // Dynamic mid-generation KV compaction if hitting ceiling!
        if (kv.used >= kv.max_ctx - 2) {
            const int sink = std::min(64, kv.max_ctx / 4);
            const int max_keep = std::max(32, kv.used - sink - 32);
            const int keep_rec = std::min(max_keep, std::max(64, (kv.max_ctx * 5) / 8));
            const int before = kv.used;
            int after = compact_kv(sink, keep_rec);
            if (after < before || after < kv.max_ctx - 1) {
                st.kv_compactions++;
            }
            if (kv.used >= kv.max_ctx) {
                break;
            }
        }

        const int cur_pos = kv.used;
        const int rem_new = max_new - st.generated_tokens;

        int K = 0;
        int32_t draft[PLD_MAX_K];
        if (pld_enabled) {
            const int max_k = std::min(PLD_MAX_K, std::min(rem_new - 1, kv.max_ctx - cur_pos - 2));
            if (max_k >= 2) {
                K = find_ngram_draft(max_k, draft);
            }
        }

        if (K >= 2) {
            const int B = K + 1;
            int32_t batch_toks[PLD_MAX_K + 1];
            batch_toks[0] = cur_tok;
            for (int k = 0; k < K; ++k) batch_toks[k + 1] = draft[k];

            const size_t need_logits = static_cast<size_t>(B) * static_cast<size_t>(vocab_size);
            if (pld_logits_buf.size() < need_logits) {
                pld_logits_buf.resize(static_cast<size_t>(PLD_MAX_K + 1) * static_cast<size_t>(vocab_size));
            }

            prefill_batch_all_logits(batch_toks, B, cur_pos, pld_logits_buf.data());
            st.forward_passes++;

            // Verify sequentially: guaranteed to advance >= 1 token and up to K + 1 tokens!
            for (int j = 0; j <= K; ++j) {
                float* lv = pld_logits_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(vocab_size);
                bool draft_accepted = false;
                const int32_t t_next = (j < K)
                    ? verify_or_sample_draft(lv, draft[j], params, recent, rng, draft_accepted)
                    : sample_logits_from(lv, params, recent, rng);

                if (is_stop_tok(t_next)) {
                    kv.used = cur_pos + j + 1;
                    finished = true;
                    break;
                }

                recent.push_back(t_next);
                history.push_back(t_next);
                st.generated_tokens++;
                if (cb) {
                    if (cb(t_next, n_loops > 1 ? 1 : 0, user_data) != 0) {
                        st.stopped_by_user = 1;
                        kv.used = cur_pos + j + 1;
                        finished = true;
                        break;
                    }
                }
                if (st.generated_tokens >= max_new) {
                    kv.used = cur_pos + j + 1;
                    finished = true;
                    break;
                }

                if (j < K) {
                    if (draft_accepted) {
                        continue; // Accepted draft[j], proceed to verify_logits[j + 1]
                    }
                    // First mismatch/rejection at j: roll back KV to keep cur_pos..cur_pos+j
                    kv.used = cur_pos + j + 1;
                    cur_tok = t_next;
                    break;
                } else {
                    // All K drafts accepted + bonus token t_next; KV already holds cur_pos..cur_pos+K
                    kv.used = cur_pos + K + 1;
                    cur_tok = t_next;
                }
            }
        } else {
            int lp = 0;
            forward_token(cur_tok, cur_pos, true, &lp);
            st.forward_passes++;

            const int32_t t_next = sample_logits_from(logits_buf.data(), params, recent, rng);
            if (is_stop_tok(t_next)) {
                finished = true;
                break;
            }

            recent.push_back(t_next);
            history.push_back(t_next);
            st.generated_tokens++;
            if (cb) {
                if (cb(t_next, lp, user_data) != 0) {
                    st.stopped_by_user = 1;
                    finished = true;
                    break;
                }
            }
            if (st.generated_tokens >= max_new) {
                finished = true;
                break;
            }
            cur_tok = t_next;
        }
    }

    auto td1 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    st.tokens_per_sec = (st.decode_ms > 1.0) ? (static_cast<double>(st.generated_tokens) * 1000.0 / st.decode_ms) : 0.0;
    st.kv_used_tokens = kv.used;
    st.kv_capacity_tokens = kv.max_ctx;

    if (out_stats) *out_stats = st;
    return st.generated_tokens;
}

} // namespace freaky
