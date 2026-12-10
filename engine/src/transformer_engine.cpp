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
// Transformer Engine Load & Forward Pass
// ============================================================================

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

    // Nanbeige4.3-3B looped transformer metadata!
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
    alloc_scratch();

    // Populate FreakyModelInfo
    std::memset(&info, 0, sizeof(info));
    info.arch = arch;
    std::snprintf(info.arch_name, sizeof(info.arch_name), "%s", arch_str.c_str());
    std::string mname = gguf.get_str("general.name", arch_str);
    std::snprintf(info.model_name, sizeof(info.model_name), "%s", mname.c_str());
    // Representative quant label from layer 0 ffn_gate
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
    x_buf.resize(static_cast<size_t>(hidden_size));
    xb_buf.resize(static_cast<size_t>(hidden_size));
    q_buf.resize(static_cast<size_t>(q_dim));
    k_buf.resize(static_cast<size_t>(kv_dim));
    v_buf.resize(static_cast<size_t>(kv_dim));
    attn_out_buf.resize(static_cast<size_t>(q_dim));
    gate_buf.resize(static_cast<size_t>(ffn_size));
    up_buf.resize(static_cast<size_t>(ffn_size));
    logits_buf.resize(static_cast<size_t>(vocab_size));
    act_q8_buf.resize(static_cast<size_t>(hidden_size / 32));
    attn_q8_buf.resize(static_cast<size_t>(q_dim / 32));
    ffn_q8_buf.resize(static_cast<size_t>(ffn_size / 32));
}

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

    // 2. Looped Transformer execution (Nanbeige4.3-3B runs 2 loops of 22 physical layers = 44 logical KV slots!)
    for (int loop_idx = 0; loop_idx < n_loops; ++loop_idx) {
        if (loop_phase_out) *loop_phase_out = loop_idx;

        for (int i = 0; i < n_phys_layers; ++i) {
            const int logical_l = loop_idx * n_phys_layers + i;
            const auto& L = layers[i];

            // Pre-attention RMSNorm + single online Q8 activation quantization reused by Q, K, V!
            rms_norm(xb_buf.data(), x_buf.data(), L.attn_norm.data(), hidden_size, rms_eps);
            quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);

            matvec(L.wq->data, L.wq->type, xb_buf.data(), act_q8_buf.data(), L.bq.empty() ? nullptr : L.bq.data(), q_buf.data(), q_dim, hidden_size);
            matvec(L.wk->data, L.wk->type, xb_buf.data(), act_q8_buf.data(), L.bk.empty() ? nullptr : L.bk.data(), k_buf.data(), kv_dim, hidden_size);
            matvec(L.wv->data, L.wv->type, xb_buf.data(), act_q8_buf.data(), L.bv.empty() ? nullptr : L.bv.data(), v_buf.data(), kv_dim, hidden_size);

            // Optional per-head Q/K RMSNorm (Qwen3)
            if (!L.q_norm.empty()) {
                for (int h = 0; h < n_heads; ++h) {
                    rms_norm(q_buf.data() + h * head_dim, q_buf.data() + h * head_dim, L.q_norm.data(), head_dim, rms_eps);
                }
            }
            if (!L.k_norm.empty()) {
                for (int h = 0; h < n_kv_heads; ++h) {
                    rms_norm(k_buf.data() + h * head_dim, k_buf.data() + h * head_dim, L.k_norm.data(), head_dim, rms_eps);
                }
            }

            // Apply RoPE
            apply_rope_single(q_buf.data(), n_heads, head_dim, rope_dim, pos, rope_theta, rope_norm_interleaved);
            apply_rope_single(k_buf.data(), n_kv_heads, head_dim, rope_dim, pos, rope_theta, rope_norm_interleaved);

            // Store into quantized KV cache at logical layer slot
            kv.store(logical_l, pos, k_buf.data(), v_buf.data());

            // Multi-head GQA causal attention across [0 .. pos]
            const int seq_len = pos + 1;
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
            for (int h = 0; h < n_heads; ++h) {
                const int kvh = h / kv_mul;
                const float* qh = q_buf.data() + static_cast<size_t>(h) * head_dim;
                float* oh = attn_out_buf.data() + static_cast<size_t>(h) * head_dim;
                std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));

                // Online FlashAttention-style single-pass streaming softmax (zero extra O(seq) allocation!)
                float max_score = -1e30f;
                float sum_exp = 0.0f;
                for (int t = 0; t < seq_len; ++t) {
                    float s = kv.dot_k(logical_l, t, kvh, qh) * inv_sqrt_d;
                    if (s > max_score) {
                        float corr = std::exp(max_score - s);
                        for (int d = 0; d < head_dim; ++d) oh[d] *= corr;
                        sum_exp *= corr;
                        max_score = s;
                    }
                    float w = std::exp(s - max_score);
                    sum_exp += w;
                    kv.accum_v(logical_l, t, kvh, w, oh);
                }
                const float inv_sum = 1.0f / (sum_exp > 0.0f ? sum_exp : 1.0f);
                for (int d = 0; d < head_dim; ++d) oh[d] *= inv_sum;
            }

            // Output projection + residual
            quantize_act_q8(attn_out_buf.data(), attn_q8_buf.data(), q_dim);
            matvec(L.wo->data, L.wo->type, attn_out_buf.data(), attn_q8_buf.data(), nullptr, xb_buf.data(), hidden_size, q_dim);
            for (int d = 0; d < hidden_size; ++d) x_buf[d] += xb_buf[d];

            // Pre-FFN RMSNorm + fused activation reuse for Gate & Up
            rms_norm(xb_buf.data(), x_buf.data(), L.ffn_norm.data(), hidden_size, rms_eps);
            quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);

            matvec(L.w_gate->data, L.w_gate->type, xb_buf.data(), act_q8_buf.data(), nullptr, gate_buf.data(), ffn_size, hidden_size);
            matvec(L.w_up->data,   L.w_up->type,   xb_buf.data(), act_q8_buf.data(), nullptr, up_buf.data(),   ffn_size, hidden_size);
            silu_mul(gate_buf.data(), up_buf.data(), ffn_size);

            quantize_act_q8(gate_buf.data(), ffn_q8_buf.data(), ffn_size);
            matvec(L.w_down->data, L.w_down->type, gate_buf.data(), ffn_q8_buf.data(), nullptr, xb_buf.data(), hidden_size, ffn_size);
            for (int d = 0; d < hidden_size; ++d) x_buf[d] += xb_buf[d];
        }

        // Between loops: apply output_norm if !skip_loop_final_norm (exact Nanbeige4.3-3B spec!)
        if (n_loops > 1 && (loop_idx + 1) < n_loops && !skip_loop_final_norm) {
            rms_norm(xb_buf.data(), x_buf.data(), output_norm.data(), hidden_size, rms_eps);
            std::memcpy(x_buf.data(), xb_buf.data(), static_cast<size_t>(hidden_size) * sizeof(float));
        }
    }

    kv.used = std::max(kv.used, pos + 1);

    if (compute_logits) {
        rms_norm(xb_buf.data(), x_buf.data(), output_norm.data(), hidden_size, rms_eps);
        quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);
        matvec(lm_head->data, lm_head->type, xb_buf.data(), act_q8_buf.data(), nullptr, logits_buf.data(), vocab_size, hidden_size);
    }
}

void TransformerEngine::prefill_batch(const int32_t* tokens, int n_tokens, int start_pos, bool compute_last_logits) {
    if (n_tokens <= 0) return;
    if (n_tokens == 1) {
        forward_token(tokens[0], start_pos, compute_last_logits);
        return;
    }

    // Process in cache-friendly chunks of 32 tokens so weights stay hot in L2/L3 during matmul_batch!
    constexpr int CHUNK = 32;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_mul = n_heads / n_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int n_threads = get_engine_threads();

    std::vector<float> X(static_cast<size_t>(CHUNK) * hidden_size);
    std::vector<float> XB(static_cast<size_t>(CHUNK) * hidden_size);
    std::vector<float> Q(static_cast<size_t>(CHUNK) * q_dim);
    std::vector<float> K(static_cast<size_t>(CHUNK) * kv_dim);
    std::vector<float> V(static_cast<size_t>(CHUNK) * kv_dim);
    std::vector<float> AO(static_cast<size_t>(CHUNK) * q_dim);
    std::vector<float> G(static_cast<size_t>(CHUNK) * ffn_size);
    std::vector<float> U(static_cast<size_t>(CHUNK) * ffn_size);

    for (int off = 0; off < n_tokens; off += CHUNK) {
        const int B = std::min(CHUNK, n_tokens - off);
        const int base_pos = start_pos + off;
        const bool is_last_chunk = (off + B == n_tokens);

        const size_t emb_stride = ggml_row_bytes(tok_embd->type, static_cast<size_t>(hidden_size));
        for (int b = 0; b < B; ++b) {
            int32_t tid = tokens[off + b];
            if (tid < 0 || tid >= vocab_size) tid = 0;
            const auto* emb_ptr = static_cast<const uint8_t*>(tok_embd->data) + static_cast<size_t>(tid) * emb_stride;
            dequantize_row(emb_ptr, tok_embd->type, X.data() + static_cast<size_t>(b) * hidden_size, hidden_size);
        }

        for (int loop_idx = 0; loop_idx < n_loops; ++loop_idx) {
            for (int i = 0; i < n_phys_layers; ++i) {
                const int logical_l = loop_idx * n_phys_layers + i;
                const auto& L = layers[i];

                for (int b = 0; b < B; ++b) {
                    rms_norm(XB.data() + static_cast<size_t>(b) * hidden_size,
                             X.data() + static_cast<size_t>(b) * hidden_size,
                             L.attn_norm.data(), hidden_size, rms_eps);
                }

                matmul_batch(L.wq->data, L.wq->type, XB.data(), L.bq.empty() ? nullptr : L.bq.data(), Q.data(), B, q_dim, hidden_size);
                matmul_batch(L.wk->data, L.wk->type, XB.data(), L.bk.empty() ? nullptr : L.bk.data(), K.data(), B, kv_dim, hidden_size);
                matmul_batch(L.wv->data, L.wv->type, XB.data(), L.bv.empty() ? nullptr : L.bv.data(), V.data(), B, kv_dim, hidden_size);

                for (int b = 0; b < B; ++b) {
                    float* qb = Q.data() + static_cast<size_t>(b) * q_dim;
                    float* kb = K.data() + static_cast<size_t>(b) * kv_dim;
                    float* vb = V.data() + static_cast<size_t>(b) * kv_dim;
                    if (!L.q_norm.empty()) {
                        for (int h = 0; h < n_heads; ++h)
                            rms_norm(qb + h * head_dim, qb + h * head_dim, L.q_norm.data(), head_dim, rms_eps);
                    }
                    if (!L.k_norm.empty()) {
                        for (int h = 0; h < n_kv_heads; ++h)
                            rms_norm(kb + h * head_dim, kb + h * head_dim, L.k_norm.data(), head_dim, rms_eps);
                    }
                    apply_rope_single(qb, n_heads, head_dim, rope_dim, base_pos + b, rope_theta, rope_norm_interleaved);
                    apply_rope_single(kb, n_kv_heads, head_dim, rope_dim, base_pos + b, rope_theta, rope_norm_interleaved);
                    kv.store(logical_l, base_pos + b, kb, vb);
                }

                // Causal GQA attention over [0 .. base_pos + b]
#if defined(_OPENMP)
                #pragma omp parallel for collapse(2) schedule(static) num_threads(n_threads)
#endif
                for (int b = 0; b < B; ++b) {
                    for (int h = 0; h < n_heads; ++h) {
                        const int kvh = h / kv_mul;
                        const int seq_len = base_pos + b + 1;
                        const float* qh = Q.data() + static_cast<size_t>(b) * q_dim + static_cast<size_t>(h) * head_dim;
                        float* oh = AO.data() + static_cast<size_t>(b) * q_dim + static_cast<size_t>(h) * head_dim;
                        std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));

                        float max_score = -1e30f;
                        float sum_exp = 0.0f;
                        for (int t = 0; t < seq_len; ++t) {
                            float s = kv.dot_k(logical_l, t, kvh, qh) * inv_sqrt_d;
                            if (s > max_score) {
                                float corr = std::exp(max_score - s);
                                for (int d = 0; d < head_dim; ++d) oh[d] *= corr;
                                sum_exp *= corr;
                                max_score = s;
                            }
                            float w = std::exp(s - max_score);
                            sum_exp += w;
                            kv.accum_v(logical_l, t, kvh, w, oh);
                        }
                        const float inv_sum = 1.0f / (sum_exp > 0.0f ? sum_exp : 1.0f);
                        for (int d = 0; d < head_dim; ++d) oh[d] *= inv_sum;
                    }
                }

                matmul_batch(L.wo->data, L.wo->type, AO.data(), nullptr, XB.data(), B, hidden_size, q_dim);
                for (size_t idx = 0; idx < static_cast<size_t>(B) * hidden_size; ++idx) X[idx] += XB[idx];

                for (int b = 0; b < B; ++b) {
                    rms_norm(XB.data() + static_cast<size_t>(b) * hidden_size,
                             X.data() + static_cast<size_t>(b) * hidden_size,
                             L.ffn_norm.data(), hidden_size, rms_eps);
                }

                matmul_batch(L.w_gate->data, L.w_gate->type, XB.data(), nullptr, G.data(), B, ffn_size, hidden_size);
                matmul_batch(L.w_up->data,   L.w_up->type,   XB.data(), nullptr, U.data(), B, ffn_size, hidden_size);
                silu_mul(G.data(), U.data(), B * ffn_size);

                matmul_batch(L.w_down->data, L.w_down->type, G.data(), nullptr, XB.data(), B, hidden_size, ffn_size);
                for (size_t idx = 0; idx < static_cast<size_t>(B) * hidden_size; ++idx) X[idx] += XB[idx];
            }

            if (n_loops > 1 && (loop_idx + 1) < n_loops && !skip_loop_final_norm) {
                for (int b = 0; b < B; ++b) {
                    rms_norm(XB.data() + static_cast<size_t>(b) * hidden_size,
                             X.data() + static_cast<size_t>(b) * hidden_size,
                             output_norm.data(), hidden_size, rms_eps);
                }
                std::memcpy(X.data(), XB.data(), static_cast<size_t>(B) * hidden_size * sizeof(float));
            }
        }

        kv.used = std::max(kv.used, base_pos + B);

        if (is_last_chunk && compute_last_logits) {
            const float* last_x = X.data() + static_cast<size_t>(B - 1) * hidden_size;
            rms_norm(xb_buf.data(), last_x, output_norm.data(), hidden_size, rms_eps);
            quantize_act_q8(xb_buf.data(), act_q8_buf.data(), hidden_size);
            matvec(lm_head->data, lm_head->type, xb_buf.data(), act_q8_buf.data(), nullptr, logits_buf.data(), vocab_size, hidden_size);
        }
    }
}

int32_t TransformerEngine::sample_logits(
    const FreakyGenParams& params,
    const std::vector<int32_t>& recent_tokens,
    uint64_t& rng_state
) {
    // Repeat penalty on recent window
    if (params.repeat_penalty > 1.0f && !recent_tokens.empty()) {
        const size_t start = recent_tokens.size() > 64 ? recent_tokens.size() - 64 : 0;
        for (size_t i = start; i < recent_tokens.size(); ++i) {
            int32_t tid = recent_tokens[i];
            if (tid >= 0 && tid < vocab_size) {
                if (logits_buf[tid] > 0.0f) logits_buf[tid] /= params.repeat_penalty;
                else logits_buf[tid] *= params.repeat_penalty;
            }
        }
    }

    if (params.temperature <= 1e-4f) {
        return static_cast<int32_t>(std::max_element(logits_buf.begin(), logits_buf.end()) - logits_buf.begin());
    }

    const int k = (params.top_k > 0 && params.top_k < vocab_size) ? params.top_k : std::min(64, vocab_size);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(vocab_size));
    for (int32_t i = 0; i < vocab_size; ++i) cand.emplace_back(logits_buf[i], i);

    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(static_cast<size_t>(k));

    const float inv_t = 1.0f / params.temperature;
    const float mx = cand[0].first;
    double sum = 0.0;
    for (auto& c : cand) {
        c.first = std::exp((c.first - mx) * inv_t);
        sum += c.first;
    }
    for (auto& c : cand) c.first = static_cast<float>(c.first / (sum > 0.0 ? sum : 1.0));

    // Top-p nucleus cutoff
    const float top_p = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 0.95f;
    float cum = 0.0f;
    size_t cut = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        cum += cand[i].first;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    cand.resize(std::max<size_t>(1, cut));

    float r = rng_uniform(rng_state) * cum;
    float acc = 0.0f;
    for (const auto& c : cand) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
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
    // Clear and reallocate (caller can replay prefix if needed, or preserve up to min)
    kv.allocate(n_logical_layers, new_ctx, n_kv_heads, head_dim, new_quant);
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

    int keep = std::max(0, std::min(kv_prefix_keep, std::min(kv.used, n_prompt - 1)));
    kv.used = keep;

    // Auto-compact if new prompt tokens would overflow KV capacity
    int new_tokens = n_prompt - keep;
    if (keep + new_tokens + 4 >= kv.max_ctx) {
        if (keep > 128) {
            int keep_rec = std::max(64, (kv.max_ctx - new_tokens - 64) / 2);
            keep = compact_kv(64, std::min(keep_rec, keep - 64));
            st.kv_compactions++;
        }
        if (keep + new_tokens >= kv.max_ctx) {
            kv.clear();
            keep = 0;
            if (n_prompt >= kv.max_ctx) {
                prompt_tokens += (n_prompt - (kv.max_ctx - 64));
                n_prompt = kv.max_ctx - 64;
                new_tokens = n_prompt;
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    prefill_batch(prompt_tokens + keep, n_prompt - keep, keep, true);
    auto t1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.forward_passes += (n_prompt - keep);

    uint64_t rng = params.seed ? params.seed : static_cast<uint64_t>(t1.time_since_epoch().count());
    std::vector<int32_t> recent;
    recent.reserve(256);

    const int max_new = params.max_new_tokens > 0 ? params.max_new_tokens : 512;
    auto td0 = std::chrono::steady_clock::now();

    for (int step = 0; step < max_new; ++step) {
        int32_t next_tok = sample_logits(params, recent, rng);
        recent.push_back(next_tok);

        bool is_stop = (next_tok == info.eos_token_id);
        for (int s = 0; s < params.n_stop_tokens && s < 8; ++s) {
            if (next_tok == params.stop_tokens[s]) { is_stop = true; break; }
        }
        if (is_stop) break;

        st.generated_tokens++;
        if (cb) {
            int abort = cb(next_tok, n_loops > 1 ? 1 : 0, user_data);
            if (abort != 0) {
                st.stopped_by_user = 1;
                break;
            }
        }

        // Dynamic mid-generation KV compaction if hitting ceiling!
        if (kv.used >= kv.max_ctx - 2) {
            const int sink = std::min(64, kv.max_ctx / 4);
            const int max_keep = std::max(32, kv.used - sink - 32);
            const int keep_rec = std::min(max_keep, std::max(64, (kv.max_ctx * 5) / 8));
            int after = compact_kv(sink, keep_rec);
            if (after < kv.used || after < kv.max_ctx - 1) {
                st.kv_compactions++;
            }
            if (kv.used >= kv.max_ctx) {
                break; // Safety guard against OOB
            }
        }

        int pos = kv.used;
        int lp = 0;
        forward_token(next_tok, pos, true, &lp);
        st.forward_passes++;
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
