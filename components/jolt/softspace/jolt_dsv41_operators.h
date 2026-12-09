#ifndef JOLT_DSV41_OPERATORS_H
#define JOLT_DSV41_OPERATORS_H

/*
 * jolt_dsv41_operators.h — Native 40-Layer DeepSeek-V4.1-Flash Causal Encoder-Decoder
 * Operators over the Unified Pass H Coordinate Fabric (C11 · C++17 · Metal · CUDA).
 *
 * Implements every mathematical operator of `DeepseekV41ForCausalLM` natively over
 * 2-particle Pass H cells (`JOLT_CELL_BF16`, `JOLT_CELL_FP8_UE8M0`, `JOLT_CELL_MXFP4_UE8M0`,
 * `JOLT_CELL_HOLO_FWHT8`) with zero external framework wrappers:
 *   1. 40-Layer Causal Encoder-Decoder (CED) & CSA2 Topology:
 *      - Layers 0..19 (Causal Encoder): 0..1 pure 128-token SWA (`ratio=0`),
 *        2..19 CSA2 (`ratio=2`, `kv_sources={2,8,14}`, `index_sources={2,8,14}`).
 *      - Layers 20..39 (Causal Decoder): `ratio=1`, `kv_source=20` (shared across all 20
 *        decoder layers), `candidate_source=20` (Level-1 2048x8 block filter pinning the
 *        newest block), and `index_sources={20,24,28,32,36}` (Level-2 top-512 rescoring).
 *   2. Single-Pass Manifold-Constrained Hyper-Connections (`mHC`, `hc_mult=4`):
 *      - 20-iteration Sinkhorn-Knopp doubly-stochastic 4x4 residual mixing (`comb`),
 *        stream collapse (`hc_pre`), and stream expansion (`hc_post`) chained across sublayers.
 *   3. CSA2 Latent Attention:
 *      - Low-rank Q (`wq_a -> q_norm -> wq_b`), YaRN interleaved complex RoPE on trailing
 *        `rope_head_dim` channels, `attn_sink` online-softmax sparse attention over
 *        `window_kv` + `compress_kv`, conjugate inverse RoPE on output, and 8-group
 *        block-diagonal `wo_a` + `wo_b`.
 *   4. DeepSeekMoE (`sqrtsoftplus` + `noaux_tc` Biased Top-6 Router + Clamped SwiGLU):
 *      - 384 `MXFP4` (`UE8M0`-scaled) routed experts + 1 `FP8` shared expert per layer,
 *        asymmetric training clamp (`gate <= +10`, `-10 <= up <= +10`), dual-tier
 *        GPU Hot + Host Deep RAM narrow-waist execution.
 *   5. Engram Conditional Memory (Layers 1 & 14):
 *      - Disjoint prime-bucket rolling XOR-product N-gram hashing (`2..4`-grams x `8` heads
 *        = `24` sparse row lookups/token, reproducing `[384006168, 384016682]` exact table
 *        sizes) + per-stream normalized signed-sqrt sigmoid residual gating.
 */

#include "jolt_pass_h_fabric.h"

#define JOLT_DSV41_HC_MULT          4u
#define JOLT_DSV41_MIX_HC           24u   /* (2 + 4) * 4 */
#define JOLT_DSV41_SINKHORN_ITERS   20u
#define JOLT_DSV41_MAX_TOPK_EXP     8u

typedef struct jolt_dsv41_layer_role_s {
    uint32_t layer_id;
    uint32_t is_encoder;          /* 1 for layers 0..19, 0 for decoder layers 20..39 */
    uint32_t compress_ratio;      /* 0 (SWA-only), 2 (Encoder CSA2), 1 (Decoder CSA2)*/
    uint32_t is_kv_source;        /* 1 on {2, 8, 14, 20}                             */
    uint32_t is_index_source;     /* 1 on {2, 8, 14, 20, 24, 28, 32, 36}             */
    uint32_t is_candidate_source; /* 1 on layer 20                                   */
    uint32_t uses_candidates;     /* 1 on decoder reindex layers > 20                */
    uint32_t has_engram;          /* 1 on {1, 14}                                    */
} jolt_dsv41_layer_role_t;

typedef struct jolt_dsv41_sinkhorn_args_s {
    uint32_t num_tokens;
    uint32_t sinkhorn_iters;
    float    hc_eps;
    float    pad0;
} jolt_dsv41_sinkhorn_args_t;

typedef struct jolt_dsv41_moe_gate_args_s {
    uint32_t num_tokens;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    float    gate_temp;
    float    route_scale;
} jolt_dsv41_moe_gate_args_t;

typedef struct jolt_dsv41_swiglu_args_s {
    uint32_t n_elems;
    float    swiglu_limit;
    float    expert_weight;
    float    pad0;
} jolt_dsv41_swiglu_args_t;

typedef struct jolt_dsv41_engram_gate_args_s {
    uint32_t num_tokens;
    uint32_t dim;
    float    norm_eps;
    float    clamp_eps;
} jolt_dsv41_engram_gate_args_t;

typedef struct jolt_dsv41_rope_args_s {
    uint32_t num_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t start_pos;
    uint32_t pos_stride;
    uint32_t inverse;
    uint32_t pad0;
} jolt_dsv41_rope_args_t;

typedef struct jolt_dsv41_sparse_attn_args_s {
    uint32_t num_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t kv_total_slots;
    uint32_t topk_width;
    float    softmax_scale;
    uint32_t pad0;
    uint32_t pad1;
} jolt_dsv41_sparse_attn_args_t;

/* ---- Canonical 40-Layer DeepSeek-V4.1-Flash Layer Role Schedule ---- */
JOLT_HD jolt_dsv41_layer_role_t jolt_dsv41_get_layer_role(uint32_t layer_id, uint32_t n_layers) {
    jolt_dsv41_layer_role_t r;
    uint32_t half_l = n_layers >> 1u;
    r.layer_id = layer_id;
    r.is_encoder = (layer_id < half_l) ? 1u : 0u;

    if (n_layers == 40u) {
        r.compress_ratio = (layer_id < 2u) ? 0u : ((layer_id < 20u) ? 2u : 1u);
        r.is_kv_source   = (layer_id == 2u || layer_id == 8u || layer_id == 14u || layer_id == 20u) ? 1u : 0u;
        r.is_index_source = (r.is_kv_source || layer_id == 24u || layer_id == 28u || layer_id == 32u || layer_id == 36u) ? 1u : 0u;
        r.is_candidate_source = (layer_id == 20u) ? 1u : 0u;
        r.uses_candidates = (layer_id > 20u && r.is_index_source) ? 1u : 0u;
        r.has_engram = (layer_id == 1u || layer_id == 14u) ? 1u : 0u;
    } else {
        /* Proportional CED schedule for arbitrary-depth verification configs */
        uint32_t swa_n = (half_l >= 4u) ? 2u : 1u;
        uint32_t enc_grp = ((half_l - swa_n) >= 6u) ? ((half_l - swa_n) / 3u) : 1u;
        uint32_t dec_grp = (half_l >= 5u) ? (half_l / 5u) : 1u;
        r.compress_ratio = (layer_id < swa_n) ? 0u : ((layer_id < half_l) ? 2u : 1u);
        r.is_kv_source = 0u;
        if (layer_id >= swa_n && layer_id < half_l && ((layer_id - swa_n) % enc_grp == 0u)) r.is_kv_source = 1u;
        if (layer_id == half_l) r.is_kv_source = 1u;
        r.is_index_source = r.is_kv_source;
        if (layer_id > half_l && ((layer_id - half_l) % dec_grp == 0u)) r.is_index_source = 1u;
        r.is_candidate_source = (layer_id == half_l) ? 1u : 0u;
        r.uses_candidates = (layer_id > half_l && r.is_index_source) ? 1u : 0u;
        r.has_engram = (layer_id == 1u || (half_l > 4u && layer_id == (half_l - 2u))) ? 1u : 0u;
    }
    return r;
}

/* ---- Portable Fast Math Helpers ---- */
JOLT_HD float jolt_dsv41_exp(float x) {
#if defined(__METAL_VERSION__)
    return exp(x);
#else
    return expf(x);
#endif
}

JOLT_HD float jolt_dsv41_log(float x) {
#if defined(__METAL_VERSION__)
    return log(x);
#else
    return logf(x);
#endif
}

JOLT_HD float jolt_dsv41_sqrt(float x) {
#if defined(__METAL_VERSION__)
    return sqrt(x);
#else
    return sqrtf(x);
#endif
}

JOLT_HD float jolt_dsv41_rsqrt(float x) {
#if defined(__METAL_VERSION__)
    return rsqrt(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

JOLT_HD float jolt_dsv41_sigmoid(float x) {
    if (x >= 0.0f) {
        float z = jolt_dsv41_exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = jolt_dsv41_exp(x);
        return z / (1.0f + z);
    }
}

/* ---- 1. Single-Pass mHC 4-Stream Sinkhorn-Knopp Operator ---- */
#if defined(__METAL_VERSION__)
template <typename MixPtr, typename ScalePtr, typename BasePtr, typename OutPtr>
JOLT_HD void jolt_dsv41_hc_split_sinkhorn_4(
    MixPtr mixes24,
    ScalePtr hc_scale3,
    BasePtr hc_base24,
    uint32_t sinkhorn_iters,
    float hc_eps,
    OutPtr out_pre4,
    OutPtr out_post4,
    OutPtr out_comb16
)
#else
JOLT_HD void jolt_dsv41_hc_split_sinkhorn_4(
    const float* mixes24,
    const float* hc_scale3,
    const float* hc_base24,
    uint32_t sinkhorn_iters,
    float hc_eps,
    float* out_pre4,
    float* out_post4,
    float* out_comb16
)
#endif
{
    float s0 = hc_scale3[0];
    float s1 = hc_scale3[1];
    float s2 = hc_scale3[2];

    for (uint32_t j = 0u; j < 4u; ++j) {
        out_pre4[j]  = jolt_dsv41_sigmoid(mixes24[j]      * s0 + hc_base24[j]) + hc_eps;
        out_post4[j] = 2.0f * jolt_dsv41_sigmoid(mixes24[j + 4u] * s1 + hc_base24[j + 4u]);
    }

    float comb[4][4];
    for (uint32_t j = 0u; j < 4u; ++j) {
        float rmax = -1e30f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t idx = 8u + j * 4u + k;
            float v = mixes24[idx] * s2 + hc_base24[idx];
            comb[j][k] = v;
            if (v > rmax) rmax = v;
        }
        float rsum = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            comb[j][k] = jolt_dsv41_exp(comb[j][k] - rmax);
            rsum += comb[j][k];
        }
        float inv_r = (rsum > 0.0f) ? (1.0f / rsum) : 0.25f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            comb[j][k] = comb[j][k] * inv_r + hc_eps;
        }
    }

    /* First column normalization */
    for (uint32_t k = 0u; k < 4u; ++k) {
        float csum = comb[0][k] + comb[1][k] + comb[2][k] + comb[3][k] + hc_eps;
        float inv_c = 1.0f / csum;
        for (uint32_t j = 0u; j < 4u; ++j) comb[j][k] *= inv_c;
    }

    /* Remaining sinkhorn_iters - 1 alternating row & column normalizations */
    uint32_t extra = (sinkhorn_iters > 1u) ? (sinkhorn_iters - 1u) : 0u;
    for (uint32_t it = 0u; it < extra; ++it) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            float rsum = comb[j][0] + comb[j][1] + comb[j][2] + comb[j][3] + hc_eps;
            float inv_r = 1.0f / rsum;
            for (uint32_t k = 0u; k < 4u; ++k) comb[j][k] *= inv_r;
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            float csum = comb[0][k] + comb[1][k] + comb[2][k] + comb[3][k] + hc_eps;
            float inv_c = 1.0f / csum;
            for (uint32_t j = 0u; j < 4u; ++j) comb[j][k] *= inv_c;
        }
    }

    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            out_comb16[j * 4u + k] = comb[j][k];
        }
    }
}

/* ---- 2. Interleaved Complex YaRN RoPE (Forward & Conjugate Inverse) ---- */
JOLT_HD void jolt_dsv41_rope_pair_inplace(
    JOLT_THREAD_PTR(float) x0,
    JOLT_THREAD_PTR(float) x1,
    float cos_a,
    float sin_a,
    uint32_t inverse
) {
    float a = *x0;
    float b = *x1;
    float s = (inverse != 0u) ? (-sin_a) : sin_a;
    *x0 = a * cos_a - b * s;
    *x1 = a * s     + b * cos_a;
}

/* ---- 3. DeepSeekMoE `sqrtsoftplus` + `noaux_tc` Biased Top-K Router & Clamped SwiGLU ---- */
JOLT_HD float jolt_dsv41_sqrtsoftplus(float x) {
    float sp = (x > 20.0f) ? x : ((x < -20.0f) ? jolt_dsv41_exp(x) : jolt_dsv41_log(1.0f + jolt_dsv41_exp(x)));
    return jolt_dsv41_sqrt((sp > 0.0f) ? sp : 0.0f);
}

#if defined(__METAL_VERSION__)
template <typename LogitPtr, typename BiasPtr, typename IdxOutPtr, typename WOutPtr>
JOLT_HD void jolt_dsv41_moe_route_token(
    LogitPtr logits,
    BiasPtr bias,
    uint32_t n_experts,
    uint32_t top_k,
    float gate_temp,
    float route_scale,
    uint32_t norm_topk_prob,
    IdxOutPtr out_indices,
    WOutPtr out_weights
)
#else
JOLT_HD void jolt_dsv41_moe_route_token(
    const float* logits,
    const float* bias,
    uint32_t n_experts,
    uint32_t top_k,
    float gate_temp,
    float route_scale,
    uint32_t norm_topk_prob,
    uint32_t* out_indices,
    float* out_weights
)
#endif
{
    uint32_t k_eff = (top_k < JOLT_DSV41_MAX_TOPK_EXP) ? top_k : JOLT_DSV41_MAX_TOPK_EXP;
    if (k_eff > n_experts) k_eff = n_experts;

    float best_sel[JOLT_DSV41_MAX_TOPK_EXP];
    float best_raw[JOLT_DSV41_MAX_TOPK_EXP];
    uint32_t best_idx[JOLT_DSV41_MAX_TOPK_EXP];
    for (uint32_t k = 0u; k < k_eff; ++k) {
        best_sel[k] = -1e30f;
        best_raw[k] = 0.0f;
        best_idx[k] = 0u;
    }

    float inv_t = (gate_temp > 1e-6f) ? (1.0f / gate_temp) : 1.0f;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        float raw = jolt_dsv41_sqrtsoftplus(logits[e] * inv_t);
        float sel = raw + bias[e];
        if (sel > best_sel[k_eff - 1u]) {
            uint32_t pos = k_eff - 1u;
            while (pos > 0u && sel > best_sel[pos - 1u]) {
                best_sel[pos] = best_sel[pos - 1u];
                best_raw[pos] = best_raw[pos - 1u];
                best_idx[pos] = best_idx[pos - 1u];
                --pos;
            }
            best_sel[pos] = sel;
            best_raw[pos] = raw;
            best_idx[pos] = e;
        }
    }

    float wsum = 0.0f;
    for (uint32_t k = 0u; k < k_eff; ++k) wsum += best_raw[k];
    float scale = (norm_topk_prob != 0u && k_eff > 1u)
        ? (route_scale / (wsum + 1e-20f))
        : route_scale;

    for (uint32_t k = 0u; k < k_eff; ++k) {
        out_indices[k] = best_idx[k];
        out_weights[k] = best_raw[k] * scale;
    }
}

JOLT_HD float jolt_dsv41_clamped_swiglu(float gate_val, float up_val, float swiglu_limit, float weight_scale) {
    float g = gate_val;
    float u = up_val;
    if (swiglu_limit > 0.0f) {
        if (g > swiglu_limit)  g = swiglu_limit;   /* gate clamped ONLY from above! */
        if (u > swiglu_limit)  u = swiglu_limit;   /* up clamped on BOTH sides!     */
        if (u < -swiglu_limit) u = -swiglu_limit;
    }
    float silu_g = g * jolt_dsv41_sigmoid(g);
    return (silu_g * u) * weight_scale;
}

/* ---- 4. Engram Per-Stream Signed-Sqrt Sigmoid Gate ---- */
JOLT_HD float jolt_dsv41_engram_gate_from_stats(
    float dot_sum,
    float h_sq_sum,
    float k_sq_sum,
    uint32_t dim,
    float norm_eps,
    float clamp_eps
) {
    float inv_d = 1.0f / (float)dim;
    float rstd  = jolt_dsv41_rsqrt(h_sq_sum * inv_d + norm_eps) *
                  jolt_dsv41_rsqrt(k_sq_sum * inv_d + norm_eps);
    float dot   = dot_sum * rstd * jolt_dsv41_sqrt(inv_d);
    float adot  = jolt_fabs(dot);
    if (adot < clamp_eps) adot = clamp_eps;
    float ssqrt = (dot < 0.0f) ? (-jolt_dsv41_sqrt(adot)) : jolt_dsv41_sqrt(adot);
    return jolt_dsv41_sigmoid(ssqrt);
}

/* ---- 5. In-Place Training-Matched Block Quantization Simulators ---- */
#if defined(__METAL_VERSION__)
template <typename VecPtr>
JOLT_HD void jolt_dsv41_act_quant_fp8_ue8m0_block(VecPtr x, uint32_t block_len)
#else
JOLT_HD void jolt_dsv41_act_quant_fp8_ue8m0_block(float* x, uint32_t block_len)
#endif
{
    float amax = 1e-4f;
    for (uint32_t i = 0u; i < block_len; ++i) {
        float av = jolt_fabs(x[i]);
        if (av > amax) amax = av;
    }
    uint8_t sc = jolt_amax_to_ue8m0(amax, 1.0f / 448.0f);
    float s = jolt_ue8m0_to_f32(sc);
    float inv_s = 1.0f / s;
    for (uint32_t i = 0u; i < block_len; ++i) {
        uint8_t q8 = jolt_f32_to_fp8_e4m3(x[i] * inv_s);
        float rec  = jolt_fp8_e4m3_to_f32(q8) * s;
        x[i] = jolt_u2f((uint32_t)jolt_f32_to_bf16_bits(rec) << 16u);
    }
}

#if defined(__METAL_VERSION__)
template <typename VecPtr>
JOLT_HD void jolt_dsv41_act_quant_fp4_block(VecPtr x, uint32_t block_len, uint32_t use_e4m3_scale)
#else
JOLT_HD void jolt_dsv41_act_quant_fp4_block(float* x, uint32_t block_len, uint32_t use_e4m3_scale)
#endif
{
    const float lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float min_amax = (use_e4m3_scale != 0u) ? (6.0f * 0.001953125f) : 7.053e-38f;
    float amax = min_amax;
    for (uint32_t i = 0u; i < block_len; ++i) {
        float av = jolt_fabs(x[i]);
        if (av > amax) amax = av;
    }
    float s = 1.0f;
    if (use_e4m3_scale != 0u) {
        uint8_t sc8 = jolt_f32_to_fp8_e4m3(amax / 6.0f);
        s = jolt_fp8_e4m3_to_f32(sc8);
        if (!(s > 0.0f)) s = 0.001953125f;
    } else {
        uint8_t scu = jolt_amax_to_ue8m0(amax, 1.0f / 6.0f);
        s = jolt_ue8m0_to_f32(scu);
    }
    float inv_s = 1.0f / s;
    for (uint32_t i = 0u; i < block_len; ++i) {
        uint8_t nib = jolt_f32_to_fp4_e2m1(x[i] * inv_s);
        float mag   = lut[nib & 0x7u];
        float rec   = ((nib & 0x8u) ? (-mag) : mag) * s;
        x[i] = jolt_u2f((uint32_t)jolt_f32_to_bf16_bits(rec) << 16u);
    }
}

/* ============================================================================
 * Host / C++17 Complete 40-Layer DeepSeek-V4.1-Flash Graph & Prime Engram Engine
 * ============================================================================ */
#if defined(__cplusplus) && !defined(__METAL_VERSION__)

#include <algorithm>
#include <cmath>
#include <vector>

namespace jolt_dsv41 {

inline bool is_prime_u64(uint64_t n) {
    if (n < 2ull) return false;
    if ((n % 2ull) == 0ull) return n == 2ull;
    if ((n % 3ull) == 0ull) return n == 3ull;
    for (uint64_t d = 5ull; d * d <= n; d += 6ull) {
        if ((n % d) == 0ull || (n % (d + 2ull)) == 0ull) return false;
    }
    return true;
}

struct EngramPrimeLayout {
    uint32_t max_ngram_size = 4u;
    uint32_t n_heads        = 8u;
    uint32_t head_dim       = 256u;
    uint32_t n_hash_cols    = 24u;
    std::vector<uint32_t> layer_ids;
    std::vector<uint64_t> num_embeddings;          /* [n_engram_layers] */
    std::vector<std::vector<uint64_t>> primes;     /* [n_engram_layers][24] */
    std::vector<std::vector<uint64_t>> offsets;    /* [n_engram_layers][24] */
    std::vector<std::vector<uint64_t>> multipliers;/* [n_engram_layers][max_ngram_size] */
    uint64_t pad_compressed_id = 2ull;

    static EngramPrimeLayout build(
        const std::vector<uint32_t>& lids,
        uint32_t max_ngram,
        uint32_t heads,
        uint32_t hdim,
        uint64_t base_vocab_bucket,
        uint64_t compressed_vocab_size,
        uint64_t pad_id = 2ull
    ) {
        EngramPrimeLayout out;
        out.max_ngram_size    = max_ngram;
        out.n_heads           = heads;
        out.head_dim          = hdim;
        out.n_hash_cols       = (max_ngram - 1u) * heads;
        out.layer_ids         = lids;
        out.pad_compressed_id = pad_id;

        std::vector<uint64_t> seen;
        for (size_t li = 0; li < lids.size(); ++li) {
            std::vector<uint64_t> l_primes;
            std::vector<uint64_t> l_offsets;
            uint64_t running_off = 0ull;
            for (uint32_t ng = 0u; ng + 1u < max_ngram; ++ng) {
                uint64_t cur = (base_vocab_bucket > 0ull) ? (base_vocab_bucket - 1ull) : 1ull;
                for (uint32_t h = 0u; h < heads; ++h) {
                    uint64_t cand = cur + 1ull;
                    while (true) {
                        bool dup = false;
                        for (size_t s = 0; s < seen.size(); ++s) {
                            if (seen[s] == cand) { dup = true; break; }
                        }
                        if (!dup && is_prime_u64(cand)) break;
                        ++cand;
                    }
                    seen.push_back(cand);
                    cur = cand;
                    l_offsets.push_back(running_off);
                    l_primes.push_back(cand);
                    running_off += cand;
                }
            }
            out.primes.push_back(l_primes);
            out.offsets.push_back(l_offsets);
            out.num_embeddings.push_back(running_off);

            /* Deterministic odd int64-safe multipliers per (layer_id, shift) */
            uint64_t bound = (compressed_vocab_size > 0ull)
                ? ((0x7FFFFFFFFFFFFFFFull / compressed_vocab_size) / 2ull)
                : 1000000ull;
            if (bound < 1ull) bound = 1ull;
            uint64_t seed = 10007ull * static_cast<uint64_t>(lids[li]);
            std::vector<uint64_t> mults(max_ngram);
            for (uint32_t s = 0u; s < max_ngram; ++s) {
                seed += 0x9E3779B97F4A7C15ull;
                uint64_t z = seed;
                z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
                z = z ^ (z >> 31u);
                mults[s] = ((z % bound) * 2ull) + 1ull;
            }
            out.multipliers.push_back(mults);
        }
        return out;
    }

    /* Compute [n_hash_cols] prime-bucket row IDs for token at `pos` from `compressed_cache[0..pos]` */
    void hash_position(
        size_t engram_layer_idx,
        const int64_t* compressed_cache,
        uint32_t pos,
        uint64_t* out_hash_ids
    ) const {
        uint64_t toks[8];
        bool blocked = false;
        for (uint32_t shift = 0u; shift < max_ngram_size; ++shift) {
            if (pos < shift) {
                blocked = true;
            }
            int64_t src = (!blocked) ? compressed_cache[pos - shift] : -1;
            if (src < 0) blocked = true;
            toks[shift] = blocked ? pad_compressed_id : static_cast<uint64_t>(src);
        }
        const std::vector<uint64_t>& mult = multipliers[engram_layer_idx];
        const std::vector<uint64_t>& prm  = primes[engram_layer_idx];
        const std::vector<uint64_t>& off  = offsets[engram_layer_idx];

        uint64_t rolling = toks[0] * mult[0];
        uint32_t col = 0u;
        for (uint32_t i = 1u; i < max_ngram_size; ++i) {
            rolling ^= (toks[i] * mult[i]);
            for (uint32_t h = 0u; h < n_heads; ++h) {
                out_hash_ids[col] = (rolling % prm[col]) + off[col];
                ++col;
            }
        }
    }
};

/* YaRN Rotary Table Builder matching `precompute_freqs_cis` in `inference/model.py` */
inline void build_yarn_cos_sin_table(
    uint32_t rope_dim,
    uint32_t max_seq,
    uint32_t original_seq_len,
    float base_theta,
    float factor,
    float beta_fast,
    float beta_slow,
    std::vector<float>& out_cos,
    std::vector<float>& out_sin
) {
    uint32_t half_d = rope_dim >> 1u;
    std::vector<float> freqs(half_d);
    for (uint32_t i = 0u; i < half_d; ++i) {
        freqs[i] = 1.0f / std::pow(base_theta, static_cast<float>(2u * i) / static_cast<float>(rope_dim));
    }
    if (original_seq_len > 0u) {
        const double two_pi = 6.28318530717958647692;
        auto corr_dim = [&](double rot) -> double {
            return static_cast<double>(rope_dim) *
                   std::log(static_cast<double>(original_seq_len) / (rot * two_pi)) /
                   (2.0 * std::log(static_cast<double>(base_theta)));
        };
        double low  = std::max(std::floor(corr_dim(beta_fast)), 0.0);
        double high = std::min(std::ceil(corr_dim(beta_slow)), static_cast<double>(rope_dim - 1u));
        double span = std::max(high - low, 1e-3);
        for (uint32_t i = 0u; i < half_d; ++i) {
            double ramp = std::min(1.0, std::max(0.0, (static_cast<double>(i) - low) / span));
            double smooth = 1.0 - ramp;
            freqs[i] = static_cast<float>(
                (static_cast<double>(freqs[i]) / static_cast<double>(factor)) * (1.0 - smooth) +
                static_cast<double>(freqs[i]) * smooth
            );
        }
    }
    out_cos.resize(static_cast<size_t>(max_seq) * half_d);
    out_sin.resize(static_cast<size_t>(max_seq) * half_d);
    for (uint32_t p = 0u; p < max_seq; ++p) {
        for (uint32_t i = 0u; i < half_d; ++i) {
            float ang = static_cast<float>(p) * freqs[i];
            out_cos[static_cast<size_t>(p) * half_d + i] = std::cos(ang);
            out_sin[static_cast<size_t>(p) * half_d + i] = std::sin(ang);
        }
    }
}

/* Hierarchical Level-1 Candidate Block Selector (`select_candidate_blocks`) */
inline void select_candidate_blocks_host(
    const float* scores,
    uint32_t width,
    uint32_t compress_len,
    uint32_t topk_blocks,
    uint32_t block_size,
    std::vector<uint8_t>& out_mask
) {
    out_mask.assign(width, 0u);
    if (width == 0u || compress_len == 0u || block_size == 0u) return;
    uint32_t num_blocks = (width + block_size - 1u) / block_size;
    uint32_t last_blk   = (compress_len - 1u) / block_size;

    struct BlkSc { float sc; uint32_t bid; };
    std::vector<BlkSc> bscores(num_blocks);
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        if (b == last_blk) {
            bscores[b] = BlkSc{ 1e30f, b }; /* Pin newest partially-filled block */
            continue;
        }
        float mx = -1e30f;
        uint32_t hi = std::min<uint32_t>(width, (b + 1u) * block_size);
        for (uint32_t i = b * block_size; i < hi; ++i) {
            if (i < compress_len && scores[i] > mx) mx = scores[i];
        }
        bscores[b] = BlkSc{ mx, b };
    }
    uint32_t keep_n = std::min<uint32_t>(topk_blocks, num_blocks);
    std::partial_sort(bscores.begin(), bscores.begin() + keep_n, bscores.end(),
                      [](const BlkSc& a, const BlkSc& b) { return a.sc > b.sc; });
    for (uint32_t k = 0u; k < keep_n; ++k) {
        if (bscores[k].sc <= -1e29f) continue;
        uint32_t lo = bscores[k].bid * block_size;
        uint32_t hi = std::min<uint32_t>(width, lo + block_size);
        for (uint32_t i = lo; i < hi; ++i) out_mask[i] = 1u;
    }
}

} // namespace jolt_dsv41

#endif /* __cplusplus && !__METAL_VERSION__ */

#endif /* JOLT_DSV41_OPERATORS_H */
