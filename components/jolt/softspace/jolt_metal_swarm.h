// jolt_metal_swarm.h — Apple Silicon Metal Cold Shared KV + Hot Arena KV
// 40-Byte Capsule Swarm, On-Chip Associative Chunked Nucleus-Gumbel-Max Sampler,
// and MPSMatrixMultiplication 3-Tier Merlin Elimination Funnel.

#ifndef JOLT_METAL_SWARM_H
#define JOLT_METAL_SWARM_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "jolt_softspace_abi.h"

struct alignas(16) SwarmN2Delta32Host {
    uint64_t xor_lo;
    uint64_t xor_hi;
    uint32_t pid;
    uint32_t next_idx;
    uint32_t agent_id;
    uint32_t clock_step;
};
static_assert(sizeof(SwarmN2Delta32Host) == 32, "SwarmN2Delta32Host must be 32 bytes");

static const char* kSwarmKernelsMsl = R"MSL(
struct GpuSampleArgsMsl {
    uint  vocab_size;
    uint  num_stops;
    float rep_penalty;
};

struct FwhtFp16ArgsMsl {
    uint B;
    uint cols;
    uint weight_mode;
    uint pad0;
};

struct TileDecodeFp16ArgsMsl {
    uint w_local_pid;
    uint w_global_pid;
    uint b_local_pid;
    uint b_global_pid;
    uint row_off;
    uint tile_rows;
    uint cols;
    uint weight_mode;
};

struct AddBiasArgsMsl {
    uint B;
    uint rows;
};

struct HsRopeKvArgsMsl {
    uint layer_idx;
    uint B;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint num_layers;
    uint cold_max_seq;
    uint arena_max_seq;
};

struct HsAttnArgsMsl {
    uint  layer_idx;
    uint  B;
    uint  q_heads;
    uint  kv_heads;
    uint  head_dim;
    uint  num_layers;
    uint  cold_max_seq;
    uint  arena_max_seq;
    float scale;
};

struct HsSampleChunkArgsMsl {
    uint  B;
    uint  chunk_v;
    uint  vocab_off;
    uint  is_first;
    uint  step_idx;
    float rep_penalty;
};

struct HsSampleFinalArgsMsl {
    uint B;
    uint step_col;
    uint max_cols;
    uint n_stops;
};

// Exact 40-byte on-chip mirror of JoltStateCapsule40 (jolt_softspace_abi.h)
struct JoltStateCapsule40Msl {
    ulong  trajectory_hash64;
    uint   agent_id;
    ushort cold_slot;
    ushort tier;
    uint   pos;
    ushort gen_count;
    ushort stopped;
    uint   last_tok;
    float  cum_logprob;
    float  confidence;
    uint   overlay_head;
};

kernel void kernel_gpu_sample_batch(
    device const float*       logits        [[buffer(0)]],
    device const float*       temps         [[buffer(1)]],
    device ulong*             rng_states    [[buffer(2)]],
    device const uint*        recent_toks   [[buffer(3)]],
    device const uint*        recent_counts [[buffer(4)]],
    device const uint*        stop_toks     [[buffer(5)]],
    device uint*              out_tok       [[buffer(6)]],
    device float*             out_logprob   [[buffer(7)]],
    device uint*              out_stopped   [[buffer(8)]],
    constant GpuSampleArgsMsl& sa           [[buffer(9)]],
    uint                      tid           [[thread_index_in_threadgroup]],
    uint                      lane          [[thread_index_in_simdgroup]],
    uint                      simd_id       [[simdgroup_index_in_threadgroup]],
    uint                      b             [[threadgroup_position_in_grid]]
) {
    threadgroup uint  s_recent[64];
    threadgroup float s_max[8];
    threadgroup float s_sum[8];
    threadgroup float s_bsc[8];
    threadgroup uint  s_bid[8];
    threadgroup float s_blv[8];

    uint rcnt = min(64u, recent_counts[b]);
    if (tid < rcnt) s_recent[tid] = recent_toks[b * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* lrow = logits + ulong(b) * ulong(sa.vocab_size);
    float temp = temps[b];
    ulong seed = rng_states[b];

    float lmax = -1e30f;
    for (uint v = tid; v < sa.vocab_size; v += 256u) {
        float lv = lrow[v];
        if (sa.rep_penalty > 1.001f && rcnt > 0u) {
            for (uint r = 0u; r < rcnt; ++r) {
                if (s_recent[r] == v) {
                    lv = (lv > 0.0f) ? (lv / sa.rep_penalty) : (lv * sa.rep_penalty);
                    break;
                }
            }
        }
        lmax = fmax(lmax, lv);
    }
    float wmax = simd_max(lmax);
    if (lane == 0u) s_max[simd_id] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float m = (lane < 8u) ? s_max[lane] : -1e30f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_max[0];

    float sum_e = 0.0f;
    float best_sc = -1e30f;
    uint  best_id = 0u;
    float best_lv = gmax;
    float min_p_cut = (temp > 1e-4f) ? (gmax - 5.5f * temp) : (gmax - 1e20f);
    float inv_t = (temp > 1e-4f) ? (1.0f / temp) : 1.0f;

    for (uint v = tid; v < sa.vocab_size; v += 256u) {
        float lv = lrow[v];
        if (sa.rep_penalty > 1.001f && rcnt > 0u) {
            for (uint r = 0u; r < rcnt; ++r) {
                if (s_recent[r] == v) {
                    lv = (lv > 0.0f) ? (lv / sa.rep_penalty) : (lv * sa.rep_penalty);
                    break;
                }
            }
        }
        sum_e += exp(lv - gmax);
        float sc = -1e30f;
        if (temp <= 1e-4f) {
            sc = lv;
        } else if (lv >= min_p_cut) {
            ulong z = seed ^ (ulong(v) * 0x9e3779b97f4a7c15ul);
            z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ul;
            z = (z ^ (z >> 27u)) * 0x94d049bb133111ebul;
            z = z ^ (z >> 31u);
            float u = clamp(float((z >> 40u) + 1ul) * (1.0f / 16777218.0f), 1e-7f, 1.0f - 1e-7f);
            sc = (lv - gmax) * inv_t - log(-log(u));
        }
        if (sc > best_sc) { best_sc = sc; best_id = v; best_lv = lv; }
    }

    float wsum = simd_sum(sum_e);
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float osc = simd_shuffle_xor(best_sc, off);
        uint  oid = simd_shuffle_xor(best_id, off);
        float olv = simd_shuffle_xor(best_lv, off);
        if (osc > best_sc) { best_sc = osc; best_id = oid; best_lv = olv; }
    }
    if (lane == 0u) {
        s_sum[simd_id] = wsum;
        s_bsc[simd_id] = best_sc;
        s_bid[simd_id] = best_id;
        s_blv[simd_id] = best_lv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot_se = 0.0f, f_sc = -1e30f, f_lv = gmax;
        uint f_id = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            tot_se += s_sum[w];
            if (s_bsc[w] > f_sc) { f_sc = s_bsc[w]; f_id = s_bid[w]; f_lv = s_blv[w]; }
        }
        out_tok[b]     = f_id;
        out_logprob[b] = (f_lv - gmax) - log(fmax(tot_se, 1e-20f));
        uint is_stop = 0u;
        for (uint s = 0u; s < sa.num_stops; ++s) {
            if (stop_toks[s] == f_id) { is_stop = 1u; break; }
        }
        out_stopped[b] = is_stop;
        ulong ns = seed;
        ns ^= ns >> 12u; ns ^= ns << 25u; ns ^= ns >> 27u;
        rng_states[b] = ns * 2685821657736338717ul;
    }
}

kernel void kernel_ocpi_fwht_to_fp16(
    device const float*       x_in       [[buffer(0)]],
    device half*              x_fp16_out [[buffer(1)]],
    constant FwhtFp16ArgsMsl& cfg        [[buffer(2)]],
    uint                      lane       [[thread_index_in_simdgroup]],
    uint                      simd_id    [[simdgroup_index_in_threadgroup]],
    uint2                     tg_id      [[threadgroup_position_in_grid]]
) {
    uint gpr = cfg.cols >> 5u;
    uint g   = tg_id.x * 8u + simd_id;
    uint b   = tg_id.y;
    if (b >= cfg.B || g >= gpr) return;

    ulong idx = ulong(b) * ulong(cfg.cols) + ulong(g * 32u + lane);
    float xv = x_in[idx];
    if (cfg.weight_mode == 0u) {
        uint smask = ocpi_sign_mask32(g);
        float sgn = (((smask >> lane) & 1u) != 0u) ? -1.0f : 1.0f;
        xv = fwht32_simd(xv * sgn, lane);
    }
    x_fp16_out[idx] = half(xv);
}

kernel void kernel_pass_h_decode_tile_fp16(
    device const SoftspaceParticle* particles    [[buffer(0)]],
    device const SoftspaceParticle* bias_part    [[buffer(1)]],
    constant PassHConsts&           ph           [[buffer(2)]],
    constant ChebEntryH*            tab_psi      [[buffer(3)]],
    device half*                    w_fp16_out   [[buffer(4)]],
    device float*                   bias_f32_out [[buffer(5)]],
    constant TileDecodeFp16ArgsMsl& td           [[buffer(6)]],
    uint                            tid          [[thread_index_in_threadgroup]],
    uint                            lane         [[thread_index_in_simdgroup]],
    uint                            simd_id      [[simdgroup_index_in_threadgroup]],
    uint                            tg_id        [[threadgroup_position_in_grid]]
) {
    threadgroup ChebEntryH s_psi[1024];
    for (uint i = tid; i < 1024u; i += 256u) s_psi[i] = tab_psi[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_row = tg_id * 8u + simd_id;
    if (local_row >= td.tile_rows) return;
    uint row = td.row_off + local_row;
    uint gpr = td.cols >> 5u;
    device half* dst_row = w_fp16_out + ulong(local_row) * ulong(td.cols);

    if (td.weight_mode == 0u) {
        uint row_lp = td.w_local_pid  + row * gpr * 4u;
        uint row_gp = td.w_global_pid + row * gpr * 4u;
        uint quad_idx = lane >> 2u;
        uint sub      = lane & 3u;

        for (uint g_base = 0u; g_base < gpr; g_base += 8u) {
            uint g = g_base + quad_idx;
            uint s_part = 0u;
            uint t_part = 0u;
            ulong b56 = 0ul;
            bool valid = (g < gpr);
            if (valid) {
                uint tr = 0u;
                b56 = decode_particle_56b_trit_any(particles[row_lp + g * 4u + sub], row_gp + g * 4u + sub, 1u, ph, s_psi, tr);
                if (sub == 0u)      { s_part = uint((b56 >> 54ul) & 3ul); t_part = tr; }
                else if (sub == 1u) { s_part = uint((b56 >> 54ul) & 3ul) << 2u; t_part = tr * 3u; }
                else if (sub == 2u) { s_part = uint((b56 >> 54ul) & 3ul) << 4u; t_part = tr * 9u; }
                else                { s_part = uint((b56 >> 30ul) & 0x3FFFFFFul) << 6u; t_part = tr * 27u; }
            }
            s_part |= simd_shuffle_xor(s_part, 1u);
            s_part |= simd_shuffle_xor(s_part, 2u);
            t_part += simd_shuffle_xor(t_part, 1u);
            t_part += simd_shuffle_xor(t_part, 2u);
            float d = as_type<float>(s_part);
            if (valid) {
                uint n_m = (sub < 3u) ? 9u : 5u;
                uint off_m = sub * 9u;
                uint col_base = g * 32u + off_m;
                for (uint i = 0u; i < n_m; ++i) {
                    float wv = float(int((b56 >> (6u * i)) & 63ul) - 32) * d;
                    if (t_part < 64u && (t_part >> 1u) == (off_m + i)) {
                        wv += (((t_part & 1u) != 0u) ? 0.33333334f : -0.33333334f) * d;
                    }
                    dst_row[col_base + i] = half(wv);
                }
            }
        }
    } else {
        uint row_lp = td.w_local_pid  + row * gpr * 12u;
        uint row_gp = td.w_global_pid + row * gpr * 12u;
        uint g_pair = lane / 12u;
        uint p_in_g = lane % 12u;
        uint sub3   = p_in_g % 3u;
        uint oct    = p_in_g / 3u;
        uint nw     = (sub3 < 2u) ? 3u : 2u;

        for (uint g_base = 0u; g_base < gpr; g_base += 2u) {
            uint g = g_base + g_pair;
            if (g_pair < 2u && g < gpr) {
                uint tr = 0u;
                ulong b56 = decode_particle_56b_trit_any(particles[row_lp + g * 12u + p_in_g], row_gp + g * 12u + p_in_g, 1u, ph, s_psi, tr);
                uint w_off = g * 32u + oct * 8u + sub3 * 3u;
                for (uint i = 0u; i < nw; ++i) {
                    ushort u16 = ushort((b56 >> (16u * i)) & 0xFFFFul);
                    dst_row[w_off + i] = half(as_type<float>(uint(u16) << 16u));
                }
            }
        }
    }
    if (lane == 0u && td.b_local_pid != NO_PID) {
        bias_f32_out[local_row] = decode_ph32_float_any(bias_part, td.b_local_pid + row, td.b_global_pid + row, ph, s_psi);
    }
}

kernel void kernel_add_row_bias(
    device float*            y    [[buffer(0)]],
    device const float*      bias [[buffer(1)]],
    constant AddBiasArgsMsl& ab   [[buffer(2)]],
    uint                     gid  [[thread_position_in_grid]]
) {
    uint tot = ab.B * ab.rows;
    if (gid >= tot) return;
    y[gid] += bias[gid % ab.rows];
}

kernel void kernel_hs_rope_kv(
    device float*                       q         [[buffer(0)]],
    device const float*                 k         [[buffer(1)]],
    device const float*                 v         [[buffer(2)]],
    device half*                        arena_k   [[buffer(3)]],
    device half*                        arena_v   [[buffer(4)]],
    device const JoltStateCapsule40Msl* caps      [[buffer(5)]],
    device const uint*                  cold_lens [[buffer(6)]],
    constant float*                     inv_freq  [[buffer(7)]],
    constant HsRopeKvArgsMsl&           ra        [[buffer(8)]],
    uint                                gid       [[thread_position_in_grid]]
) {
    uint half_d  = ra.head_dim >> 1u;
    uint q_pairs = ra.B * ra.q_heads * half_d;
    uint k_pairs = ra.B * ra.kv_heads * half_d;

    if (gid < q_pairs) {
        uint b   = gid / (ra.q_heads * half_d);
        uint rem = gid % (ra.q_heads * half_d);
        uint h   = rem / half_d;
        uint i   = rem % half_d;
        float ang = float(caps[b].pos) * inv_freq[i];
        float cs = cos(ang), sn = sin(ang);
        ulong base = (ulong(b) * ra.q_heads + h) * ra.head_dim;
        float x0 = q[base + i];
        float x1 = q[base + half_d + i];
        q[base + i]          = x0 * cs - x1 * sn;
        q[base + half_d + i] = x1 * cs + x0 * sn;
        return;
    }

    uint kgid = gid - q_pairs;
    if (kgid < k_pairs) {
        uint b    = kgid / (ra.kv_heads * half_d);
        uint rem  = kgid % (ra.kv_heads * half_d);
        uint hk   = rem / half_d;
        uint i    = rem % half_d;
        uint pos  = caps[b].pos;
        uint cid  = uint(caps[b].cold_slot);
        uint slen = cold_lens[cid];
        uint ppos = (pos >= slen) ? (pos - slen) : 0u;
        if (ppos >= ra.arena_max_seq) ppos = ra.arena_max_seq - 1u;

        float ang = float(pos) * inv_freq[i];
        float cs = cos(ang), sn = sin(ang);
        uint kv_dim = ra.kv_heads * ra.head_dim;
        ulong src_base = (ulong(b) * ra.kv_heads + hk) * ra.head_dim;
        ulong slot_stride = ulong(ra.num_layers) * ulong(ra.arena_max_seq) * ulong(kv_dim);
        ulong dst_base = ulong(b) * slot_stride
                       + (ulong(ra.layer_idx) * ulong(ra.arena_max_seq) + ulong(ppos)) * ulong(kv_dim)
                       + ulong(hk * ra.head_dim);

        float k0 = k[src_base + i];
        float k1 = k[src_base + half_d + i];
        arena_k[dst_base + i]          = half(k0 * cs - k1 * sn);
        arena_k[dst_base + half_d + i] = half(k1 * cs + k0 * sn);
        arena_v[dst_base + i]          = half(v[src_base + i]);
        arena_v[dst_base + half_d + i] = half(v[src_base + half_d + i]);
    }
}

kernel void kernel_hs_gqa_attn(
    device const float*                 q         [[buffer(0)]],
    device const half*                  cold_k    [[buffer(1)]],
    device const half*                  cold_v    [[buffer(2)]],
    device const half*                  arena_k   [[buffer(3)]],
    device const half*                  arena_v   [[buffer(4)]],
    device const JoltStateCapsule40Msl* caps      [[buffer(5)]],
    device const uint*                  cold_lens [[buffer(6)]],
    device float*                       att_out   [[buffer(7)]],
    constant HsAttnArgsMsl&             aa        [[buffer(8)]],
    uint                                lane      [[thread_index_in_simdgroup]],
    uint                                simd_id   [[simdgroup_index_in_threadgroup]],
    uint                                tg_id     [[threadgroup_position_in_grid]]
) {
    uint wid = tg_id * 8u + simd_id;
    uint total_qh = aa.B * aa.q_heads;
    if (wid >= total_qh) return;

    uint b      = wid / aa.q_heads;
    uint h      = wid % aa.q_heads;
    uint kv_h   = h / (aa.q_heads / aa.kv_heads);
    uint max_t  = caps[b].pos;
    uint cid    = uint(caps[b].cold_slot);
    uint s_len  = cold_lens[cid];
    uint kv_dim = aa.kv_heads * aa.head_dim;

    ulong cold_slot_stride  = ulong(aa.num_layers) * ulong(aa.cold_max_seq)  * ulong(kv_dim);
    ulong arena_slot_stride = ulong(aa.num_layers) * ulong(aa.arena_max_seq) * ulong(kv_dim);
    device const half* k_sh   = cold_k  + ulong(cid) * cold_slot_stride;
    device const half* v_sh   = cold_v  + ulong(cid) * cold_slot_stride;
    device const half* k_priv = arena_k + ulong(b)   * arena_slot_stride;
    device const half* v_priv = arena_v + ulong(b)   * arena_slot_stride;

    float q_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    device const float* qb = q + (ulong(b) * aa.q_heads + h) * aa.head_dim;
    for (uint k = 0u; k < 8u; ++k) {
        uint d = lane + 32u * k;
        if (d < aa.head_dim) q_r[k] = qb[d] * aa.scale;
    }

    float m = -1e30f;
    float l_sum = 0.0f;
    ulong cold_lbase = ulong(aa.layer_idx) * ulong(aa.cold_max_seq)  * ulong(kv_dim) + ulong(kv_h * aa.head_dim);
    ulong priv_lbase = ulong(aa.layer_idx) * ulong(aa.arena_max_seq) * ulong(kv_dim) + ulong(kv_h * aa.head_dim);

    for (uint t = 0u; t <= max_t; ++t) {
        device const half* kt;
        device const half* vt;
        if (t < s_len) {
            ulong off = cold_lbase + ulong(t) * ulong(kv_dim);
            kt = k_sh + off; vt = v_sh + off;
        } else {
            uint pt = min(aa.arena_max_seq - 1u, t - s_len);
            ulong off = priv_lbase + ulong(pt) * ulong(kv_dim);
            kt = k_priv + off; vt = v_priv + off;
        }
        float part = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint d = lane + 32u * k;
            if (d < aa.head_dim) part = fma(q_r[k], float(kt[d]), part);
        }
        float score = simd_sum(part);
        float m_new = fmax(m, score);
        float alpha = exp(m - m_new);
        float beta  = exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        for (uint k = 0u; k < 8u; ++k) {
            uint d = lane + 32u * k;
            if (d < aa.head_dim) o_r[k] = fma(o_r[k], alpha, beta * float(vt[d]));
        }
        m = m_new;
    }

    float inv_l = 1.0f / fmax(l_sum, 1e-20f);
    device float* ob = att_out + (ulong(b) * aa.q_heads + h) * aa.head_dim;
    for (uint k = 0u; k < 8u; ++k) {
        uint d = lane + 32u * k;
        if (d < aa.head_dim) ob[d] = o_r[k] * inv_l;
    }
}

kernel void kernel_hs_sample_chunk(
    device const float*                 chunk_logits [[buffer(0)]],
    device const float*                 temps        [[buffer(1)]],
    device const ulong*                 seeds        [[buffer(2)]],
    device const JoltStateCapsule40Msl* caps         [[buffer(3)]],
    device const uint*                  recent_toks  [[buffer(4)]],
    device const uint*                  recent_cnt   [[buffer(5)]],
    device float*                       ag_max_m     [[buffer(6)]],
    device float*                       ag_sum_e     [[buffer(7)]],
    device float*                       ag_best_g    [[buffer(8)]],
    device float*                       ag_best_l    [[buffer(9)]],
    device uint*                        ag_best_id   [[buffer(10)]],
    constant HsSampleChunkArgsMsl&      sc           [[buffer(11)]],
    uint                                tid          [[thread_index_in_threadgroup]],
    uint                                b            [[threadgroup_position_in_grid]]
) {
    if (b >= sc.B || caps[b].stopped != 0u) return;

    threadgroup uint  s_rec[64];
    threadgroup float s_f[256];
    threadgroup float s_l[256];
    threadgroup uint  s_id[256];

    uint rcnt = min(64u, recent_cnt[b]);
    if (tid < rcnt) s_rec[tid] = recent_toks[b * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* row = chunk_logits + ulong(b) * ulong(sc.chunk_v);
    bool use_rep = (sc.rep_penalty > 1.001f && rcnt > 0u);

    float tmax = -1e30f;
    for (uint v = tid; v < sc.chunk_v; v += 256u) {
        float lv = row[v];
        if (use_rep) {
            uint gv = sc.vocab_off + v;
            for (uint r = 0u; r < rcnt; ++r) {
                if (s_rec[r] == gv) { lv = (lv > 0.0f) ? (lv / sc.rep_penalty) : (lv * sc.rep_penalty); break; }
            }
        }
        if (lv > tmax) tmax = lv;
    }
    s_f[tid] = tmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && s_f[tid + s] > s_f[tid]) s_f[tid] = s_f[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float cmax = s_f[0];

    float temp = temps[b];
    bool greedy = (temp <= 1e-4f);
    float inv_t = greedy ? 1.0f : (1.0f / temp);
    float nuc_cut = cmax - 7.5f;
    ulong seed = seeds[b] ^ (ulong(sc.step_idx) * 0x9e3779b97f4a7c15ul);

    float tsum = 0.0f, bg = -1e30f, bl = -1e30f;
    uint bid = sc.vocab_off;

    for (uint v = tid; v < sc.chunk_v; v += 256u) {
        float lv = row[v];
        uint gv = sc.vocab_off + v;
        if (use_rep) {
            for (uint r = 0u; r < rcnt; ++r) {
                if (s_rec[r] == gv) { lv = (lv > 0.0f) ? (lv / sc.rep_penalty) : (lv * sc.rep_penalty); break; }
            }
        }
        tsum += exp(lv - cmax);
        float g = -1e29f;
        if (greedy) {
            g = lv;
        } else if (lv >= nuc_cut) {
            ulong z = seed ^ (ulong(gv) * 0xbf58476d1ce4e5b9ul);
            z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ul;
            z = (z ^ (z >> 27u)) * 0x94d049bb133111ebul;
            z = z ^ (z >> 31u);
            float u = clamp(float((z >> 40u) + 1ul) * (1.0f / 16777218.0f), 1e-7f, 1.0f - 1e-7f);
            g = lv * inv_t - log(-log(u));
        }
        if (g > bg) { bg = g; bl = lv; bid = gv; }
    }

    s_f[tid] = tsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_f[tid] += s_f[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float csum = s_f[0];

    s_f[tid] = bg; s_l[tid] = bl; s_id[tid] = bid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && s_f[tid + s] > s_f[tid]) {
            s_f[tid] = s_f[tid + s]; s_l[tid] = s_l[tid + s]; s_id[tid] = s_id[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        if (sc.is_first != 0u) {
            ag_max_m[b]   = cmax;
            ag_sum_e[b]   = csum;
            ag_best_g[b]  = s_f[0];
            ag_best_l[b]  = s_l[0];
            ag_best_id[b] = s_id[0];
        } else {
            float om = ag_max_m[b];
            float nm = fmax(om, cmax);
            ag_sum_e[b] = ag_sum_e[b] * exp(om - nm) + csum * exp(cmax - nm);
            ag_max_m[b] = nm;
            if (s_f[0] > ag_best_g[b]) {
                ag_best_g[b]  = s_f[0];
                ag_best_l[b]  = s_l[0];
                ag_best_id[b] = s_id[0];
            }
        }
    }
}

kernel void kernel_hs_sample_finalize(
    device JoltStateCapsule40Msl* caps          [[buffer(0)]],
    device uint*                  ag_next_tok   [[buffer(1)]],
    device const uint*            stops         [[buffer(2)]],
    device const float*           ag_max_m      [[buffer(3)]],
    device const float*           ag_sum_e      [[buffer(4)]],
    device const float*           ag_best_l     [[buffer(5)]],
    device const uint*            ag_best_id    [[buffer(6)]],
    device uint*                  recent_toks   [[buffer(7)]],
    device uint*                  recent_cnt    [[buffer(8)]],
    device uint*                  wave_out_toks [[buffer(9)]],
    constant HsSampleFinalArgsMsl& sf           [[buffer(10)]],
    uint                          b             [[thread_position_in_grid]]
) {
    if (b >= sf.B || caps[b].stopped != 0u) return;

    uint tok = ag_best_id[b];
    for (uint s = 0u; s < sf.n_stops; ++s) {
        if (stops[s] == tok) {
            caps[b].stopped = ushort(1u);
            return;
        }
    }

    float log_z = ag_max_m[b] + log(fmax(ag_sum_e[b], 1e-30f));
    float lp = ag_best_l[b] - log_z;

    ushort prev_gen = caps[b].gen_count;
    ushort next_gen = prev_gen + ushort(1u);
    float next_cum  = caps[b].cum_logprob + lp;

    if (prev_gen < ushort(6u)) {
        ulong h = caps[b].trajectory_hash64;
        h ^= ulong(tok);
        h *= 1099511628211ul;
        caps[b].trajectory_hash64 = h;
    }
    caps[b].cum_logprob = next_cum;
    caps[b].gen_count   = next_gen;
    caps[b].confidence  = next_cum / float(next_gen);
    caps[b].last_tok    = tok;
    caps[b].pos        += 1u;
    ag_next_tok[b]      = tok;

    if (sf.step_col < sf.max_cols) {
        wave_out_toks[ulong(b) * ulong(sf.max_cols) + ulong(sf.step_col)] = tok;
    }
    uint rc = recent_cnt[b];
    if (rc < 64u) {
        recent_toks[b * 64u + rc] = tok;
        recent_cnt[b] = rc + 1u;
    } else {
        recent_toks[b * 64u + (uint(next_gen) & 63u)] = tok;
    }
}

struct SwarmN2Delta32Msl {
    ulong xor_lo;
    ulong xor_hi;
    uint  pid;
    uint  next_idx;
    uint  agent_id;
    uint  clock_step;
};

struct SwarmN2VerifyArgsMsl {
    uint B;
    uint base_particles;
    uint deltas_per_agent;
    uint rewind_steps;
};

inline uint hs_rotl32(uint x, uint r) { return (x << r) | (x >> (32u - r)); }
inline uint hs_rotr32(uint x, uint r) { return (x >> r) | (x << (32u - r)); }

inline uint hs_crt_mod(uint m_idx) {
    return (m_idx < 6u)
        ? uint((0x0000716D6B676561ul >> (m_idx * 8u)) & 0xFFul)
        : uint((0x000097958B89837Ful >> ((m_idx - 6u) * 8u)) & 0xFFul);
}

inline uint hs_harm(uint m_idx) {
    return (m_idx <= 6u) ? (2u * m_idx + 1u) : (25u - 2u * m_idx);
}

inline uint4 hs_seal_fwd(uint4 p, uint step_k) {
    uint m_idx = ((p.z >> 16u) & 15u) % 12u;
    uint mod_m = hs_crt_mod(m_idx);
    uint st    = (step_k * hs_harm(m_idx)) % mod_m;
    uint limit = (0xFFFFFFFFu / mod_m) * mod_m;
    if (p.w < limit) {
        uint q = p.w / mod_m;
        uint r = p.w - q * mod_m;
        p.w = q * mod_m + ((r + st) % mod_m);
    }
    uint k0 = 0x9E3779B9u + step_k * 0x85EBCA6Bu;
    uint k1 = 0xC2B2AE35u + step_k * 0x27D4EB2Fu;
    p.x = p.x + p.y + k0;
    p.w = hs_rotr32(p.w ^ p.x, 16u);
    p.z = p.z + p.w + k1;
    p.y = hs_rotr32(p.y ^ p.z, 12u);
    return p;
}

inline uint4 hs_seal_inv(uint4 p, uint step_k) {
    uint k0 = 0x9E3779B9u + step_k * 0x85EBCA6Bu;
    uint k1 = 0xC2B2AE35u + step_k * 0x27D4EB2Fu;
    p.y = hs_rotl32(p.y, 12u) ^ p.z;
    p.z = p.z - p.w - k1;
    p.w = hs_rotl32(p.w, 16u) ^ p.x;
    p.x = p.x - p.y - k0;

    uint m_idx = ((p.z >> 16u) & 15u) % 12u;
    uint mod_m = hs_crt_mod(m_idx);
    uint st    = (step_k * hs_harm(m_idx)) % mod_m;
    uint limit = (0xFFFFFFFFu / mod_m) * mod_m;
    if (p.w < limit) {
        uint q = p.w / mod_m;
        uint r = p.w - q * mod_m;
        p.w = q * mod_m + ((r + mod_m - st) % mod_m);
    }
    return p;
}

// Verifies 64..1024 concurrent N2 virtual sub-cavities sharing one immutable base_slab (extra_base_bytes = 0)
// with per-capsule sparse bijective XOR delta overlays and independent IMP-2 reversible clocks.
kernel void kernel_hs_n2_subcavity_verify(
    device const uint4*                 base_slab   [[buffer(0)]],
    device JoltStateCapsule40Msl*       caps        [[buffer(1)]],
    device const SwarmN2Delta32Msl*     deltas      [[buffer(2)]],
    device atomic_uint*                 out_err_cnt [[buffer(3)]],
    constant SwarmN2VerifyArgsMsl&      cfg         [[buffer(4)]],
    uint                                b           [[thread_position_in_grid]]
) {
    if (b >= cfg.B) return;
    uint cur = caps[b].overlay_head;
    uint errs = 0u;
    uint steps_visited = 0u;
    ulong digest = caps[b].trajectory_hash64;

    while (cur != 0xFFFFFFFFu && steps_visited < cfg.deltas_per_agent) {
        SwarmN2Delta32Msl d = deltas[cur];
        if (d.agent_id != b || d.pid >= cfg.base_particles) {
            errs += 1u;
            break;
        }
        uint4 orig = base_slab[d.pid];
        uint4 mask = uint4(uint(d.xor_lo & 0xFFFFFFFFul), uint(d.xor_lo >> 32u),
                           uint(d.xor_hi & 0xFFFFFFFFul), uint(d.xor_hi >> 32u));
        // Isolated child N2 view: apply sparse XOR overlay without touching immutable base_slab
        uint4 child = orig ^ mask;
        for (uint s = 1u; s <= cfg.rewind_steps; ++s) {
            child = hs_seal_fwd(child, d.clock_step + s);
        }
        digest = (digest ^ ulong(child.x) ^ (ulong(child.w) << 32u)) * 1099511628211ul;
        // Rewind child clock & uncompute XOR delta -> must restore exact outer coordinate
        for (uint it = 0u; it < cfg.rewind_steps; ++it) {
            uint s = cfg.rewind_steps - it;
            child = hs_seal_inv(child, d.clock_step + s);
        }
        uint4 restored = child ^ mask;
        if (any(restored != orig)) {
            errs += 1u;
        }
        cur = d.next_idx;
        steps_visited += 1u;
    }
    if (steps_visited != cfg.deltas_per_agent) {
        errs += 1u;
    }
    caps[b].trajectory_hash64 = digest;
    if (errs > 0u) {
        atomic_fetch_add_explicit(&out_err_cnt[0], errs, memory_order_relaxed);
    }
}
)MSL";

#endif // JOLT_METAL_SWARM_H
