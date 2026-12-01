// ============================================================================
// Aquarius R04/R05 CUDA Particle RV32 Execution Kernels (`rv32_particle_cuda.cuh`)
//
// Ports the staged R02 CUDA particle kernels:
//   - runtime/kernels/cuda/particles_pass_h.cu (Pass H EFT, 56.585 b/p, 1 particle/word)
//   - runtime/kernels/cuda/particles_compute_fused.cu (Pass D, 16 b/p, 2 particles/word)
// and executes the canonical R01 RV32IMA levelized IR (`aquarius.rv32ima-ir.v1`):
//   - 28,699 combinational Theorem A10 NAND gates across 503 strict DAG levels
//     (comb_fetch: 148, comb_pre: 271, comb_post: 84)
//   - 1,621 AQ-8R master-slave latches (12,968 junctions, 4-phase x 3-pass relaxation)
//   - Exact Theorem A13 32 x U_22 addressed-path MUX tree (2,880 junctions/word read)
//   - Strict GPU-private particle state ownership (`cudaMalloc` device buffers;
//     zero shadow integer state array in coordinate mode)
//   - On-chip 32 KiB SMEM (`__shared__ uint8_t s_sig[32016]`) + `__constant__`
//     broadcast of `Rv32GpuConfig`, `PassHParams`, `PassDConstants`, and all 503
//     `LevelSlice` descriptors!
// ============================================================================
#pragma once

#include "rv32_cuda_common.h"

#include <cmath>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace aquarius_cuda {

// ============================================================================
// Constants (exact match to staged particles_pass_h.cu & particles_compute_fused.cu)
// ============================================================================
static constexpr float A_MIN_H           = 0.12f;
static constexpr float A_MAX_H           = 0.40f;
static constexpr float TAU_OVER_2_32_F   = 1.46291811997656396e-09f;
static constexpr float TAN15_F           = 0.26794919243112270647f;
static constexpr float TAN75_F           = 3.73205080756887729353f;
static constexpr uint32_t W_HALF_H       = 1024u;
static constexpr uint32_t SWIRL_U32_DT_H = 28633115u;

static constexpr float TAU_F             = 6.28318530717958647692f;
static constexpr float PI_F              = 3.14159265358979323846f;
static constexpr float HALF_PI_F         = 1.57079632679489661923f;
static constexpr float INV_TAU_F         = 0.15915494309189533577f;
static constexpr float R_VESSEL_F        = 1.60f;
static constexpr float INV_R_VESSEL2_F   = 1.0f / (1.60f * 1.60f);
static constexpr float H_VESSEL_F        = 0.96f;
static constexpr float INV_H_VESSEL_F    = 1.0f / 0.96f;
static constexpr float R_RING_F          = 8.40f;
static constexpr float DT_TAU_F          = (1.0f / 30.0f) * 2.4f;
static constexpr float SWIRL_TURN_DT_F   = ((PI_F / 6.0f) * DT_TAU_F) * INV_TAU_F;
static constexpr uint32_t TABLE_W_D      = 2048u;
static constexpr float INV_TAU_TAB_F     = INV_TAU_F * static_cast<float>(TABLE_W_D);

// Prompt tail signatures: "~ # " (0x7e202320) and "/ # " (0x2f202320)
static constexpr uint32_t PROMPT_TILDE_HASH = 0x7e202320u;
static constexpr uint32_t PROMPT_SLASH_HASH = 0x2f202320u;

// ============================================================================
// Portable CUDA / Host-Validation Intrinsics
// ============================================================================
#if defined(__CUDA_ARCH__)
#define AQ_DEV __device__ __forceinline__
#else
#define AQ_DEV inline
#endif

AQ_DEV float aq_fmul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

AQ_DEV float aq_fadd_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

AQ_DEV float aq_fsub_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

AQ_DEV float aq_fdiv_fast(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdividef(a, b);
#else
    return a / b;
#endif
}

AQ_DEV int32_t aq_float2int_rn(float x) {
#if defined(__CUDA_ARCH__)
    return __float2int_rn(x);
#else
    return static_cast<int32_t>(std::nearbyintf(x));
#endif
}

AQ_DEV float aq_rsqrt_ftz(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / std::sqrt(x);
#endif
}

AQ_DEV float aq_rsqrt_nr(float x) {
    float y = aq_rsqrt_ftz(x);
    return fmaf(y, fmaf(-0.5f * x, y * y, 0.5f), y);
}

AQ_DEV void aq_sincosf(float x, float* s, float* c) {
#if defined(__CUDA_ARCH__)
    __sincosf(x, s, c);
#else
    *s = std::sin(x);
    *c = std::cos(x);
#endif
}

AQ_DEV float aq_half_to_float(const ChebEntryH& e) {
#if defined(__CUDACC__)
    return __half2float(e.h4);
#else
    // Exact IEEE-754 binary16 -> binary32 conversion for host static validation
    uint16_t h = e.h4_bits;
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

AQ_DEV void aq_barrier_3d(float& x, float& y, float& z) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(x), "+f"(y), "+f"(z));
#else
    (void)x; (void)y; (void)z;
#endif
}

AQ_DEV void aq_barrier_5d(float& xr, float& yr, float& x, float& y, float& z) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(xr), "+f"(yr), "+f"(x), "+f"(y), "+f"(z));
#else
    (void)xr; (void)yr; (void)x; (void)y; (void)z;
#endif
}

// ============================================================================
// Theorem A13 Exact Bitsliced 32 x U_n Addressed-Path MUX Tree
// ============================================================================
AQ_DEV uint32_t a13_mux4_bitsliced(uint32_t s_mask, uint32_t x0, uint32_t x1) {
    uint32_t not_s = ~(s_mask & s_mask);
    uint32_t g0 = ~(x0 & not_s);
    uint32_t g1 = ~(x1 & s_mask);
    return ~(g0 & g1);
}

AQ_DEV uint32_t a13_addressed_mux_tree(uint32_t word_idx, uint32_t addr_bits, uint32_t sel_leaf, uint32_t sib_leaf) {
    uint32_t s0_mask = (word_idx & 1u) ? 0xFFFFFFFFu : 0u;
    uint32_t cur = (word_idx & 1u)
        ? a13_mux4_bitsliced(s0_mask, sib_leaf, sel_leaf)
        : a13_mux4_bitsliced(s0_mask, sel_leaf, sib_leaf);
    for (uint32_t lvl = 1u; lvl < addr_bits; ++lvl) {
        uint32_t s = (word_idx >> lvl) & 1u;
        uint32_t s_mask = s ? 0xFFFFFFFFu : 0u;
        cur = s
            ? a13_mux4_bitsliced(s_mask, 0u, cur)
            : a13_mux4_bitsliced(s_mask, cur, 0u);
    }
    return cur;
}

// ============================================================================
// Pass H (v2) Exact EFT Particle Codec (56.585 b/p, 1 particle/word)
// Preserves exact constants, ChebEntryH, TwoProd + FastTwoSum EFT, and Z/12 decode.
// ============================================================================
struct LocalParticleState {
    uint32_t kp;
    uint32_t kl;
    uint32_t sh;
    uint32_t sec;
};

struct LocalCoords5D {
    float xv, yv, zv, xr, yr;
};

AQ_DEV void sincos_u32_exact(uint32_t t_u, float& sn, float& cs) {
    uint32_t q = (t_u + 0x20000000u) >> 30;
    int32_t oct_i = static_cast<int32_t>(t_u - (q << 30));
    float r = static_cast<float>(oct_i) * TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fmaf(c0, r2, 4.166661575e-02f);
    c0 = fmaf(c0, r2, -5.000000000e-01f);
    c0 = fmaf(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    sn = s_out;
    cs = c_out;
}

AQ_DEV uint32_t atan2_u32_from_invnorm(float y, float x, float inv_norm) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float mn = fminf(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = fmaf(7.653258400e+07f, s, -6.428676800e+07f);
    r = fmaf(r, s, 5.347457200e+07f);
    r = fmaf(r, s, 1.081940600e+07f);
    r = fmaf(r, s, 3.187889800e+07f);
    r = fmaf(r, s, 5.117748800e+07f);
    r = fmaf(r, s, 1.139297760e+08f);
    r = fmaf(r, s, 6.835652480e+08f);
    uint32_t r_u = static_cast<uint32_t>(aq_float2int_rn(r * mn));
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

AQ_DEV uint32_t decode_vessel_sec(float xr, float yr) {
    float ax = fabsf(xr);
    float ay = fabsf(yr);
    int q = static_cast<int>(ay >= TAN15_F * ax) + static_cast<int>(ay >= ax) + static_cast<int>(ay >= TAN75_F * ax);
    if (xr >= 0.0f) {
        return static_cast<uint32_t>((yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q)));
    } else {
        return static_cast<uint32_t>((yr >= 0.0f) ? (6 - q) : (6 + q));
    }
}

AQ_DEV uint32_t eval_om_u32_arr(const float* poly_om, float z) {
    float p = poly_om[0];
    p = fmaf(p, z, poly_om[1]);
    p = fmaf(p, z, poly_om[2]);
    p = fmaf(p, z, poly_om[3]);
    p = fmaf(p, z, poly_om[4]);
    return static_cast<uint32_t>(aq_float2int_rn(p));
}

AQ_DEV int32_t eval_cheb6_h(
    uint32_t t_u, float z, float a_over_r, bool is_psi,
    const float* scales,
    const ChebEntryH* tab
) {
    uint32_t sb = is_psi ? 5u : 0u;
    uint32_t neg = t_u >> 31u;
    uint32_t tf_u = t_u ^ static_cast<uint32_t>(static_cast<int32_t>(t_u) >> 31);
    uint32_t i0 = tf_u >> 21u;
    uint32_t i1 = (i0 + 1u) & (W_HALF_H - 1u);
    float fr = static_cast<float>(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);
    bool is_odd = (i0 & 1u) != 0u;

    ChebEntryH e0 = tab[i0];
    ChebEntryH e1 = tab[i1];

    int8_t b5_i  = is_odd ? e1.aux0 : e0.aux0;
    int8_t b6_i  = is_odd ? e1.aux1 : e0.aux1;
    int8_t d20_i = is_odd ? e0.aux0 : e1.aux0;

    float b5  = static_cast<float>(b5_i)  * scales[sb + 2u];
    float b6  = static_cast<float>(b6_i)  * scales[sb + 3u];
    float d20 = static_cast<float>(d20_i) * scales[sb + 4u];

    float q2_0 = static_cast<float>(e0.q2), q2_1 = static_cast<float>(e1.q2);
    float q3_0 = static_cast<float>(e0.q3), q3_1 = static_cast<float>(e1.q3);
    float h4_0 = aq_half_to_float(e0),      h4_1 = aq_half_to_float(e1);

    float c0 = fmaf(fr * (fr - 1.0f), d20, fmaf(fr, e1.b0 - e0.b0, e0.b0));
    float c1 = fmaf(fr, e1.b1 - e0.b1, e0.b1);
    float c2 = fmaf(fr, q2_1 - q2_0, q2_0) * scales[sb + 0u];
    float c3 = fmaf(fr, q3_1 - q3_0, q3_0) * scales[sb + 1u];
    float c4 = fmaf(fr, h4_1 - h4_0, h4_0) * 65536.0f;

    float two_z = 2.0f * z;
    float r5 = fmaf(two_z, b6, b5);
    float r4 = fmaf(two_z, r5, c4 - b6);
    float r3 = fmaf(two_z, r4, c3 - r5);
    float r2 = fmaf(two_z, r3, c2 - r4);
    float r1 = fmaf(two_z, r2, c1 - r3);
    float val = fmaf(z, r1, c0 - r2) * a_over_r;
    return aq_float2int_rn(neg ? -val : val);
}

AQ_DEV LocalCoords5D encode_pass_h(
    LocalParticleState st, uint32_t pb_u, uint32_t lb_u, uint32_t step_u,
    const PassHParams& p, const ChebEntryH* tab_th
) {
    float DA = (A_MAX_H - A_MIN_H) / static_cast<float>(p.Ks - 1u);
    uint32_t P_SHIFT = 32u - p.Bp;
    uint32_t L_SHIFT = 32u - p.Bl;

    float aVal = fmaf(static_cast<float>(st.sh), DA, A_MIN_H);
    float oma = 0.5f - aVal;
    float inv_r_w = aq_rsqrt_ftz(oma);
    float z_w = (oma * inv_r_w - p.r_params[0]) * p.r_params[1];
    uint32_t om_u = eval_om_u32_arr(p.poly_om, z_w);

    uint32_t psi_u = pb_u + step_u * om_u + (st.kp << P_SHIFT);
    uint32_t sw_base = lb_u + step_u * SWIRL_U32_DT_H;
    uint32_t lam_u = sw_base + (st.kl << L_SHIFT);

    uint32_t th_u = psi_u + static_cast<uint32_t>(eval_cheb6_h(psi_u, z_w, aVal * inv_r_w, false, p.scales, tab_th));

    float sn, cs, snl, csl;
    sincos_u32_exact(th_u, sn, cs);
    sincos_u32_exact(lam_u, snl, csl);

    // Exact IEEE-754 EFT u = 0.5 - aVal*cs via TwoProd + FastTwoSum (explicit RN ops prevent FMA contraction!)
    float p_hi = aq_fmul_rn(-aVal, cs);
    float p_lo = fmaf(-aVal, cs, -p_hi);
    float u_hi = aq_fadd_rn(0.5f, p_hi);
    float u_lo = aq_fadd_rn(aq_fadd_rn(aq_fsub_rn(0.5f, u_hi), p_hi), p_lo);

    // EFT sqrt(u_hi + u_lo) -> (su_hi, su_lo)
    float rsu = aq_rsqrt_nr(u_hi);
    float su_hi = aq_fmul_rn(u_hi, rsu);
    float su_lo = 0.5f * rsu * (fmaf(-su_hi, su_hi, u_hi) + u_lo);

    LocalCoords5D out;
    out.xv = fmaf(su_hi, snl, su_lo * snl);
    out.yv = fmaf(su_hi, csl, su_lo * csl);
    out.zv = (aVal * sn) * rsu;
    out.xr = p.use_vessel ? p.v_xring[st.sec] : 0.0f;
    out.yr = p.use_vessel ? p.v_yring[st.sec] : 0.0f;
    aq_barrier_5d(out.xr, out.yr, out.xv, out.yv, out.zv);
    return out;
}

AQ_DEV LocalParticleState decode_pass_h(
    LocalCoords5D c, uint32_t pb_u, uint32_t lb_u, uint32_t step_u,
    const PassHParams& p, const ChebEntryH* tab_psi
) {
    float DA = (A_MAX_H - A_MIN_H) / static_cast<float>(p.Ks - 1u);
    float INV_DA = static_cast<float>(p.Ks - 1u) / (A_MAX_H - A_MIN_H);
    float NEG_AMIN_INV_DA = -A_MIN_H * INV_DA;
    uint32_t KP_MASK = (1u << p.Bp) - 1u;
    uint32_t KL_MASK = (1u << p.Bl) - 1u;
    uint32_t P_SHIFT = 32u - p.Bp;
    uint32_t L_SHIFT = 32u - p.Bl;
    uint32_t P_HALF = 1u << (31u - p.Bp);
    uint32_t L_HALF = 1u << (31u - p.Bl);

    // Exact IEEE-754 EFT 0.5 - (xv^2 + yv^2)
    float px_hi = aq_fmul_rn(c.xv, c.xv);
    float px_lo = fmaf(c.xv, c.xv, -px_hi);
    float py_hi = aq_fmul_rn(c.yv, c.yv);
    float py_lo = fmaf(c.yv, c.yv, -py_hi);
    float mx_p = fmaxf(px_hi, py_hi);
    float mn_p = fminf(px_hi, py_hi);
    float s_u = aq_fadd_rn(mx_p, mn_p);
    float u_lo_r = aq_fadd_rn(aq_fsub_rn(mn_p, aq_fsub_rn(s_u, mx_p)), aq_fadd_rn(px_lo, py_lo));

    float du_hi = aq_fsub_rn(0.5f, s_u);
    float du_lo = aq_fsub_rn(aq_fsub_rn(aq_fsub_rn(0.5f, du_hi), s_u), u_lo_r);
    float d_hi = aq_fadd_rn(du_hi, du_lo);
    float d_lo = aq_fsub_rn(du_lo, aq_fsub_rn(d_hi, du_hi));

    float u_r = aq_fadd_rn(s_u, u_lo_r);
    float zv2 = c.zv * c.zv;
    float a2 = fmaf(d_hi, d_hi, fmaf(2.0f * d_hi, d_lo, fmaf(u_lo_r, zv2, s_u * zv2)));

    float inv_r = aq_rsqrt_nr(u_r);
    float inv_a = aq_rsqrt_nr(a2);

    float y_th = c.zv * (u_r * inv_r);
    float a_m0 = a2 * inv_a;
    float a_meas = fmaf(0.5f * inv_a, fmaf(-a_m0, a_m0, a2), a_m0);

    int32_t sh_i = aq_float2int_rn(fmaf(a_meas, INV_DA, NEG_AMIN_INV_DA));
    if (sh_i < 0) sh_i = 0;
    if (sh_i >= static_cast<int32_t>(p.Ks)) sh_i = static_cast<int32_t>(p.Ks) - 1;
    uint32_t sh_rec = static_cast<uint32_t>(sh_i);

    uint32_t sw_base = lb_u + step_u * SWIRL_U32_DT_H;
    uint32_t lam_m_u = atan2_u32_from_invnorm(c.xv, c.yv, inv_r);
    uint32_t kl_rec = ((lam_m_u - sw_base + L_HALF) >> L_SHIFT) & KL_MASK;

    uint32_t th_m_u = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
    float a_rec = fmaf(static_cast<float>(sh_rec), DA, A_MIN_H);
    float oma_r = 0.5f - a_rec;
    float inv_r_r = aq_rsqrt_ftz(oma_r);
    float z_r = (oma_r * inv_r_r - p.r_params[0]) * p.r_params[1];
    uint32_t psi_m_u = th_m_u + static_cast<uint32_t>(eval_cheb6_h(th_m_u, z_r, a_rec * inv_r_r, true, p.scales, tab_psi));
    uint32_t om_u_r = eval_om_u32_arr(p.poly_om, z_r);
    uint32_t kp_rec = ((psi_m_u - (pb_u + step_u * om_u_r) + P_HALF) >> P_SHIFT) & KP_MASK;

    LocalParticleState out;
    out.kp = kp_rec;
    out.kl = kl_rec;
    out.sh = sh_rec;
    out.sec = p.use_vessel ? decode_vessel_sec(c.xr, c.yr) : 0u;
    return out;
}

AQ_DEV void pass_h_slot_base(uint32_t slot_index, uint32_t& pb_u, uint32_t& lb_u) {
    uint32_t s1 = slot_index + 1u;
    pb_u = s1 * 2654435761u;
    lb_u = s1 * 2246822519u;
}

AQ_DEV ParticleWordH rv32_encode_word_h(
    uint32_t word32, uint32_t slot_index, uint32_t step,
    const PassHParams& hp, const ChebEntryH* tab_th
) {
    uint32_t pb_u, lb_u;
    pass_h_slot_base(slot_index, pb_u, lb_u);
    LocalParticleState st;
    st.kp  = word32 & 0xFFFFu;
    st.kl  = (word32 >> 16u) & 0xFFFFu;
    st.sh  = 0u;
    st.sec = 0u;
    LocalCoords5D c = encode_pass_h(st, pb_u, lb_u, (step % 900u) + 1u, hp, tab_th);
    ParticleWordH out;
    out.xv = c.xv; out.yv = c.yv; out.zv = c.zv;
    out.xr = c.xr; out.yr = c.yr;
    out.step = step;
    return out;
}

AQ_DEV uint32_t rv32_decode_word_h(
    ParticleWordH pw, uint32_t slot_index,
    const PassHParams& hp, const ChebEntryH* tab_psi
) {
    uint32_t pb_u, lb_u;
    pass_h_slot_base(slot_index, pb_u, lb_u);
    LocalCoords5D c = { pw.xv, pw.yv, pw.zv, pw.xr, pw.yr };
    LocalParticleState rec = decode_pass_h(c, pb_u, lb_u, (pw.step % 900u) + 1u, hp, tab_psi);
    return (rec.kp & 0xFFFFu) | ((rec.kl & 0xFFFFu) << 16u);
}

// ============================================================================
// Pass D Exact World-Frame Particle Codec (16 b/p, 2 particles/word)
// Preserves exact TABLE_W=2048 linear FMA tables & atan2_fast_pos.
// ============================================================================
struct PassDFloat2 {
    float x;
    float y;
};
struct PassDFloat3 {
    float x;
    float y;
    float z;
};

struct PassDGeometry {
    float aVal, invA, half_invA, invH_invA, om_tdt;
    float cn, snp, x_ring, y_ring;
};

AQ_DEV PassDGeometry load_shell_vessel(const PassDConstants& c, uint32_t shell, uint32_t vessel) {
    PassDGeometry g;
    g.aVal      = c.shell_a[shell];
    g.invA      = c.shell_inv_a[shell];
    g.half_invA = 0.5f * g.invA;
    g.invH_invA = INV_H_VESSEL_F * g.invA;
    g.om_tdt    = c.shell_om_tdt[shell];
    g.cn        = c.vessel_cos[vessel];
    g.snp       = c.vessel_sin[vessel];
    g.x_ring    = g.cn * R_RING_F;
    g.y_ring    = g.snp * R_RING_F;
    return g;
}

AQ_DEV float lookup_f2_turns(const PassDFloat2* tab, float turns) {
    float u = turns * static_cast<float>(TABLE_W_D);
    float fl = floorf(u);
    uint32_t i0 = static_cast<uint32_t>(static_cast<int32_t>(fl)) & (TABLE_W_D - 1u);
    float frac = u - fl;
    PassDFloat2 p = tab[i0];
    return fmaf(frac, p.y, p.x);
}

AQ_DEV float atan2_fast_pos(float y, float x) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float mx = fmaxf(ax, ay);
    float mn = fminf(ax, ay);
    float a = aq_fdiv_fast(mn, mx);
    float s = a * a;
    float r = fmaf(0.0208351f, s, -0.0851330f);
    r = fmaf(r, s, 0.1801410f);
    r = fmaf(r, s, -0.3302995f);
    r = fmaf(r, s, 0.9998660f);
    r = r * a;
    if (ay > ax) r = HALF_PI_F - r;
    if (x < 0.0f) r = PI_F - r;
    if (y < 0.0f) r = TAU_F - r;
    return r;
}

template<int K, int BITS>
AQ_DEV PassDFloat3 encode_pass_d_word(
    uint32_t word_in,
    float pb_t, float lb_t,
    float om_t, float sw_t,
    PassDGeometry g,
    const PassDFloat2* tab_th
) {
    constexpr float INV_K = 1.0f / static_cast<float>(K);
    constexpr uint32_t MASK = static_cast<uint32_t>(K - 1);
    uint32_t kp = word_in & MASK;
    uint32_t kl = (word_in >> static_cast<uint32_t>(BITS)) & MASK;

    float psi_t = fmaf(static_cast<float>(kp), INV_K, pb_t) + om_t;
    float theta = lookup_f2_turns(tab_th, psi_t);
    float sn, cs;
    aq_sincosf(theta, &sn, &cs);
    float u = fmaxf(fmaf(-g.aVal, cs, 0.5f), 1e-6f);
    float rsu = aq_rsqrt_ftz(u);
    float su = u * rsu;
    float w = (g.aVal * sn) * rsu;

    float lam_t = fmaf(static_cast<float>(kl), INV_K, lb_t) + sw_t;
    lam_t -= floorf(lam_t);
    float snl, csl;
    aq_sincosf(lam_t * TAU_F, &snl, &csl);

    float suR = su * R_VESSEL_F;
    float xl = suR * snl;
    float yl = suR * csl;
    float zl = w * H_VESSEL_F;
    float xw = fmaf(xl, g.cn, fmaf(-yl, g.snp, g.x_ring));
    float yw = fmaf(xl, g.snp, fmaf(yl, g.cn, g.y_ring));
    aq_barrier_3d(xw, yw, zl);
    return { xw, yw, zl };
}

template<int K, int BITS>
AQ_DEV uint32_t decode_pass_d_word(
    PassDFloat3 pos,
    float pb_t, float lb_t,
    float om_t, float sw_t,
    PassDGeometry g,
    const PassDFloat2* tab_psi_t
) {
    float dx = pos.x - g.x_ring;
    float dy = pos.y - g.y_ring;
    float xl_r = fmaf(dx, g.cn, dy * g.snp);
    float yl_r = fmaf(-dx, g.snp, dy * g.cn);

    float lam_m_t = atan2_fast_pos(xl_r, yl_r) * INV_TAU_F;
    float tl = lam_m_t - (lb_t + sw_t);
    float frac_l = tl - floorf(tl);
    int32_t kl_rec = aq_float2int_rn(frac_l * static_cast<float>(K));
    if (kl_rec >= K) kl_rec = 0;

    float u_r = fmaf(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
    float u_rc = fmaxf(u_r, 1e-6f);
    float su_r = u_rc * aq_rsqrt_ftz(u_rc);
    float cos_th = fmaf(-u_r, g.invA, g.half_invA);
    float sin_th = (pos.z * su_r) * g.invH_invA;
    float th_meas = atan2_fast_pos(sin_th, cos_th);

    float u_p = th_meas * INV_TAU_TAB_F;
    float fl_p = floorf(u_p);
    uint32_t j0 = static_cast<uint32_t>(static_cast<int32_t>(fl_p)) & (TABLE_W_D - 1u);
    PassDFloat2 pp = tab_psi_t[j0];
    float psi_m_t = fmaf(u_p - fl_p, pp.y, pp.x);

    float tp = psi_m_t - (pb_t + om_t);
    float frac_p = tp - floorf(tp);
    int32_t kp_rec = aq_float2int_rn(frac_p * static_cast<float>(K));
    if (kp_rec >= K) kp_rec = 0;

    return static_cast<uint32_t>(kp_rec) | (static_cast<uint32_t>(kl_rec) << static_cast<uint32_t>(BITS));
}

AQ_DEV ParticleWordD rv32_encode_word_d(
    uint32_t word32, uint32_t slot_index, uint32_t step,
    const PassDConstants& dc,
    const PassDFloat2* tab_th_shell0,
    const float* sig_psi,
    const float* sig_lam
) {
    PassDGeometry g = load_shell_vessel(dc, 0u, 0u);
    float sf = static_cast<float>((step % 900u) + 1u);
    float om_t = sf * g.om_tdt; om_t -= floorf(om_t);
    float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floorf(sw_t);
    uint32_t s0 = (slot_index * 2u) % 200u;
    uint32_t s1 = (slot_index * 2u + 1u) % 200u;
    PassDFloat3 p0 = encode_pass_d_word<256, 8>(word32 & 0xFFFFu, sig_psi[s0], sig_lam[s0], om_t, sw_t, g, tab_th_shell0);
    PassDFloat3 p1 = encode_pass_d_word<256, 8>(word32 >> 16u,    sig_psi[s1], sig_lam[s1], om_t, sw_t, g, tab_th_shell0);
    ParticleWordD out;
    out.x0 = p0.x; out.y0 = p0.y; out.z0 = p0.z;
    out.x1 = p1.x; out.y1 = p1.y; out.z1 = p1.z;
    out.step = step;
    return out;
}

AQ_DEV uint32_t rv32_decode_word_d(
    ParticleWordD pw, uint32_t slot_index,
    const PassDConstants& dc,
    const PassDFloat2* tab_psi_shell0,
    const float* sig_psi,
    const float* sig_lam
) {
    PassDGeometry g = load_shell_vessel(dc, 0u, 0u);
    float sf = static_cast<float>((pw.step % 900u) + 1u);
    float om_t = sf * g.om_tdt; om_t -= floorf(om_t);
    float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floorf(sw_t);
    uint32_t s0 = (slot_index * 2u) % 200u;
    uint32_t s1 = (slot_index * 2u + 1u) % 200u;
    uint32_t lo = decode_pass_d_word<256, 8>({pw.x0, pw.y0, pw.z0}, sig_psi[s0], sig_lam[s0], om_t, sw_t, g, tab_psi_shell0);
    uint32_t hi = decode_pass_d_word<256, 8>({pw.x1, pw.y1, pw.z1}, sig_psi[s1], sig_lam[s1], om_t, sw_t, g, tab_psi_shell0);
    return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u);
}

// ============================================================================
// CUDA Constant-Memory Broadcast Tables & Device Kernels
// ============================================================================
#if defined(__CUDACC__)

__constant__ Rv32GpuConfig c_cfg;
__constant__ PassHParams c_hp;
__constant__ PassDConstants c_dc;
__constant__ LevelSlice c_levels_fetch[RV32_MAX_LEVELS_FETCH];
__constant__ LevelSlice c_levels_pre[RV32_MAX_LEVELS_PRE];
__constant__ LevelSlice c_levels_post[RV32_MAX_LEVELS_POST];

// On-chip shared-memory signal & latch helpers
__device__ __forceinline__ uint32_t read_wires_u32_sm(const uint8_t* sig, const uint32_t* wires) {
    uint32_t v = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        v |= (static_cast<uint32_t>(sig[wires[i]]) << i);
    }
    return v;
}

__device__ __forceinline__ uint32_t read_latch_bits_u32_sm(
    const uint8_t* sig, const LatchEntry* __restrict__ latches, uint32_t offset, uint32_t width
) {
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < width; ++i) {
        v |= (static_cast<uint32_t>(sig[latches[offset + i].q]) << i);
    }
    return v;
}

__device__ __forceinline__ void write_ext_u32_sm(uint8_t* sig, uint32_t base_wire, uint32_t val) {
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        sig[base_wire + i] = static_cast<uint8_t>((val >> i) & 1u);
    }
}

__device__ __forceinline__ void eval_levelized_phase_sm(
    uint8_t* sig,
    const GateEntry* __restrict__ gates,
    const LevelSlice* levels,
    uint32_t num_levels,
    uint32_t tid,
    uint32_t bdim
) {
    for (uint32_t lv = 0u; lv < num_levels; ++lv) {
        LevelSlice sl = levels[lv];
        uint32_t base = sl.offset;
        uint32_t cnt  = sl.count;
        for (uint32_t k = tid; k < cnt; k += bdim) {
            GateEntry g = gates[base + k];
            sig[g.dst] = static_cast<uint8_t>((sig[g.a] & sig[g.b]) ^ 1u);
        }
        __syncthreads();
    }
}

// All 1,621 AQ-8R latches have mutually disjoint internal/Q/QB wires and zero
// d_in aliasing with any latch wire, so all 4 phases x 3 passes execute in registers!
__device__ __forceinline__ void settle_all_latches_4phase_sm(
    uint8_t* sig,
    const LatchEntry* __restrict__ latches,
    uint32_t total_latches,
    uint32_t ext_phi1,
    uint32_t ext_phi2,
    uint32_t tid,
    uint32_t bdim
) {
    for (uint32_t li = tid; li < total_latches; li += bdim) {
        LatchEntry L = latches[li];
        uint8_t d_in = sig[L.d_in];
        uint8_t q    = sig[L.q];
        uint8_t qb   = sig[L.qb];
        uint8_t sm   = 1u;
        uint8_t rm   = 1u;
        uint8_t qm   = q;
        uint8_t qmb  = qb;
        uint8_t ss   = 1u;
        uint8_t rs   = 1u;

        // Phase 1: (phi1=1, phi2=0) x 3 passes
        #pragma unroll
        for (uint32_t p = 0u; p < 3u; ++p) {
            sm  = (d_in & 1u) ^ 1u;
            rm  = (sm   & 1u) ^ 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = 1u;
            rs  = 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }
        // Phase 2: (phi1=0, phi2=0) x 3 passes
        #pragma unroll
        for (uint32_t p = 0u; p < 3u; ++p) {
            sm  = 1u;
            rm  = 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = 1u;
            rs  = 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }
        // Phase 3: (phi1=0, phi2=1) x 3 passes
        #pragma unroll
        for (uint32_t p = 0u; p < 3u; ++p) {
            sm  = 1u;
            rm  = 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = (qm   & 1u)  ^ 1u;
            rs  = (ss   & 1u)  ^ 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }
        // Phase 4: (phi1=0, phi2=0) x 3 passes
        #pragma unroll
        for (uint32_t p = 0u; p < 3u; ++p) {
            sm  = 1u;
            rm  = 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = 1u;
            rs  = 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }

        sig[L.q]  = q;
        sig[L.qb] = qb;
    }
    if (tid == 0u) {
        sig[ext_phi1] = 0u;
        sig[ext_phi2] = 0u;
    }
    __syncthreads();
}

// ============================================================================
// Page Table Init, Pool Clear, Bulk Image Encode, Cold Reset
// ============================================================================
__global__ void rv32_cuda_init_page_table(uint32_t* page_table, uint8_t* dirty_pages) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < c_cfg.num_guest_pages) {
        page_table[idx] = RV32_UNALLOC_PAGE_U;
        dirty_pages[idx] = 0u;
    }
}

__global__ void rv32_cuda_clear_pool_steps_h(uint32_t start_word, uint32_t count_words, ParticleWordH* ram_pool) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count_words) {
        ram_pool[start_word + idx].step = 0u;
    }
}

__global__ void rv32_cuda_clear_pool_steps_d(uint32_t start_word, uint32_t count_words, ParticleWordD* ram_pool) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count_words) {
        ram_pool[start_word + idx].step = 0u;
    }
}

__global__ void rv32_cuda_alloc_pages(
    AllocPagesParams ap,
    const uint32_t* __restrict__ guest_page_list,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    Rv32GpuState* st
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    for (uint32_t i = 0u; i < ap.count; ++i) {
        uint32_t pidx = guest_page_list[i];
        if (pidx >= c_cfg.num_guest_pages) continue;
        if (page_table[pidx] == RV32_UNALLOC_PAGE_U) {
            if (st->allocated_pages >= c_cfg.pool_capacity_pages) {
                st->status_code = RV32_STATUS_POOL_EXHAUSTED;
                return;
            }
            page_table[pidx] = st->allocated_pages++;
        }
        if (ap.mark_dirty != 0u && dirty_pages[pidx] == 0u) {
            dirty_pages[pidx] = 1u;
            st->dirty_pages += 1u;
        }
    }
}

__global__ void rv32_cuda_bulk_encode_words_h(
    BulkLoadParams lp,
    const ChebEntryH* __restrict__ tab_th,
    const uint32_t* __restrict__ src_words,
    const uint32_t* __restrict__ page_table,
    ParticleWordH* ram_pool
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lp.num_words) return;
    uint32_t w = src_words[idx];
    uint32_t widx = lp.base_word_idx + idx;
    uint32_t pidx = widx >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) return;
    uint32_t local_idx = widx & RV32_PAGE_MASK_U;
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + local_idx;
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        uint32_t step = lp.base_step + idx;
        ram_pool[pool_idx] = rv32_encode_word_h(w, widx, step, c_hp, tab_th);
    }
}

__global__ void rv32_cuda_bulk_encode_words_d(
    BulkLoadParams lp,
    const PassDFloat2* __restrict__ tab_th_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const uint32_t* __restrict__ src_words,
    const uint32_t* __restrict__ page_table,
    ParticleWordD* ram_pool
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lp.num_words) return;
    uint32_t w = src_words[idx];
    uint32_t widx = lp.base_word_idx + idx;
    uint32_t pidx = widx >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) return;
    uint32_t local_idx = widx & RV32_PAGE_MASK_U;
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + local_idx;
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        uint32_t step = lp.base_step + idx;
        ram_pool[pool_idx] = rv32_encode_word_d(w, widx, step, c_dc, tab_th_all, sig_psi, sig_lam);
    }
}

__device__ __forceinline__ uint32_t build_reset_latch_word(
    uint32_t w, const LatchEntry* __restrict__ latches, const Rv32GpuState* st
) {
    uint32_t bits = 0u;
    uint32_t base_li = w * 32u;
    uint32_t count = (c_cfg.total_latches - base_li < 32u) ? (c_cfg.total_latches - base_li) : 32u;
    uint32_t pc_off = c_cfg.pc_latch_offset;
    uint32_t a0_off = c_cfg.regs_latch_offset + 10u * 32u;
    uint32_t a1_off = c_cfg.regs_latch_offset + 11u * 32u;
    for (uint32_t k = 0u; k < count; ++k) {
        uint32_t li = base_li + k;
        uint32_t b = static_cast<uint32_t>(latches[li].init_val & 1u);
        if (li >= pc_off && li < pc_off + 32u) {
            b = (st->reset_entry_pc >> (li - pc_off)) & 1u;
        } else if (st->has_linux_dtb != 0u) {
            if (li >= a0_off && li < a0_off + 32u) {
                b = 0u;
            } else if (li >= a1_off && li < a1_off + 32u) {
                b = (st->reset_dtb_pa >> (li - a1_off)) & 1u;
            }
        }
        if (b != 0u) bits |= (1u << k);
    }
    return bits;
}

__device__ __forceinline__ void reset_state_counters(Rv32GpuState* st) {
    st->ext_meip = 0u;
    st->uart_rx_valid = 0u;
    st->uart_rx_byte = 0u;
    st->uart_rx_head = 0u;
    st->uart_rx_tail = 0u;
    st->uart_tx_valid = 0u;
    st->uart_tx_byte = 0u;
    st->uart_tx_count = 0u;
    st->syscon_written = 0u;
    st->syscon_val = 0u;
    st->insn_cyc_carry = 0u;
    st->total_cycles = 0ull;
    st->total_instructions = 0ull;
    st->total_core_structural_evals = 0ull;
    st->total_core_relax_evals = 0ull;
    st->core_particle_encode_ops = 0ull;
    st->core_particle_decode_ops = 0ull;
    st->core_discarded_bits = 0ull;
    st->mem_total_word_reads = 0ull;
    st->mem_total_word_writes = 0ull;
    st->mem_total_junction_evals = 0ull;
    st->mem_particle_encode_ops = 0ull;
    st->mem_particle_decode_ops = 0ull;
    st->mem_particle_roundtrip_ops = 0ull;
    st->mem_discarded_bits = 0ull;
    st->mem_retained_ancilla_bits = 0ull;
    st->status_code = RV32_STATUS_OK;
    st->uart_tail4 = 0u;
    st->prompt_detected = 0u;
    st->latched_ir_word = 0u;
    if (st->step_counter == 0u) st->step_counter = 1u;
}

__global__ void rv32_cuda_reset_cold_h(
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const LatchEntry* __restrict__ latches,
    ParticleWordH* core_coords,
    Rv32GpuState* st
) {
    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    if (tid == 0u) reset_state_counters(st);
    __syncthreads();

    uint32_t base_step = st->step_counter;
    for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
        uint32_t bits = build_reset_latch_word(w, latches, st);
        ParticleWordH pw = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_hp, tab_th);
        core_coords[w] = pw;
        (void)rv32_decode_word_h(pw, RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
    }
    __syncthreads();
    if (tid == 0u) {
        st->step_counter = base_step + c_cfg.latch_words;
        st->core_particle_encode_ops += static_cast<uint64_t>(c_cfg.latch_words);
        st->core_particle_decode_ops += static_cast<uint64_t>(c_cfg.latch_words);
        ParticleWordH s0 = core_coords[0];
        st->last_core_coords[0] = s0.xv;
        st->last_core_coords[1] = s0.yv;
        st->last_core_coords[2] = s0.zv;
        st->last_core_coords[3] = s0.xr;
        st->last_core_coords[4] = s0.yr;
        st->last_core_coord_len = 5u;
    }
}

__global__ void rv32_cuda_reset_cold_d(
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const LatchEntry* __restrict__ latches,
    ParticleWordD* core_coords,
    Rv32GpuState* st
) {
    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    if (tid == 0u) reset_state_counters(st);
    __syncthreads();

    uint32_t base_step = st->step_counter;
    for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
        uint32_t bits = build_reset_latch_word(w, latches, st);
        ParticleWordD pw = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_dc, tab_th_all, sig_psi, sig_lam);
        core_coords[w] = pw;
        (void)rv32_decode_word_d(pw, RV32_CORE_SLOT_BASE + w, c_dc, tab_psi_all, sig_psi, sig_lam);
    }
    __syncthreads();
    if (tid == 0u) {
        st->step_counter = base_step + c_cfg.latch_words;
        st->core_particle_encode_ops += static_cast<uint64_t>(c_cfg.latch_words);
        st->core_particle_decode_ops += static_cast<uint64_t>(c_cfg.latch_words);
        ParticleWordD s0 = core_coords[0];
        st->last_core_coords[0] = s0.x0;
        st->last_core_coords[1] = s0.y0;
        st->last_core_coords[2] = s0.z0;
        st->last_core_coords[3] = s0.x1;
        st->last_core_coords[4] = s0.y1;
        st->last_core_coords[5] = s0.z1;
        st->last_core_coord_len = 6u;
    }
}

// ============================================================================
// GPU Particle Memory Read / Write Primitives (Pass H & Pass D)
// ============================================================================
__device__ __forceinline__ uint32_t gpu_read_leaf_h(
    uint32_t widx,
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const uint32_t* __restrict__ page_table,
    ParticleWordH* ram_pool,
    Rv32GpuState* st
) {
    uint32_t pidx = widx >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        uint32_t step = st->step_counter++;
        ParticleWordH pw = rv32_encode_word_h(0u, widx, step, c_hp, tab_th);
        uint32_t dec = rv32_decode_word_h(pw, widx, c_hp, tab_psi);
        st->mem_particle_encode_ops += 1ull;
        st->mem_particle_decode_ops += 1ull;
        st->mem_particle_roundtrip_ops += 1ull;
        return dec;
    }
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordH pw = ram_pool[pool_idx];
    if (pw.step == 0u) {
        uint32_t step = st->step_counter++;
        pw = rv32_encode_word_h(0u, widx, step, c_hp, tab_th);
        ram_pool[pool_idx] = pw;
        uint32_t dec = rv32_decode_word_h(pw, widx, c_hp, tab_psi);
        st->mem_particle_encode_ops += 1ull;
        st->mem_particle_decode_ops += 1ull;
        return dec;
    }
    uint32_t dec = rv32_decode_word_h(pw, widx, c_hp, tab_psi);
    st->mem_particle_decode_ops += 1ull;
    return dec;
}

__device__ __forceinline__ uint32_t gpu_a13_read_word_h(
    uint32_t word_idx,
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const uint32_t* __restrict__ page_table,
    ParticleWordH* ram_pool,
    Rv32GpuState* st
) {
    uint32_t w = word_idx & (c_cfg.ram_words - 1u);
    uint32_t sel_leaf = gpu_read_leaf_h(w, tab_th, tab_psi, page_table, ram_pool, st);
    uint32_t sib_leaf = gpu_read_leaf_h(w ^ 1u, tab_th, tab_psi, page_table, ram_pool, st);
    uint32_t out = a13_addressed_mux_tree(w, c_cfg.ram_addr_bits, sel_leaf, sib_leaf);
    st->mem_total_word_reads += 1ull;
    st->mem_total_junction_evals += static_cast<uint64_t>(c_cfg.evals_per_word_read);
    return out;
}

__device__ __forceinline__ uint32_t gpu_load_bytes_h(
    uint32_t ofs, uint32_t size,
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const uint32_t* __restrict__ page_table,
    ParticleWordH* ram_pool,
    Rv32GpuState* st
) {
    if (ofs + size > c_cfg.ram_bytes) {
        st->status_code = RV32_STATUS_RAM_OOB;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    uint32_t widx = ofs >> 2u;
    uint32_t lane = ofs & 3u;
    uint32_t w0 = gpu_a13_read_word_h(widx, tab_th, tab_psi, page_table, ram_pool, st);
    uint32_t val;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        uint32_t w1 = gpu_a13_read_word_h(widx + 1u, tab_th, tab_psi, page_table, ram_pool, st);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) return val & 0xFFu;
    if (size == 2u) return val & 0xFFFFu;
    return val;
}

__device__ __forceinline__ bool gpu_write_word_masked_h(
    uint32_t word_idx, uint32_t val, uint32_t byte_mask,
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordH* ram_pool,
    Rv32GpuState* st
) {
    uint32_t w = word_idx & (c_cfg.ram_words - 1u);
    uint32_t bit_mask = 0u;
    uint64_t bits_written = 0ull;
    if (byte_mask & 1u) { bit_mask |= 0x000000FFu; bits_written += 8ull; }
    if (byte_mask & 2u) { bit_mask |= 0x0000FF00u; bits_written += 8ull; }
    if (byte_mask & 4u) { bit_mask |= 0x00FF0000u; bits_written += 8ull; }
    if (byte_mask & 8u) { bit_mask |= 0xFF000000u; bits_written += 8ull; }
    if (bit_mask == 0u) return true;

    uint32_t prev_word = (bit_mask == 0xFFFFFFFFu && c_cfg.erasure_mode == 0u)
        ? 0u
        : gpu_read_leaf_h(w, tab_th, tab_psi, page_table, ram_pool, st);

    uint32_t pidx = w >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        if (st->allocated_pages >= c_cfg.pool_capacity_pages) {
            st->status_code = RV32_STATUS_POOL_EXHAUSTED;
            st->fault_addr = RV32_RAM_BASE_U + (w << 2u);
            return false;
        }
        phys_page = st->allocated_pages++;
        page_table[pidx] = phys_page;
        uint32_t pbase = phys_page << RV32_PAGE_SHIFT_U;
        for (uint32_t k = 0u; k < RV32_PAGE_WORDS_U; ++k) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    uint32_t next_word = (prev_word & ~bit_mask) | (val & bit_mask);
    uint32_t step = st->step_counter++;
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_h(next_word, w, step, c_hp, tab_th);
    st->mem_particle_encode_ops += 1ull;
    if (dirty_pages[pidx] == 0u) {
        dirty_pages[pidx] = 1u;
        st->dirty_pages += 1u;
    }
    if (c_cfg.erasure_mode == 0u) st->mem_discarded_bits += bits_written;
    else st->mem_retained_ancilla_bits += bits_written;
    st->mem_total_word_writes += 1ull;
    st->mem_total_junction_evals += bits_written;
    return true;
}

// Atomic preflight for 1- or 2-word (misaligned) stores before mutating RAM:
// guarantees a misaligned store spanning two unallocated pages never partially
// commits word 0 and then fails POOL_EXHAUSTED on word 1.
__device__ __forceinline__ bool rv32_store_preflight(
    uint32_t ofs, uint32_t size,
    const uint32_t* __restrict__ page_table,
    Rv32GpuState* st
) {
    if (size == 0u || ofs + size > c_cfg.ram_bytes) {
        st->status_code = RV32_STATUS_RAM_OOB;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    const uint32_t w0 = (ofs >> 2u) & (c_cfg.ram_words - 1u);
    const uint32_t w1 = ((ofs + size - 1u) >> 2u) & (c_cfg.ram_words - 1u);
    const uint32_t p0 = w0 >> RV32_PAGE_SHIFT_U;
    const uint32_t p1 = w1 >> RV32_PAGE_SHIFT_U;
    const uint32_t need =
        (page_table[p0] == RV32_UNALLOC_PAGE_U ? 1u : 0u) +
        ((p1 != p0 && page_table[p1] == RV32_UNALLOC_PAGE_U) ? 1u : 0u);
    if (st->allocated_pages + need > c_cfg.pool_capacity_pages) {
        st->status_code = RV32_STATUS_POOL_EXHAUSTED;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    return true;
}

// Non-dropping UART TX byte writer:
// - If buffer is somehow already full, aborts cycle before latch settle (returns false).
// - Otherwise writes ch, updates prompt window, and proactively triggers UART_TX_FULL
//   after storing the final slot so host drains all bytes before the next launch.
__device__ __forceinline__ bool rv32_uart_emit_tx_byte(
    Rv32GpuState* st, uint8_t* uart_tx_buf, uint8_t ch
) {
    if (st->uart_tx_count >= RV32_UART_BUF_CAP) {
        if (st->status_code == RV32_STATUS_OK) st->status_code = RV32_STATUS_UART_TX_FULL;
        return false;
    }
    st->uart_tx_valid = 1u;
    st->uart_tx_byte = ch;
    uart_tx_buf[st->uart_tx_count++] = ch;
    if (ch != 0u) {
        const uint32_t t4 = (st->uart_tail4 << 8u) | static_cast<uint32_t>(ch);
        st->uart_tail4 = t4;
        if (st->prompt_detected == 0u && (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
            st->prompt_detected = 1u;
        }
    }
    if (st->uart_tx_count >= RV32_UART_BUF_CAP && st->status_code == RV32_STATUS_OK) {
        st->status_code = RV32_STATUS_UART_TX_FULL;
    }
    return true;
}

__device__ __forceinline__ bool gpu_store_bytes_h(
    uint32_t ofs, uint32_t size, uint32_t val,
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordH* ram_pool,
    Rv32GpuState* st
) {
    if (!rv32_store_preflight(ofs, size, page_table, st)) {
        return false;
    }
    uint32_t widx = ofs >> 2u;
    uint32_t lane = ofs & 3u;
    uint32_t raw_mask = (size == 1u) ? 0x1u : ((size == 2u) ? 0x3u : 0xFu);
    if (lane + size <= 4u) {
        return gpu_write_word_masked_h(widx, val << (lane * 8u), raw_mask << lane,
                                       tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
    } else {
        uint32_t mask0 = (raw_mask << lane) & 0xFu;
        uint32_t mask1 = (raw_mask >> (4u - lane)) & 0xFu;
        if (!gpu_write_word_masked_h(widx, val << (lane * 8u), mask0,
                                     tab_th, tab_psi, page_table, dirty_pages, ram_pool, st)) {
            return false;
        }
        return gpu_write_word_masked_h(widx + 1u, val >> ((4u - lane) * 8u), mask1,
                                       tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
    }
}

// Pass D memory primitives
__device__ __forceinline__ uint32_t gpu_read_leaf_d(
    uint32_t widx,
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const uint32_t* __restrict__ page_table,
    ParticleWordD* ram_pool,
    Rv32GpuState* st
) {
    uint32_t pidx = widx >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        uint32_t step = st->step_counter++;
        ParticleWordD pw = rv32_encode_word_d(0u, widx, step, c_dc, tab_th_all, sig_psi, sig_lam);
        uint32_t dec = rv32_decode_word_d(pw, widx, c_dc, tab_psi_all, sig_psi, sig_lam);
        st->mem_particle_encode_ops += 1ull;
        st->mem_particle_decode_ops += 1ull;
        st->mem_particle_roundtrip_ops += 1ull;
        return dec;
    }
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordD pw = ram_pool[pool_idx];
    if (pw.step == 0u) {
        uint32_t step = st->step_counter++;
        pw = rv32_encode_word_d(0u, widx, step, c_dc, tab_th_all, sig_psi, sig_lam);
        ram_pool[pool_idx] = pw;
        uint32_t dec = rv32_decode_word_d(pw, widx, c_dc, tab_psi_all, sig_psi, sig_lam);
        st->mem_particle_encode_ops += 1ull;
        st->mem_particle_decode_ops += 1ull;
        return dec;
    }
    uint32_t dec = rv32_decode_word_d(pw, widx, c_dc, tab_psi_all, sig_psi, sig_lam);
    st->mem_particle_decode_ops += 1ull;
    return dec;
}

__device__ __forceinline__ uint32_t gpu_a13_read_word_d(
    uint32_t word_idx,
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const uint32_t* __restrict__ page_table,
    ParticleWordD* ram_pool,
    Rv32GpuState* st
) {
    uint32_t w = word_idx & (c_cfg.ram_words - 1u);
    uint32_t sel_leaf = gpu_read_leaf_d(w, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
    uint32_t sib_leaf = gpu_read_leaf_d(w ^ 1u, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
    uint32_t out = a13_addressed_mux_tree(w, c_cfg.ram_addr_bits, sel_leaf, sib_leaf);
    st->mem_total_word_reads += 1ull;
    st->mem_total_junction_evals += static_cast<uint64_t>(c_cfg.evals_per_word_read);
    return out;
}

__device__ __forceinline__ uint32_t gpu_load_bytes_d(
    uint32_t ofs, uint32_t size,
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const uint32_t* __restrict__ page_table,
    ParticleWordD* ram_pool,
    Rv32GpuState* st
) {
    if (ofs + size > c_cfg.ram_bytes) {
        st->status_code = RV32_STATUS_RAM_OOB;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    uint32_t widx = ofs >> 2u;
    uint32_t lane = ofs & 3u;
    uint32_t w0 = gpu_a13_read_word_d(widx, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
    uint32_t val;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        uint32_t w1 = gpu_a13_read_word_d(widx + 1u, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) return val & 0xFFu;
    if (size == 2u) return val & 0xFFFFu;
    return val;
}

__device__ __forceinline__ bool gpu_write_word_masked_d(
    uint32_t word_idx, uint32_t val, uint32_t byte_mask,
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordD* ram_pool,
    Rv32GpuState* st
) {
    uint32_t w = word_idx & (c_cfg.ram_words - 1u);
    uint32_t bit_mask = 0u;
    uint64_t bits_written = 0ull;
    if (byte_mask & 1u) { bit_mask |= 0x000000FFu; bits_written += 8ull; }
    if (byte_mask & 2u) { bit_mask |= 0x0000FF00u; bits_written += 8ull; }
    if (byte_mask & 4u) { bit_mask |= 0x00FF0000u; bits_written += 8ull; }
    if (byte_mask & 8u) { bit_mask |= 0xFF000000u; bits_written += 8ull; }
    if (bit_mask == 0u) return true;

    uint32_t prev_word = (bit_mask == 0xFFFFFFFFu && c_cfg.erasure_mode == 0u)
        ? 0u
        : gpu_read_leaf_d(w, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);

    uint32_t pidx = w >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        if (st->allocated_pages >= c_cfg.pool_capacity_pages) {
            st->status_code = RV32_STATUS_POOL_EXHAUSTED;
            st->fault_addr = RV32_RAM_BASE_U + (w << 2u);
            return false;
        }
        phys_page = st->allocated_pages++;
        page_table[pidx] = phys_page;
        uint32_t pbase = phys_page << RV32_PAGE_SHIFT_U;
        for (uint32_t k = 0u; k < RV32_PAGE_WORDS_U; ++k) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    uint32_t next_word = (prev_word & ~bit_mask) | (val & bit_mask);
    uint32_t step = st->step_counter++;
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_d(next_word, w, step, c_dc, tab_th_all, sig_psi, sig_lam);
    st->mem_particle_encode_ops += 1ull;
    if (dirty_pages[pidx] == 0u) {
        dirty_pages[pidx] = 1u;
        st->dirty_pages += 1u;
    }
    if (c_cfg.erasure_mode == 0u) st->mem_discarded_bits += bits_written;
    else st->mem_retained_ancilla_bits += bits_written;
    st->mem_total_word_writes += 1ull;
    st->mem_total_junction_evals += bits_written;
    return true;
}

__device__ __forceinline__ bool gpu_store_bytes_d(
    uint32_t ofs, uint32_t size, uint32_t val,
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordD* ram_pool,
    Rv32GpuState* st
) {
    if (!rv32_store_preflight(ofs, size, page_table, st)) {
        return false;
    }
    uint32_t widx = ofs >> 2u;
    uint32_t lane = ofs & 3u;
    uint32_t raw_mask = (size == 1u) ? 0x1u : ((size == 2u) ? 0x3u : 0xFu);
    if (lane + size <= 4u) {
        return gpu_write_word_masked_d(widx, val << (lane * 8u), raw_mask << lane,
                                       tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, dirty_pages, ram_pool, st);
    } else {
        uint32_t mask0 = (raw_mask << lane) & 0xFu;
        uint32_t mask1 = (raw_mask >> (4u - lane)) & 0xFu;
        if (!gpu_write_word_masked_d(widx, val << (lane * 8u), mask0,
                                     tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, dirty_pages, ram_pool, st)) {
            return false;
        }
        return gpu_write_word_masked_d(widx + 1u, val >> ((4u - lane) * 8u), mask1,
                                       tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, dirty_pages, ram_pool, st);
    }
}

__global__ void rv32_cuda_write_bytes_h(
    WriteBytesParams wp,
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const uint8_t* __restrict__ src_bytes,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordH* ram_pool,
    Rv32GpuState* st
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t i = 0u;
    while (i < wp.byte_len && ((wp.base_ofs + i) & 3u) != 0u) {
        gpu_store_bytes_h(wp.base_ofs + i, 1u, static_cast<uint32_t>(src_bytes[i]),
                          tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
    while (i + 4u <= wp.byte_len) {
        uint32_t w = static_cast<uint32_t>(src_bytes[i]) | (static_cast<uint32_t>(src_bytes[i + 1u]) << 8u) |
                     (static_cast<uint32_t>(src_bytes[i + 2u]) << 16u) | (static_cast<uint32_t>(src_bytes[i + 3u]) << 24u);
        gpu_store_bytes_h(wp.base_ofs + i, 4u, w,
                          tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
        i += 4u;
    }
    while (i < wp.byte_len) {
        gpu_store_bytes_h(wp.base_ofs + i, 1u, static_cast<uint32_t>(src_bytes[i]),
                          tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
}

__global__ void rv32_cuda_write_bytes_d(
    WriteBytesParams wp,
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const uint8_t* __restrict__ src_bytes,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordD* ram_pool,
    Rv32GpuState* st
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t i = 0u;
    while (i < wp.byte_len && ((wp.base_ofs + i) & 3u) != 0u) {
        gpu_store_bytes_d(wp.base_ofs + i, 1u, static_cast<uint32_t>(src_bytes[i]),
                          tab_th_all, tab_psi_all, sig_psi, sig_lam,
                          page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
    while (i + 4u <= wp.byte_len) {
        uint32_t w = static_cast<uint32_t>(src_bytes[i]) | (static_cast<uint32_t>(src_bytes[i + 1u]) << 8u) |
                     (static_cast<uint32_t>(src_bytes[i + 2u]) << 16u) | (static_cast<uint32_t>(src_bytes[i + 3u]) << 24u);
        gpu_store_bytes_d(wp.base_ofs + i, 4u, w,
                          tab_th_all, tab_psi_all, sig_psi, sig_lam,
                          page_table, dirty_pages, ram_pool, st);
        i += 4u;
    }
    while (i < wp.byte_len) {
        gpu_store_bytes_d(wp.base_ofs + i, 1u, static_cast<uint32_t>(src_bytes[i]),
                          tab_th_all, tab_psi_all, sig_psi, sig_lam,
                          page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
}

// ============================================================================
// FUSED SINGLE-BLOCK MULTI-INSTRUCTION CUDA EXECUTION KERNEL (PASS H)
// Uses 32 KiB on-chip SMEM (`s_sig[32016]`) + __constant__ broadcast tables.
// ============================================================================
__global__ void rv32_cuda_step_fused_h(
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const GateEntry* __restrict__ gates_fetch,
    const GateEntry* __restrict__ gates_pre,
    const GateEntry* __restrict__ gates_post,
    const LatchEntry* __restrict__ latches,
    ParticleWordH* core_coords,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordH* ram_pool,
    const uint8_t* __restrict__ uart_rx_buf,
    uint8_t* uart_tx_buf,
    Rv32GpuState* st
) {
    __shared__ uint8_t s_sig[RV32_TG_SIG_CAP];
    __shared__ uint32_t s_bus_addr;
    __shared__ uint32_t s_bus_size;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_abort_cycle;
    __shared__ uint32_t s_base_step;

    const uint32_t tid  = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    for (uint32_t i = tid; i < c_cfg.total_signals; i += bdim) {
        s_sig[i] = 0u;
    }
    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = RV32_STATUS_OK;
        s_done = 0u;
        s_abort_cycle = 0u;
        if (st->insn_cyc_carry != 0u) {
            write_ext_u32_sm(s_sig, c_cfg.ext_instr_base, st->latched_ir_word);
        }
    }
    __syncthreads();

    const uint32_t max_insns = st->max_instructions;
    const uint32_t max_cycs  = st->max_cycles;

    while (s_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != RV32_STATUS_OK) {
                s_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = static_cast<uint32_t>(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
                s_sig[c_cfg.ext_const0] = 0u;
                s_sig[c_cfg.ext_const1] = 1u;
                s_sig[c_cfg.ext_phi1]   = 0u;
                s_sig[c_cfg.ext_phi2]   = 0u;
                s_sig[c_cfg.ext_meip]   = static_cast<uint8_t>(st->ext_meip & 1u);
            }
        }
        __syncthreads();
        if (s_done != 0u) break;

        // 1. Parallel decode of 51 authoritative core latch particle words -> s_sig[]
        for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
            uint32_t bits = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
            uint32_t base_li = w * 32u;
            uint32_t count = (c_cfg.total_latches - base_li < 32u) ? (c_cfg.total_latches - base_li) : 32u;
            for (uint32_t k = 0u; k < count; ++k) {
                uint8_t q = static_cast<uint8_t>((bits >> k) & 1u);
                LatchEntry L = latches[base_li + k];
                s_sig[L.q]  = q;
                s_sig[L.qb] = static_cast<uint8_t>(1u - q);
            }
        }
        if (tid == 0u) {
            st->core_particle_decode_ops += static_cast<uint64_t>(c_cfg.latch_words);
        }
        __syncthreads();

        // 2. Phase 1: comb_fetch (148 levels)
        eval_levelized_phase_sm(s_sig, gates_fetch, c_levels_fetch, c_cfg.num_levels_fetch, tid, bdim);

        if (tid == 0u) {
            if (s_sig[c_cfg.bus_need_fetch] != 0u) {
                uint32_t pc = read_latch_bits_u32_sm(s_sig, latches, c_cfg.pc_latch_offset, 32u);
                uint32_t ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                       tab_th, tab_psi, page_table, ram_pool, st);
                st->latched_ir_word = ir_word;
                write_ext_u32_sm(s_sig, c_cfg.ext_instr_base, ir_word);
            }
        }
        __syncthreads();

        // 3. Phase 2: comb_pre (271 levels)
        eval_levelized_phase_sm(s_sig, gates_pre, c_levels_pre, c_cfg.num_levels_pre, tid, bdim);

        if (tid == 0u) {
            uint32_t addr = read_wires_u32_sm(s_sig, c_cfg.bus_mem_addr);
            uint32_t sz_code = static_cast<uint32_t>(s_sig[c_cfg.bus_mem_size0]) |
                               (static_cast<uint32_t>(s_sig[c_cfg.bus_mem_size1]) << 1u);
            uint32_t size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            s_bus_addr = addr;
            s_bus_size = size;

            uint32_t mem_val = 0u;
            if (s_sig[c_cfg.bus_mem_read_ram] != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size,
                                           tab_th, tab_psi, page_table, ram_pool, st);
            } else if (s_sig[c_cfg.bus_mem_read_uart] != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            write_ext_u32_sm(s_sig, c_cfg.ext_mem_in_base, mem_val);
        }
        __syncthreads();

        // 4. Phase 3: comb_post (84 levels)
        eval_levelized_phase_sm(s_sig, gates_post, c_levels_post, c_cfg.num_levels_post, tid, bdim);

        if (tid == 0u) {
            s_abort_cycle = 0u;
            if (st->status_code == RV32_STATUS_RAM_OOB) {
                s_abort_cycle = 1u;
                s_done = 1u;
            } else if (s_sig[c_cfg.bus_mem_write_ram] != 0u) {
                uint32_t wdata = read_wires_u32_sm(s_sig, c_cfg.bus_mem_wdata);
                if (!gpu_store_bytes_h(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                       tab_th, tab_psi, page_table, dirty_pages, ram_pool, st)) {
                    // Abort cycle BEFORE latch settle & core re-encode so host can growPool() and retry atomically
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (s_sig[c_cfg.bus_mem_write_uart] != 0u) {
                uint32_t wdata = read_wires_u32_sm(s_sig, c_cfg.bus_mem_wdata);
                uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                if (!rv32_uart_emit_tx_byte(st, uart_tx_buf, ch)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (s_sig[c_cfg.bus_mem_write_syscon] != 0u) {
                uint32_t wdata = read_wires_u32_sm(s_sig, c_cfg.bus_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();
        if (s_abort_cycle != 0u) break;

        // 5. Phase 4: Exact 4-phase x 3-pass AQ-8R latch relaxation (1,621 latches in registers)
        settle_all_latches_4phase_sm(s_sig, latches, c_cfg.total_latches, c_cfg.ext_phi1, c_cfg.ext_phi2, tid, bdim);

        // 6. Parallel re-encode of settled latch Q bits into 51 authoritative GPU particle coords
        uint32_t base_step = s_base_step;
        for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
            uint32_t bits = 0u;
            uint32_t base_li = w * 32u;
            uint32_t count = (c_cfg.total_latches - base_li < 32u) ? (c_cfg.total_latches - base_li) : 32u;
            for (uint32_t k = 0u; k < count; ++k) {
                if (s_sig[latches[base_li + k].q] != 0u) {
                    bits |= (1u << k);
                }
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_hp, tab_th);
        }
        __threadfence_block();
        __syncthreads();

        // 7. Update cycle / instruction retirement counters & exact prompt/syscon triggers
        if (tid == 0u) {
            st->step_counter = base_step + c_cfg.latch_words;
            st->core_particle_encode_ops += static_cast<uint64_t>(c_cfg.latch_words);
            st->core_discarded_bits += static_cast<uint64_t>(c_cfg.total_latches);
            st->total_cycles += 1ull;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += static_cast<uint64_t>(c_cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += static_cast<uint64_t>(c_cfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            bool retired = (s_sig[c_cfg.bus_m_active] == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ull;
                st->batch_instructions += 1u;
                if (st->status_code == RV32_STATUS_OK) {
                    if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                        st->status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                        st->status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        ParticleWordH s0 = core_coords[0];
        st->last_core_coords[0] = s0.xv;
        st->last_core_coords[1] = s0.yv;
        st->last_core_coords[2] = s0.zv;
        st->last_core_coords[3] = s0.xr;
        st->last_core_coords[4] = s0.yr;
        st->last_core_coord_len = 5u;
    }
}

// ============================================================================
// FUSED SINGLE-BLOCK MULTI-INSTRUCTION CUDA EXECUTION KERNEL (PASS D)
// ============================================================================
__global__ void rv32_cuda_step_fused_d(
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const GateEntry* __restrict__ gates_fetch,
    const GateEntry* __restrict__ gates_pre,
    const GateEntry* __restrict__ gates_post,
    const LatchEntry* __restrict__ latches,
    ParticleWordD* core_coords,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordD* ram_pool,
    const uint8_t* __restrict__ uart_rx_buf,
    uint8_t* uart_tx_buf,
    Rv32GpuState* st
) {
    __shared__ uint8_t s_sig[RV32_TG_SIG_CAP];
    __shared__ uint32_t s_bus_addr;
    __shared__ uint32_t s_bus_size;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_abort_cycle;
    __shared__ uint32_t s_base_step;

    const uint32_t tid  = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    for (uint32_t i = tid; i < c_cfg.total_signals; i += bdim) {
        s_sig[i] = 0u;
    }
    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = RV32_STATUS_OK;
        s_done = 0u;
        s_abort_cycle = 0u;
        if (st->insn_cyc_carry != 0u) {
            write_ext_u32_sm(s_sig, c_cfg.ext_instr_base, st->latched_ir_word);
        }
    }
    __syncthreads();

    const uint32_t max_insns = st->max_instructions;
    const uint32_t max_cycs  = st->max_cycles;

    while (s_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != RV32_STATUS_OK) {
                s_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = static_cast<uint32_t>(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
                s_sig[c_cfg.ext_const0] = 0u;
                s_sig[c_cfg.ext_const1] = 1u;
                s_sig[c_cfg.ext_phi1]   = 0u;
                s_sig[c_cfg.ext_phi2]   = 0u;
                s_sig[c_cfg.ext_meip]   = static_cast<uint8_t>(st->ext_meip & 1u);
            }
        }
        __syncthreads();
        if (s_done != 0u) break;

        for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
            uint32_t bits = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w, c_dc, tab_psi_all, sig_psi, sig_lam);
            uint32_t base_li = w * 32u;
            uint32_t count = (c_cfg.total_latches - base_li < 32u) ? (c_cfg.total_latches - base_li) : 32u;
            for (uint32_t k = 0u; k < count; ++k) {
                uint8_t q = static_cast<uint8_t>((bits >> k) & 1u);
                LatchEntry L = latches[base_li + k];
                s_sig[L.q]  = q;
                s_sig[L.qb] = static_cast<uint8_t>(1u - q);
            }
        }
        if (tid == 0u) {
            st->core_particle_decode_ops += static_cast<uint64_t>(c_cfg.latch_words);
        }
        __syncthreads();

        eval_levelized_phase_sm(s_sig, gates_fetch, c_levels_fetch, c_cfg.num_levels_fetch, tid, bdim);

        if (tid == 0u) {
            if (s_sig[c_cfg.bus_need_fetch] != 0u) {
                uint32_t pc = read_latch_bits_u32_sm(s_sig, latches, c_cfg.pc_latch_offset, 32u);
                uint32_t ir_word = gpu_a13_read_word_d((pc - RV32_RAM_BASE_U) >> 2u,
                                                       tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                                       page_table, ram_pool, st);
                st->latched_ir_word = ir_word;
                write_ext_u32_sm(s_sig, c_cfg.ext_instr_base, ir_word);
            }
        }
        __syncthreads();

        eval_levelized_phase_sm(s_sig, gates_pre, c_levels_pre, c_cfg.num_levels_pre, tid, bdim);

        if (tid == 0u) {
            uint32_t addr = read_wires_u32_sm(s_sig, c_cfg.bus_mem_addr);
            uint32_t sz_code = static_cast<uint32_t>(s_sig[c_cfg.bus_mem_size0]) |
                               (static_cast<uint32_t>(s_sig[c_cfg.bus_mem_size1]) << 1u);
            uint32_t size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            s_bus_addr = addr;
            s_bus_size = size;

            uint32_t mem_val = 0u;
            if (s_sig[c_cfg.bus_mem_read_ram] != 0u) {
                mem_val = gpu_load_bytes_d(addr - RV32_RAM_BASE_U, size,
                                           tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                           page_table, ram_pool, st);
            } else if (s_sig[c_cfg.bus_mem_read_uart] != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            write_ext_u32_sm(s_sig, c_cfg.ext_mem_in_base, mem_val);
        }
        __syncthreads();

        eval_levelized_phase_sm(s_sig, gates_post, c_levels_post, c_cfg.num_levels_post, tid, bdim);

        if (tid == 0u) {
            s_abort_cycle = 0u;
            if (st->status_code == RV32_STATUS_RAM_OOB) {
                s_abort_cycle = 1u;
                s_done = 1u;
            } else if (s_sig[c_cfg.bus_mem_write_ram] != 0u) {
                uint32_t wdata = read_wires_u32_sm(s_sig, c_cfg.bus_mem_wdata);
                if (!gpu_store_bytes_d(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                       tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                       page_table, dirty_pages, ram_pool, st)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (s_sig[c_cfg.bus_mem_write_uart] != 0u) {
                uint32_t wdata = read_wires_u32_sm(s_sig, c_cfg.bus_mem_wdata);
                uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                if (!rv32_uart_emit_tx_byte(st, uart_tx_buf, ch)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (s_sig[c_cfg.bus_mem_write_syscon] != 0u) {
                uint32_t wdata = read_wires_u32_sm(s_sig, c_cfg.bus_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();
        if (s_abort_cycle != 0u) break;

        settle_all_latches_4phase_sm(s_sig, latches, c_cfg.total_latches, c_cfg.ext_phi1, c_cfg.ext_phi2, tid, bdim);

        uint32_t base_step = s_base_step;
        for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
            uint32_t bits = 0u;
            uint32_t base_li = w * 32u;
            uint32_t count = (c_cfg.total_latches - base_li < 32u) ? (c_cfg.total_latches - base_li) : 32u;
            for (uint32_t k = 0u; k < count; ++k) {
                if (s_sig[latches[base_li + k].q] != 0u) {
                    bits |= (1u << k);
                }
            }
            core_coords[w] = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_dc, tab_th_all, sig_psi, sig_lam);
        }
        __threadfence_block();
        __syncthreads();

        if (tid == 0u) {
            st->step_counter = base_step + c_cfg.latch_words;
            st->core_particle_encode_ops += static_cast<uint64_t>(c_cfg.latch_words);
            st->core_discarded_bits += static_cast<uint64_t>(c_cfg.total_latches);
            st->total_cycles += 1ull;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += static_cast<uint64_t>(c_cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += static_cast<uint64_t>(c_cfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            bool retired = (s_sig[c_cfg.bus_m_active] == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ull;
                st->batch_instructions += 1u;
                if (st->status_code == RV32_STATUS_OK) {
                    if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                        st->status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                        st->status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        ParticleWordD s0 = core_coords[0];
        st->last_core_coords[0] = s0.x0;
        st->last_core_coords[1] = s0.y0;
        st->last_core_coords[2] = s0.z0;
        st->last_core_coords[3] = s0.x1;
        st->last_core_coords[4] = s0.y1;
        st->last_core_coords[5] = s0.z1;
        st->last_core_coord_len = 6u;
    }
}

// ============================================================================
// STRICTLY READ-ONLY GPU SNAPSHOT & RAM EXPORT KERNELS
// ============================================================================
__device__ __forceinline__ uint32_t extract_bits_from_words(const uint32_t* words, uint32_t bit_offset, uint32_t width) {
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < width; ++i) {
        uint32_t li = bit_offset + i;
        if ((words[li >> 5u] >> (li & 31u)) & 1u) {
            v |= (1u << i);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t extract_u64_from_words(const uint32_t* words, uint32_t bit_offset) {
    uint64_t lo = static_cast<uint64_t>(extract_bits_from_words(words, bit_offset, 32u));
    uint64_t hi = static_cast<uint64_t>(extract_bits_from_words(words, bit_offset + 32u, 32u));
    return (hi << 32ull) | lo;
}

__device__ __forceinline__ void populate_snapshot_from_words(
    const Rv32GpuState* st,
    const uint32_t* words,
    Rv32ArchSnapshotGpu* snap
) {
    for (uint32_t r = 0u; r < 32u; ++r) {
        snap->x[r] = extract_bits_from_words(words, c_cfg.regs_latch_offset + r * 32u, 32u);
    }
    snap->pc = extract_bits_from_words(words, c_cfg.pc_latch_offset, 32u);
    snap->priv = extract_bits_from_words(words, c_cfg.priv_latch_offset, 1u);
    snap->wfi = extract_bits_from_words(words, c_cfg.wfi_latch_offset, 1u);
    snap->mstatus =
        (extract_bits_from_words(words, c_cfg.mstatus_mie_off, 1u) ? (1u << 3u) : 0u) |
        (extract_bits_from_words(words, c_cfg.mstatus_mpie_off, 1u) ? (1u << 7u) : 0u) |
        (extract_bits_from_words(words, c_cfg.mstatus_mpp_off, 1u) ? (3u << 11u) : 0u);
    snap->mie =
        (extract_bits_from_words(words, c_cfg.mie_msie_off, 1u) ? (1u << 3u) : 0u) |
        (extract_bits_from_words(words, c_cfg.mie_mtie_off, 1u) ? (1u << 7u) : 0u) |
        (extract_bits_from_words(words, c_cfg.mie_meie_off, 1u) ? (1u << 11u) : 0u);
    snap->mtvec =
        (extract_bits_from_words(words, c_cfg.mtvec_base_off, c_cfg.mtvec_base_width) << 2u) |
        extract_bits_from_words(words, c_cfg.mtvec_mode_off, 1u);
    snap->mcounteren = extract_bits_from_words(words, c_cfg.mcounteren_off, c_cfg.mcounteren_width);
    snap->mcountinhibit =
        (extract_bits_from_words(words, c_cfg.mcountinhibit_cy_off, 1u) ? 1u : 0u) |
        (extract_bits_from_words(words, c_cfg.mcountinhibit_ir_off, 1u) ? 4u : 0u);
    snap->mscratch = extract_bits_from_words(words, c_cfg.mscratch_off, 32u);
    snap->mepc = extract_bits_from_words(words, c_cfg.mepc_off, c_cfg.mepc_width) << 2u;
    snap->mcause = extract_bits_from_words(words, c_cfg.mcause_off, 32u);
    snap->mtval = extract_bits_from_words(words, c_cfg.mtval_off, 32u);
    snap->pad_align0 = 0u;
    snap->mcycle = extract_u64_from_words(words, c_cfg.mcycle_off);
    snap->minstret = extract_u64_from_words(words, c_cfg.minstret_off);
    snap->mtime = extract_u64_from_words(words, c_cfg.mtime_off);
    snap->mtimecmp = extract_u64_from_words(words, c_cfg.mtimecmp_off);
    snap->msip = extract_bits_from_words(words, c_cfg.msip_off, 1u);
    snap->lr_valid = extract_bits_from_words(words, c_cfg.lr_valid_off, 1u);
    snap->lr_addr = extract_bits_from_words(words, c_cfg.lr_addr_off, c_cfg.lr_addr_width) << 2u;
    snap->ext_meip = st->ext_meip;
    snap->uart_rx_valid = st->uart_rx_valid;
    snap->uart_rx_byte = st->uart_rx_byte;
    snap->uart_tx_valid = st->uart_tx_valid;
    snap->uart_tx_byte = st->uart_tx_byte;
    snap->syscon_val = st->syscon_val;
    snap->syscon_written = st->syscon_written;
}

__global__ void rv32_cuda_export_snapshot_h(
    const ChebEntryH* __restrict__ tab_psi,
    const ParticleWordH* __restrict__ core_coords,
    const Rv32GpuState* __restrict__ st,
    Rv32ArchSnapshotGpu* snap
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t words[RV32_LATCH_WORDS_U];
    for (uint32_t w = 0u; w < c_cfg.latch_words; ++w) {
        words[w] = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
    }
    populate_snapshot_from_words(st, words, snap);
}

__global__ void rv32_cuda_export_snapshot_d(
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const ParticleWordD* __restrict__ core_coords,
    const Rv32GpuState* __restrict__ st,
    Rv32ArchSnapshotGpu* snap
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t words[RV32_LATCH_WORDS_U];
    for (uint32_t w = 0u; w < c_cfg.latch_words; ++w) {
        words[w] = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w, c_dc, tab_psi_all, sig_psi, sig_lam);
    }
    populate_snapshot_from_words(st, words, snap);
}

__global__ void rv32_cuda_export_ram_range_h(
    uint32_t base_word, uint32_t word_count,
    const ChebEntryH* __restrict__ tab_psi,
    const uint32_t* __restrict__ page_table,
    const ParticleWordH* __restrict__ ram_pool,
    uint32_t* out_words
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= word_count) return;
    uint32_t widx = base_word + i;
    if (widx >= c_cfg.ram_words) {
        out_words[i] = 0u;
        return;
    }
    uint32_t pidx = widx >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        out_words[i] = 0u;
        return;
    }
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordH pw = ram_pool[pool_idx];
    out_words[i] = (pw.step == 0u) ? 0u : rv32_decode_word_h(pw, widx, c_hp, tab_psi);
}

__global__ void rv32_cuda_export_ram_range_d(
    uint32_t base_word, uint32_t word_count,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const uint32_t* __restrict__ page_table,
    const ParticleWordD* __restrict__ ram_pool,
    uint32_t* out_words
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= word_count) return;
    uint32_t widx = base_word + i;
    if (widx >= c_cfg.ram_words) {
        out_words[i] = 0u;
        return;
    }
    uint32_t pidx = widx >> RV32_PAGE_SHIFT_U;
    uint32_t phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        out_words[i] = 0u;
        return;
    }
    uint32_t pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordD pw = ram_pool[pool_idx];
    out_words[i] = (pw.step == 0u) ? 0u : rv32_decode_word_d(pw, widx, c_dc, tab_psi_all, sig_psi, sig_lam);
}

// ============================================================================
// DURABLE CHECKPOINT CORE LATCH EXPORT & GPU-PRIVATE RE-ENCODE RESTORE
// ============================================================================
__global__ void rv32_cuda_export_core_words_h(
    const ChebEntryH* __restrict__ tab_psi,
    const ParticleWordH* __restrict__ core_coords,
    uint32_t* out_core_words
) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < c_cfg.latch_words) {
        out_core_words[w] = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
    }
}

__global__ void rv32_cuda_export_core_words_d(
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const ParticleWordD* __restrict__ core_coords,
    uint32_t* out_core_words
) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < c_cfg.latch_words) {
        out_core_words[w] = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w, c_dc, tab_psi_all, sig_psi, sig_lam);
    }
}

__global__ void rv32_cuda_restore_core_words_h(
    const ChebEntryH* __restrict__ tab_th,
    const uint32_t* __restrict__ in_core_words,
    uint32_t base_step,
    ParticleWordH* core_coords,
    Rv32GpuState* st
) {
    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
        core_coords[w] = rv32_encode_word_h(in_core_words[w], RV32_CORE_SLOT_BASE + w, base_step + w, c_hp, tab_th);
    }
    __threadfence_block();
    __syncthreads();
    if (tid == 0u) {
        st->step_counter = base_step + c_cfg.latch_words;
        ParticleWordH s0 = core_coords[0];
        st->last_core_coords[0] = s0.xv;
        st->last_core_coords[1] = s0.yv;
        st->last_core_coords[2] = s0.zv;
        st->last_core_coords[3] = s0.xr;
        st->last_core_coords[4] = s0.yr;
        st->last_core_coord_len = 5u;
    }
}

__global__ void rv32_cuda_restore_core_words_d(
    const PassDFloat2* __restrict__ tab_th_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const uint32_t* __restrict__ in_core_words,
    uint32_t base_step,
    ParticleWordD* core_coords,
    Rv32GpuState* st
) {
    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    for (uint32_t w = tid; w < c_cfg.latch_words; w += bdim) {
        core_coords[w] = rv32_encode_word_d(in_core_words[w], RV32_CORE_SLOT_BASE + w, base_step + w, c_dc, tab_th_all, sig_psi, sig_lam);
    }
    __threadfence_block();
    __syncthreads();
    if (tid == 0u) {
        st->step_counter = base_step + c_cfg.latch_words;
        ParticleWordD s0 = core_coords[0];
        st->last_core_coords[0] = s0.x0;
        st->last_core_coords[1] = s0.y0;
        st->last_core_coords[2] = s0.z0;
        st->last_core_coords[3] = s0.x1;
        st->last_core_coords[4] = s0.y1;
        st->last_core_coords[5] = s0.z1;
        st->last_core_coord_len = 6u;
    }
}

#endif // __CUDACC__

} // namespace aquarius_cuda
