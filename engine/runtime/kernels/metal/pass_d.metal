// Pass D: Reusable Geometric Encode / Evolve / Decode + Theorem A10 Transition Kernels (Metal).
// Recovered from pinned aquarius-engine-opt/src/particles_compute_fused.cu.
// Preserves exact constants, TABLE_W=2048 linear FMA tables, atan2_fast_pos polynomial,
// world-frame (xw, yw, zl) circulation, A10 carry-trit prefix adders, and 464-eval Fib200.
#include <metal_stdlib>
using namespace metal;

constant float TAU_F           = 6.28318530717958647692f;
constant float PI_F            = 3.14159265358979323846f;
constant float HALF_PI_F       = 1.57079632679489661923f;
constant float INV_TAU_F       = 0.15915494309189533577f;
constant float R_VESSEL_F      = 1.60f;
constant float INV_R_VESSEL2_F = 1.0f / (1.60f * 1.60f);
constant float H_VESSEL_F      = 0.96f;
constant float INV_H_VESSEL_F  = 1.0f / 0.96f;
constant float R_RING_F        = 8.40f;
constant float DT_TAU_F        = (1.0f / 30.0f) * 2.4f;
constant float SWIRL_TURN_DT_F = ((3.14159265358979323846f / 6.0f) * ((1.0f / 30.0f) * 2.4f)) * 0.15915494309189533577f;
constant uint  TABLE_W         = 2048u;
constant float INV_TAU_TAB_F   = 0.15915494309189533577f * 2048.0f;

struct PassDConstants {
    float shell_a[5];
    float shell_inv_a[5];
    float shell_om_tdt[5];
    float vessel_cos[12];
    float vessel_sin[12];
    uint  n_machines;
    uint  n_steps;
    uint  step_offset;
    uint  mode_flags;
};

struct PassDGeometry {
    float aVal;
    float invA;
    float half_invA;
    float invH_invA;
    float om_tdt;
    float cn;
    float snp;
    float x_ring;
    float y_ring;
};

inline PassDGeometry load_shell_vessel(constant PassDConstants& c, uint shell, uint vessel) {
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

inline float lookup_f2_turns(device const float2* tab, float turns) {
    float u = turns * float(TABLE_W);
    float fl = floor(u);
    uint i0 = uint(int(fl)) & (TABLE_W - 1u);
    float frac = u - fl;
    float2 p = tab[i0];
    return fma(frac, p.y, p.x);
}

inline float atan2_fast_pos(float y, float x) {
    float ax = fabs(x);
    float ay = fabs(y);
    float mx = fmax(ax, ay);
    float mn = fmin(ax, ay);
    float a = mn / mx;
    float s = a * a;
    float r = fma(0.0208351f, s, -0.0851330f);
    r = fma(r, s, 0.1801410f);
    r = fma(r, s, -0.3302995f);
    r = fma(r, s, 0.9998660f);
    r = r * a;
    if (ay > ax) r = HALF_PI_F - r;
    if (x < 0.0f) r = PI_F - r;
    if (y < 0.0f) r = TAU_F - r;
    return r;
}

// Reusable ENCODE: word -> world-frame 3D particle position (xw, yw, zl)
template<int K, int BITS>
inline float3 encode_pass_d_word(
    uint word_in,
    float pb_t, float lb_t,
    float om_t, float sw_t,
    PassDGeometry g,
    device const float2* tab_th
) {
    constexpr float INV_K = 1.0f / float(K);
    constexpr uint MASK = uint(K - 1);
    uint kp = word_in & MASK;
    uint kl = (word_in >> uint(BITS)) & MASK;

    float psi_t = fma(float(kp), INV_K, pb_t) + om_t;
    float theta = lookup_f2_turns(tab_th, psi_t);
    float cs;
    float sn = sincos(theta, cs);
    float u = fmax(fma(-g.aVal, cs, 0.5f), 1e-6f);
    float rsu = rsqrt(u);
    float su = u * rsu;
    float w = (g.aVal * sn) * rsu;

    float lam_t = fma(float(kl), INV_K, lb_t) + sw_t;
    lam_t -= floor(lam_t);
    float csl;
    float snl = sincos(lam_t * TAU_F, csl);

    float suR = su * R_VESSEL_F;
    float xl = suR * snl;
    float yl = suR * csl;
    float zl = w * H_VESSEL_F;
    float xw = fma(xl, g.cn, fma(-yl, g.snp, g.x_ring));
    float yw = fma(xl, g.snp, fma(yl, g.cn, g.y_ring));
    return float3(xw, yw, zl);
}

// Reusable DECODE: world-frame 3D particle position (xw, yw, zl) -> word
template<int K, int BITS>
inline uint decode_pass_d_word(
    float3 pos,
    float pb_t, float lb_t,
    float om_t, float sw_t,
    PassDGeometry g,
    device const float2* tab_psi_t
) {
    float dx = pos.x - g.x_ring;
    float dy = pos.y - g.y_ring;
    float xl_r = fma(dx, g.cn, dy * g.snp);
    float yl_r = fma(-dx, g.snp, dy * g.cn);

    float lam_m_t = atan2_fast_pos(xl_r, yl_r) * INV_TAU_F;
    float tl = lam_m_t - (lb_t + sw_t);
    float frac_l = tl - floor(tl);
    int kl_rec = int(rint(frac_l * float(K)));
    if (kl_rec >= K) kl_rec = 0;

    float u_r = fma(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
    float u_rc = fmax(u_r, 1e-6f);
    float su_r = u_rc * rsqrt(u_rc);
    float cos_th = fma(-u_r, g.invA, g.half_invA);
    float sin_th = (pos.z * su_r) * g.invH_invA;
    float th_meas = atan2_fast_pos(sin_th, cos_th);

    float u_p = th_meas * INV_TAU_TAB_F;
    float fl_p = floor(u_p);
    uint j0 = uint(int(fl_p)) & (TABLE_W - 1u);
    float2 pp = tab_psi_t[j0];
    float psi_m_t = fma(u_p - fl_p, pp.y, pp.x);

    float tp = psi_m_t - (pb_t + om_t);
    float frac_p = tp - floor(tp);
    int kp_rec = int(rint(frac_p * float(K)));
    if (kp_rec >= K) kp_rec = 0;

    return uint(kp_rec) | (uint(kl_rec) << uint(BITS));
}

// Pure Theorem A10 carry-trit adders (zero native integer addition)
inline uint a10_trit_add8(uint a, uint b) {
    uint g = a & b;
    uint p = a ^ b;
    uint g0 = g, p0 = p;
    g0 |= p0 & (g0 << 1u); p0 &= (p0 << 1u);
    g0 |= p0 & (g0 << 2u); p0 &= (p0 << 2u);
    g0 |= p0 & (g0 << 4u);
    uint c_in = (g0 << 1u) & 0xFFu;
    return (p ^ c_in) & 0xFFu;
}

inline uint a10_trit_add32(uint a, uint b) {
    uint g = a & b;
    uint p = a ^ b;
    uint g0 = g, p0 = p;
    g0 |= p0 & (g0 << 1u);  p0 &= (p0 << 1u);
    g0 |= p0 & (g0 << 2u);  p0 &= (p0 << 2u);
    g0 |= p0 & (g0 << 4u);  p0 &= (p0 << 4u);
    g0 |= p0 & (g0 << 8u);  p0 &= (p0 << 8u);
    g0 |= p0 & (g0 << 16u);
    uint c_in = g0 << 1u;
    return p ^ c_in;
}

inline void extract_fib_ab(uint w0, uint w1, uint w2, uint w3, thread uint& a_out, thread uint& b_out) {
    a_out = ((w0 >>  6u) & 1u)        | (((w0 >> 14u) & 1u) << 1u) |
            (((w0 >> 22u) & 1u) << 2u) | (((w0 >> 30u) & 1u) << 3u) |
            (((w1 >>  6u) & 1u) << 4u) | (((w1 >> 14u) & 1u) << 5u) |
            (((w1 >> 22u) & 1u) << 6u) | (((w1 >> 30u) & 1u) << 7u);
    b_out = ((w2 >>  6u) & 1u)        | (((w2 >> 14u) & 1u) << 1u) |
            (((w2 >> 22u) & 1u) << 2u) | (((w2 >> 30u) & 1u) << 3u) |
            (((w3 >>  6u) & 1u) << 4u) | (((w3 >> 14u) & 1u) << 5u) |
            (((w3 >> 22u) & 1u) << 6u) | (((w3 >> 30u) & 1u) << 7u);
}

#include "fib200_a10.metal.inc"

// ============================================================================
// TWO-DISPATCH MATERIALIZED COORDINATE KERNELS (Persistent-Coordinate-Only Mode)
// ============================================================================
kernel void pass_d_add8_encode_coords(
    constant PassDConstants& c [[buffer(0)]],
    device const float2* tab_th_all [[buffer(1)]],
    device const float4* phase_base [[buffer(2)]], // pb_a, lb_a, pb_b, lb_b
    device const uint2*  state_ab [[buffer(3)]],
    device float4* coords_a [[buffer(4)]],
    device float4* coords_b [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= c.n_machines) return;
    uint shell = idx % 5u;
    uint vessel = (idx / 5u) % 12u;
    PassDGeometry g = load_shell_vessel(c, shell, vessel);
    device const float2* tab_th = tab_th_all + shell * TABLE_W;

    float sf = float((c.step_offset % 900u) + 1u);
    float om_t = sf * g.om_tdt; om_t -= floor(om_t);
    float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floor(sw_t);

    float4 pb = phase_base[idx];
    uint2 ab = state_ab[idx];
    float3 pa = encode_pass_d_word<16, 4>(ab.x, pb.x, pb.y, om_t, sw_t, g, tab_th);
    float3 pb3 = encode_pass_d_word<16, 4>(ab.y, pb.z, pb.w, om_t, sw_t, g, tab_th);
    coords_a[idx] = float4(pa, 0.0f);
    coords_b[idx] = float4(pb3, 0.0f);
}

// Persistent-coordinate-only transition: reads ONLY coords_a_in/coords_b_in, decodes,
// applies A10 carry-trit addition, and writes new materialized 3D world coords_a_out/coords_b_out!
kernel void pass_d_add8_persistent_coord_step(
    constant PassDConstants& c [[buffer(0)]],
    device const float2* tab_th_all [[buffer(1)]],
    device const float2* tab_psi_all [[buffer(2)]],
    device const float4* phase_base [[buffer(3)]],
    device const float4* coords_a_in [[buffer(4)]],
    device const float4* coords_b_in [[buffer(5)]],
    device float4* coords_a_out [[buffer(6)]],
    device float4* coords_b_out [[buffer(7)]],
    device uint2*  observed_ab [[buffer(8)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= c.n_machines) return;
    uint shell = idx % 5u;
    uint vessel = (idx / 5u) % 12u;
    PassDGeometry g = load_shell_vessel(c, shell, vessel);
    device const float2* tab_th = tab_th_all + shell * TABLE_W;
    device const float2* tab_psi = tab_psi_all + shell * TABLE_W;

    float sf_in = float((c.step_offset % 900u) + 1u);
    float om_in = sf_in * g.om_tdt; om_in -= floor(om_in);
    float sw_in = sf_in * SWIRL_TURN_DT_F; sw_in -= floor(sw_in);

    float4 pb = phase_base[idx];
    uint ra = decode_pass_d_word<16, 4>(coords_a_in[idx].xyz, pb.x, pb.y, om_in, sw_in, g, tab_psi);
    uint rb = decode_pass_d_word<16, 4>(coords_b_in[idx].xyz, pb.z, pb.w, om_in, sw_in, g, tab_psi);
    uint sum = a10_trit_add8(ra, rb);

    float sf_out = float(((c.step_offset + 1u) % 900u) + 1u);
    float om_out = sf_out * g.om_tdt; om_out -= floor(om_out);
    float sw_out = sf_out * SWIRL_TURN_DT_F; sw_out -= floor(sw_out);

    float3 pa_next = encode_pass_d_word<16, 4>(rb,  pb.x, pb.y, om_out, sw_out, g, tab_th);
    float3 pb_next = encode_pass_d_word<16, 4>(sum, pb.z, pb.w, om_out, sw_out, g, tab_th);
    coords_a_out[idx] = float4(pa_next, 0.0f);
    coords_b_out[idx] = float4(pb_next, 0.0f);
    observed_ab[idx]  = uint2(rb, sum);
}

// ============================================================================
// FUSED PACKED-COORDINATE-ROUNDTRIP KERNELS (Exact Pass D Measured Mode)
// ============================================================================
kernel void pass_d_add8_word_fused(
    constant PassDConstants& c [[buffer(0)]],
    device const float2* tab_th_all [[buffer(1)]],
    device const float2* tab_psi_all [[buffer(2)]],
    device const float4* phase_base [[buffer(3)]],
    device uint2* state_ab [[buffer(4)]],
    device float4* last_pos [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= c.n_machines) return;
    uint shell = idx % 5u;
    uint vessel = (idx / 5u) % 12u;
    PassDGeometry g = load_shell_vessel(c, shell, vessel);
    device const float2* tab_th = tab_th_all + shell * TABLE_W;
    device const float2* tab_psi = tab_psi_all + shell * TABLE_W;

    float4 pb = phase_base[idx];
    uint2 ab = state_ab[idx];
    uint a_val = ab.x & 0xFFu;
    uint b_val = ab.y & 0xFFu;
    float3 pos_b = float3(0.0f);
    uint step = 0u;

    for (uint cyc = 0u; cyc < c.n_steps; ++cyc) {
        step += 1u; if (step >= 900u) step = 0u;
        float sf = float(step + 1u);
        float om_t = sf * g.om_tdt; om_t -= floor(om_t);
        float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floor(sw_t);

        float3 pos_a = encode_pass_d_word<16, 4>(a_val, pb.x, pb.y, om_t, sw_t, g, tab_th);
        pos_b        = encode_pass_d_word<16, 4>(b_val, pb.z, pb.w, om_t, sw_t, g, tab_th);
        uint ra = decode_pass_d_word<16, 4>(pos_a, pb.x, pb.y, om_t, sw_t, g, tab_psi);
        uint rb = decode_pass_d_word<16, 4>(pos_b, pb.z, pb.w, om_t, sw_t, g, tab_psi);

        uint sum = a10_trit_add8(ra, rb);
        a_val = rb;
        b_val = sum;
    }

    state_ab[idx] = uint2(a_val, b_val);
    last_pos[idx] = float4(pos_b, 0.0f);
}

kernel void pass_d_add32_word_fused(
    constant PassDConstants& c [[buffer(0)]],
    device const float2* tab_th_all [[buffer(1)]],
    device const float2* tab_psi_all [[buffer(2)]],
    device const float4* phase_base [[buffer(3)]],
    device uint2* state_ab [[buffer(4)]],
    device float4* last_pos [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= c.n_machines) return;
    uint shell = idx % 5u;
    uint vessel = (idx / 5u) % 12u;
    PassDGeometry g = load_shell_vessel(c, shell, vessel);
    device const float2* tab_th = tab_th_all + shell * TABLE_W;
    device const float2* tab_psi = tab_psi_all + shell * TABLE_W;

    float4 pb = phase_base[idx];
    float pb_a0 = pb.x, lb_a0 = pb.y, pb_b0 = pb.z, lb_b0 = pb.w;
    float pb_a1 = pb_a0 + 0.3712f; pb_a1 -= floor(pb_a1);
    float lb_a1 = lb_a0 + 0.6180f; lb_a1 -= floor(lb_a1);
    float pb_b1 = pb_b0 + 0.2931f; pb_b1 -= floor(pb_b1);
    float lb_b1 = lb_b0 + 0.7321f; lb_b1 -= floor(lb_b1);

    uint2 ab = state_ab[idx];
    uint a_val = ab.x;
    uint b_val = ab.y;
    float3 pos_b1 = float3(0.0f);
    uint step = 0u;

    for (uint cyc = 0u; cyc < c.n_steps; ++cyc) {
        step += 1u; if (step >= 900u) step = 0u;
        float sf = float(step + 1u);
        float om_t = sf * g.om_tdt; om_t -= floor(om_t);
        float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floor(sw_t);

        float3 pa0 = encode_pass_d_word<256, 8>(a_val & 0xFFFFu, pb_a0, lb_a0, om_t, sw_t, g, tab_th);
        float3 pa1 = encode_pass_d_word<256, 8>(a_val >> 16u,    pb_a1, lb_a1, om_t, sw_t, g, tab_th);
        float3 pb0 = encode_pass_d_word<256, 8>(b_val & 0xFFFFu, pb_b0, lb_b0, om_t, sw_t, g, tab_th);
        pos_b1     = encode_pass_d_word<256, 8>(b_val >> 16u,    pb_b1, lb_b1, om_t, sw_t, g, tab_th);

        uint ra_lo = decode_pass_d_word<256, 8>(pa0,    pb_a0, lb_a0, om_t, sw_t, g, tab_psi);
        uint ra_hi = decode_pass_d_word<256, 8>(pa1,    pb_a1, lb_a1, om_t, sw_t, g, tab_psi);
        uint rb_lo = decode_pass_d_word<256, 8>(pb0,    pb_b0, lb_b0, om_t, sw_t, g, tab_psi);
        uint rb_hi = decode_pass_d_word<256, 8>(pos_b1, pb_b1, lb_b1, om_t, sw_t, g, tab_psi);

        uint ra = ra_lo | (ra_hi << 16u);
        uint rb = rb_lo | (rb_hi << 16u);
        uint sum = a10_trit_add32(ra, rb);
        a_val = rb;
        b_val = sum;
    }

    state_ab[idx] = uint2(a_val, b_val);
    last_pos[idx] = float4(pos_b1, 0.0f);
}

inline uint rw_word_2particles_16b_metal(
    uint word_in, uint p_idx,
    float pm, float lm, float om_t, float sw_t,
    PassDGeometry g,
    device const float* sig_psi, device const float* sig_lam,
    device const float2* tab_th, device const float2* tab_psi
) {
    float pb0 = pm + sig_psi[p_idx];       pb0 -= floor(pb0);
    float lb0 = lm + sig_lam[p_idx];       lb0 -= floor(lb0);
    float pb1 = pm + sig_psi[p_idx + 1u];  pb1 -= floor(pb1);
    float lb1 = lm + sig_lam[p_idx + 1u];  lb1 -= floor(lb1);
    float3 p0 = encode_pass_d_word<256, 8>(word_in & 0xFFFFu, pb0, lb0, om_t, sw_t, g, tab_th);
    float3 p1 = encode_pass_d_word<256, 8>(word_in >> 16u,    pb1, lb1, om_t, sw_t, g, tab_th);
    uint lo = decode_pass_d_word<256, 8>(p0, pb0, lb0, om_t, sw_t, g, tab_psi);
    uint hi = decode_pass_d_word<256, 8>(p1, pb1, lb1, om_t, sw_t, g, tab_psi);
    return lo | (hi << 16u);
}

kernel void pass_d_fib200_packed13(
    constant PassDConstants& c [[buffer(0)]],
    device const float2* tab_th_all [[buffer(1)]],
    device const float2* tab_psi_all [[buffer(2)]],
    device const float*  sig_psi [[buffer(3)]],
    device const float*  sig_lam [[buffer(4)]],
    device const float2* pm_lm [[buffer(5)]],
    device uint*         state_words [[buffer(6)]],
    device uint2*        out_ab [[buffer(7)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= c.n_machines) return;
    uint shell = idx % 5u;
    uint vessel = (idx / 5u) % 12u;
    PassDGeometry g = load_shell_vessel(c, shell, vessel);
    device const float2* tab_th = tab_th_all + shell * TABLE_W;
    device const float2* tab_psi = tab_psi_all + shell * TABLE_W;

    float2 pmlm = pm_lm[idx];
    float pm = pmlm.x, lm = pmlm.y;
    uint base = idx * 7u;
    uint w0 = state_words[base + 0u];
    uint w1 = state_words[base + 1u];
    uint w2 = state_words[base + 2u];
    uint w3 = state_words[base + 3u];
    uint w4 = state_words[base + 4u];
    uint w5 = state_words[base + 5u];
    uint w6 = state_words[base + 6u];
    uint step = 0u;

    for (uint tk = 0u; tk < c.n_steps; ++tk) {
        step += 1u; if (step >= 900u) step = 0u;
        float sf = float(step + 1u);
        float om_t = sf * g.om_tdt; om_t -= floor(om_t);
        float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floor(sw_t);

        w0 = rw_word_2particles_16b_metal(w0,  0u, pm, lm, om_t, sw_t, g, sig_psi, sig_lam, tab_th, tab_psi);
        w1 = rw_word_2particles_16b_metal(w1,  2u, pm, lm, om_t, sw_t, g, sig_psi, sig_lam, tab_th, tab_psi);
        w2 = rw_word_2particles_16b_metal(w2,  4u, pm, lm, om_t, sw_t, g, sig_psi, sig_lam, tab_th, tab_psi);
        w3 = rw_word_2particles_16b_metal(w3,  6u, pm, lm, om_t, sw_t, g, sig_psi, sig_lam, tab_th, tab_psi);
        w4 = rw_word_2particles_16b_metal(w4,  8u, pm, lm, om_t, sw_t, g, sig_psi, sig_lam, tab_th, tab_psi);
        w5 = rw_word_2particles_16b_metal(w5, 10u, pm, lm, om_t, sw_t, g, sig_psi, sig_lam, tab_th, tab_psi);

        float pb12 = pm + sig_psi[12]; pb12 -= floor(pb12);
        float lb12 = lm + sig_lam[12]; lb12 -= floor(lb12);
        float3 p12 = encode_pass_d_word<256, 8>(w6 & 0xFFu, pb12, lb12, om_t, sw_t, g, tab_th);
        w6 = decode_pass_d_word<256, 8>(p12, pb12, lb12, om_t, sw_t, g, tab_psi) & 0xFFu;

        eval_fib200_a10_464(w0, w1, w2, w3, w4, w5, w6);
    }

    state_words[base + 0u] = w0;
    state_words[base + 1u] = w1;
    state_words[base + 2u] = w2;
    state_words[base + 3u] = w3;
    state_words[base + 4u] = w4;
    state_words[base + 5u] = w5;
    state_words[base + 6u] = w6;

    uint ra = 0u, rb = 0u;
    extract_fib_ab(w0, w1, w2, w3, ra, rb);
    out_ab[idx] = uint2(ra, rb);
}
