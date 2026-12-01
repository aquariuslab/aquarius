// Pass G & Pass H: Reusable Local-Frame EFT + Even/Odd Deg-6 Chebyshev Particle Kernels (Metal).
// Recovered from pinned aquarius-engine-opt/src/particles_pass_g.cu & particles_pass_h.cu.
// Preserves exact constants, ChebEntryG/ChebEntryH 16-byte layouts, TwoProd/FastTwoSum EFT,
// 0.5-ULP octant minimax sincos & deg-15 arcsin atan2, and branchless Z/12 vessel decode.
#include <metal_stdlib>
using namespace metal;

constant float A_MIN = 0.12f;
constant float A_MAX = 0.40f;
constant float TWO32_F = 4294967296.0f;
constant float TAU_OVER_2_32_F = 1.46291811997656396e-09f;
constant float TAN15_F = 0.26794919243112270647f;
constant float TAN75_F = 3.73205080756887729353f;
constant float INV_AUX_SCALE_F = 1.0f / 65536.0f;
constant uint  W_HALF = 1024u;
constant uint  SWIRL_U32_DT = 28633115u;

struct ChebEntryG {
    float b0;
    float b1;
    short q2;
    short q3;
    half2 aux;
};

struct ChebEntryH {
    float b0;
    float b1;
    short q2;
    short q3;
    half  h4;
    char  aux0;
    char  aux1;
};

struct PassGParams {
    float poly_om[5];
    float r_params[2];
    float q_scales[4];
    float v_xring[12];
    float v_yring[12];
    uint  N;
    uint  n_cycles;
    uint  Bp;
    uint  Bl;
    uint  Ks;
    uint  use_vessel;
};

struct PassHParams {
    float poly_om[5];
    float r_params[2];
    float scales[10];
    float v_xring[12];
    float v_yring[12];
    uint  N;
    uint  n_cycles;
    uint  Bp;
    uint  Bl;
    uint  Ks;
    uint  use_vessel;
};

struct LocalParticleState {
    uint kp;
    uint kl;
    uint sh;
    uint sec;
};

struct LocalCoords5D {
    float xv;
    float yv;
    float zv;
    float xr;
    float yr;
};

inline float rsqrt_nr(float x) {
    float y = rsqrt(x);
    return fma(y, fma(-0.5f * x, y * y, 0.5f), y);
}

inline void sincos_u32_exact(uint t_u, thread float& sn, thread float& cs) {
    uint q = (t_u + 0x20000000u) >> 30u;
    int oct_i = as_type<int>(t_u - (q << 30u));
    float r = float(oct_i) * TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fma(s0, r2, -1.666665069e-01f);
    s0 = fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fma(c0, r2, 4.166661575e-02f);
    c0 = fma(c0, r2, -5.000000000e-01f);
    c0 = fma(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    sn = s_out;
    cs = c_out;
}

inline uint atan2_u32_from_invnorm(float y, float x, float inv_norm) {
    float ax = fabs(x);
    float ay = fabs(y);
    float mn = fmin(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = fma(7.653258400e+07f, s, -6.428676800e+07f);
    r = fma(r, s, 5.347457200e+07f);
    r = fma(r, s, 1.081940600e+07f);
    r = fma(r, s, 3.187889800e+07f);
    r = fma(r, s, 5.117748800e+07f);
    r = fma(r, s, 1.139297760e+08f);
    r = fma(r, s, 6.835652480e+08f);
    uint r_u = uint(int(rint(r * mn)));
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

inline uint decode_vessel_sec(float xr, float yr) {
    float ax = fabs(xr);
    float ay = fabs(yr);
    int q = int(ay >= TAN15_F * ax) + int(ay >= ax) + int(ay >= TAN75_F * ax);
    if (xr >= 0.0f) {
        return uint((yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q)));
    } else {
        return uint((yr >= 0.0f) ? (6 - q) : (6 + q));
    }
}

inline uint eval_om_u32_arr(constant float* poly_om, float z) {
    float p = poly_om[0];
    p = fma(p, z, poly_om[1]);
    p = fma(p, z, poly_om[2]);
    p = fma(p, z, poly_om[3]);
    p = fma(p, z, poly_om[4]);
    return uint(int(rint(p)));
}

// ============================================================================
// PASS G: Even/Odd Deg-6 Chebyshev + Shared-RSQRT Local-Frame Encode/Decode
// ============================================================================
inline float eval_cheb6_eo_g(
    uint t_u, float z, float a_over_r, bool is_psi,
    constant float* q_scales,
    device const ChebEntryG* tab
) {
    uint neg = t_u >> 31u;
    uint tf_u = t_u ^ uint(as_type<int>(t_u) >> 31);
    uint i0 = tf_u >> 21u;
    uint i1 = (i0 + 1u) & (W_HALF - 1u);
    float fr = float(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);

    ChebEntryG e0 = tab[i0];
    ChebEntryG e1 = tab[i1];
    bool is_odd = (i0 & 1u) != 0u;
    float2 b45 = float2(is_odd ? e1.aux : e0.aux);
    float2 b6c = float2(is_odd ? e0.aux : e1.aux);

    float c0 = fma(fr, e1.b0 - e0.b0, e0.b0);
    c0 = fma(fr * (fr - 1.0f), b6c.y * INV_AUX_SCALE_F, c0);
    float c1 = fma(fr, e1.b1 - e0.b1, e0.b1);
    float s2 = is_psi ? q_scales[2] : q_scales[0];
    float s3 = is_psi ? q_scales[3] : q_scales[1];
    float c2 = fma(fr, float(int(e1.q2) - int(e0.q2)), float(e0.q2)) * s2;
    float c3 = fma(fr, float(int(e1.q3) - int(e0.q3)), float(e0.q3)) * s3;

    float two_z = 2.0f * z;
    float r6s = b6c.x;
    float r5s = fma(two_z, r6s, b45.y);
    float r4s = fma(two_z, r5s, b45.x - r6s);
    float r4 = r4s * INV_AUX_SCALE_F;
    float r3 = fma(two_z, r4, fma(-INV_AUX_SCALE_F, r5s, c3));
    float r2 = fma(two_z, r3, c2 - r4);
    float r1 = fma(two_z, r2, c1 - r3);
    float val = fma(z, r1, c0 - r2) * a_over_r;
    return neg ? -val : val;
}

inline LocalCoords5D encode_pass_g(
    LocalParticleState st, uint pb_u, uint lb_u, uint step_u,
    constant PassGParams& p, device const ChebEntryG* tab_th,
    thread uint& psi_u_out, thread uint& lam_u_out, thread float& aVal_out
) {
    float DA = (A_MAX - A_MIN) / float(p.Ks - 1u);
    uint P_SHIFT = 32u - p.Bp;
    uint L_SHIFT = 32u - p.Bl;

    float aVal = fma(float(st.sh), DA, A_MIN);
    float oma = 0.5f - aVal;
    float inv_r_w = rsqrt(oma);
    float r_w = oma * inv_r_w;
    float z_w = (r_w - p.r_params[0]) * p.r_params[1];
    uint om_u = eval_om_u32_arr(p.poly_om, z_w);

    uint psi_u = pb_u + step_u * om_u + (st.kp << P_SHIFT);
    uint sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint lam_u = sw_base + (st.kl << L_SHIFT);

    float dth_t = eval_cheb6_eo_g(psi_u, z_w, aVal * inv_r_w, false, p.q_scales, tab_th);
    uint th_u = psi_u + uint(int(rint(dth_t * TWO32_F)));

    float sn, cs, snl, csl;
    sincos_u32_exact(th_u, sn, cs);
    sincos_u32_exact(lam_u, snl, csl);

    float u = fmax(fma(-aVal, cs, 0.5f), 1e-6f);
    float rsu = rsqrt(u);
    rsu = rsu * fma(-0.5f * u, rsu * rsu, 1.5f);
    float su = u * rsu;
    float w = (aVal * sn) * rsu;

    psi_u_out = psi_u;
    lam_u_out = lam_u;
    aVal_out = aVal;

    LocalCoords5D out;
    out.xv = su * snl;
    out.yv = su * csl;
    out.zv = w;
    out.xr = p.use_vessel ? p.v_xring[st.sec] : 0.0f;
    out.yr = p.use_vessel ? p.v_yring[st.sec] : 0.0f;
    return out;
}

inline LocalParticleState decode_pass_g(
    LocalCoords5D c, uint pb_u, uint lb_u, uint step_u,
    constant PassGParams& p, device const ChebEntryG* tab_psi,
    thread uint& psi_m_out, thread uint& lam_m_out, thread float& a_meas_out
) {
    float DA = (A_MAX - A_MIN) / float(p.Ks - 1u);
    float INV_DA = float(p.Ks - 1u) / (A_MAX - A_MIN);
    uint KP_MASK = (1u << p.Bp) - 1u;
    uint KL_MASK = (1u << p.Bl) - 1u;
    uint P_SHIFT = 32u - p.Bp;
    uint L_SHIFT = 32u - p.Bl;
    uint P_HALF = 1u << (31u - p.Bp);
    uint L_HALF = 1u << (31u - p.Bl);

    float u_r = fma(c.xv, c.xv, c.yv * c.yv);
    float inv_r = rsqrt(fmax(u_r, 1e-12f));
    inv_r = inv_r * fma(-0.5f * u_r, inv_r * inv_r, 1.5f);
    float su_r = u_r * inv_r;
    float du = 0.5f - u_r;

    float a2 = fma(du, du, u_r * c.zv * c.zv);
    float inv_a = rsqrt(fmax(a2, 1e-12f));
    inv_a = inv_a * fma(-0.5f * a2, inv_a * inv_a, 1.5f);
    float a_meas = a2 * inv_a;

    int sh_i = int(rint((a_meas - A_MIN) * INV_DA));
    sh_i = clamp(sh_i, 0, int(p.Ks) - 1);
    uint sh_rec = uint(sh_i);

    uint sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint lam_m_u = atan2_u32_from_invnorm(c.xv, c.yv, inv_r);
    uint kl_rec = ((lam_m_u - sw_base + L_HALF) >> L_SHIFT) & KL_MASK;

    uint th_m_u = atan2_u32_from_invnorm(c.zv * su_r, du, inv_a);
    float a_rec = fma(float(sh_rec), DA, A_MIN);
    float oma_r = 0.5f - a_rec;
    float inv_r_r = rsqrt(oma_r);
    float r_r = oma_r * inv_r_r;
    float z_r = (r_r - p.r_params[0]) * p.r_params[1];
    float dpsi_t = eval_cheb6_eo_g(th_m_u, z_r, a_rec * inv_r_r, true, p.q_scales, tab_psi);
    uint psi_m_u = th_m_u + uint(int(rint(dpsi_t * TWO32_F)));
    uint om_u_r = eval_om_u32_arr(p.poly_om, z_r);
    uint kp_rec = ((psi_m_u - (pb_u + step_u * om_u_r) + P_HALF) >> P_SHIFT) & KP_MASK;

    psi_m_out = psi_m_u;
    lam_m_out = lam_m_u;
    a_meas_out = a_meas;

    LocalParticleState out;
    out.kp = kp_rec;
    out.kl = kl_rec;
    out.sh = sh_rec;
    out.sec = p.use_vessel ? decode_vessel_sec(c.xr, c.yr) : 0u;
    return out;
}

// ============================================================================
// PASS H (v2): EFT Meridional Arithmetic + Pre-Scaled 2^32 ChebEntryH
// ============================================================================
inline int eval_cheb6_h(
    uint t_u, float z, float a_over_r, bool is_psi,
    constant float* scales,
    device const ChebEntryH* tab
) {
    uint sb = is_psi ? 5u : 0u;
    uint neg = t_u >> 31u;
    uint tf_u = t_u ^ uint(as_type<int>(t_u) >> 31);
    uint i0 = tf_u >> 21u;
    uint i1 = (i0 + 1u) & (W_HALF - 1u);
    float fr = float(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);
    bool is_odd = (i0 & 1u) != 0u;

    ChebEntryH e0 = tab[i0];
    ChebEntryH e1 = tab[i1];

    char b5_i  = is_odd ? e1.aux0 : e0.aux0;
    char b6_i  = is_odd ? e1.aux1 : e0.aux1;
    char d20_i = is_odd ? e0.aux0 : e1.aux0;

    float b5  = float(b5_i)  * scales[sb + 2u];
    float b6  = float(b6_i)  * scales[sb + 3u];
    float d20 = float(d20_i) * scales[sb + 4u];

    float q2_0 = float(e0.q2), q2_1 = float(e1.q2);
    float q3_0 = float(e0.q3), q3_1 = float(e1.q3);
    float h4_0 = float(e0.h4), h4_1 = float(e1.h4);

    float c0 = fma(fr * (fr - 1.0f), d20, fma(fr, e1.b0 - e0.b0, e0.b0));
    float c1 = fma(fr, e1.b1 - e0.b1, e0.b1);
    float c2 = fma(fr, q2_1 - q2_0, q2_0) * scales[sb + 0u];
    float c3 = fma(fr, q3_1 - q3_0, q3_0) * scales[sb + 1u];
    float c4 = fma(fr, h4_1 - h4_0, h4_0) * 65536.0f;

    float two_z = 2.0f * z;
    float r5 = fma(two_z, b6, b5);
    float r4 = fma(two_z, r5, c4 - b6);
    float r3 = fma(two_z, r4, c3 - r5);
    float r2 = fma(two_z, r3, c2 - r4);
    float r1 = fma(two_z, r2, c1 - r3);
    float val = fma(z, r1, c0 - r2) * a_over_r;
    return int(rint(neg ? -val : val));
}

inline LocalCoords5D encode_pass_h(
    LocalParticleState st, uint pb_u, uint lb_u, uint step_u,
    constant PassHParams& p, device const ChebEntryH* tab_th,
    thread uint& psi_u_out, thread uint& lam_u_out, thread float& aVal_out
) {
    float DA = (A_MAX - A_MIN) / float(p.Ks - 1u);
    uint P_SHIFT = 32u - p.Bp;
    uint L_SHIFT = 32u - p.Bl;

    float aVal = fma(float(st.sh), DA, A_MIN);
    float oma = 0.5f - aVal;
    float inv_r_w = rsqrt(oma);
    float z_w = (oma * inv_r_w - p.r_params[0]) * p.r_params[1];
    uint om_u = eval_om_u32_arr(p.poly_om, z_w);

    uint psi_u = pb_u + step_u * om_u + (st.kp << P_SHIFT);
    uint sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint lam_u = sw_base + (st.kl << L_SHIFT);

    uint th_u = psi_u + uint(eval_cheb6_h(psi_u, z_w, aVal * inv_r_w, false, p.scales, tab_th));

    float sn, cs, snl, csl;
    sincos_u32_exact(th_u, sn, cs);
    sincos_u32_exact(lam_u, snl, csl);

    // EFT u = 0.5 - aVal*cs via TwoProd + FastTwoSum
    float p_hi = -aVal * cs;
    float p_lo = fma(-aVal, cs, -p_hi);
    float u_hi = 0.5f + p_hi;
    float u_lo = ((0.5f - u_hi) + p_hi) + p_lo;

    // EFT sqrt(u_hi + u_lo) -> (su_hi, su_lo)
    float rsu = rsqrt_nr(u_hi);
    float su_hi = u_hi * rsu;
    float su_lo = 0.5f * rsu * (fma(-su_hi, su_hi, u_hi) + u_lo);

    psi_u_out = psi_u;
    lam_u_out = lam_u;
    aVal_out = aVal;

    LocalCoords5D out;
    out.xv = fma(su_hi, snl, su_lo * snl);
    out.yv = fma(su_hi, csl, su_lo * csl);
    out.zv = (aVal * sn) * rsu;
    out.xr = p.use_vessel ? p.v_xring[st.sec] : 0.0f;
    out.yr = p.use_vessel ? p.v_yring[st.sec] : 0.0f;
    return out;
}

inline LocalParticleState decode_pass_h(
    LocalCoords5D c, uint pb_u, uint lb_u, uint step_u,
    constant PassHParams& p, device const ChebEntryH* tab_psi,
    thread uint& psi_m_out, thread uint& lam_m_out, thread float& a_meas_out
) {
    float DA = (A_MAX - A_MIN) / float(p.Ks - 1u);
    float INV_DA = float(p.Ks - 1u) / (A_MAX - A_MIN);
    float NEG_AMIN_INV_DA = -A_MIN * INV_DA;
    uint KP_MASK = (1u << p.Bp) - 1u;
    uint KL_MASK = (1u << p.Bl) - 1u;
    uint P_SHIFT = 32u - p.Bp;
    uint L_SHIFT = 32u - p.Bl;
    uint P_HALF = 1u << (31u - p.Bp);
    uint L_HALF = 1u << (31u - p.Bl);

    // EFT 0.5 - (xv^2 + yv^2)
    float px_hi = c.xv * c.xv;
    float px_lo = fma(c.xv, c.xv, -px_hi);
    float py_hi = c.yv * c.yv;
    float py_lo = fma(c.yv, c.yv, -py_hi);
    float mx_p = fmax(px_hi, py_hi);
    float mn_p = fmin(px_hi, py_hi);
    float s_u = mx_p + mn_p;
    float u_lo_r = (mn_p - (s_u - mx_p)) + (px_lo + py_lo);

    float du_hi = 0.5f - s_u;
    float du_lo = ((0.5f - du_hi) - s_u) - u_lo_r;
    float d_hi = du_hi + du_lo;
    float d_lo = du_lo - (d_hi - du_hi);

    float u_r = s_u + u_lo_r;
    float zv2 = c.zv * c.zv;
    float a2 = fma(d_hi, d_hi, fma(2.0f * d_hi, d_lo, fma(u_lo_r, zv2, s_u * zv2)));

    float inv_r = rsqrt_nr(u_r);
    float inv_a = rsqrt_nr(a2);

    float y_th = c.zv * (u_r * inv_r);
    float a_m0 = a2 * inv_a;
    float a_meas = fma(0.5f * inv_a, fma(-a_m0, a_m0, a2), a_m0);

    int sh_i = int(rint(fma(a_meas, INV_DA, NEG_AMIN_INV_DA)));
    sh_i = clamp(sh_i, 0, int(p.Ks) - 1);
    uint sh_rec = uint(sh_i);

    uint sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint lam_m_u = atan2_u32_from_invnorm(c.xv, c.yv, inv_r);
    uint kl_rec = ((lam_m_u - sw_base + L_HALF) >> L_SHIFT) & KL_MASK;

    uint th_m_u = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
    float a_rec = fma(float(sh_rec), DA, A_MIN);
    float oma_r = 0.5f - a_rec;
    float inv_r_r = rsqrt(oma_r);
    float z_r = (oma_r * inv_r_r - p.r_params[0]) * p.r_params[1];
    uint psi_m_u = th_m_u + uint(eval_cheb6_h(th_m_u, z_r, a_rec * inv_r_r, true, p.scales, tab_psi));
    uint om_u_r = eval_om_u32_arr(p.poly_om, z_r);
    uint kp_rec = ((psi_m_u - (pb_u + step_u * om_u_r) + P_HALF) >> P_SHIFT) & KP_MASK;

    psi_m_out = psi_m_u;
    lam_m_out = lam_m_u;
    a_meas_out = a_meas;

    LocalParticleState out;
    out.kp = kp_rec;
    out.kl = kl_rec;
    out.sh = sh_rec;
    out.sec = p.use_vessel ? decode_vessel_sec(c.xr, c.yr) : 0u;
    return out;
}

// ============================================================================
// TWO-DISPATCH MATERIALIZED COORDINATE KERNELS (Guarantees 0 Short-Circuiting)
// ============================================================================
kernel void pass_g_encode_step(
    constant PassGParams& p [[buffer(0)]],
    device const uint* pb_u_in [[buffer(1)]],
    device const uint* lb_u_in [[buffer(2)]],
    device const ulong* state_in [[buffer(3)]],
    device const ChebEntryG* tab_th [[buffer(4)]],
    device float4* coords_xyz [[buffer(5)]],
    device float2* coords_ring [[buffer(6)]],
    device uint2*  ref_angles [[buffer(7)]],
    device float*  ref_a [[buffer(8)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.N) return;
    ulong packed = state_in[idx];
    LocalParticleState st;
    st.kp  = uint(packed & 0x3FFFFul) & ((1u << p.Bp) - 1u);
    st.kl  = uint((packed >> 18ul) & 0xFFFFFul) & ((1u << p.Bl) - 1u);
    st.sh  = uint((packed >> 38ul) & 0x7FFFul) & (p.Ks - 1u);
    st.sec = p.use_vessel ? (uint((packed >> 53ul) & 0xFul) % 12u) : 0u;

    uint psi_u = 0u, lam_u = 0u; float aVal = 0.0f;
    LocalCoords5D c = encode_pass_g(st, pb_u_in[idx], lb_u_in[idx], p.n_cycles, p, tab_th, psi_u, lam_u, aVal);
    coords_xyz[idx]  = float4(c.xv, c.yv, c.zv, 0.0f);
    coords_ring[idx] = float2(c.xr, c.yr);
    ref_angles[idx]  = uint2(psi_u, lam_u);
    ref_a[idx]       = aVal;
}

kernel void pass_g_decode_verify(
    constant PassGParams& p [[buffer(0)]],
    device const uint* pb_u_in [[buffer(1)]],
    device const uint* lb_u_in [[buffer(2)]],
    device const ulong* state_in [[buffer(3)]],
    device const ChebEntryG* tab_psi [[buffer(4)]],
    device const float4* coords_xyz [[buffer(5)]],
    device const float2* coords_ring [[buffer(6)]],
    device const uint2*  ref_angles [[buffer(7)]],
    device const float*  ref_a [[buffer(8)]],
    device ulong* state_out [[buffer(9)]],
    device uint4* diag_out [[buffer(10)]], // {err_flag, ep_u, el_u, as_type<uint>(es)}
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.N) return;
    ulong packed = state_in[idx];
    uint KP_MASK = (1u << p.Bp) - 1u;
    uint KL_MASK = (1u << p.Bl) - 1u;
    uint KS_MASK = p.Ks - 1u;
    uint kp = uint(packed & 0x3FFFFul) & KP_MASK;
    uint kl = uint((packed >> 18ul) & 0xFFFFFul) & KL_MASK;
    uint sh = uint((packed >> 38ul) & 0x7FFFul) & KS_MASK;
    uint sec = p.use_vessel ? (uint((packed >> 53ul) & 0xFul) % 12u) : 0u;

    float4 xyz = coords_xyz[idx];
    float2 rxy = coords_ring[idx];
    LocalCoords5D c = {xyz.x, xyz.y, xyz.z, rxy.x, rxy.y};
    uint psi_m = 0u, lam_m = 0u; float a_meas = 0.0f;
    LocalParticleState rec = decode_pass_g(c, pb_u_in[idx], lb_u_in[idx], p.n_cycles, p, tab_psi, psi_m, lam_m, a_meas);

    uint mismatch = (rec.kp ^ kp) | (rec.kl ^ kl) | (rec.sh ^ sh) | (p.use_vessel ? (rec.sec ^ sec) : 0u);
    uint2 ra = ref_angles[idx];
    uint ep_u = uint(abs(as_type<int>(psi_m - ra.x)));
    uint el_u = uint(abs(as_type<int>(lam_m - ra.y)));
    float es  = fabs(a_meas - ref_a[idx]);

    uint kp_n = (rec.kp + 1u) & KP_MASK;
    uint kl_n = (rec.kl + 7u) & KL_MASK;
    uint sh_n = (rec.sh + 3u) & KS_MASK;
    uint sec_n = p.use_vessel ? ((rec.sec + 5u) % 12u) : 0u;
    state_out[idx] = ulong(kp_n) | (ulong(kl_n) << 18ul) | (ulong(sh_n) << 38ul) | (ulong(sec_n) << 53ul);
    diag_out[idx] = uint4(mismatch != 0u ? 1u : 0u, ep_u, el_u, as_type<uint>(es));
}

kernel void pass_h_encode_step(
    constant PassHParams& p [[buffer(0)]],
    device const uint* pb_u_in [[buffer(1)]],
    device const uint* lb_u_in [[buffer(2)]],
    device const ulong* state_in [[buffer(3)]],
    device const ChebEntryH* tab_th [[buffer(4)]],
    device float4* coords_xyz [[buffer(5)]],
    device float2* coords_ring [[buffer(6)]],
    device uint2*  ref_angles [[buffer(7)]],
    device float*  ref_a [[buffer(8)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.N) return;
    ulong packed = state_in[idx];
    LocalParticleState st;
    st.kp  = uint(packed & 0xFFFFFul) & ((1u << p.Bp) - 1u);
    st.kl  = uint((packed >> 20ul) & 0xFFFFFul) & ((1u << p.Bl) - 1u);
    st.sh  = uint((packed >> 40ul) & 0x1FFFFul) & (p.Ks - 1u);
    st.sec = p.use_vessel ? (uint((packed >> 57ul) & 0xFul) % 12u) : 0u;

    uint psi_u = 0u, lam_u = 0u; float aVal = 0.0f;
    LocalCoords5D c = encode_pass_h(st, pb_u_in[idx], lb_u_in[idx], p.n_cycles, p, tab_th, psi_u, lam_u, aVal);
    coords_xyz[idx]  = float4(c.xv, c.yv, c.zv, 0.0f);
    coords_ring[idx] = float2(c.xr, c.yr);
    ref_angles[idx]  = uint2(psi_u, lam_u);
    ref_a[idx]       = aVal;
}

kernel void pass_h_decode_verify(
    constant PassHParams& p [[buffer(0)]],
    device const uint* pb_u_in [[buffer(1)]],
    device const uint* lb_u_in [[buffer(2)]],
    device const ulong* state_in [[buffer(3)]],
    device const ChebEntryH* tab_psi [[buffer(4)]],
    device const float4* coords_xyz [[buffer(5)]],
    device const float2* coords_ring [[buffer(6)]],
    device const uint2*  ref_angles [[buffer(7)]],
    device const float*  ref_a [[buffer(8)]],
    device ulong* state_out [[buffer(9)]],
    device uint4* diag_out [[buffer(10)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.N) return;
    ulong packed = state_in[idx];
    uint KP_MASK = (1u << p.Bp) - 1u;
    uint KL_MASK = (1u << p.Bl) - 1u;
    uint KS_MASK = p.Ks - 1u;
    uint kp = uint(packed & 0xFFFFFul) & KP_MASK;
    uint kl = uint((packed >> 20ul) & 0xFFFFFul) & KL_MASK;
    uint sh = uint((packed >> 40ul) & 0x1FFFFul) & KS_MASK;
    uint sec = p.use_vessel ? (uint((packed >> 57ul) & 0xFul) % 12u) : 0u;

    float4 xyz = coords_xyz[idx];
    float2 rxy = coords_ring[idx];
    LocalCoords5D c = {xyz.x, xyz.y, xyz.z, rxy.x, rxy.y};
    uint psi_m = 0u, lam_m = 0u; float a_meas = 0.0f;
    LocalParticleState rec = decode_pass_h(c, pb_u_in[idx], lb_u_in[idx], p.n_cycles, p, tab_psi, psi_m, lam_m, a_meas);

    uint mismatch = (rec.kp ^ kp) | (rec.kl ^ kl) | (rec.sh ^ sh) | (p.use_vessel ? (rec.sec ^ sec) : 0u);
    uint2 ra = ref_angles[idx];
    uint ep_u = uint(abs(as_type<int>(psi_m - ra.x)));
    uint el_u = uint(abs(as_type<int>(lam_m - ra.y)));
    float es  = fabs(a_meas - ref_a[idx]);

    uint kp_n = (rec.kp + 1u) & KP_MASK;
    uint kl_n = (rec.kl + 7u) & KL_MASK;
    uint sh_n = (rec.sh + 3u) & KS_MASK;
    uint sec_n = p.use_vessel ? ((rec.sec + 5u) % 12u) : 0u;
    state_out[idx] = ulong(kp_n) | (ulong(kl_n) << 20ul) | (ulong(sh_n) << 40ul) | (ulong(sec_n) << 57ul);
    diag_out[idx] = uint4(mismatch != 0u ? 1u : 0u, ep_u, el_u, as_type<uint>(es));
}
