// Wave 015 Spatial Fracture: Disc-Layer Position Engine & Prime-Grouped CRT Codec (Apple Metal)
// Reuses Pass H EFT & minimax trig primitives (compile with MTLMathModeSafe).
// Decodes strictly from materialized FP32 observation (x_obs, y_obs, z_obs [, xr, yr]);
// zero hidden per-particle layer IDs or auxiliary storage arrays.
#include <metal_stdlib>
using namespace metal;

constant float Z_MAX_NORM = 0.85f;
constant float RHO_MIN_FRAC = 0.20f;
constant float RHO_MAX_FRAC = 0.94f;
constant uint  OM_BASE_U32 = 6287551u;
constant float OM_SHEAR_F = 528000.75f;
constant float TAU_OVER_2_32_F = 1.46291811997656396e-09f;
constant float TAN15_F = 0.26794919243112270647f;
constant float TAN75_F = 3.73205080756887729353f;
constant float INV_TWO32_F = 2.3283064365386963e-10f;

struct DiscLayerParams {
    uint  N;
    uint  step_u;
    uint  use_vessel;
    uint  L;
    uint  Kr;
    uint  Kphi;
    float cos_phi_ac;
    float eps_radial_mag;
    float alpha_z_curv;
    float eps_axial_shift;
    uint  delta_z;
    uint  delta_rho;
    uint  delta_phi;
    uint  delta_sec;
    float v_xring[12];
    float v_yring[12];
};

struct DiscState {
    uint layer;
    uint ring;
    uint phi;
    uint sec;
};

struct DiscObs5D {
    float x_obs;
    float y_obs;
    float z_obs;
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

inline float2 eft_sphere_rmax(float z) {
    float z2_hi = z * z;
    float z2_lo = fma(z, z, -z2_hi);
    float s_hi = 1.0f - z2_hi;
    float s_lo = ((1.0f - s_hi) - z2_hi) - z2_lo;
    float rinv = rsqrt_nr(s_hi);
    float hi = s_hi * rinv;
    float lo = 0.5f * rinv * (fma(-hi, hi, s_hi) + s_lo);
    return float2(hi, lo);
}

inline uint eval_layer_om_u32(float z) {
    return OM_BASE_U32 + uint(int(rint(z * OM_SHEAR_F)));
}

inline float eval_lens_mag(float z, constant DiscLayerParams& p) {
    float curv = fma(-p.alpha_z_curv, z * z, 1.0f);
    return fma(p.eps_radial_mag * p.cos_phi_ac, curv, 1.0f);
}

inline uint phi_to_u32_offset(uint phi, uint kphi) {
    uint q_hi = (phi << 12u) / kphi;
    uint r_hi = (phi << 12u) - q_hi * kphi;
    uint num_mid = (r_hi << 10u);
    uint q_mid = num_mid / kphi;
    uint r_mid = num_mid - q_mid * kphi;
    uint num_lo = (r_mid << 10u) + (kphi >> 1u);
    uint q_lo = num_lo / kphi;
    return (q_hi << 20u) + (q_mid << 10u) + q_lo;
}

inline uint u32_diff_to_phi(uint diff_u, uint kphi) {
    float f_val = float(diff_u) * INV_TWO32_F * float(kphi);
    uint idx = uint(int(rint(f_val)));
    return (idx >= kphi) ? 0u : idx;
}

inline DiscObs5D encode_disc_layer(DiscState st, uint pb_u, uint step_u, constant DiscLayerParams& p) {
    float dz_step = (2.0f * Z_MAX_NORM) / float(p.L - 1u);
    float z_layer = fma(float(st.layer), dz_step, -Z_MAX_NORM);

    float drho_step = (RHO_MAX_FRAC - RHO_MIN_FRAC) / float(p.Kr - 1u);
    float rho_frac = fma(float(st.ring), drho_step, RHO_MIN_FRAC);

    float2 r_max = eft_sphere_rmax(z_layer);
    float rho_hi = r_max.x * rho_frac;
    float rho_lo = fma(r_max.x, rho_frac, -rho_hi) + (r_max.y * rho_frac);

    uint om_u = eval_layer_om_u32(z_layer);
    uint phi_u = pb_u + step_u * om_u + phi_to_u32_offset(st.phi, p.Kphi);
    float sn, cs;
    sincos_u32_exact(phi_u, sn, cs);

    float mag = eval_lens_mag(z_layer, p);
    float dz_lens = p.eps_axial_shift * p.cos_phi_ac;
    float m_rho_hi = rho_hi * mag;
    float m_rho_lo = fma(rho_hi, mag, -m_rho_hi) + (rho_lo * mag);

    DiscObs5D out;
    out.x_obs = fma(m_rho_hi, sn, m_rho_lo * sn);
    out.y_obs = fma(m_rho_hi, cs, m_rho_lo * cs);
    out.z_obs = z_layer + dz_lens;
    out.xr = p.use_vessel ? p.v_xring[st.sec % 12u] : 0.0f;
    out.yr = p.use_vessel ? p.v_yring[st.sec % 12u] : 0.0f;
    return out;
}

inline DiscState decode_disc_layer(DiscObs5D obs, uint pb_u, uint step_u, constant DiscLayerParams& p) {
    float dz_step = (2.0f * Z_MAX_NORM) / float(p.L - 1u);
    float inv_dz_step = float(p.L - 1u) / (2.0f * Z_MAX_NORM);
    float dz_lens = p.eps_axial_shift * p.cos_phi_ac;

    float z_meas = obs.z_obs - dz_lens;
    int layer_i = clamp(int(rint((z_meas + Z_MAX_NORM) * inv_dz_step)), 0, int(p.L) - 1);
    uint layer_rec = uint(layer_i);

    float z_rec = fma(float(layer_rec), dz_step, -Z_MAX_NORM);
    float mag = eval_lens_mag(z_rec, p);
    float2 r_max = eft_sphere_rmax(z_rec);

    float px_hi = obs.x_obs * obs.x_obs;
    float px_lo = fma(obs.x_obs, obs.x_obs, -px_hi);
    float py_hi = obs.y_obs * obs.y_obs;
    float py_lo = fma(obs.y_obs, obs.y_obs, -py_hi);
    float mx_p = fmax(px_hi, py_hi);
    float mn_p = fmin(px_hi, py_hi);
    float s_r2 = mx_p + mn_p;
    float r2_lo = (mn_p - (s_r2 - mx_p)) + (px_lo + py_lo);
    float r2_tot = fmax(s_r2 + r2_lo, 1e-12f);

    float inv_r = rsqrt_nr(r2_tot);
    float r0 = r2_tot * inv_r;
    float r_obs = fma(0.5f * inv_r, fma(-r0, r0, s_r2) + r2_lo, r0);

    float denom = fma(r_max.x, mag, r_max.y * mag);
    float rho_meas = r_obs / denom;
    float inv_drho = float(p.Kr - 1u) / (RHO_MAX_FRAC - RHO_MIN_FRAC);
    int ring_i = clamp(int(rint((rho_meas - RHO_MIN_FRAC) * inv_drho)), 0, int(p.Kr) - 1);
    uint ring_rec = uint(ring_i);

    uint phi_m_u = atan2_u32_from_invnorm(obs.x_obs, obs.y_obs, inv_r);
    uint om_u = eval_layer_om_u32(z_rec);
    uint diff_u = phi_m_u - (pb_u + step_u * om_u);
    uint phi_rec = u32_diff_to_phi(diff_u, p.Kphi);

    DiscState out;
    out.layer = layer_rec;
    out.ring = ring_rec;
    out.phi = phi_rec;
    out.sec = p.use_vessel ? decode_vessel_sec(obs.xr, obs.yr) : 0u;
    return out;
}

kernel void disc_layer_encode_step(
    constant DiscLayerParams& p [[buffer(0)]],
    device const uint* pb_u_in  [[buffer(1)]],
    device const uint4* st_in   [[buffer(2)]],
    device float4* coords_xyz   [[buffer(3)]],
    device float2* coords_ring  [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.N) return;
    uint4 s = st_in[idx];
    DiscObs5D obs = encode_disc_layer(DiscState{s.x, s.y, s.z, s.w}, pb_u_in[idx], p.step_u, p);
    coords_xyz[idx] = float4(obs.x_obs, obs.y_obs, obs.z_obs, 0.0f);
    coords_ring[idx] = float2(obs.xr, obs.yr);
}

kernel void disc_layer_decode_verify(
    constant DiscLayerParams& p  [[buffer(0)]],
    device const uint* pb_u_in   [[buffer(1)]],
    device const float4* c_xyz   [[buffer(2)]],
    device const float2* c_ring  [[buffer(3)]],
    device uint4* st_out         [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.N) return;
    float4 xyz = c_xyz[idx];
    float2 rxy = c_ring[idx];
    DiscState rec = decode_disc_layer(DiscObs5D{xyz.x, xyz.y, xyz.z, rxy.x, rxy.y}, pb_u_in[idx], p.step_u, p);
    st_out[idx] = uint4(rec.layer, rec.ring, rec.phi, rec.sec);
}

kernel void disc_layer_crt_add_step(
    constant DiscLayerParams& p [[buffer(0)]],
    device const uint* pb_u_in  [[buffer(1)]],
    device float4* coords_xyz   [[buffer(2)]],
    device float2* coords_ring  [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.N) return;
    float4 xyz = coords_xyz[idx];
    float2 rxy = coords_ring[idx];
    DiscState cur = decode_disc_layer(DiscObs5D{xyz.x, xyz.y, xyz.z, rxy.x, rxy.y}, pb_u_in[idx], p.step_u, p);
    DiscState nxt;
    nxt.layer = (cur.layer + p.delta_z) % p.L;
    nxt.ring  = (cur.ring  + p.delta_rho) % p.Kr;
    nxt.phi   = (cur.phi   + p.delta_phi) % p.Kphi;
    nxt.sec   = p.use_vessel ? ((cur.sec + p.delta_sec) % 12u) : 0u;
    DiscObs5D obs = encode_disc_layer(nxt, pb_u_in[idx], p.step_u + 1u, p);
    coords_xyz[idx] = float4(obs.x_obs, obs.y_obs, obs.z_obs, 0.0f);
    coords_ring[idx] = float2(obs.xr, obs.yr);
}
