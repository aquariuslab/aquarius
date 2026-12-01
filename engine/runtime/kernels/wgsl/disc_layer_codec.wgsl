// Wave 015 Spatial Fracture: Disc-Layer Position Engine & Prime-Grouped CRT Codec (WGSL)
// Reuses Pass H EFT & minimax trig primitives (zero f16 extension required).
// Decodes strictly from materialized FP32 observation (x_obs, y_obs, z_obs [, xr, yr]);
// zero hidden per-particle layer IDs or auxiliary storage arrays.

const Z_MAX_NORM: f32 = 0.85;
const RHO_MIN_FRAC: f32 = 0.20;
const RHO_MAX_FRAC: f32 = 0.94;
const OM_BASE_U32: u32 = 6287551u;
const OM_SHEAR_F: f32 = 528000.75;
const TAU_OVER_2_32_F: f32 = 1.46291811997656396e-09;
const TAN15_F: f32 = 0.26794919243112270647;
const TAN75_F: f32 = 3.73205080756887729353;
const TWO32_F: f32 = 4294967296.0;
const INV_TWO32_F: f32 = 2.3283064365386963e-10;

struct DiscLayerUniforms {
    dims: vec4<u32>,          // x=N, y=step_u, z=use_vessel, w=0
    moduli: vec4<u32>,        // x=L (m_z), y=Kr (m_rho), z=Kphi (m_phi), w=0
    lens_params: vec4<f32>,   // x=cos(phi_ac), y=eps_radial_mag, z=alpha_z_curv, w=eps_axial_shift
    crt_delta: vec4<u32>,     // x=delta_z, y=delta_rho, z=delta_phi, w=delta_sec (for carry-free CRT add)
}

struct DiscState {
    layer: u32,
    ring: u32,
    phi: u32,
    sec: u32,
}

struct DiscObs5D {
    x_obs: f32,
    y_obs: f32,
    z_obs: f32,
    xr: f32,
    yr: f32,
}

@group(0) @binding(0) var<uniform> u_cfg: DiscLayerUniforms;
@group(0) @binding(1) var<storage, read> v_ring: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> pb_u_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> state_u32x4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> coords_xyz: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> coords_ring: array<vec2<f32>>;

fn rsqrt_nr(x: f32) -> f32 {
    let y: f32 = inverseSqrt(x);
    return fma(y, fma(-0.5 * x, y * y, 0.5), y);
}

fn sincos_u32_exact(t_u: u32) -> vec2<f32> {
    let q: u32 = (t_u + 0x20000000u) >> 30u;
    let oct_i: i32 = bitcast<i32>(t_u - (q << 30u));
    let r: f32 = f32(oct_i) * TAU_OVER_2_32_F;
    let r2: f32 = r * r;
    var s0: f32 = fma(-1.950396313e-04, r2, 8.332036330e-03);
    s0 = fma(s0, r2, -1.666665069e-01);
    s0 = fma(s0, r2, 9.999999969e-01) * r;
    var c0: f32 = fma(2.437988041e-05, r2, -1.388661913e-03);
    c0 = fma(c0, r2, 4.166661575e-02);
    c0 = fma(c0, r2, -5.000000000e-01);
    c0 = fma(c0, r2, 1.000000000e+00);
    var s_out: f32 = select(s0, c0, (q & 1u) != 0u);
    var c_out: f32 = select(c0, -s0, (q & 1u) != 0u);
    if ((q & 2u) != 0u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    return vec2<f32>(s_out, c_out);
}

fn atan2_u32_from_invnorm(y: f32, x: f32, inv_norm: f32) -> u32 {
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let mn: f32 = min(ax, ay) * inv_norm;
    let s: f32 = mn * mn;
    var r: f32 = fma(7.653258400e+07, s, -6.428676800e+07);
    r = fma(r, s, 5.347457200e+07);
    r = fma(r, s, 1.081940600e+07);
    r = fma(r, s, 3.187889800e+07);
    r = fma(r, s, 5.117748800e+07);
    r = fma(r, s, 1.139297760e+08);
    r = fma(r, s, 6.835652480e+08);
    var r_u: u32 = bitcast<u32>(i32(round(r * mn)));
    if (ay > ax) { r_u = 0x40000000u - r_u; }
    if (x < 0.0) { r_u = 0x80000000u - r_u; }
    if (y < 0.0) { r_u = 0u - r_u; }
    return r_u;
}

fn decode_vessel_sec(xr: f32, yr: f32) -> u32 {
    let ax: f32 = abs(xr);
    let ay: f32 = abs(yr);
    let q: i32 = select(0, 1, ay >= TAN15_F * ax) + select(0, 1, ay >= ax) + select(0, 1, ay >= TAN75_F * ax);
    if (xr >= 0.0) {
        if (yr >= 0.0) { return u32(q); }
        return select(u32(12 - q), 0u, q == 0);
    } else {
        return select(u32(6 + q), u32(6 - q), yr >= 0.0);
    }
}

// EFT sqrt(1 - z^2) returning compensated pair (hi, lo)
fn eft_sphere_rmax(z: f32) -> vec2<f32> {
    let z2_hi: f32 = z * z;
    let z2_lo: f32 = fma(z, z, -z2_hi);
    let s_hi: f32 = 1.0 - z2_hi;
    let s_lo: f32 = ((1.0 - s_hi) - z2_hi) - z2_lo;
    let rinv: f32 = rsqrt_nr(s_hi);
    let hi: f32 = s_hi * rinv;
    let lo: f32 = 0.5 * rinv * (fma(-hi, hi, s_hi) + s_lo);
    return vec2<f32>(hi, lo);
}

fn eval_layer_om_u32(z: f32) -> u32 {
    return OM_BASE_U32 + bitcast<u32>(i32(round(z * OM_SHEAR_F)));
}

fn eval_lens_mag(z: f32) -> f32 {
    let cos_phi: f32 = u_cfg.lens_params.x;
    let eps_r: f32 = u_cfg.lens_params.y;
    let alpha_z: f32 = u_cfg.lens_params.z;
    let curv: f32 = fma(-alpha_z, z * z, 1.0);
    return fma(eps_r * cos_phi, curv, 1.0);
}

// Exact integer floor/round mapping for arbitrary (including prime) Kphi in u32 turns:
// phi_offset = round(phi * 2^32 / Kphi) using split 16-bit integer scaling (exact in u32).
fn phi_to_u32_offset(phi: u32, kphi: u32) -> u32 {
    let q_hi: u32 = (phi << 12u) / kphi;
    let r_hi: u32 = (phi << 12u) - q_hi * kphi;
    let num_mid: u32 = (r_hi << 10u);
    let q_mid: u32 = num_mid / kphi;
    let r_mid: u32 = num_mid - q_mid * kphi;
    let num_lo: u32 = (r_mid << 10u) + (kphi >> 1u);
    let q_lo: u32 = num_lo / kphi;
    return (q_hi << 20u) + (q_mid << 10u) + q_lo;
}

fn u32_diff_to_phi(diff_u: u32, kphi: u32) -> u32 {
    // High-precision FP32 rounded quotient mod kphi (safe for kphi <= 2^20)
    let f_val: f32 = f32(diff_u) * INV_TWO32_F * f32(kphi);
    let idx: u32 = u32(round(f_val));
    return select(idx, 0u, idx >= kphi);
}

fn encode_disc_layer(st: DiscState, pb_u: u32, step_u: u32) -> DiscObs5D {
    let L: u32 = u_cfg.moduli.x;
    let Kr: u32 = u_cfg.moduli.y;
    let Kphi: u32 = u_cfg.moduli.z;

    let dz_step: f32 = (2.0 * Z_MAX_NORM) / f32(L - 1u);
    let z_layer: f32 = fma(f32(st.layer), dz_step, -Z_MAX_NORM);

    let drho_step: f32 = (RHO_MAX_FRAC - RHO_MIN_FRAC) / f32(Kr - 1u);
    let rho_frac: f32 = fma(f32(st.ring), drho_step, RHO_MIN_FRAC);

    let r_max: vec2<f32> = eft_sphere_rmax(z_layer);
    let rho_hi: f32 = r_max.x * rho_frac;
    let rho_lo: f32 = fma(r_max.x, rho_frac, -rho_hi) + (r_max.y * rho_frac);

    let om_u: u32 = eval_layer_om_u32(z_layer);
    let phi_u: u32 = pb_u + step_u * om_u + phi_to_u32_offset(st.phi, Kphi);
    let sc: vec2<f32> = sincos_u32_exact(phi_u);

    let mag: f32 = eval_lens_mag(z_layer);
    let dz_lens: f32 = u_cfg.lens_params.w * u_cfg.lens_params.x;

    let m_rho_hi: f32 = rho_hi * mag;
    let m_rho_lo: f32 = fma(rho_hi, mag, -m_rho_hi) + (rho_lo * mag);

    let x_obs: f32 = fma(m_rho_hi, sc.x, m_rho_lo * sc.x);
    let y_obs: f32 = fma(m_rho_hi, sc.y, m_rho_lo * sc.y);
    let z_obs: f32 = z_layer + dz_lens;

    var ring_xy: vec2<f32> = vec2<f32>(0.0, 0.0);
    if (u_cfg.dims.z != 0u) {
        ring_xy = v_ring[st.sec % 12u];
    }
    return DiscObs5D(x_obs, y_obs, z_obs, ring_xy.x, ring_xy.y);
}

fn decode_disc_layer(obs: DiscObs5D, pb_u: u32, step_u: u32) -> DiscState {
    let L: u32 = u_cfg.moduli.x;
    let Kr: u32 = u_cfg.moduli.y;
    let Kphi: u32 = u_cfg.moduli.z;

    let dz_step: f32 = (2.0 * Z_MAX_NORM) / f32(L - 1u);
    let inv_dz_step: f32 = f32(L - 1u) / (2.0 * Z_MAX_NORM);
    let dz_lens: f32 = u_cfg.lens_params.w * u_cfg.lens_params.x;

    // 1. Recover layer strictly from z_obs
    let z_meas: f32 = obs.z_obs - dz_lens;
    let layer_i: i32 = clamp(i32(round((z_meas + Z_MAX_NORM) * inv_dz_step)), 0, i32(L) - 1);
    let layer_rec: u32 = u32(layer_i);

    // 2. Reconstruct canonical disc depth, sphere bound r_max(z_l), and lens mag from layer_rec ONLY
    let z_rec: f32 = fma(f32(layer_rec), dz_step, -Z_MAX_NORM);
    let mag: f32 = eval_lens_mag(z_rec);
    let r_max: vec2<f32> = eft_sphere_rmax(z_rec);

    // 3. EFT radial norm sqrt(x_obs^2 + y_obs^2)
    let px_hi: f32 = obs.x_obs * obs.x_obs;
    let px_lo: f32 = fma(obs.x_obs, obs.x_obs, -px_hi);
    let py_hi: f32 = obs.y_obs * obs.y_obs;
    let py_lo: f32 = fma(obs.y_obs, obs.y_obs, -py_hi);
    let mx_p: f32 = max(px_hi, py_hi);
    let mn_p: f32 = min(px_hi, py_hi);
    let s_r2: f32 = mx_p + mn_p;
    let r2_lo: f32 = (mn_p - (s_r2 - mx_p)) + (px_lo + py_lo);
    let r2_tot: f32 = max(s_r2 + r2_lo, 1e-12);

    let inv_r: f32 = rsqrt_nr(r2_tot);
    let r0: f32 = r2_tot * inv_r;
    let r_obs: f32 = fma(0.5 * inv_r, fma(-r0, r0, s_r2) + r2_lo, r0);

    // 4. Recover in-disc ring index
    let denom: f32 = fma(r_max.x, mag, r_max.y * mag);
    let rho_meas: f32 = r_obs / denom;
    let inv_drho: f32 = f32(Kr - 1u) / (RHO_MAX_FRAC - RHO_MIN_FRAC);
    let ring_i: i32 = clamp(i32(round((rho_meas - RHO_MIN_FRAC) * inv_drho)), 0, i32(Kr) - 1);
    let ring_rec: u32 = u32(ring_i);

    // 5. Recover azimuthal phase strictly from (x_obs, y_obs, inv_r)
    let phi_m_u: u32 = atan2_u32_from_invnorm(obs.x_obs, obs.y_obs, inv_r);
    let om_u: u32 = eval_layer_om_u32(z_rec);
    let diff_u: u32 = phi_m_u - (pb_u + step_u * om_u);
    let phi_rec: u32 = u32_diff_to_phi(diff_u, Kphi);

    let sec_rec: u32 = select(0u, decode_vessel_sec(obs.xr, obs.yr), u_cfg.dims.z != 0u);
    return DiscState(layer_rec, ring_rec, phi_rec, sec_rec);
}

@compute @workgroup_size(256)
fn disc_layer_encode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= u_cfg.dims.x) { return; }
    let s: vec4<u32> = state_u32x4[idx];
    let obs: DiscObs5D = encode_disc_layer(DiscState(s.x, s.y, s.z, s.w), pb_u_in[idx], u_cfg.dims.y);
    coords_xyz[idx] = vec4<f32>(obs.x_obs, obs.y_obs, obs.z_obs, 0.0);
    coords_ring[idx] = vec2<f32>(obs.xr, obs.yr);
}

@compute @workgroup_size(256)
fn disc_layer_decode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= u_cfg.dims.x) { return; }
    let xyz: vec4<f32> = coords_xyz[idx];
    let rxy: vec2<f32> = coords_ring[idx];
    let rec: DiscState = decode_disc_layer(DiscObs5D(xyz.x, xyz.y, xyz.z, rxy.x, rxy.y), pb_u_in[idx], u_cfg.dims.y);
    state_u32x4[idx] = vec4<u32>(rec.layer, rec.ring, rec.phi, rec.sec);
}

@compute @workgroup_size(256)
fn disc_layer_crt_add_step_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Carry-free prime-grouped modular residue update strictly from materialized coordinates:
    // Decode -> Add (delta_z mod m_z, delta_rho mod m_rho, delta_phi mod m_phi) -> Re-encode!
    let idx: u32 = gid.x;
    if (idx >= u_cfg.dims.x) { return; }
    let xyz: vec4<f32> = coords_xyz[idx];
    let rxy: vec2<f32> = coords_ring[idx];
    let cur: DiscState = decode_disc_layer(DiscObs5D(xyz.x, xyz.y, xyz.z, rxy.x, rxy.y), pb_u_in[idx], u_cfg.dims.y);
    let nxt: DiscState = DiscState(
        (cur.layer + u_cfg.crt_delta.x) % u_cfg.moduli.x,
        (cur.ring  + u_cfg.crt_delta.y) % u_cfg.moduli.y,
        (cur.phi   + u_cfg.crt_delta.z) % u_cfg.moduli.z,
        select(0u, (cur.sec + u_cfg.crt_delta.w) % 12u, u_cfg.dims.z != 0u)
    );
    let obs: DiscObs5D = encode_disc_layer(nxt, pb_u_in[idx], u_cfg.dims.y + 1u);
    coords_xyz[idx] = vec4<f32>(obs.x_obs, obs.y_obs, obs.z_obs, 0.0);
    coords_ring[idx] = vec2<f32>(obs.xr, obs.yr);
}
