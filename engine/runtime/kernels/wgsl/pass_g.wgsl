// Pass G: Local-Frame Shared-RSQRT + Zero-Trig-LUT Sincos/Asin + Even/Odd Deg-6 Chebyshev (WGSL)
// Recovered from pinned aquarius-engine-opt/src/particles_pass_g.cu.
// Standard WebGPU WGSL (zero f16 extension required; uses unpack2x16float on 16-byte ChebEntryG).

const A_MIN: f32 = 0.12;
const A_MAX: f32 = 0.40;
const TWO32_F: f32 = 4294967296.0;
const TAU_OVER_2_32_F: f32 = 1.46291807926715968105e-9;
const TAN15_F: f32 = 0.26794919243112270647;
const TAN75_F: f32 = 3.73205080756887729353;
const INV_AUX_SCALE_F: f32 = 1.0 / 65536.0;
const W_HALF: u32 = 1024u;
const SWIRL_U32_DT: u32 = 28633115u;

// Exact 16-byte binary layout matching pass_g_tab_th.bin / pass_g_tab_psi.bin
struct ChebEntryG {
    b0: f32,
    b1: f32,
    q23: u32,  // low 16b = i16 q2, high 16b = i16 q3
    aux: u32,  // packed f16x2 aux
}

struct PassGUniforms {
    poly_om_0_3: vec4<f32>,
    poly_om_4_r: vec4<f32>, // x=poly_om[4], y=r_mid, z=inv_r_half, w=0
    q_scales: vec4<f32>,    // th_s2, th_s3, psi_s2, psi_s3
    dims: vec4<u32>,        // x=N, y=step_u, z=Bp, w=Bl
    cfg2: vec4<u32>,        // x=Ks, y=use_vessel, z=0, w=0
}

struct LocalParticleState {
    kp: u32,
    kl: u32,
    sh: u32,
    sec: u32,
}

struct LocalCoords5D {
    xv: f32,
    yv: f32,
    zv: f32,
    xr: f32,
    yr: f32,
}

@group(0) @binding(0) var<uniform> u_cfg: PassGUniforms;
@group(0) @binding(1) var<storage, read> tab_th: array<ChebEntryG>;
@group(0) @binding(2) var<storage, read> tab_psi: array<ChebEntryG>;
@group(0) @binding(3) var<storage, read> v_ring: array<vec2<f32>>; // 12 entries (xr, yr)
@group(0) @binding(4) var<storage, read> pb_u_in: array<u32>;
@group(0) @binding(5) var<storage, read> lb_u_in: array<u32>;
@group(0) @binding(6) var<storage, read_write> state_lo_hi: array<vec2<u32>>; // packed u64 as (lo, hi)
@group(0) @binding(7) var<storage, read_write> coords_xyz: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> coords_ring: array<vec2<f32>>;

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

fn eval_om_u32(z: f32) -> u32 {
    var p: f32 = u_cfg.poly_om_0_3.x;
    p = fma(p, z, u_cfg.poly_om_0_3.y);
    p = fma(p, z, u_cfg.poly_om_0_3.z);
    p = fma(p, z, u_cfg.poly_om_0_3.w);
    p = fma(p, z, u_cfg.poly_om_4_r.x);
    return bitcast<u32>(i32(round(p)));
}

fn unpack_i16_lo(v: u32) -> f32 { return f32((bitcast<i32>(v) << 16u) >> 16u); }
fn unpack_i16_hi(v: u32) -> f32 { return f32(bitcast<i32>(v) >> 16u); }

fn eval_cheb6_eo_g(t_u: u32, z: f32, a_over_r: f32, is_psi: bool) -> f32 {
    let neg: bool = (t_u >> 31u) != 0u;
    let tf_u: u32 = t_u ^ bitcast<u32>(bitcast<i32>(t_u) >> 31u);
    let i0: u32 = tf_u >> 21u;
    let i1: u32 = (i0 + 1u) & (W_HALF - 1u);
    let fr: f32 = f32(tf_u & 0x1FFFFFu) * (1.0 / 2097152.0);

    var e0: ChebEntryG;
    var e1: ChebEntryG;
    if (is_psi) { e0 = tab_psi[i0]; e1 = tab_psi[i1]; }
    else        { e0 = tab_th[i0];  e1 = tab_th[i1];  }

    let is_odd: bool = (i0 & 1u) != 0u;
    let b45: vec2<f32> = unpack2x16float(select(e0.aux, e1.aux, is_odd));
    let b6c: vec2<f32> = unpack2x16float(select(e1.aux, e0.aux, is_odd));

    var c0: f32 = fma(fr, e1.b0 - e0.b0, e0.b0);
    c0 = fma(fr * (fr - 1.0), b6c.y * INV_AUX_SCALE_F, c0);
    let c1: f32 = fma(fr, e1.b1 - e0.b1, e0.b1);
    let s2: f32 = select(u_cfg.q_scales.x, u_cfg.q_scales.z, is_psi);
    let s3: f32 = select(u_cfg.q_scales.y, u_cfg.q_scales.w, is_psi);
    let q2_0: f32 = unpack_i16_lo(e0.q23);
    let q2_1: f32 = unpack_i16_lo(e1.q23);
    let q3_0: f32 = unpack_i16_hi(e0.q23);
    let q3_1: f32 = unpack_i16_hi(e1.q23);
    let c2: f32 = fma(fr, q2_1 - q2_0, q2_0) * s2;
    let c3: f32 = fma(fr, q3_1 - q3_0, q3_0) * s3;

    let two_z: f32 = 2.0 * z;
    let r6s: f32 = b6c.x;
    let r5s: f32 = fma(two_z, r6s, b45.y);
    let r4s: f32 = fma(two_z, r5s, b45.x - r6s);
    let r4: f32 = r4s * INV_AUX_SCALE_F;
    let r3: f32 = fma(two_z, r4, fma(-INV_AUX_SCALE_F, r5s, c3));
    let r2: f32 = fma(two_z, r3, c2 - r4);
    let r1: f32 = fma(two_z, r2, c1 - r3);
    let val: f32 = fma(z, r1, c0 - r2) * a_over_r;
    return select(val, -val, neg);
}

fn unpack_state_g(w: vec2<u32>) -> LocalParticleState {
    let bp: u32 = u_cfg.dims.z;
    let bl: u32 = u_cfg.dims.w;
    let ks: u32 = u_cfg.cfg2.x;
    let kp: u32 = (w.x & 0x3FFFFu) & ((1u << bp) - 1u);
    let kl: u32 = (((w.x >> 18u) | (w.y << 14u)) & 0xFFFFFu) & ((1u << bl) - 1u);
    let sh: u32 = ((w.y >> 6u) & 0x7FFFu) & (ks - 1u);
    let sec: u32 = select(0u, ((w.y >> 21u) & 0xFu) % 12u, u_cfg.cfg2.y != 0u);
    return LocalParticleState(kp, kl, sh, sec);
}

fn pack_state_g(st: LocalParticleState) -> vec2<u32> {
    let lo: u32 = (st.kp & 0x3FFFFu) | ((st.kl & 0x3FFFu) << 18u);
    let hi: u32 = ((st.kl >> 14u) & 0x3Fu) | ((st.sh & 0x7FFFu) << 6u) | ((st.sec & 0xFu) << 21u);
    return vec2<u32>(lo, hi);
}

fn encode_pass_g(st: LocalParticleState, pb_u: u32, lb_u: u32, step_u: u32) -> LocalCoords5D {
    let bp: u32 = u_cfg.dims.z;
    let bl: u32 = u_cfg.dims.w;
    let ks: u32 = u_cfg.cfg2.x;
    let da: f32 = (A_MAX - A_MIN) / f32(ks - 1u);

    let a_val: f32 = fma(f32(st.sh), da, A_MIN);
    let oma: f32 = 0.5 - a_val;
    let inv_r_w: f32 = inverseSqrt(oma);
    let z_w: f32 = (oma * inv_r_w - u_cfg.poly_om_4_r.y) * u_cfg.poly_om_4_r.z;
    let om_u: u32 = eval_om_u32(z_w);

    let psi_u: u32 = pb_u + step_u * om_u + (st.kp << (32u - bp));
    let lam_u: u32 = lb_u + step_u * SWIRL_U32_DT + (st.kl << (32u - bl));

    let dth_t: f32 = eval_cheb6_eo_g(psi_u, z_w, a_val * inv_r_w, false);
    let th_u: u32 = psi_u + bitcast<u32>(i32(round(dth_t * TWO32_F)));

    let sc_th: vec2<f32> = sincos_u32_exact(th_u);
    let sc_lm: vec2<f32> = sincos_u32_exact(lam_u);

    let u: f32 = max(fma(-a_val, sc_th.y, 0.5), 1e-6);
    var rsu: f32 = inverseSqrt(u);
    rsu = rsu * fma(-0.5 * u, rsu * rsu, 1.5);
    let su: f32 = u * rsu;
    let w: f32 = (a_val * sc_th.x) * rsu;

    var ring: vec2<f32> = vec2<f32>(0.0, 0.0);
    if (u_cfg.cfg2.y != 0u) { ring = v_ring[st.sec]; }
    return LocalCoords5D(su * sc_lm.x, su * sc_lm.y, w, ring.x, ring.y);
}

fn decode_pass_g(c: LocalCoords5D, pb_u: u32, lb_u: u32, step_u: u32) -> LocalParticleState {
    let bp: u32 = u_cfg.dims.z;
    let bl: u32 = u_cfg.dims.w;
    let ks: u32 = u_cfg.cfg2.x;
    let da: f32 = (A_MAX - A_MIN) / f32(ks - 1u);
    let inv_da: f32 = f32(ks - 1u) / (A_MAX - A_MIN);
    let p_shift: u32 = 32u - bp;
    let l_shift: u32 = 32u - bl;
    let p_half: u32 = 1u << (31u - bp);
    let l_half: u32 = 1u << (31u - bl);

    let u_r: f32 = fma(c.xv, c.xv, c.yv * c.yv);
    var inv_r: f32 = inverseSqrt(max(u_r, 1e-12));
    inv_r = inv_r * fma(-0.5 * u_r, inv_r * inv_r, 1.5);
    let su_r: f32 = u_r * inv_r;
    let du: f32 = 0.5 - u_r;

    let a2: f32 = fma(du, du, u_r * c.zv * c.zv);
    var inv_a: f32 = inverseSqrt(max(a2, 1e-12));
    inv_a = inv_a * fma(-0.5 * a2, inv_a * inv_a, 1.5);
    let a_meas: f32 = a2 * inv_a;

    let sh_i: i32 = clamp(i32(round((a_meas - A_MIN) * inv_da)), 0, i32(ks) - 1);
    let sh_rec: u32 = u32(sh_i);

    let lam_m_u: u32 = atan2_u32_from_invnorm(c.xv, c.yv, inv_r);
    let kl_rec: u32 = ((lam_m_u - (lb_u + step_u * SWIRL_U32_DT) + l_half) >> l_shift) & ((1u << bl) - 1u);

    let th_m_u: u32 = atan2_u32_from_invnorm(c.zv * su_r, du, inv_a);
    let a_rec: f32 = fma(f32(sh_rec), da, A_MIN);
    let oma_r: f32 = 0.5 - a_rec;
    let inv_r_r: f32 = inverseSqrt(oma_r);
    let z_r: f32 = (oma_r * inv_r_r - u_cfg.poly_om_4_r.y) * u_cfg.poly_om_4_r.z;
    let dpsi_t: f32 = eval_cheb6_eo_g(th_m_u, z_r, a_rec * inv_r_r, true);
    let psi_m_u: u32 = th_m_u + bitcast<u32>(i32(round(dpsi_t * TWO32_F)));
    let om_u_r: u32 = eval_om_u32(z_r);
    let kp_rec: u32 = ((psi_m_u - (pb_u + step_u * om_u_r) + p_half) >> p_shift) & ((1u << bp) - 1u);

    let sec_rec: u32 = select(0u, decode_vessel_sec(c.xr, c.yr), u_cfg.cfg2.y != 0u);
    return LocalParticleState(kp_rec, kl_rec, sh_rec, sec_rec);
}

@compute @workgroup_size(256)
fn pass_g_encode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= u_cfg.dims.x) { return; }
    let st: LocalParticleState = unpack_state_g(state_lo_hi[idx]);
    let c: LocalCoords5D = encode_pass_g(st, pb_u_in[idx], lb_u_in[idx], u_cfg.dims.y);
    coords_xyz[idx] = vec4<f32>(c.xv, c.yv, c.zv, 0.0);
    coords_ring[idx] = vec2<f32>(c.xr, c.yr);
}

@compute @workgroup_size(256)
fn pass_g_decode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= u_cfg.dims.x) { return; }
    let xyz: vec4<f32> = coords_xyz[idx];
    let rxy: vec2<f32> = coords_ring[idx];
    let rec: LocalParticleState = decode_pass_g(LocalCoords5D(xyz.x, xyz.y, xyz.z, rxy.x, rxy.y), pb_u_in[idx], lb_u_in[idx], u_cfg.dims.y);
    state_lo_hi[idx] = pack_state_g(rec);
}
