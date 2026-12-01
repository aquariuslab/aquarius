// Pass H (v2): Local-Frame EFT Meridional Arithmetic + Pre-Scaled 2^32 ChebEntryH (WGSL)
// Recovered from pinned aquarius-engine-opt/src/particles_pass_h.cu.
// Standard WebGPU WGSL (zero f16 extension required; uses unpack2x16float + bit-shift i8 unpack).

const A_MIN: f32 = 0.12;
const A_MAX: f32 = 0.40;
const TAU_OVER_2_32_F: f32 = 1.46291811997656396e-09;
const TAN15_F: f32 = 0.26794919243112270647;
const TAN75_F: f32 = 3.73205080756887729353;
const W_HALF: u32 = 1024u;
const SWIRL_U32_DT: u32 = 28633115u;

// Exact 16-byte binary layout matching pass_h_tab_th.bin / pass_h_tab_psi.bin
struct ChebEntryH {
    b0: f32,
    b1: f32,
    q23: u32,    // low 16b = i16 q2, high 16b = i16 q3
    h4_aux: u32, // low 16b = f16 h4, byte2 = i8 aux0, byte3 = i8 aux1
}

struct PassHUniforms {
    poly_om_0_3: vec4<f32>,
    poly_om_4_r: vec4<f32>, // x=poly_om[4], y=r_mid, z=inv_r_half, w=0
    scales_th_0_3: vec4<f32>,   // th {s2, s3, s5, s6}
    scales_th4_psi02: vec4<f32>,// x=th_sd0, y=psi_s2, z=psi_s3, w=psi_s5
    scales_psi34: vec4<f32>,    // x=psi_s6, y=psi_sd0, z=0, w=0
    dims: vec4<u32>,            // x=N, y=step_u, z=Bp, w=Bl
    cfg2: vec4<u32>,            // x=Ks, y=use_vessel, z=0, w=0
}

struct LocalParticleStateH {
    kp: u32,
    kl: u32,
    sh: u32,
    sec: u32,
}

struct LocalCoords5DH {
    xv: f32,
    yv: f32,
    zv: f32,
    xr: f32,
    yr: f32,
}

@group(0) @binding(0) var<uniform> u_cfg: PassHUniforms;
@group(0) @binding(1) var<storage, read> tab_th: array<ChebEntryH>;
@group(0) @binding(2) var<storage, read> tab_psi: array<ChebEntryH>;
@group(0) @binding(3) var<storage, read> v_ring: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> pb_u_in: array<u32>;
@group(0) @binding(5) var<storage, read> lb_u_in: array<u32>;
@group(0) @binding(6) var<storage, read_write> state_lo_hi: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> coords_xyz: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> coords_ring: array<vec2<f32>>;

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
fn unpack_i8_b2(v: u32) -> f32  { return f32((bitcast<i32>(v) << 8u) >> 24u); }
fn unpack_i8_b3(v: u32) -> f32  { return f32(bitcast<i32>(v) >> 24u); }

fn eval_cheb6_h(t_u: u32, z: f32, a_over_r: f32, is_psi: bool) -> i32 {
    let neg: bool = (t_u >> 31u) != 0u;
    let tf_u: u32 = t_u ^ bitcast<u32>(bitcast<i32>(t_u) >> 31u);
    let i0: u32 = tf_u >> 21u;
    let i1: u32 = (i0 + 1u) & (W_HALF - 1u);
    let fr: f32 = f32(tf_u & 0x1FFFFFu) * (1.0 / 2097152.0);
    let is_odd: bool = (i0 & 1u) != 0u;

    var e0: ChebEntryH;
    var e1: ChebEntryH;
    if (is_psi) { e0 = tab_psi[i0]; e1 = tab_psi[i1]; }
    else        { e0 = tab_th[i0];  e1 = tab_th[i1];  }

    let s2: f32  = select(u_cfg.scales_th_0_3.x, u_cfg.scales_th4_psi02.y, is_psi);
    let s3: f32  = select(u_cfg.scales_th_0_3.y, u_cfg.scales_th4_psi02.z, is_psi);
    let s5: f32  = select(u_cfg.scales_th_0_3.z, u_cfg.scales_th4_psi02.w, is_psi);
    let s6: f32  = select(u_cfg.scales_th_0_3.w, u_cfg.scales_psi34.x,     is_psi);
    let sd0: f32 = select(u_cfg.scales_th4_psi02.x, u_cfg.scales_psi34.y,  is_psi);

    let b5: f32  = unpack_i8_b2(select(e0.h4_aux, e1.h4_aux, is_odd)) * s5;
    let b6: f32  = unpack_i8_b3(select(e0.h4_aux, e1.h4_aux, is_odd)) * s6;
    let d20: f32 = unpack_i8_b2(select(e1.h4_aux, e0.h4_aux, is_odd)) * sd0;

    let q2_0: f32 = unpack_i16_lo(e0.q23);
    let q2_1: f32 = unpack_i16_lo(e1.q23);
    let q3_0: f32 = unpack_i16_hi(e0.q23);
    let q3_1: f32 = unpack_i16_hi(e1.q23);
    let h4_0: f32 = unpack2x16float(e0.h4_aux).x;
    let h4_1: f32 = unpack2x16float(e1.h4_aux).x;

    let c0: f32 = fma(fr * (fr - 1.0), d20, fma(fr, e1.b0 - e0.b0, e0.b0));
    let c1: f32 = fma(fr, e1.b1 - e0.b1, e0.b1);
    let c2: f32 = fma(fr, q2_1 - q2_0, q2_0) * s2;
    let c3: f32 = fma(fr, q3_1 - q3_0, q3_0) * s3;
    let c4: f32 = fma(fr, h4_1 - h4_0, h4_0) * 65536.0;

    let two_z: f32 = 2.0 * z;
    let r5: f32 = fma(two_z, b6, b5);
    let r4: f32 = fma(two_z, r5, c4 - b6);
    let r3: f32 = fma(two_z, r4, c3 - r5);
    let r2: f32 = fma(two_z, r3, c2 - r4);
    let r1: f32 = fma(two_z, r2, c1 - r3);
    let val: f32 = fma(z, r1, c0 - r2) * a_over_r;
    return i32(round(select(val, -val, neg)));
}

fn unpack_state_h(w: vec2<u32>) -> LocalParticleStateH {
    let bp: u32 = u_cfg.dims.z;
    let bl: u32 = u_cfg.dims.w;
    let ks: u32 = u_cfg.cfg2.x;
    let kp: u32 = (w.x & 0xFFFFFu) & ((1u << bp) - 1u);
    let kl: u32 = (((w.x >> 20u) | (w.y << 12u)) & 0xFFFFFu) & ((1u << bl) - 1u);
    let sh: u32 = ((w.y >> 8u) & 0x1FFFFu) & (ks - 1u);
    let sec: u32 = select(0u, ((w.y >> 25u) & 0xFu) % 12u, u_cfg.cfg2.y != 0u);
    return LocalParticleStateH(kp, kl, sh, sec);
}

fn pack_state_h(st: LocalParticleStateH) -> vec2<u32> {
    let lo: u32 = (st.kp & 0xFFFFFu) | ((st.kl & 0xFFFu) << 20u);
    let hi: u32 = ((st.kl >> 12u) & 0xFFu) | ((st.sh & 0x1FFFFu) << 8u) | ((st.sec & 0xFu) << 25u);
    return vec2<u32>(lo, hi);
}

fn encode_pass_h(st: LocalParticleStateH, pb_u: u32, lb_u: u32, step_u: u32) -> LocalCoords5DH {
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
    let th_u: u32 = psi_u + bitcast<u32>(eval_cheb6_h(psi_u, z_w, a_val * inv_r_w, false));

    let sc_th: vec2<f32> = sincos_u32_exact(th_u);
    let sc_lm: vec2<f32> = sincos_u32_exact(lam_u);

    // EFT TwoProd + FastTwoSum for u = 0.5 - a_val * cs
    let p_hi: f32 = -a_val * sc_th.y;
    let p_lo: f32 = fma(-a_val, sc_th.y, -p_hi);
    let u_hi: f32 = 0.5 + p_hi;
    let u_lo: f32 = ((0.5 - u_hi) + p_hi) + p_lo;

    let rsu: f32 = rsqrt_nr(u_hi);
    let su_hi: f32 = u_hi * rsu;
    let su_lo: f32 = 0.5 * rsu * (fma(-su_hi, su_hi, u_hi) + u_lo);

    let xv: f32 = fma(su_hi, sc_lm.x, su_lo * sc_lm.x);
    let yv: f32 = fma(su_hi, sc_lm.y, su_lo * sc_lm.y);
    let zv: f32 = (a_val * sc_th.x) * rsu;

    var ring: vec2<f32> = vec2<f32>(0.0, 0.0);
    if (u_cfg.cfg2.y != 0u) { ring = v_ring[st.sec]; }
    return LocalCoords5DH(xv, yv, zv, ring.x, ring.y);
}

fn decode_pass_h(c: LocalCoords5DH, pb_u: u32, lb_u: u32, step_u: u32) -> LocalParticleStateH {
    let bp: u32 = u_cfg.dims.z;
    let bl: u32 = u_cfg.dims.w;
    let ks: u32 = u_cfg.cfg2.x;
    let da: f32 = (A_MAX - A_MIN) / f32(ks - 1u);
    let inv_da: f32 = f32(ks - 1u) / (A_MAX - A_MIN);
    let neg_amin_inv_da: f32 = -A_MIN * inv_da;
    let p_shift: u32 = 32u - bp;
    let l_shift: u32 = 32u - bl;
    let p_half: u32 = 1u << (31u - bp);
    let l_half: u32 = 1u << (31u - bl);

    // EFT TwoProd + FastTwoSum for 0.5 - (xv^2 + yv^2)
    let px_hi: f32 = c.xv * c.xv;
    let px_lo: f32 = fma(c.xv, c.xv, -px_hi);
    let py_hi: f32 = c.yv * c.yv;
    let py_lo: f32 = fma(c.yv, c.yv, -py_hi);
    let mx_p: f32 = max(px_hi, py_hi);
    let mn_p: f32 = min(px_hi, py_hi);
    let s_u: f32 = mx_p + mn_p;
    let u_lo_r: f32 = (mn_p - (s_u - mx_p)) + (px_lo + py_lo);

    let du_hi: f32 = 0.5 - s_u;
    let du_lo: f32 = ((0.5 - du_hi) - s_u) - u_lo_r;
    let d_hi: f32 = du_hi + du_lo;
    let d_lo: f32 = du_lo - (d_hi - du_hi);

    let u_r: f32 = s_u + u_lo_r;
    let zv2: f32 = c.zv * c.zv;
    let a2: f32 = fma(d_hi, d_hi, fma(2.0 * d_hi, d_lo, fma(u_lo_r, zv2, s_u * zv2)));

    let inv_r: f32 = rsqrt_nr(u_r);
    let inv_a: f32 = rsqrt_nr(a2);

    let y_th: f32 = c.zv * (u_r * inv_r);
    let a_m0: f32 = a2 * inv_a;
    let a_meas: f32 = fma(0.5 * inv_a, fma(-a_m0, a_m0, a2), a_m0);

    let sh_i: i32 = clamp(i32(round(fma(a_meas, inv_da, neg_amin_inv_da))), 0, i32(ks) - 1);
    let sh_rec: u32 = u32(sh_i);

    let lam_m_u: u32 = atan2_u32_from_invnorm(c.xv, c.yv, inv_r);
    let kl_rec: u32 = ((lam_m_u - (lb_u + step_u * SWIRL_U32_DT) + l_half) >> l_shift) & ((1u << bl) - 1u);

    let th_m_u: u32 = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
    let a_rec: f32 = fma(f32(sh_rec), da, A_MIN);
    let oma_r: f32 = 0.5 - a_rec;
    let inv_r_r: f32 = inverseSqrt(oma_r);
    let z_r: f32 = (oma_r * inv_r_r - u_cfg.poly_om_4_r.y) * u_cfg.poly_om_4_r.z;
    let psi_m_u: u32 = th_m_u + bitcast<u32>(eval_cheb6_h(th_m_u, z_r, a_rec * inv_r_r, true));
    let om_u_r: u32 = eval_om_u32(z_r);
    let kp_rec: u32 = ((psi_m_u - (pb_u + step_u * om_u_r) + p_half) >> p_shift) & ((1u << bp) - 1u);

    let sec_rec: u32 = select(0u, decode_vessel_sec(c.xr, c.yr), u_cfg.cfg2.y != 0u);
    return LocalParticleStateH(kp_rec, kl_rec, sh_rec, sec_rec);
}

@compute @workgroup_size(256)
fn pass_h_encode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= u_cfg.dims.x) { return; }
    let st: LocalParticleStateH = unpack_state_h(state_lo_hi[idx]);
    let c: LocalCoords5DH = encode_pass_h(st, pb_u_in[idx], lb_u_in[idx], u_cfg.dims.y);
    coords_xyz[idx] = vec4<f32>(c.xv, c.yv, c.zv, 0.0);
    coords_ring[idx] = vec2<f32>(c.xr, c.yr);
}

@compute @workgroup_size(256)
fn pass_h_decode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= u_cfg.dims.x) { return; }
    let xyz: vec4<f32> = coords_xyz[idx];
    let rxy: vec2<f32> = coords_ring[idx];
    let rec: LocalParticleStateH = decode_pass_h(LocalCoords5DH(xyz.x, xyz.y, xyz.z, rxy.x, rxy.y), pb_u_in[idx], lb_u_in[idx], u_cfg.dims.y);
    state_lo_hi[idx] = pack_state_h(rec);
}
