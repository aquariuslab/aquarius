// ============================================================================
// Aquarius Wave 022 — Resident WebGPU WGSL Composed-Capacity Kernels (ABI v2)
// (`stacked_capacity_resident.wgsl`)
//
// Strictly portable WebGPU 1.0 (zero shader extensions, @workgroup_size(256),
// 1 uniform + <= 7 storage buffers per stage).
//
// Exact ABI v2 match with supervisor-verified `stacked_capacity_abi.h` and
// `stacked_capacity_resident.metal`:
//   - 144-byte `StackedDescUniform` (9 x vec4, exact byte offsets including crt_steps_hi)
//   - 32-byte/element `user_payload` (N prefix words + N * 7 state words:
//     64-bit initial (z20, rho18, phi20, sec4) + 5 words = 144 independent phase bits)
//   - 20-byte/element `StackedElementOutput` (lossless full 20/18/20+4 + 16b fib
//     + 20b Gray + 32b Bennett mix + 12 independent A17 phase target bits)
//   - Default highline: `stacked_aquarius_fused_highline_main` (common-spine
//     composed recurrence + contracted 12-ch A17 root map; materializes & verifies
//     5D EFT disc-layer geometry ONLY when `ST_FLAG_RETAIN_GEOMETRY` is set)
//   - Literal reference: `stacked_stage1_fib200_lut3_main` -> `stacked_stage234_aquarius_main`
//     (16-op LUT-3 Fib200 + full 5D EFT encode/decode + M1 swirl + 7-stage bit-parallel
//     A17/A16 S3 compute-copy-uncompute restoring all 8 program wires)
//   - Matched native GPU counterparts: `stacked_native_algebraic_main` and
//     `stacked_native_bitsliced_main` on the exact same 20 B/element output contract.
// ============================================================================

const Z_MAX_NORM: f32 = 0.85;
const RHO_MIN_FRAC: f32 = 0.20;
const RHO_MAX_FRAC: f32 = 0.94;
const OM_BASE_U32: u32 = 6287551u;
const OM_SHEAR_F: f32 = 528000.75;
const TAU_OVER_2_32_F: f32 = 1.46291811997656396e-09;
const TAN15_F: f32 = 0.26794919243112270647;
const TAN75_F: f32 = 3.73205080756887729353;
const INV_TWO32_F: f32 = 2.3283064365386963e-10;
const MASK_20: u32 = 0xFFFFFu;
const PHASE_MASK_12: u32 = 0xFFFu;
const SWIRL_STRIDE_PHYS: u32 = 7u;

const ST_FLAG_RETAIN_GEOMETRY: u32 = 1u;
const ST_FLAG_MATERIALIZE_SWIRL: u32 = 2u;
const ST_FLAG_USE_VESSEL: u32 = 4u;
const ST_FLAG_AUDIT_A10_464: u32 = 8u;

// Exact 144-byte ABI v2 uniform layout (9 x vec4, 100% identical byte offsets to C++/Metal/CUDA)
struct StackedDescUniform {
    w0: vec4<u32>,       // [0..15]   n_elements, word_groups_32, odd_stride, fib_ticks
    w1: vec4<u32>,       // [16..31]  enc_mul, dec_mul, inv_enc_mul, inv_dec_mul
    w2: vec4<u32>,       // [32..47]  crt_L, crt_Kr, crt_Kphi, crt_steps (lo32)
    w3: vec4<u32>,       // [48..63]  eff_dz, eff_drho, eff_dphi, eff_dsec
    w4: vec4<u32>,       // [64..79]  payload_seed, step_u, flags, eligibility_ok
    lens: vec4<f32>,     // [80..95]  cos_phi_ac, eps_radial_mag, alpha_z_curv, eps_axial_shift
    fib_mat: vec4<u32>,  // [96..111] fib_m00, fib_m01, fib_m10, fib_m11
    raw_meta: vec4<u32>, // [112..127] raw_dz, raw_drho, raw_dphi, rv32_sentinel
    v2_ext: vec4<u32>,   // [128..143] crt_steps_hi, reserved0, reserved1, reserved2
}

// Exact 20-byte ABI v2 lossless per-element output contract
struct StackedElementOutput {
    gray_and_fib: u32,      // [0..19] g_out, [20..31] fib_ab[0..11]
    reversible_mix: u32,    // [0..31] s_comp
    disc_z_sec_fib: u32,    // [0..19] z20, [20..23] vessel4, [24..27] fib_ab[12..15]
    disc_rho_phi: u32,      // [0..17] rho18, [18..31] phi[0..13]
    disc_phi_hi_phase: u32, // [0..5]  phi[14..19], [6..17] A17 phase target12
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

// Exactly 1 uniform + 7 storage buffers (<= 8 WebGPU 1.0 portable limit!)
@group(0) @binding(0) var<uniform> u_desc: StackedDescUniform;
@group(0) @binding(1) var<storage, read> user_payload: array<u32>; // 8 * N u32 words (32 B/element)
@group(0) @binding(2) var<storage, read_write> fib_ab_buf: array<u32>;
@group(0) @binding(3) var<storage, read> pb_and_vring: array<u32>; // [0..23] = 12 x vec2<f32> bitcast u32, [24..] = pb_u[N]
@group(0) @binding(4) var<storage, read> m1_next_q: array<u32>;
@group(0) @binding(5) var<storage, read_write> coords_obs6: array<f32>; // 6 floats/particle when RETAIN_GEOMETRY
@group(0) @binding(6) var<storage, read_write> out_buf: array<StackedElementOutput>;
@group(0) @binding(7) var<storage, read_write> audit: array<atomic<u32>, 8>;

fn st_rotl32(x: u32, r: u32) -> u32 { return (x << r) | (x >> (32u - r)); }
fn st_rotr32(x: u32, r: u32) -> u32 { return (x >> r) | (x << (32u - r)); }

fn reference_phase(q: u32) -> u32 { return q * 2654435761u + 28633115u; }
fn gray_word(t: u32) -> u32 { return (t ^ (t >> 1u)) & MASK_20; }
fn gray_rank(w_in: u32) -> u32 {
    var w: u32 = w_in & MASK_20;
    w = w ^ (w >> 1u);
    w = w ^ (w >> 2u);
    w = w ^ (w >> 4u);
    w = w ^ (w >> 8u);
    w = w ^ (w >> 16u);
    return w & MASK_20;
}

// ============================================================================
// ABI v2 32-bit Input State & 12-Channel A17/A16 Common-Spine S3 Helpers
// ============================================================================
fn st_input_disc(state_base: u32, fab: u32, L: u32, Kr: u32, Kphi: u32, use_vessel: bool) -> DiscState {
    let v0: u32 = user_payload[state_base];
    let v1: u32 = user_payload[state_base + 1u];
    let z_raw: u32   = v0 & 0xFFFFFu;
    let rho_raw: u32 = ((v0 >> 20u) | ((v1 & 0x3Fu) << 12u)) & 0x3FFFFu;
    let phi_raw: u32 = (v1 >> 6u) & 0xFFFFFu;
    let sec_raw: u32 = (v1 >> 26u) & 0xFu;
    return DiscState(
        (z_raw + fab) % L,
        (rho_raw + fab) % Kr,
        (phi_raw + fab) % Kphi,
        select(0u, sec_raw % 12u, use_vessel)
    );
}

fn st_phase_get(phase_base: u32, field: u32) -> u32 {
    let bit: u32 = 12u * field;
    let w: u32 = bit >> 5u;
    let off: u32 = bit & 31u;
    var x: u32 = user_payload[phase_base + w] >> off;
    if (off > 20u) {
        x = x | (user_payload[phase_base + w + 1u] << (32u - off));
    }
    return x & PHASE_MASK_12;
}

// Literal 7-stage bit-parallel 12-channel A17/A16 S3 compute-copy-uncompute
fn st_phase_ccu(phase_base: u32, gray: u32, z: u32, rho: u32) -> u32 {
    var p0: u32 = st_phase_get(phase_base, 0u);
    var p1: u32 = st_phase_get(phase_base, 1u);
    var p2: u32 = st_phase_get(phase_base, 2u);
    var p3: u32 = st_phase_get(phase_base, 3u);
    var p4: u32 = st_phase_get(phase_base, 4u);
    var p5: u32 = st_phase_get(phase_base, 5u);
    var p6: u32 = st_phase_get(phase_base, 6u);
    var p7: u32 = st_phase_get(phase_base, 7u);
    let orig0: u32 = p0; let orig1: u32 = p1; let orig2: u32 = p2; let orig3: u32 = p3;
    let orig4: u32 = p4; let orig5: u32 = p5; let orig6: u32 = p6; let orig7: u32 = p7;

    let b0: u32 = (st_phase_get(phase_base, 8u)  ^ (gray & PHASE_MASK_12)) & PHASE_MASK_12;
    let b1: u32 = (st_phase_get(phase_base, 9u)  ^ (z    & PHASE_MASK_12)) & PHASE_MASK_12;
    let b2: u32 = (st_phase_get(phase_base, 10u) ^ (rho  & PHASE_MASK_12)) & PHASE_MASK_12;

    // Forward L1 (control b0)
    var d: u32 = (p0 ^ p1) & b0; p0 ^= d; p1 ^= d;
    d = (p2 ^ p3) & b0; p2 ^= d; p3 ^= d;
    d = (p4 ^ p5) & b0; p4 ^= d; p5 ^= d;
    d = (p6 ^ p7) & b0; p6 ^= d; p7 ^= d;
    // Forward L2 (control b1)
    d = (p0 ^ p2) & b1; p0 ^= d; p2 ^= d;
    d = (p4 ^ p6) & b1; p4 ^= d; p6 ^= d;
    // Forward L3 (control b2)
    d = (p0 ^ p4) & b2; p0 ^= d; p4 ^= d;

    // Root XOR copy into retained target
    let target: u32 = (st_phase_get(phase_base, 11u) ^ p0) & PHASE_MASK_12;

    // Reverse L3, L2, L1 (exact uncompute restoring all 8 program wires)
    d = (p0 ^ p4) & b2; p0 ^= d; p4 ^= d;
    d = (p0 ^ p2) & b1; p0 ^= d; p2 ^= d;
    d = (p4 ^ p6) & b1; p4 ^= d; p6 ^= d;
    d = (p0 ^ p1) & b0; p0 ^= d; p1 ^= d;
    d = (p2 ^ p3) & b0; p2 ^= d; p3 ^= d;
    d = (p4 ^ p5) & b0; p4 ^= d; p5 ^= d;
    d = (p6 ^ p7) & b0; p6 ^= d; p7 ^= d;

    if (p0 != orig0 || p1 != orig1 || p2 != orig2 || p3 != orig3 ||
        p4 != orig4 || p5 != orig5 || p6 != orig6 || p7 != orig7) {
        atomicAdd(&audit[3], 1u);
    }
    return target;
}

// Contracted A17 root map (all 8 program wires untouched; exact algebraic equivalent of st_phase_ccu)
fn st_phase_native(phase_base: u32, gray: u32, z: u32, rho: u32) -> u32 {
    let b0: u32 = (st_phase_get(phase_base, 8u)  ^ (gray & PHASE_MASK_12)) & PHASE_MASK_12;
    let b1: u32 = (st_phase_get(phase_base, 9u)  ^ (z    & PHASE_MASK_12)) & PHASE_MASK_12;
    let b2: u32 = (st_phase_get(phase_base, 10u) ^ (rho  & PHASE_MASK_12)) & PHASE_MASK_12;
    let a: u32 = (st_phase_get(phase_base, 0u) & ~b0) | (st_phase_get(phase_base, 1u) & b0);
    let b: u32 = (st_phase_get(phase_base, 2u) & ~b0) | (st_phase_get(phase_base, 3u) & b0);
    let c: u32 = (st_phase_get(phase_base, 4u) & ~b0) | (st_phase_get(phase_base, 5u) & b0);
    let d: u32 = (st_phase_get(phase_base, 6u) & ~b0) | (st_phase_get(phase_base, 7u) & b0);
    let e: u32 = (a & ~b1) | (b & b1);
    let f: u32 = (c & ~b1) | (d & b1);
    return (st_phase_get(phase_base, 11u) ^ ((e & ~b2) | (f & b2))) & PHASE_MASK_12;
}

fn pack_output_v2(
    g_out: u32, fab: u32, s_comp: u32, z1: u32, sec1: u32, rho1: u32, phi1: u32, phase12: u32
) -> StackedElementOutput {
    return StackedElementOutput(
        (g_out & MASK_20) | ((fab & 0xFFFu) << 20u),
        s_comp,
        (z1 & MASK_20) | ((sec1 & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u),
        (rho1 & 0x3FFFFu) | ((phi1 & 0x3FFFu) << 18u),
        ((phi1 >> 14u) & 0x3Fu) | ((phase12 & PHASE_MASK_12) << 6u)
    );
}

// ============================================================================
// Verbatim EFT 5D Disc-Layer & M1 Swirl Geometry Math
// ============================================================================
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
    var sn: f32 = select(s0, c0, (q & 1u) != 0u);
    var cs: f32 = select(c0, -s0, (q & 1u) != 0u);
    if ((q & 2u) != 0u) {
        sn = -sn;
        cs = -cs;
    }
    return vec2<f32>(sn, cs);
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
        return u32(select(12 - q, 0, q == 0));
    }
    return u32(select(6 + q, 6 - q, yr >= 0.0));
}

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

fn phi_to_u32_offset(phi: u32, kphi: u32) -> u32 {
    let q_hi: u32 = (phi << 12u) / kphi;
    let r_hi: u32 = (phi << 12u) - q_hi * kphi;
    let num_mid: u32 = r_hi << 10u;
    let q_mid: u32 = num_mid / kphi;
    let r_mid: u32 = num_mid - q_mid * kphi;
    let num_lo: u32 = (r_mid << 10u) + (kphi >> 1u);
    let q_lo: u32 = num_lo / kphi;
    return (q_hi << 20u) + (q_mid << 10u) + q_lo;
}

fn u32_diff_to_phi(diff_u: u32, kphi: u32) -> u32 {
    let f_val: f32 = f32(diff_u) * INV_TWO32_F * f32(kphi);
    let idx: u32 = u32(i32(round(f_val)));
    return select(idx, 0u, idx >= kphi);
}

fn encode_disc_layer(st: DiscState, pb_u: u32, step_u: u32) -> DiscObs5D {
    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let dz_step: f32 = (2.0 * Z_MAX_NORM) / f32(L - 1u);
    let z_layer: f32 = fma(f32(st.layer), dz_step, -Z_MAX_NORM);
    let drho_step: f32 = (RHO_MAX_FRAC - RHO_MIN_FRAC) / f32(Kr - 1u);
    let rho_frac: f32 = fma(f32(st.ring), drho_step, RHO_MIN_FRAC);
    let rm: vec2<f32> = eft_sphere_rmax(z_layer);
    let rho_hi: f32 = rm.x * rho_frac;
    let rho_lo: f32 = fma(rm.x, rho_frac, -rho_hi) + (rm.y * rho_frac);

    let om_u: u32 = OM_BASE_U32 + bitcast<u32>(i32(round(z_layer * OM_SHEAR_F)));
    let phi_u: u32 = pb_u + step_u * om_u + phi_to_u32_offset(st.phi, Kphi);
    let sc: vec2<f32> = sincos_u32_exact(phi_u);

    let curv: f32 = fma(-u_desc.lens.z, z_layer * z_layer, 1.0);
    let mag: f32 = fma(u_desc.lens.y * u_desc.lens.x, curv, 1.0);
    let dz_lens: f32 = u_desc.lens.w * u_desc.lens.x;

    let m_hi: f32 = rho_hi * mag;
    let m_lo: f32 = fma(rho_hi, mag, -m_hi) + (rho_lo * mag);
    let x_obs: f32 = fma(m_hi, sc.x, m_lo * sc.x);
    let y_obs: f32 = fma(m_hi, sc.y, m_lo * sc.y);
    let z_obs: f32 = z_layer + dz_lens;

    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;
    var xr: f32 = 0.0;
    var yr: f32 = 0.0;
    if (use_vessel) {
        let vs: u32 = st.sec % 12u;
        xr = bitcast<f32>(pb_and_vring[vs * 2u]);
        yr = bitcast<f32>(pb_and_vring[vs * 2u + 1u]);
    }
    return DiscObs5D(x_obs, y_obs, z_obs, xr, yr);
}

fn decode_disc_layer(obs: DiscObs5D, pb_u: u32, step_u: u32) -> DiscState {
    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let dz_step: f32 = (2.0 * Z_MAX_NORM) / f32(L - 1u);
    let inv_dz_step: f32 = f32(L - 1u) / (2.0 * Z_MAX_NORM);
    let z_meas: f32 = obs.z_obs - u_desc.lens.w * u_desc.lens.x;
    var li: i32 = i32(round((z_meas + Z_MAX_NORM) * inv_dz_step));
    li = clamp(li, 0, i32(L) - 1);
    let layer_rec: u32 = u32(li);

    let z_rec: f32 = fma(f32(layer_rec), dz_step, -Z_MAX_NORM);
    let curv: f32 = fma(-u_desc.lens.z, z_rec * z_rec, 1.0);
    let mag: f32 = fma(u_desc.lens.y * u_desc.lens.x, curv, 1.0);
    let rm: vec2<f32> = eft_sphere_rmax(z_rec);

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

    let denom: f32 = fma(rm.x, mag, rm.y * mag);
    let rho_meas: f32 = r_obs / denom;
    let inv_drho: f32 = f32(Kr - 1u) / (RHO_MAX_FRAC - RHO_MIN_FRAC);
    var ri: i32 = i32(round((rho_meas - RHO_MIN_FRAC) * inv_drho));
    ri = clamp(ri, 0, i32(Kr) - 1);
    let ring_rec: u32 = u32(ri);

    let phi_m_u: u32 = atan2_u32_from_invnorm(obs.x_obs, obs.y_obs, inv_r);
    let om_u: u32 = OM_BASE_U32 + bitcast<u32>(i32(round(z_rec * OM_SHEAR_F)));
    let phi_rec: u32 = u32_diff_to_phi(phi_m_u - (pb_u + step_u * om_u), Kphi);

    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;
    let sec_rec: u32 = select(0u, decode_vessel_sec(obs.xr, obs.yr), use_vessel);
    return DiscState(layer_rec, ring_rec, phi_rec, sec_rec);
}

fn m1_swirl_advance_fused(q: u32) -> u32 {
    let phase: u32 = reference_phase(q) + (q << 12u);
    let quad: u32 = (phase + 0x20000000u) >> 30u;
    let residual: i32 = bitcast<i32>(phase - (quad << 30u));
    let r: f32 = f32(residual) * 1.4629180792671596e-9;
    let r2: f32 = r * r;
    var s0: f32 = fma(-1.950396313e-04, r2, 8.332036330e-03);
    s0 = fma(s0, r2, -1.666665069e-01);
    s0 = fma(s0, r2, 9.999999969e-01) * r;
    var c0: f32 = fma(2.437988041e-05, r2, -1.388661913e-03);
    c0 = fma(c0, r2, 4.166661575e-02);
    c0 = fma(c0, r2, -5.000000000e-01);
    c0 = fma(c0, r2, 1.000000000e+00);
    var sn: f32 = select(s0, c0, (quad & 1u) != 0u);
    var cs: f32 = select(c0, -s0, (quad & 1u) != 0u);
    if ((quad & 2u) != 0u) { sn = -sn; cs = -cs; }
    let radius: f32 = sqrt(0.11 + 0.77 * f32((q * 2891336453u) >> 9u) / 8388608.0);
    let p: vec2<f32> = radius * vec2<f32>(sn, cs);

    let x: f32 = p.y;
    let y: f32 = p.x;
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let invnorm: f32 = inverseSqrt(fma(x, x, y * y));
    let mn: f32 = min(ax, ay) * invnorm;
    let s: f32 = mn * mn;
    var t: f32 = fma(7.653258400e+07, s, -6.428676800e+07);
    t = fma(t, s, 5.347457200e+07);
    t = fma(t, s, 1.081940600e+07);
    t = fma(t, s, 3.187889800e+07);
    t = fma(t, s, 5.117748800e+07);
    t = fma(t, s, 1.139297760e+08);
    t = fma(t, s, 6.835652480e+08);
    var measured: u32 = bitcast<u32>(i32(round(t * mn)));
    if (ay > ax) { measured = 0x40000000u - measured; }
    if (x < 0.0) { measured = 0x80000000u - measured; }
    if (y < 0.0) { measured = 0u - measured; }
    let recovered: u32 = ((measured - reference_phase(q) + 2048u) >> 12u) & MASK_20;
    return (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

// ============================================================================
// DEFAULT HIGHLINE: Fused Common-Spine Projection (`fused-common-spine`)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 3 (pb_and_vring),
// 5 (coords_obs6), 6 (out_buf), 7 (audit).
// Geometry is materialized & verified ONLY when `ST_FLAG_RETAIN_GEOMETRY` is set.
// ============================================================================
@compute @workgroup_size(256)
fn stacked_aquarius_fused_highline_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let N: u32 = u_desc.w0.x;
    if (idx >= N || u_desc.w4.w == 0u) { return; }

    let p: u32 = user_payload[idx] ^ u_desc.w4.x;
    let a: u32 = p & 0xFFu;
    let b: u32 = (p >> 8u) & 0xFFu;
    let fab: u32 = ((u_desc.fib_mat.x * a + u_desc.fib_mat.y * b) & 0xFFu) |
                   (((u_desc.fib_mat.z * a + u_desc.fib_mat.w * b) & 0xFFu) << 8u);

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let flags: u32 = u_desc.w4.z;
    let use_vessel: bool = (flags & ST_FLAG_USE_VESSEL) != 0u;
    let retain_geom: bool = (flags & ST_FLAG_RETAIN_GEOMETRY) != 0u;

    let state_base: u32 = N + idx * 7u;
    let st0: DiscState = st_input_disc(state_base, fab, L, Kr, Kphi, use_vessel);
    let st1: DiscState = DiscState(
        (st0.layer + u_desc.w3.x) % L,
        (st0.ring  + u_desc.w3.y) % Kr,
        (st0.phi   + u_desc.w3.z) % Kphi,
        select(0u, (st0.sec + u_desc.w3.w) % 12u, use_vessel)
    );

    if (retain_geom) {
        let pb_u: u32 = pb_and_vring[24u + idx];
        let obs: DiscObs5D = encode_disc_layer(st1, pb_u, u_desc.w4.y + 1u);
        let cbase: u32 = idx * 6u;
        coords_obs6[cbase + 0u] = obs.x_obs;
        coords_obs6[cbase + 1u] = obs.y_obs;
        coords_obs6[cbase + 2u] = obs.z_obs;
        coords_obs6[cbase + 3u] = 0.0;
        coords_obs6[cbase + 4u] = obs.xr;
        coords_obs6[cbase + 5u] = obs.yr;
        let rec: DiscState = decode_disc_layer(obs, pb_u, u_desc.w4.y + 1u);
        if (rec.layer != st1.layer || rec.ring != st1.ring || rec.phi != st1.phi || rec.sec != st1.sec) {
            atomicAdd(&audit[0], 1u);
        }
    }

    let stride_mod: u32 = u_desc.w0.z & MASK_20;
    let g_in: u32 = (st1.phi ^ (st1.ring << 5u) ^ (st1.layer << 10u) ^ fab) & MASK_20;
    let g_out: u32 = gray_word((gray_rank(g_in) + stride_mod) & MASK_20);

    let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fab << 4u)) ^ (idx * 0x9e3779b9u);
    let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    let phase12: u32 = st_phase_native(state_base + 2u, g_out, st1.layer, st1.ring);

    out_buf[idx] = pack_output_v2(g_out, fab, s_comp, st1.layer, st1.sec, st1.ring, st1.phi, phase12);

    if (gray_word((gray_rank(g_out) - stride_mod) & MASK_20) != g_in) {
        atomicAdd(&audit[1], 1u);
    }
    if ((st1.layer + L - u_desc.w3.x) % L != st0.layer ||
        (st1.ring  + Kr - u_desc.w3.y) % Kr != st0.ring ||
        (st1.phi   + Kphi - u_desc.w3.z) % Kphi != st0.phi ||
        (use_vessel && ((st1.sec + 12u - u_desc.w3.w) % 12u != st0.sec))) {
        atomicAdd(&audit[2], 1u);
    }
    if ((st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out) != s_init) {
        atomicAdd(&audit[3], 1u);
    }
}

// ============================================================================
// LITERAL STAGE 1: Recovered 16-op LUT-3 Bit-Sliced Fib200 Producer (32 lanes/thread)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 2 (fib_ab_buf).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_stage1_fib200_lut3_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w: u32 = gid.x;
    if (w >= u_desc.w0.y || u_desc.w4.w == 0u) { return; }
    let seed: u32 = u_desc.w4.x;
    let base: u32 = w * 32u;

    var a0: u32 = 0u; var a1: u32 = 0u; var a2: u32 = 0u; var a3: u32 = 0u;
    var a4: u32 = 0u; var a5: u32 = 0u; var a6: u32 = 0u; var a7: u32 = 0u;
    var b0: u32 = 0u; var b1: u32 = 0u; var b2: u32 = 0u; var b3: u32 = 0u;
    var b4: u32 = 0u; var b5: u32 = 0u; var b6: u32 = 0u; var b7: u32 = 0u;

    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let p: u32 = user_payload[base + lane] ^ seed;
        let av: u32 = p & 0xFFu;
        let bv: u32 = (p >> 8u) & 0xFFu;
        let bit: u32 = 1u << lane;
        if ((av & 0x01u) != 0u) { a0 |= bit; }
        if ((av & 0x02u) != 0u) { a1 |= bit; }
        if ((av & 0x04u) != 0u) { a2 |= bit; }
        if ((av & 0x08u) != 0u) { a3 |= bit; }
        if ((av & 0x10u) != 0u) { a4 |= bit; }
        if ((av & 0x20u) != 0u) { a5 |= bit; }
        if ((av & 0x40u) != 0u) { a6 |= bit; }
        if ((av & 0x80u) != 0u) { a7 |= bit; }
        if ((bv & 0x01u) != 0u) { b0 |= bit; }
        if ((bv & 0x02u) != 0u) { b1 |= bit; }
        if ((bv & 0x04u) != 0u) { b2 |= bit; }
        if ((bv & 0x08u) != 0u) { b3 |= bit; }
        if ((bv & 0x10u) != 0u) { b4 |= bit; }
        if ((bv & 0x20u) != 0u) { b5 |= bit; }
        if ((bv & 0x40u) != 0u) { b6 |= bit; }
        if ((bv & 0x80u) != 0u) { b7 |= bit; }
    }

    let ticks: u32 = u_desc.w0.w;
    for (var t: u32 = 0u; t < ticks; t = t + 1u) {
        let sum0: u32 = a0 ^ b0;
        let c0: u32   = a1 ^ b1;
        let sum1: u32 = (a0 & b0) ^ c0;
        let c1: u32   = a0 & b0;
        let c2: u32   = (a1 & b1) | (c1 & (a1 | b1));
        let sum2: u32 = a2 ^ b2 ^ c2;
        let c3: u32   = (a2 & b2) | (c2 & (a2 | b2));
        let sum3: u32 = a3 ^ b3 ^ c3;
        let c4: u32   = (a3 & b3) | (c3 & (a3 | b3));
        let sum4: u32 = a4 ^ b4 ^ c4;
        let c5: u32   = (a4 & b4) | (c4 & (a4 | b4));
        let sum5: u32 = a5 ^ b5 ^ c5;
        let c6: u32   = (a5 & b5) | (c5 & (a5 | b5));
        let sum6: u32 = a6 ^ b6 ^ c6;
        let c7: u32   = (a6 & b6) | (c6 & (a6 | b6));
        let sum7: u32 = a7 ^ b7 ^ c7;
        a0 = b0; b0 = sum0;
        a1 = b1; b1 = sum1;
        a2 = b2; b2 = sum2;
        a3 = b3; b3 = sum3;
        a4 = b4; b4 = sum4;
        a5 = b5; b5 = sum5;
        a6 = b6; b6 = sum6;
        a7 = b7; b7 = sum7;
    }

    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let av: u32 = ((a0 >> lane) & 1u)        | (((a1 >> lane) & 1u) << 1u) |
                      (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                      (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) |
                      (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        let bv: u32 = ((b0 >> lane) & 1u)        | (((b1 >> lane) & 1u) << 1u) |
                      (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                      (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) |
                      (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        fib_ab_buf[base + lane] = av | (bv << 8u);
    }
}

// ============================================================================
// LITERAL STAGES 2 + 3 + 4 RESIDENT WEBGPU PIPELINE
// Bindings statically used: 0..7 (all 8 bindings: 1 uniform + 7 storage).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_stage234_aquarius_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let N: u32 = u_desc.w0.x;
    if (idx >= N || u_desc.w4.w == 0u) { return; }

    let fib_ab: u32 = fib_ab_buf[idx];
    let flags: u32 = u_desc.w4.z;
    let use_vessel: bool = (flags & ST_FLAG_USE_VESSEL) != 0u;
    let retain_geom: bool = (flags & ST_FLAG_RETAIN_GEOMETRY) != 0u;
    let mat_swirl: bool = (flags & ST_FLAG_MATERIALIZE_SWIRL) != 0u;

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let state_base: u32 = N + idx * 7u;
    let st0: DiscState = st_input_disc(state_base, fib_ab, L, Kr, Kphi, use_vessel);

    let pb_u: u32 = pb_and_vring[24u + idx];
    let obs0: DiscObs5D = encode_disc_layer(st0, pb_u, u_desc.w4.y);
    let dec0: DiscState = decode_disc_layer(obs0, pb_u, u_desc.w4.y);

    var disc_err: u32 = 0u;
    if (dec0.layer != st0.layer || dec0.ring != st0.ring || dec0.phi != st0.phi || dec0.sec != st0.sec) {
        disc_err = disc_err + 1u;
    }

    let st1: DiscState = DiscState(
        (dec0.layer + u_desc.w3.x) % L,
        (dec0.ring  + u_desc.w3.y) % Kr,
        (dec0.phi   + u_desc.w3.z) % Kphi,
        select(0u, (dec0.sec + u_desc.w3.w) % 12u, use_vessel)
    );
    let obs1: DiscObs5D = encode_disc_layer(st1, pb_u, u_desc.w4.y + 1u);
    if (retain_geom) {
        let cbase: u32 = idx * 6u;
        coords_obs6[cbase + 0u] = obs1.x_obs;
        coords_obs6[cbase + 1u] = obs1.y_obs;
        coords_obs6[cbase + 2u] = obs1.z_obs;
        coords_obs6[cbase + 3u] = 0.0;
        coords_obs6[cbase + 4u] = obs1.xr;
        coords_obs6[cbase + 5u] = obs1.yr;
    }
    let dec1: DiscState = decode_disc_layer(obs1, pb_u, u_desc.w4.y + 1u);
    if (dec1.layer != st1.layer || dec1.ring != st1.ring || dec1.phi != st1.phi || dec1.sec != st1.sec) {
        disc_err = disc_err + 1u;
    }
    if (disc_err != 0u) {
        atomicAdd(&audit[0], disc_err);
    }

    let g_in: u32 = (dec1.phi ^ (dec1.ring << 5u) ^ (dec1.layer << 10u) ^ fib_ab) & MASK_20;
    let q: u32 = (gray_rank(g_in) * u_desc.w1.x) & MASK_20;
    var q_next: u32 = 0u;
    if (mat_swirl) { q_next = m1_next_q[q]; } else { q_next = m1_swirl_advance_fused(q); }
    let g_out: u32 = gray_word((u_desc.w1.y * q_next) & MASK_20);

    let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    let phase12: u32 = st_phase_ccu(state_base + 2u, g_out, dec1.layer, dec1.ring);

    out_buf[idx] = pack_output_v2(g_out, fib_ab, s_comp, dec1.layer, dec1.sec, dec1.ring, dec1.phi, phase12);

    let s_restored: u32 = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
    if (s_restored != s_init) { atomicAdd(&audit[3], 1u); }

    let q_inv: u32 = (gray_rank(g_out) * u_desc.w1.z) & MASK_20;
    var q_inv_next: u32 = 0u;
    if (mat_swirl) { q_inv_next = m1_next_q[q_inv]; } else { q_inv_next = m1_swirl_advance_fused(q_inv); }
    let g_back: u32 = gray_word((u_desc.w1.w * q_inv_next) & MASK_20);
    if (g_back != g_in) { atomicAdd(&audit[1], 1u); }

    let z_back: u32   = (dec1.layer + (L - u_desc.w3.x)) % L;
    let rho_back: u32 = (dec1.ring  + (Kr - u_desc.w3.y)) % Kr;
    let phi_back: u32 = (dec1.phi   + (Kphi - u_desc.w3.z)) % Kphi;
    let sec_back: u32 = select(0u, (dec1.sec + (12u - u_desc.w3.w)) % 12u, use_vessel);
    if (z_back != st0.layer || rho_back != st0.ring || phi_back != st0.phi || sec_back != st0.sec) {
        atomicAdd(&audit[2], 1u);
    }
}

// ============================================================================
// STRONGEST NATIVE WEBGPU COUNTERPART A: Algebraic Composed Native (ABI v2)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 6 (out_buf), 7 (audit).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_native_algebraic_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let N: u32 = u_desc.w0.x;
    if (idx >= N || u_desc.w4.w == 0u) { return; }

    let p: u32 = user_payload[idx] ^ u_desc.w4.x;
    let a_init: u32 = p & 0xFFu;
    let b_init: u32 = (p >> 8u) & 0xFFu;
    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;

    let a_fin: u32 = (u_desc.fib_mat.x * a_init + u_desc.fib_mat.y * b_init) & 0xFFu;
    let b_fin: u32 = (u_desc.fib_mat.z * a_init + u_desc.fib_mat.w * b_init) & 0xFFu;
    let fib_ab: u32 = a_fin | (b_fin << 8u);

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let state_base: u32 = N + idx * 7u;
    let st0: DiscState = st_input_disc(state_base, fib_ab, L, Kr, Kphi, use_vessel);

    let z1: u32   = (st0.layer + u_desc.w3.x) % L;
    let rho1: u32 = (st0.ring  + u_desc.w3.y) % Kr;
    let phi1: u32 = (st0.phi   + u_desc.w3.z) % Kphi;
    let sec1: u32 = select(0u, (st0.sec + u_desc.w3.w) % 12u, use_vessel);

    let g_in: u32 = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & MASK_20;
    let g_out: u32 = gray_word((gray_rank(g_in) + (u_desc.w0.z & MASK_20)) & MASK_20);

    let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    let phase12: u32 = st_phase_native(state_base + 2u, g_out, z1, rho1);

    out_buf[idx] = pack_output_v2(g_out, fib_ab, s_comp, z1, sec1, rho1, phi1, phase12);

    let s_restored: u32 = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
    if (s_restored != s_init) { atomicAdd(&audit[3], 1u); }
}

// ============================================================================
// STRONGEST NATIVE WEBGPU COUNTERPART B: Matched Bit-Sliced Native (ABI v2)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 6 (out_buf), 7 (audit).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_native_bitsliced_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w: u32 = gid.x;
    if (w >= u_desc.w0.y || u_desc.w4.w == 0u) { return; }
    let N: u32 = u_desc.w0.x;
    let seed: u32 = u_desc.w4.x;
    let base: u32 = w * 32u;
    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;

    var a0: u32 = 0u; var a1: u32 = 0u; var a2: u32 = 0u; var a3: u32 = 0u;
    var a4: u32 = 0u; var a5: u32 = 0u; var a6: u32 = 0u; var a7: u32 = 0u;
    var b0: u32 = 0u; var b1: u32 = 0u; var b2: u32 = 0u; var b3: u32 = 0u;
    var b4: u32 = 0u; var b5: u32 = 0u; var b6: u32 = 0u; var b7: u32 = 0u;

    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let p: u32 = user_payload[base + lane] ^ seed;
        let av: u32 = p & 0xFFu;
        let bv: u32 = (p >> 8u) & 0xFFu;
        let bit: u32 = 1u << lane;
        if ((av & 0x01u) != 0u) { a0 |= bit; }
        if ((av & 0x02u) != 0u) { a1 |= bit; }
        if ((av & 0x04u) != 0u) { a2 |= bit; }
        if ((av & 0x08u) != 0u) { a3 |= bit; }
        if ((av & 0x10u) != 0u) { a4 |= bit; }
        if ((av & 0x20u) != 0u) { a5 |= bit; }
        if ((av & 0x40u) != 0u) { a6 |= bit; }
        if ((av & 0x80u) != 0u) { a7 |= bit; }
        if ((bv & 0x01u) != 0u) { b0 |= bit; }
        if ((bv & 0x02u) != 0u) { b1 |= bit; }
        if ((bv & 0x04u) != 0u) { b2 |= bit; }
        if ((bv & 0x08u) != 0u) { b3 |= bit; }
        if ((bv & 0x10u) != 0u) { b4 |= bit; }
        if ((bv & 0x20u) != 0u) { b5 |= bit; }
        if ((bv & 0x40u) != 0u) { b6 |= bit; }
        if ((bv & 0x80u) != 0u) { b7 |= bit; }
    }

    let ticks: u32 = u_desc.w0.w;
    for (var t: u32 = 0u; t < ticks; t = t + 1u) {
        let s0: u32 = a0 ^ b0; let c1: u32 = a0 & b0;
        let x1: u32 = a1 ^ b1; let s1: u32 = x1 ^ c1; let c2: u32 = (a1 & b1) | (c1 & x1);
        let x2: u32 = a2 ^ b2; let s2: u32 = x2 ^ c2; let c3: u32 = (a2 & b2) | (c2 & x2);
        let x3: u32 = a3 ^ b3; let s3: u32 = x3 ^ c3; let c4: u32 = (a3 & b3) | (c3 & x3);
        let x4: u32 = a4 ^ b4; let s4: u32 = x4 ^ c4; let c5: u32 = (a4 & b4) | (c4 & x4);
        let x5: u32 = a5 ^ b5; let s5: u32 = x5 ^ c5; let c6: u32 = (a5 & b5) | (c5 & x5);
        let x6: u32 = a6 ^ b6; let s6: u32 = x6 ^ c6; let c7: u32 = (a6 & b6) | (c6 & x6);
        let s7: u32 = a7 ^ b7 ^ c7;
        a0 = b0; b0 = s0; a1 = b1; b1 = s1; a2 = b2; b2 = s2; a3 = b3; b3 = s3;
        a4 = b4; b4 = s4; a5 = b5; b5 = s5; a6 = b6; b6 = s6; a7 = b7; b7 = s7;
    }

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let stride_mod: u32 = u_desc.w0.z & MASK_20;
    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let idx: u32 = base + lane;
        let av: u32 = ((a0 >> lane) & 1u)        | (((a1 >> lane) & 1u) << 1u) |
                      (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                      (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) |
                      (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        let bv: u32 = ((b0 >> lane) & 1u)        | (((b1 >> lane) & 1u) << 1u) |
                      (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                      (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) |
                      (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        let fib_ab: u32 = av | (bv << 8u);
        let state_base: u32 = N + idx * 7u;
        let st0: DiscState = st_input_disc(state_base, fib_ab, L, Kr, Kphi, use_vessel);
        let z1: u32   = (st0.layer + u_desc.w3.x) % L;
        let rho1: u32 = (st0.ring  + u_desc.w3.y) % Kr;
        let phi1: u32 = (st0.phi   + u_desc.w3.z) % Kphi;
        let sec1: u32 = select(0u, (st0.sec + u_desc.w3.w) % 12u, use_vessel);
        let g_in: u32 = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & MASK_20;
        let g_out: u32 = gray_word((gray_rank(g_in) + stride_mod) & MASK_20);
        let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
        let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
        let phase12: u32 = st_phase_native(state_base + 2u, g_out, z1, rho1);
        out_buf[idx] = pack_output_v2(g_out, fib_ab, s_comp, z1, sec1, rho1, phi1, phase12);
        let s_restored: u32 = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
        if (s_restored != s_init) { atomicAdd(&audit[3], 1u); }
    }
}
