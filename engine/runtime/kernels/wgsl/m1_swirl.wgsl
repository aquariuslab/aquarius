// M1 Composable Reversible Depth Swirl Kernel (WGSL)
// Exact port of pinned aquarius-engine-opt/repro/reversible-depth-m1/swirl_capacity.mm
// Implements one-sweep materialized float2 swirl channel + Theorem A0/A18(c) Gray-stride conjugacy.

const MASK_20: u32 = 0xFFFFFu;
const SWIRL_STRIDE_PHYS: u32 = 7u;

struct M1Config {
    n_inputs: u32,
    enc_mul: u32,  // (7 * stride^-1) mod 2^20
    dec_mul: u32,  // (stride * 7^-1) mod 2^20
    _pad: u32,
}

@group(0) @binding(0) var<uniform> m1_cfg: M1Config;
@group(0) @binding(1) var<storage, read_write> positions: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> next_q: array<u32>;
@group(0) @binding(3) var<storage, read> input_gray: array<u32>;
@group(0) @binding(4) var<storage, read_write> output_gray: array<u32>;

fn reference_phase(q: u32) -> u32 {
    return q * 2654435761u + 28633115u;
}

fn gray_word(t: u32) -> u32 {
    return t ^ (t >> 1u);
}

fn gray_rank(w_in: u32) -> u32 {
    var w: u32 = w_in;
    w = w ^ (w >> 1u);
    w = w ^ (w >> 2u);
    w = w ^ (w >> 4u);
    w = w ^ (w >> 8u);
    w = w ^ (w >> 16u);
    return w & MASK_20;
}

fn encode_gray_to_q(w: u32, enc_mul: u32) -> u32 {
    return (gray_rank(w) * enc_mul) & MASK_20;
}

fn decode_q_to_gray(q: u32, dec_mul: u32) -> u32 {
    return gray_word((dec_mul * q) & MASK_20);
}

@compute @workgroup_size(256)
fn write_position(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q: u32 = gid.x;
    if (q >= m1_cfg.n_inputs) { return; }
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
    positions[q] = radius * vec2<f32>(sn, cs);
}

@compute @workgroup_size(256)
fn read_and_advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q: u32 = gid.x;
    if (q >= m1_cfg.n_inputs) { return; }
    let p: vec2<f32> = positions[q];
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
    next_q[q] = (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

@compute @workgroup_size(256)
fn apply_conjugate_stride(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= m1_cfg.n_inputs) { return; }
    let q: u32 = encode_gray_to_q(input_gray[idx], m1_cfg.enc_mul);
    output_gray[idx] = decode_q_to_gray(next_q[q], m1_cfg.dec_mul);
}
