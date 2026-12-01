// Aquarius Highline Opt-In Native GPU Comparator Shaders (Standard WebGPU 1.0 WGSL)
//
// Reuses the exact pinned M1 swirl particle kernels from
// `worktrees/aquarius-engine/aquarius/engine/runtime/kernels/wgsl/m1_swirl.wgsl`
// (`write_position`, `read_and_advance`, `apply_conjugate_stride`) verbatim, paired on the
// SAME physical WebGPU device against:
//   1. `native_gray_stride_endpoint`: strong native integer GPU endpoint kernel
//      (direct gray_rank + stride + gray_word, ~8 integer ops, zero trig/float2).
//   2. `native_gray_step_sequential`: explicitly separate bounded sequential-transition
//      contract executing `seq_steps` sequential Gray steps per element.
//   3. `pass_h_word_encode_sweep` + `pass_h_word_decode_advance_sweep` (24 B/word
//      ParticleWordH) vs `native_packed_u32_memory_sweep` (4 B/word packed u32).
//
// Zero WebGPU extensions required.

const MASK_20: u32 = 0xFFFFFu;
const SWIRL_STRIDE_PHYS: u32 = 7u;

struct M1Config {
    n_inputs: u32,
    enc_mul: u32,   // (7 * stride^-1) mod 2^20
    dec_mul: u32,   // (stride * 7^-1) mod 2^20
    stride: u32,    // logical stride in Z/2^20
    n_jobs: u32,    // saturated independent useful job multiplier
    seq_steps: u32, // bounded explicit sequential step count (separate contract)
    _pad0: u32,
    _pad1: u32,
}

// Exact 24-byte Pass H GPU-private RV32 word layout (5x f32 + 1x u32 = 24 B/word = 6x u32)
struct ParticleWordH {
    xv: f32,
    yv: f32,
    zv: f32,
    xr: f32,
    yr: f32,
    step: u32,
}

@group(0) @binding(0) var<uniform> m1_cfg: M1Config;
@group(0) @binding(1) var<storage, read_write> positions: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> next_q: array<u32>;
@group(0) @binding(3) var<storage, read> input_words: array<u32>;
@group(0) @binding(4) var<storage, read_write> output_words: array<u32>;
@group(0) @binding(5) var<storage, read_write> particle_words: array<ParticleWordH>;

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

fn encode_phase_2d(phase: u32) -> vec2<f32> {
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
    if ((quad & 2u) != 0u) {
        sn = -sn;
        cs = -cs;
    }
    return vec2<f32>(sn, cs);
}

fn decode_phase_2d(y: f32, x: f32) -> u32 {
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
    return measured;
}

// --- VERBATIM AQUARIUS M1 SWIRL KERNELS (from runtime/kernels/wgsl/m1_swirl.wgsl) ---

@compute @workgroup_size(256)
fn write_position(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q: u32 = gid.x;
    if (q >= m1_cfg.n_inputs) { return; }
    let phase: u32 = reference_phase(q) + (q << 12u);
    let sc: vec2<f32> = encode_phase_2d(phase);
    let radius: f32 = sqrt(0.11 + 0.77 * f32((q * 2891336453u) >> 9u) / 8388608.0);
    positions[q] = radius * sc;
}

@compute @workgroup_size(256)
fn read_and_advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q: u32 = gid.x;
    if (q >= m1_cfg.n_inputs) { return; }
    let p: vec2<f32> = positions[q];
    let measured: u32 = decode_phase_2d(p.x, p.y);
    let recovered: u32 = ((measured - reference_phase(q) + 2048u) >> 12u) & MASK_20;
    next_q[q] = (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

@compute @workgroup_size(256)
fn apply_conjugate_stride(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let total: u32 = m1_cfg.n_inputs * m1_cfg.n_jobs;
    if (idx >= total) { return; }
    let q: u32 = encode_gray_to_q(input_words[idx], m1_cfg.enc_mul);
    output_words[idx] = decode_q_to_gray(next_q[q], m1_cfg.dec_mul);
}

// --- STRONG NATIVE GPU ENDPOINT COMPARATOR (SAME INPUT/OUTPUT CONTRACT) ---

@compute @workgroup_size(256)
fn native_gray_stride_endpoint(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let total: u32 = m1_cfg.n_inputs * m1_cfg.n_jobs;
    if (idx >= total) { return; }
    let next_rank: u32 = (gray_rank(input_words[idx]) + m1_cfg.stride) & MASK_20;
    output_words[idx] = gray_word(next_rank);
}

// --- EXPLICIT SEPARATE SEQUENTIAL TRANSITION CONTRACT (BOUNDED S STEPS) ---

@compute @workgroup_size(256)
fn native_gray_step_sequential(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let total: u32 = m1_cfg.n_inputs * m1_cfg.n_jobs;
    if (idx >= total) { return; }
    var w: u32 = input_words[idx] & MASK_20;
    let steps: u32 = m1_cfg.seq_steps;
    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        let r: u32 = gray_rank(w);
        w = gray_word((r + 1u) & MASK_20);
    }
    output_words[idx] = w;
}

// --- PASS H PHYSICAL MEMORY (24 B/word) VS PACKED NATIVE U32 (4 B/word) ---

@compute @workgroup_size(256)
fn pass_h_word_encode_sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= m1_cfg.n_inputs) { return; }
    let w: u32 = input_words[idx];
    let lo16: u32 = w & 0xFFFFu;
    let hi16: u32 = (w >> 16u) & 0xFFFFu;
    let p0: vec2<f32> = encode_phase_2d(lo16 << 16u);
    let p1: vec2<f32> = encode_phase_2d(hi16 << 16u);
    var pw: ParticleWordH;
    pw.xv = p0.x;
    pw.yv = p0.y;
    pw.zv = 0.25 + 0.5 * f32((w >> 8u) & 0xFFu) / 255.0;
    pw.xr = p1.x;
    pw.yr = p1.y;
    pw.step = m1_cfg.stride;
    particle_words[idx] = pw;
}

@compute @workgroup_size(256)
fn pass_h_word_decode_advance_sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= m1_cfg.n_inputs) { return; }
    let pw: ParticleWordH = particle_words[idx];
    let ph0: u32 = decode_phase_2d(pw.xv, pw.yv);
    let ph1: u32 = decode_phase_2d(pw.xr, pw.yr);
    let lo16: u32 = ((ph0 + 32768u) >> 16u) & 0xFFFFu;
    let hi16: u32 = ((ph1 + 32768u) >> 16u) & 0xFFFFu;
    let w: u32 = lo16 | (hi16 << 16u);
    output_words[idx] = (w + pw.step) ^ 0xA5A55A5Au;
}

@compute @workgroup_size(256)
fn native_packed_u32_memory_sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= m1_cfg.n_inputs) { return; }
    output_words[idx] = (input_words[idx] + m1_cfg.stride) ^ 0xA5A55A5Au;
}
