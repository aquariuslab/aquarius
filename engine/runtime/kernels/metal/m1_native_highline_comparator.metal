// Aquarius Highline Opt-In Native GPU Comparator Shaders (Metal)
//
// Reuses the exact pinned M1 swirl particle kernels from
// `worktrees/aquarius-engine/aquarius/engine/runtime/kernels/metal/m1_swirl.metal`
// (`writePosition`, `readAndAdvance`, `applyConjugateStride`) verbatim, paired on the
// SAME physical Apple M1 GPU against:
//   1. `nativeGrayStrideEndpoint`: strong native integer GPU endpoint kernel
//      (direct grayRank + stride + grayWord, ~8 integer ops, zero trig/float2).
//   2. `nativeGrayStepSequential`: explicitly separate bounded sequential-transition
//      contract executing `seq_steps` sequential Gray steps per element.
//   3. `passHWordMemorySweep` (24 B/word ParticleWordH) vs `nativePackedU32MemorySweep`
//      (4 B/word packed uint32) for identical 32-bit word payloads & parity verification.

#include <metal_stdlib>
using namespace metal;

constant uint MASK_20 = 0xFFFFFu;
constant uint SWIRL_STRIDE_PHYS = 7u;

struct M1Config {
    uint n_inputs;
    uint enc_mul;   // (7 * stride^-1) mod 2^20
    uint dec_mul;   // (stride * 7^-1) mod 2^20
    uint stride;    // logical stride in Z/2^20
    uint n_jobs;    // saturated independent useful job multiplier
    uint seq_steps; // bounded explicit sequential step count (separate contract)
    uint _pad0;
    uint _pad1;
};

// Exact 24-byte Pass H GPU-private RV32 word layout matching `runtime/src/memory.ts`
// and `rv32_metal_host_a0.mm` (5x f32 coords + 1x u32 step = 24 B/word = 6x uint32).
struct ParticleWordH {
    float xv;
    float yv;
    float zv;
    float xr;
    float yr;
    uint step;
};

inline uint referencePhase(uint q) { return q * 2654435761u + 28633115u; }
inline uint grayWord(uint t) { return t ^ (t >> 1u); }
inline uint grayRank(uint w) {
    for (uint k = 1u; k < 20u; k <<= 1u) w ^= (w >> k);
    return w & MASK_20;
}

// --- VERBATIM AQUARIUS M1 SWIRL KERNELS (from runtime/kernels/metal/m1_swirl.metal) ---

kernel void writePosition(device float2* positions [[buffer(0)]], uint q [[thread_position_in_grid]]) {
    if (q > MASK_20) return;
    uint phase = referencePhase(q) + (q << 12u);
    uint quad = (phase + 0x20000000u) >> 30u;
    int residual = as_type<int>(phase - (quad << 30u));
    float r = float(residual) * 1.4629180792671596e-9f;
    float r2 = r * r;
    float s0 = fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fma(s0, r2, -1.666665069e-01f);
    s0 = fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fma(c0, r2, 4.166661575e-02f);
    c0 = fma(c0, r2, -5.000000000e-01f);
    c0 = fma(c0, r2, 1.000000000e+00f);
    float sn = (quad & 1u) ? c0 : s0;
    float cs = (quad & 1u) ? -s0 : c0;
    if (quad & 2u) { sn = -sn; cs = -cs; }
    float radius = sqrt(0.11f + 0.77f * float((q * 2891336453u) >> 9u) / 8388608.0f);
    positions[q] = radius * float2(sn, cs);
}

kernel void readAndAdvance(
    device const float2* positions [[buffer(0)]],
    device uint* next [[buffer(1)]],
    uint q [[thread_position_in_grid]]
) {
    if (q > MASK_20) return;
    float2 p = positions[q];
    float x = p.y, y = p.x;
    float ax = abs(x), ay = abs(y), invnorm = rsqrt(fma(x, x, y * y));
    float mn = min(ax, ay) * invnorm, s = mn * mn;
    float t = fma(7.653258400e+07f, s, -6.428676800e+07f);
    t = fma(t, s, 5.347457200e+07f);
    t = fma(t, s, 1.081940600e+07f);
    t = fma(t, s, 3.187889800e+07f);
    t = fma(t, s, 5.117748800e+07f);
    t = fma(t, s, 1.139297760e+08f);
    t = fma(t, s, 6.835652480e+08f);
    uint measured = uint(int(rint(t * mn)));
    if (ay > ax) measured = 0x40000000u - measured;
    if (x < 0.0f) measured = 0x80000000u - measured;
    if (y < 0.0f) measured = 0u - measured;
    uint recovered = ((measured - referencePhase(q) + 2048u) >> 12u) & MASK_20;
    next[q] = (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

kernel void applyConjugateStride(
    constant M1Config& cfg [[buffer(0)]],
    device const uint* next_q [[buffer(1)]],
    device const uint* input_gray [[buffer(2)]],
    device uint* output_gray [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    uint total = cfg.n_inputs * cfg.n_jobs;
    if (idx >= total) return;
    uint q = (grayRank(input_gray[idx]) * cfg.enc_mul) & MASK_20;
    output_gray[idx] = grayWord((cfg.dec_mul * next_q[q]) & MASK_20);
}

// --- STRONG NATIVE GPU ENDPOINT COMPARATOR (SAME INPUT/OUTPUT CONTRACT) ---

kernel void nativeGrayStrideEndpoint(
    constant M1Config& cfg [[buffer(0)]],
    device const uint* input_gray [[buffer(1)]],
    device uint* output_gray [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    uint total = cfg.n_inputs * cfg.n_jobs;
    if (idx >= total) return;
    uint next_rank = (grayRank(input_gray[idx]) + cfg.stride) & MASK_20;
    output_gray[idx] = grayWord(next_rank);
}

// --- EXPLICIT SEPARATE SEQUENTIAL TRANSITION CONTRACT (BOUNDED S STEPS) ---

kernel void nativeGrayStepSequential(
    constant M1Config& cfg [[buffer(0)]],
    device const uint* input_gray [[buffer(1)]],
    device uint* output_gray [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    uint total = cfg.n_inputs * cfg.n_jobs;
    if (idx >= total) return;
    uint w = input_gray[idx] & MASK_20;
    uint steps = cfg.seq_steps;
    for (uint s = 0u; s < steps; ++s) {
        uint r = grayRank(w);
        w = grayWord((r + 1u) & MASK_20);
    }
    output_gray[idx] = w;
}

// --- PASS H PHYSICAL MEMORY (24 B/word) VS PACKED NATIVE UINT32 (4 B/word) ---

inline float2 encodePhase2D(uint phase) {
    uint quad = (phase + 0x20000000u) >> 30u;
    int residual = as_type<int>(phase - (quad << 30u));
    float r = float(residual) * 1.4629180792671596e-9f;
    float r2 = r * r;
    float s0 = fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fma(s0, r2, -1.666665069e-01f);
    s0 = fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fma(c0, r2, 4.166661575e-02f);
    c0 = fma(c0, r2, -5.000000000e-01f);
    c0 = fma(c0, r2, 1.000000000e+00f);
    float sn = (quad & 1u) ? c0 : s0;
    float cs = (quad & 1u) ? -s0 : c0;
    if (quad & 2u) { sn = -sn; cs = -cs; }
    return float2(sn, cs);
}

inline uint decodePhase2D(float y, float x) {
    float ax = abs(x), ay = abs(y), invnorm = rsqrt(fma(x, x, y * y));
    float mn = min(ax, ay) * invnorm, s = mn * mn;
    float t = fma(7.653258400e+07f, s, -6.428676800e+07f);
    t = fma(t, s, 5.347457200e+07f);
    t = fma(t, s, 1.081940600e+07f);
    t = fma(t, s, 3.187889800e+07f);
    t = fma(t, s, 5.117748800e+07f);
    t = fma(t, s, 1.139297760e+08f);
    t = fma(t, s, 6.835652480e+08f);
    uint measured = uint(int(rint(t * mn)));
    if (ay > ax) measured = 0x40000000u - measured;
    if (x < 0.0f) measured = 0x80000000u - measured;
    if (y < 0.0f) measured = 0u - measured;
    return measured;
}

kernel void passHWordEncodeSweep(
    constant M1Config& cfg [[buffer(0)]],
    device const uint* input_words [[buffer(1)]],
    device ParticleWordH* particle_words [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= cfg.n_inputs) return;
    uint w = input_words[idx];
    uint lo16 = w & 0xFFFFu;
    uint hi16 = (w >> 16u) & 0xFFFFu;
    float2 p0 = encodePhase2D(lo16 << 16u);
    float2 p1 = encodePhase2D(hi16 << 16u);
    ParticleWordH pw;
    pw.xv = p0.x;
    pw.yv = p0.y;
    pw.zv = 0.25f + 0.5f * float((w >> 8u) & 0xFFu) / 255.0f;
    pw.xr = p1.x;
    pw.yr = p1.y;
    pw.step = cfg.stride;
    particle_words[idx] = pw;
}

kernel void passHWordDecodeAdvanceSweep(
    constant M1Config& cfg [[buffer(0)]],
    device const ParticleWordH* particle_words [[buffer(1)]],
    device uint* output_words [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= cfg.n_inputs) return;
    ParticleWordH pw = particle_words[idx];
    uint ph0 = decodePhase2D(pw.xv, pw.yv);
    uint ph1 = decodePhase2D(pw.xr, pw.yr);
    uint lo16 = ((ph0 + 32768u) >> 16u) & 0xFFFFu;
    uint hi16 = ((ph1 + 32768u) >> 16u) & 0xFFFFu;
    uint w = lo16 | (hi16 << 16u);
    output_words[idx] = (w + pw.step) ^ 0xA5A55A5Au;
}

kernel void nativePackedU32MemorySweep(
    constant M1Config& cfg [[buffer(0)]],
    device const uint* input_words [[buffer(1)]],
    device uint* output_words [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= cfg.n_inputs) return;
    output_words[idx] = (input_words[idx] + cfg.stride) ^ 0xA5A55A5Au;
}
