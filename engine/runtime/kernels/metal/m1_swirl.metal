// M1 Composable Reversible Depth Swirl Kernel (Metal).
// Recovered verbatim from pinned aquarius-engine-opt/repro/reversible-depth-m1/swirl_capacity.mm
// with reusable Gray-stride conjugacy encode/decode entry points (Theorem A0 / A18(c)).
#include <metal_stdlib>
using namespace metal;

constant uint MASK_20 = 0xFFFFFu;
constant uint SWIRL_STRIDE_PHYS = 7u;

struct M1Config {
    uint n_inputs;
    uint enc_mul;  // (7 * stride^-1) mod 2^20
    uint dec_mul;  // (stride * 7^-1) mod 2^20
    uint _pad;
};

inline uint referencePhase(uint q) { return q * 2654435761u + 28633115u; }
inline uint grayWord(uint t) { return t ^ (t >> 1u); }
inline uint grayRank(uint w) {
    for (uint k = 1u; k < 20u; k <<= 1u) w ^= (w >> k);
    return w & MASK_20;
}

kernel void writePosition(device float2* positions [[buffer(0)]], uint q [[thread_position_in_grid]]) {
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
    if (idx >= cfg.n_inputs) return;
    uint q = (grayRank(input_gray[idx]) * cfg.enc_mul) & MASK_20;
    output_gray[idx] = grayWord((cfg.dec_mul * next_q[q]) & MASK_20);
}
