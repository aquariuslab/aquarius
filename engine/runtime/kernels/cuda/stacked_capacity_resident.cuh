// ============================================================================
// Aquarius Wave 021 — Resident CUDA Composed-Capacity Kernels & Native Baselines
// (`stacked_capacity_resident.cuh`)
//
// Reuses:
//   - lanes/gpu-optimization/kernels/cuda/rv32_particle_cuda_a0.cuh (A0 LUT5/LUT3/Vec-LOP3)
//   - recovered/fib200_lut3_extracted.h (hardware PTX `lop3.b32` 16-op LUT-3 Fib200!)
//   - kernels/common/stacked_capacity_abi.h (shared 128 B descriptor + 16 B output contract)
//
// Zero intermediate host roundtrips: Stage 0 (A0 RV32) -> On-GPU Pass H bridge ->
// Stage 1 (PTX lop3.b32 Fib200) -> Stage 2 (EFT Disc-Layer + CRT) -> Stage 3
// (M1 Z/2^20 Swirl Conjugacy) -> Stage 4 (Bennett Compute-Copy-Uncompute) execute
// strictly inside one CUDA stream on device-resident buffers, alongside BOTH
// strongest native CUDA counterparts (`stacked_cuda_native_algebraic` and
// `stacked_cuda_native_bitsliced`).
// ============================================================================
#pragma once

#include <cmath>
#include <cstdint>
#if __has_include("stacked_capacity_abi.h")
#include "stacked_capacity_abi.h"
#else
#include "../common/stacked_capacity_abi.h"
#endif
#if __has_include("fib200_lut3_extracted.h")
#include "fib200_lut3_extracted.h"
#elif __has_include("../common/fib200_lut3_extracted.h")
#include "../common/fib200_lut3_extracted.h"
#else
#include "../../recovered/fib200_lut3_extracted.h"
#endif

namespace aquarius_stacked_cuda {

#if defined(__CUDACC__)

static constexpr float ST_Z_MAX_NORM      = 0.85f;
static constexpr float ST_RHO_MIN_FRAC    = 0.20f;
static constexpr float ST_RHO_MAX_FRAC    = 0.94f;
static constexpr uint32_t ST_OM_BASE_U32  = 6287551u;
static constexpr float ST_OM_SHEAR_F      = 528000.75f;
static constexpr float ST_TAU_OVER_2_32_F = 1.46291811997656396e-09f;
static constexpr float ST_TAN15_F         = 0.26794919243112270647f;
static constexpr float ST_TAN75_F         = 3.73205080756887729353f;
static constexpr float ST_INV_TWO32_F     = 2.3283064365386963e-10f;

struct StackedDiscObs5D {
    float x_obs, y_obs, z_obs, xr, yr;
};

struct StackedDiscState {
    uint32_t layer, ring, phi, sec;
};

__device__ __forceinline__ void st_barrier_3d(float& x, float& y, float& z) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(x), "+f"(y), "+f"(z));
#else
    (void)x; (void)y; (void)z;
#endif
}

__device__ __forceinline__ float st_rsqrt_nr(float x) {
    float y = rsqrtf(x);
    return fmaf(y, fmaf(-0.5f * x, y * y, 0.5f), y);
}

__device__ __forceinline__ void st_sincos_u32_exact(uint32_t t_u, float& sn, float& cs) {
    uint32_t q = (t_u + 0x20000000u) >> 30u;
    int32_t oct_i = static_cast<int32_t>(t_u - (q << 30u));
    float r = static_cast<float>(oct_i) * ST_TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fmaf(c0, r2, 4.166661575e-02f);
    c0 = fmaf(c0, r2, -5.000000000e-01f);
    c0 = fmaf(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) { s_out = -s_out; c_out = -c_out; }
    sn = s_out;
    cs = c_out;
}

__device__ __forceinline__ uint32_t st_atan2_u32_invnorm(float y, float x, float inv_norm) {
    float ax = fabsf(x), ay = fabsf(y);
    float mn = fminf(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = fmaf(7.653258400e+07f, s, -6.428676800e+07f);
    r = fmaf(r, s, 5.347457200e+07f);
    r = fmaf(r, s, 1.081940600e+07f);
    r = fmaf(r, s, 3.187889800e+07f);
    r = fmaf(r, s, 5.117748800e+07f);
    r = fmaf(r, s, 1.139297760e+08f);
    r = fmaf(r, s, 6.835652480e+08f);
    uint32_t r_u = static_cast<uint32_t>(static_cast<int32_t>(rintf(r * mn)));
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

__device__ __forceinline__ uint32_t st_decode_vessel_sec(float xr, float yr) {
    float ax = fabsf(xr), ay = fabsf(yr);
    int q = static_cast<int>(ay >= ST_TAN15_F * ax) + static_cast<int>(ay >= ax) + static_cast<int>(ay >= ST_TAN75_F * ax);
    if (xr >= 0.0f) {
        return static_cast<uint32_t>((yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q)));
    }
    return static_cast<uint32_t>((yr >= 0.0f) ? (6 - q) : (6 + q));
}

__device__ __forceinline__ void st_eft_sphere_rmax(float z, float& hi, float& lo) {
    float z2_hi = z * z;
    float z2_lo = fmaf(z, z, -z2_hi);
    float s_hi = 1.0f - z2_hi;
    float s_lo = ((1.0f - s_hi) - z2_hi) - z2_lo;
    float rinv = st_rsqrt_nr(s_hi);
    hi = s_hi * rinv;
    lo = 0.5f * rinv * (fmaf(-hi, hi, s_hi) + s_lo);
}

__device__ __forceinline__ uint32_t st_phi_to_u32_offset(uint32_t phi, uint32_t kphi) {
    uint32_t q_hi = (phi << 12u) / kphi;
    uint32_t r_hi = (phi << 12u) - q_hi * kphi;
    uint32_t num_mid = r_hi << 10u;
    uint32_t q_mid = num_mid / kphi;
    uint32_t r_mid = num_mid - q_mid * kphi;
    uint32_t num_lo = (r_mid << 10u) + (kphi >> 1u);
    uint32_t q_lo = num_lo / kphi;
    return (q_hi << 20u) + (q_mid << 10u) + q_lo;
}

__device__ __forceinline__ uint32_t st_u32_diff_to_phi(uint32_t diff_u, uint32_t kphi) {
    float f_val = static_cast<float>(diff_u) * ST_INV_TWO32_F * static_cast<float>(kphi);
    uint32_t idx = static_cast<uint32_t>(static_cast<int32_t>(rintf(f_val)));
    return (idx >= kphi) ? 0u : idx;
}

__device__ __forceinline__ StackedDiscObs5D st_encode_disc(
    StackedDiscState st, uint32_t pb_u, uint32_t step_u,
    const StackedRuntimeDesc& d, const float* v_xring, const float* v_yring
) {
    float dz_step = (2.0f * ST_Z_MAX_NORM) / static_cast<float>(d.crt_L - 1u);
    float z_layer = fmaf(static_cast<float>(st.layer), dz_step, -ST_Z_MAX_NORM);
    float drho_step = (ST_RHO_MAX_FRAC - ST_RHO_MIN_FRAC) / static_cast<float>(d.crt_Kr - 1u);
    float rho_frac = fmaf(static_cast<float>(st.ring), drho_step, ST_RHO_MIN_FRAC);
    float rm_hi = 0.0f, rm_lo = 0.0f;
    st_eft_sphere_rmax(z_layer, rm_hi, rm_lo);
    float rho_hi = rm_hi * rho_frac;
    float rho_lo = fmaf(rm_hi, rho_frac, -rho_hi) + (rm_lo * rho_frac);
    uint32_t om_u = ST_OM_BASE_U32 + static_cast<uint32_t>(static_cast<int32_t>(rintf(z_layer * ST_OM_SHEAR_F)));
    uint32_t phi_u = pb_u + step_u * om_u + st_phi_to_u32_offset(st.phi, d.crt_Kphi);
    float sn = 0.0f, cs = 0.0f;
    st_sincos_u32_exact(phi_u, sn, cs);
    float curv = fmaf(-d.alpha_z_curv, z_layer * z_layer, 1.0f);
    float mag = fmaf(d.eps_radial_mag * d.cos_phi_ac, curv, 1.0f);
    float dz_lens = d.eps_axial_shift * d.cos_phi_ac;
    float m_hi = rho_hi * mag;
    float m_lo = fmaf(rho_hi, mag, -m_hi) + (rho_lo * mag);
    StackedDiscObs5D out;
    out.x_obs = fmaf(m_hi, sn, m_lo * sn);
    out.y_obs = fmaf(m_hi, cs, m_lo * cs);
    out.z_obs = z_layer + dz_lens;
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    out.xr = uv ? v_xring[st.sec % 12u] : 0.0f;
    out.yr = uv ? v_yring[st.sec % 12u] : 0.0f;
    st_barrier_3d(out.x_obs, out.y_obs, out.z_obs);
    return out;
}

__device__ __forceinline__ StackedDiscState st_decode_disc(
    StackedDiscObs5D obs, uint32_t pb_u, uint32_t step_u, const StackedRuntimeDesc& d
) {
    float dz_step = (2.0f * ST_Z_MAX_NORM) / static_cast<float>(d.crt_L - 1u);
    float inv_dz_step = static_cast<float>(d.crt_L - 1u) / (2.0f * ST_Z_MAX_NORM);
    float z_meas = obs.z_obs - d.eps_axial_shift * d.cos_phi_ac;
    int li = static_cast<int>(rintf((z_meas + ST_Z_MAX_NORM) * inv_dz_step));
    if (li < 0) li = 0;
    if (li >= static_cast<int>(d.crt_L)) li = static_cast<int>(d.crt_L) - 1;
    uint32_t layer_rec = static_cast<uint32_t>(li);
    float z_rec = fmaf(static_cast<float>(layer_rec), dz_step, -ST_Z_MAX_NORM);
    float curv = fmaf(-d.alpha_z_curv, z_rec * z_rec, 1.0f);
    float mag = fmaf(d.eps_radial_mag * d.cos_phi_ac, curv, 1.0f);
    float rm_hi = 0.0f, rm_lo = 0.0f;
    st_eft_sphere_rmax(z_rec, rm_hi, rm_lo);

    float px_hi = obs.x_obs * obs.x_obs;
    float px_lo = fmaf(obs.x_obs, obs.x_obs, -px_hi);
    float py_hi = obs.y_obs * obs.y_obs;
    float py_lo = fmaf(obs.y_obs, obs.y_obs, -py_hi);
    float mx_p = fmaxf(px_hi, py_hi);
    float mn_p = fminf(px_hi, py_hi);
    float s_r2 = mx_p + mn_p;
    float r2_lo = (mn_p - (s_r2 - mx_p)) + (px_lo + py_lo);
    float r2_tot = fmaxf(s_r2 + r2_lo, 1e-12f);
    float inv_r = st_rsqrt_nr(r2_tot);
    float r0 = r2_tot * inv_r;
    float r_obs = fmaf(0.5f * inv_r, fmaf(-r0, r0, s_r2) + r2_lo, r0);

    float denom = fmaf(rm_hi, mag, rm_lo * mag);
    float rho_meas = r_obs / denom;
    float inv_drho = static_cast<float>(d.crt_Kr - 1u) / (ST_RHO_MAX_FRAC - ST_RHO_MIN_FRAC);
    int ri = static_cast<int>(rintf((rho_meas - ST_RHO_MIN_FRAC) * inv_drho));
    if (ri < 0) ri = 0;
    if (ri >= static_cast<int>(d.crt_Kr)) ri = static_cast<int>(d.crt_Kr) - 1;
    uint32_t ring_rec = static_cast<uint32_t>(ri);

    uint32_t phi_m_u = st_atan2_u32_invnorm(obs.x_obs, obs.y_obs, inv_r);
    uint32_t om_u = ST_OM_BASE_U32 + static_cast<uint32_t>(static_cast<int32_t>(rintf(z_rec * ST_OM_SHEAR_F)));
    uint32_t phi_rec = st_u32_diff_to_phi(phi_m_u - (pb_u + step_u * om_u), d.crt_Kphi);
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    uint32_t sec_rec = uv ? st_decode_vessel_sec(obs.xr, obs.yr) : 0u;
    return StackedDiscState{layer_rec, ring_rec, phi_rec, sec_rec};
}

__device__ __forceinline__ uint32_t st_m1_swirl_advance_fused(uint32_t q) {
    uint32_t ref_p = q * 2654435761u + 28633115u;
    uint32_t phase = ref_p + (q << 12u);
    uint32_t quad = (phase + 0x20000000u) >> 30u;
    int32_t residual = static_cast<int32_t>(phase - (quad << 30u));
    float r = static_cast<float>(residual) * 1.4629180792671596e-9f;
    float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fmaf(c0, r2, 4.166661575e-02f);
    c0 = fmaf(c0, r2, -5.000000000e-01f);
    c0 = fmaf(c0, r2, 1.000000000e+00f);
    float sn = (quad & 1u) ? c0 : s0;
    float cs = (quad & 1u) ? -s0 : c0;
    if (quad & 2u) { sn = -sn; cs = -cs; }
    float radius = sqrtf(0.11f + 0.77f * static_cast<float>((q * 2891336453u) >> 9u) / 8388608.0f);
    float py = radius * sn, px = radius * cs, pz = 0.0f;
    st_barrier_3d(px, py, pz);
    float ax = fabsf(px), ay = fabsf(py);
    float invnorm = rsqrtf(fmaf(px, px, py * py));
    float mn = fminf(ax, ay) * invnorm;
    float s = mn * mn;
    float t = fmaf(7.653258400e+07f, s, -6.428676800e+07f);
    t = fmaf(t, s, 5.347457200e+07f);
    t = fmaf(t, s, 1.081940600e+07f);
    t = fmaf(t, s, 3.187889800e+07f);
    t = fmaf(t, s, 5.117748800e+07f);
    t = fmaf(t, s, 1.139297760e+08f);
    t = fmaf(t, s, 6.835652480e+08f);
    uint32_t measured = static_cast<uint32_t>(static_cast<int32_t>(rintf(t * mn)));
    if (ay > ax) measured = 0x40000000u - measured;
    if (px < 0.0f) measured = 0x80000000u - measured;
    if (py < 0.0f) measured = 0u - measured;
    uint32_t recovered = ((measured - ref_p + 2048u) >> 12u) & STACKED_MASK_20;
    return (recovered + STACKED_SWIRL_PHYS_STRIDE) & STACKED_MASK_20;
}

__device__ __forceinline__ uint32_t st_cuda_phase_get(const uint32_t* v, uint32_t field) {
    uint32_t bit = 12u * field;
    uint32_t w = bit >> 5u;
    uint32_t off = bit & 31u;
    uint32_t x = v[w] >> off;
    if (off > 20u) x |= v[w + 1u] << (32u - off);
    return x & 0xFFFu;
}

__device__ __forceinline__ void st_cuda_phase_swap(uint32_t& x, uint32_t& y, uint32_t control) {
    uint32_t delta = (x ^ y) & control & 0xFFFu;
    x ^= delta;
    y ^= delta;
}

__device__ __forceinline__ uint32_t st_cuda_phase_ccu(
    const uint32_t* v, uint32_t gray, uint32_t z, uint32_t rho, StackedAuditCounters* audit
) {
    uint32_t p[8];
    for (uint32_t i = 0u; i < 8u; ++i) p[i] = st_cuda_phase_get(v, i);
    uint32_t b0 = st_cuda_phase_get(v, 8u)  ^ (gray & 0xFFFu);
    uint32_t b1 = st_cuda_phase_get(v, 9u)  ^ (z    & 0xFFFu);
    uint32_t b2 = st_cuda_phase_get(v, 10u) ^ (rho  & 0xFFFu);
    st_cuda_phase_swap(p[0], p[1], b0); st_cuda_phase_swap(p[2], p[3], b0);
    st_cuda_phase_swap(p[4], p[5], b0); st_cuda_phase_swap(p[6], p[7], b0);
    st_cuda_phase_swap(p[0], p[2], b1); st_cuda_phase_swap(p[4], p[6], b1);
    st_cuda_phase_swap(p[0], p[4], b2);
    uint32_t target = (st_cuda_phase_get(v, 11u) ^ p[0]) & 0xFFFu;
    st_cuda_phase_swap(p[0], p[4], b2);
    st_cuda_phase_swap(p[0], p[2], b1); st_cuda_phase_swap(p[4], p[6], b1);
    st_cuda_phase_swap(p[0], p[1], b0); st_cuda_phase_swap(p[2], p[3], b0);
    st_cuda_phase_swap(p[4], p[5], b0); st_cuda_phase_swap(p[6], p[7], b0);
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (p[i] != st_cuda_phase_get(v, i)) atomicAdd(&audit->bennett_uncompute_errors, 1u);
    }
    return target;
}

__device__ __forceinline__ uint32_t st_cuda_phase_native(
    const uint32_t* v, uint32_t gray, uint32_t z, uint32_t rho
) {
    uint32_t b0 = (st_cuda_phase_get(v, 8u)  ^ (gray & 0xFFFu)) & 0xFFFu;
    uint32_t b1 = (st_cuda_phase_get(v, 9u)  ^ (z    & 0xFFFu)) & 0xFFFu;
    uint32_t b2 = (st_cuda_phase_get(v, 10u) ^ (rho  & 0xFFFu)) & 0xFFFu;
    uint32_t a = (st_cuda_phase_get(v, 0u) & ~b0) | (st_cuda_phase_get(v, 1u) & b0);
    uint32_t b = (st_cuda_phase_get(v, 2u) & ~b0) | (st_cuda_phase_get(v, 3u) & b0);
    uint32_t c = (st_cuda_phase_get(v, 4u) & ~b0) | (st_cuda_phase_get(v, 5u) & b0);
    uint32_t d = (st_cuda_phase_get(v, 6u) & ~b0) | (st_cuda_phase_get(v, 7u) & b0);
    uint32_t e = (a & ~b1) | (b & b1);
    uint32_t f = (c & ~b1) | (d & b1);
    return (st_cuda_phase_get(v, 11u) ^ ((e & ~b2) | (f & b2))) & 0xFFFu;
}

__device__ __forceinline__ StackedDiscState st_cuda_input_disc(
    const uint32_t* v, uint32_t fab, uint32_t L, uint32_t Kr, uint32_t Kphi, bool uv
) {
    uint64_t code = static_cast<uint64_t>(v[0]) | (static_cast<uint64_t>(v[1]) << 32u);
    return StackedDiscState{
        static_cast<uint32_t>((code & 0xFFFFFull) + fab) % L,
        static_cast<uint32_t>(((code >> 20u) & 0x3FFFFull) + fab) % Kr,
        static_cast<uint32_t>(((code >> 38u) & 0xFFFFFull) + fab) % Kphi,
        uv ? static_cast<uint32_t>((code >> 58u) & 0xFull) % 12u : 0u
    };
}

__device__ __forceinline__ StackedElementOutput st_cuda_pack_output_v2(
    uint32_t g_out, uint32_t fab, uint32_t s_comp,
    uint32_t z1, uint32_t sec1, uint32_t rho1, uint32_t phi1, uint32_t phase12
) {
    return StackedElementOutput{
        (g_out & STACKED_MASK_20) | ((fab & 0xFFFu) << 20u),
        s_comp,
        (z1 & STACKED_MASK_20) | ((sec1 & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u),
        (rho1 & 0x3FFFFu) | ((phi1 & 0x3FFFu) << 18u),
        ((phi1 >> 14u) & 0x3Fu) | ((phase12 & 0xFFFu) << 6u)
    };
}

// ============================================================================
// DEFAULT HIGHLINE: Fused Common-Spine Projection (`fused-common-spine`, ABI v2)
// Geometry is materialized & verified ONLY when `STACKED_FLAG_RETAIN_GEOMETRY` is set.
// ============================================================================
__global__ void stacked_cuda_aquarius_fused_highline(
    const StackedRuntimeDesc* __restrict__ desc,
    const float* __restrict__ v_xring,
    const float* __restrict__ v_yring,
    const uint32_t* __restrict__ user_payload,
    const uint32_t* __restrict__ pb_u_in,
    float* __restrict__ coords_obs6,
    StackedElementOutput* __restrict__ out_buf,
    StackedAuditCounters* __restrict__ audit
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= desc->n_elements || desc->eligibility_ok == 0u) return;
    StackedRuntimeDesc d = *desc;
    uint32_t p = user_payload[idx] ^ d.payload_seed;
    uint32_t a = p & 0xFFu, b = (p >> 8u) & 0xFFu;
    uint32_t fab = ((d.fib_m00 * a + d.fib_m01 * b) & 0xFFu) |
                   (((d.fib_m10 * a + d.fib_m11 * b) & 0xFFu) << 8u);
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    bool rg = (d.flags & STACKED_FLAG_RETAIN_GEOMETRY) != 0u;
    const uint32_t* state_in = user_payload + d.n_elements + static_cast<size_t>(idx) * 7u;
    StackedDiscState st0 = st_cuda_input_disc(state_in, fab, d.crt_L, d.crt_Kr, d.crt_Kphi, uv);
    StackedDiscState st1{
        (st0.layer + d.eff_dz) % d.crt_L,
        (st0.ring  + d.eff_drho) % d.crt_Kr,
        (st0.phi   + d.eff_dphi) % d.crt_Kphi,
        uv ? ((st0.sec + d.eff_dsec) % 12u) : 0u
    };
    if (rg) {
        uint32_t pb_u = pb_u_in[idx];
        StackedDiscObs5D obs1 = st_encode_disc(st1, pb_u, d.step_u + 1u, d, v_xring, v_yring);
        coords_obs6[idx * 6u + 0u] = obs1.x_obs;
        coords_obs6[idx * 6u + 1u] = obs1.y_obs;
        coords_obs6[idx * 6u + 2u] = obs1.z_obs;
        coords_obs6[idx * 6u + 3u] = 0.0f;
        coords_obs6[idx * 6u + 4u] = obs1.xr;
        coords_obs6[idx * 6u + 5u] = obs1.yr;
        StackedDiscState rec = st_decode_disc(obs1, pb_u, d.step_u + 1u, d);
        if (rec.layer != st1.layer || rec.ring != st1.ring || rec.phi != st1.phi || rec.sec != st1.sec) {
            atomicAdd(&audit->disc_roundtrip_errors, 1u);
        }
    }
    uint32_t stride_mod = d.odd_stride & STACKED_MASK_20;
    uint32_t g_in = (st1.phi ^ (st1.ring << 5u) ^ (st1.layer << 10u) ^ fab) & STACKED_MASK_20;
    uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g_in) + stride_mod) & STACKED_MASK_20);
    uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fab << 4u)) ^ (idx * 0x9e3779b9u);
    uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    uint32_t phase12 = st_cuda_phase_native(state_in + 2u, g_out, st1.layer, st1.ring);
    out_buf[idx] = st_cuda_pack_output_v2(g_out, fab, s_comp, st1.layer, st1.sec, st1.ring, st1.phi, phase12);

    if (stacked_gray_word_20((stacked_gray_rank_20(g_out) - stride_mod) & STACKED_MASK_20) != g_in) {
        atomicAdd(&audit->m1_inverse_errors, 1u);
    }
    if ((st1.layer + d.crt_L - d.eff_dz) % d.crt_L != st0.layer ||
        (st1.ring  + d.crt_Kr - d.eff_drho) % d.crt_Kr != st0.ring ||
        (st1.phi   + d.crt_Kphi - d.eff_dphi) % d.crt_Kphi != st0.phi ||
        (uv && ((st1.sec + 12u - d.eff_dsec) % 12u != st0.sec))) {
        atomicAdd(&audit->crt_inverse_errors, 1u);
    }
    if ((stacked_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out) != s_init) {
        atomicAdd(&audit->bennett_uncompute_errors, 1u);
    }
}

__global__ void stacked_cuda_stage1_fib200_lut3(
    const StackedRuntimeDesc* __restrict__ desc,
    const uint32_t* __restrict__ user_payload,
    uint32_t* __restrict__ fib_ab_out
) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= desc->word_groups_32 || desc->eligibility_ok == 0u) return;
    uint32_t seed = desc->payload_seed;
    uint32_t base = w * 32u;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t p = user_payload[base + lane] ^ seed;
        uint32_t av = p & 0xFFu, bv = (p >> 8u) & 0xFFu;
        uint32_t bit = 1u << lane;
        if (av & 0x01u) a0 |= bit; if (av & 0x02u) a1 |= bit;
        if (av & 0x04u) a2 |= bit; if (av & 0x08u) a3 |= bit;
        if (av & 0x10u) a4 |= bit; if (av & 0x20u) a5 |= bit;
        if (av & 0x40u) a6 |= bit; if (av & 0x80u) a7 |= bit;
        if (bv & 0x01u) b0 |= bit; if (bv & 0x02u) b1 |= bit;
        if (bv & 0x04u) b2 |= bit; if (bv & 0x08u) b3 |= bit;
        if (bv & 0x10u) b4 |= bit; if (bv & 0x20u) b5 |= bit;
        if (bv & 0x40u) b6 |= bit; if (bv & 0x80u) b7 |= bit;
    }
    uint32_t ticks = desc->fib_ticks;
    for (uint32_t t = 0u; t < ticks; ++t) {
        aq_fib200_lut3_tick32(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7);
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t av = ((a0 >> lane) & 1u) | (((a1 >> lane) & 1u) << 1u) | (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                      (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) | (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        uint32_t bv = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1u) | (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                      (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) | (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        fib_ab_out[base + lane] = av | (bv << 8u);
    }
}

__global__ void stacked_cuda_stage234_aquarius(
    const StackedRuntimeDesc* __restrict__ desc,
    const float* __restrict__ v_xring,
    const float* __restrict__ v_yring,
    const uint32_t* __restrict__ user_payload,
    const uint32_t* __restrict__ fib_ab_in,
    const uint32_t* __restrict__ pb_u_in,
    const uint32_t* __restrict__ m1_next_q,
    float* __restrict__ coords_obs6,
    StackedElementOutput* __restrict__ out_buf,
    StackedAuditCounters* __restrict__ audit
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= desc->n_elements || desc->eligibility_ok == 0u) return;
    StackedRuntimeDesc d = *desc;
    uint32_t fib_ab = fib_ab_in[idx];
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    bool rg = (d.flags & STACKED_FLAG_RETAIN_GEOMETRY) != 0u;
    bool ms = (d.flags & STACKED_FLAG_MATERIALIZE_SWIRL) != 0u;

    const uint32_t* state_in = user_payload + d.n_elements + static_cast<size_t>(idx) * 7u;
    StackedDiscState st0 = st_cuda_input_disc(state_in, fib_ab, d.crt_L, d.crt_Kr, d.crt_Kphi, uv);
    uint32_t pb_u = pb_u_in[idx];
    StackedDiscObs5D obs0 = st_encode_disc(st0, pb_u, d.step_u, d, v_xring, v_yring);
    StackedDiscState dec0 = st_decode_disc(obs0, pb_u, d.step_u, d);
    uint32_t disc_err = (dec0.layer != st0.layer || dec0.ring != st0.ring || dec0.phi != st0.phi || dec0.sec != st0.sec) ? 1u : 0u;

    StackedDiscState st1{
        (dec0.layer + d.eff_dz) % d.crt_L,
        (dec0.ring  + d.eff_drho) % d.crt_Kr,
        (dec0.phi   + d.eff_dphi) % d.crt_Kphi,
        uv ? ((dec0.sec + d.eff_dsec) % 12u) : 0u
    };
    StackedDiscObs5D obs1 = st_encode_disc(st1, pb_u, d.step_u + 1u, d, v_xring, v_yring);
    if (rg) {
        coords_obs6[idx * 6u + 0u] = obs1.x_obs;
        coords_obs6[idx * 6u + 1u] = obs1.y_obs;
        coords_obs6[idx * 6u + 2u] = obs1.z_obs;
        coords_obs6[idx * 6u + 3u] = 0.0f;
        coords_obs6[idx * 6u + 4u] = obs1.xr;
        coords_obs6[idx * 6u + 5u] = obs1.yr;
    }
    StackedDiscState dec1 = st_decode_disc(obs1, pb_u, d.step_u + 1u, d);
    if (dec1.layer != st1.layer || dec1.ring != st1.ring || dec1.phi != st1.phi || dec1.sec != st1.sec) disc_err += 1u;
    if (disc_err) atomicAdd(&audit->disc_roundtrip_errors, disc_err);

    uint32_t g_in = (dec1.phi ^ (dec1.ring << 5u) ^ (dec1.layer << 10u) ^ fib_ab) & STACKED_MASK_20;
    uint32_t q = (stacked_gray_rank_20(g_in) * d.enc_mul) & STACKED_MASK_20;
    uint32_t q_next = ms ? m1_next_q[q] : st_m1_swirl_advance_fused(q);
    uint32_t g_out = stacked_gray_word_20((d.dec_mul * q_next) & STACKED_MASK_20);

    uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    uint32_t phase12 = st_cuda_phase_ccu(state_in + 2u, g_out, dec1.layer, dec1.ring, audit);

    out_buf[idx] = st_cuda_pack_output_v2(g_out, fib_ab, s_comp, dec1.layer, dec1.sec, dec1.ring, dec1.phi, phase12);

    if ((stacked_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out) != s_init) {
        atomicAdd(&audit->bennett_uncompute_errors, 1u);
    }
    uint32_t q_inv = (stacked_gray_rank_20(g_out) * d.inv_enc_mul) & STACKED_MASK_20;
    uint32_t q_inv_next = ms ? m1_next_q[q_inv] : st_m1_swirl_advance_fused(q_inv);
    if (stacked_gray_word_20((d.inv_dec_mul * q_inv_next) & STACKED_MASK_20) != g_in) {
        atomicAdd(&audit->m1_inverse_errors, 1u);
    }
    if ((dec1.layer + d.crt_L - d.eff_dz) % d.crt_L != st0.layer ||
        (dec1.ring  + d.crt_Kr - d.eff_drho) % d.crt_Kr != st0.ring ||
        (dec1.phi   + d.crt_Kphi - d.eff_dphi) % d.crt_Kphi != st0.phi ||
        (uv && ((dec1.sec + 12u - d.eff_dsec) % 12u != st0.sec))) {
        atomicAdd(&audit->crt_inverse_errors, 1u);
    }
}

__global__ void stacked_cuda_native_algebraic(
    const StackedRuntimeDesc* __restrict__ desc,
    const uint32_t* __restrict__ user_payload,
    StackedElementOutput* __restrict__ out_buf,
    StackedAuditCounters* __restrict__ audit
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= desc->n_elements || desc->eligibility_ok == 0u) return;
    StackedRuntimeDesc d = *desc;
    uint32_t p = user_payload[idx] ^ d.payload_seed;
    uint32_t a_init = p & 0xFFu, b_init = (p >> 8u) & 0xFFu;
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    uint32_t fib_ab = ((d.fib_m00 * a_init + d.fib_m01 * b_init) & 0xFFu) |
                      (((d.fib_m10 * a_init + d.fib_m11 * b_init) & 0xFFu) << 8u);
    const uint32_t* state_in = user_payload + d.n_elements + static_cast<size_t>(idx) * 7u;
    StackedDiscState st0 = st_cuda_input_disc(state_in, fib_ab, d.crt_L, d.crt_Kr, d.crt_Kphi, uv);
    uint32_t z1 = (st0.layer + d.eff_dz) % d.crt_L;
    uint32_t rho1 = (st0.ring + d.eff_drho) % d.crt_Kr;
    uint32_t phi1 = (st0.phi + d.eff_dphi) % d.crt_Kphi;
    uint32_t sec1 = uv ? ((st0.sec + d.eff_dsec) % 12u) : 0u;
    uint32_t g_in = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & STACKED_MASK_20;
    uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g_in) + (d.odd_stride & STACKED_MASK_20)) & STACKED_MASK_20);
    uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    uint32_t phase12 = st_cuda_phase_native(state_in + 2u, g_out, z1, rho1);
    out_buf[idx] = st_cuda_pack_output_v2(g_out, fib_ab, s_comp, z1, sec1, rho1, phi1, phase12);
    if ((stacked_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out) != s_init) {
        atomicAdd(&audit->bennett_uncompute_errors, 1u);
    }
}

__global__ void stacked_cuda_native_bitsliced(
    const StackedRuntimeDesc* __restrict__ desc,
    const uint32_t* __restrict__ user_payload,
    StackedElementOutput* __restrict__ out_buf
) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= desc->word_groups_32 || desc->eligibility_ok == 0u) return;
    StackedRuntimeDesc d = *desc;
    uint32_t base = w * 32u;
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t p = user_payload[base + lane] ^ d.payload_seed;
        uint32_t av = p & 0xFFu, bv = (p >> 8u) & 0xFFu, bit = 1u << lane;
        if (av & 0x01u) a0 |= bit; if (av & 0x02u) a1 |= bit; if (av & 0x04u) a2 |= bit; if (av & 0x08u) a3 |= bit;
        if (av & 0x10u) a4 |= bit; if (av & 0x20u) a5 |= bit; if (av & 0x40u) a6 |= bit; if (av & 0x80u) a7 |= bit;
        if (bv & 0x01u) b0 |= bit; if (bv & 0x02u) b1 |= bit; if (bv & 0x04u) b2 |= bit; if (bv & 0x08u) b3 |= bit;
        if (bv & 0x10u) b4 |= bit; if (bv & 0x20u) b5 |= bit; if (bv & 0x40u) b6 |= bit; if (bv & 0x80u) b7 |= bit;
    }
    for (uint32_t t = 0u; t < d.fib_ticks; ++t) {
        aq_fib_native_ripple_tick32(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7);
    }
    uint32_t stride_mod = d.odd_stride & STACKED_MASK_20;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t idx = base + lane;
        uint32_t av = ((a0 >> lane) & 1u) | (((a1 >> lane) & 1u) << 1u) | (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                      (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) | (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        uint32_t bv = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1u) | (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                      (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) | (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        uint32_t fib_ab = av | (bv << 8u);
        const uint32_t* state_in = user_payload + d.n_elements + static_cast<size_t>(idx) * 7u;
        StackedDiscState st0 = st_cuda_input_disc(state_in, fib_ab, d.crt_L, d.crt_Kr, d.crt_Kphi, uv);
        uint32_t z1 = (st0.layer + d.eff_dz) % d.crt_L;
        uint32_t rho1 = (st0.ring + d.eff_drho) % d.crt_Kr;
        uint32_t phi1 = (st0.phi + d.eff_dphi) % d.crt_Kphi;
        uint32_t sec1 = uv ? ((st0.sec + d.eff_dsec) % 12u) : 0u;
        uint32_t g_in = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & STACKED_MASK_20;
        uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g_in) + stride_mod) & STACKED_MASK_20);
        uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
        uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
        uint32_t phase12 = st_cuda_phase_native(state_in + 2u, g_out, z1, rho1);
        out_buf[idx] = st_cuda_pack_output_v2(g_out, fib_ab, s_comp, z1, sec1, rho1, phi1, phase12);
    }
}

#endif // __CUDACC__
} // namespace aquarius_stacked_cuda
