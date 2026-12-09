// jolt_softspace_abi.h — Unified Dual-Tier CPU + GPU Pass H Softspace Substrate
// & Narrow-Waist Shared ABI (Apple Silicon Metal · NVIDIA CUDA · Multi-Core CPU).
//
// Establishes one bit-compatible 16-byte `SoftspaceParticleABI` coordinate law across
// GPU VRAM (`JOLT_TIER_GPU_HOT`) and System RAM (`JOLT_TIER_CPU_VAULT`), together with:
//   1. Canonical Aquarius Pass H Chebyshev Codec (`56` binary bits + `1` trit/particle
//      = `57.585` lossless bits per 16-byte particle, cross-tier bit-exact decode).
//   2. Compact 40-byte `JoltStateCapsule40` trajectory descriptor for zero-copy
//      Cold Shared KV + Hot Arena KV multi-agent swarms.
//   3. Cache-aligned 64-byte `JoltNarrowWaistPacket64` / 8-byte `JoltScoreResult8`
//      asymmetric CPU Vault <-> GPU Forge ring descriptors (`0 B` cold weight thrash,
//      `0 B` logit bus transfer).
//   4. Multi-threaded POSIX `pthreads` CPU Vault Pass H Compute Engine (`PH_HOLO`
//      OCPI Rademacher-Walsh-Hadamard spectral carrier, `PH_BF16` 0-ULP unquantized
//      carrier, and `PH32` exact float32 norms/biases) so slabs residing in System RAM
//      execute projections directly at their coordinates.
//
// Toolchain invariant: Avoids <random>, <map>, <unordered_map>, <thread>, and <mutex>
// so `nvcc -ccbin clang-14`, `clang++ -ObjC++`, `g++`, and MSVC compile with 0 warnings.

#ifndef JOLT_SOFTSPACE_ABI_H
#define JOLT_SOFTSPACE_ABI_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#define JOLT_HAS_PTHREADS 1
#else
#define JOLT_HAS_PTHREADS 0
#endif

#include "pa_pass_h_tables.h"

#define JOLT_SOFTSPACE_ABI_VERSION 1u
#define JOLT_NO_PID                0xFFFFFFFFu

enum JoltSlabTier : uint32_t {
    JOLT_TIER_GPU_HOT   = 0u, // Resident in Metal MTLBuffer or CUDA Device VRAM
    JOLT_TIER_CPU_VAULT = 1u  // Resident in System RAM Pass H Vault (compute-at-coordinate)
};

enum JoltCarrierMode : uint32_t {
    JOLT_CARRIER_OCPI_HOLO = 0u, // 32 weights -> H_32 D_s spectral -> 4 Pass H particles
    JOLT_CARRIER_BF16_EXACT = 1u // 8 exact 16-bit BF16 weights -> 3 Pass H particles (0 ULP)
};

// ============================================================================
// 1. Canonical 16-Byte Pass H Particle & Chebyshev Table Layout
// ============================================================================
struct alignas(16) SoftspaceParticleABI {
    float    xv;
    float    yv;
    float    zv;
    uint16_t rx_f16;
    uint16_t ry_f16;
};
static_assert(sizeof(SoftspaceParticleABI) == 16, "SoftspaceParticleABI must be 16 bytes");

struct alignas(16) ChebEntryHABI {
    float    b0;
    float    b1;
    int16_t  q2;
    int16_t  q3;
    uint16_t h4_f16;
    int8_t   aux0;
    int8_t   aux1;
};
static_assert(sizeof(ChebEntryHABI) == 16, "ChebEntryHABI must be 16 bytes");

struct PassHConstsABI {
    float poly_om[5];
    float r_params[2];
    float scales[10];
    float v_xring[12];
    float v_yring[12];
};

// ============================================================================
// 2. 40-Byte Multi-Agent Trajectory State Capsule & Narrow-Waist Ring Packets
// ============================================================================
struct JoltStateCapsule40 {
    uint64_t trajectory_hash64; // Rolling 64-bit FNV-1a diversity fingerprint / Ren seal
    uint32_t agent_id;          // Global swarm agent index (0 .. N-1)
    uint16_t cold_slot;         // Shared Cold KV anchor index
    uint16_t tier;              // Priority tier (1 = Core Specialist, 2 = Scout, 3 = Probe)
    uint32_t pos;               // Current sequence position (cold_len + hot_len)
    uint16_t gen_count;         // Tokens generated in current wave
    uint16_t stopped;           // Non-zero when EOS, stop sequence, or shed triggered
    uint32_t last_tok;          // Most recently sampled token ID
    float    cum_logprob;       // Exact cumulative log-probability from on-chip sampler
    float    confidence;        // Normalized trajectory score (cum_logprob / gen_count)
    uint32_t overlay_head;      // Reversible Ba / IPR overlay stack cursor (0 = base)
};
static_assert(sizeof(JoltStateCapsule40) == 40, "JoltStateCapsule40 must be 40 bytes");

struct alignas(64) JoltNarrowWaistPacket64 {
    uint32_t op_code;           // 0=noop, 1=cpu_vault_matmul, 2=engram_lookup, 3=ipr_score
    uint32_t slab_idx;          // Target slab index in Tier-1 CPU Pass H Vault
    uint32_t local_pid;         // Starting local particle offset inside slab
    uint32_t global_pid;        // Global Pass H coordinate index (for Chebyshev phase seed)
    uint32_t rows;              // Output projection rows
    uint32_t cols;              // Input projection columns
    uint32_t batch_size;        // Active micro-batch tokens (1..8)
    uint32_t flags;             // Bit 0: carrier_mode (0=holo, 1=bf16), Bit 1: add_residual
    uint64_t trace_tag;         // Reversible epoch / capsule correlation tag
    uint32_t aux_ids[6];        // Routed expert IDs or compressed n-gram Engram keys
};
static_assert(sizeof(JoltNarrowWaistPacket64) == 64, "JoltNarrowWaistPacket64 must be 64 bytes");

struct alignas(8) JoltScoreResult8 {
    float    value_score;
    uint32_t action_mask;
};
static_assert(sizeof(JoltScoreResult8) == 8, "JoltScoreResult8 must be 8 bytes");

// ============================================================================
// 3. Bit-Exact Host / CPU Pass H Chebyshev Math & Dual-Tier Compute Kernels
// ============================================================================
namespace jolt_abi {

static constexpr float kPassH_AMin         = 0.12f;
static constexpr float kPassH_AMax         = 0.40f;
static constexpr float kPassH_TauOver2P32  = 1.46291811997656396e-09f;
static constexpr float kPassH_Tan15        = 0.26794919243112270647f;
static constexpr float kPassH_Tan75        = 3.73205080756887729353f;
static constexpr uint32_t kPassH_WHalf     = 1024u;
static constexpr uint32_t kPassH_SwirlDt   = 28633115u;
static constexpr uint32_t kPassH_Bp        = 18u;
static constexpr uint32_t kPassH_Bl        = 20u;
static constexpr uint32_t kPassH_Ks        = 65536u;
static constexpr uint32_t kPassH_KpMask    = (1u << kPassH_Bp) - 1u;
static constexpr uint32_t kPassH_KlMask    = (1u << kPassH_Bl) - 1u;
static constexpr uint32_t kPassH_PShift    = 32u - kPassH_Bp;
static constexpr uint32_t kPassH_LShift    = 32u - kPassH_Bl;
static constexpr uint32_t kPassH_PHalf     = 1u << (kPassH_PShift - 1u);
static constexpr uint32_t kPassH_LHalf     = 1u << (kPassH_LShift - 1u);

inline void init_pass_h_consts(PassHConstsABI& ph) {
    std::memcpy(ph.poly_om,  kPassH_PolyOm,  sizeof(kPassH_PolyOm));
    std::memcpy(ph.r_params, kPassH_RParams, sizeof(kPassH_RParams));
    std::memcpy(ph.scales,   kPassH_Scales,   sizeof(kPassH_Scales));
    std::memcpy(ph.v_xring,  kPassH_VXRing,  sizeof(kPassH_VXRing));
    std::memcpy(ph.v_yring,  kPassH_VYRing,  sizeof(kPassH_VYRing));
}

inline uint32_t f32_to_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

inline float bits_to_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(float));
    return v;
}

inline float bf16_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16u);
}

inline uint16_t f32_to_bf16(float v) {
    uint32_t u = f32_to_bits(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    uint32_t exp  = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return bits_to_f32(sign);
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1u;
            --exp;
        }
        ++exp;
        mant &= ~0x0400u;
        return bits_to_f32(sign | ((exp + 112u) << 23u) | (mant << 13u));
    }
    if (exp == 31u) {
        return bits_to_f32(sign | 0x7F800000u | (mant << 13u));
    }
    return bits_to_f32(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

inline uint16_t f32_to_f16(float v) {
    uint32_t f = f32_to_bits(v);
    uint32_t sign = (f >> 16u) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((f >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        uint32_t rnd = (mant >> 13u) + ((mant >> 12u) & 1u);
        return static_cast<uint16_t>(sign | rnd);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    uint32_t out = sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u);
    if ((mant & 0x1000u) != 0u && ((mant & 0x3FFFu) != 0x1000u)) {
        ++out;
    }
    return static_cast<uint16_t>(out);
}

inline float rsqrt_nr_host(float x) {
    float y = 1.0f / std::sqrt(x);
    return std::fma(y, std::fma(-0.5f * x, y * y, 0.5f), y);
}

inline void sincos_u32_exact_host(uint32_t t_u, float& sn, float& cs) {
    uint32_t q = (t_u + 0x20000000u) >> 30u;
    int32_t oct_i = static_cast<int32_t>(t_u - (q << 30u));
    float r = static_cast<float>(oct_i) * kPassH_TauOver2P32;
    float r2 = r * r;
    float s0 = std::fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = std::fma(s0, r2, -1.666665069e-01f);
    s0 = std::fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = std::fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = std::fma(c0, r2, 4.166661575e-02f);
    c0 = std::fma(c0, r2, -5.000000000e-01f);
    c0 = std::fma(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    sn = s_out;
    cs = c_out;
}

inline uint32_t atan2_u32_from_invnorm_host(float y, float x, float inv_norm) {
    float ax = std::fabs(x);
    float ay = std::fabs(y);
    float mn = std::fmin(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = std::fma(7.653258400e+07f, s, -6.428676800e+07f);
    r = std::fma(r, s, 5.347457200e+07f);
    r = std::fma(r, s, 1.081940600e+07f);
    r = std::fma(r, s, 3.187889800e+07f);
    r = std::fma(r, s, 5.117748800e+07f);
    r = std::fma(r, s, 1.139297760e+08f);
    r = std::fma(r, s, 6.835652480e+08f);
    uint32_t r_u = static_cast<uint32_t>(static_cast<int32_t>(std::rint(r * mn)));
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

inline uint32_t decode_vessel_sec_host(float xr, float yr) {
    float ax = std::fabs(xr);
    float ay = std::fabs(yr);
    int q = static_cast<int>(ay >= kPassH_Tan15 * ax) +
            static_cast<int>(ay >= ax) +
            static_cast<int>(ay >= kPassH_Tan75 * ax);
    if (xr >= 0.0f) {
        return static_cast<uint32_t>((yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q)));
    }
    return static_cast<uint32_t>((yr >= 0.0f) ? (6 - q) : (6 + q));
}

inline uint32_t eval_om_u32_host(const float* poly_om, float z) {
    float p = poly_om[0];
    p = std::fma(p, z, poly_om[1]);
    p = std::fma(p, z, poly_om[2]);
    p = std::fma(p, z, poly_om[3]);
    p = std::fma(p, z, poly_om[4]);
    return static_cast<uint32_t>(static_cast<int32_t>(std::rint(p)));
}

inline int32_t eval_cheb6_h_host(
    uint32_t t_u,
    float z,
    float a_over_r,
    bool is_psi,
    const float* scales,
    const ChebEntryHABI* tab
) {
    uint32_t sb = is_psi ? 5u : 0u;
    uint32_t neg = t_u >> 31u;
    uint32_t tf_u = t_u ^ static_cast<uint32_t>(static_cast<int32_t>(t_u) >> 31);
    uint32_t i0 = tf_u >> 21u;
    uint32_t i1 = (i0 + 1u) & (kPassH_WHalf - 1u);
    float fr = static_cast<float>(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);
    bool is_odd = (i0 & 1u) != 0u;

    const ChebEntryHABI e0 = tab[i0];
    const ChebEntryHABI e1 = tab[i1];

    int8_t b5_i  = is_odd ? e1.aux0 : e0.aux0;
    int8_t b6_i  = is_odd ? e1.aux1 : e0.aux1;
    int8_t d20_i = is_odd ? e0.aux0 : e1.aux0;

    float b5  = static_cast<float>(b5_i)  * scales[sb + 2u];
    float b6  = static_cast<float>(b6_i)  * scales[sb + 3u];
    float d20 = static_cast<float>(d20_i) * scales[sb + 4u];

    float q2_0 = static_cast<float>(e0.q2), q2_1 = static_cast<float>(e1.q2);
    float q3_0 = static_cast<float>(e0.q3), q3_1 = static_cast<float>(e1.q3);
    float h4_0 = f16_to_f32(e0.h4_f16),     h4_1 = f16_to_f32(e1.h4_f16);

    float c0 = std::fma(fr * (fr - 1.0f), d20, std::fma(fr, e1.b0 - e0.b0, e0.b0));
    float c1 = std::fma(fr, e1.b1 - e0.b1, e0.b1);
    float c2 = std::fma(fr, q2_1 - q2_0, q2_0) * scales[sb + 0u];
    float c3 = std::fma(fr, q3_1 - q3_0, q3_0) * scales[sb + 1u];
    float c4 = std::fma(fr, h4_1 - h4_0, h4_0) * 65536.0f;

    float two_z = 2.0f * z;
    float r5 = std::fma(two_z, b6, b5);
    float r4 = std::fma(two_z, r5, c4 - b6);
    float r3 = std::fma(two_z, r4, c3 - r5);
    float r2 = std::fma(two_z, r3, c2 - r4);
    float r1 = std::fma(two_z, r2, c1 - r3);
    float val = std::fma(z, r1, c0 - r2) * a_over_r;
    return static_cast<int32_t>(std::rint(neg ? -val : val));
}

inline SoftspaceParticleABI encode_particle_56b_trit_host(
    uint64_t bits56,
    uint32_t trit,
    uint32_t gidx,
    uint32_t step_u,
    const PassHConstsABI& ph,
    const ChebEntryHABI* tab_th
) {
    uint32_t kp = static_cast<uint32_t>(bits56 & 0x3FFFFull);
    uint32_t kl = static_cast<uint32_t>((bits56 >> 18ull) & 0xFFFFFull);
    uint32_t sh = static_cast<uint32_t>((bits56 >> 38ull) & 0xFFFFull);
    uint32_t two_bit = static_cast<uint32_t>((bits56 >> 54ull) & 0x3ull);
    uint32_t sec = two_bit | ((trit % 3u) << 2u);

    uint32_t pb_u = gidx * 2654435761u + 0x9e3779b9u;
    uint32_t lb_u = gidx * 2246822519u + 0x85ebca6bu;

    constexpr float DA = (kPassH_AMax - kPassH_AMin) / static_cast<float>(kPassH_Ks - 1u);
    float aVal = std::fma(static_cast<float>(sh), DA, kPassH_AMin);
    float oma = 0.5f - aVal;
    float inv_r_w = rsqrt_nr_host(oma);
    float z_w = (oma * inv_r_w - ph.r_params[0]) * ph.r_params[1];
    uint32_t om_u = eval_om_u32_host(ph.poly_om, z_w);

    uint32_t psi_u = pb_u + step_u * om_u + (kp << kPassH_PShift);
    uint32_t sw_base = lb_u + step_u * kPassH_SwirlDt;
    uint32_t lam_u = sw_base + (kl << kPassH_LShift);

    uint32_t th_u = psi_u + static_cast<uint32_t>(eval_cheb6_h_host(psi_u, z_w, aVal * inv_r_w, false, ph.scales, tab_th));

    float sn = 0.0f, cs = 0.0f, snl = 0.0f, csl = 0.0f;
    sincos_u32_exact_host(th_u, sn, cs);
    sincos_u32_exact_host(lam_u, snl, csl);

    float p_hi = -aVal * cs;
    float p_lo = std::fma(-aVal, cs, -p_hi);
    float u_hi = 0.5f + p_hi;
    float u_lo = ((0.5f - u_hi) + p_hi) + p_lo;

    float rsu = rsqrt_nr_host(u_hi);
    float su_hi = u_hi * rsu;
    float su_lo = 0.5f * rsu * (std::fma(-su_hi, su_hi, u_hi) + u_lo);

    SoftspaceParticleABI out{};
    out.xv = std::fma(su_hi, snl, su_lo * snl);
    out.yv = std::fma(su_hi, csl, su_lo * csl);
    out.zv = (aVal * sn) * rsu;
    out.rx_f16 = f32_to_f16(ph.v_xring[sec]);
    out.ry_f16 = f32_to_f16(ph.v_yring[sec]);
    return out;
}

inline uint64_t decode_particle_56b_trit_host(
    const SoftspaceParticleABI& pt,
    uint32_t gidx,
    uint32_t step_u,
    const PassHConstsABI& ph,
    const ChebEntryHABI* tab_psi,
    uint32_t& trit_out
) {
    constexpr float DA = (kPassH_AMax - kPassH_AMin) / static_cast<float>(kPassH_Ks - 1u);
    constexpr float INV_DA = static_cast<float>(kPassH_Ks - 1u) / (kPassH_AMax - kPassH_AMin);
    constexpr float NEG_AMIN_INV_DA = -kPassH_AMin * INV_DA;

    uint32_t pb_u = gidx * 2654435761u + 0x9e3779b9u;
    uint32_t lb_u = gidx * 2246822519u + 0x85ebca6bu;

    float px_hi = pt.xv * pt.xv;
    float px_lo = std::fma(pt.xv, pt.xv, -px_hi);
    float py_hi = pt.yv * pt.yv;
    float py_lo = std::fma(pt.yv, pt.yv, -py_hi);
    float mx_p = std::fmax(px_hi, py_hi);
    float mn_p = std::fmin(px_hi, py_hi);
    float s_u = mx_p + mn_p;
    float u_lo_r = (mn_p - (s_u - mx_p)) + (px_lo + py_lo);

    float du_hi = 0.5f - s_u;
    float du_lo = ((0.5f - du_hi) - s_u) - u_lo_r;
    float d_hi = du_hi + du_lo;
    float d_lo = du_lo - (d_hi - du_hi);

    float u_r = s_u + u_lo_r;
    float zv2 = pt.zv * pt.zv;
    float a2 = std::fma(d_hi, d_hi, std::fma(2.0f * d_hi, d_lo, std::fma(u_lo_r, zv2, s_u * zv2)));

    float inv_r = rsqrt_nr_host(u_r);
    float inv_a = rsqrt_nr_host(a2);

    float y_th = pt.zv * (u_r * inv_r);
    float a_m0 = a2 * inv_a;
    float a_meas = std::fma(0.5f * inv_a, std::fma(-a_m0, a_m0, a2), a_m0);

    int32_t sh_i = static_cast<int32_t>(std::rint(std::fma(a_meas, INV_DA, NEG_AMIN_INV_DA)));
    if (sh_i < 0) sh_i = 0;
    if (sh_i >= static_cast<int32_t>(kPassH_Ks)) sh_i = static_cast<int32_t>(kPassH_Ks) - 1;
    uint32_t sh_rec = static_cast<uint32_t>(sh_i);

    uint32_t sw_base = lb_u + step_u * kPassH_SwirlDt;
    uint32_t lam_m_u = atan2_u32_from_invnorm_host(pt.xv, pt.yv, inv_r);
    uint32_t kl_rec = ((lam_m_u - sw_base + kPassH_LHalf) >> kPassH_LShift) & kPassH_KlMask;

    uint32_t th_m_u = atan2_u32_from_invnorm_host(y_th, d_hi, inv_a);
    float a_rec = std::fma(static_cast<float>(sh_rec), DA, kPassH_AMin);
    float oma_r = 0.5f - a_rec;
    float inv_r_r = rsqrt_nr_host(oma_r);
    float z_r = (oma_r * inv_r_r - ph.r_params[0]) * ph.r_params[1];
    uint32_t psi_m_u = th_m_u + static_cast<uint32_t>(eval_cheb6_h_host(th_m_u, z_r, a_rec * inv_r_r, true, ph.scales, tab_psi));
    uint32_t om_u_r = eval_om_u32_host(ph.poly_om, z_r);
    uint32_t kp_rec = ((psi_m_u - (pb_u + step_u * om_u_r) + kPassH_PHalf) >> kPassH_PShift) & kPassH_KpMask;

    uint32_t sec_rec = decode_vessel_sec_host(f16_to_f32(pt.rx_f16), f16_to_f32(pt.ry_f16));
    uint32_t two_bit = sec_rec & 3u;
    trit_out = (sec_rec >> 2u) % 3u;

    return static_cast<uint64_t>(kp_rec) |
           (static_cast<uint64_t>(kl_rec) << 18ull) |
           (static_cast<uint64_t>(sh_rec) << 38ull) |
           (static_cast<uint64_t>(two_bit) << 54ull);
}

inline float decode_ph32_float_host(
    const SoftspaceParticleABI* particles,
    uint32_t local_pid,
    uint32_t global_pid,
    const PassHConstsABI& ph,
    const ChebEntryHABI* tab_psi
) {
    uint32_t tr = 0u;
    uint64_t b56 = decode_particle_56b_trit_host(particles[local_pid], global_pid, 1u, ph, tab_psi, tr);
    return bits_to_f32(static_cast<uint32_t>(b56 & 0xFFFFFFFFull));
}

inline uint32_t ocpi_sign_mask32_host(uint32_t col_group) {
    return 0x96696996u ^ (col_group * 2654435761u);
}

inline void fwht32_inplace_host(float* v) {
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        for (uint32_t i = 0u; i < 32u; i += (h << 1u)) {
            for (uint32_t j = i; j < i + h; ++j) {
                float a = v[j];
                float b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663689f;
    for (uint32_t i = 0u; i < 32u; ++i) v[i] *= kInvSqrt32;
}

inline float read_typed_weight_host(const uint8_t* raw, uint32_t idx, uint32_t dtype_code) {
    if (dtype_code == 0u) {
        uint16_t u = 0u;
        std::memcpy(&u, raw + static_cast<size_t>(idx) * 2u, 2u);
        return bf16_to_f32(u);
    }
    if (dtype_code == 1u) {
        uint16_t h = 0u;
        std::memcpy(&h, raw + static_cast<size_t>(idx) * 2u, 2u);
        return f16_to_f32(h);
    }
    float f = 0.0f;
    std::memcpy(&f, raw + static_cast<size_t>(idx) * 4u, 4u);
    return f;
}

// ============================================================================
// 4. Multi-Threaded POSIX pthreads Dispatcher for Tier-1 CPU Pass H Vault
// ============================================================================
inline uint32_t cpu_vault_thread_count() {
#if JOLT_HAS_PTHREADS
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) return 1u;
    if (n > 32) return 32u;
    return static_cast<uint32_t>(n);
#else
    return 1u;
#endif
}

template <typename Fn>
inline void parallel_for_rows(uint32_t total_items, uint32_t min_grain, const Fn& fn) {
    if (total_items == 0u) return;
#if JOLT_HAS_PTHREADS
    uint32_t nt = cpu_vault_thread_count();
    uint32_t max_t = (total_items + min_grain - 1u) / min_grain;
    if (nt > max_t) nt = max_t;
    if (nt <= 1u) {
        fn(0u, total_items);
        return;
    }
    struct Task {
        uint32_t lo;
        uint32_t hi;
        const Fn* fn_ptr;
    };
    auto tramp = [](void* arg) -> void* {
        Task* t = static_cast<Task*>(arg);
        (*(t->fn_ptr))(t->lo, t->hi);
        return nullptr;
    };
    Task tasks[32];
    pthread_t tids[32];
    uint32_t chunk = (total_items + nt - 1u) / nt;
    uint32_t spawned = 0u;
    for (uint32_t i = 0u; i < nt; ++i) {
        uint32_t lo = i * chunk;
        if (lo >= total_items) break;
        uint32_t hi = std::min<uint32_t>(total_items, lo + chunk);
        tasks[i] = Task{lo, hi, &fn};
        if (i + 1u == nt || hi == total_items) {
            fn(lo, hi);
        } else {
            if (::pthread_create(&tids[spawned], nullptr, tramp, &tasks[i]) == 0) {
                ++spawned;
            } else {
                fn(lo, hi);
            }
        }
    }
    for (uint32_t i = 0u; i < spawned; ++i) {
        ::pthread_join(tids[i], nullptr);
    }
#else
    (void)min_grain;
    fn(0u, total_items);
#endif
}

// ============================================================================
// 5. Tier-1 CPU Pass H Vault Encoders & Compute-at-Coordinate Operators
// ============================================================================
inline void cpu_vault_init_vacuum(
    SoftspaceParticleABI* particles,
    uint32_t global_start_pid,
    uint32_t count_pids,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_th = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabThU32);
    parallel_for_rows(count_pids, 4096u, [&](uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; ++i) {
            uint32_t gp = global_start_pid + i;
            particles[i] = encode_particle_56b_trit_host(0ull, gp % 3u, gp, 1u, ph, tab_th);
        }
    });
}

inline void cpu_vault_write_raw_bytes(
    SoftspaceParticleABI* particles,
    const uint8_t* raw_in,
    uint32_t byte_len,
    uint32_t global_start_pid,
    uint32_t num_pids,
    uint32_t model_hash,
    uint32_t chunk_idx,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_th = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabThU32);
    parallel_for_rows(num_pids, 2048u, [&](uint32_t lo, uint32_t hi) {
        for (uint32_t tid = lo; tid < hi; ++tid) {
            uint32_t gidx = global_start_pid + tid;
            uint32_t base_b = tid * 7u;
            uint64_t bits56 = 0ull;
            uint32_t parity_sum = model_hash + chunk_idx + tid;
            for (uint32_t b = 0u; b < 7u; ++b) {
                uint32_t idx = base_b + b;
                uint8_t v = (idx < byte_len) ? raw_in[idx] : 0u;
                bits56 |= (static_cast<uint64_t>(v) << (8u * b));
                parity_sum += static_cast<uint32_t>(v);
            }
            particles[tid] = encode_particle_56b_trit_host(bits56, parity_sum % 3u, gidx, 1u, ph, tab_th);
        }
    });
}

inline uint32_t cpu_vault_read_raw_bytes(
    const SoftspaceParticleABI* particles,
    uint8_t* raw_out,
    uint32_t byte_len,
    uint32_t global_start_pid,
    uint32_t num_pids,
    uint32_t model_hash,
    uint32_t chunk_idx,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_psi = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabPsiU32);
    uint32_t err_cnt = 0u;
    for (uint32_t tid = 0u; tid < num_pids; ++tid) {
        uint32_t gidx = global_start_pid + tid;
        uint32_t trit_rec = 0u;
        uint64_t bits56 = decode_particle_56b_trit_host(particles[tid], gidx, 1u, ph, tab_psi, trit_rec);
        uint32_t base_b = tid * 7u;
        uint32_t parity_sum = model_hash + chunk_idx + tid;
        for (uint32_t b = 0u; b < 7u; ++b) {
            uint8_t v = static_cast<uint8_t>((bits56 >> (8u * b)) & 0xFFull);
            uint32_t idx = base_b + b;
            if (idx < byte_len) {
                raw_out[idx] = v;
                parity_sum += static_cast<uint32_t>(v);
            }
        }
        if (trit_rec != (parity_sum % 3u)) ++err_cnt;
    }
    return err_cnt;
}

inline void cpu_vault_encode_holo(
    SoftspaceParticleABI* particles,
    const uint8_t* raw_in,
    uint32_t local_pid,
    uint32_t global_pid,
    uint32_t count_items,
    uint32_t dtype_code,
    uint32_t gpr,
    uint32_t start_group,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_th = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabThU32);
    uint32_t eff_gpr = std::max<uint32_t>(1u, gpr);
    parallel_for_rows(count_items, 1024u, [&](uint32_t lo, uint32_t hi) {
        for (uint32_t gid = lo; gid < hi; ++gid) {
            uint32_t col_g = (start_group + gid) % eff_gpr;
            uint32_t smask = ocpi_sign_mask32_host(col_g);
            uint32_t base_w = gid * 32u;
            float v[32];
            for (uint32_t i = 0u; i < 32u; ++i) {
                float w = read_typed_weight_host(raw_in, base_w + i, dtype_code);
                if (std::isnan(w) || std::isinf(w)) w = 0.0f;
                float sgn = (((smask >> i) & 1u) != 0u) ? -1.0f : 1.0f;
                v[i] = w * sgn;
            }
            fwht32_inplace_host(v);

            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) amax = std::fmax(amax, std::fabs(v[i]));
            float d = amax / 31.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint32_t d_bits = f32_to_bits(d);

            uint64_t b0 = static_cast<uint64_t>(d_bits & 3u) << 54ull;
            uint64_t b1 = static_cast<uint64_t>((d_bits >> 2u) & 3u) << 54ull;
            uint64_t b2 = static_cast<uint64_t>((d_bits >> 4u) & 3u) << 54ull;
            uint64_t b3 = static_cast<uint64_t>((d_bits >> 6u) & 0x3FFFFFFu) << 30ull;

            auto q6 = [&](float val) -> uint64_t {
                int32_t q = static_cast<int32_t>(std::rint(val * inv_d));
                if (q < -31) q = -31;
                if (q > 31)  q = 31;
                return static_cast<uint64_t>(static_cast<uint32_t>(q + 32));
            };
            for (uint32_t i = 0u; i < 9u; ++i) b0 |= (q6(v[i]) << (6u * i));
            for (uint32_t i = 0u; i < 9u; ++i) b1 |= (q6(v[9u + i]) << (6u * i));
            for (uint32_t i = 0u; i < 9u; ++i) b2 |= (q6(v[18u + i]) << (6u * i));
            for (uint32_t i = 0u; i < 5u; ++i) b3 |= (q6(v[27u + i]) << (6u * i));

            uint32_t lp = local_pid + gid * 4u;
            uint32_t gp = global_pid + gid * 4u;
            particles[lp + 0u] = encode_particle_56b_trit_host(b0, (gp + 0u) % 3u, gp + 0u, 1u, ph, tab_th);
            particles[lp + 1u] = encode_particle_56b_trit_host(b1, (gp + 1u) % 3u, gp + 1u, 1u, ph, tab_th);
            particles[lp + 2u] = encode_particle_56b_trit_host(b2, (gp + 2u) % 3u, gp + 2u, 1u, ph, tab_th);
            particles[lp + 3u] = encode_particle_56b_trit_host(b3, (gp + 3u) % 3u, gp + 3u, 1u, ph, tab_th);
        }
    });
}

inline void cpu_vault_encode_bf16(
    SoftspaceParticleABI* particles,
    const uint8_t* raw_in,
    uint32_t local_pid,
    uint32_t global_pid,
    uint32_t count_items,
    uint32_t dtype_code,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_th = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabThU32);
    parallel_for_rows(count_items, 2048u, [&](uint32_t lo, uint32_t hi) {
        for (uint32_t gid = lo; gid < hi; ++gid) {
            uint32_t base_w = gid * 8u;
            uint16_t u[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (dtype_code == 0u) {
                    std::memcpy(&u[i], raw_in + static_cast<size_t>(base_w + i) * 2u, 2u);
                } else {
                    u[i] = f32_to_bf16(read_typed_weight_host(raw_in, base_w + i, dtype_code));
                }
            }
            uint64_t b0 = static_cast<uint64_t>(u[0]) | (static_cast<uint64_t>(u[1]) << 16ull) | (static_cast<uint64_t>(u[2]) << 32ull);
            uint64_t b1 = static_cast<uint64_t>(u[3]) | (static_cast<uint64_t>(u[4]) << 16ull) | (static_cast<uint64_t>(u[5]) << 32ull);
            uint64_t b2 = static_cast<uint64_t>(u[6]) | (static_cast<uint64_t>(u[7]) << 16ull);

            uint32_t lp = local_pid + gid * 3u;
            uint32_t gp = global_pid + gid * 3u;
            particles[lp + 0u] = encode_particle_56b_trit_host(b0, (gp + 0u) % 3u, gp + 0u, 1u, ph, tab_th);
            particles[lp + 1u] = encode_particle_56b_trit_host(b1, (gp + 1u) % 3u, gp + 1u, 1u, ph, tab_th);
            particles[lp + 2u] = encode_particle_56b_trit_host(b2, (gp + 2u) % 3u, gp + 2u, 1u, ph, tab_th);
        }
    });
}

inline void cpu_vault_encode_ph32(
    SoftspaceParticleABI* particles,
    const uint8_t* raw_in,
    uint32_t local_pid,
    uint32_t global_pid,
    uint32_t count_items,
    uint32_t dtype_code,
    uint32_t add_one,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_th = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabThU32);
    parallel_for_rows(count_items, 2048u, [&](uint32_t lo, uint32_t hi) {
        for (uint32_t gid = lo; gid < hi; ++gid) {
            float v = read_typed_weight_host(raw_in, gid, dtype_code);
            if (add_one != 0u) v += 1.0f;
            uint32_t bits = f32_to_bits(v);
            uint32_t lp = local_pid + gid;
            uint32_t gp = global_pid + gid;
            uint32_t tr = ((bits & 0xFFu) + ((bits >> 8u) & 0xFFu) + gp) % 3u;
            particles[lp] = encode_particle_56b_trit_host(static_cast<uint64_t>(bits), tr, gp, 1u, ph, tab_th);
        }
    });
}

inline void cpu_vault_prepare_pathway(
    const float* x,
    float* x_hat,
    uint32_t* active_groups,
    uint32_t* active_count,
    uint32_t cols,
    uint32_t batch_size,
    float threshold = 0.0f
) {
    uint32_t gpr = cols >> 5u;
    uint32_t n_act = 0u;
    for (uint32_t g = 0u; g < gpr; ++g) {
        uint32_t smask = ocpi_sign_mask32_host(g);
        float max_e = 0.0f;
        for (uint32_t b = 0u; b < batch_size; ++b) {
            const float* xb = x + static_cast<size_t>(b) * cols + g * 32u;
            float* xhb = x_hat + static_cast<size_t>(b) * cols + g * 32u;
            for (uint32_t i = 0u; i < 32u; ++i) {
                float sgn = (((smask >> i) & 1u) != 0u) ? -1.0f : 1.0f;
                float val = xb[i] * sgn;
                xhb[i] = val;
                max_e = std::fmax(max_e, std::fabs(val));
            }
            fwht32_inplace_host(xhb);
        }
        if (max_e >= threshold) {
            active_groups[n_act++] = g;
        }
    }
    if (n_act == 0u && gpr > 0u) {
        active_groups[0] = 0u;
        n_act = 1u;
    }
    active_count[0] = n_act;
    active_count[1] = gpr;
}

inline void cpu_vault_embed(
    const SoftspaceParticleABI* particles,
    uint32_t local_pid,
    uint32_t global_pid,
    uint32_t hidden_size,
    uint32_t batch_size,
    uint32_t wmode,
    const uint32_t* toks,
    float* x_out,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_psi = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabPsiU32);
    uint32_t gpr = hidden_size >> 5u;
    for (uint32_t b = 0u; b < batch_size; ++b) {
        uint32_t tok = toks[b];
        float* dst_row = x_out + static_cast<size_t>(b) * hidden_size;
        for (uint32_t g = 0u; g < gpr; ++g) {
            float* dst = dst_row + g * 32u;
            if (wmode == JOLT_CARRIER_BF16_EXACT) {
                uint32_t blk_idx = (tok * gpr + g) * 4u;
                for (uint32_t oct = 0u; oct < 4u; ++oct) {
                    uint32_t lp = local_pid  + (blk_idx + oct) * 3u;
                    uint32_t gp = global_pid + (blk_idx + oct) * 3u;
                    uint32_t t0 = 0u, t1 = 0u, t2 = 0u;
                    uint64_t b0 = decode_particle_56b_trit_host(particles[lp + 0u], gp + 0u, 1u, ph, tab_psi, t0);
                    uint64_t b1 = decode_particle_56b_trit_host(particles[lp + 1u], gp + 1u, 1u, ph, tab_psi, t1);
                    uint64_t b2 = decode_particle_56b_trit_host(particles[lp + 2u], gp + 2u, 1u, ph, tab_psi, t2);
                    dst[oct * 8u + 0u] = bf16_to_f32(static_cast<uint16_t>(b0 & 0xFFFFull));
                    dst[oct * 8u + 1u] = bf16_to_f32(static_cast<uint16_t>((b0 >> 16ull) & 0xFFFFull));
                    dst[oct * 8u + 2u] = bf16_to_f32(static_cast<uint16_t>((b0 >> 32ull) & 0xFFFFull));
                    dst[oct * 8u + 3u] = bf16_to_f32(static_cast<uint16_t>(b1 & 0xFFFFull));
                    dst[oct * 8u + 4u] = bf16_to_f32(static_cast<uint16_t>((b1 >> 16ull) & 0xFFFFull));
                    dst[oct * 8u + 5u] = bf16_to_f32(static_cast<uint16_t>((b1 >> 32ull) & 0xFFFFull));
                    dst[oct * 8u + 6u] = bf16_to_f32(static_cast<uint16_t>(b2 & 0xFFFFull));
                    dst[oct * 8u + 7u] = bf16_to_f32(static_cast<uint16_t>((b2 >> 16ull) & 0xFFFFull));
                }
            } else {
                uint32_t grp_idx = tok * gpr + g;
                uint32_t lp = local_pid  + grp_idx * 4u;
                uint32_t gp = global_pid + grp_idx * 4u;
                uint32_t tr = 0u;
                uint64_t b0 = decode_particle_56b_trit_host(particles[lp + 0u], gp + 0u, 1u, ph, tab_psi, tr);
                uint64_t b1 = decode_particle_56b_trit_host(particles[lp + 1u], gp + 1u, 1u, ph, tab_psi, tr);
                uint64_t b2 = decode_particle_56b_trit_host(particles[lp + 2u], gp + 2u, 1u, ph, tab_psi, tr);
                uint64_t b3 = decode_particle_56b_trit_host(particles[lp + 3u], gp + 3u, 1u, ph, tab_psi, tr);
                uint32_t d_bits = static_cast<uint32_t>((b0 >> 54ull) & 3ull) |
                                  (static_cast<uint32_t>((b1 >> 54ull) & 3ull) << 2u) |
                                  (static_cast<uint32_t>((b2 >> 54ull) & 3ull) << 4u) |
                                  (static_cast<uint32_t>((b3 >> 30ull) & 0x3FFFFFFull) << 6u);
                float d = bits_to_f32(d_bits);
                float v[32];
                for (uint32_t i = 0u; i < 9u; ++i) v[i]       = static_cast<float>(static_cast<int32_t>((b0 >> (6u * i)) & 63ull) - 32) * d;
                for (uint32_t i = 0u; i < 9u; ++i) v[9u + i]  = static_cast<float>(static_cast<int32_t>((b1 >> (6u * i)) & 63ull) - 32) * d;
                for (uint32_t i = 0u; i < 9u; ++i) v[18u + i] = static_cast<float>(static_cast<int32_t>((b2 >> (6u * i)) & 63ull) - 32) * d;
                for (uint32_t i = 0u; i < 5u; ++i) v[27u + i] = static_cast<float>(static_cast<int32_t>((b3 >> (6u * i)) & 63ull) - 32) * d;
                fwht32_inplace_host(v);
                uint32_t smask = ocpi_sign_mask32_host(g);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    float sgn = (((smask >> i) & 1u) != 0u) ? -1.0f : 1.0f;
                    dst[i] = v[i] * sgn;
                }
            }
        }
    }
}

inline void cpu_vault_rmsnorm_ph32(
    const SoftspaceParticleABI* norm_particles,
    uint32_t norm_local_pid,
    uint32_t norm_global_pid,
    const float* x_in,
    float* x_out,
    uint32_t hidden_size,
    uint32_t batch_size,
    float eps,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_psi = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabPsiU32);
    std::vector<float> w_dec(hidden_size);
    for (uint32_t i = 0u; i < hidden_size; ++i) {
        w_dec[i] = decode_ph32_float_host(norm_particles, norm_local_pid + i, norm_global_pid + i, ph, tab_psi);
    }
    for (uint32_t b = 0u; b < batch_size; ++b) {
        const float* xb = x_in + static_cast<size_t>(b) * hidden_size;
        float* yb = x_out + static_cast<size_t>(b) * hidden_size;
        double sq = 0.0;
        for (uint32_t i = 0u; i < hidden_size; ++i) {
            double v = static_cast<double>(xb[i]);
            sq += v * v;
        }
        float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(hidden_size) + static_cast<double>(eps)));
        for (uint32_t i = 0u; i < hidden_size; ++i) {
            yb[i] = (xb[i] * inv_rms) * w_dec[i];
        }
    }
}

inline void cpu_vault_matmul_holo(
    const SoftspaceParticleABI* w_particles,
    uint32_t w_local_pid,
    uint32_t w_global_pid,
    const SoftspaceParticleABI* b_particles,
    uint32_t b_local_pid,
    uint32_t b_global_pid,
    const float* x_hat,
    float* y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch_size,
    uint32_t add_residual,
    const uint32_t* active_groups,
    uint32_t n_act,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_psi = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabPsiU32);
    uint32_t gpr = cols >> 5u;
    uint32_t B = std::min<uint32_t>(8u, batch_size);

    parallel_for_rows(rows, 16u, [&](uint32_t r_lo, uint32_t r_hi) {
        for (uint32_t row = r_lo; row < r_hi; ++row) {
            uint32_t row_lp = w_local_pid  + row * gpr * 4u;
            uint32_t row_gp = w_global_pid + row * gpr * 4u;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t k = 0u; k < n_act; ++k) {
                uint32_t g = active_groups[k];
                uint32_t lp = row_lp + g * 4u;
                uint32_t gp = row_gp + g * 4u;
                uint32_t tr = 0u;
                uint64_t b0 = decode_particle_56b_trit_host(w_particles[lp + 0u], gp + 0u, 1u, ph, tab_psi, tr);
                uint64_t b1 = decode_particle_56b_trit_host(w_particles[lp + 1u], gp + 1u, 1u, ph, tab_psi, tr);
                uint64_t b2 = decode_particle_56b_trit_host(w_particles[lp + 2u], gp + 2u, 1u, ph, tab_psi, tr);
                uint64_t b3 = decode_particle_56b_trit_host(w_particles[lp + 3u], gp + 3u, 1u, ph, tab_psi, tr);

                uint32_t d_bits = static_cast<uint32_t>((b0 >> 54ull) & 3ull) |
                                  (static_cast<uint32_t>((b1 >> 54ull) & 3ull) << 2u) |
                                  (static_cast<uint32_t>((b2 >> 54ull) & 3ull) << 4u) |
                                  (static_cast<uint32_t>((b3 >> 30ull) & 0x3FFFFFFull) << 6u);
                float d = bits_to_f32(d_bits);

                float q_f[32];
                for (uint32_t i = 0u; i < 9u; ++i) q_f[i]       = static_cast<float>(static_cast<int32_t>((b0 >> (6u * i)) & 63ull) - 32);
                for (uint32_t i = 0u; i < 9u; ++i) q_f[9u + i]  = static_cast<float>(static_cast<int32_t>((b1 >> (6u * i)) & 63ull) - 32);
                for (uint32_t i = 0u; i < 9u; ++i) q_f[18u + i] = static_cast<float>(static_cast<int32_t>((b2 >> (6u * i)) & 63ull) - 32);
                for (uint32_t i = 0u; i < 5u; ++i) q_f[27u + i] = static_cast<float>(static_cast<int32_t>((b3 >> (6u * i)) & 63ull) - 32);

                for (uint32_t b = 0u; b < B; ++b) {
                    const float* xhp = x_hat + static_cast<size_t>(b) * cols + g * 32u;
                    float sub = 0.0f;
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        sub = std::fma(q_f[i], xhp[i], sub);
                    }
                    acc[b] = std::fma(sub, d, acc[b]);
                }
            }

            float bias_v = 0.0f;
            if (b_particles != nullptr && b_local_pid != JOLT_NO_PID) {
                bias_v = decode_ph32_float_host(b_particles, b_local_pid + row, b_global_pid + row, ph, tab_psi);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float val = acc[b] + bias_v;
                size_t out_idx = static_cast<size_t>(b) * rows + row;
                if (add_residual != 0u) y[out_idx] += val;
                else y[out_idx] = val;
            }
        }
    });
}

inline void cpu_vault_matmul_bf16(
    const SoftspaceParticleABI* w_particles,
    uint32_t w_local_pid,
    uint32_t w_global_pid,
    const SoftspaceParticleABI* b_particles,
    uint32_t b_local_pid,
    uint32_t b_global_pid,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch_size,
    uint32_t add_residual,
    const uint32_t* active_groups,
    uint32_t n_act,
    const PassHConstsABI& ph
) {
    const ChebEntryHABI* tab_psi = reinterpret_cast<const ChebEntryHABI*>(kPassH_TabPsiU32);
    uint32_t gpr = cols >> 5u;
    uint32_t B = std::min<uint32_t>(8u, batch_size);

    parallel_for_rows(rows, 16u, [&](uint32_t r_lo, uint32_t r_hi) {
        for (uint32_t row = r_lo; row < r_hi; ++row) {
            uint32_t row_lp = w_local_pid  + row * gpr * 12u;
            uint32_t row_gp = w_global_pid + row * gpr * 12u;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t k = 0u; k < n_act; ++k) {
                uint32_t g = active_groups[k];
                for (uint32_t oct = 0u; oct < 4u; ++oct) {
                    uint32_t lp = row_lp + g * 12u + oct * 3u;
                    uint32_t gp = row_gp + g * 12u + oct * 3u;
                    uint32_t tr = 0u;
                    uint64_t b0 = decode_particle_56b_trit_host(w_particles[lp + 0u], gp + 0u, 1u, ph, tab_psi, tr);
                    uint64_t b1 = decode_particle_56b_trit_host(w_particles[lp + 1u], gp + 1u, 1u, ph, tab_psi, tr);
                    uint64_t b2 = decode_particle_56b_trit_host(w_particles[lp + 2u], gp + 2u, 1u, ph, tab_psi, tr);

                    float wf[8];
                    wf[0] = bf16_to_f32(static_cast<uint16_t>(b0 & 0xFFFFull));
                    wf[1] = bf16_to_f32(static_cast<uint16_t>((b0 >> 16ull) & 0xFFFFull));
                    wf[2] = bf16_to_f32(static_cast<uint16_t>((b0 >> 32ull) & 0xFFFFull));
                    wf[3] = bf16_to_f32(static_cast<uint16_t>(b1 & 0xFFFFull));
                    wf[4] = bf16_to_f32(static_cast<uint16_t>((b1 >> 16ull) & 0xFFFFull));
                    wf[5] = bf16_to_f32(static_cast<uint16_t>((b1 >> 32ull) & 0xFFFFull));
                    wf[6] = bf16_to_f32(static_cast<uint16_t>(b2 & 0xFFFFull));
                    wf[7] = bf16_to_f32(static_cast<uint16_t>((b2 >> 16ull) & 0xFFFFull));

                    uint32_t w_off = g * 32u + oct * 8u;
                    for (uint32_t b = 0u; b < B; ++b) {
                        const float* xp = x + static_cast<size_t>(b) * cols + w_off;
                        float s = 0.0f;
                        for (uint32_t i = 0u; i < 8u; ++i) s = std::fma(wf[i], xp[i], s);
                        acc[b] += s;
                    }
                }
            }

            float bias_v = 0.0f;
            if (b_particles != nullptr && b_local_pid != JOLT_NO_PID) {
                bias_v = decode_ph32_float_host(b_particles, b_local_pid + row, b_global_pid + row, ph, tab_psi);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float val = acc[b] + bias_v;
                size_t out_idx = static_cast<size_t>(b) * rows + row;
                if (add_residual != 0u) y[out_idx] += val;
                else y[out_idx] = val;
            }
        }
    });
}

// Deterministic xorshift64* + Gumbel-Max / Nucleus sampler for on-chip / host parity
inline uint64_t splitmix64_next(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

} // namespace jolt_abi

#endif // JOLT_SOFTSPACE_ABI_H
