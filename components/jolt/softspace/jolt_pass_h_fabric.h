#ifndef JOLT_PASS_H_FABRIC_H
#define JOLT_PASS_H_FABRIC_H

/*
 * jolt_pass_h_fabric.h — Unified C / C++ / Metal / CUDA Pass H Coordinate Fabric
 *
 * Unifies storage volume and register compute inside a 16-byte `jolt_particle_t`
 * coordinate across Apple Silicon Metal, NVIDIA CUDA, and host SIMD slabs:
 *   - Normal-shell `[1.0, 2.0)` IEEE-754 coordinates carry 56 exact payload bits,
 *     1 mode trit, a 4-bit D12 vessel index, and a 17-bit algebraic parity check
 *     with full flush-to-zero immunity and single-XOR `{1,1,1,1}` vacuum involution.
 *   - Paired 2-particle (32-byte) cells carry 14 payload bytes and 9 dual-trit modes,
 *     supporting exact BF16 (`7` weights), UE8M0-scaled FP8 E4M3 (`13` weights),
 *     UE8M0-scaled MXFP4 E2M1 (`26` weights), and 8-point Fast Walsh-Hadamard
 *     spectral blocks (`H_8` butterfly in registers).
 *   - Bit-shifted `1 GiB` slabs (`2^26` particles) span unified Metal memory,
 *     hot CUDA VRAM, and deep host RAM tiers under one 32-byte `jolt_pathway_span_t`
 *     route descriptor and 40-byte `jolt_capsule_t` Merlin swarm state capsule.
 */

#if defined(__METAL_VERSION__)
  #include <metal_stdlib>
  using namespace metal;
  #define JOLT_HD inline
  #define JOLT_ALIGN16 alignas(16)
  #define JOLT_THREAD_PTR(T) thread T*
  #define JOLT_U64(x) ((ulong)(x##UL))
#else
  #include <stdint.h>
  #include <stddef.h>
  #include <string.h>
  #include <math.h>
  #if defined(__CUDACC__)
    #define JOLT_HD __host__ __device__ __forceinline__
    #define JOLT_HOST_INLINE static inline __attribute__((unused))
    #define JOLT_ALIGN16 __align__(16)
  #elif defined(__cplusplus)
    #define JOLT_HD inline
    #define JOLT_HOST_INLINE inline
    #define JOLT_ALIGN16 alignas(16)
  #else
    #define JOLT_HD static inline __attribute__((unused))
    #define JOLT_HOST_INLINE static inline __attribute__((unused))
    #define JOLT_ALIGN16 __attribute__((aligned(16)))
  #endif
  #define JOLT_THREAD_PTR(T) T*
  #define JOLT_U64(x) ((uint64_t)(x##ULL))
#endif

/* 1 GiB per slab = 67,108,864 particles * 16 bytes (2^26 particles) */
#define JOLT_SLAB_SHIFT           26u
#define JOLT_SLAB_PARTICLES       (JOLT_U64(1) << JOLT_SLAB_SHIFT)
#define JOLT_SLAB_MASK            (JOLT_SLAB_PARTICLES - JOLT_U64(1))
#define JOLT_VACUUM_BITS          0x3F800000u

/* Dual-trit (trit0 * 3 + trit1) native coordinate cell modes */
#define JOLT_CELL_BF16            0u  /* 7 exact BF16 weights per 2 particles         */
#define JOLT_CELL_FP8_UE8M0       1u  /* 1 UE8M0 scale + 13 FP8 E4M3 CSA2 weights     */
#define JOLT_CELL_MXFP4_UE8M0     2u  /* 1 UE8M0 scale + 26 MXFP4 E2M1 routed weights */
#define JOLT_CELL_HOLO_FWHT8      3u  /* 8 int8 FWHT coeffs + BF16 scale/mean + signs */

/* Dual-tier residency targets */
#define JOLT_TIER_UNIFIED_METAL   0u  /* Shared physical memory on Apple Silicon      */
#define JOLT_TIER_HOT_CUDA_VRAM   1u  /* High-fan-in spine, CSA2, and hot experts     */
#define JOLT_TIER_DEEP_HOST_RAM   2u  /* Pinned system RAM slabs for cold MoE/Engram  */

typedef struct JOLT_ALIGN16 jolt_particle_s {
    float x;
    float y;
    float z;
    float w;
} jolt_particle_t;

typedef struct jolt_cell_pair_s {
    jolt_particle_t p0;
    jolt_particle_t p1;
} jolt_cell_pair_t;

/* 32-byte Hilbert pathway span shared identically across Metal, CUDA, and Host */
typedef struct jolt_pathway_span_s {
    uint64_t start_particle;      /* 64-bit global Pass H Hilbert coordinate       */
    uint32_t cell_count;          /* Number of 2-particle cells along this route   */
    uint32_t out_row;             /* Target output dimension index                 */
    uint32_t in_offset;           /* Input activation vector start offset          */
    uint32_t lanes_per_cell;      /* 7 (BF16), 13 (FP8), 26 (MXFP4), or 8 (HOLO)   */
    float    gate_weight;         /* Router / Sinkhorn / Engram pathway scalar     */
    uint32_t tier_flags;          /* Residency tier hint & pathway metadata        */
} jolt_pathway_span_t;

/* 32-byte GPU kernel encode descriptor shared across Metal & CUDA */
typedef struct jolt_fabric_encode_args_s {
    uint32_t cell_count;
    uint32_t cell_mode;
    uint32_t lanes_per_cell;
    uint32_t total_weights;
    uint32_t base_vessel;
    uint32_t holo_seed;
    uint32_t dst_particle_offset;
    uint32_t pad0;
} jolt_fabric_encode_args_t;

/* 16-byte GPU kernel pathway projection descriptor shared across Metal & CUDA */
typedef struct jolt_fabric_project_args_s {
    uint32_t num_spans;
    uint32_t x_len;
    uint32_t num_rows;
    uint32_t num_gpu_slabs;
} jolt_fabric_project_args_t;

/* 40-byte Merlin swarm agent trajectory capsule */
typedef struct jolt_capsule_s {
    uint64_t ren_seal;            /* Reversible trajectory commitment hash         */
    uint32_t agent_id;            /* Active swarm wave slot identifier             */
    uint32_t parent_id;           /* Commander or branch origin identifier         */
    uint32_t hot_kv_slot;         /* Recycled Hot Arena private delta KV index     */
    uint32_t cold_kv_len;         /* Shared Cold prefix token count                */
    uint32_t hot_kv_len;          /* Agent private delta token count               */
    float    score;               /* Live log-probability / elimination metric     */
    uint32_t pathway_seed;        /* Nucleus-Gumbel-Max on-chip RNG state          */
    uint16_t funnel_tier;         /* Active survival tier (10240 -> 512 -> 64 -> 6)*/
    uint16_t flags;               /* Lifecycle and reversible rollback state flags */
} jolt_capsule_t;

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
static_assert(sizeof(jolt_particle_t)     == 16, "Pass H particle size is 16 bytes");
static_assert(sizeof(jolt_cell_pair_t)    == 32, "Pass H 2-particle cell size is 32 bytes");
static_assert(sizeof(jolt_pathway_span_t) == 32, "Pathway span descriptor size is 32 bytes");
static_assert(sizeof(jolt_capsule_t)      == 40, "Merlin state capsule size is 40 bytes");
#endif

JOLT_HD uint32_t jolt_f2u(float f) {
#if defined(__METAL_VERSION__)
    return as_type<uint32_t>(f);
#elif defined(__CUDACC__) && defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u;
    memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

JOLT_HD float jolt_u2f(uint32_t u) {
#if defined(__METAL_VERSION__)
    return as_type<float>(u);
#elif defined(__CUDACC__) && defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

JOLT_HD float jolt_fabs(float v) {
#if defined(__METAL_VERSION__)
    return fabs(v);
#else
    return fabsf(v);
#endif
}

JOLT_HD int32_t jolt_rint_i32(float v) {
#if defined(__METAL_VERSION__)
    return (int32_t)rint(v);
#else
    return (int32_t)rintf(v);
#endif
}

JOLT_HD uint16_t jolt_f32_to_bf16_bits(float v) {
    uint32_t u = jolt_f2u(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)0x7FC0u;
    }
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16u);
}

JOLT_HD jolt_particle_t jolt_pass_h_vacuum(void) {
    jolt_particle_t v = { 1.0f, 1.0f, 1.0f, 1.0f };
    return v;
}

/* Pack 56 exact bits + 1 mode trit + 4-bit D12 vessel into [1.0, 2.0) coordinates */
JOLT_HD jolt_particle_t jolt_pass_h_encode(uint64_t payload56, uint32_t trit, uint32_t vessel) {
    uint64_t p  = payload56 & JOLT_U64(0x00FFFFFFFFFFFFFF);
    uint32_t b0 = (uint32_t)(p & JOLT_U64(0x7FFFF));
    uint32_t b1 = (uint32_t)((p >> 19u) & JOLT_U64(0x7FFFF));
    uint32_t b2 = (uint32_t)((p >> 38u) & JOLT_U64(0x3FFFF));
    uint32_t parity17 = (b0 ^ b1 ^ (b2 << 1u) ^ 0x15A5Au) & 0x1FFFFu;

    jolt_particle_t pt;
    pt.x = jolt_u2f(JOLT_VACUUM_BITS | (b0 << 4u));
    pt.y = jolt_u2f(JOLT_VACUUM_BITS | (b1 << 4u));
    pt.z = jolt_u2f(JOLT_VACUUM_BITS | (b2 << 5u));
    pt.w = jolt_u2f(JOLT_VACUUM_BITS | ((trit & 0x3u) << 21u) | ((vessel & 0xFu) << 17u) | parity17);
    return pt;
}

/* Exact bijective mantissa involution: applying twice restores {1,1,1,1} vacuum */
JOLT_HD jolt_particle_t jolt_pass_h_involution(jolt_particle_t current, jolt_particle_t encoded) {
    jolt_particle_t out;
    out.x = jolt_u2f(JOLT_VACUUM_BITS | ((jolt_f2u(current.x) ^ jolt_f2u(encoded.x)) & 0x007FFFFFu));
    out.y = jolt_u2f(JOLT_VACUUM_BITS | ((jolt_f2u(current.y) ^ jolt_f2u(encoded.y)) & 0x007FFFFFu));
    out.z = jolt_u2f(JOLT_VACUUM_BITS | ((jolt_f2u(current.z) ^ jolt_f2u(encoded.z)) & 0x007FFFFFu));
    out.w = jolt_u2f(JOLT_VACUUM_BITS | ((jolt_f2u(current.w) ^ jolt_f2u(encoded.w)) & 0x007FFFFFu));
    return out;
}

/* Decode 56 exact bits, trit, vessel, and algebraic parity status in registers */
JOLT_HD uint64_t jolt_pass_h_decode(
    jolt_particle_t pt,
    JOLT_THREAD_PTR(uint32_t) out_trit,
    JOLT_THREAD_PTR(uint32_t) out_vessel,
    JOLT_THREAD_PTR(uint32_t) out_parity_ok
) {
    uint32_t ux = jolt_f2u(pt.x);
    uint32_t uy = jolt_f2u(pt.y);
    uint32_t uz = jolt_f2u(pt.z);
    uint32_t uw = jolt_f2u(pt.w);

    uint32_t b0 = (ux >> 4u) & 0x7FFFFu;
    uint32_t b1 = (uy >> 4u) & 0x7FFFFu;
    uint32_t b2 = (uz >> 5u) & 0x3FFFFu;
    uint32_t expected = (b0 ^ b1 ^ (b2 << 1u) ^ 0x15A5Au) & 0x1FFFFu;
    uint32_t shell_ok = ((ux & 0xFF800000u) == JOLT_VACUUM_BITS) &&
                        ((uy & 0xFF800000u) == JOLT_VACUUM_BITS) &&
                        ((uz & 0xFF800000u) == JOLT_VACUUM_BITS) &&
                        ((uw & 0xFF800000u) == JOLT_VACUUM_BITS);

    *out_trit      = (uw >> 21u) & 0x3u;
    *out_vessel    = (uw >> 17u) & 0xFu;
    *out_parity_ok = (shell_ok && ((uw & 0x1FFFFu) == expected)) ? 1u : 0u;

    return (uint64_t)b0 | ((uint64_t)b1 << 19u) | ((uint64_t)b2 << 38u);
}

JOLT_HD uint8_t jolt_cell_byte(uint64_t lo56, uint64_t hi56, uint32_t idx) {
    return (idx < 7u)
        ? (uint8_t)((lo56 >> (idx * 8u)) & 0xFFu)
        : (uint8_t)((hi56 >> ((idx - 7u) * 8u)) & 0xFFu);
}

JOLT_HD jolt_cell_pair_t jolt_pack_cell_bytes(
    JOLT_THREAD_PTR(const uint8_t) bytes14,
    uint32_t cell_mode,
    uint32_t vessel
) {
    uint64_t lo56 = JOLT_U64(0);
    uint64_t hi56 = JOLT_U64(0);
    for (uint32_t i = 0u; i < 7u; ++i) {
        lo56 |= ((uint64_t)bytes14[i]) << (i * 8u);
        hi56 |= ((uint64_t)bytes14[i + 7u]) << (i * 8u);
    }
    uint32_t t0 = (cell_mode / 3u) % 3u;
    uint32_t t1 = cell_mode % 3u;
    jolt_cell_pair_t pair;
    pair.p0 = jolt_pass_h_encode(lo56, t0, vessel & 0xFu);
    pair.p1 = jolt_pass_h_encode(hi56, t1, (vessel + 1u) & 0xFu);
    return pair;
}

JOLT_HD float jolt_ue8m0_to_f32(uint8_t s) {
    if (s == 0u) return 5.877471754e-39f;
    if (s == 0xFFu) return 0.0f;
    return jolt_u2f((uint32_t)s << 23u);
}

/* Pure IEEE-754 integer ceil-power-of-two UE8M0 scale selection (OCP MX v1.0) */
JOLT_HD uint8_t jolt_amax_to_ue8m0(float amax, float format_max_inv) {
    if (!(amax > 0.0f)) {
        return (uint8_t)127u;
    }
    float target = amax * format_max_inv;
    uint32_t bits = jolt_f2u(target);
    int32_t exp_biased = (int32_t)((bits >> 23u) & 0xFFu) + (((bits & 0x007FFFFFu) != 0u) ? 1 : 0);
    if (exp_biased < 0) exp_biased = 0;
    if (exp_biased > 254) exp_biased = 254;
    return (uint8_t)exp_biased;
}

JOLT_HD float jolt_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7u) << 31u;
    uint32_t exp  = (uint32_t)((b >> 3u) & 0xFu);
    uint32_t mant = (uint32_t)(b & 0x7u);
    if (exp == 0u) {
        float sub = (float)mant * 0.001953125f;
        return sign ? -sub : sub;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    return jolt_u2f(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

JOLT_HD uint8_t jolt_f32_to_fp8_e4m3(float v) {
    uint32_t u = jolt_f2u(v);
    uint8_t sign = (uint8_t)((u >> 24u) & 0x80u);
    uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u || au == 0u) {
        return (uint8_t)0u;
    }
    float a = jolt_u2f(au);
    if (a >= 448.0f) {
        return (uint8_t)(sign | 0x7Eu);
    }
    if (a < 0.015625f) {
        int32_t m = jolt_rint_i32(a * 512.0f);
        if (m <= 0) return (uint8_t)0u;
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    int32_t e8 = (int32_t)((au >> 23u) & 0xFFu) - 120;
    uint32_t mant23 = au & 0x007FFFFFu;
    uint32_t lsb = (mant23 >> 20u) & 1u;
    uint32_t m3 = (mant23 + 0x7FFFFu + lsb) >> 20u;
    if (m3 >= 8u) {
        m3 = 0u;
        ++e8;
    }
    if (e8 > 15 || (e8 == 15 && m3 >= 7u)) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((uint8_t)e8 << 3u) | (uint8_t)m3);
}

JOLT_HD uint8_t jolt_f32_to_fp4_e2m1(float v) {
    uint32_t u = jolt_f2u(v);
    uint8_t sign = (uint8_t)((u >> 28u) & 0x08u);
    float a = jolt_u2f(u & 0x7FFFFFFFu);
    uint8_t code = 0u;
    if (a <= 0.25f)      code = 0u;
    else if (a < 0.75f)  code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f)  code = 3u;
    else if (a <= 2.50f) code = 4u;
    else if (a < 3.50f)  code = 5u;
    else if (a <= 5.00f) code = 6u;
    else                 code = 7u;
    return (code == 0u) ? (uint8_t)0u : (uint8_t)(sign | code);
}

/* ---- Zero-Loss Raw Checkpoint Packers (Direct F8_E4M3+UE8M0 & MXFP4+UE8M0 -> Pass H) ---- */

JOLT_HD jolt_cell_pair_t jolt_cell_pack_raw_fp8_ue8m0(
    JOLT_THREAD_PTR(const uint8_t) raw_fp8,
    uint32_t count,
    uint8_t raw_ue8m0_scale,
    uint32_t vessel
) {
    uint8_t b[14];
    uint32_t n = (count < 13u) ? count : 13u;
    b[0] = raw_ue8m0_scale;
    for (uint32_t i = 0u; i < 13u; ++i) {
        b[i + 1u] = (i < n) ? raw_fp8[i] : (uint8_t)0u;
    }
    return jolt_pack_cell_bytes(b, JOLT_CELL_FP8_UE8M0, vessel);
}

JOLT_HD jolt_cell_pair_t jolt_cell_pack_raw_mxfp4_ue8m0(
    JOLT_THREAD_PTR(const uint8_t) raw_fp4x2,
    uint32_t packed_byte_count,
    uint8_t raw_ue8m0_scale,
    uint32_t vessel
) {
    uint8_t b[14];
    uint32_t n = (packed_byte_count < 13u) ? packed_byte_count : 13u;
    b[0] = raw_ue8m0_scale;
    for (uint32_t i = 0u; i < 13u; ++i) {
        b[i + 1u] = (i < n) ? raw_fp4x2[i] : (uint8_t)0u;
    }
    return jolt_pack_cell_bytes(b, JOLT_CELL_MXFP4_UE8M0, vessel);
}

JOLT_HD jolt_cell_pair_t jolt_cell_pack_raw_bf16(
    JOLT_THREAD_PTR(const uint16_t) raw_bf16,
    uint32_t count,
    uint32_t vessel
) {
    uint8_t b[14];
    uint32_t n = (count < 7u) ? count : 7u;
    for (uint32_t i = 0u; i < 7u; ++i) {
        uint16_t u16 = (i < n) ? raw_bf16[i] : (uint16_t)0u;
        b[i * 2u]      = (uint8_t)(u16 & 0xFFu);
        b[i * 2u + 1u] = (uint8_t)((u16 >> 8u) & 0xFFu);
    }
    return jolt_pack_cell_bytes(b, JOLT_CELL_BF16, vessel);
}

/* ---- Encoders for all four 2-particle (32-byte) Softspace cell modes ---- */

#if defined(__METAL_VERSION__)
template <typename WPtr>
JOLT_HD jolt_cell_pair_t jolt_cell_encode_bf16(WPtr weights, uint32_t count, uint32_t vessel)
#else
JOLT_HD jolt_cell_pair_t jolt_cell_encode_bf16(const float* weights, uint32_t count, uint32_t vessel)
#endif
{
    uint8_t b[14];
    for (uint32_t i = 0u; i < 7u; ++i) {
        uint16_t u16 = (i < count) ? jolt_f32_to_bf16_bits(weights[i]) : (uint16_t)0u;
        b[i * 2u]      = (uint8_t)(u16 & 0xFFu);
        b[i * 2u + 1u] = (uint8_t)((u16 >> 8u) & 0xFFu);
    }
    return jolt_pack_cell_bytes(b, JOLT_CELL_BF16, vessel);
}

#if defined(__METAL_VERSION__)
template <typename WPtr>
JOLT_HD jolt_cell_pair_t jolt_cell_encode_fp8_ue8m0(WPtr weights, uint32_t count, uint32_t vessel)
#else
JOLT_HD jolt_cell_pair_t jolt_cell_encode_fp8_ue8m0(const float* weights, uint32_t count, uint32_t vessel)
#endif
{
    uint8_t b[14];
    float amax = 0.0f;
    uint32_t n = (count < 13u) ? count : 13u;
    for (uint32_t i = 0u; i < n; ++i) {
        float av = jolt_fabs(weights[i]);
        if (av > amax) amax = av;
    }
    uint8_t s_code = jolt_amax_to_ue8m0(amax, 1.0f / 448.0f);
    float inv_s = 1.0f / jolt_ue8m0_to_f32(s_code);
    b[0] = s_code;
    for (uint32_t i = 0u; i < 13u; ++i) {
        b[i + 1u] = (i < n) ? jolt_f32_to_fp8_e4m3(weights[i] * inv_s) : (uint8_t)0u;
    }
    return jolt_pack_cell_bytes(b, JOLT_CELL_FP8_UE8M0, vessel);
}

#if defined(__METAL_VERSION__)
template <typename WPtr>
JOLT_HD jolt_cell_pair_t jolt_cell_encode_mxfp4_ue8m0(WPtr weights, uint32_t count, uint32_t vessel)
#else
JOLT_HD jolt_cell_pair_t jolt_cell_encode_mxfp4_ue8m0(const float* weights, uint32_t count, uint32_t vessel)
#endif
{
    uint8_t b[14];
    float amax = 0.0f;
    uint32_t n = (count < 26u) ? count : 26u;
    for (uint32_t i = 0u; i < n; ++i) {
        float av = jolt_fabs(weights[i]);
        if (av > amax) amax = av;
    }
    uint8_t s_code = jolt_amax_to_ue8m0(amax, 1.0f / 6.0f);
    float inv_s = 1.0f / jolt_ue8m0_to_f32(s_code);
    b[0] = s_code;
    for (uint32_t k = 0u; k < 13u; ++k) {
        uint32_t i0 = k * 2u;
        uint32_t i1 = i0 + 1u;
        uint8_t n0 = (i0 < n) ? jolt_f32_to_fp4_e2m1(weights[i0] * inv_s) : (uint8_t)0u;
        uint8_t n1 = (i1 < n) ? jolt_f32_to_fp4_e2m1(weights[i1] * inv_s) : (uint8_t)0u;
        b[1u + k] = (uint8_t)((n0 & 0xFu) | ((n1 & 0xFu) << 4u));
    }
    return jolt_pack_cell_bytes(b, JOLT_CELL_MXFP4_UE8M0, vessel);
}

#if defined(__METAL_VERSION__)
template <typename WPtr>
JOLT_HD jolt_cell_pair_t jolt_cell_encode_holo_fwht8(WPtr weights, uint32_t count, uint16_t signs, uint32_t vessel)
#else
JOLT_HD jolt_cell_pair_t jolt_cell_encode_holo_fwht8(const float* weights, uint32_t count, uint16_t signs, uint32_t vessel)
#endif
{
    uint8_t b[14];
    float w[8];
    uint32_t n = (count < 8u) ? count : 8u;
    float sum = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) {
        w[i] = (i < n) ? weights[i] : 0.0f;
        sum += w[i];
    }
    uint16_t bf16_mean = jolt_f32_to_bf16_bits(sum * 0.125f);
    float mean_rec = jolt_u2f((uint32_t)bf16_mean << 16u);

    float s[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        float pre = ((signs >> i) & 1u) ? -1.0f : 1.0f;
        s[i] = (w[i] - mean_rec) * pre;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        float a0 = s[i], b0 = s[i + 4u];
        s[i] = a0 + b0; s[i + 4u] = a0 - b0;
    }
    for (uint32_t base = 0u; base < 8u; base += 4u) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            float a0 = s[base + i], b0 = s[base + i + 2u];
            s[base + i] = a0 + b0; s[base + i + 2u] = a0 - b0;
        }
    }
    for (uint32_t base = 0u; base < 8u; base += 2u) {
        float a0 = s[base], b0 = s[base + 1u];
        s[base] = a0 + b0; s[base + 1u] = a0 - b0;
    }

    float amax = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) {
        float post = ((signs >> (8u + i)) & 1u) ? -1.0f : 1.0f;
        s[i] = s[i] * 0.35355339059f * post;
        float av = jolt_fabs(s[i]);
        if (av > amax) amax = av;
    }

    uint16_t bf16_scale = jolt_f32_to_bf16_bits(amax / 127.0f);
    float raw_scale = jolt_u2f((uint32_t)bf16_scale << 16u);
    float inv_scale = (raw_scale > 0.0f) ? (1.0f / raw_scale) : 0.0f;

    for (uint32_t i = 0u; i < 8u; ++i) {
        int32_t q = jolt_rint_i32(s[i] * inv_scale);
        if (q < -127) q = -127;
        if (q > 127)  q = 127;
        b[i] = (uint8_t)((int8_t)q);
    }
    b[8]  = (uint8_t)(bf16_scale & 0xFFu);
    b[9]  = (uint8_t)((bf16_scale >> 8u) & 0xFFu);
    b[10] = (uint8_t)(bf16_mean & 0xFFu);
    b[11] = (uint8_t)((bf16_mean >> 8u) & 0xFFu);
    b[12] = (uint8_t)(signs & 0xFFu);
    b[13] = (uint8_t)((signs >> 8u) & 0xFFu);
    return jolt_pack_cell_bytes(b, JOLT_CELL_HOLO_FWHT8, vessel);
}

/* In-register fused decode + dot product over a 2-particle (32-byte) Softspace cell */
#if defined(__METAL_VERSION__)
template <typename XTilePtr>
JOLT_HD float jolt_cell_project(
    jolt_particle_t p0,
    jolt_particle_t p1,
    XTilePtr x_tile,
    uint32_t valid_lanes,
    thread uint32_t* out_cell_mode,
    thread uint32_t* out_valid
)
#else
JOLT_HD float jolt_cell_project(
    jolt_particle_t p0,
    jolt_particle_t p1,
    const float* x_tile,
    uint32_t valid_lanes,
    uint32_t* out_cell_mode,
    uint32_t* out_valid
)
#endif
{
    uint32_t t0 = 0u, t1 = 0u, v0 = 0u, v1 = 0u, ok0 = 0u, ok1 = 0u;
    uint64_t lo56 = jolt_pass_h_decode(p0, &t0, &v0, &ok0);
    uint64_t hi56 = jolt_pass_h_decode(p1, &t1, &v1, &ok1);

    uint32_t mode  = t0 * 3u + t1;
    *out_cell_mode = mode;
    *out_valid     = ok0 & ok1;
    float acc      = 0.0f;

    if (mode == JOLT_CELL_BF16) {
        uint32_t n = (valid_lanes < 7u) ? valid_lanes : 7u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t lo = (uint32_t)jolt_cell_byte(lo56, hi56, i * 2u);
            uint32_t hi = (uint32_t)jolt_cell_byte(lo56, hi56, i * 2u + 1u);
            float w = jolt_u2f(((hi << 8u) | lo) << 16u);
            acc += w * x_tile[i];
        }
    } else if (mode == JOLT_CELL_FP8_UE8M0) {
        float scale = jolt_ue8m0_to_f32(jolt_cell_byte(lo56, hi56, 0u));
        uint32_t n  = (valid_lanes < 13u) ? valid_lanes : 13u;
        for (uint32_t i = 0u; i < n; ++i) {
            float w = jolt_fp8_e4m3_to_f32(jolt_cell_byte(lo56, hi56, i + 1u)) * scale;
            acc += w * x_tile[i];
        }
    } else if (mode == JOLT_CELL_MXFP4_UE8M0) {
        const float lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
        float scale = jolt_ue8m0_to_f32(jolt_cell_byte(lo56, hi56, 0u));
        uint32_t n  = (valid_lanes < 26u) ? valid_lanes : 26u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint8_t packed = jolt_cell_byte(lo56, hi56, 1u + (i >> 1u));
            uint8_t nib    = (i & 1u) ? (uint8_t)(packed >> 4u) : (uint8_t)(packed & 0xFu);
            float mag      = lut[nib & 0x7u];
            float w        = ((nib & 0x8u) ? -mag : mag) * scale;
            acc += w * x_tile[i];
        }
    } else if (mode == JOLT_CELL_HOLO_FWHT8) {
        float s[8];
        uint16_t bf16_scale = (uint16_t)jolt_cell_byte(lo56, hi56, 8u) |
                              (uint16_t)((uint16_t)jolt_cell_byte(lo56, hi56, 9u) << 8u);
        uint16_t bf16_mean  = (uint16_t)jolt_cell_byte(lo56, hi56, 10u) |
                              (uint16_t)((uint16_t)jolt_cell_byte(lo56, hi56, 11u) << 8u);
        uint16_t signs      = (uint16_t)jolt_cell_byte(lo56, hi56, 12u) |
                              (uint16_t)((uint16_t)jolt_cell_byte(lo56, hi56, 13u) << 8u);

        float scale = jolt_u2f((uint32_t)bf16_scale << 16u) * 0.35355339059f;
        float mean  = jolt_u2f((uint32_t)bf16_mean  << 16u);

        for (uint32_t i = 0u; i < 8u; ++i) {
            int8_t coeff = (int8_t)jolt_cell_byte(lo56, hi56, i);
            float post   = ((signs >> (8u + i)) & 1u) ? -1.0f : 1.0f;
            s[i] = (float)coeff * post;
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            float a = s[i], b = s[i + 4u];
            s[i] = a + b; s[i + 4u] = a - b;
        }
        for (uint32_t base = 0u; base < 8u; base += 4u) {
            for (uint32_t i = 0u; i < 2u; ++i) {
                float a = s[base + i], b = s[base + i + 2u];
                s[base + i] = a + b; s[base + i + 2u] = a - b;
            }
        }
        for (uint32_t base = 0u; base < 8u; base += 2u) {
            float a = s[base], b = s[base + 1u];
            s[base] = a + b; s[base + 1u] = a - b;
        }
        uint32_t n = (valid_lanes < 8u) ? valid_lanes : 8u;
        for (uint32_t i = 0u; i < n; ++i) {
            float pre = ((signs >> i) & 1u) ? -1.0f : 1.0f;
            float w   = s[i] * pre * scale + mean;
            acc += w * x_tile[i];
        }
    }
    return acc;
}

/* ============================================================================
 * Softerspace v2 Unified Extensions (IMP-1, IMP-2, IMP-3 — draft-lmtlssss-softspace-02)
 * Compiles identically across Metal Shading Language, NVIDIA CUDA, and C/C++ Host
 * ============================================================================ */

typedef struct JOLT_ALIGN16 jolt_raw_particle16_s {
    uint32_t c0;
    uint32_t c1;
    uint32_t c2;
    uint32_t c3;
} jolt_raw_particle16_t;

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
static_assert(sizeof(jolt_raw_particle16_t) == 16, "IMP-1..3 raw particle size is 16 bytes");
#endif

JOLT_HD uint32_t jolt_rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32u - r));
}

JOLT_HD uint32_t jolt_rotr32(uint32_t x, uint32_t r) {
    return (x >> r) | (x << (32u - r));
}

/* IMP-3: Keyed 32-bit ARX MAC authenticating all 32-bit carrier lanes + gidx */
JOLT_HD uint32_t jolt_imp3_mac32_words(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t gidx) {
    uint32_t h = c0 ^ jolt_rotl32(c1, 11u) ^ jolt_rotl32(c2, 23u) ^ (gidx * 0x9E3779B9u);
    h ^= (h >> 16u);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13u);
    h *= 0xC2B2AE35u;
    h ^= (h >> 16u);
    return h;
}

/* IMP-3: Hardened 56b + trit + keyed 32-bit ARX MAC (pass_h_56b_trit_mac32_v2) */
JOLT_HD jolt_raw_particle16_t jolt_imp3_enc_56b(uint64_t bits56, uint32_t trit, uint32_t gidx) {
    uint32_t lo32 = (uint32_t)(bits56 & JOLT_U64(0xFFFFFFFF)) ^ (gidx * 2654435761u + 0x9E3779B9u);
    uint32_t hi24 = (uint32_t)((bits56 >> 32u) & JOLT_U64(0xFFFFFF)) ^ ((gidx * 2246822519u + 0x85EBCA6Bu) & 0xFFFFFFu);
    uint32_t sec  = (uint32_t)(((bits56 >> 54u) & JOLT_U64(0x3)) | ((uint64_t)(trit % 3u) << 2u));
    jolt_raw_particle16_t p;
    p.c0 = 0x3F000000u | (lo32 & 0x007FFFFFu);
    p.c1 = 0x3F000000u | (((lo32 >> 23u) | ((hi24 & 0x3FFFu) << 9u)) & 0x007FFFFFu);
    p.c2 = 0x3F000000u | (((hi24 >> 14u) | (sec << 10u)) & 0x007FFFFFu);
    p.c3 = jolt_imp3_mac32_words(p.c0, p.c1, p.c2, gidx);
    return p;
}

JOLT_HD uint64_t jolt_imp3_dec_56b(
    jolt_raw_particle16_t p,
    uint32_t gidx,
    JOLT_THREAD_PTR(uint32_t) out_trit,
    JOLT_THREAD_PTR(uint32_t) out_mac_ok
) {
    uint32_t shell_ok = ((p.c0 & 0xFF800000u) == 0x3F000000u) &&
                        ((p.c1 & 0xFF800000u) == 0x3F000000u) &&
                        ((p.c2 & 0xFF800000u) == 0x3F000000u);
    *out_mac_ok = (shell_ok && (p.c3 == jolt_imp3_mac32_words(p.c0, p.c1, p.c2, gidx))) ? 1u : 0u;
    uint32_t m0 = p.c0 & 0x007FFFFFu;
    uint32_t m1 = p.c1 & 0x007FFFFFu;
    uint32_t m2 = p.c2 & 0x007FFFFFu;
    uint32_t lo32_e = m0 | ((m1 & 0x1FFu) << 23u);
    uint32_t hi24_e = ((m1 >> 9u) & 0x3FFFu) | ((m2 & 0x3FFu) << 14u);
    uint32_t sec    = (m2 >> 10u) & 0xFu;
    uint32_t lo32   = lo32_e ^ (gidx * 2654435761u + 0x9E3779B9u);
    uint32_t hi24   = (hi24_e ^ ((gidx * 2246822519u + 0x85EBCA6Bu) & 0xFFFFFFu)) & 0xFFFFFFu;
    *out_trit       = (sec >> 2u) % 3u;
    return (uint64_t)lo32 | ((uint64_t)hi24 << 32u);
}

/* IMP-3: Dense-64 (8 B/particle = 2.00x carrier footprint, +14.29% density, full 32b keyed ARX MAC) */
JOLT_HD jolt_raw_particle16_t jolt_imp3_enc_dense64(uint64_t bits64, uint32_t trit, uint32_t gidx) {
    uint32_t lo32 = (uint32_t)(bits64 & JOLT_U64(0xFFFFFFFF)) ^ (gidx * 2654435761u + 0x9E3779B9u);
    uint32_t hi32 = (uint32_t)(bits64 >> 32u)                 ^ (gidx * 2246822519u + 0x85EBCA6Bu);
    uint32_t t2   = trit % 3u;
    jolt_raw_particle16_t p;
    p.c0 = 0x3F000000u | (lo32 & 0x007FFFFFu);
    p.c1 = 0x3F000000u | (((lo32 >> 23u) | ((hi32 & 0x3FFFu) << 9u)) & 0x007FFFFFu);
    p.c2 = 0x3F000000u | (((hi32 >> 14u) & 0x3FFFFu) | (t2 << 18u));
    p.c3 = jolt_imp3_mac32_words(p.c0, p.c1, p.c2, gidx);
    return p;
}

JOLT_HD uint64_t jolt_imp3_dec_dense64(
    jolt_raw_particle16_t p,
    uint32_t gidx,
    JOLT_THREAD_PTR(uint32_t) out_trit,
    JOLT_THREAD_PTR(uint32_t) out_mac_ok
) {
    uint32_t shell_ok = ((p.c0 & 0xFF800000u) == 0x3F000000u) &&
                        ((p.c1 & 0xFF800000u) == 0x3F000000u) &&
                        ((p.c2 & 0xFF800000u) == 0x3F000000u);
    *out_mac_ok = (shell_ok && (p.c3 == jolt_imp3_mac32_words(p.c0, p.c1, p.c2, gidx))) ? 1u : 0u;
    uint32_t m0 = p.c0 & 0x007FFFFFu;
    uint32_t m1 = p.c1 & 0x007FFFFFu;
    uint32_t m2 = p.c2 & 0x007FFFFFu;
    uint32_t lo32_e = m0 | ((m1 & 0x1FFu) << 23u);
    uint32_t hi32_e = ((m1 >> 9u) & 0x3FFFu) | ((m2 & 0x3FFFFu) << 14u);
    uint32_t t2     = (m2 >> 18u) & 0x3u;
    uint32_t lo32   = lo32_e ^ (gidx * 2654435761u + 0x9E3779B9u);
    uint32_t hi32   = hi32_e ^ (gidx * 2246822519u + 0x85EBCA6Bu);
    *out_trit       = t2 % 3u;
    return (uint64_t)lo32 | ((uint64_t)hi32 << 32u);
}

/* IMP-3: Dense-88 (11 B/particle = 1.4545x carrier footprint, +57.14% density, keyed ARX MAC) */
JOLT_HD jolt_raw_particle16_t jolt_imp3_enc_dense88(uint64_t lo64, uint32_t top24, uint32_t trit, uint32_t gidx) {
    uint32_t k0 = gidx * 2654435761u + 0x9E3779B9u;
    uint32_t k1 = gidx * 2246822519u + 0x85EBCA6Bu;
    uint32_t k2 = (gidx * 3266489917u + 0xC2B2AE35u) & 0xFFFFFFu;
    uint32_t w0 = (uint32_t)(lo64 & JOLT_U64(0xFFFFFFFF)) ^ k0;
    uint32_t w1 = (uint32_t)(lo64 >> 32u)                 ^ k1;
    uint32_t w2 = (top24 & 0xFFFFFFu)                     ^ k2;
    uint32_t t2 = trit % 3u;
    jolt_raw_particle16_t p;
    p.c0 = 0x3F000000u | (w0 & 0x007FFFFFu);
    p.c1 = 0x3F000000u | (((w0 >> 23u) | ((w1 & 0x3FFFu) << 9u)) & 0x007FFFFFu);
    p.c2 = 0x3F000000u | (((w1 >> 14u) & 0x3FFFFu) | ((w2 & 0x7u) << 18u) | (t2 << 21u));
    uint32_t mac11 = jolt_imp3_mac32_words(p.c0, p.c1, p.c2, gidx ^ (w2 >> 3u)) & 0x7FFu;
    p.c3 = ((w2 >> 3u) & 0x1FFFFFu) | (mac11 << 21u);
    return p;
}

JOLT_HD void jolt_imp3_dec_dense88(
    jolt_raw_particle16_t p,
    uint32_t gidx,
    JOLT_THREAD_PTR(uint64_t) out_lo64,
    JOLT_THREAD_PTR(uint32_t) out_top24,
    JOLT_THREAD_PTR(uint32_t) out_trit,
    JOLT_THREAD_PTR(uint32_t) out_mac_ok
) {
    uint32_t shell_ok = ((p.c0 & 0xFF800000u) == 0x3F000000u) &&
                        ((p.c1 & 0xFF800000u) == 0x3F000000u) &&
                        ((p.c2 & 0xFF800000u) == 0x3F000000u);
    uint32_t m0 = p.c0 & 0x007FFFFFu;
    uint32_t m1 = p.c1 & 0x007FFFFFu;
    uint32_t m2 = p.c2 & 0x007FFFFFu;
    uint32_t w0    = m0 | ((m1 & 0x1FFu) << 23u);
    uint32_t w1    = ((m1 >> 9u) & 0x3FFFu) | ((m2 & 0x3FFFFu) << 14u);
    uint32_t w2_lo = (m2 >> 18u) & 0x7u;
    uint32_t t2    = (m2 >> 21u) & 0x3u;
    uint32_t w2_hi = p.c3 & 0x1FFFFFu;
    uint32_t w2    = w2_lo | (w2_hi << 3u);
    uint32_t mac11 = (p.c3 >> 21u) & 0x7FFu;
    uint32_t exp11 = jolt_imp3_mac32_words(p.c0, p.c1, p.c2, gidx ^ w2_hi) & 0x7FFu;
    *out_mac_ok = (shell_ok && (mac11 == exp11)) ? 1u : 0u;

    uint32_t k0 = gidx * 2654435761u + 0x9E3779B9u;
    uint32_t k1 = gidx * 2246822519u + 0x85EBCA6Bu;
    uint32_t k2 = (gidx * 3266489917u + 0xC2B2AE35u) & 0xFFFFFFu;
    *out_lo64  = (uint64_t)(w0 ^ k0) | ((uint64_t)(w1 ^ k1) << 32u);
    *out_top24 = (w2 ^ k2) & 0xFFFFFFu;
    *out_trit  = t2 % 3u;
}

/* IMP-1: Zero-ULP 7-in-2 BF16 packing (7 BF16 = 112/112 payload bits -> 2 particles, 2.2857x BF16) */
JOLT_HD void jolt_imp1_pack_7in2(
    JOLT_THREAD_PTR(const uint16_t) u7,
    uint32_t gp,
    JOLT_THREAD_PTR(jolt_raw_particle16_t) out_p0,
    JOLT_THREAD_PTR(jolt_raw_particle16_t) out_p1
) {
    uint64_t b0 = (uint64_t)u7[0] | ((uint64_t)u7[1] << 16u) | ((uint64_t)u7[2] << 32u) |
                  ((uint64_t)(u7[3] & 0xFFu) << 48u);
    uint64_t b1 = (uint64_t)(u7[3] >> 8u) | ((uint64_t)u7[4] << 8u) | ((uint64_t)u7[5] << 24u) |
                  ((uint64_t)u7[6] << 40u);
    uint32_t t0 = (uint32_t)((b0 ^ (b0 >> 28u) ^ (uint64_t)gp) % JOLT_U64(3));
    uint32_t t1 = (uint32_t)((b1 ^ (b1 >> 28u) ^ (uint64_t)(gp + 1u)) % JOLT_U64(3));
    *out_p0 = jolt_imp3_enc_56b(b0, t0, gp);
    *out_p1 = jolt_imp3_enc_56b(b1, t1, gp + 1u);
}

JOLT_HD uint32_t jolt_imp1_unpack_7in2(
    jolt_raw_particle16_t p0,
    jolt_raw_particle16_t p1,
    uint32_t gp,
    JOLT_THREAD_PTR(uint16_t) out_u7
) {
    uint32_t tr0 = 0u, tr1 = 0u, ok0 = 0u, ok1 = 0u;
    uint64_t b0 = jolt_imp3_dec_56b(p0, gp, &tr0, &ok0);
    uint64_t b1 = jolt_imp3_dec_56b(p1, gp + 1u, &tr1, &ok1);
    uint32_t exp_t0 = (uint32_t)((b0 ^ (b0 >> 28u) ^ (uint64_t)gp) % JOLT_U64(3));
    uint32_t exp_t1 = (uint32_t)((b1 ^ (b1 >> 28u) ^ (uint64_t)(gp + 1u)) % JOLT_U64(3));
    out_u7[0] = (uint16_t)(b0 & JOLT_U64(0xFFFF));
    out_u7[1] = (uint16_t)((b0 >> 16u) & JOLT_U64(0xFFFF));
    out_u7[2] = (uint16_t)((b0 >> 32u) & JOLT_U64(0xFFFF));
    out_u7[3] = (uint16_t)(((b0 >> 48u) & JOLT_U64(0xFF)) | ((b1 & JOLT_U64(0xFF)) << 8u));
    out_u7[4] = (uint16_t)((b1 >> 8u) & JOLT_U64(0xFFFF));
    out_u7[5] = (uint16_t)((b1 >> 24u) & JOLT_U64(0xFFFF));
    out_u7[6] = (uint16_t)((b1 >> 40u) & JOLT_U64(0xFFFF));
    return (ok0 && ok1 && (tr0 == exp_t0) && (tr1 == exp_t1)) ? 1u : 0u;
}

/* IMP-1: Warp-aligned 32-in-10 BF16 packing (512 BF16 bits + 48-bit keyed block MAC -> 10 particles, 2.50x BF16) */
JOLT_HD void jolt_imp1_pack_32in10(
    JOLT_THREAD_PTR(const uint16_t) u32,
    uint32_t blk_idx,
    uint32_t gp,
    JOLT_THREAD_PTR(jolt_raw_particle16_t) out_p10
) {
    uint8_t raw[64];
    for (uint32_t i = 0u; i < 32u; ++i) {
        raw[i * 2u]      = (uint8_t)(u32[i] & 0xFFu);
        raw[i * 2u + 1u] = (uint8_t)((u32[i] >> 8u) & 0xFFu);
    }
    uint64_t h = JOLT_U64(0x9E3779B97F4A7C15) ^ (uint64_t)blk_idx;
    for (uint32_t p = 0u; p < 9u; ++p) {
        uint64_t b56 = JOLT_U64(0);
        for (uint32_t k = 0u; k < 7u; ++k) {
            b56 |= ((uint64_t)raw[p * 7u + k]) << (8u * k);
        }
        h ^= b56;
        h *= JOLT_U64(0xBF58476D1CE4E5B9);
        uint32_t tr = (uint32_t)((b56 + (uint64_t)(gp + p)) % JOLT_U64(3));
        out_p10[p] = jolt_imp3_enc_56b(b56, tr, gp + p);
    }
    uint64_t b9 = (uint64_t)raw[63] | ((h & JOLT_U64(0xFFFFFFFFFFFF)) << 8u);
    uint32_t tr9 = (uint32_t)((b9 + (uint64_t)(gp + 9u)) % JOLT_U64(3));
    out_p10[9] = jolt_imp3_enc_56b(b9, tr9, gp + 9u);
}

JOLT_HD uint32_t jolt_imp1_unpack_32in10(
    JOLT_THREAD_PTR(const jolt_raw_particle16_t) in_p10,
    uint32_t blk_idx,
    uint32_t gp,
    JOLT_THREAD_PTR(uint16_t) out_u32
) {
    uint8_t raw[64];
    uint32_t all_ok = 1u;
    uint64_t h = JOLT_U64(0x9E3779B97F4A7C15) ^ (uint64_t)blk_idx;
    for (uint32_t p = 0u; p < 9u; ++p) {
        uint32_t tr = 0u, ok = 0u;
        uint64_t b56 = jolt_imp3_dec_56b(in_p10[p], gp + p, &tr, &ok);
        uint32_t exp_tr = (uint32_t)((b56 + (uint64_t)(gp + p)) % JOLT_U64(3));
        all_ok &= (ok & ((tr == exp_tr) ? 1u : 0u));
        h ^= b56;
        h *= JOLT_U64(0xBF58476D1CE4E5B9);
        for (uint32_t k = 0u; k < 7u; ++k) {
            raw[p * 7u + k] = (uint8_t)((b56 >> (8u * k)) & JOLT_U64(0xFF));
        }
    }
    uint32_t tr9 = 0u, ok9 = 0u;
    uint64_t b9 = jolt_imp3_dec_56b(in_p10[9], gp + 9u, &tr9, &ok9);
    uint32_t exp_tr9 = (uint32_t)((b9 + (uint64_t)(gp + 9u)) % JOLT_U64(3));
    raw[63] = (uint8_t)(b9 & JOLT_U64(0xFF));
    uint32_t mac48_ok = ((b9 >> 8u) == (h & JOLT_U64(0xFFFFFFFFFFFF))) ? 1u : 0u;
    all_ok &= (ok9 & ((tr9 == exp_tr9) ? 1u : 0u) & mac48_ok);
    for (uint32_t i = 0u; i < 32u; ++i) {
        out_u32[i] = (uint16_t)raw[i * 2u] | (uint16_t)((uint16_t)raw[i * 2u + 1u] << 8u);
    }
    return all_ok;
}

/* IMP-2: Quotient-preserving 128-bit CRT + ARX Feistel reversible seal (bijective over all 2^128 states).
 * Register-packed 12 prime moduli {97,101,103,107,109,113,127,131,137,139,149,151} and odd harmonics
 * {1,3,5,7,9,11,13,11,9,7,5,3} eliminate per-thread GPU stack array allocations under loop unrolling. */
JOLT_HD uint32_t jolt_imp2_crt_mod(uint32_t m_idx) {
    return (m_idx < 6u)
        ? (uint32_t)((JOLT_U64(0x0000716D6B676561) >> (m_idx * 8u)) & JOLT_U64(0xFF))
        : (uint32_t)((JOLT_U64(0x000097958B89837F) >> ((m_idx - 6u) * 8u)) & JOLT_U64(0xFF));
}

JOLT_HD uint32_t jolt_imp2_harm(uint32_t m_idx) {
    return (m_idx <= 6u) ? (2u * m_idx + 1u) : (25u - 2u * m_idx);
}

JOLT_HD jolt_raw_particle16_t jolt_imp2_seal_fwd(jolt_raw_particle16_t p, uint32_t step_k) {
    uint32_t m_idx = ((p.c2 >> 16u) & 15u) % 12u;
    uint32_t mod_m = jolt_imp2_crt_mod(m_idx);
    uint32_t st    = (step_k * jolt_imp2_harm(m_idx)) % mod_m;
    uint32_t limit = (0xFFFFFFFFu / mod_m) * mod_m;
    if (p.c3 < limit) {
        uint32_t q = p.c3 / mod_m;
        uint32_t r = p.c3 - q * mod_m;
        p.c3 = q * mod_m + ((r + st) % mod_m);
    }
    uint32_t k0 = 0x9E3779B9u + step_k * 0x85EBCA6Bu;
    uint32_t k1 = 0xC2B2AE35u + step_k * 0x27D4EB2Fu;
    p.c0 = p.c0 + p.c1 + k0;
    p.c3 = jolt_rotr32(p.c3 ^ p.c0, 16u);
    p.c2 = p.c2 + p.c3 + k1;
    p.c1 = jolt_rotr32(p.c1 ^ p.c2, 12u);
    return p;
}

JOLT_HD jolt_raw_particle16_t jolt_imp2_seal_inv(jolt_raw_particle16_t p, uint32_t step_k) {
    uint32_t k0 = 0x9E3779B9u + step_k * 0x85EBCA6Bu;
    uint32_t k1 = 0xC2B2AE35u + step_k * 0x27D4EB2Fu;
    p.c1 = jolt_rotl32(p.c1, 12u) ^ p.c2;
    p.c2 = p.c2 - p.c3 - k1;
    p.c3 = jolt_rotl32(p.c3, 16u) ^ p.c0;
    p.c0 = p.c0 - p.c1 - k0;

    uint32_t m_idx = ((p.c2 >> 16u) & 15u) % 12u;
    uint32_t mod_m = jolt_imp2_crt_mod(m_idx);
    uint32_t st    = (step_k * jolt_imp2_harm(m_idx)) % mod_m;
    uint32_t limit = (0xFFFFFFFFu / mod_m) * mod_m;
    if (p.c3 < limit) {
        uint32_t q = p.c3 / mod_m;
        uint32_t r = p.c3 - q * mod_m;
        p.c3 = q * mod_m + ((r + mod_m - st) % mod_m);
    }
    return p;
}

#if !defined(__METAL_VERSION__)
/* Host + CUDA multi-slab directory and narrow-waist compute-at-coordinate dispatcher */
typedef struct jolt_slab_desc_s {
    jolt_particle_t* host_ptr;    /* Unified Metal pointer or pinned host RAM slab */
    jolt_particle_t* device_ptr;  /* GPU VRAM pointer (matches host_ptr on Metal)  */
    uint64_t         particle_cap;
    uint32_t         tier;        /* JOLT_TIER_* residency class                   */
    uint32_t         slab_id;
} jolt_slab_desc_t;

JOLT_HOST_INLINE uint32_t jolt_project_deep_tier_host(
    const jolt_slab_desc_t* slabs,
    uint32_t num_slabs,
    const jolt_pathway_span_t* spans,
    uint32_t num_spans,
    const float* x_in,
    uint32_t x_len,
    float* y_out
) {
    uint32_t parity_all = 1u;
    for (uint32_t s = 0u; s < num_spans; ++s) {
        const jolt_pathway_span_t sp = spans[s];
        float row_sum = 0.0f;
        uint32_t col  = sp.in_offset;

        for (uint32_t c = 0u; c < sp.cell_count; ++c) {
            uint64_t p0_idx = sp.start_particle + (uint64_t)c * JOLT_U64(2);
            uint64_t p1_idx = p0_idx + JOLT_U64(1);
            uint32_t slab0  = (uint32_t)(p0_idx >> JOLT_SLAB_SHIFT);
            uint32_t slab1  = (uint32_t)(p1_idx >> JOLT_SLAB_SHIFT);
            if (slab0 >= num_slabs || slab1 >= num_slabs || col >= x_len) {
                break;
            }
            uint64_t off0 = p0_idx & JOLT_SLAB_MASK;
            uint64_t off1 = p1_idx & JOLT_SLAB_MASK;
            if (slabs[slab0].host_ptr == NULL || slabs[slab1].host_ptr == NULL ||
                off0 >= slabs[slab0].particle_cap || off1 >= slabs[slab1].particle_cap) {
                break;
            }
            jolt_particle_t p0 = slabs[slab0].host_ptr[off0];
            jolt_particle_t p1 = slabs[slab1].host_ptr[off1];

            uint32_t rem   = x_len - col;
            uint32_t lanes = (rem < sp.lanes_per_cell) ? rem : sp.lanes_per_cell;
            uint32_t mode  = 0u, ok = 0u;
            row_sum += jolt_cell_project(p0, p1, x_in + col, lanes, &mode, &ok);
            parity_all &= ok;
            col += lanes;
        }
        y_out[sp.out_row] += row_sum * sp.gate_weight;
    }
    return parity_all;
}

JOLT_HOST_INLINE void jolt_merge_narrow_waist(
    float* y_gpu_hot,
    const float* y_host_deep,
    uint32_t n_rows
) {
    for (uint32_t i = 0u; i < n_rows; ++i) {
        y_gpu_hot[i] += y_host_deep[i];
    }
}
#endif

#endif /* JOLT_PASS_H_FABRIC_H */
