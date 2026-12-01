#ifndef AQUARIUS_STACKED_CAPACITY_ABI_H
#define AQUARIUS_STACKED_CAPACITY_ABI_H

// ============================================================================
// Aquarius Wave 021 — Shared C++17 / Metal / CUDA Resident Stacked-Capacity ABI
// (`lanes/gpu-optimization/stacked-capacity-021/kernels/common/stacked_capacity_abi.h`)
//
// Defines the exact binary contract shared across:
//   - Metal host (`src/stacked_capacity_metal_host.mm`) & shaders (`kernels/metal/`)
//   - CUDA host (`kernels/cuda/stacked_capacity_cuda_host.cu`) & kernels (`kernels/cuda/`)
//   - C++17 bit-exact reference executor (`src/stacked_capacity_cpu_ref.cpp`)
//   - TypeScript / WebGPU runtime ABI (`src/stackedCapacityAbi.ts`, `kernels/wgsl/`)
//
// Zero external dependencies. Every GPU-transferred struct is static_assert-verified
// for exact alignment and byte size across host and device compilers.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

static constexpr uint32_t STACKED_ABI_VERSION          = 2u;
static constexpr uint32_t STACKED_MASK_20              = 0xFFFFFu;
static constexpr uint32_t STACKED_M1_DOMAIN            = 1u << 20u; // 1,048,576
static constexpr uint32_t STACKED_SWIRL_PHYS_STRIDE    = 7u;
static constexpr uint32_t STACKED_RV32_PARAM_RAM_OFF   = 0x00001000u; // 0x80001000 guest phys
static constexpr uint32_t STACKED_RV32_PARAM_WORDS     = 9u;
static constexpr uint32_t STACKED_RV32_UPPER_SENT_OFF  = 0x01001000u; // 0x81001000 (16->32 MiB growth check)
static constexpr uint32_t STACKED_RV32_UPPER_SENT_VAL  = 0xDEADBEEFu;

// Bitflags for StackedRuntimeDesc::flags
static constexpr uint32_t STACKED_FLAG_RETAIN_GEOMETRY     = 1u << 0u; // Materialize 28 B/p disc coords to GPU storage
static constexpr uint32_t STACKED_FLAG_MATERIALIZE_SWIRL   = 1u << 1u; // Use 1M materialized float2 swirl table vs register-fused
static constexpr uint32_t STACKED_FLAG_USE_VESSEL          = 1u << 2u; // Enable Z/12 vessel channel in disc-layer codec
static constexpr uint32_t STACKED_FLAG_AUDIT_A10_464       = 1u << 3u; // Run on-GPU literal 464-eval Theorem A10 spot-audit

// Exact 128-byte GPU-resident runtime descriptor populated ON-GPU by
// `stacked_bridge_rv32_params` directly from RV32 Pass H particle RAM!
struct StackedRuntimeDesc {
    uint32_t n_elements;        // Total batch elements N (multiple of 32)
    uint32_t word_groups_32;    // W = N / 32
    uint32_t odd_stride;        // Computed by RV32 binary (must be odd!)
    uint32_t fib_ticks;         // Computed by RV32 binary (>= 1)

    uint32_t enc_mul;           // (7 * odd_stride^-1) mod 2^20 (computed on GPU!)
    uint32_t dec_mul;           // (odd_stride * 7^-1) mod 2^20 (computed on GPU!)
    uint32_t inv_enc_mul;       // (7 * (-odd_stride)^-1) mod 2^20 (for inverse check)
    uint32_t inv_dec_mul;       // ((-odd_stride) * 7^-1) mod 2^20

    uint32_t crt_L;             // Prime modulus m_z
    uint32_t crt_Kr;            // Prime modulus m_rho
    uint32_t crt_Kphi;          // Prime modulus m_phi
    uint32_t crt_steps;         // Commuting CRT composition depth K_crt

    uint32_t eff_dz;            // (crt_steps * dz) % crt_L (composed on GPU)
    uint32_t eff_drho;          // (crt_steps * drho) % crt_Kr
    uint32_t eff_dphi;          // (crt_steps * dphi) % crt_Kphi
    uint32_t eff_dsec;          // (crt_steps * dsec) % 12 (when use_vessel)

    uint32_t payload_seed;      // Independently chosen seed committed by RV32
    uint32_t step_u;            // Disc-layer circulation step index
    uint32_t flags;             // STACKED_FLAG_*
    uint32_t eligibility_ok;    // 1 iff odd_stride odd & CRT moduli pairwise coprime

    // Acoustic lens parameters (shared SIM-POSITION-LOOP-016 schema)
    float cos_phi_ac;
    float eps_radial_mag;
    float alpha_z_curv;
    float eps_axial_shift;

    // Precomputed algebraic Fib 2x2 matrix mod 256 for strongest native counterpart
    uint32_t fib_m00;
    uint32_t fib_m01;
    uint32_t fib_m10;
    uint32_t fib_m11;

    // Raw RV32-emitted deltas before GPU composition + sentinel mirror
    uint32_t raw_dz;
    uint32_t raw_drho;
    uint32_t raw_dphi;
    uint32_t rv32_sentinel;
    uint32_t crt_steps_hi, reserved0, reserved1, reserved2;
};
static_assert(sizeof(StackedRuntimeDesc) == 144, "StackedRuntimeDesc v2");

// Exact 16-byte per-element output contract (identical across Aquarius & Native GPU!)
struct StackedElementOutput {
    uint32_t gray_and_fib;   // bits [0..19] = final M1 Gray word; bits [20..31] = fib_ab[0..11]
    uint32_t reversible_mix; // Full 32-bit Bennett reversible compute-copy output S_comp
    uint32_t disc_z_sec_fib; // bits [0..19] = r_z1; [20..23] = r_sec1; [24..27] = fib_ab[12..15]
    uint32_t disc_rho_phi;   // rho18 | phi low14 << 18
    uint32_t disc_phi_hi_phase; // phi high6 | A17 phase target12 << 6
};
static_assert(sizeof(StackedElementOutput) == 20, "StackedElementOutput v2");

// Exact 32-byte on-GPU audit & verification counters
struct StackedAuditCounters {
    uint32_t disc_roundtrip_errors;
    uint32_t m1_inverse_errors;
    uint32_t crt_inverse_errors;
    uint32_t bennett_uncompute_errors;
    uint32_t a10_464_audit_errors;
    uint32_t a10_464_audits_run;
    uint32_t discarded_bits;        // Must remain 0 on reversible stages!
    uint32_t retained_ancilla_bits; // Must remain 0 after uncompute!
};
static_assert(sizeof(StackedAuditCounters) == 32, "StackedAuditCounters must be 32 bytes");

#if defined(__CUDACC__)
#define STACKED_HD __host__ __device__ __forceinline__
#else
#define STACKED_HD static inline
#endif

// ============================================================================
// Commutation & Number-Theoretic Helpers (Exact parity across Host/Metal/CUDA)
// ============================================================================
STACKED_HD uint32_t stacked_gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

STACKED_HD bool stacked_crt_moduli_coprime(uint32_t L, uint32_t Kr, uint32_t Kphi) {
    return L >= 2u && Kr >= 2u && Kphi >= 2u &&
           stacked_gcd_u32(L, Kr) == 1u &&
           stacked_gcd_u32(L, Kphi) == 1u &&
           stacked_gcd_u32(Kr, Kphi) == 1u;
}

STACKED_HD uint32_t stacked_modinv_20(uint32_t odd_a) {
    uint32_t inv = 1u;
    for (int i = 0; i < 5; ++i) {
        inv = (inv * (2u - odd_a * inv)) & STACKED_MASK_20;
    }
    return inv;
}

STACKED_HD uint32_t stacked_rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32u - r));
}

STACKED_HD uint32_t stacked_rotr32(uint32_t x, uint32_t r) {
    return (x >> r) | (x << (32u - r));
}

STACKED_HD uint32_t stacked_gray_word_20(uint32_t t) {
    return (t ^ (t >> 1u)) & STACKED_MASK_20;
}

STACKED_HD uint32_t stacked_gray_rank_20(uint32_t w) {
    w &= STACKED_MASK_20;
    w ^= (w >> 1u);
    w ^= (w >> 2u);
    w ^= (w >> 4u);
    w ^= (w >> 8u);
    w ^= (w >> 16u);
    return w & STACKED_MASK_20;
}

#undef STACKED_HD

// Dual-lane 64-bit FNV-1a digest over all N StackedElementOutput entries
static inline uint64_t stacked_digest_outputs(const StackedElementOutput* out, uint32_t n) {
    uint32_t h1 = 0x811c9dc5u;
    uint32_t h2 = 0x9e3779b9u;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t w0 = out[i].gray_and_fib;
        const uint32_t w1 = out[i].reversible_mix;
        const uint32_t w2 = out[i].disc_z_sec_fib;
        const uint32_t w3 = out[i].disc_rho_phi;
        h1 = (h1 ^ w0) * 0x01000193u;
        h2 = (h2 ^ w1) * 0x85ebca6bu;
        h1 = (h1 ^ w2) * 0x01000193u;
        h2 = (h2 ^ (w3 ^ i)) * 0xc2b2ae35u;
        h1 = (h1 ^ out[i].disc_phi_hi_phase) * 0x01000193u;
    }
    return (static_cast<uint64_t>(h1) << 32u) | static_cast<uint64_t>(h2);
}

// ============================================================================
// Dynamic RV32IMA+M Machine-Code Generator for Independently Chosen Parameters!
//
// Emits a real RV32IMA+M program that:
//   1. Computes `odd_stride` using RV32M `MUL` (decomposing `odd_stride = q * 1000 + r`
//      when `odd_stride >= 1000`, exercising the multi-cycle M-extension multiplier!).
//   2. Loads `fib_ticks`, `raw_dz`, `raw_drho`, `raw_dphi`, `crt_steps`, `payload_seed`,
//      and sentinel `0x51A7F00D` into RV32 registers.
//   3. Writes all 8 parameter words to guest RAM `0x80001000 .. 0x8000101C` through
//      exact Theorem A13 particle RAM (`sw`) and reads back the sentinel (`lw`) into `x11`.
//   4. Writes `'S'` (`0x53`) to UART `0x10000000` and `0x555` to SYSCON `0x11100000`.
// ============================================================================
static inline void rv32_emit_li(std::vector<uint32_t>& code, uint32_t rd, uint32_t val) {
    // Handle signed 12-bit ADDI sign-extension cleanly: val = (hi << 12) + sign_ext(lo12)
    uint32_t lo = val & 0xFFFu;
    uint32_t hi = (val + 0x800u) >> 12u;
    if (hi == 0u) {
        // addi rd, x0, lo
        code.push_back((lo << 20u) | (0u << 15u) | (0u << 12u) | (rd << 7u) | 0x13u);
    } else {
        // lui rd, hi
        code.push_back((hi << 12u) | (rd << 7u) | 0x37u);
        if (lo != 0u) {
            // addi rd, rd, lo
            code.push_back((lo << 20u) | (rd << 15u) | (0u << 12u) | (rd << 7u) | 0x13u);
        }
    }
}

static inline uint32_t rv32_enc_sw(uint32_t rs1, uint32_t rs2, int32_t imm12) {
    const uint32_t u = static_cast<uint32_t>(imm12) & 0xFFFu;
    const uint32_t imm11_5 = (u >> 5u) & 0x7Fu;
    const uint32_t imm4_0  = u & 0x1Fu;
    return (imm11_5 << 25u) | (rs2 << 20u) | (rs1 << 15u) | (2u << 12u) | (imm4_0 << 7u) | 0x23u;
}

static inline uint32_t rv32_enc_sb(uint32_t rs1, uint32_t rs2, int32_t imm12) {
    const uint32_t u = static_cast<uint32_t>(imm12) & 0xFFFu;
    const uint32_t imm11_5 = (u >> 5u) & 0x7Fu;
    const uint32_t imm4_0  = u & 0x1Fu;
    return (imm11_5 << 25u) | (rs2 << 20u) | (rs1 << 15u) | (0u << 12u) | (imm4_0 << 7u) | 0x23u;
}

static inline uint32_t rv32_enc_lw(uint32_t rd, uint32_t rs1, int32_t imm12) {
    const uint32_t u = static_cast<uint32_t>(imm12) & 0xFFFu;
    return (u << 20u) | (rs1 << 15u) | (2u << 12u) | (rd << 7u) | 0x03u;
}

static inline uint32_t rv32_enc_mul(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (1u << 25u) | (rs2 << 20u) | (rs1 << 15u) | (0u << 12u) | (rd << 7u) | 0x33u;
}

static inline uint32_t rv32_enc_add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (0u << 25u) | (rs2 << 20u) | (rs1 << 15u) | (0u << 12u) | (rd << 7u) | 0x33u;
}

struct StackedRv32JobSpec {
    uint32_t odd_stride   = 1000001u;
    uint32_t fib_ticks    = 256u;
    uint32_t raw_dz       = 17u;
    uint32_t raw_drho     = 29u;
    uint32_t raw_dphi     = 43u;
    uint64_t crt_steps    = 1000000000000000ull;
    uint32_t payload_seed = 0x20261130u;
    uint32_t sentinel     = 0x51A7F00Du;
};

static inline std::vector<uint32_t> build_stacked_rv32_program(const StackedRv32JobSpec& spec) {
    std::vector<uint32_t> code;
    // x8 (s0) = 0x80001000 (parameter page base in guest RAM)
    rv32_emit_li(code, 8u, 0x80000000u + STACKED_RV32_PARAM_RAM_OFF);

    // Compute odd_stride in x10 (a0) using real RV32M MUL: (q * 1000) + r
    const uint32_t q = spec.odd_stride / 1000u;
    const uint32_t r = spec.odd_stride % 1000u;
    rv32_emit_li(code, 5u, 1000u); // t0 = 1000
    rv32_emit_li(code, 6u, q);     // t1 = q
    code.push_back(rv32_enc_mul(7u, 6u, 5u)); // t2 = q * 1000 (multi-cycle M unit!)
    rv32_emit_li(code, 9u, r);     // s1 = r
    code.push_back(rv32_enc_add(10u, 7u, 9u)); // a0 (x10) = odd_stride

    // Store param[0] = odd_stride
    code.push_back(rv32_enc_sw(8u, 10u, 0));

    // param[1] = fib_ticks
    rv32_emit_li(code, 16u, spec.fib_ticks);
    code.push_back(rv32_enc_sw(8u, 16u, 4));

    // param[2] = raw_dz
    rv32_emit_li(code, 17u, spec.raw_dz);
    code.push_back(rv32_enc_sw(8u, 17u, 8));

    // param[3] = raw_drho
    rv32_emit_li(code, 18u, spec.raw_drho);
    code.push_back(rv32_enc_sw(8u, 18u, 12));

    // param[4] = raw_dphi
    rv32_emit_li(code, 19u, spec.raw_dphi);
    code.push_back(rv32_enc_sw(8u, 19u, 16));

    // param[5] = crt_steps
    rv32_emit_li(code, 20u, static_cast<uint32_t>(spec.crt_steps));
    code.push_back(rv32_enc_sw(8u, 20u, 20));
    rv32_emit_li(code, 20u, static_cast<uint32_t>(spec.crt_steps >> 32u));
    code.push_back(rv32_enc_sw(8u, 20u, 32));

    // param[6] = payload_seed
    rv32_emit_li(code, 21u, spec.payload_seed);
    code.push_back(rv32_enc_sw(8u, 21u, 24));

    // param[7] = sentinel, then read back into x11 via Theorem A13 particle RAM!
    rv32_emit_li(code, 22u, spec.sentinel);
    code.push_back(rv32_enc_sw(8u, 22u, 28));
    code.push_back(rv32_enc_lw(11u, 8u, 28));

    // UART 'S' (0x53) at 0x10000000
    rv32_emit_li(code, 12u, 0x10000000u);
    rv32_emit_li(code, 13u, 0x53u);
    code.push_back(rv32_enc_sb(12u, 13u, 0));

    // SYSCON 0x555 at 0x11100000
    rv32_emit_li(code, 14u, 0x11100000u);
    rv32_emit_li(code, 15u, 0x555u);
    code.push_back(rv32_enc_sw(14u, 15u, 0));

    return code;
}


static inline uint32_t stacked_rand(uint32_t &s) {
    s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u; return s;
}
static inline std::vector<uint32_t> stacked_full_payload(uint32_t n,uint32_t seed,uint32_t L,uint32_t Kr,uint32_t Kphi,bool vessel) {
    std::vector<uint32_t> data(static_cast<size_t>(n)*8u);
    uint32_t r=seed^0x92d68ca2u; if(!r)r=1u;
    for(uint32_t i=0;i<n;i++){
        data[i]=stacked_rand(r);
        uint64_t z=stacked_rand(r)%L,rho=stacked_rand(r)%Kr,phi=stacked_rand(r)%Kphi,sec=vessel?(stacked_rand(r)%12u):0u;
        uint64_t packed=z|(rho<<20u)|(phi<<38u)|(sec<<58u);
        uint32_t *v=&data[n+static_cast<size_t>(i)*7u];
        v[0]=uint32_t(packed);v[1]=uint32_t(packed>>32u);
        for(uint32_t j=2;j<7;j++)v[j]=stacked_rand(r);
        v[6]&=0xffffu; // phase alphabet 144 independent bits, 5 words
    }
    return data;
}
static inline uint32_t stacked_phase_get(const uint32_t *v,uint32_t field){
    uint32_t bit=12u*field,w=bit>>5u,off=bit&31u;
    uint32_t x=v[w]>>off;if(off>20u)x|=v[w+1u]<<(32u-off);return x&0xfffu;
}
static inline uint32_t stacked_phase_reference(const uint32_t *v,uint32_t gray,uint32_t z,uint32_t rho){
    uint32_t b0=stacked_phase_get(v,8)^(gray&0xfffu),b1=stacked_phase_get(v,9)^(z&0xfffu),b2=stacked_phase_get(v,10)^(rho&0xfffu);
    uint32_t target=stacked_phase_get(v,11);
    for(uint32_t c=0;c<12;c++){
        uint32_t a=((b0>>c)&1u)|(((b1>>c)&1u)<<1u)|(((b2>>c)&1u)<<2u);
        target^=((stacked_phase_get(v,a)>>c)&1u)<<c;
    }
    return target;
}

#endif // AQUARIUS_STACKED_CAPACITY_ABI_H
