#ifndef AQUARIUS_RECOVERED_FIB200_LUT3_EXTRACTED_H
#define AQUARIUS_RECOVERED_FIB200_LUT3_EXTRACTED_H

// ============================================================================
// Recovered Historical LUT-3 & Matched Native Bit-Sliced Fibonacci Primitives
//
// Source provenance:
//   - ~/Projects/aquarius-engine-opt/src/compile_fib.py (lines 237-460, 592-653)
//   - ~/Projects/aquarius-engine-opt/src/fib_bitsliced.cu (lines 6445-6494, 6776-6809)
//   - ~/Projects/aquarius-engine-opt/REPORT.md §1 (1.11x-1.14x vs matched native
//     on 1x/2x NVIDIA Tesla T4; 16 LOP3.B32 ops/word/tick vs 464 literal A10 NANDs)
//
// Exact synthesized 16-op LUT-3 sequence from the 200-junction Theorem A10
// Fibonacci netlist (`data/fib_netlist.json`), verified bit-exact over all
// 65,536 (A, B) in (Z/256Z)^2 states:
//   1.  sum0 = LOP3<0x3c>(a0, b0, b0)   // a0 ^ b0
//   2.  c0   = LOP3<0x3c>(a1, b1, b1)   // a1 ^ b1
//   3.  sum1 = LOP3<0x6a>(a0, b0, c0)   // (a0 & b0) ^ c0
//   4.  c1   = LOP3<0xc0>(a0, b0, b0)   // a0 & b0
//   5.  c2   = LOP3<0xe8>(a1, b1, c1)   // MAJ3(a1, b1, c1)
//   6.  sum2 = LOP3<0x96>(a2, b2, c2)   // a2 ^ b2 ^ c2
//   7.  c3   = LOP3<0xe8>(a2, b2, c2)   // MAJ3(a2, b2, c2)
//   8.  sum3 = LOP3<0x96>(a3, b3, c3)   // a3 ^ b3 ^ c3
//   9.  c4   = LOP3<0xe8>(a3, b3, c3)   // MAJ3(a3, b3, c3)
//   10. sum4 = LOP3<0x96>(a4, b4, c4)   // a4 ^ b4 ^ c4
//   11. c5   = LOP3<0xe8>(a4, b4, c4)   // MAJ3(a4, b4, c4)
//   12. sum5 = LOP3<0x96>(a5, b5, c5)   // a5 ^ b5 ^ c5
//   13. c6   = LOP3<0xe8>(a5, b5, c5)   // MAJ3(a5, b5, c5)
//   14. sum6 = LOP3<0x96>(a6, b6, c6)   // a6 ^ b6 ^ c6
//   15. c7   = LOP3<0xe8>(a6, b6, c6)   // MAJ3(a6, b6, c6)
//   16. sum7 = LOP3<0x96>(a7, b7, c7)   // a7 ^ b7 ^ c7
//
// Plus exact algebraic 2x2 matrix exponentiation mod 256 (Pisano period 384)
// for the strongest native GPU counterpart (no artificially forced sequential
// native baseline!).
// ============================================================================

#include <cstdint>

#if defined(__CUDACC__)
#define AQ_HD __host__ __device__ __forceinline__
#else
#define AQ_HD static inline
#endif

// Exact LOP3 truth-table evaluator (uses hardware PTX lop3.b32 on SM >= 50 CUDA!)
template<int IMM>
AQ_HD uint32_t aq_lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t y;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(y) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return y;
#else
    if constexpr (IMM == 0x3c) return a ^ b;
    if constexpr (IMM == 0xc0) return a & b;
    if constexpr (IMM == 0x6a) return (a & b) ^ c;
    if constexpr (IMM == 0x96) return a ^ b ^ c;
    if constexpr (IMM == 0xe8) return (a & b) | (c & (a | b));
    uint32_t res = 0u;
    const uint32_t na = ~a, nb = ~b, nc = ~c;
    if constexpr (IMM & 0x01) res |= (na & nb & nc);
    if constexpr (IMM & 0x02) res |= (na & nb &  c);
    if constexpr (IMM & 0x04) res |= (na &  b & nc);
    if constexpr (IMM & 0x08) res |= (na &  b &  c);
    if constexpr (IMM & 0x10) res |= ( a & nb & nc);
    if constexpr (IMM & 0x20) res |= ( a & nb &  c);
    if constexpr (IMM & 0x40) res |= ( a &  b & nc);
    if constexpr (IMM & 0x80) res |= ( a &  b &  c);
    return res;
#endif
}

// One tick of recovered 16-op LUT-3 bit-sliced Fib200 across 32 parallel machines
AQ_HD void aq_fib200_lut3_tick32(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7,
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3,
    uint32_t& b4, uint32_t& b5, uint32_t& b6, uint32_t& b7
) {
    const uint32_t sum0 = aq_lop3_b32<0x3c>(a0, b0, b0);
    const uint32_t c0   = aq_lop3_b32<0x3c>(a1, b1, b1);
    const uint32_t sum1 = aq_lop3_b32<0x6a>(a0, b0, c0);
    const uint32_t c1   = aq_lop3_b32<0xc0>(a0, b0, b0);
    const uint32_t c2   = aq_lop3_b32<0xe8>(a1, b1, c1);
    const uint32_t sum2 = aq_lop3_b32<0x96>(a2, b2, c2);
    const uint32_t c3   = aq_lop3_b32<0xe8>(a2, b2, c2);
    const uint32_t sum3 = aq_lop3_b32<0x96>(a3, b3, c3);
    const uint32_t c4   = aq_lop3_b32<0xe8>(a3, b3, c3);
    const uint32_t sum4 = aq_lop3_b32<0x96>(a4, b4, c4);
    const uint32_t c5   = aq_lop3_b32<0xe8>(a4, b4, c4);
    const uint32_t sum5 = aq_lop3_b32<0x96>(a5, b5, c5);
    const uint32_t c6   = aq_lop3_b32<0xe8>(a5, b5, c5);
    const uint32_t sum6 = aq_lop3_b32<0x96>(a6, b6, c6);
    const uint32_t c7   = aq_lop3_b32<0xe8>(a6, b6, c6);
    const uint32_t sum7 = aq_lop3_b32<0x96>(a7, b7, c7);

    a0 = b0; b0 = sum0;
    a1 = b1; b1 = sum1;
    a2 = b2; b2 = sum2;
    a3 = b3; b3 = sum3;
    a4 = b4; b4 = sum4;
    a5 = b5; b5 = sum5;
    a6 = b6; b6 = sum6;
    a7 = b7; b7 = sum7;
}

// One tick of recovered matched-width native 8-bit ripple-carry adder (32 parallel machines)
AQ_HD void aq_fib_native_ripple_tick32(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7,
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3,
    uint32_t& b4, uint32_t& b5, uint32_t& b6, uint32_t& b7
) {
    const uint32_t s0 = a0 ^ b0; const uint32_t c1 = a0 & b0;
    const uint32_t x1 = a1 ^ b1; const uint32_t s1 = x1 ^ c1; const uint32_t c2 = (a1 & b1) | (c1 & x1);
    const uint32_t x2 = a2 ^ b2; const uint32_t s2 = x2 ^ c2; const uint32_t c3 = (a2 & b2) | (c2 & x2);
    const uint32_t x3 = a3 ^ b3; const uint32_t s3 = x3 ^ c3; const uint32_t c4 = (a3 & b3) | (c3 & x3);
    const uint32_t x4 = a4 ^ b4; const uint32_t s4 = x4 ^ c4; const uint32_t c5 = (a4 & b4) | (c4 & x4);
    const uint32_t x5 = a5 ^ b5; const uint32_t s5 = x5 ^ c5; const uint32_t c6 = (a5 & b5) | (c5 & x5);
    const uint32_t x6 = a6 ^ b6; const uint32_t s6 = x6 ^ c6; const uint32_t c7 = (a6 & b6) | (c6 & x6);
    const uint32_t s7 = a7 ^ b7 ^ c7;
    a0 = b0; b0 = s0;
    a1 = b1; b1 = s1;
    a2 = b2; b2 = s2;
    a3 = b3; b3 = s3;
    a4 = b4; b4 = s4;
    a5 = b5; b5 = s5;
    a6 = b6; b6 = s6;
    a7 = b7; b7 = s7;
}

// Strongest algebraic O(log ticks) native Fibonacci advance mod 256:
//   [A_t, B_t]^T = [[0, 1], [1, 1]]^t * [A_0, B_0]^T (mod 256), Pisano period pi(256) = 384.
struct FibMat2Mod256 {
    uint32_t m00, m01, m10, m11;
};

AQ_HD FibMat2Mod256 aq_fib_mat_pow_mod256(uint32_t ticks) {
    uint32_t e = ticks % 384u;
    FibMat2Mod256 res{1u, 0u, 0u, 1u};
    FibMat2Mod256 base{0u, 1u, 1u, 1u};
    while (e > 0u) {
        if (e & 1u) {
            FibMat2Mod256 nxt{
                (res.m00 * base.m00 + res.m01 * base.m10) & 0xFFu,
                (res.m00 * base.m01 + res.m01 * base.m11) & 0xFFu,
                (res.m10 * base.m00 + res.m11 * base.m10) & 0xFFu,
                (res.m10 * base.m01 + res.m11 * base.m11) & 0xFFu
            };
            res = nxt;
        }
        FibMat2Mod256 sq{
            (base.m00 * base.m00 + base.m01 * base.m10) & 0xFFu,
            (base.m00 * base.m01 + base.m01 * base.m11) & 0xFFu,
            (base.m10 * base.m00 + base.m11 * base.m10) & 0xFFu,
            (base.m10 * base.m01 + base.m11 * base.m11) & 0xFFu
        };
        base = sq;
        e >>= 1u;
    }
    return res;
}

AQ_HD uint32_t aq_fib_algebraic_advance_u16(uint32_t a0, uint32_t b0, FibMat2Mod256 m) {
    const uint32_t af = (m.m00 * a0 + m.m01 * b0) & 0xFFu;
    const uint32_t bf = (m.m10 * a0 + m.m11 * b0) & 0xFFu;
    return af | (bf << 8u);
}

#undef AQ_HD

#endif // AQUARIUS_RECOVERED_FIB200_LUT3_EXTRACTED_H
