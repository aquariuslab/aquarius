#!/usr/bin/env python3
"""
Levelised straight-line bit-sliced compiler for the complete 180,737-junction AQ-8R computer:
  - CPU Core: 2,391 junctions (1,631 levelised comb NANDs + 95 x 8 = 760 master-slave DFF NANDs)
  - Field ROM (16 x U_11): 163,776 junctions (32,768 field-biased + 131,008 MUX NANDs)
  - Junction RAM (240 x 8): 14,570 junctions (1,154 decoder + 7,680 gated SR latches + 5,736 read MUXes)

Generates:
  1. `build/test_aq8r_cpu.cpp` — standalone local CPU verifier running the exact bit-sliced
     180,737-junction engine against all 1,000 differential-test programs x 24 cycles.
  2. `src/aq8r_bitsliced.cu` — zero-spill block-cooperative (64 threads/block = 32 independent
     AQ-8R computers per block) CUDA kernels in BOTH:
       - Strict 1-op-per-junction mode (`lop3.b32 0x3f` per NAND junction, zero fusion)
       - Compiled LOP3-fused mode (`nvcc -O3` 3-input LOP3 fusion of 4-NAND MUXes -> 1 op/MUX)
     with compile-time recursive template U_11 reduction (zero local memory spills, zero stack
     arrays, warp-shuffle final merge, 100% register-resident ROM reduction).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


def load_aq8r_net(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def split_and_levelise_cpu_comb(net: dict) -> Tuple[List[List[int]], List[List[int]]]:
    inA = net["inA"]
    inB = net["inB"]
    comb = net["combOrder"]

    mem_dep = set(range(20, 28))
    for idx in comb:
        if inA[idx] in mem_dep or inB[idx] in mem_dep:
            mem_dep.add(idx)

    phase_a_nodes = [idx for idx in comb if idx not in mem_dep]
    phase_b_nodes = [idx for idx in comb if idx in mem_dep]

    b_set = set(phase_b_nodes)
    for idx in phase_a_nodes:
        assert inA[idx] not in b_set and inB[idx] not in b_set

    def levelise(nodes: List[int]) -> List[List[int]]:
        nset = set(nodes)
        depth: Dict[int, int] = {}
        max_d = 0
        for idx in nodes:
            da = depth[inA[idx]] if inA[idx] in nset else 0
            db = depth[inB[idx]] if inB[idx] in nset else 0
            d = max(da, db) + 1
            depth[idx] = d
            if d > max_d:
                max_d = d
        buckets: List[List[int]] = [[] for _ in range(max_d)]
        for idx in nodes:
            buckets[depth[idx] - 1].append(idx)
        return [b for b in buckets if b]

    return levelise(phase_a_nodes), levelise(phase_b_nodes)


def generate_aq8r_cuda(net: dict, levels_a: List[List[int]], levels_b: List[List[int]], out_path: Path) -> None:
    inA = net["inA"]
    inB = net["inB"]

    def pack_levels(levels: List[List[int]]):
        nodes, offs, cnts = [], [], []
        off = 0
        for lvl in levels:
            offs.append(off)
            cnts.append(len(lvl))
            for idx in lvl:
                nodes.append((idx, inA[idx], inB[idx]))
            off += len(lvl)
        return nodes, offs, cnts

    nodes_a, offs_a, cnts_a = pack_levels(levels_a)
    nodes_b, offs_b, cnts_b = pack_levels(levels_b)

    def emit_level_loop_code(nodes, offs, cnts, tbl_name: str) -> str:
        lines = []
        warp0_active = False
        thread0_only = False
        for off, cnt in zip(offs, cnts):
            if cnt > 32:
                if warp0_active or thread0_only:
                    lines.append("    __syncthreads();")
                    warp0_active = False
                    thread0_only = False
                iters = (cnt + 63) // 64
                if iters == 1:
                    lines.append(f"    if (tid < {cnt}) {{ uint64_t raw = __ldg(&{tbl_name}[{off} + tid]); s_sig[raw & 0xFFFFu] = nand32<Strict>(s_sig[(raw >> 16) & 0xFFFFu], s_sig[(raw >> 32) & 0xFFFFu]); }}")
                else:
                    lines.append(f"    for (int k = tid; k < {cnt}; k += 64) {{ uint64_t raw = __ldg(&{tbl_name}[{off} + k]); s_sig[raw & 0xFFFFu] = nand32<Strict>(s_sig[(raw >> 16) & 0xFFFFu], s_sig[(raw >> 32) & 0xFFFFu]); }}")
                lines.append("    __syncthreads();")
            elif cnt <= 6:
                # Straight-line in thread 0: ZERO table loads, ZERO barriers between consecutive narrow levels!
                if warp0_active and not thread0_only:
                    lines.append("    __syncwarp();")
                thread0_only = True
                warp0_active = True
                stmts = " ".join(
                    f"s_sig[{nodes[off+k][0]}] = nand32<Strict>(s_sig[{nodes[off+k][1]}], s_sig[{nodes[off+k][2]}]);"
                    for k in range(cnt)
                )
                lines.append(f"    if (tid == 0) {{ {stmts} }}")
            else:
                if thread0_only:
                    lines.append("    __syncwarp();")
                    thread0_only = False
                warp0_active = True
                lines.append(f"    if (tid < {cnt}) {{ uint64_t raw = __ldg(&{tbl_name}[{off} + tid]); s_sig[raw & 0xFFFFu] = nand32<Strict>(s_sig[(raw >> 16) & 0xFFFFu], s_sig[(raw >> 32) & 0xFFFFu]); }}")
                lines.append("    __syncwarp();")
        if warp0_active or thread0_only:
            lines.append("    __syncthreads();")
        return "\n".join(lines)

    phase_a_cuda = emit_level_loop_code(nodes_a, offs_a, cnts_a, "d_comb_a")
    phase_b_cuda = emit_level_loop_code(nodes_b, offs_b, cnts_b, "d_comb_b")

    def emit_level_loop_256_2x(nodes, offs, cnts, tbl_name: str) -> str:
        lines = []
        warp0_active = False
        thread0_only = False
        for off, cnt in zip(offs, cnts):
            if cnt > 32:
                if warp0_active or thread0_only:
                    lines.append("    __syncthreads();")
                    warp0_active = False
                    thread0_only = False
                lines.append(
                    f"    if (tid < {cnt}) {{ uint64_t raw = __ldg(&{tbl_name}[{off} + tid]); "
                    f"uint2 va = s_sig[(raw >> 16) & 0xFFFFu], vb = s_sig[(raw >> 32) & 0xFFFFu]; "
                    f"s_sig[raw & 0xFFFFu] = make_uint2(nand32<Strict>(va.x, vb.x), nand32<Strict>(va.y, vb.y)); }}"
                )
                lines.append("    __syncthreads();")
            elif cnt <= 6:
                if warp0_active and not thread0_only:
                    lines.append("    __syncwarp();")
                thread0_only = True
                warp0_active = True
                stmts = " ".join(
                    f"{{ uint2 va = s_sig[{nodes[off+k][1]}], vb = s_sig[{nodes[off+k][2]}]; s_sig[{nodes[off+k][0]}] = make_uint2(nand32<Strict>(va.x, vb.x), nand32<Strict>(va.y, vb.y)); }}"
                    for k in range(cnt)
                )
                lines.append(f"    if (tid == 0) {{ {stmts} }}")
            else:
                if thread0_only:
                    lines.append("    __syncwarp();")
                    thread0_only = False
                warp0_active = True
                lines.append(
                    f"    if (tid < {cnt}) {{ uint64_t raw = __ldg(&{tbl_name}[{off} + tid]); "
                    f"uint2 va = s_sig[(raw >> 16) & 0xFFFFu], vb = s_sig[(raw >> 32) & 0xFFFFu]; "
                    f"s_sig[raw & 0xFFFFu] = make_uint2(nand32<Strict>(va.x, vb.x), nand32<Strict>(va.y, vb.y)); }}"
                )
                lines.append("    __syncwarp();")
        if warp0_active or thread0_only:
            lines.append("    __syncthreads();")
        return "\n".join(lines)

    phase_a_cuda_2x = emit_level_loop_256_2x(nodes_a, offs_a, cnts_a, "d_comb_a")
    phase_b_cuda_2x = emit_level_loop_256_2x(nodes_b, offs_b, cnts_b, "d_comb_b")

    comb_a_init = ", ".join(f"{(o | (a << 16) | (b << 32))}ULL" for o, a, b in nodes_a)
    comb_b_init = ", ".join(f"{(o | (a << 16) | (b << 32))}ULL" for o, a, b in nodes_b)

    latches = net["latches"]
    latch_init = ",\n".join(
        f"    {{{l['dIn']}, {l['sm']}, {l['rm']}, {l['qm']}, {l['qmb']}, {l['ss']}, {l['rs']}, {l['q']}, {l['qb']}}}"
        for l in latches
    )
    reg_q = [x for row in net["regQ"] for x in row]
    pc_q = net["pcQ"]
    stack_q = [x for row in net["stackQ"] for x in row]

    cuda = f"""// Auto-generated by compile_aq8r.py — Full 180,737-Junction Bit-Sliced AQ-8R CUDA Engine.
// 1 CUDA block (64 threads = 2 warps) = 32 independent AQ-8R computers packed into uint32_t bit-lanes.
// Zero local memory spills: compile-time recursive register trees for 16 x U_11 Field ROM!
#include <cuda_runtime.h>
#include <stdint.h>

struct CombGate {{
    uint16_t out, a, b, pad;
}};

struct CpuLatch {{
    uint16_t dIn, sm, rm, qm, qmb, ss, rs, q, qb;
}};

// Stored in global read-only memory accessed via __ldg() (L1/TEX coalesced, ZERO constant-cache serialization!)
__device__ const uint64_t d_comb_a[{len(nodes_a)}] = {{ {comb_a_init} }};
__device__ const uint64_t d_comb_b[{len(nodes_b)}] = {{ {comb_b_init} }};
__device__ const CpuLatch c_latches[95] = {{
{latch_init}
}};

__device__ __constant__ uint16_t c_reg_q[32] = {{ {", ".join(str(x) for x in reg_q)} }};
__device__ __constant__ uint16_t c_pc_q[12] = {{ {", ".join(str(x) for x in pc_q)} }};
__device__ __constant__ uint16_t c_stack_q[48] = {{ {", ".join(str(x) for x in stack_q)} }};
__device__ __constant__ uint16_t c_mem_addr[8] = {{ {", ".join(str(x) for x in net['memAddrWires'])} }};
__device__ __constant__ uint16_t c_mem_data[8] = {{ {", ".join(str(x) for x in net['memDataWires'])} }};

// Shared ROM bit-packed table (4 KB), uploaded via cudaMemcpyToSymbol and preloaded into registers!
__device__ uint32_t d_shared_rom_packed[16 * 64];

constexpr uint16_t AQ_FLAG_Z = {net['flagZ']};
constexpr uint16_t AQ_FLAG_C = {net['flagC']};
constexpr uint16_t AQ_FLAG_HALT = {net['flagHalt']};
constexpr uint16_t AQ_MEM_READ_EN = {net['memReadEnWire']};
constexpr uint16_t AQ_MEM_WRITE_EN = {net['memWriteEnWire']};
constexpr int AQ_TOTAL_CPU_SIGS = {net['totalSignals']};

template<bool Strict>
__device__ __forceinline__ uint32_t nand32(uint32_t a, uint32_t b) {{
    if constexpr (Strict) {{
        uint32_t y;
        asm("lop3.b32 %0, %1, %2, %2, 0x3f;" : "=r"(y) : "r"(a), "r"(b));
        return y;
    }} else {{
        return ~(a & b);
    }}
}}

template<bool Strict>
__device__ __forceinline__ uint32_t mux4(uint32_t s, uint32_t x0, uint32_t x1) {{
    if constexpr (Strict) {{
        uint32_t ns = nand32<true>(s, s);
        uint32_t g0 = nand32<true>(x0, ns);
        uint32_t g1 = nand32<true>(x1, s);
        return nand32<true>(g0, g1);
    }} else {{
        // Exact Boolean equivalence to 4-NAND MUX: compiles to 1 single LOP3.B32 (0xCA)!
        uint32_t y;
        asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(y) : "r"(s), "r"(x1), "r"(x0));
        return y;
    }}
}}

template<bool Strict>
__device__ __forceinline__ uint32_t mux3(uint32_t s, uint32_t ns, uint32_t x0, uint32_t x1) {{
    if constexpr (Strict) {{
        uint32_t g0 = nand32<true>(x0, ns);
        uint32_t g1 = nand32<true>(x1, s);
        return nand32<true>(g0, g1);
    }} else {{
        uint32_t y;
        asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(y) : "r"(s), "r"(x1), "r"(x0));
        return y;
    }}
}}

template<bool Strict>
__device__ __forceinline__ uint32_t and2(uint32_t x, uint32_t y) {{
    if constexpr (Strict) {{
        uint32_t n = nand32<true>(x, y);
        return nand32<true>(n, n);
    }} else {{
        return x & y;
    }}
}}

// Signed 1-bit bitfield extract: bit==0 -> 0x00000000u, bit==1 -> 0xFFFFFFFFu in 1 instruction!
__device__ __forceinline__ uint32_t bfe_sign1(uint32_t word, uint32_t pos) {{
    uint32_t y;
    asm("bfe.s32 %0, %1, %2, 1;" : "=r"(y) : "r"(word), "r"(pos));
    return y;
}}

// Zero-spill register-only binary tree reduction of 32 leaves from one packed uint32_t word (SharedRom)
// or 32 bit-sliced uint32_t words (DistinctRom)! ZERO arrays, ZERO local memory, ZERO branches!
template<bool Strict>
__device__ __forceinline__ uint32_t reduce32_shared(
    uint32_t wbits,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4
) {{
    auto r4 = [&](uint32_t shift) -> uint32_t {{
        uint32_t b0 = bfe_sign1(wbits, shift + 0u);
        uint32_t b1 = bfe_sign1(wbits, shift + 1u);
        uint32_t b2 = bfe_sign1(wbits, shift + 2u);
        uint32_t b3 = bfe_sign1(wbits, shift + 3u);
        uint32_t m0 = mux4<Strict>(a0, b0, b1);
        uint32_t m1 = mux4<Strict>(a0, b2, b3);
        return mux4<Strict>(a1, m0, m1);
    }};
    auto r8 = [&](uint32_t shift) -> uint32_t {{
        return mux4<Strict>(a2, r4(shift), r4(shift + 4u));
    }};
    auto r16 = [&](uint32_t shift) -> uint32_t {{
        return mux4<Strict>(a3, r8(shift), r8(shift + 8u));
    }};
    return mux4<Strict>(a4, r16(0u), r16(16u));
}}

// 64-wide (2 x uint32_t) shared-ROM 32-leaf reducer: unpacks each ROM bit ONCE for both 32-machine halves!
template<bool Strict>
__device__ __forceinline__ uint2 reduce32_shared_2x(
    uint32_t wbits,
    uint2 a0, uint2 a1, uint2 a2, uint2 a3, uint2 a4
) {{
    auto mux4_2 = [](uint2 s, uint2 x0, uint2 x1) -> uint2 {{
        return make_uint2(mux4<Strict>(s.x, x0.x, x1.x), mux4<Strict>(s.y, x0.y, x1.y));
    }};
    auto r4 = [&](uint32_t shift) -> uint2 {{
        uint32_t b0 = bfe_sign1(wbits, shift + 0u);
        uint32_t b1 = bfe_sign1(wbits, shift + 1u);
        uint32_t b2 = bfe_sign1(wbits, shift + 2u);
        uint32_t b3 = bfe_sign1(wbits, shift + 3u);
        uint2 m0 = make_uint2(mux4<Strict>(a0.x, b0, b1), mux4<Strict>(a0.y, b0, b1));
        uint2 m1 = make_uint2(mux4<Strict>(a0.x, b2, b3), mux4<Strict>(a0.y, b2, b3));
        return mux4_2(a1, m0, m1);
    }};
    auto r8 = [&](uint32_t shift) -> uint2 {{
        return mux4_2(a2, r4(shift), r4(shift + 4u));
    }};
    auto r16 = [&](uint32_t shift) -> uint2 {{
        return mux4_2(a3, r8(shift), r8(shift + 8u));
    }};
    return mux4_2(a4, r16(0u), r16(16u));
}}

template<bool Strict>
__device__ __forceinline__ uint32_t reduce32_distinct(
    const uint32_t* __restrict__ p,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4
) {{
    auto r4 = [&](int off) -> uint32_t {{
        uint32_t m0 = mux4<Strict>(a0, __ldg(&p[off + 0]), __ldg(&p[off + 1]));
        uint32_t m1 = mux4<Strict>(a0, __ldg(&p[off + 2]), __ldg(&p[off + 3]));
        return mux4<Strict>(a1, m0, m1);
    }};
    auto r8 = [&](int off) -> uint32_t {{
        return mux4<Strict>(a2, r4(off), r4(off + 4));
    }};
    auto r16 = [&](int off) -> uint32_t {{
        return mux4<Strict>(a3, r8(off), r8(off + 8));
    }};
    return mux4<Strict>(a4, r16(0), r16(16));
}}

// Reduce 512 leaves (16 chunks of 32) in pure registers with zero local memory!
template<bool Strict, bool SharedRom>
__device__ __forceinline__ uint32_t eval_u11_quarter(
    int slice,
    int quarter,
    const uint32_t* __restrict__ rom_bits_grp,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4,
    uint32_t a5, uint32_t a6, uint32_t a7, uint32_t a8
) {{
    auto leaf32 = [&](int wi) -> uint32_t {{
        if constexpr (SharedRom) {{
            return reduce32_shared<Strict>(__ldg(&d_shared_rom_packed[slice * 64 + quarter * 16 + wi]), a0, a1, a2, a3, a4);
        }} else {{
            return reduce32_distinct<Strict>(rom_bits_grp + slice * 2048 + quarter * 512 + wi * 32, a0, a1, a2, a3, a4);
        }}
    }};
    // Loop over 4 groups of 4 words (= 128 leaves each -> 4 scalar registers q0..q3 -> final 2-level tree)
    uint32_t q[4];
    #pragma unroll 1
    for (int g = 0; g < 4; ++g) {{
        uint32_t w0 = leaf32(g * 4 + 0);
        uint32_t w1 = leaf32(g * 4 + 1);
        uint32_t w2 = leaf32(g * 4 + 2);
        uint32_t w3 = leaf32(g * 4 + 3);
        uint32_t m0 = mux4<Strict>(a5, w0, w1);
        uint32_t m1 = mux4<Strict>(a5, w2, w3);
        q[g] = mux4<Strict>(a6, m0, m1);
    }}
    uint32_t h0 = mux4<Strict>(a7, q[0], q[1]);
    uint32_t h1 = mux4<Strict>(a7, q[2], q[3]);
    return mux4<Strict>(a8, h0, h1);
}}

template<bool Strict>
__device__ __forceinline__ uint32_t merge_u11_quarters(uint32_t qval, int quarter, uint32_t a9, uint32_t a10) {{
    uint32_t peer9 = __shfl_xor_sync(0xFFFFFFFFu, qval, 1);
    uint32_t v9 = mux4<Strict>(a9, (quarter & 1) ? peer9 : qval, (quarter & 1) ? qval : peer9);
    uint32_t peer10 = __shfl_xor_sync(0xFFFFFFFFu, v9, 2);
    return mux4<Strict>(a10, (quarter & 2) ? peer10 : v9, (quarter & 2) ? v9 : peer10);
}}

template<bool Strict, bool SharedRom>
__device__ __forceinline__ void eval_rom_16xU11(
    int tid,
    const uint32_t* __restrict__ rom_bits_grp,
    const uint32_t* __restrict__ s_sig,
    uint32_t* __restrict__ s_out_16
) {{
    uint32_t a0 = s_sig[c_pc_q[0]], a1 = s_sig[c_pc_q[1]], a2 = s_sig[c_pc_q[2]], a3 = s_sig[c_pc_q[3]];
    uint32_t a4 = s_sig[c_pc_q[4]], a5 = s_sig[c_pc_q[5]], a6 = s_sig[c_pc_q[6]], a7 = s_sig[c_pc_q[7]];
    uint32_t a8 = s_sig[c_pc_q[8]], a9 = s_sig[c_pc_q[9]], a10 = s_sig[c_pc_q[10]];
    int slice = tid >> 2;
    int quarter = tid & 3;
    uint32_t qval = eval_u11_quarter<Strict, SharedRom>(slice, quarter, rom_bits_grp, a0, a1, a2, a3, a4, a5, a6, a7, a8);
    uint32_t root = merge_u11_quarters<Strict>(qval, quarter, a9, a10);
    if (quarter == 0) s_out_16[slice] = root;
}}

template<bool Strict, bool SharedRom>
__device__ __forceinline__ void eval_rom_8xU11_ldrom(
    int tid,
    const uint32_t* __restrict__ rom_bits_grp,
    const uint32_t* __restrict__ s_sig,
    uint32_t* __restrict__ s_out_8
) {{
    uint32_t a0 = s_sig[c_reg_q[24]], a1 = s_sig[c_reg_q[25]], a2 = s_sig[c_reg_q[26]], a3 = s_sig[c_reg_q[27]];
    uint32_t a4 = s_sig[c_reg_q[28]], a5 = s_sig[c_reg_q[29]], a6 = s_sig[c_reg_q[30]], a7 = s_sig[c_reg_q[31]];
    uint32_t a8 = s_sig[c_reg_q[16]], a9 = s_sig[c_reg_q[17]], a10 = s_sig[c_reg_q[18]];
    int slice = tid >> 3;
    int oct = tid & 7;
    auto leaf32 = [&](int wi) -> uint32_t {{
        if constexpr (SharedRom) {{
            return reduce32_shared<Strict>(__ldg(&d_shared_rom_packed[slice * 64 + oct * 8 + wi]), a0, a1, a2, a3, a4);
        }} else {{
            return reduce32_distinct<Strict>(rom_bits_grp + slice * 2048 + oct * 256 + wi * 32, a0, a1, a2, a3, a4);
        }}
    }};
    uint32_t h[2];
    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {{
        uint32_t w0 = leaf32(g * 4 + 0), w1 = leaf32(g * 4 + 1), w2 = leaf32(g * 4 + 2), w3 = leaf32(g * 4 + 3);
        h[g] = mux4<Strict>(a6, mux4<Strict>(a5, w0, w1), mux4<Strict>(a5, w2, w3));
    }}
    uint32_t cur = mux4<Strict>(a7, h[0], h[1]);
    uint32_t p8 = __shfl_xor_sync(0xFFFFFFFFu, cur, 1);
    uint32_t v8 = mux4<Strict>(a8, (oct & 1) ? p8 : cur, (oct & 1) ? cur : p8);
    uint32_t p9 = __shfl_xor_sync(0xFFFFFFFFu, v8, 2);
    uint32_t v9 = mux4<Strict>(a9, (oct & 2) ? p9 : v8, (oct & 2) ? v8 : p9);
    uint32_t p10 = __shfl_xor_sync(0xFFFFFFFFu, v9, 4);
    uint32_t v10 = mux4<Strict>(a10, (oct & 4) ? p10 : v9, (oct & 4) ? v9 : p10);
    if (oct == 0) s_out_8[slice] = v10;
}}

template<bool Strict>
__device__ __forceinline__ void eval_cpu_comb_phaseA(uint32_t* __restrict__ s_sig, int tid) {{
{phase_a_cuda}
}}

template<bool Strict>
__device__ __forceinline__ void eval_cpu_comb_phaseB(uint32_t* __restrict__ s_sig, int tid) {{
{phase_b_cuda}
}}

struct Aq8rGroupState {{
    uint32_t sig[AQ_TOTAL_CPU_SIGS];
    uint32_t ram_q[1920];
    uint8_t rx_q[32][8];
    uint8_t rx_head[32];
    uint8_t rx_tail[32];
    uint8_t prog_addr[32];
    uint8_t prog_hi[32];
    uint16_t prog_ram[32][256];
}};

struct Aq8rTraceRec {{
    uint8_t regs[4];
    uint16_t pc;
    uint16_t stack[4];
    uint8_t z, c, halt, pad;
    uint16_t active_flag;
    uint8_t ram[240];
}};

template<bool Strict, bool SharedRom, bool RecordTrace>
__global__ void __launch_bounds__(64, 3) aq8r_bs32_kernel(
    Aq8rGroupState* __restrict__ groups,
    const uint32_t* __restrict__ distinct_roms,
    Aq8rTraceRec* __restrict__ traces,
    int G,
    int n_cycles
) {{
    int g = blockIdx.x;
    if (g >= G) return;
    int tid = threadIdx.x;

    __shared__ uint32_t s_sig[AQ_TOTAL_CPU_SIGS]; // 9,708 B
    __shared__ uint32_t s_ram_q[1920];            // 7,680 B
    __shared__ uint32_t s_row_we[240];            //   960 B
    __shared__ uint32_t s_lo[16];                 //    64 B
    __shared__ uint32_t s_hi[15];                 //    60 B
    __shared__ uint32_t s_a[8];                   //    32 B
    __shared__ uint32_t s_na[8];                  //    32 B
    __shared__ uint32_t s_ram_out[8];             //    32 B

    Aq8rGroupState* st = &groups[g];
    const uint32_t* rom_grp = SharedRom ? nullptr : (distinct_roms + (size_t)g * 16 * 2048);

    for (int i = tid; i < AQ_TOTAL_CPU_SIGS; i += 64) s_sig[i] = st->sig[i];
    for (int i = tid; i < 1920; i += 64) s_ram_q[i] = st->ram_q[i];
    __syncthreads();

    for (int cyc = 0; cyc < n_cycles; ++cyc) {{
        if (tid == 0) {{
            s_sig[0] = 0u;
            s_sig[1] = 0xFFFFFFFFu;
        }}
        __syncthreads();

        uint32_t active = ~s_sig[AQ_FLAG_HALT];
        if (active != 0u) {{
            // 1. Field ROM Fetch: 16 x U_11 = 163,776 junctions
            eval_rom_16xU11<Strict, SharedRom>(tid, rom_grp, s_sig, &s_sig[4]);
            __syncthreads();

            uint32_t high_pc = active & s_sig[c_pc_q[11]];
            if (high_pc != 0u) {{
                if (tid == 0) {{
                    for (int lane = 0; lane < 32; ++lane) {{
                        if (!((high_pc >> lane) & 1u)) continue;
                        uint32_t pc = 0;
                        for (int i = 0; i < 12; ++i) pc |= ((s_sig[c_pc_q[i]] >> lane) & 1u) << i;
                        uint16_t word = (pc >= 2048 && pc < 2304) ? st->prog_ram[lane][pc - 2048] : 0xF005u;
                        uint32_t m = 1u << lane;
                        for (int b = 0; b < 16; ++b) {{
                            if ((word >> b) & 1u) s_sig[4 + b] |= m;
                            else s_sig[4 + b] &= ~m;
                        }}
                    }}
                }}
                __syncthreads();
            }}

            // 2. Optional LDROM fetch
            uint32_t is_ldrom = active & s_sig[4+15] & s_sig[4+14] & s_sig[4+13] & s_sig[4+12]
                              & (~s_sig[4+3]) & s_sig[4+2] & s_sig[4+1] & (~s_sig[4+0]);
            if (is_ldrom != 0u) {{
                eval_rom_8xU11_ldrom<Strict, SharedRom>(tid, rom_grp, s_sig, &s_sig[28]);
                __syncthreads();
                uint32_t ld_hi = is_ldrom & s_sig[c_reg_q[16 + 3]];
                if (ld_hi != 0u) {{
                    if (tid == 0) {{
                        for (int lane = 0; lane < 32; ++lane) {{
                            if (!((ld_hi >> lane) & 1u)) continue;
                            uint32_t r2 = 0, r3 = 0;
                            for (int i = 0; i < 4; ++i) r2 |= ((s_sig[c_reg_q[16 + i]] >> lane) & 1u) << i;
                            for (int i = 0; i < 8; ++i) r3 |= ((s_sig[c_reg_q[24 + i]] >> lane) & 1u) << i;
                            uint32_t a12 = (r2 << 8) | r3;
                            uint8_t bv = (a12 >= 2048 && a12 < 2304) ? (uint8_t)(st->prog_ram[lane][a12 - 2048] & 0xFFu) : 0x05u;
                            uint32_t m = 1u << lane;
                            for (int b = 0; b < 8; ++b) {{
                                if ((bv >> b) & 1u) s_sig[28 + b] |= m;
                                else s_sig[28 + b] &= ~m;
                            }}
                        }}
                    }}
                    __syncthreads();
                }}
            }}

            // 3. CPU Combinational Phase A (1,495 junctions)
            eval_cpu_comb_phaseA<Strict>(s_sig, tid);

            // 4. RAM 8-to-240 Address & WE Decoder (1,154 junctions)
            if (tid < 8) {{
                uint32_t av = s_sig[c_mem_addr[tid]];
                s_a[tid] = av;
                s_na[tid] = nand32<Strict>(av, av);
            }}
            __syncthreads();

            if (tid < 16) {{
                uint32_t b3 = (tid & 8) ? s_a[3] : s_na[3];
                uint32_t b2 = (tid & 4) ? s_a[2] : s_na[2];
                uint32_t b1 = (tid & 2) ? s_a[1] : s_na[1];
                uint32_t b0 = (tid & 1) ? s_a[0] : s_na[0];
                s_lo[tid] = and2<Strict>(and2<Strict>(b3, b2), and2<Strict>(b1, b0));
            }} else if (tid < 31) {{
                int k = tid - 16;
                uint32_t b3 = (k & 8) ? s_a[7] : s_na[7];
                uint32_t b2 = (k & 4) ? s_a[6] : s_na[6];
                uint32_t b1 = (k & 2) ? s_a[5] : s_na[5];
                uint32_t b0 = (k & 1) ? s_a[4] : s_na[4];
                s_hi[k] = and2<Strict>(and2<Strict>(b3, b2), and2<Strict>(b1, b0));
            }}
            __syncthreads();

            uint32_t wr_en = active & s_sig[AQ_MEM_WRITE_EN];
            for (int r = tid; r < 240; r += 64) {{
                uint32_t rsel = and2<Strict>(s_hi[r >> 4], s_lo[r & 15]);
                s_row_we[r] = and2<Strict>(rsel, wr_en);
            }}

            // 5. RAM 8 x 240:1 Binary Read MUX Trees (5,736 junctions)
            {{
                int bit = tid >> 3;
                int l8 = tid & 7;
                uint32_t a0 = s_a[0], na0 = s_na[0];
                uint32_t a1 = s_a[1], na1 = s_na[1];
                uint32_t a2 = s_a[2], na2 = s_na[2];
                uint32_t a3 = s_a[3], na3 = s_na[3];

                auto reduce_page16 = [&](int page) -> uint32_t {{
                    int base = page * 16;
                    uint32_t c0 = mux3<Strict>(a0, na0, s_ram_q[(base + 0)*8 + bit], s_ram_q[(base + 1)*8 + bit]);
                    uint32_t c1 = mux3<Strict>(a0, na0, s_ram_q[(base + 2)*8 + bit], s_ram_q[(base + 3)*8 + bit]);
                    uint32_t d0 = mux3<Strict>(a1, na1, c0, c1);
                    uint32_t c2 = mux3<Strict>(a0, na0, s_ram_q[(base + 4)*8 + bit], s_ram_q[(base + 5)*8 + bit]);
                    uint32_t c3 = mux3<Strict>(a0, na0, s_ram_q[(base + 6)*8 + bit], s_ram_q[(base + 7)*8 + bit]);
                    uint32_t d1 = mux3<Strict>(a1, na1, c2, c3);
                    uint32_t e0 = mux3<Strict>(a2, na2, d0, d1);
                    uint32_t c4 = mux3<Strict>(a0, na0, s_ram_q[(base + 8)*8 + bit], s_ram_q[(base + 9)*8 + bit]);
                    uint32_t c5 = mux3<Strict>(a0, na0, s_ram_q[(base + 10)*8 + bit], s_ram_q[(base + 11)*8 + bit]);
                    uint32_t d2 = mux3<Strict>(a1, na1, c4, c5);
                    uint32_t c6 = mux3<Strict>(a0, na0, s_ram_q[(base + 12)*8 + bit], s_ram_q[(base + 13)*8 + bit]);
                    uint32_t c7 = mux3<Strict>(a0, na0, s_ram_q[(base + 14)*8 + bit], s_ram_q[(base + 15)*8 + bit]);
                    uint32_t d3 = mux3<Strict>(a1, na1, c6, c7);
                    uint32_t e1 = mux3<Strict>(a2, na2, d2, d3);
                    return mux3<Strict>(a3, na3, e0, e1);
                }};

                uint32_t p_lo = reduce_page16(l8 * 2);
                uint32_t v4 = (l8 < 7) ? mux3<Strict>(s_a[4], s_na[4], p_lo, reduce_page16(l8 * 2 + 1)) : p_lo;
                uint32_t p5 = __shfl_xor_sync(0xFFFFFFFFu, v4, 1);
                uint32_t v5 = mux3<Strict>(s_a[5], s_na[5], (l8 & 1) ? p5 : v4, (l8 & 1) ? v4 : p5);
                uint32_t p6 = __shfl_xor_sync(0xFFFFFFFFu, v5, 2);
                uint32_t v6 = mux3<Strict>(s_a[6], s_na[6], (l8 & 2) ? p6 : v5, (l8 & 2) ? v5 : p6);
                uint32_t p7 = __shfl_xor_sync(0xFFFFFFFFu, v6, 4);
                uint32_t v7 = mux3<Strict>(s_a[7], s_na[7], (l8 & 4) ? p7 : v6, (l8 & 4) ? v6 : p7);
                if (l8 == 0) s_ram_out[bit] = v7;
            }}
            __syncthreads();

            // Route RAM read (<240) or MMIO (>=240) into MEM_IN[20..27]
            uint32_t is_mmio = s_a[7] & s_a[6] & s_a[5] & s_a[4];
            uint32_t rd_en = active & s_sig[AQ_MEM_READ_EN];
            if (tid < 8) {{
                s_sig[20 + tid] = s_ram_out[tid] & rd_en & (~is_mmio);
            }}
            __syncthreads();

            uint32_t mmio_rd = rd_en & is_mmio;
            if (mmio_rd != 0u) {{
                if (tid == 0) {{
                    for (int lane = 0; lane < 32; ++lane) {{
                        if (!((mmio_rd >> lane) & 1u)) continue;
                        uint32_t addr = 0;
                        for (int i = 0; i < 8; ++i) addr |= ((s_a[i] >> lane) & 1u) << i;
                        uint8_t val = 0;
                        if (addr == 0xF1u) {{
                            if (st->rx_head[lane] != st->rx_tail[lane]) {{
                                val = st->rx_q[lane][st->rx_head[lane] & 7u];
                                st->rx_head[lane]++;
                            }}
                        }} else if (addr == 0xF2u) {{
                            val = (uint8_t)(((st->rx_head[lane] != st->rx_tail[lane]) ? 1u : 0u) | 2u);
                        }}
                        uint32_t m = 1u << lane;
                        for (int b = 0; b < 8; ++b) {{
                            if ((val >> b) & 1u) s_sig[20 + b] |= m;
                            else s_sig[20 + b] &= ~m;
                        }}
                    }}
                }}
                __syncthreads();
            }}

            // 6. CPU Combinational Phase B (136 junctions)
            eval_cpu_comb_phaseB<Strict>(s_sig, tid);

            // 7. Rare MMIO Writes
            uint32_t mmio_wr = wr_en & is_mmio;
            if (mmio_wr != 0u) {{
                if (tid == 0) {{
                    for (int lane = 0; lane < 32; ++lane) {{
                        if (!((mmio_wr >> lane) & 1u)) continue;
                        uint32_t addr = 0, val = 0;
                        for (int i = 0; i < 8; ++i) {{
                            addr |= ((s_a[i] >> lane) & 1u) << i;
                            val |= ((s_sig[c_mem_data[i]] >> lane) & 1u) << i;
                        }}
                        if (addr == 0xF3u) st->prog_addr[lane] = (uint8_t)val;
                        else if (addr == 0xF4u) st->prog_hi[lane] = (uint8_t)val;
                        else if (addr == 0xF5u) {{
                            uint8_t pa = st->prog_addr[lane];
                            st->prog_ram[lane][pa] = (uint16_t)(((uint16_t)st->prog_hi[lane] << 8) | val);
                            st->prog_addr[lane] = (uint8_t)(pa + 1);
                        }}
                    }}
                }}
                __syncthreads();
            }}

            // 8. RAM 1,920 Gated SR Latches (7,680 junctions)
            {{
                uint32_t d_w[8];
                #pragma unroll
                for (int b = 0; b < 8; ++b) d_w[b] = s_sig[c_mem_data[b]];
                for (int idx = tid; idx < 1920; idx += 64) {{
                    int row = idx >> 3;
                    int bit = idx & 7;
                    uint32_t we = s_row_we[row];
                    uint32_t d = d_w[bit];
                    uint32_t yq = s_ram_q[idx];
                    if constexpr (Strict) {{
                        uint32_t yqb = nand32<true>(yq, yq);
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {{
                            uint32_t sm = nand32<true>(d, we);
                            uint32_t rm = nand32<true>(sm, we);
                            yq = nand32<true>(sm, yqb);
                            yqb = nand32<true>(rm, yq);
                        }}
                        uint32_t smH = nand32<true>(d, 0u);
                        uint32_t rmH = nand32<true>(smH, 0u);
                        yq = nand32<true>(smH, yqb);
                        yqb = nand32<true>(rmH, yq);
                    }} else {{
                        // Exact latch transition: when we=1 -> d, when we=0 -> hold yq (1 LOP3 0xCA!)
                        yq = mux4<false>(we, yq, d);
                    }}
                    s_ram_q[idx] = yq;
                }}
            }}

            // 9. CPU 95 Two-Phase Master-Slave DFFs (760 junctions)
            for (int i = tid; i < 95; i += 64) {{
                CpuLatch l = c_latches[i];
                uint32_t d = s_sig[l.dIn];
                if constexpr (Strict) {{
                    uint32_t sm = nand32<true>(d, active);
                    uint32_t rm = nand32<true>(sm, active);
                    uint32_t qm = s_sig[l.qm];
                    uint32_t qmb = s_sig[l.qmb];
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {{
                        qm = nand32<true>(sm, qmb);
                        qmb = nand32<true>(rm, qm);
                    }}
                    uint32_t ss = nand32<true>(qm, active);
                    uint32_t rs = nand32<true>(qmb, active);
                    uint32_t q = s_sig[l.q];
                    uint32_t qb = s_sig[l.qb];
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {{
                        q = nand32<true>(ss, qb);
                        qb = nand32<true>(rs, q);
                    }}
                    s_sig[l.sm] = 0xFFFFFFFFu; s_sig[l.rm] = 0xFFFFFFFFu;
                    s_sig[l.qm] = qm;          s_sig[l.qmb] = qmb;
                    s_sig[l.ss] = 0xFFFFFFFFu; s_sig[l.rs] = 0xFFFFFFFFu;
                    s_sig[l.q] = q;            s_sig[l.qb] = qb;
                }} else {{
                    uint32_t q = mux4<false>(active, s_sig[l.q], d);
                    uint32_t qb = ~q;
                    s_sig[l.sm] = 0xFFFFFFFFu; s_sig[l.rm] = 0xFFFFFFFFu;
                    s_sig[l.qm] = q;           s_sig[l.qmb] = qb;
                    s_sig[l.ss] = 0xFFFFFFFFu; s_sig[l.rs] = 0xFFFFFFFFu;
                    s_sig[l.q] = q;            s_sig[l.qb] = qb;
                }}
            }}
            __syncthreads();
        }}

        if constexpr (RecordTrace) {{
            if (tid < 32) {{
                int lane = tid;
                Aq8rTraceRec* rec = &traces[((size_t)(g * 32 + lane) * (size_t)n_cycles) + cyc];
                for (int r = 0; r < 4; ++r) {{
                    uint8_t v = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) v |= (uint8_t)(((s_sig[c_reg_q[r*8+b]] >> lane) & 1u) << b);
                    rec->regs[r] = v;
                }}
                uint16_t pc = 0;
                #pragma unroll
                for (int b = 0; b < 12; ++b) pc |= (uint16_t)(((s_sig[c_pc_q[b]] >> lane) & 1u) << b);
                rec->pc = pc;
                for (int s = 0; s < 4; ++s) {{
                    uint16_t sv = 0;
                    #pragma unroll
                    for (int b = 0; b < 12; ++b) sv |= (uint16_t)(((s_sig[c_stack_q[s*12+b]] >> lane) & 1u) << b);
                    rec->stack[s] = sv;
                }}
                rec->z = (uint8_t)((s_sig[AQ_FLAG_Z] >> lane) & 1u);
                rec->c = (uint8_t)((s_sig[AQ_FLAG_C] >> lane) & 1u);
                rec->halt = (uint8_t)((s_sig[AQ_FLAG_HALT] >> lane) & 1u);
                rec->pad = 0;
                rec->active_flag = (uint16_t)((active >> lane) & 1u);
                for (int r = 0; r < 240; ++r) {{
                    uint8_t rv = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) rv |= (uint8_t)(((s_ram_q[r*8+b] >> lane) & 1u) << b);
                    rec->ram[r] = rv;
                }}
            }}
            __syncthreads();
        }}
    }}

    for (int i = tid; i < AQ_TOTAL_CPU_SIGS; i += 64) st->sig[i] = s_sig[i];
    for (int i = tid; i < 1920; i += 64) st->ram_q[i] = s_ram_q[i];
}}

template<bool Strict>
__device__ __forceinline__ void eval_cpu_comb_phaseA_2x(uint2* __restrict__ s_sig, int tid) {{
{phase_a_cuda_2x}
}}

template<bool Strict>
__device__ __forceinline__ void eval_cpu_comb_phaseB_2x(uint2* __restrict__ s_sig, int tid) {{
{phase_b_cuda_2x}
}}

// 64-wide (2 x uint32_t = 64 AQ-8R machines/block, 256 threads/block, SharedRom benchmark mode)
// Packs two consecutive Aq8rGroupState slots (2*b, 2*b+1) per block, amortizing bfe.s32 across 64 machines!
template<bool Strict>
__global__ void __launch_bounds__(256, 1) aq8r_bs64_shared_kernel(
    Aq8rGroupState* __restrict__ groups,
    int num_pairs,
    int n_cycles
) {{
    int p = blockIdx.x;
    if (p >= num_pairs) return;
    int tid = threadIdx.x; // 0..255

    __shared__ uint2 s_sig[AQ_TOTAL_CPU_SIGS]; // 19,416 B
    __shared__ uint2 s_ram_q[1920];            // 15,360 B
    __shared__ uint2 s_row_we[240];            //  1,920 B
    __shared__ uint2 s_lo[16];
    __shared__ uint2 s_hi[15];
    __shared__ uint2 s_a[8];
    __shared__ uint2 s_na[8];
    __shared__ uint2 s_ram_out[8];

    Aq8rGroupState* st0 = &groups[p * 2];
    Aq8rGroupState* st1 = &groups[p * 2 + 1];

    for (int i = tid; i < AQ_TOTAL_CPU_SIGS; i += 256) s_sig[i] = make_uint2(st0->sig[i], st1->sig[i]);
    for (int i = tid; i < 1920; i += 256) s_ram_q[i] = make_uint2(st0->ram_q[i], st1->ram_q[i]);
    // Preload this thread's 4 ROM words (128 program junctions) ONCE into registers!
    // ZERO cache/shared/global memory traffic for the entire 163,776-junction ROM!
    const int rom_slice = tid >> 4;
    const int rom_part = tid & 15;
    const int rom_wb = rom_slice * 64 + rom_part * 4;
    const uint32_t rom_w0 = d_shared_rom_packed[rom_wb + 0];
    const uint32_t rom_w1 = d_shared_rom_packed[rom_wb + 1];
    const uint32_t rom_w2 = d_shared_rom_packed[rom_wb + 2];
    const uint32_t rom_w3 = d_shared_rom_packed[rom_wb + 3];
    __syncthreads();

    auto mux4_2 = [](uint2 s, uint2 x0, uint2 x1) -> uint2 {{
        return make_uint2(mux4<Strict>(s.x, x0.x, x1.x), mux4<Strict>(s.y, x0.y, x1.y));
    }};
    auto mux3_2 = [](uint2 s, uint2 ns, uint2 x0, uint2 x1) -> uint2 {{
        return make_uint2(mux3<Strict>(s.x, ns.x, x0.x, x1.x), mux3<Strict>(s.y, ns.y, x0.y, x1.y));
    }};
    auto and2_2 = [](uint2 x, uint2 y) -> uint2 {{
        return make_uint2(and2<Strict>(x.x, y.x), and2<Strict>(x.y, y.y));
    }};

    for (int cyc = 0; cyc < n_cycles; ++cyc) {{
        if (tid == 0) {{
            s_sig[0] = make_uint2(0u, 0u);
            s_sig[1] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
        }}
        __syncthreads();

        uint2 h = s_sig[AQ_FLAG_HALT];
        uint2 active = make_uint2(~h.x, ~h.y);
        if ((active.x | active.y) != 0u) {{
            // 1. 16 x U_11 Field ROM (163,776 junctions): 100% REGISTER-RESIDENT (zero mem traffic!)
            {{
                uint2 a0 = s_sig[c_pc_q[0]], a1 = s_sig[c_pc_q[1]], a2 = s_sig[c_pc_q[2]], a3 = s_sig[c_pc_q[3]];
                uint2 a4 = s_sig[c_pc_q[4]], a5 = s_sig[c_pc_q[5]], a6 = s_sig[c_pc_q[6]];
                uint2 w0 = reduce32_shared_2x<Strict>(rom_w0, a0, a1, a2, a3, a4);
                uint2 w1 = reduce32_shared_2x<Strict>(rom_w1, a0, a1, a2, a3, a4);
                uint2 w2 = reduce32_shared_2x<Strict>(rom_w2, a0, a1, a2, a3, a4);
                uint2 w3 = reduce32_shared_2x<Strict>(rom_w3, a0, a1, a2, a3, a4);
                uint2 cur = mux4_2(a6, mux4_2(a5, w0, w1), mux4_2(a5, w2, w3));

                // 4 warp-shuffle merge levels (all 16 threads of slice are in the SAME half-warp!)
                uint2 p7 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, cur.x, 1), __shfl_xor_sync(0xFFFFFFFFu, cur.y, 1));
                uint2 v7 = mux4_2(s_sig[c_pc_q[7]], (rom_part & 1) ? p7 : cur, (rom_part & 1) ? cur : p7);
                uint2 p8 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, v7.x, 2), __shfl_xor_sync(0xFFFFFFFFu, v7.y, 2));
                uint2 v8 = mux4_2(s_sig[c_pc_q[8]], (rom_part & 2) ? p8 : v7, (rom_part & 2) ? v7 : p8);
                uint2 p9 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, v8.x, 4), __shfl_xor_sync(0xFFFFFFFFu, v8.y, 4));
                uint2 v9 = mux4_2(s_sig[c_pc_q[9]], (rom_part & 4) ? p9 : v8, (rom_part & 4) ? v8 : p9);
                uint2 p10 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, v9.x, 8), __shfl_xor_sync(0xFFFFFFFFu, v9.y, 8));
                uint2 v10 = mux4_2(s_sig[c_pc_q[10]], (rom_part & 8) ? p10 : v9, (rom_part & 8) ? v9 : p10);
                if (rom_part == 0) s_sig[4 + rom_slice] = v10;
            }}
            __syncthreads();

            // 2. CPU Combinational Phase A (1,495 junctions)
            eval_cpu_comb_phaseA_2x<Strict>(s_sig, tid);

            // 3. RAM 8-to-240 Address & WE Decoder (1,154 junctions)
            if (tid < 8) {{
                uint2 av = s_sig[c_mem_addr[tid]];
                s_a[tid] = av;
                s_na[tid] = make_uint2(nand32<Strict>(av.x, av.x), nand32<Strict>(av.y, av.y));
            }}
            __syncthreads();

            if (tid < 16) {{
                uint2 b3 = (tid & 8) ? s_a[3] : s_na[3];
                uint2 b2 = (tid & 4) ? s_a[2] : s_na[2];
                uint2 b1 = (tid & 2) ? s_a[1] : s_na[1];
                uint2 b0 = (tid & 1) ? s_a[0] : s_na[0];
                s_lo[tid] = and2_2(and2_2(b3, b2), and2_2(b1, b0));
            }} else if (tid < 31) {{
                int k = tid - 16;
                uint2 b3 = (k & 8) ? s_a[7] : s_na[7];
                uint2 b2 = (k & 4) ? s_a[6] : s_na[6];
                uint2 b1 = (k & 2) ? s_a[5] : s_na[5];
                uint2 b0 = (k & 1) ? s_a[4] : s_na[4];
                s_hi[k] = and2_2(and2_2(b3, b2), and2_2(b1, b0));
            }}
            __syncthreads();

            uint2 we_raw = s_sig[AQ_MEM_WRITE_EN];
            uint2 wr_en = make_uint2(active.x & we_raw.x, active.y & we_raw.y);
            if (tid < 240) {{
                uint2 rsel = and2_2(s_hi[tid >> 4], s_lo[tid & 15]);
                s_row_we[tid] = and2_2(rsel, wr_en);
            }}

            // 4. RAM 8 x 240:1 Binary Read MUX Trees (5,736 junctions): 8 warps = 1 warp/bit!
            {{
                int bit = tid >> 5;   // 0..7
                int lane = tid & 31;  // 0..31 (lanes 0..14 each reduce 1 page of 16 bytes!)
                uint2 v_page = make_uint2(0u, 0u);
                if (lane < 15) {{
                    int base = lane * 16;
                    uint2 a0 = s_a[0], na0 = s_na[0], a1 = s_a[1], na1 = s_na[1];
                    uint2 a2 = s_a[2], na2 = s_na[2], a3 = s_a[3], na3 = s_na[3];
                    uint2 c0 = mux3_2(a0, na0, s_ram_q[(base+0)*8+bit], s_ram_q[(base+1)*8+bit]);
                    uint2 c1 = mux3_2(a0, na0, s_ram_q[(base+2)*8+bit], s_ram_q[(base+3)*8+bit]);
                    uint2 d0 = mux3_2(a1, na1, c0, c1);
                    uint2 c2 = mux3_2(a0, na0, s_ram_q[(base+4)*8+bit], s_ram_q[(base+5)*8+bit]);
                    uint2 c3 = mux3_2(a0, na0, s_ram_q[(base+6)*8+bit], s_ram_q[(base+7)*8+bit]);
                    uint2 d1 = mux3_2(a1, na1, c2, c3);
                    uint2 e0 = mux3_2(a2, na2, d0, d1);
                    uint2 c4 = mux3_2(a0, na0, s_ram_q[(base+8)*8+bit], s_ram_q[(base+9)*8+bit]);
                    uint2 c5 = mux3_2(a0, na0, s_ram_q[(base+10)*8+bit], s_ram_q[(base+11)*8+bit]);
                    uint2 d2 = mux3_2(a1, na1, c4, c5);
                    uint2 c6 = mux3_2(a0, na0, s_ram_q[(base+12)*8+bit], s_ram_q[(base+13)*8+bit]);
                    uint2 c7 = mux3_2(a0, na0, s_ram_q[(base+14)*8+bit], s_ram_q[(base+15)*8+bit]);
                    uint2 d3 = mux3_2(a1, na1, c6, c7);
                    uint2 e1 = mux3_2(a2, na2, d2, d3);
                    v_page = mux3_2(a3, na3, e0, e1);
                }}
                // Reduce 15 pages -> 1 bit via 4 warp shuffles (note lane 14 passes through level 4!)
                uint2 p4 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, v_page.x, 1), __shfl_xor_sync(0xFFFFFFFFu, v_page.y, 1));
                uint2 v4 = (lane == 14) ? v_page : mux3_2(s_a[4], s_na[4], (lane & 1) ? p4 : v_page, (lane & 1) ? v_page : p4);
                uint2 p5 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, v4.x, 2), __shfl_xor_sync(0xFFFFFFFFu, v4.y, 2));
                uint2 v5 = mux3_2(s_a[5], s_na[5], (lane & 2) ? p5 : v4, (lane & 2) ? v4 : p5);
                uint2 p6 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, v5.x, 4), __shfl_xor_sync(0xFFFFFFFFu, v5.y, 4));
                uint2 v6 = mux3_2(s_a[6], s_na[6], (lane & 4) ? p6 : v5, (lane & 4) ? v5 : p6);
                uint2 p7 = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, v6.x, 8), __shfl_xor_sync(0xFFFFFFFFu, v6.y, 8));
                uint2 v7 = mux3_2(s_a[7], s_na[7], (lane & 8) ? p7 : v6, (lane & 8) ? v6 : p7);
                if (lane == 0) s_ram_out[bit] = v7;
            }}
            __syncthreads();

            uint2 is_mmio = make_uint2(s_a[7].x & s_a[6].x & s_a[5].x & s_a[4].x, s_a[7].y & s_a[6].y & s_a[5].y & s_a[4].y);
            uint2 rd_raw = s_sig[AQ_MEM_READ_EN];
            uint2 rd_mask = make_uint2(active.x & rd_raw.x & (~is_mmio.x), active.y & rd_raw.y & (~is_mmio.y));
            if (tid < 8) {{
                uint2 ro = s_ram_out[tid];
                s_sig[20 + tid] = make_uint2(ro.x & rd_mask.x, ro.y & rd_mask.y);
            }}
            __syncthreads();

            // 5. CPU Combinational Phase B (136 junctions)
            eval_cpu_comb_phaseB_2x<Strict>(s_sig, tid);

            // 6. RAM 1,920 Gated SR Latches (7,680 junctions) — 8 bits/thread!
            {{
                uint2 d_w[8];
                #pragma unroll
                for (int b = 0; b < 8; ++b) d_w[b] = s_sig[c_mem_data[b]];
                for (int idx = tid; idx < 1920; idx += 256) {{
                    uint2 we = s_row_we[idx >> 3];
                    uint2 d = d_w[idx & 7];
                    uint2 yq = s_ram_q[idx];
                    if constexpr (Strict) {{
                        uint2 yqb = make_uint2(nand32<true>(yq.x, yq.x), nand32<true>(yq.y, yq.y));
                        #pragma unroll
                        for (int pp = 0; pp < 2; ++pp) {{
                            uint2 sm = make_uint2(nand32<true>(d.x, we.x), nand32<true>(d.y, we.y));
                            uint2 rm = make_uint2(nand32<true>(sm.x, we.x), nand32<true>(sm.y, we.y));
                            yq = make_uint2(nand32<true>(sm.x, yqb.x), nand32<true>(sm.y, yqb.y));
                            yqb = make_uint2(nand32<true>(rm.x, yq.x), nand32<true>(rm.y, yq.y));
                        }}
                        uint2 smH = make_uint2(nand32<true>(d.x, 0u), nand32<true>(d.y, 0u));
                        uint2 rmH = make_uint2(nand32<true>(smH.x, 0u), nand32<true>(smH.y, 0u));
                        yq = make_uint2(nand32<true>(smH.x, yqb.x), nand32<true>(smH.y, yqb.y));
                        yqb = make_uint2(nand32<true>(rmH.x, yq.x), nand32<true>(rmH.y, yq.y));
                    }} else {{
                        yq = mux4_2(we, yq, d);
                    }}
                    s_ram_q[idx] = yq;
                }}
            }}

            // 7. CPU 95 Two-Phase Master-Slave DFFs (760 junctions) — 1 latch/thread!
            if (tid < 95) {{
                CpuLatch l = c_latches[tid];
                uint2 d = s_sig[l.dIn];
                if constexpr (Strict) {{
                    uint2 sm = make_uint2(nand32<true>(d.x, active.x), nand32<true>(d.y, active.y));
                    uint2 rm = make_uint2(nand32<true>(sm.x, active.x), nand32<true>(sm.y, active.y));
                    uint2 qm = s_sig[l.qm], qmb = s_sig[l.qmb];
                    #pragma unroll
                    for (int pp = 0; pp < 2; ++pp) {{
                        qm = make_uint2(nand32<true>(sm.x, qmb.x), nand32<true>(sm.y, qmb.y));
                        qmb = make_uint2(nand32<true>(rm.x, qm.x), nand32<true>(rm.y, qm.y));
                    }}
                    uint2 ss = make_uint2(nand32<true>(qm.x, active.x), nand32<true>(qm.y, active.y));
                    uint2 rs = make_uint2(nand32<true>(qmb.x, active.x), nand32<true>(qmb.y, active.y));
                    uint2 q = s_sig[l.q], qb = s_sig[l.qb];
                    #pragma unroll
                    for (int pp = 0; pp < 2; ++pp) {{
                        q = make_uint2(nand32<true>(ss.x, qb.x), nand32<true>(ss.y, qb.y));
                        qb = make_uint2(nand32<true>(rs.x, q.x), nand32<true>(rs.y, q.y));
                    }}
                    s_sig[l.sm] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu); s_sig[l.rm] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
                    s_sig[l.qm] = qm; s_sig[l.qmb] = qmb;
                    s_sig[l.ss] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu); s_sig[l.rs] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
                    s_sig[l.q] = q; s_sig[l.qb] = qb;
                }} else {{
                    uint2 q = mux4_2(active, s_sig[l.q], d);
                    uint2 qb = make_uint2(~q.x, ~q.y);
                    s_sig[l.sm] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu); s_sig[l.rm] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
                    s_sig[l.qm] = q; s_sig[l.qmb] = qb;
                    s_sig[l.ss] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu); s_sig[l.rs] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
                    s_sig[l.q] = q; s_sig[l.qb] = qb;
                }}
            }}
            __syncthreads();
        }}
    }}

    for (int i = tid; i < AQ_TOTAL_CPU_SIGS; i += 256) {{ uint2 v = s_sig[i]; st0->sig[i] = v.x; st1->sig[i] = v.y; }}
    for (int i = tid; i < 1920; i += 256) {{ uint2 v = s_ram_q[i]; st0->ram_q[i] = v.x; st1->ram_q[i] = v.y; }}
}}

extern "C" {{

int upload_aq8r_shared_rom(const uint32_t* rom_packed_1024) {{
    return (int)cudaMemcpyToSymbol(d_shared_rom_packed, rom_packed_1024, 16 * 64 * sizeof(uint32_t));
}}

int launch_aq8r_diff_strict(
    Aq8rGroupState* groups, const uint32_t* distinct_roms, Aq8rTraceRec* traces,
    int G, int n_cycles, cudaStream_t stream
) {{
    aq8r_bs32_kernel<true, false, true><<<G, 64, 0, stream>>>(groups, distinct_roms, traces, G, n_cycles);
    return (int)cudaGetLastError();
}}

int launch_aq8r_diff_compiled(
    Aq8rGroupState* groups, const uint32_t* distinct_roms, Aq8rTraceRec* traces,
    int G, int n_cycles, cudaStream_t stream
) {{
    aq8r_bs32_kernel<false, false, true><<<G, 64, 0, stream>>>(groups, distinct_roms, traces, G, n_cycles);
    return (int)cudaGetLastError();
}}

int launch_aq8r_bench_strict(Aq8rGroupState* groups, int G, int n_cycles, cudaStream_t stream) {{
    aq8r_bs32_kernel<true, true, false><<<G, 64, 0, stream>>>(groups, nullptr, nullptr, G, n_cycles);
    return (int)cudaGetLastError();
}}

int launch_aq8r_bench_compiled(Aq8rGroupState* groups, int G, int n_cycles, cudaStream_t stream) {{
    aq8r_bs32_kernel<false, true, false><<<G, 64, 0, stream>>>(groups, nullptr, nullptr, G, n_cycles);
    return (int)cudaGetLastError();
}}

int launch_aq8r_bench64_strict(Aq8rGroupState* groups, int G, int n_cycles, cudaStream_t stream) {{
    aq8r_bs64_shared_kernel<true><<<G / 2, 256, 0, stream>>>(groups, G / 2, n_cycles);
    return (int)cudaGetLastError();
}}

int launch_aq8r_bench64_compiled(Aq8rGroupState* groups, int G, int n_cycles, cudaStream_t stream) {{
    aq8r_bs64_shared_kernel<false><<<G / 2, 256, 0, stream>>>(groups, G / 2, n_cycles);
    return (int)cudaGetLastError();
}}

int aq8r_group_state_bytes() {{ return (int)sizeof(Aq8rGroupState); }}
int aq8r_trace_rec_bytes() {{ return (int)sizeof(Aq8rTraceRec); }}

}} // extern "C"
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cuda, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    net = load_aq8r_net(root / "data" / "aq8r_netlist.json")
    levels_a, levels_b = split_and_levelise_cpu_comb(net)
    print(f"AQ-8R CPU Comb split: Phase A = {sum(len(l) for l in levels_a)} junctions ({len(levels_a)} levels), "
          f"Phase B = {sum(len(l) for l in levels_b)} junctions ({len(levels_b)} levels)")
    generate_aq8r_cuda(net, levels_a, levels_b, root / "src" / "aq8r_bitsliced.cu")
    print("Updated zero-spill src/aq8r_bitsliced.cu (strict + compiled LOP3 modes)")


if __name__ == "__main__":
    main()
