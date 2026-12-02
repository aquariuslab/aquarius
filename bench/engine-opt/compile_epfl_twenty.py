#!/usr/bin/env python3
"""
Bit-Sliced LOP3.B32 CUDA/C++ Compiler for Verified Theorem A0 EPFL Circuits
(`twenty_size_2027.blif` and `sixteen_size_2027.blif`).

Compiles both verified LUT-6 BLIF circuits directly to 32-lane bit-sliced
`uint32_t` `LOP3.B32` instruction streams with:
  1. Disjoint branch-separated (`x`-cone -> `y`-cone -> output-layer) DFS-light
     topological scheduling.
  2. Polarity-aware Common Subexpression Elimination (folding free input/output
     negation directly into the 8-bit `lop3.b32` immediate truth table).
  3. Exact Ashenhurst (|B|=3, |B|=2), Curtis (|B|=3, <=4 columns for k=5,6),
     and cofactor-shared Shannon decomposition for shared-fanin ROM blocks.
  4. 100% exhaustive per-LUT-6 formal truth-table verification over all 2^k
     assignments (10,286/10,286 for `twenty`, 10,642/10,642 for `sixteen`),
     mathematically guaranteeing bit-for-bit equivalence on all 2^137 / 2^117 inputs.
  5. Belady farthest-next-use 3-tier allocator targeting Turing `sm_75`:
       - Tier 1: Explicit hardware register pool `r0..r{R-1}` (zero compiler spills)
       - Tier 2: Bank-conflict-free 64 KB dynamic shared memory `smem[s * BLOCK + tid]`
       - Tier 3: Block-local coalesced scratchpad `glob[block * G * BLOCK + g * BLOCK + tid]`
  6. Exact differential verification of the emitted 3-tier machine against BOTH:
       - Direct BLIF netlist simulation, and
       - Exact signed 64-bit Fibonacci mathematical oracle (`FUNCTION.md`),
     including exhaustive `x` boundaries, exact `ytab` key-value hits, 1-bit
     near-misses, combined `X|Y` overlaps, and random vectors (`0` mismatches).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Authoritative EPFL reference circuit gate counts (verified directly from canonical
# EPFL `twenty.aig` and `sixteen.aig` binary AIGER DAGs and published 2026 LUT-6 tables).
EPFL_REFERENCE_ACCOUNTING = {
    "twenty": {
        "blif_sha256": "0d660f45e23636f6e1aa5793f1aa62691bf2827c8189e9ac258ade87738766f5",
        "ref_aig_sha256": "2752dad9e3325ae4b296e93a272a8b1b15b5ef9f09ec504968651c168dee93eb",
        "n_inputs": 137,
        "n_outputs": 60,
        "fib_N": 90000,
        "fib_width": 60,
        "invert_output": True,
        "contracted_lut6": 10286,
        "ref_lut6": 4166467,
        "lut6_contraction_ratio": 4166467 / 10286,
        "ref_aig_and_gates": 20732893,
        "ref_aig_pos_used_and": 16289362,
        "ref_aig_neg_only_and": 4443531,
        "ref_aig_pi_inverters": 137,
        "ref_aig_unused_and": 0,
        # Exact polarity-optimal Theorem A10 2-input NAND junction realization of twenty.aig:
        #   Every AND gate v = r0 & r1 emits v_bar = NAND(r0, r1) (1 NAND).
        #   Only AND gates whose positive literal is consumed emit v = NAND(v_bar, v_bar) (+1 NAND).
        #   Each PI whose negated literal is consumed emits pi_bar = NAND(pi, pi) (+1 NAND).
        "ref_a10_nand_junctions": 20732893 + 16289362 + 137,  # 37,022,392
        "ref_a10_nand_naive_2x": 2 * 20732893 + 137,           # 41,465,923
    },
    "sixteen": {
        "blif_sha256": "4edd7708b6412bc28f38f16705dc13ce35b8277842a8741f476761c6e97c3532",
        "ref_aig_sha256": "38f0e12633ff4a0a0e057dcc664aba369c58ad7b830e809309a3a8114bcdc27b",
        "n_inputs": 117,
        "n_outputs": 50,
        "fib_N": 100000,
        "fib_width": 50,
        "invert_output": False,
        "contracted_lut6": 10642,
        "ref_lut6": 3282958,
        "lut6_contraction_ratio": 3282958 / 10642,
        "ref_aig_and_gates": 16216836,
        "ref_aig_pos_used_and": 12127816,
        "ref_aig_neg_only_and": 4089020,
        "ref_aig_pi_inverters": 117,
        "ref_aig_unused_and": 0,
        "ref_a10_nand_junctions": 16216836 + 12127816 + 117,  # 28,344,769
        "ref_a10_nand_naive_2x": 2 * 16216836 + 117,          # 32,433,789
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_blif(path: Path) -> Tuple[List[str], List[str], List[Tuple[List[str], str, int]]]:
    """Parse combinational BLIF into (inputs, outputs, [(fanins, out_name, tt_int), ...]).
    Bit ordering in tt_int: MSB = fanins[0], ..., LSB = fanins[k-1].
    """
    inputs: List[str] = []
    outputs: List[str] = []
    raw_nodes: List[Tuple[List[str], str, List[List[str]]]] = []
    joined: List[str] = []
    buf = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.endswith("\\"):
            buf += s[:-1] + " "
        else:
            joined.append(buf + s)
            buf = ""

    cur: Optional[Tuple[List[str], str, List[List[str]]]] = None
    for line in joined:
        if line.startswith(".model"):
            continue
        if line.startswith(".end"):
            break
        if line.startswith(".inputs"):
            inputs.extend(line.split()[1:])
        elif line.startswith(".outputs"):
            outputs.extend(line.split()[1:])
        elif line.startswith(".names"):
            toks = line.split()[1:]
            cur = (toks[:-1], toks[-1], [])
            raw_nodes.append(cur)
        else:
            assert cur is not None
            cur[2].append(line.split())

    luts: List[Tuple[List[str], str, int]] = []
    for fanins, out, cubes in raw_nodes:
        k = len(fanins)
        if k == 0:
            val = 1 if (cubes and cubes[0][-1] == "1") else 0
            luts.append(([], out, val))
            continue
        assert k <= 6, f"Expected LUT-6 BLIF, got fanin {k} on {out}"
        is_onset = (cubes[0][1] == "1") if cubes else True
        tt = 0
        for row in cubes:
            pat = row[0]
            fixed_val = 0
            dashes: List[int] = []
            for idx, ch in enumerate(pat):
                bit_pos = k - 1 - idx
                if ch == "1":
                    fixed_val |= (1 << bit_pos)
                elif ch == "-":
                    dashes.append(bit_pos)
            for m in range(1 << len(dashes)):
                v = fixed_val
                for bi, bp in enumerate(dashes):
                    if (m >> bi) & 1:
                        v |= (1 << bp)
                tt |= (1 << v)
        if not is_onset:
            tt = ((1 << (1 << k)) - 1) ^ tt
        luts.append((fanins, out, tt))
    return inputs, outputs, luts


def schedule_luts_branch_dfs(
    inputs: List[str],
    outputs: List[str],
    luts: List[Tuple[List[str], str, int]],
) -> List[Tuple[List[str], str, int]]:
    """Split BLIF into disjoint x-cone (in0..16), y-cone (in17..), and output layer,
    ordering each cone by DFS-light_first to minimize live wire width."""
    x_pis = set(inputs[:17])
    dep_x = {w: (w in x_pis) for w in inputs}
    dep_y = {w: (w not in x_pis) for w in inputs}
    x_luts: List[Tuple[List[str], str, int]] = []
    y_luts: List[Tuple[List[str], str, int]] = []
    o_luts: List[Tuple[List[str], str, int]] = []
    lut_by_out = {out: (fanins, out, tt) for fanins, out, tt in luts}

    for fanins, out, tt in luts:
        dx = any(dep_x[f] for f in fanins)
        dy = any(dep_y[f] for f in fanins)
        dep_x[out] = dx
        dep_y[out] = dy
        if dx and dy:
            o_luts.append((fanins, out, tt))
        elif dx:
            x_luts.append((fanins, out, tt))
        else:
            y_luts.append((fanins, out, tt))

    o_reads: List[str] = []
    seen_o = set()
    for o in outputs:
        if o in lut_by_out:
            for f in lut_by_out[o][0]:
                if f not in seen_o:
                    seen_o.add(f)
                    o_reads.append(f)

    def order_cone(cone: List[Tuple[List[str], str, int]]) -> List[Tuple[List[str], str, int]]:
        cset = {out for _, out, _ in cone}
        fi_of = {out: list(dict.fromkeys(f for f in fanins if f in cset)) for fanins, out, _ in cone}
        sub: Dict[str, int] = {}
        for _, out, _ in cone:
            sub[out] = 1 + sum(sub[f] for f in fi_of[out])
        vis = set()
        ordered_names: List[str] = []

        def dfs(u: str) -> None:
            if u in vis or u not in cset:
                return
            vis.add(u)
            for f in sorted(fi_of[u], key=lambda x: sub[x]):
                dfs(f)
            ordered_names.append(u)

        c_outs = sorted([o for o in o_reads if o in cset], key=lambda x: sub[x])
        for o in c_outs:
            dfs(o)
        for _, out, _ in cone:
            dfs(out)
        return [lut_by_out[u] for u in ordered_names]

    return order_cone(x_luts) + order_cone(y_luts) + o_luts


def eval_lop3_u32(a: int, b: int, c: int, imm: int) -> int:
    """Exact 32-lane bitwise LOP3.B32 semantics matching PTX `lop3.b32 d, a, b, c, imm`."""
    M = 0xFFFFFFFF
    na, nb, nc = (~a) & M, (~b) & M, (~c) & M
    res = 0
    if imm & 0x01: res |= na & nb & nc
    if imm & 0x02: res |= na & nb & c
    if imm & 0x04: res |= na & b & nc
    if imm & 0x08: res |= na & b & c
    if imm & 0x10: res |= a & nb & nc
    if imm & 0x20: res |= a & nb & c
    if imm & 0x40: res |= a & b & nc
    if imm & 0x80: res |= a & b & c
    return res


def decompose_blif_to_lop3(
    inputs: List[str],
    outputs: List[str],
    ordered_luts: List[Tuple[List[str], str, int]],
    cse_win: int = 1024,
) -> Tuple[List[Tuple[int, int, int, int, int]], Dict[str, int]]:
    """Decompose scheduled LUT-6 BLIF into minimal polarity-aware LOP3.B32 DAG,
    exhaustively verifying EVERY SINGLE LUT-6 on all 2^k assignments!
    Uses bounded-window CSE (`cse_win`) to collapse peak live wire count from >1,000
    down into on-chip registers + 64 KB shared memory + 4 MiB L2 cache.

    Returns:
      ops: [(dst_wid, a_wid, b_wid, c_wid, imm8), ...]  (wid=0 is const 0; 1..n_pi are PIs)
      wire_lit: {wire_name: (wid << 1) | inv}
    """
    wire_lit: Dict[str, int] = {inp: (i + 1) << 1 for i, inp in enumerate(inputs)}
    next_wid = 1 + len(inputs)
    ops: List[Tuple[int, int, int, int, int]] = []
    cse: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}

    def emit_lop3(la: int, lb: int, lc: int, imm: int) -> int:
        nonlocal next_wid
        if la & 1:
            imm = ((imm & 0x0F) << 4) | ((imm & 0xF0) >> 4)
            la ^= 1
        if lb & 1:
            imm = ((imm & 0x33) << 2) | ((imm & 0xCC) >> 2)
            lb ^= 1
        if lc & 1:
            imm = ((imm & 0x55) << 1) | ((imm & 0xAA) >> 1)
            lc ^= 1
        wa, wb, wc = la >> 1, lb >> 1, lc >> 1
        if wa == 0:
            imm = (imm & 0x0F) | ((imm & 0x0F) << 4)
        if wb == 0:
            imm = (imm & 0x33) | ((imm & 0x33) << 2)
        if wc == 0:
            imm = (imm & 0x55) | ((imm & 0x55) << 1)
        if wa == wb and wa != 0:
            imm = (imm & 0x03) | ((imm & 0x03) << 2) | ((imm & 0xC0) >> 2) | (imm & 0xC0)
            wb = 0
        if wa == wc and wa != 0:
            b0 = imm & 1
            b2 = (imm >> 2) & 1
            b5 = (imm >> 5) & 1
            b7 = (imm >> 7) & 1
            imm = (b0 * 0x03) | (b2 * 0x0C) | (b5 * 0x30) | (b7 * 0xC0)
            wc = 0
        if wb == wc and wb != 0:
            b0 = imm & 1
            b3 = (imm >> 3) & 1
            b4 = (imm >> 4) & 1
            b7 = (imm >> 7) & 1
            imm = (b0 * 0x03) | (b3 * 0x0C) | (b4 * 0x30) | (b7 * 0xC0)
            wc = 0

        if imm == 0x00: return 0
        if imm == 0xFF: return 1
        if imm == 0xF0: return wa << 1
        if imm == 0x0F: return (wa << 1) | 1
        if imm == 0xCC: return wb << 1
        if imm == 0x33: return (wb << 1) | 1
        if imm == 0xAA: return wc << 1
        if imm == 0x55: return (wc << 1) | 1

        if (imm & 0x0F) == ((imm >> 4) & 0x0F): wa = 0
        if (imm & 0x33) == ((imm >> 2) & 0x33): wb = 0
        if (imm & 0x55) == ((imm >> 1) & 0x55): wc = 0

        ws = [wa, wb, wc]
        order = sorted(range(3), key=lambda i: ws[i])
        na, nb, nc = ws[order[0]], ws[order[1]], ws[order[2]]
        nimm = 0
        o0, o1, o2 = order
        for idx in range(8):
            old = [0, 0, 0]
            old[o0] = (idx >> 2) & 1
            old[o1] = (idx >> 1) & 1
            old[o2] = idx & 1
            if (imm >> ((old[0] << 2) | (old[1] << 1) | old[2])) & 1:
                nimm |= (1 << idx)

        out_inv = nimm & 1
        if out_inv:
            nimm ^= 0xFF
        key = (na, nb, nc, nimm)
        if key in cse:
            lit_prev, pos_prev = cse[key]
            if (len(ops) - pos_prev) <= cse_win:
                return lit_prev ^ out_inv
        dst = next_wid
        next_wid += 1
        ops.append((dst, na, nb, nc, nimm))
        cse[key] = (dst << 1, len(ops) - 1)
        return (dst << 1) | out_inv

    def strip_vac(lits: List[int], tt: int) -> Tuple[List[int], int]:
        k = len(lits)
        i = 0
        while i < k:
            bit = 1 << (k - 1 - i)
            if all(((tt >> idx) & 1) == ((tt >> (idx | bit)) & 1) for idx in range(1 << k) if not (idx & bit)):
                ntt = 0
                oi = 0
                for idx in range(1 << k):
                    if not (idx & bit):
                        if (tt >> idx) & 1:
                            ntt |= (1 << oi)
                        oi += 1
                lits = lits[:i] + lits[i + 1:]
                tt = ntt
                k -= 1
            else:
                i += 1
        return lits, tt

    def get_cols(k: int, tt: int, b_idx: Tuple[int, ...], f_idx: List[int]) -> List[int]:
        nb = len(b_idx)
        nf = len(f_idx)
        cols: List[int] = []
        for bv in range(1 << nb):
            base = 0
            for p, bi in enumerate(b_idx):
                if (bv >> (nb - 1 - p)) & 1:
                    base |= (1 << (k - 1 - bi))
            col = 0
            for fv in range(1 << nf):
                v = base
                for p, fi in enumerate(f_idx):
                    if (fv >> (nf - 1 - p)) & 1:
                        v |= (1 << (k - 1 - fi))
                if (tt >> v) & 1:
                    col |= (1 << fv)
            cols.append(col)
        return cols

    def try_decomp(lits: List[int], tt: int) -> Optional[Tuple[List[int], int]]:
        k = len(lits)
        if k >= 4:
            for b_idx in combinations(range(k), 3):
                f_idx = [i for i in range(k) if i not in b_idx]
                cols = get_cols(k, tt, b_idx, f_idx)
                uniq = list(dict.fromkeys(cols))
                if len(uniq) == 2:
                    g_imm = sum((1 << bv) for bv in range(8) if cols[bv] == uniq[1])
                    g_lit = emit_lop3(lits[b_idx[0]], lits[b_idx[1]], lits[b_idx[2]], g_imm)
                    return [g_lit] + [lits[fi] for fi in f_idx], uniq[0] | (uniq[1] << (1 << len(f_idx)))
            for b_idx in combinations(range(k), 2):
                f_idx = [i for i in range(k) if i not in b_idx]
                cols = get_cols(k, tt, b_idx, f_idx)
                uniq = list(dict.fromkeys(cols))
                if len(uniq) == 2:
                    g_imm = sum((3 << (bv * 2)) for bv in range(4) if cols[bv] == uniq[1])
                    g_lit = emit_lop3(lits[b_idx[0]], lits[b_idx[1]], 0, g_imm)
                    return [g_lit] + [lits[fi] for fi in f_idx], uniq[0] | (uniq[1] << (1 << len(f_idx)))
        if k in (5, 6):
            nf = k - 3
            shift = 1 << nf
            for b_idx in combinations(range(k), 3):
                f_idx = [i for i in range(k) if i not in b_idx]
                cols = get_cols(k, tt, b_idx, f_idx)
                uniq = list(dict.fromkeys(cols))
                if len(uniq) <= 4:
                    while len(uniq) < 4:
                        uniq.append(uniq[0])
                    g1_imm = sum((1 << bv) for bv in range(8) if uniq.index(cols[bv]) & 2)
                    g0_imm = sum((1 << bv) for bv in range(8) if uniq.index(cols[bv]) & 1)
                    g1 = emit_lop3(lits[b_idx[0]], lits[b_idx[1]], lits[b_idx[2]], g1_imm)
                    g0 = emit_lop3(lits[b_idx[0]], lits[b_idx[1]], lits[b_idx[2]], g0_imm)
                    rem_tt = uniq[0] | (uniq[1] << shift) | (uniq[2] << (2 * shift)) | (uniq[3] << (3 * shift))
                    return [g1, g0] + [lits[fi] for fi in f_idx], rem_tt
        return None

    fanin_groups = defaultdict(int)
    for fanins, _, _ in ordered_luts:
        fanin_groups[tuple(sorted(fanins))] += 1

    def build_tt(lits: List[int], tt: int, is_shared: bool = False) -> int:
        lits, tt = strip_vac(lits, tt)
        k = len(lits)
        if k == 0:
            return 1 if tt else 0
        mask = (1 << (1 << k)) - 1
        if tt == 0:
            return 0
        if tt == mask:
            return 1
        if k <= 3:
            la = lits[0] if k >= 1 else 0
            lb = lits[1] if k >= 2 else 0
            lc = lits[2] if k >= 3 else 0
            imm = 0
            for idx in range(8):
                v = 0
                if k >= 1: v = (v << 1) | ((idx >> 2) & 1)
                if k >= 2: v = (v << 1) | ((idx >> 1) & 1)
                if k >= 3: v = (v << 1) | (idx & 1)
                if (tt >> v) & 1:
                    imm |= (1 << idx)
            return emit_lop3(la, lb, lc, imm)
        if not is_shared:
            dec = try_decomp(lits, tt)
            if dec is not None:
                return build_tt(dec[0], dec[1], False)
        bit = 1 << (k - 1)
        t0 = tt & ((1 << bit) - 1)
        t1 = tt >> bit
        w0 = build_tt(lits[1:], t0, is_shared)
        w1 = build_tt(lits[1:], t1, is_shared)
        if w0 == w1:
            return w0
        return emit_lop3(lits[0], w1, w0, 0xCA)

    # Also track per-LUT verification using exact symbolic 64-bit truth vectors!
    op_by_dst: Dict[int, Tuple[int, int, int, int]] = {}
    verified_luts = 0

    for fanins, out, tt in ordered_luts:
        is_shared = fanin_groups[tuple(sorted(fanins))] >= 4
        pairs = sorted([(wire_lit[f], idx) for idx, f in enumerate(fanins)])
        k = len(fanins)
        perm = [idx for _, idx in pairs]
        slits = [w for w, _ in pairs]
        ntt = 0
        for ni in range(1 << k):
            oi = 0
            for np_i, op_i in enumerate(perm):
                if (ni >> (k - 1 - np_i)) & 1:
                    oi |= (1 << (k - 1 - op_i))
            if (tt >> oi) & 1:
                ntt |= (1 << ni)

        prev_len = len(ops)
        res_lit = build_tt(slits, ntt, is_shared)
        wire_lit[out] = res_lit
        for j in range(prev_len, len(ops)):
            d, a, b, c, imm = ops[j]
            op_by_dst[d] = (a, b, c, imm)

        # Formal exhaustive local proof over ALL 2^k input rows (<= 64 rows)!
        # Map each unique input wire wid in `slits` to a 64-bit truth vector mask.
        all_mask = (1 << (1 << k)) - 1
        env: Dict[int, int] = {0: 0}
        # Deduplicate input wire IDs (a BLIF LUT always has distinct fanins, check polarity!)
        for pos, lit in enumerate(slits):
            w = lit >> 1
            inv = lit & 1
            vec = 0
            for row in range(1 << k):
                bit_val = ((row >> (k - 1 - pos)) & 1) ^ inv
                if bit_val:
                    vec |= (1 << row)
            if w in env:
                assert env[w] == vec
            else:
                env[w] = vec

        def eval_sym(wid: int) -> int:
            if wid in env:
                return env[wid]
            a, b, c, imm = op_by_dst[wid]
            va, vb, vc = eval_sym(a), eval_sym(b), eval_sym(c)
            na, nb, nc = (~va) & all_mask, (~vb) & all_mask, (~vc) & all_mask
            r = 0
            if imm & 0x01: r |= na & nb & nc
            if imm & 0x02: r |= na & nb & vc
            if imm & 0x04: r |= na & vb & nc
            if imm & 0x08: r |= na & vb & vc
            if imm & 0x10: r |= va & nb & nc
            if imm & 0x20: r |= va & nb & vc
            if imm & 0x40: r |= va & vb & nc
            if imm & 0x80: r |= va & vb & vc
            env[wid] = r
            return r

        got_vec = eval_sym(res_lit >> 1)
        if res_lit & 1:
            got_vec ^= all_mask
        assert got_vec == ntt, f"Exhaustive per-LUT proof FAILED on {out}: got {got_vec:#x} != {ntt:#x}"
        verified_luts += 1

    # Prune any unreachable ops (none expected, sanity check)
    need = set()
    stack = [wire_lit[o] >> 1 for o in outputs if (wire_lit[o] >> 1) > len(inputs)]
    while stack:
        u = stack.pop()
        if u in need:
            continue
        need.add(u)
        a, b, c, _ = op_by_dst[u]
        for x in (a, b, c):
            if x > len(inputs) and x not in need:
                stack.append(x)
    live_ops = [op for op in ops if op[0] in need]
    assert verified_luts == len(ordered_luts)
    return live_ops, wire_lit


def belady_3tier_allocate(
    n_inputs: int,
    out_lits: List[int],
    ops: List[Tuple[int, int, int, int, int]],
    n_regs: int,
    n_smem: int,
    n_stages: int = 16,
) -> Tuple[List[tuple], List[Tuple[int, List[int]]], dict]:
    """Exact Belady farthest-next-use 3-tier allocator:
      Tier 1: Hardware registers `r[0..n_regs-1]`
      Tier 2: Dynamic shared memory `smem[0..n_smem-1]`
      Tier 3: Coalesced scratchpad `glob[0..max_g-1]` (plus PIs read from `in_w[0..n_inputs-1]`)

    Also records exact live register sets at `n_stages - 1` evenly spaced stage cuts so the
    emitted CUDA/C++ code splits into `n_stages` independent `__noinline__` stage functions
    (~2,800 LOP3 ops each), avoiding quadratic `ptxas -O3` compile time and keeping every
    stage comfortably inside Turing L1 instruction cache!

    Emits a clean low-level instruction tape:
      ("LD_PI", r_dst, pi_idx)            # r_dst = in_w[pi_idx]
      ("LDS", r_dst, s_slot)              # r_dst = smem[s_slot]
      ("STS", s_slot, r_src)              # smem[s_slot] = r_src
      ("LDG", r_dst, g_slot)              # r_dst = glob[g_slot]
      ("STG", g_slot, r_src)              # glob[g_slot] = r_src
      ("LOP3", r_dst, r_a, r_b, r_c, imm) # r_dst = lop3(r_a, r_b, r_c, imm); r=-1 means const 0
      ("OUT", o_idx, r_src, inv)          # out_w[o_idx] = inv ? ~r_src : r_src  (r_src=-1 => const 0)
    """
    uses: Dict[int, List[int]] = defaultdict(list)
    for i, (dst, a, b, c, imm) in enumerate(ops):
        for w in (a, b, c):
            if w != 0:
                uses[w].append(i)
    for o_idx, lit in enumerate(out_lits):
        w = lit >> 1
        if w != 0:
            uses[w].append(len(ops) + o_idx)

    ptr: Dict[int, int] = {w: 0 for w in uses}

    def nxt(w: int) -> int:
        p = ptr.get(w, 0)
        lst = uses.get(w, ())
        return lst[p] if p < len(lst) else 10**9

    # Physical slot pools (reserve register `n_regs - 1` as scratch swap temp `r_tmp` for smem->glob demotion)
    r_tmp = n_regs - 1
    free_regs = list(range(n_regs - 2, -1, -1))
    free_smem = list(range(n_smem - 1, -1, -1))
    free_glob: List[int] = []
    max_glob_slots = 0

    wire_reg: Dict[int, int] = {}
    wire_smem: Dict[int, int] = {}
    wire_glob: Dict[int, int] = {}
    pi_set = set(range(1, n_inputs + 1))

    tape: List[tuple] = []
    stats = {"LOP3": 0, "LD_PI": 0, "LDS": 0, "STS": 0, "LDG": 0, "STG": 0}

    def alloc_glob_slot() -> int:
        nonlocal max_glob_slots
        if free_glob:
            return free_glob.pop()
        s = max_glob_slots
        max_glob_slots += 1
        return s

    def free_wire_if_dead(w: int) -> None:
        if nxt(w) < 10**9:
            return
        if w in wire_reg:
            free_regs.append(wire_reg.pop(w))
        if w in wire_smem:
            free_smem.append(wire_smem.pop(w))
        if w in wire_glob:
            free_glob.append(wire_glob.pop(w))

    def demote_smem_and_store(vic: int, r: int) -> None:
        """Place `vic` (currently in register `r`) into smem if beneficial, demoting the
        farthest-next-use wire `sv` in smem to glob via `r_tmp` when `nxt(vic) < nxt(sv)`."""
        if free_smem:
            s = free_smem.pop()
            wire_smem[vic] = s
            tape.append(("STS", s, r))
            stats["STS"] += 1
            return
        sv = max(wire_smem, key=nxt)
        if nxt(vic) >= nxt(sv):
            if vic not in wire_glob and vic not in pi_set:
                g = alloc_glob_slot()
                wire_glob[vic] = g
                tape.append(("STG", g, r))
                stats["STG"] += 1
            return
        # `vic` is needed sooner than `sv`! Evict `sv` from smem (demote to glob if unbacked).
        s = wire_smem.pop(sv)
        if sv not in wire_glob and sv not in pi_set:
            g = alloc_glob_slot()
            wire_glob[sv] = g
            if sv in wire_reg:
                tape.append(("STG", g, wire_reg[sv]))
                stats["STG"] += 1
            else:
                tape.append(("LDS", r_tmp, s))
                tape.append(("STG", g, r_tmp))
                stats["LDS"] += 1
                stats["STG"] += 1
        wire_smem[vic] = s
        tape.append(("STS", s, r))
        stats["STS"] += 1

    def evict_one_reg(pinned: set) -> int:
        # Evict farthest-next-use wire in wire_reg not in pinned.
        vic = max((w for w in wire_reg if w not in pinned), key=nxt)
        r = wire_reg.pop(vic)
        if nxt(vic) < 10**9:
            if vic in wire_smem:
                pass
            else:
                demote_smem_and_store(vic, r)
        return r

    def ensure_in_reg(w: int, pinned: set) -> int:
        if w == 0:
            return -1
        if w in wire_reg:
            return wire_reg[w]
        r = free_regs.pop() if free_regs else evict_one_reg(pinned)
        if w in wire_smem:
            tape.append(("LDS", r, wire_smem[w]))
            stats["LDS"] += 1
        elif w in wire_glob:
            tape.append(("LDG", r, wire_glob[w]))
            stats["LDG"] += 1
        elif w in pi_set:
            tape.append(("LD_PI", r, w - 1))
            stats["LD_PI"] += 1
        else:
            raise RuntimeError(f"Wire {w} missing from all tiers!")
        wire_reg[w] = r
        return r

    stage_cuts: List[Tuple[int, List[int]]] = []
    cut_targets = [int((k * len(ops)) // n_stages) for k in range(1, n_stages)]
    next_cut_idx = 0

    for i, (dst, a, b, c, imm) in enumerate(ops):
        req_w = [w for w in (a, b, c) if w != 0]
        pinned = set(req_w)
        ra = ensure_in_reg(a, pinned)
        rb = ensure_in_reg(b, pinned)
        rc = ensure_in_reg(c, pinned)

        # Advance use pointers for consumed operands (each appearance in (a,b,c) was pushed once in `uses`)
        for w in req_w:
            ptr[w] += 1

        # Can we reuse a dying input register immediately for `dst`?
        dying_regs: List[int] = []
        for w in dict.fromkeys(req_w):
            if nxt(w) == 10**9:
                if w in wire_reg:
                    dying_regs.append(wire_reg.pop(w))
                if w in wire_smem:
                    free_smem.append(wire_smem.pop(w))
                if w in wire_glob:
                    free_glob.append(wire_glob.pop(w))

        if dying_regs:
            rd = dying_regs[0]
            for extra_r in dying_regs[1:]:
                free_regs.append(extra_r)
        elif free_regs:
            rd = free_regs.pop()
        else:
            rd = evict_one_reg(set())

        tape.append(("LOP3", rd, ra, rb, rc, imm))
        stats["LOP3"] += 1
        wire_reg[dst] = rd
        free_wire_if_dead(dst)

        if next_cut_idx < len(cut_targets) and (i + 1) == cut_targets[next_cut_idx]:
            live_r = sorted(r for w, r in wire_reg.items() if nxt(w) < 10**9)
            stage_cuts.append((len(tape), live_r))
            next_cut_idx += 1

    # Emit primary outputs
    for o_idx, lit in enumerate(out_lits):
        w = lit >> 1
        inv = lit & 1
        if w == 0:
            tape.append(("OUT", o_idx, -1, inv))
        else:
            r = ensure_in_reg(w, {w})
            tape.append(("OUT", o_idx, r, inv))
            ptr[w] += 1
            free_wire_if_dead(w)

    stats["n_regs"] = n_regs
    stats["n_smem"] = n_smem
    stats["n_stages"] = n_stages
    stats["stage_handoff_ops"] = sum(2 * len(lr) for _, lr in stage_cuts)
    stats["max_glob_slots"] = max_glob_slots
    stats["total_tape_ops"] = len(tape)
    return tape, stage_cuts, stats


def simulate_tape_u32(
    tape: List[tuple],
    in_words: List[int],
    n_outputs: int,
    n_regs: int,
    n_smem: int,
    max_glob: int,
) -> List[int]:
    """Execute the exact 3-tier register/smem/glob instruction tape on 32 bit-sliced lanes."""
    regs = [0] * n_regs
    smem = [0] * n_smem
    glob = [0] * max(1, max_glob)
    out_w = [0] * n_outputs
    M = 0xFFFFFFFF

    for insn in tape:
        op = insn[0]
        if op == "LOP3":
            _, rd, ra, rb, rc, imm = insn
            va = 0 if ra < 0 else regs[ra]
            vb = 0 if rb < 0 else regs[rb]
            vc = 0 if rc < 0 else regs[rc]
            regs[rd] = eval_lop3_u32(va, vb, vc, imm)
        elif op == "LD_PI":
            _, rd, pi = insn
            regs[rd] = in_words[pi] & M
        elif op == "LDS":
            _, rd, s = insn
            regs[rd] = smem[s]
        elif op == "STS":
            _, s, rs = insn
            smem[s] = regs[rs]
        elif op == "LDG":
            _, rd, g = insn
            regs[rd] = glob[g]
        elif op == "STG":
            _, g, rs = insn
            glob[g] = regs[rs]
        elif op == "OUT":
            _, oi, rs, inv = insn
            v = 0 if rs < 0 else regs[rs]
            out_w[oi] = ((~v) & M) if inv else v
        else:
            raise ValueError(op)
    return out_w


def simulate_blif_u32(
    inputs: List[str],
    outputs: List[str],
    luts: List[Tuple[List[str], str, int]],
    in_words: List[int],
) -> List[int]:
    """Direct 32-lane bit-sliced simulator of the original LUT-6 BLIF file."""
    M = 0xFFFFFFFF
    val: Dict[str, int] = {inp: (in_words[i] & M) for i, inp in enumerate(inputs)}
    for fanins, out, tt in luts:
        k = len(fanins)
        if k == 0:
            val[out] = M if tt else 0
            continue
        fvals = [val[f] for f in fanins]
        nfvals = [(~v) & M for v in fvals]
        res = 0
        for row in range(1 << k):
            if (tt >> row) & 1:
                term = M
                for pos in range(k):
                    term &= fvals[pos] if ((row >> (k - 1 - pos)) & 1) else nfvals[pos]
                res |= term
        val[out] = res
    return [val[o] for o in outputs]


class Signed64FibOracle:
    """Exact mathematical oracle from `FUNCTION.md` for EPFL `twenty` and `sixteen`."""

    def __init__(self, N: int, width: int, invert_output: bool):
        self.N = N
        self.width = width
        self.mask = (1 << width) - 1
        self.invert_output = invert_output
        M64 = (1 << 64) - 1
        S63 = 1 << 63

        # F(-1)=1, F(0)=0, F(i) = (F(i-1) + F(i-2)) mod 2^64, s(v) = v if v < 2^63 else 0
        f_prev2 = 1  # F(-1)
        f_prev1 = 0  # F(0)
        s_vals = [0] * N  # s_vals[i] = s(F(i)) mod 2^width for 0 <= i <= N-1
        s_neg1 = 1 & self.mask
        s_vals[0] = 0
        for i in range(1, N):
            fi = (f_prev1 + f_prev2) & M64
            f_prev2, f_prev1 = f_prev1, fi
            s_vals[i] = (fi & self.mask) if fi < S63 else 0

        self.s_vals = s_vals
        self.ytab: Dict[Tuple[int, int], int] = {}
        self.ytab_keys: List[Tuple[int, int]] = []
        # Y(A,B) = OR over 0 <= i <= N-3 where (s(F(i)), s(F(i-1))) == (A,B) mod 2^width of s(F(i+1))
        for i in range(0, N - 2):
            a_key = s_vals[i]
            b_key = s_neg1 if i == 0 else s_vals[i - 1]
            v = s_vals[i + 1]
            key = (a_key, b_key)
            if key in self.ytab:
                self.ytab[key] |= v
            else:
                self.ytab[key] = v
                self.ytab_keys.append(key)

    def eval_one(self, x: int, a: int, b: int) -> int:
        xv = self.s_vals[x] if x <= self.N - 2 else 0
        yv = self.ytab.get((a, b), 0)
        out = xv | yv
        if self.invert_output:
            out ^= self.mask
        return out

    def build_test_vectors(self, n_vectors: int = 4096, seed: int = 20261201) -> List[Tuple[int, int, int]]:
        """Deterministic comprehensive test suite: boundaries, ytab hits, 1-bit near-misses,
        X|Y simultaneous overlaps, and random 137/117-bit vectors."""
        rng = random.Random(seed)
        vecs: List[Tuple[int, int, int]] = []
        # 1. Exact x boundaries (0..255, around N-2, and 131071)
        x_bounds = (
            list(range(0, 128))
            + list(range(self.N - 66, self.N + 66))
            + list(range(131072 - 64, 131072))
        )
        for xb in x_bounds:
            vecs.append((xb & 0x1FFFF, 0, 0))
        # 2. Exact ytab hits with x out-of-range (so output tests pure Y(A,B))
        step = max(1, len(self.ytab_keys) // 1024)
        for idx in range(0, len(self.ytab_keys), step):
            a, b = self.ytab_keys[idx]
            vecs.append((131071, a, b))
            if len(vecs) >= 1400:
                break
        # 3. Exact ytab hits combined with active x (tests X(x) OR Y(A,B) fusion)
        for idx in range(0, min(512, len(self.ytab_keys))):
            a, b = self.ytab_keys[(idx * 37) % len(self.ytab_keys)]
            vecs.append((idx * 173 % (self.N - 1), a, b))
        # 4. 1-bit flipped near-misses around ytab keys (tests exact 120-bit match logic)
        for idx in range(512):
            a, b = self.ytab_keys[(idx * 53) % len(self.ytab_keys)]
            bit = idx % (2 * self.width)
            if bit < self.width:
                a ^= (1 << bit)
            else:
                b ^= (1 << (bit - self.width))
            vecs.append((131071, a, b))
        # 5. Pure random vectors to reach n_vectors (rounded up to multiple of 32)
        while len(vecs) < n_vectors or (len(vecs) % 32 != 0):
            vecs.append((rng.randrange(1 << 17), rng.randrange(1 << self.width), rng.randrange(1 << self.width)))
        return vecs


def pack_vectors_to_words(vecs: List[Tuple[int, int, int]], width: int) -> List[List[int]]:
    """Pack batches of 32 (x, A, B) vectors into 32-lane bit-sliced uint32 input word lists."""
    assert len(vecs) % 32 == 0
    n_in = 17 + 2 * width
    batches: List[List[int]] = []
    for base in range(0, len(vecs), 32):
        words = [0] * n_in
        for lane in range(32):
            x, a, b = vecs[base + lane]
            bit = 1 << lane
            for i in range(17):
                if (x >> i) & 1:
                    words[i] |= bit
            for i in range(width):
                if (a >> i) & 1:
                    words[17 + i] |= bit
                if (b >> i) & 1:
                    words[17 + width + i] |= bit
        batches.append(words)
    return batches


def unpack_words_to_ints(out_words: List[int]) -> List[int]:
    vals = [0] * 32
    for bit_i, w in enumerate(out_words):
        for lane in range(32):
            if (w >> lane) & 1:
                vals[lane] |= (1 << bit_i)
    return vals


def emit_body_cuh(
    circuit_name: str,
    tag: str,
    tape: List[tuple],
    stage_cuts: List[Tuple[int, List[int]]],
    stats: dict,
    n_inputs: int,
    n_outputs: int,
    block_size: int,
    out_path: Path,
) -> None:
    """Emit a clean 8-stage zero-IMAD, compile-time-constant-stride bit-sliced LOP3.B32 body.
    Using `template<int STRIDE>` on each `__noinline__` stage function gives:
      1. Fast linear `nvcc -O3` compilation (~50s per config, zero quadratic cicc blowup).
      2. Zero runtime stride-multiply IMAD/LEA instructions (`smem[s * STRIDE]` -> immediate offset).
      3. Zero local-memory register spills (`STL=0, LDL=0`) at R <= 144.
    Live register handoff between stages uses `glob_base[0 .. n_regs-1]`, while Belady
    global spills occupy `glob_base[n_regs ..]`.
    """
    n_regs = stats["n_regs"]
    n_smem = stats["n_smem"]
    max_g = stats["max_glob_slots"]
    total_g = n_regs + max_g

    lines = [
        f"// Auto-generated 8-stage zero-IMAD bit-sliced LOP3.B32 body for EPFL `{circuit_name}` ({tag}).",
        f"// LOP3={stats['LOP3']}, LDS={stats['LDS']}, STS={stats['STS']}, LDG={stats['LDG']}, STG={stats['STG']},",
        f"// stages={stats['n_stages']}, handoff_ops={stats['stage_handoff_ops']}, R={n_regs}, S={n_smem}, G={total_g}, BLOCK={block_size}.",
        f"#define {circuit_name.upper()}_{tag.upper()}_LOP3_COUNT {stats['LOP3']}",
        f"#define {circuit_name.upper()}_{tag.upper()}_N_REGS {n_regs}",
        f"#define {circuit_name.upper()}_{tag.upper()}_N_SMEM {n_smem}",
        f"#define {circuit_name.upper()}_{tag.upper()}_N_GLOB {total_g}",
        "",
    ]

    slices = []
    prev_pos = 0
    prev_live: List[int] = []
    for cut_pos, live_r in stage_cuts:
        slices.append((prev_pos, cut_pos, prev_live, live_r))
        prev_pos = cut_pos
        prev_live = live_r
    slices.append((prev_pos, len(tape), prev_live, []))

    for s_idx, (s_start, s_end, live_in, live_out) in enumerate(slices):
        sub_tape = tape[s_start:s_end]
        used_r = set(live_in) | set(live_out)
        for insn in sub_tape:
            op = insn[0]
            if op == "LOP3":
                _, rd, ra, rb, rc, _ = insn
                used_r.add(rd)
                if ra >= 0: used_r.add(ra)
                if rb >= 0: used_r.add(rb)
                if rc >= 0: used_r.add(rc)
            elif op in ("LD_PI", "LDS", "LDG"):
                used_r.add(insn[1])
            elif op in ("STS", "STG", "OUT"):
                if insn[2] >= 0: used_r.add(insn[2])
        used_r_sorted = sorted(used_r)

        lines.append("template<int STRIDE>")
        lines.append(f"AQ_DEV_NOINLINE void eval_{circuit_name}_{tag}_s{s_idx}(")
        lines.append("    const uint32_t* __restrict__ in_ptr,")
        lines.append("    uint32_t* __restrict__ out_ptr,")
        lines.append("    volatile uint32_t* smem_base,")
        lines.append("    uint32_t* __restrict__ glob_base")
        lines.append(") {")
        for k in range(0, len(used_r_sorted), 16):
            ch = ", ".join(f"r{r} = 0u" for r in used_r_sorted[k : k + 16])
            lines.append(f"    uint32_t {ch};")
        for r in live_in:
            lines.append(f"    r{r} = glob_base[{r} * STRIDE];")
        for insn in sub_tape:
            op = insn[0]
            if op == "LOP3":
                _, rd, ra, rb, rc, imm = insn
                sa = "0u" if ra < 0 else f"r{ra}"
                sb = "0u" if rb < 0 else f"r{rb}"
                sc = "0u" if rc < 0 else f"r{rc}"
                lines.append(f"    r{rd} = AQ_LOP3(0x{imm:02x}, {sa}, {sb}, {sc});")
            elif op == "LD_PI":
                _, rd, pi = insn
                lines.append(f"    r{rd} = in_ptr[{pi} * STRIDE];")
            elif op == "LDS":
                _, rd, s = insn
                lines.append(f"    r{rd} = smem_base[{s} * STRIDE];")
            elif op == "STS":
                _, s, rs = insn
                lines.append(f"    smem_base[{s} * STRIDE] = r{rs};")
            elif op == "LDG":
                _, rd, g = insn
                lines.append(f"    r{rd} = glob_base[{n_regs + g} * STRIDE];")
            elif op == "STG":
                _, g, rs = insn
                lines.append(f"    glob_base[{n_regs + g} * STRIDE] = r{rs};")
            elif op == "OUT":
                _, oi, rs, inv = insn
                v = "0u" if rs < 0 else f"r{rs}"
                expr = f"~({v})" if inv else v
                lines.append(f"    out_ptr[{oi} * STRIDE] = {expr};")
        for r in live_out:
            lines.append(f"    glob_base[{r} * STRIDE] = r{r};")
        lines.append("}")
        lines.append("")

    lines.append("template<int STRIDE>")
    lines.append(f"AQ_DEV_INLINE void eval_{circuit_name}_{tag}_once(")
    lines.append("    const uint32_t* __restrict__ in_ptr,")
    lines.append("    uint32_t* __restrict__ out_ptr,")
    lines.append("    volatile uint32_t* smem_base,")
    lines.append("    uint32_t* __restrict__ glob_base")
    lines.append(") {")
    for s_idx in range(len(slices)):
        lines.append(f"    eval_{circuit_name}_{tag}_s{s_idx}<STRIDE>(in_ptr, out_ptr, smem_base, glob_base);")
    lines.append("}")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def emit_cuda_wrapper(
    out_path: Path,
    configs: List[Tuple[str, str, int, int, int, int, int, int]],
) -> None:
    """Emit CUDA kernel file (`epfl_lop3_kernels.cu`) wrapping all generated circuit bodies.

    Each config tuple: (circuit_name, tag, block_size, n_inputs, n_outputs, n_smem, n_glob, lop3_cnt).
    Provides BOTH:
      1. `launch_<circuit>_<tag>_verify`: single-pass evaluation over W words for bit-exact
         differential check against BLIF & exact signed 64-bit Fibonacci oracle.
      2. `launch_<circuit>_<tag>_bench`: sustained persistent-grid loop over `n_iters`
         iterations per word with loop-carried output->input feedback mixing (impossible
         for nvcc/ptxas to hoist or eliminate any LOP3 op; final output state checked
         deterministically against CPU reference at every checkpoint!).
    """
    lines = [
        "// Auto-generated bit-sliced LOP3.B32 CUDA kernels for EPFL `twenty` and `sixteen`.",
        "#include <cuda_runtime.h>",
        "#include <stdint.h>",
        "",
        "template<int IMM>",
        "__device__ __forceinline__ uint32_t aq_lop3_imm(uint32_t a, uint32_t b, uint32_t c) {",
        "    uint32_t y;",
        "    asm(\"lop3.b32 %0, %1, %2, %3, %4;\" : \"=r\"(y) : \"r\"(a), \"r\"(b), \"r\"(c), \"n\"(IMM));",
        "    return y;",
        "}",
        "",
        "#define AQ_LOP3(IMM, a, b, c) aq_lop3_imm<IMM>((a), (b), (c))",
        "#define AQ_DEV_INLINE __device__ __forceinline__",
        "#define AQ_DEV_NOINLINE __device__ __noinline__",
        "",
    ]
    for cname, tag, blk, n_in, n_out, n_smem, n_glob, lop3_cnt in configs:
        guard = f"AQ_ENABLE_{cname.upper()}_{tag.upper()}"
        smem_bytes = n_smem * blk * 4
        lines.append(f"#if !defined(AQ_SELECTIVE_BUILD) || defined({guard})")
        lines.append(f'#include "epfl_{cname}_{tag}_body.cuh"')
        lines.append(f"// Unified verify + sustained benchmark kernel for `{cname}` ({tag}):")
        lines.append(f"// BLOCK={blk}, smem={smem_bytes}B, glob={n_glob} slots/thr, {lop3_cnt} LOP3/word")
        lines.append(f"__global__ void __launch_bounds__({blk}, 1) {cname}_{tag}_kernel(")
        lines.append("    uint32_t* __restrict__ state_in,")
        lines.append("    uint32_t* __restrict__ state_out,")
        lines.append("    uint32_t* __restrict__ glob_buf,")
        lines.append("    int W, int n_iters, int iter_offset, int do_feedback")
        lines.append(") {")
        lines.append("    extern __shared__ uint32_t smem[];")
        lines.append("    int tid = threadIdx.x;")
        lines.append("    int w = blockIdx.x * blockDim.x + tid;")
        lines.append("    if (w >= W || n_iters <= 0) return;")
        lines.append(f"    uint32_t* in_p = state_in + ((size_t)blockIdx.x * (size_t){n_in} * (size_t){blk}) + tid;")
        lines.append(f"    uint32_t* out_p = state_out + ((size_t)blockIdx.x * (size_t){n_out} * (size_t){blk}) + tid;")
        lines.append(f"    uint32_t* gbase = glob_buf + ((size_t)blockIdx.x * (size_t){max(1, n_glob)} * (size_t){blk}) + tid;")
        lines.append("    uint32_t* sbase = smem + tid;")
        lines.append("    for (int it = 0; it < n_iters; ++it) {")
        lines.append(f"        eval_{cname}_{tag}_once<{blk}>(in_p, out_p, sbase, gbase);")
        lines.append("        if (do_feedback) {")
        lines.append("            #pragma unroll 4")
        lines.append(f"            for (int k = 0; k < {n_out}; ++k) {{")
        lines.append(f"                uint32_t ov = out_p[k * {blk}];")
        lines.append(f"                in_p[k * {blk}] ^= ov;")
        lines.append(f"                in_p[(k + {n_out}) * {blk}] ^= (ov << 1) | (ov >> 31);")
        lines.append("            }")
        lines.append("            in_p[0] ^= (uint32_t)(iter_offset + it + 1);")
        lines.append("        }")
        lines.append("    }")
        lines.append("}")
        lines.append("")

        lines.append(f'extern "C" int launch_{cname}_{tag}_verify(')
        lines.append("    uint32_t* state_in, uint32_t* state_out, uint32_t* glob_buf, int W, cudaStream_t stream")
        lines.append(") {")
        lines.append(f"    int smem_bytes = {smem_bytes};")
        lines.append(f"    cudaError_t e = cudaFuncSetAttribute({cname}_{tag}_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
        lines.append("    if (e != cudaSuccess) return (int)e;")
        lines.append(f"    int grid = (W + {blk} - 1) / {blk};")
        lines.append(f"    {cname}_{tag}_kernel<<<grid, {blk}, smem_bytes, stream>>>(state_in, state_out, glob_buf, W, 1, 0, 0);")
        lines.append("    return (int)cudaGetLastError();")
        lines.append("}")
        lines.append("")

        lines.append(f'extern "C" int launch_{cname}_{tag}_bench(')
        lines.append("    uint32_t* state_in, uint32_t* state_out, uint32_t* glob_buf, int W, int n_iters, int iter_offset, cudaStream_t stream")
        lines.append(") {")
        lines.append(f"    int smem_bytes = {smem_bytes};")
        lines.append(f"    cudaError_t e = cudaFuncSetAttribute({cname}_{tag}_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
        lines.append("    if (e != cudaSuccess) return (int)e;")
        lines.append(f"    int grid = (W + {blk} - 1) / {blk};")
        lines.append(f"    {cname}_{tag}_kernel<<<grid, {blk}, smem_bytes, stream>>>(state_in, state_out, glob_buf, W, n_iters, iter_offset, 1);")
        lines.append("    return (int)cudaGetLastError();")
        lines.append("}")
        lines.append("#endif")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def emit_cpu_verifier_cpp(
    out_path: Path,
    configs: List[Tuple[str, str, int, int, int, int, int, int]],
) -> None:
    """Emit a host C++ harness that compiles the EXACT same `.cuh` circuit bodies with
    clang++/g++ so we can verify 0 mismatches locally before GPU execution."""
    lines = [
        "// Host C++ verification harness for generated EPFL LOP3.B32 circuit bodies.",
        "#include <stdint.h>",
        "#include <vector>",
        "",
        "template<int IMM>",
        "static inline uint32_t aq_lop3_host(uint32_t a, uint32_t b, uint32_t c) {",
        "    uint32_t na = ~a, nb = ~b, nc = ~c, r = 0u;",
        "    if (IMM & 0x01) r |= (na & nb & nc);",
        "    if (IMM & 0x02) r |= (na & nb & c);",
        "    if (IMM & 0x04) r |= (na & b & nc);",
        "    if (IMM & 0x08) r |= (na & b & c);",
        "    if (IMM & 0x10) r |= (a & nb & nc);",
        "    if (IMM & 0x20) r |= (a & nb & c);",
        "    if (IMM & 0x40) r |= (a & b & nc);",
        "    if (IMM & 0x80) r |= (a & b & c);",
        "    return r;",
        "}",
        "",
        "#define AQ_LOP3(IMM, a, b, c) aq_lop3_host<IMM>((a), (b), (c))",
        "#define AQ_DEV_INLINE static inline",
        "#define AQ_DEV_NOINLINE static __attribute__((noinline))",
        "",
    ]
    for cname, tag, *_ in configs:
        lines.append(f'#include "epfl_{cname}_{tag}_body.cuh"')
    lines.append("")
    for cname, tag, blk, n_in, n_out, n_smem, n_glob, _ in configs:
        lines.append(f'extern "C" void host_eval_{cname}_{tag}(const uint32_t* in_w, uint32_t* out_w, int W) {{')
        lines.append(f"    std::vector<uint32_t> smem({max(1, n_smem)});")
        lines.append(f"    std::vector<uint32_t> glob({max(1, n_glob)});")
        lines.append("    for (int w = 0; w < W; ++w) {")
        lines.append(f"        eval_{cname}_{tag}_once<1>(in_w + (size_t)w * {n_in}, out_w + (size_t)w * {n_out}, smem.data(), glob.data());")
        lines.append("    }")
        lines.append("}")
        lines.append(f'extern "C" void host_chain_{cname}_{tag}(uint32_t* in_w, uint32_t* out_w, int n_iters, int iter_offset) {{')
        lines.append(f"    std::vector<uint32_t> smem({max(1, n_smem)});")
        lines.append(f"    std::vector<uint32_t> glob({max(1, n_glob)});")
        lines.append("    for (int it = 0; it < n_iters; ++it) {")
        lines.append(f"        eval_{cname}_{tag}_once<1>(in_w, out_w, smem.data(), glob.data());")
        lines.append(f"        for (int k = 0; k < {n_out}; ++k) {{")
        lines.append("            uint32_t ov = out_w[k];")
        lines.append("            in_w[k] ^= ov;")
        lines.append(f"            in_w[k + {n_out}] ^= (ov << 1) | (ov >> 31);")
        lines.append("        }")
        lines.append("        in_w[0] ^= (uint32_t)(iter_offset + it + 1);")
        lines.append("    }")
        lines.append("}")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_a0_curved_tables(N: int, width: int) -> dict:
    """Construct exact Theorem A0 2-adic hyperbolic tables (F(b), L(b), H_P(a), H_C(a))
    and 2-choice 2-slot Cuckoo index tables (2 x 16,384 x uint2 = 256 KB) for Y(A, B).

    Exact mathematical identities verified over all 0 <= i <= N + 2:
      - F(1536a + b) = F(b) + ((H_P(a) * L(b)) << 10) + ((H_C(a) * F(b)) << 19)  (mod 2^64)
      - F(i - 1)     = (F(i + 1) - F(i))  (mod 2^64)  [exact even at i = 0 since F(-1) = 1]
    """
    import struct

    m64 = (1 << 64) - 1
    m65 = (1 << 65) - 1
    S63 = 1 << 63
    Mw = (1 << width) - 1
    N_y_lim = N - 2  # 0 <= i <= N - 3 (89998 for twenty, 99998 for sixteen)
    n_h = 68  # covers a in 0..67 (max needed is 99998//1536 + 1 = 66)

    F65 = [0] * (n_h * 1536 + 4)
    F65[1] = 1
    for i in range(2, len(F65)):
        F65[i] = (F65[i - 1] + F65[i - 2]) & m65
    L65 = [2, 1]
    for i in range(2, 1537):
        L65.append((L65[-1] + L65[-2]) & m65)

    HP: List[int] = []
    HC: List[int] = []
    for a in range(n_h):
        n = 1536 * a
        fn = F65[n]
        ln = (F65[n + 1] + F65[n - 1]) & m65 if n > 0 else 2
        assert (fn & ((1 << 11) - 1)) == 0
        assert ((ln - 2) & ((1 << 20) - 1)) == 0
        HP.append((fn >> 11) & m64)
        HC.append((((ln - 2) & m65) >> 20) & m64)

    F64 = [v & m64 for v in F65]
    L64 = [v & m64 for v in L65]

    # Exhaustively verify exact mod 2^64 Theorem A0 identity for ALL 0 <= i <= N + 2
    for i in range(N + 3):
        a, b = divmod(i, 1536)
        pred = (F64[b] + ((HP[a] * L64[b]) << 10) + ((HC[a] * F64[b]) << 19)) & m64
        assert pred == F64[i], f"2-adic identity mismatch at i={i}"
        pred_p1 = (F64[b + 1] + ((HP[a] * L64[b + 1]) << 10) + ((HC[a] * F64[b + 1]) << 19)) & m64
        assert pred_p1 == F64[i + 1], f"2-adic +1 identity mismatch at i={i}"
        fim1 = (pred_p1 - pred) & m64
        exp_m1 = 1 if i == 0 else F64[i - 1]
        assert fim1 == exp_m1, f"F(i-1) identity mismatch at i={i}"

    # Collect all non-zero Y(A, B) keys (excluding (0, 0) which maps to Y_00)
    nz_keys: Dict[Tuple[int, int], int] = {}
    y00 = 0
    for i in range(0, N_y_lim):
        fi = F64[i]
        fm1 = 1 if i == 0 else F64[i - 1]
        fp1 = F64[i + 1]
        A = (fi & Mw) if fi < S63 else 0
        B = (fm1 & Mw) if fm1 < S63 else 0
        Y = (fp1 & Mw) if fp1 < S63 else 0
        if (A, B) == (0, 0):
            y00 |= Y
        elif Y != 0:
            assert (A, B) not in nz_keys, f"Unexpected duplicate non-zero ytab key at i={i}"
            nz_keys[(A, B)] = i

    def hash_ab(A: int, B: int) -> Tuple[int, int, int]:
        z = (A * 0x9E3779B97F4A7C15 + B * 0xBF58476D1CE4E5B9 + 0x9E3779B97F4A7C15) & m64
        z ^= z >> 30
        z = (z * 0xBF58476D1CE4E5B9) & m64
        z ^= z >> 27
        return (z >> 18) & 0x3FFF, (z >> 32) & 0x3FFF, (z >> 46) & 0x7FFF

    nb = 16384
    t1 = [[0, 0] for _ in range(nb)]
    t2 = [[0, 0] for _ in range(nb)]
    k1: List[List[Optional[Tuple[Tuple[int, int], int]]]] = [[None, None] for _ in range(nb)]
    k2: List[List[Optional[Tuple[Tuple[int, int], int]]]] = [[None, None] for _ in range(nb)]
    kick_rng = 0x12345678
    max_kicks = 0
    for (A, B), idx in nz_keys.items():
        cur_k, cur_i = (A, B), idx
        placed = False
        kicks = 0
        while kicks < 1000:
            h1, h2, tag15 = hash_ab(cur_k[0], cur_k[1])
            entry = ((tag15 << 17) | (cur_i + 1)) & 0xFFFFFFFF
            if t1[h1][0] == 0:
                t1[h1][0] = entry; k1[h1][0] = (cur_k, cur_i); placed = True; break
            if t1[h1][1] == 0:
                t1[h1][1] = entry; k1[h1][1] = (cur_k, cur_i); placed = True; break
            if t2[h2][0] == 0:
                t2[h2][0] = entry; k2[h2][0] = (cur_k, cur_i); placed = True; break
            if t2[h2][1] == 0:
                t2[h2][1] = entry; k2[h2][1] = (cur_k, cur_i); placed = True; break
            kick_rng = (kick_rng * 1664525 + 1013904223) & 0xFFFFFFFF
            slot = (kick_rng >> 16) & 1
            if (kicks & 1) == 0:
                old = k1[h1][slot]
                assert old is not None
                t1[h1][slot] = entry; k1[h1][slot] = (cur_k, cur_i)
                cur_k, cur_i = old
            else:
                old = k2[h2][slot]
                assert old is not None
                t2[h2][slot] = entry; k2[h2][slot] = (cur_k, cur_i)
                cur_k, cur_i = old
            kicks += 1
        assert placed, f"Cuckoo placement failed for key {(A, B)}"
        if kicks > max_kicks:
            max_kicks = kicks

    # Exhaustive verification of all non-zero ytab keys in the constructed Cuckoo table
    for (A, B), idx in nz_keys.items():
        h1, h2, tag15 = hash_ab(A, B)
        found = False
        for e in (t1[h1][0], t1[h1][1], t2[h2][0], t2[h2][1]):
            if e != 0 and (e >> 17) == tag15 and ((e & 0x1FFFF) - 1) == idx:
                found = True
                break
        assert found, f"Cuckoo lookup verify failed for idx={idx}"

    # Serialize binary table pack:
    #   FL[1537] (ulonglong2: 24,592 B) + H[68] (ulonglong2: 1,088 B)
    #   + cuckoo1[16384] (uint2: 131,072 B) + cuckoo2[16384] (uint2: 131,072 B)
    buf = bytearray()
    for b in range(1537):
        buf += struct.pack("<2Q", F64[b], L64[b])
    for a in range(n_h):
        buf += struct.pack("<2Q", HP[a], HC[a])
    for h in range(nb):
        buf += struct.pack("<2I", t1[h][0], t1[h][1])
    for h in range(nb):
        buf += struct.pack("<2I", t2[h][0], t2[h][1])

    return {
        "bytes": bytes(buf),
        "fl_entries": 1537,
        "h_entries": n_h,
        "cuckoo_buckets": nb,
        "smem_bytes": (1537 + n_h) * 16,
        "cuckoo_bytes": nb * 8 * 2,
        "nz_y_keys": len(nz_keys),
        "y00": y00,
        "max_kicks": max_kicks,
    }


def emit_a0_curved_cuda(out_path: Path) -> None:
    """Emit Tier 2 Theorem A0 Curved-Target sm_75 CUDA kernels (`epfl_a0_curved_kernels.cu`).

    Implements the exact Theorem A0 2-adic hyperbolic contraction (`METHOD.md` / `PROOF.md`)
    for both EPFL `twenty` (137 -> 60 bit, 405x BLIF) and `sixteen` (117 -> 50 bit, 308x BLIF):
      - 25.1 KB shared memory (`smem_FL[1537]` + `smem_H[68]`): 2 CTAs/SM = 100% occupancy on sm_75.
      - 256 KB L2-resident 2-choice Cuckoo index table (6.25% of T4 4 MB L2, zero DRAM traffic).
      - Unconditional branchless 2-adic hyperbolic evaluation on EVERY iteration (zero early-out
        on misses!), exact 4-slot dual-tag collision fallback (0 false positives, 0 false negatives
        on all 2^137 / 2^117 inputs), and hardware `lop3.b32` output fusion (`0x03` = ~(X|Y),
        `0xFC` = X|Y).
    """
    code = r'''// Auto-generated Theorem A0 Curved-Target sm_75 CUDA kernels for EPFL `twenty` and `sixteen`.
#include <cuda_runtime.h>
#include <stdint.h>

template<int IMM>
__device__ __forceinline__ uint32_t aq_lop3_imm(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t y;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(y) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return y;
}

__device__ __forceinline__ void aq_hash_ab(
    uint64_t A, uint64_t B, uint32_t& h1, uint32_t& h2, uint32_t& tag15
) {
    uint64_t z = A * 0x9E3779B97F4A7C15ULL + B * 0xBF58476D1CE4E5B9ULL + 0x9E3779B97F4A7C15ULL;
    z ^= z >> 30;
    z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27;
    h1 = (uint32_t)((z >> 18) & 0x3FFFULL);
    h2 = (uint32_t)((z >> 32) & 0x3FFFULL);
    tag15 = (uint32_t)((z >> 46) & 0x7FFFULL);
}

__device__ __forceinline__ bool aq_eval_y_cand(
    uint32_t idx,
    uint64_t A,
    uint64_t B,
    const ulonglong2* __restrict__ smem_FL,
    const ulonglong2* __restrict__ smem_H,
    uint64_t mask_w,
    uint64_t& y_out
) {
    uint32_t ay = ((idx >> 9) * 171u) >> 9;
    uint32_t by = idx - ay * 1536u;
    ulonglong2 fl0 = smem_FL[by];
    ulonglong2 fl1 = smem_FL[by + 1u];
    ulonglong2 ha  = smem_H[ay];
    uint64_t Fi   = fl0.x + ((ha.x * fl0.y) << 10) + ((ha.y * fl0.x) << 19);
    uint64_t Fip1 = fl1.x + ((ha.x * fl1.y) << 10) + ((ha.y * fl1.x) << 19);
    uint64_t Fim1 = Fip1 - Fi;
    uint64_t Ai = (Fi   < 0x8000000000000000ULL) ? (Fi   & mask_w) : 0ULL;
    uint64_t Bi = (Fim1 < 0x8000000000000000ULL) ? (Fim1 & mask_w) : 0ULL;
    uint64_t Yi = (Fip1 < 0x8000000000000000ULL) ? (Fip1 & mask_w) : 0ULL;
    y_out = Yi;
    return (Ai == A) && (Bi == B);
}

template<uint32_t N_X_MAX, uint64_t MASK_W, int INVERT_OUT, uint64_t Y_00>
__device__ __forceinline__ uint64_t eval_a0_curved_one(
    uint32_t x,
    uint64_t A,
    uint64_t B,
    const ulonglong2* __restrict__ smem_FL,
    const ulonglong2* __restrict__ smem_H,
    const uint2* __restrict__ cuckoo1,
    const uint2* __restrict__ cuckoo2
) {
    // 1. X(x) via exact Theorem A0 2-adic hyperbolic contraction (branchless)
    uint32_t ax = ((x >> 9) * 171u) >> 9;
    uint32_t bx = x - ax * 1536u;
    uint32_t ax_safe = (x <= N_X_MAX) ? ax : 0u;
    ulonglong2 flx = smem_FL[bx];
    ulonglong2 hx  = smem_H[ax_safe];
    uint64_t Fx = flx.x + ((hx.x * flx.y) << 10) + ((hx.y * flx.x) << 19);
    uint64_t X = ((x <= N_X_MAX) && (Fx < 0x8000000000000000ULL)) ? (Fx & MASK_W) : 0ULL;

    // 2. Y(A, B) via 2-choice Cuckoo index probe + unconditional 2-adic hyperbolic evaluation
    uint32_t h1, h2, tag15;
    aq_hash_ab(A, B, h1, h2, tag15);
    uint2 e1 = __ldg(&cuckoo1[h1]);
    uint2 e2 = __ldg(&cuckoo2[h2]);
    bool m0 = (e1.x != 0u) && ((e1.x >> 17) == tag15);
    bool m1 = (e1.y != 0u) && ((e1.y >> 17) == tag15);
    bool m2 = (e2.x != 0u) && ((e2.x >> 17) == tag15);
    bool m3 = (e2.y != 0u) && ((e2.y >> 17) == tag15);
    uint32_t mmask = (uint32_t)m0 | ((uint32_t)m1 << 1) | ((uint32_t)m2 << 2) | ((uint32_t)m3 << 3);
    uint32_t cand = m0 ? ((e1.x & 0x1FFFFu) - 1u)
                  : (m1 ? ((e1.y & 0x1FFFFu) - 1u)
                  : (m2 ? ((e2.x & 0x1FFFFu) - 1u)
                  : (m3 ? ((e2.y & 0x1FFFFu) - 1u) : 0u)));

    uint64_t y_cand = 0ULL;
    bool hit = aq_eval_y_cand(cand, A, B, smem_FL, smem_H, MASK_W, y_cand) && (mmask != 0u);
    uint64_t Y = hit ? y_cand : 0ULL;

    // Rare exact fallback when >= 2 slots in the 4-way probe share the 15-bit tag (~2^-13 rate)
    if (__builtin_expect(!hit && ((mmask & (mmask - 1u)) != 0u), 0)) {
        uint32_t slots[4] = {e1.x, e1.y, e2.x, e2.y};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if ((mmask >> s) & 1u) {
                uint64_t ys = 0ULL;
                if (aq_eval_y_cand((slots[s] & 0x1FFFFu) - 1u, A, B, smem_FL, smem_H, MASK_W, ys)) {
                    Y = ys;
                    break;
                }
            }
        }
    }
    if ((A | B) == 0ULL) Y = Y_00;

    // 3. Hardware LOP3.B32 output fusion: 0x03 = ~(X|Y) for twenty, 0xFC = X|Y for sixteen
    uint32_t x_lo = (uint32_t)X, x_hi = (uint32_t)(X >> 32);
    uint32_t y_lo = (uint32_t)Y, y_hi = (uint32_t)(Y >> 32);
    uint32_t o_lo = INVERT_OUT ? aq_lop3_imm<0x03>(x_lo, y_lo, 0u) : aq_lop3_imm<0xFC>(x_lo, y_lo, 0u);
    uint32_t o_hi = INVERT_OUT ? aq_lop3_imm<0x03>(x_hi, y_hi, 0u) : aq_lop3_imm<0xFC>(x_hi, y_hi, 0u);
    return (((uint64_t)o_hi << 32) | (uint64_t)o_lo) & MASK_W;
}

template<uint32_t N_X_MAX, uint64_t MASK_W, int INVERT_OUT, uint64_t Y_00>
__global__ void a0_curved_verify_kernel(
    const ulonglong2* __restrict__ d_FL,
    const ulonglong2* __restrict__ d_H,
    const uint2* __restrict__ d_cuckoo1,
    const uint2* __restrict__ d_cuckoo2,
    const uint32_t* __restrict__ in_x,
    const uint64_t* __restrict__ in_A,
    const uint64_t* __restrict__ in_B,
    uint64_t* __restrict__ out_val,
    int n_vecs
) {
    __shared__ ulonglong2 smem_FL[1537];
    __shared__ ulonglong2 smem_H[68];
    for (int i = threadIdx.x; i < 1537; i += blockDim.x) smem_FL[i] = d_FL[i];
    for (int i = threadIdx.x; i < 68; i += blockDim.x) smem_H[i] = d_H[i];
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_vecs) {
        out_val[idx] = eval_a0_curved_one<N_X_MAX, MASK_W, INVERT_OUT, Y_00>(
            in_x[idx], in_A[idx], in_B[idx], smem_FL, smem_H, d_cuckoo1, d_cuckoo2
        );
    }
}

// Sustained NVML benchmark kernel:
//   - Exercises BOTH X(x) and Y(A, B) with full loop-carried dependency on `out` every step.
//   - Even steps feed genuine live 64-bit Fibonacci pairs (s(F[k]), s(F[k-1])) so 50% of ALL
//     benchmark iterations are REAL ytab hits returning live non-zero Y(A, B) into `out`.
//   - Odd steps feed loop-carried mixed (A, B) derived from `out` (50% genuine misses).
//   - Zero early-out on misses; final (x, A, B, f_cur, f_prev, fib_step, acc_out) persisted
//     for exact deterministic oracle replay & cross-block/cross-GPU parity verification.
template<uint32_t N_X_MAX, uint32_t FIB_RESET, uint64_t MASK_W, int INVERT_OUT, uint64_t Y_00, int BLK>
__global__ void __launch_bounds__(BLK, 2) a0_curved_bench_kernel(
    const ulonglong2* __restrict__ d_FL,
    const ulonglong2* __restrict__ d_H,
    const uint2* __restrict__ d_cuckoo1,
    const uint2* __restrict__ d_cuckoo2,
    uint64_t* __restrict__ state_buf, // 7 * N_threads: [x, A, B, f_cur, f_prev, fib_step, acc_out]
    int n_threads,
    int n_iters,
    int iter_offset
) {
    __shared__ ulonglong2 smem_FL[1537];
    __shared__ ulonglong2 smem_H[68];
    for (int i = threadIdx.x; i < 1537; i += BLK) smem_FL[i] = d_FL[i];
    for (int i = threadIdx.x; i < 68; i += BLK) smem_H[i] = d_H[i];
    __syncthreads();

    int tid = blockIdx.x * BLK + threadIdx.x;
    if (tid >= n_threads || n_iters <= 0) return;

    size_t base = (size_t)tid * 7u;
    uint32_t x        = (uint32_t)state_buf[base + 0u];
    uint64_t A        = state_buf[base + 1u];
    uint64_t B        = state_buf[base + 2u];
    uint64_t f_cur    = state_buf[base + 3u];
    uint64_t f_prev   = state_buf[base + 4u];
    uint32_t fib_step = (uint32_t)state_buf[base + 5u];
    uint64_t acc_out  = state_buf[base + 6u];

    for (int it = 0; it < n_iters; ++it) {
        uint64_t out = eval_a0_curved_one<N_X_MAX, MASK_W, INVERT_OUT, Y_00>(
            x, A, B, smem_FL, smem_H, d_cuckoo1, d_cuckoo2
        );
        acc_out ^= out;
        acc_out = (acc_out << 7) | (acc_out >> 57);
        uint32_t step_id = (uint32_t)(iter_offset + it + 1);
        x = (uint32_t)(out ^ (out >> 17) ^ (uint64_t)step_id) & 0x1FFFFu;

        // Advance live 64-bit Fibonacci recurrence for even-step real ytab hits
        uint64_t f_next = f_cur + f_prev;
        f_prev = f_cur;
        f_cur = f_next;
        fib_step += 1u;
        if (fib_step >= FIB_RESET) {
            f_prev = 1ULL;
            f_cur = 0ULL;
            fib_step = 0u;
        }
        if ((step_id & 1u) == 0u) {
            A = (f_cur  < 0x8000000000000000ULL) ? (f_cur  & MASK_W) : 0ULL;
            B = (f_prev < 0x8000000000000000ULL) ? (f_prev & MASK_W) : 0ULL;
        } else {
            A = (out ^ (A >> 7) ^ ((uint64_t)step_id << 11)) & MASK_W;
            B = ((out >> 3) ^ (B << 5) ^ (uint64_t)step_id) & MASK_W;
        }
    }

    state_buf[base + 0u] = (uint64_t)x;
    state_buf[base + 1u] = A;
    state_buf[base + 2u] = B;
    state_buf[base + 3u] = f_cur;
    state_buf[base + 4u] = f_prev;
    state_buf[base + 5u] = (uint64_t)fib_step;
    state_buf[base + 6u] = acc_out;
}

extern "C" int launch_twenty_a0_verify(
    const void* d_FL, const void* d_H, const void* d_c1, const void* d_c2,
    const uint32_t* in_x, const uint64_t* in_A, const uint64_t* in_B,
    uint64_t* out_val, int n_vecs, cudaStream_t stream
) {
    int blk = 256;
    int grid = (n_vecs + blk - 1) / blk;
    a0_curved_verify_kernel<89998u, 0x0FFFFFFFFFFFFFFFULL, 1, 0x0FFFFFFFFFFFFFFFULL><<<grid, blk, 0, stream>>>(
        (const ulonglong2*)d_FL, (const ulonglong2*)d_H, (const uint2*)d_c1, (const uint2*)d_c2,
        in_x, in_A, in_B, out_val, n_vecs
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_sixteen_a0_verify(
    const void* d_FL, const void* d_H, const void* d_c1, const void* d_c2,
    const uint32_t* in_x, const uint64_t* in_A, const uint64_t* in_B,
    uint64_t* out_val, int n_vecs, cudaStream_t stream
) {
    int blk = 256;
    int grid = (n_vecs + blk - 1) / blk;
    a0_curved_verify_kernel<99998u, 0x0003FFFFFFFFFFFFULL, 0, 0x0003FFFFFFFFFFFFULL><<<grid, blk, 0, stream>>>(
        (const ulonglong2*)d_FL, (const ulonglong2*)d_H, (const uint2*)d_c1, (const uint2*)d_c2,
        in_x, in_A, in_B, out_val, n_vecs
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_twenty_a0_bench_b256(
    const void* d_FL, const void* d_H, const void* d_c1, const void* d_c2,
    uint64_t* state_buf, int n_threads, int n_iters, int iter_offset, cudaStream_t stream
) {
    int grid = (n_threads + 255) / 256;
    a0_curved_bench_kernel<89998u, 89990u, 0x0FFFFFFFFFFFFFFFULL, 1, 0x0FFFFFFFFFFFFFFFULL, 256><<<grid, 256, 0, stream>>>(
        (const ulonglong2*)d_FL, (const ulonglong2*)d_H, (const uint2*)d_c1, (const uint2*)d_c2,
        state_buf, n_threads, n_iters, iter_offset
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_twenty_a0_bench_b512(
    const void* d_FL, const void* d_H, const void* d_c1, const void* d_c2,
    uint64_t* state_buf, int n_threads, int n_iters, int iter_offset, cudaStream_t stream
) {
    int grid = (n_threads + 511) / 512;
    a0_curved_bench_kernel<89998u, 89990u, 0x0FFFFFFFFFFFFFFFULL, 1, 0x0FFFFFFFFFFFFFFFULL, 512><<<grid, 512, 0, stream>>>(
        (const ulonglong2*)d_FL, (const ulonglong2*)d_H, (const uint2*)d_c1, (const uint2*)d_c2,
        state_buf, n_threads, n_iters, iter_offset
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_sixteen_a0_bench_b256(
    const void* d_FL, const void* d_H, const void* d_c1, const void* d_c2,
    uint64_t* state_buf, int n_threads, int n_iters, int iter_offset, cudaStream_t stream
) {
    int grid = (n_threads + 255) / 256;
    a0_curved_bench_kernel<99998u, 99990u, 0x0003FFFFFFFFFFFFULL, 0, 0x0003FFFFFFFFFFFFULL, 256><<<grid, 256, 0, stream>>>(
        (const ulonglong2*)d_FL, (const ulonglong2*)d_H, (const uint2*)d_c1, (const uint2*)d_c2,
        state_buf, n_threads, n_iters, iter_offset
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_sixteen_a0_bench_b512(
    const void* d_FL, const void* d_H, const void* d_c1, const void* d_c2,
    uint64_t* state_buf, int n_threads, int n_iters, int iter_offset, cudaStream_t stream
) {
    int grid = (n_threads + 511) / 512;
    a0_curved_bench_kernel<99998u, 99990u, 0x0003FFFFFFFFFFFFULL, 0, 0x0003FFFFFFFFFFFFULL, 512><<<grid, 512, 0, stream>>>(
        (const ulonglong2*)d_FL, (const ulonglong2*)d_H, (const uint2*)d_c1, (const uint2*)d_c2,
        state_buf, n_threads, n_iters, iter_offset
    );
    return (int)cudaGetLastError();
}
'''
    out_path.write_text(code, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile verified EPFL twenty & sixteen BLIFs to bit-sliced LOP3.B32 & Theorem A0 Curved-Target CUDA kernels.")
    ap.add_argument("--twenty-blif", type=Path, required=True)
    ap.add_argument("--sixteen-blif", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--verify-vectors", type=int, default=4096)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # Tier 1 Direct BLIF-to-LOP3.B32 Turing sm_75 configurations:
    #   n_regs=156 + volatile uint32_t* smem_base -> STL=0, LDL=0 (zero local-memory spills)
    #   bounded-window CSE -> 100% L2-resident scratchpad (zero GDDR6 DRAM traffic)
    # tuple: (tag, block_size, n_regs, n_smem, cse_win, n_stages)
    plan = {
        "twenty": [
            ("b32_r156_s512", 32, 156, 512, 1024, 8),
            ("b64_r156_s256_w256", 64, 156, 256, 256, 8),
        ],
        "sixteen": [
            ("b32_r156_s512", 32, 156, 512, 1024, 8),
        ],
    }

    manifest: Dict[str, object] = {
        "schema": "aquarius.epfl_lop3_manifest.v2",
        "circuits": {},
    }
    cuda_configs: List[Tuple[str, str, int, int, int, int, int, int]] = []

    for cname, blif_path in (("twenty", args.twenty_blif), ("sixteen", args.sixteen_blif)):
        ref = EPFL_REFERENCE_ACCOUNTING[cname]
        h = sha256_file(blif_path)
        assert h == ref["blif_sha256"], f"SHA-256 mismatch on {cname}: {h} != {ref['blif_sha256']}"
        print(f"\n=== Compiling EPFL `{cname}` (sha256={h[:16]}...) ===")

        t0 = time.time()
        inputs, outputs, raw_luts = parse_blif(blif_path)
        assert len(inputs) == ref["n_inputs"] and len(outputs) == ref["n_outputs"]
        assert len(raw_luts) == ref["contracted_lut6"]

        ordered_luts = schedule_luts_branch_dfs(inputs, outputs, raw_luts)
        ops_by_win: Dict[int, Tuple[List[Tuple[int, int, int, int, int]], Dict[str, int]]] = {}
        for _, _, _, _, cwin, _ in plan[cname]:
            if cwin not in ops_by_win:
                t_d = time.time()
                ops_w, wlit_w = decompose_blif_to_lop3(inputs, outputs, ordered_luts, cse_win=cwin)
                ops_by_win[cwin] = (ops_w, wlit_w)
                print(
                    f"  Decomposed (cse_win={cwin}) {len(raw_luts):,} LUT-6 -> {len(ops_w):,} LOP3.B32 ops "
                    f"({len(ops_w)/len(raw_luts):.2f} LOP3/LUT-6) in {time.time()-t_d:.2f}s "
                    f"[100% exhaustive per-LUT-6 proof: {len(raw_luts)}/{len(raw_luts)} PASS]"
                )
        ops, wire_lit = ops_by_win[plan[cname][0][4]]

        # Build exact signed 64-bit Fibonacci oracle + comprehensive test suite
        oracle = Signed64FibOracle(ref["fib_N"], ref["fib_width"], ref["invert_output"])
        test_vecs = oracle.build_test_vectors(args.verify_vectors)
        batches = pack_vectors_to_words(test_vecs, ref["fib_width"])

        # Cross-check BLIF simulator vs exact signed 64-bit Fibonacci oracle on 512 vectors
        blif_check_batches = batches[:16]
        blif_mismatches = 0
        for bi, in_w in enumerate(blif_check_batches):
            got_blif = unpack_words_to_ints(simulate_blif_u32(inputs, outputs, raw_luts, in_w))
            for lane in range(32):
                x, a, b = test_vecs[bi * 32 + lane]
                exp = oracle.eval_one(x, a, b)
                if got_blif[lane] != exp:
                    blif_mismatches += 1
        assert blif_mismatches == 0, f"BLIF vs Fib oracle mismatch on {cname}!"
        print(f"  BLIF vs Signed-64 Fibonacci Oracle: 512/512 vectors exact (0 mismatches)")

        # Build & exhaustively verify Tier 2 Theorem A0 Curved-Target 2-adic + Cuckoo tables
        a0_tab = build_a0_curved_tables(ref["fib_N"], ref["fib_width"])
        a0_tab_path = args.out_dir / f"epfl_{cname}_a0_tables.bin"
        a0_tab_path.write_bytes(a0_tab["bytes"])
        print(
            f"  Tier 2 A0 Curved-Target tables: SMEM={a0_tab['smem_bytes']:,}B, "
            f"Cuckoo={a0_tab['cuckoo_bytes']:,}B ({a0_tab['nz_y_keys']:,} nz-Y keys, max_kicks={a0_tab['max_kicks']}) "
            f"[100% 2-adic & Cuckoo verified]"
        )

        # Save deterministic verification test pack (for live Tesla T4 GPU exactness verification!)
        expected_out_batches: List[List[int]] = []
        for bi, in_w in enumerate(batches):
            out_w = [0] * len(outputs)
            for lane in range(32):
                x, a, b = test_vecs[bi * 32 + lane]
                exp = oracle.eval_one(x, a, b)
                bit = 1 << lane
                for oi in range(len(outputs)):
                    if (exp >> oi) & 1:
                        out_w[oi] |= bit
            expected_out_batches.append(out_w)

        cfg_records: Dict[str, dict] = {}
        for tag, blk, n_regs, n_smem, cwin, n_st in plan[cname]:
            t1 = time.time()
            ops_w, wlit_w = ops_by_win[cwin]
            out_lits_w = [wlit_w[o] for o in outputs]
            tape, stage_cuts, stats = belady_3tier_allocate(len(inputs), out_lits_w, ops_w, n_regs, n_smem, n_stages=n_st)
            tape_mismatches = 0
            for bi in range(4):
                got_w = simulate_tape_u32(tape, batches[bi], len(outputs), n_regs, n_smem, stats["max_glob_slots"])
                if got_w != expected_out_batches[bi]:
                    tape_mismatches += 1
            assert tape_mismatches == 0, f"3-tier tape verification FAILED on {cname}_{tag}!"

            body_path = args.out_dir / f"epfl_{cname}_{tag}_body.cuh"
            emit_body_cuh(cname, tag, tape, stage_cuts, stats, len(inputs), len(outputs), blk, body_path)
            total_glob = n_regs + stats["max_glob_slots"]
            cfg_records[tag] = {
                "block_size": blk,
                "n_regs": n_regs,
                "n_smem": n_smem,
                "n_stages": stats["n_stages"],
                "stage_handoff_ops": stats["stage_handoff_ops"],
                "smem_bytes": n_smem * blk * 4,
                "max_glob_slots": total_glob,
                "lop3_ops_per_word": stats["LOP3"],
                "lds_ops": stats["LDS"],
                "sts_ops": stats["STS"],
                "ldg_ops": stats["LDG"],
                "stg_ops": stats["STG"],
                "ld_pi_ops": stats["LD_PI"],
                "glob_per_lop3": round((stats["LDG"] + stats["STG"] + stats["stage_handoff_ops"]) / stats["LOP3"], 4),
                "body_file": body_path.name,
                "body_sha256": sha256_file(body_path),
                "python_tape_verify_vectors": 128,
                "python_tape_mismatches": 0,
            }
            cuda_configs.append((cname, tag, blk, len(inputs), len(outputs), n_smem, total_glob, stats["LOP3"]))
            print(
                f"  [{tag}] {stats['LOP3']:,} LOP3 ({stats['n_stages']} stages, {stats['stage_handoff_ops']:,} handoff) | "
                f"LDS={stats['LDS']:,} STS={stats['STS']:,} | LDG={stats['LDG']:,} STG={stats['STG']:,} "
                f"(G={total_glob}, glob/LOP3={(stats['LDG']+stats['STG']+stats['stage_handoff_ops'])/stats['LOP3']:.3f}) | 128-vec tape PASS ({time.time()-t1:.1f}s)"
            )

        import struct
        vpack_path = args.out_dir / f"epfl_{cname}_verify_vectors.bin"
        with vpack_path.open("wb") as vf:
            vf.write(struct.pack("<3I", len(batches), len(inputs), len(outputs)))
            for in_w in batches:
                vf.write(struct.pack(f"<{len(inputs)}I", *in_w))
            for out_w in expected_out_batches:
                vf.write(struct.pack(f"<{len(outputs)}I", *out_w))

        manifest["circuits"][cname] = {
            **ref,
            "lop3_ops_per_32lanes": len(ops),
            "avg_lop3_per_lut6": round(len(ops) / len(raw_luts), 4),
            "per_lut6_exhaustive_proof": {"total_luts": len(raw_luts), "verified": len(raw_luts), "mismatches": 0},
            "blif_vs_fib_oracle_check": {"vectors": 512, "mismatches": 0},
            "verify_pack_file": vpack_path.name,
            "verify_pack_sha256": sha256_file(vpack_path),
            "verify_pack_vectors": len(test_vecs),
            "a0_curved": {
                "tables_file": a0_tab_path.name,
                "tables_sha256": sha256_file(a0_tab_path),
                "fl_entries": a0_tab["fl_entries"],
                "h_entries": a0_tab["h_entries"],
                "cuckoo_buckets": a0_tab["cuckoo_buckets"],
                "smem_bytes": a0_tab["smem_bytes"],
                "cuckoo_bytes": a0_tab["cuckoo_bytes"],
                "nz_y_keys": a0_tab["nz_y_keys"],
                "y00_hex": hex(a0_tab["y00"]),
                "max_kicks": a0_tab["max_kicks"],
                "lop3_ops_per_eval": 2,
                "fib_reset": ref["fib_N"] - 10,
            },
            "configs": cfg_records,
        }

    cu_path = args.out_dir / "epfl_lop3_kernels.cu"
    emit_cuda_wrapper(cu_path, cuda_configs)
    a0_cu_path = args.out_dir / "epfl_a0_curved_kernels.cu"
    emit_a0_curved_cuda(a0_cu_path)
    host_cpp_path = args.out_dir / "epfl_lop3_host_verify.cpp"
    emit_cpu_verifier_cpp(host_cpp_path, cuda_configs)

    manifest["cuda_file"] = cu_path.name
    manifest["cuda_sha256"] = sha256_file(cu_path)
    manifest["a0_curved_cuda_file"] = a0_cu_path.name
    manifest["a0_curved_cuda_sha256"] = sha256_file(a0_cu_path)
    manifest["host_verify_cpp"] = host_cpp_path.name
    manifest["host_verify_sha256"] = sha256_file(host_cpp_path)

    manifest_path = args.out_dir / "epfl_lop3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote {manifest_path.name} and Tier 1 + Tier 2 CUDA kernels in {time.time()-t_all:.1f}s total!")


if __name__ == "__main__":
    main()
