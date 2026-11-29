#!/usr/bin/env python3
"""Algorithmic SCC + topological leveliser and CPU verifier for the 200-junction Aquarius Fibonacci netlist."""
from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple


def load_netlist(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tarjan_scc(n: int, adj: Dict[int, List[int]]) -> List[List[int]]:
    index_counter = [0]
    stack: List[int] = []
    on_stack = [False] * n
    indices = [-1] * n
    lowlink = [0] * n
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        indices[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj.get(v, []):
            if indices[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs


def levelise_phase(spec: dict, phi1: int, phi2: int) -> List[List[int]]:
    """Levelise the 200-junction netlist for one clock phase (phi1, phi2).

    For a Theorem A10 NAND junction (theta = 0.5 dP), an input tied to a clock line at 0
    forces the output to 1 independent of the other input, breaking the inter-latch
    global feedback cycle cleanly within that phase. Within the resulting graph, each
    cross-coupled 2-junction SR latch forms a 2-node SCC:
      - Inactive (holding) SR latches whose inputs are gated off settle in 1 pass.
      - Active (sampling) SR latches settle in 2 parallel passes.
    Every junction in the 200-junction netlist is evaluated in every phase.
    """
    n = spec["junctionCount"]
    junctions = spec["junctions"]
    idx_phi1 = spec["idxPhi1"]
    idx_phi2 = spec["idxPhi2"]
    clk_off = idx_phi2 if phi2 == 0 else idx_phi1

    # Identify junctions directly gated off by clk_off == 0
    gated_off = set()
    for j in junctions:
        if j["inA"] == clk_off or j["inB"] == clk_off:
            gated_off.add(j["id"])

    # Build directed dependency graph: u -> v means v depends on u in this phase.
    # For a gated-off junction v (whose other input is masked by clk_off=0), omit its
    # data edge from non-gated-off junctions (keep edges among gated-off junctions like Ss -> Rs).
    fwd: Dict[int, List[int]] = defaultdict(list)
    preds: Dict[int, List[int]] = defaultdict(list)
    for j in junctions:
        vid = j["id"]
        for inp in (j["inA"], j["inB"]):
            if inp < n:
                if vid in gated_off and inp not in gated_off:
                    continue
                fwd[inp].append(vid)
                preds[vid].append(inp)

    sccs = tarjan_scc(n, fwd)
    node_to_scc = {}
    for sid, comp in enumerate(sccs):
        for u in comp:
            node_to_scc[u] = sid

    # Build condensed DAG of SCCs
    n_scc = len(sccs)
    scc_fwd: Dict[int, set] = defaultdict(set)
    scc_indeg = [0] * n_scc
    for u in range(n):
        su = node_to_scc[u]
        for v in fwd[u]:
            sv = node_to_scc[v]
            if su != sv and sv not in scc_fwd[su]:
                scc_fwd[su].add(sv)
                scc_indeg[sv] += 1

    # Kahn topological level assignment (longest-path depth in condensed DAG)
    scc_depth = [0] * n_scc
    q = deque(sid for sid in range(n_scc) if scc_indeg[sid] == 0)
    visited = 0
    while q:
        su = q.popleft()
        visited += 1
        for sv in sorted(scc_fwd[su]):
            if scc_depth[su] + 1 > scc_depth[sv]:
                scc_depth[sv] = scc_depth[su] + 1
            scc_indeg[sv] -= 1
            if scc_indeg[sv] == 0:
                q.append(sv)
    assert visited == n_scc, f"Condensed graph still has cycle! visited={visited}/{n_scc}"

    # Group SCCs by topological depth; expand active 2-node SR SCCs into 2 sequential parallel levels
    by_depth: Dict[int, List[int]] = defaultdict(list)
    for sid, d in enumerate(scc_depth):
        by_depth[d].append(sid)

    levels: List[List[int]] = []
    for d in sorted(by_depth.keys()):
        sids = by_depth[d]
        pass1: List[int] = []
        pass2: List[int] = []
        for sid in sids:
            comp = sccs[sid]
            pass1.extend(comp)
            if len(comp) > 1:
                # Check if any external predecessor of this SR latch SCC is NOT gated off (active latch)
                ext_preds = [
                    p for u in comp for p in preds[u] if node_to_scc[p] != sid
                ]
                is_active = any(p not in gated_off for p in ext_preds)
                if is_active:
                    pass2.extend(comp)
        levels.append(sorted(pass1))
        if pass2:
            levels.append(sorted(pass2))

    # Sanity check: all 200 junctions appear at least once
    covered = set(j for lvl in levels for j in lvl)
    assert len(covered) == n, f"Expected {n} junctions, covered {len(covered)}"
    return levels


def compile_phase_ops(spec: dict, levels: List[List[int]]) -> List[Tuple[int, int, int, int, int, int, int]]:
    """Compile levelised phase into a flat op list of (kind, out0, a0, b0, out1, a1, b1).

    kind == 0: single combinational junction (out0 = A10(a0, b0))
    kind == 1: synchronous cross-coupled 2-junction SR pair (reads all 4 inputs before writing out0, out1)
    """
    junctions = spec["junctions"]
    ops: List[Tuple[int, int, int, int, int, int, int]] = []
    for lvl in levels:
        lvl_set = set(lvl)
        used = set()
        for jid in lvl:
            if jid in used:
                continue
            j = junctions[jid]
            # Check if j has a mutual dependency with another node in this same level
            partner = None
            for inp in (j["inA"], j["inB"]):
                if inp in lvl_set and inp != jid:
                    jp = junctions[inp]
                    if jid in (jp["inA"], jp["inB"]):
                        partner = inp
                        break
            if partner is not None:
                jp = junctions[partner]
                ops.append((1, jid, j["inA"], j["inB"], partner, jp["inA"], jp["inB"]))
                used.add(jid)
                used.add(partner)
            else:
                # Verify no other intra-level dependency exists
                assert j["inA"] not in lvl_set and j["inB"] not in lvl_set, (
                    f"Unexpected intra-level dependency for junction {jid}"
                )
                ops.append((0, jid, j["inA"], j["inB"], 0, 0, 0))
                used.add(jid)
    return ops


def eval_ops_phase_cpu(
    spec: dict,
    outputs: List[int],
    ops: List[Tuple[int, int, int, int, int, int, int]],
    phi1: int,
    phi2: int,
) -> int:
    outputs[spec["idxConst0"]] = 0
    outputs[spec["idxConst1"]] = 1
    outputs[spec["idxPhi1"]] = phi1
    outputs[spec["idxPhi2"]] = phi2
    evals = 0
    for kind, out0, a0, b0, out1, a1, b1 in ops:
        if kind == 0:
            y0 = 1 if ((outputs[a0] + outputs[b0]) / 3.0) < 0.5 else 0
            outputs[out0] = y0
            evals += 1
        else:
            y0 = 1 if ((outputs[a0] + outputs[b0]) / 3.0) < 0.5 else 0
            y1 = 1 if ((outputs[a1] + outputs[b1]) / 3.0) < 0.5 else 0
            outputs[out0] = y0
            outputs[out1] = y1
            evals += 2
    return evals


def eval_levelised_phase_cpu(spec: dict, outputs: List[int], levels: List[List[int]], phi1: int, phi2: int) -> None:
    outputs[spec["idxConst0"]] = 0
    outputs[spec["idxConst1"]] = 1
    outputs[spec["idxPhi1"]] = phi1
    outputs[spec["idxPhi2"]] = phi2
    junctions = spec["junctions"]
    for lvl in levels:
        # Parallel synchronous evaluation of all junctions in this level
        new_vals = []
        for jid in lvl:
            j = junctions[jid]
            a = outputs[j["inA"]]
            b = outputs[j["inB"]]
            pj = (a + b) / 3.0
            y = 1 if pj < 0.5 else 0
            new_vals.append((jid, y))
        for jid, y in new_vals:
            outputs[jid] = y


def create_init_state(spec: dict, init_a: int = 0, init_b: int = 1) -> List[int]:
    outputs = [0] * spec["totalSignals"]
    outputs[spec["idxConst0"]] = 0
    outputs[spec["idxConst1"]] = 1
    outputs[spec["idxPhi1"]] = 0
    outputs[spec["idxPhi2"]] = 0
    for i in range(8):
        a_bit = (init_a >> i) & 1
        b_bit = (init_b >> i) & 1
        base_a = i * 8
        outputs[base_a + 0] = 1
        outputs[base_a + 1] = 1
        outputs[base_a + 2] = a_bit
        outputs[base_a + 3] = 1 - a_bit
        outputs[base_a + 4] = 1
        outputs[base_a + 5] = 1
        outputs[base_a + 6] = a_bit
        outputs[base_a + 7] = 1 - a_bit

        base_b = 64 + i * 8
        outputs[base_b + 0] = 1
        outputs[base_b + 1] = 1
        outputs[base_b + 2] = b_bit
        outputs[base_b + 3] = 1 - b_bit
        outputs[base_b + 4] = 1
        outputs[base_b + 5] = 1
        outputs[base_b + 6] = b_bit
        outputs[base_b + 7] = 1 - b_bit

    # Settle adder at (0, 0) using Phase 2 levels (or 28 rounds)
    junctions = spec["junctions"]
    for _ in range(28):
        nxt = outputs[:]
        for j in junctions:
            a = outputs[j["inA"]]
            b = outputs[j["inB"]]
            nxt[j["id"]] = 1 if ((a + b) / 3.0) < 0.5 else 0
        outputs = nxt
    return outputs


def read_regs(spec: dict, outputs: List[int]) -> Tuple[int, int, int]:
    a = sum((outputs[spec["regAQ"][i]] << i) for i in range(8))
    b = sum((outputs[spec["regBQ"][i]] << i) for i in range(8))
    s = sum((outputs[spec["adderSum"][i]] << i) for i in range(8))
    return a, b, s


def verify_all_a10(spec: dict, outputs: List[int]) -> int:
    mismatches = 0
    for j in spec["junctions"]:
        a = outputs[j["inA"]]
        b = outputs[j["inB"]]
        y = 1 if ((a + b) / 3.0) < 0.5 else 0
        if outputs[j["id"]] != y:
            mismatches += 1
    return mismatches


def main() -> None:
    spec_path = Path(__file__).resolve().parent / "fib_netlist.json"
    spec = load_netlist(spec_path)
    p1 = levelise_phase(spec, phi1=1, phi2=0)
    p2 = levelise_phase(spec, phi1=0, phi2=1)

    evals_p1 = sum(len(lvl) for lvl in p1)
    evals_p2 = sum(len(lvl) for lvl in p2)
    print(f"Phase 1: {len(p1)} levels, {evals_p1} junction evaluations: {[len(l) for l in p1]}")
    print(f"Phase 2: {len(p2)} levels, {evals_p2} junction evaluations: {[len(l) for l in p2]}")
    print(f"Total per Fibonacci tick: {evals_p1 + evals_p2} junction evaluations")

    outputs = create_init_state(spec, 0, 1)
    a, b, s = read_regs(spec, outputs)
    assert (a, b, s) == (0, 1, 1), f"Init mismatch: {(a, b, s)}"
    assert verify_all_a10(spec, outputs) == 0

    ref_a, ref_b = 0, 1
    for k in range(1, 1001):
        eval_levelised_phase_cpu(spec, outputs, p1, 1, 0)
        assert verify_all_a10(spec, outputs) == 0, f"A10 mismatch after Phase 1 at tick {k}"
        eval_levelised_phase_cpu(spec, outputs, p2, 0, 1)
        assert verify_all_a10(spec, outputs) == 0, f"A10 mismatch after Phase 2 at tick {k}"

        ref_a, ref_b = ref_b, (ref_a + ref_b) & 0xFF
        a, b, s = read_regs(spec, outputs)
        assert a == ref_a and b == ref_b and s == ((ref_a + ref_b) & 0xFF), (
            f"Tick {k}: got ({a}, {b}, {s}), expected ({ref_a}, {ref_b}, {(ref_a+ref_b)&0xFF})"
        )

    print(f"PASS: 1,000 ticks bit-exact against F(k) mod 256 (final A={a}, B={b}, Sum={s}) and 200/200 A10 audit on both phases!")

    # Also verify compiled flat op stream matches identically over 1,000 ticks
    ops1 = compile_phase_ops(spec, p1)
    ops2 = compile_phase_ops(spec, p2)
    outputs_ops = create_init_state(spec, 0, 1)
    ref_a, ref_b = 0, 1
    for k in range(1, 1001):
        e1 = eval_ops_phase_cpu(spec, outputs_ops, ops1, 1, 0)
        assert e1 == evals_p1
        assert verify_all_a10(spec, outputs_ops) == 0
        e2 = eval_ops_phase_cpu(spec, outputs_ops, ops2, 0, 1)
        assert e2 == evals_p2
        assert verify_all_a10(spec, outputs_ops) == 0
        ref_a, ref_b = ref_b, (ref_a + ref_b) & 0xFF
        ao, bo, so = read_regs(spec, outputs_ops)
        assert (ao, bo, so) == (ref_a, ref_b, (ref_a + ref_b) & 0xFF)
    assert outputs_ops == outputs
    print(f"PASS: Compiled op stream ({len(ops1)} ops P1, {len(ops2)} ops P2, {evals_p1 + evals_p2} evals/tick) bit-exact over 1,000 ticks!")


if __name__ == "__main__":
    main()
