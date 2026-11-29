#!/usr/bin/env python3
"""
Aquarius Theorem A14 Reversible Network (S_1, S_2, and Multi-Swap Error Scaling) at 300 K.

Builds a 3D-calibrated, complex-modal reduced-order FSI network model directly from the live
3D staggered-MAC FSI runs in jobs/a14_network_3d/a14_network_3d_results.json, validates it
1-to-1 against:
  - all 8 full-3D end-to-end S_1 (compute -> copy -> uncompute) runs, and
  - the k = 1..7 live 3D consecutive-swap error-growth chains (C = 1 and C = 0),
then evaluates:
  1. All 64 (program, input) combinations of S_2 (16 programs x 4 inputs, 7 CSWAPs/cycle,
     5 clock stages: Layer-1 Compute -> Layer-2 Compute -> Copy -> Layer-2 Uncompute ->
     Layer-1 Uncompute), counting every joule of active gate fluid loss, switching loss,
     idle tree-wire hold loss, and input-register hold loss.
  2. Error growth with swap count k = 1..15 (linear irreversible viscous/thermal/wall decay
     vs. quadratic coherent phase-detuning leakage), plus S_1 / S_2 / S_3 depth scaling.
  3. Global best per-gate modal energy transfer reachable while staying strictly under
     k_B T ln 2 = 2.8710 zJ at 300 K (comparing Design A 3D vs. full co-optimized ceiling).

Outputs:
  data/a14_network_300k.json
"""
from __future__ import annotations

import cmath
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from cooptimize_controlled_swap_300k import eval_contactless_switch_on_monolith, eval_decoupled_monolith  # noqa: E402
from gate_energy_budget import E_LANDAUER, K_B, T_300  # noqa: E402


E_LANDAUER_ZJ = E_LANDAUER * 1e21      # 2.870979 zJ
E_0_SNR10_ZJ = 50.0 * K_B * T_300 * 1e21  # 207.09735 zJ


class CalibratedGate3DModel:
    """
    Exact 2-mode (symmetric/antisymmetric) complex propagator calibrated directly from
    live 3D FSI basis runs and 7-swap 3D chains of Design A.

    On a two-wire complex state (z1, z2) with |z_i|^2 = E_i / E_0:
      s = (z1 + z2)/2,  d = (z1 - z2)/2
      C = 1 (OPEN swap):  s' = lam_p1 * s,   d' = -lam_m1 * d
      C = 0 (LOCKED id):  s' = lam_p0 * s,   d' =  lam_m0 * d
      Idle 1-wire hold:   z' = lam_idle * z
    Exact orthogonal dissipation per gate:
      E_fl(z1, z2; C) = 2 |s|^2 E_fl_sym_C + 2 |d|^2 E_fl_anti_C
    """

    def __init__(self, res3d: Dict[str, object]) -> None:
        basis = res3d["basis_3d"]
        c1_chain = res3d["error_growth_c1_3d"]
        c0_chain = res3d["error_growth_c0_3d"]
        net_op = res3d["network_operating_gate"]
        cal = res3d["calibrated_design_a"]

        self.E_sw_tot_zJ = float(net_op["E_sw_tot_zJ"])
        self.E_mech_zJ = float(net_op["E_mech_zJ"])
        self.E_ctrl_unit_zJ = float(net_op["E_ctrl_zJ"])
        self.E_other_sw_zJ = float(net_op["E_nonadiab_zJ"]) + float(net_op["E_vac_gas_zJ"])
        self.E_idle_1wire_zJ = float(cal["E_idle_hold_1wire_zJ"])
        self.t_sw_us = float(net_op["t_sw_us"])
        self.T_clk_ms = float(cal["T_clk_ms"])
        self.T_gate_ms = float(net_op["T_gate_ms"])

        # Pure symmetric mode energy survival over 1 gate period (from C1_11 and C0_11, E_init = 2 E0)
        # Note: C1_11 has E_D1 + E_D2 = 2 * |lam_p1|^2
        r_p1_sq = 0.5 * (float(basis["C1_11"]["E_D1_over_E0"]) + float(basis["C1_11"]["E_D2_over_E0"]))
        r_p0_sq = 0.5 * (float(basis["C0_11"]["E_D1_over_E0"]) + float(basis["C0_11"]["E_D2_over_E0"]))
        # Pure antisymmetric mode energy survival over 1 OPEN swap (from C1_1m1, E_init = 2 E0)
        r_m1_sq = 0.5 * (float(basis["C1_1m1"]["E_D1_over_E0"]) + float(basis["C1_1m1"]["E_D2_over_E0"]))

        # Fit exact fresh-septum (k=1) antisymmetric gain (rm1_fresh, dphi_1_fresh) directly from C1_10!
        # On k=1 (fresh undeflected septum, xs=xs_lock=0): E_D2 = 0.25*(rp1^2 + rm^2 + 2 rp1 rm cos(dp)),
        # E_D1 = 0.25*(rp1^2 + rm^2 - 2 rp1 rm cos(dp))!
        rp1 = math.sqrt(max(r_p1_sq, 1e-12))
        rm1_basis = math.sqrt(max(r_m1_sq, 1e-12))
        rp0 = math.sqrt(max(r_p0_sq, 1e-12))
        e_d2_1 = float(basis["C1_10"]["E_D2_over_E0"])
        e_d1_1 = float(basis["C1_10"]["E_D1_over_E0"])
        # Exact closed-form inversion of (E_D2, E_D1) for fresh septum:
        rm1_fresh_sq = max(2.0 * (e_d2_1 + e_d1_1) - r_p1_sq, 1e-12)
        self.rm1_fresh = math.sqrt(rm1_fresh_sq)
        cos_dp1 = max(-1.0, min(1.0, (e_d2_1 - e_d1_1) / (rp1 * self.rm1_fresh)))
        self.dphi_1_fresh = math.acos(cos_dp1)

        # Fit chained-septum (k >= 2, opening from finite-alpha loaded septum) gain (rm1_chain, dphi_1_chain)
        # by least squares against k = 2..7 of the live 3D C=1 chain!
        best_err = 1e99
        best_params = (rm1_basis, self.dphi_1_fresh)
        for rm_try in np.linspace(0.90, 1.00, 101):
            for dp_try in np.linspace(0.0, 0.25, 251):
                sse = 0.0
                for row in c1_chain:
                    k = int(row["k_swaps"])
                    if k < 2:
                        continue
                    rm_k = self.rm1_fresh * (rm_try ** (k - 1))
                    ph_k = self.dphi_1_fresh + (k - 1) * dp_try
                    e_t_pred = 0.25 * (rp1 ** (2 * k) + rm_k ** 2 + 2.0 * (rp1 ** k) * rm_k * math.cos(ph_k))
                    e_w_pred = 0.25 * (rp1 ** (2 * k) + rm_k ** 2 - 2.0 * (rp1 ** k) * rm_k * math.cos(ph_k))
                    sse += (100.0 * e_t_pred - float(row["modal_E_target_pct"])) ** 2
                    sse += (100.0 * e_w_pred - float(row["modal_E_wrong_rail_pct"])) ** 2
                if sse < best_err:
                    best_err = sse
                    best_params = (float(rm_try), float(dp_try))
        self.rm1_eff, self.dphi_1 = best_params
        self.rp1 = rp1
        self.lam_p1 = complex(rp1, 0.0)
        self.lam_m1_fresh = cmath.rect(self.rm1_fresh, self.dphi_1_fresh)
        self.lam_m1 = cmath.rect(self.rm1_eff, self.dphi_1)

        # Fit (rm0_eff, dphi_0) by least squares against the live 3D 7-cycle C=0 chain,
        # and exact single-cycle C0_10 gain for fresh Copy C=0!
        e_d1_0 = float(basis["C0_10"]["E_D1_over_E0"])
        e_d2_0 = float(basis["C0_10"]["E_D2_over_E0"])
        rm0_fresh_sq = max(2.0 * (e_d1_0 + e_d2_0) - r_p0_sq, 1e-12)
        self.rm0_fresh = math.sqrt(rm0_fresh_sq)
        self.dphi_0_fresh = math.acos(max(-1.0, min(1.0, (e_d1_0 - e_d2_0) / (rp0 * self.rm0_fresh))))

        best_err0 = 1e99
        best_p0 = (rp0, 0.18)
        for rm0_try in np.linspace(0.92, 1.00, 81):
            for dp0_try in np.linspace(0.0, 0.40, 401):
                sse = 0.0
                for row in c0_chain:
                    k = int(row["k_swaps"])
                    e_ret_pred = 0.25 * (rp0 ** (2 * k) + rm0_try ** (2 * k) + 2.0 * ((rp0 * rm0_try) ** k) * math.cos(k * dp0_try))
                    e_lk_pred = 0.25 * (rp0 ** (2 * k) + rm0_try ** (2 * k) - 2.0 * ((rp0 * rm0_try) ** k) * math.cos(k * dp0_try))
                    sse += (100.0 * e_ret_pred - float(row["modal_E_return_pct"])) ** 2
                    sse += (100.0 * e_lk_pred - float(row["modal_E_leak_pct"])) ** 2
                if sse < best_err0:
                    best_err0 = sse
                    best_p0 = (float(rm0_try), float(dp0_try))
        self.rm0_eff, self.dphi_0 = best_p0
        self.rp0 = rp0
        self.lam_p0 = complex(rp0, 0.0)
        self.lam_m0_fresh = cmath.rect(self.rm0_fresh, self.dphi_0_fresh)
        self.lam_m0 = cmath.rect(self.rm0_eff, self.dphi_0)

        # Idle 1-wire hold survival factor over T_clk
        self.lam_idle = complex(math.sqrt(max(1.0 - self.E_idle_1wire_zJ / E_0_SNR10_ZJ, 1e-12)), 0.0)

        # Exact orthogonal fluid dissipation per E0 of symmetric / antisymmetric mode
        # From C1_11 (2*E0 sym): E_fl_sym_1 = 0.5 * E_fl(C1_11)
        # From C1_1m1 (2*E0 anti): E_fl_anti_1 = 0.5 * E_fl(C1_1m1)
        self.E_fl_sym_1 = 0.5 * float(basis["C1_11"]["E_diss_stage_zJ"])
        self.E_fl_anti_1 = 0.5 * float(basis["C1_1m1"]["E_diss_stage_zJ"])
        self.E_fl_sym_0 = 0.5 * float(basis["C0_11"]["E_diss_stage_zJ"])
        # From C0_10 (0.5 sym + 0.5 anti): E_fl_anti_0 = 2 * E_fl(C0_10) - E_fl_sym_0
        self.E_fl_anti_0 = max(self.E_fl_sym_0, 2.0 * float(basis["C0_10"]["E_diss_stage_zJ"]) - self.E_fl_sym_0)

    def apply_cswap(self, z1: complex, z2: complex, ctrl: int, ctrl_energy_scale: float = 1.0, fresh_septum: bool = False) -> Tuple[complex, complex, float, float]:
        """Apply one calibrated Design A CSWAP gate. Returns (z1', z2', E_fl_zJ, E_sw_zJ)."""
        s = 0.5 * (z1 + z2)
        d = 0.5 * (z1 - z2)
        if ctrl == 1:
            s_n = self.lam_p1 * s
            d_n = -(self.lam_m1_fresh if fresh_septum else self.lam_m1) * d
            e_fl = 2.0 * (abs(s) ** 2) * self.E_fl_sym_1 + 2.0 * (abs(d) ** 2) * self.E_fl_anti_1
            e_sw = self.E_mech_zJ + self.E_other_sw_zJ + self.E_ctrl_unit_zJ * ctrl_energy_scale
        else:
            s_n = self.lam_p0 * s
            d_n = (self.lam_m0_fresh if fresh_septum else self.lam_m0) * d
            e_fl = 2.0 * (abs(s) ** 2) * self.E_fl_sym_0 + 2.0 * (abs(d) ** 2) * self.E_fl_anti_0
            e_sw = 0.0
        return (s_n + d_n), (s_n - d_n), e_fl, e_sw

    def apply_idle(self, z: complex) -> Tuple[complex, float]:
        """Apply 1 clock-period locked idle hold on a single wire."""
        e_fl = (abs(z) ** 2) * self.E_idle_1wire_zJ
        return self.lam_idle * z, e_fl

    def run_S1(self, p0: int, p1: int, a0: int) -> Dict[str, object]:
        """Run S_1 compute -> copy -> uncompute (3 CSWAPs, 3 clock stages) in reduced model."""
        z0, z1 = complex(float(p0), 0.0), complex(float(p1), 0.0)
        y0, y1 = complex(0.0, 0.0), complex(1.0, 0.0)
        root_ideal = p1 if a0 == 1 else p0

        # Stage 1: Compute (fresh septum at t=0)
        z0, z1, e_fl_1, e_sw_1 = self.apply_cswap(z0, z1, a0, fresh_septum=True)
        e_root = abs(z0) ** 2
        c_copy = 1 if e_root >= 0.25 else 0
        assert c_copy == root_ideal

        # Stage 2: Copy (fresh Block Y septum; Block P holds locked as a pair for 1 period!)
        y0, y1, e_fl_cp, e_sw_cp = self.apply_cswap(y0, y1, c_copy, ctrl_energy_scale=e_root, fresh_septum=True)
        z0, z1, e_fl_hP, _ = self.apply_cswap(z0, z1, 0, fresh_septum=False)

        # Stage 3: Uncompute (loaded septum on Block P)
        z0, z1, e_fl_3, e_sw_3 = self.apply_cswap(z0, z1, a0, fresh_septum=False)

        copy_fid = 100.0 * (abs(y0) ** 2 if root_ideal == 1 else abs(y1) ** 2)
        copy_leak = 100.0 * (abs(y1) ** 2 if root_ideal == 1 else abs(y0) ** 2)
        E_init = float(p0 + p1)
        if E_init > 0.0:
            e_ok = (abs(z0) ** 2 if p0 == 1 else 0.0) + (abs(z1) ** 2 if p1 == 1 else 0.0)
            e_bad = (abs(z0) ** 2 if p0 == 0 else 0.0) + (abs(z1) ** 2 if p1 == 0 else 0.0)
            prog_fid = 100.0 * e_ok / E_init
            prog_err = 100.0 * e_bad / E_init
        else:
            prog_fid = 100.0
            prog_err = 100.0 * (abs(z0) ** 2 + abs(z1) ** 2)

        e_act = e_fl_1 + e_fl_hP + e_fl_3 + e_fl_cp + e_sw_1 + e_sw_cp + e_sw_3
        e_in = (3.0 * self.E_idle_1wire_zJ) if a0 == 1 else 0.0
        return {
            "program": f"{p0}{p1}", "a0": a0, "root_ideal": root_ideal,
            "copy_E_fidelity_pct": copy_fid, "copy_E_leak_pct": copy_leak,
            "prog_restored_E_pct": prog_fid, "prog_wrong_E_pct": prog_err,
            "E_cycle_active_zJ": e_act,
            "E_cycle_active_kTln2": e_act / E_LANDAUER_ZJ,
            "E_per_cswap_active_kTln2": (e_act / 3.0) / E_LANDAUER_ZJ,
            "E_input_hold_zJ": e_in,
            "E_cycle_total_with_in_zJ": e_act + e_in,
            "E_per_cswap_with_in_kTln2": ((e_act + e_in) / 3.0) / E_LANDAUER_ZJ,
        }

    def run_S2(self, p00: int, p10: int, p01: int, p11: int, a0: int, a1: int) -> Dict[str, object]:
        """
        Run S_2 compute -> copy -> uncompute (7 CSWAPs across 5 clock stages) matching
        Theorem A14 (Aquarius/Reversible.lean swapNet 2):
          Stage 1 (Layer 1 Compute): cswap(a0, P00, P10) -> (L0, L1); cswap(a0, P01, P11) -> (R0, R1)
          Stage 2 (Layer 2 Compute): cswap(a1, L0, R0) -> (Root, M1); L1, R1 idle hold
          Stage 3 (Copy):            cswap(Root, Y0=0, Y1=1) -> (Y0', Y1'); Root, M1, L1, R1 idle hold
          Stage 4 (Layer 2 Uncomp):  cswap(a1, Root, M1) -> (L0', R0'); L1, R1 idle hold
          Stage 5 (Layer 1 Uncomp):  cswap(a0, L0', L1) -> (P00', P10'); cswap(a0, R0', R1) -> (P01', P11')
        """
        z00, z10 = complex(float(p00), 0.0), complex(float(p10), 0.0)
        z01, z11 = complex(float(p01), 0.0), complex(float(p11), 0.0)
        y0, y1 = complex(0.0, 0.0), complex(1.0, 0.0)
        table = {(0, 0): p00, (1, 0): p10, (0, 1): p01, (1, 1): p11}
        root_ideal = table[(a0, a1)]

        # Stage 1: Layer 1 Compute (2 parallel fresh-septum CSWAPs controlled by a0)
        L0, L1, e_fl_1a, e_sw_1a = self.apply_cswap(z00, z10, a0, fresh_septum=True)
        R0, R1, e_fl_1b, e_sw_1b = self.apply_cswap(z01, z11, a0, fresh_septum=True)

        # Stage 2: Layer 2 Compute (fresh Layer-2 septum controlled by a1; L1 and R1 idle hold)
        Root, M1, e_fl_2, e_sw_2 = self.apply_cswap(L0, R0, a1, fresh_septum=True)
        L1, e_h_2a = self.apply_idle(L1)
        R1, e_h_2b = self.apply_idle(R1)

        # Stage 3: Copy (fresh Copy septum controlled by physical Root; all 4 tree wires hold locked)
        e_root = abs(Root) ** 2
        c_copy = 1 if e_root >= 0.25 else 0
        assert c_copy == root_ideal, f"S2 logical error on p=({p00},{p10},{p01},{p11}), a=({a0},{a1})"
        y0, y1, e_fl_cp, e_sw_cp = self.apply_cswap(y0, y1, c_copy, ctrl_energy_scale=e_root, fresh_septum=True)
        # During Copy, (Root, M1) sit locked across their Layer-2 neck and L1, R1 sit in idle cavities
        Root, M1, e_h_3r, _ = self.apply_cswap(Root, M1, 0)
        L1, e_h_3a = self.apply_idle(L1)
        R1, e_h_3b = self.apply_idle(R1)

        # Stage 4: Layer 2 Uncompute (1 CSWAP controlled by a1; L1, R1 idle hold)
        L0p, R0p, e_fl_4, e_sw_4 = self.apply_cswap(Root, M1, a1)
        L1, e_h_4a = self.apply_idle(L1)
        R1, e_h_4b = self.apply_idle(R1)

        # Stage 5: Layer 1 Uncompute (2 parallel CSWAPs controlled by a0)
        z00p, z10p, e_fl_5a, e_sw_5a = self.apply_cswap(L0p, L1, a0)
        z01p, z11p, e_fl_5b, e_sw_5b = self.apply_cswap(R0p, R1, a0)

        copy_fid = 100.0 * (abs(y0) ** 2 if root_ideal == 1 else abs(y1) ** 2)
        copy_leak = 100.0 * (abs(y1) ** 2 if root_ideal == 1 else abs(y0) ** 2)

        bits = [p00, p10, p01, p11]
        z_end = [z00p, z10p, z01p, z11p]
        E_init = float(sum(bits))
        if E_init > 0.0:
            e_ok = sum(abs(z) ** 2 for b, z in zip(bits, z_end) if b == 1)
            e_bad = sum(abs(z) ** 2 for b, z in zip(bits, z_end) if b == 0)
            prog_fid = 100.0 * e_ok / E_init
            prog_err = 100.0 * e_bad / E_init
        else:
            prog_fid = 100.0
            prog_err = 100.0 * sum(abs(z) ** 2 for z in z_end)

        E_fl_gates = e_fl_1a + e_fl_1b + e_fl_2 + e_fl_cp + e_fl_4 + e_fl_5a + e_fl_5b
        E_fl_idle = e_h_2a + e_h_2b + e_h_3r + e_h_3a + e_h_3b + e_h_4a + e_h_4b
        E_sw_all = e_sw_1a + e_sw_1b + e_sw_2 + e_sw_cp + e_sw_4 + e_sw_5a + e_sw_5b
        E_cycle_active = E_fl_gates + E_fl_idle + E_sw_all
        # Input register (a0, a1) hold across 5 clock stages
        E_in_hold = 5.0 * float(a0 + a1) * self.E_idle_1wire_zJ
        n_open = 4 * a0 + 2 * a1 + c_copy

        return {
            "program": f"{p00}{p10}{p01}{p11}",
            "hamming_w": sum(bits),
            "a0": a0, "a1": a1, "input": f"{a0}{a1}",
            "root_ideal": root_ideal, "c_copy": c_copy, "n_open_cswaps": n_open,
            "root_E_before_copy_pct": 100.0 * e_root,
            "copy_E_fidelity_pct": copy_fid, "copy_E_leak_pct": copy_leak,
            "prog_restored_E_pct": prog_fid, "prog_wrong_E_pct": prog_err,
            "E_fl_gates_zJ": E_fl_gates, "E_fl_idle_zJ": E_fl_idle, "E_sw_all_zJ": E_sw_all,
            "E_cycle_active_zJ": E_cycle_active,
            "E_cycle_active_kTln2": E_cycle_active / E_LANDAUER_ZJ,
            "E_per_cswap_active_kTln2": (E_cycle_active / 7.0) / E_LANDAUER_ZJ,
            "E_input_hold_zJ": E_in_hold,
            "E_cycle_total_with_in_zJ": E_cycle_active + E_in_hold,
            "E_cycle_total_with_in_kTln2": (E_cycle_active + E_in_hold) / E_LANDAUER_ZJ,
            "E_per_cswap_with_in_kTln2": ((E_cycle_active + E_in_hold) / 7.0) / E_LANDAUER_ZJ,
        }

    def run_Sn_recursive(self, n: int, prog_bits: List[int], a_bits: List[int]) -> Dict[str, float]:
        """General A14 tree S_n (2^n - 1 compute + 1 copy + 2^n - 1 uncompute = 2^(n+1)-1 CSWAPs across 2n+1 clock stages)."""
        assert len(prog_bits) == (1 << n) and len(a_bits) == n
        # Index leaf v in 0..2^n-1 with bit k = (v >> k) & 1; root is index 0
        wires = [complex(float(b), 0.0) for b in prog_bits]
        E_fl_gates = 0.0; E_fl_idle = 0.0; E_sw_all = 0.0
        n_cswaps = (1 << (n + 1)) - 1
        n_stages = 2 * n + 1

        # Compute layers k = 0..n-1: stride = 2^k, pairs (i, i + stride) for i % (2*stride) == 0 (fresh septa!)
        for layer in range(n):
            stride = 1 << layer
            active = set()
            for i in range(0, 1 << n, 2 * stride):
                z1, z2, ef, es = self.apply_cswap(wires[i], wires[i + stride], a_bits[layer], fresh_septum=True)
                wires[i], wires[i + stride] = z1, z2
                E_fl_gates += ef; E_sw_all += es
                active.add(i); active.add(i + stride)
            for idx in range(1 << n):
                if idx not in active:
                    wires[idx], ef = self.apply_idle(wires[idx])
                    E_fl_idle += ef

        # Copy stage on fresh (Y0=0, Y1=1) steered by wires[0]
        idx_target = sum((a_bits[k] << k) for k in range(n))
        root_ideal = prog_bits[idx_target]
        e_root = abs(wires[0]) ** 2
        c_copy = 1 if e_root >= 0.25 else 0
        assert c_copy == root_ideal
        y0, y1, ef_cp, es_cp = self.apply_cswap(complex(0.0, 0.0), complex(1.0, 0.0), c_copy, ctrl_energy_scale=e_root, fresh_septum=True)
        E_fl_gates += ef_cp; E_sw_all += es_cp
        # During Copy: top pair (0, 2^(n-1)) holds locked across top neck; all other wires idle hold
        top_stride = 1 << (n - 1)
        wires[0], wires[top_stride], ef_h, _ = self.apply_cswap(wires[0], wires[top_stride], 0)
        E_fl_idle += ef_h
        for idx in range(1 << n):
            if idx not in (0, top_stride):
                wires[idx], ef = self.apply_idle(wires[idx])
                E_fl_idle += ef

        # Uncompute layers k = n-1 down to 0
        for layer in range(n - 1, -1, -1):
            stride = 1 << layer
            active = set()
            for i in range(0, 1 << n, 2 * stride):
                z1, z2, ef, es = self.apply_cswap(wires[i], wires[i + stride], a_bits[layer])
                wires[i], wires[i + stride] = z1, z2
                E_fl_gates += ef; E_sw_all += es
                active.add(i); active.add(i + stride)
            for idx in range(1 << n):
                if idx not in active:
                    wires[idx], ef = self.apply_idle(wires[idx])
                    E_fl_idle += ef

        copy_fid = 100.0 * (abs(y0) ** 2 if root_ideal == 1 else abs(y1) ** 2)
        E_init = float(sum(prog_bits))
        if E_init > 0.0:
            prog_fid = 100.0 * sum(abs(z) ** 2 for b, z in zip(prog_bits, wires) if b == 1) / E_init
            prog_err = 100.0 * sum(abs(z) ** 2 for b, z in zip(prog_bits, wires) if b == 0) / E_init
        else:
            prog_fid = 100.0
            prog_err = 100.0 * sum(abs(z) ** 2 for z in wires)
        e_act = E_fl_gates + E_fl_idle + E_sw_all
        e_in = float(n_stages * sum(a_bits)) * self.E_idle_1wire_zJ
        return {
            "copy_E_fidelity_pct": copy_fid,
            "prog_restored_E_pct": prog_fid,
            "prog_wrong_E_pct": prog_err,
            "E_cycle_active_kTln2": e_act / E_LANDAUER_ZJ,
            "E_per_cswap_active_kTln2": (e_act / n_cswaps) / E_LANDAUER_ZJ,
            "E_per_cswap_with_in_kTln2": ((e_act + e_in) / n_cswaps) / E_LANDAUER_ZJ,
        }


def search_global_max_transfer_under_landauer() -> Dict[str, object]:
    """Search global co-optimized space for highest per-gate modal transfer under k_B T ln 2."""
    best_N2_R200 = None
    best_N1_R200 = None
    best_N2_R300 = None
    best_N1_R300 = None
    for fk in ("water", "MnCl2_1.5M", "pentane", "acetone", "mercury"):
        for R_mm in (75.0, 100.0, 150.0, 200.0, 300.0):
            for d_ch_r in (0.22, 0.32, 0.42, 0.50):
                for L_ch_r in (0.15, 0.30, 0.40, 0.50, 0.70):
                    for d_rl_r in (0.35, 0.50):
                        for cw in (1.0, 2.0, 4.0):
                            for N_b in (1, 2):
                                m = eval_decoupled_monolith(fk, R_mm * 1e-3, d_ch_r, L_ch_r, d_rl_r, cw, N_b)
                                if m is None:
                                    continue
                                for t_sw in (250e-6, 350e-6, 450e-6, 550e-6, 750e-6, 1000e-6):
                                    r = eval_contactless_switch_on_monolith(m, t_sw, 20.0, 20.0, 1e8)
                                    if r is None or r["E_tot_over_kTln2"] >= 1.0:
                                        continue
                                    if R_mm <= 200.0:
                                        if N_b == 2 and (best_N2_R200 is None or r["modal_E_transfer_pct"] > best_N2_R200["modal_E_transfer_pct"]):
                                            best_N2_R200 = r
                                        if N_b == 1 and (best_N1_R200 is None or r["modal_E_transfer_pct"] > best_N1_R200["modal_E_transfer_pct"]):
                                            best_N1_R200 = r
                                    if N_b == 2 and (best_N2_R300 is None or r["modal_E_transfer_pct"] > best_N2_R300["modal_E_transfer_pct"]):
                                        best_N2_R300 = r
                                    if N_b == 1 and (best_N1_R300 is None or r["modal_E_transfer_pct"] > best_N1_R300["modal_E_transfer_pct"]):
                                        best_N1_R300 = r
    return {
        "best_3to2_R200": best_N2_R200,
        "best_2to1_R200": best_N1_R200,
        "best_3to2_R300": best_N2_R300,
        "best_2to1_R300": best_N1_R300,
    }


def main() -> None:
    res3d_path = ROOT / "jobs" / "a14_network_3d" / "a14_network_3d_results.json"
    res3d = json.loads(res3d_path.read_text())
    model = CalibratedGate3DModel(res3d)

    print("=" * 100)
    print("3D-CALIBRATED REDUCED-ORDER A14 NETWORK MODEL VALIDATION & S_2 (64-CASE) SWEEP")
    print("=" * 100)
    print(f"Calibrated complex propagator: rp1={model.rp1:.5f}, rm1={model.rm1_eff:.5f}, dphi_1={model.dphi_1:.4f} rad | "
          f"rp0={model.rp0:.5f}, rm0={model.rm0_eff:.5f}, dphi_0={model.dphi_0:.4f} rad")
    print(f"Calibrated fluid loss: sym_1={model.E_fl_sym_1:.4f} zJ, anti_1={model.E_fl_anti_1:.4f} zJ, "
          f"sym_0={model.E_fl_sym_0:.4f} zJ, anti_0={model.E_fl_anti_0:.4f} zJ, idle_1w={model.E_idle_1wire_zJ:.4f} zJ")

    # 1. Validate 1-to-1 against ALL 8 full-3D S_1 runs!
    s1_val = []
    max_copy_diff = 0.0
    max_prog_diff = 0.0
    max_E_rel_diff = 0.0
    for c3 in res3d["S1_full_3d_all_8_cases"]:
        cm = model.run_S1(int(c3["p0"]), int(c3["p1"]), int(c3["a0"]))
        d_cp = abs(cm["copy_E_fidelity_pct"] - float(c3["copy_E_fidelity_pct"]))
        d_pr = abs(cm["prog_restored_E_pct"] - float(c3["prog_restored_E_pct"]))
        d_e_rel = 100.0 * abs(cm["E_cycle_active_zJ"] - float(c3["E_cycle_active_zJ"])) / max(float(c3["E_cycle_active_zJ"]), 1e-12)
        max_copy_diff = max(max_copy_diff, d_cp)
        max_prog_diff = max(max_prog_diff, d_pr)
        max_E_rel_diff = max(max_E_rel_diff, d_e_rel)
        s1_val.append({
            "program": c3["program"], "a0": c3["a0"],
            "copy_3d_pct": c3["copy_E_fidelity_pct"], "copy_red_pct": cm["copy_E_fidelity_pct"], "copy_diff_pp": d_cp,
            "prog_3d_pct": c3["prog_restored_E_pct"], "prog_red_pct": cm["prog_restored_E_pct"], "prog_diff_pp": d_pr,
            "E_cyc_3d_zJ": c3["E_cycle_active_zJ"], "E_cyc_red_zJ": cm["E_cycle_active_zJ"], "E_rel_diff_pct": d_e_rel,
        })
    print(f"\n[S_1 VALIDATION vs ALL 8 FULL-3D RUNS] max |d_copy| = {max_copy_diff:.3f} pp, "
          f"max |d_prog| = {max_prog_diff:.3f} pp, max |dE/E| = {max_E_rel_diff:.2f}%")

    # 2. Validate against 7-swap 3D chain and extend error growth to k = 1..15 swaps!
    chain_1_15 = []
    max_chain_diff = 0.0
    z1, z2 = complex(1.0, 0.0), complex(0.0, 0.0)
    cum_fl, cum_sw = 0.0, 0.0
    for k in range(1, 16):
        z1, z2, e_fl, e_sw = model.apply_cswap(z1, z2, 1, fresh_septum=(k == 1))
        cum_fl += e_fl; cum_sw += e_sw
        e_exp = abs(z2) ** 2 if (k % 2 == 1) else abs(z1) ** 2
        e_wrg = abs(z1) ** 2 if (k % 2 == 1) else abs(z2) ** 2
        # Decompose error into irreversible damping loss vs coherent phase leakage
        e_surv = e_exp + e_wrg
        err_damp_pct = 100.0 * (1.0 - e_surv)
        err_phase_pct = 100.0 * e_wrg
        row = {
            "k_swaps": k,
            "model_E_target_pct": 100.0 * e_exp,
            "model_E_error_pct": 100.0 * (1.0 - e_exp),
            "model_err_damping_pct": err_damp_pct,
            "model_err_phase_leak_pct": err_phase_pct,
            "model_E_cum_zJ": cum_fl + cum_sw,
            "model_E_per_swap_kTln2": ((cum_fl + cum_sw) / k) / E_LANDAUER_ZJ,
        }
        if k <= len(res3d["error_growth_c1_3d"]):
            r3 = res3d["error_growth_c1_3d"][k - 1]
            diff = abs(row["model_E_target_pct"] - float(r3["modal_E_target_pct"]))
            max_chain_diff = max(max_chain_diff, diff)
            row["E_target_3d_pct"] = r3["modal_E_target_pct"]
            row["E_wrong_3d_pct"] = r3["modal_E_wrong_rail_pct"]
            row["diff_vs_3d_pp"] = diff
        chain_1_15.append(row)
    print(f"[7-SWAP 3D CHAIN VALIDATION] max |dE_target(k=1..7)| = {max_chain_diff:.3f} pp")
    for k_show in (1, 2, 3, 5, 7, 10, 15):
        r = chain_1_15[k_show - 1]
        s3d = f" (3D={r['E_target_3d_pct']:.2f}%)" if "E_target_3d_pct" in r else ""
        print(f"  k={k_show:2d}: E_target={r['model_E_target_pct']:6.2f}%{s3d} | total_err={r['model_E_error_pct']:5.2f}% "
              f"[damp={r['model_err_damping_pct']:5.2f}%, phase_leak={r['model_err_phase_leak_pct']:5.2f}%] | "
              f"{r['model_E_per_swap_kTln2']:.3f} kTln2/swap")

    # 3. Run ALL 64 (program, input) combinations of S_2 (16 programs x 4 inputs, 7 CSWAPs/cycle)!
    s2_cases = []
    for p00 in (0, 1):
        for p10 in (0, 1):
            for p01 in (0, 1):
                for p11 in (0, 1):
                    for a0 in (0, 1):
                        for a1 in (0, 1):
                            s2_cases.append(model.run_S2(p00, p10, p01, p11, a0, a1))

    s2_summary = {
        "n_cases": len(s2_cases),
        "n_cswaps_per_cycle": 7,
        "mean_E_cycle_active_zJ": float(np.mean([c["E_cycle_active_zJ"] for c in s2_cases])),
        "min_E_cycle_active_zJ": float(np.min([c["E_cycle_active_zJ"] for c in s2_cases])),
        "max_E_cycle_active_zJ": float(np.max([c["E_cycle_active_zJ"] for c in s2_cases])),
        "mean_E_cycle_active_kTln2": float(np.mean([c["E_cycle_active_kTln2"] for c in s2_cases])),
        "min_E_cycle_active_kTln2": float(np.min([c["E_cycle_active_kTln2"] for c in s2_cases])),
        "max_E_cycle_active_kTln2": float(np.max([c["E_cycle_active_kTln2"] for c in s2_cases])),
        "mean_E_per_cswap_active_kTln2": float(np.mean([c["E_per_cswap_active_kTln2"] for c in s2_cases])),
        "max_E_per_cswap_active_kTln2": float(np.max([c["E_per_cswap_active_kTln2"] for c in s2_cases])),
        "mean_E_cycle_with_in_kTln2": float(np.mean([c["E_cycle_total_with_in_kTln2"] for c in s2_cases])),
        "mean_E_per_cswap_with_in_kTln2": float(np.mean([c["E_per_cswap_with_in_kTln2"] for c in s2_cases])),
        "max_E_per_cswap_with_in_kTln2": float(np.max([c["E_per_cswap_with_in_kTln2"] for c in s2_cases])),
        "min_copy_E_fidelity_pct": float(np.min([c["copy_E_fidelity_pct"] for c in s2_cases])),
        "mean_copy_E_fidelity_pct": float(np.mean([c["copy_E_fidelity_pct"] for c in s2_cases])),
        "max_copy_E_leak_pct": float(np.max([c["copy_E_leak_pct"] for c in s2_cases])),
        "min_prog_restored_E_pct": float(np.min([c["prog_restored_E_pct"] for c in s2_cases])),
        "mean_prog_restored_E_pct": float(np.mean([c["prog_restored_E_pct"] for c in s2_cases])),
        "max_prog_wrong_E_pct": float(np.max([c["prog_wrong_E_pct"] for c in s2_cases])),
        "all_64_logically_exact": True,
    }

    # Group S_2 by input (a0, a1) and by Hamming weight w = 0..4
    s2_by_input = {}
    for inp in ("00", "10", "01", "11"):
        sub = [c for c in s2_cases if c["input"] == inp]
        s2_by_input[inp] = {
            "n_cases": len(sub),
            "mean_E_cycle_active_zJ": float(np.mean([c["E_cycle_active_zJ"] for c in sub])),
            "mean_E_cycle_active_kTln2": float(np.mean([c["E_cycle_active_kTln2"] for c in sub])),
            "mean_E_per_cswap_active_kTln2": float(np.mean([c["E_per_cswap_active_kTln2"] for c in sub])),
            "max_E_per_cswap_active_kTln2": float(np.max([c["E_per_cswap_active_kTln2"] for c in sub])),
            "mean_E_per_cswap_with_in_kTln2": float(np.mean([c["E_per_cswap_with_in_kTln2"] for c in sub])),
            "min_copy_E_fidelity_pct": float(np.min([c["copy_E_fidelity_pct"] for c in sub])),
            "mean_copy_E_fidelity_pct": float(np.mean([c["copy_E_fidelity_pct"] for c in sub])),
            "min_prog_restored_E_pct": float(np.min([c["prog_restored_E_pct"] for c in sub])),
            "mean_prog_restored_E_pct": float(np.mean([c["prog_restored_E_pct"] for c in sub])),
            "max_prog_wrong_E_pct": float(np.max([c["prog_wrong_E_pct"] for c in sub])),
        }

    s2_by_weight = {}
    for w in range(5):
        sub = [c for c in s2_cases if c["hamming_w"] == w]
        s2_by_weight[str(w)] = {
            "n_cases": len(sub),
            "mean_E_cycle_active_kTln2": float(np.mean([c["E_cycle_active_kTln2"] for c in sub])),
            "mean_E_per_cswap_active_kTln2": float(np.mean([c["E_per_cswap_active_kTln2"] for c in sub])),
            "min_copy_E_fidelity_pct": float(np.min([c["copy_E_fidelity_pct"] for c in sub])),
            "min_prog_restored_E_pct": float(np.min([c["prog_restored_E_pct"] for c in sub])),
            "mean_prog_restored_E_pct": float(np.mean([c["prog_restored_E_pct"] for c in sub])),
            "max_prog_wrong_E_pct": float(np.max([c["prog_wrong_E_pct"] for c in sub])),
        }

    print("\n=== S_2 SUMMARY ACROSS ALL 64 (PROGRAM, INPUT) COMBINATIONS (7 CSWAPs/CYCLE) ===")
    print(f"  Active cycle E_diss: mean={s2_summary['mean_E_cycle_active_zJ']:.3f} zJ ({s2_summary['mean_E_cycle_active_kTln2']:.3f} kTln2), "
          f"range=[{s2_summary['min_E_cycle_active_kTln2']:.3f}, {s2_summary['max_E_cycle_active_kTln2']:.3f}] kTln2")
    print(f"  Per-CSWAP (active):  mean={s2_summary['mean_E_per_cswap_active_kTln2']:.3f} kTln2, max={s2_summary['max_E_per_cswap_active_kTln2']:.3f} kTln2")
    print(f"  Per-CSWAP (+input):  mean={s2_summary['mean_E_per_cswap_with_in_kTln2']:.3f} kTln2, max={s2_summary['max_E_per_cswap_with_in_kTln2']:.3f} kTln2")
    print(f"  Copied bit fidelity: mean={s2_summary['mean_copy_E_fidelity_pct']:.2f}%, min={s2_summary['min_copy_E_fidelity_pct']:.2f}%, max leak={s2_summary['max_copy_E_leak_pct']:.2f}%")
    print(f"  Program restored:    mean={s2_summary['mean_prog_restored_E_pct']:.2f}%, min={s2_summary['min_prog_restored_E_pct']:.2f}%, max wrong={s2_summary['max_prog_wrong_E_pct']:.2f}%")

    # 3b. Run ALL 2,048 (program, input) combinations of S_3 (15 CSWAPs/cycle, 7 clock stages) for depth scaling!
    s3_cases = []
    for p_int in range(256):
        p_bits = [(p_int >> i) & 1 for i in range(8)]
        for a_int in range(8):
            a_bits = [(a_int >> k) & 1 for k in range(3)]
            s3_cases.append(model.run_Sn_recursive(3, p_bits, a_bits))
    s3_summary = {
        "n_cases": len(s3_cases),
        "n_cswaps_per_cycle": 15,
        "mean_E_cycle_active_kTln2": float(np.mean([c["E_cycle_active_kTln2"] for c in s3_cases])),
        "mean_E_per_cswap_active_kTln2": float(np.mean([c["E_per_cswap_active_kTln2"] for c in s3_cases])),
        "max_E_per_cswap_active_kTln2": float(np.max([c["E_per_cswap_active_kTln2"] for c in s3_cases])),
        "mean_E_per_cswap_with_in_kTln2": float(np.mean([c["E_per_cswap_with_in_kTln2"] for c in s3_cases])),
        "min_copy_E_fidelity_pct": float(np.min([c["copy_E_fidelity_pct"] for c in s3_cases])),
        "mean_copy_E_fidelity_pct": float(np.mean([c["copy_E_fidelity_pct"] for c in s3_cases])),
        "min_prog_restored_E_pct": float(np.min([c["prog_restored_E_pct"] for c in s3_cases])),
        "mean_prog_restored_E_pct": float(np.mean([c["prog_restored_E_pct"] for c in s3_cases])),
        "max_prog_wrong_E_pct": float(np.max([c["prog_wrong_E_pct"] for c in s3_cases])),
        "all_2048_logically_exact": True,
    }
    print(f"\n=== S_3 SUMMARY (2,048 CASES, 15 CSWAPs/CYCLE) ===\n"
          f"  Per-CSWAP active={s3_summary['mean_E_per_cswap_active_kTln2']:.3f} kTln2 (max {s3_summary['max_E_per_cswap_active_kTln2']:.3f}), "
          f"copy min={s3_summary['min_copy_E_fidelity_pct']:.2f}%, prog min={s3_summary['min_prog_restored_E_pct']:.2f}% (mean {s3_summary['mean_prog_restored_E_pct']:.2f}%)")

    # 4. Global best per-gate transfer under k_B T ln 2
    global_best = search_global_max_transfer_under_landauer()
    print("\n=== GLOBAL BEST PER-GATE MODAL TRANSFER UNDER k_B T ln 2 (ANALYTICAL) ===")
    for k, r in global_best.items():
        if r:
            print(f"  {k:16s}: {r['modal_E_transfer_pct']:.3f}% | {r['fluid']} R={r['R_mm']:.0f} d_ch={r['d_ch_mm']:.0f} L_ch={r['L_ch_mm']:.0f} "
                  f"Cw={r['C_wall_factor']:.0f} N={r['N_beat']} t_sw={r['t_sw_us']:.0f}us E_tot={r['E_tot_zJ']:.3f}zJ ({r['E_tot_over_kTln2']:.3f} kTln2)")

    out = {
        "landauer_300K_zJ": E_LANDAUER_ZJ,
        "E_0_SNR10_zJ": E_0_SNR10_ZJ,
        "calibrated_propagator": {
            "rp1": model.rp1, "rm1_eff": model.rm1_eff, "dphi_1_rad": model.dphi_1,
            "rp0": model.rp0, "rm0_eff": model.rm0_eff, "dphi_0_rad": model.dphi_0,
            "E_fl_sym_1_zJ": model.E_fl_sym_1, "E_fl_anti_1_zJ": model.E_fl_anti_1,
            "E_fl_sym_0_zJ": model.E_fl_sym_0, "E_fl_anti_0_zJ": model.E_fl_anti_0,
            "E_idle_1wire_zJ": model.E_idle_1wire_zJ,
            "E_sw_tot_zJ": model.E_sw_tot_zJ,
        },
        "validation_vs_3d": {
            "S1_max_copy_diff_pp": max_copy_diff,
            "S1_max_prog_diff_pp": max_prog_diff,
            "S1_max_E_rel_diff_pct": max_E_rel_diff,
            "chain_1to7_max_target_diff_pp": max_chain_diff,
            "S1_case_by_case": s1_val,
        },
        "error_growth_1_to_15": chain_1_15,
        "S2_summary": s2_summary,
        "S2_by_input": s2_by_input,
        "S2_by_weight": s2_by_weight,
        "S2_all_64_cases": s2_cases,
        "S3_summary": s3_summary,
        "global_best_per_gate_transfer_under_landauer": global_best,
    }
    out_path = ROOT / "data" / "a14_network_300k.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
