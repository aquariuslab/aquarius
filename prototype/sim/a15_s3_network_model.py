#!/usr/bin/env python3
"""
Aquarius Section 15 — 3D-Recalibrated Network Model for Design A-120 (alpha = 120, Phase-Trimmed).

Recalibrates the complex symmetric/antisymmetric gate propagator directly from the live 3D
FSI runs in jobs/a15_s3_high_alpha_3d/a15_s3_high_alpha_3d_results.json (including the full
k = 1..15 consecutive 3D chains and all 8 full-3D S_1 cases), then evaluates:
  1. 1-to-1 validation against all 8 full-3D S_1 runs and all 15 points of the 3D k = 1..15 chains.
  2. All 64 (program, input) combinations of S_2 (7 CSWAPs/cycle, 5 clock stages).
  3. All 2,048 (program, input) combinations of S_3 (15 CSWAPs/cycle, 7 clock stages), testing
     whether restored program modal energy holds strictly > 95% with every controlled swap < k_B T ln 2.
  4. Full alpha-scaling ledger (alpha in {20, 40, 60, 80, 100, 120, 150, 200}) and exact
     thermodynamic cost of one reversible restoring stage per layer (both conservative parametric
     amplitude restoration and reversible copy-refresh).

Outputs:
  data/a15_s3_network_300k.json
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
from cooptimize_controlled_swap_300k import eval_decoupled_monolith, E_0, E_LANDAUER, E_SI, RHO_SI  # noqa: E402
from sub_landauer_search import CANDIDATE_FLUIDS  # noqa: E402
from gate_energy_budget import K_B, T_300  # noqa: E402


E_LANDAUER_ZJ = E_LANDAUER * 1e21
E_0_SNR10_ZJ = E_0 * 1e21


class CalibratedDesignA120Model:
    """Complex 2-mode propagator calibrated directly from Section 15 live 3D FSI k=1..15 runs."""

    def __init__(self, res3d: Dict[str, object]) -> None:
        basis = res3d["basis_3d"]
        c1_chain = res3d["error_growth_c1_3d_1to15"]
        c0_chain = res3d["error_growth_c0_3d_1to15"]
        cg = res3d["calibrated_gate"]
        ov = cg["switch_overhead"]

        self.E_sw_tot_zJ = float(ov["E_sw_tot_zJ"])
        self.E_mech_zJ = float(ov["E_mech_zJ"])
        self.E_ctrl_unit_zJ = float(ov["E_ctrl_zJ"])
        self.E_other_sw_zJ = float(ov["E_nonadiab_zJ"]) + float(ov["E_vac_gas_zJ"])
        self.E_idle_1wire_zJ = float(cg["E_idle_hold_1wire_zJ"])

        r_p1_sq = 0.5 * (float(basis["C1_11"]["E_D1_over_E0"]) + float(basis["C1_11"]["E_D2_over_E0"]))
        r_p0_sq = 0.5 * (float(basis["C0_11"]["E_D1_over_E0"]) + float(basis["C0_11"]["E_D2_over_E0"]))
        self.rp1 = math.sqrt(max(r_p1_sq, 1e-12))
        self.rp0 = math.sqrt(max(r_p0_sq, 1e-12))

        # Exact fresh-septum k = 1 inversion from C1_10 and C0_10
        e_d2_1 = float(basis["C1_10"]["E_D2_over_E0"])
        e_d1_1 = float(basis["C1_10"]["E_D1_over_E0"])
        self.rm1_fresh = math.sqrt(max(2.0 * (e_d2_1 + e_d1_1) - r_p1_sq, 1e-12))
        self.dphi_1_fresh = math.acos(max(-1.0, min(1.0, (e_d2_1 - e_d1_1) / (self.rp1 * self.rm1_fresh))))

        e_d1_0 = float(basis["C0_10"]["E_D1_over_E0"])
        e_d2_0 = float(basis["C0_10"]["E_D2_over_E0"])
        self.rm0_fresh = math.sqrt(max(2.0 * (e_d1_0 + e_d2_0) - r_p0_sq, 1e-12))
        self.dphi_0_fresh = math.acos(max(-1.0, min(1.0, (e_d1_0 - e_d2_0) / (self.rp0 * self.rm0_fresh))))

        # Least-squares fit of chained (k = 2..15) antisymmetric gain against the full 15-swap 3D chain!
        best_err = 1e99
        best_p = (self.rm1_fresh, self.dphi_1_fresh)
        for rm_try in np.linspace(0.95, 1.00, 101):
            for dp_try in np.linspace(0.0, 0.15, 151):
                sse = 0.0
                for row in c1_chain:
                    k = int(row["k_swaps"])
                    if k < 2:
                        continue
                    rm_k = self.rm1_fresh * (rm_try ** (k - 1))
                    ph_k = self.dphi_1_fresh + (k - 1) * dp_try
                    e_t = 0.25 * (self.rp1 ** (2 * k) + rm_k ** 2 + 2.0 * (self.rp1 ** k) * rm_k * math.cos(ph_k))
                    e_w = 0.25 * (self.rp1 ** (2 * k) + rm_k ** 2 - 2.0 * (self.rp1 ** k) * rm_k * math.cos(ph_k))
                    sse += (100.0 * e_t - float(row["modal_E_target_pct"])) ** 2
                    sse += (100.0 * e_w - float(row["modal_E_wrong_rail_pct"])) ** 2
                if sse < best_err:
                    best_err = sse
                    best_p = (float(rm_try), float(dp_try))
        self.rm1_eff, self.dphi_1 = best_p

        best_err0 = 1e99
        best_p0 = (self.rp0, self.dphi_0_fresh)
        for rm0_try in np.linspace(0.96, 1.00, 81):
            for dp0_try in np.linspace(0.0, 0.12, 121):
                sse = 0.0
                for row in c0_chain:
                    k = int(row["k_swaps"])
                    e_ret = 0.25 * (self.rp0 ** (2 * k) + rm0_try ** (2 * k) + 2.0 * ((self.rp0 * rm0_try) ** k) * math.cos(k * dp0_try))
                    e_lk = 0.25 * (self.rp0 ** (2 * k) + rm0_try ** (2 * k) - 2.0 * ((self.rp0 * rm0_try) ** k) * math.cos(k * dp0_try))
                    sse += (100.0 * e_ret - float(row["modal_E_return_pct"])) ** 2
                    sse += (100.0 * e_lk - float(row["modal_E_leak_pct"])) ** 2
                if sse < best_err0:
                    best_err0 = sse
                    best_p0 = (float(rm0_try), float(dp0_try))
        self.rm0_eff, self.dphi_0 = best_p0

        self.lam_p1 = complex(self.rp1, 0.0)
        self.lam_m1_fresh = cmath.rect(self.rm1_fresh, self.dphi_1_fresh)
        self.lam_m1 = cmath.rect(self.rm1_eff, self.dphi_1)
        self.lam_p0 = complex(self.rp0, 0.0)
        self.lam_m0_fresh = cmath.rect(self.rm0_fresh, self.dphi_0_fresh)
        self.lam_m0 = cmath.rect(self.rm0_eff, self.dphi_0)
        self.lam_idle = complex(math.sqrt(max(1.0 - self.E_idle_1wire_zJ / E_0_SNR10_ZJ, 1e-12)), 0.0)

        self.E_fl_sym_1 = 0.5 * float(basis["C1_11"]["E_diss_stage_zJ"])
        self.E_fl_anti_1 = 0.5 * float(basis["C1_1m1"]["E_diss_stage_zJ"])
        self.E_fl_sym_0 = 0.5 * float(basis["C0_11"]["E_diss_stage_zJ"])
        self.E_fl_anti_0 = max(self.E_fl_sym_0, 2.0 * float(basis["C0_10"]["E_diss_stage_zJ"]) - self.E_fl_sym_0)

    def apply_cswap(self, z1: complex, z2: complex, ctrl: int, ctrl_energy_scale: float = 1.0, fresh_septum: bool = False) -> Tuple[complex, complex, float, float]:
        s = 0.5 * (z1 + z2); d = 0.5 * (z1 - z2)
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
        return self.lam_idle * z, (abs(z) ** 2) * self.E_idle_1wire_zJ

    def run_Sn(self, n: int, prog_bits: List[int], a_bits: List[int]) -> Dict[str, object]:
        wires = [complex(float(b), 0.0) for b in prog_bits]
        E_fl_gates = 0.0; E_fl_idle = 0.0; E_sw_all = 0.0
        n_cswaps = (1 << (n + 1)) - 1
        n_stages = 2 * n + 1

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

        idx_target = sum((a_bits[k] << k) for k in range(n))
        root_ideal = prog_bits[idx_target]
        e_root = abs(wires[0]) ** 2
        c_copy = 1 if e_root >= 0.25 else 0
        assert c_copy == root_ideal
        y0, y1, ef_cp, es_cp = self.apply_cswap(complex(0.0, 0.0), complex(1.0, 0.0), c_copy, ctrl_energy_scale=e_root, fresh_septum=True)
        E_fl_gates += ef_cp; E_sw_all += es_cp

        top_stride = 1 << (n - 1)
        wires[0], wires[top_stride], ef_h, _ = self.apply_cswap(wires[0], wires[top_stride], 0, fresh_septum=False)
        E_fl_idle += ef_h
        for idx in range(1 << n):
            if idx not in (0, top_stride):
                wires[idx], ef = self.apply_idle(wires[idx])
                E_fl_idle += ef

        for layer in range(n - 1, -1, -1):
            stride = 1 << layer
            active = set()
            for i in range(0, 1 << n, 2 * stride):
                z1, z2, ef, es = self.apply_cswap(wires[i], wires[i + stride], a_bits[layer], fresh_septum=False)
                wires[i], wires[i + stride] = z1, z2
                E_fl_gates += ef; E_sw_all += es
                active.add(i); active.add(i + stride)
            for idx in range(1 << n):
                if idx not in active:
                    wires[idx], ef = self.apply_idle(wires[idx])
                    E_fl_idle += ef

        copy_fid = 100.0 * (abs(y0) ** 2 if root_ideal == 1 else abs(y1) ** 2)
        copy_leak = 100.0 * (abs(y1) ** 2 if root_ideal == 1 else abs(y0) ** 2)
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
            "program": "".join(str(b) for b in prog_bits),
            "input": "".join(str(b) for b in a_bits),
            "hamming_w": sum(prog_bits),
            "root_ideal": root_ideal,
            "copy_E_fidelity_pct": copy_fid, "copy_E_leak_pct": copy_leak,
            "prog_restored_E_pct": prog_fid, "prog_wrong_E_pct": prog_err,
            "E_fl_gates_zJ": E_fl_gates, "E_fl_idle_zJ": E_fl_idle, "E_sw_all_zJ": E_sw_all,
            "E_cycle_active_zJ": e_act, "E_cycle_active_kTln2": e_act / E_LANDAUER_ZJ,
            "E_per_cswap_active_kTln2": (e_act / n_cswaps) / E_LANDAUER_ZJ,
            "E_input_hold_zJ": e_in,
            "E_cycle_total_with_in_kTln2": (e_act + e_in) / E_LANDAUER_ZJ,
            "E_per_cswap_with_in_kTln2": ((e_act + e_in) / n_cswaps) / E_LANDAUER_ZJ,
        }


def compute_alpha_ledger() -> List[Dict[str, float]]:
    """Compute full switching ledger vs alpha on Design A-120 (R=300mm, d_ch=75mm, L_ch=75mm, d_rl=150mm, Cw=2, t_sw=850us)."""
    m = eval_decoupled_monolith("pentane", 0.300, 0.25, 0.25, 0.50, 2.0, 2)
    fl = CANDIDATE_FLUIDS["pentane"]
    rho, mu = fl["rho"], fl["mu"]
    M_T = m["M_T"]
    t_sw = 850e-6
    d_tap = 0.150; L_tap = 0.35 * 0.300
    R_p = 128.0 * mu * L_tap / (math.pi * d_tap ** 4)
    delta_t = math.sqrt(2.0 * (mu / rho) * t_sw / math.pi)
    w_fac = max(1.0, (0.5 * d_tap) / max(4.0 * delta_t, 1e-12))
    E_ctrl_zJ = 2.0 * (math.pi ** 2 / 8.0) * (R_p * w_fac) * (m["dV_ac"] ** 2) / t_sw * 1e21

    rows = []
    for alpha in (20, 40, 60, 80, 100, 120, 150, 200):
        k_closed = alpha * m["k_neck"]
        best_G = 1.0
        for G in np.geomspace(10.0, 1500.0, 120):
            k_tip_req = k_closed / (G ** 2); m_arm_max = 0.24 * M_T / (G ** 2)
            for l1_um in (5.0, 10.0, 20.0, 50.0):
                l1 = l1_um * 1e-6; l2 = G * l1
                if l2 > 0.020: continue
                t_min = (5.0 * k_tip_req * (l2 ** 3) / (0.75 * E_SI)) ** 0.25
                t_max = min(math.sqrt(m_arm_max / (3.0 * RHO_SI * l2)), 0.35 * l2)
                if t_min <= t_max and t_min >= 5.0e-6 and G > best_G:
                    best_G = float(G)
        k_tip = k_closed / (best_G ** 2)
        E_sw = max(E_0, 2.0 * (math.pi ** 4 / 288.0) * k_tip * ((20e-9) ** 2))
        E_mech_zJ = (2.0 * math.pi / 1e8) * E_sw * 1e21
        dphi_lock = 2.0 * math.pi * (math.sqrt(1.0 + 1.25 / (1.0 + alpha)) - 1.0)
        rows.append({
            "alpha": alpha, "lever_G": best_G, "E_sw_stored_fJ": E_sw * 1e15,
            "sw_returned_pct": 100.0 * (1.0 - 2.0 * math.pi / 1e8),
            "E_mech_zJ": E_mech_zJ, "E_ctrl_zJ": E_ctrl_zJ,
            "E_fl_1d_zJ": m["bare_E_diss_zJ"],
            "E_tot_1d_kTln2": (m["bare_E_diss_zJ"] + E_mech_zJ + E_ctrl_zJ) / E_LANDAUER_ZJ,
            "lock_dphi_rad": dphi_lock,
            "lock_leak_1_pct": 100.0 * (math.sin(0.5 * dphi_lock) ** 2),
            "lock_leak_7_pct": 100.0 * (math.sin(3.5 * dphi_lock) ** 2),
        })
    return rows


def compute_restoring_stage_cost(model: CalibratedDesignA120Model, eps_per_layer: float) -> Dict[str, float]:
    """
    Exact thermodynamic cost of ONE reversible restoring stage per layer:
      1. Conservative adiabatic 2f_+ parametric compliance pump (restores linear viscous decay
         eps * E_0 per active wire back to E_0 without reading/erasing bit; preserves SNR):
         pump modulation depth dC/C = eps / pi over 1 cycle -> reactive pump work E_pump = eps * E_0,
         wall/flexure hysteresis loss (2*pi / Q_wall) * E_pump + 1-cycle wire fluid loss E_idle!
      2. Reversible Bennett copy-refresh (1 fresh dual-rail constant pair (0,1) per wire via CSWAP):
         resets BOTH amplitude decay AND phase/crosstalk error to 0 at cost 1 CSWAP + residual
         entropy reset H_2(eps) * k_B T ln 2 if the old rail is re-thermalized.
    """
    dE_restore_zJ = eps_per_layer * E_0_SNR10_ZJ
    # Option 1: 1-cycle adiabatic 2f_+ parametric wall-compliance boost (Q_wall = 5e4)
    E_pump_hyst_zJ = (2.0 * math.pi / 5.0e4) * dE_restore_zJ
    E_param_boost_1wire_zJ = E_pump_hyst_zJ + model.E_idle_1wire_zJ
    # Option 2: Reversible copy-refresh via 1 Design A-120 CSWAP + binary entropy H_2(eps)
    eps_c = max(1e-9, min(0.499, eps_per_layer))
    H2_bits = -(eps_c * math.log2(eps_c) + (1.0 - eps_c) * math.log2(1.0 - eps_c))
    E_cswap_10_zJ = 0.5 * (model.E_fl_sym_1 + model.E_fl_anti_1) + model.E_sw_tot_zJ
    E_bennett_refresh_1wire_zJ = E_cswap_10_zJ + H2_bits * E_LANDAUER_ZJ
    return {
        "eps_per_layer": eps_per_layer,
        "dE_restored_per_wire_zJ": dE_restore_zJ,
        "parametric_pump_hyst_zJ": E_pump_hyst_zJ,
        "parametric_boost_1wire_total_zJ": E_param_boost_1wire_zJ,
        "parametric_boost_1wire_kTln2": E_param_boost_1wire_zJ / E_LANDAUER_ZJ,
        "bennett_cswap_zJ": E_cswap_10_zJ,
        "bennett_entropy_reset_kTln2": H2_bits,
        "bennett_refresh_1wire_total_zJ": E_bennett_refresh_1wire_zJ,
        "bennett_refresh_1wire_kTln2": E_bennett_refresh_1wire_zJ / E_LANDAUER_ZJ,
    }


def main() -> None:
    res3d_path = ROOT / "jobs" / "a15_s3_high_alpha_3d" / "a15_s3_high_alpha_3d_results.json"
    res3d = json.loads(res3d_path.read_text())
    model = CalibratedDesignA120Model(res3d)

    print("=" * 100)
    print("SECTION 15 — DESIGN A-120 (alpha=120, PHASE-TRIMMED) RECALIBRATED MODEL: S_1, S_2, S_3")
    print("=" * 100)
    print(f"Calibrated propagator: rp1={model.rp1:.5f}, rm1_fresh={model.rm1_fresh:.5f} (dphi={model.dphi_1_fresh:.4f} rad), "
          f"rm1_chain={model.rm1_eff:.5f} (dphi={model.dphi_1:.4f} rad) | "
          f"rp0={model.rp0:.5f}, rm0={model.rm0_eff:.5f} (dphi0={model.dphi_0:.4f} rad)")

    # 1. Validate against all 8 full-3D S_1 runs and all 15 points of 3D chain!
    max_cp_d, max_pr_d, max_e_rel = 0.0, 0.0, 0.0
    for c3 in res3d["S1_full_3d_all_8_cases"]:
        cm = model.run_Sn(1, [int(c3["p0"]), int(c3["p1"])], [int(c3["a0"])])
        max_cp_d = max(max_cp_d, abs(cm["copy_E_fidelity_pct"] - float(c3["copy_E_fidelity_pct"])))
        max_pr_d = max(max_pr_d, abs(cm["prog_restored_E_pct"] - float(c3["prog_restored_E_pct"])))
        max_e_rel = max(max_e_rel, 100.0 * abs(cm["E_cycle_active_zJ"] - float(c3["E_cycle_active_zJ"])) / max(float(c3["E_cycle_active_zJ"]), 1e-12))

    max_ch_d = 0.0
    chain_cmp = []
    z1, z2 = complex(1.0, 0.0), complex(0.0, 0.0)
    cum_fl, cum_sw = 0.0, 0.0
    for row3 in res3d["error_growth_c1_3d_1to15"]:
        k = int(row3["k_swaps"])
        z1, z2, ef, es = model.apply_cswap(z1, z2, 1, fresh_septum=(k == 1))
        cum_fl += ef; cum_sw += es
        e_exp = abs(z2) ** 2 if (k % 2 == 1) else abs(z1) ** 2
        e_wrg = abs(z1) ** 2 if (k % 2 == 1) else abs(z2) ** 2
        d = abs(100.0 * e_exp - float(row3["modal_E_target_pct"]))
        max_ch_d = max(max_ch_d, d)
        chain_cmp.append({
            "k_swaps": k, "E_target_3d_pct": row3["modal_E_target_pct"], "E_target_model_pct": 100.0 * e_exp,
            "E_wrong_3d_pct": row3["modal_E_wrong_rail_pct"], "E_wrong_model_pct": 100.0 * e_wrg,
            "diff_pp": d, "E_per_swap_3d_kTln2": row3["E_tot_per_swap_kTln2"],
        })
    print(f"[VALIDATION vs 3D] S_1 (8 cases): max|d_copy|={max_cp_d:.3f} pp, max|d_prog|={max_pr_d:.3f} pp, max|dE/E|={max_e_rel:.2f}% | "
          f"15-swap chain: max|dE_target|={max_ch_d:.3f} pp")

    # 2. Evaluate ALL 64 S_2 cases & ALL 2,048 S_3 cases!
    def summarize_Sn(n: int) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
        cases = []
        for p_int in range(1 << (1 << n)):
            p_bits = [(p_int >> i) & 1 for i in range(1 << n)]
            for a_int in range(1 << n):
                a_bits = [(a_int >> k) & 1 for k in range(n)]
                cases.append(model.run_Sn(n, p_bits, a_bits))
        worst_p = min(cases, key=lambda c: c["prog_restored_E_pct"])
        max_e = max(cases, key=lambda c: c["E_cycle_active_kTln2"])
        summ = {
            "n_cases": len(cases),
            "n_cswaps_per_cycle": (1 << (n + 1)) - 1,
            "mean_E_cycle_active_zJ": float(np.mean([c["E_cycle_active_zJ"] for c in cases])),
            "mean_E_cycle_active_kTln2": float(np.mean([c["E_cycle_active_kTln2"] for c in cases])),
            "min_E_cycle_active_kTln2": float(np.min([c["E_cycle_active_kTln2"] for c in cases])),
            "max_E_cycle_active_kTln2": float(np.max([c["E_cycle_active_kTln2"] for c in cases])),
            "mean_E_per_cswap_active_kTln2": float(np.mean([c["E_per_cswap_active_kTln2"] for c in cases])),
            "max_E_per_cswap_active_kTln2": float(np.max([c["E_per_cswap_active_kTln2"] for c in cases])),
            "mean_E_per_cswap_with_in_kTln2": float(np.mean([c["E_per_cswap_with_in_kTln2"] for c in cases])),
            "min_copy_E_fidelity_pct": float(np.min([c["copy_E_fidelity_pct"] for c in cases])),
            "mean_copy_E_fidelity_pct": float(np.mean([c["copy_E_fidelity_pct"] for c in cases])),
            "max_copy_E_leak_pct": float(np.max([c["copy_E_leak_pct"] for c in cases])),
            "min_prog_restored_E_pct": float(np.min([c["prog_restored_E_pct"] for c in cases])),
            "mean_prog_restored_E_pct": float(np.mean([c["prog_restored_E_pct"] for c in cases])),
            "max_prog_wrong_E_pct": float(np.max([c["prog_wrong_E_pct"] for c in cases])),
            "frac_cases_prog_ge_95_pct": 100.0 * float(np.mean([c["prog_restored_E_pct"] >= 95.0 for c in cases])),
            "worst_prog_case": {"program": worst_p["program"], "input": worst_p["input"], "prog_restored_E_pct": worst_p["prog_restored_E_pct"], "prog_wrong_E_pct": worst_p["prog_wrong_E_pct"]},
            "max_diss_case": {"program": max_e["program"], "input": max_e["input"], "E_cycle_active_kTln2": max_e["E_cycle_active_kTln2"], "E_per_cswap_active_kTln2": max_e["E_per_cswap_active_kTln2"]},
            "all_logically_exact": True,
        }
        return summ, cases

    s2_summ, s2_cases = summarize_Sn(2)
    s3_summ, s3_cases = summarize_Sn(3)

    print(f"\n=== S_2 (64 CASES, 7 CSWAPs/CYCLE) ===\n"
          f"  Copy: mean={s2_summ['mean_copy_E_fidelity_pct']:.2f}%, min={s2_summ['min_copy_E_fidelity_pct']:.2f}%\n"
          f"  Prog: mean={s2_summ['mean_prog_restored_E_pct']:.2f}%, min={s2_summ['min_prog_restored_E_pct']:.2f}% (max wrong={s2_summ['max_prog_wrong_E_pct']:.2f}%, >=95%: {s2_summ['frac_cases_prog_ge_95_pct']:.1f}%)\n"
          f"  Diss: cycle={s2_summ['mean_E_cycle_active_kTln2']:.3f} kTln2, /CSWAP={s2_summ['mean_E_per_cswap_active_kTln2']:.3f} kTln2 (+in={s2_summ['mean_E_per_cswap_with_in_kTln2']:.3f})")

    print(f"\n=== S_3 (2,048 CASES, 15 CSWAPs/CYCLE) ===\n"
          f"  Copy: mean={s3_summ['mean_copy_E_fidelity_pct']:.2f}%, min={s3_summ['min_copy_E_fidelity_pct']:.2f}%\n"
          f"  Prog: mean={s3_summ['mean_prog_restored_E_pct']:.2f}%, min={s3_summ['min_prog_restored_E_pct']:.2f}% (worst={s3_summ['worst_prog_case']}, >=95%: {s3_summ['frac_cases_prog_ge_95_pct']:.1f}%)\n"
          f"  Diss: cycle={s3_summ['mean_E_cycle_active_kTln2']:.3f} kTln2, /CSWAP={s3_summ['mean_E_per_cswap_active_kTln2']:.3f} kTln2 (+in={s3_summ['mean_E_per_cswap_with_in_kTln2']:.3f})")

    # Group S_3 by Hamming weight w = 0..8
    s3_by_w = {}
    for w in range(9):
        sub = [c for c in s3_cases if c["hamming_w"] == w]
        s3_by_w[str(w)] = {
            "n_cases": len(sub),
            "mean_prog_pct": float(np.mean([c["prog_restored_E_pct"] for c in sub])),
            "min_prog_pct": float(np.min([c["prog_restored_E_pct"] for c in sub])),
            "mean_per_cswap_kTln2": float(np.mean([c["E_per_cswap_active_kTln2"] for c in sub])),
        }

    # 3. Alpha ledger & reversible restoring stage cost
    alpha_ledger = compute_alpha_ledger()
    eps_layer = 1.0 - (s3_summ["min_prog_restored_E_pct"] / 100.0) ** (1.0 / 7.0)
    restore_cost = compute_restoring_stage_cost(model, eps_layer)
    print(f"\n=== REVERSIBLE RESTORING STAGE COST (eps/layer = {100*eps_layer:.3f}%) ===\n"
          f"  Parametric 2f_+ boost (1 wire): {restore_cost['parametric_boost_1wire_total_zJ']:.3f} zJ ({restore_cost['parametric_boost_1wire_kTln2']:.3f} kTln2; pump hyst={restore_cost['parametric_pump_hyst_zJ']:.4f} zJ)\n"
          f"  Bennett copy-refresh (1 wire):  {restore_cost['bennett_refresh_1wire_total_zJ']:.3f} zJ ({restore_cost['bennett_refresh_1wire_kTln2']:.3f} kTln2; H2 reset={restore_cost['bennett_entropy_reset_kTln2']:.3f} kTln2)")

    out = {
        "landauer_300K_zJ": E_LANDAUER_ZJ, "E_0_SNR10_zJ": E_0_SNR10_ZJ,
        "calibrated_propagator": {
            "rp1": model.rp1, "rm1_fresh": model.rm1_fresh, "dphi_1_fresh_rad": model.dphi_1_fresh,
            "rm1_chain": model.rm1_eff, "dphi_1_chain_rad": model.dphi_1,
            "rp0": model.rp0, "rm0_fresh": model.rm0_fresh, "dphi_0_fresh_rad": model.dphi_0_fresh,
            "rm0_chain": model.rm0_eff, "dphi_0_chain_rad": model.dphi_0,
            "E_fl_sym_1_zJ": model.E_fl_sym_1, "E_fl_anti_1_zJ": model.E_fl_anti_1,
            "E_fl_sym_0_zJ": model.E_fl_sym_0, "E_fl_anti_0_zJ": model.E_fl_anti_0,
            "E_idle_1wire_zJ": model.E_idle_1wire_zJ, "E_sw_tot_zJ": model.E_sw_tot_zJ,
        },
        "validation_vs_3d": {
            "S1_max_copy_diff_pp": max_cp_d, "S1_max_prog_diff_pp": max_pr_d,
            "S1_max_E_rel_diff_pct": max_e_rel, "chain_1to15_max_target_diff_pp": max_ch_d,
            "chain_1to15_comparison": chain_cmp,
        },
        "S2_summary": s2_summ, "S2_all_64_cases": s2_cases,
        "S3_summary": s3_summ, "S3_by_weight": s3_by_w,
        "alpha_ledger_R300": alpha_ledger,
        "reversible_restoring_stage_cost": restore_cost,
    }
    out_path = ROOT / "data" / "a15_s3_network_300k.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
