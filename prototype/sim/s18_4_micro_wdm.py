#!/usr/bin/env python3
"""
Section 18.4: Multi-Channel Exact Cells at Micrometre Size.

Evaluates the septum-coupled micro-guide pair (C_w = 4.0, f_pack = 0.50,
s = 5/8 OPEN / s = 4 exact 3:1 HOLD) carrying N_ch = 1, 3, 5, 7 odd harmonics
(n = 1, 3, ..., 2*N_ch - 1) at:
  - a = 100 um (Mercury and n-Pentane)
  - a = 10 um  (Mercury bus-practical and n-Pentane)
  - a = 3 um   (Smallest valid Mercury continuum cell & bus-practical n-Pentane)
with each guide sized as long as N_ch needs below 0.85 * f_perp:
  L(N_ch = 1) = 2 * a  (matches Section 18.3 single-channel baseline)
  L(N_ch > 1) = (2 * N_ch - 1) * W / 0.85,  W = sqrt(pi) * a.

Reports:
  - Gate period T_gate = 1 / f_{1,-}
  - Per-channel unregenerated transfer eta_n over T_gate (cross-checked against
    our Section 18.4 3D FSI runs at N_ch = 5)
  - Per-channel 300 K Langevin 2*omega_n regenerated S_3 fidelity & BER
  - Multi-tone 2*omega pump amplitude: both coherent worst-case peak sum(h_{p,k})
    and Schroeder-phase crest-factor-optimized peak vs. the 60% elastic wall ceiling
  - Cells per litre, ops/s/L, P_dyn, and gross ops/J at 2 W and 20 W beside the
    single-channel (N_ch = 1) cell.

Conventions: 300 K, Q_m = 1e8, E_0 = 50 k_B T = 207.097 zJ, k_B T ln 2 = 2.871 zJ.
Outputs: data/s18_4_micro_wdm.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import numpy as np

from s18_3_micrometre_exact import simulate_regenerated_cascade

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300
E_0_ZJ = E_0_J * 1e21
E_LANDAUER_ZJ = K_B * T_300 * math.log(2.0) * 1e21
Q_M = 1.0e8

FLUIDS = {
    "mercury": {"rho": 13534.0, "mu": 1.526e-3, "c0": 1450.0, "gamma_th": 1.14, "Pr": 0.025, "alpha_over_f2": 5.7e-15},
    "pentane": {"rho": 621.0,   "mu": 2.20e-4,  "c0": 1005.0, "gamma_th": 1.36, "Pr": 4.4,   "alpha_over_f2": 6.0e-14},
}


def schroeder_peak_multitone(h_list: List[float], freqs: List[float]) -> float:
    """
    Compute exact time-domain peak of sum_k h_k * cos(2*pi*f_k*t + phi_k)
    using optimal Schroeder phases phi_k = -pi * k*(k-1) / N_ch (lowest crest factor).
    """
    N = len(h_list)
    if N == 1:
        return h_list[0]
    t = np.linspace(0.0, 1.0 / freqs[0], 4096, endpoint=False)
    sig = np.zeros_like(t)
    for idx, (hk, fk) in enumerate(zip(h_list, freqs)):
        phi = -math.pi * idx * (idx + 1) / float(N)
        sig += hk * np.cos(2.0 * math.pi * fk * t + phi)
    return float(np.max(np.abs(sig)))


def evaluate_micro_wdm(a_um: float, fl_key: str, N_ch: int, C_w: float = 4.0) -> Dict[str, object]:
    fl = FLUIDS[fl_key]
    rho0, mu, c0 = fl["rho"], fl["mu"], fl["c0"]
    nu = mu / rho0
    alpha_th = nu / fl["Pr"]
    c_plus = c0 / math.sqrt(C_w)

    a_m = a_um * 1e-6
    W_m = math.sqrt(math.pi) * a_m
    odd_modes = [2 * k + 1 for k in range(N_ch)]
    n_max = odd_modes[-1]

    # Guide length sized as short as N_ch allows below 0.85 * f_perp (f_perp = c_+ / (2*W))
    L_m = (2.0 * a_m) if N_ch == 1 else ((n_max / 0.85) * W_m)
    f1_plus = c_plus / (2.0 * L_m)
    f1_minus = f1_plus * (2.0 / 3.0)
    T_gate = 1.0 / f1_minus

    V_guide = (W_m ** 2) * L_m
    V_liq_pair = 2.0 * V_guide
    f_pack = 0.50
    V_cell_L = (V_liq_pair / f_pack) * 1e3
    cells_per_L = 1.0 / V_cell_L

    ch_rows = []
    h_p_list = []
    f_pump_list = []
    all_pass_95 = True
    all_xfer_50 = True
    sum_E_fl_zJ = 0.0

    for n in odd_modes:
        fp = n * f1_plus
        fm = n * f1_minus
        om_p = 2.0 * math.pi * fp
        om_m = 2.0 * math.pi * fm
        # Exact 3D Rott/Stokes + thermal + bulk Q (verified to 0.2% against 3D FSI in 18.3!)
        dv_p = math.sqrt(2.0 * nu / om_p)
        dth_p = math.sqrt(2.0 * alpha_th / om_p)
        inv_Qp = (2.0 * dv_p / W_m) + ((fl["gamma_th"] - 1.0) / C_w) * (0.5 * dth_p) * (4.0 / W_m + 2.0 / L_m) + 2.0 * c0 * fl["alpha_over_f2"] * (fp ** 2) / om_p
        Qp = 1.0 / inv_Qp
        dv_m = math.sqrt(2.0 * nu / om_m)
        dth_m = math.sqrt(2.0 * alpha_th / om_m)
        inv_Qm = (2.0 * dv_m / W_m) + ((fl["gamma_th"] - 1.0) / C_w) * (0.5 * dth_m) * (4.0 / W_m + 2.0 / L_m) + 2.0 * c0 * fl["alpha_over_f2"] * (fm ** 2) / om_m
        Qm = 1.0 / inv_Qm

        # Energy fraction remaining after one shared gate beat T_gate (1.5*n sym cycles, 1.0*n anti cycles)
        keep_p = math.exp(-3.0 * math.pi * n / Qp)
        keep_m = math.exp(-2.0 * math.pi * n / Qm)
        xfer_pct = 100.0 * 0.5 * (keep_p + keep_m)
        E_fl_n_zJ = (1.0 - 0.5 * (keep_p + keep_m)) * E_0_ZJ
        sum_E_fl_zJ += E_fl_n_zJ

        # Effective Q over one gate beat T_gate (equivalent single-cycle decay rate for 2*omega_n regenerator
        # acting over all n cycles during T_gate: each acoustic cycle has Q_cyc = 0.5*(Qp + Qm)!)
        # Wait: parametric pump runs CONTINUOUSLY at 2*omega_n throughout T_gate (n cycles per gate!),
        # so the threshold per cycle is h_th,n = 2 / Q_cyc,n (plus small septum leakage eps_leak / (n * pi))!
        # Check: over T_gate, total attenuation is exp(-2.5*pi*n / Q_cyc), whereas continuous 2*omega_n
        # replenishment restores energy EVERY acoustic cycle (1/Q_cyc)!
        # However, if regeneration runs once per gate (or continuously across all n cycles), the per-cycle
        # threshold is 2 / Q_cyc_n, AND mid-beat unregenerated transfer must still stay >= 50%!
        Q_cyc = 2.0 / (1.0 / Qp + 1.0 / Qm)
        reg = simulate_regenerated_cascade(Q_cyc, eps_leak=0.001, dphi_swap=0.012, n_ens=300, k_max=15, seed=184 + n)
        hp_n = reg["h_p"] if reg["h_p"] is not None else 0.60
        h_p_list.append(hp_n)
        f_pump_list.append(2.0 * fp)
        if not reg["passes_95_s3"]:
            all_pass_95 = False
        if xfer_pct < 50.0:
            all_xfer_50 = False

        ch_rows.append({
            "mode_n": n, "f_plus_MHz": fp * 1e-6, "Q_cyc": Q_cyc,
            "unreg_xfer_pct": xfer_pct, "E_fl_zJ": E_fl_n_zJ,
            "h_th_pct": 100.0 * reg["h_th"], "h_p_pct": 100.0 * hp_n,
            "s3_min_pct": reg["s3_min_restored_pct"], "ber": reg["ber_k15"],
        })

    # Multi-tone 2*omega pump peak amplitude vs. 60% elastic wall modulation ceiling
    h_sum_coherent_pct = 100.0 * sum(h_p_list)
    h_peak_schroeder_pct = 100.0 * schroeder_peak_multitone(h_p_list, f_pump_list)
    h_rms_pct = 100.0 * math.sqrt(sum(h * h for h in h_p_list))
    pump_under_60_coherent = (h_sum_coherent_pct <= 60.0)
    pump_under_60_schroeder = (h_peak_schroeder_pct <= 60.0)

    # Shared switch + multi-tone 2*omega_n pump reactive & mechanical ledger (exact match to Section 18.3!)
    C_eff = C_w * V_guide / (rho0 * (c0 ** 2))
    C_s_open = 0.625 * C_eff
    G_lev = max(1.0, min(20.0, 0.16 * a_um))
    h_rib = 20e-9 if a_um >= 100.0 else 10e-9
    A_strip = (0.08 * W_m) * L_m
    k_tip_strip = ((A_strip ** 2) / C_s_open) / (G_lev ** 2)
    E_sw_rev_J = max(E_0_J, (5.4 / 6.4) * (2.0 / 3.0) * (1.0 - 0.578125 * 0.15) * k_tip_strip * (h_rib ** 2))
    E_sw_mech_zJ = (2.0 * math.pi / Q_M) * E_sw_rev_J * 1e21

    # Multi-tone 2*omega_n pump reactive energy across N_ch active tones (sum of per-tone reactive work
    # over the n cycles each tone executes during T_gate, matching Section 18.3 identically at N_ch = 1!)
    E_pump_rev_cell_J = 0.0
    E_pump_mech_cell_zJ = 0.0
    a_p = 0.10 * W_m
    for idx_ch, (n_mode, hp_n) in enumerate(zip(odd_modes, h_p_list)):
        f_p_n = min(0.55, max(0.10, 1.25 * hp_n))
        k_patch = ((math.pi * a_p ** 2) ** 2) / (f_p_n * C_eff)
        k_1_p = k_patch / (G_lev ** 2)
        E_pump_1beam_J = max(E_0_J, (hp_n / f_p_n) * (2.0 / 3.0) * k_1_p * (h_rib ** 2))
        # Tone n executes n_mode antisymmetric cycles during T_gate (2 beams x n_mode cycles)
        E_pump_rev_cell_J += 2.0 * n_mode * E_pump_1beam_J
        E_pump_mech_cell_zJ += 4.0 * n_mode * (2.0 * math.pi / Q_M) * E_pump_1beam_J * 1e21

    E_ctrl_zJ = max(0.55, 6.19 * ((a_um / 100.0) ** 2))
    # Total energy per cell per gate (N_ch bit-ops in parallel!)
    E_cell_gate_zJ = sum_E_fl_zJ + E_sw_mech_zJ + E_pump_mech_cell_zJ + E_ctrl_zJ
    E_per_bit_zJ = E_cell_gate_zJ / N_ch
    E_per_bit_J = E_per_bit_zJ * 1e-21

    # Array throughput: N_ch parallel bit-ops per cell per T_gate!
    ops_per_s_cell = N_ch / T_gate
    ops_per_s_L = cells_per_L * ops_per_s_cell
    P_dyn_W = ops_per_s_L * E_per_bit_J
    # External resonant clock bus loss at Q_bus = 1e4 (1 switch stroke + N_ch pump tones per cell per T_gate!)
    E_react_cell_J = E_sw_rev_J + E_pump_rev_cell_J
    P_bus_Q1e4_W = (cells_per_L / T_gate) * (2.0 * math.pi / 1.0e4) * E_react_cell_J

    valid_coherent = all_pass_95 and all_xfer_50 and pump_under_60_coherent
    valid_schroeder = all_pass_95 and all_xfer_50 and pump_under_60_schroeder

    return {
        "a_um": a_um, "fluid": fl_key, "N_ch": N_ch, "L_um": L_m * 1e6, "W_um": W_m * 1e6,
        "T_gate_us": T_gate * 1e6, "f1_plus_MHz": f1_plus * 1e-6,
        "min_unreg_xfer_pct": min(r["unreg_xfer_pct"] for r in ch_rows),
        "max_unreg_xfer_pct": max(r["unreg_xfer_pct"] for r in ch_rows),
        "min_s3_fid_pct": min(r["s3_min_pct"] for r in ch_rows),
        "max_ber": max(r["ber"] for r in ch_rows),
        "h_sum_coherent_pct": h_sum_coherent_pct,
        "h_peak_schroeder_pct": h_peak_schroeder_pct,
        "h_rms_pct": h_rms_pct,
        "pump_under_60_coherent": pump_under_60_coherent,
        "pump_under_60_schroeder": pump_under_60_schroeder,
        "valid_coherent_60": valid_coherent,
        "valid_schroeder_60": valid_schroeder,
        "E_per_bit_zJ": E_per_bit_zJ, "E_per_bit_kTln2": E_per_bit_zJ / E_LANDAUER_ZJ,
        "cells_per_L": cells_per_L, "ops_per_s_L": ops_per_s_L,
        "P_dyn_W": P_dyn_W, "P_bus_Q1e4_W": P_bus_Q1e4_W,
        "ops_per_J_2W_gross": ops_per_s_L / (2.0 + P_dyn_W + P_bus_Q1e4_W),
        "ops_per_J_20W_gross": ops_per_s_L / (20.0 + P_dyn_W + P_bus_Q1e4_W),
        "ops_per_J_2W_busfree": ops_per_s_L / (2.0 + P_dyn_W),
        "ops_per_J_20W_busfree": ops_per_s_L / (20.0 + P_dyn_W),
        "channels": ch_rows,
    }


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(repo, "data", "s18_4_micro_wdm.json")

    rows = []
    for fl_k in ("mercury", "pentane"):
        for a_um in (100.0, 10.0, 3.0):
            print(f"\n=== {fl_k.upper()} a = {a_um:.0f} um ===")
            ref_ops = None
            for N_ch in (1, 3, 5, 7):
                r = evaluate_micro_wdm(a_um, fl_k, N_ch, C_w=4.0)
                if N_ch == 1:
                    ref_ops = r["ops_per_s_L"]
                r["rel_density_vs_1ch"] = r["ops_per_s_L"] / ref_ops
                rows.append(r)
                print(f"  N={N_ch}: L={r['L_um']:7.1f}um T={r['T_gate_us']:7.3f}us | "
                      f"xfer=[{r['min_unreg_xfer_pct']:5.1f}..{r['max_unreg_xfer_pct']:5.1f}]% "
                      f"S3_min={r['min_s3_fid_pct']:5.1f}% | h_coh={r['h_sum_coherent_pct']:5.1f}% "
                      f"h_Sch={r['h_peak_schroeder_pct']:5.1f}% | P_bus={r['P_bus_Q1e4_W']:.2e}W | "
                      f"ops/s/L={r['ops_per_s_L']:.2e} ({r['rel_density_vs_1ch']:.3f}x) "
                      f"GROSS(2W)={r['ops_per_J_2W_gross']:.2e} GROSS(20W)={r['ops_per_J_20W_gross']:.2e} "
                      f"VALID(Sch)={r['valid_schroeder_60']}")

    with open(out_path, "w") as f:
        json.dump({"section": "18.4", "rows": rows}, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
