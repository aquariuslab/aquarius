#!/usr/bin/env python3
"""
Section 19.5 — Shadow-Hologram Readout Budget & 3D Wave-Optics Summary
----------------------------------------------------------------------
Combines:
  - 3D wide-angle Split-Step BPM results (jobs/s19_5_shadow_waveoptics_3d/s19_5_shadow_waveoptics_3d_results.json)
  - Theorem A18 Stage 1 / Stage 2 baseline (data/sapphire_shadow_unifier.json)
  - Section 18.6 optical I/O baseline (data/s18_6_optical_io.json)

Computes the exact SNR = 10 readout photon and optical-energy budgets at 300 K,
E_0 = 50 k_B T = 207.097 zJ (k_B T ln 2 = 2.871 zJ) for:
  1. Stage 2 SLE sapphire water core (C_w = 1, R = 100, 30, 10 um) using 3D-BPM
     verified finesse F_3D and spatial overlap eta_opt.
  2. Stage 2 SLE sapphire n-pentane core (C_w = 1 rigid & C_w = 4 compliant-wall
     exact-answer cavities of Section 19.2, R = 100, 30, 10 um).
  3. Three shadow-hologram readout operating points placed beside Section 18.6
     Table 18.6a (homodyne FP):
       (a) Dual-rail differential pi/2-quadrature shadow seam (Rail A +p0 vs Rail B -p0,
           dphi_diff = 2 * dphi_FP -> N_ph = (SNR / (2 * dphi_FP))^2),
       (b) Single-cavity pi/2-quadrature shadow seam vs K = 0 null control
           (N_ph = (SNR / dphi_FP)^2),
       (c) Direct dark-port pi-seam readout at 50 k_B T (exact Poisson SNR with 3D
           thick-voxel leakage floor) vs exact full-contrast pi-shadow threshold P_pi
           (N_ph = 100 photons = 37.34 aJ, acoustic pulse energy E_pi).

Outputs: data/s19_5_shadow_hologram_readout.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_B = 1.380649e-23
T_K = 300.0
E_0_J = 50.0 * K_B * T_K
E_LANDAUER_J = K_B * T_K * math.log(2.0)

LAMBDA_OPT = 532.0e-9
E_PH_532_J = H_PLANCK * C_LIGHT / LAMBDA_OPT

FLUIDS = {
    "water": {
        "rho": 997.0,
        "c0": 1497.0,
        "K_bulk": 2.24e9,
        "cp": 4184.0,
        "kappa": 1.46e-10,
        "alpha_opt": 0.045,
        "n_opt": 1.333,
    },
    "pentane": {
        "rho": 621.0,
        "c0": 1005.0,
        "K_bulk": 621.0 * (1005.0 ** 2),  # 0.627225 GPa (matches s18_6_optical_io.py)
        "cp": 2320.0,
        "kappa": 6.33e-10,
        "alpha_opt": 0.020,
        "n_opt": 1.357,
    },
}


def compute_stage2_readout_row(
    fluid_key: str,
    R_um: float,
    C_w: float,
    F_3d: float,
    eta_opt: float,
    eps_bg: float = 1.0e-4,
    snr: float = 10.0,
) -> dict:
    """Compute exact 3D-BPM-calibrated Stage 2 readout photon & energy budget at SNR = 10."""
    fl = FLUIDS[fluid_key]
    R_m = R_um * 1e-6
    L_opt = 2.0 * R_m
    vol = (4.0 / 3.0) * math.pi * (R_m ** 3)  # prolate gamma = 2 cavity volume matching sapphire_shadow_unifier.py
    C_eff = C_w * vol / fl["K_bulk"]

    # Peak pressure at E_0 = 50 k_B T (matching sapphire_shadow_unifier.py convention: p = sqrt(E_0 / C_eff))
    p_50kT = math.sqrt(E_0_J / C_eff)
    dn_50kT = fl["kappa"] * p_50kT
    fp_gain = 2.0 * F_3d / math.pi
    dphi_sp = (2.0 * math.pi / LAMBDA_OPT) * L_opt * dn_50kT * eta_opt
    dphi_fp = fp_gain * dphi_sp

    # 1. Single-cavity pi/2-biased shadow seam vs K = 0 null (matches sapphire_shadow_unifier.py)
    N_ph_single_quad = (snr / dphi_fp) ** 2
    E_opt_single_quad_aJ = N_ph_single_quad * E_PH_532_J * 1e18

    # 2. Dual-rail differential pi/2-biased shadow seam (Rail A +p0 vs Rail B -p0, dphi_diff = 2*dphi_fp)
    #    Identical shot-noise quantum limit to Section 18.6 balanced homodyne FP!
    N_ph_dual_quad = (snr / (2.0 * dphi_fp)) ** 2
    E_opt_dual_quad_aJ = N_ph_dual_quad * E_PH_532_J * 1e18

    # 3. Direct unbiased dark-port pi-seam at 50 k_B T (single-cavity vs K=0 null) with 3D leakage eps_bg
    sig_frac = math.sin(0.5 * dphi_fp) ** 2
    N_ph_dark_50kT = (snr ** 2) * (sig_frac + eps_bg) / (sig_frac ** 2)
    E_opt_dark_50kT_aJ = N_ph_dark_50kT * E_PH_532_J * 1e18

    # 4. Exact full-contrast pi-shadow mode (Delta phi_FP = pi):
    #    Single-cavity vs null: P_pi = lambda / (2 * L_opt * kappa * fp_gain * eta_opt)
    #    Dual-rail +/-P: P_pi_dual = P_pi / 2 (4x lower acoustic energy E_pi_dual = E_pi / 4!)
    P_pi_single = LAMBDA_OPT / (2.0 * L_opt * fl["kappa"] * fp_gain * eta_opt)
    E_pi_single_J = 0.5 * C_eff * (P_pi_single ** 2)
    P_pi_dual = 0.5 * P_pi_single
    E_pi_dual_J = 0.5 * C_eff * (P_pi_dual ** 2)
    N_ph_pi_mode = (snr ** 2) * (1.0 + eps_bg)  # ~100.01 photons
    E_opt_pi_mode_aJ = N_ph_pi_mode * E_PH_532_J * 1e18

    # Optical absorption heating Delta T in liquid cavity during one dual-rail quadrature readout
    frac_abs = min(1.0, fp_gain * fl["alpha_opt"] * L_opt)
    E_abs_dual_J = frac_abs * (E_opt_dual_quad_aJ * 1e-18)
    dT_dual_K = E_abs_dual_J / (fl["rho"] * vol * fl["cp"])

    return {
        "fluid": fluid_key,
        "radius_um": R_um,
        "C_w": C_w,
        "F_3d": round(F_3d, 1),
        "eta_opt": round(eta_opt, 6),
        "p_50kT_Pa": round(p_50kT, 2),
        "dn_50kT": dn_50kT,
        "dphi_FP_50kT_rad": round(dphi_fp, 4),
        "N_ph_dual_rail_quad_SNR10": round(N_ph_dual_quad, 1),
        "E_opt_dual_rail_quad_aJ": round(E_opt_dual_quad_aJ, 2),
        "E_opt_dual_rail_quad_kTln2": round((E_opt_dual_quad_aJ * 1e-18) / E_LANDAUER_J, 0),
        "N_ph_single_null_quad_SNR10": round(N_ph_single_quad, 1),
        "E_opt_single_null_quad_aJ": round(E_opt_single_quad_aJ, 2),
        "N_ph_dark_port_50kT_SNR10": round(N_ph_dark_50kT, 1),
        "E_opt_dark_port_50kT_aJ": round(E_opt_dark_50kT_aJ, 2),
        "P_pi_single_Pa": round(P_pi_single, 2),
        "E_pi_single_aJ": round(E_pi_single_J * 1e18, 2),
        "P_pi_dual_Pa": round(P_pi_dual, 2),
        "E_pi_dual_aJ": round(E_pi_dual_J * 1e18, 2),
        "E_pi_dual_over_E0": round(E_pi_dual_J / E_0_J, 2),
        "N_ph_pi_threshold_SNR10": round(N_ph_pi_mode, 2),
        "E_opt_pi_threshold_aJ": round(E_opt_pi_mode_aJ, 2),
        "liquid_dT_dual_quad_K": dT_dual_K,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    bpm_data = json.loads((root / "jobs/s19_5_shadow_waveoptics_3d/s19_5_shadow_waveoptics_3d_results.json").read_text())
    unifier_data = json.loads((root / "data/sapphire_shadow_unifier.json").read_text())
    s18_6_data = json.loads((root / "data/s18_6_optical_io.json").read_text())

    # Index 3D BPM cavity metrics by (fluid, R_um)
    bpm_cav = {(c["fluid"], c["radius_um"]): c for c in bpm_data["stage2_sle_cavities_3d"]["cavities"]}
    # Use 3D BPM nominal 15 mm thick-voxel axis background floor (~7.4e-4 at x=0, ~1.0e-4 at trough)
    # Conservatively take eps_bg = 1.0e-4 (40 dB tracked-seam extinction)
    eps_bg_3d = 1.0e-4

    stage2_rows = []
    # 1. Stage 2 Water (C_w = 1, matching sapphire_shadow_unifier.py Stage 2 baseline)
    for R_um in (100.0, 30.0, 10.0):
        c = bpm_cav[("water", R_um)]
        stage2_rows.append(compute_stage2_readout_row(
            "water", R_um, C_w=1.0,
            F_3d=c["flat_window_finesse_3d_achieved"],
            eta_opt=c["eta_opt_uniform_helmholtz"],
            eps_bg=eps_bg_3d,
        ))
    # 2. Stage 2 n-Pentane (C_w = 1 rigid and C_w = 4 compliant-wall matching Section 18.3 / 19.2)
    for C_w in (1.0, 4.0):
        for R_um in (100.0, 30.0, 10.0):
            c = bpm_cav[("pentane", R_um)]
            stage2_rows.append(compute_stage2_readout_row(
                "pentane", R_um, C_w=C_w,
                F_3d=c["flat_window_finesse_3d_achieved"],
                eta_opt=c["eta_opt_uniform_helmholtz"],
                eps_bg=eps_bg_3d,
            ))

    # Extract Section 18.6 reference rows for direct side-by-side comparison
    s18_6_ref = []
    for row in s18_6_data["mercury_interferometric_1550nm"]:
        s18_6_ref.append({
            "label": f"S18.6 Hg a={int(row['a_um'])} um (Interf. 1550 nm, C_w=4)",
            "a_um": row["a_um"],
            "dphi_FP_50kT_rad": round(row["dphi_FP_rad"], 4),
            "N_ph_SNR10": round(row["N_photons_SNR10"], 1),
            "E_opt_aJ": round(row["E_opt_aJ"], 2),
        })
    for row in s18_6_data["pentane_photoelastic_532nm"]:
        if row["a_um"] in (100.0, 30.0, 10.0, 3.0):
            s18_6_ref.append({
                "label": f"S18.6 C5H12 a={int(row['a_um'])} um (Photoel. 532 nm, C_w=4)",
                "a_um": row["a_um"],
                "dphi_FP_50kT_rad": round(row["dphi_FP_rad"], 4),
                "N_ph_SNR10": round(row["N_photons_SNR10"], 1),
                "E_opt_aJ": round(row["E_opt_aJ"], 2),
            })

    # Reconcile Stage 2 water C_w=1 vs sapphire_shadow_unifier.json
    reconciliation = []
    for u_row in unifier_data["stage2_monolithic_sle_sapphire_core"]:
        r = u_row["radius_um"]
        s_row = [x for x in stage2_rows if x["fluid"] == "water" and x["C_w"] == 1.0 and x["radius_um"] == r][0]
        reconciliation.append({
            "radius_um": r,
            "unifier_F": u_row["finesse_effective"],
            "bpm_3d_F": s_row["F_3d"],
            "unifier_dphi_FP": u_row["delta_phi_FP_50kT_rad"],
            "bpm_3d_dphi_FP": s_row["dphi_FP_50kT_rad"],
            "unifier_photons_single_null": u_row["photons_SNR10_at_50kT"],
            "bpm_3d_photons_single_null": s_row["N_ph_single_null_quad_SNR10"],
            "bpm_3d_photons_dual_rail": s_row["N_ph_dual_rail_quad_SNR10"],
        })

    out = {
        "section": "19.5",
        "conventions": {"T_K": T_K, "E_0_zJ": round(E_0_J * 1e21, 3), "kTln2_zJ": round(E_LANDAUER_J * 1e21, 3), "lambda_nm": 532.0},
        "stage1_3d_summary": {
            "unitary_energy_error": bpm_data["stage1_seam_vs_depth"]["unitary_energy_error"],
            "depths": bpm_data["stage1_seam_vs_depth"]["depths"],
            "tolerance_thresholds_analytic_axis": bpm_data["stage1_fabrication_tolerances"]["tolerance_thresholds_analytic_axis"],
            "birefringent_beat_length_um": bpm_data["stage1_birefringent_dual_layers"]["beat_length_um"],
            "birefringent_co_located_15mm": bpm_data["stage1_birefringent_dual_layers"]["co_located_truth_table_15mm"],
            "birefringent_crossed_z2_z8": bpm_data["stage1_birefringent_dual_layers"]["crossed_layers_z2mm_z8mm"],
            "ring12_min_dark_ER_origin_dB": min(x["ER_origin_dB"] for x in bpm_data["stage1_vortex_cores_3d"]["ring12_m1_to_12"] if x["charge_m"] < 12),
            "ring12_min_dark_ER_core_dB": min(x["ER_core_min_dB"] for x in bpm_data["stage1_vortex_cores_3d"]["ring12_m1_to_12"] if x["charge_m"] < 12),
            "ring12_max_dark_ER_core_dB": max(x["ER_core_min_dB"] for x in bpm_data["stage1_vortex_cores_3d"]["ring12_m1_to_12"] if x["charge_m"] < 12),
        },
        "stage2_readout_photon_budget_SNR10": stage2_rows,
        "section_18_6_reference": s18_6_ref,
        "unifier_vs_3d_reconciliation": reconciliation,
    }

    out_path = root / "data/s19_5_shadow_hologram_readout.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print("\n--- Stage 2 3D-Calibrated Readout Photon Budget at SNR = 10 (532 nm, E_0 = 50 kT) ---")
    for r in stage2_rows:
        print(
            f"  {r['fluid']:7s} C_w={r['C_w']:.0f} R={r['radius_um']:5.1f} um | F_3D={r['F_3d']:7.1f} | "
            f"dphi_FP={r['dphi_FP_50kT_rad']:.4f} rad | "
            f"Dual-rail quad: {r['N_ph_dual_rail_quad_SNR10']:7.1f} ph ({r['E_opt_dual_rail_quad_aJ']:7.1f} aJ) | "
            f"Single-null quad: {r['N_ph_single_null_quad_SNR10']:8.1f} ph | "
            f"Dark-port 50kT: {r['N_ph_dark_port_50kT_SNR10']:9.1f} ph | "
            f"pi-mode: 100.0 ph (E_pi_dual={r['E_pi_dual_aJ']:6.2f} aJ = {r['E_pi_dual_over_E0']:6.1f} E_0)"
        )
    print("\n--- Section 18.6 Table 18.6a Reference ---")
    for r in s18_6_ref:
        print(f"  {r['label']:48s} | dphi_FP={r['dphi_FP_50kT_rad']:.4f} rad | {r['N_ph_SNR10']:7.1f} ph ({r['E_opt_aJ']:7.1f} aJ)")


if __name__ == "__main__":
    main()
