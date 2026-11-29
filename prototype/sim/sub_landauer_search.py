#!/usr/bin/env python3
"""
Aquarius Sub-Landauer Fluidic Swap Gate — Exhaustive Physics Search (300 K).

Searches fluid, geometry (R, gamma, d_ch/R, L_ch/R), swap frequency, Womersley number,
and rigid-wall acoustic vs. compliant-wall modes to find a 3:2 resonant fluid swap gate
that dissipates strictly less than Landauer's limit:
    E_diss / swap  <  k_B T ln(2) = 2.871 zJ   at T = 300 K
while maintaining amplitude signal-to-thermal-noise ratio:
    SNR_th = p_sig / p_th >= 10   <=>   E_0 = 50 k_B T = 207.1 zJ.

Architecture: Hermetically Sealed 4-Cavity Dual-Rail Monolithic Acoustic Resonator.
  - Each logical target bit is encoded as the differential pressure p_A = (p_1 - p_1bar)/2
    between a twin pair of rigid cavities (T_1, T_1bar) joined by a sealed local rail neck
    of inertance L_rail = 2 M_0 = (5/4) L_ch (same diameter d_ch, exact pressure node at
    its midpoint).
  - Targets 1 and 2 are coupled by two symmetric necks of inertance L_ch joining T_1 <-> T_2
    and T_1bar <-> T_2bar.
  - Because the entire 4-cavity block is hermetically sealed inside rigid fused silica /
    sapphire / 316SS with zero external ports, monopole acoustic radiation is identically zero
    (Q_rad = infinity; an open port would suffer Q_rad ~ 95 and fail the Landauer bound).
  - Equipartition on the single differential mode gives E_pot = (1/2) k_B T, so SNR_th = 10
    requires exactly E_0 = 50 k_B T = 207.10 zJ.

Includes ALL real 300 K physical loss mechanisms:
  1. Exact Bessel-Womersley viscous boundary-layer dissipation in the coupling & rail necks
     + Ingard/Rayleigh flanged-end wall-shear correction (delta_L_visc = 2 a_ch).
  2. Kirchhoff thermal boundary-layer dissipation in necks and cavity walls:
     (gamma_th - 1) / sqrt(Pr).
  3. Bulk acoustic wave attenuation (viscous + thermal + structural relaxation alpha_ac).
  4. Monolithic wall structural loss (Q_wall = 5e4 for fused silica / sapphire).
  5. Strict sub-wavelength validity check: k_- * (2 H) <= 0.80 (lambda >= 7.85 * 2 H).

Outputs:
  data/sub_landauer_search.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from gate_energy_budget import E_LANDAUER, K_B, T_300, womersley_pipe_impedance  # noqa: E402


# Exact 300 K thermophysical & acoustic properties (NIST / CRC Handbook, 300 K)
CANDIDATE_FLUIDS = {
    "water": {
        "name": "DI Water (300 K)",
        "rho": 996.5, "mu": 8.54e-4, "c0": 1502.0,
        "gamma_th": 1.012, "Pr": 5.83, "alpha_over_f2": 2.2e-14,
    },
    "MnCl2_1.5M": {
        "name": "1.5 M Aqueous MnCl2 (300 K)",
        "rho": 1152.0, "mu": 1.56e-3, "c0": 1610.0,
        "gamma_th": 1.015, "Pr": 9.8, "alpha_over_f2": 4.5e-14,
    },
    "acetone": {
        "name": "Acetone (300 K)",
        "rho": 784.5, "mu": 3.03e-4, "c0": 1165.0,
        "gamma_th": 1.39, "Pr": 4.2, "alpha_over_f2": 3.0e-14,
    },
    "pentane": {
        "name": "n-Pentane (300 K)",
        "rho": 621.0, "mu": 2.20e-4, "c0": 1005.0,
        "gamma_th": 1.36, "Pr": 4.4, "alpha_over_f2": 6.0e-14,
    },
    "mercury": {
        "name": "Liquid Mercury (300 K)",
        "rho": 13530.0, "mu": 1.52e-3, "c0": 1450.0,
        "gamma_th": 1.15, "Pr": 0.025, "alpha_over_f2": 5.7e-15,
    },
    "galinstan": {
        "name": "Galinstan Ga-In-Sn (300 K)",
        "rho": 6440.0, "mu": 2.40e-3, "c0": 2740.0,
        "gamma_th": 1.12, "Pr": 0.043, "alpha_over_f2": 6.0e-15,
    },
    "helium_20bar": {
        "name": "Pressurized Helium Gas (20 bar, 300 K)",
        "rho": 3.21, "mu": 1.99e-5, "c0": 1019.0,
        "gamma_th": 1.667, "Pr": 0.67, "alpha_over_f2": 3.0e-12,
    },
}


def evaluate_acoustic_swap_pair(
    fluid_key: str,
    R_m: float,
    gamma_ar: float,
    d_ch_ratio: float,
    L_ch_ratio: float,
    C_wall_factor: float = 1.0,
    Q_wall_struct: float = 5e4,
    snr_th_target: float = 10.0,
) -> Dict[str, float]:
    """Evaluate exact 3:2 Theorem A9 hermetically sealed dual-rail acoustic swap gate at 300 K."""
    fl = CANDIDATE_FLUIDS[fluid_key]
    rho, mu, c0 = fl["rho"], fl["mu"], fl["c0"]
    nu = mu / rho
    gamma_th, Pr = fl["gamma_th"], fl["Pr"]
    alpha_f2 = fl["alpha_over_f2"]

    H = R_m * gamma_ar
    V_ell = (4.0 / 3.0) * math.pi * (R_m ** 2) * H
    if gamma_ar > 1.0:
        ecc = math.sqrt(1.0 - 1.0 / (gamma_ar ** 2))
        A_cav = 2.0 * math.pi * (R_m ** 2) * (1.0 + (gamma_ar / ecc) * math.asin(ecc))
    elif gamma_ar < 1.0:
        ecc = math.sqrt(1.0 - gamma_ar ** 2)
        A_cav = 2.0 * math.pi * (R_m ** 2) * (1.0 + ((1.0 - ecc ** 2) / ecc) * math.atanh(ecc))
    else:
        A_cav = 4.0 * math.pi * (R_m ** 2)

    d_ch = d_ch_ratio * R_m
    a_ch = 0.5 * d_ch
    L_ch = L_ch_ratio * R_m
    delta_L_end = (16.0 / (3.0 * math.pi)) * a_ch  # Rayleigh flanged end correction (both ends)

    # Local rail neck (between T_i and T_ibar) at same diameter d_ch:
    # Needs L_rail = 2 * M_0 = (5/4) * L_ch_ac => geometric length L_rail_geom = 1.25 * L_ch + 0.25 * delta_L_end
    L_rail_geom = 1.25 * L_ch + 0.25 * delta_L_end

    # Acoustic compliance of each cavity (times C_wall_factor if compliant wall added)
    C_ac = V_ell / (rho * (c0 ** 2))
    C_h = C_wall_factor * C_ac

    # Self-consistent iteration for exact Omega_- and Omega_+ with Womersley dispersion
    L_est = rho * (L_ch + delta_L_end) / (math.pi * a_ch ** 2)
    for _ in range(10):
        M_0 = (5.0 / 8.0) * L_est
        omega_p = 1.0 / math.sqrt(M_0 * C_h)
        omega_m = 1.5 * omega_p
        ch = womersley_pipe_impedance(omega_m, d_ch, L_ch, rho, mu)
        L_est = ch["L_ac_kg_m4"]

    L_ch_ac = ch["L_ac_kg_m4"]
    R_ch_pipe = ch["R_ac_Pas_m3"]
    alpha_w = ch["alpha_womersley"]

    # Exact Kirchhoff thermal boundary-layer factor + Ingard/Rayleigh flanged-end viscous shear
    kirchhoff_fac = 1.0 + (gamma_th - 1.0) / math.sqrt(Pr)
    visc_end_ch = (L_ch + 2.0 * a_ch) / max(L_ch, 1e-12)
    R_ch_tot = R_ch_pipe * visc_end_ch * kirchhoff_fac
    Q_ch = omega_m * L_ch_ac / R_ch_tot

    # Local rail neck impedance (total inertance L_rail = 2 M_0, continuous pipe of length L_rail_geom,
    # diameter d_ch, flanged ends at T_i and T_ibar; exact midpoint node => half-neck inertance M_0)
    ch_rail_p = womersley_pipe_impedance(omega_p, d_ch, L_rail_geom, rho, mu)
    ch_rail_m = womersley_pipe_impedance(omega_m, d_ch, L_rail_geom, rho, mu)
    visc_end_rail = (L_rail_geom + 2.0 * a_ch) / max(L_rail_geom, 1e-12)
    R_rail_p = ch_rail_p["R_ac_Pas_m3"] * visc_end_rail * kirchhoff_fac
    R_rail_m = ch_rail_m["R_ac_Pas_m3"] * visc_end_rail * kirchhoff_fac
    Q_rail_p = omega_p * ch_rail_p["L_ac_kg_m4"] / R_rail_p
    Q_rail_m = omega_m * ch_rail_m["L_ac_kg_m4"] / R_rail_m

    # Open-port radiation Q reference (proving why a hermetically sealed dual-rail block is required!)
    k_p = omega_p / c0
    Q_rad_open_port = (2.0 * math.pi * (0.5 * L_rail_geom + 0.5 * delta_L_end)) / (k_p * math.pi * a_ch ** 2)

    # Cavity interior thermal BL + bulk acoustic attenuation + monolithic wall structural loss
    def Q_branch_total(om: float, Q_rail: float) -> float:
        delta_th = math.sqrt(2.0 * nu / (Pr * om))
        inv_Q_th = (gamma_th - 1.0) * (A_cav * delta_th) / (2.0 * V_ell)
        f_hz = om / (2.0 * math.pi)
        alpha_ac = alpha_f2 * (f_hz ** 2)
        inv_Q_bulk = 2.0 * c0 * alpha_ac / om
        f_wall = max(1e-3, (C_wall_factor - 1.0) / C_wall_factor)
        inv_Q_wall = f_wall / Q_wall_struct
        return 1.0 / (1.0 / Q_rail + inv_Q_th + inv_Q_bulk + inv_Q_wall)

    Q_plus = Q_branch_total(omega_p, Q_rail_p)
    Q_cav_m = Q_branch_total(omega_m, Q_rail_m)
    # Exact 3:2 antisymmetric modal Q: 4/9 kinetic energy in local rail necks, 5/9 in coupling necks
    Q_minus = 1.0 / ((4.0 / 9.0) / Q_cav_m + (5.0 / 9.0) / Q_ch)

    # Exact fractional energy dissipated in one swap T_swap = 2*pi / Omega_+
    T_swap = 2.0 * math.pi / omega_p
    amp_p = math.exp(-math.pi / Q_plus)
    amp_m = math.exp(-1.5 * math.pi / Q_minus)
    frac_diss = 1.0 - 0.5 * (amp_p ** 2) - 0.5 * (amp_m ** 2)
    Q_eff = -2.0 * math.pi / math.log(max(1.0 - frac_diss, 1e-12))

    # Equipartition on single differential mode (p_1 = -p_1bar = p_A):
    # E_pot = C_h * p_A^2 => <E_pot> = (1/2) k_B T => p_th = sqrt(k_B T / (2 C_h))
    # At SNR_th = 10 => E_0 = 50 k_B T = 207.10 zJ.
    E_0 = 0.5 * (snr_th_target ** 2) * K_B * T_300
    E_diss = frac_diss * E_0
    dp_th_cell = math.sqrt(K_B * T_300 / (2.0 * C_h))
    dp_sig_cell = snr_th_target * dp_th_cell

    # Sub-wavelength acoustic validity check
    kL_cav = omega_m * (2.0 * H) / c0
    kL_neck = omega_m * L_ch / c0
    Q12_pk = dp_sig_cell / (omega_m * L_ch_ac)
    v_ch_pk = Q12_pk / (math.pi * a_ch ** 2)
    Re_ch_pk = v_ch_pk * d_ch / nu

    return {
        "fluid": fluid_key,
        "fluid_name": fl["name"],
        "R_mm": R_m * 1e3,
        "gamma": gamma_ar,
        "d_ch_mm": d_ch * 1e3,
        "L_ch_mm": L_ch * 1e3,
        "L_rail_mm": L_rail_geom * 1e3,
        "C_wall_factor": C_wall_factor,
        "f_plus_Hz": omega_p / (2.0 * math.pi),
        "f_minus_Hz": omega_m / (2.0 * math.pi),
        "T_swap_ms": T_swap * 1e3,
        "alpha_womersley": alpha_w,
        "kL_cavity": kL_cav,
        "kL_neck": kL_neck,
        "C_h_m3_Pa": C_h,
        "L_ch_kg_m4": L_ch_ac,
        "Q_ch": Q_ch,
        "Q_rail_plus": Q_rail_p,
        "Q_rad_if_open_port": Q_rad_open_port,
        "Q_plus": Q_plus,
        "Q_minus": Q_minus,
        "Q_eff": Q_eff,
        "frac_diss_pct": 100.0 * frac_diss,
        "E_0_zJ": E_0 * 1e21,
        "E_0_kT": E_0 / (K_B * T_300),
        "E_diss_zJ": E_diss * 1e21,
        "E_diss_over_kTln2": E_diss / E_LANDAUER,
        "sub_landauer": E_diss < E_LANDAUER,
        "dp_th_cell_mPa": dp_th_cell * 1e3,
        "dp_sig_cell_mPa": dp_sig_cell * 1e3,
        "transfer_pct": 100.0 * 0.5 * (amp_p + amp_m),
        "return_closed_pct": 100.0 * amp_p,
        "Re_ch_pk": Re_ch_pk,
    }


def main() -> None:
    print("=" * 94)
    print(f"SUB-LANDAUER FLUIDIC SWAP GATE SEARCH (300 K, kT ln 2 = {E_LANDAUER*1e21:.4f} zJ, SNR_th = 10 => E_0 = 50 kT)")
    print("=" * 94)

    best_rigid_by_fluid = {}
    best_overall_by_fluid = {}

    for fk in CANDIDATE_FLUIDS:
        br = None
        bo = None
        for R_mm in [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0]:
            for gamma_ar in [1.0, 1.5, 2.0]:
                for d_rat in [0.20, 0.30, 0.40, 0.45, 0.50, 0.60]:
                    for L_rat in [0.25, 0.35, 0.50, 0.60, 0.70, 0.85, 1.063]:
                        for cwf in [1.0, 2.0, 5.0]:
                            r = evaluate_acoustic_swap_pair(fk, R_mm * 1e-3, gamma_ar, d_rat, L_rat, cwf)
                            if r["kL_cavity"] <= 0.80 and r["kL_neck"] <= 0.30:
                                if bo is None or r["E_diss_over_kTln2"] < bo["E_diss_over_kTln2"]:
                                    bo = r
                                if cwf == 1.0:
                                    if br is None or r["E_diss_over_kTln2"] < br["E_diss_over_kTln2"]:
                                        br = r
        best_rigid_by_fluid[fk] = br
        best_overall_by_fluid[fk] = bo

    print("\n=== BEST PURE RIGID-WALL (C_wall=1.0, k*2H <= 0.80) SEALED DUAL-RAIL DESIGN PER FLUID (R <= 75 mm) ===")
    print(f"{'Fluid':13s} {'R(mm)':>5s} {'gam':>3s} {'d/R':>4s} {'L/R':>4s} {'f+(Hz)':>7s} {'aW':>5s} {'Q_ch':>6s} {'Q+':>6s} {'Q-':>6s} {'Q_eff':>6s} {'Loss%':>6s} {'E_diss(zJ)':>10s} {'/kTln2':>7s} {'kL':>5s}")
    for fk, r in sorted(best_rigid_by_fluid.items(), key=lambda kv: kv[1]["E_diss_over_kTln2"]):
        print(f"{fk:13s} {r['R_mm']:5.1f} {r['gamma']:3.1f} {r['d_ch_mm']/r['R_mm']:4.2f} {r['L_ch_mm']/r['R_mm']:4.2f} "
              f"{r['f_plus_Hz']:7.1f} {r['alpha_womersley']:5.0f} {r['Q_ch']:6.1f} {r['Q_plus']:6.1f} {r['Q_minus']:6.1f} "
              f"{r['Q_eff']:6.1f} {r['frac_diss_pct']:6.3f} {r['E_diss_zJ']:10.3f} {r['E_diss_over_kTln2']:7.3f} {r['kL_cavity']:5.3f}")

    # Scale sweep for DI Water rigid-wall optimal aspect (gamma=1.0, d/R=0.50, L/R=0.70)
    print("\n=== DI WATER RIGID-WALL SCALE SWEEP (gamma=1.0, d/R=0.50, L/R=0.70, k*2R=0.775) ===")
    water_scale = []
    for R_mm in [15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0]:
        r = evaluate_acoustic_swap_pair("water", R_mm * 1e-3, 1.0, 0.50, 0.70, C_wall_factor=1.0)
        water_scale.append(r)
        tag = "SUB-LANDAUER" if r["sub_landauer"] else "above"
        print(f"  [{tag:12s}] R={R_mm:4.1f}mm d={r['d_ch_mm']:4.1f}mm L={r['L_ch_mm']:4.1f}mm | "
              f"f+={r['f_plus_Hz']:6.1f}Hz aW={r['alpha_womersley']:5.0f} Q_eff={r['Q_eff']:6.1f} "
              f"loss={r['frac_diss_pct']:.3f}% E_diss={r['E_diss_zJ']:.3f}zJ ({r['E_diss_over_kTln2']:.3f} kTln2) "
              f"dp={r['dp_sig_cell_mPa']:.3f}mPa Q_rad_open={r['Q_rad_if_open_port']:.0f}")

    # Selected flagship design point for 3D GPU verification:
    # DI Water at 300 K, R = 75.0 mm, gamma = 1.0, d_ch = 37.5 mm (d/R=0.50), L_ch = 52.5 mm (L/R=0.70), rigid walls (C_wall=1.0)
    selected = evaluate_acoustic_swap_pair("water", 0.075, 1.0, 0.50, 0.70, C_wall_factor=1.0)

    out = {
        "landauer_300K_zJ": E_LANDAUER * 1e21,
        "E_0_SNR10_zJ": 50.0 * K_B * T_300 * 1e21,
        "selected_design_point": selected,
        "best_rigid_by_fluid": best_rigid_by_fluid,
        "best_overall_by_fluid": best_overall_by_fluid,
        "water_rigid_scale_sweep": water_scale,
    }
    out_path = ROOT / "data" / "sub_landauer_search.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
