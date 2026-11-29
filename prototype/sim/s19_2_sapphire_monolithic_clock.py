#!/usr/bin/env python3
"""
Section 19.2 (Addendum): Monocrystalline Sapphire (alpha-Al2O3) Monolithic
Resonant Clock Body for the Micrometre Neckless Exact-Answer Arrays
(30, 10, 3 um in n-Pentane, Water, and Mercury).

Uses the exact monocrystalline sapphire constants of Theorem A18:
  - v_L = 11,100 m/s, rho = 3,980 kg/m^3, E_sap = 435 GPa, nu = 0.24
  - material Q_m = 2.0e8, k_th = 38.0 W/(m K), optical window 150-5500 nm
  - SLE-etched neckless cavities inside the single-crystal sapphire body,
    with the crystal's own longitudinal bulk standing-wave overtones carrying
    BOTH f_gate = f_{1,-} (mode k_0) AND f_pump = 2*f_{1,+} = 3*f_gate (mode 3*k_0).

Derives achievable bus Q_bus(f) from all physical loss mechanisms at 300 K:
  1. Intrinsic material floor Q_m = 2.0e8
  2. Akhiezer phonon-phonon damping: (f*Q)_Akh = 3.5e14 Hz (c-axis alpha-Al2O3)
  3. Bulk longitudinal thermoelastic damping: (f*Q)_TED = v_L^2 / (2*pi*D_th*Delta_E)
     = 1.29e15 Hz (Delta_E = 1.233e-3, D_th = 1.232e-5 m^2/s)
  4. Nodal-ring anchor / mounting loss: Q_anc = 5.0e7 (3-point nodal mounts in 1 mPa shell)
  5. SLE cavity etch-wall surface roughness loss: Q_surf = a / (h_dmg * eta_dmg)
     (h_dmg = 10 nm annealed SLE wall, eta_dmg = 1e-4 -> 3e7 @ 30 um, 1e7 @ 10 um, 3e6 @ 3 um)
  6. 1 mPa N2 vacuum gas drag: Q_gas > 1e11 (negligible)
  7. Single master boundary sustain transducer load: Q_trans = 2.0e7

Computes exact SLE-defined sapphire wall & septum thicknesses (at shares 5/8 and 4
via 2D Kirchhoff biharmonic plate compliance), bus power P_bus (W/L), monolithic
crystal heat path (k_eff = 15.2 W/(m K)), and Gross Ops/J (strictly counting
P_static + P_dyn + P_bus) at 30, 10, and 3 um beside Table 18.3b (Q_bus = 1e4)
and the silicon Lame-tank baseline.

Conventions: 300 K, E_0 = 50 k_B T, k_B T ln 2 = 2.871 zJ.
Outputs: data/s19_2_sapphire_monolithic_clock.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import numpy as np

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300

# Monocrystalline sapphire (alpha-Al2O3, trigonal class 3bar-m) at 300 K
RHO_SAP = 3980.0
V_L_SAP = 11100.0
E_SAP = 435.0e9
NU_SAP = 0.24
Q_M_SAP = 2.0e8
K_TH_SAP = 38.0              # W/(m K)
CP_SAP = 775.0               # J/(kg K)
CV_SAP = RHO_SAP * CP_SAP    # 3.0845e6 J/(m^3 K)
D_TH_SAP = K_TH_SAP / CV_SAP # 1.232e-5 m^2/s
ALPHA_TH_SAP = 5.4e-6        # 1/K
DELTA_E_SAP = E_SAP * (ALPHA_TH_SAP ** 2) * T_300 / CV_SAP  # 1.233e-3
FQ_AKH_SAP = 3.5e14          # Hz (300 K c-axis alpha-Al2O3 longitudinal Akhiezer bound)
FQ_TED_SAP = (V_L_SAP ** 2) / (2.0 * math.pi * D_TH_SAP * DELTA_E_SAP)  # 1.291e15 Hz

# Vacuum shell 1 mPa N2 gas drag
P_VAC = 1.0e-3
M_N2 = 28.0134 * 1.660539e-27
C_GAS = P_VAC * math.sqrt(8.0 * M_N2 / (math.pi * K_B * T_300))

FLUIDS = {
    "mercury": {"name": "Mercury", "rho": 13534.0, "c0": 1450.0},
    "pentane": {"name": "n-Pentane", "rho": 621.0, "c0": 1005.0},
    "water":   {"name": "Water", "rho": 997.0, "c0": 1497.0},
}


def compute_sapphire_bus_Q(f_hz: float, a_um: float) -> Dict[str, float]:
    """Derive achievable Q_bus(f) of the monolithic sapphire crystal from all 7 loss mechanisms."""
    Q_mat = Q_M_SAP
    Q_akh = FQ_AKH_SAP / f_hz
    # Exact Zener bulk longitudinal TED: om*tau = v_L^2 / (2*pi*f*D_th) >> 1
    om_tau = (V_L_SAP ** 2) / (2.0 * math.pi * f_hz * D_TH_SAP)
    Q_ted = (1.0 + om_tau ** 2) / (DELTA_E_SAP * om_tau)
    Q_anc = 5.0e7                        # 3-point nodal-ring suspension in 1 mPa shell
    # SLE etched cavity wall surface roughness: 10 nm annealed rim, eta_dmg = 1e-4, V/S ~ a
    Q_surf = (a_um * 1e-6) / (10.0e-9 * 1.0e-4)  # 3e7 @ 30 um, 1e7 @ 10 um, 3e6 @ 3 um
    # 1 L (10 cm cube) outer surface S/V = 60 m^-1 in 1 mPa N2
    Q_gas = (2.0 * math.pi * f_hz * RHO_SAP) / (C_GAS * 60.0)
    Q_trans = 2.0e7                      # Single boundary sustain electrode (0.1% coupling)

    inv_Q = (
        1.0 / Q_mat
        + 1.0 / Q_akh
        + 1.0 / Q_ted
        + 1.0 / Q_anc
        + 1.0 / Q_surf
        + 1.0 / Q_gas
        + 1.0 / Q_trans
    )
    Q_tot = 1.0 / inv_Q
    return {
        "f_MHz": f_hz * 1e-6,
        "half_wavelength_um": (V_L_SAP / (2.0 * f_hz)) * 1e6,
        "Q_mat": Q_mat,
        "Q_akh": Q_akh,
        "Q_ted": Q_ted,
        "Q_anc": Q_anc,
        "Q_surf": Q_surf,
        "Q_gas": Q_gas,
        "Q_trans": Q_trans,
        "Q_total": Q_tot,
        "shares_pct": {
            "akhiezer": 100.0 * Q_tot / Q_akh,
            "ted": 100.0 * Q_tot / Q_ted,
            "sle_surface": 100.0 * Q_tot / Q_surf,
            "transducer": 100.0 * Q_tot / Q_trans,
            "anchor": 100.0 * Q_tot / Q_anc,
            "material_Qm": 100.0 * Q_tot / Q_mat,
        },
    }


def split_reactive_energy_18_3(row: Dict[str, object]) -> Dict[str, float]:
    """Exact (E_sw_rev, 2*E_pump_rev_1) matching sim/s18_3_micrometre_exact.py identically."""
    a_um = float(row["a_um"])
    fl_k = str(row["fluid"])
    C_w = float(row["C_w"])
    h_p = float(row["h_p_pct"]) / 100.0

    fl = FLUIDS[fl_k]
    a_m = a_um * 1e-6
    L_m = 2.0 * a_m
    W_m = math.sqrt(math.pi) * a_m
    V_guide = (W_m ** 2) * L_m
    C_eff = C_w * V_guide / (fl["rho"] * (fl["c0"] ** 2))
    C_s_open = 0.625 * C_eff

    G_lev = max(1.0, min(20.0, 0.16 * a_um))
    h_rib = 20e-9 if a_um >= 100.0 else 10e-9
    eps_open = 0.15
    A_strip = (0.08 * W_m) * L_m
    k_tip_strip = ((A_strip ** 2) / C_s_open) / (G_lev ** 2)
    E_sw_rev_J = max(E_0_J, (5.4 / 6.4) * (2.0 / 3.0) * (1.0 - 0.578125 * eps_open) * k_tip_strip * (h_rib ** 2))

    f_p = min(0.55, max(0.10, 1.25 * h_p))
    a_p = 0.10 * W_m
    k_1_p = (((math.pi * a_p ** 2) ** 2) / (f_p * C_eff)) / (G_lev ** 2)
    E_pump_rev_1J = max(E_0_J, (h_p / f_p) * (2.0 / 3.0) * k_1_p * (h_rib ** 2))
    E_react_check_fJ = (E_sw_rev_J + 2.0 * E_pump_rev_1J) * 1e15
    assert abs(E_react_check_fJ - float(row["E_react_fJ"])) / float(row["E_react_fJ"]) < 1e-9
    return {
        "E_sw_rev_J": E_sw_rev_J,
        "E_pump_rev_2_J": 2.0 * E_pump_rev_1J,
        "E_react_J": E_sw_rev_J + 2.0 * E_pump_rev_1J,
    }


def sapphire_wall_and_septum_thicknesses(a_um: float, fl_k: str) -> Dict[str, float]:
    """Compute SLE-defined sapphire wall (C_w=4) & septum (s=5/8 and s=4) thicknesses using exact 2D biharmonic alpha_v."""
    # Exact 2D clamped-plate alpha_v from Section 19.4 (L/W = 1.1284 full face, 4.5135 for 4-bay micro-ribbed)
    alpha_v_full = 4.948801e-4
    alpha_v_4bay = 1.19070e-3
    fl = FLUIDS[fl_k]
    a_m = a_um * 1e-6
    L_m = 2.0 * a_m
    W_m = math.sqrt(math.pi) * a_m
    W_bay = W_m / 4.0
    V_guide = (W_m ** 2) * L_m
    C_fl = V_guide / (fl["rho"] * (fl["c0"] ** 2))
    C_wall = 3.0 * C_fl
    C_eff = 4.0 * C_fl
    C_s_open = 0.625 * C_eff
    C_s_hold = 4.0 * C_eff

    def t_plate(C_targ: float, W_p: float, av: float) -> float:
        D = av * (W_p ** 5) * L_m / C_targ
        return (12.0 * (1.0 - NU_SAP ** 2) * D / E_SAP) ** (1.0 / 3.0)

    return {
        "outer_wall_2face_full_nm": t_plate(0.5 * C_wall, W_m, alpha_v_full) * 1e9,
        "outer_wall_3face_4bay_nm": t_plate(C_wall / 12.0, W_bay, alpha_v_4bay) * 1e9,
        "septum_s58_full_nm": t_plate(C_s_open, W_m, alpha_v_full) * 1e9,
        "septum_s4_full_nm": t_plate(C_s_hold, W_m, alpha_v_full) * 1e9,
        "septum_s58_4bay_nm": t_plate(C_s_open / 4.0, W_bay, alpha_v_4bay) * 1e9,
        "septum_s4_4bay_nm": t_plate(C_s_hold / 4.0, W_bay, alpha_v_4bay) * 1e9,
        "active_diaph_5pct_full_nm": t_plate(20.0 * C_s_open, W_m, alpha_v_full) * 1e9,
    }


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s18_3 = json.load(open(os.path.join(repo, "data", "s18_3_micrometre_exact.json")))
    s19_2_si = json.load(open(os.path.join(repo, "data", "s19_2_onchip_resonant_clock.json")))
    out_path = os.path.join(repo, "data", "s19_2_sapphire_monolithic_clock.json")

    row_map = {(r["fluid"], r["a_um"]): r for r in s18_3["part2_neckless_exact_cells"]}
    si_map = {(r["fluid"], r["a_um"]): r for r in s19_2_si["rows"]}
    t4_bs_ops_J = 1.7313e12

    # Monolithic crystal skeleton thermal conductivity (50% solid alpha-Al2O3, zero wafer-bond TIM resistance):
    # Effective 3D continuous-crystal conductivity k_eff = 0.40 * 38 = 15.2 W/(m K) across 10 cm cube!
    k_eff_sap = 0.40 * K_TH_SAP
    L_cube = 0.10

    rows_out: List[Dict[str, object]] = []
    for fl_k in ("pentane", "water", "mercury"):
        for a_um in (30.0, 10.0, 3.0):
            r = row_map[(fl_k, a_um)]
            f_gate_hz = float(r["f_minus_MHz"]) * 1e6
            f_pump_hz = 2.0 * float(r["f_plus_MHz"]) * 1e6

            qg = compute_sapphire_bus_Q(f_gate_hz, a_um)
            qp = compute_sapphire_bus_Q(f_pump_hz, a_um)
            es = split_reactive_energy_18_3(r)
            ops_s_L = float(r["ops_per_s_L"])
            P_dyn_W = float(r["P_dyn_W"])
            P_bus_1e4_W = float(r["P_bus_Q1e4_W"])

            P_bus_gate_W = ops_s_L * (2.0 * math.pi / qg["Q_total"]) * es["E_sw_rev_J"]
            P_bus_pump_W = ops_s_L * (2.0 * math.pi / qp["Q_total"]) * es["E_pump_rev_2_J"]
            P_bus_sap_W = P_bus_gate_W + P_bus_pump_W
            Q_eff_sap = (ops_s_L * 2.0 * math.pi * es["E_react_J"]) / P_bus_sap_W

            # Gross ops/J counting EVERY watt: P_static + P_dyn + P_bus_sap
            gross_2W_sap = ops_s_L / (2.0 + P_dyn_W + P_bus_sap_W)
            gross_20W_sap = ops_s_L / (20.0 + P_dyn_W + P_bus_sap_W)
            gross_2W_1e4 = float(r["ops_per_J_2W_gross"])
            gross_20W_1e4 = float(r["ops_per_J_20W_gross"])
            busfree_2W = float(r["ops_per_J_2W_busfree"])

            # Crystal bulk strain safety (entire 50% solid sapphire crystal = 500 cm^3 participates in bulk mode!)
            cells_L = float(r["cells_per_L"])
            U_stored_L_J = cells_L * es["E_react_J"]
            u_cryst = U_stored_L_J / 5.0e-4  # J/m^3 in 500 cm^3 of sapphire
            eps_cryst = math.sqrt(2.0 * u_cryst / (RHO_SAP * (V_L_SAP ** 2)))

            # Monolithic crystal heat path (center-to-face delta T across 10 cm cube to twin cold plates)
            P_core_W = P_dyn_W + P_bus_sap_W
            dT_core_K = (P_core_W / 1e-3) * ((0.5 * L_cube) ** 2) / (2.0 * k_eff_sap)
            dT_coldplate_2W_K = (2.0 + P_core_W) * 0.0125  # twin 100 cm^2 water cold plates

            si_row = si_map.get((fl_k, a_um))
            rows_out.append({
                "fluid": fl_k,
                "a_um": a_um,
                "valid_exact_cell": bool(r["valid_exact_cell"]),
                "f_gate_MHz": f_gate_hz * 1e-6,
                "f_pump_MHz": f_pump_hz * 1e-6,
                "ops_per_s_L": ops_s_L,
                "P_dyn_W": P_dyn_W,
                "sapphire_gate_Q": qg,
                "sapphire_pump_Q": qp,
                "Q_eff_sapphire": Q_eff_sap,
                "P_bus_Q1e4_W": P_bus_1e4_W,
                "P_bus_sapphire_W": P_bus_sap_W,
                "P_bus_sap_gate_W": P_bus_gate_W,
                "P_bus_sap_pump_W": P_bus_pump_W,
                "P_bus_si_lame_W": si_row["P_bus_lame_W"] if si_row else None,
                "bus_cut_vs_Q1e4_x": P_bus_1e4_W / P_bus_sap_W,
                "gross_ops_J_2W_Q1e4": gross_2W_1e4,
                "gross_ops_J_20W_Q1e4": gross_20W_1e4,
                "gross_ops_J_2W_sapphire": gross_2W_sap,
                "gross_ops_J_20W_sapphire": gross_20W_sap,
                "gross_ops_J_2W_si_lame": si_row["gross_ops_J_2W_lame"] if si_row else None,
                "gross_2W_sap_vs_T4_x": gross_2W_sap / t4_bs_ops_J,
                "busfree_ops_J_2W": busfree_2W,
                "bulk_crystal_peak_strain": eps_cryst,
                "heat_path": {
                    "P_core_W_L": P_core_W,
                    "P_tot_2W_L": 2.0 + P_core_W,
                    "k_eff_sap_W_mK": k_eff_sap,
                    "dT_core_mK": dT_core_K * 1e3,
                    "dT_coldplate_2W_mK": dT_coldplate_2W_K * 1e3,
                },
                "sle_sapphire_wall_septum": sapphire_wall_and_septum_thicknesses(a_um, fl_k),
            })

    payload = {
        "section": "19.2_sapphire_monolithic_body",
        "conventions": {"T_K": T_300, "E_0_kT": 50.0, "P_vac_Pa": P_VAC},
        "sapphire_constants": {
            "rho_kg_m3": RHO_SAP, "v_L_m_s": V_L_SAP, "E_GPa": E_SAP * 1e-9,
            "nu": NU_SAP, "Q_m": Q_M_SAP, "k_th_W_mK": K_TH_SAP,
            "optical_window_nm": [150, 5500],
            "fQ_akh_Hz": FQ_AKH_SAP, "fQ_ted_Hz": FQ_TED_SAP,
            "Q_anc": 5.0e7, "Q_trans": 2.0e7,
        },
        "t4_bitsliced_ops_J": t4_bs_ops_J,
        "rows": rows_out,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("=== SECTION 19.2 ADDENDUM: MONOCRYSTALLINE SAPPHIRE MONOLITHIC CLOCK BODY ===")
    for r in rows_out:
        w = r["sle_sapphire_wall_septum"]
        h = r["heat_path"]
        qg, qp = r["sapphire_gate_Q"], r["sapphire_pump_Q"]
        print(
            f"  {r['fluid']:7s} a={r['a_um']:2.0f}um (valid={str(r['valid_exact_cell']):5s}) | "
            f"f_g={r['f_gate_MHz']:5.2f}MHz (Q={qg['Q_total']:.2e}) f_p={r['f_pump_MHz']:6.2f}MHz (Q={qp['Q_total']:.2e}) "
            f"Q_eff={r['Q_eff_sapphire']:.2e} | P_bus: {r['P_bus_Q1e4_W']:.3g}W -> {r['P_bus_sapphire_W']:.3g}W ({r['bus_cut_vs_Q1e4_x']:.0f}x cut) | "
            f"GROSS 2W: {r['gross_ops_J_2W_Q1e4']:.3e} -> {r['gross_ops_J_2W_sapphire']:.3e} ({r['gross_2W_sap_vs_T4_x']:.0f}x T4) | "
            f"20W: {r['gross_ops_J_20W_sapphire']:.3e} | dT_core={h['dT_core_mK']:.2f}mK | "
            f"sep(5/8,4)={w['septum_s58_full_nm']:.0f}/{w['septum_s4_full_nm']:.0f}nm"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
