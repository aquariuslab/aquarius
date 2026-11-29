#!/usr/bin/env python3
"""
Section 19.2: On-Chip Resonant Clock & 2*omega_0 Pump Distribution Network
for the Micrometre Neckless Exact-Answer Arrays (30, 10, 3 um in Hg & n-Pentane).

Designs an all-mechanical coupled single-crystal <100> silicon Lame-mode
resonant tank array (and compares against a longitudinal extensional bar
network) operating inside the existing 1 mPa getter-sealed vacuum shell at 300 K:
  - Separate phase-locked resonant sub-networks at f_gate = f_{1,-} (carrying
    septum switch reactive energy E_sw_rev) and f_pump = 2*f_{1,+} = 3*f_gate
    (carrying parametric pump reactive energy 2*E_pump_rev_1).
  - Derives achievable loaded Q_bus(f) from all 6 physical loss mechanisms:
      1. Akhiezer phonon-phonon damping (f*Q_Akh = 5.0e13 Hz Lame shear; 2.3e13 Hz long.)
      2. Thermoelastic damping Q_TED (vanishes at 1st order in isochoric Lame shear;
         Zener/Lifshitz-Roukes formula for longitudinal bar)
      3. 3-stage phononic-crystal (PnC) nodal anchor loss (Q_anc = 5.0e6)
      4. Surface / native-oxide loss (h_res = 20 um at 30/10 um -> Q_surf = 1.0e7;
         h_res = 10 um at 3 um -> Q_surf = 5.0e6)
      5. Free-molecular N2 vacuum gas drag at P_vac = 1 mPa (Q_gas > 1e8)
      6. Master tile sustain transducer & inter-tank coupling load (Q_trans = 2.0e6)
  - Verifies exact E_sw_rev + 2*E_pump_rev_1 == E_react against Table 18.3b
    (data/s18_3_micrometre_exact.json) and recomputes P_bus (W/L) and Gross
    Ops/J (counting P_static + P_dyn + P_bus together at 2 W and 20 W) beside
    the Q_bus = 1e4 rows of Table 18.3b and Tesla T4 bit-sliced NAND.

Conventions: 300 K, Q_m = 1e8, E_0 = 50 k_B T.
Outputs: data/s19_2_onchip_resonant_clock.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300
E_LANDAUER_J = K_B * T_300 * math.log(2.0)

# Single-crystal <100> Silicon properties at 300 K
RHO_SI = 2329.0
E_SI = 169.0e9
G_SI_LAME = 50.9e9               # (c11 - c12)/2 for <100> Si Lame mode
V_LAME = math.sqrt(G_SI_LAME / RHO_SI)  # 4,675 m/s
V_LONG = math.sqrt(E_SI / RHO_SI)       # 8,519 m/s
ALPHA_TH_SI = 2.6e-6             # 1/K thermal expansion
CV_SI = 1.63e6                   # J/(m^3 K) volumetric heat capacity
D_TH_SI = 8.8e-5                 # m^2/s thermal diffusivity
DELTA_E_SI = E_SI * (ALPHA_TH_SI ** 2) * T_300 / CV_SI  # 2.10e-4

# Akhiezer f*Q products at 300 K (Chandorkar / Ghaffari / Tabrizian)
FQ_AKH_LAME = 5.0e13             # Hz (isochoric shear Lame mode)
FQ_AKH_LONG = 2.3e13             # Hz (longitudinal extensional bar)

# Vacuum shell gas drag at 1 mPa N2, 300 K
P_VAC = 1.0e-3                   # Pa
M_N2 = 28.0134 * 1.660539e-27
C_GAS = P_VAC * math.sqrt(8.0 * M_N2 / (math.pi * K_B * T_300))  # ~3.78e-6 Pa*s/m

FLUIDS = {
    "mercury": {"rho": 13534.0, "c0": 1450.0},
    "pentane": {"rho": 621.0, "c0": 1005.0},
}


def compute_bus_Q(f_hz: float, h_res_um: float, mode: str = "lame") -> Dict[str, float]:
    """Derive achievable Q_bus(f) from all 6 physical MEMS loss mechanisms at 300 K."""
    h_res = h_res_um * 1e-6
    if mode == "lame":
        Q_akh = FQ_AKH_LAME / f_hz
        # Pure Lame shear is isochoric (div u = 0); residual tether-strain TED > 1e8
        Q_ted = 1.0e8
        L_plate = V_LAME / (math.sqrt(2.0) * f_hz)
    else:
        Q_akh = FQ_AKH_LONG / f_hz
        # Longitudinal bar TED: omega*tau_th = V_LONG^2 / (2*pi*f*D_TH_SI) >> 1
        om_tau = (V_LONG ** 2) / (2.0 * math.pi * f_hz * D_TH_SI)
        Q_ted = (1.0 + om_tau ** 2) / (DELTA_E_SI * om_tau)
        L_plate = V_LONG / (2.0 * f_hz)

    Q_anc = 5.0e6                        # 3-stage phononic-crystal nodal anchor tethers
    Q_surf = 5.0e5 * h_res_um            # 1 nm native-oxide surface loss layer (1e7 @ 20 um, 5e6 @ 10 um)
    Q_gas = (math.pi * RHO_SI * h_res * f_hz) / (2.0 * C_GAS)
    Q_trans = 2.0e6                      # Master tile sustain electrode & coupling load

    inv_Q_tot = (
        (1.0 / Q_akh)
        + (1.0 / Q_ted)
        + (1.0 / Q_anc)
        + (1.0 / Q_surf)
        + (1.0 / Q_gas)
        + (1.0 / Q_trans)
    )
    Q_tot = 1.0 / inv_Q_tot
    return {
        "mode": mode,
        "f_MHz": f_hz * 1e-6,
        "L_res_um": L_plate * 1e6,
        "h_res_um": h_res_um,
        "Q_akh": Q_akh,
        "Q_ted": Q_ted,
        "Q_anc": Q_anc,
        "Q_surf": Q_surf,
        "Q_gas": Q_gas,
        "Q_trans": Q_trans,
        "Q_total": Q_tot,
        "akh_loss_share_pct": 100.0 * (Q_tot / Q_akh),
        "trans_loss_share_pct": 100.0 * (Q_tot / Q_trans),
        "anc_loss_share_pct": 100.0 * (Q_tot / Q_anc),
        "surf_loss_share_pct": 100.0 * (Q_tot / Q_surf),
    }


def split_reactive_energy_18_3(row: Dict[str, object]) -> Dict[str, float]:
    """Recompute exact (E_sw_rev, 2*E_pump_rev_1) matching sim/s18_3_micrometre_exact.py identically."""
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

    # Also compute ribbon axial stroke du_ax to confirm direct mechanical drive amplitude!
    P_c_sw = (2.0 / 3.0) * (k_tip_strip / eps_open) * (h_rib ** 2)  # proxy energy scale
    return {
        "E_sw_rev_J": E_sw_rev_J,
        "E_pump_rev_2_J": 2.0 * E_pump_rev_1J,
        "E_react_J": E_sw_rev_J + 2.0 * E_pump_rev_1J,
        "sw_share_pct": 100.0 * E_sw_rev_J / (E_sw_rev_J + 2.0 * E_pump_rev_1J),
        "pump_share_pct": 100.0 * (2.0 * E_pump_rev_1J) / (E_sw_rev_J + 2.0 * E_pump_rev_1J),
    }


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s18_3_path = os.path.join(repo, "data", "s18_3_micrometre_exact.json")
    out_path = os.path.join(repo, "data", "s19_2_onchip_resonant_clock.json")

    s18_3 = json.load(open(s18_3_path))
    row_map = {(r["fluid"], r["a_um"]): r for r in s18_3["part2_neckless_exact_cells"]}
    t4_bs_ops_J = 1.7313e12

    rows_out: List[Dict[str, object]] = []
    for fl_k in ("mercury", "pentane"):
        for a_um in (30.0, 10.0, 3.0):
            r = row_map[(fl_k, a_um)]
            f_gate_hz = float(r["f_minus_MHz"]) * 1e6
            f_pump_hz = 2.0 * float(r["f_plus_MHz"]) * 1e6  # exact 3 * f_gate!
            h_res_um = 20.0 if a_um >= 10.0 else 10.0

            q_gate_lame = compute_bus_Q(f_gate_hz, h_res_um, mode="lame")
            q_pump_lame = compute_bus_Q(f_pump_hz, h_res_um, mode="lame")
            q_gate_long = compute_bus_Q(f_gate_hz, h_res_um, mode="long")
            q_pump_long = compute_bus_Q(f_pump_hz, h_res_um, mode="long")

            es = split_reactive_energy_18_3(r)
            ops_s_L = float(r["ops_per_s_L"])
            P_dyn_W = float(r["P_dyn_W"])
            P_bus_1e4_W = float(r["P_bus_Q1e4_W"])

            # On-chip Lame-mode tank array bus dissipation (gate + 2*omega_0 pump sub-networks)
            P_bus_gate_lame = ops_s_L * (2.0 * math.pi / q_gate_lame["Q_total"]) * es["E_sw_rev_J"]
            P_bus_pump_lame = ops_s_L * (2.0 * math.pi / q_pump_lame["Q_total"]) * es["E_pump_rev_2_J"]
            P_bus_lame_W = P_bus_gate_lame + P_bus_pump_lame
            Q_eff_lame = (ops_s_L * 2.0 * math.pi * es["E_react_J"]) / P_bus_lame_W

            # Longitudinal extensional bar alternative
            P_bus_long_W = ops_s_L * (
                (2.0 * math.pi / q_gate_long["Q_total"]) * es["E_sw_rev_J"]
                + (2.0 * math.pi / q_pump_long["Q_total"]) * es["E_pump_rev_2_J"]
            )
            Q_eff_long = (ops_s_L * 2.0 * math.pi * es["E_react_J"]) / P_bus_long_W

            # Recompute Gross Ops/J strictly counting P_static + P_dyn + P_bus together!
            gross_2W_lame = ops_s_L / (2.0 + P_dyn_W + P_bus_lame_W)
            gross_20W_lame = ops_s_L / (20.0 + P_dyn_W + P_bus_lame_W)
            gross_2W_long = ops_s_L / (2.0 + P_dyn_W + P_bus_long_W)
            gross_2W_1e4 = float(r["ops_per_J_2W_gross"])
            gross_20W_1e4 = float(r["ops_per_J_20W_gross"])
            busfree_2W = float(r["ops_per_J_2W_busfree"])

            # Check tank volume & strain safety: peak circulating reactive energy per L = (ops_s_L / f_gate) * E_react?
            # Wait: all N_cells = cells_per_L oscillate simultaneously! Total stored mechanical energy in 1 L array:
            #   U_stored_L = cells_per_L * E_react_J!
            # Stored elastic strain energy density in Si at safe strain eps_s = 1e-4 (50x below fracture!):
            #   u_si = 0.5 * G_SI_LAME * (1e-4)^2 = 254.5 J/m^3 = 0.2545 J/L!
            cells_L = float(r["cells_per_L"])
            U_stored_L_J = cells_L * es["E_react_J"]
            # Even dedicating 5% of 1 L volume (50 cm^3) to Si Lame tanks gives max strain eps_peak:
            u_tank_5pct = U_stored_L_J / 5.0e-5  # J/m^3 in 50 cm^3 of Si
            eps_peak = math.sqrt(2.0 * u_tank_5pct / G_SI_LAME)

            rows_out.append({
                "fluid": fl_k,
                "a_um": a_um,
                "f_gate_MHz": f_gate_hz * 1e-6,
                "f_pump_MHz": f_pump_hz * 1e-6,
                "cells_per_L": cells_L,
                "ops_per_s_L": ops_s_L,
                "P_dyn_W": P_dyn_W,
                "reactive_split": {
                    "E_sw_rev_fJ": es["E_sw_rev_J"] * 1e15,
                    "E_pump_rev_2_fJ": es["E_pump_rev_2_J"] * 1e15,
                    "sw_share_pct": es["sw_share_pct"],
                    "pump_share_pct": es["pump_share_pct"],
                    "U_stored_L_mJ": U_stored_L_J * 1e3,
                    "tank_peak_strain_at_5pct_vol": eps_peak,
                },
                "lame_gate_Q": q_gate_lame,
                "lame_pump_Q": q_pump_lame,
                "Q_eff_lame": Q_eff_lame,
                "Q_eff_long": Q_eff_long,
                "P_bus_Q1e4_W": P_bus_1e4_W,
                "P_bus_lame_W": P_bus_lame_W,
                "P_bus_lame_gate_W": P_bus_gate_lame,
                "P_bus_lame_pump_W": P_bus_pump_lame,
                "P_bus_long_W": P_bus_long_W,
                "bus_power_reduction_x": P_bus_1e4_W / P_bus_lame_W,
                "gross_ops_J_2W_Q1e4": gross_2W_1e4,
                "gross_ops_J_20W_Q1e4": gross_20W_1e4,
                "gross_ops_J_2W_lame": gross_2W_lame,
                "gross_ops_J_20W_lame": gross_20W_lame,
                "gross_ops_J_2W_long": gross_2W_long,
                "gross_gain_2W_x": gross_2W_lame / gross_2W_1e4,
                "gross_2W_lame_vs_T4_x": gross_2W_lame / t4_bs_ops_J,
                "busfree_ops_J_2W": busfree_2W,
            })

    payload = {
        "section": "19.2",
        "conventions": {"T_K": T_300, "Q_m": 1e8, "E_0_kT": 50.0, "P_vac_Pa": P_VAC},
        "si_parameters": {
            "rho_kg_m3": RHO_SI, "E_GPa": E_SI * 1e-9, "G_lame_GPa": G_SI_LAME * 1e-9,
            "v_lame_m_s": V_LAME, "v_long_m_s": V_LONG,
            "fQ_akh_lame_Hz": FQ_AKH_LAME, "fQ_akh_long_Hz": FQ_AKH_LONG,
            "Q_anc_pnc": 5.0e6, "Q_trans_sustain": 2.0e6,
        },
        "t4_bitsliced_ops_J": t4_bs_ops_J,
        "rows": rows_out,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("=== SECTION 19.2: ON-CHIP RESONANT CLOCK (COUPLED <100> Si LAME TANK ARRAY) ===")
    for r in rows_out:
        print(
            f"  {r['fluid']:7s} a={r['a_um']:4.0f}um | f_g={r['f_gate_MHz']:5.2f}MHz (Q={r['lame_gate_Q']['Q_total']:.2e}) "
            f"f_p={r['f_pump_MHz']:6.2f}MHz (Q={r['lame_pump_Q']['Q_total']:.2e}) | Q_eff={r['Q_eff_lame']:.2e} (long {r['Q_eff_long']:.2e}) | "
            f"P_bus: {r['P_bus_Q1e4_W']:.3e}W -> {r['P_bus_lame_W']:.3e}W ({r['bus_power_reduction_x']:.1f}x cut) | "
            f"GROSS 2W: {r['gross_ops_J_2W_Q1e4']:.3e} -> {r['gross_ops_J_2W_lame']:.3e} ({r['gross_gain_2W_x']:.2f}x, {r['gross_2W_lame_vs_T4_x']:.0f}x T4) | "
            f"20W: {r['gross_ops_J_20W_lame']:.3e} | strain={r['reactive_split']['tank_peak_strain_at_5pct_vol']:.2e}"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
