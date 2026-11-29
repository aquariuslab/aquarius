#!/usr/bin/env python3
"""
Aquarius Section 16 — Speed of Fluid Gates vs. Cell Size R (200 mm down to 1 um) with Full Static Costs.

Re-optimizes working fluid, independent coupling/rail necks, wall compliance, and switching clock
at 12 radii spanning 5+ orders of magnitude (R = 200 mm down to 1 um) for:
  1. Bare hermetically sealed dual-rail acoustic swap gate (Section 11 architecture)
  2. Design A controlled swap gate (vacuum-backed rigid silicon septum + contactless flexure
     stiffness modulator, re-optimizing septum thickness, monolithic lever G, and switching time)

At every scale R, reports:
  - Gate period T_gate, ops/s per gate (1/T_gate), Q_eff, modal transfer, dissipation vs. k_B T ln 2
  - Dense 3D array packing (gates/L, ops/s/L) and full system ops/s/W (ops/J) counting EVERY
    static cost independent of load (master clock supply, drive/bus distribution, 64-channel
    boundary readout & control electronics, and vacuum/thermal management: 2.0 W integrated
    getter-sealed 1 L module and 20.0 W active benchtop rack)
  - Explicit validity markers for continuum hydrodynamics (Kn_mol, slip-to-Stokes ratio l_s/delta_S),
    linear acoustics (Mach number Ma, pressure strain dP/K, x_ac/a_ch, cavitation margin dP/P_atm),
    and underdamped resonant swap validity (Q_eff >= 10)
  - Side-by-side comparison with measured NVIDIA Tesla T4 figures from bench/README.md (junction
    law, native scalar NAND, 32-bit packed/bit-sliced NAND, 8-bit Fibonacci kernels, and 3D LBM).

Outputs:
  data/speed_scaling_vs_size.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from cooptimize_controlled_swap_300k import eval_decoupled_monolith, E_0, E_LANDAUER, E_SI, RHO_SI  # noqa: E402
from sub_landauer_search import CANDIDATE_FLUIDS  # noqa: E402
from gate_energy_budget import K_B, T_300  # noqa: E402


E_LANDAUER_ZJ = E_LANDAUER * 1e21
E_0_ZJ = E_0 * 1e21
P_ATM = 1.01325e5  # Pa
L_MOL = 0.3e-9     # Liquid molecular spacing ~ 0.3 nm
L_SLIP = 2.0e-9    # Typical liquid-wall hydrodynamic slip length ~ 2 nm

# Static power budgets for a 1 L dense array module (independent of gate load):
#   Integrated getter-sealed 1 L module: 1.0 W master clock/PLL/driver + 1.0 W 64-ch readout & control I/O = 2.0 W
#   Active benchtop laboratory rack:     5.0 W synthesizer/driver + 5.0 W readout/control + 10.0 W active vacuum/TEC = 20.0 W
P_STATIC_INTEGRATED_W = 2.0
P_STATIC_BENCHTOP_W = 20.0

# Measured NVIDIA Tesla T4 figures (from bench/README.md, fixed_domain_results.json,
# and energy_bench_results.json; card volume ~ 0.21 L bare PCIe / 0.45 L airflow envelope)
T4_MEASURED_BENCH = {
    "card_volume_L_bare": 0.208,
    "card_volume_L_envelope": 0.450,
    "idle_power_P0_W": 31.34,
    "direct_a10_junction_law": {
        "gross_power_W": 68.03, "net_power_W": 36.69,
        "ops_per_s": 1.5309e12, "ops_per_J_net": 4.1730e10, "ops_per_J_gross": 2.2502e10,
        "ops_per_s_per_L_envelope": 1.5309e12 / 0.450,
    },
    "native_scalar_nand": {
        "gross_power_W": 68.64, "net_power_W": 37.30,
        "ops_per_s": 3.3253e12, "ops_per_J_net": 8.9169e10, "ops_per_J_gross": 4.8445e10,
        "ops_per_s_per_L_envelope": 3.3253e12 / 0.450,
    },
    "native_bitsliced_packed32_nand": {
        "gross_power_W": 68.30, "net_power_W": 36.96,
        "ops_per_s": 1.1825e14, "ops_per_J_net": 3.1996e12, "ops_per_J_gross": 1.7313e12,
        "ops_per_s_per_L_envelope": 1.1825e14 / 0.450,
    },
    "fib8_native_kernel": {
        "gross_power_W": 65.92, "net_power_W": 33.71,
        "steps_per_s": 2.918e12, "steps_per_J_net": 8.658e10, "steps_per_J_gross": 4.427e10,
    },
    "fib8_junction_200j_kernel": {
        "gross_power_W": 67.11, "net_power_W": 34.90,
        "steps_per_s": 2.329e8, "junction_evals_per_s": 2.329e8 * 464.0,
        "steps_per_J_net": 6.671e6, "junction_evals_per_J_net": 6.671e6 * 464.0,
        "junction_evals_per_J_gross": (2.329e8 * 464.0) / 67.11,
    },
    "fluid_3d_lbm_K256_exact": {
        "gross_power_W": 67.57, "net_power_W": 36.23,
        "ops_per_s": 11.24, "ops_per_J_net": 0.3103, "ops_per_J_gross": 0.1663,
    },
}


def cell_packaging_volume_L(R_m: float, d_ch_m: float, L_ch_m: float, d_rl_m: float, L_rl_m: float) -> float:
    """Bounding-box volume (litres) of one 4-cavity dual-rail monolith plus 20% structural/vacuum clearance."""
    cap_x = math.sqrt(max(R_m ** 2 - (0.5 * d_rl_m) ** 2, 0.0))
    cap_y = math.sqrt(max(R_m ** 2 - (0.5 * d_ch_m) ** 2, 0.0))
    Lx = 2.0 * (cap_x + 0.5 * L_rl_m + R_m)
    Ly = 2.0 * (cap_y + 0.5 * L_ch_m + R_m)
    Lz = 2.0 * R_m
    # 1.25x wall & vacuum-gap packing factor; 1 m^3 = 1000 L
    return 1.25 * Lx * Ly * Lz * 1e3


def physical_validity_checks(m: Dict[str, float]) -> Dict[str, object]:
    """Evaluate continuum, linear-acoustics, cavitation, and resonant-swap validity markers."""
    fl = CANDIDATE_FLUIDS[m["fluid"]]
    rho, mu, c0 = fl["rho"], fl["mu"], fl["c0"]
    nu = mu / rho
    R_m = m["R_mm"] * 1e-3
    d_ch = m["d_ch_mm"] * 1e-3
    a_ch = 0.5 * d_ch
    om_m = m["om_m"]
    delta_S = math.sqrt(2.0 * nu / max(om_m, 1.0))
    alpha_W = a_ch / max(delta_S, 1e-18)

    p_sig = math.sqrt(50.0 * K_B * T_300 / m["C_h"])
    K_bulk = rho * c0 ** 2
    x_ac = m["x_ac_pm"] * 1e-12
    u_ch = om_m * x_ac
    Ma = u_ch / c0
    strain_p = p_sig / K_bulk
    disp_ratio = x_ac / max(a_ch, 1e-18)
    cav_ratio = p_sig / P_ATM
    Kn_mol = L_MOL / max(d_ch, 1e-18)
    slip_over_stokes = L_SLIP / max(delta_S, 1e-18)
    Q_eff = 1.0 / (0.5 / m["Q_plus"] + 0.75 / m["Q_minus"])

    continuum_ok = (Kn_mol < 0.01) and (slip_over_stokes < 0.15)
    linear_ok = (Ma < 0.01) and (strain_p < 0.01) and (disp_ratio < 0.05) and (cav_ratio < 0.5)
    resonant_ok = (Q_eff >= 10.0) and (m["bare_E_transfer_pct"] >= 50.0)

    if continuum_ok and linear_ok and resonant_ok:
        regime = "VALID (continuum + linear + resonant)"
    elif (not resonant_ok) and continuum_ok and linear_ok:
        regime = "OVERDAMPED (Q_eff < 10; continuum+linear ok)"
    elif not continuum_ok:
        regime = "SLIP/NON-CONTINUUM (l_s/delta_S >= 0.15)"
    else:
        regime = "NONLINEAR/CAVITATION"

    return {
        "delta_S_nm": delta_S * 1e9,
        "alpha_W": alpha_W,
        "Q_eff": Q_eff,
        "p_sig_Pa": p_sig,
        "u_ch_mm_s": u_ch * 1e3,
        "Mach": Ma,
        "dP_over_K": strain_p,
        "x_ac_over_a_ch": disp_ratio,
        "dP_over_Patm": cav_ratio,
        "Kn_mol": Kn_mol,
        "l_slip_over_delta_S": slip_over_stokes,
        "continuum_ok": continuum_ok,
        "linear_ok": linear_ok,
        "resonant_ok": resonant_ok,
        "regime": regime,
    }


def eval_controlled_swap_at_scale(m: Dict[str, float], t_sw_s: float, alpha: float = 20.0, h_flex_nm: float = 20.0, Q_mech: float = 1e8) -> Optional[Dict[str, float]]:
    """
    Evaluate Design A contactless flexure controlled swap at arbitrary scale R (200 mm down to 1 um).
    Allows both monolithic Si flexure lever (G > 1 when l_1 >= 5 um fits) and direct micro-MEMS
    stiffness modulation (G = 1 at micro-scales where R < 200 um).
    """
    fl = CANDIDATE_FLUIDS[m["fluid"]]
    rho, mu = fl["rho"], fl["mu"]
    M_T = m["M_T"]
    k_closed = alpha * m["k_neck"]

    # Optimize real monolithic Si lever G (or direct G = 1 MEMS nanobeam when lever won't fit!)
    best_G = 1.0
    m_ref_frac = 0.0
    max_arm_len = min(0.020, 0.5 * m["R_mm"] * 1e-3)
    for G in np.geomspace(2.0, 1200.0, 60):
        k_tip_req = k_closed / (G ** 2)
        m_arm_max = 0.24 * M_T / (G ** 2)
        for l1_um in (1.0, 5.0, 10.0, 20.0, 50.0):
            l1 = l1_um * 1e-6
            l2 = G * l1
            if l2 > max_arm_len or l1 < 1.0e-6:
                continue
            t_min = (5.0 * k_tip_req * (l2 ** 3) / (0.75 * E_SI)) ** 0.25
            t_max = min(math.sqrt(m_arm_max / (3.0 * RHO_SI * l2)), 0.35 * l2)
            if t_min <= t_max and t_min >= 0.5e-6:
                if G > best_G:
                    best_G = float(G)
                    m_ref_frac = ((3.0 * RHO_SI * l2 * (t_min ** 2)) * G ** 2 / 3.0) / M_T

    k_tip = k_closed / (best_G ** 2)
    h_flex = h_flex_nm * 1e-9
    E_sw_stored = max(E_0, 2.0 * (math.pi ** 4 / 288.0) * k_tip * (h_flex ** 2))
    L_flex = math.sqrt(math.pi ** 2 / 0.03) * h_flex
    u_stroke = 0.01 * L_flex
    b_flex = max(k_tip * (L_flex ** 3) / (16.0 * E_SI * (h_flex ** 3)), 1e-7)
    m_flex = max(RHO_SI * L_flex * b_flex * h_flex, 1e-16)
    om_clock = math.sqrt((2.0 * (0.5 * E_sw_stored) / (u_stroke ** 2)) / m_flex)

    tau_cav = m["tau_cav_ms"] * 1e-3
    E_targ = m["bare_E_diss_zJ"] * 1e-21
    E_hold = E_0 * (1.0 - math.exp(-2.0 * t_sw_s / max(tau_cav, 1e-15)))
    E_mech = (2.0 * math.pi / Q_mech) * E_sw_stored

    E_kin = 4.0 * 0.5 * m_flex * ((math.pi * u_stroke / (2.0 * t_sw_s)) ** 2)
    E_nonadiab = min(E_kin, E_sw_stored * min(1.0, (2.0 * math.pi / max(om_clock * t_sw_s, 1e-9)) ** 2))
    m_N2 = 28.0134 * 1.660539e-27
    c_gas = 1e-3 * (L_flex * b_flex) * math.sqrt(8.0 * m_N2 / (math.pi * K_B * T_300))
    E_vac = 4.0 * c_gas * ((math.pi / 2.0) ** 2) * (u_stroke ** 2) / t_sw_s

    d_tap = m["d_rail_mm"] * 1e-3
    L_tap = 0.35 * (m["R_mm"] * 1e-3)
    R_p = 128.0 * mu * L_tap / (math.pi * d_tap ** 4)
    delta_t = math.sqrt(2.0 * (mu / rho) * t_sw_s / math.pi)
    w_fac = max(1.0, (0.5 * d_tap) / max(4.0 * delta_t, 1e-12))
    E_ctrl = 2.0 * (math.pi ** 2 / 8.0) * (R_p * w_fac) * (m["dV_ac"] ** 2) / t_sw_s

    E_tot = E_targ + E_hold + E_mech + E_nonadiab + E_vac + E_ctrl
    xfer_pct = m["bare_E_transfer_pct"] * math.exp(-2.0 * t_sw_s / max(tau_cav, 1e-15))
    return {
        "lever_G": best_G,
        "m_ref_frac_pct": 100.0 * m_ref_frac,
        "t_sw_s": t_sw_s,
        "T_gate_s": m["T_swap_ms"] * 1e-3,
        "E_sw_stored_J": E_sw_stored,
        "E_targ_zJ": E_targ * 1e21,
        "E_hold_zJ": E_hold * 1e21,
        "E_mech_zJ": E_mech * 1e21,
        "E_nonadiab_zJ": E_nonadiab * 1e21,
        "E_vac_zJ": E_vac * 1e21,
        "E_ctrl_zJ": E_ctrl * 1e21,
        "E_tot_J": E_tot,
        "E_tot_zJ": E_tot * 1e21,
        "E_tot_over_kTln2": E_tot / E_LANDAUER,
        "modal_E_transfer_pct": xfer_pct,
    }


def array_metrics(V_cell_L: float, T_gate_s: float, E_diss_J: float, E_sw_stored_J: float = 0.0) -> Dict[str, float]:
    """Compute dense 1 L array throughput & gross/intrinsic ops/s/W with all static costs counted."""
    f_op = 1.0 / T_gate_s
    # For cells larger than 1 L, compute per-unit-volume density AND 1-gate apparatus gross efficiency
    gates_per_L = 1.0 / V_cell_L
    N_module = max(1.0, gates_per_L)  # At least 1 physical gate in a benchtop setup; dense 1 L array for V_cell <= 1 L
    ops_per_s_per_L = gates_per_L * f_op
    ops_per_s_module = N_module * f_op

    P_dyn_module_W = ops_per_s_module * E_diss_J
    # External electrical/piezo resonant clock-bus distribution loss (Q_bus = 1e4) if not shared monolithically at Q_m = 1e8
    P_bus_Q1e4_W = ops_per_s_module * ((2.0 * math.pi / 1e4) * E_sw_stored_J) if E_sw_stored_J > 0.0 else 0.0
    P_gross_int_W = P_STATIC_INTEGRATED_W + P_dyn_module_W
    P_gross_int_extbus_W = P_STATIC_INTEGRATED_W + P_dyn_module_W + P_bus_Q1e4_W
    P_gross_bench_W = P_STATIC_BENCHTOP_W + P_dyn_module_W

    return {
        "V_cell_L": V_cell_L,
        "gates_per_L": gates_per_L,
        "N_gates_in_module": N_module,
        "ops_per_s_per_gate": f_op,
        "ops_per_s_per_L": ops_per_s_per_L,
        "ops_per_s_module": ops_per_s_module,
        "P_dyn_module_W": P_dyn_module_W,
        "P_bus_Q1e4_W": P_bus_Q1e4_W,
        "ops_per_J_intrinsic": 1.0 / max(E_diss_J, 1e-300),
        "ops_per_J_gross_integrated_2W": ops_per_s_module / P_gross_int_W,
        "ops_per_J_gross_int_extbus_2W": ops_per_s_module / P_gross_int_extbus_W,
        "ops_per_J_gross_benchtop_20W": ops_per_s_module / P_gross_bench_W,
        "P_gross_integrated_W": P_gross_int_W,
        "P_gross_benchtop_W": P_gross_bench_W,
    }


def optimize_at_radius(R_m: float) -> Dict[str, object]:
    """Re-optimize fluid, necks, wall compliance, and clock at radius R_m for both bare & controlled gates."""
    fluids = ("water", "MnCl2_1.5M", "pentane", "acetone", "mercury", "galinstan")
    d_ch_list = (0.20, 0.28, 0.36, 0.44, 0.50)
    L_ch_list = (0.15, 0.30, 0.45, 0.65)
    d_rl_list = (0.40, 0.50)
    Cw_list = (1.0, 2.0, 4.0)

    best_bare = None
    best_bare_res = None
    best_ctrl = None
    best_ctrl_res = None

    for fk in fluids:
        for d_ch_r in d_ch_list:
            for L_ch_r in L_ch_list:
                for d_rl_r in d_rl_list:
                    for cw in Cw_list:
                        m = eval_decoupled_monolith(fk, R_m, d_ch_r, L_ch_r, d_rl_r, cw, 2)
                        if m is None:
                            continue
                        val = physical_validity_checks(m)
                        T_s = m["T_swap_ms"] * 1e-3
                        E_bare_J = m["bare_E_diss_zJ"] * 1e-21
                        V_L = cell_packaging_volume_L(R_m, m["d_ch_mm"]*1e-3, m["L_ch_mm"]*1e-3, m["d_rail_mm"]*1e-3, m["L_rail_mm"]*1e-3)
                        arr_b = array_metrics(V_L, T_s, E_bare_J)

                        bare_rec = {
                            "R_mm": R_m * 1e3, "R_um": R_m * 1e6, "fluid": fk,
                            "d_ch_mm": m["d_ch_mm"], "L_ch_mm": m["L_ch_mm"], "d_rail_mm": m["d_rail_mm"], "L_rail_mm": m["L_rail_mm"],
                            "C_wall": cw, "f_plus_Hz": m["f_plus_Hz"], "T_gate_s": T_s,
                            "E_diss_zJ": m["bare_E_diss_zJ"], "E_diss_over_kTln2": E_bare_J / E_LANDAUER,
                            "modal_E_transfer_pct": m["bare_E_transfer_pct"],
                            **val, **arr_b,
                        }
                        if best_bare is None or (bare_rec["E_diss_over_kTln2"] < best_bare["E_diss_over_kTln2"]):
                            best_bare = bare_rec
                        if val["resonant_ok"] and (best_bare_res is None or bare_rec["E_diss_over_kTln2"] < best_bare_res["E_diss_over_kTln2"]):
                            best_bare_res = bare_rec

                        for frac in (0.02, 0.04, 0.06, 0.10):
                            t_sw_s = frac * T_s
                            rc = eval_controlled_swap_at_scale(m, t_sw_s, 20.0, 20.0, 1e8)
                            if rc is None:
                                continue
                            arr_c = array_metrics(V_L, T_s, rc["E_tot_J"], rc["E_sw_stored_J"])
                            ctrl_rec = {
                                "R_mm": R_m * 1e3, "R_um": R_m * 1e6, "fluid": fk,
                                "d_ch_mm": m["d_ch_mm"], "L_ch_mm": m["L_ch_mm"], "d_rail_mm": m["d_rail_mm"], "L_rail_mm": m["L_rail_mm"],
                                "C_wall": cw, "f_plus_Hz": m["f_plus_Hz"],
                                **val, **rc, **arr_c,
                            }
                            if best_ctrl is None or (ctrl_rec["E_tot_over_kTln2"] < best_ctrl["E_tot_over_kTln2"]):
                                best_ctrl = ctrl_rec
                            if val["resonant_ok"] and (best_ctrl_res is None or ctrl_rec["E_tot_over_kTln2"] < best_ctrl_res["E_tot_over_kTln2"]):
                                best_ctrl_res = ctrl_rec

    return {
        "R_m": R_m, "R_mm": R_m * 1e3, "R_um": R_m * 1e6,
        "bare_swap": best_bare_res if best_bare_res is not None else best_bare,
        "design_a_cswap": best_ctrl_res if best_ctrl_res is not None else best_ctrl,
    }


def main() -> None:
    radii_m = [200e-3, 75e-3, 25e-3, 10e-3, 3e-3, 1e-3, 300e-6, 100e-6, 30e-6, 10e-6, 3e-6, 1e-6]
    results = [optimize_at_radius(R) for R in radii_m]

    print("=" * 124)
    print("SECTION 16 — BARE SEALED DUAL-RAIL SWAP GATE VS. SIZE R (200 mm -> 1 um, FULL STATIC COSTS)")
    print("=" * 124)
    for row in results:
        b = row["bare_swap"]
        print(f"R={b['R_um']:9.1f}um | {b['fluid']:9s} Cw={b['C_wall']:.0f} | T={b['T_gate_s']:8.2e}s ({b['ops_per_s_per_gate']:8.2e} op/s) | "
              f"Q={b['Q_eff']:7.1f} | {b['E_diss_over_kTln2']:7.3f} kTln2 | ops/s/L={b['ops_per_s_per_L']:8.2e} | "
              f"op/J(int)={b['ops_per_J_intrinsic']:8.2e} | op/J(2W)={b['ops_per_J_gross_integrated_2W']:8.2e} | op/J(20W)={b['ops_per_J_gross_benchtop_20W']:8.2e} | {b['regime']}")

    print("\n" + "=" * 124)
    print("SECTION 16 — DESIGN A CONTROLLED SWAP GATE VS. SIZE R (200 mm -> 1 um, FULL STATIC COSTS)")
    print("=" * 124)
    for row in results:
        c = row["design_a_cswap"]
        print(f"R={c['R_um']:9.1f}um | {c['fluid']:9s} Cw={c['C_wall']:.0f} G={c['lever_G']:4.0f} | T={c['T_gate_s']:8.2e}s ({c['ops_per_s_per_gate']:8.2e} op/s) | "
              f"Q={c['Q_eff']:6.1f} | {c['E_tot_over_kTln2']:8.2f} kTln2 | op/s/L={c['ops_per_s_per_L']:8.2e} | "
              f"op/J(2W)={c['ops_per_J_gross_integrated_2W']:8.2e} | op/J(bus)={c['ops_per_J_gross_int_extbus_2W']:8.2e} | "
              f"ls/dS={c['l_slip_over_delta_S']:.2e} Ma={c['Mach']:.1e} dP/atm={c['dP_over_Patm']:.1e} | {c['regime']}")

    print("\n=== MEASURED TESLA T4 BENCHMARKS (FROM bench/README.md) ===")
    for k, v in T4_MEASURED_BENCH.items():
        if isinstance(v, dict):
            print(f"  {k:32s}: {v}")

    out = {
        "landauer_300K_zJ": E_LANDAUER_ZJ,
        "E_0_SNR10_zJ": E_0_ZJ,
        "P_static_integrated_W": P_STATIC_INTEGRATED_W,
        "P_static_benchtop_W": P_STATIC_BENCHTOP_W,
        "scale_sweep": results,
        "t4_measured_benchmarks": T4_MEASURED_BENCH,
    }
    out_path = ROOT / "data" / "speed_scaling_vs_size.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
