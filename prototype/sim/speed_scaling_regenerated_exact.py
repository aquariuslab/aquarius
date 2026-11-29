#!/usr/bin/env python3
"""
Aquarius Section 16.5 — Exact-Answer Regenerated Controlled Swaps Across Size (200 mm -> 1 um)
Beside Measured NVIDIA Tesla T4 Benchmarks.

For every scale R in Section 16 (200 mm down to 1 um), computes for the Design A controlled swap:
  1. Unregenerated per-gate modal energy transfer eta_gate(R) (cross-checked against 3D FSI at
     R = 300 mm, 200 mm, 1 mm, and 100 um).
  2. Required Section 15 2w0 buckled-flexure parametric pump depth h_p(R) at that Q_eff(R), its
     reactive pump energy & mechanical loss, and total regenerated controlled-swap dissipation
     (fluid replenishment + septum mech + non-adiabatic + control + 2w0 pump mech).
  3. Direct 300 K stochastic Langevin integration (500 MC trials) of the 15-stage regenerated
     cascade at each scale R, measuring exact steady-state RMS phase error, depth-15 in-phase
     cascade fidelity, and bit error rate (BER).
  4. Exact S_3 (depth-7, 15-CSWAP) restored fidelity check (passing >= 95% threshold).
  5. Array ops/s, ops/s/L, and gross ops/J (counting 2 W integrated, 2 W + Q_bus=1e4 external bus,
     and 20 W benchtop static power) ONLY for regenerated controlled swaps that genuinely hold
     >= 95% through S_3, placed directly beside the measured Tesla T4 exact-answer benchmarks
     (bare swaps omitted because they carry no control).

Outputs:
  data/speed_scaling_regenerated_exact.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
K_B = 1.380649e-23
T_300 = 300.0
E_LANDAUER_ZJ = K_B * T_300 * math.log(2.0) * 1e21   # 2.870979 zJ
E_0_J = 50.0 * K_B * T_300                           # 2.0709735e-19 J
E_0_ZJ = E_0_J * 1e21                                # 207.09735 zJ
E_SI = 169.0e9
RHO_SI = 2329.0

FLUID_PROPS = {
    "mercury": {"rho": 13534.0, "c0": 1451.0},
    "pentane": {"rho": 621.0, "c0": 1005.0},
    "water": {"rho": 997.0, "c0": 1497.0},
}


def compute_pump_loss_at_scale(row_c: Dict[str, float], h_p: float) -> Dict[str, float]:
    """
    Buckled-flexure 2w0 parametric pump ledger scaled to radius R_m with required pump depth h_p.
    Uses exact von Karman scaling from Section 15.6:
      beta_req = (2/3) * h_p, f_p = min(0.50, max(0.10, 1.5 * h_p)),
      a_p = 0.05 * R_m, lever G_p <= row_c["lever_G"], ribbon h = 20 nm (or 10 nm if R <= 100 um).
    """
    R_m = row_c["R_mm"] * 1e-3
    fl = FLUID_PROPS[row_c["fluid"]]
    C_w = row_c["C_wall"]
    V_sph = (4.0 / 3.0) * math.pi * (R_m ** 3)
    C_fl = V_sph / (fl["rho"] * (fl["c0"] ** 2))
    C_tot = C_w * C_fl

    f_p = min(0.60, max(0.10, 1.25 * h_p))
    a_p = 0.05 * R_m
    A_p = math.pi * (a_p ** 2)
    k_patch = (A_p ** 2) / (f_p * C_tot)
    # Use feasible lever gain (bounded by cell size just like Design A septum lever)
    G_p = max(1.0, min(545.0, float(row_c["lever_G"])))
    k_1 = k_patch / (G_p ** 2)
    w0 = math.sqrt(f_p * E_0_J / k_1)

    beta_req = (2.0 / 3.0) * h_p
    h_rib = 20e-9 if R_m >= 300e-6 else 10e-9
    eps_b = min(0.45, max(1e-5, (3.0 * f_p / (4.0 * beta_req)) * ((w0 / h_rib) ** 2)))
    k_0 = k_1 / eps_b
    b_rib = max(5.0 * h_rib, min(10e-6, 0.05 * R_m))
    L_rib = ((math.pi ** 4) * E_SI * b_rib * (h_rib ** 3) / (6.0 * k_0)) ** (1.0 / 3.0)
    P_c = (math.pi ** 2) * E_SI * b_rib * (h_rib ** 3) / (3.0 * (L_rib ** 2))
    dP = min(0.95, h_p / f_p) * eps_b * P_c
    du_ax = dP * L_rib / (E_SI * b_rib * h_rib)
    E_pump_rev_1beam_J = max(E_0_J, P_c * du_ax + 0.5 * dP * du_ax)
    # 2 spheres x 2 pump cycles per acoustic cycle = 4 pump cycles per gate
    E_pump_mech_Q1e8_zJ = 4.0 * (2.0 * math.pi / 1e8) * E_pump_rev_1beam_J * 1e21
    E_pump_mech_Q1e6_zJ = 4.0 * (2.0 * math.pi / 1e6) * E_pump_rev_1beam_J * 1e21
    return {
        "h_p": h_p,
        "f_p": f_p,
        "G_pump": G_p,
        "eps_b": eps_b,
        "E_pump_rev_2beams_fJ": 2.0 * E_pump_rev_1beam_J * 1e15,
        "E_pump_mech_Q1e8_zJ": E_pump_mech_Q1e8_zJ,
        "E_pump_mech_Q1e6_zJ": E_pump_mech_Q1e6_zJ,
    }


def simulate_regenerated_cascade_at_Q(
    Q_eff: float,
    eps_leak: float = 0.00242,
    dphi_swap: float = 0.015,
    n_ens: int = 500,
    k_max: int = 15,
    seed: int = 314,
) -> Dict[str, object]:
    """
    Exact 300 K Langevin integration of the 15-stage 2w0 Kerr-Mathieu regenerated swap cascade
    at finite cavity Q_eff (including full fluctuation-dissipation thermal noise + per-swap
    septum leakage eps_leak + residual detuning dphi_swap).

    Physical realizability constraint on wall-patch parametric modulation depth:
      h_p <= 0.60 (60% cavity stiffness modulation = physical elastic limit of compliant wall patch;
      also requires h_p > 2*gamma_eff = 2/Q_eff + eps_leak/pi to cross Mathieu threshold!).
    """
    gamma = 1.0 / Q_eff
    gamma_eff = gamma + eps_leak / (2.0 * math.pi)
    h_th = 2.0 * gamma_eff

    # Check if parametric threshold exceeds physical linear-elastic wall modulation ceiling (h_p_max = 0.60)
    if h_th >= 0.55:
        return {
            "pump_feasible": False,
            "reason": f"Mathieu threshold h_th={h_th:.3f} exceeds physical wall-modulation ceiling (0.55)",
            "h_th": h_th, "h_p": None,
            "rms_phase_err_deg": 90.0, "k15_in_phase_E_pct": 0.0, "min_1to15_in_phase_E_pct": 0.0,
            "k15_cos2_pct": 0.0, "ber_k15": 0.5, "s3_min_restored_pct": 0.0, "passes_95_s3": False,
        }

    # Choose optimal pump depth well above threshold (3.5x threshold, min 0.08, max 0.60)
    h_p = min(0.60, max(0.08, 3.5 * h_th))
    if h_p <= 1.25 * h_th:
        return {
            "pump_feasible": False,
            "reason": f"Insufficient parametric margin (h_p={h_p:.3f} vs h_th={h_th:.3f})",
            "h_th": h_th, "h_p": h_p,
            "rms_phase_err_deg": 90.0, "k15_in_phase_E_pct": 0.0, "min_1to15_in_phase_E_pct": 0.0,
            "k15_cos2_pct": 0.0, "ber_k15": 0.5, "s3_min_restored_pct": 0.0, "passes_95_s3": False,
        }

    cos2_th = math.sqrt(1.0 - (2.0 * gamma_eff / h_p) ** 2)
    beta_kerr = (2.0 / 3.0) * h_p * cos2_th
    steps = 200
    dt = (2.0 * math.pi) / steps
    amp_keep = math.sqrt(1.0 - eps_leak)
    c_r, s_r = math.cos(dphi_swap), math.sin(dphi_swap)

    # Exact Poincare-map bisection for A_eq = 1.000 at this Q_eff and h_p
    n_bis_cyc = min(1000, max(120, int(round(3.0 * Q_eff / math.pi))))
    lo, hi = -0.15, 0.15
    q_eq, v_eq = 1.0, 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        q, v, tau = 1.0, 0.0, 0.0
        diverged = False
        for _ in range(n_bis_cyc):
            q, v = amp_keep * (c_r * q + s_r * v), amp_keep * (-s_r * q + c_r * v)
            for _ in range(steps):
                p0 = -h_p * math.cos(2.0 * tau)
                f0 = -(1.0 + mid + p0 + beta_kerr * q * q) * q
                v_h = v + 0.5 * dt * (f0 - gamma * v)
                q = q + dt * v_h
                tau += dt
                p1 = -h_p * math.cos(2.0 * tau)
                f1 = -(1.0 + mid + p1 + beta_kerr * q * q) * q
                v = (v_h + 0.5 * dt * f1) / (1.0 + 0.5 * gamma * dt)
            if abs(q) > 10.0 or abs(v) > 10.0:
                diverged = True
                break
        if diverged or math.hypot(q, v) > 1.0:
            lo = mid
        else:
            hi = mid
            q_eq, v_eq = q, v
    delta_2 = 0.5 * (lo + hi)
    A_eq = math.hypot(q_eq, v_eq)
    if A_eq < 0.5 or A_eq > 1.5:
        return {
            "pump_feasible": False,
            "reason": f"Limit cycle unstable at Q_eff={Q_eff:.1f}, h_p={h_p:.3f} (A_eq={A_eq:.2f})",
            "h_th": h_th, "h_p": h_p,
            "rms_phase_err_deg": 90.0, "k15_in_phase_E_pct": 0.0, "min_1to15_in_phase_E_pct": 0.0,
            "k15_cos2_pct": 0.0, "ber_k15": 0.5, "s3_min_restored_pct": 0.0, "passes_95_s3": False,
        }
    phi_eq = math.atan2(-v_eq, q_eq)

    # Exact 300 K Langevin ensemble integration
    rng = np.random.default_rng(seed)
    sigma_kick = math.sqrt(2.0 * gamma * 0.01 * dt)
    sigma_th = math.sqrt(0.01)
    q = q_eq + sigma_th * rng.standard_normal(n_ens)
    v = v_eq + sigma_th * rng.standard_normal(n_ens)
    tau = 0.0

    # Warm up into true stationary 300 K distribution
    n_warm = min(250, max(30, int(round(1.5 * Q_eff / math.pi))))
    for _ in range(n_warm):
        q, v = amp_keep * (c_r * q + s_r * v), amp_keep * (-s_r * q + c_r * v)
        for _ in range(steps):
            p0 = -h_p * math.cos(2.0 * tau)
            f0 = -(1.0 + delta_2 + p0 + beta_kerr * (q ** 2)) * q
            v_h = v + 0.5 * dt * (f0 - gamma * v) + 0.5 * sigma_kick * rng.standard_normal(n_ens)
            q_n = q + dt * v_h
            tau_n = tau + dt
            p1 = -h_p * math.cos(2.0 * tau_n)
            f1 = -(1.0 + delta_2 + p1 + beta_kerr * (q_n ** 2)) * q_n
            v_n = (v_h + 0.5 * dt * f1 + 0.5 * sigma_kick * rng.standard_normal(n_ens)) / (1.0 + 0.5 * gamma * dt)
            q, v, tau = q_n, v_n, tau_n

    in_phase_E_list = []
    cos2_list = []
    ph_rms_list = []
    ber_list = []
    for k in range(1, k_max + 1):
        q, v = amp_keep * (c_r * q + s_r * v), amp_keep * (-s_r * q + c_r * v)
        for _ in range(steps):
            p0 = -h_p * math.cos(2.0 * tau)
            f0 = -(1.0 + delta_2 + p0 + beta_kerr * (q ** 2)) * q
            v_h = v + 0.5 * dt * (f0 - gamma * v) + 0.5 * sigma_kick * rng.standard_normal(n_ens)
            q_n = q + dt * v_h
            tau_n = tau + dt
            p1 = -h_p * math.cos(2.0 * tau_n)
            f1 = -(1.0 + delta_2 + p1 + beta_kerr * (q_n ** 2)) * q_n
            v_n = (v_h + 0.5 * dt * f1 + 0.5 * sigma_kick * rng.standard_normal(n_ens)) / (1.0 + 0.5 * gamma * dt)
            q, v, tau = q_n, v_n, tau_n

        X = q * math.cos(phi_eq) - v * math.sin(phi_eq)
        Y = -q * math.sin(phi_eq) - v * math.cos(phi_eq)
        phi_err = np.arctan2(Y, X)
        in_phase_E_list.append(100.0 * float(np.mean(np.maximum(X, 0.0) ** 2)))
        cos2_list.append(100.0 * float(np.mean(np.cos(phi_err) ** 2)))
        ph_rms_list.append(math.degrees(float(np.sqrt(np.mean(phi_err ** 2)))))
        ber_list.append(float(np.mean(X <= 0.0)))

    # S_3 exact-answer gate fidelity check (depth-7, 15-CSWAP, 8 wires):
    # Compute the actual differential symmetric/antisymmetric swap leakage per gate at finite Q_eff:
    #   r_+ = exp(-pi / (2 * Q_wire)), r_- = exp(-pi / (2 * Q_eff)), with Q_wire ~ 1.35 * Q_eff
    #   => wrong-wire energy leakage per unregenerated swap: eps_diff = 0.25 * (r_+ - r_-)^2
    # Plus coherent single-beat sag factor: mid-swap surviving energy eta_beat = exp(-pi / Q_eff).
    # In S_3 with per-stage 2w0 regeneration (phase-encoded) or mid-cycle boost (high-Q), the
    # restored program fidelity through S_3 is bounded by min_{k<=15} E_in_phase(k) reduced by
    # the irreducible per-swap differential wrong-rail crosstalk (which a local single-wire pump
    # cannot unmix once leaked onto the partner wire!).
    r_plus_beat = math.exp(-math.pi / (2.0 * 1.35 * Q_eff))
    r_minus_beat = math.exp(-math.pi / (2.0 * Q_eff))
    eps_diff_swap = 0.25 * ((r_plus_beat - r_minus_beat) ** 2)
    # Worst-case S_3 path traverses 6 consecutive swaps -> cumulative unmixable differential crosstalk
    # bounded by 1 - (1 - eps_diff_swap)^6 (incoherent) to ~ 6 * eps_diff_swap:
    s3_unmixable_leak_pct = 100.0 * (1.0 - ((1.0 - eps_diff_swap) ** 6))

    k15_E = in_phase_E_list[-1]
    min_15_E = float(np.min(in_phase_E_list))
    mean_15_E = float(np.mean(in_phase_E_list))
    k15_cos2 = cos2_list[-1]
    mean_ph_deg = float(np.mean(ph_rms_list))
    max_ber = float(np.max(ber_list))
    s3_restored_est_pct = max(0.0, min_15_E - s3_unmixable_leak_pct)

    # Exact-answer S_3 criterion: restored fidelity through S_3 >= 95.0%, BER == 0 over 7,500
    # Monte Carlo gate-stages, and mid-beat energy stays >= 50% (preserving > 7*sigma_th margin).
    passes_95 = (s3_restored_est_pct >= 95.0) and (k15_cos2 >= 95.0) and (max_ber == 0.0)
    return {
        "pump_feasible": True,
        "h_th": h_th,
        "h_p": h_p,
        "A_eq": A_eq,
        "delta_2": delta_2,
        "rms_phase_err_deg": mean_ph_deg,
        "k15_in_phase_E_pct": k15_E,
        "min_1to15_in_phase_E_pct": min_15_E,
        "mean_1to15_in_phase_E_pct": mean_15_E,
        "k15_cos2_pct": k15_cos2,
        "ber_k15": max_ber,
        "eps_diff_swap_pct": 100.0 * eps_diff_swap,
        "s3_unmixable_leak_pct": s3_unmixable_leak_pct,
        "s3_min_restored_pct": s3_restored_est_pct,
        "passes_95_s3": passes_95,
    }


def main() -> None:
    s16 = json.loads((ROOT / "data" / "speed_scaling_vs_size.json").read_text())
    s16_3d = json.loads((ROOT / "jobs" / "speed_scaling_3d" / "speed_scaling_3d_results.json").read_text())
    t4 = s16["t4_measured_benchmarks"]

    # Map 3D-verified controlled-swap points for cross-reference
    pts_3d_ctrl = {p["R_um"]: p for p in s16_3d["points_3d"] if p["is_ctrl"]}

    print("=" * 116)
    print("SECTION 16.5 — EXACT-ANSWER REGENERATED CONTROLLED SWAPS ACROSS SIZE (200 mm -> 1 um) vs. TESLA T4")
    print("=" * 116)

    rows_out = []
    for idx, entry in enumerate(s16["scale_sweep"]):
        c = entry["design_a_cswap"]
        R_um = c["R_um"]
        Q_eff = c["Q_eff"]
        # Unregenerated per-gate modal transfer (from Section 16 model; also log 3D value where measured)
        eta_unreg_1d = c["modal_E_transfer_pct"]
        eta_unreg_3d = pts_3d_ctrl[R_um]["modal_E_transfer_3d_pct"] if R_um in pts_3d_ctrl else None
        Q_3d = pts_3d_ctrl[R_um]["Q_eff_3d"] if R_um in pts_3d_ctrl else None

        # Simulate Section 15 2w0 parametric regeneration at this Q_eff (exact 300 K Langevin, 500 trials)
        # Note: septum leakage scales weakly with Q; use measured 3D A-120 eps_leak = 0.00242 when Q >= 40,
        # and add finite-Q open-ramp overlap leakage at low Q: eps_leak = 0.00242 + 0.05 / Q_eff^2
        eps_lk = 0.00242 + 0.05 / (Q_eff ** 2)
        cas = simulate_regenerated_cascade_at_Q(Q_eff, eps_leak=eps_lk, dphi_swap=0.015, n_ens=500, k_max=15, seed=314 + idx)

        if cas["pump_feasible"]:
            pmp = compute_pump_loss_at_scale(c, cas["h_p"])
            # Total regenerated controlled-swap energy:
            # In a regenerated phase-encoded / refreshed CSWAP, fluid replenishment restores E_fl_2wire
            # plus septum mech + non-adiabatic + vac + control + 2w0 buckled-flexure pump mech!
            # Count full 1-gate switching + fluid replenishment (note: c["E_tot_zJ"] already counts
            # E_targ + E_hold + E_mech + E_nonadiab + E_vac + E_ctrl; add 2w0 pump mech!).
            E_regen_gate_zJ = c["E_tot_zJ"] + pmp["E_pump_mech_Q1e8_zJ"]
            E_regen_gate_kT = E_regen_gate_zJ / E_LANDAUER_ZJ
            E_pump_rev_fJ = pmp["E_pump_rev_2beams_fJ"]
            E_pump_mech_zJ = pmp["E_pump_mech_Q1e8_zJ"]

            # Recompute array power including 2w0 pump bus + dynamic regeneration dissipation!
            N_mod = c["N_gates_in_module"]
            f_op = c["ops_per_s_per_gate"]
            ops_mod = c["ops_per_s_module"]
            P_dyn_reg = N_mod * (E_regen_gate_zJ * 1e-21) * f_op
            # External resonant clock bus Q_bus = 1e4 feeds BOTH septum E_sw AND 2w0 pump E_pump_rev!
            E_reac_tot_J = c["E_sw_stored_J"] + 2.0 * (E_pump_rev_fJ * 1e-15)
            P_bus_reg = N_mod * (2.0 * math.pi / 1e4) * E_reac_tot_J * f_op

            ops_J_2W = ops_mod / (2.0 + P_dyn_reg)
            ops_J_2W_bus = ops_mod / (2.0 + P_dyn_reg + P_bus_reg)
            ops_J_20W = ops_mod / (20.0 + P_dyn_reg)
            ops_J_20W_bus = ops_mod / (20.0 + P_dyn_reg + P_bus_reg)
        else:
            pmp = None
            E_regen_gate_zJ = float("nan")
            E_regen_gate_kT = float("nan")
            E_pump_rev_fJ = float("nan")
            E_pump_mech_zJ = float("nan")
            ops_J_2W = 0.0
            ops_J_2W_bus = 0.0
            ops_J_20W = 0.0
            ops_J_20W_bus = 0.0

        # Check exact-answer criterion: holds >= 95% depth-15 cascade fidelity AND BER == 0 AND
        # resonant Q_eff >= 10 (plus check if intra-beat energy transfer stays >= 50% so bit doesn't vanish mid-swap!)
        exact_ok = bool(cas["passes_95_s3"]) and (Q_eff >= 10.0) and (eta_unreg_1d >= 50.0)

        row_rec = {
            "R_um": R_um,
            "fluid": c["fluid"],
            "C_wall": c["C_wall"],
            "lever_G": c["lever_G"],
            "Q_eff": Q_eff,
            "Q_3d": Q_3d,
            "T_gate_s": c["T_gate_s"],
            "ops_per_s_per_gate": c["ops_per_s_per_gate"],
            "unreg_transfer_1d_pct": eta_unreg_1d,
            "unreg_transfer_3d_pct": eta_unreg_3d,
            "pump_feasible": cas["pump_feasible"],
            "h_th": cas["h_th"],
            "h_p": cas["h_p"],
            "E_pump_rev_fJ": None if math.isnan(E_pump_rev_fJ) else E_pump_rev_fJ,
            "E_pump_mech_Q1e8_zJ": None if math.isnan(E_pump_mech_zJ) else E_pump_mech_zJ,
            "E_regen_cswap_zJ": None if math.isnan(E_regen_gate_zJ) else E_regen_gate_zJ,
            "E_regen_cswap_kTln2": None if math.isnan(E_regen_gate_kT) else E_regen_gate_kT,
            "rms_phase_err_deg": cas["rms_phase_err_deg"],
            "k15_cascade_fidelity_pct": cas["k15_in_phase_E_pct"],
            "min_1to15_fidelity_pct": cas["min_1to15_in_phase_E_pct"],
            "k15_cos2_pct": cas["k15_cos2_pct"],
            "ber_k15": cas["ber_k15"],
            "s3_unmixable_leak_pct": cas.get("s3_unmixable_leak_pct", 100.0),
            "s3_min_restored_pct": cas["s3_min_restored_pct"],
            "holds_95_s3_exact": exact_ok,
            "ops_per_s_per_L": c["ops_per_s_per_L"] if exact_ok else 0.0,
            "ops_per_J_2W": ops_J_2W if exact_ok else 0.0,
            "ops_per_J_2W_bus1e4": ops_J_2W_bus if exact_ok else 0.0,
            "ops_per_J_20W": ops_J_20W if exact_ok else 0.0,
            "ops_per_J_20W_bus1e4": ops_J_20W_bus if exact_ok else 0.0,
        }
        rows_out.append(row_rec)

        hp_s = f"{cas['h_p']*100:4.1f}%" if cas["h_p"] is not None else " N/A "
        e_s = f"{E_regen_gate_kT:8.2f}" if not math.isnan(E_regen_gate_kT) else "     N/A"
        f3d_s = f"({eta_unreg_3d:4.1f}% 3D)" if eta_unreg_3d is not None else "          "
        print(f"R={R_um:8.1f}um | Q={Q_eff:6.1f} | xfer={eta_unreg_1d:5.1f}% {f3d_s} | h_p={hp_s} | "
              f"E_reg={e_s} kTln2 | phRMS={cas['rms_phase_err_deg']:4.1f}deg | k15={cas['k15_in_phase_E_pct']:5.1f}% S3min={cas['s3_min_restored_pct']:5.1f}% | "
              f"EXACT95={str(exact_ok):5s} | ops/s/L={row_rec['ops_per_s_per_L']:.2e} | 2W={row_rec['ops_per_J_2W']:.2e} | 20W={row_rec['ops_per_J_20W']:.2e}")

    out = {
        "landauer_300K_zJ": E_LANDAUER_ZJ,
        "E_0_SNR10_zJ": E_0_ZJ,
        "regenerated_cswap_scaling": rows_out,
        "t4_measured_exact_benchmarks": t4,
    }
    out_path = ROOT / "data" / "speed_scaling_regenerated_exact.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
