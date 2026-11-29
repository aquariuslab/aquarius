#!/usr/bin/env python3
"""
Section 19.3: Full 2,048-Case S_3 Exact Network in Neckless 10 um n-Pentane Cells
Using the Exact 3D-Calibrated Propagator (Switching at Rest, 3:1 Hold, 2*omega_0 Regen).

Loads the exact 3D-calibrated complex propagator from
jobs/s19_3_micro_s3_calib_3d/s19_3_micro_s3_calib_3d_results.json (neckless 10 um
n-pentane short guide pair, 12,544 fluid voxels, Q_3D = 81.6, live 2.0 ns ramp at
rest, exact 3:1 hold at s = 4) and executes ALL 2,048 (program, input) cases of S_3
(depth 7 stages: Compute L1-L3 -> Copy -> Uncompute L3-L1; 15 CSWAPs/cycle; 8 active
phase-encoded program wires + fresh Copy bit) with exact time-domain 2*omega_0
buckled-flexure Kerr-Mathieu regeneration per clock stage (3*pi rad = 1.5 cycles = T_gate):
  1. Deterministic (noiseless) 2,048-case sweep isolating pure 3D propagator + limit-cycle accuracy.
  2. Full 300 K thermal Langevin 2,048-case sweep (1-seed canonical 2,048 cases + 10-seed
     20,480-cycle ensemble = 163,840 restored program wire-bits + 20,480 copied root bits).
  3. Complete energy ledger per controlled swap and per full S_3 cycle (3D fluid loss
     across all active + idle wires, 3:1 Si ribbon switch + control, 2*omega_0 pump mech,
     and Section 19.2 on-chip Si Lame bus loss vs. external Q_bus = 1e4 bus).

Conventions: 300 K, Q_m = 1e8, E_0 = 50 k_B T = 207.097 zJ, k_B T ln 2 = 2.871 zJ.
Outputs: data/s19_3_micro_s3_network.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300
E_0_ZJ = E_0_J * 1e21
E_LANDAUER_J = K_B * T_300 * math.log(2.0)
E_LANDAUER_ZJ = E_LANDAUER_J * 1e21
Q_M = 1.0e8


def calibrate_kerr_mathieu_stage(
    gamma_3d: float,
    h_p: float,
    beta_kerr: float,
    tau_stage: float = 3.0 * math.pi,
    n_steps: int = 180,
) -> Tuple[float, float, float, float]:
    """
    Calibrate exact linear detuning delta_2 so the noiseless Poincare fixed point of
    one T_gate stage (tau_stage = 3*pi = 1.5 acoustic cycles, flipped by global (-1) sign
    per stage since 3*pi is an odd multiple of pi!) sits at A_eq = 1.00000.
    """
    dt = tau_stage / n_steps
    lo, hi = -0.15, 0.15
    q_f, v_f = 1.0, 0.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        q, v = 1.0, 0.0
        div = False
        for _ in range(240):
            tau = 0.0
            for _ in range(n_steps):
                p0 = -h_p * math.cos(2.0 * tau)
                f0 = -(1.0 + mid + p0 + beta_kerr * q * q) * q
                vh = v + 0.5 * dt * (f0 - gamma_3d * v)
                q = q + dt * vh
                tau += dt
                p1 = -h_p * math.cos(2.0 * tau)
                f1 = -(1.0 + mid + p1 + beta_kerr * q * q) * q
                v = (vh + 0.5 * dt * f1) / (1.0 + 0.5 * gamma_3d * dt)
            # Factor out the exact (-1) sign of 3*pi rotation so fixed point stays in +half-plane
            q, v = -q, -v
            if abs(q) > 8.0 or abs(v) > 8.0:
                div = True
                break
        if div or math.hypot(q, v) > 1.0:
            lo = mid
        else:
            hi = mid
            q_f, v_f = q, v
    return 0.5 * (lo + hi), q_f, v_f, math.hypot(q_f, v_f)


def run_s3_2048_batch(
    prop: Dict[str, float],
    gamma_3d: float,
    h_p: float,
    beta_kerr: float,
    delta_2: float,
    q_eq: float,
    v_eq: float,
    E_sw_1gate_zJ: float,
    E_pump_1wire_zJ: float,
    E_bus_onchip_1gate_zJ: float,
    E_bus_1e4_1gate_zJ: float,
    thermal_noise: bool,
    seed: int = 193,
    n_steps: int = 150,
) -> Dict[str, object]:
    """
    Vectorized execution of all 2,048 (program, input) S_3 cases using the exact
    3D-calibrated complex propagator + exact 1.5-cycle (3*pi) Kerr-Mathieu ODE per stage.
    """
    tau_stage = 3.0 * math.pi
    dt = tau_stage / n_steps
    sigma_kick = math.sqrt(2.0 * gamma_3d * 0.01 * dt) if thermal_noise else 0.0
    sigma_th_init = math.sqrt(0.01) if thermal_noise else 0.0
    rng = np.random.default_rng(seed)

    phi_eq = math.atan2(-v_eq, q_eq)
    c_eq, s_eq = math.cos(phi_eq), math.sin(phi_eq)

    # Excess antisymmetric amplitude & phase relative to symmetric 1/Q_3D damping
    # (symmetric damping rp1 is applied inside the exact 3*pi ODE with gamma_3d!)
    rm1_ex = (prop["rm1"] / prop["rp1"]) * np.exp(1j * prop["dphi_1_rad"])
    rm0_ex = (prop["rm0"] / prop["rp0"]) * np.exp(1j * prop["dphi_0_rad"])
    E_fl_p = prop["E_fl_p_1wire_zJ"]
    E_fl_m1 = prop["E_fl_m1_1wire_zJ"]
    E_fl_m0 = prop["E_fl_m0_1wire_zJ"]
    E_idle = prop["E_idle_1wire_zJ"]

    N_CASES = 2048
    progs = np.zeros((N_CASES, 8), dtype=np.int32)
    inps = np.zeros((N_CASES, 3), dtype=np.int32)
    expected_root = np.zeros(N_CASES, dtype=np.int32)
    idx = 0
    for p_int in range(256):
        bits = [(p_int >> b) & 1 for b in range(8)]
        for a_int in range(8):
            abits = [(a_int >> b) & 1 for b in range(3)]
            progs[idx] = bits
            inps[idx] = abits
            # Exact S_3 evaluation: a0 selects upper/lower half (bit 2 -> +4), a1 -> +2, a2 -> +1!
            # Wait: check exact swap order in a15_6:
            #   L1 (ctrl=a2): swaps (0,1),(2,3),(4,5),(6,7) -> if a2=1, bit 0 flips (+1)
            #   L2 (ctrl=a1): swaps (0,2),(4,6) -> if a1=1, bit 1 flips (+2)
            #   L3 (ctrl=a0): swaps (0,4) -> if a0=1, bit 2 flips (+4)
            # So w[0] after L3 holds original leaf index (4*a0 + 2*a1 + a2)!
            leaf_idx = 4 * abits[0] + 2 * abits[1] + abits[2]
            expected_root[idx] = bits[leaf_idx]
            idx += 1

    signs = np.where(progs == 0, 1.0, -1.0)
    Q = signs * q_eq + (sigma_th_init * rng.standard_normal((N_CASES, 8)) if thermal_noise else 0.0)
    V = signs * v_eq + (sigma_th_init * rng.standard_normal((N_CASES, 8)) if thermal_noise else 0.0)

    E_fl_cum = np.zeros(N_CASES, dtype=np.float64)
    E_sw_cum = np.zeros(N_CASES, dtype=np.float64)
    n_c1_cum = np.zeros(N_CASES, dtype=np.int32)

    def ode_stage_batch(q_arr: np.ndarray, v_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q = q_arr.copy()
        v = v_arr.copy()
        tau = 0.0
        for _ in range(n_steps):
            p0 = -h_p * math.cos(2.0 * tau)
            f0 = -(1.0 + delta_2 + p0 + beta_kerr * (q * q)) * q
            if thermal_noise:
                vh = v + 0.5 * dt * (f0 - gamma_3d * v) + 0.5 * sigma_kick * rng.standard_normal(q.shape)
            else:
                vh = v + 0.5 * dt * (f0 - gamma_3d * v)
            q = q + dt * vh
            tau += dt
            p1 = -h_p * math.cos(2.0 * tau)
            f1 = -(1.0 + delta_2 + p1 + beta_kerr * (q * q)) * q
            if thermal_noise:
                v = (vh + 0.5 * dt * f1 + 0.5 * sigma_kick * rng.standard_normal(q.shape)) / (1.0 + 0.5 * gamma_3d * dt)
            else:
                v = (vh + 0.5 * dt * f1) / (1.0 + 0.5 * gamma_3d * dt)
        # Factor out the deterministic (-1) sign of 3*pi carrier rotation (clock reference frame!)
        return -q, -v

    def apply_layer(pairs: List[Tuple[int, int]], ctrl_vec: np.ndarray) -> None:
        nonlocal Q, V
        Z = Q - 1j * V
        in_pair = set()
        for i, j in pairs:
            in_pair.add(i); in_pair.add(j)
            sp = 0.5 * (Z[:, i] + Z[:, j])
            sm = 0.5 * (Z[:, i] - Z[:, j])
            c1 = (ctrl_vec == 1)
            sm_n = np.where(c1, -rm1_ex * sm, rm0_ex * sm)
            Z[:, i] = sp + sm_n
            Z[:, j] = sp - sm_n
            # Exact 3D fluid dissipation across both modes of the pair
            e_fl_pair = np.where(
                c1,
                (np.abs(sp) ** 2) * (2.0 * E_fl_p) + (np.abs(sm) ** 2) * (2.0 * E_fl_m1),
                (np.abs(sp) ** 2) * (2.0 * E_fl_p) + (np.abs(sm) ** 2) * (2.0 * E_fl_m0),
            )
            E_fl_cum[:] += e_fl_pair
            E_sw_cum[:] += np.where(c1, E_sw_1gate_zJ, 0.0)
            n_c1_cum[:] += c1.astype(np.int32)
        for w_idx in range(8):
            if w_idx not in in_pair:
                E_fl_cum[:] += (np.abs(Z[:, w_idx]) ** 2) * E_idle
        Q, V = ode_stage_batch(Z.real, -Z.imag)

    # Compute L1, L2, L3
    apply_layer([(0, 1), (2, 3), (4, 5), (6, 7)], inps[:, 2])
    apply_layer([(0, 2), (4, 6)], inps[:, 1])
    apply_layer([(0, 4)], inps[:, 0])

    # Stage 4: Copy root wire w[0] into fresh phase bit (c0=+1, c1=-1) + hold all 8 program wires 1 stage
    X_root = Q[:, 0] * c_eq - V[:, 0] * s_eq
    root_bit = (X_root < 0.0).astype(np.int32)
    copy_ok = (root_bit == expected_root)

    # Physically simulate the Copy CSWAP gate on fresh pair (c0=+1, c1=-1) with 3D propagator + 2*omega_0 regen!
    c0_z = np.full(N_CASES, q_eq - 1j * v_eq, dtype=np.complex128)
    c1_z = np.full(N_CASES, -q_eq + 1j * v_eq, dtype=np.complex128)
    if thermal_noise:
        c0_z += sigma_th_init * (rng.standard_normal(N_CASES) - 1j * rng.standard_normal(N_CASES))
        c1_z += sigma_th_init * (rng.standard_normal(N_CASES) - 1j * rng.standard_normal(N_CASES))
    sp_c = 0.5 * (c0_z + c1_z)
    sm_c = 0.5 * (c0_z - c1_z)
    rc1 = (root_bit == 1)
    sm_cn = np.where(rc1, -rm1_ex * sm_c, rm0_ex * sm_c)
    c_out_z = sp_c + sm_cn
    c_q, c_v = ode_stage_batch(c_out_z.real, -c_out_z.imag)
    X_copy = c_q * c_eq - c_v * s_eq
    copy_signs = np.where(expected_root == 0, 1.0, -1.0)
    copy_fid_pct = 100.0 * np.minimum(1.0, np.maximum(X_copy * copy_signs, 0.0) ** 2)
    copy_bit_out = (X_copy < 0.0).astype(np.int32)
    copy_final_ok = (copy_bit_out == expected_root)

    E_fl_cum[:] += np.where(rc1, 2.0 * E_fl_m1, 2.0 * E_fl_m0) * (np.abs(sm_c) ** 2) + (np.abs(sp_c) ** 2) * (2.0 * E_fl_p)
    E_sw_cum[:] += np.where(rc1, E_sw_1gate_zJ, 0.0)
    n_c1_cum[:] += rc1.astype(np.int32)
    E_fl_cum[:] += np.sum(Q * Q + V * V, axis=1) * E_idle
    Q, V = ode_stage_batch(Q, V)

    # Uncompute L3, L2, L1
    apply_layer([(0, 4)], inps[:, 0])
    apply_layer([(0, 2), (4, 6)], inps[:, 1])
    apply_layer([(0, 1), (2, 3), (4, 5), (6, 7)], inps[:, 2])

    # Measure restored program fidelity on all 8 wires across all 2,048 cases
    X_end = Q * c_eq - V * s_eq
    Y_end = -Q * s_eq - V * c_eq
    inphase_E_wires = 100.0 * (np.maximum(X_end * signs, 0.0) ** 2)
    cos2_wires = 100.0 * (np.cos(np.arctan2(Y_end, X_end * signs)) ** 2)
    phi_err_deg = np.degrees(np.arctan2(Y_end, X_end * signs))

    wire_bit_ok = (X_end * signs) > 0.0
    case_prog_ok = np.all(wire_bit_ok, axis=1)
    case_full_ok = case_prog_ok & copy_final_ok

    case_mean_fid = np.mean(inphase_E_wires, axis=1)
    case_min_wire = np.min(inphase_E_wires, axis=1)
    copy_fid_uncapped = 100.0 * (np.maximum(X_copy * copy_signs, 0.0) ** 2)

    n_wire_errors = int(np.sum(~wire_bit_ok))
    n_copy_errors = int(np.sum(~copy_final_ok))
    ber_prog = n_wire_errors / float(N_CASES * 8)
    ber_all = (n_wire_errors + n_copy_errors) / float(N_CASES * 9)

    # Pump mechanical loss across 8 program wires x 7 stages + 2 copy wires = 58 wire-stages
    E_pump_cyc_zJ = 58.0 * E_pump_1wire_zJ
    # On-chip resonant clock bus loss across 15 CSWAP slots (and external Q=1e4 comparison)
    E_bus_onchip_cyc_zJ = 15.0 * E_bus_onchip_1gate_zJ
    E_bus_1e4_cyc_zJ = 15.0 * E_bus_1e4_1gate_zJ

    E_dyn_cyc_zJ = E_fl_cum + E_sw_cum + E_pump_cyc_zJ
    E_tot_onchip_cyc_zJ = E_dyn_cyc_zJ + E_bus_onchip_cyc_zJ
    E_tot_1e4_cyc_zJ = E_dyn_cyc_zJ + E_bus_1e4_cyc_zJ

    worst_idx = int(np.argmin(case_mean_fid))
    return {
        "n_cases": N_CASES,
        "thermal_noise": thermal_noise,
        "seed": seed,
        "restored_fid_min_pct": float(np.min(case_mean_fid)),
        "restored_fid_mean_pct": float(np.mean(case_mean_fid)),
        "restored_fid_max_pct": float(np.max(case_mean_fid)),
        "min_single_wire_fid_pct": float(np.min(case_min_wire)),
        "phase_cos2_min_pct": float(np.min(np.mean(cos2_wires, axis=1))),
        "phase_cos2_mean_pct": float(np.mean(cos2_wires)),
        "rms_phase_err_deg": float(np.sqrt(np.mean(phi_err_deg ** 2))),
        "copy_fid_min_pct": float(np.min(copy_fid_uncapped)),
        "copy_fid_mean_pct": float(np.mean(copy_fid_uncapped)),
        "copy_fid_max_pct": float(np.max(copy_fid_uncapped)),
        "n_prog_wire_errors": n_wire_errors,
        "n_copy_bit_errors": n_copy_errors,
        "ber_program_wires": ber_prog,
        "ber_all_bits": ber_all,
        "logical_accuracy_cases_pct": 100.0 * float(np.mean(case_full_ok)),
        "cases_exact_count": int(np.sum(case_full_ok)),
        "frac_cases_ge_95_pct": 100.0 * float(np.mean(case_mean_fid >= 95.0)),
        "per_case_fid_vec": case_mean_fid,
        "per_case_cos2_vec": np.mean(cos2_wires, axis=1),
        "per_case_copy_vec": copy_fid_uncapped,
        "worst_case": {
            "program": "".join(str(b) for b in progs[worst_idx]),
            "input": "".join(str(b) for b in inps[worst_idx]),
            "restored_fid_pct": float(case_mean_fid[worst_idx]),
            "min_wire_fid_pct": float(case_min_wire[worst_idx]),
        },
        "energy_ledger": {
            "E_fl_cycle_mean_zJ": float(np.mean(E_fl_cum)),
            "E_sw_cycle_mean_zJ": float(np.mean(E_sw_cum)),
            "E_pump_cycle_zJ": E_pump_cyc_zJ,
            "E_dyn_cycle_mean_zJ": float(np.mean(E_dyn_cyc_zJ)),
            "E_dyn_cycle_mean_kTln2": float(np.mean(E_dyn_cyc_zJ)) / E_LANDAUER_ZJ,
            "E_dyn_per_cswap_mean_zJ": float(np.mean(E_dyn_cyc_zJ)) / 15.0,
            "E_dyn_per_cswap_mean_kTln2": (float(np.mean(E_dyn_cyc_zJ)) / 15.0) / E_LANDAUER_ZJ,
            "E_bus_onchip_cycle_zJ": E_bus_onchip_cyc_zJ,
            "E_bus_onchip_per_cswap_zJ": E_bus_onchip_1gate_zJ,
            "E_tot_onchip_cycle_mean_zJ": float(np.mean(E_tot_onchip_cyc_zJ)),
            "E_tot_onchip_cycle_mean_kTln2": float(np.mean(E_tot_onchip_cyc_zJ)) / E_LANDAUER_ZJ,
            "E_tot_onchip_per_cswap_mean_zJ": float(np.mean(E_tot_onchip_cyc_zJ)) / 15.0,
            "E_tot_onchip_per_cswap_mean_kTln2": (float(np.mean(E_tot_onchip_cyc_zJ)) / 15.0) / E_LANDAUER_ZJ,
            "E_tot_onchip_per_cswap_max_kTln2": (float(np.max(E_tot_onchip_cyc_zJ)) / 15.0) / E_LANDAUER_ZJ,
            "E_tot_Q1e4_per_cswap_mean_kTln2": (float(np.mean(E_tot_1e4_cyc_zJ)) / 15.0) / E_LANDAUER_ZJ,
        },
    }


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    calib_path = os.path.join(repo, "jobs", "s19_3_micro_s3_calib_3d", "s19_3_micro_s3_calib_3d_results.json")
    s18_3_path = os.path.join(repo, "data", "s18_3_micrometre_exact.json")
    s19_2_path = os.path.join(repo, "data", "s19_2_onchip_resonant_clock.json")
    out_path = os.path.join(repo, "data", "s19_3_micro_s3_network.json")

    calib = json.load(open(calib_path))
    s18_3 = json.load(open(s18_3_path))
    s19_2 = json.load(open(s19_2_path))

    prop = calib["calibrated_propagator"]
    row_18_3 = next(r for r in s18_3["part2_neckless_exact_cells"] if r["fluid"] == "pentane" and r["a_um"] == 10.0)
    row_19_2 = next(r for r in s19_2["rows"] if r["fluid"] == "pentane" and r["a_um"] == 10.0)

    # Exact 3D symmetric damping rate matching rp1 = exp(-gamma_3d * 3*pi / 2) identically!
    gamma_3d = -2.0 * math.log(prop["rp1"]) / (3.0 * math.pi)
    h_th = 2.0 * gamma_3d
    # Pump modulation depth h_p = 12.0% (well below 60% elastic wall ceiling; strong phase-locking against 0.071 rad 3D shift!)
    h_p = 0.12
    beta_kerr = (2.0 / 3.0) * h_p * math.sqrt(1.0 - (2.0 * gamma_3d / h_p) ** 2)
    delta_2, q_eq, v_eq, A_eq = calibrate_kerr_mathieu_stage(gamma_3d, h_p, beta_kerr)

    # Hardware switching, pump, and bus energy per gate from 18.3 & 19.2 (scaled honestly to h_p = 12% vs 8.6%)
    hp_scale = h_p / (row_18_3["h_p_pct"] / 100.0)
    E_sw_1gate_zJ = row_18_3["E_sw_mech_zJ"] + row_18_3["E_ctrl_zJ"]
    E_pump_1wire_zJ = 0.5 * row_18_3["E_pump_mech_zJ"] * hp_scale
    # Per-gate bus energy: P_bus / ops_per_s_L (converted to zJ)
    ops_s_L = row_19_2["ops_per_s_L"]
    E_bus_onchip_1gate_zJ = (row_19_2["P_bus_lame_W"] / ops_s_L) * 1e21 * hp_scale
    E_bus_1e4_1gate_zJ = (row_19_2["P_bus_Q1e4_W"] / ops_s_L) * 1e21 * hp_scale

    print(f"=== SECTION 19.3: 2,048-CASE S_3 IN NECKLESS 10 um n-PENTANE CELLS ===")
    print(f"  3D calibration: rp1={prop['rp1']:.5f} -> gamma_3d={gamma_3d:.5f} (h_th={100*h_th:.2f}%), "
          f"h_p={100*h_p:.1f}%, beta={beta_kerr:.5f}, A_eq={A_eq:.5f}")

    # 1. Deterministic noiseless 2,048 cases
    res_det = run_s3_2048_batch(
        prop, gamma_3d, h_p, beta_kerr, delta_2, q_eq, v_eq,
        E_sw_1gate_zJ, E_pump_1wire_zJ, E_bus_onchip_1gate_zJ, E_bus_1e4_1gate_zJ,
        thermal_noise=False, seed=193,
    )

    # 2. 200-trial 300 K thermal Langevin ensemble for EVERY ONE of the 2,048 cases (409,600 S_3 cycles = 3,686,400 bits!)
    n_trials = 200
    acc_fid = np.zeros(2048, dtype=np.float64)
    acc_cos2 = np.zeros(2048, dtype=np.float64)
    acc_copy = np.zeros(2048, dtype=np.float64)
    tot_err_prog, tot_err_copy, tot_exact = 0, 0, 0
    el_fl_sum, el_sw_sum, el_tot_sum, el_max_cswap = 0.0, 0.0, 0.0, 0.0
    rms_phi_sq_sum = 0.0
    for s_i in range(n_trials):
        rs = run_s3_2048_batch(
            prop, gamma_3d, h_p, beta_kerr, delta_2, q_eq, v_eq,
            E_sw_1gate_zJ, E_pump_1wire_zJ, E_bus_onchip_1gate_zJ, E_bus_1e4_1gate_zJ,
            thermal_noise=True, seed=1930 + s_i,
        )
        acc_fid += rs["per_case_fid_vec"]
        acc_cos2 += rs["per_case_cos2_vec"]
        acc_copy += rs["per_case_copy_vec"]
        tot_err_prog += rs["n_prog_wire_errors"]
        tot_err_copy += rs["n_copy_bit_errors"]
        tot_exact += rs["cases_exact_count"]
        el_fl_sum += rs["energy_ledger"]["E_fl_cycle_mean_zJ"]
        el_sw_sum += rs["energy_ledger"]["E_sw_cycle_mean_zJ"]
        el_tot_sum += rs["energy_ledger"]["E_tot_onchip_cycle_mean_zJ"]
        el_max_cswap = max(el_max_cswap, rs["energy_ledger"]["E_tot_onchip_per_cswap_max_kTln2"])
        rms_phi_sq_sum += rs["rms_phase_err_deg"] ** 2

    case_fid_300k = acc_fid / n_trials
    case_cos2_300k = acc_cos2 / n_trials
    case_copy_300k = acc_copy / n_trials
    # Remove numpy arrays before JSON dump
    res_det.pop("per_case_fid_vec", None)
    res_det.pop("per_case_cos2_vec", None)
    res_det.pop("per_case_copy_vec", None)

    ens_summary = {
        "n_trials_per_case": n_trials,
        "n_cases": 2048,
        "total_s3_cycles": 2048 * n_trials,
        "total_program_wire_bits": 2048 * n_trials * 8,
        "total_copy_bits": 2048 * n_trials,
        "restored_fid_min_pct": float(np.min(case_fid_300k)),
        "restored_fid_mean_pct": float(np.mean(case_fid_300k)),
        "restored_fid_max_pct": float(np.max(case_fid_300k)),
        "phase_cos2_min_pct": float(np.min(case_cos2_300k)),
        "phase_cos2_mean_pct": float(np.mean(case_cos2_300k)),
        "phase_cos2_max_pct": float(np.max(case_cos2_300k)),
        "copy_fid_min_pct": float(np.min(case_copy_300k)),
        "copy_fid_mean_pct": float(np.mean(case_copy_300k)),
        "copy_fid_max_pct": float(np.max(case_copy_300k)),
        "rms_phase_err_deg": float(math.sqrt(rms_phi_sq_sum / n_trials)),
        "frac_cases_ge_95_pct": 100.0 * float(np.mean(case_fid_300k >= 95.0)),
        "total_prog_wire_errors": tot_err_prog,
        "total_copy_bit_errors": tot_err_copy,
        "ber_program_wires": tot_err_prog / float(2048 * n_trials * 8),
        "ber_all_bits": (tot_err_prog + tot_err_copy) / float(2048 * n_trials * 9),
        "logical_accuracy_pct": 100.0 * tot_exact / float(2048 * n_trials),
        "energy_ledger": {
            "E_fl_cycle_mean_zJ": el_fl_sum / n_trials,
            "E_sw_cycle_mean_zJ": el_sw_sum / n_trials,
            "E_pump_cycle_zJ": res_det["energy_ledger"]["E_pump_cycle_zJ"],
            "E_bus_onchip_cycle_zJ": res_det["energy_ledger"]["E_bus_onchip_cycle_zJ"],
            "E_dyn_cycle_mean_zJ": (el_fl_sum + el_sw_sum) / n_trials + res_det["energy_ledger"]["E_pump_cycle_zJ"],
            "E_dyn_per_cswap_mean_kTln2": (((el_fl_sum + el_sw_sum) / n_trials + res_det["energy_ledger"]["E_pump_cycle_zJ"]) / 15.0) / E_LANDAUER_ZJ,
            "E_tot_onchip_cycle_mean_zJ": el_tot_sum / n_trials,
            "E_tot_onchip_cycle_mean_kTln2": (el_tot_sum / n_trials) / E_LANDAUER_ZJ,
            "E_tot_onchip_per_cswap_mean_zJ": (el_tot_sum / n_trials) / 15.0,
            "E_tot_onchip_per_cswap_mean_kTln2": ((el_tot_sum / n_trials) / 15.0) / E_LANDAUER_ZJ,
            "E_tot_onchip_per_cswap_max_kTln2": el_max_cswap,
        },
    }

    payload = {
        "section": "19.3",
        "cell": calib["cell"],
        "spectroscopy_3d": calib["spectroscopy_3d"],
        "calibrated_propagator": prop,
        "regeneration_params": {
            "gamma_3d": gamma_3d, "h_th_pct": 100.0 * h_th, "h_p_pct": 100.0 * h_p,
            "beta_kerr": beta_kerr, "delta_2": delta_2, "A_eq": A_eq,
        },
        "s3_2048_deterministic": res_det,
        "s3_2048_300k_langevin_50trial_ensemble": ens_summary,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    el_d = res_det["energy_ledger"]
    print(f"\n[Deterministic 3D-Calibrated (2,048 cases)]")
    print(f"  Restored fidelity: min={res_det['restored_fid_min_pct']:.2f}%  mean={res_det['restored_fid_mean_pct']:.2f}%  "
          f"max={res_det['restored_fid_max_pct']:.2f}%  (>=95%: {res_det['frac_cases_ge_95_pct']:.1f}%)")
    print(f"  Phase cos^2      : min={res_det['phase_cos2_min_pct']:.2f}%  mean={res_det['phase_cos2_mean_pct']:.2f}%  RMS err={res_det['rms_phase_err_deg']:.2f} deg")
    print(f"  Copy bit fid     : min={res_det['copy_fid_min_pct']:.2f}%  mean={res_det['copy_fid_mean_pct']:.2f}%  max={res_det['copy_fid_max_pct']:.2f}%")
    print(f"  Accuracy / BER   : logical={res_det['logical_accuracy_cases_pct']:.2f}% ({res_det['cases_exact_count']}/2048) | BER={res_det['ber_all_bits']:.6f}")
    print(f"  Energy / cycle   : E_fl={el_d['E_fl_cycle_mean_zJ']:.1f} + E_sw={el_d['E_sw_cycle_mean_zJ']:.2f} + E_pump={el_d['E_pump_cycle_zJ']:.2f} "
          f"= {el_d['E_dyn_cycle_mean_zJ']:.1f} zJ ({el_d['E_dyn_cycle_mean_kTln2']:.2f} kTln2) | +on-chip bus {el_d['E_bus_onchip_cycle_zJ']:.1f} zJ -> {el_d['E_tot_onchip_cycle_mean_zJ']:.1f} zJ ({el_d['E_tot_onchip_cycle_mean_kTln2']:.2f} kTln2)")
    print(f"  Energy / CSWAP   : dyn={el_d['E_dyn_per_cswap_mean_zJ']:.2f} zJ ({el_d['E_dyn_per_cswap_mean_kTln2']:.2f} kTln2) | "
          f"incl. on-chip bus={el_d['E_tot_onchip_per_cswap_mean_zJ']:.2f} zJ ({el_d['E_tot_onchip_per_cswap_mean_kTln2']:.2f} kTln2; max {el_d['E_tot_onchip_per_cswap_max_kTln2']:.2f})")

    el_e = ens_summary["energy_ledger"]
    print(f"\n[300 K Thermal Langevin Ensemble (2,048 cases x {n_trials} trials = {ens_summary['total_s3_cycles']:,} S_3 cycles = {ens_summary['total_program_wire_bits'] + ens_summary['total_copy_bits']:,} bits)]")
    print(f"  Restored fidelity: min={ens_summary['restored_fid_min_pct']:.2f}%  mean={ens_summary['restored_fid_mean_pct']:.2f}%  "
          f"max={ens_summary['restored_fid_max_pct']:.2f}%  (>=95%: {ens_summary['frac_cases_ge_95_pct']:.1f}%)")
    print(f"  Phase cos^2      : min={ens_summary['phase_cos2_min_pct']:.2f}%  mean={ens_summary['phase_cos2_mean_pct']:.2f}%  "
          f"max={ens_summary['phase_cos2_max_pct']:.2f}%  RMS err={ens_summary['rms_phase_err_deg']:.2f} deg")
    print(f"  Copy bit fid     : min={ens_summary['copy_fid_min_pct']:.2f}%  mean={ens_summary['copy_fid_mean_pct']:.2f}%  max={ens_summary['copy_fid_max_pct']:.2f}%")
    print(f"  Accuracy / BER   : logical={ens_summary['logical_accuracy_pct']:.4f}% ({tot_exact:,}/{ens_summary['total_s3_cycles']:,}) | BER={ens_summary['ber_all_bits']:.6e}")
    print(f"  Energy / cycle   : dyn={el_e['E_dyn_cycle_mean_zJ']:.1f} zJ | incl. on-chip bus={el_e['E_tot_onchip_cycle_mean_zJ']:.1f} zJ ({el_e['E_tot_onchip_cycle_mean_kTln2']:.2f} kTln2)")
    print(f"  Energy / CSWAP   : dyn={el_e['E_dyn_per_cswap_mean_kTln2']:.2f} kTln2 | incl. on-chip bus={el_e['E_tot_onchip_per_cswap_mean_zJ']:.2f} zJ ({el_e['E_tot_onchip_per_cswap_mean_kTln2']:.2f} kTln2)")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
