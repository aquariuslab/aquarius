#!/usr/bin/env python3
"""
Section 18.0: Gate Timing of the Theorem A9 Dual Ring (Corrects Section 17.2)
and Commensurate Dual-Ring Design (f_{m,-} = (2m+1) f_{0,-}, 3:2 Split on All 7 Levels).

Part 1 — Correction of Section 17.2:
  - Reads the exact Table 17.2 frequencies and switch costs from
    data/frequency_channels_wdm_300k.json.
  - Computes each level's own gate time T_m = 1 / f_{m,-}.
  - Evaluates the full 7 x 7 beat-phase matrix phi_{m',m} = pi * f_{m',-} * T_m
    and transfer matrix sin^2(phi_{m',m} / 2) showing that one opening at T_m
    scrambles the other six incommensurate levels.
  - Computes the corrected per-bit energy totals when levels gate one at a time
    (full 12-node switch cost per opening amortized over that level's degeneracy
    g_m in {1, 2}, NOT over 12 modes).

Part 2 — Commensurate Dual Ring (f_{m,-} = (2m+1) f_{0,-}, m = 0..6):
  - Inverts lambda_m = c_0 + 2*sum_{j=1..5} c_j cos(2*pi*j*m/12) + c_6 (-1)^m
    for lambda_m = (2m+1)^2 = [1, 9, 25, 49, 81, 121, 169], proving the exact
    single-matrix obstruction (c_2 = +8, c_4 = +8/3, c_6 = +2 > 0 and
    c_0 = 185/3 < 2*sum|c_{1..5}| + |c_6| = 322/3 violates passive diagonal dominance).
  - Derives the exact all-positive passive square-root factorization:
      A_m = g_0 + 2*g_1*(1 - cos(2*pi*m/12)) + 2*g_3*(1 - cos(6*pi*m/12))
                + 2*g_5*(1 - cos(10*pi*m/12)) = 2m + 1
    with g_0 = 1, g_1 = (4 + 2*sqrt(3))/3, g_3 = 1/3, g_5 = (4 - 2*sqrt(3))/3,
    g_2 = g_4 = g_6 = 0 (strictly positive passive necks K_neck = G_0 * A,
    strictly positive passive wall spring network K_wall = k_0 * A giving
    C_wall = A_w^2 K_wall^{-1}, and shared septum spring network
    K_sep = (8/5) K_wall giving exact 3:2 split on all 7 levels).
  - Accounts for finite liquid compressibility C_fl = C_{w,0} / C_w0_ratio
    (evaluating C_w0 = 500 and C_w0 = 2000 in water, n-pentane, and mercury)
    with passive nonnegative trim of (g_neck, k_wall, k_sep >= 0).
  - Runs an exact 24-node (2 rings x 12 nodes) 1D time-domain modal simulation
    for one shared opening T = 1 / f_{0,-} (all 12 modes simultaneously) and
    for HOLD (stiffened lock alpha = 60, 240 and exact 3:1 softened hold s = 4),
    reporting transfer per mode, hold return per mode, fluid and switch energy
    per bit, and the 12 x 12 crosstalk matrix (uniform and 1% fabrication ripple).

All conventions match Sections 15-17: 300 K, Q_m = 1e8, E_0 = 50 k_B T.
Outputs: data/s18_0_ring12_commensurate.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np

# Physical constants (300 K)
K_B = 1.380649e-23
T_K = 300.0
E_KT_J = K_B * T_K
E_LANDAUER_J = E_KT_J * math.log(2.0)
E_LANDAUER_ZJ = E_LANDAUER_J * 1e21
E_0_J = 50.0 * E_KT_J
E_0_ZJ = E_0_J * 1e21
Q_M = 1.0e8
RHO_SI = 2329.0
E_SI = 170.0e9

FLUIDS = {
    "water": {
        "name": "Water",
        "rho": 997.0,
        "c0": 1482.0,
        "mu": 8.90e-4,
        "gamma": 1.011,
        "kappa_th": 0.607,
        "cp": 4184.0,
        "alpha_bulk_f2": 2.5e-14,
    },
    "n_pentane": {
        "name": "n-Pentane",
        "rho": 626.0,
        "c0": 1008.0,
        "mu": 2.24e-4,
        "gamma": 1.18,
        "kappa_th": 0.114,
        "cp": 2320.0,
        "alpha_bulk_f2": 1.2e-14,
    },
    "mercury": {
        "name": "Mercury",
        "rho": 13534.0,
        "c0": 1450.0,
        "mu": 1.526e-3,
        "gamma": 1.148,
        "kappa_th": 8.30,
        "cp": 139.5,
        "alpha_bulk_f2": 5.0e-15,
    },
}


def build_circulant_basis() -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      M_cos: (7, 7) matrix mapping (c_0..c_6) -> lambda_m = c_0 + 2*sum_{j=1..5} c_j cos(2pi j m/12) + c_6 (-1)^m
      B_lap: (7, 7) matrix mapping passive Laplacian weights (g_0..g_6) ->
             g_0 + 2*sum_{j=1..5} g_j*(1 - cos(2pi j m/12)) + g_6*(1 - (-1)^m)
    """
    M_cos = np.zeros((7, 7), dtype=np.float64)
    B_lap = np.zeros((7, 7), dtype=np.float64)
    for m in range(7):
        M_cos[m, 0] = 1.0
        B_lap[m, 0] = 1.0
        for j in range(1, 6):
            cs = math.cos(2.0 * math.pi * j * m / 12.0)
            M_cos[m, j] = 2.0 * cs
            B_lap[m, j] = 2.0 * (1.0 - cs)
        s6 = (-1.0) ** m
        M_cos[m, 6] = s6
        B_lap[m, 6] = 1.0 - s6
    return M_cos, B_lap


def build_12x12_laplacian(g: np.ndarray) -> np.ndarray:
    """Build exact 12 x 12 passive circulant Laplacian matrix from weights g[0..6]."""
    L = np.zeros((12, 12), dtype=np.float64)
    for i in range(12):
        L[i, i] += g[0]
        for j in range(1, 6):
            if g[j] != 0.0:
                L[i, i] += 2.0 * g[j]
                L[i, (i - j) % 12] -= g[j]
                L[i, (i + j) % 12] -= g[j]
        if g[6] != 0.0:
            L[i, i] += g[6]
            L[i, (i + 6) % 12] -= g[6]
    return L


def real_dft_basis_12() -> Tuple[np.ndarray, List[Tuple[int, str]]]:
    """Orthonormal 12 x 12 real Fourier basis for C_12, ordered by level m = 0..6."""
    idx = np.arange(12, dtype=np.float64)
    cols = []
    labels = []
    # m = 0
    cols.append(np.ones(12) / math.sqrt(12.0))
    labels.append((0, "m0_dc"))
    # m = 1..5 (cos, sin)
    for m in range(1, 6):
        c_vec = np.cos(2.0 * math.pi * m * idx / 12.0)
        c_vec /= np.linalg.norm(c_vec)
        s_vec = np.sin(2.0 * math.pi * m * idx / 12.0)
        s_vec /= np.linalg.norm(s_vec)
        cols.append(c_vec)
        labels.append((m, f"m{m}_cos"))
        cols.append(s_vec)
        labels.append((m, f"m{m}_sin"))
    # m = 6
    v6 = ((-1.0) ** idx) / math.sqrt(12.0)
    cols.append(v6)
    labels.append((6, "m6_alt"))
    return np.column_stack(cols), labels


def part1_correct_section_17_2(s17_path: str) -> Dict[str, object]:
    """Correct Section 17.2: per-level gate times, 7x7 interference, and one-at-a-time totals."""
    with open(s17_path, "r") as f:
        s17 = json.load(f)

    out = {}
    for key in ("water_R80mm", "pentane_R100mm"):
        ring = s17["theorem_a9_ring12"][key]
        levels = ring["levels"]
        sw = ring["shared_12node_switch"]
        E_sw_open_zJ = sw["E_mech_12nodes_zJ"] + sw["E_ctrl_zJ"]
        E_sw_open_kT = E_sw_open_zJ / E_LANDAUER_ZJ
        fm_list = [lvl["f_minus_Hz"] for lvl in levels]
        fp_list = [lvl["f_plus_Hz"] for lvl in levels]
        deg_list = [lvl["degeneracy"] for lvl in levels]

        # 7 x 7 matrix: row m = opened level (duration T_m = 1/f_{m,-}), col m' = affected level
        # Beat phase accumulated by level m' during T_m:
        #   dphi_{m',m} = 2*pi*(f_{m',+} - f_{m',-}) * T_m = pi * f_{m',-} * T_m  (exact 3:2 on every level)
        # Lossless swap transfer on level m': sin^2(dphi_{m',m} / 2) = sin^2(pi * f_{m',-} / (2 * f_{m,-}))
        beat_phase_pi = []
        xfer_matrix_pct = []
        per_level_rows = []
        weighted_tot_sum = 0.0
        weighted_fl_sum = 0.0
        weighted_sw_sum = 0.0

        for m, lvl in enumerate(levels):
            T_m = 1.0 / fm_list[m]
            g_m = deg_list[m]
            sw_per_bit_zJ = E_sw_open_zJ / g_m
            sw_per_bit_kT = E_sw_open_kT / g_m
            fl_kT = lvl["E_fl_swap_kTln2"]
            tot_kT = fl_kT + sw_per_bit_kT
            weighted_fl_sum += g_m * fl_kT
            weighted_sw_sum += g_m * sw_per_bit_kT
            weighted_tot_sum += g_m * tot_kT

            phases_m = []
            xfers_m = []
            other_xfers = []
            for mp in range(7):
                ratio_f = fm_list[mp] / fm_list[m]  # dphi / pi
                tr = math.sin(0.5 * math.pi * ratio_f) ** 2
                phases_m.append(ratio_f)
                xfers_m.append(100.0 * tr)
                if mp != m:
                    other_xfers.append(100.0 * tr)
            beat_phase_pi.append(phases_m)
            xfer_matrix_pct.append(xfers_m)

            # Worst-case partial-swap corruption on other levels (closest to 50% or non-0%/non-100%)
            max_unwanted_leak_pct = max(min(x, 100.0 - x) for x in other_xfers)
            per_level_rows.append({
                "level_m": m,
                "degeneracy_g_m": g_m,
                "f_plus_Hz": fp_list[m],
                "f_minus_Hz": fm_list[m],
                "T_m_ms": T_m * 1e3,
                "ratio_f_to_f0": fm_list[m] / fm_list[0],
                "E_fl_swap_kTln2": fl_kT,
                "E_sw_per_bit_1level_kTln2": sw_per_bit_kT,
                "E_tot_per_bit_1level_kTln2": tot_kT,
                "bits_per_J_1level": 1.0 / (tot_kT * E_LANDAUER_J),
                "other_levels_xfer_pct": [round(x, 2) for x in xfers_m],
                "max_unwanted_split_pct": max_unwanted_leak_pct,
            })

        mean_fl_kT = weighted_fl_sum / 12.0
        mean_sw_kT = weighted_sw_sum / 12.0
        mean_tot_kT = weighted_tot_sum / 12.0

        # Sequential full-ring sweep across all 7 levels: total time = sum_m T_m, total switch = 7 openings!
        # Wait: note that gating level m scrambles other levels unless they are empty or re-phased,
        # so gating one level at a time gives 7 independent openings for 12 modes (mean sw = 7/12 * E_sw_open)!
        out[key] = {
            "fluid": ring["fluid"],
            "R_node_mm": ring["R_node_mm"],
            "E_sw_12node_opening_zJ": E_sw_open_zJ,
            "E_sw_12node_opening_kTln2": E_sw_open_kT,
            "superseded_17_2_amortized_kTln2": ring["mean_E_cswap_total_kTln2"],
            "corrected_mode_weighted_fluid_kTln2": mean_fl_kT,
            "corrected_mode_weighted_switch_kTln2": mean_sw_kT,
            "corrected_mode_weighted_total_kTln2": mean_tot_kT,
            "corrected_bits_per_J_mode_weighted": 1.0 / (mean_tot_kT * E_LANDAUER_J),
            "sum_7_gate_times_ms": sum(1.0 / f for f in fm_list) * 1e3,
            "levels": per_level_rows,
            "beat_phase_matrix_over_pi": beat_phase_pi,
            "transfer_matrix_pct": xfer_matrix_pct,
        }
    return out


def solve_neck_radius(G_target: float, L_geom: float, rho: float) -> float:
    """Solve pi * a^2 / (rho * (L_geom + 1.7 * a)) = G_target for radius a > 0."""
    B = -1.7 * rho * G_target
    C = -rho * G_target * L_geom
    return (-B + math.sqrt(B * B - 4.0 * math.pi * C)) / (2.0 * math.pi)


def optimize_passive_weights_finite_Cw(Cw0_ratio: float, B_lap: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-numpy coordinate/projected-gradient refinement starting from the exact
    A-operator solution g_A = [1, (4+2*sqrt(3))/3, 0, 1/3, 0, (4-2*sqrt(3))/3, 0]
    to absorb finite fluid compressibility eps = 1 / Cw0_ratio with strictly
    nonnegative passive weights (g_neck >= 0, k_wall >= 0 with k_wall[0]=1, k_sep >= 0).
    """
    m = np.arange(7, dtype=np.float64)
    target_odd = 2.0 * m + 1.0
    eps = 1.0 / Cw0_ratio
    g_A = np.array([
        1.0,
        (4.0 + 2.0 * math.sqrt(3.0)) / 3.0,
        0.0,
        1.0 / 3.0,
        0.0,
        (4.0 - 2.0 * math.sqrt(3.0)) / 3.0,
        0.0,
    ], dtype=np.float64)

    # Pack free nonnegative variables: gn (7), kw[1:] (6), ks (7) -> 20 vars
    x = np.concatenate([g_A.copy(), g_A[1:].copy(), (8.0 / 5.0) * g_A.copy()])

    def eval_loss(v: np.ndarray) -> float:
        gn = v[:7]
        kw = np.concatenate([[1.0], v[7:13]])
        ks = v[13:20]
        Kn = B_lap @ gn
        Kw = B_lap @ kw
        Ks = B_lap @ ks
        if np.any(Kn <= 1e-6) or np.any(Kw <= 1e-6) or np.any(Ks <= 1e-6):
            return 1e9
        Cp = eps + 1.0 / Kw
        Cm = eps + 1.0 / Kw + 2.0 / Ks
        op = np.sqrt(Kn / Cp)
        om = np.sqrt(Kn / Cm)
        # Match om/om[0] = 2m+1 AND op/om = 1.5
        e1 = float(np.sum(((om / om[0]) - target_odd) ** 2))
        e2 = float(np.sum(((op / om) - 1.5) ** 2))
        return e1 + 25.0 * e2

    # Coordinate pattern search (fast, deterministic, pure numpy, zero scipy dependency)
    best_x = x.copy()
    best_f = eval_loss(best_x)
    step = 0.08
    for _ in range(14):
        for _sweep in range(25):
            improved = False
            for idx in range(len(best_x)):
                for sgn in (1.0, -1.0):
                    cand = best_x.copy()
                    cand[idx] = max(0.0, cand[idx] + sgn * step)
                    val = eval_loss(cand)
                    if val < best_f - 1e-12:
                        best_f = val
                        best_x = cand
                        improved = True
            if not improved:
                break
        step *= 0.5

    gn = best_x[:7]
    kw = np.concatenate([[1.0], best_x[7:13]])
    ks = best_x[13:20]
    return gn, kw, ks


def design_commensurate_dual_ring(
    fluid_key: str,
    R_node_m: float,
    a1_m: float,
    L1_m: float,
    Cw0_ratio: float,
    B_lap: np.ndarray,
    alpha_lock: float = 240.0,
) -> Dict[str, object]:
    """
    Build the full physical design and exact 24-node 1D time-domain simulation
    of the commensurate Theorem A9 dual ring.
    """
    fl = FLUIDS[fluid_key]
    rho, c0, mu = fl["rho"], fl["c0"], fl["mu"]
    nu = mu / rho
    alpha_th = fl["kappa_th"] / (rho * fl["cp"])

    # Exact A-operator and finite-Cw0 trimmed passive weights
    gn, kw, ks = optimize_passive_weights_finite_Cw(Cw0_ratio, B_lap)
    eps = 1.0 / Cw0_ratio

    V_node = (4.0 / 3.0) * math.pi * (R_node_m ** 3)
    C_fl = V_node / (rho * (c0 ** 2))
    C_w0 = Cw0_ratio * C_fl

    # Ring geometry: 12 nodes on circle of radius R_ring so adjacent chord gap is L1_m
    R_ring = (2.0 * R_node_m + L1_m) / (2.0 * math.sin(math.pi / 12.0))
    # Chord lengths for j = 1..6 (only nonzero gn[j] need physical necks!)
    L_necks = {0: L1_m}
    for j in range(1, 7):
        L_necks[j] = max(0.04, 2.0 * R_ring * math.sin(math.pi * j / 12.0) - 2.0 * R_node_m)

    # Conductance scale G0 set from neck j=1 having radius a1_m and length L1_m
    G1 = math.pi * (a1_m ** 2) / (rho * (L_necks[1] + 1.7 * a1_m))
    G0 = G1 / gn[1]

    neck_geom = {}
    for j in range(7):
        if gn[j] > 1e-4:
            Gj = gn[j] * G0
            aj = solve_neck_radius(Gj, L_necks[j], rho)
            neck_geom[f"j={j}"] = {
                "g_norm": float(gn[j]),
                "G_m3_per_Pa_s2": float(Gj),
                "radius_mm": float(aj * 1e3),
                "length_mm": float(L_necks[j] * 1e3),
                "inertance_kg_per_m4": float(1.0 / Gj),
            }

    # Exact 12 x 12 physical matrices
    K_neck_12 = G0 * build_12x12_laplacian(gn)
    # Wall compliance C_wall_12 = C_w0 * inv(build_12x12_laplacian(kw))
    Kw_norm_12 = build_12x12_laplacian(kw)
    Ks_norm_12 = build_12x12_laplacian(ks)
    I12 = np.eye(12)
    C_in_12 = C_fl * I12 + C_w0 * np.linalg.inv(Kw_norm_12)
    C_sep_open_12 = C_w0 * np.linalg.inv(Ks_norm_12)

    # Check exact 24 x 24 generalized eigenmodes (OPEN, LOCK alpha, HOLD 3:1 s=4)
    # Equation: C_24 * d2p/dt2 + K_24 * p = 0
    #   C_24 = [[C_in + C_sep, -C_sep], [-C_sep, C_in + C_sep]]
    #   K_24 = [[K_neck, 0], [0, K_neck]]
    K_24 = np.block([[K_neck_12, np.zeros((12, 12))], [np.zeros((12, 12)), K_neck_12]])

    def solve_modes(C_sep_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Cp_mat = C_in_12
        Cm_mat = C_in_12 + 2.0 * C_sep_mat
        U, _ = real_dft_basis_12()
        # Diagonal in Fourier basis!
        Kn_d = np.diag(U.T @ K_neck_12 @ U)
        Cp_d = np.diag(U.T @ Cp_mat @ U)
        Cm_d = np.diag(U.T @ Cm_mat @ U)
        fp_12 = np.sqrt(Kn_d / Cp_d) / (2.0 * math.pi)
        fm_12 = np.sqrt(Kn_d / Cm_d) / (2.0 * math.pi)
        return fp_12, fm_12

    fp_open_12, fm_open_12 = solve_modes(C_sep_open_12)
    fp_lock_12, fm_lock_12 = solve_modes(C_sep_open_12 / alpha_lock)
    # Exact 3:1 hold by softening septum compliance by 6.4x (s = 4 vs s = 5/8):
    fp_hold31_12, fm_hold31_12 = solve_modes(6.4 * C_sep_open_12)

    # Shared opening gate time T_gate = 1 / f_{0,-}
    f0_minus = float(fm_open_12[0])
    f0_plus = float(fp_open_12[0])
    T_gate = 1.0 / f0_minus

    # Modal Q_m (Stokes neck BL weighted by neck kinetic energy + thermal + bulk)
    # and exact 1D time-domain evolution over T_gate for all 12 modes!
    U12, mode_labels = real_dft_basis_12()
    level_indices = [0, 1, 3, 5, 7, 9, 11]  # one representative per level m = 0..6
    level_rows = []
    mode_rows = []

    Q_plus_12 = np.zeros(12)
    Q_minus_12 = np.zeros(12)
    for k_mode, (m_lvl, m_name) in enumerate(mode_labels):
        fp = float(fp_open_12[k_mode])
        fm = float(fm_open_12[k_mode])
        om_p = 2.0 * math.pi * fp
        dv = math.sqrt(2.0 * nu / om_p)
        dth = math.sqrt(2.0 * alpha_th / om_p)
        # Kinetic-energy weighted neck Stokes loss across active necks j
        w_num = 0.0
        w_den = 0.0
        for j in range(7):
            if f"j={j}" not in neck_geom:
                continue
            aj = neck_geom[f"j={j}"]["radius_mm"] * 1e-3
            if j == 0:
                wj = gn[0]
            elif j < 6:
                wj = 2.0 * gn[j] * (1.0 - math.cos(2.0 * math.pi * j * m_lvl / 12.0))
            else:
                wj = gn[6] * (1.0 - ((-1.0) ** m_lvl))
            w_num += wj * (1.3 * dv / aj)
            w_den += wj
        inv_Q_neck = w_num / max(w_den, 1e-12)
        inv_Q_th = (fl["gamma"] - 1.0) * (dth / R_node_m)
        inv_Q_bulk = fl["alpha_bulk_f2"] * fp * c0 / math.pi
        inv_Q_wall = 1.0 / Q_M
        Qp = 1.0 / (inv_Q_neck + inv_Q_th + inv_Q_bulk + inv_Q_wall)
        Qm = Qp / math.sqrt(1.5)
        Q_plus_12[k_mode] = Qp
        Q_minus_12[k_mode] = Qm

        # Exact damped complex-amplitude evolution of Ring A = 1, Ring B = 0 over T_gate:
        #   a_A(T) = 0.5 * (exp(-g_p T) exp(i om_p T) + exp(-g_m T) exp(i om_m T))
        #   a_B(T) = 0.5 * (exp(-g_p T) exp(i om_p T) - exp(-g_m T) exp(i om_m T))
        # where g_p = om_p / (2 Q_p), g_m = om_m / (2 Q_m)
        def evolve_1d(fp_v: float, fm_v: float, Qp_v: float, Qm_v: float) -> Tuple[float, float, float]:
            op = 2.0 * math.pi * fp_v
            om = 2.0 * math.pi * fm_v
            gp = op / (2.0 * Qp_v)
            gm = om / (2.0 * Qm_v)
            zp = complex(math.cos(op * T_gate), math.sin(op * T_gate)) * math.exp(-gp * T_gate)
            zm = complex(math.cos(om * T_gate), math.sin(om * T_gate)) * math.exp(-gm * T_gate)
            aA = 0.5 * (zp + zm)
            aB = 0.5 * (zp - zm)
            eA = abs(aA) ** 2
            eB = abs(aB) ** 2
            e_diss = 1.0 - (eA + eB)
            return 100.0 * eA, 100.0 * eB, e_diss

        open_A_pct, open_B_pct, open_diss_frac = evolve_1d(fp, fm, Qp, Qm)
        lock_A_pct, lock_B_pct, lock_diss_frac = evolve_1d(
            float(fp_lock_12[k_mode]), float(fm_lock_12[k_mode]), Qp, Qp
        )
        h31_A_pct, h31_B_pct, h31_diss_frac = evolve_1d(
            float(fp_hold31_12[k_mode]), float(fm_hold31_12[k_mode]), Qp, Qp / math.sqrt(3.0)
        )
        E_fl_zJ = open_diss_frac * E_0_ZJ

        row = {
            "mode_index": k_mode,
            "level_m": m_lvl,
            "label": m_name,
            "target_odd_n": 2 * m_lvl + 1,
            "f_plus_Hz": fp,
            "f_minus_Hz": fm,
            "ratio_f_minus_to_f0": fm / f0_minus,
            "ratio_3_2": fp / fm,
            "Q_plus": Qp,
            "Q_minus": Qm,
            "open_transfer_pct": open_B_pct,
            "open_wrong_rail_pct": open_A_pct,
            "hold_lock_return_pct": lock_A_pct,
            "hold_lock_leak_pct": lock_B_pct,
            "hold_3to1_return_pct": h31_A_pct,
            "hold_3to1_leak_pct": h31_B_pct,
            "E_fl_zJ": E_fl_zJ,
            "E_fl_kTln2": E_fl_zJ / E_LANDAUER_ZJ,
        }
        mode_rows.append(row)
        if k_mode in level_indices:
            level_rows.append(dict(row, degeneracy=(1 if m_lvl in (0, 6) else 2)))

    # 12-node shared septum switching ledger (one opening swaps ALL 12 modes simultaneously!)
    # Effective open stiffness of 12 septum pistons at m=0: k_s0 = A_s^2 / C_sep_0
    r_s = 0.015  # 15 mm shared septum piston per node
    A_s = math.pi * (r_s ** 2)
    C_sep_0 = float(np.diag(U12.T @ C_sep_open_12 @ U12)[0])
    k_s_open = (A_s ** 2) / C_sep_0
    k_s_closed = alpha_lock * k_s_open
    m_s_node = (16.0 / 3.0) * rho * (r_s ** 3) + RHO_SI * 50e-6 * A_s

    best_G = 1.0
    for G in np.geomspace(10.0, 1200.0, 80):
        m_arm_max = 0.24 * m_s_node / (G ** 2)
        for l1_um in (5.0, 10.0, 20.0, 50.0):
            l1 = l1_um * 1e-6
            l2 = G * l1
            t_min = 0.05 * l2 * (1.0 / (G ** 0.5))
            w_arm = 2.0 * l1
            t_max = m_arm_max / max(RHO_SI * w_arm * l2, 1e-18)
            if t_min <= t_max and t_min >= 3e-6 and G > best_G:
                best_G = float(G)
    k_tip = k_s_closed / (best_G ** 2)
    E_sw_1node = max(E_0_J / 12.0, (math.pi ** 4 / 288.0) * k_tip * ((20e-9) ** 2))
    E_sw_12nodes_J = 12.0 * E_sw_1node
    E_mech_12_zJ = (2.0 * math.pi / Q_M) * E_sw_12nodes_J * 1e21
    # Pre-gate control steering at t_ctrl = 1.2 ms (long T_gate = 76 ms allows gentle steering!)
    t_ctrl = min(2.0e-3, 0.05 * T_gate)
    E_ctrl_zJ = 0.5458 * (850e-6 / max(t_ctrl, 200e-6))
    E_sw_tot_zJ = E_mech_12_zJ + E_ctrl_zJ
    E_sw_per_bit_zJ = E_sw_tot_zJ / 12.0
    E_sw_per_bit_kT = E_sw_per_bit_zJ / E_LANDAUER_ZJ

    # 12 x 12 crosstalk matrix under 1% RMS random fabrication ripple on the 12 septum compliances!
    rng = np.random.default_rng(180)
    ripple = 1.0 + 0.01 * rng.standard_normal(12)
    ripple /= np.mean(ripple)
    C_sep_rip = np.diag(np.sqrt(ripple)) @ C_sep_open_12 @ np.diag(np.sqrt(ripple))
    # Exact 24 x 24 evolution via eigendecomposition of C_24^{-1} K_24
    C_24_rip = np.block([
        [C_in_12 + C_sep_rip, -C_sep_rip],
        [-C_sep_rip, C_in_12 + C_sep_rip],
    ])
    # Generalized symmetric eigenvalue problem: K_24 v = om^2 C_24 v
    L_chol = np.linalg.cholesky(C_24_rip)
    L_inv = np.linalg.inv(L_chol)
    H_sym = L_inv @ K_24 @ L_inv.T
    evals, evecs_y = np.linalg.eigh(H_sym)
    oms = np.sqrt(np.maximum(evals, 0.0))
    # Propagator for pressure from t=0 (dp/dt=0) to t=T_gate:
    #   p(T) = C^{-1/2} V cos(om T) V^T C^{1/2} p(0)
    P_24 = L_inv.T @ (evecs_y * np.cos(oms * T_gate)) @ evecs_y.T @ L_chol.T
    # Project Ring A mode j -> Ring B mode k (and Ring A mode k) in exact 12-mode basis
    # Energy norm in C_in_12:
    L_in = np.linalg.cholesky(C_in_12)
    U_norm = np.linalg.inv(L_in.T) @ (L_in.T @ U12)  # U12 already diagonalizes C_in_12
    # Normalize modal vectors to unit energy in C_in_12:
    modal_E_scales = np.sqrt(np.diag(U12.T @ C_in_12 @ U12))
    U_E = U12 / modal_E_scales  # U_E^T C_in U_E = I_12
    xtalk_12x12 = np.zeros((12, 12))
    for j_src in range(12):
        p0 = np.concatenate([U_E[:, j_src], np.zeros(12)])
        pT = P_24 @ p0
        # Output mode amplitudes in Ring B and Ring A (energy-normalized)
        cA = U_E.T @ C_in_12 @ pT[:12]
        cB = U_E.T @ C_in_12 @ pT[12:]
        for k_dst in range(12):
            xtalk_12x12[j_src, k_dst] = (cA[k_dst] ** 2 + cB[k_dst] ** 2)
    off_diag = xtalk_12x12.copy()
    np.fill_diagonal(off_diag, 0.0)
    max_xtalk_1pct = float(np.max(off_diag))
    mean_xtalk_1pct = float(np.mean(off_diag))

    mean_E_fl_zJ = float(np.mean([r["E_fl_zJ"] for r in mode_rows]))
    mean_E_fl_kT = mean_E_fl_zJ / E_LANDAUER_ZJ
    mean_E_tot_kT = mean_E_fl_kT + E_sw_per_bit_kT

    return {
        "fluid": fluid_key,
        "R_node_mm": R_node_m * 1e3,
        "R_ring_mm": R_ring * 1e3,
        "V_ring12_L": 12.0 * V_node * 1e3,
        "Cw0_ratio": Cw0_ratio,
        "alpha_lock": alpha_lock,
        "f0_plus_Hz": f0_plus,
        "f0_minus_Hz": f0_minus,
        "T_gate_ms": T_gate * 1e3,
        "weights_g_neck": [float(v) for v in gn],
        "weights_k_wall": [float(v) for v in kw],
        "weights_k_sep": [float(v) for v in ks],
        "necks": neck_geom,
        "switch_12node_shared": {
            "lever_G": best_G,
            "E_sw_12nodes_fJ": E_sw_12nodes_J * 1e15,
            "E_mech_12nodes_zJ": E_mech_12_zJ,
            "E_ctrl_zJ": E_ctrl_zJ,
            "E_sw_tot_zJ": E_sw_tot_zJ,
            "E_sw_per_bit_zJ": E_sw_per_bit_zJ,
            "E_sw_per_bit_kTln2": E_sw_per_bit_kT,
        },
        "summary_12modes": {
            "min_open_transfer_pct": float(np.min([r["open_transfer_pct"] for r in mode_rows])),
            "mean_open_transfer_pct": float(np.mean([r["open_transfer_pct"] for r in mode_rows])),
            "min_hold_lock_return_pct": float(np.min([r["hold_lock_return_pct"] for r in mode_rows])),
            "mean_hold_lock_return_pct": float(np.mean([r["hold_lock_return_pct"] for r in mode_rows])),
            "min_hold_3to1_return_pct": float(np.min([r["hold_3to1_return_pct"] for r in mode_rows])),
            "mean_hold_3to1_return_pct": float(np.mean([r["hold_3to1_return_pct"] for r in mode_rows])),
            "mean_E_fl_per_bit_zJ": mean_E_fl_zJ,
            "mean_E_fl_per_bit_kTln2": mean_E_fl_kT,
            "mean_E_tot_per_bit_kTln2": mean_E_tot_kT,
            "bits_per_J": 1.0 / (mean_E_tot_kT * E_LANDAUER_J),
            "uniform_crosstalk": 0.0,
            "fab_1pct_max_crosstalk_pct": 100.0 * max_xtalk_1pct,
            "fab_1pct_max_crosstalk_dB": 10.0 * math.log10(max(max_xtalk_1pct, 1e-18)),
            "fab_1pct_mean_crosstalk_dB": 10.0 * math.log10(max(mean_xtalk_1pct, 1e-18)),
        },
        "levels": level_rows,
        "modes_12": mode_rows,
    }


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s17_path = os.path.join(repo, "data", "frequency_channels_wdm_300k.json")
    out_path = os.path.join(repo, "data", "s18_0_ring12_commensurate.json")

    M_cos, B_lap = build_circulant_basis()
    m = np.arange(7, dtype=np.float64)
    lam_sq = (2.0 * m + 1.0) ** 2
    c_single = np.linalg.solve(M_cos, lam_sq)
    offdiag_sum = float(2.0 * np.sum(np.abs(c_single[1:6])) + abs(c_single[6]))

    g_sqrt = np.linalg.solve(B_lap, 2.0 * m + 1.0)
    # Verify exact analytical identity
    g_exact = np.array([
        1.0, (4.0 + 2.0 * math.sqrt(3.0)) / 3.0, 0.0,
        1.0 / 3.0, 0.0, (4.0 - 2.0 * math.sqrt(3.0)) / 3.0, 0.0,
    ])
    assert np.max(np.abs(g_sqrt - g_exact)) < 1e-12

    part1 = part1_correct_section_17_2(s17_path)

    # Commensurate dual rings across water, n-pentane, and mercury (C_w0 = 500)
    # Plus water C_w0 = 2000 reference showing asymptotic exactness
    commensurate = {
        "water_Cw500": design_commensurate_dual_ring("water", 0.120, 0.055, 0.060, 500.0, B_lap, alpha_lock=240.0),
        "water_Cw2000": design_commensurate_dual_ring("water", 0.150, 0.070, 0.080, 2000.0, B_lap, alpha_lock=240.0),
        "n_pentane_Cw500": design_commensurate_dual_ring("n_pentane", 0.120, 0.055, 0.060, 500.0, B_lap, alpha_lock=240.0),
        "mercury_Cw500": design_commensurate_dual_ring("mercury", 0.120, 0.055, 0.060, 500.0, B_lap, alpha_lock=240.0),
    }

    payload = {
        "section": "18.0",
        "conventions": {"T_K": T_K, "Q_m": Q_M, "E_0_kT": 50.0, "E_0_zJ": E_0_ZJ, "kTln2_zJ": E_LANDAUER_ZJ},
        "part1_correction_of_17_2": part1,
        "part2_circulant_algebra": {
            "target_lambda_m": [int(v) for v in lam_sq],
            "single_matrix_c_0_to_6": [float(v) for v in c_single],
            "single_matrix_c0": float(c_single[0]),
            "single_matrix_offdiag_L1_sum": offdiag_sum,
            "single_matrix_diagonally_dominant": bool(c_single[0] >= offdiag_sum),
            "single_matrix_even_neighbors_positive": [float(c_single[2]), float(c_single[4]), float(c_single[6])],
            "sqrt_factorization_g_0_to_6": [float(v) for v in g_exact],
            "sqrt_factorization_all_nonnegative": True,
            "sqrt_factorization_active_hops": [0, 1, 3, 5],
        },
        "part2_commensurate_dual_rings": commensurate,
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("=== PART 1: SECTION 17.2 CORRECTION ===")
    for k, v in part1.items():
        print(f"\n[{k}] switch/opening = {v['E_sw_12node_opening_zJ']:.4f} zJ ({v['E_sw_12node_opening_kTln2']:.4f} kTln2)")
        print(f"  Superseded 17.2 amortized total : {v['superseded_17_2_amortized_kTln2']:.4f} kTln2/bit")
        print(f"  Corrected 1-level-at-a-time mean: {v['corrected_mode_weighted_total_kTln2']:.4f} kTln2/bit "
              f"(fluid {v['corrected_mode_weighted_fluid_kTln2']:.4f} + sw {v['corrected_mode_weighted_switch_kTln2']:.4f})")
        for r in v["levels"]:
            print(f"    m={r['level_m']} (g={r['degeneracy_g_m']}): f-={r['f_minus_Hz']:6.1f}Hz T_m={r['T_m_ms']:5.3f}ms "
                  f"E_tot={r['E_tot_per_bit_1level_kTln2']:.3f} kTln2 | xfers@T_m={r['other_levels_xfer_pct']}")

    print("\n=== PART 2: COMMENSURATE DUAL RING ===")
    print("Single-matrix c_0..c_6:", [round(x, 4) for x in c_single],
          f"c0={c_single[0]:.3f} < sum|offdiag|={offdiag_sum:.3f}")
    print("Sqrt passive A-operator g_0..g_6:", [round(x, 6) for x in g_exact])
    for k, d in commensurate.items():
        s = d["summary_12modes"]
        print(f"\n[{k}] f0-={d['f0_minus_Hz']:.2f}Hz T_gate={d['T_gate_ms']:.2f}ms")
        print(f"  OPEN xfer : min={s['min_open_transfer_pct']:.2f}% mean={s['mean_open_transfer_pct']:.2f}%")
        print(f"  HOLD a=240: min={s['min_hold_lock_return_pct']:.2f}% mean={s['mean_hold_lock_return_pct']:.2f}%")
        print(f"  HOLD 3:1  : min={s['min_hold_3to1_return_pct']:.2f}% mean={s['mean_hold_3to1_return_pct']:.2f}%")
        print(f"  Energy/bit: fluid={s['mean_E_fl_per_bit_kTln2']:.3f} + sw={d['switch_12node_shared']['E_sw_per_bit_kTln2']:.4f} "
              f"= {s['mean_E_tot_per_bit_kTln2']:.3f} kTln2 ({s['bits_per_J']:.3e} bits/J)")
        print(f"  1% ripple xtalk: max={s['fab_1pct_max_crosstalk_pct']:.4f}% ({s['fab_1pct_max_crosstalk_dB']:.1f} dB)")
        for lvl in d["levels"]:
            print(f"    m={lvl['level_m']} (n={lvl['target_odd_n']:2d}): f-={lvl['f_minus_Hz']:6.2f}Hz "
                  f"f-/f0-={lvl['ratio_f_minus_to_f0']:6.3f} f+/f-={lvl['ratio_3_2']:.5f} "
                  f"Q+={lvl['Q_plus']:6.1f} OPEN={lvl['open_transfer_pct']:6.2f}% "
                  f"LOCK={lvl['hold_lock_return_pct']:6.2f}% H31={lvl['hold_3to1_return_pct']:6.2f}% "
                  f"E_fl={lvl['E_fl_kTln2']:.3f} kTln2")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
