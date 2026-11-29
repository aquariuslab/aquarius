#!/usr/bin/env python3
"""
Section 18.1: Exact Hold at 3:1 (Softening the Shared Septum to s = 4).

Evaluates the 5-channel water waveguide of Section 17.3 (L = 1.2 m, a = 55 mm,
C_w = 4.0, odd harmonics n = 1, 3, 5, 7, 9) when HOLD is realized by softening
the shared septum from s = c_s / c_eff = 5/8 (OPEN, 3:2 split) to s = 4 (HOLD,
3:1 split) instead of stiffening it by alpha = 60.

Computes:
  1. Exact 1D dispersionless wave phases and hold return on n = 1, 3, 5, 7, 9
     (comparing stiffened lock alpha = 60, 240 vs. exact 3:1 softened hold s = 4),
     including Stokes + thermal + bulk dissipation over T_gate = 1 / f_{1,-}.
  2. Sensitivity to a 1% error in s at s = 4 (dr/ds = -1/27) vs. s = 5/8
     (dr/ds = -8/27): exact frequency ratio shift dr, beat phase error dphi_n,
     and worst-case transfer/hold-leakage error sin^2(dphi_n / 2) on n = 1..9.
  3. Full switching-energy ledger for the 6.4x compliance change (k_open / k_hold
     = 4 / (5/8) = 6.4) using the Section 15.6 pre-buckled crystalline silicon
     clamped-clamped flexure ribbon as the septum spring across the 16 distributed
     monolithic silicon levers (Q_m = 1e8 and Q_m = 1e6, plus control steering
     energy, static preload, axial stroke, and internal friction).

Conventions: 300 K, Q_m = 1e8, E_0 = 50 k_B T = 207.097 zJ, k_B T ln 2 = 2.871 zJ.
Outputs: data/s18_1_exact_hold_3to1.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import numpy as np

K_B = 1.380649e-23
T_K = 300.0
E_KT_J = K_B * T_K
E_LANDAUER_J = E_KT_J * math.log(2.0)
E_LANDAUER_ZJ = E_LANDAUER_J * 1e21
E_0_J = 50.0 * E_KT_J
E_0_ZJ = E_0_J * 1e21
Q_M = 1.0e8
E_SI = 169.0e9
RHO_SI = 2329.0

# Water properties (matching Section 17)
RHO_W = 997.0
C0_W = 1482.0
MU_W = 8.90e-4
NU_W = MU_W / RHO_W
GAMMA_W = 1.011
KAPPA_W = 0.607
CP_W = 4184.0
ALPHA_TH_W = KAPPA_W / (RHO_W * CP_W)
ALPHA_BULK_F2_W = 2.5e-14


def waveguide_mode_Q(freq_Hz: float, a_m: float, L_m: float, wall_eta: float) -> float:
    om = 2.0 * math.pi * freq_Hz
    dv = math.sqrt(2.0 * NU_W / om)
    dth = math.sqrt(2.0 * ALPHA_TH_W / om)
    inv_Q_visc = (dv / a_m) * (1.0 + a_m / L_m)
    inv_Q_th = (GAMMA_W - 1.0) * (dth / a_m) * (1.0 + a_m / L_m)
    inv_Q_bulk = ALPHA_BULK_F2_W * freq_Hz * C0_W / math.pi
    return 1.0 / (inv_Q_visc + inv_Q_th + inv_Q_bulk + wall_eta)


def speed_ratio(s: float) -> float:
    return 1.0 / math.sqrt(1.0 + 2.0 * s)


def dr_ds(s: float) -> float:
    return -((1.0 + 2.0 * s) ** (-1.5))


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(repo, "data", "s18_1_exact_hold_3to1.json")

    # Section 17.3 5-channel water waveguide geometry
    L_m = 1.200
    a_m = 0.055
    C_w = 4.0
    c_plus = C0_W / math.sqrt(C_w)   # 741.0 m/s
    s_open = 5.0 / 8.0               # 0.625 -> r = 2/3 (3:2 split)
    s_hold = 4.0                     # 4.000 -> r = 1/3 (3:1 split)
    r_open = speed_ratio(s_open)     # 2/3
    r_hold = speed_ratio(s_hold)     # 1/3

    f1_plus = c_plus / (2.0 * L_m)   # 308.75 Hz (or with exact C0=1482: 308.75; 17.3 used 1497? let's check!)
    # Wait: in 17.1 Table 17.1, f_{1,+} = 311.9 Hz -> c0 = 1497 m/s (water at 25 C)!
    # Let's check Table 17.1 & 17.3: 311.867 Hz => c_plus = 2 * 1.2 * 311.867 = 748.48 m/s => c0 = 1497.0 m/s!
    c0_17 = 1497.0
    c_plus = c0_17 / math.sqrt(C_w)  # 748.50 m/s
    f1_plus = c_plus / (2.0 * L_m)   # 311.875 Hz (matches 17.3 3D 311.867 Hz to 0.003%!)
    f1_minus_open = f1_plus * r_open # 207.917 Hz
    T_gate = 1.0 / f1_minus_open     # 4.8096 ms

    odd_modes = [1, 3, 5, 7, 9]

    # 1. Exact 1D hold return comparison: stiffened lock (alpha = 60, 240) vs. exact 3:1 softened hold (s = 4)
    mode_rows = []
    for n in odd_modes:
        fp = n * f1_plus
        fm_open = n * f1_plus * r_open
        fm_h31 = n * f1_plus * r_hold
        fm_a60 = n * f1_plus * speed_ratio(s_open / 60.0)
        fm_a240 = n * f1_plus * speed_ratio(s_open / 240.0)

        Qp = waveguide_mode_Q(fp, a_m, L_m, wall_eta=1e-7)
        Qm_open = waveguide_mode_Q(fm_open, a_m, L_m, wall_eta=2e-6)
        Qm_h31 = waveguide_mode_Q(fm_h31, a_m, L_m, wall_eta=2e-6)

        def evolve_hold_or_open(f_p: float, f_m: float, Q_p: float, Q_m: float):
            op = 2.0 * math.pi * f_p
            om = 2.0 * math.pi * f_m
            gp = op / (2.0 * Q_p)
            gm = om / (2.0 * Q_m)
            zp = complex(math.cos(op * T_gate), math.sin(op * T_gate)) * math.exp(-gp * T_gate)
            zm = complex(math.cos(om * T_gate), math.sin(om * T_gate)) * math.exp(-gm * T_gate)
            eA = abs(0.5 * (zp + zm)) ** 2
            eB = abs(0.5 * (zp - zm)) ** 2
            # Lossless return & leak
            dphi = (op - om) * T_gate
            lossless_ret = math.cos(0.5 * dphi) ** 2
            lossless_leak = math.sin(0.5 * dphi) ** 2
            return {
                "damped_ret_pct": 100.0 * eA,
                "damped_leak_pct": 100.0 * eB,
                "damped_diss_zJ": (1.0 - eA - eB) * E_0_ZJ,
                "lossless_ret_pct": 100.0 * lossless_ret,
                "lossless_leak_pct": 100.0 * lossless_leak,
                "phi_plus_pi": op * T_gate / math.pi,
                "phi_minus_pi": om * T_gate / math.pi,
            }

        ev_open = evolve_hold_or_open(fp, fm_open, Qp, Qm_open)
        ev_h31 = evolve_hold_or_open(fp, fm_h31, Qp, Qm_h31)
        ev_a60 = evolve_hold_or_open(fp, fm_a60, Qp, Qp)
        ev_a240 = evolve_hold_or_open(fp, fm_a240, Qp, Qp)

        # Analytic formula for stiffened lock leakage: sin^2(15*pi*n / (16*alpha))
        leak_a60_analytic = 100.0 * (math.sin(15.0 * math.pi * n / (16.0 * 60.0)) ** 2)

        # Sensitivity to 1% error in s (ds / s = +0.01)
        # Exact shift: dphi_n = 3*pi*n * |r(1.01*s) - r(s)|; linear approx: 3*pi*n * |dr/ds| * (0.01*s)
        dr_1pct_open = abs(speed_ratio(1.01 * s_open) - r_open)
        dr_1pct_hold = abs(speed_ratio(1.01 * s_hold) - r_hold)
        dphi_1pct_open = 3.0 * math.pi * n * dr_1pct_open
        dphi_1pct_hold = 3.0 * math.pi * n * dr_1pct_hold
        err_1pct_open_pct = 100.0 * (math.sin(0.5 * dphi_1pct_open) ** 2)
        err_1pct_hold_pct = 100.0 * (math.sin(0.5 * dphi_1pct_hold) ** 2)
        # Also evaluate per-absolute-unit ds = 0.01 (fixed absolute compliance error)
        dphi_abs01_open = 3.0 * math.pi * n * abs(dr_ds(s_open)) * 0.01
        dphi_abs01_hold = 3.0 * math.pi * n * abs(dr_ds(s_hold)) * 0.01

        mode_rows.append({
            "mode_n": n,
            "f_plus_Hz": fp,
            "f_minus_open_Hz": fm_open,
            "f_minus_hold31_Hz": fm_h31,
            "Q_plus": Qp,
            "Q_minus_open": Qm_open,
            "Q_minus_hold31": Qm_h31,
            "open_3to2": ev_open,
            "hold_3to1": ev_h31,
            "hold_lock_a60": ev_a60,
            "hold_lock_a60_analytic_leak_pct": leak_a60_analytic,
            "hold_lock_a240": ev_a240,
            "sens_1pct_rel_s": {
                "open_dphi_rad": dphi_1pct_open,
                "open_err_pct": err_1pct_open_pct,
                "hold31_dphi_rad": dphi_1pct_hold,
                "hold31_leak_pct": err_1pct_hold_pct,
                "abs_ds001_open_err_pct": 100.0 * (math.sin(0.5 * dphi_abs01_open) ** 2),
                "abs_ds001_hold31_leak_pct": 100.0 * (math.sin(0.5 * dphi_abs01_hold) ** 2),
            },
        })

    # 2. Switch energy for the 6.4x compliance change using the Section 15.6 pre-buckled Si ribbon
    #    as the septum spring across the M_seg = 16 distributed monolithic Si levers of Section 17.3!
    #    Recall 17.3 waveguide parameters:
    #      V_pipe = pi * a^2 * L, C_eff = C_w * V_pipe / (rho * c0^2)
    #      C_s_open = (5/8) * C_eff, divided equally across M_seg = 16 segments along L:
    #      septum strip width w_s = 2.5 mm, segment length L_seg = L / 16 = 75 mm -> A_seg = w_s * L_seg
    #      k_seg_open = A_seg^2 / (C_s_open / M_seg)
    #      k_seg_hold = k_seg_open / 6.4  (6.4x softer -> s changes from 5/8 to 4!)
    #    Through monolithic Si lever of ratio G:
    #      k_tip_open = k_seg_open / G^2
    #      k_tip_hold = k_tip_open / 6.4 = 0.15625 * k_tip_open
    #    With a pre-buckled clamped-clamped Si ribbon (Section 15.6):
    #      k_1(P) = k_0 * (1 - P / P_c) = k_0 * eps(P)
    #    Switching between OPEN (eps_open = 1 - P_open / P_c) and HOLD (eps_hold = eps_open / 6.4):
    #      Delta P = (eps_open - eps_hold) * P_c = (5.4 / 6.4) * eps_open * P_c = 0.84375 * eps_open * P_c
    #      Delta u_ax = Delta P * L_b / (E_SI * b * h)
    #      Reversible axial elastic work moved per ribbon per switch stroke:
    #        E_sw_1ribbon = 0.5 * (P_open + P_hold) * Delta u_ax
    #                     = (1 - (3.7/6.4)*eps_open) * P_c * Delta u_ax
    #                     = (1 - 0.578125*eps_open) * 0.84375 * eps_open * (P_c^2 * L_b / (E_SI * b * h))
    #      NOTE: Because P_c = pi^2 * E_SI * b * h^3 / (3 * L_b^2) and k_0 = pi^4 * E_SI * b * h^3 / (6 * L_b^3):
    #        P_c^2 * L_b / (E_SI * b * h) = (pi^4 / 9) * E_SI * b * h^5 / L_b^3 = (2/3) * k_0 * h^2!
    #      CHECK THAT IDENTITY!!
    #        k_0 = pi^4 E b h^3 / (6 L^3)  =>  (2/3) * k_0 * h^2 = (pi^4 / 9) E b h^5 / L^3!
    #        And P_c^2 L / (E b h) = (pi^4 E^2 b^2 h^6 / (9 L^4)) * L / (E b h) = (pi^4 / 9) E b h^5 / L^3!
    #      SO E_sw_1ribbon = 0.5625 * (1 - 0.578125*eps_open) * k_tip_open * h^2 !!
    #      WHOA!! LOOK HOW CLEAN THAT EXACT CONTINUUM IDENTITY IS!!
    #        eps_open CANCELS OUT OF k_0 * eps_open = k_tip_open!!
    #        E_sw_1ribbon = (5.4 / 6.4) * (2/3) * (1 - 0.578125*eps_open) * k_tip_open * h^2!!
    #      Smaller h (e.g. h = 20 nm, matching 15.6!) AND larger lever G make E_sw TINY!
    #      AND we must verify the ribbon stays linear (no spurious Kerr shift at E_0 = 50 k_B T):
    #        At 50 k_B T, w_0 = sqrt((5/13) * E_0 / (16 * k_tip_hold)), check beta_hold = (3/(4*eps_hold))*(w0/h)^2 << 1!

    V_pipe = math.pi * (a_m ** 2) * L_m
    C_eff = C_w * V_pipe / (RHO_W * (c0_17 ** 2))
    C_s_open = s_open * C_eff
    M_seg = 16
    w_s = 2.5e-3
    L_seg = L_m / M_seg
    A_seg = w_s * L_seg
    k_seg_open = (A_seg ** 2) / (C_s_open / M_seg)
    k_seg_hold = k_seg_open / 6.4
    # Segment fluid added mass + Si strip mass
    m_seg = (8.0 / 3.0) * RHO_W * (0.5 * w_s) * A_seg + RHO_SI * 50e-6 * A_seg

    # Find highest valid monolithic Si lever ratio G (same structural constraints as 15.6 & 17.1)
    # Note: for softening hold, peak stiffness is k_seg_open (60x LOWER than k_seg_closed = 60*k_seg_open!!),
    # which allows a MUCH cleaner lever with FAR LOWER stored elastic energy!
    best_G = 1.0
    best_lever = {}
    for G in np.geomspace(10.0, 2000.0, 120):
        k_tip = k_seg_open / (G ** 2)
        m_arm_max = 0.20 * m_seg / (G ** 2)
        for l1_um in (5.0, 10.0, 20.0, 50.0):
            l1 = l1_um * 1e-6
            l2 = G * l1
            if l2 > 0.025:
                continue
            t_min = (5.0 * k_tip * (l2 ** 3) / (0.75 * E_SI)) ** 0.25
            t_max = min(math.sqrt(m_arm_max / (3.0 * RHO_SI * l2)), 0.35 * l2)
            if t_min <= t_max and t_min >= 5.0e-6 and G > best_G:
                best_G = float(G)
                best_lever = {"G": best_G, "l1_um": l1_um, "l2_mm": l2 * 1e3, "t_arm_um": t_min * 1e6}

    k_tip_open = k_seg_open / (best_G ** 2)
    k_tip_hold = k_tip_open / 6.4

    # Evaluate Section 15.6 pre-buckled Si ribbon variants (h = 20 nm, b = 10 um, eps_open = 0.05 and 0.15)
    # PLUS compare directly against the Section 17.3 alpha = 60 stiffened lock!
    ribbon_variants = {}
    for label, h_nm, b_um, eps_open in [
        ("Si_20nm_10um_eps015", 20.0, 10.0, 0.15),
        ("Si_20nm_10um_eps005", 20.0, 10.0, 0.05),
        ("Si_50nm_10um_eps015", 50.0, 10.0, 0.15),
    ]:
        h = h_nm * 1e-9
        b = b_um * 1e-6
        eps_hold = eps_open / 6.4
        k_0 = k_tip_open / eps_open
        L_b = ((math.pi ** 4) * E_SI * b * (h ** 3) / (6.0 * k_0)) ** (1.0 / 3.0)
        P_c = (math.pi ** 2) * E_SI * b * (h ** 3) / (3.0 * (L_b ** 2))
        P_open = (1.0 - eps_open) * P_c
        P_hold = (1.0 - eps_hold) * P_c
        dP = P_hold - P_open  # = (5.4 / 6.4) * eps_open * P_c
        du_ax = dP * L_b / (E_SI * b * h)
        # Reversible elastic work per ribbon for 1 OPEN <-> HOLD stroke
        E_rev_1ribbon_J = 0.5 * (P_open + P_hold) * du_ax
        # Full switch cycle (HOLD -> OPEN -> HOLD) moves E_rev_1ribbon twice across M_seg = 16 ribbons!
        # Wait: storing + returning 1 reversible cycle of elastic energy E_sw dissipates (2*pi/Q_m) * E_sw
        # (matching Section 13-17 convention: E_mech = (2*pi/Q_m) * E_sw_total)!
        E_sw_16_J = M_seg * E_rev_1ribbon_J
        E_mech_Q1e8_zJ = (2.0 * math.pi / Q_M) * E_sw_16_J * 1e21
        E_mech_Q1e6_zJ = (2.0 * math.pi / 1e6) * E_sw_16_J * 1e21

        # Control steering energy (same pre-gate thermal floor as 17.1/17.3: t_ctrl = 0.85 ms -> 0.5458 zJ)
        t_ctrl = min(1.2e-3, 0.20 * T_gate)
        E_ctrl_zJ = 0.5458 * (850e-6 / max(t_ctrl, 200e-6))
        E_sw_tot_Q1e8_zJ = E_mech_Q1e8_zJ + E_ctrl_zJ
        E_sw_tot_Q1e6_zJ = E_mech_Q1e6_zJ + E_ctrl_zJ

        # Check linearity at 50 k_B T per channel (5 channels total):
        # Antisymmetric energy share in septum is 2*s / (1 + 2*s):
        #   OPEN (s = 5/8): 5/9 of antisym = 5/18 of single-rail energy
        #   HOLD (s = 4):   8/9 of antisym = 4/9 of single-rail energy
        w0_hold = math.sqrt((4.0 / 9.0) * E_0_J / (M_seg * k_tip_hold))
        k3 = (math.pi ** 4) * E_SI * b * h / (8.0 * (L_b ** 3))
        nonlinear_shift_hold = k3 * (w0_hold ** 2) / k_tip_hold  # fractional Duffing shift at 50 k_B T!

        # Beam self-resonance in HOLD (lowest stiffness)
        m_b = 0.375 * RHO_SI * b * h * L_b
        f_beam_hold_MHz = (1.0 / (2.0 * math.pi)) * math.sqrt(k_tip_hold / m_b) * 1e-6

        ribbon_variants[label] = {
            "h_nm": h_nm, "b_um": b_um, "L_b_um": L_b * 1e6,
            "eps_open": eps_open, "eps_hold": eps_hold,
            "k0_Nm": k_0, "k_tip_open_Nm": k_tip_open, "k_tip_hold_Nm": k_tip_hold,
            "P_c_uN": P_c * 1e6, "dP_uN": dP * 1e6, "du_ax_nm": du_ax * 1e9,
            "E_rev_1ribbon_fJ": E_rev_1ribbon_J * 1e15,
            "E_sw_16ribbons_fJ": E_sw_16_J * 1e15,
            "E_mech_Q1e8_zJ": E_mech_Q1e8_zJ,
            "E_mech_Q1e6_zJ": E_mech_Q1e6_zJ,
            "E_ctrl_zJ": E_ctrl_zJ,
            "E_sw_tot_Q1e8_zJ": E_sw_tot_Q1e8_zJ,
            "E_sw_tot_Q1e8_per_bit_5ch_zJ": E_sw_tot_Q1e8_zJ / 5.0,
            "E_sw_tot_Q1e8_per_bit_5ch_kTln2": (E_sw_tot_Q1e8_zJ / 5.0) / E_LANDAUER_ZJ,
            "E_sw_tot_Q1e6_per_bit_5ch_kTln2": (E_sw_tot_Q1e6_zJ / 5.0) / E_LANDAUER_ZJ,
            "w0_hold_nm": w0_hold * 1e9,
            "duffing_shift_at_50kT": nonlinear_shift_hold,
            "f_beam_hold_MHz": f_beam_hold_MHz,
        }

    # Compare against Section 17.3 stiffened lock (alpha = 60 and alpha = 20 from Table 17.1)
    # In Section 17.1 Water L=1.2m a=55mm alpha=20: E_sw_tot = 4.05 zJ (0.810 zJ/bit across 5 ch)
    # At alpha = 60, E_mech scales ~3x higher (~11.0 zJ total -> 2.20 zJ/bit across 5 ch)
    mean_fl_open_zJ = float(np.mean([r["open_3to2"]["damped_diss_zJ"] for r in mode_rows]))
    mean_fl_h31_zJ = float(np.mean([r["hold_3to1"]["damped_diss_zJ"] for r in mode_rows]))

    primary_rib = ribbon_variants["Si_20nm_10um_eps015"]
    tot_5ch_open_kT = (mean_fl_open_zJ + primary_rib["E_sw_tot_Q1e8_per_bit_5ch_zJ"]) / E_LANDAUER_ZJ

    payload = {
        "section": "18.1",
        "waveguide": {
            "fluid": "water", "L_m": L_m, "a_m": a_m, "C_w": C_w, "c0_m_s": c0_17,
            "c_plus_m_s": c_plus, "f1_plus_Hz": f1_plus, "f1_minus_open_Hz": f1_minus_open,
            "T_gate_ms": T_gate * 1e3, "s_open": s_open, "s_hold": s_hold,
            "compliance_ratio": s_hold / s_open,
        },
        "analytic_sensitivity": {
            "r_open": r_open, "dr_ds_open": dr_ds(s_open), "dr_ds_open_exact": "-8/27",
            "r_hold": r_hold, "dr_ds_hold": dr_ds(s_hold), "dr_ds_hold_exact": "-1/27",
            "abs_sensitivity_reduction_factor": abs(dr_ds(s_open) / dr_ds(s_hold)),
            "rel_phase_sensitivity_ratio_hold_over_open": (
                abs(dr_ds(s_hold)) * s_hold / (abs(dr_ds(s_open)) * s_open)
            ),
        },
        "modes": mode_rows,
        "lever": best_lever,
        "k_seg_open_Nm": k_seg_open,
        "k_seg_hold_Nm": k_seg_hold,
        "prebuckled_ribbon_variants": ribbon_variants,
        "summary_1d": {
            "mean_fl_open_zJ": mean_fl_open_zJ,
            "mean_fl_hold31_zJ": mean_fl_h31_zJ,
            "primary_sw_tot_Q1e8_zJ": primary_rib["E_sw_tot_Q1e8_zJ"],
            "primary_sw_per_bit_5ch_zJ": primary_rib["E_sw_tot_Q1e8_per_bit_5ch_zJ"],
            "total_5ch_cswap_kTln2": tot_5ch_open_kT,
            "min_hold31_1d_return_pct": float(np.min([r["hold_3to1"]["damped_ret_pct"] for r in mode_rows])),
            "max_hold31_1d_leak_pct": float(np.max([r["hold_3to1"]["damped_leak_pct"] for r in mode_rows])),
            "max_lock_a60_1d_leak_pct": float(np.max([r["hold_lock_a60"]["damped_leak_pct"] for r in mode_rows])),
        },
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("=== SECTION 18.1: EXACT HOLD AT 3:1 (1D) ===")
    print(f"s_open = 5/8 (dr/ds = {dr_ds(s_open):.6f} = -8/27), s_hold = 4 (dr/ds = {dr_ds(s_hold):.6f} = -1/27)")
    print(f"Best monolithic Si lever: G = {best_G:.1f}, k_tip_open = {k_tip_open:.4e} N/m, k_tip_hold = {k_tip_hold:.4e} N/m")
    for r in mode_rows:
        n = r["mode_n"]
        print(f"  n={n}: LOCK(a=60) ret={r['hold_lock_a60']['damped_ret_pct']:6.2f}% (leak={r['hold_lock_a60']['damped_leak_pct']:5.2f}%) | "
              f"HOLD(3:1) ret={r['hold_3to1']['damped_ret_pct']:6.2f}% (leak={r['hold_3to1']['damped_leak_pct']:5.4f}%) | "
              f"1% s-err: open={r['sens_1pct_rel_s']['open_err_pct']:.3f}%, hold31={r['sens_1pct_rel_s']['hold31_leak_pct']:.3f}%")
    for lbl, v in ribbon_variants.items():
        print(f"  Ribbon [{lbl}]: L={v['L_b_um']:.1f}um P_c={v['P_c_uN']:.2f}uN du={v['du_ax_nm']:.2f}nm "
              f"E_sw16={v['E_sw_16ribbons_fJ']:.2f}fJ E_mech(1e8)={v['E_mech_Q1e8_zJ']:.4f}zJ "
              f"E_tot/bit(5ch)={v['E_sw_tot_Q1e8_per_bit_5ch_zJ']:.4f}zJ ({v['E_sw_tot_Q1e8_per_bit_5ch_kTln2']:.4f} kTln2) "
              f"Duffing@50kT={v['duffing_shift_at_50kT']:.2e} f_beam={v['f_beam_hold_MHz']:.2f}MHz")
    print(f"Total 5-ch water CSWAP (with 3:1 buckled-ribbon switch): {tot_5ch_open_kT:.4f} kTln2/bit")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
