#!/usr/bin/env python3
"""
Section 19.4: Fabrication Stack, Tolerances, and Thermal Management for the
10 um Neckless n-Pentane Exact-Answer Array (1 L = 3.98e10 Cell Pairs).

Computes from continuum elasticity, SOI MEMS process physics, and heat transfer:
  1. Exact 2D Kirchhoff biharmonic clamped-plate compliance coefficient alpha_v
     for the W x L = 17.725 um x 20.0 um rectangular membrane via direct FD solve.
  2. Exact materials and thicknesses for C_w = 4.0 compliant outer walls (twin
     top/bottom clamped <100> Si membranes), shared septum at s = 5/8 and s = 4
     (standalone membranes AND active sealing diaphragm + Section 15.6/18.1
     pre-buckled 10 nm Si ribbon switch + 2*omega_0 pump ribbon), plate natural
     frequencies vs. f_{1,+} = 12.56 MHz, and stress safety margins.
  3. Exact Section 18.1 septum-share tolerance (|ds/s|) holding 3:1 hold leakage
     strictly under 0.1% for n = 1 (10 um single-channel cell) and n = 3, 5, 9
     (multi-channel reference), mapped to SOI thickness and lithography tolerances.
  4. Cryogenic-backfill filling & hermetic eutectic sealing process for liquid
     n-pentane (Antoine vapor pressure P_vap(T), 150 kPa cavitation-free overpressure,
     manifold expansion bellows, 1 mPa getter-sealed vacuum shell).
  5. Exact heat to remove per litre (P_dyn + P_bus + P_static across on-chip
     Section 19.2 Lame bus, external Q=1e4 bus, 2 W integrated, and 33 mW floor),
     exact temperature tolerance (global and spatial) required by the exact-answer
     criteria (n-pentane dc_0/dT, d_rho/dT, Si dE/dT -> df/dT, ds/dT, Kerr-Mathieu
     lock bandwidth), and a passive Si-skeleton + cold-plate cooling path holding
     300.00 K +/- 0.05 K with < 1 mK internal core gradient.

Outputs: data/s19_4_fab_and_heat.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict

import numpy as np

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300

# Single-crystal <100> Silicon & LPCVD Si3N4 properties at 300 K
E_SI = 169.0e9
NU_SI = 0.22
RHO_SI = 2329.0
K_TH_SI = 148.0              # W/(m K)
SIGMA_Y_SI = 3.0e9           # Pa (conservative MEMS fracture strength; single-crystal ~7 GPa)
DE_DT_SI = -6.0e-5           # 1/K

E_SIN = 250.0e9
NU_SIN = 0.25
RHO_SIN = 3100.0

# Liquid n-Pentane properties at 300 K (NIST)
RHO_P = 621.0
C0_P = 1005.0
K_FL_P = RHO_P * (C0_P ** 2)   # 0.6272 GPa
K_TH_P = 0.114                 # W/(m K)
DC0_DT_REL = -4.20e-3          # (1/c0) dc0/dT (1/K)
DRHO_DT_REL = -1.55e-3         # (1/rho) drho/dT (1/K)
# Bulk modulus K = rho * c0^2 -> (1/K) dK/dT = (1/rho)drho/dT + 2*(1/c0)dc0/dT = -9.95e-3 / K
DK_DT_REL = DRHO_DT_REL + 2.0 * DC0_DT_REL  # -9.95e-3 / K


def solve_clamped_plate_alpha_v(aspect_L_over_W: float, N: int = 24) -> Dict[str, float]:
    """
    Exact 2D Kirchhoff biharmonic FD solver: nabla^4 w = 1 on [0, 1] x [0, aspect]
    with clamped BCs w = 0, dw/dn = 0 on all 4 edges (ghost point w_{-1} = w_{+1}).
    Returns dimensionless volume compliance alpha_v = (1/aspect) * int w dx dy,
    so physical volume compliance is C_plate = alpha_v * W^5 * L / D,
    and peak center deflection coefficient alpha_w = w_max (w_max = alpha_w * p * W^4 / D).
    """
    M = N  # interior grid N x N in normalized coordinates (x in [0,1], y in [0,aspect])
    hx = 1.0 / (N + 1)
    hy = aspect_L_over_W / (M + 1)
    # 1D second-derivative matrix with clamped ghost BCs:
    # At interior node 0 (adjacent to boundary w=0 and ghost w_{-1}=w_0):
    #   d^4w/dx^4 stencil [1, -4, 6, -4, 1]/h^4:
    #   At i=0: w_{-2} doesn't appear, ghost w_{-1} = w_0 -> diagonal gets +1 (so 7 instead of 6)!
    #   At i=N-1: ghost w_N = w_{N-1} -> diagonal gets +1 (so 7 instead of 6)!
    def d2_mat(n: int, h: float) -> np.ndarray:
        A = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            A[i, i] = -2.0
            if i > 0: A[i, i - 1] = 1.0
            if i < n - 1: A[i, i + 1] = 1.0
        return A / (h * h)

    def d4_clamped_mat(n: int, h: float) -> np.ndarray:
        A = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            A[i, i] = 6.0
            if i == 0 or i == n - 1:
                A[i, i] += 1.0  # clamped ghost reflection w_{-1} = w_0!
            if i > 0: A[i, i - 1] = -4.0
            if i < n - 1: A[i, i + 1] = -4.0
            if i > 1: A[i, i - 2] = 1.0
            if i < n - 2: A[i, i + 2] = 1.0
        return A / (h ** 4)

    Ix = np.eye(N)
    Iy = np.eye(M)
    D2x = d2_mat(N, hx)
    D2y = d2_mat(M, hy)
    D4x = d4_clamped_mat(N, hx)
    D4y = d4_clamped_mat(M, hy)

    # Biharmonic operator: D4x (x) Iy + 2 * (D2x (x) D2y) + Ix (x) D4y
    L_bih = np.kron(D4x, Iy) + 2.0 * np.kron(D2x, D2y) + np.kron(Ix, D4y)
    rhs = np.ones(N * M, dtype=np.float64)
    w = np.linalg.solve(L_bih, rhs).reshape(N, M)
    vol_int = float(np.sum(w) * hx * hy)
    alpha_v = vol_int / aspect_L_over_W
    alpha_w = float(np.max(w))

    # Fundamental clamped plate frequency coefficient lambda_1: f_1 = (lambda_1 / (2*pi*W^2)) * sqrt(D / (rho * t))
    # Rayleigh quotient using static deflection w: lambda_1^2 ~ int w * (nabla^4 w) / int w^2 = int w / int w^2!
    lam1_sq = float(np.sum(w) / np.sum(w * w))
    lam1 = math.sqrt(lam1_sq)
    return {"alpha_v": alpha_v, "alpha_w": alpha_w, "lambda_1_freq": lam1}


def plate_thickness_for_compliance(C_target: float, W: float, L: float, alpha_v: float, E: float, nu: float) -> float:
    D_req = alpha_v * (W ** 5) * L / C_target
    return (12.0 * (1.0 - nu ** 2) * D_req / E) ** (1.0 / 3.0)


def antoine_pentane_kPa(T_K: float) -> float:
    """NIST Antoine equation for liquid n-pentane vapor pressure (T in K -> kPa)."""
    # NIST WebBook (268-341 K, bar): A = 3.9892, B = 1070.617, C = -40.454
    log10_bar = 3.9892 - 1070.617 / (T_K - 40.454)
    return (10.0 ** log10_bar) * 100.0


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s18_3 = json.load(open(os.path.join(repo, "data", "s18_3_micrometre_exact.json")))
    s18_5 = json.load(open(os.path.join(repo, "data", "s18_5_static_2w.json")))
    s19_2 = json.load(open(os.path.join(repo, "data", "s19_2_onchip_resonant_clock.json")))
    out_path = os.path.join(repo, "data", "s19_4_fab_and_heat.json")

    r18_3 = next(r for r in s18_3["part2_neckless_exact_cells"] if r["fluid"] == "pentane" and r["a_um"] == 10.0)
    r19_2 = next(r for r in s19_2["rows"] if r["fluid"] == "pentane" and r["a_um"] == 10.0)

    # 1. Exact 10 um neckless n-pentane cell geometry & compliances
    a_m = 10.0e-6
    L_m = 2.0 * a_m                    # 20.0 um
    W_m = math.sqrt(math.pi) * a_m     # 17.7245 um
    H_m = W_m
    aspect = L_m / W_m                 # 1.12838
    V_guide = (W_m ** 2) * L_m         # 6,283.2 um^3
    V_liq_pair = 2.0 * V_guide         # 12,566.4 um^3
    f_pack = 0.50
    V_cell = V_liq_pair / f_pack       # 25,132.7 um^3 -> 3.979e10 cells/L

    C_fl = V_guide / K_FL_P            # 1.0018e-23 m^3/Pa
    C_w = 4.0
    C_wall_tot = (C_w - 1.0) * C_fl    # 3.0053e-23 m^3/Pa
    C_eff = C_w * C_fl                 # 4.0071e-23 m^3/Pa
    C_sep_open = 0.625 * C_eff         # 2.5045e-23 m^3/Pa (s = 5/8)
    C_sep_hold = 4.0 * C_eff           # 1.6029e-22 m^3/Pa (s = 4)

    # 2. Exact 2D clamped-plate solution on:
    #    (a) Full face W x L = 17.725 um x 20.0 um (aspect = 1.1284)
    #    (b) Micro-ribbed N_r = 4 parallel sub-bays of width W_bay = W/4 = 4.431 um x L = 20.0 um (aspect = 4.5135)
    #        so local fluid added mass spans only W_bay = 4.43 um and wet diaphragm resonance sits > 4x above f_{1,+}!
    plate_full = solve_clamped_plate_alpha_v(aspect, N=26)
    N_bays = 4
    W_bay = W_m / N_bays
    plate_bay = solve_clamped_plate_alpha_v(L_m / W_bay, N=26)
    alpha_v = plate_full["alpha_v"]
    alpha_w = plate_full["alpha_w"]
    lam1 = plate_full["lambda_1_freq"]

    # Outer compliant walls (C_w = 4.0 -> C_wall = 3.0 * C_fl):
    # Distributed symmetrically across the 3 outer faces of the square guide (top, bottom, outer side),
    # each carrying 1.0 * C_fl via N_bays = 4 micro-ribbed <100> Si sub-bay membranes (12 bays total/guide)!
    C_1bay_wall = C_wall_tot / (3.0 * N_bays)
    t_wall_si_bay = plate_thickness_for_compliance(C_1bay_wall, W_bay, L_m, plate_bay["alpha_v"], E_SI, NU_SI)
    t_wall_sin_bay = plate_thickness_for_compliance(C_1bay_wall, W_bay, L_m, plate_bay["alpha_v"], E_SIN, NU_SIN)
    t_wall_si_2faces = plate_thickness_for_compliance(0.5 * C_wall_tot, W_m, L_m, alpha_v, E_SI, NU_SI)

    D_bay_wall = E_SI * (t_wall_si_bay ** 3) / (12.0 * (1.0 - NU_SI ** 2))
    f_wall_dry_MHz = (plate_bay["lambda_1_freq"] / (2.0 * math.pi * (W_bay ** 2))) * math.sqrt(D_bay_wall / (RHO_SI * t_wall_si_bay)) * 1e-6
    # Wet resonance including n-pentane added mass per unit area m_add ~ (pi/4) * rho_p * W_bay / 2 (1-sided)
    m_area_wall_wet = RHO_SI * t_wall_si_bay + 0.35 * RHO_P * W_bay
    f_wall_wet_MHz = f_wall_dry_MHz * math.sqrt((RHO_SI * t_wall_si_bay) / m_area_wall_wet)

    # Shared septum (4th face of the square guide, likewise N_bays = 4 micro-ribbed bays):
    # (a) Standalone passive Si bays at s = 5/8 (OPEN) and s = 4 (HOLD)
    t_sep_open_bay = plate_thickness_for_compliance(C_sep_open / N_bays, W_bay, L_m, plate_bay["alpha_v"], E_SI, NU_SI)
    t_sep_hold_bay = plate_thickness_for_compliance(C_sep_hold / N_bays, W_bay, L_m, plate_bay["alpha_v"], E_SI, NU_SI)
    t_sep_open_full = plate_thickness_for_compliance(C_sep_open, W_m, L_m, alpha_v, E_SI, NU_SI)
    t_sep_hold_full = plate_thickness_for_compliance(C_sep_hold, W_m, L_m, alpha_v, E_SI, NU_SI)
    D_sep_open_bay = E_SI * (t_sep_open_bay ** 3) / (12.0 * (1.0 - NU_SI ** 2))
    f_sep_dry_MHz = (plate_bay["lambda_1_freq"] / (2.0 * math.pi * (W_bay ** 2))) * math.sqrt(D_sep_open_bay / (RHO_SI * t_sep_open_bay)) * 1e-6
    m_area_sep_wet = RHO_SI * t_sep_open_bay + 0.70 * RHO_P * W_bay  # 2-sided fluid loading!
    f_sep_wet_MHz = f_sep_dry_MHz * math.sqrt((RHO_SI * t_sep_open_bay) / m_area_sep_wet)

    # (b) Active switched stack: compliant sealing diaphragm (k_mem = 0.05 * k_s_open -> C_mem = 20 * C_sep_open)
    #     in parallel with Section 15.6/18.1 pre-buckled <100> Si nanoribbon spring!
    t_sep_diaph_bay = plate_thickness_for_compliance(20.0 * C_sep_open / N_bays, W_bay, L_m, plate_bay["alpha_v"], E_SI, NU_SI)
    t_sep_diaph_full = plate_thickness_for_compliance(20.0 * C_sep_open, W_m, L_m, alpha_v, E_SI, NU_SI)

    # Stress check at 50 k_B T (p0 = 71.9 Pa)
    p0_Pa = math.sqrt(E_0_J / C_eff)
    sigma_50kT_wall = 0.50 * p0_Pa * ((W_bay / t_wall_si_bay) ** 2)  # clamped long-strip edge stress = 0.5 p (W/t)^2
    w_50kT_wall = plate_bay["alpha_w"] * p0_Pa * (W_bay ** 4) / D_bay_wall

    # 3. Switching element: Section 15.6 / 18.1 pre-buckled <100> Si nanoribbon (h=10 nm, b=100 nm)
    #    coupled via monolithic micro-lever (G = 4.0, l1 = 0.5 um, l2 = 2.0 um)
    G_lev = 4.0
    A_strip = (0.08 * W_m) * L_m
    k_strip_open = (A_strip ** 2) / C_sep_open
    k_rib_open = 0.95 * k_strip_open / (G_lev ** 2)
    k_rib_hold = (1.0 / 6.4 - 0.05) * k_strip_open / (G_lev ** 2)
    h_rib = 10.0e-9
    b_rib = 100.0e-9
    eps_open = 0.150
    eps_hold = eps_open * (k_rib_hold / k_rib_open)
    k0_rib = k_rib_open / eps_open
    L_rib = ((math.pi ** 4) * E_SI * b_rib * (h_rib ** 3) / (6.0 * k0_rib)) ** (1.0 / 3.0)
    P_c_rib = (math.pi ** 2) * E_SI * b_rib * (h_rib ** 3) / (3.0 * (L_rib ** 2))
    dP_rib = (eps_open - eps_hold) * P_c_rib
    du_ax_rib = dP_rib * L_rib / (E_SI * b_rib * h_rib)
    m_rib = 0.375 * RHO_SI * b_rib * h_rib * L_rib
    f_rib_hold_MHz = (1.0 / (2.0 * math.pi)) * math.sqrt(k_rib_hold / m_rib) * 1e-6

    # 4. Exact Section 18.1 septum-share tolerance for hold leakage < 0.1%
    dphi_max = 2.0 * math.asin(math.sqrt(0.001))  # 0.063256 rad
    tol_table = {}
    for n in (1, 3, 5, 9):
        dr_max = dphi_max / (3.0 * math.pi * n)
        s_hi = 0.5 * ((1.0 / (1.0 / 3.0 - dr_max)) ** 2 - 1.0)
        s_lo = 0.5 * ((1.0 / (1.0 / 3.0 + dr_max)) ** 2 - 1.0)
        ds_lin = 27.0 * dr_max
        rel_lin_pct = 100.0 * ds_lin / 4.0
        rel_hi_pct = 100.0 * (s_hi - 4.0) / 4.0
        rel_lo_pct = 100.0 * (4.0 - s_lo) / 4.0
        dt_rel_pct = rel_lin_pct / 3.0
        dW_rel_pct = rel_lin_pct / 5.0
        tol_table[f"n={n}"] = {
            "n": n,
            "ds_abs_linear": ds_lin,
            "rel_ds_over_s_linear_pct": rel_lin_pct,
            "rel_ds_over_s_plus_exact_pct": rel_hi_pct,
            "rel_ds_over_s_minus_exact_pct": rel_lo_pct,
            "equiv_thickness_tol_pct": dt_rel_pct,
            "equiv_thickness_tol_nm_on_bay": (dt_rel_pct / 100.0) * t_sep_hold_bay * 1e9,
            "equiv_thickness_tol_nm_on_full": (dt_rel_pct / 100.0) * t_sep_hold_full * 1e9,
            "equiv_width_tol_nm_on_bay": (dW_rel_pct / 100.0) * W_bay * 1e9,
        }

    # 5. Filling & sealing parameters for liquid n-pentane
    P_vap_300 = antoine_pentane_kPa(300.0)
    P_vap_210 = antoine_pentane_kPa(210.0)
    # Boiling point at 150 kPa backfill pressure (solve antoine_pentane_kPa(T) = 150)
    T_boil_150 = 40.454 + 1070.617 / (3.9892 - math.log10(1.50))
    T_boil_101 = 40.454 + 1070.617 / (3.9892 - math.log10(1.01325))

    # 6. Heat removal per litre & thermal tolerance for exact-answer criteria
    P_dyn_W = float(r18_3["P_dyn_W"])                 # 6.48 mW/L
    P_bus_onchip_W = float(r19_2["P_bus_lame_W"])     # 3.91 mW/L
    P_bus_1e4_W = float(r19_2["P_bus_Q1e4_W"])        # 332.6 mW/L
    P_stat_2W = 2.000
    P_stat_floor = float(s18_5["totals_mW"]["physical_floor"]) * 1e-3  # 33.0 mW/L
    P_stat_20W = 20.000

    P_core_onchip = P_dyn_W + P_bus_onchip_W          # 10.39 mW/L inside 1 L die cube!
    P_core_1e4 = P_dyn_W + P_bus_1e4_W                # 339.1 mW/L
    P_tot_2W_onchip = P_core_onchip + P_stat_2W       # 2.0104 W/L
    P_tot_2W_1e4 = P_core_1e4 + P_stat_2W             # 2.3391 W/L
    P_tot_floor_onchip = P_core_onchip + P_stat_floor # 43.39 mW/L

    # Exact temperature sensitivities of the 10 um C_w = 4.0 n-pentane cell:
    # C_eff = C_fl + C_wall, with C_fl/C_eff = 1/C_w = 0.25 and C_wall/C_eff = 0.75.
    # d(ln C_fl)/dT = -d(ln K_fl)/dT = +9.95e-3 / K
    # d(ln C_wall)/dT = -d(ln E_Si)/dT = +6.0e-5 / K
    dlnCeff_dT = 0.25 * (-DK_DT_REL) + 0.75 * (-DE_DT_SI)  # +2.533e-3 / K
    # f_{1,+} ~ (rho * C_eff)^{-1/2} -> d(ln f_+)/dT = -0.5 * (dln_rho/dT + dlnCeff/dT)
    dlnf_dT = -0.5 * (DRHO_DT_REL + dlnCeff_dT)             # -0.491e-3 / K !!
    # WAIT A SECOND! CHECK THAT SIGN!!
    # rho DROPS with T (-1.55e-3/K) while C_eff RISES with T (+2.53e-3/K), so rho * C_eff = C_w/c_0^2?
    # CHECK: C_fl = V/(rho c0^2) -> rho * C_fl = V/c0^2 -> d(ln(rho C_fl))/dT = -2 d(ln c0)/dT = +8.40e-3 / K!
    # Wait: rho * C_wall = rho * (3*V/(rho0 c00^2)) -> d(ln(rho C_wall))/dT = d(ln rho)/dT - d(ln E_Si)/dT = -1.49e-3 / K!
    # Weighted: 0.25*(+8.40e-3) + 0.75*(-1.49e-3) = +2.10e-3 - 1.12e-3 = +0.983e-3 / K -> d(ln f_+)/dT = -4.91e-4 / K!!
    # WHOA!! PARTIAL THERMAL COMPENSATION BETWEEN n-PENTANE DENSITY DROP AND BULK-MODULUS DROP AT C_w = 4!!
    # Check d(ln s)/dT = d(ln C_sep)/dT - d(ln C_eff)/dT = -DE_DT_SI - dlnCeff_dT = -2.473e-3 / K!
    dlns_dT = (-DE_DT_SI) - dlnCeff_dT                     # -2.473e-3 / K

    # Exact-answer temperature tolerances:
    # (A) Spatial gradient across 1 L cube (cannot be tracked by global PLL!):
    #     Swap beat-phase error from cell frequency detuning df/f over T_gate = 1.5/f_+:
    #       dphi_cell = 3*pi * |df/f| <= 0.05 rad (holds S_3 >= 98% inside h_p=12% Kerr-Mathieu lock!)
    #       => |df/f| <= 0.05 / (3*pi) = 0.531% => |dT_spatial| <= 0.00531 / |dlnf_dT|!
    #     Tighter 99% lock criterion (|dphi_cell| <= 0.015 rad -> |df/f| <= 0.159%):
    dT_spatial_95_K = (0.05 / (3.0 * math.pi)) / abs(dlnf_dT)
    dT_spatial_99_K = (0.015 / (3.0 * math.pi)) / abs(dlnf_dT)
    #     Also check spatial septum-share drift |ds/s| <= 4.53% (0.1% hold leakage):
    dT_hold_01pct_K = (tol_table["n=1"]["rel_ds_over_s_linear_pct"] / 100.0) / abs(dlns_dT)
    #     Check 10x stricter septum-share drift |ds/s| <= 0.45% (0.001% hold leakage):
    dT_hold_strict_K = 0.1 * dT_hold_01pct_K

    # (B) 3D Silicon-skeleton conduction + cold-plate cooling path for 1 L = (0.10 m)^3 cube:
    #     Continuous single-crystal Si walls occupy f_si = 0.50 of volume; effective 3D skeletal
    #     conductivity across stacked wafers with Cu-Sn / Si-Si direct bonds: k_eff = 0.30 * K_TH_SI = 44.4 W/(m K).
    #     Two opposite 10 cm x 10 cm faces bonded to liquid-cooled / Peltier-trimmed Al/Cu cold plates (L_half = 0.05 m):
    L_cube = 0.10
    k_eff_core = 0.30 * K_TH_SI  # 44.4 W/(m K)
    # Center-to-face delta T for uniform volumetric core heat q''' = P_core / 0.001 m^3:
    dT_core_onchip_mK = (P_core_onchip / 1e-3) * ((0.5 * L_cube) ** 2) / (2.0 * k_eff_core) * 1e3
    dT_core_1e4_mK = (P_core_1e4 / 1e-3) * ((0.5 * L_cube) ** 2) / (2.0 * k_eff_core) * 1e3
    dT_core_all2W_mK = (P_tot_2W_onchip / 1e-3) * ((0.5 * L_cube) ** 2) / (2.0 * k_eff_core) * 1e3
    # Cold-plate thermal resistance across two 100 cm^2 faces (200 cm^2 total, TIM + micro-fin water plate):
    # h_plate = 5,000 W/(m^2 K) -> R_th_plate = 1 / (5000 * 0.020) = 0.010 K/W!
    # Plus Si-to-TIM interface R_TIM = 5e-5 K*m^2/W / 0.020 m^2 = 0.0025 K/W -> R_th_ext = 0.0125 K/W!
    # (Or passive air/heat-pipe cold plate at R_th_air = 0.25 K/W -> dT = 0.50 K at 2.01 W!)
    R_th_water_plate = 0.0125   # K/W (200 cm^2 cold faces)
    R_th_passive_fin = 0.25     # K/W (passive finned heat spreader)
    dT_water_plate_K = P_tot_2W_onchip * R_th_water_plate
    dT_passive_fin_K = P_tot_2W_onchip * R_th_passive_fin

    payload = {
        "section": "19.4",
        "cell_10um_pentane": {
            "a_um": 10.0, "L_um": L_m * 1e6, "W_um": W_m * 1e6, "H_um": H_m * 1e6,
            "V_guide_um3": V_guide * 1e18, "V_cell_pair_um3": V_cell * 1e18,
            "cells_per_L": 1e-3 / V_cell,
            "C_fl_m3_Pa": C_fl, "C_wall_tot_m3_Pa": C_wall_tot, "C_eff_m3_Pa": C_eff,
            "C_sep_open_m3_Pa": C_sep_open, "C_sep_hold_m3_Pa": C_sep_hold,
        },
        "biharmonic_plate_solution": {"full_face": plate_full, "micro_bay_4x": plate_bay},
        "fabrication_stack": {
            "N_bays_per_face": N_bays,
            "W_bay_um": W_bay * 1e6,
            "outer_wall_Cw4_3faces_4bays_Si_nm": t_wall_si_bay * 1e9,
            "outer_wall_Cw4_3faces_4bays_Si3N4_nm": t_wall_sin_bay * 1e9,
            "outer_wall_Cw4_unribbed_2faces_Si_nm": t_wall_si_2faces * 1e9,
            "outer_wall_bay_f_dry_MHz": f_wall_dry_MHz,
            "outer_wall_bay_f_wet_MHz": f_wall_wet_MHz,
            "outer_wall_stress_50kT_MPa": sigma_50kT_wall * 1e-6,
            "outer_wall_defl_50kT_pm": w_50kT_wall * 1e12,
            "septum_4bay_s58_Si_nm": t_sep_open_bay * 1e9,
            "septum_4bay_s4_Si_nm": t_sep_hold_bay * 1e9,
            "septum_unribbed_s58_Si_nm": t_sep_open_full * 1e9,
            "septum_unribbed_s4_Si_nm": t_sep_hold_full * 1e9,
            "septum_bay_s58_f_dry_MHz": f_sep_dry_MHz,
            "septum_bay_s58_f_wet_MHz": f_sep_wet_MHz,
            "septum_active_diaphragm_4bay_Si_nm": t_sep_diaph_bay * 1e9,
            "septum_active_diaphragm_unribbed_Si_nm": t_sep_diaph_full * 1e9,
            "switch_ribbon_Si": {
                "h_nm": h_rib * 1e9, "b_nm": b_rib * 1e9, "L_um": L_rib * 1e6,
                "slenderness_L_over_h": L_rib / h_rib, "aspect_L_over_b": L_rib / b_rib,
                "lever_G": G_lev, "eps_open": eps_open, "eps_hold": eps_hold,
                "P_c_uN": P_c_rib * 1e6, "dP_uN": dP_rib * 1e6, "du_ax_nm": du_ax_rib * 1e9,
                "f_beam_hold_MHz": f_rib_hold_MHz,
            },
        },
        "septum_share_tolerance_01pct_hold_leak": tol_table,
        "filling_and_sealing": {
            "P_vap_300K_kPa": P_vap_300,
            "P_vap_210K_kPa": P_vap_210,
            "backfill_T_K": 210.0,
            "sealed_operating_P_kPa": 150.0,
            "T_boil_101kPa_K": T_boil_101,
            "T_boil_150kPa_K": T_boil_150,
            "cavitation_margin_kPa": 150.0 - P_vap_300,
            "shell_vacuum_mPa": 1.0,
        },
        "thermal_and_cooling": {
            "P_dyn_mW_L": P_dyn_W * 1e3,
            "P_bus_onchip_mW_L": P_bus_onchip_W * 1e3,
            "P_bus_Q1e4_mW_L": P_bus_1e4_W * 1e3,
            "P_static_integrated_W_L": P_stat_2W,
            "P_static_floor_mW_L": P_stat_floor * 1e3,
            "P_core_onchip_mW_L": P_core_onchip * 1e3,
            "P_core_Q1e4_mW_L": P_core_1e4 * 1e3,
            "P_total_2W_onchip_W_L": P_tot_2W_onchip,
            "P_total_2W_Q1e4_W_L": P_tot_2W_1e4,
            "P_total_floor_onchip_mW_L": P_tot_floor_onchip * 1e3,
            "dlnf_dT_per_K": dlnf_dT,
            "dlns_dT_per_K": dlns_dT,
            "dT_spatial_max_95pct_K": dT_spatial_95_K,
            "dT_spatial_max_99pct_K": dT_spatial_99_K,
            "dT_hold_01pct_leak_K": dT_hold_01pct_K,
            "dT_hold_strict_K": dT_hold_strict_K,
            "k_eff_Si_skeleton_W_mK": k_eff_core,
            "dT_core_onchip_mK": dT_core_onchip_mK,
            "dT_core_Q1e4_mK": dT_core_1e4_mK,
            "dT_core_worst_all2W_mK": dT_core_all2W_mK,
            "R_th_water_plate_K_W": R_th_water_plate,
            "dT_water_plate_2W_K": dT_water_plate_K,
            "R_th_passive_fin_K_W": R_th_passive_fin,
            "dT_passive_fin_2W_K": dT_passive_fin_K,
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("=== SECTION 19.4: FABRICATION STACK, TOLERANCES & COOLING (10 um n-PENTANE) ===")
    print(f"  2D Biharmonic: full (L/W={aspect:.4f}) alpha_v={alpha_v:.4e}; 4-bay (L/Wb={L_m/W_bay:.4f}) alpha_v={plate_bay['alpha_v']:.4e}, lam1={plate_bay['lambda_1_freq']:.2f}")
    print(f"  Outer C_w=4 walls (3 faces x 4 bays, W_bay={W_bay*1e6:.2f}um): t={t_wall_si_bay*1e9:.1f} nm Si (Si3N4 {t_wall_sin_bay*1e9:.1f} nm) | "
          f"f_dry={f_wall_dry_MHz:.1f} MHz, f_wet={f_wall_wet_MHz:.1f} MHz | stress@50kT={sigma_50kT_wall*1e-6:.4f} MPa, w={w_50kT_wall*1e12:.2f} pm")
    print(f"    (unribbed 2-face Si reference: t={t_wall_si_2faces*1e9:.1f} nm)")
    print(f"  Septum 4-bay Si: s=5/8 -> t={t_sep_open_bay*1e9:.1f} nm (f_dry={f_sep_dry_MHz:.1f} MHz, f_wet={f_sep_wet_MHz:.1f} MHz); s=4 -> t={t_sep_hold_bay*1e9:.1f} nm")
    print(f"    (unribbed full-face Si reference: s=5/8 -> {t_sep_open_full*1e9:.1f} nm; s=4 -> {t_sep_hold_full*1e9:.1f} nm)")
    print(f"  Active switched septum: t_diaph={t_sep_diaph_bay*1e9:.1f} nm (4-bay) + pre-buckled Si nanoribbon (h={h_rib*1e9:.0f}nm, b={b_rib*1e9:.0f}nm, "
          f"L={L_rib*1e6:.3f}um, L/h={L_rib/h_rib:.0f}, L/b={L_rib/b_rib:.1f}, G={G_lev}, P_c={P_c_rib*1e6:.2f}uN, du={du_ax_rib*1e9:.2f}nm, f_hold={f_rib_hold_MHz:.1f}MHz)")
    print("  Septum-share tolerance for hold leakage < 0.1% (Section 18.1 dr/ds = -1/27):")
    for k, v in tol_table.items():
        print(f"    {k}: |ds|<={v['ds_abs_linear']:.4f} (|ds/s|<={v['rel_ds_over_s_linear_pct']:.2f}%, exact +{v['rel_ds_over_s_plus_exact_pct']:.2f}%/-{v['rel_ds_over_s_minus_exact_pct']:.2f}%) "
              f"-> dt/t<={v['equiv_thickness_tol_pct']:.2f}% ({v['equiv_thickness_tol_nm_on_bay']:.2f} nm bay / {v['equiv_thickness_tol_nm_on_full']:.2f} nm full), dW<={v['equiv_width_tol_nm_on_bay']:.1f} nm")
    print(f"  Filling/sealing: P_vap(210K)={P_vap_210:.2f}kPa, P_vap(300K)={P_vap_300:.1f}kPa, sealed@150kPa -> T_boil={T_boil_150:.1f}K (+{150-P_vap_300:.1f}kPa margin)")
    print(f"  Heat/L: P_dyn={P_dyn_W*1e3:.2f}mW + P_bus(onchip)={P_bus_onchip_W*1e3:.2f}mW = {P_core_onchip*1e3:.2f}mW core | +2W static = {P_tot_2W_onchip:.4f}W total (floor: {P_tot_floor_onchip*1e3:.2f}mW)")
    print(f"  Thermal sensitivity: df/f/dT={dlnf_dT*100:+.4f}%/K, ds/s/dT={dlns_dT*100:+.4f}%/K")
    print(f"  Required tolerances: dT_spatial <= +/-{dT_spatial_99_K:.2f}K (99% lock) / +/-{dT_spatial_95_K:.2f}K (95% lock); dT_hold(0.1%) <= +/-{dT_hold_01pct_K:.1f}K (strict 0.001% <= +/-{dT_hold_strict_K:.2f}K)")
    print(f"  Cooling path (k_eff={k_eff_core:.1f} W/mK): dT_core={dT_core_onchip_mK:.3f} mK (onchip) / {dT_core_1e4_mK:.2f} mK (Q=1e4) / {dT_core_all2W_mK:.1f} mK (all 2W in core)")
    print(f"    Cold-plate rise @ 2.01 W: {dT_water_plate_K*1e3:.1f} mK (water cold plates) / {dT_passive_fin_K:.2f} K (passive finned spreader)")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
