#!/usr/bin/env python3
"""
Aquarius Section 15 — High-Alpha Phase-Trimmed Controlled Swap (300 K) for S_3 > 95% Modal Fidelity.

Addresses BOTH coherent error mechanisms identified in Section 14 while staying strictly under
k_B T ln 2 = 2.8710 zJ per controlled swap at 300 K:
  1. Raises septum stiffness contrast 6x: alpha = 120 (vs. 20 in Section 14), slashing locked
     septum elastic deflection, chained parametric unloading, and C = 0 crosstalk by > 6x-30x
     on a co-optimized decoupled-neck n-pentane monolith (Design A-120: R = 300 mm,
     d_ch = 75 mm [0.25 R], L_ch = 75 mm [0.25 R], d_rail = 150 mm [0.50 R], C_w = 2.0,
     h_flex = 20 nm, Q_mech = 1e8, t_sw = 850 us), keeping the full switching energy ledger.
  2. Cancels residual beat detuning dphi_1 -> 0 via clock-synchronized 3D L_rail calibration
     plus a direct 3D 3-swap per-stage clock-pulse phase trim (t_open_opt) and start-of-closing
     turnaround datum latch.

Verifies directly in live 3D staggered-MAC FSI (dx = 9.0 mm, ~640k fluid voxels, FP64):
  - Full k = 1..15 consecutive active C = 1 controlled-swap chain and k = 1..15 locked C = 0 chain
  - Complete 3D gate basis (C1_10, C1_11, C1_1m1, C0_10, C0_11) and locked idle-hold loss
  - Full end-to-end 3D FSI of S_1 (Compute -> Copy -> Uncompute) across ALL 8 (program, input) cases

Outputs:
  a15_s3_high_alpha_3d_results.json
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


K_B = 1.380649e-23
T_300 = 300.0
E_LANDAUER_ZJ = K_B * T_300 * math.log(2.0) * 1e21   # 2.870979 zJ
E_0_SNR10 = 50.0 * K_B * T_300                       # 2.0709735e-19 J
E_0_SNR10_ZJ = E_0_SNR10 * 1e21                      # 207.09735 zJ
E_SI = 1.69e11
RHO_SI = 2329.0

FLUID = {
    "name": "n-Pentane (300 K)",
    "rho": 621.0, "mu": 2.20e-4, "c0": 1005.0,
    "gamma_th": 1.36, "Pr": 4.4, "alpha_over_f2": 6.0e-14,
}

# Design A-120 physical dimensions (high-alpha decoupled-neck monolith)
R_M = 0.300
D_CH = 0.075
L_CH = 0.075
D_RL = 0.150
CW = 2.0
ALPHA = 120.0
T_CTRL_US = 850.0   # Pre-gate control-port bifurcation steering window (sets E_ctrl)
T_RAMP_US = 200.0   # Adiabatic GHz-flexure stiffness ramp duration (50,000 clock cycles; sets E_nonadiab, E_vac & closing drift)


def build_geometry(L_rail_m: float, dx_m: float) -> Dict[str, object]:
    """Build exact 3D staggered-MAC geometry for Design A-120 (4-sphere dual-rail monolith)."""
    a_ch = 0.5 * D_CH
    a_rl = 0.5 * D_RL
    cap_x = math.sqrt(max(R_M ** 2 - a_rl ** 2, 0.0))
    cap_y = math.sqrt(max(R_M ** 2 - a_ch ** 2, 0.0))
    x_c = cap_x + 0.5 * L_rail_m
    y_c = cap_y + 0.5 * L_CH

    pad = 2.0 * dx_m
    nx = int(math.ceil((2.0 * (x_c + R_M) + 2.0 * pad) / dx_m)) | 1
    ny = int(math.ceil((2.0 * (y_c + R_M) + 2.0 * pad) / dx_m)) | 1
    nz = int(math.ceil((2.0 * R_M + 2.0 * pad) / dx_m)) | 1

    xs = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * dx_m
    ys = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * dx_m
    zs = (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * dx_m
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    R2 = R_M ** 2
    m_t1 = ((X - x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= R2
    m_t1b = ((X + x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= R2
    m_t2 = ((X - x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= R2
    m_t2b = ((X + x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= R2

    m_rail1 = (np.abs(X) <= x_c) & (((Y + y_c) ** 2 + Z ** 2) <= a_rl ** 2)
    m_rail2 = (np.abs(X) <= x_c) & (((Y - y_c) ** 2 + Z ** 2) <= a_rl ** 2)
    m_ch_pos = (np.abs(Y) <= y_c) & (((X - x_c) ** 2 + Z ** 2) <= a_ch ** 2)
    m_ch_neg = (np.abs(Y) <= y_c) & (((X + x_c) ** 2 + Z ** 2) <= a_ch ** 2)

    m_spheres = m_t1 | m_t1b | m_t2 | m_t2b
    fluid = m_spheres | m_rail1 | m_rail2 | m_ch_pos | m_ch_neg
    fluid[0, :, :] = False; fluid[-1, :, :] = False
    fluid[:, 0, :] = False; fluid[:, -1, :] = False
    fluid[:, :, 0] = False; fluid[:, :, -1] = False

    m_t1_core = ((X - x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= (0.85 * R_M) ** 2
    m_t1b_core = ((X + x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= (0.85 * R_M) ** 2
    m_t2_core = ((X - x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= (0.85 * R_M) ** 2
    m_t2b_core = ((X + x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= (0.85 * R_M) ** 2

    mask_ux = fluid[:-1, :, :] & fluid[1:, :, :]
    mask_uy = fluid[:, :-1, :] & fluid[:, 1:, :]
    mask_uz = fluid[:, :, :-1] & fluid[:, :, 1:]

    j_sep = (ny - 1) // 2
    X_uy = 0.5 * (X[:, :-1, :] + X[:, 1:, :])
    Z_uy = 0.5 * (Z[:, :-1, :] + Z[:, 1:, :])
    m_sep_pos_2d = mask_uy[:, j_sep, :] & (((X_uy[:, j_sep, :] - x_c) ** 2 + Z_uy[:, j_sep, :] ** 2) <= (a_ch + dx_m) ** 2)
    m_sep_neg_2d = mask_uy[:, j_sep, :] & (((X_uy[:, j_sep, :] + x_c) ** 2 + Z_uy[:, j_sep, :] ** 2) <= (a_ch + dx_m) ** 2)
    A_sep_num = 0.5 * (int(np.sum(m_sep_pos_2d)) + int(np.sum(m_sep_neg_2d))) * (dx_m ** 2)

    solid = (~fluid).astype(np.float64)
    gx = np.zeros((nx, ny, nz), dtype=np.float64)
    gy = np.zeros((nx, ny, nz), dtype=np.float64)
    gz = np.zeros((nx, ny, nz), dtype=np.float64)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                d2 = di * di + dj * dj + dk * dk
                wt = 1.0 / (d2 * math.sqrt(d2))
                s_sh = np.roll(np.roll(np.roll(solid, -di, axis=0), -dj, axis=1), -dk, axis=2)
                gx += wt * di * s_sh; gy += wt * dj * s_sh; gz += wt * dk * s_sh
    gn = np.sqrt(gx * gx + gy * gy + gz * gz)
    nx_c = np.where(gn > 1e-12, -gx / np.maximum(gn, 1e-12), 0.0)
    ny_c = np.where(gn > 1e-12, -gy / np.maximum(gn, 1e-12), 0.0)
    nz_c = np.where(gn > 1e-12, -gz / np.maximum(gn, 1e-12), 0.0)

    def face_wall_area_ratio(mask_f: np.ndarray, axis: int) -> np.ndarray:
        if axis == 0:
            nxf = 0.5 * (nx_c[:-1] + nx_c[1:]); nyf = 0.5 * (ny_c[:-1] + ny_c[1:]); nzf = 0.5 * (nz_c[:-1] + nz_c[1:])
            n_perp = ((~np.roll(mask_f, -1, 1)).astype(np.float64) + (~np.roll(mask_f, 1, 1)).astype(np.float64) +
                      (~np.roll(mask_f, -1, 2)).astype(np.float64) + (~np.roll(mask_f, 1, 2)).astype(np.float64))
            nf = np.sqrt(nxf * nxf + nyf * nyf + nzf * nzf)
            l1p = (np.abs(nyf) + np.abs(nzf)) / np.maximum(nf, 1e-9); tsq = np.maximum(1.0 - (nxf / np.maximum(nf, 1e-9)) ** 2, 0.0)
        elif axis == 1:
            nxf = 0.5 * (nx_c[:, :-1] + nx_c[:, 1:]); nyf = 0.5 * (ny_c[:, :-1] + ny_c[:, 1:]); nzf = 0.5 * (nz_c[:, :-1] + nz_c[:, 1:])
            n_perp = ((~np.roll(mask_f, -1, 0)).astype(np.float64) + (~np.roll(mask_f, 1, 0)).astype(np.float64) +
                      (~np.roll(mask_f, -1, 2)).astype(np.float64) + (~np.roll(mask_f, 1, 2)).astype(np.float64))
            nf = np.sqrt(nxf * nxf + nyf * nyf + nzf * nzf)
            l1p = (np.abs(nxf) + np.abs(nzf)) / np.maximum(nf, 1e-9); tsq = np.maximum(1.0 - (nyf / np.maximum(nf, 1e-9)) ** 2, 0.0)
        else:
            nxf = 0.5 * (nx_c[:, :, :-1] + nx_c[:, :, 1:]); nyf = 0.5 * (ny_c[:, :, :-1] + ny_c[:, :, 1:]); nzf = 0.5 * (nz_c[:, :, :-1] + nz_c[:, :, 1:])
            n_perp = ((~np.roll(mask_f, -1, 0)).astype(np.float64) + (~np.roll(mask_f, 1, 0)).astype(np.float64) +
                      (~np.roll(mask_f, -1, 1)).astype(np.float64) + (~np.roll(mask_f, 1, 1)).astype(np.float64))
            nf = np.sqrt(nxf * nxf + nyf * nyf + nzf * nzf)
            l1p = (np.abs(nxf) + np.abs(nyf)) / np.maximum(nf, 1e-9); tsq = np.maximum(1.0 - (nzf / np.maximum(nf, 1e-9)) ** 2, 0.0)
        ratio = np.where(mask_f & (n_perp > 0.0) & (l1p > 0.25), n_perp * tsq / np.maximum(l1p, 0.25),
                         np.where(mask_f & (n_perp > 0.0), n_perp * tsq, 0.0))
        return np.minimum(ratio, n_perp)

    area_ux = face_wall_area_ratio(mask_ux, 0)
    area_uy = face_wall_area_ratio(mask_uy, 1)
    area_uz = face_wall_area_ratio(mask_uz, 2)

    in_ch_cell = (m_ch_pos | m_ch_neg) & (~m_spheres)
    in_ch_ux = in_ch_cell[:-1, :, :] | in_ch_cell[1:, :, :]
    in_ch_uy = in_ch_cell[:, :-1, :] | in_ch_cell[:, 1:, :]
    in_ch_uz = in_ch_cell[:, :, :-1] | in_ch_cell[:, :, 1:]

    ramp_x = np.clip(X / max(0.5 * L_rail_m, dx_m), -1.0, 1.0)
    y_sep_pos = 0.5 * (ys[j_sep] + ys[j_sep + 1])
    p_D1_unit = np.where(fluid & (Y <= y_sep_pos), ramp_x, 0.0)
    p_D2_unit = np.where(fluid & (Y > y_sep_pos), ramp_x, 0.0)
    ramp_y_anti = np.clip(-Y / max(0.5 * L_CH, dx_m), -1.0, 1.0)
    p_anti_open = np.where(fluid, ramp_x * ramp_y_anti, 0.0)

    m_D1_p = fluid & (np.arange(ny)[None, :, None] <= j_sep)
    m_D2_p = fluid & (np.arange(ny)[None, :, None] > j_sep)
    m_D1_ux = mask_ux & (np.arange(ny)[None, :, None] <= j_sep)
    m_D2_ux = mask_ux & (np.arange(ny)[None, :, None] > j_sep)
    m_D1_uy = mask_uy & (np.arange(ny - 1)[None, :, None] < j_sep)
    m_D2_uy = mask_uy & (np.arange(ny - 1)[None, :, None] > j_sep)
    m_D1_uz = mask_uz & (np.arange(ny)[None, :, None] <= j_sep)
    m_D2_uz = mask_uz & (np.arange(ny)[None, :, None] > j_sep)

    return {
        "shape": (nx, ny, nz), "dx": dx_m, "R_m": R_M, "d_ch_m": D_CH, "L_ch_m": L_CH,
        "d_rail_m": D_RL, "L_rail_m": L_rail_m, "fluid": fluid, "m_spheres": m_spheres,
        "m_t1": m_t1_core, "m_t1b": m_t1b_core, "m_t2": m_t2_core, "m_t2b": m_t2b_core,
        "mask_ux": mask_ux, "mask_uy": mask_uy, "mask_uz": mask_uz,
        "m_D1_p": m_D1_p, "m_D2_p": m_D2_p, "m_D1_ux": m_D1_ux, "m_D2_ux": m_D2_ux,
        "m_D1_uy": m_D1_uy, "m_D2_uy": m_D2_uy, "m_D1_uz": m_D1_uz, "m_D2_uz": m_D2_uz,
        "j_sep": j_sep, "m_sep_pos_2d": m_sep_pos_2d, "m_sep_neg_2d": m_sep_neg_2d, "A_sep_num": A_sep_num,
        "area_ux": area_ux, "area_uy": area_uy, "area_uz": area_uz,
        "in_ch_ux": in_ch_ux, "in_ch_uy": in_ch_uy, "in_ch_uz": in_ch_uz,
        "p_D1_unit": p_D1_unit, "p_D2_unit": p_D2_unit, "p_anti_open": p_anti_open,
        "n_fluid": int(np.sum(fluid)),
    }


def compute_hw(f_p: float, f_m: float, alpha: float = ALPHA) -> Dict[str, float]:
    rho, mu, c0 = FLUID["rho"], FLUID["mu"], FLUID["c0"]
    a_ch = 0.5 * D_CH
    A_ch = math.pi * a_ch ** 2
    V_ell = (4.0 / 3.0) * math.pi * (R_M ** 3)
    C_h = CW * V_ell / (rho * c0 ** 2)
    L_eff = L_CH + (16.0 / (3.0 * math.pi)) * a_ch
    M_T = rho * L_eff * A_ch
    om_m = 2.0 * math.pi * f_m
    k_neck = M_T * (om_m ** 2)
    k_closed = alpha * k_neck
    k_open = 0.002 * k_neck   # Ultra-compliant open state matching higher contrast

    best_G = 1.0
    m_ref_best = 0.0
    for G in np.geomspace(10.0, 1500.0, 120):
        k_tip_req = k_closed / (G ** 2)
        m_arm_max = 0.24 * M_T / (G ** 2)
        for l1_um in (5.0, 10.0, 20.0, 50.0):
            l1 = l1_um * 1e-6
            l2 = G * l1
            if l2 > 0.020:
                continue
            t_min = (5.0 * k_tip_req * (l2 ** 3) / (0.75 * E_SI)) ** 0.25
            t_max = min(math.sqrt(m_arm_max / (3.0 * RHO_SI * l2)), 0.35 * l2)
            if t_min <= t_max and t_min >= 5.0e-6:
                if G > best_G:
                    best_G = float(G)
                    m_arm = 3.0 * RHO_SI * l2 * (t_min ** 2)
                    m_ref_best = (m_arm * G ** 2) / 3.0

    m_septum = RHO_SI * 0.30e-3 * A_ch
    m_add = m_septum + m_ref_best
    k_tip = k_closed / (best_G ** 2)
    E_sw_20 = max(E_0_SNR10, 2.0 * (math.pi ** 4 / 288.0) * k_tip * ((20e-9) ** 2))
    h_f = 20e-9
    L_f = math.sqrt(math.pi ** 2 / 0.03) * h_f
    u_st = 0.01 * L_f
    b_f = max(k_tip * (L_f ** 3) / (16.0 * E_SI * (h_f ** 3)), 1e-7)
    m_f = max(RHO_SI * L_f * b_f * h_f, 1e-16)
    om_clk = math.sqrt((2.0 * (0.5 * E_sw_20) / (u_st ** 2)) / m_f)
    p_sig = math.sqrt(50.0 * K_B * T_300 / C_h)
    return {
        "alpha": alpha, "M_T_kg": M_T, "m_add_kg": m_add, "m_add_frac_pct": 100.0 * m_add / M_T,
        "lever_G": best_G, "k_neck_Nm": k_neck, "k_closed_Nm": k_closed, "k_open_Nm": k_open,
        "k_tip_Nm": k_tip, "E_sw_20nm_J": E_sw_20, "sw_returned_pct": 100.0 * (1.0 - 2.0 * math.pi / 1e8),
        "u_stroke_m": u_st, "m_flex_kg": m_f, "om_clock": om_clk, "A_flex_m2": L_f * b_f,
        "dV_ac_m3": C_h * p_sig, "d_rail_m": D_RL, "R_m": R_M,
    }


def eval_switch_overhead(hw: Dict[str, float], t_ramp_s: float, t_ctrl_s: float, ctrl_energy_scale: float = 1.0) -> Dict[str, float]:
    rho, mu = FLUID["rho"], FLUID["mu"]
    u_st = hw["u_stroke_m"]
    E_sw = hw["E_sw_20nm_J"]
    # Non-adiabatic kinetic excitation and rarefied-gas drag evaluated at the faster flexure ramp time t_ramp_s
    E_kin = 4.0 * 0.5 * hw["m_flex_kg"] * ((math.pi * u_st / (2.0 * t_ramp_s)) ** 2)
    E_nonadiab = min(E_kin, E_sw * min(1.0, (2.0 * math.pi / max(hw["om_clock"] * t_ramp_s, 1e-9)) ** 2))
    m_N2 = 28.0134 * 1.660539e-27
    c_gas = 1e-3 * hw["A_flex_m2"] * math.sqrt(8.0 * m_N2 / (math.pi * K_B * T_300))
    E_vac = 4.0 * c_gas * ((math.pi / 2.0) ** 2) * (u_st ** 2) / t_ramp_s
    # Control-port Womersley-Stokes drag evaluated over the pre-gate control steering time t_ctrl_s
    d_tap = hw["d_rail_m"]; L_tap = 0.35 * hw["R_m"]
    R_p = 128.0 * mu * L_tap / (math.pi * d_tap ** 4)
    delta_t = math.sqrt(2.0 * (mu / rho) * t_ctrl_s / math.pi)
    w_fac = max(1.0, (0.5 * d_tap) / max(4.0 * delta_t, 1e-12))
    E_ctrl = 2.0 * (math.pi ** 2 / 8.0) * (R_p * w_fac) * ((hw["dV_ac_m3"] ** 2) * ctrl_energy_scale) / t_ctrl_s
    E_mech = (2.0 * math.pi / 1e8) * E_sw
    return {
        "E_sw_stored_fJ": E_sw * 1e15,
        "sw_returned_pct": hw["sw_returned_pct"],
        "E_mech_zJ": E_mech * 1e21,
        "E_nonadiab_zJ": E_nonadiab * 1e21,
        "E_vac_gas_zJ": E_vac * 1e21,
        "E_ctrl_zJ": E_ctrl * 1e21,
        "E_sw_tot_zJ": (E_mech + E_nonadiab + E_vac + E_ctrl) * 1e21,
    }


def compute_wkb_t_open(f_p: float, f_m: float, k_neck: float, k_open: float, k_closed: float, t_sw_s: float) -> float:
    om_p = 2.0 * math.pi * f_p; om_m = 2.0 * math.pi * f_m
    u = np.linspace(0.0, 1.0, 400)
    s = 0.5 * (1.0 - np.cos(math.pi * u))
    k_r = k_closed * ((k_open / k_closed) ** s)
    om_i = np.sqrt(om_p ** 2 + (om_m ** 2 - om_p ** 2) / (1.0 + k_r / k_neck))
    dphi = 2.0 * float(np.trapezoid(om_i - om_p, u)) * t_sw_s
    om_op = math.sqrt(om_p ** 2 + (om_m ** 2 - om_p ** 2) / (1.0 + k_open / k_neck))
    return max(0.0, (math.pi - dphi) / max(om_op - om_p, 1e-6))


class HighAlpha3DFSI:
    def __init__(self, geom: Dict[str, object], hw: Dict[str, float], f_p: float, f_m: float, device_str: str = "cuda:0") -> None:
        self.geom = geom; self.hw = hw; self.f_p = f_p; self.f_m = f_m
        self.rho0 = FLUID["rho"]; self.mu = FLUID["mu"]; self.c0 = FLUID["c0"]; self.nu = self.mu / self.rho0
        self.c_eff = self.c0 / math.sqrt(CW); self.K_eff = self.rho0 * (self.c_eff ** 2)
        self.dx = float(geom["dx"]); self.dt = 0.46 * self.dx / self.c_eff
        self.c_p_kick = self.dt / (self.rho0 * self.dx); self.c_u_drift = self.K_eff * self.dt / self.dx
        self.dx2 = self.dx ** 2; self.dx3 = self.dx ** 3
        self.ep_pref = self.dx3 / (2.0 * self.K_eff); self.ek_pref = 0.5 * self.rho0 * self.dx3
        self.j_sep = int(geom["j_sep"]); self.A_sep = float(geom["A_sep_num"])
        self.M_sep_tot = self.rho0 * self.A_sep * self.dx + hw["m_add_kg"]
        self.k_closed = hw["k_closed_Nm"]; self.k_open = hw["k_open_Nm"]
        # Verify explicit leapfrog septum stability omega_sep * dt << 2
        om_sep_max = math.sqrt(self.k_closed / self.M_sep_tot)
        assert om_sep_max * self.dt < 0.8, f"Unstable septum CFL: {om_sep_max * self.dt:.3f}"

        self.dev = torch.device(device_str if (HAS_TORCH and device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        self.fluid_t = torch.from_numpy(geom["fluid"]).to(self.dev)
        self.m_t1 = torch.from_numpy(geom["m_t1"]).to(self.dev); self.m_t1b = torch.from_numpy(geom["m_t1b"]).to(self.dev)
        self.m_t2 = torch.from_numpy(geom["m_t2"]).to(self.dev); self.m_t2b = torch.from_numpy(geom["m_t2b"]).to(self.dev)
        self.mux = torch.from_numpy(geom["mask_ux"]).to(self.dev); self.muy = torch.from_numpy(geom["mask_uy"]).to(self.dev); self.muz = torch.from_numpy(geom["mask_uz"]).to(self.dev)
        self.m_D1_p = torch.from_numpy(geom["m_D1_p"]).to(self.dev); self.m_D2_p = torch.from_numpy(geom["m_D2_p"]).to(self.dev)
        self.m_D1_ux = torch.from_numpy(geom["m_D1_ux"]).to(self.dev); self.m_D2_ux = torch.from_numpy(geom["m_D2_ux"]).to(self.dev)
        self.m_D1_uy = torch.from_numpy(geom["m_D1_uy"]).to(self.dev); self.m_D2_uy = torch.from_numpy(geom["m_D2_uy"]).to(self.dev)
        self.m_D1_uz = torch.from_numpy(geom["m_D1_uz"]).to(self.dev); self.m_D2_uz = torch.from_numpy(geom["m_D2_uz"]).to(self.dev)
        self.m_sp = torch.from_numpy(geom["m_sep_pos_2d"]).to(self.dev); self.m_sn = torch.from_numpy(geom["m_sep_neg_2d"]).to(self.dev)
        self.muy_nonsep = self.muy.clone(); self.muy_nonsep[:, self.j_sep, :] &= ~(self.m_sp | self.m_sn)
        self.n_t1 = float(self.m_t1.sum().item()); self.n_t1b = float(self.m_t1b.sum().item())
        self.n_t2 = float(self.m_t2.sum().item()); self.n_t2b = float(self.m_t2b.sum().item())

        self.E_unit = self.ep_pref * float(np.sum(geom["p_D1_unit"] ** 2))
        self.p_unit_probe = 0.5 * (float(geom["p_D1_unit"][geom["m_t1"]].mean()) - float(geom["p_D1_unit"][geom["m_t1b"]].mean()))

        kirchhoff = 1.0 + (FLUID["gamma_th"] - 1.0) / math.sqrt(FLUID["Pr"])
        om_p = 2.0 * math.pi * f_p; om_m = 2.0 * math.pi * f_m
        om_rail = (0.50 * om_p + (2.0 / 9.0) * om_m) / (0.50 + 2.0 / 9.0)
        g_ch = math.sqrt(0.5 * self.nu * max(om_m, 1.0)) * kirchhoff * (self.dt / self.dx)
        g_rl = math.sqrt(0.5 * self.nu * max(om_rail, 1.0)) * kirchhoff * (self.dt / self.dx)
        dec_ux_h = np.exp(-0.5 * geom["area_ux"] * np.where(geom["in_ch_ux"], g_ch, g_rl))
        dec_uy_h = np.exp(-0.5 * geom["area_uy"] * np.where(geom["in_ch_uy"], g_ch, g_rl))
        dec_uz_h = np.exp(-0.5 * geom["area_uz"] * np.where(geom["in_ch_uz"], g_ch, g_rl))
        om_avg = 0.5 * (om_m + om_rail)
        delta_th = math.sqrt(2.0 * self.nu / (FLUID["Pr"] * max(om_avg, 1.0)))
        inv_Q_th = (FLUID["gamma_th"] - 1.0) * (3.0 * delta_th) / (2.0 * R_M)
        inv_Q_bulk = 2.0 * self.c0 * FLUID["alpha_over_f2"] * ((om_avg / (2.0 * math.pi)) ** 2) / max(om_avg, 1.0)
        inv_Q_wall = ((CW - 1.0) / CW) / 5.0e4
        inv_Q_vol = inv_Q_th + inv_Q_bulk + inv_Q_wall
        self.p_vol_dec = math.exp(-0.5 * om_avg * inv_Q_vol * self.dt)
        u_vol_dec = math.exp(-0.25 * om_avg * inv_Q_vol * self.dt)
        self.dux_h = torch.from_numpy(dec_ux_h * u_vol_dec).to(self.dev)
        self.duy_h = torch.from_numpy(dec_uy_h * u_vol_dec).to(self.dev)
        self.duz_h = torch.from_numpy(dec_uz_h * u_vol_dec).to(self.dev)
        self.nu_coeff = self.nu * self.dt / (self.dx ** 2)
        self.c_sep_damp = math.sqrt(self.k_open * self.M_sep_tot) / 1.0e6

    def run_schedule(self, a1_init: float, a2_init: float, stages: List[Dict[str, object]], enable_damping: bool = True, p0_override: np.ndarray | None = None, record_trace: bool = False) -> Dict[str, object]:
        t0_wall = time.perf_counter()
        p0 = p0_override.copy() if p0_override is not None else (a1_init * self.geom["p_D1_unit"] + a2_init * self.geom["p_D2_unit"])
        p = torch.from_numpy(p0).to(self.dev)
        ux = torch.where(self.mux, (0.5 * self.c_p_kick) * (p[1:] - p[:-1]), torch.zeros(self.mux.shape, dtype=torch.float64, device=self.dev))
        uy = torch.where(self.muy_nonsep, (0.5 * self.c_p_kick) * (p[:, 1:] - p[:, :-1]), torch.zeros(self.muy.shape, dtype=torch.float64, device=self.dev))
        uz = torch.where(self.muz, (0.5 * self.c_p_kick) * (p[:, :, 1:] - p[:, :, :-1]), torch.zeros(self.muz.shape, dtype=torch.float64, device=self.dev))

        F_p0 = float(((p[:, self.j_sep, :] - p[:, self.j_sep + 1, :])[self.m_sp]).sum().item()) * self.dx2
        F_n0 = float(((p[:, self.j_sep, :] - p[:, self.j_sep + 1, :])[self.m_sn]).sum().item()) * self.dx2
        vs_p = -0.5 * (self.dt / self.M_sep_tot) * F_p0; vs_n = -0.5 * (self.dt / self.M_sep_tot) * F_n0
        xs_p = 0.0; xs_n = 0.0; xs_lock_p = 0.0; xs_lock_n = 0.0
        W_param_cum = 0.0
        c_sep = self.c_sep_damp if enable_damping else 0.0
        nu_coeff = self.nu_coeff if enable_damping else 0.0

        E_D1_0 = self.ep_pref * float((p[self.m_D1_p] ** 2).sum().item())
        E_D2_0 = self.ep_pref * float((p[self.m_D2_p] ** 2).sum().item())
        E0_tot = E_D1_0 + E_D2_0

        def k_stage(st: Dict[str, object], tau: float) -> float:
            if "static_k" in st and st["static_k"] is not None:
                return float(st["static_k"])
            if int(st["ctrl_bit"]) == 0:
                return self.k_closed
            t_sw = float(st["t_sw_s"]); t_op = float(st["t_open_s"])
            if t_sw <= 0.0:
                return self.k_open if tau < t_op else self.k_closed
            if tau < t_sw:
                s = 0.5 * (1.0 - math.cos(math.pi * tau / t_sw))
                return self.k_closed * ((self.k_open / self.k_closed) ** s)
            elif tau < t_sw + t_op:
                return self.k_open
            elif tau < 2.0 * t_sw + t_op:
                u = (tau - t_sw - t_op) / t_sw
                s = 0.5 * (1.0 - math.cos(math.pi * u))
                return self.k_open * ((self.k_closed / self.k_open) ** s)
            return self.k_closed

        k_prev = k_stage(stages[0], 0.0)
        stage_reports: List[Dict[str, float]] = []
        times_ms, p1_trace, p2_trace = [0.0], [], []
        if record_trace:
            p1_trace.append(0.5 * (float(p[self.m_t1].sum().item()) / self.n_t1 - float(p[self.m_t1b].sum().item()) / self.n_t1b))
            p2_trace.append(0.5 * (float(p[self.m_t2].sum().item()) / self.n_t2 - float(p[self.m_t2b].sum().item()) / self.n_t2b))

        t_global = 0.0; E_prev_stage = E0_tot; W_prev_stage = 0.0; global_step = 0
        for s_idx, st in enumerate(stages):
            dur = float(st["duration_s"]); n_st = max(1, int(round(dur / self.dt)))
            ctrl = int(st["ctrl_bit"]); t_sw = float(st.get("t_sw_s", 0.0)); t_op = float(st.get("t_open_s", 0.0))
            t_lat = t_sw + t_op; latched = False
            rec_every = max(1, n_st // 120)

            for k_step in range(1, n_st + 1):
                tau = (k_step - 1) * self.dt
                k_now = k_stage(st, tau)
                if ctrl == 1 and ("static_k" not in st or st["static_k"] is None) and (not latched) and tau >= t_lat:
                    W_param_cum -= 0.5 * k_prev * ((xs_p - xs_lock_p) ** 2 + (xs_n - xs_lock_n) ** 2)
                    xs_lock_p = xs_p; xs_lock_n = xs_n; latched = True

                dx_p = xs_p - xs_lock_p; dx_n = xs_n - xs_lock_n
                if global_step > 0 and k_now != k_prev:
                    W_param_cum += 0.5 * (k_now - k_prev) * (dx_p ** 2 + dx_n ** 2)
                k_prev = k_now

                ux_o, uy_o, uz_o = ux, uy, uz; vp_o, vn_o = vs_p, vs_n
                if enable_damping:
                    ux_t = ux * self.dux_h; uy_t = uy * self.duy_h; uz_t = uz * self.duz_h
                else:
                    ux_t, uy_t, uz_t = ux, uy, uz
                ux_n = ux_t - self.c_p_kick * (p[1:] - p[:-1])
                uy_n = uy_t - self.c_p_kick * (p[:, 1:] - p[:, :-1])
                uz_n = uz_t - self.c_p_kick * (p[:, :, 1:] - p[:, :, :-1])
                if nu_coeff > 0.0:
                    ux_n[1:-1, 1:-1, 1:-1] += nu_coeff * (ux_t[:-2, 1:-1, 1:-1] + ux_t[2:, 1:-1, 1:-1] + ux_t[1:-1, :-2, 1:-1] + ux_t[1:-1, 2:, 1:-1] + ux_t[1:-1, 1:-1, :-2] + ux_t[1:-1, 1:-1, 2:] - 6.0 * ux_t[1:-1, 1:-1, 1:-1])
                    uy_n[1:-1, 1:-1, 1:-1] += nu_coeff * (uy_t[:-2, 1:-1, 1:-1] + uy_t[2:, 1:-1, 1:-1] + uy_t[1:-1, :-2, 1:-1] + uy_t[1:-1, 2:, 1:-1] + uy_t[1:-1, 1:-1, :-2] + uy_t[1:-1, 1:-1, 2:] - 6.0 * uy_t[1:-1, 1:-1, 1:-1])
                    uz_n[1:-1, 1:-1, 1:-1] += nu_coeff * (uz_t[:-2, 1:-1, 1:-1] + uz_t[2:, 1:-1, 1:-1] + uz_t[1:-1, :-2, 1:-1] + uz_t[1:-1, 2:, 1:-1] + uz_t[1:-1, 1:-1, :-2] + uz_t[1:-1, 1:-1, 2:] - 6.0 * uz_t[1:-1, 1:-1, 1:-1])
                if enable_damping:
                    ux_n *= self.dux_h; uy_n *= self.duy_h; uz_n *= self.duz_h
                ux = torch.where(self.mux, ux_n, torch.zeros_like(ux_n))
                uy = torch.where(self.muy_nonsep, uy_n, torch.zeros_like(uy_n))
                uz = torch.where(self.muz, uz_n, torch.zeros_like(uz_n))

                F_p = float(((p[:, self.j_sep, :] - p[:, self.j_sep + 1, :])[self.m_sp]).sum().item()) * self.dx2
                F_n = float(((p[:, self.j_sep, :] - p[:, self.j_sep + 1, :])[self.m_sn]).sum().item()) * self.dx2
                denom = self.M_sep_tot + 0.5 * c_sep * self.dt
                vs_p = ((self.M_sep_tot - 0.5 * c_sep * self.dt) * vp_o + self.dt * (F_p - k_now * dx_p)) / denom
                vs_n = ((self.M_sep_tot - 0.5 * c_sep * self.dt) * vn_o + self.dt * (F_n - k_now * dx_n)) / denom
                uy[:, self.j_sep, :] = torch.where(self.m_sp, torch.tensor(vs_p, dtype=torch.float64, device=self.dev), uy[:, self.j_sep, :])
                uy[:, self.j_sep, :] = torch.where(self.m_sn, torch.tensor(vs_n, dtype=torch.float64, device=self.dev), uy[:, self.j_sep, :])

                is_end = (k_step == n_st)
                if is_end:
                    p1_d = 0.5 * (float(p[self.m_t1].sum().item()) / self.n_t1 - float(p[self.m_t1b].sum().item()) / self.n_t1b)
                    p2_d = 0.5 * (float(p[self.m_t2].sum().item()) / self.n_t2 - float(p[self.m_t2b].sum().item()) / self.n_t2b)
                    ep1 = self.ep_pref * float((p[self.m_D1_p] ** 2).sum().item()); ep2 = self.ep_pref * float((p[self.m_D2_p] ** 2).sum().item())
                    ek1 = self.ek_pref * (float((ux_o[self.m_D1_ux] * ux[self.m_D1_ux]).sum().item()) + float((uy_o[self.m_D1_uy] * uy[self.m_D1_uy]).sum().item()) + float((uz_o[self.m_D1_uz] * uz[self.m_D1_uz]).sum().item()))
                    ek2 = self.ek_pref * (float((ux_o[self.m_D2_ux] * ux[self.m_D2_ux]).sum().item()) + float((uy_o[self.m_D2_uy] * uy[self.m_D2_uy]).sum().item()) + float((uz_o[self.m_D2_uz] * uz[self.m_D2_uz]).sum().item()))
                    es = 0.5 * self.M_sep_tot * (vp_o * vs_p + vn_o * vs_n) + 0.5 * k_now * (dx_p ** 2 + dx_n ** 2)
                    ed1 = ep1 + ek1; ed2 = ep2 + ek2; etot = ed1 + ed2 + es
                    dW = W_param_cum - W_prev_stage; dE_diss = (E_prev_stage + dW) - etot; cum_diss = (E0_tot + W_param_cum) - etot
                    denom_norm = max(E0_tot, self.E_unit)
                    closure_err = abs((ed1 + ed2 + es + cum_diss) - (E0_tot + W_param_cum)) / denom_norm
                    stage_reports.append({
                        "stage_idx": s_idx, "ctrl_bit": ctrl, "t_end_ms": (t_global + tau) * 1e3,
                        "E_D1_over_E0": ed1 / self.E_unit, "E_D2_over_E0": ed2 / self.E_unit,
                        "E_sep_over_E0": es / self.E_unit, "E_tot_over_E0": etot / self.E_unit,
                        "E_diss_stage_zJ": (dE_diss / self.E_unit) * E_0_SNR10_ZJ,
                        "E_diss_cum_zJ": (cum_diss / self.E_unit) * E_0_SNR10_ZJ,
                        "W_param_stage_zJ": (dW / self.E_unit) * E_0_SNR10_ZJ,
                        "W_param_cum_zJ": (W_param_cum / self.E_unit) * E_0_SNR10_ZJ,
                        "probe_p1_norm": p1_d / self.p_unit_probe, "probe_p2_norm": p2_d / self.p_unit_probe,
                        "energy_closure_err": closure_err,
                    })
                    E_prev_stage = etot; W_prev_stage = W_param_cum

                xs_p += vs_p * self.dt; xs_n += vs_n * self.dt
                div_u = torch.zeros_like(p)
                div_u[:-1] += ux; div_u[1:] -= ux
                div_u[:, :-1] += uy; div_u[:, 1:] -= uy
                div_u[:, :, :-1] += uz; div_u[:, :, 1:] -= uz
                p_next = p - self.c_u_drift * div_u
                if enable_damping and self.p_vol_dec < 1.0:
                    p_next *= self.p_vol_dec
                p = torch.where(self.fluid_t, p_next, torch.zeros_like(p_next))
                global_step += 1

                if record_trace and (k_step % rec_every == 0 or is_end):
                    times_ms.append((t_global + k_step * self.dt) * 1e3)
                    p1_trace.append(0.5 * (float(p[self.m_t1].sum().item()) / self.n_t1 - float(p[self.m_t1b].sum().item()) / self.n_t1b))
                    p2_trace.append(0.5 * (float(p[self.m_t2].sum().item()) / self.n_t2 - float(p[self.m_t2b].sum().item()) / self.n_t2b))

            t_global += n_st * self.dt

        del p, ux, uy, uz
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        res = {"wall_time_s": time.perf_counter() - t0_wall, "E_init_over_E0": E0_tot / self.E_unit, "stages": stage_reports}
        if record_trace:
            res["times_ms"] = times_ms; res["p1_trace"] = p1_trace; res["p2_trace"] = p2_trace
        return res


def extract_freq(times_ms: List[float], trace: List[float]) -> float:
    t = np.array(times_ms) * 1e-3; p = np.array(trace)
    zcs = []
    for i in range(max(2, len(t) // 10), len(t) - 1):
        if p[i] * p[i + 1] <= 0.0 and p[i] != p[i + 1]:
            zcs.append(t[i] + abs(p[i]) / (abs(p[i]) + abs(p[i + 1])) * (t[i + 1] - t[i]))
    return (1.0 / (2.0 * float(np.median(np.diff(zcs))))) if len(zcs) >= 2 else 0.0


def main() -> None:
    t_all = time.perf_counter()
    n_gpu = torch.cuda.device_count() if (HAS_TORCH and torch.cuda.is_available()) else 0
    dev = "cuda:0" if n_gpu >= 1 else "cpu"
    dx_mm = 9.0 if n_gpu >= 1 else 25.0
    t_sw = T_RAMP_US * 1e-6
    t_ctrl = T_CTRL_US * 1e-6
    print(f"Aquarius Sec 15 High-Alpha (alpha={ALPHA:.0f}) 3D FSI | R=300mm d_ch=75mm L_ch=75mm d_rl=150mm Cw=2 | t_ramp={T_RAMP_US:.0f}us t_ctrl={T_CTRL_US:.0f}us | dx={dx_mm:.1f}mm", flush=True)

    # 1. Clock-synchronized 3D L_rail calibration (NEVER modify L_rl after last eval!)
    L_rl = 0.656
    f_p_est = 71.8
    cal_log = []
    for it in range(3):
        geom = build_geometry(L_rl, dx_mm * 1e-3)
        hw = compute_hw(f_p_est, 1.51 * f_p_est, ALPHA)
        sim = HighAlpha3DFSI(geom, hw, f_p_est, 1.51 * f_p_est, dev)
        dur_cal = 2.6 / f_p_est
        rs = sim.run_schedule(1.0, 1.0, [{"ctrl_bit": 1, "duration_s": dur_cal, "static_k": hw["k_open_Nm"]}], False, record_trace=True)
        ra = sim.run_schedule(0.0, 0.0, [{"ctrl_bit": 1, "duration_s": dur_cal, "static_k": hw["k_open_Nm"]}], False, p0_override=geom["p_anti_open"], record_trace=True)
        fp = extract_freq(rs["times_ms"], rs["p1_trace"]); fm = extract_freq(ra["times_ms"], ra["p1_trace"])
        hw_now = compute_hw(fp, fm, ALPHA)
        t_op_wkb = compute_wkb_t_open(fp, fm, hw_now["k_neck_Nm"], hw_now["k_open_Nm"], hw_now["k_closed_Nm"], t_sw)
        T_g_wkb = 2.0 * t_sw + t_op_wkb; T_clk = 1.0 / fp; ratio_T = T_g_wkb / T_clk
        drift = ra["stages"][-1]["energy_closure_err"]
        cal_log.append({"iter": it, "L_rail_mm": L_rl * 1e3, "f_p_Hz": fp, "f_m_Hz": fm, "mode_ratio": fm / fp,
                        "T_clk_ms": T_clk * 1e3, "T_gate_wkb_ms": T_g_wkb * 1e3, "T_gate_over_T_clk": ratio_T, "zero_drag_drift": drift})
        print(f"  [cal {it}] L_rl={L_rl*1e3:.2f}mm -> f+={fp:.3f}Hz, f-={fm:.3f}Hz (ratio={fm/fp:.5f}) | T_gate/T_clk={ratio_T:.5f} | drift={drift:.2e}", flush=True)
        f_p_est = fp
        if abs(ratio_T - 1.0) < 0.006 or it == 2:
            break
        if it == 0:
            L_rl += 0.25 * (ratio_T - 1.0)
        else:
            x0, y0 = cal_log[-2]["L_rail_mm"] * 1e-3, cal_log[-2]["T_gate_over_T_clk"] - 1.0
            x1, y1 = cal_log[-1]["L_rail_mm"] * 1e-3, cal_log[-1]["T_gate_over_T_clk"] - 1.0
            if abs(y1 - y0) > 1e-6:
                L_rl = max(0.50, min(0.75, x1 - max(-0.05, min(0.05, y1 * (x1 - x0) / (y1 - y0)))))

    best_cal = min(cal_log, key=lambda c: abs(c["T_gate_over_T_clk"] - 1.0))
    L_rl = best_cal["L_rail_mm"] * 1e-3; fp = best_cal["f_p_Hz"]; fm = best_cal["f_m_Hz"]; T_clk = 1.0 / fp
    geom = build_geometry(L_rl, dx_mm * 1e-3)
    hw = compute_hw(fp, fm, ALPHA)
    sim = HighAlpha3DFSI(geom, hw, fp, fm, dev)
    ov_net = eval_switch_overhead(hw, t_sw, t_ctrl)
    t_op_wkb = compute_wkb_t_open(fp, fm, hw["k_neck_Nm"], hw["k_open_Nm"], hw["k_closed_Nm"], t_sw)
    print(f"\n[DESIGN A-120] shape={geom['shape']}, n_fluid={geom['n_fluid']:,}, L_rl={L_rl*1e3:.2f}mm, "
          f"f+={fp:.3f}Hz, f-={fm:.3f}Hz, T_clk={T_clk*1e3:.4f}ms, G={hw['lever_G']:.1f}, m_add={hw['m_add_frac_pct']:.2f}% M_T, "
          f"E_sw={ov_net['E_sw_stored_fJ']:.2f}fJ, E_mech={ov_net['E_mech_zJ']:.3f}zJ, E_ctrl={ov_net['E_ctrl_zJ']:.3f}zJ", flush=True)

    # 2. Direct 3D 3-swap per-stage clock-pulse phase trim (minimize wrong + sep + |W_param|/E_0!)
    print("\n=== 2. DIRECT 3D 3-SWAP PER-STAGE PHASE TRIM (MINIMIZE E_wrong + E_sep + |W_param|/E_0) ===", flush=True)
    trim_log = []

    def eval_trim(off: float, tag: str) -> Dict[str, float]:
        t_op = t_op_wkb + off * 1e-6
        T_g = 2.0 * t_sw + t_op
        sts = [{"ctrl_bit": 1, "duration_s": T_g, "t_sw_s": t_sw, "t_open_s": t_op} for _ in range(3)]
        r = sim.run_schedule(1.0, 0.0, sts, True)
        s1, s2, s3 = r["stages"]
        loss_obj = s3["E_D1_over_E0"] + s3["E_sep_over_E0"] + abs(s3["W_param_cum_zJ"]) / E_0_SNR10_ZJ
        row = {
            "offset_us": off, "t_open_ms": t_op * 1e3, "T_gate_ms": T_g * 1e3, "T_gate_over_T_clk": T_g / T_clk,
            "E_target_k1_pct": 100.0 * s1["E_D2_over_E0"], "E_wrong_k1_pct": 100.0 * s1["E_D1_over_E0"], "E_sep_k1_pct": 100.0 * s1["E_sep_over_E0"],
            "E_target_k3_pct": 100.0 * s3["E_D2_over_E0"], "E_wrong_k3_pct": 100.0 * s3["E_D1_over_E0"], "E_sep_k3_pct": 100.0 * s3["E_sep_over_E0"],
            "W_param_k3_zJ": s3["W_param_cum_zJ"], "E_fl_k1_zJ": s1["E_diss_stage_zJ"], "trim_obj_pct": 100.0 * loss_obj,
        }
        trim_log.append(row)
        print(f"  [{tag:4s} {off:+5.0f}us] k1={row['E_target_k1_pct']:6.3f}% (wrg {row['E_wrong_k1_pct']:.3f}%) | "
              f"k3={row['E_target_k3_pct']:6.3f}% (wrg {row['E_wrong_k3_pct']:.3f}%, sep {row['E_sep_k3_pct']:.3f}%) | W3={row['W_param_k3_zJ']:+.3f}zJ | obj={row['trim_obj_pct']:.3f}%", flush=True)
        return row

    for off in (-120.0, -60.0, 0.0, 60.0, 120.0):
        eval_trim(off, "scan")
    best_coarse = min(trim_log, key=lambda x: x["trim_obj_pct"])
    for delta in (-30.0, 30.0):
        eval_trim(best_coarse["offset_us"] + delta, "fine")

    best_trim = min(trim_log, key=lambda x: x["trim_obj_pct"])
    t_op_opt = best_trim["t_open_ms"] * 1e-3
    T_gate_opt = best_trim["T_gate_ms"] * 1e-3
    print(f"  -> OPTIMAL 3D PHASE TRIM: offset={best_trim['offset_us']:+.0f}us, t_open={t_op_opt*1e3:.4f}ms, "
          f"T_gate={T_gate_opt*1e3:.4f}ms (T_gate/T_clk={T_gate_opt/T_clk:.5f}), k1={best_trim['E_target_k1_pct']:.3f}%, k3={best_trim['E_target_k3_pct']:.3f}% (obj={best_trim['trim_obj_pct']:.3f}%)", flush=True)

    # 3. Complete 3D Basis Characterization
    print("\n=== 3. COMPLETE 3D GATE BASIS CHARACTERIZATION (DESIGN A-120) ===", flush=True)
    basis_out = {}
    for label, a1, a2, cb in [("C1_10", 1.0, 0.0, 1), ("C1_11", 1.0, 1.0, 1), ("C1_1m1", 1.0, -1.0, 1), ("C0_10", 1.0, 0.0, 0), ("C0_11", 1.0, 1.0, 0)]:
        r = sim.run_schedule(a1, a2, [{"ctrl_bit": cb, "duration_s": T_gate_opt, "t_sw_s": t_sw, "t_open_s": t_op_opt}], True)
        s0 = r["stages"][0]
        basis_out[label] = s0
        print(f"  [{label:6s}] E_D1={s0['E_D1_over_E0']:.5f} E_D2={s0['E_D2_over_E0']:.5f} E_sep={s0['E_sep_over_E0']:.5f} "
              f"E_fl={s0['E_diss_stage_zJ']:.3f}zJ W_par={s0['W_param_stage_zJ']:+.3f}zJ p1={s0['probe_p1_norm']:+.4f} p2={s0['probe_p2_norm']:+.4f}", flush=True)

    E_idle_1w = 0.5 * basis_out["C0_11"]["E_diss_stage_zJ"]
    E_gate_10_tot = basis_out["C1_10"]["E_diss_stage_zJ"] + ov_net["E_sw_tot_zJ"]
    print(f"  -> Single CSWAP (1,0) total dissipation: {E_gate_10_tot:.3f} zJ ({E_gate_10_tot/E_LANDAUER_ZJ:.3f} kTln2) | 1-wire idle={E_idle_1w:.4f} zJ ({100*E_idle_1w/E_0_SNR10_ZJ:.4f}% E0)", flush=True)

    # 4. FULL k = 1..15 LIVE 3D CONSECUTIVE SWAP CHAINS (C = 1 AND C = 0)!
    print("\n=== 4. LIVE 3D MULTI-SWAP ERROR GROWTH (k = 1..15 CONSECUTIVE SWAPS) ===", flush=True)
    n_chain = 15 if n_gpu >= 1 else 3
    r_ch1 = sim.run_schedule(1.0, 0.0, [{"ctrl_bit": 1, "duration_s": T_gate_opt, "t_sw_s": t_sw, "t_open_s": t_op_opt} for _ in range(n_chain)], True)
    r_ch0 = sim.run_schedule(1.0, 0.0, [{"ctrl_bit": 0, "duration_s": T_gate_opt} for _ in range(n_chain)], True)

    chain_c1 = []
    for k, st in enumerate(r_ch1["stages"], start=1):
        e_exp = st["E_D2_over_E0"] if (k % 2 == 1) else st["E_D1_over_E0"]
        e_wrg = st["E_D1_over_E0"] if (k % 2 == 1) else st["E_D2_over_E0"]
        p_exp = abs(st["probe_p2_norm"]) if (k % 2 == 1) else abs(st["probe_p1_norm"])
        cum_tot = st["E_diss_cum_zJ"] + k * ov_net["E_sw_tot_zJ"]
        row = {
            "k_swaps": k, "modal_E_target_pct": 100.0 * e_exp, "modal_E_error_pct": 100.0 * (1.0 - e_exp),
            "modal_E_wrong_rail_pct": 100.0 * e_wrg, "modal_E_septum_pct": 100.0 * st["E_sep_over_E0"],
            "probe_target_amp_pct": 100.0 * p_exp, "E_fl_stage_zJ": st["E_diss_stage_zJ"], "E_fl_cum_zJ": st["E_diss_cum_zJ"],
            "W_param_cum_zJ": st["W_param_cum_zJ"], "E_tot_cum_zJ": cum_tot,
            "E_tot_per_swap_kTln2": (cum_tot / k) / E_LANDAUER_ZJ, "closure_err": st["energy_closure_err"],
        }
        chain_c1.append(row)
        print(f"  [C=1 k={k:2d}] E_target={row['modal_E_target_pct']:6.3f}% (err={row['modal_E_error_pct']:5.2f}%, wrg={row['modal_E_wrong_rail_pct']:5.3f}%, sep={row['modal_E_septum_pct']:4.2f}%) "
              f"probe={row['probe_target_amp_pct']:6.2f}% | E/k={row['E_tot_per_swap_kTln2']:.3f} kTln2 | W_cum={row['W_param_cum_zJ']:+.3f}zJ", flush=True)

    chain_c0 = []
    for k, st in enumerate(r_ch0["stages"], start=1):
        row = {
            "k_swaps": k, "modal_E_return_pct": 100.0 * st["E_D1_over_E0"], "modal_E_leak_pct": 100.0 * st["E_D2_over_E0"],
            "modal_E_isolation_pct": 100.0 * (1.0 - st["E_D2_over_E0"]), "E_fl_cum_zJ": st["E_diss_cum_zJ"],
            "E_tot_per_swap_kTln2": (st["E_diss_cum_zJ"] / k) / E_LANDAUER_ZJ,
        }
        chain_c0.append(row)
        if k in (1, 2, 3, 5, 7, 10, 15):
            print(f"  [C=0 k={k:2d}] E_ret={row['modal_E_return_pct']:6.3f}% leak={row['modal_E_leak_pct']:5.3f}% iso={row['modal_E_isolation_pct']:6.3f}% | E_cum={row['E_fl_cum_zJ']:6.3f}zJ", flush=True)

    # 5. Full End-to-End 3D FSI of S_1 (ALL 8 CASES) on Design A-120!
    print("\n=== 5. FULL END-TO-END 3D FSI OF S_1 ON DESIGN A-120 — ALL 8 CASES ===", flush=True)
    rY_cache = {}
    for cc in (0, 1):
        rY_cache[cc] = sim.run_schedule(0.0, 1.0, [{"ctrl_bit": cc, "duration_s": T_gate_opt, "t_sw_s": t_sw, "t_open_s": t_op_opt}], True)["stages"][0]

    s1_cases = []
    for p0_b in (0, 1):
        for p1_b in (0, 1):
            for a0_b in (0, 1):
                root_ideal = p1_b if a0_b == 1 else p0_b
                if p0_b == 0 and p1_b == 0:
                    z_st = {"E_D1_over_E0": 0.0, "E_D2_over_E0": 0.0, "E_sep_over_E0": 0.0, "E_tot_over_E0": 0.0,
                            "E_diss_stage_zJ": 0.0, "E_diss_cum_zJ": 0.0, "W_param_stage_zJ": 0.0, "W_param_cum_zJ": 0.0,
                            "probe_p1_norm": 0.0, "probe_p2_norm": 0.0, "energy_closure_err": 0.0}
                    sP1, sP2, sP3 = z_st, z_st, z_st
                else:
                    st_P = [
                        {"ctrl_bit": a0_b, "duration_s": T_gate_opt, "t_sw_s": t_sw, "t_open_s": t_op_opt},
                        {"ctrl_bit": 0, "duration_s": T_clk},
                        {"ctrl_bit": a0_b, "duration_s": T_gate_opt, "t_sw_s": t_sw, "t_open_s": t_op_opt},
                    ]
                    sP1, sP2, sP3 = sim.run_schedule(float(p0_b), float(p1_b), st_P, True)["stages"]

                E_root_3d = sP1["E_D1_over_E0"]
                p_root_3d = abs(sP1["probe_p1_norm"])
                c_copy_phys = 1 if p_root_3d >= 0.5 else 0
                assert c_copy_phys == root_ideal
                sY = rY_cache[c_copy_phys]

                copy_E_fid_pct = 100.0 * (sY["E_D1_over_E0"] if root_ideal == 1 else sY["E_D2_over_E0"])
                copy_E_leak_pct = 100.0 * (sY["E_D2_over_E0"] if root_ideal == 1 else sY["E_D1_over_E0"])
                copy_probe_fid_pct = 100.0 * (abs(sY["probe_p1_norm"]) if root_ideal == 1 else abs(sY["probe_p2_norm"]))

                E_prog_init = float(p0_b + p1_b)
                E_P0_end, E_P1_end = sP3["E_D1_over_E0"], sP3["E_D2_over_E0"]
                if E_prog_init > 0.0:
                    prog_restored_E_pct = 100.0 * ((E_P0_end if p0_b == 1 else 0.0) + (E_P1_end if p1_b == 1 else 0.0)) / E_prog_init
                    prog_wrong_E_pct = 100.0 * ((E_P0_end if p0_b == 0 else 0.0) + (E_P1_end if p1_b == 0 else 0.0)) / E_prog_init
                else:
                    prog_restored_E_pct = 100.0; prog_wrong_E_pct = 100.0 * (E_P0_end + E_P1_end)

                E_sw_comp = ov_net["E_sw_tot_zJ"] if a0_b == 1 else 0.0
                E_sw_uncomp = ov_net["E_sw_tot_zJ"] if a0_b == 1 else 0.0
                E_sw_copy = eval_switch_overhead(hw, t_sw, t_ctrl, ctrl_energy_scale=E_root_3d)["E_sw_tot_zJ"] if c_copy_phys == 1 else 0.0
                E_cyc_act = sP1["E_diss_stage_zJ"] + sP2["E_diss_stage_zJ"] + sP3["E_diss_stage_zJ"] + sY["E_diss_stage_zJ"] + E_sw_comp + E_sw_copy + E_sw_uncomp
                E_in_hold = (3.0 * E_idle_1w) if a0_b == 1 else 0.0

                row = {
                    "program": f"{p0_b}{p1_b}", "p0": p0_b, "p1": p1_b, "a0": a0_b, "root_ideal": root_ideal,
                    "copy_E_fidelity_pct": copy_E_fid_pct, "copy_E_leak_pct": copy_E_leak_pct, "copy_probe_fidelity_pct": copy_probe_fid_pct,
                    "prog_restored_E_pct": prog_restored_E_pct, "prog_wrong_E_pct": prog_wrong_E_pct,
                    "P0_end_probe": abs(sP3["probe_p1_norm"]), "P1_end_probe": abs(sP3["probe_p2_norm"]),
                    "W_param_P_cum_zJ": sP3["W_param_cum_zJ"], "W_param_Y_zJ": sY["W_param_stage_zJ"],
                    "E_cycle_active_zJ": E_cyc_act, "E_cycle_active_kTln2": E_cyc_act / E_LANDAUER_ZJ,
                    "E_per_cswap_active_kTln2": (E_cyc_act / 3.0) / E_LANDAUER_ZJ,
                    "E_input_hold_zJ": E_in_hold, "E_cycle_total_with_in_kTln2": (E_cyc_act + E_in_hold) / E_LANDAUER_ZJ,
                    "E_per_cswap_with_in_kTln2": ((E_cyc_act + E_in_hold) / 3.0) / E_LANDAUER_ZJ,
                    "closure_err_P": sP3["energy_closure_err"], "closure_err_Y": sY["energy_closure_err"],
                }
                s1_cases.append(row)
                print(f"  [p={p0_b}{p1_b}, a={a0_b} -> root={root_ideal}] copy_E={copy_E_fid_pct:6.2f}% (lk {copy_E_leak_pct:4.2f}%) | "
                      f"prog_E={prog_restored_E_pct:6.2f}% (err {prog_wrong_E_pct:4.2f}%) | "
                      f"E_cyc={E_cyc_act:5.3f}zJ ({row['E_cycle_active_kTln2']:.3f} kTln2, {row['E_per_cswap_active_kTln2']:.3f}/CSWAP) "
                      f"W_P={sP3['W_param_cum_zJ']:+.2f}zJ err={max(sP3['energy_closure_err'], sY['energy_closure_err']):.1e}", flush=True)

    out = {
        "landauer_300K_zJ": E_LANDAUER_ZJ, "E_0_SNR10_zJ": E_0_SNR10_ZJ,
        "design": {"name": "Design_A_120", "R_mm": R_M*1e3, "d_ch_mm": D_CH*1e3, "L_ch_mm": L_CH*1e3, "d_rail_mm": D_RL*1e3, "C_wall_factor": CW, "alpha": ALPHA, "t_ramp_us": T_RAMP_US, "t_ctrl_us": T_CTRL_US},
        "dx_mm": dx_mm, "grid_shape": list(geom["shape"]), "n_fluid_voxels": geom["n_fluid"],
        "calibration": cal_log,
        "calibrated_gate": {
            "L_rail_3d_mm": L_rl * 1e3, "f_plus_3d_Hz": fp, "f_minus_3d_Hz": fm, "mode_ratio_3d": fm / fp,
            "T_clk_ms": T_clk * 1e3, "t_open_opt_ms": t_op_opt * 1e3, "T_gate_opt_ms": T_gate_opt * 1e3,
            "trim_offset_us": best_trim["offset_us"], "zero_drag_fsi_drift": best_cal["zero_drag_drift"],
            "hardware": hw, "switch_overhead": ov_net,
            "single_cswap_10_E_tot_zJ": E_gate_10_tot, "single_cswap_10_kTln2": E_gate_10_tot / E_LANDAUER_ZJ,
            "E_idle_hold_1wire_zJ": E_idle_1w,
        },
        "phase_trim_log": trim_log,
        "basis_3d": basis_out,
        "error_growth_c1_3d_1to15": chain_c1,
        "error_growth_c0_3d_1to15": chain_c0,
        "S1_full_3d_all_8_cases": s1_cases,
        "S1_summary": {
            "mean_E_cycle_active_zJ": float(np.mean([c["E_cycle_active_zJ"] for c in s1_cases])),
            "mean_E_cycle_active_kTln2": float(np.mean([c["E_cycle_active_kTln2"] for c in s1_cases])),
            "mean_E_per_cswap_active_kTln2": float(np.mean([c["E_per_cswap_active_kTln2"] for c in s1_cases])),
            "max_E_per_cswap_active_kTln2": float(np.max([c["E_per_cswap_active_kTln2"] for c in s1_cases])),
            "mean_E_per_cswap_with_in_kTln2": float(np.mean([c["E_per_cswap_with_in_kTln2"] for c in s1_cases])),
            "min_copy_E_fidelity_pct": float(np.min([c["copy_E_fidelity_pct"] for c in s1_cases])),
            "mean_copy_E_fidelity_pct": float(np.mean([c["copy_E_fidelity_pct"] for c in s1_cases])),
            "min_prog_restored_E_pct": float(np.min([c["prog_restored_E_pct"] for c in s1_cases])),
            "mean_prog_restored_E_pct": float(np.mean([c["prog_restored_E_pct"] for c in s1_cases])),
            "max_closure_err": float(np.max([max(c["closure_err_P"], c["closure_err_Y"]) for c in s1_cases])),
        },
        "total_wall_time_s": time.perf_counter() - t_all,
    }
    Path("a15_s3_high_alpha_3d_results.json").write_text(
        json.dumps(out, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    )
    print(f"\nALL SECTION 15 3D FSI DONE in {out['total_wall_time_s']:.1f}s -> a15_s3_high_alpha_3d_results.json", flush=True)


if __name__ == "__main__":
    main()
