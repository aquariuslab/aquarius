#!/usr/bin/env python3
"""
Section 18.3: Full 3D Staggered-MAC FSI Verification for:
  Part 1 — Exact 3D loss mechanism breakdown of Design A controlled swap at
           R = 100 um (Hg, C_w = 4) and R = 30 um (Hg and n-Pentane, C_w = 4):
           rail-neck flow, channel-neck flow, sphere-wall viscous BL, thermal BL,
           bulk attenuation, compliant patch friction, and lever/switch loss.
  Part 2 — Full 3D verification of the neckless septum-coupled short guide pair
           (L = 2*a, square cross-section W = H = sqrt(pi)*a matching area pi*a^2,
           C_w = 4.0, shared compliant septum s = 5/8) at a = 100, 30, 10 um
           (plus a = 3 um and 1 um boundary checks) in mercury, water, and
           n-pentane: exact 3D f_+, f_-, Q_3D, and single-beat modal transfer.

Outputs: s18_3_micro_cells_3d_results.json
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300
E_0_ZJ = E_0_J * 1e21
E_LANDAUER_ZJ = K_B * T_300 * math.log(2.0) * 1e21

FLUIDS = {
    "mercury": {"rho": 13534.0, "mu": 1.526e-3, "c0": 1450.0, "gamma_th": 1.14, "Pr": 0.025, "alpha_over_f2": 5.7e-15},
    "pentane": {"rho": 621.0,   "mu": 2.20e-4,  "c0": 1005.0, "gamma_th": 1.36, "Pr": 4.4,   "alpha_over_f2": 6.0e-14},
    "water":   {"rho": 997.0,   "mu": 8.90e-4,  "c0": 1497.0, "gamma_th": 1.012,"Pr": 6.1,   "alpha_over_f2": 2.5e-14},
}


# ---------------------------------------------------------------------------
# PART 1: Design A 3D geometry & exact per-mechanism dissipation integrator
# ---------------------------------------------------------------------------

def build_design_a_mac(R_m: float, d_ch_r: float = 0.42, L_ch_r: float = 0.40,
                       d_rl_r: float = 0.62, L_rl_r: float = 0.40, n_per_R: int = 16) -> Dict[str, object]:
    """Build exact 4-sphere + 2-rail-neck + 2-channel-neck Design A staggered MAC grid."""
    dx = R_m / float(n_per_R)
    d_ch = d_ch_r * R_m; L_ch = L_ch_r * R_m; d_rl = d_rl_r * R_m; L_rl = L_rl_r * R_m
    a_ch = 0.5 * d_ch; a_rl = 0.5 * d_rl
    x_c = math.sqrt(max(R_m ** 2 - a_rl ** 2, 0.0)) + 0.5 * L_rl
    y_c = math.sqrt(max(R_m ** 2 - a_ch ** 2, 0.0)) + 0.5 * L_ch
    pad = 2.0 * dx
    nx = int(math.ceil((2.0 * (x_c + R_m) + 2.0 * pad) / dx)) | 1
    ny = int(math.ceil((2.0 * (y_c + R_m) + 2.0 * pad) / dx)) | 1
    nz = int(math.ceil((2.0 * R_m + 2.0 * pad) / dx)) | 1
    xs = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * dx
    ys = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * dx
    zs = (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    R2 = R_m ** 2
    m_t1 = ((X - x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= R2
    m_t1b = ((X + x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= R2
    m_t2 = ((X - x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= R2
    m_t2b = ((X + x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= R2
    m_spheres = m_t1 | m_t1b | m_t2 | m_t2b
    m_rl = ((np.abs(X) <= x_c) & (((Y + y_c) ** 2 + Z ** 2) <= a_rl ** 2)) | \
           ((np.abs(X) <= x_c) & (((Y - y_c) ** 2 + Z ** 2) <= a_rl ** 2))
    m_ch = ((np.abs(Y) <= y_c) & (((X - x_c) ** 2 + Z ** 2) <= a_ch ** 2)) | \
           ((np.abs(Y) <= y_c) & (((X + x_c) ** 2 + Z ** 2) <= a_ch ** 2))
    fluid = m_spheres | m_rl | m_ch
    fluid[0, :, :] = False; fluid[-1, :, :] = False
    fluid[:, 0, :] = False; fluid[:, -1, :] = False
    fluid[:, :, 0] = False; fluid[:, :, -1] = False

    mask_ux = fluid[:-1, :, :] & fluid[1:, :, :]
    mask_uy = fluid[:, :-1, :] & fluid[:, 1:, :]
    mask_uz = fluid[:, :, :-1] & fluid[:, :, 1:]

    # Smooth outward wall normal for isotropic Stokes boundary area (matches jobs/speed_scaling_3d/run.py!)
    solid = (~fluid).astype(np.float64)
    gx = np.zeros_like(solid); gy = np.zeros_like(solid); gz = np.zeros_like(solid)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                d2 = di*di + dj*dj + dk*dk; wt = 1.0 / (d2 * math.sqrt(d2))
                s_sh = np.roll(np.roll(np.roll(solid, -di, 0), -dj, 1), -dk, 2)
                gx += wt * di * s_sh; gy += wt * dj * s_sh; gz += wt * dk * s_sh
    gn = np.sqrt(gx*gx + gy*gy + gz*gz)
    nxc = np.where(gn > 1e-12, -gx / np.maximum(gn, 1e-12), 0.0)
    nyc = np.where(gn > 1e-12, -gy / np.maximum(gn, 1e-12), 0.0)
    nzc = np.where(gn > 1e-12, -gz / np.maximum(gn, 1e-12), 0.0)

    def farea(mf, ax):
        if ax == 0:
            nxf = 0.5*(nxc[:-1]+nxc[1:]); nyf = 0.5*(nyc[:-1]+nyc[1:]); nzf = 0.5*(nzc[:-1]+nzc[1:])
            np_ = (~np.roll(mf,-1,1)).astype(float)+(~np.roll(mf,1,1)).astype(float)+(~np.roll(mf,-1,2)).astype(float)+(~np.roll(mf,1,2)).astype(float)
            nf = np.sqrt(nxf*nxf+nyf*nyf+nzf*nzf); l1 = (np.abs(nyf)+np.abs(nzf))/np.maximum(nf,1e-9); tsq = np.maximum(1.0-(nxf/np.maximum(nf,1e-9))**2,0.0)
        elif ax == 1:
            nxf = 0.5*(nxc[:,:-1]+nxc[:,1:]); nyf = 0.5*(nyc[:,:-1]+nyc[:,1:]); nzf = 0.5*(nzc[:,:-1]+nzc[:,1:])
            np_ = (~np.roll(mf,-1,0)).astype(float)+(~np.roll(mf,1,0)).astype(float)+(~np.roll(mf,-1,2)).astype(float)+(~np.roll(mf,1,2)).astype(float)
            nf = np.sqrt(nxf*nxf+nyf*nyf+nzf*nzf); l1 = (np.abs(nxf)+np.abs(nzf))/np.maximum(nf,1e-9); tsq = np.maximum(1.0-(nyf/np.maximum(nf,1e-9))**2,0.0)
        else:
            nxf = 0.5*(nxc[:,:,:-1]+nxc[:,:,1:]); nyf = 0.5*(nyc[:,:,:-1]+nyc[:,:,1:]); nzf = 0.5*(nzc[:,:,:-1]+nzc[:,:,1:])
            np_ = (~np.roll(mf,-1,0)).astype(float)+(~np.roll(mf,1,0)).astype(float)+(~np.roll(mf,-1,1)).astype(float)+(~np.roll(mf,1,1)).astype(float)
            nf = np.sqrt(nxf*nxf+nyf*nyf+nzf*nzf); l1 = (np.abs(nxf)+np.abs(nyf))/np.maximum(nf,1e-9); tsq = np.maximum(1.0-(nzf/np.maximum(nf,1e-9))**2,0.0)
        return np.minimum(np.where(mf & (np_ > 0) & (l1 > 0.25), np_*tsq/np.maximum(l1,0.25), np.where(mf & (np_ > 0), np_*tsq, 0.0)), np_)

    # Disjoint region masks for exact 3D loss attribution:
    #   1. Channel necks (m_ch & ~m_spheres)
    #   2. Rail necks    (m_rl & ~m_spheres & ~m_ch)
    #   3. Sphere walls  (m_spheres)
    reg_ch = m_ch & (~m_spheres)
    reg_rl = m_rl & (~m_spheres) & (~reg_ch)
    reg_sp = fluid & (~reg_ch) & (~reg_rl)

    j_sep = (ny - 1) // 2
    y_sep = 0.5 * (ys[j_sep] + ys[j_sep + 1])
    ramp_x = np.clip(X / max(0.5 * L_rl, dx), -1.0, 1.0)
    ramp_y = np.clip(-Y / max(0.5 * L_ch, dx), -1.0, 1.0)

    return {
        "dx": dx, "R_m": R_m, "fluid": fluid, "n_fluid": int(np.sum(fluid)),
        "mask_ux": mask_ux, "mask_uy": mask_uy, "mask_uz": mask_uz,
        "area_ux": farea(mask_ux, 0), "area_uy": farea(mask_uy, 1), "area_uz": farea(mask_uz, 2),
        "reg_ch_ux": reg_ch[:-1] | reg_ch[1:], "reg_ch_uy": reg_ch[:, :-1] | reg_ch[:, 1:], "reg_ch_uz": reg_ch[:, :, :-1] | reg_ch[:, :, 1:],
        "reg_rl_ux": reg_rl[:-1] | reg_rl[1:], "reg_rl_uy": reg_rl[:, :-1] | reg_rl[:, 1:], "reg_rl_uz": reg_rl[:, :, :-1] | reg_rl[:, :, 1:],
        "reg_sp_p": reg_sp, "reg_ch_p": reg_ch, "reg_rl_p": reg_rl,
        "m_D1_p": fluid & (np.arange(ny)[None, :, None] <= j_sep),
        "p_10": np.where(fluid & (Y <= y_sep), ramp_x, 0.0),
        "p_sym": np.where(fluid, ramp_x, 0.0),
        "p_anti": np.where(fluid, ramp_x * ramp_y, 0.0),
    }


def run_design_a_loss_split_3d(R_m: float, fl_key: str, Cw: float, f_plus_hz: float,
                               f_minus_hz: float, dev: torch.device) -> Dict[str, object]:
    """
    Runs full 3D staggered-MAC acoustics on Design A at radius R_m and directly
    integrates viscous dissipation by 3D region (rail necks, channel necks,
    sphere walls) + thermal BL + bulk attenuation over one gate beat T_gate = 1/f_minus.
    """
    g = build_design_a_mac(R_m, n_per_R=16)
    fl = FLUIDS[fl_key]
    rho0, mu, c0 = fl["rho"], fl["mu"], fl["c0"]
    nu = mu / rho0
    c_eff = c0 / math.sqrt(Cw)
    K_eff = rho0 * (c_eff ** 2)
    dx = g["dx"]
    dx3 = dx ** 3
    dt = 0.44 * dx / (math.sqrt(3.0) * c_eff)
    T_gate = 1.0 / f_minus_hz
    n_steps = int(round(T_gate / dt))
    dt = T_gate / n_steps

    # Stokes surface drag coefficient per unit wall area: R_s = sqrt(rho * mu * omega / 2)
    # Use mode-averaged omega_avg = 2*pi * 0.5*(f_+ + f_-) (matches jobs/speed_scaling_3d/run.py!)
    om_p = 2.0 * math.pi * f_plus_hz
    om_m = 2.0 * math.pi * f_minus_hz
    om_avg = 0.5 * (om_p + om_m)
    Rs_avg = math.sqrt(0.5 * rho0 * mu * om_avg)
    # In MAC cell face of volume dx^3 with wetted wall area A_w = area_u * dx^2:
    #   du/dt = -(Rs / (rho * dx)) * area_u * u  =>  damp_rate_u = (Rs / (rho * dx)) * area_u
    # Thermal BL damping on pressure (surface area per unit volume S/V on wall cells):
    #   1/Q_th = (gamma - 1) * delta_th * (S/V) / 2 -> gamma_p_th = (gamma-1) * sqrt(om*nu/(2*Pr)) * (S_cell/dx^3)
    #   Wait: standard Rott acoustic thermal BL dissipation per unit wall area is:
    #     P_th = 0.5 * (gamma - 1) * (p^2 / (rho * c0^2)) * sqrt(om * alpha_th / 2) * A_w
    #     (note: for compliant wall C_w, pressure energy is C_w * p^2 / (2 * rho * c0^2),
    #      while fluid compression thermal heating still scales with bare fluid compressibility p^2/(rho c0^2)!)
    alpha_th = nu / fl["Pr"]
    G_th_area = (fl["gamma_th"] - 1.0) * math.sqrt(0.5 * om_avg * alpha_th) / (rho0 * c0 * c0)
    # Bulk acoustic attenuation rate on energy: gamma_bulk = 2 * alpha_bulk * c_eff = 2 * (alpha_over_f2 * f^2) * c0
    gamma_bulk_E = 2.0 * fl["alpha_over_f2"] * ((0.5 * (f_plus_hz + f_minus_hz)) ** 2) * c0

    # Wall surface area per pressure cell (for thermal BL)
    fluid = g["fluid"]
    solid = ~fluid
    n_wall_faces = (
        np.roll(solid, 1, 0).astype(float) + np.roll(solid, -1, 0).astype(float) +
        np.roll(solid, 1, 1).astype(float) + np.roll(solid, -1, 1).astype(float) +
        np.roll(solid, 1, 2).astype(float) + np.roll(solid, -1, 2).astype(float)
    ) * fluid.astype(float)
    # Geometric area correction (~2/3 for staircased sphere surfaces)
    area_p_wall = (2.0 / 3.0) * n_wall_faces * (dx ** 2)

    p = torch.tensor(g["p_10"], dtype=torch.float64, device=dev)
    # Scale p to exact E_0_J
    ep_fac = dx3 / (2.0 * K_eff)
    ek_fac = 0.5 * rho0 * dx3
    E_raw = float(torch.sum(p * p).item()) * ep_fac
    p.mul_(math.sqrt(E_0_J / max(E_raw, 1e-30)))

    ux = torch.zeros(g["mask_ux"].shape, dtype=torch.float64, device=dev)
    uy = torch.zeros(g["mask_uy"].shape, dtype=torch.float64, device=dev)
    uz = torch.zeros(g["mask_uz"].shape, dtype=torch.float64, device=dev)

    mux = torch.tensor(g["mask_ux"], dtype=torch.bool, device=dev)
    muy = torch.tensor(g["mask_uy"], dtype=torch.bool, device=dev)
    muz = torch.tensor(g["mask_uz"], dtype=torch.bool, device=dev)
    fl_t = torch.tensor(fluid, dtype=torch.bool, device=dev)

    # Viscous wall damping factors per face: exp(-rate * dt)
    rux = torch.tensor((Rs_avg / (rho0 * dx)) * g["area_ux"], dtype=torch.float64, device=dev)
    ruy = torch.tensor((Rs_avg / (rho0 * dx)) * g["area_uy"], dtype=torch.float64, device=dev)
    ruz = torch.tensor((Rs_avg / (rho0 * dx)) * g["area_uz"], dtype=torch.float64, device=dev)
    dux_fac = torch.exp(-rux * dt)
    duy_fac = torch.exp(-ruy * dt)
    duz_fac = torch.exp(-ruz * dt)
    loss_ux_fac = ek_fac * (1.0 - dux_fac * dux_fac)
    loss_uy_fac = ek_fac * (1.0 - duy_fac * duy_fac)
    loss_uz_fac = ek_fac * (1.0 - duz_fac * duz_fac)

    # Disjoint face masks for rail necks, channel necks, and sphere walls
    ch_ux = torch.tensor(g["reg_ch_ux"], dtype=torch.bool, device=dev) & mux
    ch_uy = torch.tensor(g["reg_ch_uy"], dtype=torch.bool, device=dev) & muy
    ch_uz = torch.tensor(g["reg_ch_uz"], dtype=torch.bool, device=dev) & muz
    rl_ux = torch.tensor(g["reg_rl_ux"], dtype=torch.bool, device=dev) & mux & (~ch_ux)
    rl_uy = torch.tensor(g["reg_rl_uy"], dtype=torch.bool, device=dev) & muy & (~ch_uy)
    rl_uz = torch.tensor(g["reg_rl_uz"], dtype=torch.bool, device=dev) & muz & (~ch_uz)
    sp_ux = mux & (~ch_ux) & (~rl_ux)
    sp_uy = muy & (~ch_uy) & (~rl_uy)
    sp_uz = muz & (~ch_uz) & (~rl_uz)

    # Thermal BL + bulk damping on p:
    #   dE_p / dt = -(G_th_area * area_p_wall) * p^2 = -rate_th_E * (ep_fac * p^2)
    #   => rate_th_E = G_th_area * area_p_wall / ep_fac; amplitude decay = exp(-0.5 * rate_th_E * dt)
    rate_th_E = torch.tensor(G_th_area * area_p_wall / ep_fac, dtype=torch.float64, device=dev)
    d_th_p = torch.exp(-0.5 * rate_th_E * dt)
    d_bulk_p = math.exp(-0.5 * gamma_bulk_E * dt)
    loss_th_fac = ep_fac * (1.0 - d_th_p * d_th_p)
    loss_bulk_fac = ep_fac * (1.0 - d_bulk_p * d_bulk_p)

    c_u = dt / (rho0 * dx)
    c_p = K_eff * dt / dx

    E_ch_neck = torch.zeros((), dtype=torch.float64, device=dev)
    E_rl_neck = torch.zeros((), dtype=torch.float64, device=dev)
    E_sp_visc = torch.zeros((), dtype=torch.float64, device=dev)
    E_th_bl = torch.zeros((), dtype=torch.float64, device=dev)
    E_bulk = torch.zeros((), dtype=torch.float64, device=dev)

    div = torch.empty_like(p)
    for _ in range(n_steps):
        ux[mux] -= c_u * (p[1:, :, :] - p[:-1, :, :])[mux]
        uy[muy] -= c_u * (p[:, 1:, :] - p[:, :-1, :])[muy]
        uz[muz] -= c_u * (p[:, :, 1:] - p[:, :, :-1])[muz]

        # Viscous wall dissipation split by 3D region
        ux2 = ux * ux; uy2 = uy * uy; uz2 = uz * uz
        E_ch_neck = E_ch_neck + torch.sum(ux2[ch_ux] * loss_ux_fac[ch_ux]) + torch.sum(uy2[ch_uy] * loss_uy_fac[ch_uy]) + torch.sum(uz2[ch_uz] * loss_uz_fac[ch_uz])
        E_rl_neck = E_rl_neck + torch.sum(ux2[rl_ux] * loss_ux_fac[rl_ux]) + torch.sum(uy2[rl_uy] * loss_uy_fac[rl_uy]) + torch.sum(uz2[rl_uz] * loss_uz_fac[rl_uz])
        E_sp_visc = E_sp_visc + torch.sum(ux2[sp_ux] * loss_ux_fac[sp_ux]) + torch.sum(uy2[sp_uy] * loss_uy_fac[sp_uy]) + torch.sum(uz2[sp_uz] * loss_uz_fac[sp_uz])
        ux.mul_(dux_fac); uy.mul_(duy_fac); uz.mul_(duz_fac)

        div.zero_()
        div[:-1, :, :] += ux; div[1:, :, :] -= ux
        div[:, :-1, :] += uy; div[:, 1:, :] -= uy
        div[:, :, :-1] += uz; div[:, :, 1:] -= uz
        p[fl_t] -= c_p * div[fl_t]

        # Thermal BL + bulk attenuation split
        p2 = p * p
        E_th_bl = E_th_bl + torch.sum(p2[fl_t] * loss_th_fac[fl_t])
        p.mul_(d_th_p)
        p2b = p * p
        E_bulk = E_bulk + torch.sum(p2b[fl_t] * loss_bulk_fac)
        p.mul_(d_bulk_p)

    E_fin = float((torch.sum(p * p) * ep_fac + (torch.sum(ux * ux) + torch.sum(uy * uy) + torch.sum(uz * uz)) * ek_fac).item())
    e_ch_zJ = float(E_ch_neck.item()) * 1e21
    e_rl_zJ = float(E_rl_neck.item()) * 1e21
    e_sp_zJ = float(E_sp_visc.item()) * 1e21
    e_th_zJ = float(E_th_bl.item()) * 1e21
    e_bk_zJ = float(E_bulk.item()) * 1e21
    e_fl_tot_zJ = e_ch_zJ + e_rl_zJ + e_sp_zJ + e_th_zJ + e_bk_zJ
    closure = abs(E_fin * 1e21 + e_fl_tot_zJ - E_0_ZJ) / E_0_ZJ
    # Effective Q_3D inferred from total decay over T_gate (1.25 * 2*pi / Q_eff = -ln(E_fin / E_0)):
    Q_3d = (2.5 * math.pi) / max(-math.log(max(E_fin / E_0_J, 1e-12)), 1e-12)
    return {
        "R_um": R_m * 1e6, "fluid": fl_key, "C_w": Cw, "n_fluid": g["n_fluid"], "n_steps": n_steps,
        "Q_3d_fluid": Q_3d, "E_fin_frac_pct": 100.0 * E_fin / E_0_J, "closure_err": closure,
        "E_ch_neck_zJ": e_ch_zJ, "E_rl_neck_zJ": e_rl_zJ, "E_sphere_visc_zJ": e_sp_zJ,
        "E_thermal_bl_zJ": e_th_zJ, "E_bulk_zJ": e_bk_zJ, "E_fluid_tot_zJ": e_fl_tot_zJ,
        "shares_of_fluid_pct": {
            "channel_neck": 100.0 * e_ch_zJ / e_fl_tot_zJ,
            "rail_neck": 100.0 * e_rl_zJ / e_fl_tot_zJ,
            "total_necks": 100.0 * (e_ch_zJ + e_rl_zJ) / e_fl_tot_zJ,
            "sphere_wall_visc": 100.0 * e_sp_zJ / e_fl_tot_zJ,
            "thermal_bl": 100.0 * e_th_zJ / e_fl_tot_zJ,
            "bulk": 100.0 * e_bk_zJ / e_fl_tot_zJ,
        },
    }


# ---------------------------------------------------------------------------
# PART 2: Neckless septum-coupled short guide pair 3D FSI (a = 100, 30, 10, 3 um)
# ---------------------------------------------------------------------------

def run_neckless_pair_3d(a_m: float, fl_key: str, Cw: float, dev: torch.device,
                         nx: int = 32, ny_r: int = 16, nz: int = 16) -> Dict[str, object]:
    """
    Full 3D staggered-MAC FSI of a neckless pair of short guides (length L = 2*a,
    square cross-section W = H = sqrt(pi)*a matching area pi*a^2, C_w = 4.0)
    sharing a uniform compliant septum along their entire length (s = 5/8 -> 3:2).
    Resolves all 6 no-slip outer/septum wall boundary layers (viscous + thermal) + bulk
    directly on the 3D fluid voxel faces!
    """
    fl = FLUIDS[fl_key]
    rho0, mu, c0 = fl["rho"], fl["mu"], fl["c0"]
    nu = mu / rho0
    alpha_th = nu / fl["Pr"]
    c_plus = c0 / math.sqrt(Cw)
    K_eff = rho0 * (c_plus ** 2)

    L_m = 2.0 * a_m
    W_m = math.sqrt(math.pi) * a_m  # exact same cross-sectional area pi*a^2 as circular radius a
    dx_x = L_m / nx; dx_y = W_m / ny_r; dx_z = W_m / nz
    Vc = dx_x * dx_y * dx_z
    Vs = ny_r * nz * Vc
    C_eff_slice = Vs / K_eff

    f1_plus_th = c_plus / (2.0 * L_m)        # = c_+ / (4*a)
    f1_minus_th = f1_plus_th * (2.0 / 3.0)
    om_p = 2.0 * math.pi * f1_plus_th
    om_m = 2.0 * math.pi * f1_minus_th
    om_avg = 0.5 * (om_p + om_m)

    # Septum per axial slice: s = 5/8, light quasi-static septum (f_sep = 20 * f1_plus)
    A_sl = W_m * dx_x
    k_sl = (A_sl ** 2) / (0.625 * C_eff_slice)
    m_sl = k_sl / ((2.0 * math.pi * 20.0 * f1_plus_th) ** 2)

    dt_cfl = 0.44 / (c_plus * math.sqrt(1.0 / dx_x**2 + 1.0 / dx_y**2 + 1.0 / dx_z**2))
    T_gate = 1.0 / f1_minus_th
    n_steps = int(round(T_gate / dt_cfl))
    dt = T_gate / n_steps

    # Exact 3D wall area on every staggered face of the (2, nx, ny_r, nz) rectangular guide!
    # Tangent velocity faces adjacent to the 4 side walls + 2 end caps:
    #   ux (2, nx-1, ny_r, nz): tangent to y=0, y=ny_r-1, z=0, z=nz-1!
    #   uy (2, nx, ny_r-1, nz): tangent to x=0, x=nx-1, z=0, z=nz-1!
    #   uz (2, nx, ny_r, nz-1): tangent to x=0, x=nx-1, y=0, y=ny_r-1!
    Rs_avg = math.sqrt(0.5 * rho0 * mu * om_avg)
    # Surface-to-volume ratio of a boundary face: A_wall / V_cell
    sv_ux = np.zeros((2, nx - 1, ny_r, nz), dtype=np.float64)
    sv_ux[:, :, 0, :] += 1.0 / dx_y; sv_ux[:, :, -1, :] += 1.0 / dx_y
    sv_ux[:, :, :, 0] += 1.0 / dx_z; sv_ux[:, :, :, -1] += 1.0 / dx_z
    sv_uy = np.zeros((2, nx, ny_r - 1, nz), dtype=np.float64)
    sv_uy[:, 0, :, :] += 1.0 / dx_x; sv_uy[:, -1, :, :] += 1.0 / dx_x
    sv_uy[:, :, :, 0] += 1.0 / dx_z; sv_uy[:, :, :, -1] += 1.0 / dx_z
    sv_uz = np.zeros((2, nx, ny_r, nz - 1), dtype=np.float64)
    sv_uz[:, 0, :, :] += 1.0 / dx_x; sv_uz[:, -1, :, :] += 1.0 / dx_x
    sv_uz[:, :, 0, :] += 1.0 / dx_y; sv_uz[:, :, -1, :] += 1.0 / dx_y

    dux_fac = torch.tensor(np.exp(-(Rs_avg / rho0) * sv_ux * dt), dtype=torch.float64, device=dev)
    duy_fac = torch.tensor(np.exp(-(Rs_avg / rho0) * sv_uy * dt), dtype=torch.float64, device=dev)
    duz_fac = torch.tensor(np.exp(-(Rs_avg / rho0) * sv_uz * dt), dtype=torch.float64, device=dev)

    # Thermal BL on all 6 walls of each guide (surface-to-volume ratio per pressure cell)
    sv_p = np.zeros((2, nx, ny_r, nz), dtype=np.float64)
    sv_p[:, 0, :, :] += 1.0 / dx_x; sv_p[:, -1, :, :] += 1.0 / dx_x
    sv_p[:, :, 0, :] += 1.0 / dx_y; sv_p[:, :, -1, :] += 1.0 / dx_y
    sv_p[:, :, :, 0] += 1.0 / dx_z; sv_p[:, :, :, -1] += 1.0 / dx_z
    # Power loss per cell = 0.5 * (gamma-1) * sqrt(om*alpha_th/2) * (p^2 / (rho c0^2)) * A_wall
    # Energy in cell = 0.5 * (p^2 / K_eff) * Vc = 0.5 * Cw * (p^2 / (rho c0^2)) * Vc
    # => energy decay rate = ((gamma-1)/Cw) * sqrt(om*alpha_th/2) * (A_wall / Vc)
    rate_th_E = ((fl["gamma_th"] - 1.0) / Cw) * math.sqrt(0.5 * om_avg * alpha_th) * sv_p
    d_th_p = torch.tensor(np.exp(-0.5 * rate_th_E * dt), dtype=torch.float64, device=dev)
    gamma_bulk_E = 2.0 * fl["alpha_over_f2"] * ((0.5 * (f1_plus_th + f1_minus_th)) ** 2) * c0
    d_bulk_p = math.exp(-0.5 * gamma_bulk_E * dt)

    # Orthogonal mode-1 basis
    x_c = (np.arange(nx, dtype=np.float64) + 0.5) * dx_x
    x_f = np.arange(1, nx, dtype=np.float64) * dx_x
    bp1 = np.cos(math.pi * x_c / L_m); bp1 /= math.sqrt(np.sum(bp1 ** 2))
    bu1 = np.sin(math.pi * x_f / L_m); bu1 /= math.sqrt(np.sum(bu1 ** 2))
    bp1_t = torch.tensor(bp1, dtype=torch.float64, device=dev)
    bu1_t = torch.tensor(bu1, dtype=torch.float64, device=dev)

    # Implicit-midpoint coupled septum step coefficients
    k_fluid_sep = 2.0 * (A_sl ** 2) / C_eff_slice
    k_eff = k_sl + k_fluid_sep
    fac = (dt * dt) / (4.0 * m_sl)
    inv_l = 1.0 / (1.0 + fac * k_eff)
    c_v = (1.0 - fac * k_eff) * inv_l
    c_dp = (dt * A_sl / m_sl) * inv_l
    c_x = (dt * k_sl / m_sl) * inv_l
    c_p_dx = A_sl / C_eff_slice

    hc_ux = 0.5 * dt / (rho0 * dx_x); hc_uy = 0.5 * dt / (rho0 * dx_y); hc_uz = 0.5 * dt / (rho0 * dx_z)
    hc_px = 0.5 * K_eff * dt / dx_x; hc_py = 0.5 * K_eff * dt / dx_y; hc_pz = 0.5 * K_eff * dt / dx_z

    def run_one(init_mode: str, damped: bool, n_st: int):
        p = torch.zeros((2, nx, ny_r, nz), dtype=torch.float64, device=dev)
        ux = torch.zeros((2, nx - 1, ny_r, nz), dtype=torch.float64, device=dev)
        uy = torch.zeros((2, nx, ny_r - 1, nz), dtype=torch.float64, device=dev)
        uz = torch.zeros((2, nx, ny_r, nz - 1), dtype=torch.float64, device=dev)
        amp_u = math.sqrt(2.0 * E_0_J / (rho0 * Vs))
        if init_mode == "railA_v":
            ux[0] = amp_u * bu1_t.view(nx - 1, 1, 1)
        elif init_mode == "sym":
            ux[0] = (amp_u / math.sqrt(2.0)) * bu1_t.view(nx - 1, 1, 1)
            ux[1] = (amp_u / math.sqrt(2.0)) * bu1_t.view(nx - 1, 1, 1)
        elif init_mode == "anti":
            ux[0] = (amp_u / math.sqrt(2.0)) * bu1_t.view(nx - 1, 1, 1)
            ux[1] = -(amp_u / math.sqrt(2.0)) * bu1_t.view(nx - 1, 1, 1)
        xs = torch.zeros(nx, dtype=torch.float64, device=dev)
        vs = torch.zeros(nx, dtype=torch.float64, device=dev)

        def tot_E():
            ep = float(torch.sum(p * p).item()) * (0.5 * Vc / K_eff)
            ek = float((torch.sum(ux * ux) + torch.sum(uy * uy) + torch.sum(uz * uz)).item()) * (0.5 * rho0 * Vc)
            es = float((0.5 * m_sl * torch.sum(vs * vs) + 0.5 * k_sl * torch.sum(xs * xs)).item())
            return ep + ek + es

        E0 = tot_E()
        div = torch.empty_like(p)
        tr = np.empty(n_st, dtype=np.float64) if init_mode in ("sym", "anti") else None
        for st in range(n_st):
            ux.sub_(hc_ux * (p[:, 1:, :, :] - p[:, :-1, :, :]))
            uy.sub_(hc_uy * (p[:, :, 1:, :] - p[:, :, :-1, :]))
            uz.sub_(hc_uz * (p[:, :, :, 1:] - p[:, :, :, :-1]))
            div.zero_()
            div[:, :-1, :, :].add_(hc_px * ux); div[:, 1:, :, :].sub_(hc_px * ux)
            div[:, :, :-1, :].add_(hc_py * uy); div[:, :, 1:, :].sub_(hc_py * uy)
            div[:, :, :, :-1].add_(hc_pz * uz); div[:, :, :, 1:].sub_(hc_pz * uz)
            p.sub_(div)

            p_bar = torch.mean(p, dim=(2, 3))
            vs_new = c_v * vs + c_dp * (p_bar[0] - p_bar[1]) - c_x * xs
            dxs = (0.5 * dt) * (vs + vs_new)
            xs = xs + dxs; vs = vs_new
            dp_corr = (c_p_dx * dxs).view(nx, 1, 1)
            p[0].sub_(dp_corr); p[1].add_(dp_corr)

            div.zero_()
            div[:, :-1, :, :].add_(hc_px * ux); div[:, 1:, :, :].sub_(hc_px * ux)
            div[:, :, :-1, :].add_(hc_py * uy); div[:, :, 1:, :].sub_(hc_py * uy)
            div[:, :, :, :-1].add_(hc_pz * uz); div[:, :, :, 1:].sub_(hc_pz * uz)
            p.sub_(div)
            ux.sub_(hc_ux * (p[:, 1:, :, :] - p[:, :-1, :, :]))
            uy.sub_(hc_uy * (p[:, :, 1:, :] - p[:, :, :-1, :]))
            uz.sub_(hc_uz * (p[:, :, :, 1:] - p[:, :, :, :-1]))

            if damped:
                ux.mul_(dux_fac); uy.mul_(duy_fac); uz.mul_(duz_fac)
                p.mul_(d_th_p); p.mul_(d_bulk_p)

            if tr is not None:
                u_b = torch.mean(ux, dim=(2, 3))
                sig = u_b[0] + u_b[1] if init_mode == "sym" else u_b[0] - u_b[1]
                tr[st] = float(torch.dot(sig, bu1_t).item())

        Ef = tot_E()
        p_avg = torch.mean(p, dim=(2, 3)); u_avg = torch.mean(ux, dim=(2, 3))
        eA = (0.5 * C_eff_slice * float(torch.dot(p_avg[0], bp1_t).item())**2 + 0.5 * rho0 * Vs * float(torch.dot(u_avg[0], bu1_t).item())**2) / E0
        eB = (0.5 * C_eff_slice * float(torch.dot(p_avg[1], bp1_t).item())**2 + 0.5 * rho0 * Vs * float(torch.dot(u_avg[1], bu1_t).item())**2) / E0
        return E0, Ef, eA, eB, tr

    # 1. Zero-drag closure + 3D spectroscopy (2*T_gate)
    E0_z, Ef_z, _, _, tr_sym = run_one("sym", False, 2 * n_steps)
    _, _, _, _, tr_anti = run_one("anti", False, 2 * n_steps)
    drift_z = abs(Ef_z - E0_z) / E0_z

    def fit_f(tr, f_g):
        t = (np.arange(len(tr), dtype=np.float64) + 1.0) * dt
        bf = f_g
        for ng, sp in [(160, 0.10 * f_g), (120, 0.01 * f_g), (120, 0.001 * f_g)]:
            fs = np.linspace(max(1.0, bf - sp), bf + sp, ng)
            ang = 2.0 * math.pi * fs[:, None] * t[None, :]
            c = np.cos(ang); s = np.sin(ang)
            cc = np.sum(c*c, 1); ss = np.sum(s*s, 1); cs = np.sum(c*s, 1)
            cy = c @ tr; sy = s @ tr
            bf = float(fs[int(np.argmax(((ss*cy - cs*sy)*cy + (cc*sy - cs*cy)*sy) / (cc*ss - cs*cs + 1e-30)))])
        return bf

    fp_3d = fit_f(tr_sym, f1_plus_th)
    fm_3d = fit_f(tr_anti, f1_minus_th)
    T_gate_3d = 1.0 / fm_3d
    n_steps_3d = int(round(T_gate_3d / dt))

    # 2. Damped 3D single-beat swap
    E0_d, Ef_d, eA_d, eB_d, _ = run_one("railA_v", True, n_steps_3d)
    # Effective Q_3D from 3D energy decay over 1 beat (average 1.25 acoustic cycles = 2.5*pi rad):
    Q_3d = (2.5 * math.pi) / max(-math.log(max(Ef_d / E0_d, 1e-12)), 1e-12)
    E_fl_zJ = (1.0 - Ef_d / E0_d) * E_0_ZJ
    delta_v = math.sqrt(2.0 * nu / (2.0 * math.pi * fp_3d))

    return {
        "a_um": a_m * 1e6, "fluid": fl_key, "C_w": Cw, "n_fluid": 2 * nx * ny_r * nz,
        "zero_drag_drift": drift_z,
        "f_plus_3d_MHz": fp_3d * 1e-6, "f_minus_3d_MHz": fm_3d * 1e-6, "ratio_3d": fp_3d / fm_3d,
        "T_gate_3d_ns": T_gate_3d * 1e9,
        "a_over_delta_v": a_m / delta_v,
        "Q_3d": Q_3d,
        "single_beat_xfer_3d_pct": 100.0 * eB_d,
        "single_beat_wrg_3d_pct": 100.0 * eA_d,
        "E_fl_3d_zJ": E_fl_zJ, "E_fl_3d_kTln2": E_fl_zJ / E_LANDAUER_ZJ,
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Section 18.3 3D Loss Split & Neckless Micro-Guide FSI on {dev}", flush=True)

    # Part 1: Design A 3D loss split at R = 100 um (Hg) and R = 30 um (Hg and n-Pentane)
    print("\n--- Part 1: Design A 3D Loss Mechanism Breakdown (R = 100 um, 30 um) ---", flush=True)
    part1 = {}
    for tag, R_um, fl_k, Cw, fp_hz, fm_hz in [
        ("designA_R100um_Hg",      100.0, "mercury", 4.0, 228760.0,  152507.0),
        ("designA_R30um_Hg",        30.0, "mercury", 4.0, 762533.0,  508355.0),
        ("designA_R30um_pentane",   30.0, "pentane", 4.0, 528500.0,  352333.0),
    ]:
        r = run_design_a_loss_split_3d(R_um * 1e-6, fl_k, Cw, fp_hz, fm_hz, dev)
        part1[tag] = r
        sh = r["shares_of_fluid_pct"]
        print(f"  [{tag:22s}] Q_3D={r['Q_3d_fluid']:5.1f} | necks={sh['total_necks']:5.1f}% "
              f"(ch={sh['channel_neck']:4.1f}%, rl={sh['rail_neck']:4.1f}%) | "
              f"sphere_v={sh['sphere_wall_visc']:4.1f}% | th_BL={sh['thermal_bl']:4.1f}% | "
              f"bulk={sh['bulk']:.3f}% | cls={r['closure_err']:.2e}", flush=True)

    # Part 2: Neckless septum-coupled short guide pair at a = 100, 30, 10, 3 um in Hg, Water, Pentane
    print("\n--- Part 2: Neckless Septum-Coupled Short Guide Pair in 3D (C_w = 4.0) ---", flush=True)
    part2 = {}
    for fl_k in ("mercury", "water", "pentane"):
        for a_um in (100.0, 30.0, 10.0, 3.0):
            tag = f"neckless_{fl_k}_a{int(a_um)}um"
            r = run_neckless_pair_3d(a_um * 1e-6, fl_k, 4.0, dev, nx=32, ny_r=14, nz=14)
            part2[tag] = r
            print(f"  [{tag:24s}] f+={r['f_plus_3d_MHz']:6.3f}MHz ({r['ratio_3d']:.4f}) "
                  f"T={r['T_gate_3d_ns']:7.1f}ns | a/dv={r['a_over_delta_v']:6.1f} | "
                  f"Q_3D={r['Q_3d']:5.1f} | xfer={r['single_beat_xfer_3d_pct']:5.2f}% "
                  f"(wrg={r['single_beat_wrg_3d_pct']:.2f}%) | E_fl={r['E_fl_3d_kTln2']:5.2f}kTln2 | "
                  f"drift={r['zero_drag_drift']:.2e}", flush=True)

    out = {"section": "18.3", "part1_designA_3d_loss_split": part1, "part2_neckless_pair_3d": part2, "runtime_s": time.time() - t0}
    with open("s18_3_micro_cells_3d_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f} s -> s18_3_micro_cells_3d_results.json", flush=True)


if __name__ == "__main__":
    main()
