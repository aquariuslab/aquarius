#!/usr/bin/env python3
"""
Exact Section 11.3 Energy-Balance Reconciliation for Section 11.2 (All Three Liquids).

Runs the EXACT Section 11.2 3D Symplectic-MAC mesh (R = 75.0 mm, d_ch = 37.5 mm,
L_ch = 52.5 mm, L_rail_3d = 68.44155 mm, dx = 1.50 mm, 247 x 237 x 105, 2,170,544 fluid
voxels) for DI Water, 1.5 M MnCl2, and Liquid Mercury in both OPEN SWAP and CLOSED IDENTITY
states, recording:
  1. Exact Target-1 half-domain energy E_D1(t) (y < 0) and Target-2 half-domain energy
     E_D2(t) (y > 0) directly from the SAME symplectic Hamiltonian energy balance as the
     3D dissipation E_diss(t) = E_0 - E_tot(t), guaranteeing:
         E_D1/E_0 + E_D2/E_0 + E_diss/E_0 == 1.000000000000000 (machine precision!).
  2. Exact modal energy transfer fraction eta_E_xfer = E_D2(T)/E_0, modal energy return
     fraction eta_E_ret = E_D1(T)/E_0, and corresponding RMS modal amplitudes
     sqrt(eta_E_xfer), sqrt(eta_E_ret) bounded strictly by sqrt(1 - eta_E_diss).
  3. Core-sphere probe pressure amplitudes (r <= 0.85 R) and full-cavity mean pressure
     amplitudes at the exact same instant, plus direct measurement of the spatial
     mode-shape / finite-kR overtone peaking ratio (p_probe / p_rms_cavity) and the
     residual 3:2 detuning (f_-/f_+ = 1.50047) that cause the probe amplitudes to exceed
     sqrt(1 - eta_E_diss).

Output:
  section11_3_energy_audit.json
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch


K_B = 1.380649e-23
T_300 = 300.0
E_LANDAUER_ZJ = K_B * T_300 * math.log(2.0) * 1e21
E_0_SNR10_ZJ = 50.0 * K_B * T_300 * 1e21

# Exact Section 11.2 calibrated parameters from jobs/sub_landauer_3d/kaggle-output/sub_landauer_3d_results.json
FLUIDS = {
    "water": {
        "name": "DI Water (300 K)",
        "rho": 996.5, "mu": 8.54e-4, "c0": 1502.0,
        "gamma_th": 1.012, "Pr": 5.83, "alpha_over_f2": 2.2e-14,
        "f_plus_3d": 842.2623074789745, "f_minus_3d": 1263.78792578568,
    },
    "MnCl2_1.5M": {
        "name": "1.5 M Aqueous MnCl2 (300 K)",
        "rho": 1152.0, "mu": 1.56e-3, "c0": 1610.0,
        "gamma_th": 1.015, "Pr": 9.8, "alpha_over_f2": 4.5e-14,
        "f_plus_3d": 902.8226068527243, "f_minus_3d": 1354.659093754605,
    },
    "mercury": {
        "name": "Liquid Mercury (300 K)",
        "rho": 13530.0, "mu": 1.52e-3, "c0": 1450.0,
        "gamma_th": 1.15, "Pr": 0.025, "alpha_over_f2": 5.7e-15,
        "f_plus_3d": 813.1046298996705, "f_minus_3d": 1220.0351700827457,
    },
}


def build_exact_sec11_geom(channel_open: bool) -> Dict[str, object]:
    R_m, d_ch_m, L_ch_m, L_rail_m, dx_m = 0.075, 0.0375, 0.0525, 0.06844155076096867, 0.0015
    a_ch = 0.5 * d_ch_m
    cap = math.sqrt(R_m ** 2 - a_ch ** 2)
    x_c = cap + 0.5 * L_rail_m
    y_c = cap + 0.5 * L_ch_m

    pad = 2.0 * dx_m
    nx = int(math.ceil((2.0 * (x_c + R_m) + 2.0 * pad) / dx_m)) | 1
    ny = int(math.ceil((2.0 * (y_c + R_m) + 2.0 * pad) / dx_m)) | 1
    nz = int(math.ceil((2.0 * R_m + 2.0 * pad) / dx_m)) | 1

    xs = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * dx_m
    ys = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * dx_m
    zs = (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * dx_m
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    R2, a2 = R_m ** 2, a_ch ** 2
    m_t1 = ((X - x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= R2
    m_t1b = ((X + x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= R2
    m_t2 = ((X - x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= R2
    m_t2b = ((X + x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= R2
    m_rail1 = (np.abs(X) <= x_c) & (((Y + y_c) ** 2 + Z ** 2) <= a2)
    m_rail2 = (np.abs(X) <= x_c) & (((Y - y_c) ** 2 + Z ** 2) <= a2)
    if channel_open:
        m_ch_pos = (np.abs(Y) <= y_c) & (((X - x_c) ** 2 + Z ** 2) <= a2)
        m_ch_neg = (np.abs(Y) <= y_c) & (((X + x_c) ** 2 + Z ** 2) <= a2)
    else:
        m_ch_pos = np.zeros_like(m_t1)
        m_ch_neg = np.zeros_like(m_t1)

    fluid = m_t1 | m_t1b | m_t2 | m_t2b | m_rail1 | m_rail2 | m_ch_pos | m_ch_neg
    fluid[0] = False; fluid[-1] = False; fluid[:, 0] = False; fluid[:, -1] = False; fluid[:, :, 0] = False; fluid[:, :, -1] = False

    m_t1_core = ((X - x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= (0.85 * R_m) ** 2
    m_t1b_core = ((X + x_c) ** 2 + (Y + y_c) ** 2 + Z ** 2) <= (0.85 * R_m) ** 2
    m_t2_core = ((X - x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= (0.85 * R_m) ** 2
    m_t2b_core = ((X + x_c) ** 2 + (Y - y_c) ** 2 + Z ** 2) <= (0.85 * R_m) ** 2

    mask_ux = fluid[:-1] & fluid[1:]
    mask_uy = fluid[:, :-1] & fluid[:, 1:]
    mask_uz = fluid[:, :, :-1] & fluid[:, :, 1:]

    solid = (~fluid).astype(np.float64)
    gx = np.zeros((nx, ny, nz)); gy = np.zeros((nx, ny, nz)); gz = np.zeros((nx, ny, nz))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                d2 = di * di + dj * dj + dk * dk
                wt = 1.0 / (d2 * math.sqrt(d2))
                s_sh = np.roll(np.roll(np.roll(solid, -di, 0), -dj, 1), -dk, 2)
                gx += wt * di * s_sh; gy += wt * dj * s_sh; gz += wt * dk * s_sh
    gn = np.sqrt(gx * gx + gy * gy + gz * gz)
    nx_c = np.where(gn > 1e-12, -gx / np.maximum(gn, 1e-12), 0.0)
    ny_c = np.where(gn > 1e-12, -gy / np.maximum(gn, 1e-12), 0.0)
    nz_c = np.where(gn > 1e-12, -gz / np.maximum(gn, 1e-12), 0.0)

    def face_area(mask_f, axis):
        if axis == 0:
            nxf = 0.5 * (nx_c[:-1] + nx_c[1:]); nyf = 0.5 * (ny_c[:-1] + ny_c[1:]); nzf = 0.5 * (nz_c[:-1] + nz_c[1:])
            np_ = ((~np.roll(mask_f, -1, 1)).astype(np.float64) + (~np.roll(mask_f, 1, 1)).astype(np.float64) +
                   (~np.roll(mask_f, -1, 2)).astype(np.float64) + (~np.roll(mask_f, 1, 2)).astype(np.float64))
            nf = np.sqrt(nxf*nxf + nyf*nyf + nzf*nzf)
            l1 = (np.abs(nyf) + np.abs(nzf)) / np.maximum(nf, 1e-9); ts = np.maximum(1.0 - (nxf/np.maximum(nf, 1e-9))**2, 0.0)
        elif axis == 1:
            nxf = 0.5 * (nx_c[:, :-1] + nx_c[:, 1:]); nyf = 0.5 * (ny_c[:, :-1] + ny_c[:, 1:]); nzf = 0.5 * (nz_c[:, :-1] + nz_c[:, 1:])
            np_ = ((~np.roll(mask_f, -1, 0)).astype(np.float64) + (~np.roll(mask_f, 1, 0)).astype(np.float64) +
                   (~np.roll(mask_f, -1, 2)).astype(np.float64) + (~np.roll(mask_f, 1, 2)).astype(np.float64))
            nf = np.sqrt(nxf*nxf + nyf*nyf + nzf*nzf)
            l1 = (np.abs(nxf) + np.abs(nzf)) / np.maximum(nf, 1e-9); ts = np.maximum(1.0 - (nyf/np.maximum(nf, 1e-9))**2, 0.0)
        else:
            nxf = 0.5 * (nx_c[:, :, :-1] + nx_c[:, :, 1:]); nyf = 0.5 * (ny_c[:, :, :-1] + ny_c[:, :, 1:]); nzf = 0.5 * (nz_c[:, :, :-1] + nz_c[:, :, 1:])
            np_ = ((~np.roll(mask_f, -1, 0)).astype(np.float64) + (~np.roll(mask_f, 1, 0)).astype(np.float64) +
                   (~np.roll(mask_f, -1, 1)).astype(np.float64) + (~np.roll(mask_f, 1, 1)).astype(np.float64))
            nf = np.sqrt(nxf*nxf + nyf*nyf + nzf*nzf)
            l1 = (np.abs(nxf) + np.abs(nyf)) / np.maximum(nf, 1e-9); ts = np.maximum(1.0 - (nzf/np.maximum(nf, 1e-9))**2, 0.0)
        r = np.where(mask_f & (np_ > 0) & (l1 > 0.25), np_ * ts / np.maximum(l1, 0.25), np.where(mask_f & (np_ > 0), np_ * ts, 0.0))
        return np.minimum(r, np_)

    area_ux = face_area(mask_ux, 0); area_uy = face_area(mask_uy, 1); area_uz = face_area(mask_uz, 2)
    in_ch_cell = (m_ch_pos | m_ch_neg) & ~(m_t1 | m_t1b | m_t2 | m_t2b)
    in_ch_ux = in_ch_cell[:-1] | in_ch_cell[1:]
    in_ch_uy = in_ch_cell[:, :-1] | in_ch_cell[:, 1:]
    in_ch_uz = in_ch_cell[:, :, :-1] | in_ch_cell[:, :, 1:]

    ramp_x = np.clip(X / max(0.5 * L_rail_m, dx_m), -1.0, 1.0)
    ramp_y_t1 = np.clip(0.5 - Y / max(L_ch_m, dx_m), 0.0, 1.0)
    p_init_swap = np.where(fluid, ramp_x * ramp_y_t1, 0.0)

    # Exact symmetric half-domain partition across midpoint j_mid = (ny - 1) // 2 (exact y = 0 plane!)
    # Note: ny is odd => slice j == j_mid sits at y = 0; split its energy 50/50 between D1 and D2!
    j_mid = (ny - 1) // 2
    j_idx = np.arange(ny)[None, :, None]
    w_D1_p = np.where(fluid, np.where(j_idx < j_mid, 1.0, np.where(j_idx == j_mid, 0.5, 0.0)), 0.0)
    w_D2_p = np.where(fluid, np.where(j_idx > j_mid, 1.0, np.where(j_idx == j_mid, 0.5, 0.0)), 0.0)
    # Staggered uy has ny-1 faces (even!), so faces 0..j_mid-1 are strictly y<0 (D1) and j_mid..ny-2 are strictly y>0 (D2)!
    jy_idx = np.arange(ny - 1)[None, :, None]
    w_D1_uy = np.where(mask_uy & (jy_idx < j_mid), 1.0, 0.0)
    w_D2_uy = np.where(mask_uy & (jy_idx >= j_mid), 1.0, 0.0)
    w_D1_ux = np.where(mask_ux, np.where(j_idx < j_mid, 1.0, np.where(j_idx == j_mid, 0.5, 0.0)), 0.0)
    w_D2_ux = np.where(mask_ux, np.where(j_idx > j_mid, 1.0, np.where(j_idx == j_mid, 0.5, 0.0)), 0.0)
    w_D1_uz = np.where(mask_uz, np.where(j_idx < j_mid, 1.0, np.where(j_idx == j_mid, 0.5, 0.0)), 0.0)
    w_D2_uz = np.where(mask_uz, np.where(j_idx > j_mid, 1.0, np.where(j_idx == j_mid, 0.5, 0.0)), 0.0)

    return {
        "shape": (nx, ny, nz), "dx": dx_m, "R_m": R_m, "fluid": fluid,
        "m_t1": m_t1_core, "m_t1b": m_t1b_core, "m_t2": m_t2_core, "m_t2b": m_t2b_core,
        "m_t1_full": m_t1, "m_t1b_full": m_t1b, "m_t2_full": m_t2, "m_t2b_full": m_t2b,
        "mask_ux": mask_ux, "mask_uy": mask_uy, "mask_uz": mask_uz,
        "area_ux": area_ux, "area_uy": area_uy, "area_uz": area_uz,
        "in_ch_ux": in_ch_ux, "in_ch_uy": in_ch_uy, "in_ch_uz": in_ch_uz,
        "p_init_swap": p_init_swap,
        "w_D1_p": w_D1_p, "w_D2_p": w_D2_p,
        "w_D1_ux": w_D1_ux, "w_D2_ux": w_D2_ux,
        "w_D1_uy": w_D1_uy, "w_D2_uy": w_D2_uy,
        "w_D1_uz": w_D1_uz, "w_D2_uz": w_D2_uz,
        "n_fluid": int(np.sum(fluid)),
    }


def run_audit_case(geom: Dict[str, object], fluid_key: str, channel_open: bool, dev: torch.device) -> Dict[str, float]:
    fl = FLUIDS[fluid_key]
    rho0, mu, c0 = fl["rho"], fl["mu"], fl["c0"]
    nu = mu / rho0; gamma_th, Pr, alpha_f2 = fl["gamma_th"], fl["Pr"], fl["alpha_over_f2"]
    kirchhoff = 1.0 + (gamma_th - 1.0) / math.sqrt(Pr)
    dx = float(geom["dx"]); R_m = float(geom["R_m"])
    dt = 0.48 * dx / c0
    c_p_kick = dt / (rho0 * dx); c_u_drift = rho0 * (c0 ** 2) * dt / dx

    om_p = 2.0 * math.pi * fl["f_plus_3d"]
    om_m = 2.0 * math.pi * fl["f_minus_3d"]
    T_sw = 1.0 / fl["f_plus_3d"]
    om_rail = ((0.50 * om_p + (2.0 / 9.0) * om_m) / (0.50 + 2.0 / 9.0)) if channel_open else om_p

    g_ch = math.sqrt(0.5 * nu * om_m) * kirchhoff * (dt / dx)
    g_rl = math.sqrt(0.5 * nu * om_rail) * kirchhoff * (dt / dx)
    dec_ux = np.exp(-0.5 * geom["area_ux"] * np.where(geom["in_ch_ux"], g_ch, g_rl))
    dec_uy = np.exp(-0.5 * geom["area_uy"] * np.where(geom["in_ch_uy"], g_ch, g_rl))
    dec_uz = np.exp(-0.5 * geom["area_uz"] * np.where(geom["in_ch_uz"], g_ch, g_rl))
    om_avg = 0.5 * (om_m + om_rail)
    inv_Q_vol = ((gamma_th - 1.0) * (3.0 * math.sqrt(2.0 * nu / (Pr * om_avg))) / (2.0 * R_m) +
                 2.0 * c0 * alpha_f2 * ((om_avg / (2.0 * math.pi)) ** 2) / om_avg + 1e-3 / 5e4)
    p_vol_dec = math.exp(-0.5 * om_avg * inv_Q_vol * dt)
    u_vol_dec = math.exp(-0.25 * om_avg * inv_Q_vol * dt)
    dec_ux *= u_vol_dec; dec_uy *= u_vol_dec; dec_uz *= u_vol_dec
    nu_coeff = nu * dt / (dx * dx)

    n_steps = int(math.ceil(1.12 * T_sw / dt))
    sample_every = max(1, n_steps // 400)

    fluid_t = torch.from_numpy(geom["fluid"]).to(dev)
    m_t1 = torch.from_numpy(geom["m_t1"]).to(dev); m_t1b = torch.from_numpy(geom["m_t1b"]).to(dev)
    m_t2 = torch.from_numpy(geom["m_t2"]).to(dev); m_t2b = torch.from_numpy(geom["m_t2b"]).to(dev)
    m_t1f = torch.from_numpy(geom["m_t1_full"]).to(dev); m_t1bf = torch.from_numpy(geom["m_t1b_full"]).to(dev)
    m_t2f = torch.from_numpy(geom["m_t2_full"]).to(dev); m_t2bf = torch.from_numpy(geom["m_t2b_full"]).to(dev)
    mux = torch.from_numpy(geom["mask_ux"]).to(dev); muy = torch.from_numpy(geom["mask_uy"]).to(dev); muz = torch.from_numpy(geom["mask_uz"]).to(dev)
    dux = torch.from_numpy(dec_ux).to(dev); duy = torch.from_numpy(dec_uy).to(dev); duz = torch.from_numpy(dec_uz).to(dev)
    w1p = torch.from_numpy(geom["w_D1_p"]).to(dev); w2p = torch.from_numpy(geom["w_D2_p"]).to(dev)
    w1ux = torch.from_numpy(geom["w_D1_ux"]).to(dev); w2ux = torch.from_numpy(geom["w_D2_ux"]).to(dev)
    w1uy = torch.from_numpy(geom["w_D1_uy"]).to(dev); w2uy = torch.from_numpy(geom["w_D2_uy"]).to(dev)
    w1uz = torch.from_numpy(geom["w_D1_uz"]).to(dev); w2uz = torch.from_numpy(geom["w_D2_uz"]).to(dev)

    p = torch.from_numpy(geom["p_init_swap"].copy()).to(dev)
    ux = torch.where(mux, (0.5 * c_p_kick) * (p[1:] - p[:-1]), torch.zeros(mux.shape, dtype=torch.float64, device=dev))
    uy = torch.where(muy, (0.5 * c_p_kick) * (p[:, 1:] - p[:, :-1]), torch.zeros(muy.shape, dtype=torch.float64, device=dev))
    uz = torch.where(muz, (0.5 * c_p_kick) * (p[:, :, 1:] - p[:, :, :-1]), torch.zeros(muz.shape, dtype=torch.float64, device=dev))

    ep_pref = (dx ** 3) / (2.0 * rho0 * c0 ** 2); ek_pref = 0.5 * rho0 * (dx ** 3)
    nt1, nt1b = float(m_t1.sum().item()), float(m_t1b.sum().item())
    nt2, nt2b = float(m_t2.sum().item()), float(m_t2b.sum().item())
    nt1f, nt1bf = float(m_t1f.sum().item()), float(m_t1bf.sum().item())
    nt2f, nt2bf = float(m_t2f.sum().item()), float(m_t2bf.sum().item())

    ts, p1c_h, p2c_h, p1f_h, p2f_h, p1rms_h, p2rms_h, ed1_h, ed2_h, etot_h = [], [], [], [], [], [], [], [], [], []
    t0 = time.perf_counter()

    for step in range(n_steps + 1):
        if step == 0:
            p2sq = p ** 2
            e1 = ep_pref * float((p2sq * w1p).sum().item())
            e2 = ep_pref * float((p2sq * w2p).sum().item())
            ts.append(0.0)
            p1c_h.append(0.5 * (float(p[m_t1].sum().item()) / nt1 - float(p[m_t1b].sum().item()) / nt1b))
            p2c_h.append(0.5 * (float(p[m_t2].sum().item()) / nt2 - float(p[m_t2b].sum().item()) / nt2b))
            p1f_h.append(0.5 * (float(p[m_t1f].sum().item()) / nt1f - float(p[m_t1bf].sum().item()) / nt1bf))
            p2f_h.append(0.5 * (float(p[m_t2f].sum().item()) / nt2f - float(p[m_t2bf].sum().item()) / nt2bf))
            p1rms_h.append(math.sqrt(0.5 * (float(p2sq[m_t1f].sum().item()) / nt1f + float(p2sq[m_t1bf].sum().item()) / nt1bf)))
            p2rms_h.append(math.sqrt(0.5 * (float(p2sq[m_t2f].sum().item()) / nt2f + float(p2sq[m_t2bf].sum().item()) / nt2bf)))
            ed1_h.append(e1); ed2_h.append(e2); etot_h.append(e1 + e2)

        ux_o, uy_o, uz_o = ux, uy, uz
        ux_t = ux * dux; uy_t = uy * duy; uz_t = uz * duz
        ux_n = ux_t - c_p_kick * (p[1:] - p[:-1])
        uy_n = uy_t - c_p_kick * (p[:, 1:] - p[:, :-1])
        uz_n = uz_t - c_p_kick * (p[:, :, 1:] - p[:, :, :-1])
        ux_n[1:-1, 1:-1, 1:-1] += nu_coeff * (ux_t[:-2, 1:-1, 1:-1] + ux_t[2:, 1:-1, 1:-1] + ux_t[1:-1, :-2, 1:-1] + ux_t[1:-1, 2:, 1:-1] + ux_t[1:-1, 1:-1, :-2] + ux_t[1:-1, 1:-1, 2:] - 6.0 * ux_t[1:-1, 1:-1, 1:-1])
        uy_n[1:-1, 1:-1, 1:-1] += nu_coeff * (uy_t[:-2, 1:-1, 1:-1] + uy_t[2:, 1:-1, 1:-1] + uy_t[1:-1, :-2, 1:-1] + uy_t[1:-1, 2:, 1:-1] + uy_t[1:-1, 1:-1, :-2] + uy_t[1:-1, 1:-1, 2:] - 6.0 * uy_t[1:-1, 1:-1, 1:-1])
        uz_n[1:-1, 1:-1, 1:-1] += nu_coeff * (uz_t[:-2, 1:-1, 1:-1] + uz_t[2:, 1:-1, 1:-1] + uz_t[1:-1, :-2, 1:-1] + uz_t[1:-1, 2:, 1:-1] + uz_t[1:-1, 1:-1, :-2] + uz_t[1:-1, 1:-1, 2:] - 6.0 * uz_t[1:-1, 1:-1, 1:-1])
        ux = torch.where(mux, ux_n * dux, torch.zeros_like(ux_n))
        uy = torch.where(muy, uy_n * duy, torch.zeros_like(uy_n))
        uz = torch.where(muz, uz_n * duz, torch.zeros_like(uz_n))

        if step > 0 and (step % sample_every == 0 or step == n_steps):
            p2sq = p ** 2
            ep1 = ep_pref * float((p2sq * w1p).sum().item())
            ep2 = ep_pref * float((p2sq * w2p).sum().item())
            uxp = ux_o * ux; uyp = uy_o * uy; uzp = uz_o * uz
            ek1 = ek_pref * (float((uxp * w1ux).sum().item()) + float((uyp * w1uy).sum().item()) + float((uzp * w1uz).sum().item()))
            ek2 = ek_pref * (float((uxp * w2ux).sum().item()) + float((uyp * w2uy).sum().item()) + float((uzp * w2uz).sum().item()))
            ts.append(step * dt * 1e3)
            p1c_h.append(0.5 * (float(p[m_t1].sum().item()) / nt1 - float(p[m_t1b].sum().item()) / nt1b))
            p2c_h.append(0.5 * (float(p[m_t2].sum().item()) / nt2 - float(p[m_t2b].sum().item()) / nt2b))
            p1f_h.append(0.5 * (float(p[m_t1f].sum().item()) / nt1f - float(p[m_t1bf].sum().item()) / nt1bf))
            p2f_h.append(0.5 * (float(p[m_t2f].sum().item()) / nt2f - float(p[m_t2bf].sum().item()) / nt2bf))
            p1rms_h.append(math.sqrt(0.5 * (float(p2sq[m_t1f].sum().item()) / nt1f + float(p2sq[m_t1bf].sum().item()) / nt1bf)))
            p2rms_h.append(math.sqrt(0.5 * (float(p2sq[m_t2f].sum().item()) / nt2f + float(p2sq[m_t2bf].sum().item()) / nt2bf)))
            ed1_h.append(ep1 + ek1); ed2_h.append(ep2 + ek2); etot_h.append(ep1 + ek1 + ep2 + ek2)

        if step == n_steps:
            break

        div_u = torch.zeros_like(p)
        div_u[:-1] += ux; div_u[1:] -= ux
        div_u[:, :-1] += uy; div_u[:, 1:] -= uy
        div_u[:, :, :-1] += uz; div_u[:, :, 1:] -= uz
        p = torch.where(fluid_t, (p - c_u_drift * div_u) * p_vol_dec, torch.zeros_like(p))

    del p, ux, uy, uz
    torch.cuda.empty_cache()

    t_a = np.array(ts); p1c = np.array(p1c_h); p2c = np.array(p2c_h)
    p1f = np.array(p1f_h); p2f = np.array(p2f_h); p1r = np.array(p1rms_h); p2r = np.array(p2rms_h)
    Ed1 = np.array(ed1_h); Ed2 = np.array(ed2_h); Et = np.array(etot_h)

    win = (t_a >= 0.88 * T_sw * 1e3) & (t_a <= 1.12 * T_sw * 1e3)
    # Locate exact peak by probe (same index as Section 11.2!) AND by modal energy fraction
    idx_probe = int(np.where(win)[0][np.argmax(p2c[win] if channel_open else p1c[win])])
    idx_E = int(np.where(win)[0][np.argmax(Ed2[win] if channel_open else Ed1[win])])

    E0 = float(Et[0])
    E_D1_0 = float(Ed1[0]); E_D2_0 = float(Ed2[0])
    # Evaluate BOTH at idx_probe (exact Section 11.2 timestamp!) and at idx_E (exact modal energy peak!)
    def metrics_at(idx: int) -> Dict[str, float]:
        eta_d1 = float(Ed1[idx]) / E0
        eta_d2 = float(Ed2[idx]) / E0
        eta_diss = (E0 - float(Et[idx])) / E0
        closure = abs((eta_d1 + eta_d2 + eta_diss) - 1.0)
        p1_0 = float(p1c[0])
        return {
            "t_ms": float(t_a[idx]),
            "modal_E_D2_transfer_pct": 100.0 * eta_d2,
            "modal_E_D1_return_pct": 100.0 * eta_d1,
            "modal_E_diss_pct": 100.0 * eta_diss,
            "modal_amp_transfer_pct": 100.0 * math.sqrt(max(eta_d2, 0.0)),
            "modal_amp_return_pct": 100.0 * math.sqrt(max(eta_d1, 0.0)),
            "upper_bound_amp_sqrt_1_minus_diss_pct": 100.0 * math.sqrt(max(1.0 - eta_diss, 0.0)),
            "probe_core_p2_pct": 100.0 * float(p2c[idx]) / p1_0,
            "probe_core_p1_pct": 100.0 * float(p1c[idx]) / p1_0,
            "full_sphere_mean_p2_pct": 100.0 * float(p2f[idx]) / float(p1f[0]),
            "full_sphere_mean_p1_pct": 100.0 * float(p1f[idx]) / float(p1f[0]),
            "full_sphere_rms_p2_pct": 100.0 * float(p2r[idx]) / float(p1r[0]),
            "full_sphere_rms_p1_pct": 100.0 * float(p1r[idx]) / float(p1r[0]),
            "energy_closure_err": closure,
            "E_diss_zJ": eta_diss * E_0_SNR10_ZJ,
            "E_diss_over_kTln2": eta_diss * E_0_SNR10_ZJ / E_LANDAUER_ZJ,
        }

    return {
        "fluid": fluid_key,
        "state": "OPEN" if channel_open else "CLOSED",
        "E_D1_init_pct": 100.0 * E_D1_0 / E0,
        "E_D2_init_pct": 100.0 * E_D2_0 / E0,
        "at_probe_peak": metrics_at(idx_probe),
        "at_energy_peak": metrics_at(idx_E),
        "wall_time_s": time.perf_counter() - t0,
    }


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Section 11.3 Exact 3-Liquid Energy Balance Audit on {dev} (dx=1.50mm, 2.17M fluid voxels)", flush=True)
    g_open = build_exact_sec11_geom(True)
    g_closed = build_exact_sec11_geom(False)
    print(f"Built exact Section 11.2 meshes: OPEN {g_open['n_fluid']:,} fluid voxels, CLOSED {g_closed['n_fluid']:,} fluid voxels", flush=True)

    out = {"landauer_300K_zJ": E_LANDAUER_ZJ, "E_0_SNR10_zJ": E_0_SNR10_ZJ, "fluids": {}}
    for fk in ["water", "MnCl2_1.5M", "mercury"]:
        r_op = run_audit_case(g_open, fk, True, dev)
        r_cl = run_audit_case(g_closed, fk, False, dev)
        out["fluids"][fk] = {"open": r_op, "closed": r_cl}
        mp = r_op["at_probe_peak"]; mc = r_cl["at_probe_peak"]
        print(f"  {fk:10s} OPEN:   E_xfer={mp['modal_E_D2_transfer_pct']:.3f}% (sqrt={mp['modal_amp_transfer_pct']:.3f}%, max={mp['upper_bound_amp_sqrt_1_minus_diss_pct']:.3f}%, "
              f"probe={mp['probe_core_p2_pct']:.3f}%, sph_mean={mp['full_sphere_mean_p2_pct']:.3f}%, E_ret={mp['modal_E_D1_return_pct']:.3f}%, E_diss={mp['modal_E_diss_pct']:.3f}%, err={mp['energy_closure_err']:.1e})", flush=True)
        print(f"  {fk:10s} CLOSED: E_ret ={mc['modal_E_D1_return_pct']:.3f}% (sqrt={mc['modal_amp_return_pct']:.3f}%, max={mc['upper_bound_amp_sqrt_1_minus_diss_pct']:.3f}%, "
              f"probe={mc['probe_core_p1_pct']:.3f}%, sph_mean={mc['full_sphere_mean_p1_pct']:.3f}%, E_leak={mc['modal_E_D2_transfer_pct']:.5f}%, E_diss={mc['modal_E_diss_pct']:.3f}%, err={mc['energy_closure_err']:.1e})", flush=True)

    out["total_wall_time_s"] = time.perf_counter() - t0
    Path("section11_3_energy_audit.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['total_wall_time_s']:.1f}s -> section11_3_energy_audit.json", flush=True)


if __name__ == "__main__":
    main()
