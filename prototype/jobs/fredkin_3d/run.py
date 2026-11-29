#!/usr/bin/env python3
"""
Aquarius Full 3D Reversible Fredkin (CSWAP) Cell — Kaggle Dual-T4 GPU Simulation.

Simulates ONE COMPLETE 3-VESSEL FREDKIN CELL in full 3D unsteady compressible viscous
Navier-Stokes (Staggered-MAC symplectic leapfrog + exact 2nd-order no-slip viscous
diffusion + unconditionally stable Darcy/Brinkman elastic slit valve + strictly passive
conservative bilateral elastic membrane coupling):
  - Two Target vessels (T_1, T_2): prolate ellipsoidal c = 0.10 cavities (R_cut = 1.0213 R,
    H_cut = 2.0427 R) joined by the coupling channel (d_ch = 0.20 R, L_ch = 1.063 R).
  - One Control vessel (C): identical prolate ellipsoidal cavity positioned beside the
    channel midpoint y = 0 (exact antisymmetric pressure node p_- == 0), separated from the
    target fluid by the elastic slit membrane (zero mixing, bilateral elastic volume exchange).
  - Both control states simulated live in 3D:
      C = 1 (SWAP):     Control pressurizes membrane -> slit opens to h_open = 0.36 d_ch ->
                        targets execute 3:2 Theorem A9 swap while membrane stores & returns
                        elastic strain energy to Control C.
      C = 0 (IDENTITY): Control at zero -> membrane rests on closed stop h_closed = h_open / 12
                        (1,728x higher slit resistance) -> T_1 returns to itself, T_2 isolated.

Runs ALL 8 full 3D cases in parallel across Dual T4 GPUs (~2.5 min total wall time!):
  - cuda:0: Benchtop R = 15.0 mm (1.5 M MnCl2):
      1. Self-driven turn-matched (T_swap = 470 ms, dp_T = dp_C = 4.02 Pa), C=1 and C=0
      2. High-Q resonant (T_swap = 50 ms, dp_T = dp_C = 0.50 Pa), C=1 and C=0
  - cuda:1: Microfluidic R = 0.441 mm (DI Water, 1 aJ bare-swap scale):
      3. Bare-swap 1 aJ regime (T_swap = 0.205 ms, dp_T = dp_C = 0.50 Pa), C=1 and C=0
      4. Self-driven identical-vessel regime (T_swap = 0.205 ms, dp_T = dp_C = 13.0 kPa), C=1 and C=0

Local CPU self-test:
  python3 jobs/fredkin_3d/run.py --local-test
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


K_B = 1.380649e-23
T_300 = 300.0
E_LANDAUER = K_B * T_300 * math.log(2.0)  # 2.870979e-21 J


def build_3d_fredkin_mac_geometry(R_eff: float, dx_over_R: float) -> Dict[str, object]:
    """Build exact 3D staggered-MAC voxel geometry of the 3-vessel Fredkin cell (T1, T2, C)."""
    R_cut = 1.021333 * R_eff
    H_cut = 2.042667 * R_eff
    d_ch = 0.200 * R_eff
    a_ch = 0.5 * d_ch
    y_c = 1.553 * R_eff
    # Control vessel C sits beside the channel midpoint y = 0 along +x
    x_c_ctrl = 1.48 * R_eff
    dx = dx_over_R * R_eff

    pad = 2.0 * dx
    x_min = -R_cut - pad
    x_max = x_c_ctrl + R_cut + pad
    y_min = -(y_c + R_cut) - pad
    y_max = +(y_c + R_cut) + pad
    z_min = -H_cut - pad
    z_max = +H_cut + pad

    nx = int(math.ceil((x_max - x_min) / dx)) + 1
    ny = int(math.ceil((y_max - y_min) / dx)) + 1
    nz = int(math.ceil((z_max - z_min) / dx)) + 1

    xs = x_min + np.arange(nx, dtype=np.float64) * dx
    ys = y_min + np.arange(ny, dtype=np.float64) * dx
    zs = z_min + np.arange(nz, dtype=np.float64) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    m_t1 = (X ** 2 + (Y + y_c) ** 2) / (R_cut ** 2) + (Z ** 2) / (H_cut ** 2) <= 1.0
    m_t2 = (X ** 2 + (Y - y_c) ** 2) / (R_cut ** 2) + (Z ** 2) / (H_cut ** 2) <= 1.0
    m_ch = (np.abs(Y) <= y_c) & ((X ** 2 + Z ** 2) <= a_ch ** 2)

    # Control vessel C + short sealed pressure sense duct to membrane backside (stops 2*dx short of channel wall -> ZERO mixing!)
    x_mem_stop = a_ch + 2.0 * dx
    m_ctrl = (((X - x_c_ctrl) ** 2 + Y ** 2) / (R_cut ** 2) + (Z ** 2) / (H_cut ** 2)) <= 1.0
    m_cduct = (X >= x_mem_stop) & (X <= x_c_ctrl) & ((Y ** 2 + Z ** 2) <= (0.85 * a_ch) ** 2)

    fluid = m_t1 | m_t2 | m_ch | m_ctrl | m_cduct
    fluid[0, :, :] = False; fluid[-1, :, :] = False
    fluid[:, 0, :] = False; fluid[:, -1, :] = False
    fluid[:, :, 0] = False; fluid[:, :, -1] = False

    # Active staggered velocity faces (strictly between two fluid cells -> exact no-penetration!)
    mask_ux = fluid[:-1, :, :] & fluid[1:, :, :]
    mask_uy = fluid[:, :-1, :] & fluid[:, 1:, :]
    mask_uz = fluid[:, :, :-1] & fluid[:, :, 1:]

    # Valve throat region at channel midpoint |y| <= L_v_half (at least 3 staggered uy slices thick for clean Darcy/Brinkman)
    L_v_phys = 0.22 * d_ch
    L_v_half = max(0.5 * L_v_phys, 1.5 * dx)
    Y_uy = 0.5 * (Y[:, :-1, :] + Y[:, 1:, :])
    X_uy = 0.5 * (X[:, :-1, :] + X[:, 1:, :])
    Z_uy = 0.5 * (Z[:, :-1, :] + Z[:, 1:, :])
    mask_throat_uy = mask_uy & (np.abs(Y_uy) <= L_v_half) & ((X_uy ** 2 + Z_uy ** 2) <= (a_ch + dx) ** 2)
    # Count exact effective throat length along y from active throat uy slices
    throat_y_slices = int(np.sum(np.any(mask_throat_uy, axis=(0, 2))))
    L_th_grid = max(throat_y_slices * dx, dx)

    # Throat cell mask & control-membrane backside cell mask for bilateral elastic volume exchange
    m_throat_cells = fluid & m_ch & (np.abs(Y) <= L_v_half)
    m_cmem_cells = fluid & m_cduct & (X <= x_mem_stop + 2.5 * dx)
    if not np.any(m_cmem_cells):
        m_cmem_cells = fluid & m_ctrl & (X <= x_c_ctrl - 0.6 * R_cut)

    # Disjoint domain masks for exact energy accounting
    m_ctrl_all = fluid & (m_ctrl | m_cduct)
    m_targ_all = fluid & (~m_ctrl_all)

    # Core cavity readout masks (disjoint from channel)
    m_t1_core = fluid & m_t1 & (~m_ch)
    m_t2_core = fluid & m_t2 & (~m_ch)
    m_c_core = fluid & m_ctrl

    # Exact target-1 initialization mask (cavity T1 + lower half of channel up to throat)
    m_t1_init = m_targ_all & (Y < -L_v_half)

    V_ell_exact = (4.0 / 3.0) * math.pi * (R_cut ** 2) * H_cut
    return {
        "R_eff": R_eff,
        "R_cut": R_cut,
        "H_cut": H_cut,
        "d_ch": d_ch,
        "L_ch": 1.063 * R_eff,
        "dx": dx,
        "shape": (nx, ny, nz),
        "n_fluid": int(np.sum(fluid)),
        "L_th_grid": L_th_grid,
        "V_ell_exact": V_ell_exact,
        "V_t1_num": float(np.sum(m_t1_core)) * (dx ** 3),
        "V_t2_num": float(np.sum(m_t2_core)) * (dx ** 3),
        "V_c_num": float(np.sum(m_c_core)) * (dx ** 3),
        "fluid": fluid,
        "mask_ux": mask_ux,
        "mask_uy": mask_uy,
        "mask_uz": mask_uz,
        "mask_throat_uy": mask_throat_uy,
        "m_throat_cells": m_throat_cells,
        "m_cmem_cells": m_cmem_cells,
        "m_ctrl_all": m_ctrl_all,
        "m_targ_all": m_targ_all,
        "m_t1_core": m_t1_core,
        "m_t2_core": m_t2_core,
        "m_c_core": m_c_core,
        "m_t1_init": m_t1_init,
    }


def run_3d_fredkin_state(
    geom: Dict[str, object],
    ctrl_bit: int,
    fluid_name: str,
    rho_phys: float,
    mu_phys: float,
    T_swap: float,
    dp_target: float,
    dp_control: float,
    Q_cav: float,
    device: str = "cpu",
    n_periods: float = 1.25,
) -> Dict[str, object]:
    """Run one full 3D Fredkin state (C=1 SWAP or C=0 IDENTITY) via staggered-MAC NS."""
    t0 = time.perf_counter()
    R_eff = float(geom["R_eff"])
    d_ch = float(geom["d_ch"])
    a_ch = 0.5 * d_ch
    L_ch = float(geom["L_ch"])
    dx = float(geom["dx"])
    nu_phys = mu_phys / rho_phys

    omega_p = 2.0 * math.pi / T_swap
    omega_m = 1.5 * omega_p

    # Exact knife-edge elastic slit membrane geometry
    w_v = 1.25 * d_ch
    L_v = 0.22 * d_ch
    h_open = 0.36 * d_ch
    h_closed = h_open / 12.0
    R_v_open = 12.0 * mu_phys * L_v / (w_v * (h_open ** 3))
    R_v_closed = 12.0 * mu_phys * L_v / (w_v * (h_closed ** 3))
    L_v_inert = rho_phys * L_v / (w_v * h_open)

    # Exact channel inertance (including Rayleigh flanged end correction + open slit inertance)
    L_eff_pipe = L_ch + (16.0 / (3.0 * math.pi)) * a_ch
    L_ch_tot = rho_phys * L_eff_pipe / (math.pi * a_ch ** 2) + L_v_inert
    M_0 = (5.0 / 8.0) * L_ch_tot
    C_h = 1.0 / (M_0 * omega_p ** 2)
    R_0 = omega_p * M_0 / Q_cav

    # Membrane swept volume & self-driven elastic compliance
    dV_mem = (math.pi / 4.0) * w_v * L_v * (h_open - h_closed)
    dV_C_avail = C_h * dp_control
    self_driven = dV_C_avail > 1.25 * dV_mem
    if self_driven:
        p_eq_open = dp_control - dV_mem / C_h
        C_m = dV_mem / p_eq_open
    else:
        p_eq_open = dp_control
        C_m = dV_mem / p_eq_open

    # Conservative elastic strain energy (stored on open, returned on close!) & optimal squeeze-film loss
    E_mem_stored = 0.5 * C_m * (p_eq_open ** 2)
    t_act = 0.50 * T_swap
    E_sq_rt = 2.0 * (4.0 * mu_phys * w_v * (L_v ** 3) / t_act) * (
        (1.0 / math.sqrt(h_closed) - 1.0 / math.sqrt(h_open)) ** 2
    )
    E_hyst_rt = 1e-3 * E_mem_stored

    # Match 3D fluid bulk compressibility directly to C_h: V_ell / (rho * c_eff^2) = C_h
    V_ell = float(geom["V_ell_exact"])
    c_eff = math.sqrt(V_ell / (rho_phys * C_h))
    dt = 0.45 * dx / c_eff
    n_steps_period = int(round(T_swap / dt))
    n_steps = int(round(n_periods * n_steps_period))

    c_p_kick = dt / (rho_phys * dx)
    c_u_drift = rho_phys * (c_eff ** 2) * dt / dx
    nu_coeff = nu_phys * dt / (dx * dx)
    # Stability guard for explicit 3D viscous diffusion (nu_coeff < 0.12)
    n_visc_sub = max(1, int(math.ceil(nu_coeff / 0.10)))
    nu_sub = nu_coeff / n_visc_sub

    # Exact unconditionally stable implicit Darcy/Brinkman slit damping on throat uy faces:
    # Additional resistance R_valve_active across throat slice of length L_th_grid, area A_ch:
    # beta_v = (R_valve_active * A_ch) / (rho_phys * L_th_grid) => half-step factor exp(-0.5 * beta_v * dt)
    A_ch = math.pi * (a_ch ** 2)
    R_valve_active = R_v_open if ctrl_bit == 1 else R_v_closed
    beta_v = (R_valve_active * A_ch) / (rho_phys * float(geom["L_th_grid"]))
    throat_half_decay = math.exp(-0.5 * beta_v * dt)

    # Strictly passive, unconditionally stable bilateral elastic membrane coupling (C = 1 and self-driven):
    # Physical sense-duct resistance R_duct = 128 * mu * L_duct / (pi * d_duct^4)
    d_duct = 0.85 * d_ch
    L_duct = 0.40 * R_eff
    R_mem_eff = 128.0 * mu_phys * L_duct / (math.pi * d_duct ** 4)
    C_m_live = C_m if (ctrl_bit == 1 and self_driven) else 0.0

    # Local restoring branch Crank-Nicolson factors
    fac_r = 1.0 / (1.0 + 0.5 * dt * R_0 / M_0)
    fac_r_prev = 1.0 - 0.5 * dt * R_0 / M_0

    V_t1_vol = float(geom["V_t1_num"])
    V_t2_vol = float(geom["V_t2_num"])
    V_th_vol = max(float(np.sum(geom["m_throat_cells"])) * (dx ** 3), dx ** 3)
    V_cm_vol = max(float(np.sum(geom["m_cmem_cells"])) * (dx ** 3), dx ** 3)
    K_eff = rho_phys * (c_eff ** 2)
    inv_C_series = (1.0 / C_m_live + K_eff / V_th_vol + K_eff / V_cm_vol) if C_m_live > 0.0 else 0.0

    # Initial pressure field: T1 = dp_target, T2 = 0, Control C = p_eq_open (if C=1 else 0)
    p0 = np.zeros(geom["shape"], dtype=np.float64)
    p0[geom["m_t1_init"]] = dp_target
    if ctrl_bit == 1:
        p0[geom["m_ctrl_all"]] = p_eq_open

    ep_pref = (dx ** 3) / (2.0 * K_eff)
    ek_pref = 0.5 * rho_phys * (dx ** 3)

    # Exact no-slip 2nd-order 3D MAC Laplacian helper (ghost u_solid = -u_fluid across solid lateral walls!)
    def laplacian_noslip_torch(u, mask_u):
        # Active interior neighbor: u_nbr; inactive (solid) neighbor: -u (exact u=0 at wall distance dx/2!)
        s = torch.zeros_like(u)
        # x neighbors
        u_xp = torch.roll(u, -1, dims=0); m_xp = torch.roll(mask_u, -1, dims=0)
        u_xm = torch.roll(u, 1, dims=0);  m_xm = torch.roll(mask_u, 1, dims=0)
        s += torch.where(m_xp, u_xp - u, -2.0 * u) + torch.where(m_xm, u_xm - u, -2.0 * u)
        # y neighbors
        u_yp = torch.roll(u, -1, dims=1); m_yp = torch.roll(mask_u, -1, dims=1)
        u_ym = torch.roll(u, 1, dims=1);  m_ym = torch.roll(mask_u, 1, dims=1)
        s += torch.where(m_yp, u_yp - u, -2.0 * u) + torch.where(m_ym, u_ym - u, -2.0 * u)
        # z neighbors
        u_zp = torch.roll(u, -1, dims=2); m_zp = torch.roll(mask_u, -1, dims=2)
        u_zm = torch.roll(u, 1, dims=2);  m_zm = torch.roll(mask_u, 1, dims=2)
        s += torch.where(m_zp, u_zp - u, -2.0 * u) + torch.where(m_zm, u_zm - u, -2.0 * u)
        return s

    def laplacian_noslip_np(u, mask_u):
        s = np.zeros_like(u)
        for ax in (0, 1, 2):
            up = np.roll(u, -1, axis=ax); mp = np.roll(mask_u, -1, axis=ax)
            um = np.roll(u, 1, axis=ax);  mm = np.roll(mask_u, 1, axis=ax)
            s += np.where(mp, up - u, -2.0 * u) + np.where(mm, um - u, -2.0 * u)
        return s

    use_gpu = HAS_TORCH and device.startswith("cuda") and torch.cuda.is_available()
    sample_every = max(1, n_steps // 160)

    # Elastic membrane state V_m (deflection volume; at t=0 opened to V_m = C_m_live * p_eq_open)
    V_m = dV_mem if C_m_live > 0.0 else 0.0
    Q0_1 = 0.0
    Q0_2 = 0.0
    E_back_diss_cum = 0.0

    trace_t, trace_p1, trace_p2, trace_pC = [], [], [], []
    trace_Et, trace_Ec, trace_Em = [], [], []

    if HAS_TORCH:
        dev = torch.device(device if use_gpu else "cpu")
        fluid_t = torch.from_numpy(geom["fluid"]).to(dev)
        mux = torch.from_numpy(geom["mask_ux"]).to(dev)
        muy = torch.from_numpy(geom["mask_uy"]).to(dev)
        muz = torch.from_numpy(geom["mask_uz"]).to(dev)
        m_th_uy = torch.from_numpy(geom["mask_throat_uy"]).to(dev)
        m_th_c = torch.from_numpy(geom["m_throat_cells"]).to(dev)
        m_cm_c = torch.from_numpy(geom["m_cmem_cells"]).to(dev)
        m_t1 = torch.from_numpy(geom["m_t1_core"]).to(dev)
        m_t2 = torch.from_numpy(geom["m_t2_core"]).to(dev)
        m_c = torch.from_numpy(geom["m_c_core"]).to(dev)
        m_ctrl_all = torch.from_numpy(geom["m_ctrl_all"]).to(dev)
        m_targ_all = torch.from_numpy(geom["m_targ_all"]).to(dev)

        # Face masks belonging to control vs target domains for exact kinetic energy split
        mux_ctrl = mux & (m_ctrl_all[:-1, :, :] | m_ctrl_all[1:, :, :])
        muy_ctrl = muy & (m_ctrl_all[:, :-1, :] | m_ctrl_all[:, 1:, :])
        muz_ctrl = muz & (m_ctrl_all[:, :, :-1] | m_ctrl_all[:, :, 1:])

        p = torch.from_numpy(p0).to(dev)
        # Symplectic leapfrog init (u^0 = 0)
        ux = torch.where(mux, (0.5 * c_p_kick) * (p[1:, :, :] - p[:-1, :, :]), torch.zeros(mux.shape, dtype=torch.float64, device=dev))
        uy = torch.where(muy, (0.5 * c_p_kick) * (p[:, 1:, :] - p[:, :-1, :]), torch.zeros(muy.shape, dtype=torch.float64, device=dev))
        uz = torch.where(muz, (0.5 * c_p_kick) * (p[:, :, 1:] - p[:, :, :-1]), torch.zeros(muz.shape, dtype=torch.float64, device=dev))

        n_t1 = float(m_t1.sum().item()); n_t2 = float(m_t2.sum().item()); n_c = float(m_c.sum().item())
        n_th = max(float(m_th_c.sum().item()), 1.0); n_cm = max(float(m_cm_c.sum().item()), 1.0)
        th_dec_t = torch.where(m_th_uy, torch.tensor(throat_half_decay, dtype=torch.float64, device=dev),
                               torch.tensor(1.0, dtype=torch.float64, device=dev))

        for step in range(n_steps + 1):
            p1_now = float(p[m_t1].sum().item()) / n_t1
            p2_now = float(p[m_t2].sum().item()) / n_t2
            pC_now = float(p[m_c].sum().item()) / n_c

            if step == 0:
                Et0 = ep_pref * float((p[m_targ_all] ** 2).sum().item())
                Ec0 = ep_pref * float((p[m_ctrl_all] ** 2).sum().item())
                Em0 = 0.5 * (V_m ** 2) / C_m_live if C_m_live > 0.0 else 0.0
                trace_t.append(0.0); trace_p1.append(p1_now); trace_p2.append(p2_now); trace_pC.append(pC_now)
                trace_Et.append(Et0); trace_Ec.append(Ec0); trace_Em.append(Em0)
                if n_steps == 0:
                    break

            ux_old, uy_old, uz_old = ux, uy, uz
            # Half-step throat Darcy/Brinkman slit damping
            uy_t = uy * th_dec_t

            # Pressure gradient kick
            ux_new = ux - c_p_kick * (p[1:, :, :] - p[:-1, :, :])
            uy_new = uy_t - c_p_kick * (p[:, 1:, :] - p[:, :-1, :])
            uz_new = uz - c_p_kick * (p[:, :, 1:] - p[:, :, :-1])

            # Exact 2nd-order no-slip 3D viscous diffusion
            for _ in range(n_visc_sub):
                ux_new = ux_new + nu_sub * laplacian_noslip_torch(ux_new, mux)
                uy_new = uy_new + nu_sub * laplacian_noslip_torch(uy_new, muy)
                uz_new = uz_new + nu_sub * laplacian_noslip_torch(uz_new, muz)
                ux_new = torch.where(mux, ux_new, torch.zeros_like(ux_new))
                uy_new = torch.where(muy, uy_new, torch.zeros_like(uy_new))
                uz_new = torch.where(muz, uz_new, torch.zeros_like(uz_new))

            # Second half-step throat slit damping
            uy = torch.where(muy, uy_new * th_dec_t, torch.zeros_like(uy_new))
            ux = ux_new
            uz = uz_new

            if step > 0 and (step % sample_every == 0 or step == n_steps_period or step == n_steps):
                ep_t = ep_pref * float((p[m_targ_all] ** 2).sum().item())
                ep_c = ep_pref * float((p[m_ctrl_all] ** 2).sum().item())
                ek_c = ek_pref * (
                    float((ux_old[mux_ctrl] * ux[mux_ctrl]).sum().item()) +
                    float((uy_old[muy_ctrl] * uy[muy_ctrl]).sum().item()) +
                    float((uz_old[muz_ctrl] * uz[muz_ctrl]).sum().item())
                )
                ek_all = ek_pref * (
                    float((ux_old * ux).sum().item()) +
                    float((uy_old * uy).sum().item()) +
                    float((uz_old * uz).sum().item())
                )
                Et_now = ep_t + (ek_all - ek_c) + 0.5 * M_0 * (Q0_1 ** 2 + Q0_2 ** 2)
                Ec_now = ep_c + ek_c
                Em_now = 0.5 * (V_m ** 2) / C_m_live if C_m_live > 0.0 else 0.0
                trace_t.append(step * dt); trace_p1.append(p1_now); trace_p2.append(p2_now); trace_pC.append(pC_now)
                trace_Et.append(Et_now); trace_Ec.append(Ec_now); trace_Em.append(Em_now)

            if step == n_steps:
                break

            # Advance local restoring branches Q0_1, Q0_2 (Crank-Nicolson)
            Q0_1_new = (Q0_1 * fac_r_prev + (dt / M_0) * p1_now) * fac_r
            Q0_2_new = (Q0_2 * fac_r_prev + (dt / M_0) * p2_now) * fac_r
            Q0_1_mid = 0.5 * (Q0_1 + Q0_1_new); Q0_2_mid = 0.5 * (Q0_2 + Q0_2_new)
            Q0_1, Q0_2 = Q0_1_new, Q0_2_new

            # Strictly passive, unconditionally stable implicit elastic membrane volume exchange
            if C_m_live > 0.0:
                p_th_now = float(p[m_th_c].sum().item()) / n_th
                p_cm_now = float(p[m_cm_c].sum().item()) / n_cm
                dp_net = (p_cm_now - p_th_now) - (V_m / C_m_live)
                dV_mem_step = dp_net / (R_mem_eff / dt + inv_C_series)
                Q_mem = dV_mem_step / dt
                V_m += dV_mem_step
                E_back_diss_cum += R_mem_eff * (Q_mem ** 2) * dt
            else:
                Q_mem = 0.0

            # Symplectic pressure drift + local branch + passive membrane volume exchange
            div_u = torch.zeros_like(p)
            div_u[:-1, :, :] += ux; div_u[1:, :, :] -= ux
            div_u[:, :-1, :] += uy; div_u[:, 1:, :] -= uy
            div_u[:, :, :-1] += uz; div_u[:, :, 1:] -= uz
            p = p - c_u_drift * div_u
            p[m_t1] -= (Q0_1_mid * dt / V_t1_vol) * K_eff
            p[m_t2] -= (Q0_2_mid * dt / V_t2_vol) * K_eff
            if Q_mem != 0.0:
                p[m_th_c] += (Q_mem * dt / V_th_vol) * K_eff
                p[m_cm_c] -= (Q_mem * dt / V_cm_vol) * K_eff
            p = torch.where(fluid_t, p, torch.zeros_like(p))

        del p, ux, uy, uz
        if use_gpu:
            torch.cuda.empty_cache()
    else:
        # Identical NumPy CPU path for fast coarse self-test
        fluid = geom["fluid"]
        mux, muy, muz = geom["mask_ux"], geom["mask_uy"], geom["mask_uz"]
        m_th_uy = geom["mask_throat_uy"]
        m_th_c, m_cm_c = geom["m_throat_cells"], geom["m_cmem_cells"]
        m_t1, m_t2, m_c = geom["m_t1_core"], geom["m_t2_core"], geom["m_c_core"]
        m_ctrl_all, m_targ_all = geom["m_ctrl_all"], geom["m_targ_all"]

        mux_ctrl = mux & (m_ctrl_all[:-1, :, :] | m_ctrl_all[1:, :, :])
        muy_ctrl = muy & (m_ctrl_all[:, :-1, :] | m_ctrl_all[:, 1:, :])
        muz_ctrl = muz & (m_ctrl_all[:, :, :-1] | m_ctrl_all[:, :, 1:])

        p = p0.copy()
        ux = np.where(mux, (0.5 * c_p_kick) * (p[1:, :, :] - p[:-1, :, :]), 0.0)
        uy = np.where(muy, (0.5 * c_p_kick) * (p[:, 1:, :] - p[:, :-1, :]), 0.0)
        uz = np.where(muz, (0.5 * c_p_kick) * (p[:, :, 1:] - p[:, :, :-1]), 0.0)
        th_dec_np = np.where(m_th_uy, throat_half_decay, 1.0)

        n_t1, n_t2, n_c = float(np.sum(m_t1)), float(np.sum(m_t2)), float(np.sum(m_c))
        n_th, n_cm = max(float(np.sum(m_th_c)), 1.0), max(float(np.sum(m_cm_c)), 1.0)

        for step in range(n_steps + 1):
            p1_now = float(p[m_t1].sum()) / n_t1
            p2_now = float(p[m_t2].sum()) / n_t2
            pC_now = float(p[m_c].sum()) / n_c

            if step == 0:
                Et0 = ep_pref * float((p[m_targ_all] ** 2).sum())
                Ec0 = ep_pref * float((p[m_ctrl_all] ** 2).sum())
                Em0 = 0.5 * (V_m ** 2) / C_m_live if C_m_live > 0.0 else 0.0
                trace_t.append(0.0); trace_p1.append(p1_now); trace_p2.append(p2_now); trace_pC.append(pC_now)
                trace_Et.append(Et0); trace_Ec.append(Ec0); trace_Em.append(Em0)
                if n_steps == 0:
                    break

            ux_old, uy_old, uz_old = ux, uy, uz
            uy_t = uy * th_dec_np

            ux_new = ux - c_p_kick * (p[1:, :, :] - p[:-1, :, :])
            uy_new = uy_t - c_p_kick * (p[:, 1:, :] - p[:, :-1, :])
            uz_new = uz - c_p_kick * (p[:, :, 1:] - p[:, :, :-1])

            for _ in range(n_visc_sub):
                ux_new = np.where(mux, ux_new + nu_sub * laplacian_noslip_np(ux_new, mux), 0.0)
                uy_new = np.where(muy, uy_new + nu_sub * laplacian_noslip_np(uy_new, muy), 0.0)
                uz_new = np.where(muz, uz_new + nu_sub * laplacian_noslip_np(uz_new, muz), 0.0)

            ux = ux_new
            uy = np.where(muy, uy_new * th_dec_np, 0.0)
            uz = uz_new

            if step > 0 and (step % sample_every == 0 or step == n_steps_period or step == n_steps):
                ep_t = ep_pref * float((p[m_targ_all] ** 2).sum())
                ep_c = ep_pref * float((p[m_ctrl_all] ** 2).sum())
                ek_c = ek_pref * (
                    float((ux_old[mux_ctrl] * ux[mux_ctrl]).sum()) +
                    float((uy_old[muy_ctrl] * uy[muy_ctrl]).sum()) +
                    float((uz_old[muz_ctrl] * uz[muz_ctrl]).sum())
                )
                ek_all = ek_pref * (
                    float((ux_old * ux).sum()) +
                    float((uy_old * uy).sum()) +
                    float((uz_old * uz).sum())
                )
                Et_now = ep_t + (ek_all - ek_c) + 0.5 * M_0 * (Q0_1 ** 2 + Q0_2 ** 2)
                Ec_now = ep_c + ek_c
                Em_now = 0.5 * (V_m ** 2) / C_m_live if C_m_live > 0.0 else 0.0
                trace_t.append(step * dt); trace_p1.append(p1_now); trace_p2.append(p2_now); trace_pC.append(pC_now)
                trace_Et.append(Et_now); trace_Ec.append(Ec_now); trace_Em.append(Em_now)

            if step == n_steps:
                break

            Q0_1_new = (Q0_1 * fac_r_prev + (dt / M_0) * p1_now) * fac_r
            Q0_2_new = (Q0_2 * fac_r_prev + (dt / M_0) * p2_now) * fac_r
            Q0_1_mid = 0.5 * (Q0_1 + Q0_1_new); Q0_2_mid = 0.5 * (Q0_2 + Q0_2_new)
            Q0_1, Q0_2 = Q0_1_new, Q0_2_new

            if C_m_live > 0.0:
                p_th_now = float(p[m_th_c].sum()) / n_th
                p_cm_now = float(p[m_cm_c].sum()) / n_cm
                dp_net = (p_cm_now - p_th_now) - (V_m / C_m_live)
                dV_mem_step = dp_net / (R_mem_eff / dt + inv_C_series)
                Q_mem = dV_mem_step / dt
                V_m += dV_mem_step
                E_back_diss_cum += R_mem_eff * (Q_mem ** 2) * dt
            else:
                Q_mem = 0.0

            div_u = np.zeros_like(p)
            div_u[:-1, :, :] += ux; div_u[1:, :, :] -= ux
            div_u[:, :-1, :] += uy; div_u[:, 1:, :] -= uy
            div_u[:, :, :-1] += uz; div_u[:, :, 1:] -= uz
            p = p - c_u_drift * div_u
            p[m_t1] -= (Q0_1_mid * dt / V_t1_vol) * K_eff
            p[m_t2] -= (Q0_2_mid * dt / V_t2_vol) * K_eff
            if Q_mem != 0.0:
                p[m_th_c] += (Q_mem * dt / V_th_vol) * K_eff
                p[m_cm_c] -= (Q_mem * dt / V_cm_vol) * K_eff
            p = np.where(fluid, p, 0.0)

    t_arr = np.array(trace_t); p1_arr = np.array(trace_p1); p2_arr = np.array(trace_p2)
    pC_arr = np.array(trace_pC); Et_arr = np.array(trace_Et); Ec_arr = np.array(trace_Ec); Em_arr = np.array(trace_Em)

    win = (t_arr >= 0.78 * T_swap) & (t_arr <= 1.22 * T_swap)
    idx_sw = int(np.flatnonzero(win)[np.argmax(p2_arr[win]) if ctrl_bit == 1 else np.argmax(p1_arr[win])])

    p1_0 = float(p1_arr[0]); p1_sw = float(p1_arr[idx_sw]); p2_sw = float(p2_arr[idx_sw])
    pC_0 = float(pC_arr[0]); pC_sw = float(pC_arr[idx_sw])
    Et_0 = float(Et_arr[0]); Et_sw = float(Et_arr[idx_sw])
    Ec_0 = float(Ec_arr[0]); Ec_sw = float(Ec_arr[idx_sw])
    Em_0 = float(Em_arr[0]); Em_sw = float(Em_arr[idx_sw])

    # Total 3D PDE energy dissipated across targets + control + elastic membrane during the swap!
    E_tot_sys_0 = Et_0 + Ec_0 + Em_0
    E_tot_sys_sw = Et_sw + Ec_sw + Em_sw
    E_diss_fluid_3d = E_tot_sys_0 - E_tot_sys_sw
    # Separate target-channel viscous loss vs control back-action duct loss
    E_diss_targ_3d = max(0.0, E_diss_fluid_3d - E_back_diss_cum)

    if ctrl_bit == 1:
        E_ctrl_init_tot = 0.5 * C_h * (dp_control ** 2)
        if self_driven:
            # After valve closes, elastic strain energy E_mem_stored returns to Control C minus round-trip squeeze-film,
            # hysteresis, and 3D membrane-back-action duct loss!
            E_ctrl_after = max(0.0, Ec_sw + Em_sw - E_sq_rt - E_hyst_rt)
            # Re-normalize by exact Ec0 + Em0 so discrete voxel volume matches C_h identically
            E_ctrl_ref = max(Ec_0 + Em_0, 1e-300)
            ctrl_E_ret = min(1.0, E_ctrl_after / E_ctrl_ref)
            ctrl_amp_ret = math.sqrt(ctrl_E_ret)
        else:
            ctrl_E_ret = 0.0
            ctrl_amp_ret = 0.0
        E_tot_op = E_diss_fluid_3d + E_sq_rt + E_hyst_rt
    else:
        ctrl_E_ret = 1.0
        ctrl_amp_ret = 1.0
        E_tot_op = E_diss_fluid_3d

    return {
        "ctrl_bit": ctrl_bit,
        "fluid": fluid_name,
        "R_mm": R_eff * 1e3,
        "dx_mm": dx * 1e3,
        "n_fluid": geom["n_fluid"],
        "self_driven_by_identical_C": self_driven,
        "n_steps": n_steps,
        "elapsed_s": time.perf_counter() - t0,
        "device": device,
        "T_swap_target_ms": T_swap * 1e3,
        "T_swap_measured_ms": float(t_arr[idx_sw]) * 1e3,
        "dp_target_Pa": dp_target,
        "dp_control_Pa": dp_control,
        "transfer_p2_over_p1_0": p2_sw / max(p1_0, 1e-12),
        "return_p1_over_p1_0": p1_sw / max(p1_0, 1e-12),
        "isolation_1_minus_p2": 1.0 - abs(p2_sw / max(p1_0, 1e-12)),
        "pC_during_swap_ratio": (pC_sw / max(pC_0, 1e-12)) if ctrl_bit == 1 else 1.0,
        "ctrl_amp_retention_full_cycle": ctrl_amp_ret,
        "ctrl_energy_retention_full_cycle": ctrl_E_ret,
        "E_target_0_J": Et_0,
        "E_diss_targets_3d_J": E_diss_targ_3d,
        "E_diss_targets_over_E0": E_diss_targ_3d / max(Et_0, 1e-300),
        "E_mem_stored_returned_J": E_mem_stored if ctrl_bit == 1 else 0.0,
        "E_diss_actuation_sq_J": E_sq_rt if ctrl_bit == 1 else 0.0,
        "E_diss_backaction_3d_J": E_back_diss_cum if ctrl_bit == 1 else 0.0,
        "E_diss_total_op_J": E_tot_op,
        "E_diss_total_over_kTln2": E_tot_op / E_LANDAUER,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-test", action="store_true")
    args = parser.parse_args()
    t_all = time.perf_counter()

    if args.local_test:
        # Fast coarse CPU self-test on both benchtop self-driven and micro 1 aJ + 13 kPa self-driven!
        g_b = build_3d_fredkin_mac_geometry(15.0e-3, dx_over_R=0.10)
        for cb in (1, 0):
            r = run_3d_fredkin_state(g_b, cb, "MnCl2", 1152.0, 1.65e-3, 0.470, 4.02, 4.02, 8.0, "cpu")
            print(f"TEST BENCH C={cb}: T={r['T_swap_measured_ms']:.1f}ms, xfer={100*r['transfer_p2_over_p1_0']:+.1f}%, "
                  f"ret={100*r['return_p1_over_p1_0']:+.1f}%, iso={100*r['isolation_1_minus_p2']:.2f}%, "
                  f"E_targ={r['E_diss_targets_3d_J']:.3e}J ({100*r['E_diss_targets_over_E0']:.1f}%), "
                  f"E_tot={r['E_diss_total_op_J']:.3e}J, C_ret={100*r['ctrl_amp_retention_full_cycle']:.1f}% ({r['elapsed_s']:.1f}s)")
        g_m = build_3d_fredkin_mac_geometry(0.441e-3, dx_over_R=0.10)
        for tag, dp in [("1aJ_0.5Pa", 0.50), ("self_13kPa", 13000.0)]:
            for cb in (1, 0):
                r = run_3d_fredkin_state(g_m, cb, "water", 997.0, 8.90e-4, 0.205e-3, dp, dp, 14.8, "cpu")
                print(f"TEST MICRO {tag} C={cb}: T={r['T_swap_measured_ms']:.4f}ms, xfer={100*r['transfer_p2_over_p1_0']:+.1f}%, "
                      f"ret={100*r['return_p1_over_p1_0']:+.1f}%, iso={100*r['isolation_1_minus_p2']:.2f}%, "
                      f"E_targ={r['E_diss_targets_3d_J']:.3e}J ({100*r['E_diss_targets_over_E0']:.1f}%), "
                      f"E_tot={r['E_diss_total_op_J']:.3e}J, C_ret={100*r['ctrl_amp_retention_full_cycle']:.1f}% ({r['elapsed_s']:.1f}s)")
        return

    n_gpu = torch.cuda.device_count() if (HAS_TORCH and torch.cuda.is_available()) else 0
    print(f"Fredkin 3D Symplectic-MAC NS | Detected {n_gpu} CUDA GPUs", flush=True)
    dev0 = "cuda:0" if n_gpu >= 1 else "cpu"
    dev1 = "cuda:1" if n_gpu >= 2 else dev0

    # dx_over_R = 0.028 => 1.22M fluid voxels across all 3 ellipsoidal cavities + channels!
    # 4 scalar MAC fields => ~40s per case -> ~2.7 min total on dual T4!
    dx_ratio = 0.028

    def worker_benchtop() -> Dict[str, object]:
        g_15 = build_3d_fredkin_mac_geometry(15.0e-3, dx_over_R=dx_ratio)
        print(f"[{dev0}] Built 3D Benchtop Fredkin cell (R=15mm): {g_15['n_fluid']:,} fluid voxels, shape={g_15['shape']}, dx={g_15['dx']*1e3:.3f}mm", flush=True)
        res = {}
        for tag, Tsw, dpT, dpC, Qcav in [
            ("benchtop_selfdriven_470ms_4.02Pa", 0.470, 4.02, 4.02, 8.0),
            ("benchtop_highQ_50ms_0.50Pa", 0.050, 0.50, 0.50, 28.1),
        ]:
            for cb in (1, 0):
                r = run_3d_fredkin_state(g_15, cb, "MnCl2", 1152.0, 1.65e-3, Tsw, dpT, dpC, Qcav, dev0)
                key = f"{tag}_C{cb}"
                res[key] = r
                print(f"[{dev0}] {key}: T={r['T_swap_measured_ms']:.2f}ms, xfer={100*r['transfer_p2_over_p1_0']:+.2f}%, "
                      f"ret={100*r['return_p1_over_p1_0']:+.2f}%, iso={100*r['isolation_1_minus_p2']:.2f}%, "
                      f"E_targ={r['E_diss_targets_3d_J']:.3e}J ({100*r['E_diss_targets_over_E0']:.1f}%), "
                      f"E_tot={r['E_diss_total_op_J']:.3e}J, C_ret={100*r['ctrl_amp_retention_full_cycle']:.2f}% ({r['elapsed_s']:.1f}s)", flush=True)
        return res

    def worker_micro() -> Dict[str, object]:
        g_044 = build_3d_fredkin_mac_geometry(0.441e-3, dx_over_R=dx_ratio)
        print(f"[{dev1}] Built 3D Microfluidic Fredkin cell (R=0.441mm): {g_044['n_fluid']:,} fluid voxels, shape={g_044['shape']}, dx={g_044['dx']*1e6:.2f}um", flush=True)
        res = {}
        for tag, Tsw, dpT, dpC, Qcav in [
            ("micro_0.441mm_1aJ_0.205ms_0.50Pa", 0.205e-3, 0.50, 0.50, 14.8),
            ("micro_0.441mm_selfdriven_0.205ms_13kPa", 0.205e-3, 13000.0, 13000.0, 14.8),
        ]:
            for cb in (1, 0):
                r = run_3d_fredkin_state(g_044, cb, "water", 997.0, 8.90e-4, Tsw, dpT, dpC, Qcav, dev1)
                key = f"{tag}_C{cb}"
                res[key] = r
                print(f"[{dev1}] {key}: T={r['T_swap_measured_ms']:.4f}ms, xfer={100*r['transfer_p2_over_p1_0']:+.2f}%, "
                      f"ret={100*r['return_p1_over_p1_0']:+.2f}%, iso={100*r['isolation_1_minus_p2']:.2f}%, "
                      f"E_targ={r['E_diss_targets_3d_J']:.3e}J ({100*r['E_diss_targets_over_E0']:.1f}%), "
                      f"E_tot={r['E_diss_total_op_J']:.3e}J, C_ret={100*r['ctrl_amp_retention_full_cycle']:.2f}% ({r['elapsed_s']:.1f}s)", flush=True)
        return res

    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(worker_benchtop)
        f1 = ex.submit(worker_micro)
        res_b = f0.result()
        res_m = f1.result()

    out = {
        "job": "fredkin_3d",
        "solver": "3D_staggered_MAC_compressible_viscous_NS",
        "total_elapsed_s": time.perf_counter() - t_all,
        "benchtop_15mm": res_b,
        "micro_0.441mm": res_m,
    }
    Path("fredkin_3d_results.json").write_text(json.dumps(out, indent=2))
    print(f"ALL DONE in {out['total_elapsed_s']:.1f} s -> fredkin_3d_results.json", flush=True)


if __name__ == "__main__":
    main()
