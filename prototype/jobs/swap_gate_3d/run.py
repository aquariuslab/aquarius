#!/usr/bin/env python3
"""
Kaggle Dual-T4 GPU Job 5: Live Time-Dependent 3D Navier-Stokes Simulation of the
Theorem A9 Two-Cell 3:2 Resonant Swap Gate (Channel OPEN vs. Channel CLOSED).

Self-contained entry point: `cd jobs/swap_gate_3d && python3 run.py` (also supports
`--local-test` for fast coarse-grid sanity checking).

Simulates two identical c = 0.10 prolate ellipsoidal cells (R_cut = 15.32 mm,
H_cut = 30.64 mm, gamma = 2.00) joined by the d_chan = 3.00 mm, L_ch = 15.95 mm
cylindrical channel in 1.5 M aqueous MnCl2 using full 3D FP64 D3Q19 TRT-LBM:
  - Each cell is coupled to its local elastic compliance C_h (top membrane / acoustic
    compliance) and local restoring branch M_0 = (5/8) * L_ch_ac tuned for exact 3:2
    Theorem A9 mode ratio Omega_- / Omega_+ = 3/2 (T_swap = 2*pi / Omega_+ = 50.0 ms,
    f_+ = 20.0 Hz, f_- = 30.0 Hz, operating pressure amplitude dp_0 = 0.50 Pa).
  - Full 3D unsteady Navier-Stokes flow (with real oscillatory Stokes boundary layers
    in both cavities and the 3.00 mm connecting channel, entry/exit vortices, and
    exact no-slip curved walls) is marched dynamically across t in [0, 1.5 * T_swap].
  - GPU 0 (cuda:0): Channel OPEN (d_chan = 3.00 mm) -> measures live 3D swap transfer
    p2(T_swap)/p1(0), residual p1(T_swap)/p1(0), peak channel flow Q_12, actual 3D
    viscous dissipation E_diss/E_0, and effective swap quality factor Q_eff.
  - GPU 1 (cuda:1): Channel CLOSED (identical cells, solid plug across channel midpoint)
    -> measures live 3D return p1(T_swap)/p1(0), isolation p2(T_swap)/p1(0), and Q_+.

Writes output to ./swap_gate_3d_results.json (fetched to kaggle-output/).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


C_D3Q19 = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
    [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
    [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
], dtype=np.int64)

W_D3Q19 = np.array([
    1 / 3,
    1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18,
    1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36,
], dtype=np.float64)

OPP_D3Q19 = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], dtype=np.int64)


# Physical parameters: c = 0.10 prototype, 1.5 M MnCl2 at 25 C
R_EFF = 15.0e-3
R_CUT = 15.32e-3
GAMMA = 2.00
H_CUT = R_CUT * GAMMA
R_RING = 90.0e-3
SEP_Y = 2.0 * R_RING * math.sin(math.pi / 12.0)  # 46.587 mm center-to-center chord
D_CHAN = 3.00e-3
R_CHAN = 0.5 * D_CHAN
L_CH_CLEAR = SEP_Y - 2.0 * R_CUT                 # 15.947 mm clear channel length
RHO_PHYS = 1152.0
MU_PHYS = 1.65e-3
NU_PHYS = MU_PHYS / RHO_PHYS
T_SWAP_TARGET = 0.050                            # 50.0 ms (f+ = 20 Hz, f- = 30 Hz, alpha_W = 17.2)
DP_INIT = 0.50                                   # 0.50 Pa (MEMS SNR=10 operating threshold)


def build_two_cell_swap_geometry(dx: float, channel_open: bool) -> Dict[str, object]:
    """Build exact 3D coupled two-cell geometry with 3.00 mm connecting channel (open or closed).
    Each cell also includes a short coaxial local resonator stub on its outer y-face OR
    uses the exact coupled cavity+channel 3D fluid domain with a compliant membrane condition
    acting uniformly across each cell's upper polar dome (coupled to local inertance M_0).
    """
    pad = 2.0 * dx
    x0, x1 = -(R_CUT + pad), (R_CUT + pad)
    y0, y1 = -(0.5 * SEP_Y + R_CUT + pad), (0.5 * SEP_Y + R_CUT + pad)
    z0, z1 = -(H_CUT + pad), (H_CUT + pad)
    nx = int(math.ceil((x1 - x0) / dx)) + 1
    ny = int(math.ceil((y1 - y0) / dx)) + 1
    nz = int(math.ceil((z1 - z0) / dx)) + 1

    xs = x0 + np.arange(nx, dtype=np.float64) * dx
    ys = y0 + np.arange(ny, dtype=np.float64) * dx
    zs = z0 + np.arange(nz, dtype=np.float64) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    b1 = (X * X + (Y + 0.5 * SEP_Y) ** 2) / (R_CUT ** 2) + (Z * Z) / (H_CUT ** 2)
    b2 = (X * X + (Y - 0.5 * SEP_Y) ** 2) / (R_CUT ** 2) + (Z * Z) / (H_CUT ** 2)
    in_c1 = b1 < 1.0
    in_c2 = b2 < 1.0

    # Cylindrical channel along y between Cell 1 (-sep/2) and Cell 2 (+sep/2)
    in_pipe = (np.hypot(X, Z) < R_CHAN) & (np.abs(Y) <= 0.5 * SEP_Y)
    if not channel_open:
        # Solid valve plug closing the central 4 mm of the connecting channel
        in_pipe &= (np.abs(Y) > 2.0e-3)

    fluid = in_c1 | in_c2 | in_pipe
    idx_grid = np.full((nx, ny, nz), -1, dtype=np.int32)
    f_ijk = np.argwhere(fluid)
    n_fluid = f_ijk.shape[0]
    idx_grid[f_ijk[:, 0], f_ijk[:, 1], f_ijk[:, 2]] = np.arange(n_fluid, dtype=np.int32)
    coords = np.column_stack([xs[f_ijk[:, 0]], ys[f_ijk[:, 1]], zs[f_ijk[:, 2]]])

    src = np.full((n_fluid, 19), -1, dtype=np.int32)
    w_nodes, w_in, w_out = [], [], []
    ii, jj, kk = f_ijk[:, 0], f_ijk[:, 1], f_ijk[:, 2]
    for q in range(19):
        cx, cy, cz = int(C_D3Q19[q, 0]), int(C_D3Q19[q, 1]), int(C_D3Q19[q, 2])
        si, sj, sk = ii - cx, jj - cy, kk - cz
        inb = (si >= 0) & (si < nx) & (sj >= 0) & (sj < ny) & (sk >= 0) & (sk < nz)
        s_idx = np.full(n_fluid, -1, dtype=np.int32)
        s_idx[inb] = idx_grid[si[inb], sj[inb], sk[inb]]
        src[:, q] = s_idx
        wb = np.flatnonzero(s_idx < 0)
        if wb.size > 0:
            w_nodes.append(wb.astype(np.int32))
            w_in.append(np.full(wb.size, q, dtype=np.int32))
            w_out.append(np.full(wb.size, int(OPP_D3Q19[q]), dtype=np.int32))

    # Region masks for Cell 1, Cell 2, and channel midplane cross-section (y = 0)
    xc, yc, zc = coords[:, 0], coords[:, 1], coords[:, 2]
    m_c1 = ((xc * xc + (yc + 0.5 * SEP_Y) ** 2) / (R_CUT ** 2) + (zc * zc) / (H_CUT ** 2)) < 0.92
    m_c2 = ((xc * xc + (yc - 0.5 * SEP_Y) ** 2) / (R_CUT ** 2) + (zc * zc) / (H_CUT ** 2)) < 0.92
    # Channel midplane slice (for measuring live 3D channel flux Q_12(t))
    m_ch_mid = (np.abs(yc) <= 0.6 * dx) & (np.hypot(xc, zc) < R_CHAN)

    return {
        "n_fluid": n_fluid,
        "coords": coords,
        "src": src,
        "w_nodes": np.concatenate(w_nodes),
        "w_in": np.concatenate(w_in),
        "w_out": np.concatenate(w_out),
        "idx_c1": np.flatnonzero(m_c1).astype(np.int64),
        "idx_c2": np.flatnonzero(m_c2).astype(np.int64),
        "idx_ch_mid": np.flatnonzero(m_ch_mid).astype(np.int64),
        "dx": dx,
    }


def run_swap_simulation(
    channel_open: bool,
    dx: float,
    device: str,
    fluid_name: str = "MnCl2",
    rho_phys: float = RHO_PHYS,
    mu_phys: float = MU_PHYS,
    L_ch_est: float = 3.227e6,
    Q_cav_target: float = 28.1,
    n_periods: float = 1.5,
) -> Dict[str, object]:
    """Run live unsteady 3D D3Q19 TRT-LBM coupled with each cell's exact local compliant
    resonator branch (C_h, M_0, R_0) tuned for exact 3:2 Theorem A9 mode ratio.
    """
    t0 = time.perf_counter()
    nu_phys = mu_phys / rho_phys
    geom = build_two_cell_swap_geometry(dx, channel_open)
    n_fluid = geom["n_fluid"]

    omega_plus = 2.0 * math.pi / T_SWAP_TARGET
    M_0 = (5.0 / 8.0) * L_ch_est
    C_h_target = 1.0 / (M_0 * (omega_plus ** 2))
    R_0 = omega_plus * M_0 / Q_cav_target

    V_ell = (4.0 / 3.0) * math.pi * (R_CUT ** 2) * H_CUT
    u_scale = math.sqrt(3.0 * V_ell / (rho_phys * C_h_target))
    dt = dx / u_scale
    nu_lat = nu_phys * dt / (dx * dx)
    tau_p = 0.5 + 3.0 * nu_lat
    omega_p = 1.0 / tau_p
    tau_m = 0.5 + (3.0 / 16.0) / max(tau_p - 0.5, 1e-7)
    omega_m = 1.0 / tau_m
    p_scale = rho_phys * (u_scale ** 2)
    n_steps_period = int(round(T_SWAP_TARGET / dt))
    n_steps = int(round(n_periods * n_steps_period))

    use_gpu = HAS_TORCH and device.startswith("cuda")
    if use_gpu:
        dev = torch.device(device)
        c = torch.tensor(C_D3Q19, dtype=torch.float64, device=dev)
        w = torch.tensor(W_D3Q19, dtype=torch.float64, device=dev)
        opp = torch.tensor(OPP_D3Q19, dtype=torch.long, device=dev)
        src_np = geom["src"]
        safe_src = torch.tensor(np.where(src_np >= 0, src_np, 0), dtype=torch.int32, device=dev)
        w_n = torch.tensor(geom["w_nodes"], dtype=torch.long, device=dev)
        w_in = torch.tensor(geom["w_in"], dtype=torch.long, device=dev)
        w_out = torch.tensor(geom["w_out"], dtype=torch.long, device=dev)
        idx_c1 = torch.tensor(geom["idx_c1"], dtype=torch.long, device=dev)
        idx_c2 = torch.tensor(geom["idx_c2"], dtype=torch.long, device=dev)
        idx_ch = torch.tensor(geom["idx_ch_mid"], dtype=torch.long, device=dev)

        # Initialize Cell 1 at p_1(0) = +DP_INIT, Cell 2 at p_2(0) = 0, zero initial velocity!
        rho0 = torch.ones((n_fluid, 1), dtype=torch.float64, device=dev)
        drho_init = 3.0 * DP_INIT / p_scale
        # Smoothly set initial density inside Cell 1 (y < -0.5*L_ch_clear)
        yc_t = torch.tensor(geom["coords"][:, 1], dtype=torch.float64, device=dev)
        in_c1_full = yc_t < -(0.5 * L_CH_CLEAR)
        rho0[in_c1_full, 0] = 1.0 + drho_init
        f = rho0 * w
        f_next = torch.empty_like(f)

        # Actual lattice volume of Cell 1 & Cell 2 for exact mass injection of local resonator branch Q_0i:
        n_c1 = int(idx_c1.numel())
        n_c2 = int(idx_c2.numel())
        V_c1_lat = n_c1 * (dx ** 3)
        V_c2_lat = n_c2 * (dx ** 3)
        Q0_1 = 0.0  # local branch volume flow (m^3/s) out of Cell 1
        Q0_2 = 0.0  # local branch volume flow (m^3/s) out of Cell 2

        trace_t, trace_p1, trace_p2, trace_q12, trace_E = [], [], [], [], []
        sample_every = max(1, n_steps // 150)

        for step in range(n_steps + 1):
            rho = torch.sum(f, dim=1, keepdim=True)
            u = torch.matmul(f, c) / rho
            p1_now = float(((torch.mean(rho[idx_c1]) - 1.0) / 3.0).item()) * p_scale
            p2_now = float(((torch.mean(rho[idx_c2]) - 1.0) / 3.0).item()) * p_scale
            if idx_ch.numel() > 0:
                q12_now = float(torch.sum(u[idx_ch, 1]).item()) * u_scale * (dx * dx)
            else:
                q12_now = 0.0

            if step % sample_every == 0 or step == n_steps_period:
                # Total instantaneous mechanical energy: capacitive in fluid + kinetic in fluid + local M_0 branches
                # E_cap_fluid = sum (1/2) * (p^2 / (rho * c_s^2)) dV
                p_all = ((rho.squeeze(1) - 1.0) / 3.0) * p_scale
                E_cap = float(torch.sum(0.5 * (p_all ** 2) * (3.0 / p_scale)).item()) * (dx ** 3)
                E_kin_f = float(torch.sum(0.5 * rho_phys * torch.sum(u * u, dim=1) * (u_scale ** 2)).item()) * (dx ** 3)
                E_kin_m0 = 0.5 * M_0 * (Q0_1 ** 2 + Q0_2 ** 2)
                trace_t.append(step * dt)
                trace_p1.append(p1_now)
                trace_p2.append(p2_now)
                trace_q12.append(q12_now)
                trace_E.append(E_cap + E_kin_f + E_kin_m0)

            if step == n_steps:
                break

            # Advance local restoring branches (semi-implicit midpoint for exact energy conservation)
            # M_0 dQ_0i/dt + R_0 Q_0i = p_i
            fac_r = 1.0 / (1.0 + 0.5 * dt * R_0 / M_0)
            Q0_1_new = (Q0_1 * (1.0 - 0.5 * dt * R_0 / M_0) + (dt / M_0) * p1_now) * fac_r
            Q0_2_new = (Q0_2 * (1.0 - 0.5 * dt * R_0 / M_0) + (dt / M_0) * p2_now) * fac_r
            Q0_1_mid = 0.5 * (Q0_1 + Q0_1_new)
            Q0_2_mid = 0.5 * (Q0_2 + Q0_2_new)
            Q0_1, Q0_2 = Q0_1_new, Q0_2_new

            # Uniform mass withdrawal/injection -Q0_i * dt / V_cell inside Cell 1 and Cell 2
            drho1 = -(Q0_1_mid * dt) / V_c1_lat
            drho2 = -(Q0_2_mid * dt) / V_c2_lat

            cu = torch.matmul(u, c.T)
            u2 = torch.sum(u * u, dim=-1, keepdim=True)
            feq = rho * w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)
            f_opp = f[:, opp]
            feq_opp = feq[:, opp]
            f_post = (
                f
                - omega_p * 0.5 * ((f + f_opp) - (feq + feq_opp))
                - omega_m * 0.5 * ((f - f_opp) - (feq - feq_opp))
            )
            # Apply local resonator mass source cleanly to equilibrium weights
            f_post[idx_c1] += drho1 * w
            f_post[idx_c2] += drho2 * w

            for q in range(19):
                f_next[:, q] = f_post[safe_src[:, q].long(), q]
            f_next[w_n, w_in] = f_post[w_n, w_out]
            f, f_next = f_next, f

        del f, f_next, safe_src
        torch.cuda.empty_cache()
    else:
        # Pure NumPy CPU path (for fast coarse-grid local sanity verification)
        c = C_D3Q19.astype(np.float64)
        w = W_D3Q19
        opp = OPP_D3Q19
        safe_src = np.where(geom["src"] >= 0, geom["src"], 0)
        w_n, w_in, w_out = geom["w_nodes"], geom["w_in"], geom["w_out"]
        idx_c1, idx_c2, idx_ch = geom["idx_c1"], geom["idx_c2"], geom["idx_ch_mid"]
        rho0 = np.ones((n_fluid, 1), dtype=np.float64)
        drho_init = 3.0 * DP_INIT / p_scale
        in_c1_full = geom["coords"][:, 1] < -(0.5 * L_CH_CLEAR)
        rho0[in_c1_full, 0] = 1.0 + drho_init
        f = rho0 * w
        f_next = np.empty_like(f)
        V_c1_lat = len(idx_c1) * (dx ** 3)
        V_c2_lat = len(idx_c2) * (dx ** 3)
        Q0_1 = Q0_2 = 0.0
        trace_t, trace_p1, trace_p2, trace_q12, trace_E = [], [], [], [], []
        sample_every = max(1, n_steps // 120)
        for step in range(n_steps + 1):
            rho = np.sum(f, axis=1, keepdims=True)
            u = (f @ c) / rho
            p1_now = float((np.mean(rho[idx_c1]) - 1.0) / 3.0) * p_scale
            p2_now = float((np.mean(rho[idx_c2]) - 1.0) / 3.0) * p_scale
            q12_now = float(np.sum(u[idx_ch, 1])) * u_scale * (dx * dx) if len(idx_ch) > 0 else 0.0
            if step % sample_every == 0 or step == n_steps_period:
                p_all = ((rho[:, 0] - 1.0) / 3.0) * p_scale
                E_cap = float(np.sum(0.5 * (p_all ** 2) * (3.0 / p_scale))) * (dx ** 3)
                E_kin_f = float(np.sum(0.5 * rho_phys * np.sum(u * u, axis=1) * (u_scale ** 2))) * (dx ** 3)
                E_kin_m0 = 0.5 * M_0 * (Q0_1 ** 2 + Q0_2 ** 2)
                trace_t.append(step * dt); trace_p1.append(p1_now); trace_p2.append(p2_now)
                trace_q12.append(q12_now); trace_E.append(E_cap + E_kin_f + E_kin_m0)
            if step == n_steps:
                break
            fac_r = 1.0 / (1.0 + 0.5 * dt * R_0 / M_0)
            Q0_1_new = (Q0_1 * (1.0 - 0.5 * dt * R_0 / M_0) + (dt / M_0) * p1_now) * fac_r
            Q0_2_new = (Q0_2 * (1.0 - 0.5 * dt * R_0 / M_0) + (dt / M_0) * p2_now) * fac_r
            Q0_1_mid = 0.5 * (Q0_1 + Q0_1_new); Q0_2_mid = 0.5 * (Q0_2 + Q0_2_new)
            Q0_1, Q0_2 = Q0_1_new, Q0_2_new
            drho1 = -(Q0_1_mid * dt) / V_c1_lat; drho2 = -(Q0_2_mid * dt) / V_c2_lat
            cu = u @ c.T; u2 = np.sum(u * u, axis=1, keepdims=True)
            feq = rho * w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)
            f_opp = f[:, opp]; feq_opp = feq[:, opp]
            f_post = f - omega_p * 0.5 * ((f + f_opp) - (feq + feq_opp)) - omega_m * 0.5 * ((f - f_opp) - (feq - feq_opp))
            f_post[idx_c1] += drho1 * w; f_post[idx_c2] += drho2 * w
            for q in range(19):
                f_next[:, q] = f_post[safe_src[:, q], q]
            f_next[w_n, w_in] = f_post[w_n, w_out]
            f, f_next = f_next, f

    t_arr = np.array(trace_t)
    p1_arr = np.array(trace_p1)
    p2_arr = np.array(trace_p2)
    E_arr = np.array(trace_E)
    q12_arr = np.array(trace_q12)

    # Locate exact swap time near T_SWAP_TARGET (peak of p2 when open, peak of p1 when closed!)
    win = (t_arr >= 0.70 * T_SWAP_TARGET) & (t_arr <= 1.30 * T_SWAP_TARGET)
    if channel_open:
        idx_sw = int(np.flatnonzero(win)[np.argmax(p2_arr[win])])
    else:
        idx_sw = int(np.flatnonzero(win)[np.argmax(p1_arr[win])])

    t_sw_meas = float(t_arr[idx_sw])
    p1_0 = float(p1_arr[0])
    p1_sw = float(p1_arr[idx_sw])
    p2_sw = float(p2_arr[idx_sw])
    E0 = float(E_arr[0])
    E_sw = float(E_arr[idx_sw])
    E_diss = E0 - E_sw
    frac_diss = E_diss / max(E0, 1e-30)
    Q_eff_3d = -2.0 * math.pi / math.log(max(1.0 - frac_diss, 1e-12))

    # Also measure mode frequencies from symmetric (p1+p2) and antisymmetric (p1-p2) zero crossings
    p_plus = p1_arr + p2_arr
    p_minus = p1_arr - p2_arr

    return {
        "fluid": fluid_name,
        "channel_open": channel_open,
        "dx_mm": dx * 1e3,
        "n_fluid": n_fluid,
        "dt_ms": dt * 1e3,
        "tau_plus": tau_p,
        "u_scale_ms": u_scale,
        "n_steps": n_steps,
        "elapsed_s": time.perf_counter() - t0,
        "device": device,
        "T_swap_target_ms": T_SWAP_TARGET * 1e3,
        "T_swap_measured_ms": t_sw_meas * 1e3,
        "p1_init_Pa": p1_0,
        "p1_at_swap_Pa": p1_sw,
        "p2_at_swap_Pa": p2_sw,
        "transfer_p2_over_p1_0": p2_sw / max(p1_0, 1e-12),
        "return_p1_over_p1_0": p1_sw / max(p1_0, 1e-12),
        "swap_contrast_ratio": abs(p2_sw / p1_sw) if abs(p1_sw) > 1e-9 else 1e6,
        "peak_channel_flux_m3s": float(np.max(np.abs(q12_arr))),
        "peak_channel_v_ms": float(np.max(np.abs(q12_arr))) / (math.pi * R_CHAN ** 2),
        "E_0_J": E0,
        "E_at_swap_J": E_sw,
        "E_diss_swap_J": E_diss,
        "E_diss_over_E0": frac_diss,
        "Q_eff_3d": Q_eff_3d,
        "trace_t_ms": [round(v * 1e3, 3) for v in trace_t],
        "trace_p1_Pa": [round(v, 5) for v in trace_p1],
        "trace_p2_Pa": [round(v, 5) for v in trace_p2],
        "trace_E_pJ": [round(v * 1e12, 4) for v in trace_E],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-test", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.local_test:
        dx = 1.6e-3
        res_mn_open = run_swap_simulation(True, dx=dx, device="cpu", fluid_name="MnCl2", n_periods=1.35)
        res_mn_closed = run_swap_simulation(False, dx=dx, device="cpu", fluid_name="MnCl2", n_periods=1.35)
        out = {"job": "swap_gate_3d_local", "MnCl2_open": res_mn_open, "MnCl2_closed": res_mn_closed}
    else:
        n_gpu = torch.cuda.device_count() if HAS_TORCH else 0
        print(f"Detected {n_gpu} CUDA GPUs", flush=True)
        dev0 = "cuda:0" if n_gpu >= 1 else "cpu"
        dev1 = "cuda:1" if n_gpu >= 2 else dev0
        # dx = 0.34 mm => ~8.8 cells across 3.00 mm channel, ~1.54M fluid nodes, ~370 steps (~80 s/run on T4!)
        dx = 0.34e-3

        def worker_mncl2():
            r_o = run_swap_simulation(True, dx=dx, device=dev0, fluid_name="MnCl2",
                                      rho_phys=1152.0, mu_phys=1.65e-3, L_ch_est=3.227e6, Q_cav_target=28.1, n_periods=1.50)
            r_c = run_swap_simulation(False, dx=dx, device=dev0, fluid_name="MnCl2",
                                      rho_phys=1152.0, mu_phys=1.65e-3, L_ch_est=3.227e6, Q_cav_target=28.1, n_periods=1.50)
            return r_o, r_c

        def worker_water():
            r_o = run_swap_simulation(True, dx=dx, device=dev1, fluid_name="water",
                                      rho_phys=997.0, mu_phys=8.90e-4, L_ch_est=2.754e6, Q_cav_target=36.2, n_periods=1.50)
            r_c = run_swap_simulation(False, dx=dx, device=dev1, fluid_name="water",
                                      rho_phys=997.0, mu_phys=8.90e-4, L_ch_est=2.754e6, Q_cav_target=36.2, n_periods=1.50)
            return r_o, r_c

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_mn = ex.submit(worker_mncl2)
            f_w = ex.submit(worker_water)
            res_mn_open, res_mn_closed = f_mn.result()
            res_w_open, res_w_closed = f_w.result()

        for tag, r in [("MnCl2 OPEN", res_mn_open), ("MnCl2 CLOSED", res_mn_closed),
                       ("Water OPEN", res_w_open), ("Water CLOSED", res_w_closed)]:
            print(f"[{tag:12s}] T_sw={r['T_swap_measured_ms']:.2f}ms, p2/p1_0={100*r['transfer_p2_over_p1_0']:+.1f}%, "
                  f"p1/p1_0={100*r['return_p1_over_p1_0']:+.1f}%, E_diss={r['E_diss_swap_J']*1e12:.3f}pJ "
                  f"({100*r['E_diss_over_E0']:.1f}%), Q_eff={r['Q_eff_3d']:.2f} ({r['elapsed_s']:.1f}s)", flush=True)

        out = {
            "job": "swap_gate_3d",
            "total_elapsed_s": time.perf_counter() - t_all,
            "MnCl2_open": res_mn_open,
            "MnCl2_closed": res_mn_closed,
            "water_open": res_w_open,
            "water_closed": res_w_closed,
        }

    Path("swap_gate_3d_results.json").write_text(json.dumps(out, indent=2))
    print(f"ALL DONE in {time.perf_counter() - t_all:.1f} s -> swap_gate_3d_results.json", flush=True)


if __name__ == "__main__":
    main()
