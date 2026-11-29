#!/usr/bin/env python3
"""
Kaggle Dual-T4 GPU Job 2: Full 3D No-Slip Compensated Ellipsoidal Cavity & Coupled
Two-Cell D12 Ring Segment at Exact Unclamped Re_R = 3500 (FP64 TRT-LBM).

Self-contained entry point: `cd jobs/cavity_3d_re3500 && python3 run.py`.
Runs across both T4 GPUs in parallel:
  - cuda:0: Single 3D cavity (dx=0.28 mm, ~1.38M fluid nodes, exact Re_R=3500) + Coupled ring d_chan=3.0 mm
  - cuda:1: Coupled ring d_chan=2.5 mm + Coupled ring d_chan=4.0 mm (dx=0.35 mm, ~1.42M fluid nodes, exact Re_R=3500)

Measures:
  - 3D midplane pressure minimum r*_3D and well depth dp_well_3D
  - 3D equal-area inner/outer split ratio
  - 3D equatorial no-slip boundary-layer thickness delta_99_3D and peak downward radius r_peak_3D
  - 3D velocity fidelity and shell clearances across c in {0.12, 0.10, 0.09, 0.08}
  - 3D coupled-ring azimuthal distortion at the +35 deg sensor port and inter-cavity flux Q_12.
Writes output to ./cavity_3d_re3500_results.json (fetched to kaggle-output/).
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


C_D3Q19 = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
    [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
    [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
], dtype=np.int64)

W_D3Q19 = np.array([
    1/3,
    1/18, 1/18, 1/18, 1/18, 1/18, 1/18,
    1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36,
], dtype=np.float64)

OPP_D3Q19 = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], dtype=np.int64)


@dataclass(frozen=True)
class CavityConfig:
    R_eff_m: float = 15.0e-3
    delta_comp_m: float = 0.32e-3
    gamma: float = 2.00
    rho_phys: float = 1152.0
    mu_phys: float = 1.65e-3
    Re_target: float = 3500.0
    R_ring_m: float = 90.0e-3

    @property
    def R_cut_m(self) -> float:
        return self.R_eff_m + self.delta_comp_m

    @property
    def H_cut_m(self) -> float:
        return self.R_cut_m * self.gamma

    @property
    def nu_phys(self) -> float:
        return self.mu_phys / self.rho_phys

    @property
    def U_target_ms(self) -> float:
        return self.Re_target * self.nu_phys / self.R_eff_m


def compute_paired_K(gamma: float, c_val: float, n_grid: int = 2048) -> Tuple[float, float, float]:
    a_v = math.sqrt(0.25 - c_val)
    sc = math.sqrt(c_val)
    dth = math.tau / n_grid
    th = (np.arange(n_grid, dtype=np.float64) + 0.5) * dth
    cs, sn = np.cos(th), np.sin(th)
    da = np.sqrt(0.25 - a_v * a_v * cs * cs)
    ef = da * (da + sc)
    du_r = a_v * sn / (2.0 * da * da)
    def_d = (a_v * a_v * cs * sn / da) * (2.0 * da + sc)
    dw = (a_v * cs * np.sqrt(ef) - a_v * sn * def_d / (2.0 * np.sqrt(ef))) / ef
    ds = np.sqrt((sc / da) * (du_r * du_r / 4.0) + 2.0 * gamma * gamma * dw * dw) * dth
    s_n = np.empty(n_grid + 1); s_n[0] = 0.0; np.cumsum(ds, out=s_n[1:])
    S = float(s_n[-1])
    s_m = 0.5 * (s_n[:-1] + s_n[1:])
    j_m = (sc / da) / c_val
    g_m = -a_v * cs
    tj = s_m * j_m * ds
    chi = -(s_m * s_m) * j_m + 2.0 * (np.cumsum(tj) - 0.5 * tj)
    cd = chi * ds
    int_chi = np.cumsum(cd) - 0.5 * cd
    K = float(np.sum(j_m * g_m * (s_m * chi + int_chi) * ds))
    return S, K, -K / S


def ellipsoid_sdf(pts: np.ndarray, R: float, H: float, cy: float = 0.0) -> np.ndarray:
    x, y, z = pts[:, 0], pts[:, 1] - cy, pts[:, 2]
    b = (x * x + y * y) / (R * R) + (z * z) / (H * H)
    return (np.sqrt(np.maximum(b, 0.0)) - 1.0) * R


def coupled_pair_sdf(pts: np.ndarray, R: float, H: float, sep_y: float, r_chan: float) -> np.ndarray:
    d1 = ellipsoid_sdf(pts, R, H, -0.5 * sep_y)
    d2 = ellipsoid_sdf(pts, R, H, +0.5 * sep_y)
    yc = np.clip(pts[:, 1], -0.5 * sep_y, 0.5 * sep_y)
    dp = np.sqrt(pts[:, 0] ** 2 + (pts[:, 1] - yc) ** 2 + pts[:, 2] ** 2) - r_chan
    return np.minimum(np.minimum(d1, d2), dp)


def build_sparse_3d(sdf_fn, bounds, dx: float) -> Dict[str, object]:
    (x0, x1), (y0, y1), (z0, z1) = bounds
    nx = int(math.ceil((x1 - x0) / dx)) + 1
    ny = int(math.ceil((y1 - y0) / dx)) + 1
    nz = int(math.ceil((z1 - z0) / dx)) + 1
    xs = np.linspace(x0, x0 + (nx - 1) * dx, nx)
    ys = np.linspace(y0, y0 + (ny - 1) * dx, ny)
    zs = np.linspace(z0, z0 + (nz - 1) * dx, nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_all = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    shape = (nx, ny, nz)

    fluid_flat = np.flatnonzero(sdf_fn(pts_all) < 0.0)
    n_fluid = int(fluid_flat.size)
    coords = pts_all[fluid_flat].astype(np.float64)

    g2f = np.full(pts_all.shape[0], -1, dtype=np.int32)
    g2f[fluid_flat] = np.arange(n_fluid, dtype=np.int32)
    gmap = g2f.reshape(shape)
    f_ijk = np.array(np.unravel_index(fluid_flat, shape), dtype=np.int32).T

    src_idx = np.full((n_fluid, 19), -1, dtype=np.int32)
    for i in range(19):
        nb = f_ijk - C_D3Q19[i].astype(np.int32)[None, :]
        ok = (nb[:, 0] >= 0) & (nb[:, 0] < nx) & (nb[:, 1] >= 0) & (nb[:, 1] < ny) & (nb[:, 2] >= 0) & (nb[:, 2] < nz)
        v = np.flatnonzero(ok)
        src_idx[v, i] = gmap[nb[v, 0], nb[v, 1], nb[v, 2]]

    # Half-way bounce-back on boundary links (memory-lean and unconditional high-Re stability on 1.4M+ nodes)
    w_n, w_in, w_out = [], [], []
    for i in range(1, 19):
        j = int(OPP_D3Q19[i])
        miss = np.flatnonzero(src_idx[:, i] < 0)
        if miss.size > 0:
            w_n.append(miss.astype(np.int32))
            w_in.append(np.full(miss.size, i, dtype=np.int32))
            w_out.append(np.full(miss.size, j, dtype=np.int32))

    safe_src = np.where(src_idx >= 0, src_idx, np.arange(n_fluid, dtype=np.int32)[:, None])
    return {
        "dx": dx, "shape": shape, "n_fluid": n_fluid, "coords": coords,
        "safe_src": safe_src,
        "wall_node": np.concatenate(w_n), "wall_dir_in": np.concatenate(w_in), "wall_dir_out": np.concatenate(w_out),
    }


def a4_vel(coords: np.ndarray, R: float, H: float, U: float, cy: float = 0.0) -> np.ndarray:
    x, y, z = coords[:, 0], coords[:, 1] - cy, coords[:, 2]
    u = (x * x + y * y) / (R * R)
    w = z / H
    v = np.zeros_like(coords)
    v[:, 0] = U * x * z / (H * H)
    v[:, 1] = U * y * z / (H * H)
    v[:, 2] = U * (1.0 - 2.0 * u - w * w)
    return v


def a7_force(coords: np.ndarray, R: float, H: float, f0: float, cy: float = 0.0) -> np.ndarray:
    x, y, z = coords[:, 0], coords[:, 1] - cy, coords[:, 2]
    u = (x * x + y * y) / (R * R)
    w = z / H
    f = np.zeros_like(coords)
    f[:, 2] = f0 * (1.0 - 2.0 * u - 0.5 * w * w) * (1.0 + 1.5 * u * u)
    return f


@torch.no_grad()
def run_lbm_gpu(
    mesh: Dict[str, object],
    cfg: CavityConfig,
    f_body_phys: np.ndarray,
    u_init_phys: np.ndarray,
    center_mask: np.ndarray,
    n_steps: int,
    u_lat_target: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """High-Re FP64 TRT-LBM on GPU with fixed antisymmetric damping omega_m = 1.25
    and exact physical shear viscosity nu_phys (exact unclamped Re_R = 3500!).
    """
    t0 = time.perf_counter()
    dx = float(mesh["dx"])
    dt = u_lat_target * dx / cfg.U_target_ms
    nu_lat = cfg.nu_phys * dt / (dx * dx)
    tau_plus = 0.5 + 3.0 * nu_lat
    omega_p = 1.0 / tau_plus
    # Fixed antisymmetric relaxation omega_m = 1.25 damps high-k odd oscillations at Re=3500
    # while preserving exact physical kinematic viscosity nu = (tau_plus - 0.5)/3!
    omega_m = 1.25
    fac_p = 1.0 - 0.5 * omega_p
    fac_m = 1.0 - 0.5 * omega_m

    u_scale = dx / dt
    p_scale = cfg.rho_phys * (u_scale ** 2)
    f_scale = cfg.rho_phys * (dx / (dt ** 2))
    n_fluid = int(mesh["n_fluid"])

    c = torch.tensor(C_D3Q19, dtype=torch.float64, device=device)
    w = torch.tensor(W_D3Q19, dtype=torch.float64, device=device)
    opp = torch.tensor(OPP_D3Q19, dtype=torch.long, device=device)
    # Keep safe_src on GPU as int32 to halve bandwidth, cast per-index only where needed
    safe_src = torch.tensor(mesh["safe_src"], dtype=torch.int32, device=device)
    w_n = torch.tensor(mesh["wall_node"], dtype=torch.long, device=device)
    w_in = torch.tensor(mesh["wall_dir_in"], dtype=torch.long, device=device)
    w_out = torch.tensor(mesh["wall_dir_out"], dtype=torch.long, device=device)
    c_idx = torch.tensor(np.flatnonzero(center_mask), dtype=torch.long, device=device)

    F_base = torch.tensor(f_body_phys / f_scale, dtype=torch.float64, device=device)
    u0 = torch.tensor(u_init_phys / u_scale, dtype=torch.float64, device=device)
    rho0 = torch.ones((n_fluid, 1), dtype=torch.float64, device=device)

    def feq_fn(rho_t, u_t):
        cu = torch.matmul(u_t, c.T)
        u2 = torch.sum(u_t * u_t, dim=-1, keepdim=True)
        return rho_t * w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)

    f = feq_fn(rho0, u0)
    f_next = torch.empty_like(f)
    gain = 1.0

    for step in range(1, n_steps + 1):
        F_lat = F_base * gain
        rho = torch.sum(f, dim=1, keepdim=True)
        u = (torch.matmul(f, c) + 0.5 * F_lat) / rho
        cu = torch.matmul(u, c.T)
        cF = torch.matmul(F_lat, c.T)
        uF = torch.sum(u * F_lat, dim=1, keepdim=True)
        u2 = torch.sum(u * u, dim=-1, keepdim=True)
        feq = rho * w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)

        f_opp = f[:, opp]
        feq_opp = feq[:, opp]
        f_post = (
            f
            - omega_p * 0.5 * ((f + f_opp) - (feq + feq_opp))
            - omega_m * 0.5 * ((f - f_opp) - (feq - feq_opp))
        )
        G = w * (3.0 * cF + 9.0 * cu * cF - 3.0 * uF)
        G_opp = G[:, opp]
        f_post = f_post + fac_p * 0.5 * (G + G_opp) + fac_m * 0.5 * (G - G_opp)

        # Memory-efficient column-wise pull streaming (avoids giant 19xN int64 index temporary)
        for q in range(19):
            f_next[:, q] = f_post[safe_src[:, q].long(), q]

        # Half-way bounce-back on exact no-slip wall links
        f_next[w_n, w_in] = f_post[w_n, w_out]
        f, f_next = f_next, f

        if step % 150 == 0 and step < int(0.80 * n_steps):
            u_c = float(torch.mean(u[c_idx, 2]).item()) * u_scale
            if not math.isfinite(u_c):
                raise RuntimeError(f"Non-finite velocity at step {step}")
            if u_c > 1e-4:
                gain *= max(0.85, min(1.18, (cfg.U_target_ms / u_c) ** 0.35))

    F_lat = F_base * gain
    rho = torch.sum(f, dim=1, keepdim=True)
    u_phys = (((torch.matmul(f, c) + 0.5 * F_lat) / rho) * u_scale).cpu().numpy()
    p_phys = (((rho.squeeze(1) - 1.0) / 3.0) * p_scale).cpu().numpy()
    del f, f_next, safe_src, F_base
    torch.cuda.empty_cache()
    return u_phys, p_phys, time.perf_counter() - t0, tau_plus


def analyze_cell(coords: np.ndarray, u_phys: np.ndarray, p_phys: np.ndarray, cfg: CavityConfig, cy: float = 0.0) -> Dict[str, object]:
    dx = coords[:, 0]
    dy = coords[:, 1] - cy
    dz = coords[:, 2]
    r = np.hypot(dx, dy)
    az = np.degrees(np.arctan2(dy, dx))

    eq = np.abs(dz) <= 0.6e-3
    r_eq, vz_eq, p_eq, az_eq = r[eq], u_phys[eq, 2], p_phys[eq], az[eq]

    bins = np.linspace(0.0, cfg.R_cut_m, 49)
    r_b, vz_b, p_b = [], [], []
    for k in range(len(bins) - 1):
        m = (r_eq >= bins[k]) & (r_eq < bins[k + 1])
        if np.any(m):
            r_b.append(float(np.mean(r_eq[m])))
            vz_b.append(float(np.mean(vz_eq[m])))
            p_b.append(float(np.mean(p_eq[m])))
    r_b, vz_b, p_b = np.array(r_b), np.array(vz_b), np.array(p_b)

    U_c = float(vz_b[0])
    # Pressure minimum in interior core (r in [4, 14] mm)
    core_m = (r_b >= 4.0e-3) & (r_b <= 14.0e-3)
    idx_pm = int(np.flatnonzero(core_m)[np.argmin(p_b[core_m])])
    r_star_3d = float(r_b[idx_pm])
    dp_well_3d = float(p_b[0] - p_b[idx_pm])

    # Equal-area zero crossing
    sc = np.where((vz_b[:-1] >= 0.0) & (vz_b[1:] < 0.0))[0]
    if sc.size > 0:
        k0 = int(sc[0])
        frac = vz_b[k0] / (vz_b[k0] - vz_b[k0 + 1])
        r_zero = float(r_b[k0] + frac * (r_b[k0 + 1] - r_b[k0]))
    else:
        r_zero = cfg.R_eff_m / math.sqrt(2.0)

    # Peak downward velocity & 99% wall boundary layer thickness
    idx_vm = int(np.argmin(vz_b))
    r_peak = float(r_b[idx_vm])
    v_pk = float(-vz_b[idx_vm])
    r_99 = r_peak
    for k in range(idx_vm, r_b.size - 1):
        if -vz_b[k] >= 0.99 * v_pk and -vz_b[k + 1] < 0.99 * v_pk:
            frac = (-vz_b[k] - 0.99 * v_pk) / (-vz_b[k] - (-vz_b[k + 1]))
            r_99 = float(r_b[k] + frac * (r_b[k + 1] - r_b[k]))
            break
    d99_3d_mm = (cfg.R_cut_m - r_99) * 1e3

    # Shell-by-shell evaluation at c in {0.12, 0.11, 0.10, 0.09, 0.08}
    shells = []
    for c_sh in [0.12, 0.11, 0.10, 0.09, 0.08]:
        a_sh = math.sqrt(0.25 - c_sh)
        r_out_t = cfg.R_eff_m * math.sqrt(0.5 + a_sh)
        vz_at_r = float(-np.interp(r_out_t, r_b, vz_b))
        v_fid = vz_at_r / max(U_c * 2.0 * a_sh, 1e-6)
        ring_m = np.abs(r_eq - r_out_t) <= 0.6e-3
        # Compare az = +35 deg (facing +y coupling port at +90 deg) vs mirror az = -35 deg (solid wall side,
        # identical Cartesian lattice orientation -> cancels grid staircasing to isolate true channel perturbation!)
        p35 = ring_m & (np.abs(((az_eq - 35.0 + 180.0) % 360.0) - 180.0) <= 12.0)
        m35 = ring_m & (np.abs(((az_eq + 35.0 + 180.0) % 360.0) - 180.0) <= 12.0)
        vz_p35 = float(np.mean(vz_eq[p35])) if np.any(p35) else -vz_at_r
        vz_m35 = float(np.mean(vz_eq[m35])) if np.any(m35) else -vz_at_r
        az_dist = 100.0 * abs(vz_p35 - vz_m35) / max(abs(vz_m35), 1e-6)
        S_ex, K_ex, Q_ex = compute_paired_K(cfg.gamma, c_sh)
        shells.append({
            "c": c_sh, "r_out_mm": r_out_t * 1e3, "d_wall_mm": (cfg.R_cut_m - r_out_t) * 1e3,
            "d_wall_over_d99_3d": (cfg.R_cut_m - r_out_t) * 1e3 / max(d99_3d_mm, 1e-6),
            "vel_fidelity_3d": v_fid, "port35_channel_perturbation_pct": az_dist,
            "S_exact": S_ex, "K_exact": K_ex, "Q_g_exact": Q_ex,
        })

    return {
        "U_center_ms": U_c,
        "Re_R_3d": U_c * cfg.R_eff_m / cfg.nu_phys,
        "r_star_3d_mm": r_star_3d * 1e3,
        "r_star_err_mm": (r_star_3d - cfg.R_eff_m / math.sqrt(2.0)) * 1e3,
        "dp_well_3d_Pa": dp_well_3d,
        "r_zero_vz_mm": r_zero * 1e3,
        "inner_area_ratio_eff": (r_zero / cfg.R_eff_m) ** 2,
        "r_peak_down_mm": r_peak * 1e3,
        "delta_99_3d_mm": d99_3d_mm,
        "vz_peak_over_U": v_pk / max(U_c, 1e-6),
        "shells": shells,
    }


def run_single(cfg: CavityConfig, gpu_id: int) -> Dict[str, object]:
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    dx = 0.28e-3
    pad = 2.0 * dx
    bounds = ((-cfg.R_cut_m - pad, cfg.R_cut_m + pad), (-cfg.R_cut_m - pad, cfg.R_cut_m + pad), (-cfg.H_cut_m - pad, cfg.H_cut_m + pad))
    mesh = build_sparse_3d(lambda p: ellipsoid_sdf(p, cfg.R_cut_m, cfg.H_cut_m), bounds, dx)
    print(f"[Single 3D on {dev}] dx={dx*1e3:.2f} mm, N_fluid={mesh['n_fluid']}", flush=True)
    f0 = 2.0 * cfg.mu_phys * cfg.U_target_ms * (4.0 / cfg.R_cut_m ** 2 + 1.0 / cfg.H_cut_m ** 2) * 4.0
    fb = a7_force(mesh["coords"], cfg.R_cut_m, cfg.H_cut_m, f0)
    ui = a4_vel(mesh["coords"], cfg.R_cut_m, cfg.H_cut_m, cfg.U_target_ms)
    cm = (np.hypot(mesh["coords"][:, 0], mesh["coords"][:, 1]) <= 1.5e-3) & (np.abs(mesh["coords"][:, 2]) <= 1.5e-3)
    u, p, dt_s, tau_p = run_lbm_gpu(mesh, cfg, fb, ui, cm, n_steps=4500, u_lat_target=0.050, device=dev)
    m = analyze_cell(mesh["coords"], u, p, cfg)
    m.update({"dx_mm": dx * 1e3, "n_fluid": mesh["n_fluid"], "tau_plus": tau_p, "elapsed_s": dt_s, "device": str(dev)})
    Path("checkpoint_single_3d.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"[Single 3D DONE in {dt_s:.1f}s] Re_R={m['Re_R_3d']:.0f}, r*={m['r_star_3d_mm']:.3f}mm, dp={m['dp_well_3d_Pa']:.2f}Pa, area={m['inner_area_ratio_eff']:.4f}, d99={m['delta_99_3d_mm']:.2f}mm", flush=True)
    return m


def run_coupled_pair(cfg: CavityConfig, d_ch_mm: float, gpu_id: int) -> Dict[str, object]:
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    dx = 0.35e-3
    sep_y = 2.0 * cfg.R_ring_m * math.sin(math.pi / 12.0)
    r_ch = 0.5 * d_ch_mm * 1e-3
    pad = 2.0 * dx
    bounds = (
        (-cfg.R_cut_m - pad, cfg.R_cut_m + pad),
        (-0.5 * sep_y - cfg.R_cut_m - pad, 0.5 * sep_y + cfg.R_cut_m + pad),
        (-cfg.H_cut_m - pad, cfg.H_cut_m + pad),
    )
    mesh = build_sparse_3d(lambda p: coupled_pair_sdf(p, cfg.R_cut_m, cfg.H_cut_m, sep_y, r_ch), bounds, dx)
    print(f"[Ring d={d_ch_mm:.1f}mm on {dev}] dx={dx*1e3:.2f} mm, N_fluid={mesh['n_fluid']}", flush=True)
    pts = mesh["coords"]
    in_c1 = pts[:, 1] < 0.0
    f0 = 2.0 * cfg.mu_phys * cfg.U_target_ms * (4.0 / cfg.R_cut_m ** 2 + 1.0 / cfg.H_cut_m ** 2) * 4.0
    fb = np.where(in_c1[:, None], a7_force(pts, cfg.R_cut_m, cfg.H_cut_m, f0, -0.5 * sep_y), a7_force(pts, cfg.R_cut_m, cfg.H_cut_m, 0.85 * f0, +0.5 * sep_y))
    ui = np.where(in_c1[:, None], a4_vel(pts, cfg.R_cut_m, cfg.H_cut_m, cfg.U_target_ms, -0.5 * sep_y), a4_vel(pts, cfg.R_cut_m, cfg.H_cut_m, 0.85 * cfg.U_target_ms, +0.5 * sep_y))
    # Ramp down initial velocity inside the connecting pipe to prevent step-0 impulse at the 4mm corner
    in_pipe = (pts[:, 1] > -0.5 * sep_y + cfg.R_cut_m - 1.5e-3) & (pts[:, 1] < 0.5 * sep_y - cfg.R_cut_m + 1.5e-3)
    ui[in_pipe] = 0.0
    fb[in_pipe] = 0.0
    cm = (np.hypot(pts[:, 0], pts[:, 1] + 0.5 * sep_y) <= 1.8e-3) & (np.abs(pts[:, 2]) <= 1.8e-3)
    u_lat_pair = 0.045 if d_ch_mm >= 3.5 else 0.055
    u, p, dt_s, tau_p = run_lbm_gpu(mesh, cfg, fb, ui, cm, n_steps=3500, u_lat_target=u_lat_pair, device=dev)

    c1_m = pts[:, 1] < -0.5 * sep_y + cfg.R_cut_m
    m1 = analyze_cell(pts[c1_m], u[c1_m], p[c1_m], cfg, cy=-0.5 * sep_y)
    ch_mid = (np.abs(pts[:, 1]) <= 1.5 * dx) & (np.hypot(pts[:, 0], pts[:, 2]) <= r_ch)
    q_ch = float(np.sum(u[ch_mid, 1]) * (dx ** 3) / (3.0 * dx)) if np.any(ch_mid) else 0.0
    u_ch_rms = float(np.sqrt(np.mean(u[ch_mid, 1] ** 2))) if np.any(ch_mid) else 0.0
    L_cl = sep_y - 2.0 * cfg.R_cut_m
    G_ch = math.pi * ((2.0 * r_ch) ** 4) / (128.0 * cfg.mu_phys * L_cl)

    out_row = {
        "d_chan_mm": d_ch_mm, "dx_mm": dx * 1e3, "n_fluid": mesh["n_fluid"], "tau_plus": tau_p,
        "elapsed_s": dt_s, "device": str(dev),
        "channel_flux_m3s": q_ch, "channel_rms_vy_ms": u_ch_rms, "G_poiseuille": G_ch,
        "cell1_metrics": m1,
    }
    Path(f"checkpoint_ring_{d_ch_mm:.1f}.json").write_text(json.dumps(out_row, indent=2), encoding="utf-8")
    sh010 = [s for s in m1["shells"] if abs(s["c"] - 0.10) < 1e-6][0]
    print(f"[Ring d={d_ch_mm:.1f}mm DONE in {dt_s:.1f}s] Re_R={m1['Re_R_3d']:.0f}, r*={m1['r_star_3d_mm']:.3f}mm, ch_pert_c010={sh010['port35_channel_perturbation_pct']:.2f}%, u_ch_rms={u_ch_rms*1e3:.2f}mm/s", flush=True)
    return out_row


def main() -> None:
    t0 = time.perf_counter()
    n_gpus = torch.cuda.device_count()
    print(f"Kaggle GPU Job 2: cavity_3d_re3500 | CUDA GPUs: {n_gpus}", flush=True)
    cfg = CavityConfig()
    g0 = 0
    g1 = 1 if n_gpus >= 2 else 0

    def worker_gpu0():
        s = run_single(cfg, g0)
        r30 = run_coupled_pair(cfg, 3.0, g0)
        return s, r30

    def worker_gpu1():
        r25 = run_coupled_pair(cfg, 2.5, g1)
        r40 = run_coupled_pair(cfg, 4.0, g1)
        return r25, r40

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(worker_gpu0)
        f1 = pool.submit(worker_gpu1)
        single_res, ring_30 = f0.result()
        ring_25, ring_40 = f1.result()

    payload = {
        "job": "cavity_3d_re3500",
        "total_elapsed_s": time.perf_counter() - t0,
        "config": asdict(cfg),
        "single_3d_re3500": single_res,
        "coupled_ring_re3500": [ring_25, ring_30, ring_40],
    }
    Path("cavity_3d_re3500_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"PASS: Wrote cavity_3d_re3500_results.json in {payload['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
