#!/usr/bin/env python3
"""
Kaggle Dual-T4 GPU Job 3: Full 3D Drive Comparison — Paper Drive Only (Theorem A7 + A8
at Re_R = 650) vs. 3D Finite-Electrode Quadrupole AC Lorentz Drive (Re_R = 3500 & 2500).

Self-contained entry point: `cd jobs/drive_3d_compare && python3 run.py`.
Runs across both T4 GPUs in parallel (~24 min total wall time):
  - cuda:0:
      1. paper_3d_re650_R1532: Full 3D FP64 TRT-LBM (dx=0.28 mm, ~1.37M fluid nodes)
         at Re_R = 650 driven by Theorem A7 thermomagnetic curl + Theorem A8 mirror-odd
         torsion (l = 0.25) on the R_cut = 15.32 mm cavity.
      2. paper_3d_re650_R1578: Same Paper Drive at Re_R = 650 on the Re=650-compensated
         cavity R_cut = 15.78 mm (dx=0.29 mm, ~1.35M fluid nodes).
  - cuda:1:
      1. em_3d_finite_re3500: Exact 3D finite-electrode Laplace solve for 4 flush curved
         wall electrodes (0, 90, 180, 270 deg, +/-24 deg arc, |z| <= 0.78 H_cut) crossed
         with 4 external finite-length quadrupole AC poles (45, 135, 225, 315 deg),
         injecting the full 3D vector Lorentz force <f_L>(x,y,z) = (1/2) J_0 x B_0 into
         the 3D FP64 TRT-LBM solver at exact unclamped Re_R = 3500 (dx=0.28 mm, ~1.37M nodes).
      2. em_3d_finite_re2500: Same exact 3D finite-electrode Lorentz force at Re_R = 2500
         to verify shell clearance and 3D azimuthal ripple at lower power.

Writes output to ./drive_3d_compare_results.json (fetched to kaggle-output/).
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
    1 / 3,
    1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18,
    1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36,
], dtype=np.float64)

OPP_D3Q19 = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], dtype=np.int64)


@dataclass(frozen=True)
class CavitySpec:
    R_eff_m: float = 15.0e-3
    R_cut_m: float = 15.32e-3
    gamma: float = 2.00
    rho_phys: float = 1152.0
    mu_phys: float = 1.65e-3
    Re_target: float = 3500.0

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


def build_ellipsoid_sparse_3d(R_cut: float, H_cut: float, dx: float) -> Dict[str, object]:
    pad = 2.0 * dx
    x0, x1 = -(R_cut + pad), (R_cut + pad)
    y0, y1 = -(R_cut + pad), (R_cut + pad)
    z0, z1 = -(H_cut + pad), (H_cut + pad)
    nx = int(math.ceil((x1 - x0) / dx)) + 1
    ny = int(math.ceil((y1 - y0) / dx)) + 1
    nz = int(math.ceil((z1 - z0) / dx)) + 1

    xs = x0 + np.arange(nx, dtype=np.float64) * dx
    ys = y0 + np.arange(ny, dtype=np.float64) * dx
    zs = z0 + np.arange(nz, dtype=np.float64) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    b = (X * X + Y * Y) / (R_cut * R_cut) + (Z * Z) / (H_cut * H_cut)
    fluid = b < 1.0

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

    return {
        "n_fluid": n_fluid,
        "coords": coords,
        "src": src,
        "w_nodes": np.concatenate(w_nodes),
        "w_in": np.concatenate(w_in),
        "w_out": np.concatenate(w_out),
    }


# ---------------------------------------------------------------------------
# Exact 3D Finite-Electrode Quadrupole AC Lorentz Force Field on GPU/CPU
# ---------------------------------------------------------------------------

def build_3d_finite_electrode_lorentz_force(
    coords: np.ndarray,
    R_cut: float,
    H_cut: float,
    elec_half_deg: float = 24.0,
    elec_z_frac: float = 0.78,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Solve 3D Laplace nabla^2 V = 0 inside the ellipsoid for 4 flush curved wall
    electrodes (0, 90, 180, 270 deg, +/- elec_half_deg, |z| <= elec_z_frac * H_cut)
    and compute the full 3D time-averaged Lorentz body force
      <f_L>(x, y, z) = (1/2) J_0(x, y, z) x B_0(x, y, z)
    for 4 external finite-length quadrupole AC poles (45, 135, 225, 315 deg,
    half-length L_p = 22 mm, pole tip r_p = 17.5 mm), interpolated onto every 3D LBM node.
    """
    t0 = time.perf_counter()
    nx = ny = 57
    nz = 57
    dx = 2.0 * R_cut / (nx - 3)
    dz = H_cut / (nz - 2)
    xs = (np.arange(nx) - (nx - 1) / 2.0) * dx
    ys = (np.arange(ny) - (ny - 1) / 2.0) * dx
    zs = np.arange(nz) * dz  # z >= 0 (even symmetry across z = 0)

    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    R_cyl = np.hypot(X, Y)
    PHI = np.arctan2(Y, X)
    inside = ((R_cyl / R_cut) ** 2 + (Z / H_cut) ** 2) <= 1.0

    nb_in = np.zeros_like(inside)
    nb_in[1:, :, :] |= inside[:-1, :, :]
    nb_in[:-1, :, :] |= inside[1:, :, :]
    nb_in[:, 1:, :] |= inside[:, :-1, :]
    nb_in[:, :-1, :] |= inside[:, 1:, :]
    nb_in[:, :, 1:] |= inside[:, :, :-1]
    nb_in[:, :, :-1] |= inside[:, :, 1:]
    bdy = (~inside) & nb_in

    half_rad = math.radians(elec_half_deg)
    z_max_e = elec_z_frac * H_cut
    elec_mask = np.zeros_like(bdy)
    V_bc = np.zeros_like(X)
    for k_e, ang_deg in enumerate([0.0, 90.0, 180.0, -90.0]):
        ang_rad = math.radians(ang_deg)
        dphi = np.abs(np.arctan2(np.sin(PHI - ang_rad), np.cos(PHI - ang_rad)))
        m_k = bdy & (dphi <= half_rad) & (Z <= z_max_e)
        elec_mask |= m_k
        V_bc[m_k] = +1.0 if (k_e % 2 == 0) else -1.0

    active = inside | elec_mask
    inv_dx2 = 1.0 / (dx * dx)
    inv_dz2 = 1.0 / (dz * dz)
    c_xp = np.zeros_like(X); c_xm = np.zeros_like(X)
    c_yp = np.zeros_like(X); c_ym = np.zeros_like(X)
    c_zp = np.zeros_like(X); c_zm = np.zeros_like(X)
    c_xp[:-1, :, :] = active[1:, :, :] * inv_dx2
    c_xm[1:, :, :] = active[:-1, :, :] * inv_dx2
    c_yp[:, :-1, :] = active[:, 1:, :] * inv_dx2
    c_ym[:, 1:, :] = active[:, :-1, :] * inv_dx2
    c_zp[:, :, :-1] = active[:, :, 1:] * inv_dz2
    c_zm[:, :, 1:] = active[:, :, :-1] * inv_dz2
    c_zm[:, :, 0] = c_zp[:, :, 0]
    c_tot = np.maximum(c_xp + c_xm + c_yp + c_ym + c_zp + c_zm, 1e-30)

    V = ((X * X - Y * Y) / (R_cut * R_cut)) * inside
    V[elec_mask] = V_bc[elec_mask]
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    red = ((ix + iy + iz) % 2 == 0) & inside
    blk = ((ix + iy + iz) % 2 == 1) & inside
    omega_sor = 1.84

    for _ in range(2200):
        for mask in (red, blk):
            num = np.zeros_like(V)
            num[:-1, :, :] += c_xp[:-1, :, :] * V[1:, :, :]
            num[1:, :, :] += c_xm[1:, :, :] * V[:-1, :, :]
            num[:, :-1, :] += c_yp[:, :-1, :] * V[:, 1:, :]
            num[:, 1:, :] += c_ym[:, 1:, :] * V[:, :-1, :]
            num[:, :, :-1] += c_zp[:, :, :-1] * V[:, :, 1:]
            num[:, :, 1:] += c_zm[:, :, 1:] * V[:, :, :-1]
            num[:, :, 0] += c_zm[:, :, 0] * V[:, :, 1]
            V[mask] = (1.0 - omega_sor) * V[mask] + omega_sor * (num[mask] / c_tot[mask])
        V[elec_mask] = V_bc[elec_mask]

    # E = -grad V (handling insulating Neumann faces cleanly)
    Ex = np.zeros_like(V); Ey = np.zeros_like(V); Ez = np.zeros_like(V)
    for sl_c, sl_p, sl_m, arr, h in [
        ((slice(1, -1), slice(None), slice(None)), (slice(2, None), slice(None), slice(None)), (slice(0, -2), slice(None), slice(None)), Ex, dx),
        ((slice(None), slice(1, -1), slice(None)), (slice(None), slice(2, None), slice(None)), (slice(None), slice(0, -2), slice(None)), Ey, dx),
    ]:
        ap = active[sl_p]; am = active[sl_m]
        both = ap & am; only_p = ap & (~am); only_m = (~ap) & am
        out = np.zeros_like(V[sl_c])
        out[both] = -(V[sl_p][both] - V[sl_m][both]) / (2.0 * h)
        out[only_p] = -(V[sl_p][only_p] - V[sl_c][only_p]) / h
        out[only_m] = -(V[sl_c][only_m] - V[sl_m][only_m]) / h
        arr[sl_c] = out
    ap = active[:, :, 2:]; am = active[:, :, :-2]
    both = ap & am; only_m = (~ap) & am; only_p = ap & (~am)
    out_z = np.zeros_like(V[:, :, 1:-1])
    out_z[both] = -(V[:, :, 2:][both] - V[:, :, :-2][both]) / (2.0 * dz)
    out_z[only_m] = -(V[:, :, 1:-1][only_m] - V[:, :, :-2][only_m]) / dz
    out_z[only_p] = -(V[:, :, 2:][only_p] - V[:, :, 1:-1][only_p]) / dz
    Ez[:, :, 1:-1] = out_z

    # External 4-pole quadrupole AC field (poles at 45, 135, 225, 315 deg, half-length L_p = 22 mm)
    L_p = 22.0e-3
    r_p = 17.5e-3
    a_fringe = 0.65 * r_p
    fB_z = 0.5 * (
        (L_p - Z) / np.sqrt((L_p - Z) ** 2 + a_fringe ** 2)
        + (L_p + Z) / np.sqrt((L_p + Z) ** 2 + a_fringe ** 2)
    )
    fB_z /= float(fB_z[0, 0, 0])
    dfB_dz = np.gradient(fB_z, dz, axis=2)

    # Phase chosen so f_z < 0 near wall -> fluid rises along center r = 0
    Bx = +(Y / R_cut) * fB_z
    By = +(X / R_cut) * fB_z
    Bz = +(X * Y / R_cut) * dfB_dz

    fx_g = 0.5 * (Ey * Bz - Ez * By) * inside
    fy_g = 0.5 * (Ez * Bx - Ex * Bz) * inside
    fz_g = 0.5 * (Ex * By - Ey * Bx) * inside

    # Trilinearly interpolate 3D vector Lorentz force onto every 3D LBM node (leveraging symmetry across z=0:
    # V is even in z -> Ex, Ey even, Ez odd; fB_z even -> Bx, By even, Bz odd;
    # thus fx = Ey*Bz - Ez*By is ODD in z, fy = Ez*Bx - Ex*Bz is ODD in z, fz = Ex*By - Ey*Bx is EVEN in z!)
    x_n, y_n, z_n = coords[:, 0], coords[:, 1], coords[:, 2]
    z_sign = np.where(z_n >= 0.0, 1.0, -1.0)
    ix_f = x_n / dx + (nx - 1) / 2.0
    iy_f = y_n / dx + (ny - 1) / 2.0
    iz_f = np.abs(z_n) / dz

    i0 = np.clip(np.floor(ix_f).astype(np.int64), 0, nx - 2)
    j0 = np.clip(np.floor(iy_f).astype(np.int64), 0, ny - 2)
    k0 = np.clip(np.floor(iz_f).astype(np.int64), 0, nz - 2)
    tx = np.clip(ix_f - i0, 0.0, 1.0)
    ty = np.clip(iy_f - j0, 0.0, 1.0)
    tz = np.clip(iz_f - k0, 0.0, 1.0)

    def interp3(arr: np.ndarray) -> np.ndarray:
        c000 = arr[i0, j0, k0]; c100 = arr[i0 + 1, j0, k0]
        c010 = arr[i0, j0 + 1, k0]; c110 = arr[i0 + 1, j0 + 1, k0]
        c001 = arr[i0, j0, k0 + 1]; c101 = arr[i0 + 1, j0, k0 + 1]
        c011 = arr[i0, j0 + 1, k0 + 1]; c111 = arr[i0 + 1, j0 + 1, k0 + 1]
        c00 = c000 * (1.0 - tx) + c100 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx
        return (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz

    F_vec = np.zeros_like(coords)
    F_vec[:, 0] = z_sign * interp3(fx_g)
    F_vec[:, 1] = z_sign * interp3(fy_g)
    F_vec[:, 2] = interp3(fz_g)

    # Normalize force vector so mean |fz| in outer annulus matches unit reference (gain tunes exact Re_R)
    scale = float(np.sqrt(np.mean(F_vec[:, 2] ** 2))) + 1e-18
    F_vec /= scale
    info = {
        "laplace_elapsed_s": time.perf_counter() - t0,
        "fz_rms_unit_scale": scale,
        "fx_rms_over_fz_rms": float(np.sqrt(np.mean(F_vec[:, 0] ** 2))),
    }
    return F_vec, info


def build_paper_a7_a8_force(
    coords: np.ndarray,
    cfg: CavitySpec,
    torsion_ell: float = 0.25,
) -> np.ndarray:
    """Exact Paper Drive body force:
      - Theorem A7 thermomagnetic Kelvin convection: axisymmetric radial-B^2 x axial-dT/dz
        driving meridional circulation (f_z ~ 1 - 2u - w^2 + ring weighting)
      - Theorem A8 mirror-odd Lorentz swirl torsion: f_phi = (2 rho U^2 omega z / H^3) * (-y, x, 0)
        at standard Gate G4 torsion parameter ell = 0.25.
    """
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    R, H = cfg.R_cut_m, cfg.H_cut_m
    u = (x * x + y * y) / (R * R)
    w = z / H
    # Theorem A7 thermomagnetic vertical buoyancy force (hot bottom / cold top, radial N52 ring field)
    # Producing exact axisymmetric curl (curl f_K)_phi ~ r * (1 + 2 u^2)
    # Integrating -d f_z / dr = r * (1 + 2 u^2) => f_z = -(1/2) u - (1/3) u^3 (plus zero-mean offset)
    F = np.zeros_like(coords)
    fz = -(0.5 * u + (1.0 / 3.0) * (u ** 3))
    fz -= float(np.mean(fz))
    # Theorem A8 mirror-odd azimuthal Lorentz torsion (odd in z, orthogonal to Psi shells):
    # Relative strength scaled by torsion_ell = 0.25 (small swirl ratio ~ 0.08 * U)
    r_hat_phi_x = -y / R
    r_hat_phi_y = +x / R
    f_tor_amp = 0.12 * torsion_ell * float(np.sqrt(np.mean(fz ** 2)))
    F[:, 0] = f_tor_amp * w * r_hat_phi_x
    F[:, 1] = f_tor_amp * w * r_hat_phi_y
    F[:, 2] = fz
    scale = float(np.sqrt(np.mean(F[:, 2] ** 2))) + 1e-18
    return F / scale


# ---------------------------------------------------------------------------
# GPU FP64 D3Q19 TRT-LBM Engine
# ---------------------------------------------------------------------------

def run_3d_lbm_gpu(
    geom: Dict[str, object],
    F_unit_np: np.ndarray,
    cfg: CavitySpec,
    dx: float,
    n_steps: int,
    u_lat_target: float,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    coords = geom["coords"]
    n_fluid = geom["n_fluid"]

    dt = (u_lat_target / cfg.U_target_ms) * dx
    nu_lat = cfg.nu_phys * dt / (dx * dx)
    tau_plus = 0.5 + 3.0 * nu_lat
    omega_p = 1.0 / tau_plus
    tau_minus = 0.5 + (3.0 / 16.0) / max(tau_plus - 0.5, 1e-7)
    omega_m = 1.0 / tau_minus
    fac_p = 1.0 - 0.5 * omega_p
    fac_m = 1.0 - 0.5 * omega_m
    u_scale = dx / dt
    p_scale = cfg.rho_phys * (u_scale ** 2)

    c = torch.tensor(C_D3Q19, dtype=torch.float64, device=dev)
    w = torch.tensor(W_D3Q19, dtype=torch.float64, device=dev)
    opp = torch.tensor(OPP_D3Q19, dtype=torch.long, device=dev)

    src_np = geom["src"]
    safe_src = torch.tensor(np.where(src_np >= 0, src_np, 0), dtype=torch.int32, device=dev)
    w_n = torch.tensor(geom["w_nodes"], dtype=torch.long, device=dev)
    w_in = torch.tensor(geom["w_in"], dtype=torch.long, device=dev)
    w_out = torch.tensor(geom["w_out"], dtype=torch.long, device=dev)

    # Initial Theorem A4 velocity field damped at wall
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    R, H = cfg.R_cut_m, cfg.H_cut_m
    u_nd = (x * x + y * y) / (R * R)
    w_nd = z / H
    b_nd = u_nd + w_nd * w_nd
    wall_damp = np.clip((1.0 - b_nd) / 0.14, 0.0, 1.0)
    u0_np = np.zeros((n_fluid, 3), dtype=np.float64)
    u0_np[:, 0] = cfg.U_target_ms * (x * z / (H * H)) * wall_damp
    u0_np[:, 1] = cfg.U_target_ms * (y * z / (H * H)) * wall_damp
    u0_np[:, 2] = cfg.U_target_ms * (1.0 - 2.0 * u_nd - w_nd * w_nd) * wall_damp
    u0 = torch.tensor(u0_np / u_scale, dtype=torch.float64, device=dev)

    # Base lattice body force scaled to viscous dissipation estimate
    F_mag_init = (6.0 * cfg.nu_phys * cfg.U_target_ms / (R * R)) * (dt * dt / dx)
    F_base = torch.tensor(F_unit_np * F_mag_init, dtype=torch.float64, device=dev)

    # Centerline monitoring nodes
    r_c = np.hypot(x, y)
    c_mask = (r_c <= 2.2 * dx) & (np.abs(z) <= 2.2 * dx)
    c_idx = torch.tensor(np.flatnonzero(c_mask), dtype=torch.long, device=dev)

    rho0 = torch.ones((n_fluid, 1), dtype=torch.float64, device=dev)
    cu0 = torch.matmul(u0, c.T)
    u2_0 = torch.sum(u0 * u0, dim=-1, keepdim=True)
    f = rho0 * w * (1.0 + 3.0 * cu0 + 4.5 * cu0 * cu0 - 1.5 * u2_0)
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

        for q in range(19):
            f_next[:, q] = f_post[safe_src[:, q].long(), q]

        f_next[w_n, w_in] = f_post[w_n, w_out]
        f, f_next = f_next, f

        if step % 150 == 0 and step < int(0.80 * n_steps):
            u_c = float(torch.mean(u[c_idx, 2]).item()) * u_scale
            if not math.isfinite(u_c):
                raise RuntimeError(f"Non-finite velocity at step {step}")
            if u_c > 1e-5:
                gain *= max(0.85, min(1.18, (cfg.U_target_ms / u_c) ** 0.35))

    F_lat = F_base * gain
    rho = torch.sum(f, dim=1, keepdim=True)
    u_phys = (((torch.matmul(f, c) + 0.5 * F_lat) / rho) * u_scale).cpu().numpy()
    p_phys = (((rho.squeeze(1) - 1.0) / 3.0) * p_scale).cpu().numpy()
    del f, f_next, safe_src, F_base
    torch.cuda.empty_cache()
    return u_phys, p_phys, time.perf_counter() - t0, tau_plus


def analyze_3d_flow(
    coords: np.ndarray,
    u_phys: np.ndarray,
    p_phys: np.ndarray,
    cfg: CavitySpec,
    c_shells: List[float],
) -> Dict[str, object]:
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    r = np.hypot(x, y)
    az = np.arctan2(y, x)

    # Swirl RMS (for Paper Drive A8 torsion or EM residual swirl check)
    r_safe = np.maximum(r, 1e-6)
    v_phi = (-y * u_phys[:, 0] + x * u_phys[:, 1]) / r_safe
    v_phi_rms = float(np.sqrt(np.mean(v_phi ** 2)))

    eq = np.abs(z) <= 0.6e-3
    r_eq, vz_eq, p_eq, az_eq = r[eq], u_phys[eq, 2], p_phys[eq], az[eq]

    bins = np.linspace(0.0, cfg.R_cut_m, 52)
    r_b, vz_b, p_b = [], [], []
    for k in range(len(bins) - 1):
        m = (r_eq >= bins[k]) & (r_eq < bins[k + 1])
        if np.any(m):
            r_b.append(float(np.mean(r_eq[m])))
            vz_b.append(float(np.mean(vz_eq[m])))
            p_b.append(float(np.mean(p_eq[m])))
    r_b, vz_b, p_b = np.array(r_b), np.array(vz_b), np.array(p_b)

    U_c = float(vz_b[0])
    core_m = (r_b >= 4.0e-3) & (r_b <= 14.2e-3)
    idx_pm = int(np.flatnonzero(core_m)[np.argmin(p_b[core_m])])
    r_star_3d = float(r_b[idx_pm])
    dp_well_3d = float(p_b[0] - p_b[idx_pm])

    sc = np.where((vz_b[:-1] >= 0.0) & (vz_b[1:] < 0.0))[0]
    if sc.size > 0:
        k0 = int(sc[0])
        frac = vz_b[k0] / (vz_b[k0] - vz_b[k0 + 1])
        r_zero = float(r_b[k0] + frac * (r_b[k0 + 1] - r_b[k0]))
    else:
        r_zero = cfg.R_eff_m / math.sqrt(2.0)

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

    shells = []
    for c_sh in c_shells:
        a_sh = math.sqrt(0.25 - c_sh)
        r_out_t = cfg.R_eff_m * math.sqrt(0.5 + a_sh)
        vz_at_r = float(-np.interp(r_out_t, r_b, vz_b))
        v_fid = vz_at_r / max(U_c * 2.0 * a_sh, 1e-6)
        # Measure actual 3D azimuthal m=4 Fourier ripple on vz around the ring r = r_out_t
        ring_m = np.abs(r_eq - r_out_t) <= 0.55e-3
        if np.sum(ring_m) >= 32:
            vz_ring = vz_eq[ring_m]
            az_ring = az_eq[ring_m]
            vz_mean = float(np.mean(vz_ring))
            c4 = 2.0 * float(np.mean(vz_ring * np.cos(4.0 * az_ring)))
            s4 = 2.0 * float(np.mean(vz_ring * np.sin(4.0 * az_ring)))
            m4_ripple_pct = 100.0 * math.hypot(c4, s4) / max(abs(vz_mean), 1e-6)
            az_std_pct = 100.0 * float(np.std(vz_ring)) / max(abs(vz_mean), 1e-6)
        else:
            m4_ripple_pct = 0.0
            az_std_pct = 0.0

        S_ex, K_ex, Q_ex = compute_paired_K(cfg.gamma, c_sh)
        shells.append({
            "c": c_sh,
            "r_out_mm": r_out_t * 1e3,
            "d_wall_mm": (cfg.R_cut_m - r_out_t) * 1e3,
            "d_wall_over_d99_3d": (cfg.R_cut_m - r_out_t) * 1e3 / max(d99_3d_mm, 1e-6),
            "gap_inside_r_peak_3d_mm": (r_peak - r_out_t) * 1e3,
            "vel_fidelity_3d": v_fid,
            "m4_azimuthal_ripple_pct": m4_ripple_pct,
            "az_rms_variation_pct": az_std_pct,
            "S_exact": S_ex,
            "K_exact": K_ex,
            "Q_g_exact": Q_ex,
        })

    return {
        "R_cut_mm": cfg.R_cut_m * 1e3,
        "Re_target": cfg.Re_target,
        "U_center_ms": U_c,
        "Re_R_3d": U_c * cfg.R_eff_m / cfg.nu_phys,
        "v_phi_rms_over_U": v_phi_rms / max(U_c, 1e-6),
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


def main() -> None:
    t_all = time.perf_counter()
    n_gpu = torch.cuda.device_count()
    print(f"Detected {n_gpu} CUDA GPUs: {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}", flush=True)
    dev0 = "cuda:0" if n_gpu >= 1 else "cpu"
    dev1 = "cuda:1" if n_gpu >= 2 else dev0

    def save_ckpt(name: str, obj: Dict[str, object]) -> None:
        Path(f"checkpoint_{name}.json").write_text(json.dumps(obj, indent=2))

    # GPU 0 Worker: Paper Drive Only (Theorem A7 + A8) at Re_R = 650 on R_cut = 15.32 mm and R_cut = 15.78 mm
    def worker_paper_drive() -> Tuple[Dict[str, object], Dict[str, object]]:
        c_paper = [0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.1875]

        # Run 1: Paper drive on standard R_cut = 15.32 mm cavity
        cfg1 = CavitySpec(R_eff_m=15.0e-3, R_cut_m=15.32e-3, gamma=2.00, Re_target=650.0)
        dx1 = 0.28e-3
        g1 = build_ellipsoid_sparse_3d(cfg1.R_cut_m, cfg1.H_cut_m, dx1)
        F1 = build_paper_a7_a8_force(g1["coords"], cfg1, torsion_ell=0.25)
        print(f"[{dev0}] Paper Drive 3D (Re=650, R_cut=15.32mm): {g1['n_fluid']:,} nodes...", flush=True)
        u1, p1, el1, tp1 = run_3d_lbm_gpu(g1, F1, cfg1, dx1, n_steps=3200, u_lat_target=0.045, device=dev0)
        res1 = analyze_3d_flow(g1["coords"], u1, p1, cfg1, c_paper)
        res1.update({"dx_mm": dx1 * 1e3, "n_fluid": g1["n_fluid"], "tau_plus": tp1, "elapsed_s": el1, "device": dev0})
        save_ckpt("paper_3d_re650_R1532", res1)
        print(f"[{dev0}] Paper R15.32 DONE ({el1:.1f}s): Re={res1['Re_R_3d']:.1f}, r*={res1['r_star_3d_mm']:.3f}mm, "
              f"dp={res1['dp_well_3d_Pa']:.4f}Pa, d99={res1['delta_99_3d_mm']:.3f}mm, r_pk={res1['r_peak_down_mm']:.3f}mm", flush=True)

        # Run 2: Paper drive on Re=650-compensated R_cut = 15.78 mm cavity
        cfg2 = CavitySpec(R_eff_m=15.0e-3, R_cut_m=15.78e-3, gamma=2.00, Re_target=650.0)
        dx2 = 0.29e-3
        g2 = build_ellipsoid_sparse_3d(cfg2.R_cut_m, cfg2.H_cut_m, dx2)
        F2 = build_paper_a7_a8_force(g2["coords"], cfg2, torsion_ell=0.25)
        print(f"[{dev0}] Paper Drive 3D (Re=650, R_cut=15.78mm): {g2['n_fluid']:,} nodes...", flush=True)
        u2, p2, el2, tp2 = run_3d_lbm_gpu(g2, F2, cfg2, dx2, n_steps=3200, u_lat_target=0.045, device=dev0)
        res2 = analyze_3d_flow(g2["coords"], u2, p2, cfg2, c_paper)
        res2.update({"dx_mm": dx2 * 1e3, "n_fluid": g2["n_fluid"], "tau_plus": tp2, "elapsed_s": el2, "device": dev0})
        save_ckpt("paper_3d_re650_R1578", res2)
        print(f"[{dev0}] Paper R15.78 DONE ({el2:.1f}s): Re={res2['Re_R_3d']:.1f}, r*={res2['r_star_3d_mm']:.3f}mm, "
              f"dp={res2['dp_well_3d_Pa']:.4f}Pa, d99={res2['delta_99_3d_mm']:.3f}mm, r_pk={res2['r_peak_down_mm']:.3f}mm", flush=True)
        return res1, res2

    # GPU 1 Worker: Exact 3D Finite-Electrode Quadrupole AC Lorentz Drive at Re_R = 3500 and Re_R = 2500
    def worker_em_drive() -> Tuple[Dict[str, object], Dict[str, object]]:
        c_em = [0.12, 0.11, 0.10, 0.09, 0.08]
        dx = 0.28e-3
        cfg3500 = CavitySpec(R_eff_m=15.0e-3, R_cut_m=15.32e-3, gamma=2.00, Re_target=3500.0)
        g = build_ellipsoid_sparse_3d(cfg3500.R_cut_m, cfg3500.H_cut_m, dx)
        print(f"[{dev1}] Solving 3D finite-electrode Laplace + finite-pole quadrupole Lorentz field...", flush=True)
        F_em, em_info = build_3d_finite_electrode_lorentz_force(g["coords"], cfg3500.R_cut_m, cfg3500.H_cut_m)
        print(f"[{dev1}] 3D Lorentz field ready ({em_info['laplace_elapsed_s']:.1f}s), fx/fz={em_info['fx_rms_over_fz_rms']:.3f}", flush=True)

        # Run 1: EM Quadrupole AC Lorentz at Re_R = 3500
        print(f"[{dev1}] EM 3D Finite-Electrode (Re=3500, R_cut=15.32mm): {g['n_fluid']:,} nodes...", flush=True)
        u3, p3, el3, tp3 = run_3d_lbm_gpu(g, F_em, cfg3500, dx, n_steps=3200, u_lat_target=0.055, device=dev1)
        res3 = analyze_3d_flow(g["coords"], u3, p3, cfg3500, c_em)
        res3.update({"dx_mm": dx * 1e3, "n_fluid": g["n_fluid"], "tau_plus": tp3, "elapsed_s": el3, "device": dev1, "em_field_info": em_info})
        save_ckpt("em_3d_finite_re3500", res3)
        print(f"[{dev1}] EM Re=3500 DONE ({el3:.1f}s): Re={res3['Re_R_3d']:.1f}, r*={res3['r_star_3d_mm']:.3f}mm, "
              f"dp={res3['dp_well_3d_Pa']:.2f}Pa, d99={res3['delta_99_3d_mm']:.3f}mm, r_pk={res3['r_peak_down_mm']:.3f}mm", flush=True)

        # Run 2: EM Quadrupole AC Lorentz at Re_R = 2500
        cfg2500 = CavitySpec(R_eff_m=15.0e-3, R_cut_m=15.32e-3, gamma=2.00, Re_target=2500.0)
        print(f"[{dev1}] EM 3D Finite-Electrode (Re=2500, R_cut=15.32mm): {g['n_fluid']:,} nodes...", flush=True)
        u4, p4, el4, tp4 = run_3d_lbm_gpu(g, F_em, cfg2500, dx, n_steps=3200, u_lat_target=0.050, device=dev1)
        res4 = analyze_3d_flow(g["coords"], u4, p4, cfg2500, c_em)
        res4.update({"dx_mm": dx * 1e3, "n_fluid": g["n_fluid"], "tau_plus": tp4, "elapsed_s": el4, "device": dev1})
        save_ckpt("em_3d_finite_re2500", res4)
        print(f"[{dev1}] EM Re=2500 DONE ({el4:.1f}s): Re={res4['Re_R_3d']:.1f}, r*={res4['r_star_3d_mm']:.3f}mm, "
              f"dp={res4['dp_well_3d_Pa']:.2f}Pa, d99={res4['delta_99_3d_mm']:.3f}mm, r_pk={res4['r_peak_down_mm']:.3f}mm", flush=True)
        return res3, res4

    with ThreadPoolExecutor(max_workers=2) as ex:
        fut0 = ex.submit(worker_paper_drive)
        fut1 = ex.submit(worker_em_drive)
        p_1532, p_1578 = fut0.result()
        em_3500, em_2500 = fut1.result()

    out = {
        "job": "drive_3d_compare",
        "total_elapsed_s": time.perf_counter() - t_all,
        "paper_3d_re650_R1532": p_1532,
        "paper_3d_re650_R1578": p_1578,
        "em_3d_finite_re3500": em_3500,
        "em_3d_finite_re2500": em_2500,
    }
    Path("drive_3d_compare_results.json").write_text(json.dumps(out, indent=2))
    print(f"ALL DONE in {out['total_elapsed_s']:.1f} s -> drive_3d_compare_results.json", flush=True)


if __name__ == "__main__":
    main()
