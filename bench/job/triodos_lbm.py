#!/usr/bin/env python3
"""
Aquarius Theorem A10 & A6 Physical-Level Fluid Simulation (2D D2Q9 & 3D D3Q19 TRT-LBM).

Self-contained GPU (PyTorch CUDA on Colab L4/A100) and CPU (PyTorch CPU / NumPy)
incompressible Lattice Boltzmann solver for the prototype triodos carry-trit junction:
  - Three symmetric 120-degree branches of equal hydraulic conductance (d = 2.0 mm,
    L = 11.0 mm) meeting at a central node (d_node = 3.0 mm) in 1.5 M MnCl2.
  - Two-Relaxation-Time (TRT, Lambda = 3/16) collision with Guo (2002) exact second-order
    body forcing for the static Theorem A6 Kelvin force f_K = (chi_m / (2 mu_0)) grad |B|^2.
  - Exact second-order Bouzidi (2001) interpolated curved bounce-back on smooth cylindrical/
    planar channel walls and spherical/circular node (zero Cartesian staircasing bias).
  - Orientation-invariant Guo-Zheng-Shi (2002) non-equilibrium extrapolation pressure BCs
    at all three open ports (P0 + a dP, P0 + b dP, P0).

Demonstrates directly from the simulated fluid flow:
  1. Single Theorem A10 junction in 2D and 3D settling onto {0, dP/3, 2 dP/3} for all 4 inputs.
  2. Static Theorem A6 Kelvin body force inside the node shifting node pressure by +dP/3
     at constant velocity/vorticity, switching a fixed detector P_c = dP/2 between exact
     NAND and exact NOR with bilateral margin dP/6.
  3. Two junctions in series with a restored output pressure (P0 + y1 dP):
     - Chain A: NAND -> NAND = AND(a, b) on all 4 inputs (coils off)
     - Chain B: NOR  -> NOR  = OR(a, b)  on all 4 inputs (coils energized; field holds program)
     - Chain C: NOR(NAND(a, b), c) across all 8 input triples (a, b, c) in {0, 1}^3.

Usage:
  python3 sim/triodos_lbm.py --profile local     # Fast local verification (2D + 3D + chains)
  python3 sim/triodos_lbm.py --profile colab     # High-resolution GPU run (Colab Pro+ L4/A100)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch  # type: ignore
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# 1. Physical & Prototype Parameters (from DESIGN.md & cad/aquarius_benchtop.scad)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TriodosPhysics:
    # Prototype channel dimensions (m)
    channel_d_m: float = 2.0e-3       # Channel width/diameter d = 2.0 mm
    branch_L_m: float = 11.0e-3       # Branch length from node center to port L = 11.0 mm
    node_d_m: float = 3.0e-3          # Central triodos node diameter d_node = 3.0 mm
    # Working fluid: 1.5 M aqueous MnCl2 at 25 C
    rho_phys: float = 1152.0          # kg / m^3
    mu_phys: float = 1.65e-3          # Pa * s
    chi_m: float = 2.74e-4            # Volumetric magnetic susceptibility (SI, paramagnetic)
    mu_0: float = 4.0 * math.pi * 1e-7
    # Low-Re linear regime logic pressure swing (Re_d < 1 in both 2D and 3D)
    dP_Pa: float = 0.05               # Binary logic swing dP = 0.05 Pa -> levels {0, dP/3, 2dP/3}
    # Localized axisymmetric Kelvin coil Gaussian width at node center
    sigma_B_m: float = 1.5e-3         # Decay radius (L / sigma_B = 7.33 -> |B(L)|^2 < 1e-11 B_jun^2)
    # TRT-LBM relaxation parameters (Lambda = 3/16 exact Poiseuille wall location)
    tau_plus: float = 0.80            # nu_lat = (tau_plus - 0.5) / 3 = 0.10

    @property
    def nu_phys(self) -> float:
        return self.mu_phys / self.rho_phys

    @property
    def nu_lat(self) -> float:
        return (self.tau_plus - 0.5) / 3.0

    @property
    def tau_minus(self) -> float:
        # Magic parameter Lambda = (tau_plus - 0.5) * (tau_minus - 0.5) = 3/16
        return 0.5 + (3.0 / 16.0) / (self.tau_plus - 0.5)

    @property
    def B_switch_T(self) -> float:
        # Magnetic field at node center giving Kelvin pressure shift +dP/3:
        # (chi_m / (2 * mu_0)) * B_jun^2 = dP / 3
        return math.sqrt(2.0 * self.mu_0 * (self.dP_Pa / 3.0) / self.chi_m)

    def theoretical_re_3d(self) -> float:
        u_bar = (self.channel_d_m ** 2) * (2.0 * self.dP_Pa / 3.0) / (32.0 * self.mu_phys * self.branch_L_m)
        return u_bar * self.channel_d_m / self.nu_phys

    def theoretical_re_2d(self) -> float:
        # 2D plane Poiseuille: u_bar = d^2 * dP_branch / (12 * mu * L)
        u_bar = (self.channel_d_m ** 2) * (2.0 * self.dP_Pa / 3.0) / (12.0 * self.mu_phys * self.branch_L_m)
        return u_bar * self.channel_d_m / self.nu_phys


# ---------------------------------------------------------------------------
# 2. Lattice Definitions (D2Q9 and D3Q19)
# ---------------------------------------------------------------------------

def get_lattice(dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (c[Q, dim] int64, w[Q] float64, opp[Q] int64) for D2Q9 or D3Q19."""
    if dim == 2:
        c = np.array([
            [0, 0],
            [1, 0], [0, 1], [-1, 0], [0, -1],
            [1, 1], [-1, 1], [-1, -1], [1, -1],
        ], dtype=np.int64)
        w = np.array([
            4.0 / 9.0,
            1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
            1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        ], dtype=np.float64)
        opp = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
        return c, w, opp
    elif dim == 3:
        c = np.array([
            [0, 0, 0],
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
            [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
            [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
            [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
        ], dtype=np.int64)
        w = np.array([
            1.0 / 3.0,
            1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
            1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
            1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
            1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        ], dtype=np.float64)
        opp = np.array([
            0,
            2, 1, 4, 3, 6, 5,
            8, 7, 10, 9,
            12, 11, 14, 13,
            16, 15, 18, 17,
        ], dtype=np.int64)
        return c, w, opp
    raise ValueError(f"Unsupported dimension: {dim}")


# ---------------------------------------------------------------------------
# 3. Exact Smooth Signed-Distance Geometry of the 120-Degree Triodos Junction
# ---------------------------------------------------------------------------

def triodos_sdf(pts: np.ndarray, R_chan: float, R_node: float, L_branch: float) -> np.ndarray:
    """Exact signed distance function (negative inside fluid, positive in solid)
    for three symmetric 120-degree branches (angles 0, +120, -120 deg) meeting at
    a central circular (2D) or spherical (3D) node.
    """
    dim = pts.shape[1]
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2] if dim == 3 else np.zeros_like(x)

    # Central node: sphere/circle of radius R_node
    sdf = np.sqrt(x * x + y * y + z * z) - R_node

    # Three 120-degree branches from r=0 to s=L_branch
    for ang_deg in (0.0, 120.0, 240.0):
        ang = math.radians(ang_deg)
        ex, ey = math.cos(ang), math.sin(ang)
        # Axial projection s along branch and perpendicular distance perp
        s = x * ex + y * ey
        s_clamped = np.clip(s, 0.0, L_branch)
        dx = x - s_clamped * ex
        dy = y - s_clamped * ey
        perp = np.sqrt(dx * dx + dy * dy + z * z)
        d_branch = perp - R_chan
        # Open flat end at s = L_branch (exclude fluid beyond s > L_branch)
        d_cap = s - L_branch
        d_pipe = np.maximum(d_branch, d_cap)
        sdf = np.minimum(sdf, d_pipe)

    return sdf


def build_sparse_triodos_mesh(
    dim: int,
    phys: TriodosPhysics,
    cells_per_d: int,
) -> Dict[str, object]:
    """Construct compact sparse fluid-node mesh, neighbor streaming table, exact Bouzidi
    curved wall-link distances q in (0, 1], and Guo-Zheng-Shi port boundary tables.
    """
    dx = phys.channel_d_m / cells_per_d
    R_chan = 0.5 * phys.channel_d_m
    R_node = 0.5 * phys.node_d_m
    L_b = phys.branch_L_m

    # Bounding grid in physical coordinates centered at node (0, 0[, 0])
    pad = 2.0 * dx
    x_min = -0.5 * L_b - R_chan - pad
    x_max = L_b + pad
    y_max = (math.sqrt(3.0) / 2.0) * L_b + R_chan + pad
    y_min = -y_max

    nx = int(math.ceil((x_max - x_min) / dx)) + 1
    ny = int(math.ceil((y_max - y_min) / dx)) + 1
    # Center grid symmetrically around 0
    xs = (np.arange(nx) - round(-x_min / dx)) * dx
    ys = (np.arange(ny) - (ny // 2)) * dx

    if dim == 2:
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        pts_all = np.stack([gx.ravel(), gy.ravel()], axis=1)
        shape = (nx, ny)
    else:
        z_max = R_node + pad
        nz = 2 * int(math.ceil(z_max / dx)) + 1
        zs = (np.arange(nz) - (nz // 2)) * dx
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts_all = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        shape = (nx, ny, nz)

    sdf_all = triodos_sdf(pts_all, R_chan, R_node, L_b)
    fluid_mask = sdf_all < 0.0
    fluid_flat_idx = np.flatnonzero(fluid_mask)
    n_fluid = int(fluid_flat_idx.size)
    coords = pts_all[fluid_flat_idx]

    # Map dense grid index -> sparse fluid index (-1 for solid)
    grid_to_fluid = np.full(pts_all.shape[0], -1, dtype=np.int64)
    grid_to_fluid[fluid_flat_idx] = np.arange(n_fluid, dtype=np.int64)
    grid_map = grid_to_fluid.reshape(shape)
    fluid_ijk = np.array(np.unravel_index(fluid_flat_idx, shape), dtype=np.int64).T  # (N, dim)

    # Identify the three open pressure ports (thin layer of thickness 1.25*dx at s >= L_b - 1.25*dx)
    branch_dirs = np.array([
        [math.cos(math.radians(a)), math.sin(math.radians(a))] + ([0.0] if dim == 3 else [])
        for a in (0.0, 120.0, 240.0)
    ], dtype=np.float64)

    port_id = np.full(n_fluid, -1, dtype=np.int64)
    port_nodes: List[np.ndarray] = []
    port_int_nbr: List[np.ndarray] = []
    port_out_nbr: List[np.ndarray] = []

    for k in range(3):
        e_k = branch_dirs[k]
        s_k = coords @ e_k
        # Perpendicular distance to branch k axis
        diff = coords - np.outer(s_k, e_k)
        perp_k = np.linalg.norm(diff, axis=1)
        mask_k = (s_k >= L_b - 1.25 * dx) & (perp_k < R_chan)
        idx_k = np.flatnonzero(mask_k)
        port_id[idx_k] = k
        port_nodes.append(idx_k)

        # Nearest interior fluid neighbor along -e_k (2*dx inward to guarantee strictly non-port node)
        int_pts = coords[idx_k] - 1.5 * dx * e_k[None, :]
        # Convert to nearest grid indices
        ijk_int = np.empty_like(fluid_ijk[idx_k])
        ijk_int[:, 0] = np.clip(np.round((int_pts[:, 0] - xs[0]) / dx).astype(np.int64), 0, shape[0] - 1)
        ijk_int[:, 1] = np.clip(np.round((int_pts[:, 1] - ys[0]) / dx).astype(np.int64), 0, shape[1] - 1)
        if dim == 3:
            ijk_int[:, 2] = np.clip(np.round((int_pts[:, 2] - zs[0]) / dx).astype(np.int64), 0, shape[2] - 1)
            nbr_ids = grid_map[ijk_int[:, 0], ijk_int[:, 1], ijk_int[:, 2]]
        else:
            nbr_ids = grid_map[ijk_int[:, 0], ijk_int[:, 1]]
        # Fallback if a near-wall corner shifted slightly: project closer to branch axis
        bad = (nbr_ids < 0) | (port_id[np.maximum(nbr_ids, 0)] >= 0)
        if np.any(bad):
            # Pull toward centerline of branch k at s = L_b - 2.2*dx
            for bi in np.flatnonzero(bad):
                p_cur = coords[idx_k[bi]]
                s_cur = float(p_cur @ e_k)
                perp_vec = p_cur - s_cur * e_k
                p_try = (L_b - 2.2 * dx) * e_k + 0.7 * perp_vec
                ix = int(np.clip(round((p_try[0] - xs[0]) / dx), 0, shape[0] - 1))
                iy = int(np.clip(round((p_try[1] - ys[0]) / dx), 0, shape[1] - 1))
                if dim == 3:
                    iz = int(np.clip(round((p_try[2] - zs[0]) / dx), 0, shape[2] - 1))
                    nbr_ids[bi] = grid_map[ix, iy, iz]
                else:
                    nbr_ids[bi] = grid_map[ix, iy]
        assert np.all(nbr_ids >= 0), f"Port {k} interior neighbor lookup failed"
        port_int_nbr.append(nbr_ids)

    # Identify central node probe region (r <= 0.65 * R_node) for pressure measurement
    r_from_center = np.linalg.norm(coords, axis=1)
    node_probe_idx = np.flatnonzero(r_from_center <= 0.65 * R_node)
    # Identify mid-branch flux cross-sections (at s = 0.55 * L_b, thickness 1.2 * dx) for mass conservation check
    branch_flux_idx = []
    for k in range(3):
        e_k = branch_dirs[k]
        s_k = coords @ e_k
        perp_k = np.linalg.norm(coords - np.outer(s_k, e_k), axis=1)
        mask_f = (np.abs(s_k - 0.55 * L_b) <= 0.6 * dx) & (perp_k < R_chan)
        branch_flux_idx.append(np.flatnonzero(mask_f))

    # Build streaming pull table & exact Bouzidi curved wall bounce-back link lists
    c_lat, w_lat, opp_lat = get_lattice(dim)
    Q = c_lat.shape[0]

    # Pull streaming: f_new[n, i] = f_post[src[n, i], i] where src = x - c_i
    # If x - c_i is solid (wall link), apply Bouzidi interpolated bounce-back along outgoing direction j = opp[i]:
    # Here x_f = n, outgoing direction into wall is j = opp[i], so x_s = x_f + c_j = x_f - c_i is solid!
    src_idx = np.full((n_fluid, Q), -1, dtype=np.int64)
    for i in range(Q):
        nbr_ijk = fluid_ijk - c_lat[i][None, :]
        in_bounds = np.ones(n_fluid, dtype=bool)
        for d_ax in range(dim):
            in_bounds &= (nbr_ijk[:, d_ax] >= 0) & (nbr_ijk[:, d_ax] < shape[d_ax])
        valid = np.flatnonzero(in_bounds)
        if dim == 2:
            s_id = grid_map[nbr_ijk[valid, 0], nbr_ijk[valid, 1]]
        else:
            s_id = grid_map[nbr_ijk[valid, 0], nbr_ijk[valid, 1], nbr_ijk[valid, 2]]
        src_idx[valid, i] = s_id

    # Collect wall links (excluding port nodes which are overwritten by Guo-Zheng-Shi BC)
    wall_node_list = []
    wall_dir_in_list = []   # incoming direction i (from wall into fluid)
    wall_dir_out_list = []  # outgoing direction j = opp[i] (from fluid into wall)
    wall_back_node_list = []  # fluid neighbor at x_f + c_i (= x_f - c_j) for q < 0.5
    wall_q_list = []

    is_non_port = port_id < 0
    for i in range(1, Q):
        j = int(opp_lat[i])
        missing = np.flatnonzero((src_idx[:, i] < 0) & is_non_port)
        if missing.size == 0:
            continue
        # Compute exact wall fraction q in (0, 1] by bisection on triodos_sdf along segment x_f -> x_f + c_j * dx
        x_f = coords[missing]
        step_vec = (c_lat[j].astype(np.float64) * dx)[None, :]
        lo = np.zeros(missing.size, dtype=np.float64)
        hi = np.ones(missing.size, dtype=np.float64)
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            s_mid = triodos_sdf(x_f + mid[:, None] * step_vec, R_chan, R_node, L_b)
            inside = s_mid < 0.0
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)
        q_val = np.clip(0.5 * (lo + hi), 1e-3, 1.0)

        # Back node at x_f + c_i (= x_f - c_j) for Bouzidi q < 0.5 interpolation
        back_ijk = fluid_ijk[missing] + c_lat[i][None, :]
        in_b = np.ones(missing.size, dtype=bool)
        for d_ax in range(dim):
            in_b &= (back_ijk[:, d_ax] >= 0) & (back_ijk[:, d_ax] < shape[d_ax])
        back_id = np.full(missing.size, -1, dtype=np.int64)
        vb = np.flatnonzero(in_b)
        if dim == 2:
            back_id[vb] = grid_map[back_ijk[vb, 0], back_ijk[vb, 1]]
        else:
            back_id[vb] = grid_map[back_ijk[vb, 0], back_ijk[vb, 1], back_ijk[vb, 2]]
        # If back node is solid (narrow corner), fall back to half-way bounce-back (q = 0.5)
        no_back = back_id < 0
        q_val = np.where(no_back, 0.5, q_val)
        back_id = np.where(no_back, missing, back_id)

        wall_node_list.append(missing)
        wall_dir_in_list.append(np.full(missing.size, i, dtype=np.int64))
        wall_dir_out_list.append(np.full(missing.size, j, dtype=np.int64))
        wall_back_node_list.append(back_id)
        wall_q_list.append(q_val)

    wall_node = np.concatenate(wall_node_list)
    wall_dir_in = np.concatenate(wall_dir_in_list)
    wall_dir_out = np.concatenate(wall_dir_out_list)
    wall_back_node = np.concatenate(wall_back_node_list)
    wall_q = np.concatenate(wall_q_list)

    # Precompute safe streaming source indices (replace -1 with self-index; overwritten by wall/port BCs)
    safe_src = np.where(src_idx >= 0, src_idx, np.arange(n_fluid, dtype=np.int64)[:, None])

    return {
        "dim": dim,
        "dx": dx,
        "cells_per_d": cells_per_d,
        "n_fluid": n_fluid,
        "grid_shape": shape,
        "coords": coords,
        "c_lat": c_lat,
        "w_lat": w_lat,
        "opp_lat": opp_lat,
        "safe_src": safe_src,
        "wall_node": wall_node,
        "wall_dir_in": wall_dir_in,
        "wall_dir_out": wall_dir_out,
        "wall_back_node": wall_back_node,
        "wall_q": wall_q,
        "port_nodes": port_nodes,
        "port_int_nbr": port_int_nbr,
        "node_probe_idx": node_probe_idx,
        "branch_flux_idx": branch_flux_idx,
        "branch_dirs": branch_dirs,
    }


# ---------------------------------------------------------------------------
# 4. Vectorized TRT-LBM Solver (PyTorch CUDA/CPU or NumPy Fallback)
# ---------------------------------------------------------------------------

class TriodosLBMSolver:
    """Self-contained sparse TRT-LBM incompressible flow solver for 2D (D2Q9) and 3D (D3Q19)."""

    def __init__(self, mesh: Dict[str, object], phys: TriodosPhysics, use_gpu: bool = True):
        self.mesh = mesh
        self.phys = phys
        self.dim = int(mesh["dim"])
        self.dx = float(mesh["dx"])
        self.dt = phys.nu_lat * (self.dx ** 2) / phys.nu_phys
        self.n_fluid = int(mesh["n_fluid"])
        self.Q = int(mesh["c_lat"].shape[0])

        # Physical-to-lattice conversion factors
        # p_phys = rho_phys * (dx/dt)^2 * (c_s^2 * (rho_lat - 1))
        self.u_scale = self.dx / self.dt
        self.p_scale = phys.rho_phys * (self.u_scale ** 2)
        self.f_scale = phys.rho_phys * (self.dx / (self.dt ** 2))  # body force density N/m^3 -> lat

        self.use_torch = HAS_TORCH and (use_gpu or True)
        if self.use_torch:
            self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
            self.backend_name = f"torch:{self.device.type}"
            if self.device.type == "cuda":
                self.backend_name += f" ({torch.cuda.get_device_name(0)})"
        else:
            self.device = None
            self.backend_name = "numpy:cpu"

        self._prepare_arrays()

    def _to_dev(self, arr: np.ndarray, is_int: bool = False):
        if self.use_torch:
            dt = torch.long if is_int else torch.float64
            return torch.tensor(arr, dtype=dt, device=self.device)
        return arr.astype(np.int64 if is_int else np.float64, copy=False)

    def _prepare_arrays(self) -> None:
        m = self.mesh
        self.c = self._to_dev(m["c_lat"], is_int=False)        # (Q, dim) float64
        self.w = self._to_dev(m["w_lat"], is_int=False)        # (Q,)
        self.opp = self._to_dev(m["opp_lat"], is_int=True)     # (Q,)
        self.safe_src = self._to_dev(m["safe_src"], is_int=True)  # (N, Q)

        # Split Bouzidi wall links into q < 0.5 and q >= 0.5 for branch-free vectorized updates
        wq = m["wall_q"]
        m_lo = wq < 0.5
        m_hi = ~m_lo
        self.w_lo_n = self._to_dev(m["wall_node"][m_lo], is_int=True)
        self.w_lo_in = self._to_dev(m["wall_dir_in"][m_lo], is_int=True)
        self.w_lo_out = self._to_dev(m["wall_dir_out"][m_lo], is_int=True)
        self.w_lo_bk = self._to_dev(m["wall_back_node"][m_lo], is_int=True)
        self.w_lo_2q = self._to_dev(2.0 * wq[m_lo], is_int=False)

        self.w_hi_n = self._to_dev(m["wall_node"][m_hi], is_int=True)
        self.w_hi_in = self._to_dev(m["wall_dir_in"][m_hi], is_int=True)
        self.w_hi_out = self._to_dev(m["wall_dir_out"][m_hi], is_int=True)
        self.w_hi_inv2q = self._to_dev(1.0 / (2.0 * wq[m_hi]), is_int=False)

        self.port_nodes = [self._to_dev(arr, is_int=True) for arr in m["port_nodes"]]
        self.port_int = [self._to_dev(arr, is_int=True) for arr in m["port_int_nbr"]]

        # Precompute unit Kelvin body-force shape field (per 1.0 Pa of peak Kelvin shift at node)
        # Phi(r) = exp(-r^2 / (2 sigma_B^2)), f_unit(r) = grad Phi(r) = -(r / sigma_B^2) * exp(-r^2 / (2 sigma_B^2))
        coords = m["coords"]
        r2 = np.sum(coords ** 2, axis=1)
        sig2 = self.phys.sigma_B_m ** 2
        exp_r = np.exp(-0.5 * r2 / sig2)
        f_unit_phys = -(coords / sig2) * exp_r[:, None]  # N/m^3 per 1 Pa Kelvin pressure shift
        self.f_unit_lat = self._to_dev(f_unit_phys / self.f_scale, is_int=False)  # (N, dim)
        self.kelvin_phi_node_mean = float(np.mean(exp_r[m["node_probe_idx"]]))

    def _feq(self, rho, u):
        # rho: (..., 1), u: (..., dim) -> feq: (..., Q)
        if self.use_torch:
            cu = torch.matmul(u, self.c.T)  # (..., Q)
            u2 = torch.sum(u * u, dim=-1, keepdim=True)
            return rho * self.w * (1.0 + 3.0 * cu + 4.5 * (cu * cu) - 1.5 * u2)
        cu = u @ self.c.T
        u2 = np.sum(u * u, axis=-1, keepdims=True)
        return rho * self.w * (1.0 + 3.0 * cu + 4.5 * (cu * cu) - 1.5 * u2)

    def run_case(
        self,
        p_ports_Pa: Tuple[float, float, float],
        kelvin_shift_Pa: float = 0.0,
        max_steps: int = 8000,
        check_every: int = 250,
        tol: float = 5e-5,
    ) -> Dict[str, object]:
        """Run the LBM solver to steady state for prescribed port gauge pressures (p0, p1, p2)
        in Pascals and optional Theorem A6 Kelvin bias shift (in Pascals at node center).
        """
        t0 = time.perf_counter()
        omega_p = 1.0 / self.phys.tau_plus
        omega_m = 1.0 / self.phys.tau_minus
        rho_ports = [1.0 + 3.0 * (p / self.p_scale) for p in p_ports_Pa]

        has_force = abs(kelvin_shift_Pa) > 0.0
        if has_force:
            F_lat = self.f_unit_lat * kelvin_shift_Pa  # (N, dim)
            # Precompute Guo forcing source components S_i (only velocity-dependent part varies)
            if self.use_torch:
                cF = torch.matmul(F_lat, self.c.T)  # (N, Q)
            else:
                cF = F_lat @ self.c.T
            # Precompute TRT forcing weights: symmetric S_i^+ uses (1 - 0.5*omega_p), antisymmetric uses (1 - 0.5*omega_m)
            fac_p = 1.0 - 0.5 * omega_p
            fac_m = 1.0 - 0.5 * omega_m
        else:
            F_lat = None

        # Initialize at linear hydrostatic guess (average of port pressures) for faster convergence
        rho_init_val = sum(rho_ports) / 3.0
        if self.use_torch:
            rho_init = torch.full((self.n_fluid, 1), rho_init_val, dtype=torch.float64, device=self.device)
            u_init = torch.zeros((self.n_fluid, self.dim), dtype=torch.float64, device=self.device)
            f = self._feq(rho_init, u_init)
            f_next = torch.empty_like(f)
            q_arange = torch.arange(self.Q, device=self.device)
        else:
            rho_init = np.full((self.n_fluid, 1), rho_init_val, dtype=np.float64)
            u_init = np.zeros((self.n_fluid, self.dim), dtype=np.float64)
            f = self._feq(rho_init, u_init)
            f_next = np.empty_like(f)
            q_arange = np.arange(self.Q)

        prev_p_node = None
        steps_done = 0
        rel_change = 1.0
        probe_idx = self.mesh["node_probe_idx"]
        if self.use_torch:
            probe_t = torch.tensor(probe_idx, dtype=torch.long, device=self.device)

        for step in range(1, max_steps + 1):
            # 1. Macroscopic density and velocity (with Guo 0.5*F shift when Kelvin force is active)
            if self.use_torch:
                rho = torch.sum(f, dim=1, keepdim=True)
                mom = torch.matmul(f, self.c)
                if has_force:
                    u = (mom + 0.5 * F_lat) / rho
                else:
                    u = mom / rho
            else:
                rho = np.sum(f, axis=1, keepdims=True)
                mom = f @ self.c
                u = (mom + 0.5 * F_lat) / rho if has_force else mom / rho

            # 2. TRT collision (exact symmetric/antisymmetric decomposition)
            feq = self._feq(rho, u)
            f_opp = f[:, self.opp]
            feq_opp = feq[:, self.opp]
            f_plus = 0.5 * (f + f_opp)
            f_minus = 0.5 * (f - f_opp)
            feq_plus = 0.5 * (feq + feq_opp)
            feq_minus = 0.5 * (feq - feq_opp)
            f_post = f - omega_p * (f_plus - feq_plus) - omega_m * (f_minus - feq_minus)

            if has_force:
                # Guo second-order forcing term split into TRT symmetric/antisymmetric parts
                if self.use_torch:
                    cu = torch.matmul(u, self.c.T)
                    uF = torch.sum(u * F_lat, dim=1, keepdim=True)
                else:
                    cu = u @ self.c.T
                    uF = np.sum(u * F_lat, axis=1, keepdims=True)
                # G_i = w_i * (3*(c_i . F) + 9*(c_i . u)*(c_i . F) - 3*(u . F))
                G = self.w * (3.0 * cF + 9.0 * cu * cF - 3.0 * uF)
                G_opp = G[:, self.opp]
                f_post = f_post + fac_p * 0.5 * (G + G_opp) + fac_m * 0.5 * (G - G_opp)

            # 3. Pull streaming across sparse interior links
            f_next = f_post[self.safe_src, q_arange]

            # 4. Exact Bouzidi interpolated curved bounce-back on smooth walls
            if self.w_lo_n.shape[0] > 0:
                f_next[self.w_lo_n, self.w_lo_in] = (
                    self.w_lo_2q * f_post[self.w_lo_n, self.w_lo_out]
                    + (1.0 - self.w_lo_2q) * f_post[self.w_lo_bk, self.w_lo_out]
                )
            if self.w_hi_n.shape[0] > 0:
                f_next[self.w_hi_n, self.w_hi_in] = (
                    self.w_hi_inv2q * f_post[self.w_hi_n, self.w_hi_out]
                    + (1.0 - self.w_hi_inv2q) * f_post[self.w_hi_n, self.w_hi_in]
                )

            # 5. Guo-Zheng-Shi (2002) orientation-invariant pressure BCs on all 3 ports
            for k in range(3):
                pn = self.port_nodes[k]
                pi = self.port_int[k]
                f_int = f_next[pi]
                if self.use_torch:
                    rho_int = torch.sum(f_int, dim=1, keepdim=True)
                    u_int = torch.matmul(f_int, self.c) / rho_int
                    rho_b = torch.full_like(rho_int, rho_ports[k])
                else:
                    rho_int = np.sum(f_int, axis=1, keepdims=True)
                    u_int = (f_int @ self.c) / rho_int
                    rho_b = np.full_like(rho_int, rho_ports[k])
                f_next[pn] = self._feq(rho_b, u_int) + (f_int - self._feq(rho_int, u_int))

            f = f_next
            steps_done = step

            if step % check_every == 0:
                if self.use_torch:
                    p_cur = float(torch.mean((torch.sum(f[probe_t], dim=1) - 1.0) / 3.0).item()) * self.p_scale
                else:
                    p_cur = float(np.mean((np.sum(f[probe_idx], axis=1) - 1.0) / 3.0)) * self.p_scale
                if prev_p_node is not None:
                    denom = max(abs(self.phys.dP_Pa), 1e-12)
                    rel_change = abs(p_cur - prev_p_node) / denom
                    if rel_change < tol:
                        break
                prev_p_node = p_cur

        # Final macroscopic readout
        if self.use_torch:
            rho_f = torch.sum(f, dim=1, keepdim=True)
            mom_f = torch.matmul(f, self.c)
            u_f = ((mom_f + 0.5 * F_lat) / rho_f if has_force else mom_f / rho_f).cpu().numpy()
            rho_np = rho_f.squeeze(1).cpu().numpy()
        else:
            rho_np = np.sum(f, axis=1)
            mom_f = f @ self.c
            u_f = (mom_f + 0.5 * F_lat) / rho_np[:, None] if has_force else mom_f / rho_np[:, None]

        p_phys_field = ((rho_np - 1.0) / 3.0) * self.p_scale
        u_phys_field = u_f * self.u_scale
        u_mag_max = float(np.max(np.linalg.norm(u_phys_field, axis=1)))
        ma_max = float(np.max(np.linalg.norm(u_f, axis=1)) * math.sqrt(3.0))

        # Measure node pressure (mean over central node probe, and exact centermost node)
        p_node_mean = float(np.mean(p_phys_field[probe_idx]))
        center_idx = int(np.argmin(np.linalg.norm(self.mesh["coords"], axis=1)))
        p_node_center = float(p_phys_field[center_idx])

        # Measure branch volumetric fluxes (Kirchhoff mass conservation Q0 + Q1 + Q2 = 0)
        q_branches = []
        for k in range(3):
            b_idx = self.mesh["branch_flux_idx"][k]
            e_k = self.mesh["branch_dirs"][k]
            # Positive flux = flowing INTO the node (along -e_k)
            u_inward = -(u_phys_field[b_idx] @ e_k)
            # Area per cross-section node = dx^(dim-1) * (1 / slice_thickness_in_cells)
            # Slice thickness is 1.2*dx => flux = sum(u_inward) * dx^dim / (1.2 * dx)
            q_k = float(np.sum(u_inward) * (self.dx ** self.dim) / (1.2 * self.dx))
            q_branches.append(q_k)
        q_sum = sum(q_branches)
        q_scale = max(max(abs(q) for q in q_branches), 1e-30)

        elapsed = time.perf_counter() - t0
        return {
            "p_ports_Pa": list(p_ports_Pa),
            "kelvin_shift_Pa": kelvin_shift_Pa,
            "p_node_center_Pa": p_node_center,
            "p_node_mean_Pa": p_node_mean,
            "u_max_ms": u_mag_max,
            "Re_d_max": u_mag_max * self.phys.channel_d_m / self.phys.nu_phys,
            "Ma_max": ma_max,
            "q_branches_m3s": q_branches,
            "mass_balance_rel_err": abs(q_sum) / q_scale,
            "steps": steps_done,
            "rel_change": rel_change,
            "elapsed_s": elapsed,
            "u_field_norm_rms": float(np.sqrt(np.mean(np.sum(u_phys_field ** 2, axis=1)))),
            "_u_field": u_phys_field,  # kept in memory only for A6 velocity-invariance check
        }


# ---------------------------------------------------------------------------
# 5. Experiment Suite: Single Junction (2D & 3D), A6 Bias, & Two-Junction Chains
# ---------------------------------------------------------------------------

def evaluate_single_junction(
    solver: TriodosLBMSolver,
    phys: TriodosPhysics,
    max_steps: int,
    label: str,
) -> Dict[str, object]:
    dP = phys.dP_Pa
    P_c = 0.5 * dP  # Fixed detector threshold at midpoint of NAND window (Theorem A10(b))
    bias_nor = dP / 3.0  # +dP/3 Kelvin pressure shift moves P_c - dP_B to dP/6 (NOR midpoint)

    unbiased_rows = []
    biased_rows = []
    max_trit_err = 0.0
    max_bias_err = 0.0
    max_a6_vel_diff = 0.0

    for a in (0, 1):
        for b in (0, 1):
            p_ports = (a * dP, b * dP, 0.0)
            res_nand = solver.run_case(p_ports, kelvin_shift_Pa=0.0, max_steps=max_steps)
            res_nor = solver.run_case(p_ports, kelvin_shift_Pa=bias_nor, max_steps=max_steps)

            # Theorem A6 check: curl-free Kelvin body force preserves bulk velocity field
            u_ref_rms = max(res_nand["u_field_norm_rms"], 1e-12)
            vel_diff = float(
                np.sqrt(np.mean(np.sum((res_nor["_u_field"] - res_nand["_u_field"]) ** 2, axis=1)))
                / u_ref_rms
            )
            if (a, b) != (0, 0):
                max_a6_vel_diff = max(max_a6_vel_diff, vel_diff)

            p_exact_nand = ((a + b) / 3.0) * dP
            p_exact_nor = ((a + b + 1) / 3.0) * dP
            err_nand = abs(res_nand["p_node_center_Pa"] - p_exact_nand) / dP
            err_nor = abs(res_nor["p_node_center_Pa"] - p_exact_nor) / dP
            max_trit_err = max(max_trit_err, err_nand)
            max_bias_err = max(max_bias_err, err_nor)

            bit_nand = int(res_nand["p_node_center_Pa"] < P_c)
            bit_nor = int(res_nor["p_node_center_Pa"] < P_c)
            expect_nand = 1 - a * b
            expect_nor = (1 - a) * (1 - b)
            assert bit_nand == expect_nand, f"{label} NAND mismatch at ({a},{b})"
            assert bit_nor == expect_nor, f"{label} NOR mismatch at ({a},{b})"

            # Strip large array before storing
            r_clean_nand = {k: v for k, v in res_nand.items() if not k.startswith("_")}
            r_clean_nor = {k: v for k, v in res_nor.items() if not k.startswith("_")}
            unbiased_rows.append({
                "a": a, "b": b, "trit": a + b,
                "p_theory_Pa": p_exact_nand,
                "p_measured_Pa": res_nand["p_node_center_Pa"],
                "p_measured_over_dP": res_nand["p_node_center_Pa"] / dP,
                "rel_err_of_dP": err_nand,
                "detector_bit": bit_nand,
                "expected_NAND": expect_nand,
                "margin_over_dP": abs(P_c - res_nand["p_node_center_Pa"]) / dP,
                "Re_d_max": res_nand["Re_d_max"],
                "mass_balance_rel_err": res_nand["mass_balance_rel_err"],
                "steps": res_nand["steps"],
                "elapsed_s": res_nand["elapsed_s"],
            })
            biased_rows.append({
                "a": a, "b": b, "trit": a + b,
                "kelvin_bias_Pa": bias_nor,
                "p_theory_Pa": p_exact_nor,
                "p_measured_Pa": res_nor["p_node_center_Pa"],
                "p_measured_over_dP": res_nor["p_node_center_Pa"] / dP,
                "rel_err_of_dP": err_nor,
                "detector_bit": bit_nor,
                "expected_NOR": expect_nor,
                "margin_over_dP": abs(P_c - res_nor["p_node_center_Pa"]) / dP,
                "a6_velocity_rel_diff": vel_diff,
                "steps": res_nor["steps"],
                "elapsed_s": res_nor["elapsed_s"],
            })

    return {
        "label": label,
        "dim": solver.dim,
        "cells_per_d": solver.mesh["cells_per_d"],
        "dx_mm": solver.dx * 1e3,
        "n_fluid_nodes": solver.n_fluid,
        "backend": solver.backend_name,
        "P_c_Pa": P_c,
        "kelvin_bias_NOR_Pa": bias_nor,
        "B_switch_T": phys.B_switch_T,
        "max_trit_err_of_dP": max_trit_err,
        "max_biased_err_of_dP": max_bias_err,
        "max_a6_velocity_rel_diff": max_a6_vel_diff,
        "unbiased_NAND": unbiased_rows,
        "biased_NOR": biased_rows,
    }


def evaluate_two_junction_chains(
    solver: TriodosLBMSolver,
    phys: TriodosPhysics,
    max_steps: int,
    label: str,
) -> Dict[str, object]:
    """Simulate two physical Theorem A10 junctions in series with restored output pressure
    P_rest = P0 + y1 * dP:
      - Chain A: NAND(NAND(a, b), NAND(a, b)) = AND(a, b)  [coils off: dP_B1 = dP_B2 = 0]
      - Chain B: NOR(NOR(a, b), NOR(a, b))    = OR(a, b)   [coils on:  dP_B1 = dP_B2 = +dP/3]
      - Chain C: NOR(NAND(a, b), c) across all 8 triples (a, b, c) in {0, 1}^3.
    """
    dP = phys.dP_Pa
    P_c = 0.5 * dP
    bias_nor = dP / 3.0

    # Chain A: AND(a, b) = NAND(NAND(a, b), NAND(a, b))
    chain_and = []
    for a in (0, 1):
        for b in (0, 1):
            j1 = solver.run_case((a * dP, b * dP, 0.0), kelvin_shift_Pa=0.0, max_steps=max_steps)
            y1 = int(j1["p_node_center_Pa"] < P_c)
            p_rest = y1 * dP
            j2 = solver.run_case((p_rest, p_rest, 0.0), kelvin_shift_Pa=0.0, max_steps=max_steps)
            y2 = int(j2["p_node_center_Pa"] < P_c)
            assert y2 == (a & b), f"{label} AND chain failed at ({a},{b})"
            chain_and.append({
                "a": a, "b": b,
                "j1_p_over_dP": j1["p_node_center_Pa"] / dP,
                "j1_bit_NAND": y1,
                "restored_P_Pa": p_rest,
                "j2_p_over_dP": j2["p_node_center_Pa"] / dP,
                "j2_bit_AND": y2,
                "expected_AND": a & b,
            })

    # Chain B: OR(a, b) = NOR(NOR(a, b), NOR(a, b)) — identical geometry, reprogrammed by Kelvin field alone
    chain_or = []
    for a in (0, 1):
        for b in (0, 1):
            j1 = solver.run_case((a * dP, b * dP, 0.0), kelvin_shift_Pa=bias_nor, max_steps=max_steps)
            y1 = int(j1["p_node_center_Pa"] < P_c)
            p_rest = y1 * dP
            j2 = solver.run_case((p_rest, p_rest, 0.0), kelvin_shift_Pa=bias_nor, max_steps=max_steps)
            y2 = int(j2["p_node_center_Pa"] < P_c)
            assert y2 == (a | b), f"{label} OR chain failed at ({a},{b})"
            chain_or.append({
                "a": a, "b": b,
                "j1_p_over_dP": j1["p_node_center_Pa"] / dP,
                "j1_bit_NOR": y1,
                "restored_P_Pa": p_rest,
                "j2_p_over_dP": j2["p_node_center_Pa"] / dP,
                "j2_bit_OR": y2,
                "expected_OR": a | b,
            })

    # Chain C: 3-input cascade NOR(NAND(a, b), c) across all 8 input triples
    chain_3in = []
    for a in (0, 1):
        for b in (0, 1):
            j1 = solver.run_case((a * dP, b * dP, 0.0), kelvin_shift_Pa=0.0, max_steps=max_steps)
            y1 = int(j1["p_node_center_Pa"] < P_c)
            p_rest = y1 * dP
            for c_in in (0, 1):
                j2 = solver.run_case((p_rest, c_in * dP, 0.0), kelvin_shift_Pa=bias_nor, max_steps=max_steps)
                y2 = int(j2["p_node_center_Pa"] < P_c)
                expected = int((y1 == 0) and (c_in == 0))  # (a & b) & (~c_in)
                assert y2 == expected, f"{label} 3-input chain failed at ({a},{b},{c_in})"
                chain_3in.append({
                    "a": a, "b": b, "c": c_in,
                    "j1_p_over_dP": j1["p_node_center_Pa"] / dP,
                    "y1_NAND": y1,
                    "j2_p_over_dP": j2["p_node_center_Pa"] / dP,
                    "y2_out": y2,
                    "expected": expected,
                })

    return {
        "label": label,
        "dim": solver.dim,
        "cells_per_d": solver.mesh["cells_per_d"],
        "chain_A_AND": chain_and,
        "chain_B_OR": chain_or,
        "chain_C_NOR_of_NAND": chain_3in,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aquarius Theorem A10 & A6 2D/3D GPU LBM Triodos Simulator")
    parser.add_argument("--profile", choices=["local", "colab"], default="local",
                        help="'local' for fast CPU verification; 'colab' for high-res L4/A100 GPU run")
    parser.add_argument("--n2d", type=int, default=None, help="Override 2D cells per channel width d")
    parser.add_argument("--n3d", type=int, default=None, help="Override 3D cells per channel diameter d")
    parser.add_argument("--max-steps-2d", type=int, default=None)
    parser.add_argument("--max-steps-3d", type=int, default=None)
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    phys = TriodosPhysics()
    if args.profile == "colab":
        n2d = args.n2d or 24
        n3d = args.n3d or 16
        steps_2d = args.max_steps_2d or 16000
        steps_3d = args.max_steps_3d or 12000
    else:
        n2d = args.n2d or 12
        n3d = args.n3d or 8
        steps_2d = args.max_steps_2d or 6000
        steps_3d = args.max_steps_3d or 4000

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent / "data" / f"triodos_lbm_{args.profile}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== Aquarius Theorem A10/A6 Fluid Computation ({args.profile} profile) ===", flush=True)
    print(f"Geometry: d={phys.channel_d_m*1e3:.1f} mm, L={phys.branch_L_m*1e3:.1f} mm, d_node={phys.node_d_m*1e3:.1f} mm", flush=True)
    print(f"Fluid: 1.5 M MnCl2 (rho={phys.rho_phys} kg/m^3, mu={phys.mu_phys*1e3:.2f} mPa*s, chi_m={phys.chi_m:.2e})", flush=True)
    print(f"Logic swing: dP={phys.dP_Pa:.3f} Pa | Theory Re_d(3D)={phys.theoretical_re_3d():.3f}, Re_d(2D)={phys.theoretical_re_2d():.3f} | B_switch={phys.B_switch_T*1e3:.2f} mT", flush=True)

    # 1. 2D Single Junction + Kelvin Bias
    mesh_2d = build_sparse_triodos_mesh(2, phys, cells_per_d=n2d)
    solver_2d = TriodosLBMSolver(mesh_2d, phys, use_gpu=True)
    print(f"\n[1/4] 2D D2Q9 Single Junction (d={n2d} cells, dx={solver_2d.dx*1e3:.3f} mm, N_fluid={solver_2d.n_fluid}, {solver_2d.backend_name})...", flush=True)
    res_2d = evaluate_single_junction(solver_2d, phys, max_steps=steps_2d, label="2D_D2Q9")
    print(f"      2D max trit err = {res_2d['max_trit_err_of_dP']*100:.3f}% dP | biased err = {res_2d['max_biased_err_of_dP']*100:.3f}% dP | A6 vel diff = {res_2d['max_a6_velocity_rel_diff']:.2e}", flush=True)

    # 2. 2D Two-Junction Restored Gate Chains
    print(f"[2/4] 2D D2Q9 Two-Junction Restored Gate Chains (AND, OR, 3-input NOR-of-NAND)...", flush=True)
    chains_2d = evaluate_two_junction_chains(solver_2d, phys, max_steps=steps_2d, label="2D_D2Q9_chains")
    print("      2D Gate Chains PASS (AND 4/4, OR 4/4, 3-input cascade 8/8).", flush=True)

    # 3. 3D Single Junction + Kelvin Bias
    mesh_3d = build_sparse_triodos_mesh(3, phys, cells_per_d=n3d)
    solver_3d = TriodosLBMSolver(mesh_3d, phys, use_gpu=True)
    print(f"[3/4] 3D D3Q19 Single Junction (d={n3d} cells, dx={solver_3d.dx*1e3:.3f} mm, N_fluid={solver_3d.n_fluid}, {solver_3d.backend_name})...", flush=True)
    res_3d = evaluate_single_junction(solver_3d, phys, max_steps=steps_3d, label="3D_D3Q19")
    print(f"      3D max trit err = {res_3d['max_trit_err_of_dP']*100:.3f}% dP | biased err = {res_3d['max_biased_err_of_dP']*100:.3f}% dP | A6 vel diff = {res_3d['max_a6_velocity_rel_diff']:.2e}", flush=True)

    # 4. 3D Two-Junction Restored Gate Chains
    print(f"[4/4] 3D D3Q19 Two-Junction Restored Gate Chains (AND, OR, 3-input NOR-of-NAND)...", flush=True)
    chains_3d = evaluate_two_junction_chains(solver_3d, phys, max_steps=steps_3d, label="3D_D3Q19_chains")
    print("      3D Gate Chains PASS (AND 4/4, OR 4/4, 3-input cascade 8/8).", flush=True)

    payload = {
        "profile": args.profile,
        "physics": asdict(phys),
        "single_junction_2d": res_2d,
        "chains_2d": chains_2d,
        "single_junction_3d": res_3d,
        "chains_3d": chains_3d,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nPASS: Saved complete simulation results to {out_path}")

    # Print summary tables
    for res in (res_2d, res_3d):
        print(f"\n--- {res['label']} Single Junction Measured Node Pressures ---")
        print(f"{'(a,b)':>6s} | {'Unbiased P/dP':>14s} {'Theory':>8s} {'NAND':>5s} | {'Biased P/dP':>14s} {'Theory':>8s} {'NOR':>4s}")
        for u_r, b_r in zip(res["unbiased_NAND"], res["biased_NOR"]):
            print(
                f" ({u_r['a']},{u_r['b']}) | {u_r['p_measured_over_dP']:14.6f} {u_r['trit']/3.0:8.4f} {u_r['detector_bit']:5d} | "
                f"{b_r['p_measured_over_dP']:14.6f} {(b_r['trit']+1)/3.0:8.4f} {b_r['detector_bit']:4d}"
            )


if __name__ == "__main__":
    main()
