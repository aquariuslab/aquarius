#!/usr/bin/env python3
"""
Kaggle Dual-T4 GPU Job 1: Fine-Profile 2D (D2Q9) & 3D (D3Q19) Theorem A10/A6 Triodos
Fluid Logic Computation & Two-Junction Restored Gate Chains.

Self-contained entry point: `cd jobs/triodos_3d_fine && python3 run.py`.
Runs 2D (d=24 cells, dx=0.083 mm) on cuda:0 and 3D (d=16 cells, dx=0.125 mm, ~51k fluid nodes)
on cuda:1 in parallel in FP64 TRT-LBM with exact Bouzidi curved walls, Guo-Zheng-Shi pressure BCs,
and live Theorem A6 Kelvin body forcing.
Writes output to ./triodos_3d_fine_results.json (fetched to kaggle-output/).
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


@dataclass(frozen=True)
class TriodosPhysics:
    channel_d_m: float = 2.0e-3       # Prototype channel diameter d = 2.0 mm
    branch_L_m: float = 11.0e-3       # Prototype branch length L = 11.0 mm
    node_d_m: float = 3.0e-3          # Central triodos node diameter = 3.0 mm
    rho_phys: float = 1152.0          # 1.5 M MnCl2 density (kg/m^3)
    mu_phys: float = 1.65e-3          # 1.5 M MnCl2 dynamic viscosity (Pa*s)
    chi_m: float = 2.74e-4            # Volumetric paramagnetic susceptibility (SI)
    mu_0: float = 4.0 * math.pi * 1e-7
    dP_Pa: float = 0.05               # Low-Re linear logic swing (Re_d < 1 in 2D and 3D)
    sigma_B_m: float = 2.0e-3         # Kelvin coil Gaussian width (16 cells in 3D, L/sigma=5.5)
    tau_plus: float = 0.80            # nu_lat = 0.10

    @property
    def nu_phys(self) -> float:
        return self.mu_phys / self.rho_phys

    @property
    def nu_lat(self) -> float:
        return (self.tau_plus - 0.5) / 3.0

    @property
    def tau_minus(self) -> float:
        return 0.5 + (3.0 / 16.0) / (self.tau_plus - 0.5)

    @property
    def B_switch_T(self) -> float:
        return math.sqrt(2.0 * self.mu_0 * (self.dP_Pa / 3.0) / self.chi_m)


def get_lattice(dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dim == 2:
        c = np.array([
            [0, 0],
            [1, 0], [0, 1], [-1, 0], [0, -1],
            [1, 1], [-1, 1], [-1, -1], [1, -1],
        ], dtype=np.int64)
        w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36], dtype=np.float64)
        opp = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
        return c, w, opp
    c = np.array([
        [0, 0, 0],
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
        [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
        [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
    ], dtype=np.int64)
    w = np.array([
        1/3,
        1/18, 1/18, 1/18, 1/18, 1/18, 1/18,
        1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36, 1/36,
    ], dtype=np.float64)
    opp = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], dtype=np.int64)
    return c, w, opp


def triodos_sdf(pts: np.ndarray, R_chan: float, R_node: float, L_branch: float) -> np.ndarray:
    dim = pts.shape[1]
    x, y = pts[:, 0], pts[:, 1]
    z = pts[:, 2] if dim == 3 else np.zeros_like(x)
    sdf = np.sqrt(x * x + y * y + z * z) - R_node
    for ang_deg in (0.0, 120.0, 240.0):
        ang = math.radians(ang_deg)
        ex, ey = math.cos(ang), math.sin(ang)
        s = x * ex + y * ey
        sc = np.clip(s, 0.0, L_branch)
        perp = np.sqrt((x - sc * ex) ** 2 + (y - sc * ey) ** 2 + z * z)
        sdf = np.minimum(sdf, np.maximum(perp - R_chan, s - L_branch))
    return sdf


def build_sparse_mesh(dim: int, phys: TriodosPhysics, cells_per_d: int) -> Dict[str, object]:
    dx = phys.channel_d_m / cells_per_d
    R_chan = 0.5 * phys.channel_d_m
    R_node = 0.5 * phys.node_d_m
    L_b = phys.branch_L_m
    pad = 2.0 * dx
    x_min = -0.5 * L_b - R_chan - pad
    x_max = L_b + pad
    y_max = (math.sqrt(3.0) / 2.0) * L_b + R_chan + pad
    nx = int(math.ceil((x_max - x_min) / dx)) + 1
    ny = int(math.ceil((2.0 * y_max) / dx)) + 1
    xs = (np.arange(nx) - round(-x_min / dx)) * dx
    ys = (np.arange(ny) - (ny // 2)) * dx

    if dim == 2:
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        pts_all = np.stack([gx.ravel(), gy.ravel()], axis=1)
        shape = (nx, ny)
    else:
        nz = 2 * int(math.ceil((R_node + pad) / dx)) + 1
        zs = (np.arange(nz) - (nz // 2)) * dx
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts_all = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        shape = (nx, ny, nz)

    sdf_all = triodos_sdf(pts_all, R_chan, R_node, L_b)
    fluid_flat = np.flatnonzero(sdf_all < 0.0)
    n_fluid = int(fluid_flat.size)
    coords = pts_all[fluid_flat]

    g2f = np.full(pts_all.shape[0], -1, dtype=np.int64)
    g2f[fluid_flat] = np.arange(n_fluid, dtype=np.int64)
    gmap = g2f.reshape(shape)
    f_ijk = np.array(np.unravel_index(fluid_flat, shape), dtype=np.int64).T

    branch_dirs = np.array([
        [math.cos(math.radians(a)), math.sin(math.radians(a))] + ([0.0] if dim == 3 else [])
        for a in (0.0, 120.0, 240.0)
    ], dtype=np.float64)

    port_id = np.full(n_fluid, -1, dtype=np.int64)
    port_nodes, port_int_nbr = [], []
    for k in range(3):
        e_k = branch_dirs[k]
        s_k = coords @ e_k
        perp_k = np.linalg.norm(coords - np.outer(s_k, e_k), axis=1)
        idx_k = np.flatnonzero((s_k >= L_b - 1.25 * dx) & (perp_k < R_chan))
        port_id[idx_k] = k
        port_nodes.append(idx_k)

        int_pts = coords[idx_k] - 1.5 * dx * e_k[None, :]
        ijk_int = np.empty_like(f_ijk[idx_k])
        ijk_int[:, 0] = np.clip(np.round((int_pts[:, 0] - xs[0]) / dx).astype(np.int64), 0, shape[0] - 1)
        ijk_int[:, 1] = np.clip(np.round((int_pts[:, 1] - ys[0]) / dx).astype(np.int64), 0, shape[1] - 1)
        if dim == 3:
            ijk_int[:, 2] = np.clip(np.round((int_pts[:, 2] - zs[0]) / dx).astype(np.int64), 0, shape[2] - 1)
            nbr_ids = gmap[ijk_int[:, 0], ijk_int[:, 1], ijk_int[:, 2]]
        else:
            nbr_ids = gmap[ijk_int[:, 0], ijk_int[:, 1]]
        bad = (nbr_ids < 0) | (port_id[np.maximum(nbr_ids, 0)] >= 0)
        if np.any(bad):
            for bi in np.flatnonzero(bad):
                p_cur = coords[idx_k[bi]]
                perp_vec = p_cur - float(p_cur @ e_k) * e_k
                p_try = (L_b - 2.2 * dx) * e_k + 0.7 * perp_vec
                ix = int(np.clip(round((p_try[0] - xs[0]) / dx), 0, shape[0] - 1))
                iy = int(np.clip(round((p_try[1] - ys[0]) / dx), 0, shape[1] - 1))
                if dim == 3:
                    iz = int(np.clip(round((p_try[2] - zs[0]) / dx), 0, shape[2] - 1))
                    nbr_ids[bi] = gmap[ix, iy, iz]
                else:
                    nbr_ids[bi] = gmap[ix, iy]
        assert np.all(nbr_ids >= 0)
        port_int_nbr.append(nbr_ids)

    node_probe_idx = np.flatnonzero(np.linalg.norm(coords, axis=1) <= 0.65 * R_node)
    branch_flux_idx = []
    for k in range(3):
        e_k = branch_dirs[k]
        s_k = coords @ e_k
        perp_k = np.linalg.norm(coords - np.outer(s_k, e_k), axis=1)
        branch_flux_idx.append(np.flatnonzero((np.abs(s_k - 0.55 * L_b) <= 0.6 * dx) & (perp_k < R_chan)))

    c_lat, w_lat, opp_lat = get_lattice(dim)
    Q = c_lat.shape[0]
    src_idx = np.full((n_fluid, Q), -1, dtype=np.int64)
    for i in range(Q):
        nb = f_ijk - c_lat[i][None, :]
        ok = np.ones(n_fluid, dtype=bool)
        for d_ax in range(dim):
            ok &= (nb[:, d_ax] >= 0) & (nb[:, d_ax] < shape[d_ax])
        v = np.flatnonzero(ok)
        src_idx[v, i] = gmap[nb[v, 0], nb[v, 1]] if dim == 2 else gmap[nb[v, 0], nb[v, 1], nb[v, 2]]

    w_n, w_in, w_out, w_bk, w_q = [], [], [], [], []
    is_non_port = port_id < 0
    for i in range(1, Q):
        j = int(opp_lat[i])
        miss = np.flatnonzero((src_idx[:, i] < 0) & is_non_port)
        if miss.size == 0:
            continue
        x_f = coords[miss]
        step_v = (c_lat[j].astype(np.float64) * dx)[None, :]
        lo, hi = np.zeros(miss.size), np.ones(miss.size)
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            ins = triodos_sdf(x_f + mid[:, None] * step_v, R_chan, R_node, L_b) < 0.0
            lo = np.where(ins, mid, lo)
            hi = np.where(ins, hi, mid)
        qv = np.clip(0.5 * (lo + hi), 1e-3, 1.0)
        bk_ijk = f_ijk[miss] + c_lat[i][None, :]
        ok_b = np.ones(miss.size, dtype=bool)
        for d_ax in range(dim):
            ok_b &= (bk_ijk[:, d_ax] >= 0) & (bk_ijk[:, d_ax] < shape[d_ax])
        bk_id = np.full(miss.size, -1, dtype=np.int64)
        vb = np.flatnonzero(ok_b)
        bk_id[vb] = gmap[bk_ijk[vb, 0], bk_ijk[vb, 1]] if dim == 2 else gmap[bk_ijk[vb, 0], bk_ijk[vb, 1], bk_ijk[vb, 2]]
        no_bk = bk_id < 0
        qv = np.where(no_bk, 0.5, qv)
        bk_id = np.where(no_bk, miss, bk_id)
        w_n.append(miss); w_in.append(np.full(miss.size, i, dtype=np.int64))
        w_out.append(np.full(miss.size, j, dtype=np.int64)); w_bk.append(bk_id); w_q.append(qv)

    safe_src = np.where(src_idx >= 0, src_idx, np.arange(n_fluid, dtype=np.int64)[:, None])
    return {
        "dim": dim, "dx": dx, "cells_per_d": cells_per_d, "n_fluid": n_fluid,
        "coords": coords, "c_lat": c_lat, "w_lat": w_lat, "opp_lat": opp_lat,
        "safe_src": safe_src,
        "wall_node": np.concatenate(w_n), "wall_dir_in": np.concatenate(w_in),
        "wall_dir_out": np.concatenate(w_out), "wall_back_node": np.concatenate(w_bk),
        "wall_q": np.concatenate(w_q),
        "port_nodes": port_nodes, "port_int_nbr": port_int_nbr,
        "node_probe_idx": node_probe_idx, "branch_flux_idx": branch_flux_idx, "branch_dirs": branch_dirs,
    }


class TorchTriodosLBM:
    def __init__(self, mesh: Dict[str, object], phys: TriodosPhysics, device: torch.device):
        self.mesh = mesh
        self.phys = phys
        self.device = device
        self.dim = int(mesh["dim"])
        self.dx = float(mesh["dx"])
        self.dt = phys.nu_lat * (self.dx ** 2) / phys.nu_phys
        self.n_fluid = int(mesh["n_fluid"])
        self.Q = int(mesh["c_lat"].shape[0])
        self.u_scale = self.dx / self.dt
        self.p_scale = phys.rho_phys * (self.u_scale ** 2)
        self.f_scale = phys.rho_phys * (self.dx / (self.dt ** 2))

        self.c = torch.tensor(mesh["c_lat"], dtype=torch.float64, device=device)
        self.w = torch.tensor(mesh["w_lat"], dtype=torch.float64, device=device)
        self.opp = torch.tensor(mesh["opp_lat"], dtype=torch.long, device=device)
        self.safe_src = torch.tensor(mesh["safe_src"], dtype=torch.long, device=device)

        wq = mesh["wall_q"]
        lo = wq < 0.5
        hi = ~lo
        self.w_lo_n = torch.tensor(mesh["wall_node"][lo], dtype=torch.long, device=device)
        self.w_lo_in = torch.tensor(mesh["wall_dir_in"][lo], dtype=torch.long, device=device)
        self.w_lo_out = torch.tensor(mesh["wall_dir_out"][lo], dtype=torch.long, device=device)
        self.w_lo_bk = torch.tensor(mesh["wall_back_node"][lo], dtype=torch.long, device=device)
        self.w_lo_2q = torch.tensor(2.0 * wq[lo], dtype=torch.float64, device=device)

        self.w_hi_n = torch.tensor(mesh["wall_node"][hi], dtype=torch.long, device=device)
        self.w_hi_in = torch.tensor(mesh["wall_dir_in"][hi], dtype=torch.long, device=device)
        self.w_hi_out = torch.tensor(mesh["wall_dir_out"][hi], dtype=torch.long, device=device)
        self.w_hi_inv2q = torch.tensor(1.0 / (2.0 * wq[hi]), dtype=torch.float64, device=device)

        self.port_nodes = [torch.tensor(a, dtype=torch.long, device=device) for a in mesh["port_nodes"]]
        self.port_int = [torch.tensor(a, dtype=torch.long, device=device) for a in mesh["port_int_nbr"]]
        self.probe_t = torch.tensor(mesh["node_probe_idx"], dtype=torch.long, device=device)

        coords = mesh["coords"]
        sig2 = phys.sigma_B_m ** 2
        exp_r = np.exp(-0.5 * np.sum(coords ** 2, axis=1) / sig2)
        f_unit = -(coords / sig2) * exp_r[:, None]
        self.f_unit_lat = torch.tensor(f_unit / self.f_scale, dtype=torch.float64, device=device)
        self.center_idx = int(np.argmin(np.linalg.norm(coords, axis=1)))

    def _feq(self, rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        cu = torch.matmul(u, self.c.T)
        u2 = torch.sum(u * u, dim=-1, keepdim=True)
        return rho * self.w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)

    @torch.no_grad()
    def run_case(
        self,
        p_ports_Pa: Tuple[float, float, float],
        kelvin_shift_Pa: float = 0.0,
        max_steps: int = 16000,
        check_every: int = 400,
        tol: float = 1e-6,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        omega_p = 1.0 / self.phys.tau_plus
        omega_m = 1.0 / self.phys.tau_minus
        fac_p = 1.0 - 0.5 * omega_p
        fac_m = 1.0 - 0.5 * omega_m
        rho_ports = [1.0 + 3.0 * (p / self.p_scale) for p in p_ports_Pa]

        has_force = abs(kelvin_shift_Pa) > 0.0
        F_lat = self.f_unit_lat * kelvin_shift_Pa if has_force else None
        cF = torch.matmul(F_lat, self.c.T) if has_force else None

        rho0 = torch.full((self.n_fluid, 1), sum(rho_ports) / 3.0, dtype=torch.float64, device=self.device)
        u0 = torch.zeros((self.n_fluid, self.dim), dtype=torch.float64, device=self.device)
        f = self._feq(rho0, u0)
        q_ar = torch.arange(self.Q, device=self.device)

        prev_p = None
        steps_done = 0
        rel_change = 1.0
        for step in range(1, max_steps + 1):
            rho = torch.sum(f, dim=1, keepdim=True)
            mom = torch.matmul(f, self.c)
            u = (mom + 0.5 * F_lat) / rho if has_force else mom / rho

            feq = self._feq(rho, u)
            f_opp = f[:, self.opp]
            feq_opp = feq[:, self.opp]
            f_post = (
                f
                - omega_p * 0.5 * ((f + f_opp) - (feq + feq_opp))
                - omega_m * 0.5 * ((f - f_opp) - (feq - feq_opp))
            )
            if has_force:
                cu = torch.matmul(u, self.c.T)
                uF = torch.sum(u * F_lat, dim=1, keepdim=True)
                G = self.w * (3.0 * cF + 9.0 * cu * cF - 3.0 * uF)
                G_opp = G[:, self.opp]
                f_post = f_post + fac_p * 0.5 * (G + G_opp) + fac_m * 0.5 * (G - G_opp)

            f_next = f_post[self.safe_src, q_ar]
            if self.w_lo_n.numel() > 0:
                f_next[self.w_lo_n, self.w_lo_in] = (
                    self.w_lo_2q * f_post[self.w_lo_n, self.w_lo_out]
                    + (1.0 - self.w_lo_2q) * f_post[self.w_lo_bk, self.w_lo_out]
                )
            if self.w_hi_n.numel() > 0:
                f_next[self.w_hi_n, self.w_hi_in] = (
                    self.w_hi_inv2q * f_post[self.w_hi_n, self.w_hi_out]
                    + (1.0 - self.w_hi_inv2q) * f_post[self.w_hi_n, self.w_hi_in]
                )

            for k in range(3):
                pn, pi = self.port_nodes[k], self.port_int[k]
                f_int = f_next[pi]
                rho_int = torch.sum(f_int, dim=1, keepdim=True)
                u_int = torch.matmul(f_int, self.c) / rho_int
                rho_b = torch.full_like(rho_int, rho_ports[k])
                f_next[pn] = self._feq(rho_b, u_int) + (f_int - self._feq(rho_int, u_int))

            f = f_next
            steps_done = step
            if step % check_every == 0:
                p_cur = float(torch.mean((torch.sum(f[self.probe_t], dim=1) - 1.0) / 3.0).item()) * self.p_scale
                if prev_p is not None:
                    rel_change = abs(p_cur - prev_p) / self.phys.dP_Pa
                    if rel_change < tol:
                        break
                prev_p = p_cur

        rho_f = torch.sum(f, dim=1, keepdim=True)
        mom_f = torch.matmul(f, self.c)
        u_f = ((mom_f + 0.5 * F_lat) / rho_f if has_force else mom_f / rho_f).cpu().numpy()
        rho_np = rho_f.squeeze(1).cpu().numpy()

        p_field = ((rho_np - 1.0) / 3.0) * self.p_scale
        u_field = u_f * self.u_scale
        u_max = float(np.max(np.linalg.norm(u_field, axis=1)))
        p_center = float(p_field[self.center_idx])
        p_mean = float(np.mean(p_field[self.mesh["node_probe_idx"]]))

        q_b = []
        for k in range(3):
            b_idx = self.mesh["branch_flux_idx"][k]
            e_k = self.mesh["branch_dirs"][k]
            q_b.append(float(np.sum(-(u_field[b_idx] @ e_k)) * (self.dx ** self.dim) / (1.2 * self.dx)))
        q_scale = max(max(abs(q) for q in q_b), 1e-30)

        return {
            "p_node_center_Pa": p_center,
            "p_node_mean_Pa": p_mean,
            "Re_d_max": u_max * self.phys.channel_d_m / self.phys.nu_phys,
            "mass_balance_rel_err": abs(sum(q_b)) / q_scale,
            "steps": steps_done,
            "rel_change": rel_change,
            "elapsed_s": time.perf_counter() - t0,
            "u_rms": float(np.sqrt(np.mean(np.sum(u_field ** 2, axis=1)))),
            "_u_field": u_field,
        }


def run_dim_suite(dim: int, cells_per_d: int, max_steps: int, phys: TriodosPhysics, gpu_id: int) -> Dict[str, object]:
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    mesh = build_sparse_mesh(dim, phys, cells_per_d=cells_per_d)
    solver = TorchTriodosLBM(mesh, phys, dev)
    dev_name = torch.cuda.get_device_name(gpu_id) if torch.cuda.is_available() else "cpu"
    print(f"[{dim}D on {dev} ({dev_name})] d={cells_per_d} cells, dx={solver.dx*1e3:.4f} mm, N_fluid={solver.n_fluid}", flush=True)

    dP = phys.dP_Pa
    P_c = 0.5 * dP
    bias_nor = dP / 3.0

    # Single junction: unbiased (NAND) and live A6 Kelvin force (NOR)
    unbiased, biased = [], []
    max_t_err, max_b_err, max_v_diff = 0.0, 0.0, 0.0
    for a in (0, 1):
        for b in (0, 1):
            r_n = solver.run_case((a * dP, b * dP, 0.0), 0.0, max_steps=max_steps)
            r_b = solver.run_case((a * dP, b * dP, 0.0), bias_nor, max_steps=max_steps)
            v_diff = float(np.sqrt(np.mean(np.sum((r_b["_u_field"] - r_n["_u_field"]) ** 2, axis=1))) / max(r_n["u_rms"], 1e-12))
            if (a, b) != (0, 0):
                max_v_diff = max(max_v_diff, v_diff)
            e_n = abs(r_n["p_node_center_Pa"] / dP - (a + b) / 3.0)
            e_b = abs(r_b["p_node_center_Pa"] / dP - (a + b + 1) / 3.0)
            max_t_err = max(max_t_err, e_n)
            max_b_err = max(max_b_err, e_b)
            bit_n = int(r_n["p_node_center_Pa"] < P_c)
            bit_b = int(r_b["p_node_center_Pa"] < P_c)
            assert bit_n == (1 - a * b) and bit_b == ((1 - a) * (1 - b))
            unbiased.append({
                "a": a, "b": b, "trit": a + b,
                "p_over_dP": r_n["p_node_center_Pa"] / dP,
                "err_of_dP": e_n, "bit_NAND": bit_n,
                "Re_d_max": r_n["Re_d_max"], "mass_err": r_n["mass_balance_rel_err"],
                "steps": r_n["steps"], "elapsed_s": r_n["elapsed_s"],
            })
            biased.append({
                "a": a, "b": b, "trit": a + b,
                "p_over_dP": r_b["p_node_center_Pa"] / dP,
                "err_of_dP": e_b, "bit_NOR": bit_b,
                "a6_vel_rel_diff": v_diff, "steps": r_b["steps"], "elapsed_s": r_b["elapsed_s"],
            })

    # Two-junction restored gate chains: AND, OR, and 3-input NOR(NAND(a,b), c)
    chain_and, chain_or, chain_3in = [], [], []
    for a in (0, 1):
        for b in (0, 1):
            j1 = solver.run_case((a * dP, b * dP, 0.0), 0.0, max_steps=max_steps)
            y1 = int(j1["p_node_center_Pa"] < P_c)
            j2 = solver.run_case((y1 * dP, y1 * dP, 0.0), 0.0, max_steps=max_steps)
            y2 = int(j2["p_node_center_Pa"] < P_c)
            assert y2 == (a & b)
            chain_and.append({"a": a, "b": b, "j1_p_over_dP": j1["p_node_center_Pa"] / dP, "y1": y1, "j2_p_over_dP": j2["p_node_center_Pa"] / dP, "y2_AND": y2})

            j1o = solver.run_case((a * dP, b * dP, 0.0), bias_nor, max_steps=max_steps)
            y1o = int(j1o["p_node_center_Pa"] < P_c)
            j2o = solver.run_case((y1o * dP, y1o * dP, 0.0), bias_nor, max_steps=max_steps)
            y2o = int(j2o["p_node_center_Pa"] < P_c)
            assert y2o == (a | b)
            chain_or.append({"a": a, "b": b, "j1_p_over_dP": j1o["p_node_center_Pa"] / dP, "y1": y1o, "j2_p_over_dP": j2o["p_node_center_Pa"] / dP, "y2_OR": y2o})

            for c_in in (0, 1):
                j2c = solver.run_case((y1 * dP, c_in * dP, 0.0), bias_nor, max_steps=max_steps)
                y2c = int(j2c["p_node_center_Pa"] < P_c)
                assert y2c == int((y1 == 0) and (c_in == 0))
                chain_3in.append({"a": a, "b": b, "c": c_in, "y1_NAND": y1, "j2_p_over_dP": j2c["p_node_center_Pa"] / dP, "y2_out": y2c})

    print(f"[{dim}D DONE] max_trit_err={max_t_err*100:.3f}% | max_biased_err={max_b_err*100:.3f}% | A6_vel_diff={max_v_diff:.2e}", flush=True)
    return {
        "dim": dim, "cells_per_d": cells_per_d, "dx_mm": solver.dx * 1e3, "n_fluid": solver.n_fluid,
        "device": f"{dev} ({dev_name})", "max_trit_err_of_dP": max_t_err,
        "max_biased_err_of_dP": max_b_err, "max_a6_vel_rel_diff": max_v_diff,
        "unbiased_NAND": unbiased, "biased_NOR": biased,
        "chain_A_AND": chain_and, "chain_B_OR": chain_or, "chain_C_NOR_of_NAND": chain_3in,
    }


def main() -> None:
    t_start = time.perf_counter()
    n_gpus = torch.cuda.device_count()
    print(f"Kaggle GPU Job 1: triodos_3d_fine | CUDA GPUs available: {n_gpus}", flush=True)
    phys = TriodosPhysics()
    g0 = 0
    g1 = 1 if n_gpus >= 2 else 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        f2 = pool.submit(run_dim_suite, 2, 24, 18000, phys, g0)
        f3 = pool.submit(run_dim_suite, 3, 16, 14000, phys, g1)
        res_2d = f2.result()
        res_3d = f3.result()

    payload = {
        "job": "triodos_3d_fine",
        "total_elapsed_s": time.perf_counter() - t_start,
        "physics": asdict(phys),
        "result_2d_fine": res_2d,
        "result_3d_fine": res_3d,
    }
    Path("triodos_3d_fine_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"PASS: Wrote triodos_3d_fine_results.json in {payload['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
