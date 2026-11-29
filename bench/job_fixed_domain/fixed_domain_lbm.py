#!/usr/bin/env python3
"""
Fixed-Cost Dense 3D D3Q19 TRT-LBM Domain packing K independent Theorem A10 triodos
junctions inside ONE fixed (nx, ny, nz) lattice at fixed resolution dx and fixed step count.

Every density K executes the exact same dense (19, nx, ny, nz) TRT collision and pull
streaming across all nx * ny * nz nodes for the exact same T_steps, holding GPU simulation
cost constant while shrinking channels and nodes to pack K junctions into the fixed box.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import numpy as np
import triodos_lbm as lbm

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


def build_packed_fixed_domain(
    phys: lbm.TriodosPhysics,
    grid_shape: Tuple[int, int, int],
    dx: float,
    tiling: Tuple[int, int, int],
) -> Dict[str, object]:
    """Carve K = gx * gy * gz shrunk 3D triodos junctions inside one fixed (nx, ny, nz) domain.

    Each junction sits in its (Lx/gx, Ly/gy, Lz/gz) sub-box, isotropically shrunk by
    scale = 1 / max(gx, gy, gz) relative to the K=1 reference junction (d=2mm, L=11mm, d_node=3mm).
    """
    nx, ny, nz = grid_shape
    gx, gy, gz = tiling
    K = gx * gy * gz
    shrink = float(max(gx, gy, gz))

    R_chan = (0.5 * phys.channel_d_m) / shrink
    R_node = (0.5 * phys.node_d_m) / shrink
    L_b = phys.branch_L_m / shrink
    d_cells = (phys.channel_d_m / shrink) / dx
    d_node_cells = (phys.node_d_m / shrink) / dx
    L_cells = L_b / dx

    # Physical coordinates of fixed dense grid centers
    Lx = nx * dx
    Ly = ny * dx
    Lz = nz * dx
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dx
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dx
    gxx, gyy, gzz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_all = np.stack([gxx.ravel(), gyy.ravel(), gzz.ravel()], axis=1)  # (N_tot, 3)
    n_tot = nx * ny * nz

    # Offset of junction center inside its sub-box so the asymmetric X span [-0.5*L-R, +L] is centered
    # X span of 1 junction: [-0.5*L_b - R_chan, +L_b] -> midpoint at +0.25*L_b - 0.5*R_chan
    x_mid_off = 0.25 * L_b - 0.5 * R_chan
    sub_x = Lx / gx
    sub_y = Ly / gy
    sub_z = Lz / gz

    centers = []
    for ix in range(gx):
        cx = (ix + 0.5) * sub_x - x_mid_off
        for iy in range(gy):
            cy = (iy + 0.5) * sub_y
            for iz in range(gz):
                cz = (iz + 0.5) * sub_z
                centers.append(np.array([cx, cy, cz], dtype=np.float64))

    # Evaluate union SDF across all K junctions & track owner junction id for each fluid voxel
    sdf_union = np.full(n_tot, 1e9, dtype=np.float64)
    owner = np.full(n_tot, -1, dtype=np.int32)
    overlap_voxels = 0

    for jid, ctr in enumerate(centers):
        # Bounding slice in i,j,k for fast exact evaluation
        pad = R_node + L_b + 3.0 * dx
        i0 = max(0, int(math.floor((ctr[0] - pad) / dx)))
        i1 = min(nx, int(math.ceil((ctr[0] + pad) / dx)) + 1)
        j0 = max(0, int(math.floor((ctr[1] - pad) / dx)))
        j1 = min(ny, int(math.ceil((ctr[1] + pad) / dx)) + 1)
        k0 = max(0, int(math.floor((ctr[2] - (R_node + 3.0 * dx)) / dx)))
        k1 = min(nz, int(math.ceil((ctr[2] + (R_node + 3.0 * dx)) / dx)) + 1)

        sx, sy, sz = np.meshgrid(xs[i0:i1], ys[j0:j1], zs[k0:k1], indexing="ij")
        sub_pts = np.stack([sx.ravel() - ctr[0], sy.ravel() - ctr[1], sz.ravel() - ctr[2]], axis=1)
        sub_sdf = lbm.triodos_sdf(sub_pts, R_chan, R_node, L_b)

        ii, jj, kk = np.meshgrid(
            np.arange(i0, i1, dtype=np.int64),
            np.arange(j0, j1, dtype=np.int64),
            np.arange(k0, k1, dtype=np.int64),
            indexing="ij",
        )
        flat_ids = (ii.ravel() * ny + jj.ravel()) * nz + kk.ravel()

        inside_new = sub_sdf < 0.0
        already_fluid = sdf_union[flat_ids] < 0.0
        overlap_voxels += int(np.sum(inside_new & already_fluid))

        better = sub_sdf < sdf_union[flat_ids]
        upd = flat_ids[better]
        sdf_union[upd] = sub_sdf[better]
        owner[upd] = np.where(sub_sdf[better] < 0.0, jid, owner[upd])

    fluid_mask = sdf_union < 0.0
    solid_mask = ~fluid_mask
    n_fluid = int(np.sum(fluid_mask))
    fluid_grid = fluid_mask.reshape(grid_shape)

    # Identify ports (3 per junction) and center probe node for each of the K junctions
    branch_dirs = np.array([
        [math.cos(math.radians(a)), math.sin(math.radians(a)), 0.0]
        for a in (0.0, 120.0, 240.0)
    ], dtype=np.float64)

    # Global port tables grouped by port index k in {0, 1, 2} (port 0 = input a, port 1 = input b, port 2 = ref 0)
    port_nodes_all: List[List[int]] = [[], [], []]
    port_int_all: List[List[int]] = [[], [], []]
    is_port_flat = np.zeros(n_tot, dtype=bool)

    center_flat_idx = np.full(K, -1, dtype=np.int64)
    junction_fluid_counts = np.zeros(K, dtype=np.int64)
    junction_port_counts = np.zeros((K, 3), dtype=np.int64)
    port_lookup_failures = 0

    for jid, ctr in enumerate(centers):
        j_vox = np.flatnonzero(owner == jid)
        junction_fluid_counts[jid] = j_vox.size
        if j_vox.size == 0:
            continue
        rel = pts_all[j_vox] - ctr[None, :]
        r_norm = np.linalg.norm(rel, axis=1)
        # Center probe voxel: closest fluid voxel to junction center (must be inside R_node)
        best_local = int(np.argmin(r_norm))
        if r_norm[best_local] <= max(R_node, dx):
            center_flat_idx[jid] = int(j_vox[best_local])

        # Ports: thin layer of thickness min(1.25*dx, 0.25*L_b) at s_k >= L_b - port_thick
        port_thick = min(1.25 * dx, max(0.75 * dx, 0.25 * L_b))
        for k in range(3):
            e_k = branch_dirs[k]
            s_k = rel @ e_k
            perp_k = np.linalg.norm(rel - np.outer(s_k, e_k), axis=1)
            mask_k = (s_k >= L_b - port_thick) & (perp_k < R_chan)
            p_vox = j_vox[mask_k]
            junction_port_counts[jid, k] = p_vox.size
            if p_vox.size == 0:
                port_lookup_failures += 1
                continue
            is_port_flat[p_vox] = True
            for pv in p_vox:
                p_cur = pts_all[pv] - ctr
                # Find nearest non-port interior fluid voxel along -e_k
                found_nbr = -1
                for step_mult in (1.5, 2.0, 1.0, 2.5):
                    p_try = p_cur - step_mult * dx * e_k
                    p_abs = p_try + ctr
                    ix = int(np.clip(round(p_abs[0] / dx - 0.5), 0, nx - 1))
                    iy = int(np.clip(round(p_abs[1] / dx - 0.5), 0, ny - 1))
                    iz = int(np.clip(round(p_abs[2] / dx - 0.5), 0, nz - 1))
                    cand = (ix * ny + iy) * nz + iz
                    if fluid_mask[cand] and not is_port_flat[cand]:
                        found_nbr = cand
                        break
                if found_nbr < 0:
                    # Fallback: pull toward branch centerline at s = L_b - 2.2*dx
                    s_cur = float(p_cur @ e_k)
                    perp_v = p_cur - s_cur * e_k
                    p_abs = ctr + (L_b - min(2.2 * dx, 0.4 * L_b)) * e_k + 0.5 * perp_v
                    ix = int(np.clip(round(p_abs[0] / dx - 0.5), 0, nx - 1))
                    iy = int(np.clip(round(p_abs[1] / dx - 0.5), 0, ny - 1))
                    iz = int(np.clip(round(p_abs[2] / dx - 0.5), 0, nz - 1))
                    cand = (ix * ny + iy) * nz + iz
                    if fluid_mask[cand]:
                        found_nbr = cand
                if found_nbr < 0:
                    found_nbr = int(pv)
                    port_lookup_failures += 1
                port_nodes_all[k].append(int(pv))
                port_int_all[k].append(int(found_nbr))

    # Build Bouzidi curved wall links on all non-port fluid voxels adjacent to solid
    c_lat, w_lat, opp_lat = lbm.get_lattice(3)
    Q = 19
    fluid_flat = np.flatnonzero(fluid_mask & (~is_port_flat))
    f_ijk = np.array(np.unravel_index(fluid_flat, grid_shape), dtype=np.int64).T

    wall_node_list = []
    wall_in_list = []
    wall_out_list = []
    wall_bk_list = []
    wall_q_list = []

    for i in range(1, Q):
        j = int(opp_lat[i])
        # Pull streaming pulls from x - c_i = x + c_j; if that neighbor is solid or OOB, it's a wall link
        nbr = f_ijk - c_lat[i][None, :]
        in_b = (
            (nbr[:, 0] >= 0) & (nbr[:, 0] < nx)
            & (nbr[:, 1] >= 0) & (nbr[:, 1] < ny)
            & (nbr[:, 2] >= 0) & (nbr[:, 2] < nz)
        )
        is_sol = np.ones(fluid_flat.size, dtype=bool)
        vb = np.flatnonzero(in_b)
        is_sol[vb] = ~fluid_grid[nbr[vb, 0], nbr[vb, 1], nbr[vb, 2]]
        miss_local = np.flatnonzero(is_sol)
        if miss_local.size == 0:
            continue
        miss_flat = fluid_flat[miss_local]
        miss_owner = owner[miss_flat]
        miss_ctr = np.array([centers[o] for o in miss_owner], dtype=np.float64)
        x_f = pts_all[miss_flat] - miss_ctr
        step_vec = (c_lat[j].astype(np.float64) * dx)[None, :]

        # Bisection on owner junction SDF for exact Bouzidi wall fraction q in (0, 1]
        lo = np.zeros(miss_flat.size, dtype=np.float64)
        hi = np.ones(miss_flat.size, dtype=np.float64)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            s_mid = lbm.triodos_sdf(x_f + mid[:, None] * step_vec, R_chan, R_node, L_b)
            inside = s_mid < 0.0
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)
        q_val = np.clip(0.5 * (lo + hi), 1e-3, 1.0)

        # Back node at x_f + c_i for q < 0.5 interpolation
        bk = f_ijk[miss_local] + c_lat[i][None, :]
        bk_in = (
            (bk[:, 0] >= 0) & (bk[:, 0] < nx)
            & (bk[:, 1] >= 0) & (bk[:, 1] < ny)
            & (bk[:, 2] >= 0) & (bk[:, 2] < nz)
        )
        bk_flat = np.full(miss_flat.size, -1, dtype=np.int64)
        vbk = np.flatnonzero(bk_in)
        cand_fluid = fluid_grid[bk[vbk, 0], bk[vbk, 1], bk[vbk, 2]]
        vbk_ok = vbk[cand_fluid]
        bk_flat[vbk_ok] = (bk[vbk_ok, 0] * ny + bk[vbk_ok, 1]) * nz + bk[vbk_ok, 2]
        no_bk = bk_flat < 0
        q_val = np.where(no_bk, 0.5, q_val)
        bk_flat = np.where(no_bk, miss_flat, bk_flat)

        wall_node_list.append(miss_flat)
        wall_in_list.append(np.full(miss_flat.size, i, dtype=np.int64))
        wall_out_list.append(np.full(miss_flat.size, j, dtype=np.int64))
        wall_bk_list.append(bk_flat)
        wall_q_list.append(q_val)

    wall_node = np.concatenate(wall_node_list) if wall_node_list else np.zeros(0, dtype=np.int64)
    wall_in = np.concatenate(wall_in_list) if wall_in_list else np.zeros(0, dtype=np.int64)
    wall_out = np.concatenate(wall_out_list) if wall_out_list else np.zeros(0, dtype=np.int64)
    wall_bk = np.concatenate(wall_bk_list) if wall_bk_list else np.zeros(0, dtype=np.int64)
    wall_q = np.concatenate(wall_q_list) if wall_q_list else np.zeros(0, dtype=np.float64)

    # Check minimum solid separation between adjacent sub-boxes in X, Y, Z
    return {
        "grid_shape": grid_shape,
        "n_tot": n_tot,
        "dx": dx,
        "tiling": tiling,
        "K": K,
        "shrink": shrink,
        "d_cells": d_cells,
        "d_node_cells": d_node_cells,
        "L_cells": L_cells,
        "n_fluid": n_fluid,
        "fluid_fraction": n_fluid / float(n_tot),
        "overlap_voxels": overlap_voxels,
        "port_lookup_failures": port_lookup_failures,
        "min_junction_fluid": int(np.min(junction_fluid_counts)),
        "max_junction_fluid": int(np.max(junction_fluid_counts)),
        "min_port_voxels": int(np.min(junction_port_counts)),
        "valid_centers": int(np.sum(center_flat_idx >= 0)),
        "solid_mask": solid_mask,
        "center_flat_idx": center_flat_idx,
        "port_nodes": [np.array(p, dtype=np.int64) for p in port_nodes_all],
        "port_int": [np.array(p, dtype=np.int64) for p in port_int_all],
        "wall_node": wall_node,
        "wall_in": wall_in,
        "wall_out": wall_out,
        "wall_bk": wall_bk,
        "wall_q": wall_q,
        "c_lat": c_lat,
        "w_lat": w_lat,
        "opp_lat": opp_lat,
    }


class FixedDomainDenseLBMSolver:
    """Fixed-cost dense 3D D3Q19 TRT-LBM solver updating ALL nx*ny*nz nodes every step."""

    def __init__(self, dom: Dict[str, object], phys: lbm.TriodosPhysics, device):
        self.dom = dom
        self.phys = phys
        self.nx, self.ny, self.nz = dom["grid_shape"]
        self.n_tot = int(dom["n_tot"])
        self.dx = float(dom["dx"])
        self.dt = phys.nu_lat * (self.dx ** 2) / phys.nu_phys
        self.u_scale = self.dx / self.dt
        self.p_scale = phys.rho_phys * (self.u_scale ** 2)
        self.device = device
        self.Q = 19

        def tf(a):
            return torch.tensor(a, dtype=torch.float64, device=device)

        def ti(a):
            return torch.tensor(a, dtype=torch.long, device=device)

        self.c = tf(dom["c_lat"])            # (19, 3)
        self.c_T = self.c.T.contiguous()     # (3, 19)
        self.w = tf(dom["w_lat"])            # (19,)
        self.opp = ti(dom["opp_lat"])        # (19,)
        self.c_shifts = [tuple(int(v) for v in row) for row in dom["c_lat"]]

        # Flattened (Q, n_tot) indices for Bouzidi curved wall bounce-back
        wq = dom["wall_q"]
        m_lo = wq < 0.5
        m_hi = ~m_lo
        wn = dom["wall_node"]
        wi = dom["wall_in"]
        wo = dom["wall_out"]
        wb = dom["wall_bk"]

        self.w_lo_dst = ti(wi[m_lo] * self.n_tot + wn[m_lo])
        self.w_lo_s1 = ti(wo[m_lo] * self.n_tot + wn[m_lo])
        self.w_lo_s2 = ti(wo[m_lo] * self.n_tot + wb[m_lo])
        self.w_lo_2q = tf(2.0 * wq[m_lo])
        self.w_lo_1m2q = tf(1.0 - 2.0 * wq[m_lo])

        self.w_hi_dst = ti(wi[m_hi] * self.n_tot + wn[m_hi])
        self.w_hi_s1 = ti(wo[m_hi] * self.n_tot + wn[m_hi])
        self.w_hi_s2 = ti(wi[m_hi] * self.n_tot + wn[m_hi])
        self.w_hi_inv2q = tf(1.0 / (2.0 * wq[m_hi]))
        self.w_hi_1minv2q = tf(1.0 - 1.0 / (2.0 * wq[m_hi]))

        self.port_nodes = [ti(arr) for arr in dom["port_nodes"]]
        self.port_int = [ti(arr) for arr in dom["port_int"]]
        self.center_idx = dom["center_flat_idx"]

    def _feq_port(self, rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        # rho: (P, 1), u: (P, 3) -> (P, 19)
        cu = torch.matmul(u, self.c_T)
        u2 = torch.sum(u * u, dim=-1, keepdim=True)
        return rho * self.w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)

    def run_fixed_steps(
        self,
        p_ports_Pa: Tuple[float, float, float],
        n_steps: int = 1250,
    ) -> Dict[str, object]:
        with torch.no_grad():
            return self._run_fixed_steps_impl(p_ports_Pa, n_steps)

    def _run_fixed_steps_impl(
        self,
        p_ports_Pa: Tuple[float, float, float],
        n_steps: int = 1250,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        omega_p = 1.0 / self.phys.tau_plus
        omega_m = 1.0 / self.phys.tau_minus
        c_f = 1.0 - 0.5 * (omega_p + omega_m)
        c_fopp = 0.5 * (omega_m - omega_p)
        c_feq = 0.5 * (omega_p + omega_m)
        c_feqopp = 0.5 * (omega_p - omega_m)

        rho_ports = [1.0 + 3.0 * (p / self.p_scale) for p in p_ports_Pa]

        # Initialize strictly at zero gauge pressure (rho = 1.0, P = 0) independent of (a, b)
        # so pressure can ONLY reach {dP/3, 2 dP/3} via physical flow through open channels.
        f = torch.empty((19, self.nx, self.ny, self.nz), dtype=torch.float64, device=self.device)
        f.copy_(self.w.view(19, 1, 1, 1))
        f_next = torch.empty_like(f)

        c_x = self.c[:, 0].view(19, 1, 1, 1)
        c_y = self.c[:, 1].view(19, 1, 1, 1)
        c_z = self.c[:, 2].view(19, 1, 1, 1)
        w_view = self.w.view(19, 1, 1, 1)

        for _ in range(n_steps):
            # 1. Macroscopic rho, u across ALL nx*ny*nz nodes
            rho = torch.sum(f, dim=0)  # (nx, ny, nz)
            inv_rho = 1.0 / rho
            ux = (f[1] - f[2] + f[7] - f[8] + f[9] - f[10] + f[11] - f[12] + f[13] - f[14]).mul_(inv_rho)
            uy = (f[3] - f[4] + f[7] - f[8] - f[9] + f[10] + f[15] - f[16] + f[17] - f[18]).mul_(inv_rho)
            uz = (f[5] - f[6] + f[11] - f[12] - f[13] + f[14] + f[15] - f[16] - f[17] + f[18]).mul_(inv_rho)

            # 2. Exact D3Q19 equilibrium & TRT collision across ALL nx*ny*nz nodes
            u2 = ux * ux + uy * uy + uz * uz
            cu = c_x * ux.unsqueeze(0) + c_y * uy.unsqueeze(0) + c_z * uz.unsqueeze(0)
            feq = (1.0 + 3.0 * cu + 4.5 * (cu * cu) - 1.5 * u2.unsqueeze(0)).mul_(w_view).mul_(rho.unsqueeze(0))
            del rho, inv_rho, ux, uy, uz, u2, cu

            f_opp = f.index_select(0, self.opp)
            feq_opp = feq.index_select(0, self.opp)
            f.mul_(c_f).add_(f_opp, alpha=c_fopp).add_(feq, alpha=c_feq).add_(feq_opp, alpha=c_feqopp)
            del f_opp, feq, feq_opp

            # 3. Exact dense pull streaming across ALL nx*ny*nz nodes
            f_next[0].copy_(f[0])
            for q in range(1, 19):
                f_next[q].copy_(torch.roll(f[q], shifts=self.c_shifts[q], dims=(0, 1, 2)))

            # 4. Exact Bouzidi curved wall bounce-back on all fluid-solid links
            fp_flat = f.view(-1)
            fn_flat = f_next.view(-1)
            if self.w_lo_dst.numel() > 0:
                val_lo = fp_flat.index_select(0, self.w_lo_s1).mul_(self.w_lo_2q)
                val_lo.add_(fp_flat.index_select(0, self.w_lo_s2).mul_(self.w_lo_1m2q))
                fn_flat.index_copy_(0, self.w_lo_dst, val_lo)
                del val_lo
            if self.w_hi_dst.numel() > 0:
                val_hi = fp_flat.index_select(0, self.w_hi_s1).mul_(self.w_hi_inv2q)
                val_hi.add_(fp_flat.index_select(0, self.w_hi_s2).mul_(self.w_hi_1minv2q))
                fn_flat.index_copy_(0, self.w_hi_dst, val_hi)
                del val_hi

            # 5. Guo-Zheng-Shi pressure BCs on all 3*K ports
            fn_2d = f_next.view(19, self.n_tot)
            for k in range(3):
                pn = self.port_nodes[k]
                pi = self.port_int[k]
                if pn.numel() == 0:
                    continue
                f_int = fn_2d.index_select(1, pi).T  # (P, 19)
                rho_int = torch.sum(f_int, dim=1, keepdim=True)
                u_int = torch.matmul(f_int, self.c).div_(rho_int)
                rho_b = torch.full_like(rho_int, rho_ports[k])
                f_port = self._feq_port(rho_b, u_int).add_(f_int).sub_(self._feq_port(rho_int, u_int))
                fn_2d.index_copy_(1, pn, f_port.T.contiguous())
                del f_int, rho_int, u_int, rho_b, f_port

            f, f_next = f_next, f

        # Read final node center pressures for all K junctions
        rho_final = torch.sum(f.view(19, self.n_tot), dim=0)
        p_all_Pa = (((rho_final - 1.0) / 3.0) * self.p_scale).cpu().numpy()
        p_centers = np.full(len(self.center_idx), float("nan"), dtype=np.float64)
        for jid, cidx in enumerate(self.center_idx):
            if cidx >= 0:
                p_centers[jid] = p_all_Pa[cidx]
        del f, f_next
        return {
            "K": len(self.center_idx),
            "n_steps": n_steps,
            "p_centers_Pa": p_centers,
            "elapsed_s": time.perf_counter() - t0,
        }


if __name__ == "__main__":
    phys = lbm.TriodosPhysics()
    shape = (160, 176, 32)
    dx = 2.0e-3 / 16.0  # 0.125 mm
    for tiling in [(1, 1, 1), (2, 2, 1), (4, 4, 1), (4, 4, 4), (8, 8, 1), (8, 8, 4), (8, 8, 8), (16, 16, 1)]:
        dom = build_packed_fixed_domain(phys, shape, dx, tiling)
        print(
            f"tiling={str(tiling):>11s} K={dom['K']:>3d} d={dom['d_cells']:5.2f}c "
            f"n_fluid={dom['n_fluid']:>6d} ({dom['fluid_fraction']*100:5.2f}%) "
            f"per_j=[{dom['min_junction_fluid']:5d},{dom['max_junction_fluid']:5d}] "
            f"min_port={dom['min_port_voxels']:3d} port_fail={dom['port_lookup_failures']:3d} "
            f"overlap={dom['overlap_voxels']:4d} centers={dom['valid_centers']}/{dom['K']}"
        )
