#!/usr/bin/env python3
"""
Batched 3D D3Q19 TRT-LBM solver for N independent Theorem A10 junctions in one
vectorized GPU simulation, using geometry/mesh/physics directly from unmodified triodos_lbm.py.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import numpy as np
import torch
import triodos_lbm as lbm


class BatchedTriodosLBMSolver:
    """Runs N independent triodos A10 junctions simultaneously as shape (N, n_fluid, Q) in FP64."""

    def __init__(self, mesh: Dict[str, object], phys: lbm.TriodosPhysics, device: torch.device):
        self.mesh = mesh
        self.phys = phys
        self.dim = int(mesh["dim"])
        self.dx = float(mesh["dx"])
        self.dt = phys.nu_lat * (self.dx ** 2) / phys.nu_phys
        self.n_fluid = int(mesh["n_fluid"])
        self.Q = int(mesh["c_lat"].shape[0])
        self.device = device

        self.u_scale = self.dx / self.dt
        self.p_scale = phys.rho_phys * (self.u_scale ** 2)

        def to_f(arr: np.ndarray) -> torch.Tensor:
            return torch.tensor(arr, dtype=torch.float64, device=device)

        def to_i(arr: np.ndarray) -> torch.Tensor:
            return torch.tensor(arr, dtype=torch.long, device=device)

        self.c = to_f(mesh["c_lat"])           # (Q, dim)
        self.c_T = self.c.T.contiguous()       # (dim, Q)
        self.w = to_f(mesh["w_lat"])           # (Q,)
        self.opp = to_i(mesh["opp_lat"])       # (Q,)

        # Flattened (n_fluid * Q) pull-streaming source index for single index_select over dim=1
        safe_src = np.asarray(mesh["safe_src"], dtype=np.int64)  # (n_fluid, Q)
        q_idx = np.arange(self.Q, dtype=np.int64)[None, :]
        flat_src = (safe_src * self.Q + q_idx).reshape(-1)
        self.flat_src = to_i(flat_src)         # (n_fluid * Q,)

        # Flattened Bouzidi curved wall indices
        wq = np.asarray(mesh["wall_q"], dtype=np.float64)
        wn = np.asarray(mesh["wall_node"], dtype=np.int64)
        w_in = np.asarray(mesh["wall_dir_in"], dtype=np.int64)
        w_out = np.asarray(mesh["wall_dir_out"], dtype=np.int64)
        w_bk = np.asarray(mesh["wall_back_node"], dtype=np.int64)

        m_lo = wq < 0.5
        m_hi = ~m_lo
        self.w_lo_dst = to_i(wn[m_lo] * self.Q + w_in[m_lo])
        self.w_lo_s1 = to_i(wn[m_lo] * self.Q + w_out[m_lo])
        self.w_lo_s2 = to_i(w_bk[m_lo] * self.Q + w_out[m_lo])
        self.w_lo_2q = to_f(2.0 * wq[m_lo])            # (n_lo,)
        self.w_lo_1m2q = to_f(1.0 - 2.0 * wq[m_lo])    # (n_lo,)

        self.w_hi_dst = to_i(wn[m_hi] * self.Q + w_in[m_hi])
        self.w_hi_s1 = to_i(wn[m_hi] * self.Q + w_out[m_hi])
        self.w_hi_s2 = to_i(wn[m_hi] * self.Q + w_in[m_hi])
        self.w_hi_inv2q = to_f(1.0 / (2.0 * wq[m_hi]))
        self.w_hi_1minv2q = to_f(1.0 - 1.0 / (2.0 * wq[m_hi]))

        self.port_nodes = [to_i(arr) for arr in mesh["port_nodes"]]
        self.port_int = [to_i(arr) for arr in mesh["port_int_nbr"]]
        self.probe_t = to_i(mesh["node_probe_idx"])
        self.center_idx = int(np.argmin(np.linalg.norm(mesh["coords"], axis=1)))

    def _feq(self, rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        # rho: (..., 1), u: (..., dim) -> (..., Q)
        cu = torch.matmul(u, self.c_T)
        u2 = torch.sum(u * u, dim=-1, keepdim=True)
        # In-place arithmetic on fresh cu buffer to minimize peak VRAM at large N
        cu2 = cu * cu
        poly = cu.mul_(3.0).add_(cu2, alpha=4.5).add_(u2, alpha=-1.5).add_(1.0)
        del cu2, u2
        return poly.mul_(self.w).mul_(rho)

    @torch.no_grad()
    def run_batch(
        self,
        batch_N: int,
        p_ports_Pa: Tuple[float, float, float],
        max_steps: int = 8000,
        check_every: int = 250,
        tol: float = 5e-5,
    ) -> Dict[str, object]:
        """Settle batch_N independent unbiased A10 junctions simultaneously for port pressures p_ports_Pa."""
        t0 = time.perf_counter()
        omega_p = 1.0 / self.phys.tau_plus
        omega_m = 1.0 / self.phys.tau_minus
        rho_ports = [1.0 + 3.0 * (p / self.p_scale) for p in p_ports_Pa]

        rho_init_val = sum(rho_ports) / 3.0
        # Initialize all N junctions at hydrostatic average (exact match to triodos_lbm.py line 513)
        f = torch.empty((batch_N, self.n_fluid, self.Q), dtype=torch.float64, device=self.device)
        f.copy_(self.w.view(1, 1, self.Q) * rho_init_val)

        # Precompute TRT combination coefficients:
        # f_post = f - omega_p * 0.5*(f + f_opp - feq - feq_opp) - omega_m * 0.5*(f - f_opp - feq + feq_opp)
        #        = (1 - 0.5*(op+om))*f + 0.5*(om-op)*f_opp + 0.5*(op+om)*feq + 0.5*(op-om)*feq_opp
        c_f = 1.0 - 0.5 * (omega_p + omega_m)
        c_fopp = 0.5 * (omega_m - omega_p)
        c_feq = 0.5 * (omega_p + omega_m)
        c_feqopp = 0.5 * (omega_p - omega_m)

        prev_p_node = None
        steps_done = 0
        rel_change = 1.0

        for step in range(1, max_steps + 1):
            # 1. Macroscopic rho, u
            rho = torch.sum(f, dim=2, keepdim=True)
            u = torch.matmul(f, self.c).div_(rho)

            # 2. Exact TRT collision (memory-lean algebraically identical form)
            feq = self._feq(rho, u)
            del rho, u
            f_opp = f.index_select(2, self.opp)
            feq_opp = feq.index_select(2, self.opp)
            # Reuse f in-place as f_post:
            f.mul_(c_f).add_(f_opp, alpha=c_fopp).add_(feq, alpha=c_feq).add_(feq_opp, alpha=c_feqopp)
            del f_opp, feq, feq_opp

            # 3. Pull streaming across all N junctions in one kernel
            fp_flat = f.view(batch_N, -1)
            fn_flat = fp_flat.index_select(1, self.flat_src)

            # 4. Exact Bouzidi curved wall bounce-back
            if self.w_lo_dst.numel() > 0:
                val_lo = fp_flat.index_select(1, self.w_lo_s1).mul_(self.w_lo_2q)
                val_lo.add_(fp_flat.index_select(1, self.w_lo_s2).mul_(self.w_lo_1m2q))
                fn_flat.index_copy_(1, self.w_lo_dst, val_lo)
                del val_lo
            if self.w_hi_dst.numel() > 0:
                val_hi = fp_flat.index_select(1, self.w_hi_s1).mul_(self.w_hi_inv2q)
                val_hi.add_(fp_flat.index_select(1, self.w_hi_s2).mul_(self.w_hi_1minv2q))
                fn_flat.index_copy_(1, self.w_hi_dst, val_hi)
                del val_hi

            del f, fp_flat
            f = fn_flat.view(batch_N, self.n_fluid, self.Q)

            # 5. Guo-Zheng-Shi pressure BCs on all 3 ports
            for k in range(3):
                pn = self.port_nodes[k]
                pi = self.port_int[k]
                f_int = f.index_select(1, pi)
                rho_int = torch.sum(f_int, dim=2, keepdim=True)
                u_int = torch.matmul(f_int, self.c).div_(rho_int)
                rho_b = torch.full_like(rho_int, rho_ports[k])
                f_port = self._feq(rho_b, u_int).add_(f_int).sub_(self._feq(rho_int, u_int))
                f.index_copy_(1, pn, f_port)
                del f_int, rho_int, u_int, rho_b, f_port

            steps_done = step
            if step % check_every == 0:
                p_cur = ((torch.sum(f.index_select(1, self.probe_t), dim=2) - 1.0) / 3.0).mean(dim=1) * self.p_scale
                if prev_p_node is not None:
                    denom = max(abs(self.phys.dP_Pa), 1e-12)
                    rel_change = float(torch.max(torch.abs(p_cur - prev_p_node)).item()) / denom
                    if rel_change < tol:
                        break
                prev_p_node = p_cur

        # Final node center pressure for ALL N independent junctions
        rho_center = torch.sum(f[:, self.center_idx, :], dim=1)  # (N,)
        p_center_Pa = (((rho_center - 1.0) / 3.0) * self.p_scale).cpu().numpy()
        del f
        elapsed = time.perf_counter() - t0
        return {
            "batch_N": batch_N,
            "p_ports_Pa": list(p_ports_Pa),
            "p_node_center_Pa": p_center_Pa,  # shape (N,)
            "steps": steps_done,
            "rel_change": rel_change,
            "elapsed_s": elapsed,
        }
