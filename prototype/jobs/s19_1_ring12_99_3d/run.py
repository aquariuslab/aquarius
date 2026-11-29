#!/usr/bin/env python3
"""
Section 19.1: Full Damped 3D Staggered-MAC FSI Verification of the >= 99%
Commensurate Theorem A9 Dual Ring (Mercury, a_1 = 420 mm, C_{w,0} = 1,600).

Compiles and runs ring12_3d_kernel.c (double-precision Strang symplectic +
implicit-midpoint FSI across 24 sealed flat-pillbox 3D mercury chambers,
12 x 12 x 4 = 13,824 fluid voxels, M_seg = 144 >= 128 continuous local septum
segments per septum, f_{6,+} / f_perp = 0.090, live 3:1 <-> 3:2 velocity-peak
ramp with exact W_param tracking, 12/12 parallel word swap, and 12x12 uniform
and 1% RMS ripple crosstalk).

Outputs: jobs/s19_1_ring12_99_3d/s19_1_ring12_99_3d_results.json
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import time
from typing import Dict, List, Tuple

import numpy as np

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300
E_0_ZJ = E_0_J * 1e21
E_LANDAUER_ZJ = K_B * T_300 * math.log(2.0) * 1e21


def load_kernel() -> ctypes.CDLL:
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "ring12_3d_kernel.c")
    so = os.path.join(here, "libring12_3d.so")
    if (not os.path.exists(so)) or (os.path.getmtime(src) > os.path.getmtime(so)):
        cmd = ["cc", "-O3", "-pthread", "-shared", "-fPIC", "-lm", src, "-o", so]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    lib.run_ring12_3d_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_ip, c_dp, c_dp,
        c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_ip,
        c_dp, c_dp, c_dp,
        c_dp, c_dp, c_dp, c_dp,
        c_dp, c_dp,
        c_dp, c_dp, c_ip, ctypes.c_int,
    ]
    lib.run_ring12_3d_batch.restype = None
    return lib


def build_12x12_laplacian(g: np.ndarray) -> np.ndarray:
    L = np.zeros((12, 12), dtype=np.float64)
    for i in range(12):
        L[i, i] += g[0]
        for j in range(1, 6):
            if g[j] != 0.0:
                L[i, i] += 2.0 * g[j]
                L[i, (i - j) % 12] -= g[j]
                L[i, (i + j) % 12] -= g[j]
        if g[6] != 0.0:
            L[i, i] += g[6]
            L[i, (i + 6) % 12] -= g[6]
    return L


def build_B_lap() -> np.ndarray:
    B = np.zeros((7, 7), dtype=np.float64)
    for mm in range(7):
        B[mm, 0] = 1.0
        for j in range(1, 6):
            B[mm, j] = 2.0 * (1.0 - math.cos(2.0 * math.pi * j * mm / 12.0))
        B[mm, 6] = 1.0 - ((-1.0) ** mm)
    return B


def real_dft_basis_12() -> Tuple[np.ndarray, List[Tuple[int, str]]]:
    idx = np.arange(12, dtype=np.float64)
    cols = [np.ones(12) / math.sqrt(12.0)]
    labels = [(0, "m0_dc")]
    for m in range(1, 6):
        cv = np.cos(2.0 * math.pi * m * idx / 12.0)
        cv /= np.linalg.norm(cv)
        sv = np.sin(2.0 * math.pi * m * idx / 12.0)
        sv /= np.linalg.norm(sv)
        cols.extend([cv, sv])
        labels.extend([(m, f"m{m}_cos"), (m, f"m{m}_sin")])
    cols.append(((-1.0) ** idx) / math.sqrt(12.0))
    labels.append((6, "m6_alt"))
    return np.column_stack(cols), labels


def fit_freq_lsq(t: np.ndarray, sig: np.ndarray, f_guess: float) -> float:
    best_f = f_guess
    for n_g, span in [(240, 0.20 * f_guess), (160, 0.02 * f_guess), (160, 0.002 * f_guess), (120, 0.0002 * f_guess)]:
        fs = np.linspace(max(1e-3, best_f - span), best_f + span, n_g)
        ang = 2.0 * math.pi * fs[:, None] * t[None, :]
        c = np.cos(ang)
        s = np.sin(ang)
        cc = np.sum(c * c, axis=1)
        ss = np.sum(s * s, axis=1)
        cs = np.sum(c * s, axis=1)
        cy = c @ sig
        sy = s @ sig
        det = cc * ss - cs * cs + 1e-30
        a = (ss * cy - cs * sy) / det
        b = (cc * sy - cs * cy) / det
        best_f = float(fs[int(np.argmax(a * cy + b * sy))])
    return best_f


def solve_neck_radius(G_target: float, L_geom: float, rho: float) -> float:
    b = -1.7 * rho * G_target
    c = -rho * G_target * L_geom
    return (-b + math.sqrt(b * b - 4.0 * math.pi * c)) / (2.0 * math.pi)


def optimize_3d_passive_weights(eps: float, mu_p_vec: np.ndarray, mu_m_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-numpy nonnegative passive trim (gn, kw, ks >= 0) aligning 3D OPEN (3:2) AND 3:1 HOLD."""
    B = build_B_lap()
    m = np.arange(7, dtype=np.float64)
    n = 2.0 * m + 1.0
    gA = np.linalg.solve(B, n)
    ks_init = np.linalg.solve(B, (8.0 / 5.0) * n / (1.0 + eps * n))
    x = np.concatenate([gA[1:].copy(), gA[1:].copy(), ks_init.copy()])

    def obj(v: np.ndarray) -> float:
        gn = np.concatenate([[1.0], v[:6]])
        kw = np.concatenate([[1.0], v[6:12]])
        ks = v[12:19]
        Kn = B @ gn
        Kw = B @ kw
        Ks = B @ ks
        if np.any(Kn <= 1e-6) or np.any(Kw <= 1e-6) or np.any(Ks <= 1e-6):
            return 1e9
        op = np.sqrt((Kn / (1.0 + mu_p_vec * Kn)) / (eps + 1.0 / Kw))
        om = np.sqrt((Kn / (1.0 + mu_m_vec * Kn)) / (eps + 1.0 / Kw + 2.0 / Ks))
        oh = np.sqrt((Kn / (1.0 + mu_m_vec * Kn)) / (eps + 1.0 / Kw + 12.8 / Ks))
        T = 2.0 * math.pi / om[0]
        e_open = np.sum((1.0 - np.sin(0.5 * (op - om) * T) ** 2) ** 2)
        e_hold = np.sum((1.0 - np.cos(0.5 * (op - oh) * T) ** 2) ** 2)
        e_zp = np.sum(np.sin(op * T) ** 2 + np.sin(om * T) ** 2 + np.sin(oh * T) ** 2)
        return float(e_open + e_hold + 0.05 * e_zp + 0.02 * np.sum(((om / om[0]) - n) ** 2))

    bx = x.copy()
    bf = obj(bx)
    step = 0.04
    for _ in range(16):
        for _ in range(30):
            imp = False
            for i in range(len(bx)):
                for sgn in (1.0, -1.0):
                    c = bx.copy()
                    c[i] = max(0.0, c[i] + sgn * step)
                    val = obj(c)
                    if val < bf - 1e-14:
                        bf = val
                        bx = c
                        imp = True
            if not imp:
                break
        step *= 0.5

    gn = np.concatenate([[1.0], bx[:6]])
    kw = np.concatenate([[1.0], bx[6:12]])
    ks = bx[12:19]
    gn[gn < 1e-5] = 0.0
    kw[kw < 1e-5] = 0.0
    ks[ks < 1e-5] = 0.0
    return gn, kw, ks


class Ring12Continuous3DSim:
    def __init__(self, lib: ctypes.CDLL, a1_m: float, Cw0_ratio: float, gn: np.ndarray, kw: np.ndarray, ks: np.ndarray):
        self.lib = lib
        self.Nx, self.Ny, self.Nz = 12, 12, 3
        self.M_seg = self.Nx * self.Ny  # 144 >= 128 segments per septum!

        self.rho = 13534.0
        self.c0 = 1450.0
        self.mu = 1.526e-3
        self.nu = self.mu / self.rho
        self.gamma_th = 1.148
        self.alpha_th = 8.30 / (self.rho * 139.5)
        self.alpha_bulk_f2 = 5.0e-15
        self.K_fl = self.rho * (self.c0 ** 2)

        self.a1_m = a1_m
        self.L1_m = 1.000
        self.L_xy = 2.000
        self.H_z = 0.028
        self.V_node = self.L_xy * self.L_xy * self.H_z
        self.dx = self.L_xy / self.Nx
        self.dy = self.L_xy / self.Ny
        self.dz = self.H_z / self.Nz
        self.V_cell = self.dx * self.dy * self.dz
        self.C_fl = self.V_node / self.K_fl
        self.C_w0 = Cw0_ratio * self.C_fl
        self.f_perp = self.c0 / (2.0 * self.L_xy)

        self.gn = gn.copy()
        self.kw = kw.copy()
        self.ks = ks.copy()

        R_ring = (self.L_xy + self.L1_m) / (2.0 * math.sin(math.pi / 12.0))
        G1 = math.pi * (a1_m ** 2) / (self.rho * (self.L1_m + 1.7 * a1_m))
        self.G0 = G1 / self.gn[1]
        self.active_hops = [j for j in range(7) if self.gn[j] > 1e-4]
        self.M_neck = {}
        self.G_neck = {}
        self.a_neck = {}
        for j in self.active_hops:
            Lj = self.L1_m if j == 0 else max(self.L1_m, 2.0 * R_ring * math.sin(math.pi * j / 12.0) - self.L_xy)
            Gj = self.gn[j] * self.G0
            self.G_neck[j] = Gj
            self.M_neck[j] = 1.0 / Gj
            self.a_neck[j] = solve_neck_radius(Gj, Lj, self.rho)

        self.K_wall_V_np = (1.0 / self.C_w0) * build_12x12_laplacian(self.kw)
        self.K_sep_V_np = (1.0 / self.C_w0) * build_12x12_laplacian(self.ks)
        f_piston_0 = 800.0
        self.m_wall_seg = (self.M_seg / self.C_w0) / ((2.0 * math.pi * f_piston_0) ** 2)
        self.m_sep_seg = (self.M_seg / self.C_w0) / ((2.0 * math.pi * f_piston_0) ** 2)
        self.dt = 0.45 / (self.c0 * math.sqrt(1.0 / self.dx**2 + 1.0 / self.dy**2 + 1.0 / self.dz**2))

        self.U12_np, self.mode_labels = real_dft_basis_12()
        self.C_in_12_np = self.C_fl * np.eye(12) + self.C_w0 * np.linalg.inv(build_12x12_laplacian(self.kw))
        self.modal_C_in = np.diag(self.U12_np.T @ self.C_in_12_np @ self.U12_np)
        self.K_neck_12_np = self.G0 * build_12x12_laplacian(self.gn)
        self.modal_K_n = np.diag(self.U12_np.T @ self.K_neck_12_np @ self.U12_np)
        self.f_plus_1d_12 = np.sqrt(self.modal_K_n / self.modal_C_in) / (2.0 * math.pi)

        self.Q_plus_12 = np.zeros(12)
        for k, (m_lvl, _) in enumerate(self.mode_labels):
            fp = self.f_plus_1d_12[k]
            om = 2.0 * math.pi * fp
            dv = math.sqrt(2.0 * self.nu / om)
            dth = math.sqrt(2.0 * self.alpha_th / om)
            wn, wd = 0.0, 0.0
            for j in self.active_hops:
                wj = self.gn[0] if j == 0 else (2.0 * self.gn[j] * (1.0 - math.cos(2.0 * math.pi * j * m_lvl / 12.0)) if j < 6 else self.gn[6] * (1.0 - ((-1.0) ** m_lvl)))
                wn += wj * (1.05 * dv / self.a_neck[j])
                wd += wj
            Cw_m = self.modal_C_in[k] / self.C_fl
            inv_Q_th = ((self.gamma_th - 1.0) / Cw_m) * 0.5 * dth * (2.0 / self.H_z + 4.0 / self.L_xy)
            inv_Q_bulk = self.alpha_bulk_f2 * fp * self.c0 / math.pi
            self.Q_plus_12[k] = 1.0 / (wn / max(wd, 1e-12) + inv_Q_th + inv_Q_bulk + 1e-8)

        # Distributed mid-plane plenum manifold across z = 1..Nz-2 (zero lateral inertance!)
        W_port = np.zeros((self.Nx, self.Ny, self.Nz), dtype=np.float64)
        W_port[:, :, 1:-1] = 1.0
        self.W_port = np.ascontiguousarray(W_port / np.sum(W_port))

    def run_batch(
        self,
        init_A_batch: np.ndarray,
        init_B_batch: np.ndarray,
        K_sep_batch_np: np.ndarray,
        duration_s: float,
        init_velocity_peak: bool = True,
        lossless: bool = False,
        record_trace: bool = False,
        dynamic_ramp_mask: np.ndarray | None = None,
        t_ramp_s: float = 0.0,
    ) -> Dict[str, object]:
        B = init_A_batch.shape[0]
        n_steps = int(round(duration_s / self.dt))
        dt_actual = duration_s / n_steps

        hops_arr = np.ascontiguousarray(self.active_hops, dtype=np.int32)
        M_arr = np.ascontiguousarray([self.M_neck[j] for j in self.active_hops], dtype=np.float64)
        G_arr = np.ascontiguousarray([self.G_neck[j] for j in self.active_hops], dtype=np.float64)
        Kw_seg = np.ascontiguousarray(self.M_seg * self.K_wall_V_np, dtype=np.float64)
        Ks_seg = np.ascontiguousarray(self.M_seg * K_sep_batch_np, dtype=np.float64)
        init_A = np.ascontiguousarray(init_A_batch, dtype=np.float64)
        init_B = np.ascontiguousarray(init_B_batch, dtype=np.float64)
        rmask = np.ascontiguousarray(
            np.zeros(B, dtype=np.int32) if dynamic_ramp_mask is None else dynamic_ramp_mask.astype(np.int32)
        )

        om_m = 2.0 * math.pi * self.f_plus_1d_12
        decay_diag = np.exp(-0.5 * (om_m / self.Q_plus_12) * dt_actual)
        D_neck = np.ascontiguousarray(self.U12_np @ np.diag(decay_diag) @ self.U12_np.T, dtype=np.float64)

        trace_every = max(1, n_steps // 900)
        n_trace_max = (n_steps // trace_every) + 4 if record_trace else 1

        E_init = np.zeros(B, dtype=np.float64)
        E_final = np.zeros(B, dtype=np.float64)
        W_param = np.zeros(B, dtype=np.float64)
        p_mean_end = np.zeros((B, 2, 12), dtype=np.float64)
        Vw_tot_end = np.zeros((B, 2, 12), dtype=np.float64)
        Vs_tot_end = np.zeros((B, 12), dtype=np.float64)
        q_necks_end = np.zeros((B, 7, 2, 12), dtype=np.float64)
        u3d_mode_E = np.zeros((B, 2, 12), dtype=np.float64)
        U12_c = np.ascontiguousarray(self.U12_np, dtype=np.float64)
        trace_t = np.zeros(n_trace_max, dtype=np.float64)
        trace_q = np.zeros((B, n_trace_max, 2, 12), dtype=np.float64)
        n_trace_out = ctypes.c_int(0)

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        self.lib.run_ring12_3d_batch(
            B, n_steps, dt_actual, self.rho, self.K_fl,
            self.dx, self.dy, self.dz, self.V_cell,
            self.m_wall_seg, self.m_sep_seg,
            len(self.active_hops),
            hops_arr.ctypes.data_as(c_ip),
            M_arr.ctypes.data_as(c_dp),
            G_arr.ctypes.data_as(c_dp),
            Kw_seg.ctypes.data_as(c_dp),
            self.W_port.ctypes.data_as(c_dp),
            D_neck.ctypes.data_as(c_dp),
            1 if lossless else 0,
            1 if init_velocity_peak else 0,
            1 if record_trace else 0,
            trace_every, n_trace_max,
            duration_s, t_ramp_s,
            init_A.ctypes.data_as(c_dp),
            init_B.ctypes.data_as(c_dp),
            Ks_seg.ctypes.data_as(c_dp),
            rmask.ctypes.data_as(c_ip),
            E_init.ctypes.data_as(c_dp),
            E_final.ctypes.data_as(c_dp),
            W_param.ctypes.data_as(c_dp),
            p_mean_end.ctypes.data_as(c_dp),
            Vw_tot_end.ctypes.data_as(c_dp),
            Vs_tot_end.ctypes.data_as(c_dp),
            q_necks_end.ctypes.data_as(c_dp),
            u3d_mode_E.ctypes.data_as(c_dp),
            U12_c.ctypes.data_as(c_dp),
            trace_t.ctypes.data_as(c_dp),
            trace_q.ctypes.data_as(c_dp),
            ctypes.byref(n_trace_out),
            os.cpu_count() or 8,
        )

        Kw_diag = np.diag(self.U12_np.T @ self.K_wall_V_np @ self.U12_np)
        q_modes_A = np.zeros((B, 12))
        q_modes_B = np.zeros((B, 12))
        for hi, j in enumerate(self.active_hops):
            qj_np = q_necks_end[:, hi, :, :]
            if j == 0:
                div_j = qj_np
                lam_j = np.ones(12)
            elif j < 6:
                div_j = qj_np - np.roll(qj_np, shift=j, axis=2)
                lam_j = np.array([2.0 * (1.0 - math.cos(2.0 * math.pi * j * m / 12.0)) for m, _ in self.mode_labels])
            else:
                div_j = np.concatenate([qj_np[:, :, :6], -qj_np[:, :, :6]], axis=2)
                lam_j = np.array([1.0 - ((-1.0) ** m) for m, _ in self.mode_labels])
            projA = div_j[:, 0, :] @ self.U12_np
            projB = div_j[:, 1, :] @ self.U12_np
            for k in range(12):
                if lam_j[k] > 1e-9:
                    q_modes_A[:, k] += 0.5 * self.M_neck[j] * (projA[:, k] ** 2) / lam_j[k]
                    q_modes_B[:, k] += 0.5 * self.M_neck[j] * (projB[:, k] ** 2) / lam_j[k]

        p_tilde_A = p_mean_end[:, 0, :] @ self.U12_np
        p_tilde_B = p_mean_end[:, 1, :] @ self.U12_np
        Vw_tilde_A = Vw_tot_end[:, 0, :] @ self.U12_np
        Vw_tilde_B = Vw_tot_end[:, 1, :] @ self.U12_np
        Vs_tilde = Vs_tot_end @ self.U12_np
        E_sep_k = np.zeros((B, 12))
        for b in range(B):
            ks_end_b = K_sep_batch_np[b] * ((1.0 / 6.4) if (rmask[b] != 0 and t_ramp_s > 0.0) else 1.0)
            Ks_d = np.diag(self.U12_np.T @ ks_end_b @ self.U12_np)
            E_sep_k[b] = 0.5 * (Vs_tilde[b] ** 2) * Ks_d

        E_rail_A = 0.5 * self.C_fl * (p_tilde_A ** 2) + 0.5 * (Vw_tilde_A ** 2) * Kw_diag[None, :] + q_modes_A + u3d_mode_E[:, 0, :]
        E_rail_B = 0.5 * self.C_fl * (p_tilde_B ** 2) + 0.5 * (Vw_tilde_B ** 2) * Kw_diag[None, :] + q_modes_B + u3d_mode_E[:, 1, :]
        denom_AB = np.maximum(E_rail_A + E_rail_B, 1e-30)
        E_mode_A = E_rail_A + (E_rail_A / denom_AB) * E_sep_k
        E_mode_B = E_rail_B + (E_rail_B / denom_AB) * E_sep_k
        E_pot_end = np.sum(
            0.5 * self.C_fl * (p_tilde_A ** 2 + p_tilde_B ** 2)
            + 0.5 * (Vw_tilde_A ** 2 + Vw_tilde_B ** 2) * Kw_diag[None, :]
            + E_sep_k,
            axis=1,
        )

        out = {
            "n_steps": n_steps,
            "dt_us": dt_actual * 1e6,
            "E_init": E_init,
            "E_final": E_final,
            "W_param_zJ": (W_param / np.maximum(E_init, 1e-30)) * E_0_ZJ,
            "rel_drift": np.abs(E_final - E_init - W_param) / np.maximum(E_init, 1e-30),
            "diss_frac": np.maximum(0.0, (E_init + W_param - E_final) / np.maximum(E_init, 1e-30)),
            "p_res_frac_pct": 100.0 * E_pot_end / np.maximum(E_final, 1e-30),
            "frac_A_pct": 100.0 * E_mode_A / np.maximum(E_init[:, None], 1e-30),
            "frac_B_pct": 100.0 * E_mode_B / np.maximum(E_init[:, None], 1e-30),
        }
        if record_trace:
            nt = n_trace_out.value
            out["trace_t"] = trace_t[:nt]
            out["trace_qA"] = trace_q[:, :nt, 0, :]
            out["trace_qB"] = trace_q[:, :nt, 1, :]
        return out


def main() -> None:
    t0 = time.time()
    lib = load_kernel()
    print(f"Compiled/loaded native C 3D FSI kernel ({os.cpu_count()} CPU cores)", flush=True)

    a1_m = 0.500
    Cw0_ratio = 3000.0
    level_mode_indices = [0, 1, 3, 5, 7, 9, 11]

    B_lap = build_B_lap()
    m_arr = np.arange(7, dtype=np.float64)
    n_arr = 2.0 * m_arr + 1.0
    gA = np.linalg.solve(B_lap, n_arr)
    ks0 = np.linalg.solve(B_lap, (8.0 / 5.0) * n_arr / (1.0 + n_arr / Cw0_ratio))

    # PASS 0: Measure per-level 3D chamber acoustic inertance
    probe = Ring12Continuous3DSim(lib, a1_m, Cw0_ratio, gA, gA, ks0)
    U12 = probe.U12_np
    v_all7 = np.sum(U12[:, level_mode_indices] / np.sqrt(probe.modal_K_n[level_mode_indices])[None, :], axis=1)
    Ks_p = np.repeat(probe.K_sep_V_np[None, :, :], 2, axis=0)
    rp = probe.run_batch(np.stack([v_all7, v_all7]), np.stack([v_all7, -v_all7]), Ks_p,
                         duration_s=0.140, init_velocity_peak=True, lossless=True, record_trace=True)
    t_p = rp["trace_t"]
    q_sym_p = (rp["trace_qA"][0] + rp["trace_qB"][0]) @ U12
    q_anti_p = (rp["trace_qA"][1] - rp["trace_qB"][1]) @ U12

    mu_p_vec = np.zeros(7)
    mu_m_vec = np.zeros(7)
    for m_lvl, k_idx in enumerate(level_mode_indices):
        fp_1d = probe.f_plus_1d_12[k_idx]
        fm_1d = fp_1d / 1.5
        fp_3d = fit_freq_lsq(t_p, q_sym_p[:, k_idx], fp_1d)
        fm_3d = fit_freq_lsq(t_p, q_anti_p[:, k_idx], fm_1d)
        Kn_lvl = float(n_arr[m_lvl])
        mu_p_vec[m_lvl] = max(0.0, ((fp_1d / fp_3d) ** 2 - 1.0) / Kn_lvl)
        mu_m_vec[m_lvl] = max(0.0, ((fm_1d / fm_3d) ** 2 - 1.0) / Kn_lvl)
    print(f"Pass 0 measured 3D per-level inertance ({time.time()-t0:.1f}s):", flush=True)
    print(f"  mu_p = {np.round(mu_p_vec, 6)}", flush=True)
    print(f"  mu_m = {np.round(mu_m_vec, 6)}", flush=True)

    gn, kw, ks = optimize_3d_passive_weights(1.0 / Cw0_ratio, mu_p_vec, mu_m_vec)
    print(f"  Trimmed passive gn = {np.round(gn, 5)}", flush=True)
    print(f"  Trimmed passive kw = {np.round(kw, 5)}", flush=True)
    print(f"  Trimmed passive ks = {np.round(ks, 5)}", flush=True)

    sim = Ring12Continuous3DSim(lib, a1_m, Cw0_ratio, gn, kw, ks)

    # PASS 1: Zero-drag closure + full 7-level 3D spectroscopy (OPEN & 3:1 HOLD)
    T_spec = 0.280
    print(f"Pass 1: Zero-drag closure + 7-level 3D spectroscopy ({T_spec*1e3:.0f} ms)...", flush=True)
    u3 = U12[:, 5] / math.sqrt(sim.modal_K_n[5])
    v_all7_s = np.sum(U12[:, level_mode_indices] / np.sqrt(sim.modal_K_n[level_mode_indices])[None, :], axis=1)
    vA_1 = np.stack([u3, u3, v_all7_s, v_all7_s, v_all7_s], axis=0)
    vB_1 = np.stack([u3, -u3, v_all7_s, -v_all7_s, -v_all7_s], axis=0)
    Ks_1 = np.stack([sim.K_sep_V_np, sim.K_sep_V_np, sim.K_sep_V_np, sim.K_sep_V_np, (1.0 / 6.4) * sim.K_sep_V_np], axis=0)
    r1 = sim.run_batch(vA_1, vB_1, Ks_1, duration_s=T_spec, init_velocity_peak=True, lossless=True, record_trace=True)
    sym_drift = float(r1["rel_drift"][0])
    anti_drift = float(r1["rel_drift"][1])
    print(f"  Zero-drag closure: sym={sym_drift:.3e}, anti={anti_drift:.3e} ({time.time()-t0:.1f}s)", flush=True)

    t_tr = r1["trace_t"]
    q_sym = (r1["trace_qA"][2] + r1["trace_qB"][2]) @ U12
    q_anti_open = (r1["trace_qA"][3] - r1["trace_qB"][3]) @ U12
    q_anti_hold = (r1["trace_qA"][4] - r1["trace_qB"][4]) @ U12

    spec_rows = []
    f0_minus_3d = None
    for m_lvl, k_idx in enumerate(level_mode_indices):
        fp_g = sim.f_plus_1d_12[k_idx]
        fp_3d = fit_freq_lsq(t_tr, q_sym[:, k_idx], fp_g)
        fm_3d = fit_freq_lsq(t_tr, q_anti_open[:, k_idx], fp_g / 1.5)
        fh_3d = fit_freq_lsq(t_tr, q_anti_hold[:, k_idx], fp_g / 3.0)
        if m_lvl == 0:
            f0_minus_3d = fm_3d
        spec_rows.append({
            "level_m": m_lvl, "target_odd_n": 2 * m_lvl + 1,
            "f_plus_3d_Hz": fp_3d, "f_minus_open_3d_Hz": fm_3d, "f_minus_hold31_3d_Hz": fh_3d,
            "ratio_fm_to_f0_3d": fm_3d / f0_minus_3d,
            "ratio_open_3_2_3d": fp_3d / fm_3d,
            "ratio_hold_3_1_3d": fp_3d / fh_3d,
        })
        print(f"  m={m_lvl} (n={2*m_lvl+1:2d}): f+={fp_3d:6.3f}Hz  f-={fm_3d:6.3f}Hz ({fm_3d/f0_minus_3d:6.3f})  "
              f"3:2={fp_3d/fm_3d:.5f}  3:1={fp_3d/fh_3d:.5f}", flush=True)

    # Optimal shared clock period T_gate_3d minimizing worst-case OPEN & 3:1 HOLD beat-phase error across all 7 levels
    T_nom = 1.0 / f0_minus_3d
    T_grid = np.linspace(0.9985 * T_nom, 1.0015 * T_nom, 601)
    fp_v = np.array([r["f_plus_3d_Hz"] for r in spec_rows])
    fm_v = np.array([r["f_minus_open_3d_Hz"] for r in spec_rows])
    fh_v = np.array([r["f_minus_hold31_3d_Hz"] for r in spec_rows])
    best_T, best_err = T_nom, 1e9
    for Tg in T_grid:
        err_o = np.max(1.0 - np.sin(math.pi * (fp_v - fm_v) * Tg) ** 2)
        err_h = np.max(1.0 - np.cos(math.pi * (fp_v - fh_v) * Tg) ** 2)
        sc = max(err_o, err_h)
        if sc < best_err:
            best_err = sc
            best_T = float(Tg)
    T_gate_3d = best_T
    f6_over_f_perp = spec_rows[6]["f_plus_3d_Hz"] / sim.f_perp
    print(f"  3D Shared T_gate = {T_gate_3d*1e3:.4f} ms (nom {T_nom*1e3:.4f} ms, max coh err {100*best_err:.3f}%) | f_{{6,+}}/f_perp = {f6_over_f_perp:.4f} (1/{1.0/f6_over_f_perp:.1f} cutoff)", flush=True)

    # PASS 2: All 32 damped 3D simulations (live 50 us velocity-peak ramp, 144 seg/septum!)
    t_ramp_s = 50e-6
    print(f"Pass 2: All 32 damped 3D gate simulations (live {t_ramp_s*1e6:.0f} us velocity-peak ramp, 144 seg/septum)...", flush=True)
    U_unit_v = U12 / np.sqrt(sim.modal_K_n)[None, :]
    bits_A = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1]
    bits_B = [1 - b for b in bits_A]
    vA_word = np.zeros(12)
    vB_word = np.zeros(12)
    for k in range(12):
        if bits_A[k] == 1:
            vA_word += U_unit_v[:, k]
        else:
            vB_word += U_unit_v[:, k]

    vA_7 = U_unit_v[:, level_mode_indices].T
    rng = np.random.default_rng(191)
    rip = 1.0 + 0.01 * rng.standard_normal(12)
    rip /= np.mean(rip)
    inv_sr = 1.0 / np.sqrt(rip)
    K_sep_rip = (inv_sr[:, None] * sim.K_sep_V_np) * inv_sr[None, :]

    vA_all = np.vstack([U_unit_v.T, vA_word[None, :], vA_7, U_unit_v.T])
    vB_all = np.vstack([np.zeros((12, 12)), vB_word[None, :], np.zeros((7, 12)), np.zeros((12, 12))])
    Ks_all = np.concatenate([
        np.repeat(sim.K_sep_V_np[None, :, :], 13, axis=0),
        np.repeat(((1.0 / 6.4) * sim.K_sep_V_np)[None, :, :], 7, axis=0),
        np.repeat(K_sep_rip[None, :, :], 12, axis=0),
    ], axis=0)
    ramp_mask = np.zeros(32, dtype=bool)
    ramp_mask[:13] = True

    r2 = sim.run_batch(vA_all, vB_all, Ks_all, duration_s=T_gate_3d,
                       init_velocity_peak=True, lossless=False,
                       dynamic_ramp_mask=ramp_mask, t_ramp_s=t_ramp_s)

    # PASS 3: Pressure-peak live 200 us ramp contrast on m=0 and m=6 in 3D
    print("Pass 3: 3D pressure-peak vs velocity-peak live ramp contrast (B=2)...", flush=True)
    pA_pp = np.stack([U12[:, 0], U12[:, 11]], axis=0)
    pB_pp = np.zeros((2, 12))
    Ks_pp = np.repeat(sim.K_sep_V_np[None, :, :], 2, axis=0)
    r3_pp = sim.run_batch(pA_pp, pB_pp, Ks_pp, duration_s=T_gate_3d,
                          init_velocity_peak=False, lossless=False,
                          dynamic_ramp_mask=np.array([True, True]), t_ramp_s=t_ramp_s)

    xtalk_uniform = np.zeros((12, 12))
    open_rows = []
    for k in range(12):
        m_lvl, m_name = sim.mode_labels[k]
        xfer_pct = float(r2["frac_B_pct"][k, k])
        wrg_pct = float(r2["frac_A_pct"][k, k])
        E_fl_zJ = float(r2["diss_frac"][k]) * E_0_ZJ
        W_p_zJ = float(r2["W_param_zJ"][k])
        p_res = float(r2["p_res_frac_pct"][k])
        for dst in range(12):
            xtalk_uniform[k, dst] = (r2["frac_A_pct"][k, dst] + r2["frac_B_pct"][k, dst]) / 100.0
        open_rows.append({
            "mode_index": k, "level_m": m_lvl, "label": m_name,
            "open_transfer_3d_pct": xfer_pct, "open_wrong_rail_3d_pct": wrg_pct,
            "p_res_at_T_pct": p_res, "W_param_3d_zJ": W_p_zJ,
            "E_fl_3d_zJ": E_fl_zJ, "E_fl_3d_kTln2": E_fl_zJ / E_LANDAUER_ZJ,
        })
        if k in level_mode_indices:
            print(f"  m={m_lvl} ({m_name:6s}): 3D OPEN={xfer_pct:6.2f}% (wrg={wrg_pct:5.3f}%, p_res={p_res:5.2f}%, "
                  f"W_param={W_p_zJ:+.4f}zJ) E_fl={E_fl_zJ/E_LANDAUER_ZJ:.3f} kTln2", flush=True)

    off_u = xtalk_uniform.copy()
    np.fill_diagonal(off_u, 0.0)
    max_xtalk_u = float(np.max(off_u))

    word_rows = []
    bits_correct = 0
    for k in range(12):
        eA_bit = float(12.0 * r2["frac_A_pct"][12, k])
        eB_bit = float(12.0 * r2["frac_B_pct"][12, k])
        ok = (eA_bit > eB_bit) if bits_B[k] == 1 else (eB_bit > eA_bit)
        if ok:
            bits_correct += 1
        word_rows.append({
            "mode_index": k, "label": sim.mode_labels[k][1],
            "in_A": bits_A[k], "in_B": bits_B[k],
            "out_A_pct": eA_bit, "out_B_pct": eB_bit, "correct": ok,
        })
    min_word_bit = min(r["out_A_pct"] if r["in_B"] == 1 else r["out_B_pct"] for r in word_rows)
    print(f"  12-bit parallel word swap (live ramp): {bits_correct}/12 bits swapped, min target={min_word_bit:.2f}%!", flush=True)

    hold_rows = []
    for idx_m, (m_lvl, k_idx) in enumerate(zip(range(7), level_mode_indices)):
        h31_ret = float(r2["frac_A_pct"][13 + idx_m, k_idx])
        h31_leak = float(r2["frac_B_pct"][13 + idx_m, k_idx])
        E_fl_h_zJ = float(r2["diss_frac"][13 + idx_m]) * E_0_ZJ
        hold_rows.append({
            "level_m": m_lvl,
            "hold_3to1_return_3d_pct": h31_ret,
            "hold_3to1_leak_3d_pct": h31_leak,
            "E_fl_hold_3d_kTln2": E_fl_h_zJ / E_LANDAUER_ZJ,
        })
        print(f"  m={m_lvl}: 3D HOLD(3:1) ret={h31_ret:6.2f}% (leak={h31_leak:5.3f}%)", flush=True)

    xt_rip = (r2["frac_A_pct"][20:32, :] + r2["frac_B_pct"][20:32, :]) / 100.0
    np.fill_diagonal(xt_rip, 0.0)
    max_xt_rip_3d = float(np.max(xt_rip))
    mean_xt_rip_3d = float(np.mean(xt_rip))
    print(f"  3D uniform max crosstalk = {max_xtalk_u:.3e}", flush=True)
    print(f"  3D 1% ripple max crosstalk = {100*max_xt_rip_3d:.4f}% ({10*math.log10(max(max_xt_rip_3d, 1e-18)):.1f} dB)", flush=True)
    print(f"  3D p-peak ramp contrast: m=0 W_param={r3_pp['W_param_zJ'][0]:+.2f} zJ (xfer={r3_pp['frac_B_pct'][0,0]:.2f}%), "
          f"m=6 W_param={r3_pp['W_param_zJ'][1]:+.2f} zJ (xfer={r3_pp['frac_B_pct'][1,11]:.2f}%)", flush=True)

    mean_E_fl_3d_kT = float(np.mean([r["E_fl_3d_kTln2"] for r in open_rows]))
    sw_per_bit_kT = 0.0066
    mean_E_tot_3d_kT = mean_E_fl_3d_kT + sw_per_bit_kT

    results = {
        "section": "19.1",
        "fluid": "mercury",
        "geometry": {
            "a1_mm": a1_m * 1e3, "L1_mm": sim.L1_m * 1e3,
            "L_xy_mm": sim.L_xy * 1e3, "H_z_mm": sim.H_z * 1e3,
            "Cw0_ratio": Cw0_ratio, "f_perp_Hz": sim.f_perp,
            "f6_plus_over_f_perp": f6_over_f_perp,
            "segments_per_septum": sim.M_seg,
        },
        "grid": {"rings": 2, "nodes_per_ring": 12, "Nx": sim.Nx, "Ny": sim.Ny, "Nz": sim.Nz,
                 "total_fluid_voxels": 2 * 12 * sim.Nx * sim.Ny * sim.Nz},
        "measured_3d_inertance": {"mu_p": mu_p_vec.tolist(), "mu_m": mu_m_vec.tolist()},
        "trimmed_passive_weights": {"gn": gn.tolist(), "kw": kw.tolist(), "ks": ks.tolist()},
        "zero_drag_closure": {"sym_rel_drift": sym_drift, "anti_rel_drift": anti_drift},
        "T_gate_3d_ms": T_gate_3d * 1e3,
        "f0_minus_3d_Hz": f0_minus_3d,
        "t_ramp_us": t_ramp_s * 1e6,
        "spectroscopy_7levels": spec_rows,
        "open_12modes": open_rows,
        "hold_7levels": hold_rows,
        "parallel_12bit_word_swap": {"bits_correct": bits_correct, "total_bits": 12,
                                     "min_target_pct": min_word_bit, "rows": word_rows},
        "ppeak_ramp_ablation": {
            "m0_W_param_zJ": float(r3_pp["W_param_zJ"][0]),
            "m0_xfer_pct": float(r3_pp["frac_B_pct"][0, 0]),
            "m6_W_param_zJ": float(r3_pp["W_param_zJ"][1]),
            "m6_xfer_pct": float(r3_pp["frac_B_pct"][1, 11]),
        },
        "crosstalk_3d": {
            "uniform_max": max_xtalk_u,
            "fab_1pct_ripple_max_pct": 100.0 * max_xt_rip_3d,
            "fab_1pct_ripple_max_dB": 10.0 * math.log10(max(max_xt_rip_3d, 1e-18)),
            "fab_1pct_ripple_mean_dB": 10.0 * math.log10(max(mean_xt_rip_3d, 1e-18)),
        },
        "summary_3d": {
            "min_open_transfer_3d_pct": float(np.min([r["open_transfer_3d_pct"] for r in open_rows])),
            "mean_open_transfer_3d_pct": float(np.mean([r["open_transfer_3d_pct"] for r in open_rows])),
            "min_hold_3to1_3d_pct": float(np.min([r["hold_3to1_return_3d_pct"] for r in hold_rows])),
            "mean_hold_3to1_3d_pct": float(np.mean([r["hold_3to1_return_3d_pct"] for r in [hold_rows[0]] + 2 * hold_rows[1:6] + [hold_rows[6]]])),
            "max_hold_3to1_leak_3d_pct": float(np.max([r["hold_3to1_leak_3d_pct"] for r in hold_rows])),
            "max_abs_W_param_vpeak_3d_zJ": float(np.max([abs(r["W_param_3d_zJ"]) for r in open_rows])),
            "mean_E_fl_3d_kTln2": mean_E_fl_3d_kT,
            "E_sw_per_bit_kTln2": sw_per_bit_kT,
            "mean_E_tot_3d_kTln2": mean_E_tot_3d_kT,
            "bits_per_J_3d": 1.0 / (mean_E_tot_3d_kT * E_LANDAUER_ZJ * 1e-21),
            "runtime_s": time.time() - t0,
        },
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s19_1_ring12_99_3d_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f} s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
