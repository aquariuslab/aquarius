#!/usr/bin/env python3
"""
Aquarius Benchtop Prototype — Paper-Exact Theorem A12 Sweep, Arc-ODE Verifier,
Boundary-Layer Shell Selector, and Multi-Sensor Gate Calculator.

Implements all definitions directly from:
  - Aquarius: Exact Reading and Writing in a Closed Circulation (paper.tex)
  - Master independent verifier reference routine compute_paired_scalars (verify.py)

Outputs:
  - data/a12_scalar_grid.csv
  - data/a12_sweep_results.json
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


# ---------------------------------------------------------------------------
# 1. Exact Paired Circulation Chart & Shape Scalars (Def. 7.1-7.2, Thm. A12(b,c))
# ---------------------------------------------------------------------------

def compute_paired_scalars(
    mp: float,
    R_c: float,
    H_c: float,
    c_val: float,
    n_grid: int = 4096,
) -> Dict[str, float]:
    """Evaluate (S, K, Q_g, D) directly on the paired circulation chart via midpoint
    quadrature in theta in [0, 2*pi] with ds = sqrt(M_rec(theta)) dtheta.
    """
    if not (0.0 < c_val < 0.25):
        raise ValueError(f"Stream-function level c must lie in (0, 1/4); got {c_val}")
    a_v = math.sqrt(0.25 - c_val)
    sc = math.sqrt(c_val)

    dth = math.tau / n_grid
    th = (np.arange(n_grid, dtype=np.float64) + 0.5) * dth
    cs = np.cos(th)
    sn = np.sin(th)

    da = np.sqrt(0.25 - (a_v * a_v) * (cs * cs))
    u1 = sc * (1.0 - 2.0 * a_v * cs) / (2.0 * da)
    ef = da * (da + sc)
    w1 = a_v * sn / np.sqrt(ef)

    psi_err = float(np.max(np.abs(u1 * (1.0 - u1 - w1 * w1) - c_val)))
    u_half = sc * (1.0 + 2.0 * a_v * cs) / (2.0 * da)
    exch_err = float(np.max(np.abs(u1 * u_half - c_val)))
    assert psi_err < 1e-14 and exch_err < 1e-14

    du_ratio = a_v * sn / (2.0 * da * da)
    def_dth = (a_v * a_v * cs * sn / da) * (2.0 * da + sc)
    dw = (a_v * cs * np.sqrt(ef) - a_v * sn * def_dth / (2.0 * np.sqrt(ef))) / ef

    m_rec = mp * (
        R_c * R_c * (sc / da) * (du_ratio * du_ratio / 4.0)
        + 2.0 * H_c * H_c * dw * dw
    )
    assert np.all(m_rec > 0.0)

    ds = np.sqrt(m_rec) * dth
    s_nodes = np.empty(n_grid + 1, dtype=np.float64)
    s_nodes[0] = 0.0
    np.cumsum(ds, out=s_nodes[1:])
    S_len = float(s_nodes[-1])
    s_mid = 0.5 * (s_nodes[:-1] + s_nodes[1:])

    j_mid = (sc / da) / (mp * R_c * R_c * c_val)
    g_mid = -a_v * cs

    tj_ds = s_mid * j_mid * ds
    jg_ds = j_mid * g_mid * ds
    int_tj = np.cumsum(tj_ds) - 0.5 * tj_ds
    int_jg = np.cumsum(jg_ds) - 0.5 * jg_ds

    chi = -(s_mid * s_mid) * j_mid + 2.0 * int_tj
    lag = s_mid * j_mid * g_mid - int_jg

    chi_ds = chi * ds
    lag_ds = lag * ds
    int_chi = np.cumsum(chi_ds) - 0.5 * chi_ds
    int_lag = np.cumsum(lag_ds) - 0.5 * lag_ds

    K_val = float(np.sum(j_mid * g_mid * (s_mid * chi + int_chi) * ds))
    Q_val = float(np.sum(j_mid * (int_lag + s_mid * lag - 0.5 * g_mid * chi) * ds))
    D_val = float(-np.sum(chi * ds))

    assert K_val > 0.0 and D_val > 0.0 and Q_val < 0.0
    rec_err = abs(Q_val - (-K_val / S_len))
    rec_rel = rec_err / abs(Q_val)

    return {
        "gamma": H_c / R_c,
        "c": c_val,
        "a": a_v,
        "S": S_len,
        "K": K_val,
        "Q_g": Q_val,
        "D": D_val,
        "K_over_S": K_val / S_len,
        "j_min": float(np.min(j_mid)),
        "j_max": float(np.max(j_mid)),
        "j_mean": float(np.sum(j_mid * ds) / S_len),
        "reciprocity_abs_err": rec_err,
        "reciprocity_rel_err": rec_rel,
    }


def elliptic_k_agm(m: float) -> float:
    a_g = 1.0
    b_g = math.sqrt(1.0 - m)
    while abs(a_g - b_g) > 1e-15:
        a_g, b_g = 0.5 * (a_g + b_g), math.sqrt(a_g * b_g)
    return 0.5 * math.pi / a_g


def normalized_period_P(c_val: float) -> float:
    """Theorem A3 normalized meridional period P(a) = (2/sqrt(1/2+a)) * K(2a/(1/2+a))."""
    a_v = math.sqrt(0.25 - c_val)
    return (2.0 / math.sqrt(0.5 + a_v)) * elliptic_k_agm(2.0 * a_v / (0.5 + a_v))


def verify_constant_inertia_control(n_ctrl: int = 1024) -> Dict[str, float]:
    """Verify Theorem A12(e): constant inertia j(s) = j_0 gives K = Q_g = D = 0."""
    H_c = 1.7
    ds = (2.0 * H_c) / n_ctrl
    s = (np.arange(n_ctrl, dtype=np.float64) + 0.5) * ds
    j0 = 1.9
    g = -0.3 * np.cos(math.pi * s / H_c)
    chi = -(s * s) * j0 + 2.0 * (0.5 * j0 * s * s)
    jg_ds = j0 * g * ds
    int_jg = np.cumsum(jg_ds) - 0.5 * jg_ds
    lag = s * j0 * g - int_jg
    lag_ds = lag * ds
    int_lag = np.cumsum(lag_ds) - 0.5 * lag_ds
    K_c = float(np.sum(j0 * g * (s * chi) * ds))
    Q_c = float(np.sum(j0 * (int_lag + s * lag - 0.5 * g * chi) * ds))
    D_c = float(-np.sum(chi * ds))
    assert max(abs(K_c), abs(Q_c), abs(D_c)) < 1e-14
    return {"K": K_c, "Q_g": Q_c, "D": D_c}


# ---------------------------------------------------------------------------
# 2. Exact Paper Arc-ODE Integrator (Theorem A12(a, d, e))
# ---------------------------------------------------------------------------

class ExactA12ArcODE:
    """Cancellation-free RK4 integrator of Theorem A12(a) eq. (eq:arc_ode) on the exact
    paired circulation chart (normalized units m_p=1, R=1, H_cav=gamma, V=0).
    """

    def __init__(
        self,
        gamma: float,
        c_val: float,
        b: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        rho: Tuple[float, float, float] = (0.60, 0.60, 0.60),
        omega: Tuple[float, float, float] = (1.0, 1.3, 1.8),
        n_steps: int = 512,
        constant_inertia: bool = False,
    ):
        self.gamma = gamma
        self.c_val = c_val
        self.a_v = math.sqrt(0.25 - c_val)
        self.sc = math.sqrt(c_val)
        self.b = np.array(b, dtype=np.float64)
        self.rho = np.array(rho, dtype=np.float64)
        self.omega = np.array(omega, dtype=np.float64)
        self.n_steps = n_steps
        self.constant_inertia = constant_inertia

        self.scalars = compute_paired_scalars(1.0, 1.0, gamma, c_val, n_grid=4096)
        self.S = self.scalars["S"]
        self.K = 0.0 if constant_inertia else self.scalars["K"]
        self.Q_g = 0.0 if constant_inertia else self.scalars["Q_g"]
        self.D = 0.0 if constant_inertia else self.scalars["D"]
        self.j0_const = self.scalars["j_mean"]

        self.dth = math.tau / n_steps
        th_grid = np.linspace(0.0, math.tau, 2 * n_steps + 1)
        (
            self.ds_dth,
            self.j_g,
            self.dj_dth,
            self.g_g,
            self.dg_dth,
        ) = self._eval_profiles(th_grid)

    def _eval_profiles(
        self, th: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a_v, sc, c_val = self.a_v, self.sc, self.c_val
        cs, sn = np.cos(th), np.sin(th)
        da = np.sqrt(0.25 - a_v * a_v * cs * cs)
        dda_dth = (a_v * a_v * cs * sn) / da
        ef = da * (da + sc)
        du_ratio = a_v * sn / (2.0 * da * da)
        def_dth = dda_dth * (2.0 * da + sc)
        dw = (a_v * cs * np.sqrt(ef) - a_v * sn * def_dth / (2.0 * np.sqrt(ef))) / ef
        m_rec = (sc / da) * (du_ratio * du_ratio / 4.0) + 2.0 * (self.gamma ** 2) * dw * dw
        ds_dth = np.sqrt(m_rec)
        if self.constant_inertia:
            j_val = np.full_like(th, self.j0_const)
            dj_dth = np.zeros_like(th)
        else:
            j_val = (sc / da) / c_val
            dj_dth = -(sc / c_val) * dda_dth / (da * da)
        return ds_dth, j_val, dj_dth, -a_v * cs, a_v * sn

    def read_leading(self, alpha: float, psi: float = 0.0) -> float:
        b0, b1, b2 = self.b
        r0, r1, r2 = self.rho
        return -0.75 * self.K * (b0 * b1 * b2) * (r0 * r1 * r2) * (alpha ** 6) * math.cos(psi)

    def write_leading_deriv(self, alpha: float) -> float:
        b0, b1, b2 = self.b
        r0, r1, r2 = self.rho
        rho_sum = r0 * r0 * r1 * r1 + r0 * r0 * r2 * r2 + r1 * r1 * r2 * r2
        return (self.K / (2.0 * self.S)) * (b0 * b1 * b2) * rho_sum * (alpha ** 5)

    def read_channel_exact(self, alpha: float, psi: float, m_torus: int = 8) -> Tuple[float, float]:
        g1 = np.linspace(0.0, math.tau, m_torus, endpoint=False)
        p0, p1 = np.meshgrid(g1, g1, indexing="ij")
        p0, p1 = p0.ravel(), p1.ravel()
        p2 = p0 + p1 + psi
        n_pts = p0.size

        A_a = np.vstack([
            self.rho[0] * np.exp(-1j * p0),
            self.rho[1] * np.exp(-1j * p1),
            self.rho[2] * np.exp(-1j * p2),
        ])
        p_a = np.zeros(n_pts, dtype=np.float64)
        dp = np.zeros(n_pts, dtype=np.float64)
        dA = np.zeros_like(A_a)
        dE = np.zeros(n_pts, dtype=np.float64)
        dth_na = np.zeros(n_pts, dtype=np.float64)

        b0, b1, b2 = float(self.b[0]), float(self.b[1]), float(self.b[2])
        w0, w1, w2 = float(self.omega[0]), float(self.omega[1]), float(self.omega[2])
        a2 = alpha * alpha
        dth = self.dth
        max_x = 0.0

        def rhs(idx: int, pa_s, Aa_s, dp_s, dA_s, dE_s):
            nonlocal max_x
            ds_d, j_s, dj_d, g_s = self.ds_dth[idx], self.j_g[idx], self.dj_dth[idx], self.g_g[idx]
            p_tot = pa_s + dp_s
            A_tot = Aa_s + dA_s
            x = 2.0 * a2 * dE_s
            if np.any(x >= 1.0 - 1e-12):
                raise RuntimeError(f"Read energy ceiling reached at alpha={alpha:.4g}")
            max_x = max(max_x, float(np.max(np.abs(x))))
            sq = np.sqrt(1.0 - x)
            d_inv_v = alpha * (x / (sq * (1.0 + sq)))

            fac_a = ds_d * alpha
            F_a = b0 * Aa_s[0].real + b1 * Aa_s[1].real + b2 * Aa_s[2].real
            dpa_dt = fac_a * F_a
            dAa_dt = np.empty_like(Aa_s)
            dAa_dt[0] = fac_a * (-1j * w0 * Aa_s[0] - b0 * j_s * pa_s)
            dAa_dt[1] = fac_a * (-1j * w1 * Aa_s[1] - b1 * j_s * pa_s)
            dAa_dt[2] = fac_a * (-1j * w2 * Aa_s[2] - b2 * j_s * pa_s)

            F_d = b0 * dA_s[0].real + b1 * dA_s[1].real + b2 * dA_s[2].real
            F_tot = F_a + F_d
            ddp_dt = ds_d * (alpha * F_d + d_inv_v * F_tot)

            ddA_dt = np.empty_like(dA_s)
            ddA_dt[0] = ds_d * (
                alpha * (-1j * w0 * dA_s[0] - b0 * j_s * dp_s)
                + d_inv_v * (-1j * w0 * A_tot[0] - b0 * j_s * p_tot)
            )
            ddA_dt[1] = ds_d * (
                alpha * (-1j * w1 * dA_s[1] - b1 * j_s * dp_s)
                + d_inv_v * (-1j * w1 * A_tot[1] - b1 * j_s * p_tot)
            )
            ddA_dt[2] = ds_d * (
                alpha * (-1j * w2 * dA_s[2] - b2 * j_s * dp_s)
                + d_inv_v * (-1j * w2 * A_tot[2] - b2 * j_s * p_tot)
            )

            ddE_dt = 0.5 * dj_d * (p_tot * p_tot)
            ddth_na_dt = ds_d * g_s * j_s * (alpha * dp_s + d_inv_v * p_tot)
            return dpa_dt, dAa_dt, ddp_dt, ddA_dt, ddE_dt, ddth_na_dt

        for step in range(self.n_steps):
            i0 = 2 * step
            ih = i0 + 1
            i1 = i0 + 2
            k1 = rhs(i0, p_a, A_a, dp, dA, dE)
            k2 = rhs(
                ih,
                p_a + 0.5 * dth * k1[0], A_a + 0.5 * dth * k1[1],
                dp + 0.5 * dth * k1[2], dA + 0.5 * dth * k1[3], dE + 0.5 * dth * k1[4],
            )
            k3 = rhs(
                ih,
                p_a + 0.5 * dth * k2[0], A_a + 0.5 * dth * k2[1],
                dp + 0.5 * dth * k2[2], dA + 0.5 * dth * k2[3], dE + 0.5 * dth * k2[4],
            )
            k4 = rhs(
                i1,
                p_a + dth * k3[0], A_a + dth * k3[1],
                dp + dth * k3[2], dA + dth * k3[3], dE + dth * k3[4],
            )
            c6 = dth / 6.0
            p_a += c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            A_a += c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            dp += c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            dA += c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            dE += c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            dth_na += c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])

        return float(np.mean(dth_na)), max_x

    def write_channel_tangent(self, alpha: float, m_torus: int = 6) -> Tuple[complex, complex]:
        g1 = np.linspace(0.0, math.tau, m_torus, endpoint=False)
        p0, p1, p2 = np.meshgrid(g1, g1, g1, indexing="ij")
        p0, p1, p2 = p0.ravel(), p1.ravel(), p2.ravel()
        n_pts = p0.size

        q0 = np.zeros(n_pts, dtype=np.float64)
        p0_s = np.zeros(n_pts, dtype=np.float64)
        A0 = np.vstack([
            self.rho[0] * np.exp(-1j * p0),
            self.rho[1] * np.exp(-1j * p1),
            self.rho[2] * np.exp(-1j * p2),
        ])
        dE0 = np.zeros(n_pts, dtype=np.float64)

        ql = np.zeros(n_pts, dtype=np.float64)
        pcl = np.zeros(n_pts, dtype=np.float64)
        Al = np.zeros_like(A0)
        dEl = np.zeros(n_pts, dtype=np.float64)

        b0, b1, b2 = float(self.b[0]), float(self.b[1]), float(self.b[2])
        w0, w1, w2 = float(self.omega[0]), float(self.omega[1]), float(self.omega[2])
        a2 = alpha * alpha
        dth = self.dth

        def rhs(idx: int, q0_, p0_, A0_, dE0_, ql_, pcl_, Al_, dEl_):
            ds_d = self.ds_dth[idx]
            j_s, dj_d = self.j_g[idx], self.dj_dth[idx]
            g_s, dg_d = self.g_g[idx], self.dg_dth[idx]

            x0 = 2.0 * a2 * dE0_
            if np.any(x0 >= 1.0 - 1e-12):
                raise RuntimeError(f"Write energy ceiling reached at alpha={alpha:.4g}")
            rad0 = 1.0 - x0
            inv_v0 = alpha / np.sqrt(rad0)
            inv_vl = (alpha ** 3) * dEl_ / (rad0 * np.sqrt(rad0))
            pl_tot = pcl_ + g_s

            F0 = b0 * A0_[0].real + b1 * A0_[1].real + b2 * A0_[2].real
            Fl = b0 * Al_[0].real + b1 * Al_[1].real + b2 * Al_[2].real

            fac0 = ds_d * inv_v0
            dq0_dt = fac0 * j_s * p0_
            dp0_dt = fac0 * F0
            dA0_dt = np.empty_like(A0_)
            dA0_dt[0] = fac0 * (-1j * w0 * A0_[0] - b0 * j_s * p0_)
            dA0_dt[1] = fac0 * (-1j * w1 * A0_[1] - b1 * j_s * p0_)
            dA0_dt[2] = fac0 * (-1j * w2 * A0_[2] - b2 * j_s * p0_)
            ddE0_dt = 0.5 * dj_d * (p0_ * p0_)

            dql_dt = ds_d * j_s * (inv_vl * p0_ + inv_v0 * pl_tot)
            dpcl_dt = ds_d * (inv_vl * F0 + inv_v0 * Fl)
            dAl_dt = np.empty_like(Al_)
            dAl_dt[0] = ds_d * (
                inv_vl * (-1j * w0 * A0_[0] - b0 * j_s * p0_)
                + inv_v0 * (-1j * w0 * Al_[0] - b0 * j_s * pl_tot)
            )
            dAl_dt[1] = ds_d * (
                inv_vl * (-1j * w1 * A0_[1] - b1 * j_s * p0_)
                + inv_v0 * (-1j * w1 * Al_[1] - b1 * j_s * pl_tot)
            )
            dAl_dt[2] = ds_d * (
                inv_vl * (-1j * w2 * A0_[2] - b2 * j_s * p0_)
                + inv_v0 * (-1j * w2 * Al_[2] - b2 * j_s * pl_tot)
            )
            ddEl_dt = dj_d * p0_ * pl_tot + j_s * p0_ * dg_d
            return dq0_dt, dp0_dt, dA0_dt, ddE0_dt, dql_dt, dpcl_dt, dAl_dt, ddEl_dt

        for step in range(self.n_steps):
            i0 = 2 * step
            ih = i0 + 1
            i1 = i0 + 2
            k1 = rhs(i0, q0, p0_s, A0, dE0, ql, pcl, Al, dEl)
            k2 = rhs(
                ih,
                q0 + 0.5 * dth * k1[0], p0_s + 0.5 * dth * k1[1],
                A0 + 0.5 * dth * k1[2], dE0 + 0.5 * dth * k1[3],
                ql + 0.5 * dth * k1[4], pcl + 0.5 * dth * k1[5],
                Al + 0.5 * dth * k1[6], dEl + 0.5 * dth * k1[7],
            )
            k3 = rhs(
                ih,
                q0 + 0.5 * dth * k2[0], p0_s + 0.5 * dth * k2[1],
                A0 + 0.5 * dth * k2[2], dE0 + 0.5 * dth * k2[3],
                ql + 0.5 * dth * k2[4], pcl + 0.5 * dth * k2[5],
                Al + 0.5 * dth * k2[6], dEl + 0.5 * dth * k2[7],
            )
            k4 = rhs(
                i1,
                q0 + dth * k3[0], p0_s + dth * k3[1],
                A0 + dth * k3[2], dE0 + dth * k3[3],
                ql + dth * k3[4], pcl + dth * k3[5],
                Al + dth * k3[6], dEl + dth * k3[7],
            )
            c6 = dth / 6.0
            q0 += c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            p0_s += c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            A0 += c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            dE0 += c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            ql += c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            pcl += c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
            Al += c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])
            dEl += c6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7])

        rot = np.exp(1j * self.omega * alpha * self.S)[:, None]
        A0_r = A0 * rot
        Al_r = Al * rot
        B0_r = (A0 + self.b[:, None] * q0[None, :]) * rot
        Bl_r = (Al + self.b[:, None] * ql[None, :]) * rot

        A0_t = A0_r - np.mean(A0_r, axis=1, keepdims=True)
        Al_t = Al_r - np.mean(Al_r, axis=1, keepdims=True)
        B0_t = B0_r - np.mean(B0_r, axis=1, keepdims=True)
        Bl_t = Bl_r - np.mean(Bl_r, axis=1, keepdims=True)

        dk3_sh = complex(np.mean(
            Al_t[0] * A0_t[1] * np.conj(A0_t[2])
            + A0_t[0] * Al_t[1] * np.conj(A0_t[2])
            + A0_t[0] * A0_t[1] * np.conj(Al_t[2])
        ))
        dk3_un = complex(np.mean(
            Bl_t[0] * B0_t[1] * np.conj(B0_t[2])
            + B0_t[0] * Bl_t[1] * np.conj(B0_t[2])
            + B0_t[0] * B0_t[1] * np.conj(Bl_t[2])
        ))
        return dk3_sh, dk3_un


# ---------------------------------------------------------------------------
# 3. Axisymmetric No-Slip Wall Boundary Layer & Shell Clearance (Theorem A4)
# ---------------------------------------------------------------------------

def wall_boundary_layer(
    R_mm: float,
    gamma: float,
    U_ms: float,
    nu_m2s: float,
    rho_kgm3: float,
    n_pts: int = 2048,
) -> Dict[str, float]:
    """Axisymmetric Thwaites momentum-integral laminar boundary layer along the ellipsoidal
    wall from north-pole stagnation point (phi=pi/2) to equator (phi=0) under the exact
    Theorem A4 slip speed U_e(phi) = U * cos(phi) * sqrt((sin(phi)/gamma)^2 + cos^2(phi)).
    """
    R_m = R_mm * 1e-3
    H_m = R_m * gamma
    phi = np.linspace(0.5 * math.pi, 0.0, n_pts)
    r = R_m * np.cos(phi)
    ds_dphi = np.hypot(-R_m * np.sin(phi), H_m * np.cos(phi))
    s_w = np.zeros(n_pts)
    s_w[1:] = np.cumsum(0.5 * (ds_dphi[:-1] + ds_dphi[1:]) * np.abs(np.diff(phi)))
    L_pole_to_eq = float(s_w[-1])

    U_e = U_ms * np.cos(phi) * np.sqrt((np.sin(phi) / gamma) ** 2 + np.cos(phi) ** 2)
    I_eq = float(np.trapezoid((r ** 2) * (U_e ** 5), s_w))
    theta_eq = math.sqrt(0.45 * nu_m2s * I_eq / ((R_m ** 2) * (U_ms ** 6)))

    # At equator dU_e/ds = 0 -> zero local pressure gradient -> H12 = 2.59, delta_99 / theta = 7.40
    delta_star_eq_mm = 2.59 * theta_eq * 1e3
    delta_99_eq_mm = 7.40 * theta_eq * 1e3

    # Homann axisymmetric stagnation-point 99% layer at pole (a_stag = U / H)
    delta_99_pole_mm = 2.40 * math.sqrt(nu_m2s * H_m / U_ms) * 1e3

    Re_R = U_ms * R_m / nu_m2s
    Re_L = U_ms * L_pole_to_eq / nu_m2s
    dp_well_Pa = rho_kgm3 * (U_ms ** 2) / (8.0 * gamma * gamma)
    mu_Pas = nu_m2s * rho_kgm3
    dp_visc_Pa = 4.0 * mu_Pas * U_ms * (4.0 * gamma + 1.0 / gamma) / R_m

    return {
        "Re_R": Re_R,
        "Re_D": 2.0 * Re_R,
        "Re_L": Re_L,
        "L_pole_to_eq_mm": L_pole_to_eq * 1e3,
        "theta_eq_mm": theta_eq * 1e3,
        "delta_star_eq_mm": delta_star_eq_mm,
        "delta_99_eq_mm": delta_99_eq_mm,
        "delta_99_pole_mm": delta_99_pole_mm,
        "dp_well_Pa": dp_well_Pa,
        "dp_visc_Pa": dp_visc_Pa,
    }


def shell_geometry_mm(R_mm: float, gamma: float, c_val: float) -> Dict[str, float]:
    H_mm = R_mm * gamma
    a_v = math.sqrt(0.25 - c_val)
    sc = math.sqrt(c_val)
    r_in = R_mm * math.sqrt(0.5 - a_v)
    r_out = R_mm * math.sqrt(0.5 + a_v)
    r_star = R_mm / math.sqrt(2.0)
    z_max = H_mm * math.sqrt(1.0 - 2.0 * sc)
    r_at_zmax = R_mm * (c_val ** 0.25)
    z_wall_at_zmax = H_mm * math.sqrt(1.0 - sc)
    d_eq = R_mm - r_out
    d_pole_vert = z_wall_at_zmax - z_max
    V_ell_mm3 = (4.0 / 3.0) * math.pi * R_mm * R_mm * H_mm
    R_null_mm = R_mm * math.sqrt(2.0 / 3.0)
    return {
        "R_mm": R_mm,
        "H_mm": H_mm,
        "cavity_height_mm": 2.0 * H_mm,
        "gamma": gamma,
        "c": c_val,
        "a": a_v,
        "r_in_mm": r_in,
        "r_star_mm": r_star,
        "r_out_mm": r_out,
        "z_max_mm": z_max,
        "r_at_zmax_mm": r_at_zmax,
        "d_eq_mm": d_eq,
        "d_pole_vert_mm": d_pole_vert,
        "V_ell_mm3": V_ell_mm3,
        "R_null_mm": R_null_mm,
        "r_star_null_mm": r_star * math.sqrt(2.0 / 3.0),
        "r_out_null_mm": r_out * math.sqrt(2.0 / 3.0),
        "r_in_null_mm": r_in * math.sqrt(2.0 / 3.0),
    }


def c_for_clearance(R_mm: float, d_req_mm: float) -> float:
    x = 1.0 - d_req_mm / R_mm
    u_max = x * x
    if u_max <= 0.5:
        return 0.25
    a = u_max - 0.5
    return 0.25 - a * a


# ---------------------------------------------------------------------------
# 4. Sensor Noise & Coherent-Cycle Analysis (Benchtop Sensors)
# ---------------------------------------------------------------------------

def sensor_snr_table(
    K: float,
    S: float,
    b: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rho: Tuple[float, float, float] = (0.60, 0.60, 0.60),
    ell: float = 0.25,
    alphas: List[float] = None,
    snr_target: float = 10.0,
) -> List[Dict[str, float]]:
    if alphas is None:
        alphas = [0.03, 0.05, 0.08, 0.10, 0.114]

    # Benchtop sensor noise floors:
    # 1. Optical Vernier seam encoder: sigma = 2.0e-6 rad/cycle
    # 2. Optical quadrature encoder:   sigma = 10.0e-6 rad/cycle
    # 3. ADS1256 24-bit ADC (21-bit ENOB): sigma = 2^(-21) = 4.768e-7 FS/cycle
    # 4. MEMS differential pressure sensor (125 Pa FS):
    #    - Narrowband lock-in floor: 0.01 Pa RMS -> sigma_norm = 8.0e-5 FS
    #    - Wideband 10 Hz floor:     0.05 Pa RMS -> sigma_norm = 4.0e-4 FS
    #    For triple cumulant kappa_3 = <A0 A1 A2*>, per-cycle noise scales by sqrt(r0^2 r1^2 + r0^2 r2^2 + r1^2 r2^2)
    sigma_vernier = 2.0e-6
    sigma_quad = 10.0e-6
    sigma_adc_raw = 2.0 ** (-21)
    r0, r1, r2 = rho
    rho_rms_factor = math.sqrt(r0 * r0 * r1 * r1 + r0 * r0 * r2 * r2 + r1 * r1 * r2 * r2)
    sigma_mems_nb = 8.0e-5 * rho_rms_factor
    sigma_mems_wb = 4.0e-4 * rho_rms_factor

    prod_b = b[0] * b[1] * b[2]
    prod_rho = r0 * r1 * r2
    rho_sum = r0 * r0 * r1 * r1 + r0 * r0 * r2 * r2 + r1 * r1 * r2 * r2

    rows = []
    for alpha in alphas:
        read_amp = -0.75 * K * prod_b * prod_rho * (alpha ** 6)
        write_deriv = (K / (2.0 * S)) * prod_b * rho_sum * (alpha ** 5)
        write_amp = ell * write_deriv

        snr1_vernier = abs(read_amp) / sigma_vernier
        snr1_quad = abs(read_amp) / sigma_quad
        snr1_adc = abs(write_amp) / sigma_adc_raw
        snr1_mems_nb = abs(write_amp) / sigma_mems_nb
        snr1_mems_wb = abs(write_amp) / sigma_mems_wb

        rows.append({
            "alpha": alpha,
            "read_leading_rad": read_amp,
            "write_deriv_dk3_dl": write_deriv,
            "write_leading_k3": write_amp,
            "read_snr1_vernier_2urad": snr1_vernier,
            "read_ncoh_vernier_2urad": max(1, math.ceil((snr_target / snr1_vernier) ** 2)),
            "read_snr1_quad_10urad": snr1_quad,
            "read_ncoh_quad_10urad": max(1, math.ceil((snr_target / snr1_quad) ** 2)),
            "write_snr1_adc_21bit": snr1_adc,
            "write_ncoh_adc_21bit": max(1, math.ceil((snr_target / snr1_adc) ** 2)),
            "write_snr1_mems_nb": snr1_mems_nb,
            "write_ncoh_mems_nb": max(1, math.ceil((snr_target / snr1_mems_nb) ** 2)),
            "write_snr1_mems_wb": snr1_mems_wb,
            "write_ncoh_mems_wb": max(1, math.ceil((snr_target / snr1_mems_wb) ** 2)),
        })
    return rows


# ---------------------------------------------------------------------------
# 5. Main Execution & Export
# ---------------------------------------------------------------------------

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    gammas = [0.30, 0.45, 0.60, 0.75, 1.00, 1.50, 2.00, 3.00]
    cs = [0.1875, 0.12, 0.08, 0.05, 0.03, 0.02, 0.01]

    # 1. Full 8 x 7 scalar sweep
    grid_rows: List[Dict[str, float]] = []
    max_rec_rel = 0.0
    max_scale_rel = 0.0
    max_conv_rel = 0.0

    for g in gammas:
        for c in cs:
            sc = compute_paired_scalars(1.0, 1.0, g, c, n_grid=4096)
            sc["P_a"] = normalized_period_P(c)
            grid_rows.append(sc)
            max_rec_rel = max(max_rec_rel, sc["reciprocity_rel_err"])

    # Verify verify.py reference shells (a in {0.15, 0.30, 0.42}, R=2.35, H=1.35) to < 1e-11
    ref_checks = []
    for a_sh in [0.15, 0.30, 0.42]:
        c_sh = 0.25 - a_sh * a_sh
        s1 = compute_paired_scalars(1.0, 2.35, 1.35, c_sh, n_grid=2048)
        s2 = compute_paired_scalars(2.7, 2.35 * 1.8, 1.35 * 1.8, c_sh, n_grid=2048)
        assert s1["reciprocity_abs_err"] < 1e-11
        assert abs(s1["K"] - s2["K"]) < 1e-11
        ref_checks.append({
            "a": a_sh, "c": c_sh, "S": s1["S"], "K": s1["K"],
            "Q_g": s1["Q_g"], "D": s1["D"],
            "reciprocity_abs_err": s1["reciprocity_abs_err"],
            "scale_abs_err": abs(s1["K"] - s2["K"]),
        })

    # Scale invariance and grid convergence on design sweep
    for g in [0.75, 1.50, 2.00, 3.00]:
        for c in [0.1875, 0.12, 0.05, 0.01]:
            s4 = compute_paired_scalars(1.0, 1.0, g, c, n_grid=4096)
            s_scaled = compute_paired_scalars(2.7, 15.0, 15.0 * g, c, n_grid=4096)
            s8 = compute_paired_scalars(1.0, 1.0, g, c, n_grid=8192)
            max_scale_rel = max(max_scale_rel, abs(s4["K"] - s_scaled["K"]) / s4["K"])
            max_conv_rel = max(max_conv_rel, abs(s4["K"] - s8["K"]) / s4["K"])

    ctrl_res = verify_constant_inertia_control()

    # Write CSV grid
    csv_path = DATA_DIR / "a12_scalar_grid.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)

    # 2. Boundary-layer constrained optimization across gamma at R = 15.0 mm
    R_opt = 15.0
    fluids = {
        "DI_water_25C": {"rho": 997.0, "mu": 0.890e-3, "nu": 8.93e-7, "chi_m": -9.04e-6},
        "MnCl2_1.5M_25C": {"rho": 1152.0, "mu": 1.65e-3, "nu": 1.43e-6, "chi_m": 2.74e-4},
    }
    bl_sweep = []
    for g in [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]:
        for Re_R in [2500, 3500]:
            U_w = Re_R * fluids["DI_water_25C"]["nu"] / (R_opt * 1e-3)
            U_m = Re_R * fluids["MnCl2_1.5M_25C"]["nu"] / (R_opt * 1e-3)
            bl_w = wall_boundary_layer(R_opt, g, U_w, fluids["DI_water_25C"]["nu"], fluids["DI_water_25C"]["rho"])
            bl_m = wall_boundary_layer(R_opt, g, U_m, fluids["MnCl2_1.5M_25C"]["nu"], fluids["MnCl2_1.5M_25C"]["rho"])
            c_min = c_for_clearance(R_opt, bl_w["delta_99_eq_mm"])
            sc_min = compute_paired_scalars(1.0, 1.0, g, c_min, n_grid=4096)
            bl_sweep.append({
                "gamma": g,
                "H_mm": R_opt * g,
                "stack_mm": 2.0 * (R_opt * g + 10.0),
                "Re_R": Re_R,
                "U_water_ms": U_w,
                "U_mncl2_ms": U_m,
                "delta_99_eq_mm": bl_w["delta_99_eq_mm"],
                "delta_star_eq_mm": bl_w["delta_star_eq_mm"],
                "delta_99_pole_mm": bl_w["delta_99_pole_mm"],
                "Re_L": bl_w["Re_L"],
                "c_clear_d99": c_min,
                "K_clear_d99": sc_min["K"],
                "K_over_S_clear_d99": sc_min["K_over_S"],
                "dp_well_water_Pa": bl_w["dp_well_Pa"],
                "dp_well_mncl2_Pa": bl_m["dp_well_Pa"],
            })

    # 3. Chosen design point: R = 15.0 mm, gamma = 2.00 (H = 30.0 mm), c = 0.12, Re_R = 3500
    g_opt, c_opt, Re_opt = 2.00, 0.12, 3500
    sc_opt = compute_paired_scalars(1.0, 1.0, g_opt, c_opt, n_grid=8192)
    geom_opt = shell_geometry_mm(R_opt, g_opt, c_opt)
    U_w_opt = Re_opt * fluids["DI_water_25C"]["nu"] / (R_opt * 1e-3)
    U_m_opt = Re_opt * fluids["MnCl2_1.5M_25C"]["nu"] / (R_opt * 1e-3)
    bl_w_opt = wall_boundary_layer(R_opt, g_opt, U_w_opt, fluids["DI_water_25C"]["nu"], fluids["DI_water_25C"]["rho"])
    bl_m_opt = wall_boundary_layer(R_opt, g_opt, U_m_opt, fluids["MnCl2_1.5M_25C"]["nu"], fluids["MnCl2_1.5M_25C"]["rho"])
    P_opt = normalized_period_P(c_opt)
    T_w_opt = (R_opt * 1e-3 * g_opt) * P_opt / U_w_opt
    T_m_opt = (R_opt * 1e-3 * g_opt) * P_opt / U_m_opt

    # 4. Exact Arc-ODE verification at design point (gamma=2.00, c=0.12)
    ode_opt = ExactA12ArcODE(g_opt, c_opt, b=(1.0, 1.0, 1.0), rho=(0.60, 0.60, 0.60), omega=(1.0, 1.3, 1.8), n_steps=512)
    a1, a2 = 5e-4, 1e-3
    lr_log = math.log(a2 / a1)
    r1_0, _ = ode_opt.read_channel_exact(a1, 0.0, m_torus=8)
    r1_90, _ = ode_opt.read_channel_exact(a1, 0.5 * math.pi, m_torus=8)
    r2_0, _ = ode_opt.read_channel_exact(a2, 0.0, m_torus=8)
    r2_90, _ = ode_opt.read_channel_exact(a2, 0.5 * math.pi, m_torus=8)
    lr1, lr2 = ode_opt.read_leading(a1, 0.0), ode_opt.read_leading(a2, 0.0)
    rem_r1, rem_r2 = math.hypot(r1_0 - lr1, r1_90), math.hypot(r2_0 - lr2, r2_90)

    w1_sh, w1_un = ode_opt.write_channel_tangent(a1, m_torus=6)
    w2_sh, w2_un = ode_opt.write_channel_tangent(a2, m_torus=6)
    lw1, lw2 = ode_opt.write_leading_deriv(a1), ode_opt.write_leading_deriv(a2)
    rem_w1, rem_w2 = abs(w1_sh - lw1), abs(w2_sh - lw2)

    sl_rs = math.log(abs(r2_0) / abs(r1_0)) / lr_log
    sl_re = math.log(rem_r2 / rem_r1) / lr_log
    sl_ws = math.log(abs(w2_sh.real) / abs(w1_sh.real)) / lr_log
    sl_we = math.log(rem_w2 / rem_w1) / lr_log
    sl_wu = math.log(abs(w2_un) / abs(w1_un)) / lr_log
    assert abs(sl_rs - 6.0) < 0.02 and sl_re > 6.95
    assert abs(sl_ws - 5.0) < 0.03 and sl_we > 5.95
    assert r1_0 < 0.0 and w1_sh.real > 0.0  # Exact sign opposition

    # Pairwise blindness check (each rho_m = 0 individually)
    blind_max = 0.0
    for drop_i in range(3):
        rho_d = [0.60, 0.60, 0.60]
        rho_d[drop_i] = 0.0
        ode_b = ExactA12ArcODE(g_opt, c_opt, rho=tuple(rho_d), n_steps=256)
        rb, _ = ode_b.read_channel_exact(0.01, 0.0, m_torus=8)
        blind_max = max(blind_max, abs(rb))
    assert blind_max < 1e-18

    # Constant-inertia ODE null check
    ode_null = ExactA12ArcODE(g_opt, c_opt, constant_inertia=True, n_steps=256)
    r_null_ode, _ = ode_null.read_channel_exact(0.01, 0.0, m_torus=8)
    assert abs(r_null_ode) < 1e-18

    # Weak-coupling finite-alpha purity verification (b=0.05, rho=12.0 => b*rho=0.60, slow modes omega*S=(0.10,0.13,0.18))
    S_opt = sc_opt["S"]
    ode_weak = ExactA12ArcODE(
        g_opt, c_opt,
        b=(0.05, 0.05, 0.05),
        rho=(12.0, 12.0, 12.0),
        omega=(0.10 / S_opt, 0.13 / S_opt, 0.18 / S_opt),
        n_steps=256,
    )
    weak_purity = []
    for alpha in [0.03, 0.05, 0.08, 0.10]:
        rw0, mxw = ode_weak.read_channel_exact(alpha, 0.0, m_torus=8)
        rw90, _ = ode_weak.read_channel_exact(alpha, 0.5 * math.pi, m_torus=8)
        ww_sh, ww_un = ode_weak.write_channel_tangent(alpha, m_torus=6)
        lrw = ode_weak.read_leading(alpha, 0.0)
        lww = ode_weak.write_leading_deriv(alpha)
        weak_purity.append({
            "alpha": alpha,
            "read_leading_rad": lrw,
            "read_ode_psi0": rw0,
            "read_trunc_ratio": math.hypot(rw0 - lrw, rw90) / abs(lrw),
            "write_leading_deriv": lww,
            "write_ode_deriv_real": ww_sh.real,
            "write_trunc_ratio": abs(ww_sh - lww) / abs(lww),
            "unshifted_to_shifted_ratio": abs(ww_un) / abs(lww),
            "max_energy_ratio": mxw,
        })

    # 5. Sensor SNR / N_coh tables for design point and reference benchmarks
    sc_ref_base = compute_paired_scalars(1.0, 1.0, 0.75, 0.1875, n_grid=4096)
    sc_ref_opt = compute_paired_scalars(1.0, 1.0, 0.75, 0.05, n_grid=4096)
    snr_opt = sensor_snr_table(sc_opt["K"], sc_opt["S"])
    snr_ref_base = sensor_snr_table(sc_ref_base["K"], sc_ref_base["S"])
    snr_ref_opt = sensor_snr_table(sc_ref_opt["K"], sc_ref_opt["S"])

    # 6. Gate G1-G4 physical predictions at the chosen design point
    # Gate G1: Midplane pressure minimum at r_* = 10.607 mm, equal-area split (A_in/A_tot = 0.5)
    # Gate G2: Triodos carry trit plateaus (0, dP/3, 2dP/3), Kelvin bias window (dP/3, 2dP/3] & (0, dP/3]
    #   With 1.5M MnCl2 (chi_m = +2.74e-4) and dP = 30.0 Pa:
    #   Trit levels: 0.0, 10.0, 20.0 Pa; peak bilateral margin = dP/6 = 5.0 Pa
    #   Required Delta(B^2) to shift between NOR midpoint (5 Pa) and NAND midpoint (15 Pa):
    #   Delta P_B = 10.0 Pa => Delta(B^2) = 2 * mu_0 * 10.0 / 2.74e-4 = 0.0917 T^2 (e.g., B = 0.303 T)
    mu0 = 4.0 * math.pi * 1e-7
    chi_mncl2 = fluids["MnCl2_1.5M_25C"]["chi_m"]
    dP_logic = 30.0
    dB2_switch = 2.0 * mu0 * (dP_logic / 3.0) / chi_mncl2
    B_switch = math.sqrt(dB2_switch)
    # Gate G3: Thermomagnetic vorticity drive in 1.5M MnCl2, T_H = 318 K, T_C = 288 K (dT = 30 K)
    T_H, T_C = 318.0, 288.0
    eta_carnot = 1.0 - T_C / T_H
    dchi_dT = -chi_mncl2 / 298.0  # Curie law
    dB2_rad = 0.20  # T^2 radial |B|^2 contrast from coaxial N52 ring (B=0.47 T wall to 0.14 T core)
    # Theorem A7(a) eq. (eq:axi_curl): |curl f_K| at r = r_* = (1/(mu_0 R^2)) * (dchi/dz) * (dphi/du) * r_*
    dchi_dz = abs(dchi_dT) * (T_H - T_C) / (2.0 * R_opt * 1e-3 * g_opt)
    curl_fK_rstar = (1.0 / (mu0 * (R_opt * 1e-3) ** 2)) * dchi_dz * dB2_rad * (geom_opt["r_star_mm"] * 1e-3)
    dP_kelvin_tm = 0.5 * abs(dchi_dT) * (T_H - T_C) * dB2_rad / mu0

    summary = {
        "verification": {
            "ref_shells_verify_py": ref_checks,
            "max_reciprocity_rel_err_grid": max_rec_rel,
            "max_scale_invariance_rel_err": max_scale_rel,
            "max_grid_convergence_rel_err_4096_vs_8192": max_conv_rel,
            "constant_inertia_control": ctrl_res,
            "design_point_arc_ode": {
                "gamma": g_opt,
                "c": c_opt,
                "alpha_pair": [a1, a2],
                "slope_read_signal": sl_rs,
                "slope_read_remainder": sl_re,
                "slope_write_signal": sl_ws,
                "slope_write_remainder": sl_we,
                "slope_write_unshifted": sl_wu,
                "pairwise_blindness_max_abs_read": blind_max,
                "null_cylinder_ode_read": r_null_ode,
                "sign_opposition_verified": bool(r1_0 < 0.0 and w1_sh.real > 0.0),
                "weak_coupling_purity_scan": weak_purity,
            },
        },
        "design_point": {
            "geometry": geom_opt,
            "scalars": sc_opt,
            "Re_R": Re_opt,
            "P_a": P_opt,
            "water": {**bl_w_opt, "U_ms": U_w_opt, "T_turn_s": T_w_opt, "f_turn_Hz": 1.0 / T_w_opt},
            "mncl2": {**bl_m_opt, "U_ms": U_m_opt, "T_turn_s": T_m_opt, "f_turn_Hz": 1.0 / T_m_opt},
            "gains_vs_reference_point": {
                "K_vs_paper_at_g075_c01875": sc_opt["K"] / sc_ref_base["K"],
                "K_vs_paper_at_g075_c005": sc_opt["K"] / sc_ref_opt["K"],
            },
        },
        "gates": {
            "G1": {
                "r_star_mm": geom_opt["r_star_mm"],
                "dp_well_water_Pa": bl_w_opt["dp_well_Pa"],
                "dp_well_mncl2_Pa": bl_m_opt["dp_well_Pa"],
                "dp_r_out_minus_r_star_water_Pa": 4.0 * (sc_opt["a"] ** 2) * bl_w_opt["dp_well_Pa"],
                "dp_r_out_minus_r_star_mncl2_Pa": 4.0 * (sc_opt["a"] ** 2) * bl_m_opt["dp_well_Pa"],
                "mems_sigma_Pa": 0.05,
                "snr1_water": bl_w_opt["dp_well_Pa"] / 0.05,
                "snr1_mncl2": bl_m_opt["dp_well_Pa"] / 0.05,
            },
            "G2": {
                "dP_logic_Pa": dP_logic,
                "trit_levels_Pa": [0.0, dP_logic / 3.0, 2.0 * dP_logic / 3.0],
                "nor_midpoint_Pa": dP_logic / 6.0,
                "nand_midpoint_Pa": dP_logic / 2.0,
                "peak_bilateral_margin_Pa": dP_logic / 6.0,
                "dB2_nor_to_nand_T2": dB2_switch,
                "B_switch_T": B_switch,
                "mordell_uniform_tolerance_turns": 1.0 / 8.0,
                "undivided_12_tolerance_turns": 1.0 / 24.0,
            },
            "G3": {
                "T_H_K": T_H,
                "T_C_K": T_C,
                "dT_K": T_H - T_C,
                "carnot_bound": eta_carnot,
                "dB2_radial_T2": dB2_rad,
                "kelvin_buoyancy_head_Pa": dP_kelvin_tm,
                "azimuthal_curl_fK_at_rstar_N_m4": curl_fK_rstar,
            },
            "G4": {
                "snr_table_design_point": snr_opt,
                "snr_table_paper_at_g075_c01875": snr_ref_base,
                "snr_table_paper_at_g075_c005": snr_ref_opt,
            },
        },
        "boundary_layer_sweep": bl_sweep,
        "scalar_grid": grid_rows,
    }

    json_path = DATA_DIR / "a12_sweep_results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print concise executive verification report
    print("PASS: All Theorem A12 paired-chart, reciprocity, scale-invariance, and Arc-ODE checks succeeded.")
    print(f"Grid reciprocity max rel err:  {max_rec_rel:.3e}")
    print(f"Scale invariance max rel err:  {max_scale_rel:.3e}")
    print(f"Grid convergence 4096 vs 8192: {max_conv_rel:.3e}")
    print(f"Arc-ODE slopes @ (g={g_opt}, c={c_opt}): read={sl_rs:.4f} (rem {sl_re:.3f}), write={sl_ws:.4f} (rem {sl_we:.3f}, unsh {sl_wu:.3f})")
    print(f"Design point: R={R_opt}mm, gamma={g_opt}, H={geom_opt['H_mm']}mm, c={c_opt}, K={sc_opt['K']:.3f}, S={sc_opt['S']:.4f}, Q_g={sc_opt['Q_g']:.3f}, D={sc_opt['D']:.3f}")
    print(f"Clearance d_eq={geom_opt['d_eq_mm']:.3f}mm vs delta_99={bl_w_opt['delta_99_eq_mm']:.3f}mm (delta*={bl_w_opt['delta_star_eq_mm']:.3f}mm) at Re_R={Re_opt}")
    print(f"G1 dp_well: Water={bl_w_opt['dp_well_Pa']:.2f} Pa (SNR1={bl_w_opt['dp_well_Pa']/0.05:.1f}), MnCl2={bl_m_opt['dp_well_Pa']:.2f} Pa (SNR1={bl_m_opt['dp_well_Pa']/0.05:.1f})")
    print(f"G2 switch dB^2={dB2_switch:.4f} T^2 (B={B_switch:.3f} T), trit step=10.0 Pa, peak margin=5.0 Pa")
    print(f"G3 Carnot bound={eta_carnot:.4f}, Kelvin buoyancy head={dP_kelvin_tm:.2f} Pa, |curl f_K|(r*)={curl_fK_rstar:.1f} N/m^4")
    print("\nG4 SNR & N_coh at design point (gamma=2.00, c=0.12, K=353.15, S=6.7357):")
    for row in snr_opt:
        print(
            f"  alpha={row['alpha']:.3f} | |R|={abs(row['read_leading_rad']):.3e} rad "
            f"(N_2u={row['read_ncoh_vernier_2urad']:6d}, N_10u={row['read_ncoh_quad_10urad']:7d}) | "
            f"|W|={row['write_leading_k3']:.3e} "
            f"(N_21b={row['write_ncoh_adc_21bit']:5d}, N_memsNB={row['write_ncoh_mems_nb']:6d}, N_memsWB={row['write_ncoh_mems_wb']:8d})"
        )
    print(f"\nSaved {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
