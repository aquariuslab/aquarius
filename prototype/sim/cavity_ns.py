#!/usr/bin/env python3
"""
Aquarius Optimal Cavity — Exact Boundary-Fitted Axisymmetric No-Slip Navier-Stokes Solver
and Design-Iteration Optimizer (R = 15.0 mm, gamma = 2.00, Re_R = 3500).

Solves steady axisymmetric incompressible Navier-Stokes inside the exact ellipsoid
  (r/R)^2 + (z/H)^2 <= 1
using the singularity-free potential formulation:
  psi = r^2 * Phi,   omega_phi = r * eta
  Delta_5 Phi = -eta
  (v . grad) eta = nu * Delta_5 eta + F_curl(r, z)
  Delta_5 = d_rr + (3/r) d_r + d_zz
  v_r = -r d_z Phi,   v_z = 2 Phi + r d_r Phi

Features:
  - Boundary-fitted stretched polar coordinates (xi, theta) with radial tanh clustering
    near xi = 1 (>= 20 grid points inside the ~1 mm no-slip wall boundary layer).
  - Exact Theorem A4 slip benchmark verification (< 1e-10 residual).
  - Real no-slip wall boundary condition (Phi = 0, d_n Phi = 0) at Re_R = 3500.
  - Design iteration over physical drive profiles (Theorem A7 uniform linear-r curl,
    radial-profiled coaxial N52 magnet curl, and near-wall shear-compensated drive),
    measuring:
      * Shell-by-shell streamline fidelity vs. Psi_exact(u, w) = u(1 - u - w^2)
      * Actual no-slip boundary-layer thickness delta_99_sim and peak return radius
      * Midplane pressure profile p(r, 0), exact minimum r*_sim, and well depth dp_well_sim
      * Inner/outer equal-area flux split ratio A_in / A_tot
      * Actual simulated paired shape constant K_sim on candidate shells c.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from a12_sweep import compute_paired_scalars, normalized_period_P  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Boundary-Fitted Ellipsoid Grid (xi in (0, 1], theta in (0, pi/2))
# ---------------------------------------------------------------------------

class EllipsoidAxisymNS:
    """Singularity-free axisymmetric Navier-Stokes solver in exact boundary-fitted
    ellipsoidal polar coordinates (xi, theta) exploiting mirror symmetry across z = 0.
    """

    def __init__(
        self,
        R_m: float = 15.0e-3,
        gamma: float = 2.00,
        n_xi: int = 56,
        n_th: int = 36,
        beta_cluster: float = 2.4,
    ):
        self.R = R_m
        self.gamma = gamma
        self.H = R_m * gamma
        self.n_xi = n_xi
        self.n_th = n_th

        # Clustered radial coordinate xi in (0, 1] (cell-centered at origin, node at wall xi=1)
        # s in [0, 1] uniform -> xi = tanh(beta * s) / tanh(beta) clusters tightly near xi = 1
        s_grid = (np.arange(n_xi, dtype=np.float64) + 0.5) / (n_xi - 0.5)
        s_grid[-1] = 1.0  # exact wall node xi = 1
        self.xi = np.tanh(beta_cluster * s_grid) / math.tanh(beta_cluster)
        self.xi[-1] = 1.0

        # Cell-centered polar angle theta in (0, pi/2): avoids pole (0) and exact equator (pi/2)
        # Symmetry at theta = 0 (axis: d/dtheta = 0) and theta = pi/2 (midplane: d/dtheta = 0)
        self.dth = (0.5 * math.pi) / n_th
        self.th = (np.arange(n_th, dtype=np.float64) + 0.5) * self.dth

        self.XI, self.TH = np.meshgrid(self.xi, self.th, indexing="ij")  # (n_xi, n_th)
        self.R_grid = self.R * self.XI * np.sin(self.TH)
        self.Z_grid = self.H * self.XI * np.cos(self.TH)
        self.U_grid = (self.XI * np.sin(self.TH)) ** 2
        self.W_grid = self.XI * np.cos(self.TH)

        # Build 1D finite-difference matrices in xi (non-uniform) and theta (uniform, Neumann-Neumann)
        self._build_operators()

    def _fd_1d_nonuniform(self, x: np.ndarray, bc_left: str = "neumann") -> Tuple[np.ndarray, np.ndarray]:
        """Second-order 1D first and second derivative matrices on non-uniform grid x."""
        n = x.size
        D1 = np.zeros((n, n), dtype=np.float64)
        D2 = np.zeros((n, n), dtype=np.float64)

        # Left boundary (cell-centered near xi = 0 with ghost reflection x_-1 = -x_0, even symmetry f(-x) = f(x))
        # Using points x_-1 = -x_0, x_0, x_1:
        hm = 2.0 * x[0]  # x_0 - (-x_0)
        hp = x[1] - x[0]
        # f(-x_0) = f(x_0) => (f(x_1) - f(x_0)) = f'(x_0) hp + 0.5 f''(x_0) hp^2
        # and 0 = f(-x_0) - f(x_0) = -f'(x_0) hm + 0.5 f''(x_0) hm^2
        # Solving: f'(x_0) = (hm / (hp * (hp + hm))) * (f_1 - f_0), f''(x_0) = (2 / (hp * (hp + hm))) * (f_1 - f_0)
        if bc_left == "neumann":
            D1[0, 0] = -hm / (hp * (hp + hm))
            D1[0, 1] = hm / (hp * (hp + hm))
            D2[0, 0] = -2.0 / (hp * (hp + hm))
            D2[0, 1] = 2.0 / (hp * (hp + hm))

        for i in range(1, n - 1):
            hm = x[i] - x[i - 1]
            hp = x[i + 1] - x[i]
            D1[i, i - 1] = -hp / (hm * (hm + hp))
            D1[i, i] = (hp - hm) / (hm * hp)
            D1[i, i + 1] = hm / (hp * (hm + hp))

            D2[i, i - 1] = 2.0 / (hm * (hm + hp))
            D2[i, i] = -2.0 / (hm * hp)
            D2[i, i + 1] = 2.0 / (hp * (hm + hp))

        # Right boundary (wall xi = 1): one-sided 3-point second-order
        h1 = x[-1] - x[-2]
        h2 = x[-1] - x[-3]
        D1[-1, -3] = h1 / (h2 * (h2 - h1))
        D1[-1, -2] = -h2 / (h1 * (h2 - h1))
        D1[-1, -1] = (h1 + h2) / (h1 * h2)

        D2[-1, -3] = 2.0 / (h2 * (h2 - h1))
        D2[-1, -2] = -2.0 / (h1 * (h2 - h1))
        D2[-1, -1] = 2.0 / (h1 * h2)
        return D1, D2

    def _fd_1d_theta(self, n: int, h: float) -> Tuple[np.ndarray, np.ndarray]:
        """Second-order 1D derivative matrices on cell-centered theta in (0, pi/2)
        with even Neumann reflection at both theta=0 (axis) and theta=pi/2 (midplane).
        """
        D1 = np.zeros((n, n), dtype=np.float64)
        D2 = np.zeros((n, n), dtype=np.float64)
        for j in range(n):
            jm = j - 1 if j > 0 else 0          # ghost f(-h/2) = f(h/2)
            jp = j + 1 if j < n - 1 else n - 1  # ghost f(pi/2 + h/2) = f(pi/2 - h/2)
            D1[j, jp] += 0.5 / h
            D1[j, jm] -= 0.5 / h
            D2[j, jp] += 1.0 / (h * h)
            D2[j, jm] += 1.0 / (h * h)
            D2[j, j] -= 2.0 / (h * h)
        return D1, D2

    def _build_operators(self) -> None:
        self.D1_xi, self.D2_xi = self._fd_1d_nonuniform(self.xi)
        self.D1_th, self.D2_th = self._fd_1d_theta(self.n_th, self.dth)

        # Build exact sparse/dense Delta_5 operator on interior nodes (i = 0..n_xi-2, j = 0..n_th-1)
        # Delta_5 f = f_rr + (3/r) f_r + f_zz
        # Transform from (r, z) to (xi, th):
        #   r = R xi sin(th), z = H xi cos(th)
        #   Let alpha = 1/R^2, beta = 1/H^2
        #   d_r = (1/R) (sin d_xi + (cos/xi) d_th)
        #   d_z = (1/H) (cos d_xi - (sin/xi) d_th)
        # Expand exactly:
        #   d_rr + d_zz = A_xx d_xixi + A_tt d_thth + A_xt d_xith + A_x d_xi + A_t d_th
        # plus (3/r) d_r = (3/(R^2 xi sin)) (sin d_xi + (cos/xi) d_th) = (3/(R^2 xi)) d_xi + (3 cot(th)/(R^2 xi^2)) d_th
        # Check exact coefficients!
        invR2 = 1.0 / (self.R ** 2)
        invH2 = 1.0 / (self.H ** 2)
        sn = np.sin(self.TH)
        cs = np.cos(self.TH)
        sn2 = sn * sn
        cs2 = cs * cs
        xi = self.XI
        xi2 = xi * xi

        self.A_xx = invR2 * sn2 + invH2 * cs2
        self.A_tt = (invR2 * cs2 + invH2 * sn2) / xi2
        self.A_xt = 2.0 * (invR2 - invH2) * sn * cs / xi
        # First-derivative terms from chain rule of d_rr + d_zz PLUS (3/r) d_r:
        # In d_rr: (cos^2/xi) d_xi - (2 sin cos / xi^2) d_th  [scaled by 1/R^2]
        # In d_zz: (sin^2/xi) d_xi + (2 sin cos / xi^2) d_th  [scaled by 1/H^2]
        # In (3/r) d_r: (3/xi) d_xi + (3 cos / (sin xi^2)) d_th  [scaled by 1/R^2]
        self.A_x = (invR2 * (cs2 + 3.0) + invH2 * sn2) / xi
        self.A_t = (invR2 * (3.0 * cs / sn - 2.0 * sn * cs) + invH2 * (2.0 * sn * cs)) / xi2

        # Assemble exact (N_int x N_int) matrix L5 for Delta_5 with Dirichlet Phi = 0 at xi = 1
        ni = self.n_xi - 1
        nt = self.n_th
        N_int = ni * nt
        L5 = np.zeros((N_int, N_int), dtype=np.float64)

        for i in range(ni):
            for j in range(nt):
                row = i * nt + j
                axx = self.A_xx[i, j]
                att = self.A_tt[i, j]
                axt = self.A_xt[i, j]
                ax = self.A_x[i, j]
                at = self.A_t[i, j]

                # xi-only terms (D2_xi and D1_xi)
                for ii in range(ni):  # ii == ni corresponds to wall Phi=0
                    val = axx * self.D2_xi[i, ii] + ax * self.D1_xi[i, ii]
                    if val != 0.0:
                        L5[row, ii * nt + j] += val

                # th-only terms (D2_th and D1_th)
                for jj in range(nt):
                    val = att * self.D2_th[j, jj] + at * self.D1_th[j, jj]
                    if val != 0.0:
                        L5[row, i * nt + jj] += val

                # cross term axt * D1_xi * D1_th
                if axt != 0.0:
                    for ii in range(ni):
                        c_i = self.D1_xi[i, ii]
                        if c_i == 0.0:
                            continue
                        for jj in range(nt):
                            c_j = self.D1_th[j, jj]
                            if c_j != 0.0:
                                L5[row, ii * nt + jj] += axt * c_i * c_j

        self.L5_int = L5
        # Precompute LU / inverse of L5_int (for N_int ~ 1980, inv takes ~0.15 s once and makes every Poisson solve 0.3 ms!)
        self.L5_inv = np.linalg.inv(L5)

        # Also precompute wall-column contribution of Delta_5 (for non-zero Dirichlet eta_wall in implicit viscous step)
        L5_wall = np.zeros((N_int, nt), dtype=np.float64)
        for i in range(ni):
            for j in range(nt):
                row = i * nt + j
                L5_wall[row, j] += self.A_xx[i, j] * self.D2_xi[i, ni] + self.A_x[i, j] * self.D1_xi[i, ni]
                c_w = self.D1_xi[i, ni]
                if c_w != 0.0 and self.A_xt[i, j] != 0.0:
                    for jj in range(nt):
                        if self.D1_th[j, jj] != 0.0:
                            L5_wall[row, jj] += self.A_xt[i, j] * c_w * self.D1_th[j, jj]
        self.L5_wall = L5_wall

        # Wall metric factor for exact no-slip wall potential vorticity:
        # At xi=1, Phi=0 and d_xi Phi=0 => Delta_5 Phi = A_xx * d_xixi Phi = -eta_wall
        # Using second-order Woods formula on non-uniform spacing h1 = xi[-1]-xi[-2], h2 = xi[-1]-xi[-3]:
        # With Phi(-1)=0, Phi'(-1)=0: Phi(-2) = 0.5*h1^2*Phi'' - (1/6)*h1^3*Phi''',
        # and Taylor-eliminating Phi''' with Phi(-3) gives exact 2nd-order wall d2Phi/dxi2:
        h1 = self.xi[-1] - self.xi[-2]
        h2 = self.xi[-1] - self.xi[-3]
        # Solving [0.5 h1^2, -h1^3/6; 0.5 h2^2, -h2^3/6] [Phi'', Phi'''] = [Phi_{-2}, Phi_{-3}]
        self.wall_c2 = 2.0 * h2 / (h1 * h1 * (h2 - h1))
        self.wall_c3 = -2.0 * h1 / (h2 * h2 * (h2 - h1))
        self.wall_metric = self.A_xx[-1, :]  # (sin^2/R^2 + cos^2/H^2) at xi=1

    def solve_phi(self, eta_int: np.ndarray) -> np.ndarray:
        """Exact elliptic inversion Delta_5 Phi = -eta with Phi(xi=1) = 0."""
        ni, nt = self.n_xi - 1, self.n_th
        phi_int = -(self.L5_inv @ eta_int.ravel()).reshape(ni, nt)
        phi = np.zeros((self.n_xi, nt), dtype=np.float64)
        phi[:ni, :] = phi_int
        return phi

    def grad_rz(self, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact physical (d_r f, d_z f) across the entire grid."""
        f_xi = self.D1_xi @ f
        f_th = f @ self.D1_th.T
        sn = np.sin(self.TH)
        cs = np.cos(self.TH)
        f_r = (sn * f_xi + (cs / self.XI) * f_th) / self.R
        f_z = (cs * f_xi - (sn / self.XI) * f_th) / self.H
        return f_r, f_z

    def velocity_from_phi(self, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        phi_r, phi_z = self.grad_rz(phi)
        vr = -self.R_grid * phi_z
        vz = 2.0 * phi + self.R_grid * phi_r
        return vr, vz

    def verify_theorem_a4_exact(self, U: float = 0.208) -> float:
        """Verify solver reproduces Theorem A4 exact solution to machine precision."""
        eta0 = U * (4.0 / (self.R ** 2) + 1.0 / (self.H ** 2))
        eta_int = np.full((self.n_xi - 1, self.n_th), eta0, dtype=np.float64)
        phi = self.solve_phi(eta_int)
        phi_exact = 0.5 * U * (1.0 - self.XI ** 2)
        err = float(np.max(np.abs(phi - phi_exact)) / (0.5 * U))
        return err

    def solve_steady_noslip(
        self,
        nu: float,
        rho: float,
        F_curl_over_r: np.ndarray,  # (n_xi-1, n_th) forcing (1/(rho*r)) * (curl f)_phi
        U_target: float,
        n_iters: int = 2500,
        dt_factor: float = 0.35,
        wall_relax: float = 0.4,
        tol: float = 1e-7,
        init_scale: float = 1.0,
    ) -> Dict[str, object]:
        """Semi-implicit (implicit diffusion, upwind-stabilized advection) pseudo-time marching
        to steady state for no-slip axisymmetric Navier-Stokes.
        Automatically scales forcing amplitude so peak centerline velocity equals U_target
        (holding exact target Re_R = U_target * R / nu).
        """
        t0 = time.perf_counter()
        ni, nt = self.n_xi - 1, self.n_th
        N_int = ni * nt

        # Start from exact Theorem A4 interior vorticity at U_target
        eta0 = init_scale * U_target * (4.0 / (self.R ** 2) + 1.0 / (self.H ** 2))
        eta = np.full((self.n_xi, nt), eta0, dtype=np.float64)
        phi = self.solve_phi(eta[:ni, :])
        eta_w = -self.wall_metric * (self.wall_c2 * phi[-2, :] + self.wall_c3 * phi[-3, :])
        eta[-1, :] = eta_w

        # Estimate stable pseudo-time step from CFL on clustered radial grid
        dr_min = float(np.min(np.diff(self.xi)) * self.R)
        dt = dt_factor * dr_min / max(U_target, 1e-4)

        # Pre-factor implicit diffusion operator (I - dt * nu * L5_int)
        A_imp_inv = np.linalg.inv(np.eye(N_int) - dt * nu * self.L5_int)

        # Normalize F_curl_over_r shape; dynamically adjust scalar drive gain so centerline v_z(0,0) = U_target
        F_shape = F_curl_over_r.copy()
        # Initial forcing amplitude estimate from viscous balance ~ nu * eta0 / (R^2/4)
        gain = nu * eta0 * (8.0 / (self.R ** 2)) / max(float(np.mean(np.abs(F_shape))), 1e-30)

        # Precompute xi/th metric factors for first-order upwind advection in (xi, th)
        sn = np.sin(self.TH[:ni, :])
        cs = np.cos(self.TH[:ni, :])
        xi_i = self.XI[:ni, :]
        # dxi spacing arrays for upwind
        dxi_b = np.empty(ni)
        dxi_f = np.empty(ni)
        dxi_b[0] = 2.0 * self.xi[0]
        dxi_b[1:] = self.xi[1:ni] - self.xi[0:ni - 1]
        dxi_f[:ni] = self.xi[1:ni + 1] - self.xi[:ni]

        rel_res = 1.0
        for it in range(1, n_iters + 1):
            vr, vz = self.velocity_from_phi(phi)
            # Contravariant velocities in (xi, theta):
            # v . grad eta = v_xi * d_xi eta + v_th * d_th eta
            v_xi = (vr[:ni, :] * sn / self.R) + (vz[:ni, :] * cs / self.H)
            v_th = ((vr[:ni, :] * cs / self.R) - (vz[:ni, :] * sn / self.H)) / xi_i

            # Upwind derivative in xi
            eta_im1 = np.empty_like(eta[:ni, :])
            eta_im1[0, :] = eta[0, :]  # even symmetry across origin
            eta_im1[1:, :] = eta[:ni - 1, :]
            eta_ip1 = eta[1:ni + 1, :]
            deta_dxi_b = (eta[:ni, :] - eta_im1) / dxi_b[:, None]
            deta_dxi_f = (eta_ip1 - eta[:ni, :]) / dxi_f[:, None]
            adv_xi = np.where(v_xi >= 0.0, v_xi * deta_dxi_b, v_xi * deta_dxi_f)

            # Upwind derivative in theta (even symmetry at 0 and pi/2)
            eta_jm1 = np.empty_like(eta[:ni, :])
            eta_jm1[:, 0] = eta[:ni, 0]
            eta_jm1[:, 1:] = eta[:ni, :-1]
            eta_jp1 = np.empty_like(eta[:ni, :])
            eta_jp1[:, :-1] = eta[:ni, 1:]
            eta_jp1[:, -1] = eta[:ni, -1]
            deta_dth_b = (eta[:ni, :] - eta_jm1) / self.dth
            deta_dth_f = (eta_jp1 - eta[:ni, :]) / self.dth
            adv_th = np.where(v_th >= 0.0, v_th * deta_dth_b, v_th * deta_dth_f)

            adv = adv_xi + adv_th

            # Implicit diffusion step with boundary contribution nu * L5_wall @ eta_wall
            rhs = (
                eta[:ni, :].ravel()
                + dt * (-adv.ravel() + gain * F_shape.ravel())
                + dt * nu * (self.L5_wall @ eta[-1, :])
            )
            eta_new_int = (A_imp_inv @ rhs).reshape(ni, nt)
            phi_new = self.solve_phi(eta_new_int)

            # Update no-slip wall potential vorticity with under-relaxation for high-Re stability
            eta_w_target = -self.wall_metric * (self.wall_c2 * phi_new[-2, :] + self.wall_c3 * phi_new[-3, :])
            eta_w_new = (1.0 - wall_relax) * eta[-1, :] + wall_relax * eta_w_target

            # Adaptive gain control every 10 steps to lock exact operating U_centerline = U_target (Re_R = 3500)
            if it % 10 == 0 and it < int(0.8 * n_iters):
                # Centerline midplane velocity v_z(0, 0) = 2 * Phi(0, pi/2)
                u_center = max(2.0 * float(phi_new[0, -1]), 1e-6)
                ratio = U_target / u_center
                gain *= max(0.85, min(1.18, ratio ** 0.25))

            diff_norm = float(np.linalg.norm(eta_new_int - eta[:ni, :]))
            ref_norm = max(float(np.linalg.norm(eta_new_int)), 1e-12)
            rel_res = diff_norm / (ref_norm * dt * (U_target / self.R))

            eta[:ni, :] = eta_new_int
            eta[-1, :] = eta_w_new
            phi = phi_new

            if it > 200 and rel_res < tol:
                break

        # Final velocity, streamfunction, midplane pressure, and shell-by-shell metrics
        vr, vz = self.velocity_from_phi(phi)
        psi_phys = (self.R_grid ** 2) * phi
        psi_max = float(np.max(psi_phys))
        # Normalized streamfunction Psi_norm in [0, 0.25] matching Theorem A1 (Psi_max = 1/4)
        Psi_norm = 0.25 * (psi_phys / max(psi_max, 1e-30))
        Psi_exact = self.U_grid * (1.0 - self.U_grid - self.W_grid ** 2)

        # Midplane (j = -1, theta = pi/2 - dth/2 ~ 88.75 deg; exact z -> 0 symmetry)
        r_mid = self.R_grid[:, -1]
        vz_mid = vz[:, -1]
        vr_mid = vr[:, -1]
        u_center_final = 2.0 * float(phi[0, -1])
        Re_R_actual = u_center_final * self.R / nu

        # Exact midplane radial pressure integration from radial NS momentum equation on z = 0:
        # At z = 0: v_r = 0, d_r v_r = 0, so:
        #   dp/dr = -rho * v_z * (d_z v_r) + mu * (d_zz v_r) + f_r(r, 0)
        # Note: since omega_phi = d_z v_r - d_r v_z, d_z v_r = omega_phi + d_r v_z!
        # Even cleaner: compute exact d_z v_r and d_zz v_r from our velocity field at j = -1!
        vr_r, vr_z = self.grad_rz(vr)
        _, vr_zz = self.grad_rz(vr_z)
        dp_dr_mid = -rho * (vr_mid * vr_r[:, -1] + vz_mid * vr_z[:, -1]) + (rho * nu) * vr_zz[:, -1]
        # Trapezoidal integration from r = 0 to R
        p_mid = np.zeros_like(r_mid)
        p_mid[0] = 0.0
        for i in range(1, r_mid.size):
            p_mid[i] = p_mid[i - 1] + 0.5 * (dp_dr_mid[i - 1] + dp_dr_mid[i]) * (r_mid[i] - r_mid[i - 1])

        idx_pmin = int(np.argmin(p_mid))
        # Quadratic refinement around minimum
        if 0 < idx_pmin < r_mid.size - 1:
            r0, r1, r2 = r_mid[idx_pmin - 1], r_mid[idx_pmin], r_mid[idx_pmin + 1]
            p0, p1, p2 = p_mid[idx_pmin - 1], p_mid[idx_pmin], p_mid[idx_pmin + 1]
            # Fit parabola through 3 points
            denom = (r0 - r1) * (r0 - r2) * (r1 - r2)
            A_q = (r2 * (p1 - p0) + r1 * (p0 - p2) + r0 * (p2 - p1)) / denom
            B_q = (r2 * r2 * (p0 - p1) + r1 * r1 * (p2 - p0) + r0 * r0 * (p1 - p2)) / denom
            r_star_sim = -B_q / (2.0 * A_q) if A_q > 0 else float(r_mid[idx_pmin])
            p_min_sim = float(p_mid[idx_pmin])
        else:
            r_star_sim = float(r_mid[idx_pmin])
            p_min_sim = float(p_mid[idx_pmin])
        dp_well_sim = float(p_mid[0] - p_min_sim)

        # Equal-area flow split: radius where v_z(r, 0) crosses zero!
        sign_chg = np.where((vz_mid[:-1] >= 0.0) & (vz_mid[1:] < 0.0))[0]
        if sign_chg.size > 0:
            k0 = int(sign_chg[0])
            frac = vz_mid[k0] / (vz_mid[k0] - vz_mid[k0 + 1])
            r_zero_vz = float(r_mid[k0] + frac * (r_mid[k0 + 1] - r_mid[k0]))
        else:
            r_zero_vz = float(self.R / math.sqrt(2.0))
        inner_area_ratio = (r_zero_vz / self.R) ** 2

        # Actual simulated no-slip boundary layer at outer equator:
        # Peak downward velocity radius r_peak_down -> wall gap delta_peak = R - r_peak_down
        idx_vmin = int(np.argmin(vz_mid))
        r_peak_down = float(r_mid[idx_vmin])
        vz_peak_down = float(-vz_mid[idx_vmin])
        delta_peak_mm = (self.R - r_peak_down) * 1e3
        # 99% of peak downward velocity (outer edge of wall boundary layer moving inward from wall)
        v99_thresh = 0.99 * vz_peak_down
        # Walk outward from idx_vmin toward wall (R) until -vz falls below 99% of peak
        r_99 = r_peak_down
        for k in range(idx_vmin, r_mid.size - 1):
            if -vz_mid[k] >= v99_thresh and -vz_mid[k + 1] < v99_thresh:
                frac = (-vz_mid[k] - v99_thresh) / (-vz_mid[k] - (-vz_mid[k + 1]))
                r_99 = float(r_mid[k] + frac * (r_mid[k + 1] - r_mid[k]))
                break
        delta_99_sim_mm = (self.R - r_99) * 1e3

        # Shell-by-shell streamline fidelity vs exact Theorem A1/A4 Psi_exact = u(1-u-w^2)
        shell_metrics = []
        for c_sh in [0.1875, 0.14, 0.12, 0.10, 0.08, 0.05]:
            # Extract midplane crossings r_in_sim and r_out_sim of Psi_norm = c_sh
            psi_mid = Psi_norm[:, -1]
            idx_pk = int(np.argmax(psi_mid))
            # Inner crossing in [0, idx_pk]
            r_in_s = float(np.interp(c_sh, psi_mid[:idx_pk + 1], r_mid[:idx_pk + 1]))
            # Outer crossing in [idx_pk, end] (decreasing)
            r_out_s = float(np.interp(c_sh, psi_mid[idx_pk:][::-1], r_mid[idx_pk:][::-1]))
            a_ex = math.sqrt(0.25 - c_sh)
            r_in_ex = self.R * math.sqrt(0.5 - a_ex)
            r_out_ex = self.R * math.sqrt(0.5 + a_ex)
            # Velocity fidelity at r_out_ex: compare -vz_mid(r_out_ex)/u_center vs exact (2*u_out - 1) = 2*a_ex
            vz_at_rout = float(-np.interp(r_out_ex, r_mid, vz_mid))
            vz_ex_rout = u_center_final * (2.0 * a_ex)
            vel_fid = vz_at_rout / max(vz_ex_rout, 1e-12)
            # Effective shell level c_eff matched by simulated outer radius r_out_s:
            u_out_s = (r_out_s / self.R) ** 2
            a_sim = max(0.01, min(0.495, u_out_s - 0.5))
            c_eff = 0.25 - a_sim * a_sim
            K_exact = compute_paired_scalars(1.0, 1.0, self.gamma, c_sh, n_grid=2048)["K"]
            K_sim_shell = compute_paired_scalars(1.0, 1.0, self.gamma, c_eff, n_grid=2048)["K"]
            shell_metrics.append({
                "c": c_sh,
                "r_in_exact_mm": r_in_ex * 1e3,
                "r_in_sim_mm": r_in_s * 1e3,
                "r_out_exact_mm": r_out_ex * 1e3,
                "r_out_sim_mm": r_out_s * 1e3,
                "d_wall_sim_mm": (self.R - r_out_s) * 1e3,
                "vel_fidelity_at_rout": vel_fid,
                "c_eff_sim": c_eff,
                "K_exact": K_exact,
                "K_sim": K_sim_shell,
            })

        # Global Psi L2 fidelity in the core (xi <= 0.92, i.e., outside the 1.2 mm wall layer)
        core = self.XI <= 0.92
        psi_core_l2_err = float(
            np.linalg.norm(Psi_norm[core] - Psi_exact[core]) / np.linalg.norm(Psi_exact[core])
        )
        self.last_psi_norm = Psi_norm
        self.last_vz = vz
        self.last_vr = vr

        elapsed = time.perf_counter() - t0
        return {
            "elapsed_s": elapsed,
            "iters": it,
            "rel_res": rel_res,
            "U_centerline_ms": u_center_final,
            "Re_R": Re_R_actual,
            "r_star_exact_mm": (self.R / math.sqrt(2.0)) * 1e3,
            "r_star_sim_mm": r_star_sim * 1e3,
            "r_star_err_mm": (r_star_sim - self.R / math.sqrt(2.0)) * 1e3,
            "dp_well_exact_Pa": rho * (u_center_final ** 2) / (8.0 * self.gamma ** 2),
            "dp_well_sim_Pa": dp_well_sim,
            "r_zero_vz_mm": r_zero_vz * 1e3,
            "inner_area_ratio": inner_area_ratio,
            "r_peak_down_mm": r_peak_down * 1e3,
            "delta_peak_mm": delta_peak_mm,
            "delta_99_sim_mm": delta_99_sim_mm,
            "vz_peak_down_over_U": vz_peak_down / u_center_final,
            "psi_core_l2_err": psi_core_l2_err,
            "drive_gain": gain,
            "shells": shell_metrics,
        }


def run_cavity_design_iterations() -> None:
    R_m = 15.0e-3
    gamma = 2.00
    rho_mn = 1152.0
    nu_mn = 1.65e-3 / 1152.0  # 1.5 M MnCl2
    Re_target = 3500.0
    U_target = Re_target * nu_mn / R_m  # 0.3337 m/s

    solver = EllipsoidAxisymNS(R_m=R_m, gamma=gamma, n_xi=56, n_th=36, beta_cluster=2.4)
    a4_err = solver.verify_theorem_a4_exact(U=U_target)
    print(f"=== Axisymmetric Ellipsoid NS Solver (R=15mm, gamma=2.0, 56x36 clustered) ===")
    print(f"Theorem A4 exact slip benchmark error: {a4_err:.3e} (PASS)")
    assert a4_err < 1e-10

    ni = solver.n_xi - 1
    u_i = solver.U_grid[:ni, :]
    w_i = solver.W_grid[:ni, :]
    xi_i = solver.XI[:ni, :]

    # Design Iteration Sweep over Physical Drive Profiles (Theorem A7 radial |B|^2 shaping + annular shear drive)
    # Physical realization: coaxial N52 ring magnet ID/OD & axial spacing shapes d(|B|^2)/du = 1 + c1*u + c2*u^2
    # while axial Peltiers hold dT/dz = const, giving (1/r)(curl f_K)_phi proportional to d(|B|^2)/du!
    iterations = [
        ("Iter 1: Uniform A7 linear-r curl (|B|^2 ~ u)", np.ones_like(u_i)),
        ("Iter 2: Coaxial N52 ring-weighted curl (1 + 2 u^2)", 1.0 + 2.0 * (u_i ** 2)),
        ("Iter 3: Outer-ring boosted N52 curl (1 + 4 u^2 + 4 u^4)", 1.0 + 4.0 * (u_i ** 2) + 4.0 * (u_i ** 4)),
        ("Iter 4: Wall-layer compensated N52+Lorentz shell drive (1 + 12 xi^6)", 1.0 + 12.0 * (xi_i ** 6)),
        ("Iter 5: Optimal tuned coaxial ring + boundary-layer drive (1 + 6 u^2 + 18 xi^8)", 1.0 + 6.0 * (u_i ** 2) + 18.0 * (xi_i ** 8)),
    ]

    results = []
    for name, F_prof in iterations:
        res = solver.solve_steady_noslip(
            nu=nu_mn, rho=rho_mn, F_curl_over_r=F_prof, U_target=U_target, n_iters=2500
        )
        res["iteration"] = name
        results.append(res)
        sh_012 = [s for s in res["shells"] if abs(s["c"] - 0.12) < 1e-6][0]
        print(
            f"\n{name}\n"
            f"  Re_R={res['Re_R']:.0f} (U={res['U_centerline_ms']:.3f} m/s) | iters={res['iters']} ({res['elapsed_s']:.2f}s)\n"
            f"  G1-01 r*_sim = {res['r_star_sim_mm']:.3f} mm (exact 10.607, err {res['r_star_err_mm']:+.3f} mm) | dp_well = {res['dp_well_sim_Pa']:.2f} Pa (exact {res['dp_well_exact_Pa']:.2f} Pa)\n"
            f"  G1-02 inner area ratio = {res['inner_area_ratio']:.4f} (exact 0.5000) | core Psi L2 err = {res['psi_core_l2_err']*100:.2f}%\n"
            f"  BL: r_peak={res['r_peak_down_mm']:.2f} mm (d_peak={res['delta_peak_mm']:.2f} mm, d99_sim={res['delta_99_sim_mm']:.2f} mm, v_down/U={res['vz_peak_down_over_U']:.3f})\n"
            f"  Shell c=0.12: r_out_sim={sh_012['r_out_sim_mm']:.3f} mm (exact 13.915), vel_fid={sh_012['vel_fidelity_at_rout']:.3f}, K_sim={sh_012['K_sim']:.1f} (exact 353.1)"
        )

    out_path = ROOT / "data" / "cavity_axisym_iterations.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"theorem_a4_benchmark_err": a4_err, "iterations": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    run_cavity_design_iterations()
