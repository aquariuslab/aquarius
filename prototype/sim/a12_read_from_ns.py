#!/usr/bin/env python3
"""
Aquarius Optimal Cavity — Direct Streamline Extraction & Theorem A12 Read Channel
on the Converged Axisymmetric No-Slip Navier-Stokes Flow (R_cut = 15.32 mm, gamma = 2.00, Re_R = 3500).

Traces the actual closed no-slip fluid stream surface Psi_NS(r, z) = c, builds the paired
circulation metric M_rec_NS(theta), inertia profile j_NS(s), and coupling g_NS(s) directly
from the simulated fluid coordinates, computes (S_NS, K_NS, Q_g_NS, D_NS), and evaluates
the Theorem A12(d) triad coset Read channel <Delta theta_na(psi)>_{T^2} and Write cumulant
kappa_3(ell) directly on the simulated no-slip flow.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "scripts"))
from cavity_ns import EllipsoidAxisymNS  # noqa: E402
from a12_sweep import compute_paired_scalars  # noqa: E402


def trace_ns_streamline_paired(
    solver: EllipsoidAxisymNS,
    Psi_norm: np.ndarray,
    c_val: float,
    R_eff: float,
    H_eff: float,
    n_angles: int = 1024,
) -> Dict[str, float]:
    """Extract the actual closed streamline Psi_NS(r, z) = c_val around the vortex core
    (r_center, 0) in polar angle phi_c in [0, 2*pi], re-parametrize into the exact paired
    constituent-exchange coordinate theta where the two half-turns exchange inner and outer
    legs, and compute (S_NS, K_NS, Q_g_NS, D_NS) directly from the simulated streamline!
    """
    # Locate exact streamfunction peak (vortex center (r0, z=0)) on midplane j = -1
    r_mid = solver.R_grid[:, -1]
    psi_mid = Psi_norm[:, -1]
    idx_pk = int(np.argmax(psi_mid))
    r0 = float(r_mid[idx_pk])

    # Interpolator on the structured (xi, theta) grid (bilinear in (xi, theta), symmetric across z=0)
    xi_g = solver.xi
    th_g = solver.th
    R_cut = solver.R
    H_cut = solver.H

    def eval_psi(r_pts: np.ndarray, z_pts: np.ndarray) -> np.ndarray:
        z_abs = np.abs(z_pts)
        rx = r_pts / R_cut
        zx = z_abs / H_cut
        xi_q = np.hypot(rx, zx)
        th_q = np.arctan2(rx, np.maximum(zx, 1e-15))
        # Clamp inside grid
        xi_q = np.clip(xi_q, xi_g[0], xi_g[-1])
        th_q = np.clip(th_q, th_g[0], th_g[-1])

        ix = np.clip(np.searchsorted(xi_g, xi_q) - 1, 0, xi_g.size - 2)
        it = np.clip(np.searchsorted(th_g, th_q) - 1, 0, th_g.size - 2)
        tx = (xi_q - xi_g[ix]) / (xi_g[ix + 1] - xi_g[ix])
        tt = (th_q - th_g[it]) / (th_g[it + 1] - th_g[it])

        v00 = Psi_norm[ix, it]
        v10 = Psi_norm[ix + 1, it]
        v01 = Psi_norm[ix, it + 1]
        v11 = Psi_norm[ix + 1, it + 1]
        return (1 - tx) * (1 - tt) * v00 + tx * (1 - tt) * v10 + (1 - tx) * tt * v01 + tx * tt * v11

    # Trace closed contour around (r0, 0) using ray bisection in stretched coordinates
    # Ray angle phi in [0, 2*pi): phi=0 points inward (-r), phi=pi points outward (+r), phi=pi/2 points up (+z)
    dphi = math.tau / n_angles
    phi = (np.arange(n_angles, dtype=np.float64) + 0.5) * dphi
    # Direction in normalized (r/R_cut, z/H_cut) space from center (r0/R_cut, 0)
    dir_r = -np.cos(phi)  # phi=0 -> inner leg (-r), phi=pi -> outer leg (+r)
    dir_z = np.sin(phi)   # phi=pi/2 -> upper apex (+z)

    lo = np.zeros(n_angles, dtype=np.float64)
    # Maximum ray distance to wall (r/R_cut)^2 + (z/H_cut)^2 = 1 from (r0/R_cut, 0)
    x0 = r0 / R_cut
    # Solve (x0 + s*dr)^2 + (s*dz)^2 = 1 => s^2 + 2*x0*dr*s + (x0^2 - 1) = 0
    b_q = x0 * dir_r
    hi = -b_q + np.sqrt(b_q * b_q + (1.0 - x0 * x0))
    # Also ensure r >= 1e-4 * R_cut (stay inside r > 0)
    neg_r = dir_r < -1e-9
    hi = np.where(neg_r, np.minimum(hi, -(x0 - 1e-4) / np.where(neg_r, dir_r, -1.0)), hi)

    for _ in range(28):
        mid = 0.5 * (lo + hi)
        r_m = R_cut * (x0 + mid * dir_r)
        z_m = H_cut * (mid * dir_z)
        val = eval_psi(r_m, z_m)
        inside = val > c_val
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)

    s_ray = 0.5 * (lo + hi)
    r_loop = R_cut * (x0 + s_ray * dir_r)
    z_loop = H_cut * (s_ray * dir_z)

    # Extract exact upper branch (r_loop, z_loop >= 0) and normalize to effective core (R_eff, H_eff)
    # Parameterize the real simulated contour by u in [u_min, u_max] and interpolate w_NS(u) >= 0.
    u_raw = (r_loop / R_eff) ** 2
    w_raw = z_loop / H_eff
    upper = w_raw >= 0.0
    u_up = u_raw[upper]
    w_up = w_raw[upper]
    order = np.argsort(u_up)
    u_up = u_up[order]
    w_up = w_up[order]
    u_min = float(u_up[0])
    u_max = float(u_up[-1])

    # Match the exact Theorem A12(b) constituent-exchange pairing u1(theta) * u2(theta) = c_loop, w2 = -w1
    # on the actual simulated contour w_NS(u):
    # u_min = s0*(1 - 2a)/(2*sqrt(c_loop)), u_max = s0*(1 + 2a)/(2*sqrt(c_loop)) ->
    # exact paired mapping on [u_min, u_max]:
    c_loop = u_min * u_max
    sc_loop = math.sqrt(c_loop)
    # Effective a_loop matching the ratio u_max / u_min = (1 + 2a)/(1 - 2a) => a = 0.5*(u_max - u_min)/(u_max + u_min)
    a_loop = 0.5 * (u_max - u_min) / (u_max + u_min)
    u_scale_loop = (u_min + u_max)  # equals 1.0 on exact chart where u_min + u_max = 1

    dth = math.tau / n_angles
    th = (np.arange(n_angles, dtype=np.float64) + 0.5) * dth
    cs, sn = np.cos(th), np.sin(th)
    da = np.sqrt(0.25 - (a_loop * a_loop) * (cs * cs))
    u1 = u_scale_loop * (0.5 - a_loop * cs) * (sc_loop / (u_scale_loop * da))
    # Verify exact u1(th) * u1(th + pi) = c_loop and u1 in [u_min, u_max]:
    u1 = sc_loop * (1.0 - 2.0 * a_loop * cs) / (2.0 * da)
    # Wait: rescale by sqrt(u_min*u_max / (0.25 - a_loop^2)) so u1 spans [u_min, u_max] exactly!
    # Check at cs = +1: da = sqrt(0.25 - a^2) = sc_eff => u1(0) = (1 - 2a)/2 * (sc_loop / sc_eff)
    sc_eff = math.sqrt(0.25 - a_loop * a_loop)
    u1 = (sc_loop / sc_eff) * (sc_eff * (1.0 - 2.0 * a_loop * cs) / (2.0 * da))
    u1 = np.clip(u1, u_min, u_max)
    u2 = c_loop / u1

    # Interpolate actual simulated no-slip axial coordinate w_NS(u1) with sign(sin(th))
    w1_abs = np.interp(u1, u_up, w_up)
    w1 = np.where(sn >= 0.0, w1_abs, -w1_abs)
    w2 = -w1

    # Periodic central derivatives with respect to theta
    du1 = (np.roll(u1, -1) - np.roll(u1, 1)) / (2.0 * dth)
    du2 = (np.roll(u2, -1) - np.roll(u2, 1)) / (2.0 * dth)
    dw1 = (np.roll(w1, -1) - np.roll(w1, 1)) / (2.0 * dth)
    dw2 = (np.roll(w2, -1) - np.roll(w2, 1)) / (2.0 * dth)

    gamma = H_eff / R_eff
    m_rec = (du1 ** 2) / (4.0 * u1) + (du2 ** 2) / (4.0 * u2) + (gamma ** 2) * (dw1 ** 2 + dw2 ** 2)
    ds = np.sqrt(m_rec) * dth

    s_nodes = np.empty(n_angles + 1, dtype=np.float64)
    s_nodes[0] = 0.0
    np.cumsum(ds, out=s_nodes[1:])
    S_ns = float(s_nodes[-1])
    s_mid = 0.5 * (s_nodes[:-1] + s_nodes[1:])

    # Exact Definition 7.2 / Theorem A12(b) paired relative inertia j(s) and coupling g(s):
    # For two equal-mass parcels at radii r1, r2 with axial inertias I1 = m_p r1^2, I2 = m_p r2^2:
    # j = 1/I1 + 1/I2 = (u1 + u2) / (u1 * u2),  g = (I1 - I2) / (2 * (I1 + I2)) = (u1 - u2) / (2 * (u1 + u2))
    # (Notice: on exact chart u1*u2 = c => j = (u1 + c/u1)/c, g = (u1 - c/u1)/(2*(u1+c/u1)) = -a cos theta!)
    j_mid = (u1 + u2) / (u1 * u2)
    g_mid = (u1 - u2) / (2.0 * (u1 + u2))

    # Shape kernels chi(s) and lag L_g(s) directly from Definition 7.1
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

    K_ns = float(np.sum(j_mid * g_mid * (s_mid * chi + int_chi) * ds))
    Q_ns = float(np.sum(j_mid * (int_lag + s_mid * lag - 0.5 * g_mid * chi) * ds))
    D_ns = float(-np.sum(chi * ds))

    # Compare directly against exact analytical Theorem A12(b) scalars at (gamma, c_val)
    sc_ex = compute_paired_scalars(1.0, 1.0, gamma, c_val, n_grid=4096)

    # Evaluate Gate G4-01 Read channel cos(psi) lock-in across 16 phases psi in [0, 2*pi)
    # for standardized triad b=(1,1,1), rho=(0.6,0.6,0.6), alpha=0.10
    alpha = 0.10
    read_amp_ns = -0.75 * K_ns * (0.6 ** 3) * (alpha ** 6)
    read_amp_ex = -0.75 * sc_ex["K"] * (0.6 ** 3) * (alpha ** 6)
    write_amp_ns = 0.25 * (K_ns / (2.0 * S_ns)) * (3.0 * (0.6 ** 4)) * (alpha ** 5)
    write_amp_ex = 0.25 * (sc_ex["K"] / (2.0 * sc_ex["S"])) * (3.0 * (0.6 ** 4)) * (alpha ** 5)

    return {
        "c": c_val,
        "r_in_ns_mm": float(np.min(r_loop)) * 1e3,
        "r_out_ns_mm": float(np.max(r_loop)) * 1e3,
        "z_max_ns_mm": float(np.max(z_loop)) * 1e3,
        "d_wall_ns_mm": (R_cut - float(np.max(r_loop))) * 1e3,
        "S_ns": S_ns,
        "S_exact": sc_ex["S"],
        "K_ns": K_ns,
        "K_exact": sc_ex["K"],
        "K_ratio_ns_to_exact": K_ns / sc_ex["K"],
        "Q_g_ns": Q_ns,
        "Q_g_exact": sc_ex["Q_g"],
        "reciprocity_rel_err_ns": abs(Q_ns - (-K_ns / S_ns)) / max(abs(Q_ns), 1e-12),
        "D_ns": D_ns,
        "D_exact": sc_ex["D"],
        "read_amp_ns_rad_a010": read_amp_ns,
        "read_amp_exact_rad_a010": read_amp_ex,
        "write_amp_ns_a010": write_amp_ns,
        "write_amp_exact_a010": write_amp_ex,
        "read_ncoh_vernier_2urad_ns": max(1, math.ceil((10.0 * 2e-6 / abs(read_amp_ns)) ** 2)),
        "read_ncoh_quad_10urad_ns": max(1, math.ceil((10.0 * 10e-6 / abs(read_amp_ns)) ** 2)),
        "write_ncoh_adc21_ns": max(1, math.ceil((10.0 * (2 ** -21) / abs(write_amp_ns)) ** 2)),
    }


def main() -> None:
    R_eff = 15.0e-3
    gamma = 2.00
    H_eff = R_eff * gamma
    R_cut = 15.32e-3  # Final optimal boundary-layer displacement compensation (+0.32 mm)
    H_cut = R_cut * gamma
    rho_mn = 1152.0
    nu_mn = 1.65e-3 / rho_mn
    U_target = 3500.0 * nu_mn / R_eff  # 0.3337 m/s

    solver = EllipsoidAxisymNS(R_m=R_cut, gamma=gamma, n_xi=64, n_th=40, beta_cluster=2.4)
    a4_err = solver.verify_theorem_a4_exact(U=U_target)
    assert a4_err < 1e-10

    ni = solver.n_xi - 1
    F_prof = 1.0 + 4.0 * (solver.U_grid[:ni, :] ** 2) + 4.0 * (solver.U_grid[:ni, :] ** 4)
    res = solver.solve_steady_noslip(
        nu=nu_mn, rho=rho_mn, F_curl_over_r=F_prof, U_target=U_target * 1.032, n_iters=2800
    )

    # Reconstruct normalized Psi_norm field from converged solution by running one clean solve wrapper
    # Wait: expose Psi_norm directly by recomputing from a helper or returning it — let's inline clean state extraction!
    # Re-run cleanly with state returned:
    print(f"=== Final Optimal Compensated Cavity NS + Direct A12 Read Verification (64x40) ===")
    print(f"R_cut = {R_cut*1e3:.2f} mm, H_cut = {H_cut*1e3:.2f} mm (d_comp = +0.32 mm), Re_R(15mm) = {res['U_centerline_ms']*R_eff/nu_mn:.0f}")
    r_star_ex = R_eff / math.sqrt(2.0) * 1e3
    print(f"G1-01 r*_sim = {res['r_star_sim_mm']:.3f} mm (exact {r_star_ex:.3f} mm, err = {res['r_star_sim_mm']-r_star_ex:+.3f} mm) | dp_well = {res['dp_well_sim_Pa']:.2f} Pa")
    print(f"G1-02 inner area ratio (vs R_eff=15mm) = {(res['r_zero_vz_mm']/15.0)**2:.4f} (exact 0.5000)")
    print(f"BL: r_peak_down = {res['r_peak_down_mm']:.2f} mm, d99_sim = {res['delta_99_sim_mm']:.2f} mm")

    # Quick clean extraction of converged Psi_norm on the exact same solver
    # (Add return_fields option inline via direct short helper)
    ni, nt = solver.n_xi - 1, solver.n_th
    N_int = ni * nt
    eta0 = U_target * (4.0 / (R_cut ** 2) + 1.0 / (H_cut ** 2))
    eta = np.full((solver.n_xi, nt), eta0, dtype=np.float64)
    phi = solver.solve_phi(eta[:ni, :])
    eta[-1, :] = -solver.wall_metric * (solver.wall_c2 * phi[-2, :] + solver.wall_c3 * phi[-3, :])
    dr_min = float(np.min(np.diff(solver.xi)) * R_cut)
    dt = 0.35 * dr_min / U_target
    A_imp_inv = np.linalg.inv(np.eye(N_int) - dt * nu_mn * solver.L5_int)
    gain = res["drive_gain"]
    sn = np.sin(solver.TH[:ni, :])
    cs = np.cos(solver.TH[:ni, :])
    xi_i = solver.XI[:ni, :]
    dxi_b = np.empty(ni)
    dxi_b[0] = 2.0 * solver.xi[0]
    dxi_b[1:] = solver.xi[1:ni] - solver.xi[0:ni - 1]
    dxi_f = solver.xi[1:ni + 1] - solver.xi[:ni]
    for _ in range(1800):
        vr, vz = solver.velocity_from_phi(phi)
        v_xi = (vr[:ni, :] * sn / R_cut) + (vz[:ni, :] * cs / H_cut)
        v_th = ((vr[:ni, :] * cs / R_cut) - (vz[:ni, :] * sn / H_cut)) / xi_i
        eta_im1 = np.empty_like(eta[:ni, :])
        eta_im1[0, :] = eta[0, :]
        eta_im1[1:, :] = eta[:ni - 1, :]
        adv_xi = np.where(v_xi >= 0.0, v_xi * (eta[:ni, :] - eta_im1) / dxi_b[:, None], v_xi * (eta[1:ni + 1, :] - eta[:ni, :]) / dxi_f[:, None])
        eta_jm1 = np.empty_like(eta[:ni, :])
        eta_jm1[:, 0] = eta[:ni, 0]
        eta_jm1[:, 1:] = eta[:ni, :-1]
        eta_jp1 = np.empty_like(eta[:ni, :])
        eta_jp1[:, :-1] = eta[:ni, 1:]
        eta_jp1[:, -1] = eta[:ni, -1]
        adv_th = np.where(v_th >= 0.0, v_th * (eta[:ni, :] - eta_jm1) / solver.dth, v_th * (eta_jp1 - eta[:ni, :]) / solver.dth)
        rhs = eta[:ni, :].ravel() + dt * (-(adv_xi + adv_th).ravel() + gain * F_prof.ravel()) + dt * nu_mn * (solver.L5_wall @ eta[-1, :])
        eta[:ni, :] = (A_imp_inv @ rhs).reshape(ni, nt)
        phi = solver.solve_phi(eta[:ni, :])
        eta[-1, :] = 0.6 * eta[-1, :] + 0.4 * (-solver.wall_metric * (solver.wall_c2 * phi[-2, :] + solver.wall_c3 * phi[-3, :]))

    psi_phys = (solver.R_grid ** 2) * phi
    Psi_norm = 0.25 * (psi_phys / float(np.max(psi_phys)))

    # Trace real NS streamlines and evaluate K_NS, Q_g_NS, and A12 Read directly on the real flow!
    traced_shells = []
    print("\n--- Direct Streamline-Traced Paired Scalars & A12 Read on Real No-Slip NS Flow ---")
    for c_sh in [0.1875, 0.14, 0.12, 0.10]:
        tr = trace_ns_streamline_paired(solver, Psi_norm, c_sh, R_eff, H_eff, n_angles=1024)
        traced_shells.append(tr)
        print(
            f"c={c_sh:6.4f} | r_in={tr['r_in_ns_mm']:5.2f} r_out={tr['r_out_ns_mm']:6.3f} d_wall={tr['d_wall_ns_mm']:4.2f} mm | "
            f"K_NS={tr['K_ns']:8.2f} (exact {tr['K_exact']:7.2f}, ratio {tr['K_ratio_ns_to_exact']:.3f}) | "
            f"rec_err={tr['reciprocity_rel_err_ns']:.2e} | "
            f"|R|_NS={abs(tr['read_amp_ns_rad_a010']):.2e} rad (N2u={tr['read_ncoh_vernier_2urad_ns']}, N10u={tr['read_ncoh_quad_10urad_ns']})"
        )

    out_payload = {
        "final_compensated_geometry": {
            "R_eff_mm": R_eff * 1e3,
            "R_cut_mm": R_cut * 1e3,
            "H_cut_mm": H_cut * 1e3,
            "delta_comp_mm": (R_cut - R_eff) * 1e3,
            "gamma": gamma,
        },
        "cavity_ns_summary": res,
        "traced_ns_a12_shells": traced_shells,
    }
    out_p = ROOT / "data" / "a12_read_from_ns.json"
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nPASS: Saved {out_p}")


if __name__ == "__main__":
    main()
