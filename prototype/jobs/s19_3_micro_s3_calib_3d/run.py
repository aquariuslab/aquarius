#!/usr/bin/env python3
"""
Section 19.3: Full 3D Staggered-MAC FSI Propagator Calibration for the Neckless
10 um n-Pentane Short Guide Pair (L = 20 um, W = H = 17.72 um, C_w = 4.0,
s_open = 5/8, s_hold = 4, switching at rest with live 2.0 ns ramp).

Compiles and runs micro_cell_3d_kernel.c (2 x 32 x 14 x 14 = 12,544 fluid
voxels, resolving all 6 viscous & thermal boundary layers + bulk attenuation
directly on the 3D voxel faces) to extract the exact 3D-calibrated complex
gate propagator (lam_p1, lam_m1, lam_p0, lam_m0), per-mode 3D fluid
dissipation (E_fl_p, E_fl_m1, E_fl_m0, E_idle), and velocity-peak vs.
pressure-peak live-ramp switching work W_param.

Outputs: jobs/s19_3_micro_s3_calib_3d/s19_3_micro_s3_calib_3d_results.json
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import time
from typing import Dict

import numpy as np

K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300
E_0_ZJ = E_0_J * 1e21
E_LANDAUER_ZJ = K_B * T_300 * math.log(2.0) * 1e21

# n-Pentane at 300 K (matching jobs/s18_3_micro_cells_3d/run.py identically)
RHO = 621.0
MU = 2.20e-4
C0 = 1005.0
NU = MU / RHO
GAMMA_TH = 1.36
PR = 4.4
ALPHA_TH = NU / PR
ALPHA_OVER_F2 = 6.0e-14


def load_kernel() -> ctypes.CDLL:
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "micro_cell_3d_kernel.c")
    so = os.path.join(here, "libmicro_cell_3d.so")
    if (not os.path.exists(so)) or (os.path.getmtime(src) > os.path.getmtime(so)):
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-lm", src, "-o", so], check=True)
    lib = ctypes.CDLL(so)
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.run_micro_cell_3d.argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_double, c_dp, c_dp,
    ]
    lib.run_micro_cell_3d.restype = None
    return lib


def fit_freq(tr: np.ndarray, dt: float, f_guess: float) -> float:
    t = (np.arange(len(tr), dtype=np.float64) + 1.0) * dt
    bf = f_guess
    for ng, sp in [(180, 0.12 * f_guess), (140, 0.012 * f_guess), (140, 0.0012 * f_guess)]:
        fs = np.linspace(max(1.0, bf - sp), bf + sp, ng)
        ang = 2.0 * math.pi * fs[:, None] * t[None, :]
        c = np.cos(ang)
        s = np.sin(ang)
        cc = np.sum(c * c, 1)
        ss = np.sum(s * s, 1)
        cs = np.sum(c * s, 1)
        cy = c @ tr
        sy = s @ tr
        bf = float(fs[int(np.argmax(((ss * cy - cs * sy) * cy + (cc * sy - cs * cy) * sy) / (cc * ss - cs * cs + 1e-30)))])
    return bf


def main() -> None:
    t0 = time.time()
    lib = load_kernel()
    c_dp = ctypes.POINTER(ctypes.c_double)

    a_m = 10.0e-6
    Cw = 4.0
    nx, ny_r, nz = 32, 14, 14
    L_m = 2.0 * a_m
    W_m = math.sqrt(math.pi) * a_m
    dx_x, dx_y, dx_z = L_m / nx, W_m / ny_r, W_m / nz
    Vc = dx_x * dx_y * dx_z
    Vs = ny_r * nz * Vc
    c_plus = C0 / math.sqrt(Cw)
    K_eff = RHO * (c_plus ** 2)
    C_eff_slice = Vs / K_eff

    f1_plus_th = c_plus / (2.0 * L_m)
    f1_minus_th = f1_plus_th * (2.0 / 3.0)
    om_avg = math.pi * (f1_plus_th + f1_minus_th)

    A_sl = W_m * dx_x
    k_open = (A_sl ** 2) / (0.625 * C_eff_slice)
    k_hold = k_open / 6.4  # exact s = 4 (3:1 softened hold!)
    m_sl = k_open / ((2.0 * math.pi * 20.0 * f1_plus_th) ** 2)

    dt_cfl = 0.44 / (c_plus * math.sqrt(1.0 / dx_x**2 + 1.0 / dx_y**2 + 1.0 / dx_z**2))
    T_nom = 1.0 / f1_minus_th
    n_nom = int(round(T_nom / dt_cfl))
    dt = T_nom / n_nom

    # Exact 3D wall boundary layer damping factors on all 6 faces
    Rs_avg = math.sqrt(0.5 * RHO * MU * om_avg)
    sv_ux = np.zeros((2, nx - 1, ny_r, nz), dtype=np.float64)
    sv_ux[:, :, 0, :] += 1.0 / dx_y; sv_ux[:, :, -1, :] += 1.0 / dx_y
    sv_ux[:, :, :, 0] += 1.0 / dx_z; sv_ux[:, :, :, -1] += 1.0 / dx_z
    sv_uy = np.zeros((2, nx, ny_r - 1, nz), dtype=np.float64)
    sv_uy[:, 0, :, :] += 1.0 / dx_x; sv_uy[:, -1, :, :] += 1.0 / dx_x
    sv_uy[:, :, :, 0] += 1.0 / dx_z; sv_uy[:, :, :, -1] += 1.0 / dx_z
    sv_uz = np.zeros((2, nx, ny_r, nz - 1), dtype=np.float64)
    sv_uz[:, 0, :, :] += 1.0 / dx_x; sv_uz[:, -1, :, :] += 1.0 / dx_x
    sv_uz[:, :, 0, :] += 1.0 / dx_y; sv_uz[:, :, -1, :] += 1.0 / dx_y

    sv_p = np.zeros((2, nx, ny_r, nz), dtype=np.float64)
    sv_p[:, 0, :, :] += 1.0 / dx_x; sv_p[:, -1, :, :] += 1.0 / dx_x
    sv_p[:, :, 0, :] += 1.0 / dx_y; sv_p[:, :, -1, :] += 1.0 / dx_y
    sv_p[:, :, :, 0] += 1.0 / dx_z; sv_p[:, :, :, -1] += 1.0 / dx_z

    dux_fac = np.ascontiguousarray(np.exp(-(Rs_avg / RHO) * sv_ux * dt))
    duy_fac = np.ascontiguousarray(np.exp(-(Rs_avg / RHO) * sv_uy * dt))
    duz_fac = np.ascontiguousarray(np.exp(-(Rs_avg / RHO) * sv_uz * dt))
    rate_th_E = ((GAMMA_TH - 1.0) / Cw) * math.sqrt(0.5 * om_avg * ALPHA_TH) * sv_p
    d_th_p = np.ascontiguousarray(np.exp(-0.5 * rate_th_E * dt))
    gamma_bulk_E = 2.0 * ALPHA_OVER_F2 * ((0.5 * (f1_plus_th + f1_minus_th)) ** 2) * C0
    d_bulk_p = math.exp(-0.5 * gamma_bulk_E * dt)

    x_c = (np.arange(nx, dtype=np.float64) + 0.5) * dx_x
    x_f = np.arange(1, nx, dtype=np.float64) * dx_x
    bp1 = np.cos(math.pi * x_c / L_m); bp1 = np.ascontiguousarray(bp1 / math.sqrt(np.sum(bp1 ** 2)))
    bu1 = np.sin(math.pi * x_f / L_m); bu1 = np.ascontiguousarray(bu1 / math.sqrt(np.sum(bu1 ** 2)))

    def invoke(n_st: int, dt_v: float, dur: float, mode_open: bool, do_ramp: bool, t_ramp_s: float,
               init_mode: int, damped: bool, record: bool = False):
        stats = np.zeros(7, dtype=np.float64)
        tr = np.zeros(n_st, dtype=np.float64) if record else None
        lib.run_micro_cell_3d(
            n_st, dt_v, dur, RHO, K_eff, dx_x, dx_y, dx_z,
            A_sl, C_eff_slice, k_open, k_hold, m_sl,
            1 if mode_open else 0, 1 if do_ramp else 0, t_ramp_s,
            init_mode, 1 if damped else 0,
            bp1.ctypes.data_as(c_dp), bu1.ctypes.data_as(c_dp),
            dux_fac.ctypes.data_as(c_dp), duy_fac.ctypes.data_as(c_dp), duz_fac.ctypes.data_as(c_dp),
            d_th_p.ctypes.data_as(c_dp), d_bulk_p,
            E_0_J, stats.ctypes.data_as(c_dp),
            tr.ctypes.data_as(c_dp) if record else ctypes.cast(0, c_dp),
        )
        return stats, tr

    # 1. Zero-drag closure + 3D spectroscopy (OPEN s=5/8 and HOLD s=4)
    st_sym, tr_sym = invoke(2 * n_nom, dt, 2.0 * T_nom, True, False, 0.0, 1, False, True)
    st_ao, tr_ao = invoke(2 * n_nom, dt, 2.0 * T_nom, True, False, 0.0, 2, False, True)
    st_ah, tr_ah = invoke(2 * n_nom, dt, 2.0 * T_nom, False, False, 0.0, 2, False, True)
    drift_sym = abs(st_sym[1] - st_sym[0]) / st_sym[0]
    drift_ao = abs(st_ao[1] - st_ao[0]) / st_ao[0]
    drift_ah = abs(st_ah[1] - st_ah[0]) / st_ah[0]

    fp_3d = fit_freq(tr_sym, dt, f1_plus_th)
    fm_open_3d = fit_freq(tr_ao, dt, f1_minus_th)
    fm_hold_3d = fit_freq(tr_ah, dt, f1_plus_th / 3.0)
    T_gate_3d = 1.0 / fm_open_3d
    n_st_3d = int(round(T_gate_3d / dt))
    dt_3d = T_gate_3d / n_st_3d

    # Recompute exact damping arrays for dt_3d
    dux_fac = np.ascontiguousarray(np.exp(-(Rs_avg / RHO) * sv_ux * dt_3d))
    duy_fac = np.ascontiguousarray(np.exp(-(Rs_avg / RHO) * sv_uy * dt_3d))
    duz_fac = np.ascontiguousarray(np.exp(-(Rs_avg / RHO) * sv_uz * dt_3d))
    d_th_p = np.ascontiguousarray(np.exp(-0.5 * rate_th_E * dt_3d))
    d_bulk_p = math.exp(-0.5 * gamma_bulk_E * dt_3d)

    # Complex normalized mode-1 amplitudes (unit energy => |z|^2 = 1):
    #   z_u = cu * sqrt(rho * Vs / (2 * E0)),  z_p = cp * sqrt(C_eff_slice / (2 * E0))
    #   Since initial velocity peak is z(0) = 1 + 0j (cu > 0, cp = 0), complex envelope is z = z_u + 1j * z_p!
    s_u = math.sqrt(RHO * Vs / (2.0 * E_0_J))
    s_p = math.sqrt(C_eff_slice / (2.0 * E_0_J))

    def extract_basis(stats: np.ndarray, is_sym: bool, is_anti: bool) -> Dict[str, float]:
        E0, Ef, Wp, cpA, cuA, cpB, cuB = [float(v) for v in stats]
        zA = complex(cuA * s_u, cpA * s_p)
        zB = complex(cuB * s_u, cpB * s_p)
        eA = abs(zA) ** 2
        eB = abs(zB) ** 2
        e_diss_zJ = ((E0 + Wp - Ef) / E0) * E_0_ZJ
        out = {
            "eA_pct": 100.0 * eA, "eB_pct": 100.0 * eB,
            "E_diss_zJ": e_diss_zJ, "E_diss_kTln2": e_diss_zJ / E_LANDAUER_ZJ,
            "W_param_zJ": (Wp / E0) * E_0_ZJ,
        }
        if is_sym:
            # Initial (1, 1)/sqrt(2) -> at T_gate, phase is 3*pi -> expected z_sym = -1!
            z_s = (zA + zB) / math.sqrt(2.0)
            # Propagator eigenvalue relative to -1 (common -1 sign factored out on both sym and anti for SWAP/HOLD!):
            lam = -z_s
            out["r"] = abs(lam)
            out["dphi_rad"] = math.atan2(lam.imag, lam.real)
        elif is_anti:
            z_m = (zA - zB) / math.sqrt(2.0)
            out["z_m_real"] = z_m.real
            out["z_m_imag"] = z_m.imag
            out["r"] = abs(z_m)
            out["angle_rad"] = math.atan2(z_m.imag, z_m.real)
        return out

    t_ramp_s = 2.0e-9  # 2.0 ns smooth ramp (1.7% of T_gate = 119.4 ns!)
    b_c1_sym, _ = invoke(n_st_3d, dt_3d, T_gate_3d, True, True, t_ramp_s, 1, True)
    b_c1_anti, _ = invoke(n_st_3d, dt_3d, T_gate_3d, True, True, t_ramp_s, 2, True)
    b_c1_swap, _ = invoke(n_st_3d, dt_3d, T_gate_3d, True, True, t_ramp_s, 0, True)
    b_c0_sym, _ = invoke(n_st_3d, dt_3d, T_gate_3d, False, False, 0.0, 1, True)
    b_c0_anti, _ = invoke(n_st_3d, dt_3d, T_gate_3d, False, False, 0.0, 2, True)
    b_c0_hold, _ = invoke(n_st_3d, dt_3d, T_gate_3d, False, False, 0.0, 0, True)
    # Pressure-peak live 2 ns ramp ablation (contrast against switching at rest!)
    b_c1_ppeak, _ = invoke(n_st_3d, dt_3d, T_gate_3d, True, True, t_ramp_s, 3, True)

    r_c1_sym = extract_basis(b_c1_sym, True, False)
    r_c1_anti = extract_basis(b_c1_anti, False, True)
    r_c1_swap = extract_basis(b_c1_swap, False, False)
    r_c0_sym = extract_basis(b_c0_sym, True, False)
    r_c0_anti = extract_basis(b_c0_anti, False, True)
    r_c0_hold = extract_basis(b_c0_hold, False, False)
    r_c1_ppeak = extract_basis(b_c1_ppeak, False, False)

    # Extract exact relative beat phase errors:
    # In OPEN (s=5/8): sym rotates by 3*pi (-1), anti rotates by 2*pi (+1).
    #   Factored by global (-1) sign: lam_p1 = -z_sym, lam_m1 = +z_anti (so sp -> lam_p1*sp, sm -> -lam_m1*sm swaps!)
    z_sym_1 = complex(r_c1_sym["r"] * math.cos(r_c1_sym["dphi_rad"]), r_c1_sym["r"] * math.sin(r_c1_sym["dphi_rad"]))
    z_anti_1 = complex(r_c1_anti["z_m_real"], r_c1_anti["z_m_imag"])
    # Relative phase error between anti and sym in OPEN:
    dphi_open_rad = math.atan2((z_anti_1 / z_sym_1).imag, (z_anti_1 / z_sym_1).real)

    # In HOLD (s=4, 3:1): sym rotates by 3*pi (-1), anti rotates by pi (-1).
    #   Factored by global (-1) sign: lam_p0 = -z_sym, lam_m0 = -z_anti (so sp -> lam_p0*sp, sm -> +lam_m0*sm holds!)
    z_sym_0 = complex(r_c0_sym["r"] * math.cos(r_c0_sym["dphi_rad"]), r_c0_sym["r"] * math.sin(r_c0_sym["dphi_rad"]))
    z_anti_0 = complex(-r_c0_anti["z_m_real"], -r_c0_anti["z_m_imag"])
    dphi_hold_rad = math.atan2((z_anti_0 / z_sym_0).imag, (z_anti_0 / z_sym_0).real)

    Q_3d_sym = (3.0 * math.pi) / max(-2.0 * math.log(r_c1_sym["r"]), 1e-12)
    Q_3d_swap = (2.5 * math.pi) / max(-math.log(max((r_c1_swap["eA_pct"] + r_c1_swap["eB_pct"]) / 100.0, 1e-12)), 1e-12)

    out = {
        "section": "19.3",
        "cell": {
            "fluid": "n_pentane", "a_um": 10.0, "L_um": L_m * 1e6, "W_um": W_m * 1e6,
            "C_w": Cw, "grid": [2, nx, ny_r, nz], "total_fluid_voxels": 2 * nx * ny_r * nz,
            "t_ramp_ns": t_ramp_s * 1e9,
        },
        "zero_drag_closure": {"sym": drift_sym, "anti_open": drift_ao, "anti_hold": drift_ah},
        "spectroscopy_3d": {
            "f_plus_MHz": fp_3d * 1e-6,
            "f_minus_open_MHz": fm_open_3d * 1e-6,
            "f_minus_hold31_MHz": fm_hold_3d * 1e-6,
            "ratio_open_3_2": fp_3d / fm_open_3d,
            "ratio_hold_3_1": fp_3d / fm_hold_3d,
            "T_gate_3d_ns": T_gate_3d * 1e9,
            "Q_3d_sym": Q_3d_sym,
            "Q_3d_swap": Q_3d_swap,
        },
        "basis_3d": {
            "C1_sym_vpeak_ramp": r_c1_sym,
            "C1_anti_vpeak_ramp": r_c1_anti,
            "C1_swap_vpeak_ramp": r_c1_swap,
            "C0_sym_hold31": r_c0_sym,
            "C0_anti_hold31": r_c0_anti,
            "C0_hold31": r_c0_hold,
            "C1_swap_ppeak_ramp_ablation": r_c1_ppeak,
        },
        "calibrated_propagator": {
            "rp1": r_c1_sym["r"],
            "rm1": r_c1_anti["r"],
            "dphi_1_rad": dphi_open_rad,
            "rp0": r_c0_sym["r"],
            "rm0": r_c0_anti["r"],
            "dphi_0_rad": dphi_hold_rad,
            "E_fl_p_1wire_zJ": r_c1_sym["E_diss_zJ"],
            "E_fl_m1_1wire_zJ": r_c1_anti["E_diss_zJ"],
            "E_fl_m0_1wire_zJ": r_c0_anti["E_diss_zJ"],
            "E_idle_1wire_zJ": r_c1_sym["E_diss_zJ"],
            "W_param_vpeak_swap_zJ": r_c1_swap["W_param_zJ"],
            "W_param_ppeak_swap_zJ": r_c1_ppeak["W_param_zJ"],
        },
        "runtime_s": time.time() - t0,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s19_3_micro_s3_calib_3d_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"=== SECTION 19.3: 3D PROPAGATOR CALIBRATION (10 um n-PENTANE, 12,544 VOXELS) ===")
    print(f"  Zero-drag closure: sym={drift_sym:.2e}, anti_open={drift_ao:.2e}, anti_hold={drift_ah:.2e}")
    print(f"  3D spec: f+={fp_3d*1e-6:.3f}MHz, f-_open={fm_open_3d*1e-6:.3f}MHz (3:2={fp_3d/fm_open_3d:.5f}), "
          f"f-_hold={fm_hold_3d*1e-6:.3f}MHz (3:1={fp_3d/fm_hold_3d:.5f}), T={T_gate_3d*1e9:.2f}ns, Q_3D={Q_3d_swap:.1f}")
    print(f"  OPEN (live 2 ns v-peak ramp): xfer={r_c1_swap['eB_pct']:.2f}% (wrg={r_c1_swap['eA_pct']:.3f}%), "
          f"rp1={r_c1_sym['r']:.5f}, rm1={r_c1_anti['r']:.5f}, dphi1={dphi_open_rad:+.5f}rad, W_param={r_c1_swap['W_param_zJ']:+.4f}zJ")
    print(f"  HOLD (exact 3:1, s=4)       : ret={r_c0_hold['eA_pct']:.2f}% (leak={r_c0_hold['eB_pct']:.4f}%), "
          f"rp0={r_c0_sym['r']:.5f}, rm0={r_c0_anti['r']:.5f}, dphi0={dphi_hold_rad:+.5f}rad")
    print(f"  P-peak 2 ns ramp ablation   : xfer={r_c1_ppeak['eB_pct']:.2f}%, W_param={r_c1_ppeak['W_param_zJ']:+.2f}zJ")
    print(f"Done in {time.time()-t0:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
