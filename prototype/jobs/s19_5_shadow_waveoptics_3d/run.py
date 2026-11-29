#!/usr/bin/env python3
"""
Section 19.5 — Full 3D Wave-Optics Verification of Monocrystalline Sapphire
Shadow Holography (Stage 1 Passive Prism & Stage 2 Monolithic SLE 12-Vessel Core)
---------------------------------------------------------------------------------
Implements a unitary, wide-angle 3D Split-Step Angular-Spectrum Beam Propagation
Method (3D BPM) on a symmetric transverse grid (x, y) across axial slices z at
lambda = 532 nm in monocrystalline alpha-Al2O3 (n_o = 1.768, n_e = 1.760).

Verifies:
  1A. Stage 1 thick 3D fs-inscribed pi-seam voxel (Delta n_fs = -1.5e-3,
      h_pi = 177.333 um, finite fs-spot edge w_edge = 1.0 um) vs thin-screen
      Theorem A18 limit across z = 0.5, 2, 5, 15, 30, 60, 100 mm.
  1B. Fabrication error sweep in 3D BPM: Delta n_fs tolerance (+/-1%..+/-20%),
      voxel depth h_pi tolerance (+/-1..+/-35 um), and fs-spot edge width sweep.
  1C. Two birefringent layers (o and e eigenpolarizations, n_o = 1.768,
      n_e = 1.760, L_beat = 66.50 um) in 3D vectorial Jones BPM: co-located
      4-state switching {(0,0), (pi,0), (0,pi), (pi,pi)}, crystal-axis
      misalignment crosstalk, and axially separated crossed o/e layers.
  1D. 3D thick-staircase helical fs-vortices: 12-sector basal vortex cores
      (m = 1..12, step = 29.556 um) and c-axis carry-trit vortices (m = 1, 2, 3,
      step = 118.222 um), plus fabrication error robustness.
  2.  Stage 2 monolithic SLE 12-vessel sapphire core (R = 100, 30, 10 um,
      water & n-pentane, central K = 0 null cylinder, F = 30,000):
      3D intracavity wave-optics comparison of curved prolate ellipsoid wall
      vs planar-windowed / micro-concave mirror Fabry-Perot cavities,
      3D acoustic-optical overlap eta_opt, adjacent-rail septum crosstalk,
      and active-vs-null shadow-seam interference.

Outputs: jobs/s19_5_shadow_waveoptics_3d/s19_5_shadow_waveoptics_3d_results.json
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

# Optical & sapphire material constants (matching sim/sapphire_shadow_unifier.py)
LAMBDA_OPT = 532.0e-9
K0 = 2.0 * math.pi / LAMBDA_OPT
N_O = 1.768
N_E = 1.760
DELTA_N_FS = -1.5e-3
H_PI = LAMBDA_OPT / (2.0 * abs(DELTA_N_FS))           # 177.333333 um
H_2PI = LAMBDA_OPT / abs(DELTA_N_FS)                  # 354.666667 um
H_2PI3 = LAMBDA_OPT / (3.0 * abs(DELTA_N_FS))         # 118.222222 um
L_BEAT = LAMBDA_OPT / abs(N_O - N_E)                  # 66.500 um
PRISM_THICKNESS_M = 15.0e-3

N_WATER = 1.333
N_PENTANE = 1.357
ALPHA_WATER = 0.045    # m^-1 at 532 nm
ALPHA_PENTANE = 0.020  # m^-1 at 532 nm


def make_grid(n: int, width_m: float):
    """Symmetric cell-centered 2D transverse grid with exact x[-1-i] = -x[i]."""
    dx = width_m / n
    coords = (np.arange(n) - (n - 1) / 2.0) * dx
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    freq = np.fft.fftfreq(n, d=dx)
    KX, KY = np.meshgrid(2.0 * math.pi * freq, 2.0 * math.pi * freq, indexing="xy")
    K_PERP2 = KX * KX + KY * KY
    return dx, coords, X, Y, KX, KY, K_PERP2


def angular_spectrum_prop(u: np.ndarray, k_perp2: np.ndarray, dz: float, n_bg: float) -> np.ndarray:
    """Exact wide-angle Helmholtz angular-spectrum propagation by dz in index n_bg."""
    if dz == 0.0:
        return u
    kb = n_bg * K0
    kb2 = kb * kb
    arg = kb2 - k_perp2
    prop = np.where(arg >= 0.0, np.sqrt(np.maximum(arg, 0.0)) - kb, 0.0)
    evan = np.where(arg < 0.0, np.sqrt(np.maximum(-arg, 0.0)), 0.0)
    H = np.exp((1j * prop - evan) * dz)
    return np.fft.ifft2(np.fft.fft2(u) * H)


def bpm_thick_slab(
    u0: np.ndarray,
    k_perp2: np.ndarray,
    dn_xy: np.ndarray,
    thickness_m: float,
    n_steps: int,
    n_bg: float,
    alpha_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Strang split-step 3D wide-angle BPM through a slab with index map dn_xy."""
    dz = thickness_m / n_steps
    kb = n_bg * K0
    kb2 = kb * kb
    arg = kb2 - k_perp2
    prop = np.where(arg >= 0.0, np.sqrt(np.maximum(arg, 0.0)) - kb, 0.0)
    evan = np.where(arg < 0.0, np.sqrt(np.maximum(-arg, 0.0)), 0.0)
    H_half = np.exp((1j * prop - evan) * (0.5 * dz))
    if alpha_xy is None:
        P_full = np.exp(1j * K0 * dn_xy * dz)
    else:
        P_full = np.exp((1j * K0 * dn_xy - 0.5 * alpha_xy) * dz)

    u = u0.copy()
    for _ in range(n_steps):
        u = np.fft.ifft2(np.fft.fft2(u) * H_half)
        u *= P_full
        u = np.fft.ifft2(np.fft.fft2(u) * H_half)
    return u


def bpm_3d_volume(
    u0: np.ndarray,
    k_perp2: np.ndarray,
    dn_fn,
    z_start: float,
    z_end: float,
    n_steps: int,
    n_bg: float,
    alpha_fn=None,
) -> np.ndarray:
    """Strang split-step 3D BPM through arbitrary z-dependent 3D index volume dn_fn(z)."""
    dz = (z_end - z_start) / n_steps
    kb = n_bg * K0
    kb2 = kb * kb
    arg = kb2 - k_perp2
    prop = np.where(arg >= 0.0, np.sqrt(np.maximum(arg, 0.0)) - kb, 0.0)
    evan = np.where(arg < 0.0, np.sqrt(np.maximum(-arg, 0.0)), 0.0)
    H_half = np.exp((1j * prop - evan) * (0.5 * dz))

    u = u0.copy()
    for j in range(n_steps):
        z_mid = z_start + (j + 0.5) * dz
        u = np.fft.ifft2(np.fft.fft2(u) * H_half)
        dn = dn_fn(z_mid)
        if alpha_fn is None:
            u *= np.exp(1j * K0 * dn * dz)
        else:
            u *= np.exp((1j * K0 * dn - 0.5 * alpha_fn(z_mid)) * dz)
        u = np.fft.ifft2(np.fft.fft2(u) * H_half)
    return u


def fourier_interp_1d(row: np.ndarray, coords: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Exact symmetric trigonometric/band-limited interpolation of a 1D complex field
    sampled at cell-centered coordinates `coords` onto arbitrary positions `x_eval`.
    Splits the Nyquist mode symmetrically (cos(pi*(x-x0)/dx)) so odd-symmetric fields
    evaluate to exact machine zero at x = 0."""
    n = len(row)
    dx = coords[1] - coords[0]
    x0 = coords[0]
    fft_row = np.fft.fft(row) / n
    # Frequencies for indices 0..n-1: k_m = 2*pi*m/(n*dx) for m < n/2, negative for m > n/2
    m_idx = np.arange(n)
    k_pos = np.where(m_idx < n // 2, m_idx, m_idx - n) * (2.0 * math.pi / (n * dx))
    # Phase relative to x0 = coords[0]
    rel = x_eval[:, None] - x0
    # Zero out the asymmetric Nyquist bin (m = n//2) and replace with symmetric cosine
    nyq_coeff = fft_row[n // 2]
    fft_sym = fft_row.copy()
    fft_sym[n // 2] = 0.0
    u_eval = np.exp(1j * rel * k_pos[None, :]) @ fft_sym
    u_eval += nyq_coeff * np.cos(math.pi * (x_eval - x0) / dx)
    return u_eval


def eval_midline_profile(u: np.ndarray, coords: np.ndarray, I0_ref: float) -> dict:
    """Evaluate exact 1D cross-section along y=0 using continuous band-limited complex
    interpolation on a 0.1 um grid around x = 0 (zero parabolic overshoot!)."""
    n = u.shape[0]
    row = 0.5 * (u[n // 2 - 1, :] + u[n // 2, :])

    # Fine continuous evaluation around seam (|x| <= 80 um at 0.1 um step, exact x = 0 included)
    x_fine = np.linspace(-80.0e-6, 80.0e-6, 1601)
    u_fine = fourier_interp_1d(row, coords, x_fine)
    I_fine = np.abs(u_fine) ** 2
    I_axis_exact = float(I_fine[800])  # exact x = 0.0

    idx_min = int(np.argmin(I_fine))
    x_min_m = float(x_fine[idx_min])
    I_min = float(I_fine[idx_min])

    # Search bright flanks on full grid within |x| <= 450 um
    I_row = np.abs(row) ** 2
    mask_search = np.abs(coords) <= 450.0e-6
    sub_coords = coords[mask_search]
    sub_I = I_row[mask_search]
    I_left_peak = float(np.max(sub_I[sub_coords < x_min_m]))
    I_right_peak = float(np.max(sub_I[sub_coords > x_min_m]))
    I_flank = 0.5 * (I_left_peak + I_right_peak)
    flank_asym_pct = 100.0 * abs(I_left_peak - I_right_peak) / max(I_flank, 1e-30)

    # Extinction ratios:
    # 1. Axis extinction relative to unperturbed bright beam I0_ref (directly matches cos^2(dphi/2)!)
    # 2. Trough extinction relative to bright flanks (I_flank / I_min)
    er_axis_vs_I0_db = 10.0 * math.log10(I0_ref / max(I_axis_exact, 1e-32))
    er_min_vs_I0_db = 10.0 * math.log10(I0_ref / max(I_min, 1e-32))
    er_flank_min_db = 10.0 * math.log10(I_flank / max(I_min, 1e-32))
    contrast_min = (I_flank - I_min) / max(I_flank + I_min, 1e-32)
    contrast_axis = (I0_ref - I_axis_exact) / max(I0_ref + I_axis_exact, 1e-32)

    return {
        "I_axis_over_I0": I_axis_exact / I0_ref,
        "I_min_over_I0": I_min / I0_ref,
        "I_flank_over_I0": round(I_flank / I0_ref, 5),
        "x_min_um": round(x_min_m * 1e6, 3),
        "flank_asymmetry_pct": round(flank_asym_pct, 4),
        "ER_axis_vs_I0_dB": round(er_axis_vs_I0_db, 2),
        "ER_min_vs_I0_dB": round(er_min_vs_I0_db, 2),
        "ER_flank_min_dB": round(er_flank_min_db, 2),
        "contrast_min": round(contrast_min, 8),
        "contrast_axis": round(contrast_axis, 8),
    }


def propagate_to_depth(u_after_vox: np.ndarray, k_perp2: np.ndarray, z_mm: float, h_vox_m: float, n_cryst: float = N_O) -> np.ndarray:
    """Propagate from exit plane of fs-voxel (z = h_vox_m inside sapphire) to depth z_mm.
    Inside crystal (z <= 15 mm): index n_cryst. Beyond 15 mm: sapphire to 15 mm, then air (n = 1.0)."""
    z_m = z_mm * 1e-3
    if z_m <= PRISM_THICKNESS_M:
        dz_sap = max(0.0, z_m - h_vox_m)
        return angular_spectrum_prop(u_after_vox, k_perp2, dz_sap, n_cryst)
    dz_sap = max(0.0, PRISM_THICKNESS_M - h_vox_m)
    u_exit = angular_spectrum_prop(u_after_vox, k_perp2, dz_sap, n_cryst)
    dz_air = z_m - PRISM_THICKNESS_M
    return angular_spectrum_prop(u_exit, k_perp2, dz_air, 1.0)


def ref_center_intensity(u0: np.ndarray, k_perp2: np.ndarray, coords: np.ndarray, z_mm: float, n_cryst: float = N_O) -> float:
    """Exact center intensity I0(0, 0, z) of the unperturbed Gaussian beam at depth z_mm."""
    u_ref = propagate_to_depth(u0, k_perp2, z_mm, 0.0, n_cryst=n_cryst)
    n = u_ref.shape[0]
    row = 0.5 * (u_ref[n // 2 - 1, :] + u_ref[n // 2, :])
    u_c = fourier_interp_1d(row, coords, np.array([0.0]))[0]
    return float(abs(u_c) ** 2)


def study_1a_seam_vs_depth() -> dict:
    """Stage 1 passive prism: 3D thick fs-voxel pi-seam vs thin-screen limit across z = 0.5..100 mm."""
    n = 512
    width_m = 2.048e-3  # dx = 4.0 um
    dx, coords, X, Y, _, _, K_PERP2 = make_grid(n, width_m)
    w0 = 0.45e-3
    u0 = np.exp(-((X * X + Y * Y) / (w0 * w0))) + 0j
    e0 = float(np.sum(np.abs(u0) ** 2))

    # 1. Thin-screen 3D reference (instantaneous antisymmetric pi-step)
    u_thin_0 = u0 * np.where(X >= 0.0, -1.0, 1.0)
    # 2. Realistic 3D thick fs-voxel: Delta n_fs = -1.5e-3 for x >= 0, thickness h_pi = 177.333 um
    w_edge = 1.0e-6
    mask_smooth = 0.5 * (1.0 + np.tanh(X / w_edge))
    dn_thick = DELTA_N_FS * mask_smooth
    u_thick_after = bpm_thick_slab(u0, K_PERP2, dn_thick, H_PI, n_steps=64, n_bg=N_O)
    e_after = float(np.sum(np.abs(u_thick_after) ** 2))
    energy_err = abs(e_after - e0) / e0

    # Sharp-step thick voxel comparison
    dn_sharp = DELTA_N_FS * np.where(X >= 0.0, 1.0, 0.0)
    u_sharp_after = bpm_thick_slab(u0, K_PERP2, dn_sharp, H_PI, n_steps=64, n_bg=N_O)

    z_list_mm = [0.5, 2.0, 5.0, 15.0, 30.0, 60.0, 100.0]
    depth_rows = []
    for z_mm in z_list_mm:
        I0_z = ref_center_intensity(u0, K_PERP2, coords, z_mm)
        u_t = propagate_to_depth(u_thin_0, K_PERP2, z_mm, 0.0)
        u_s = propagate_to_depth(u_sharp_after, K_PERP2, z_mm, H_PI)
        u_k = propagate_to_depth(u_thick_after, K_PERP2, z_mm, H_PI)
        m_t = eval_midline_profile(u_t, coords, I0_z)
        m_s = eval_midline_profile(u_s, coords, I0_z)
        m_k = eval_midline_profile(u_k, coords, I0_z)
        depth_rows.append({
            "z_mm": z_mm,
            "medium_at_z": "sapphire" if z_mm <= 15.0 else "free_space_after_15mm_prism",
            "thin_screen_I_axis_over_I0": m_t["I_axis_over_I0"],
            "thin_screen_ER_axis_dB": m_t["ER_axis_vs_I0_dB"],
            "thick_sharp_ER_flank_dB": m_s["ER_flank_min_dB"],
            "thick_sharp_ER_axis_dB": m_s["ER_axis_vs_I0_dB"],
            "thick_sharp_x_min_um": m_s["x_min_um"],
            "thick_smooth_I_min_over_I0": m_k["I_min_over_I0"],
            "thick_smooth_I_axis_over_I0": m_k["I_axis_over_I0"],
            "thick_smooth_I_flank_over_I0": m_k["I_flank_over_I0"],
            "thick_smooth_x_min_um": m_k["x_min_um"],
            "thick_smooth_ER_flank_dB": m_k["ER_flank_min_dB"],
            "thick_smooth_ER_min_dB": m_k["ER_min_vs_I0_dB"],
            "thick_smooth_ER_axis_dB": m_k["ER_axis_vs_I0_dB"],
            "thick_smooth_contrast_min": m_k["contrast_min"],
            "thick_smooth_contrast_axis": m_k["contrast_axis"],
            "thick_smooth_flank_asym_pct": m_k["flank_asymmetry_pct"],
        })

    # High-resolution voxel-scale check (512x512, dx = 1.0 um, width = 512 um) at z = 0.5, 2.0, 5.0 mm
    n_hr = 512
    dx_hr, coords_hr, X_hr, Y_hr, _, _, KP2_hr = make_grid(n_hr, 512.0e-6)
    u0_hr = np.exp(-((X_hr * X_hr + Y_hr * Y_hr) / ((140.0e-6) ** 2))) + 0j
    dn_hr = DELTA_N_FS * 0.5 * (1.0 + np.tanh(X_hr / 1.0e-6))
    u_hr_after = bpm_thick_slab(u0_hr, KP2_hr, dn_hr, H_PI, n_steps=64, n_bg=N_O)
    hr_checks = []
    for z_mm in (0.5, 2.0, 5.0):
        I0_hr = ref_center_intensity(u0_hr, KP2_hr, coords_hr, z_mm)
        u_z = propagate_to_depth(u_hr_after, KP2_hr, z_mm, H_PI)
        m_hr = eval_midline_profile(u_z, coords_hr, I0_hr)
        hr_checks.append({
            "z_mm": z_mm,
            "dx_um": round(dx_hr * 1e6, 3),
            "x_min_um": m_hr["x_min_um"],
            "ER_flank_dB": m_hr["ER_flank_min_dB"],
            "ER_min_vs_I0_dB": m_hr["ER_min_vs_I0_dB"],
            "ER_axis_vs_I0_dB": m_hr["ER_axis_vs_I0_dB"],
            "contrast_min": m_hr["contrast_min"],
            "flank_asymmetry_pct": m_hr["flank_asymmetry_pct"],
        })

    return {
        "grid_main": f"{n}x{n}",
        "dx_um": round(dx * 1e6, 3),
        "n_z_steps_voxel": 64,
        "w_edge_um": round(w_edge * 1e6, 3),
        "unitary_energy_error": energy_err,
        "depths": depth_rows,
        "high_res_dx1um_check": hr_checks,
    }


def study_1b_fabrication_tolerances() -> dict:
    """3D BPM sweep of Delta n_fs tolerance, voxel depth h_pi tolerance, and edge width at z = 15 mm."""
    n = 256
    width_m = 1.536e-3  # dx = 6.0 um
    dx, coords, X, Y, _, _, K_PERP2 = make_grid(n, width_m)
    w0 = 0.36e-3
    u0 = np.exp(-((X * X + Y * Y) / (w0 * w0))) + 0j
    w_edge = 1.0e-6
    mask = 0.5 * (1.0 + np.tanh(X / w_edge))
    I0_15 = ref_center_intensity(u0, K_PERP2, coords, 15.0)
    I0_30 = ref_center_intensity(u0, K_PERP2, coords, 30.0)

    # 1. Sweep Delta n_fs relative error (fixed h = h_pi)
    dn_errs_pct = [-20.0, -15.0, -10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
    dn_sweep = []
    for err_pct in dn_errs_pct:
        dn = DELTA_N_FS * (1.0 + err_pct / 100.0) * mask
        u_after = bpm_thick_slab(u0, K_PERP2, dn, H_PI, n_steps=48, n_bg=N_O)
        u_15 = propagate_to_depth(u_after, K_PERP2, 15.0, H_PI)
        u_30 = propagate_to_depth(u_after, K_PERP2, 30.0, H_PI)
        m15 = eval_midline_profile(u_15, coords, I0_15)
        m30 = eval_midline_profile(u_30, coords, I0_30)
        dphi_err = math.pi * (err_pct / 100.0)
        analytic_I_ratio = math.sin(0.5 * dphi_err) ** 2
        analytic_ER = 10.0 * math.log10(1.0 / max(analytic_I_ratio, 1e-32)) if err_pct != 0.0 else 300.0
        dn_sweep.append({
            "dn_error_pct": err_pct,
            "dn_actual": round(DELTA_N_FS * (1.0 + err_pct / 100.0), 7),
            "phase_error_rad": round(dphi_err, 5),
            "analytic_axis_ER_dB": round(min(analytic_ER, 99.9), 2),
            "ER_axis_15mm_dB": m15["ER_axis_vs_I0_dB"],
            "ER_flank_15mm_dB": m15["ER_flank_min_dB"],
            "contrast_min_15mm": m15["contrast_min"],
            "ER_axis_30mm_dB": m30["ER_axis_vs_I0_dB"],
            "ER_flank_30mm_dB": m30["ER_flank_min_dB"],
            "x_min_15mm_um": m15["x_min_um"],
        })

    # 2. Sweep voxel depth h error (fixed Delta n_fs = -1.5e-3)
    dh_list_um = [-35.0, -20.0, -10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0]
    dh_sweep = []
    for dh_um in dh_list_um:
        h_act = H_PI + dh_um * 1e-6
        dn = DELTA_N_FS * mask
        u_after = bpm_thick_slab(u0, K_PERP2, dn, h_act, n_steps=48, n_bg=N_O)
        u_15 = propagate_to_depth(u_after, K_PERP2, 15.0, h_act)
        m15 = eval_midline_profile(u_15, coords, I0_15)
        rel_err = dh_um / (H_PI * 1e6)
        dphi_err = math.pi * rel_err
        analytic_I_ratio = math.sin(0.5 * dphi_err) ** 2
        analytic_ER = 10.0 * math.log10(1.0 / max(analytic_I_ratio, 1e-32)) if dh_um != 0.0 else 300.0
        dh_sweep.append({
            "dh_um": dh_um,
            "h_actual_um": round(h_act * 1e6, 3),
            "rel_depth_error_pct": round(100.0 * rel_err, 3),
            "phase_error_rad": round(dphi_err, 5),
            "analytic_axis_ER_dB": round(min(analytic_ER, 99.9), 2),
            "ER_axis_15mm_dB": m15["ER_axis_vs_I0_dB"],
            "ER_flank_15mm_dB": m15["ER_flank_min_dB"],
            "contrast_min_15mm": m15["contrast_min"],
            "x_min_15mm_um": m15["x_min_um"],
        })

    # 3. Edge transition width sweep (fs-laser focal spot width w_edge) at high resolution (dx = 1.0 um)
    n_hr = 512
    _, coords_hr, X_hr, Y_hr, _, _, KP2_hr = make_grid(n_hr, 512.0e-6)
    u0_hr = np.exp(-((X_hr * X_hr + Y_hr * Y_hr) / ((140.0e-6) ** 2))) + 0j
    I0_5 = ref_center_intensity(u0_hr, KP2_hr, coords_hr, 5.0)
    edge_sweep = []
    for we_um in (0.5, 1.0, 2.0, 5.0, 10.0):
        dn_e = DELTA_N_FS * 0.5 * (1.0 + np.tanh(X_hr / (we_um * 1e-6)))
        u_a = bpm_thick_slab(u0_hr, KP2_hr, dn_e, H_PI, n_steps=48, n_bg=N_O)
        u_5 = propagate_to_depth(u_a, KP2_hr, 5.0, H_PI)
        m5 = eval_midline_profile(u_5, coords_hr, I0_5)
        edge_sweep.append({
            "w_edge_um": we_um,
            "ER_axis_5mm_dB": m5["ER_axis_vs_I0_dB"],
            "ER_flank_5mm_dB": m5["ER_flank_min_dB"],
            "contrast_min_5mm": m5["contrast_min"],
            "x_min_5mm_um": m5["x_min_um"],
        })

    # Analytic thin-screen axis ceilings:
    # ER_axis >= 20 dB -> |dphi| <= 2*arcsin(0.1) = 0.2003 rad -> |rel| <= 6.377% (+/- 11.31 um)
    # ER_axis >= 30 dB -> |dphi| <= 2*arcsin(0.03162) = 0.06326 rad -> |rel| <= 2.014% (+/- 3.57 um)
    tol_20db_pct = 100.0 * (2.0 * math.asin(0.1)) / math.pi
    tol_30db_pct = 100.0 * (2.0 * math.asin(math.sqrt(1e-3))) / math.pi

    return {
        "delta_n_fs_sweep": dn_sweep,
        "voxel_depth_h_sweep": dh_sweep,
        "edge_width_sweep_z5mm": edge_sweep,
        "tolerance_thresholds_analytic_axis": {
            "ER_20dB_rel_budget_pct": round(tol_20db_pct, 3),
            "ER_20dB_dh_budget_um": round(H_PI * 1e6 * tol_20db_pct / 100.0, 2),
            "ER_20dB_dn_budget_abs": round(abs(DELTA_N_FS) * tol_20db_pct / 100.0, 7),
            "ER_30dB_rel_budget_pct": round(tol_30db_pct, 3),
            "ER_30dB_dh_budget_um": round(H_PI * 1e6 * tol_30db_pct / 100.0, 2),
            "ER_30dB_dn_budget_abs": round(abs(DELTA_N_FS) * tol_30db_pct / 100.0, 7),
        },
    }


def study_1c_birefringent_dual_layers() -> dict:
    """3D vectorial Jones BPM of orthogonal o- and e-eigenpolarizations in sapphire
    (n_o = 1.768, n_e = 1.760, L_beat = 66.50 um) across dual independent shadow layers."""
    n = 256
    width_m = 1.536e-3  # dx = 6.0 um
    dx, coords, X, Y, _, _, K_PERP2 = make_grid(n, width_m)
    w0 = 0.36e-3
    u_in = np.exp(-((X * X + Y * Y) / (w0 * w0))) + 0j
    mask_x = 0.5 * (1.0 + np.tanh(X / 1.0e-6))
    mask_y = 0.5 * (1.0 + np.tanh(Y / 1.0e-6))

    I0_o = ref_center_intensity(u_in, K_PERP2, coords, 15.0, n_cryst=N_O)
    I0_e = ref_center_intensity(u_in, K_PERP2, coords, 15.0, n_cryst=N_E)
    x_fine = np.linspace(-60.0e-6, 60.0e-6, 1201)

    # 1. Co-located dual-layer 4-state truth table at z = 15 mm (normalized to I0_o, I0_e)
    truth_table = {}
    for label, s_o, s_e in [
        ("bright_both (0, 0)", 0.0, 0.0),
        ("shadow_o_only (pi, 0)", 1.0, 0.0),
        ("shadow_e_only (0, pi)", 0.0, 1.0),
        ("total_extinction (pi, pi)", 1.0, 1.0),
    ]:
        uo_a = bpm_thick_slab(u_in, K_PERP2, s_o * DELTA_N_FS * mask_x, H_PI, n_steps=48, n_bg=N_O)
        ue_a = bpm_thick_slab(u_in, K_PERP2, s_e * DELTA_N_FS * mask_x, H_PI, n_steps=48, n_bg=N_E)
        uo_15 = angular_spectrum_prop(uo_a, K_PERP2, PRISM_THICKNESS_M - H_PI, N_O)
        ue_15 = angular_spectrum_prop(ue_a, K_PERP2, PRISM_THICKNESS_M - H_PI, N_E)
        ue_15 *= np.exp(1j * K0 * (N_E - N_O) * PRISM_THICKNESS_M)

        row_o = 0.5 * (uo_15[n // 2 - 1, :] + uo_15[n // 2, :])
        row_e = 0.5 * (ue_15[n // 2 - 1, :] + ue_15[n // 2, :])
        I_o_fine = (np.abs(fourier_interp_1d(row_o, coords, x_fine)) ** 2) / I0_o
        I_e_fine = (np.abs(fourier_interp_1d(row_e, coords, x_fine)) ** 2) / I0_e
        I_tot_fine = I_o_fine + I_e_fine

        if s_o == 0.0 and s_e == 0.0:
            idx_eval = 600  # x = 0
        else:
            idx_eval = int(np.argmin(I_tot_fine))

        i_o_val = float(I_o_fine[idx_eval])
        i_e_val = float(I_e_fine[idx_eval])
        i_tot_val = float(I_tot_fine[idx_eval])
        truth_table[label] = {
            "x_eval_um": round(float(x_fine[idx_eval] * 1e6), 3),
            "I_o_over_I0": round(i_o_val, 6),
            "I_e_over_I0": round(i_e_val, 6),
            "I_total_over_I0": round(i_tot_val, 6),
            "ER_o_vs_I0_dB": round(10.0 * math.log10(1.0 / max(i_o_val, 1e-32)), 2) if s_o > 0 else 0.0,
            "ER_e_vs_I0_dB": round(10.0 * math.log10(1.0 / max(i_e_val, 1e-32)), 2) if s_e > 0 else 0.0,
            "ER_total_vs_2I0_dB": round(10.0 * math.log10(2.0 / max(i_tot_val, 1e-32)), 2),
        }

    # 2. Axially separated crossed dual-layer multiplexing:
    # Layer 1 (z = 2.0 mm): vertical o-seam along x = 0; Layer 2 (z = 8.0 mm): horizontal e-seam along y = 0.
    uo = angular_spectrum_prop(u_in, K_PERP2, 2.0e-3, N_O)
    uo = bpm_thick_slab(uo, K_PERP2, DELTA_N_FS * mask_x, H_PI, n_steps=48, n_bg=N_O)
    uo = angular_spectrum_prop(uo, K_PERP2, PRISM_THICKNESS_M - 2.0e-3 - H_PI, N_O)

    ue = angular_spectrum_prop(u_in, K_PERP2, 8.0e-3, N_E)
    ue = bpm_thick_slab(ue, K_PERP2, DELTA_N_FS * mask_y, H_PI, n_steps=48, n_bg=N_E)
    ue = angular_spectrum_prop(ue, K_PERP2, PRISM_THICKNESS_M - 8.0e-3 - H_PI, N_E)

    mo_cross = eval_midline_profile(uo, coords, I0_o)
    me_cross = eval_midline_profile(ue.T, coords, I0_e)
    # Exact sub-pixel intersection intensity: evaluate o-seam minimum along x and e-seam minimum along y
    # (separable at the crossing point because o-seam varies along x and e-seam varies along y)
    I_cross_min_over_2I0 = 0.5 * (mo_cross["I_min_over_I0"] + me_cross["I_min_over_I0"])
    cross_ER_db = 10.0 * math.log10(1.0 / max(I_cross_min_over_2I0, 1e-32))

    # 3. Analyzer / crystal-axis angular misalignment crosstalk sweep (theta_err in degrees)
    iy_probe = int(np.argmin(np.abs(coords - 150.0e-6)))
    row_o_p = uo[iy_probe, :]
    row_e_p = ue[iy_probe, :]
    uo_f = fourier_interp_1d(row_o_p, coords, x_fine)
    ue_f = fourier_interp_1d(row_e_p, coords, x_fine)
    I_ref_p = float(np.max(np.abs(ue_f) ** 2))
    misalign = []
    for deg in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        I_mix = (c * c) * (np.abs(uo_f) ** 2) + (s * s) * (np.abs(ue_f) ** 2)
        i_dark = float(np.min(I_mix))
        misalign.append({
            "misalignment_deg": deg,
            "crosstalk_power_dB": round(10.0 * math.log10(max(s * s, 1e-16)), 2) if deg > 0 else -160.0,
            "ER_o_channel_dB": round(10.0 * math.log10(I_ref_p / max(i_dark, 1e-32)), 2),
        })

    return {
        "n_o": N_O,
        "n_e": N_E,
        "delta_n_birefringence": round(N_O - N_E, 6),
        "beat_length_um": round(L_BEAT * 1e6, 3),
        "beat_cycles_in_15mm_prism": round(PRISM_THICKNESS_M / L_BEAT, 3),
        "co_located_truth_table_15mm": truth_table,
        "crossed_layers_z2mm_z8mm": {
            "o_layer_z2mm_ER_vs_I0_dB": mo_cross["ER_min_vs_I0_dB"],
            "o_layer_z2mm_ER_flank_dB": mo_cross["ER_flank_min_dB"],
            "e_layer_z8mm_ER_vs_I0_dB": me_cross["ER_min_vs_I0_dB"],
            "e_layer_z8mm_ER_flank_dB": me_cross["ER_flank_min_dB"],
            "intersection_total_ER_vs_2I0_dB": round(cross_ER_db, 2),
            "intersection_contrast": round((1.0 - I_cross_min_over_2I0) / (1.0 + I_cross_min_over_2I0), 8),
        },
        "polarization_misalignment_sweep": misalign,
    }


def study_1d_vortex_cores_3d() -> dict:
    """Full 3D BPM through actual finite-thickness staircase fs-inscribed helical phase
    structures in sapphire: 12-sector basal ring (m = 1..12) and c-axis trit (m = 1, 2, 3)."""
    n = 256
    width_m = 1.536e-3  # dx = 6.0 um
    dx, coords, X, Y, _, _, K_PERP2 = make_grid(n, width_m)
    R_grid = np.sqrt(X * X + Y * Y)
    Theta = np.mod(np.arctan2(Y, X), 2.0 * math.pi)
    w0 = 0.28e-3
    u0 = np.exp(-((R_grid / w0) ** 2)) + 0j

    def interp_2d_center_patch(u_z: np.ndarray, half_span_um: float = 30.0, n_pts: int = 31):
        """Exact separable 2D symmetric Fourier interpolation on a small grid around (0, 0)."""
        x_p = np.linspace(-half_span_um * 1e-6, half_span_um * 1e-6, n_pts)
        # First interpolate along x for central 40 rows, then along y
        c0 = n // 2 - 20
        c1 = n // 2 + 20
        sub_y = coords[c0:c1]
        # Build 1D Fourier interpolation matrix for full 256 -> x_p
        m_idx = np.arange(n)
        k_pos = np.where(m_idx < n // 2, m_idx, m_idx - n) * (2.0 * math.pi / (n * dx))
        rel = x_p[:, None] - coords[0]
        F_mat = np.exp(1j * rel * k_pos[None, :]) / n
        F_mat[:, n // 2] = np.cos(math.pi * (x_p - coords[0]) / dx) / n
        # Apply along axis 1 then axis 0: U_patch = F_mat @ fft2(u_z) @ F_mat.T
        U_fft = np.fft.fft2(u_z)
        U_patch = F_mat @ U_fft @ F_mat.T
        return x_p, U_patch

    def run_staircase_vortex(n_sectors: int, charge_m: int, rel_dn_err: float = 0.0, z_eval_mm: float = 15.0) -> dict:
        sector_idx = np.floor(Theta / (2.0 * math.pi / n_sectors)).astype(np.int32) % n_sectors
        step_levels = (sector_idx * charge_m) % n_sectors
        h_max = H_2PI * (n_sectors - 1) / n_sectors
        h_map = (step_levels.astype(np.float64) / n_sectors) * H_2PI
        dn_val = DELTA_N_FS * (1.0 + rel_dn_err)
        n_steps = max(24, 4 * n_sectors)

        if charge_m % n_sectors == 0:
            u_after = angular_spectrum_prop(u0, K_PERP2, H_2PI, N_O)
            h_eff = H_2PI
        else:
            def dn_fn(z_mid: float) -> np.ndarray:
                return np.where(z_mid <= h_map, dn_val, 0.0)
            u_after = bpm_3d_volume(u0, K_PERP2, dn_fn, 0.0, h_max, n_steps=n_steps, n_bg=N_O)
            h_eff = h_max

        u_z = propagate_to_depth(u_after, K_PERP2, z_eval_mm, h_eff)
        I_2d = np.abs(u_z) ** 2
        I_ring_max = float(np.max(I_2d))

        # Exact sub-pixel patch around (0, 0) (31x31 at 2.0 um spacing, center index 15 = exact (0, 0))
        x_p, U_patch = interp_2d_center_patch(u_z, half_span_um=30.0, n_pts=31)
        I_patch = np.abs(U_patch) ** 2
        I_origin = float(I_patch[15, 15])
        I_core_min = float(np.min(I_patch))

        # Radial profile for core radius
        r_bins = np.linspace(0.0, 0.55e-3, 110)
        r_mid = 0.5 * (r_bins[:-1] + r_bins[1:])
        radial_I = np.array([
            float(np.mean(I_2d[(R_grid >= r_bins[i]) & (R_grid < r_bins[i + 1])]))
            if np.any((R_grid >= r_bins[i]) & (R_grid < r_bins[i + 1])) else 0.0
            for i in range(len(r_mid))
        ])
        r_peak_um = float(r_mid[int(np.argmax(radial_I))] * 1e6)
        half_lvl = 0.5 * float(np.max(radial_I))
        r_core_um = 0.0
        if charge_m % n_sectors != 0:
            above = np.where(radial_I >= half_lvl)[0]
            if len(above) > 0:
                r_core_um = float(r_mid[int(above[0])] * 1e6)

        er_db = 10.0 * math.log10(I_ring_max / max(I_core_min, 1e-32))
        er_orig_db = 10.0 * math.log10(I_ring_max / max(I_origin, 1e-32))
        contrast = (I_ring_max - I_core_min) / max(I_ring_max + I_core_min, 1e-32)

        return {
            "charge_m": charge_m,
            "effective_helicity": min(charge_m % n_sectors, n_sectors - (charge_m % n_sectors)),
            "state": "bright_core" if (charge_m % n_sectors == 0) else "dark_filament",
            "I_origin": I_origin,
            "I_core_min": I_core_min,
            "I_ring_max": round(I_ring_max, 5),
            "ER_origin_dB": round(er_orig_db, 2),
            "ER_core_min_dB": round(er_db, 2),
            "contrast": round(contrast, 8),
            "r_core_halfmax_um": round(r_core_um, 1),
            "r_ring_peak_um": round(r_peak_um, 1),
        }

    ring12_rows = [run_staircase_vortex(12, m, 0.0, 15.0) for m in range(1, 13)]
    ring12_depth_m1 = [
        {"z_mm": z_mm, **{k: v for k, v in run_staircase_vortex(12, 1, 0.0, z_mm).items()
                          if k in ("ER_origin_dB", "ER_core_min_dB", "contrast", "r_core_halfmax_um", "I_ring_max")}}
        for z_mm in (1.0, 5.0, 15.0, 30.0)
    ]
    ring12_fab_err = [
        {"charge_m": m, "dn_error_pct": err_pct,
         **{k: v for k, v in run_staircase_vortex(12, m, err_pct / 100.0, 15.0).items()
            if k in ("ER_origin_dB", "ER_core_min_dB", "contrast")}}
        for m in (1, 5, 6) for err_pct in (-5.0, 5.0, 10.0)
    ]
    trit3_rows = [run_staircase_vortex(3, m, 0.0, 15.0) for m in (1, 2, 3)]

    return {
        "grid": f"{n}x{n}",
        "dx_um": round(dx * 1e6, 3),
        "step_depth_12sector_um": round((H_2PI / 12.0) * 1e6, 3),
        "step_depth_3sector_trit_um": round(H_2PI3 * 1e6, 3),
        "z_eval_mm": 15.0,
        "ring12_m1_to_12": ring12_rows,
        "ring12_m1_depth_evolution": ring12_depth_m1,
        "ring12_fab_error_check": ring12_fab_err,
        "trit3_c_axis_m1_to_3": trit3_rows,
    }


def study_2_stage2_sle_core_3d() -> dict:
    """Full 3D wave optics of the Stage 2 monolithic SLE 12-vessel sapphire core:
    curved prolate ellipsoid wall vs flat-windowed micro-concave mirror Fabry-Perot
    cavities at R = 100, 30, 10 um (water & n-pentane)."""
    cavities_out = []

    for fluid_name, n_liq, alpha_liq in [
        ("water", N_WATER, ALPHA_WATER),
        ("pentane", N_PENTANE, ALPHA_PENTANE),
    ]:
        for R_um in (100.0, 30.0, 10.0):
            R_m = R_um * 1e-6
            L_cav = 2.0 * R_m
            t_sep = 0.15 * R_m
            n = 256
            width_m = 6.0 * R_m
            dx, coords, X, Y, _, _, K_PERP2 = make_grid(n, width_m)
            R_grid = np.sqrt(X * X + Y * Y)

            w0 = 0.32 * R_m
            u0 = np.exp(-((R_grid / w0) ** 2)) + 0j
            u0 /= math.sqrt(float(np.sum(np.abs(u0) ** 2)))

            # Case A: Literal curved prolate ellipsoid cavity (n_liq inside, n_o outside)
            def dn_ellipsoid(z_mid: float) -> np.ndarray:
                arg = 1.0 - (z_mid / R_m) ** 2
                if arg <= 0.0:
                    return np.zeros_like(R_grid)
                r_z = R_m * math.sqrt(arg)
                return (n_liq - N_O) * 0.5 * (1.0 - np.tanh((R_grid - r_z) / (0.6 * dx)))

            u_ell = bpm_3d_volume(u0, K_PERP2, dn_ellipsoid, -R_m, R_m, n_steps=40, n_bg=N_O)
            overlap_ell = float(abs(np.sum(np.conj(u0) * u_ell)) ** 2)
            rt_loss_ell = 1.0 - overlap_ell ** 2
            finesse_ell_ceiling = math.pi / max(rt_loss_ell, 1e-9)

            # Case B: Flat-windowed SLE cavity with micro-concave mirror (plano-concave g = 0.90)
            R_curv = max(10.0 * L_cav, 250.0e-6)
            w_cav = math.sqrt((LAMBDA_OPT / (math.pi * n_liq)) * math.sqrt(L_cav * (R_curv - L_cav)))
            if w_cav > 0.35 * R_m:
                w_target = 0.30 * R_m
                val = ((math.pi * n_liq * w_target * w_target) / LAMBDA_OPT) ** 2 / L_cav
                R_curv = L_cav + val
                w_cav = w_target

            u_cav0 = np.exp(-((R_grid / w_cav) ** 2)) + 0j
            u_cav0 /= math.sqrt(float(np.sum(np.abs(u_cav0) ** 2)))
            wall_mask = 0.5 * (1.0 + np.tanh((R_grid - R_m) / (0.6 * dx)))
            dn_cyl = (N_O - n_liq) * wall_mask
            alpha_cyl = alpha_liq * (1.0 - wall_mask)
            mirror_phase = np.exp(-1j * (K0 * n_liq) * (R_grid * R_grid) / R_curv)

            u_fwd = bpm_thick_slab(u_cav0, K_PERP2, dn_cyl, L_cav, n_steps=24, n_bg=n_liq, alpha_xy=alpha_cyl)
            u_ref = u_fwd * mirror_phase
            u_rt = bpm_thick_slab(u_ref, K_PERP2, dn_cyl, L_cav, n_steps=24, n_bg=n_liq, alpha_xy=alpha_cyl)

            rt_overlap_pow = float(abs(np.sum(np.conj(u_cav0) * u_rt)) ** 2)
            abs_loss_rt = 1.0 - math.exp(-2.0 * alpha_liq * L_cav)
            total_loss_rt = max(0.0, 1.0 - rt_overlap_pow)
            diff_loss_rt = max(0.0, total_loss_rt - abs_loss_rt)
            # Cavity finesse including liquid loss + 3D diffraction + 209.4 ppm mirror loss (F_design = 30,000)
            finesse_3d_ceiling = (2.0 * math.pi) / max(2.0 * total_loss_rt + 2.0e-5, 1e-12)
            finesse_3d_achieved = min(30000.0, (2.0 * math.pi) / max(total_loss_rt + 2.094395e-4, 1e-12))

            # Adjacent-rail optical crosstalk across septum t_sep
            x_rail_b = 2.0 * R_m + t_sep
            r_rail_b = np.sqrt((X - x_rail_b) ** 2 + Y ** 2)
            xtalk_power = float(np.sum(np.abs(u_rt[r_rail_b <= R_m]) ** 2))
            xtalk_dB = 10.0 * math.log10(max(xtalk_power, 1e-32))

            # 3D acoustic-optical overlap eta_opt (neckless uniform Helmholtz mode vs radial J0 mode)
            x_bess = 3.83170597 * np.minimum(R_grid / R_m, 1.0)
            j0_vals = np.ones_like(x_bess)
            term = np.ones_like(x_bess)
            for m_k in range(1, 14):
                term *= -(0.25 * x_bess * x_bess) / (m_k * m_k)
                j0_vals += term
            I_mode = np.abs(u_cav0) ** 2
            eta_uniform = float(np.sum(I_mode[R_grid <= R_m]))
            eta_radial_j0 = float(np.sum(I_mode[R_grid <= R_m] * j0_vals[R_grid <= R_m]))

            # Coherent shadow-seam superposition between active cavity (pi phase shift) and K=0 null control
            dn_sp_pi = (LAMBDA_OPT / (2.0 * L_cav)) * (1.0 - wall_mask)
            u_act_sp = bpm_thick_slab(u_cav0, K_PERP2, dn_cyl + dn_sp_pi, L_cav, n_steps=24, n_bg=n_liq, alpha_xy=alpha_cyl)
            u_null_sp = u_fwd
            u_sum = 0.5 * (u_act_sp + u_null_sp)
            u_diff = 0.5 * (u_act_sp - u_null_sp)
            I_seam_dark = float(np.sum(np.abs(u_sum) ** 2))
            I_seam_bright = float(np.sum(np.abs(u_diff) ** 2))
            seam_er_db = 10.0 * math.log10(I_seam_bright / max(I_seam_dark, 1e-32))

            cavities_out.append({
                "fluid": fluid_name,
                "n_liquid": n_liq,
                "radius_um": R_um,
                "L_opt_um": round(L_cav * 1e6, 2),
                "w_cav_um": round(w_cav * 1e6, 3),
                "R_curv_mirror_um": round(R_curv * 1e6, 1),
                "curved_ellipsoid_single_pass_overlap": round(overlap_ell, 6),
                "curved_ellipsoid_rt_loss_pct": round(100.0 * rt_loss_ell, 3),
                "curved_ellipsoid_finesse_ceiling": round(finesse_ell_ceiling, 2),
                "flat_window_rt_total_loss_ppm": round(total_loss_rt * 1e6, 3),
                "flat_window_rt_abs_loss_ppm": round(abs_loss_rt * 1e6, 3),
                "flat_window_rt_diff_loss_ppm": round(diff_loss_rt * 1e6, 3),
                "flat_window_finesse_3d_ceiling": round(finesse_3d_ceiling, 1),
                "flat_window_finesse_3d_achieved": round(finesse_3d_achieved, 1),
                "adjacent_rail_xtalk_power": xtalk_power,
                "adjacent_rail_xtalk_dB": round(xtalk_dB, 2),
                "eta_opt_uniform_helmholtz": round(eta_uniform, 6),
                "eta_opt_radial_J0": round(eta_radial_j0, 6),
                "active_vs_null_pi_seam_ER_dB": round(seam_er_db, 2),
            })

    return {"cavities": cavities_out}


def main() -> None:
    t0 = time.time()
    print("Running Section 19.5 full 3D wave-optics BPM verification (exact Fourier interp)...")

    s1a = study_1a_seam_vs_depth()
    print(f"  [1A] Stage 1 pi-seam vs depth done ({time.time() - t0:.2f}s), "
          f"unitary_err={s1a['unitary_energy_error']:.2e}")
    for d in s1a["depths"]:
        print(f"       z={d['z_mm']:5.1f} mm: thin ER_axis={d['thin_screen_ER_axis_dB']:6.1f} dB | "
              f"thick ER_flank={d['thick_smooth_ER_flank_dB']:5.2f} dB (C={d['thick_smooth_contrast_min']:.6f}, "
              f"x_min={d['thick_smooth_x_min_um']:+5.2f} um) | ER_axis={d['thick_smooth_ER_axis_dB']:5.2f} dB")

    t1 = time.time()
    s1b = study_1b_fabrication_tolerances()
    print(f"  [1B] Fabrication tolerances done ({time.time() - t1:.2f}s)")
    for r in s1b["delta_n_fs_sweep"]:
        if r["dn_error_pct"] in (-20.0, -10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0):
            print(f"       dn_err={r['dn_error_pct']:+5.1f}%: ER_axis={r['ER_axis_15mm_dB']:5.2f} dB "
                  f"(analytic {r['analytic_axis_ER_dB']:5.2f} dB) | ER_flank={r['ER_flank_15mm_dB']:5.2f} dB "
                  f"(C={r['contrast_min_15mm']:.6f})")

    t2 = time.time()
    s1c = study_1c_birefringent_dual_layers()
    print(f"  [1C] Birefringent o/e dual layers done ({time.time() - t2:.2f}s)")
    for k, v in s1c["co_located_truth_table_15mm"].items():
        print(f"       {k:28s}: I_o={v['I_o_over_I0']:.5f}, I_e={v['I_e_over_I0']:.5f}, "
              f"I_tot={v['I_total_over_I0']:.5f}, ER_tot={v['ER_total_vs_2I0_dB']:.2f} dB")
    cl = s1c["crossed_layers_z2mm_z8mm"]
    print(f"       Crossed layers (z=2,8 mm): o={cl['o_layer_z2mm_ER_vs_I0_dB']:.2f} dB, "
          f"e={cl['e_layer_z8mm_ER_vs_I0_dB']:.2f} dB, intersec={cl['intersection_total_ER_vs_2I0_dB']:.2f} dB")

    t3 = time.time()
    s1d = study_1d_vortex_cores_3d()
    print(f"  [1D] 12-sector & trit 3D vortices done ({time.time() - t3:.2f}s)")
    for v in s1d["ring12_m1_to_12"]:
        print(f"       12-ring m={v['charge_m']:2d} ({v['state']:13s}): "
              f"ER_orig={v['ER_origin_dB']:6.2f} dB, ER_min={v['ER_core_min_dB']:6.2f} dB, "
              f"C={v['contrast']:.6f}, r_core={v['r_core_halfmax_um']:5.1f} um")
    for v in s1d["trit3_c_axis_m1_to_3"]:
        print(f"       c-trit  m={v['charge_m']:2d} ({v['state']:13s}): "
              f"ER_orig={v['ER_origin_dB']:6.2f} dB, ER_min={v['ER_core_min_dB']:6.2f} dB, "
              f"C={v['contrast']:.6f}")

    t4 = time.time()
    s2 = study_2_stage2_sle_core_3d()
    print(f"  [2]  Stage 2 SLE 12-vessel 3D cavities done ({time.time() - t4:.2f}s)")
    for c in s2["cavities"]:
        print(f"       {c['fluid']:7s} R={c['radius_um']:5.1f} um: ellip_ovlp={c['curved_ellipsoid_single_pass_overlap']:.4f} "
              f"(F_ceil={c['curved_ellipsoid_finesse_ceiling']:5.1f}) | flat_loss={c['flat_window_rt_total_loss_ppm']:6.2f} ppm "
              f"(F_3d={c['flat_window_finesse_3d_achieved']:.0f}) | xtalk={c['adjacent_rail_xtalk_dB']:6.1f} dB | "
              f"seam_ER={c['active_vs_null_pi_seam_ER_dB']:5.2f} dB")

    out_path = Path(__file__).resolve().parent / "s19_5_shadow_waveoptics_3d_results.json"
    result = {
        "section": "19.5",
        "method": "full_3d_wide_angle_split_step_angular_spectrum_bpm",
        "wavelength_nm": 532.0,
        "runtime_s": round(time.time() - t0, 2),
        "stage1_seam_vs_depth": s1a,
        "stage1_fabrication_tolerances": s1b,
        "stage1_birefringent_dual_layers": s1c,
        "stage1_vortex_cores_3d": s1d,
        "stage2_sle_cavities_3d": s2,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
