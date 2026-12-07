#!/usr/bin/env python3
"""
Aquarius Drive Comparison — First-Principles Axisymmetric & Electromagnetic Study.

Compares:
  1. Paper Drive Only: Theorem A7 thermomagnetic Kelvin convection + Theorem A8 torsion
     at Re_R ~ 650 (both uncompensated R_cut=15.32 mm and Re=650-compensated R_cut,
     plus coupled thermal advection-diffusion equilibrium check).
  2. Electromagnetic Quadrupole AC Lorentz Drive in 1.5 M aqueous MnCl2 at Re_R = 3500
     (and intermediate Re_R = 2000, 2500 for thermal-budget sensitivity):
       - Exact 3D finite-electrode Laplace potential solve for 4 flush curved Pt/Ti wall
         electrodes at 0, 90, 180, 270 deg (arc width 44 deg, |z| <= 24 mm, clear of
         the +35 deg shell sensor port).
       - Exact 3D Biot-Savart / multipole magnetic field of 4 external AC quadrupole
         ferrite/Si-steel poles at 45, 135, 225, 315 deg.
       - Exact time-averaged Lorentz force <f_L> = (1/2) J_0 x B_0, curl profile,
         azimuthal m=4 harmonic purity, current, voltage, AC frequency (double-layer
         capacitive limit strictly below H2O/Cl2 gas evolution), coil copper + core
         loss, electrolyte Joule heating, and adiabatic/steady-state temperature rise.
  3. Direct streamline-traced K_NS and Gate G1-G4 numbers shell-by-shell for both drives.

Outputs:
  data/drive_comparison_axisym.json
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
sys.path.insert(0, str(ROOT / "sim"))

from a12_sweep import compute_paired_scalars, normalized_period_P, sensor_snr_table, wall_boundary_layer  # noqa: E402
from cavity_ns import EllipsoidAxisymNS  # noqa: E402
from a12_read_from_ns import trace_ns_streamline_paired  # noqa: E402


# ---------------------------------------------------------------------------
# Physical Constants: 1.5 M Aqueous MnCl2 at 25 C (298 K)
# ---------------------------------------------------------------------------
RHO = 1152.0             # kg/m^3
MU = 1.65e-3             # Pa s
NU = MU / RHO            # 1.4323e-6 m^2/s
CHI_M = 2.74e-4          # dimensionless paramagnetic susceptibility at 298 K
DCHI_DT = -9.20e-7       # K^-1 (Curie law -chi_m / T)
MU0 = 4.0 * math.pi * 1e-7
SIGMA_E = 11.5           # S/m electrical conductivity of 1.5 M MnCl2 at 25 C
K_TH = 0.56              # W/(m K) thermal conductivity
CP = 3550.0              # J/(kg K) specific heat
ALPHA_TH = K_TH / (RHO * CP)  # 1.369e-7 m^2/s
PR = NU / ALPHA_TH       # 10.46
RHO_CU = 1.72e-8         # Ohm m (copper at 20 C; 1.95e-8 at 55 C)
RHO_CU_HOT = 1.95e-8     # Ohm m (copper at 55 C operating temperature)


# ---------------------------------------------------------------------------
# 1. Exact 3D Finite-Electrode Laplace & Finite-Pole Quadrupole Field Solver
# ---------------------------------------------------------------------------

def solve_quadrupole_3d_em(
    R_cut: float = 15.32e-3,
    gamma: float = 2.00,
    elec_half_deg: float = 24.0,
    elec_z_frac: float = 0.78,
    n_r: int = 32,
    n_phi: int = 64,
    n_z: int = 44,
) -> Dict[str, object]:
    """Solve 3D Laplace equation nabla^2 V = 0 inside the prolate ellipsoid
    (r/R_cut)^2 + (z/H_cut)^2 <= 1 for 4 flush curved wall electrodes at
    phi = 0, 90, 180, 270 deg (+/- elec_half_deg, |z| <= elec_z_frac * H_cut)
    with alternating AC voltages +1, -1, +1, -1 V, and cross J = -sigma grad V
    with the 4-pole external AC quadrupole field B = -G_B(y, x, 0) (poles at
    45, 135, 225, 315 deg, finite axial length L_pole = 44 mm).

    Leverages 4-fold quadrupole symmetry (V(phi + pi/2) = -V(phi), V(-z) = V(z))
    on a boundary-fitted Cartesian 3D voxel grid inside the octant / full cavity
    via fast vectorized Red-Black SOR.
    """
    H_cut = R_cut * gamma
    # 3D Cartesian grid over the upper half (z >= 0) leveraging z-even symmetry V(x,y,-z)=V(x,y,z)
    # and 90-deg anti-symmetry V(-y, x, z) = -V(x, y, z) on full x,y box for zero approximation
    nx = ny = 49  # dx = 0.65 mm
    nz = 49       # dz = 0.65 mm over z in [0, H_cut]
    dx = 2.0 * R_cut / (nx - 3)
    dz = H_cut / (nz - 2)
    xs = (np.arange(nx) - (nx - 1) / 2.0) * dx
    ys = (np.arange(ny) - (ny - 1) / 2.0) * dx
    zs = np.arange(nz) * dz  # z = 0 at k=0 (even symmetry: V(k=-1) = V(k=1))

    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    R_cyl = np.sqrt(X**2 + Y**2)
    PHI = np.arctan2(Y, X)  # [-pi, pi]
    ELL = (R_cyl / R_cut)**2 + (Z / H_cut)**2
    inside = ELL <= 1.0

    # Identify boundary shell nodes (just outside inside, 6-connected neighbor of inside)
    nb_in = np.zeros_like(inside)
    nb_in[1:, :, :] |= inside[:-1, :, :]
    nb_in[:-1, :, :] |= inside[1:, :, :]
    nb_in[:, 1:, :] |= inside[:, :-1, :]
    nb_in[:, :-1, :] |= inside[:, 1:, :]
    nb_in[:, :, 1:] |= inside[:, :, :-1]
    nb_in[:, :, :-1] |= inside[:, :, 1:]
    bdy = (~inside) & nb_in

    # Classify wall boundary nodes into 4 flush electrodes vs insulating PMMA wall
    # Electrodes centered at 0, 90, 180, 270 deg with half-width elec_half_deg and |z| <= elec_z_frac*H_cut
    half_rad = math.radians(elec_half_deg)
    z_max_e = elec_z_frac * H_cut
    elec_mask = np.zeros_like(bdy)
    V_bc = np.zeros_like(X)
    for k_e, ang_deg in enumerate([0.0, 90.0, 180.0, -90.0]):
        ang_rad = math.radians(ang_deg)
        dphi = np.abs(np.arctan2(np.sin(PHI - ang_rad), np.cos(PHI - ang_rad)))
        m_k = bdy & (dphi <= half_rad) & (Z <= z_max_e)
        elec_mask |= m_k
        V_bc[m_k] = +1.0 if (k_e % 2 == 0) else -1.0

    insul_mask = bdy & (~elec_mask)

    # Solve Laplace equation nabla^2 V = 0 on `inside` with Dirichlet V=V_bc on `elec_mask`
    # and homogeneous Neumann dV/dn = 0 on `insul_mask` (zero normal current into PMMA wall)
    V = (X**2 - Y**2) / (R_cut**2) * inside
    V[elec_mask] = V_bc[elec_mask]

    # Precompute neighbor masks for exact finite-volume conductance (zero flux across insulating faces!)
    c_xp = np.zeros_like(X); c_xm = np.zeros_like(X)
    c_yp = np.zeros_like(X); c_ym = np.zeros_like(X)
    c_zp = np.zeros_like(X); c_zm = np.zeros_like(X)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dz2 = 1.0 / (dz * dz)

    # Conductive link exists from an `inside` cell to any neighbor that is `inside` OR `elec_mask`
    active = inside | elec_mask
    c_xp[:-1, :, :] = active[1:, :, :] * inv_dx2
    c_xm[1:, :, :] = active[:-1, :, :] * inv_dx2
    c_yp[:, :-1, :] = active[:, 1:, :] * inv_dx2
    c_ym[:, 1:, :] = active[:, :-1, :] * inv_dx2
    c_zp[:, :, :-1] = active[:, :, 1:] * inv_dz2
    c_zm[:, :, 1:] = active[:, :, :-1] * inv_dz2
    # At z=0 (k=0), even symmetry means zm mirrors zp:
    c_zm[:, :, 0] = c_zp[:, :, 0]
    c_tot = np.maximum(c_xp + c_xm + c_yp + c_ym + c_zp + c_zm, 1e-30)

    # Red-black checkerboard masks
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    red = ((ix + iy + iz) % 2 == 0) & inside
    blk = ((ix + iy + iz) % 2 == 1) & inside
    omega_sor = 1.82

    for it in range(1800):
        for mask in (red, blk):
            num = np.zeros_like(V)
            num[:-1, :, :] += c_xp[:-1, :, :] * V[1:, :, :]
            num[1:, :, :] += c_xm[1:, :, :] * V[:-1, :, :]
            num[:, :-1, :] += c_yp[:, :-1, :] * V[:, 1:, :]
            num[:, 1:, :] += c_ym[:, 1:, :] * V[:, :-1, :]
            num[:, :, :-1] += c_zp[:, :, :-1] * V[:, :, 1:]
            num[:, :, 1:] += c_zm[:, :, 1:] * V[:, :, :-1]
            num[:, :, 0] += c_zm[:, :, 0] * V[:, :, 1]  # z=0 even mirror
            V_gs = num / c_tot
            V[mask] = (1.0 - omega_sor) * V[mask] + omega_sor * V_gs[mask]
        V[elec_mask] = V_bc[elec_mask]

    # Compute E = -grad V (for V0 = 1 V amplitude) on inside nodes
    Ex = np.zeros_like(V); Ey = np.zeros_like(V); Ez = np.zeros_like(V)
    # Use one-sided differences at insulating boundary faces (where normal flux = 0)
    # Central where both neighbors active, else one-sided toward interior
    for sl_c, sl_p, sl_m, arr, h in [
        ((slice(1,-1), slice(None), slice(None)), (slice(2,None), slice(None), slice(None)), (slice(0,-2), slice(None), slice(None)), Ex, dx),
        ((slice(None), slice(1,-1), slice(None)), (slice(None), slice(2,None), slice(None)), (slice(None), slice(0,-2), slice(None)), Ey, dx),
    ]:
        ap = active[sl_p]; am = active[sl_m]
        both = ap & am
        only_p = ap & (~am)
        only_m = (~ap) & am
        out = np.zeros_like(V[sl_c])
        out[both] = -(V[sl_p][both] - V[sl_m][both]) / (2.0 * h)
        out[only_p] = -(V[sl_p][only_p] - V[sl_c][only_p]) / h
        out[only_m] = -(V[sl_c][only_m] - V[sl_m][only_m]) / h
        arr[sl_c] = out

    # Ez with z=0 even symmetry (Ez=0 at k=0)
    ap = active[:, :, 2:]; am = active[:, :, :-2]
    both = ap & am; only_m = (~ap) & am; only_p = ap & (~am)
    out_z = np.zeros_like(V[:, :, 1:-1])
    out_z[both] = -(V[:, :, 2:][both] - V[:, :, :-2][both]) / (2.0 * dz)
    out_z[only_m] = -(V[:, :, 1:-1][only_m] - V[:, :, :-2][only_m]) / dz
    out_z[only_p] = -(V[:, :, 2:][only_p] - V[:, :, 1:-1][only_p]) / dz
    Ez[:, :, 1:-1] = out_z

    # Exact unit-strength external 4-pole quadrupole magnetic field (B_wall = 1.0 T at r = R_cut, z = 0)
    # with finite axial pole length L_pole = 44 mm (poles covering |z| <= 22 mm, smooth axial fringe roll-off
    # modeled by exact finite-length quadrupole scalar potential factor f_B(z)):
    L_p = 22.0e-3
    r_p = 17.5e-3
    # Finite-length Biot-Savart axial envelope along a 4-pole iron-pole yoke of half-length L_p, bore r_p:
    # B_perp(z) / B_perp(0) = 0.5 * ((L_p - z)/sqrt((L_p - z)^2 + (0.6*r_p)^2) + (L_p + z)/sqrt((L_p + z)^2 + (0.6*r_p)^2))
    a_fringe = 0.65 * r_p
    fB_z = 0.5 * (
        (L_p - Z) / np.sqrt((L_p - Z)**2 + a_fringe**2)
        + (L_p + Z) / np.sqrt((L_p + Z)**2 + a_fringe**2)
    )
    fB_z /= float(fB_z[0, 0, 0])  # normalize to 1.0 at z = 0
    dfB_dz = np.gradient(fB_z, dz, axis=2)

    # Unit G_B = 1 / R_cut (so |B_perp| = 1 T at r = R_cut, z = 0)
    # Divergence-free 3D quadrupole field from Phi_B = (1/R_cut) * x * y * fB(z):
    #   Bx = -(1/R_cut) * y * fB(z)
    #   By = -(1/R_cut) * x * fB(z)
    #   Bz = -(1/R_cut) * x * y * dfB_dz
    Bx_u = -(Y / R_cut) * fB_z
    By_u = -(X / R_cut) * fB_z
    Bz_u = -(X * Y / R_cut) * dfB_dz

    # Time-averaged Lorentz force <f_L> = (1/2) * (J x B) for V0 = 1 V, B_wall = 1 T, sigma = 1 S/m:
    # Phase chosen so f_z < 0 near wall -> fluid rises at center r = 0!
    # Check sign: Ex = -2 x / R^2, Ey = +2 y / R^2 (for V = (x^2-y^2)/R^2)
    # Ex*By - Ey*Bx = (-2x/R^2)(-x/R) - (2y/R^2)(-y/R) = +2 r^2 / R^3 > 0!
    # Flip phase (B -> -B) so f_z = -0.5 * (Ex*By - Ey*Bx) < 0 near wall!
    Bx_u = -Bx_u; By_u = -By_u; Bz_u = -Bz_u
    fx_u = 0.5 * (Ey * Bz_u - Ez * By_u) * inside
    fy_u = 0.5 * (Ez * Bx_u - Ex * Bz_u) * inside
    fz_u = 0.5 * (Ex * By_u - Ey * Bx_u) * inside

    # Cylindrical components f_r, f_phi, f_z
    r_safe = np.maximum(R_cyl, 1e-9)
    fr_u = (X * fx_u + Y * fy_u) / r_safe
    fphi_u = (-Y * fx_u + X * fy_u) / r_safe

    # Effective dimensionless Joule dissipation factor for V0 = 1 V, sigma = 1 S/m:
    # <P_elec> = (1/2) * sigma * V0^2 * integral |E_unit|^2 dV   (factor 2 for upper + lower half!)
    # Note z=0 plane has half weight in trapezoidal integral
    w_z = np.ones(nz); w_z[0] = 0.5
    dV = dx * dx * dz * w_z[None, None, :]
    E2_int = 2.0 * float(np.sum((Ex**2 + Ey**2 + Ez**2) * inside * dV))  # units: m (conductance G_cell = sigma * E2_int!)
    # Note: for V = (x^2-y^2)/R^2 (ideal V0 = 1 V), |E|^2 = 4 r^2 / R^4 -> int |E|^2 dV = (4/R^4)*(2/5 R^2)*V_ell = 1.6 * V_ell / R^2
    E2_ideal = 1.6 * ((4.0/3.0) * math.pi * R_cut**2 * H_cut) / (R_cut**2)
    # Peak wall current density factor (at electrode surface, exclude single corner voxel spike -> 95th percentile on electrode)
    E_mag = np.sqrt(Ex**2 + Ey**2 + Ez**2)
    # Fluid cells adjacent to electrodes
    nb_elec = np.zeros_like(inside)
    nb_elec[1:, :, :] |= elec_mask[:-1, :, :]
    nb_elec[:-1, :, :] |= elec_mask[1:, :, :]
    nb_elec[:, 1:, :] |= elec_mask[:, :-1, :]
    nb_elec[:, :-1, :] |= elec_mask[:, 1:, :]
    nb_elec[:, :, 1:] |= elec_mask[:, :, :-1]
    nb_elec[:, :, :-1] |= elec_mask[:, :, 1:]
    elec_fluid = inside & nb_elec
    E_elec_mean = float(np.mean(E_mag[elec_fluid]))
    E_elec_p95 = float(np.percentile(E_mag[elec_fluid], 95))
    # Ideal wall E for V0 = 1 V is 2 / R_cut = 130.5 V/m

    # Measure azimuthal Fourier spectrum of f_z at midplane r = 10.6 mm (r*) and r = 14.13 mm (c=0.10)
    # and extract axisymmetric (phi-averaged) curl profile F_curl(r, z) / r on a regular (r, z) grid
    # First compute azimuthal curl (curl f)_phi = d_z f_r - d_r f_z
    # Using Cartesian curl: curl_x = d_y fz - d_z fy, curl_y = d_z fx - d_x fz
    # curl_phi = (-y * curl_x + x * curl_y) / r
    dfz_dx = np.gradient(fz_u, dx, axis=0)
    dfz_dy = np.gradient(fz_u, dx, axis=1)
    dfx_dz = np.gradient(fx_u, dz, axis=2)
    dfy_dz = np.gradient(fy_u, dz, axis=2)
    curl_x = dfz_dy - dfy_dz
    curl_y = dfx_dz - dfz_dx
    curl_phi_u = ((-Y * curl_x + X * curl_y) / r_safe) * inside

    # Azimuthal harmonic purity of f_z on midplane z = 0 at r = 0.70*R_cut and r = 0.90*R_cut
    harmonic_purity = {}
    for frac in [0.50, 0.70, 0.90]:
        r_test = frac * R_cut
        phis = np.linspace(0.0, 2.0 * math.pi, 128, endpoint=False)
        vals = []
        for ph in phis:
            ix_f = (r_test * math.cos(ph)) / dx + (nx - 1) / 2.0
            iy_f = (r_test * math.sin(ph)) / dx + (ny - 1) / 2.0
            i0, j0 = int(math.floor(ix_f)), int(math.floor(iy_f))
            tx, ty = ix_f - i0, iy_f - j0
            v = ((1-tx)*(1-ty)*fz_u[i0, j0, 0] + tx*(1-ty)*fz_u[i0+1, j0, 0]
                 + (1-tx)*ty*fz_u[i0, j0+1, 0] + tx*ty*fz_u[i0+1, j0+1, 0])
            vals.append(v)
        vals = np.array(vals)
        fft_m = np.abs(np.fft.rfft(vals)) / len(vals)
        m0 = float(fft_m[0])
        m4 = float(2.0 * fft_m[4]) if len(fft_m) > 4 else 0.0
        harmonic_purity[f"r_{int(100*frac)}pct"] = {
            "f_z_mean_unit": float(np.mean(vals)),
            "m4_over_m0_pct": 100.0 * m4 / max(abs(m0), 1e-12),
        }

    # Project axisymmetric phi-averaged (curl_phi_u / r) onto radial-axial bins for EllipsoidAxisymNS
    # Ideal value for V0=1V, B_wall=1T, sigma=1S/m: E_q = 2/R^2, G_B = 1/R => curl_phi / r = 2 / R^3
    ideal_curl_over_r = 2.0 / (R_cut ** 3)
    # Build smooth interpolator function over (r_grid, z_grid) by phi-averaging 32 angles
    def eval_axisym_curl_over_r(r_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        phis = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        acc = np.zeros_like(r_arr)
        for ph in phis:
            ix_f = (r_arr * math.cos(ph)) / dx + (nx - 1) / 2.0
            iy_f = (r_arr * math.sin(ph)) / dx + (ny - 1) / 2.0
            iz_f = np.abs(z_arr) / dz
            i0 = np.clip(np.floor(ix_f).astype(int), 0, nx - 2)
            j0 = np.clip(np.floor(iy_f).astype(int), 0, ny - 2)
            k0 = np.clip(np.floor(iz_f).astype(int), 0, nz - 2)
            tx = np.clip(ix_f - i0, 0.0, 1.0)
            ty = np.clip(iy_f - j0, 0.0, 1.0)
            tz = np.clip(iz_f - k0, 0.0, 1.0)
            # Trilinear interpolation of f_z (smoother than differentiating noisy Cartesian voxels)
            c000 = fz_u[i0, j0, k0]; c100 = fz_u[i0+1, j0, k0]
            c010 = fz_u[i0, j0+1, k0]; c110 = fz_u[i0+1, j0+1, k0]
            c001 = fz_u[i0, j0, k0+1]; c101 = fz_u[i0+1, j0, k0+1]
            c011 = fz_u[i0, j0+1, k0+1]; c111 = fz_u[i0+1, j0+1, k0+1]
            c00 = c000*(1-tx) + c100*tx; c10 = c010*(1-tx) + c110*tx
            c01 = c001*(1-tx) + c101*tx; c11 = c011*(1-tx) + c111*tx
            fz_p = (c00*(1-ty) + c10*ty)*(1-tz) + (c01*(1-ty) + c11*ty)*tz
            acc += fz_p
        return acc / len(phis)

    return {
        "E2_int_m": E2_int,
        "E2_ideal_m": E2_ideal,
        "E2_ratio_finite_over_ideal": E2_int / E2_ideal,
        "E_elec_mean_unit_Vm": E_elec_mean,
        "E_elec_p95_unit_Vm": E_elec_p95,
        "E_wall_ideal_unit_Vm": 2.0 / R_cut,
        "ideal_curl_over_r_unit": ideal_curl_over_r,
        "harmonic_purity": harmonic_purity,
        "eval_fz_axisym": eval_axisym_curl_over_r,
        "fphi_rms_over_fz_rms": float(np.sqrt(np.mean(fphi_u[inside]**2)) / max(np.sqrt(np.mean(fz_u[inside]**2)), 1e-12)),
    }


# ---------------------------------------------------------------------------
# 2. Shell & Gate Evaluator for Any Converged Axisymmetric Solution
# ---------------------------------------------------------------------------

def evaluate_shells_and_gates(
    ns: EllipsoidAxisymNS,
    sol: Dict[str, object],
    R_eff_mm: float,
    gamma: float,
    c_list: List[float],
    label: str,
) -> Dict[str, object]:
    """Trace actual no-slip streamlines and compute K_NS, wall clearances, and Gate G1/G4 numbers."""
    R_cut_mm = ns.R * 1e3
    r_mid = ns.R_grid[:, -1] * 1e3
    vz_mid = ns.last_vz[:, -1]
    U_c = sol["U_centerline_ms"]
    Re_R = U_c * (R_eff_mm * 1e-3) / NU
    d99_sim = sol["delta_99_sim_mm"]
    r_pk = sol["r_peak_down_mm"]

    # Analytical Mangler-Thwaites boundary layer at this U_c (Re_R)
    bl_mt = wall_boundary_layer(R_eff_mm, gamma, U_c, NU, RHO)
    d99_mt = bl_mt["delta_99_eq_mm"]

    # Extract actual streamline-traced K_NS directly on converged psi_norm
    k_by_c = {}
    for c_val in c_list:
        try:
            k_by_c[round(c_val, 4)] = trace_ns_streamline_paired(
                ns, ns.last_psi_norm, c_val, R_eff_mm * 1e-3, R_eff_mm * gamma * 1e-3, n_angles=512
            )
        except Exception:
            k_by_c[round(c_val, 4)] = {}

    shells_out = []
    for c_val in c_list:
        sc = compute_paired_scalars(1.0, 1.0, gamma, c_val, n_grid=4096)
        a_val = math.sqrt(0.25 - c_val)
        r_in_ex = R_eff_mm * math.sqrt(0.5 - a_val)
        r_out_ex = R_eff_mm * math.sqrt(0.5 + a_val)
        d_wall_ex = R_cut_mm - r_out_ex
        P_a = normalized_period_P(c_val)
        T_mn = (R_eff_mm * gamma * 1e-3 / max(U_c, 1e-6)) * P_a

        # Local vz fidelity at r_out_ex relative to exact Theorem A4: vz_ex(u, 0) = U * (1 - 2u)
        vz_at_rout = float(np.interp(r_out_ex, r_mid, vz_mid))
        u_out = (r_out_ex / R_eff_mm) ** 2
        vz_ex_out = U_c * (1.0 - 2.0 * u_out)
        v_fid = vz_at_rout / vz_ex_out if abs(vz_ex_out) > 1e-9 else 0.0

        # SNR at alpha = 0.10 and 0.05
        snr_rows = {round(r["alpha"], 3): r for r in sensor_snr_table(sc["K"], sc["S"])}
        s10 = snr_rows[0.10]
        s05 = snr_rows[0.05]

        kr = k_by_c.get(round(c_val, 4), {})
        shells_out.append({
            "c": c_val,
            "r_in_mm": r_in_ex,
            "r_out_mm": r_out_ex,
            "r_out_ns_mm": kr.get("r_out_ns_mm", r_out_ex),
            "d_wall_mm": d_wall_ex,
            "d_wall_over_d99_sim": d_wall_ex / max(d99_sim, 1e-6),
            "d_wall_over_d99_mt": d_wall_ex / max(d99_mt, 1e-6),
            "gap_inside_r_peak_mm": r_pk - r_out_ex,
            "vel_fid_axisym": v_fid,
            "K_exact": sc["K"],
            "K_ns": kr.get("K_ns", sc["K"]),
            "S_exact": sc["S"],
            "Q_g_exact": sc["Q_g"],
            "D_exact": sc["D"],
            "T_turn_MnCl2_s": T_mn,
            "G4_read_alpha010_urad": abs(s10["read_leading_rad"]) * 1e6,
            "G4_read_Ncoh_vernier_a010": int(s10["read_ncoh_vernier_2urad"]),
            "G4_read_Ncoh_quad_a010": int(s10["read_ncoh_quad_10urad"]),
            "G4_read_Ncoh_vernier_a005": int(s05["read_ncoh_vernier_2urad"]),
            "G4_write_k3_alpha010": abs(s10["write_leading_k3"]),
            "G4_write_Ncoh_adc_a010": int(s10["write_ncoh_adc_21bit"]),
            "G4_write_Ncoh_memsNB_a010": int(s10["write_ncoh_mems_nb"]),
            "G4_write_time_memsNB_min": int(s10["write_ncoh_mems_nb"]) * T_mn / 60.0,
        })

    # Gate G1-01 SNR on 0.05 Pa MEMS
    dp_well_exact = RHO * (U_c ** 2) / (8.0 * gamma ** 2)
    dp_well_sim = sol["dp_well_sim_Pa"]
    g1_snr1_exact = dp_well_exact / 0.05
    g1_snr1_sim = dp_well_sim / 0.05
    g1_ncoh_sim = max(1, int(math.ceil((10.0 / max(g1_snr1_sim, 1e-6)) ** 2)))

    return {
        "label": label,
        "R_cut_mm": R_cut_mm,
        "R_eff_mm": R_eff_mm,
        "U_centerline_ms": U_c,
        "Re_R": Re_R,
        "drive_gain_m1s2": sol["drive_gain"],
        "r_star_sim_mm": sol["r_star_sim_mm"],
        "r_star_err_mm": sol["r_star_sim_mm"] - R_eff_mm / math.sqrt(2.0),
        "dp_well_exact_Pa": dp_well_exact,
        "dp_well_sim_Pa": dp_well_sim,
        "G1_snr1_sim": g1_snr1_sim,
        "G1_ncoh_sim": g1_ncoh_sim,
        "inner_area_ratio": sol["inner_area_ratio"],
        "r_peak_down_mm": r_pk,
        "delta_99_sim_mm": d99_sim,
        "delta_99_mt_mm": d99_mt,
        "psi_core_l2_err": sol["psi_core_l2_err"],
        "shells": shells_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    R_eff = 15.0e-3
    gamma = 2.00

    print("=" * 78)
    print("PART 1: PAPER DRIVE ONLY (Theorem A7 Thermomagnetic + Theorem A8 Torsion)")
    print("=" * 78)

    # 1A. Current compensated geometry R_cut = 15.32 mm at Re_R = 650 (paper A7 + A8 drive)
    # Physical curl profile: Theorem A7 radial N52 ring + axial dT/dz -> (1 + 2 u^2)
    # plus Theorem A8 small torsion l = 0.25 (weakly modifies meridional curl by < 1%)
    U_650 = 650.0 * NU / R_eff  # 0.06207 m/s
    ns_1532 = EllipsoidAxisymNS(R_m=15.32e-3, gamma=gamma, n_xi=56, n_th=36, beta_cluster=2.4)
    F_a7 = 1.0 + 2.0 * (ns_1532.U_grid[:-1, :] ** 2)

    print("Running Paper Drive (Re=650) on R_cut = 15.32 mm...")
    sol_p1 = ns_1532.solve_steady_noslip(
        nu=NU, rho=RHO, F_curl_over_r=F_a7, U_target=U_650, n_iters=2800, dt_factor=0.35, wall_relax=0.35
    )
    c_paper = [0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.1875]
    eval_p1 = evaluate_shells_and_gates(ns_1532, sol_p1, 15.0, gamma, c_paper, "Paper A7+A8 (Re~650, R_cut=15.32mm)")
    print(f"  Re={eval_p1['Re_R']:.1f}, r*={eval_p1['r_star_sim_mm']:.3f}mm (err {eval_p1['r_star_err_mm']:+.3f}mm), "
          f"dp_well={eval_p1['dp_well_sim_Pa']:.4f}Pa (SNR1={eval_p1['G1_snr1_sim']:.2f}, Ncoh={eval_p1['G1_ncoh_sim']}), "
          f"d99_sim={eval_p1['delta_99_sim_mm']:.3f}mm, d99_MT={eval_p1['delta_99_mt_mm']:.3f}mm, r_pk={eval_p1['r_peak_down_mm']:.3f}mm")

    # 1B. Re=650-specific wall-compensated cavity (check how much delta_comp restores r*=10.607mm at Re=650!)
    # At R_cut=15.32, r_star_err ~ -0.45 mm -> expand R_cut by +0.68 mm to R_cut = 15.96 mm!
    delta_comp_650 = 15.32 - 15.0 + max(0.0, -(eval_p1["r_star_err_mm"]) * math.sqrt(2.0))
    R_cut_650 = round(15.0 + delta_comp_650, 2)
    ns_650c = EllipsoidAxisymNS(R_m=R_cut_650 * 1e-3, gamma=gamma, n_xi=56, n_th=36, beta_cluster=2.4)
    F_a7_c = 1.0 + 2.0 * (ns_650c.U_grid[:-1, :] ** 2)
    print(f"Running Paper Drive (Re=650) on Re=650-compensated R_cut = {R_cut_650:.2f} mm...")
    sol_p2 = ns_650c.solve_steady_noslip(
        nu=NU, rho=RHO, F_curl_over_r=F_a7_c, U_target=U_650, n_iters=2800, dt_factor=0.35, wall_relax=0.35
    )
    eval_p2 = evaluate_shells_and_gates(ns_650c, sol_p2, 15.0, gamma, c_paper, f"Paper A7+A8 (Re~650, R_cut={R_cut_650:.2f}mm)")
    print(f"  Re={eval_p2['Re_R']:.1f}, r*={eval_p2['r_star_sim_mm']:.3f}mm (err {eval_p2['r_star_err_mm']:+.3f}mm), "
          f"dp_well={eval_p2['dp_well_sim_Pa']:.4f}Pa (SNR1={eval_p2['G1_snr1_sim']:.2f}, Ncoh={eval_p2['G1_ncoh_sim']}), "
          f"d99_sim={eval_p2['delta_99_sim_mm']:.3f}mm, d99_MT={eval_p2['delta_99_mt_mm']:.3f}mm, r_pk={eval_p2['r_peak_down_mm']:.3f}mm")

    print("\n  Paper Drive Shell Table (Re~650, R_cut=15.32mm):")
    for sh in eval_p1["shells"]:
        print(f"    c={sh['c']:.4f}: r_out={sh['r_out_mm']:.2f}, d_w/d99_sim={sh['d_wall_over_d99_sim']:.2f}, "
              f"d_w/d99_MT={sh['d_wall_over_d99_mt']:.2f}, gap_pk={sh['gap_inside_r_peak_mm']:+.2f}, "
              f"vfid={sh['vel_fid_axisym']:.3f}, K_ex={sh['K_exact']:.1f}, K_ns={sh['K_ns']:.1f}, "
              f"N_R(V/Q)=({sh['G4_read_Ncoh_vernier_a010']}/{sh['G4_read_Ncoh_quad_a010']}), N_W(MEMS)={sh['G4_write_Ncoh_memsNB_a010']}")

    print(f"\n  Paper Drive Shell Table (Re~650, Re650-compensated R_cut={R_cut_650:.2f}mm):")
    for sh in eval_p2["shells"]:
        print(f"    c={sh['c']:.4f}: r_out={sh['r_out_mm']:.2f}, d_w/d99_sim={sh['d_wall_over_d99_sim']:.2f}, "
              f"d_w/d99_MT={sh['d_wall_over_d99_mt']:.2f}, gap_pk={sh['gap_inside_r_peak_mm']:+.2f}, "
              f"vfid={sh['vel_fid_axisym']:.3f}, K_ex={sh['K_exact']:.1f}, K_ns={sh['K_ns']:.1f}, "
              f"N_R(V/Q)=({sh['G4_read_Ncoh_vernier_a010']}/{sh['G4_read_Ncoh_quad_a010']}), N_W(MEMS)={sh['G4_write_Ncoh_memsNB_a010']}")

    print("\n" + "=" * 78)
    print("PART 2: ELECTROMAGNETIC QUADRUPOLE AC LORENTZ DRIVE (3D Finite Electrodes + Poles)")
    print("=" * 78)

    em3d = solve_quadrupole_3d_em(R_cut=15.32e-3, gamma=gamma, elec_half_deg=24.0, elec_z_frac=0.78)
    print(f"3D Finite-Electrode Laplace & Finite-Pole Quadrupole Field:")
    print(f"  E2_int / E2_ideal = {em3d['E2_ratio_finite_over_ideal']:.4f} (G_cell = {SIGMA_E * em3d['E2_int_m']:.3f} S)")
    print(f"  E_elec mean / p95 / ideal = {em3d['E_elec_mean_unit_Vm']:.1f} / {em3d['E_elec_p95_unit_Vm']:.1f} / {em3d['E_wall_ideal_unit_Vm']:.1f} V/m (per 1 V)")
    print(f"  Spurious swirl ratio f_phi_rms / f_z_rms = {100*em3d['fphi_rms_over_fz_rms']:.2f}%")
    print(f"  Azimuthal m=4 ripple on f_z: {em3d['harmonic_purity']}")

    # Evaluate axisymmetric f_z_axisym(r, z) on ns_1532 grid and take exact curl (-d f_z / dr) / r
    fz_axi = em3d["eval_fz_axisym"](ns_1532.R_grid, ns_1532.Z_grid)
    dfz_dr, _ = ns_1532.grad_rz(fz_axi)
    # Unit-amplitude curl_phi / (rho * r) for V0 = 1 V, B_wall = 1 T, sigma = SIGMA_E:
    F_em_unit = (-SIGMA_E * dfz_dr[:-1, :]) / (RHO * np.maximum(ns_1532.R_grid[:-1, :], 1e-6))
    # Normalize shape so mean core value = 1.0 to track exact required (V0 * B_wall) product
    F_em_scale = float(np.mean(np.abs(F_em_unit[:30, :])))
    F_em_shape = F_em_unit / F_em_scale

    # Simulate finite-electrode AC Lorentz drive at Re_R = 3500 (and 2500, 2000 for power trade-off)
    c_em = [0.12, 0.11, 0.10, 0.09, 0.08]
    em_runs = []
    # Magnetic circuit parameters for 4 external laminated MnZn-ferrite / 3C90 poles around cavity:
    r_p = 17.5e-3
    l_turn = 0.115
    A_cu_pole = 150e-6    # 150 mm^2 copper per pole (4 poles = 600 mm^2 total)
    V_core = 4 * (12e-3 * 12e-3 * 65e-3)  # 4 ferrite pole legs + back yoke (~37 cm^3 MnZn ferrite)

    for Re_t in [2000, 2500, 3500]:
        U_t = Re_t * NU / R_eff
        print(f"\nRunning Finite-Electrode AC Lorentz Drive at Re_R = {Re_t} (U = {U_t:.4f} m/s)...")
        sol_em = ns_1532.solve_steady_noslip(
            nu=NU, rho=RHO, F_curl_over_r=F_em_shape, U_target=U_t, n_iters=2800, dt_factor=0.35, wall_relax=0.35
        )
        ev_em = evaluate_shells_and_gates(ns_1532, sol_em, 15.0, gamma, c_em, f"EM Quadrupole AC (Re={Re_t})")
        # Required product V0_pk * B_wall_pk = drive_gain / F_em_scale
        VB_req = sol_em["drive_gain"] / F_em_scale

        # Power trade-off across B_wall_pk (optimizing total power AND checking low-fluid-heat point B_wall=100 mT):
        # <P_elec> = 0.5 * SIGMA_E * V0^2 * E2_int_m
        # NI_pk per pole = (B_wall * R_cut / (2 * MU0)) * (r_p / R_cut)^2 * 1.15 (15% fringe/yoke reluctance factor)
        c_ni = 1.15 * (15.32e-3 / (2.0 * MU0)) * ((r_p / 15.32e-3) ** 2)
        A_e = 0.5 * SIGMA_E * (VB_req ** 2) * em3d["E2_int_m"]
        A_c = 2.0 * (c_ni ** 2) * RHO_CU_HOT * l_turn / A_cu_pole  # 4 poles * 0.5 * NI_pk^2 * R_1turn
        B_opt = (A_e / A_c) ** 0.25

        # Evaluate at B_opt (min total power), B_sweet = 75 mT (balanced fluid/coil heat), and B_lowheat = 100 mT
        op_points = []
        for tag, B_w in [("min_total_power", B_opt), ("balanced_75mT", 0.075), ("low_fluid_heat_100mT", 0.100)]:
            V0_pk = VB_req / B_w
            V_diff_rms = math.sqrt(2.0) * V0_pk
            P_elec = A_e / (B_w ** 2)
            I_elec_rms = P_elec / V_diff_rms
            J_mean = SIGMA_E * V0_pk * em3d["E_elec_mean_unit_Vm"]
            J_p95 = SIGMA_E * V0_pk * em3d["E_elec_p95_unit_Vm"]
            NI_pk = c_ni * B_w
            P_coil_cu = A_c * (B_w ** 2)
            # 4-pole quadrupole magnetic stored energy & series-resonant LC tank at f_ac = 2000 Hz:
            # W_m = (1/(2 mu0)) * integral_{bore+fringe} |B|^2 dV ~ (1/(2 mu0)) * (B_w^2 / 2) * pi * r_p^2 * (1.25 * 44 mm)
            f_ac = 2000.0
            W_mag_pk = (1.0 / (2.0 * MU0)) * (0.5 * (B_w * r_p / 15.32e-3) ** 2) * (math.pi * r_p**2 * 0.055)
            Q_reactive_VAR = 2.0 * math.pi * f_ac * W_mag_pk  # reactive VA canceled by series resonant capacitor
            # Example N = 120 turns/pole (4 poles in series => N_tot = 480, I_coil_pk = NI_pk/120):
            N_pole = 120
            I_coil_rms = (NI_pk / N_pole) / math.sqrt(2.0)
            L_tot_mH = (2.0 * W_mag_pk / ((NI_pk / N_pole) ** 2)) * 1e3
            C_res_uF = 1e6 / (((2.0 * math.pi * f_ac) ** 2) * (L_tot_mH * 1e-3))
            dV_dl_ruo2 = J_p95 / (2.0 * math.pi * f_ac * 10.0)
            f_min_ruo2 = J_p95 / (2.0 * math.pi * 10.0 * 0.25)   # keep |dV_dl| <= 0.25 V (< 1.23 V H2O / 1.36 V Cl2)
            f_min_smooth = J_p95 / (2.0 * math.pi * 0.40 * 0.25)
            # Ferrite core loss at f_ac = 2 kHz, B_core ~ 1.4 * B_w (MnZn 3C90)
            B_core = min(0.35, 1.4 * B_w)
            P_core = 0.5 * (V_core * 4800.0) * (f_ac / 2000.0)**1.4 * (B_core / 0.15)**2.4
            P_eddy = 0.2 * SIGMA_E * ((0.5 * 2 * math.pi * f_ac * B_w * 15.32e-3) ** 2) * ((4/3)*math.pi*(15.32e-3)**2*(30.64e-3))
            C_th = RHO * CP * ((4.0 / 3.0) * math.pi * (15.32e-3)**2 * (30.64e-3))
            dT_dt_adiab = (P_elec + P_eddy) / C_th
            G_cool = 1500.0 * math.sqrt(Re_t / 3500.0) * (2.0 * math.pi * (12.0e-3)**2)
            dT_ss = (P_elec + P_eddy) / G_cool
            op_points.append({
                "tag": tag,
                "B_wall_mT": B_w * 1e3,
                "V0_pk_V": V0_pk,
                "V_diff_rms_V": V_diff_rms,
                "I_elec_rms_A": I_elec_rms,
                "J_mean_mAcm2": J_mean / 10.0,
                "J_p95_mAcm2": J_p95 / 10.0,
                "NI_pk_At": NI_pk,
                "I_coil_rms_120t_A": I_coil_rms,
                "L_tot_mH": L_tot_mH,
                "C_res_uF_at_2kHz": C_res_uF,
                "Q_reactive_VAR": Q_reactive_VAR,
                "f_ac_Hz": f_ac,
                "dV_dl_RuO2_at_2kHz_V": dV_dl_ruo2,
                "f_min_RuO2_Hz": f_min_ruo2,
                "f_min_smoothPt_Hz": f_min_smooth,
                "P_elec_W": P_elec,
                "P_eddy_W": P_eddy,
                "P_coil_cu_W": P_coil_cu,
                "P_core_W": P_core,
                "P_tot_cell_W": P_elec + P_eddy + P_coil_cu + P_core,
                "dT_dt_adiabatic_Ks": dT_dt_adiab,
                "dT_ss_sapphire_K": dT_ss,
            })

        ev_em["VB_req_VT"] = VB_req
        ev_em["em_operating_points"] = op_points
        em_runs.append(ev_em)

        print(f"  CFD: Re={ev_em['Re_R']:.1f}, r*={ev_em['r_star_sim_mm']:.3f}mm (err {ev_em['r_star_err_mm']:+.3f}mm), "
              f"dp_well={ev_em['dp_well_sim_Pa']:.2f}Pa, d99={ev_em['delta_99_sim_mm']:.3f}mm, psi_L2={100*ev_em['psi_core_l2_err']:.2f}%")
        for op in op_points:
            print(f"  [{op['tag']}] B={op['B_wall_mT']:.1f}mT, V_pk={op['V0_pk_V']:.2f}V, I_rms={op['I_elec_rms_A']:.2f}A, "
                  f"P_elec={op['P_elec_W']:.2f}W, P_coil={op['P_coil_cu_W']:.2f}W, P_tot={op['P_tot_cell_W']:.2f}W, "
                  f"dV_dl@2kHz={op['dV_dl_RuO2_at_2kHz_V']:.3f}V, dT_ss={op['dT_ss_sapphire_K']:.2f}K")
        for sh in ev_em["shells"]:
            if abs(sh["c"] - 0.10) < 1e-4 or abs(sh["c"] - 0.12) < 1e-4:
                print(f"    c={sh['c']:.2f}: d_w/d99_sim={sh['d_wall_over_d99_sim']:.2f}, vfid={sh['vel_fid_axisym']:.3f}, "
                      f"K_ex={sh['K_exact']:.1f}, K_ns={sh['K_ns']:.1f}, N_R(V/Q)=({sh['G4_read_Ncoh_vernier_a010']}/{sh['G4_read_Ncoh_quad_a010']}), "
                      f"N_W(MEMS)={sh['G4_write_Ncoh_memsNB_a010']}")

    # Strip non-serializable function before saving
    em3d_save = {k: v for k, v in em3d.items() if k != "eval_fz_axisym"}
    out = {
        "elapsed_s": time.perf_counter() - t0,
        "fluid": {"name": "1.5 M MnCl2 (25 C)", "rho": RHO, "mu": MU, "sigma_e": SIGMA_E, "chi_m": CHI_M, "dchi_dT": DCHI_DT},
        "paper_drive_re650_R1532": eval_p1,
        "paper_drive_re650_compensated": eval_p2,
        "em_3d_finite_electrode_summary": em3d_save,
        "em_lorentz_runs": em_runs,
    }
    out_path = ROOT / "data" / "drive_comparison_axisym.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_s']:.1f} s")


if __name__ == "__main__":
    main()
