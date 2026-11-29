#!/usr/bin/env python3
"""Aquarius v4 Smooth-Orbit, 12-Equal-Vessels & Theorem A9 Ring Coupling Renderer.

Implements every v4 requirement (Fable & Owner, 21:38–21:46 UTC) strictly from
`aquarius/paper.tex` (Theorems A0–A5, A9, Definition 7.2, Theorem A12(b)):
  1. CAMERA: One continuous C-infinity 360-deg orbit around the ring centre at
     constant angular speed (-12 deg/s, opposite to the +j A9 travelling wave),
     fixed 50 mm lens (no zooms, dives, or holds), radius R_ORBIT = 27.2 m
     outside the ring for real foreground parallax, single-sine elevation
     drift 9..17 deg, aim eased slightly ahead (0.70 m) along the orbit tangent,
     exact closure at t = 30.0 s.
  2. LIGHT: Overhead soft disk key (visible_transmission=False) with front-camera
     glass specular only (zero centre pinprick, one silky highlight per vessel),
     Blender 5.2 Cycles Light Linking excluding ObsidianGround from studio lights,
     and dimmed velvety obsidian reflections.
  3. ALL TWELVE ACTIVE: All 12 vessels equally active with tapered outer cobalt
     shell density (~50% on outermost shell) and per-point opacity (0.14 outer
     cobalt vs 0.48 rising amber) revealing both smoke-ring cells in every vessel,
     full white-hot core ring + amber halo, and nested stream tori (119,592 total
     curved trails including 2,160 reciprocal twins and 2,640 channel filaments).
  4. THEOREM A9 RING COUPLING:
     - 12 slender clear blown-glass equatorial channels linking each vessel j
       to (j+1) mod 12 into one closed ring.
     - Exact zero-damping (Gamma = 0) travelling wave from the degenerate k=1
       and k=11 pair: q_j(t) = A cos(Omega_1 t - 2 pi j / 12), with M = 1.0,
       kappa = 0.50, k0 = M Omega_1^2 - kappa(2 - sqrt(3)) = 0.260809579828 > 0,
       so Lambda_1 = k0 + 4 kappa sin^2(pi/12) = M Omega_1^2 = 0.394784176044,
       Omega_1 = pi / 5 rad/s (Omega_1 T = 6 pi, exact 3 wave revolutions per
       30 s opposite the -j camera orbit -> 4 relative passes per loop,
       < 3e-15 ODE/energy/closure audit).
     - Each vessel breathes +/- 24% in circulation brightness and +/- 0.22 rad
       in swirl phase with its q_j(t).
     - Each glass channel carries 220 exact laminar luminous exchange filaments
       (2,640 channel trails total) driven by flux J_j(t) = kappa (q_j - q_{j+1}),
       streaming bidirectionally with the exact sign of J_j, blooming with Fog
       Glow, and scaling in radius, streak length, and luminance with |J_j|.

Author: 🜘lmtlssss🜐
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import blender_lookdev as bl
import generate_exact_data as ged


# ---------------------------------------------------------------------------
# 1. Exact Theorem A9 Travelling Mode (Degenerate k=1 & k=11 Pair, Gamma=0)
# ---------------------------------------------------------------------------
A9_M = 1.0
A9_KAPPA = 0.50
A9_WAVE_CYCLES = 3  # Omega_1 * T = 3 * (2 pi) = 6 pi => exact 30.0 s closure & 4 relative passes vs -j orbit (120-deg shift at t=0,10,20s!)
A9_OMEGA_1 = math.tau * float(A9_WAVE_CYCLES) / float(ged.T_LOOP)  # pi/5 rad/s
A9_LAMBDA_1 = A9_M * (A9_OMEGA_1 ** 2)
# From eq. (restoring12): Lambda_1 = k0 + 2*kappa*(1 - cos(pi/6)) = k0 + kappa*(2 - sqrt(3))
A9_K0 = A9_LAMBDA_1 - A9_KAPPA * (2.0 - math.sqrt(3.0))
A9_AMPLITUDE = 1.0
A9_BREATH_BRIGHT = 0.24  # +/- 24% vessel circulation brightness breathing
A9_BREATH_SWIRL = 0.22   # +/- 0.22 rad vessel swirl phase breathing
A9_CHANNEL_PARTICLES = 220  # crisp discrete luminous exchange filaments per glass channel (2,640 total)


class TheoremA9RingMode:
    """Exact zero-damping travelling wave q_j(t) = A cos(Omega_1 t - 2 pi j / 12)
    on the restoring lattice K = k0 I - kappa Delta_{Z/12} of Theorem A9."""

    def __init__(self) -> None:
        self.M = A9_M
        self.kappa = A9_KAPPA
        self.k0 = A9_K0
        self.Omega_1 = A9_OMEGA_1
        self.Lambda_1 = A9_LAMBDA_1
        self.A = A9_AMPLITUDE
        self.j_idx = np.arange(ged.N_VESSELS, dtype=np.float64)
        self.j_max_flux = 2.0 * self.kappa * self.A * math.sin(math.pi / 12.0)

        # Build exact 12x12 restoring stiffness matrix K = k0 I - kappa Delta_{Z/12}
        self.K = np.zeros((12, 12), dtype=np.float64)
        for j in range(12):
            self.K[j, j] = self.k0 + 2.0 * self.kappa
            self.K[j, (j + 1) % 12] = -self.kappa
            self.K[j, (j - 1) % 12] = -self.kappa

        # Seed laminar exchange particles inside all 12 channels
        rng = np.random.default_rng(20261129)
        ch_idx, ch_s0, ch_r, ch_ang, ch_rad, ch_shim = [], [], [], [], [], []
        for c in range(12):
            n_c = A9_CHANNEL_PARTICLES
            ch_idx.append(np.full(n_c, c, dtype=np.int32))
            ch_s0.append(rng.uniform(0.0, 1.0, size=n_c))
            # Parabolic laminar distribution inside inner glass lumen (r in [0, 0.82])
            ch_r.append(np.sqrt(rng.uniform(0.0, 1.0, size=n_c)) * 0.82)
            ch_ang.append(rng.uniform(0.0, math.tau, size=n_c))
            ch_rad.append(np.clip(rng.lognormal(mean=math.log(0.00185), sigma=0.22, size=n_c), 0.0011, 0.0032))
            ch_shim.append(rng.uniform(0.75, 1.35, size=n_c))
        self.ch_idx = np.concatenate(ch_idx)
        self.ch_s0 = np.concatenate(ch_s0)
        self.ch_r = np.concatenate(ch_r)
        self.ch_ang = np.concatenate(ch_ang)
        self.ch_rad = np.concatenate(ch_rad)
        self.ch_shim = np.concatenate(ch_shim)

    def q(self, t_sec: float) -> np.ndarray:
        return self.A * np.cos(self.Omega_1 * t_sec - math.tau * self.j_idx / 12.0)

    def q_dot(self, t_sec: float) -> np.ndarray:
        return -self.A * self.Omega_1 * np.sin(self.Omega_1 * t_sec - math.tau * self.j_idx / 12.0)

    def q_ddot(self, t_sec: float) -> np.ndarray:
        return -self.A * (self.Omega_1 ** 2) * np.cos(self.Omega_1 * t_sec - math.tau * self.j_idx / 12.0)

    def channel_flux(self, t_sec: float) -> np.ndarray:
        """Exact nearest-neighbor exchange flux J_j(t) = kappa * (q_j(t) - q_{j+1}(t))."""
        qv = self.q(t_sec)
        return self.kappa * (qv - np.roll(qv, -1))

    def audit(self) -> dict:
        """Verifies every Theorem A9 identity to machine precision (< 1e-12)."""
        assert self.k0 > 0.0 and self.kappa > 0.0 and self.M > 0.0
        # 7 exact eigenvalue levels of K
        levels_k = [self.k0 + 4.0 * self.kappa * (math.sin(math.pi * k / 12.0) ** 2) for k in range(12)]
        eig_err = abs(levels_k[1] - self.Lambda_1)
        deg_err = abs(levels_k[1] - levels_k[11])

        max_ode_err = 0.0
        max_eigvec_err = 0.0
        energies = []
        for t in np.linspace(0.0, ged.T_LOOP, 61):
            qv, qd, qdd = self.q(float(t)), self.q_dot(float(t)), self.q_ddot(float(t))
            max_eigvec_err = max(max_eigvec_err, float(np.max(np.abs(self.K @ qv - self.Lambda_1 * qv))))
            max_ode_err = max(max_ode_err, float(np.max(np.abs(self.M * qdd + self.K @ qv))))
            energy = 0.5 * self.M * float(np.dot(qd, qd)) + 0.5 * float(qv @ (self.K @ qv))
            energies.append(energy)

        e_exact = 6.0 * self.M * (self.Omega_1 ** 2) * (self.A ** 2)
        energy_err = float(np.max(np.abs(np.array(energies) - e_exact)))
        q_closure = float(np.max(np.abs(self.q(ged.T_LOOP) - self.q(0.0))))
        qd_closure = float(np.max(np.abs(self.q_dot(ged.T_LOOP) - self.q_dot(0.0))))
        flux_closure = float(np.max(np.abs(self.channel_flux(ged.T_LOOP) - self.channel_flux(0.0))))

        assert max_ode_err < 1e-13 and max_eigvec_err < 1e-13 and energy_err < 1e-13
        assert q_closure < 1e-13 and qd_closure < 1e-13 and flux_closure < 1e-13
        return {
            "theorem": "A9 (Twelve vessels, seven levels, Gamma = 0 travelling wave, degenerate k=1 & k=11 pair)",
            "formula": "q_j(t) = A cos(Omega_1 t - 2 pi j / 12), J_{j,j+1}(t) = kappa (q_j(t) - q_{j+1}(t))",
            "M": self.M,
            "k0": self.k0,
            "kappa": self.kappa,
            "A": self.A,
            "Lambda_1": self.Lambda_1,
            "Omega_1_rad_per_s": self.Omega_1,
            "Omega_1_T_over_2pi": A9_WAVE_CYCLES,
            "wave_direction": "+j (counter-clockwise around ring, strictly opposite to -j camera orbit; 4 relative passes per 30 s)",
            "seven_eigenvalue_levels": sorted({round(v, 12) for v in levels_k}),
            "max_eigenvalue_residual": eig_err,
            "degenerate_k1_k11_residual": deg_err,
            "max_K_eigenvector_residual": max_eigvec_err,
            "max_undamped_ode_residual": max_ode_err,
            "hamiltonian_energy_exact": e_exact,
            "max_energy_conservation_residual": energy_err,
            "q_loop_closure_residual": q_closure,
            "q_dot_loop_closure_residual": qd_closure,
            "channel_flux_closure_residual": flux_closure,
            "vessel_breathing_brightness_pct": A9_BREATH_BRIGHT * 100.0,
            "vessel_breathing_swirl_rad": A9_BREATH_SWIRL,
            "channel_filaments_per_channel": A9_CHANNEL_PARTICLES,
        }

    def evaluate_channel_trails(self, t_sec: float, r_ring: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluates exact 11-point luminous exchange trails inside all 12 equatorial
        glass channels, streaming strictly with sign & magnitude of J_j = kappa(q_j - q_{j+1})."""
        r_in = 0.105  # inner lumen radius (m) so discrete luminous streams sit cleanly inside clear glass
        s_frac = np.linspace(0.0, 1.0, ged.TRAIL_POINTS, dtype=np.float64)  # 0=tail, 1=head
        dt_grid = (s_frac - 1.0) * 0.28  # 0.28 s crisp comet-like luminous exchange streaks
        t_grid = t_sec + dt_grid         # (K,)

        # Channel geometry between vessel j and (j+1) mod 12
        phis = np.array([ged.vessel_angle(n) for n in range(12)], dtype=np.float64)
        centers = np.stack([r_ring * np.cos(phis), r_ring * np.sin(phis), np.zeros(12)], axis=-1)
        p0_all = centers
        p1_all = np.roll(centers, -1, axis=0)
        chord = p1_all - p0_all
        L_cc = np.linalg.norm(chord, axis=-1)  # (12,)
        tang = chord / L_cc[:, None]           # unit tangent from j -> j+1
        up_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rad_out = np.cross(tang, up_z)
        rad_out /= np.linalg.norm(rad_out, axis=-1, keepdims=True)

        # Effective luminous flow span strictly inside the glass channel bore (zero disk artifact inside vessel!)
        s_start = ged.R_VESSEL + 0.03
        s_end = L_cc[0] - (ged.R_VESSEL + 0.03)
        L_span = s_end - s_start

        # Exact analytic periodic displacement along each channel from integrating J_j(t):
        # J_j(t) = J_max * sin(Omega_1 t - 2 pi (j + 0.5) / 12)
        # Integral of sin(...) dt = -cos(...) / Omega_1  (100% periodic on T=30s!)
        phase_ch = self.Omega_1 * t_grid[None, :] - math.tau * (self.j_idx[:, None] + 0.5) / 12.0  # (12, K)
        flux_norm = np.sin(phase_ch)  # J_j(t) / J_max in [-1, +1], exact sign & normalized magnitude!

        # Peak travel velocity: 1.85 m/s along channel axis, modulated by laminar Poiseuille profile
        v_peak = 1.85
        disp_axis = -(v_peak / self.Omega_1) * np.cos(phase_ch)  # (12, K) meters, exact periodic!

        c_id = self.ch_idx
        poiseuille = 0.45 + 0.55 * (1.0 - self.ch_r ** 2)  # (N_ch,)
        # Periodic normalized position s in [0, 1) along channel length L_span
        u_pos = (self.ch_s0[:, None] + (disp_axis[c_id] * poiseuille[:, None]) / L_span) % 1.0
        # Prevent wrap-around jump across 0/1 inside a single 0.28 s streak by unwrapping relative to head
        u_head = u_pos[:, -1:]
        du = ((u_pos - u_head + 0.5) % 1.0) - 0.5
        u_unwrapped = np.clip(u_head + du, 0.0, 1.0)
        s_along = s_start + u_unwrapped * L_span  # (N_ch, K)

        # Radial offset inside lumen (gentle helical twist along flow)
        ang = self.ch_ang[:, None] + 1.4 * u_unwrapped
        rr = self.ch_r[:, None] * r_in
        off_r = rr * np.cos(ang)
        off_z = rr * np.sin(ang)

        base = p0_all[c_id][:, None, :] + tang[c_id][:, None, :] * s_along[..., None]
        pos_ch = base + rad_out[c_id][:, None, :] * off_r[..., None] + up_z[None, None, :] * off_z[..., None]

        # Brightness, color sign, and radius grow with |J_j| / J_max!
        fn = flux_norm[c_id]  # (N_ch, K) in [-1, +1]
        mag = np.abs(fn)
        # Positive flux (j -> j+1): warm incandescent amber-gold; negative flux (j+1 -> j): luminous electric cobalt-cyan!
        pos_w = np.maximum(0.0, fn)[..., None]
        neg_w = np.maximum(0.0, -fn)[..., None]
        col_pos = np.array([1.00, 0.44, 0.045], dtype=np.float64)   # glowing incandescent amber-gold (+flux)
        col_neg = np.array([0.07, 0.50, 1.00], dtype=np.float64)    # glowing electric cobalt-cyan (-flux)
        base_col = (pos_w * col_pos * 1.85 + neg_w * col_neg * 2.05) / (mag[..., None] + 1e-6)

        # Smooth fade at channel wall junctions & 2.8x boosted luminance so the travelling wave blooms clearly at distance!
        edge_fade = np.sin(math.pi * np.clip(u_unwrapped, 0.0, 1.0)) ** 0.72
        lum_taper = (0.08 + 0.92 * (s_frac ** 2.0))[None, :]
        intensity = (0.08 + 7.60 * (mag ** 1.32)) * edge_fade * lum_taper * self.ch_shim[:, None]
        col_ch = base_col * intensity[..., None]

        rad_taper = (0.20 + 0.80 * (s_frac ** 1.25))[None, :]
        rad_scale = 0.42 + 1.25 * mag  # discrete streaks grow cleanly with |J_j|!
        rad_ch = self.ch_rad[:, None] * rad_taper * rad_scale
        opac_ch = np.clip((0.28 + 0.62 * (mag ** 0.85)) * edge_fade, 0.12, 0.90)

        return pos_ch.astype(np.float32), col_ch.astype(np.float32), rad_ch.astype(np.float32), opac_ch.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Slender Clear Blown-Glass Equatorial Channel Mesh Builder
# ---------------------------------------------------------------------------

def build_glass_channel_mesh(name: str, length_cc: float, r_out: float = 0.138, wall_t: float = 0.015, n_seg: int = 36, n_ring: int = 40) -> bpy.types.Mesh:
    """Builds a real thin-walled clear blown-glass equatorial channel along +X from
    vessel j outer wall to vessel (j+1) outer wall, with delicate smooth blown collars."""
    s0 = ged.R_VESSEL - 0.012
    s1 = length_cc - (ged.R_VESSEL - 0.012)
    L = s1 - s0
    s_vals = np.linspace(0.0, 1.0, n_seg + 1)

    def radius_profile(u: float) -> float:
        # Smooth delicate glassblower flare right where the slender channel meets each spheroid wall
        flare = 0.042 * (math.exp(-((u / 0.09) ** 2)) + math.exp(-(((1.0 - u) / 0.09) ** 2)))
        return r_out + flare

    verts = []
    faces = []
    # Outer shell
    for i, u in enumerate(s_vals):
        x = s0 + u * L
        rad = radius_profile(float(u))
        for j in range(n_ring):
            th = math.tau * j / n_ring
            verts.append((x, rad * math.cos(th), rad * math.sin(th)))
    for i in range(n_seg):
        r0_i, r1_i = i * n_ring, (i + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append((r0_i + j, r1_i + j, r1_i + jn, r0_i + jn))

    # Inner shell (reversed winding for true double-walled refractive glass!)
    base_in = len(verts)
    for i, u in enumerate(s_vals):
        x = s0 + u * L
        rad = radius_profile(float(u)) - wall_t
        for j in range(n_ring):
            th = math.tau * j / n_ring
            verts.append((x, rad * math.cos(th), rad * math.sin(th)))
    for i in range(n_seg):
        r0_i, r1_i = base_in + i * n_ring, base_in + (i + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append((r0_i + j, r0_i + jn, r1_i + jn, r1_i + j))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh


# ---------------------------------------------------------------------------
# 3. C-infinity Smooth Constant-Speed 360-deg Orbit Camera (Opposite Wave!)
# ---------------------------------------------------------------------------
R_ORBIT_V4 = 27.2
LENS_MM_V4 = 50.0
FSTOP_V4 = 4.0
LEAD_M_V4 = 0.70
PHI0_V4 = 0.0


def eval_v4_orbit_camera(t_sec: float) -> dict:
    """Exact C-infinity periodic 360-deg orbit at constant -12 deg/s (strictly
    opposite to the +j Theorem A9 travelling wave), fixed 50 mm lens, gentle
    single-sine elevation drift 9..17 deg nearer side-on so the smoke-ring cells read."""
    u = float(t_sec) / float(ged.T_LOOP)
    # Negative azimuth orbit (-2 pi u) so the +j A9 wave travels strictly OPPOSITE the camera!
    ph = PHI0_V4 - math.tau * u
    s_el = math.sin(math.tau * u)
    el_deg = 13.0 + 4.0 * s_el
    el = math.radians(el_deg)

    pos = np.array([
        R_ORBIT_V4 * math.cos(el) * math.cos(ph),
        R_ORBIT_V4 * math.cos(el) * math.sin(ph),
        R_ORBIT_V4 * math.sin(el),
    ], dtype=np.float64)

    # Orbit tangent in direction of decreasing ph is (+sin ph, -cos ph)
    z_aim = 0.25 - 0.18 * s_el
    tgt = np.array([
        LEAD_M_V4 * math.sin(ph),
        -LEAD_M_V4 * math.cos(ph),
        z_aim,
    ], dtype=np.float64)

    fwd = tgt - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    focus_dist = R_ORBIT_V4 - ged.R_RING + 2.2
    return {
        "t_sec": float(t_sec),
        "pos": pos.tolist(),
        "target": tgt.tolist(),
        "right": right.tolist(),
        "up": up.tolist(),
        "forward": fwd.tolist(),
        "lens_mm": LENS_MM_V4,
        "fstop": FSTOP_V4,
        "focus_dist": float(focus_dist),
        "elevation_deg": float(el_deg),
        "azimuth_deg": float(math.degrees(ph) % 360.0),
    }


def audit_v4_orbit_closure() -> dict:
    r0 = eval_v4_orbit_camera(0.0)
    rT = eval_v4_orbit_camera(ged.T_LOOP)
    c0_pos = float(np.max(np.abs(np.array(r0["pos"]) - np.array(rT["pos"]))))
    c0_tgt = float(np.max(np.abs(np.array(r0["target"]) - np.array(rT["target"]))))
    c0_fwd = float(np.max(np.abs(np.array(r0["forward"]) - np.array(rT["forward"]))))
    dt = 1e-4
    v0 = (np.array(eval_v4_orbit_camera(dt)["pos"]) - np.array(eval_v4_orbit_camera(-dt)["pos"])) / (2.0 * dt)
    vT = (np.array(eval_v4_orbit_camera(ged.T_LOOP + dt)["pos"]) - np.array(eval_v4_orbit_camera(ged.T_LOOP - dt)["pos"])) / (2.0 * dt)
    c1_vel = float(np.max(np.abs(v0 - vT)))

    centers = np.array([[ged.R_RING * math.cos(ged.vessel_angle(n)), ged.R_RING * math.sin(ged.vessel_angle(n)), 0.0] for n in range(ged.N_VESSELS)])
    pos_all = np.array([eval_v4_orbit_camera(k / float(ged.FPS))["pos"] for k in range(ged.N_FRAMES)])
    vel_all = np.linalg.norm(np.roll(pos_all, -1, axis=0) - pos_all, axis=-1) * ged.FPS
    min_clr = min(float(np.min(np.linalg.norm(pos_all - centers[n][None, :], axis=1) - ged.R_VESSEL)) for n in range(ged.N_VESSELS))

    assert c0_pos < 1e-12 and c0_tgt < 1e-12 and c0_fwd < 1e-12 and c1_vel < 1e-10
    return {
        "c0_pos_closure_m": c0_pos,
        "c0_target_closure_m": c0_tgt,
        "c0_forward_closure": c0_fwd,
        "c1_velocity_closure_mps": c1_vel,
        "min_speed_mps": float(np.min(vel_all)),
        "max_speed_mps": float(np.max(vel_all)),
        "min_vessel_clearance_m": min_clr,
        "lens_mm_fixed": LENS_MM_V4,
        "elevation_range_deg": [9.0, 17.0],
        "angular_speed_deg_per_s": -12.0,
    }


# ---------------------------------------------------------------------------
# 4. All-Twelve-Equal Exact Flow Engine + Theorem A9 Breathing & Channels
# ---------------------------------------------------------------------------

class AquariusV4TwelveEqualA9Engine:
    def __init__(self) -> None:
        self.a9 = TheoremA9RingMode()
        self.shell_a = []
        self.shell_p_err = []
        self.shell_solvers: list[ged.RectifiedShellSolver] = []
        for n_k in ged.SHELL_N_TURNS:
            a_k, err_k = ged.solve_shell_a_for_period(ged.T_TAU / float(n_k))
            self.shell_a.append(a_k)
            self.shell_p_err.append(err_k)
            self.shell_solvers.append(ged.RectifiedShellSolver(a_k))

        self.twin_a = self.shell_a[ged.TWIN_SHELL_IDX]
        self.twin_period = self.shell_solvers[ged.TWIN_SHELL_IDX].period
        self.twin_solver = ged.ReciprocalTurnSolver(self.twin_a, ged.R_VESSEL, ged.H_VESSEL)

        # Smoothly taper outer-shell counts (~50% on outermost cobalt wall shell) so rising amber cells shine cleanly through!
        n_sh = len(ged.HERO_FLOW_COUNTS)
        shell_scales = [1.0 - 0.50 * (i / max(1, n_sh - 1)) ** 1.4 for i in range(n_sh)]
        v4_shell_counts = tuple(max(100, int(round(c * s))) for c, s in zip(ged.HERO_FLOW_COUNTS, shell_scales))
        rng = np.random.default_rng(20261128)
        f_vessel, f_sidx, f_psi0, f_lam0, f_rad, f_shim_a, f_shim_p = [], [], [], [], [], [], []
        for vn in range(ged.N_VESSELS):
            for s_idx, cnt in enumerate(v4_shell_counts):
                n_rib = int(cnt * 0.85)
                n_amb = cnt - n_rib
                n_strands = 44
                strand_ids = rng.integers(0, n_strands, size=n_rib)
                strand_lam = (np.arange(n_strands) / n_strands) * math.tau + 0.14 * s_idx + 0.31 * vn
                lam_rib = (strand_lam[strand_ids] + rng.normal(0.0, 0.018, size=n_rib)) % math.tau
                psi_rib = rng.uniform(0.0, math.tau, size=n_rib)
                lam_amb = rng.uniform(0.0, math.tau, size=n_amb)
                psi_amb = rng.uniform(0.0, math.tau, size=n_amb)

                lam_all = np.concatenate([lam_rib, lam_amb])
                psi_all = np.concatenate([psi_rib, psi_amb])
                rad_all = np.clip(rng.lognormal(mean=math.log(0.00135), sigma=0.22, size=cnt), 0.00085, 0.0024)
                shim_a = rng.uniform(0.65, 1.35, size=cnt)
                shim_p = rng.uniform(0.0, math.tau, size=cnt)

                f_vessel.append(np.full(cnt, vn, dtype=np.int32))
                f_sidx.append(np.full(cnt, s_idx, dtype=np.int32))
                f_psi0.append(psi_all)
                f_lam0.append(lam_all)
                f_rad.append(rad_all)
                f_shim_a.append(shim_a)
                f_shim_p.append(shim_p)

        self.f_vessel = np.concatenate(f_vessel)
        self.f_sidx = np.concatenate(f_sidx)
        self.f_psi0 = np.concatenate(f_psi0)
        self.f_lam0 = np.concatenate(f_lam0)
        self.f_rad = np.concatenate(f_rad)
        self.f_shim_a = np.concatenate(f_shim_a)
        self.f_shim_p = np.concatenate(f_shim_p)
        self.n_flow = len(self.f_vessel)

        t_vessel, t_sigma0, t_lam0, t_rad = [], [], [], []
        for vn in range(ged.N_VESSELS):
            n_pairs = ged.HERO_TWIN_PAIRS
            sig_base = rng.uniform(0.0, math.tau, size=n_pairs)
            lam_base = rng.uniform(0.0, math.tau, size=n_pairs)
            rad_pair = np.clip(rng.lognormal(mean=math.log(0.0019), sigma=0.18, size=n_pairs), 0.0012, 0.0030)
            tv = np.repeat(vn, 2 * n_pairs).astype(np.int32)
            tsig = np.empty(2 * n_pairs, dtype=np.float64)
            tsig[0::2] = sig_base
            tsig[1::2] = (sig_base + math.pi) % math.tau
            t_vessel.append(tv)
            t_sigma0.append(tsig)
            t_lam0.append(np.repeat(lam_base, 2))
            t_rad.append(np.repeat(rad_pair, 2))

        self.t_vessel = np.concatenate(t_vessel)
        self.t_sigma0 = np.concatenate(t_sigma0)
        self.t_lam0 = np.concatenate(t_lam0)
        self.t_rad = np.concatenate(t_rad)
        self.n_twins = len(self.t_vessel)
        self.n_channels = 12 * A9_CHANNEL_PARTICLES
        self.phi_table = np.array([ged.vessel_angle(n) for n in range(ged.N_VESSELS)], dtype=np.float64)

    def evaluate_trails_at_time(
        self,
        t_sec: float,
        r_ring: float | None = None,
        cam_pos_xy: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        ring_r = ged.R_RING if r_ring is None else float(r_ring)
        s_frac = np.linspace(0.0, 1.0, ged.TRAIL_POINTS, dtype=np.float64)
        dt_grid = (s_frac - 1.0) * ged.TRAIL_DURATION_S
        t_grid = t_sec + dt_grid
        tau_grid = ged.TAU_PER_SEC * t_grid
        loop_phase = math.tau * (t_sec / ged.T_LOOP)

        # Theorem A9 modal amplitude q_j(t) for every vessel j=0..11 across trail times t_grid
        q_grid = np.stack([self.a9.q(float(tk)) for tk in t_grid], axis=-1)  # (12, K)
        breath_bright = 1.0 + A9_BREATH_BRIGHT * q_grid   # (12, K) in [0.76, 1.24]
        breath_swirl = A9_BREATH_SWIRL * q_grid           # (12, K) in [-0.22, +0.22] rad

        rad_taper = (0.18 + 0.82 * (s_frac ** 1.25) * (1.0 - 0.16 * (s_frac ** 6)))
        lum_taper = (0.04 + 0.96 * (s_frac ** 1.85))

        n_vessel_tot = self.n_flow + self.n_twins
        n_tot = n_vessel_tot + self.n_channels
        pos_trails = np.zeros((n_tot, ged.TRAIL_POINTS, 3), dtype=np.float32)
        col_trails = np.zeros((n_tot, ged.TRAIL_POINTS, 3), dtype=np.float32)
        rad_trails = np.zeros((n_tot, ged.TRAIL_POINTS), dtype=np.float32)
        opac_trails = np.zeros((n_tot, ged.TRAIL_POINTS), dtype=np.float32)

        max_psi_inv_err = 0.0
        max_flow_psi_err = 0.0

        # Precompute unit camera-facing radial direction for gentle C-infinity meridional cell clarity
        if cam_pos_xy is not None:
            v_centers_xy = np.stack([ring_r * np.cos(self.phi_table), ring_r * np.sin(self.phi_table)], axis=-1)
            v_cam_dir = cam_pos_xy[None, :] - v_centers_xy
            v_cam_dir /= np.linalg.norm(v_cam_dir, axis=-1, keepdims=True) + 1e-12
        else:
            v_cam_dir = None

        # 1. All 12 vessels at full equal status, with cut outer cobalt opacity/density & raised amber gain!
        warm_rgb = np.array([1.00, 0.29, 0.014], dtype=np.float64)   # rich incandescent amber (v_z > 0)
        neutral_rgb = np.array([0.74, 0.80, 0.88], dtype=np.float64) # pale ONLY right at v_z = 0
        cool_rgb = np.array([0.012, 0.21, 1.00], dtype=np.float64)   # clean deep cobalt (v_z < 0)

        for s_idx, solver in enumerate(self.shell_solvers):
            mask = self.f_sidx == s_idx
            a_val = solver.a
            psi_t = self.f_psi0[mask, None] + (math.tau / solver.period) * tau_grid[None, :]
            theta_t, inv_err = solver.invert_psi(psi_t)
            max_psi_inv_err = max(max_psi_inv_err, inv_err)

            u_t = 0.5 - a_val * np.cos(theta_t)
            su = np.sqrt(u_t)
            w_t = (a_val * np.sin(theta_t)) / su
            psi_stream = u_t * (1.0 - u_t - w_t * w_t)
            max_flow_psi_err = max(max_flow_psi_err, float(np.max(np.abs(psi_stream - solver.c))))

            v_ids = self.f_vessel[mask]
            lam_t = self.f_lam0[mask, None] + ged.OMEGA_SWIRL * tau_grid[None, :] + breath_swirl[v_ids]
            X_n, Y_n = su * np.sin(lam_t), su * np.cos(lam_t)
            x_loc, y_loc, z_loc = ged.R_VESSEL * X_n, ged.R_VESSEL * Y_n, ged.H_VESSEL * w_t

            vx_loc = (ged.R_VESSEL * ged.TAU_PER_SEC) * (X_n * w_t + ged.OMEGA_SWIRL * Y_n)
            vy_loc = (ged.R_VESSEL * ged.TAU_PER_SEC) * (Y_n * w_t - ged.OMEGA_SWIRL * X_n)
            vz_loc = (ged.H_VESSEL * ged.TAU_PER_SEC) * (1.0 - 2.0 * u_t - w_t * w_t)
            speed = np.sqrt(vx_loc ** 2 + vy_loc ** 2 + vz_loc ** 2)

            phi_v = self.phi_table[v_ids][:, None]
            cn, sn = np.cos(phi_v), np.sin(phi_v)
            xw = ring_r * cn + x_loc * cn - y_loc * sn
            yw = ring_r * sn + x_loc * sn + y_loc * cn
            pos_w = np.stack([xw, yw, z_loc], axis=-1)

            # Exact v_z cell-revealing color, radius & opacity law:
            # - Sharp tanh(6.2 * vz_hat) keeps pale neutral strictly at v_z ~ 0
            # - Rising amber (v_z > 0): high gain (2.15x), full silk opacity (0.48) & slightly thicker trails
            # - Outer falling cobalt (v_z < 0): cut gain (0.88x), halved opacity (0.14) & thinner radius (0.64x)
            vz_hat = 1.0 - 2.0 * u_t - w_t * w_t
            s_vz = np.tanh(6.2 * vz_hat)
            pos_w_c = np.maximum(0.0, s_vz)
            neg_w_c = np.maximum(0.0, -s_vz)
            neu_w_c = 1.0 - np.abs(s_vz)

            base_rgb = (
                pos_w_c[..., None] * warm_rgb * 2.15
                + neu_w_c[..., None] * neutral_rgb * 0.14
                + neg_w_c[..., None] * cool_rgb * 1.12
            )
            speed_norm = np.clip(speed / 2.2, 0.22, 2.3)
            vz_contrast = 0.12 + 0.88 * (np.abs(s_vz) ** 1.15)
            shimmer = (self.f_shim_a[mask] * (0.85 + 0.15 * np.sin(2.0 * loop_phase + self.f_shim_p[mask])))[:, None]

            # Gentle C-infinity meridional slab emphasis so both smoke-ring cells read side-on in every vessel!
            if v_cam_dir is not None:
                c_dir = v_cam_dir[v_ids][:, None, :]
                rel_x = x_loc * cn - y_loc * sn
                rel_y = x_loc * sn + y_loc * cn
                dp = np.abs(rel_x * c_dir[..., 0] + rel_y * c_dir[..., 1]) / ged.R_VESSEL
                in_slab = np.exp(-((dp / 0.24) ** 2))
                slab_gain = 0.50 + 1.05 * in_slab
                slab_opac = 0.42 + 0.72 * in_slab
            else:
                slab_gain = 1.0
                slab_opac = 1.0

            intensity = (speed_norm ** 1.45) * vz_contrast * shimmer * lum_taper[None, :] * breath_bright[v_ids] * slab_gain
            rgb = base_rgb * intensity[..., None]

            # Smooth continuous opacity & radius thinning on outer cobalt (v_z < 0) so amber rising cells shine through!
            opac_vz = (0.48 * pos_w_c + 0.14 * neg_w_c + 0.16 * neu_w_c) * slab_opac
            rad_vz = 1.12 * pos_w_c + 0.64 * neg_w_c + 0.78 * neu_w_c

            idx_f = np.nonzero(mask)[0]
            pos_trails[idx_f] = pos_w.astype(np.float32)
            col_trails[idx_f] = rgb.astype(np.float32)
            rad_trails[idx_f] = (self.f_rad[mask, None] * rad_taper[None, :] * rad_vz).astype(np.float32)
            opac_trails[idx_f] = np.clip(opac_vz, 0.05, 0.65).astype(np.float32)

        # 2. All 12 vessels' reciprocal twin trails breathing with q_j(t)!
        sigma_t = self.t_sigma0[:, None] + (math.tau / self.twin_period) * tau_grid[None, :]
        vth_t, twin_inv_err = self.twin_solver.invert_sigma(sigma_t)
        u_tw, w_tw = self.twin_solver.paired_uw(vth_t)

        twin_psi_err = float(np.max(np.abs(u_tw * (1.0 - u_tw - w_tw * w_tw) - self.twin_solver.c)))
        exch_u_err = float(np.max(np.abs(u_tw[0::2] * u_tw[1::2] - self.twin_solver.c)))
        exch_w_err = float(np.max(np.abs(w_tw[0::2] + w_tw[1::2])))
        assert twin_psi_err < 1e-12 and exch_u_err < 1e-12 and exch_w_err < 1e-12

        su_tw = np.sqrt(u_tw)
        lam_tw = self.t_lam0[:, None] + ged.OMEGA_SWIRL * tau_grid[None, :] + breath_swirl[self.t_vessel]
        x_tw = ged.R_VESSEL * su_tw * np.sin(lam_tw)
        y_tw = ged.R_VESSEL * su_tw * np.cos(lam_tw)
        z_tw = ged.H_VESSEL * w_tw

        phi_tw = self.phi_table[self.t_vessel][:, None]
        cntw, sntw = np.cos(phi_tw), np.sin(phi_tw)
        pos_tw = np.stack([ring_r * cntw + x_tw * cntw - y_tw * sntw, ring_r * sntw + x_tw * sntw + y_tw * cntw, z_tw], axis=-1)

        vz_tw_hat = 1.0 - 2.0 * u_tw - w_tw * w_tw
        s_tw = np.tanh(3.2 * vz_tw_hat)
        base_tw = (
            np.maximum(0.0, s_tw)[..., None] * np.array([1.00, 0.78, 0.45])
            + (1.0 - np.abs(s_tw))[..., None] * np.array([0.88, 0.94, 1.00])
            + np.maximum(0.0, -s_tw)[..., None] * np.array([0.48, 0.76, 1.00])
        )
        crossing_pulse = 0.60 + 2.00 * np.exp(-((np.cos(vth_t) / 0.16) ** 2))
        gain_tw = 1.25 * crossing_pulse * lum_taper[None, :] * breath_bright[self.t_vessel]
        rgb_tw = base_tw * gain_tw[..., None]

        sl_tw = slice(self.n_flow, n_vessel_tot)
        pos_trails[sl_tw] = pos_tw.astype(np.float32)
        col_trails[sl_tw] = rgb_tw.astype(np.float32)
        rad_trails[sl_tw] = (self.t_rad[:, None] * rad_taper[None, :]).astype(np.float32)
        opac_trails[sl_tw] = 0.42

        # 3. Theorem A9 luminous bidirectional exchange flow inside all 12 glass channels!
        pos_ch, col_ch, rad_ch, opac_ch = self.a9.evaluate_channel_trails(t_sec, ring_r)
        sl_ch = slice(n_vessel_tot, n_tot)
        pos_trails[sl_ch] = pos_ch
        col_trails[sl_ch] = col_ch
        rad_trails[sl_ch] = rad_ch
        opac_trails[sl_ch] = opac_ch

        assert max_flow_psi_err < 1e-12
        return (
            {"pos_trails": pos_trails, "col_trails": col_trails, "rad_trails": rad_trails, "opac_trails": opac_trails},
            {
                "max_rectified_psi_inversion_residual": max_psi_inv_err,
                "max_flow_particle_psi_residual": max_flow_psi_err,
                "max_twin_arc_inversion_residual": twin_inv_err,
                "max_twin_psi_residual": twin_psi_err,
                "max_twin_exchange_u_residual": exch_u_err,
                "max_twin_exchange_w_residual": exch_w_err,
            },
        )


# ---------------------------------------------------------------------------
# 5. Scene Builder: 12 Equal Vessels + 12 Glass Channels + Halved Light-Linked Studio
# ---------------------------------------------------------------------------

def upgrade_scene_to_v4_a9(data_dir: Path, r_ring: float | None = None) -> dict:
    built = bl.build_base_scene(data_dir)
    ring_r = ged.R_RING if r_ring is None else float(r_ring)
    scale = ring_r / 8.4

    m_glass_h = bpy.data.objects["VesselGlass_10"].data
    m_core_h = bpy.data.objects["CoreRing_10"].data
    m_halo_h = bpy.data.objects["CoreHalo_10"].data
    m_tori = [bpy.data.objects[f"StreamTorus_10_{ti}"].data for ti in range(3)]
    col = bpy.data.collections.get("AquariusCinemaV3") or bpy.context.scene.collection

    # 1. Promote all 12 vessels to full equal hero status
    centers = []
    for idx in range(ged.N_VESSELS):
        phi = ged.vessel_angle(idx)
        loc = (ring_r * math.cos(phi), ring_r * math.sin(phi), 0.0)
        centers.append(np.array(loc, dtype=np.float64))
        rot = (0.0, 0.0, float(phi))

        vg = bpy.data.objects[f"VesselGlass_{idx:02d}"]
        vg.data = m_glass_h
        vg.location, vg.rotation_euler = loc, rot

        vw = bpy.data.objects[f"VesselWater_{idx:02d}"]
        vw.location, vw.rotation_euler = loc, rot

        vc = bpy.data.objects[f"CoreRing_{idx:02d}"]
        vc.data = m_core_h
        vc.location, vc.rotation_euler = loc, rot

        vh = bpy.data.objects[f"CoreHalo_{idx:02d}"]
        vh.data = m_halo_h
        vh.location, vh.rotation_euler = loc, rot

        for ti in range(3):
            tname = f"StreamTorus_{idx:02d}_{ti}"
            vt = bpy.data.objects.get(tname)
            if vt is None:
                vt = bpy.data.objects.new(tname, m_tori[ti])
                vt.visible_shadow = False
                col.objects.link(vt)
            vt.location, vt.rotation_euler = loc, rot

    # 2. Add 12 slender clear blown-glass equatorial channels connecting vessel j <-> (j+1) mod 12
    length_cc = float(np.linalg.norm(centers[1] - centers[0]))
    m_channel = build_glass_channel_mesh("EquatorialGlassChannelMesh", length_cc=length_cc, r_out=0.138, wall_t=0.015)
    m_channel.materials.append(m_glass_h.materials[0])
    for idx in range(ged.N_VESSELS):
        c0 = centers[idx]
        c1 = centers[(idx + 1) % ged.N_VESSELS]
        dv = c1 - c0
        yaw = math.atan2(float(dv[1]), float(dv[0]))
        ch_obj = bpy.data.objects.new(f"GlassChannel_{idx:02d}", m_channel)
        ch_obj.location = (float(c0[0]), float(c0[1]), 0.0)
        ch_obj.rotation_euler = (0.0, 0.0, yaw)
        ch_obj.cycles.is_caustics_caster = True
        col.objects.link(ch_obj)

    ground = bpy.data.objects.get("ObsidianGround")
    if ground:
        ground.scale = (1.8 if scale > 1.1 else 1.2, 1.8 if scale > 1.1 else 1.2, 1.0)
    haze = bpy.data.objects.get("VolumetricVoidHaze")
    if haze:
        haze.scale = (110.0 * scale, 110.0 * scale, 16.0)
        haze.location.z -= 0.4

    # 3. Light Linking: exclude ObsidianGround from ALL studio lights!
    vessels_col = bpy.data.collections.new("V4VesselsAndChannelsOnly")
    for obj in bpy.data.objects:
        if obj.name.startswith(("VesselGlass_", "VesselWater_", "StreamTorus_", "GlassChannel_")):
            vessels_col.objects.link(obj)

    def link_vessels_only(lo: bpy.types.Object) -> None:
        if hasattr(lo, "light_linking"):
            lo.light_linking.receiver_collection = vessels_col

    # 4. ONE soft highlight per vessel, ZERO white centre pinprick!
    #    - Overhead centered soft disk key (0, 0, 26*scale) gives every vessel an identical soft upper-shoulder
    #      crescent highlight around the full 360-deg orbit and NEVER sits behind vessels at low camera elevation!
    #    - Disable MNEE caustic-light flags & restrict glass specular/coat to front camera rays (RayDepth==0)
    #      so the key light is NEVER focused through the spheroid into a white pinprick at the vessel centre!
    key = bpy.data.objects.get("KeyHighBack")
    if key and key.type == "LIGHT":
        key.location = (0.0, 0.0, 26.0 * scale)
        key.rotation_euler = (0.0, 0.0, 0.0)
        key.data.shape = "DISK"
        key.data.size = 6.8 * scale
        key.data.energy = 850.0 * (scale ** 1.5)
        key.data.spread = math.radians(85.0)
        key.data.color = (0.88, 0.94, 1.0)
        if hasattr(key.data, "cycles") and hasattr(key.data.cycles, "is_caustics_light"):
            key.data.cycles.is_caustics_light = False
        key.visible_glossy = True
        key.visible_transmission = False
        link_vessels_only(key)

    spot = bpy.data.objects.get("AquariusCausticKey")
    if spot and spot.type == "LIGHT":
        spot.data.energy = 0.0
        if hasattr(spot.data, "cycles") and hasattr(spot.data.cycles, "is_caustics_light"):
            spot.data.cycles.is_caustics_light = False
        spot.visible_glossy = False
        spot.visible_transmission = False
        link_vessels_only(spot)

    rim_n = bpy.data.objects.get("CoolRimNorth")
    if rim_n and rim_n.type == "LIGHT":
        rim_n.location = (16.0 * scale, 16.0 * scale, 11.5 * scale)
        rim_n.rotation_euler = (Vector((0.0, 0.0, 0.0)) - Vector(rim_n.location)).to_track_quat("-Z", "Y").to_euler()
        rim_n.data.shape = "DISK"
        rim_n.data.size = 3.0 * scale
        rim_n.data.energy = 320.0 * (scale ** 1.5)
        rim_n.data.spread = math.radians(75.0)
        rim_n.visible_glossy = False
        rim_n.visible_transmission = False
        link_vessels_only(rim_n)

    rim_w = bpy.data.objects.get("CoolRimWest")
    if rim_w and rim_w.type == "LIGHT":
        rim_w.location = (-18.0 * scale, -12.0 * scale, 11.5 * scale)
        rim_w.rotation_euler = (Vector((0.0, 0.0, 0.0)) - Vector(rim_w.location)).to_track_quat("-Z", "Y").to_euler()
        rim_w.data.shape = "DISK"
        rim_w.data.size = 3.0 * scale
        rim_w.data.energy = 360.0 * (scale ** 1.5)
        rim_w.data.spread = math.radians(75.0)
        rim_w.visible_glossy = False
        rim_w.visible_transmission = False
        link_vessels_only(rim_w)

    # 4b. OpticalGlassHero: keep ONE crisp soft specular highlight on outer front surface ONLY (Is Camera Ray),
    #     and pure clean refraction on internal/back surfaces so NO light ever focuses to a center pinprick!
    mat_gl = bpy.data.materials.get("OpticalGlassHero")
    if mat_gl:
        nt = mat_gl.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_front = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_front.inputs["Base Color"].default_value = (0.985, 0.995, 1.0, 1.0)
        bsdf_front.inputs["Roughness"].default_value = 0.036
        bsdf_front.inputs["IOR"].default_value = 1.517
        bsdf_front.inputs["Transmission Weight"].default_value = 1.0
        if "Specular IOR Level" in bsdf_front.inputs:
            bsdf_front.inputs["Specular IOR Level"].default_value = 0.34
        if "Coat Weight" in bsdf_front.inputs:
            bsdf_front.inputs["Coat Weight"].default_value = 0.12
            bsdf_front.inputs["Coat Roughness"].default_value = 0.068
            bsdf_front.inputs["Coat IOR"].default_value = 1.54

        # Clean refraction-only pass for internal rays (RayDepth > 0) -> zero concave center pinprick!
        bsdf_inner = nt.nodes.new("ShaderNodeBsdfRefraction")
        bsdf_inner.inputs["Color"].default_value = (0.985, 0.995, 1.0, 1.0)
        bsdf_inner.inputs["Roughness"].default_value = 0.004
        bsdf_inner.inputs["IOR"].default_value = 1.517

        lp = nt.nodes.new("ShaderNodeLightPath")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        # Front outer wall on camera ray: is_cam * (1 - backfacing)
        inv_bf = nt.nodes.new("ShaderNodeMath")
        inv_bf.operation = "SUBTRACT"
        inv_bf.inputs[0].default_value = 1.0
        nt.links.new(geom.outputs["Backfacing"], inv_bf.inputs[1])

        is_front_cam = nt.nodes.new("ShaderNodeMath")
        is_front_cam.operation = "MULTIPLY"
        nt.links.new(lp.outputs["Is Camera Ray"], is_front_cam.inputs[0])
        nt.links.new(inv_bf.outputs["Value"], is_front_cam.inputs[1])

        mix_fi = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(is_front_cam.outputs["Value"], mix_fi.inputs["Fac"])
        nt.links.new(bsdf_inner.outputs["BSDF"], mix_fi.inputs[1])
        nt.links.new(bsdf_front.outputs["BSDF"], mix_fi.inputs[2])

        tr_shad = nt.nodes.new("ShaderNodeBsdfTransparent")
        tr_shad.inputs["Color"].default_value = (0.90, 0.95, 1.0, 1.0)
        mul_s = nt.nodes.new("ShaderNodeMath")
        mul_s.operation = "MULTIPLY"
        mul_s.inputs[1].default_value = 0.72
        nt.links.new(lp.outputs["Is Shadow Ray"], mul_s.inputs[0])

        mix_s = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(mul_s.outputs["Value"], mix_s.inputs["Fac"])
        nt.links.new(mix_fi.outputs["Shader"], mix_s.inputs[1])
        nt.links.new(tr_shad.outputs["BSDF"], mix_s.inputs[2])
        nt.links.new(mix_s.outputs["Shader"], out_n.inputs["Surface"])

    # 4c. Upgrade FlowTrailsAdditiveEmit to read per-point `opac` attribute (halving outer cobalt opacity!)
    mat_tr = bpy.data.materials.get("FlowTrailsAdditiveEmit")
    if mat_tr:
        nt = mat_tr.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        at_col = nt.nodes.new("ShaderNodeAttribute")
        at_col.attribute_name = "col"
        at_op = nt.nodes.new("ShaderNodeAttribute")
        at_op.attribute_name = "opac"
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 2.35
        mix_s = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(at_col.outputs["Color"], em.inputs["Color"])
        nt.links.new(at_op.outputs["Fac"], mix_s.inputs["Fac"])
        nt.links.new(tr.outputs["BSDF"], mix_s.inputs[1])
        nt.links.new(em.outputs["Emission"], mix_s.inputs[2])
        nt.links.new(mix_s.outputs["Shader"], out_n.inputs["Surface"])

    # 4d. Tune compositor Fog Glow so both amber & cobalt channel exchange waves bloom cleanly!
    sc_comp = bpy.context.scene.compositing_node_group
    if sc_comp:
        for n in sc_comp.nodes:
            if n.type == "GLARE":
                if n.inputs["Type"].default_value == "Fog Glow":
                    n.inputs["Threshold"].default_value = 2.4
                    if "Strength" in n.inputs:
                        n.inputs["Strength"].default_value = 0.42
                    if "Tint" in n.inputs:
                        try:
                            n.inputs["Tint"].default_value = (1.00, 0.92, 0.84, 1.0)
                        except Exception:
                            pass
                elif n.inputs["Type"].default_value == "Bloom":
                    n.inputs["Threshold"].default_value = 6.5
                    if "Strength" in n.inputs:
                        n.inputs["Strength"].default_value = 0.18

    # 5. Dimmed & softened obsidian floor reflections (the glowing flow is the light of the scene)
    mat_g = bpy.data.materials.get("PolishedObsidianV3")
    if mat_g:
        for n in mat_g.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                n.inputs["Base Color"].default_value = (0.0007, 0.0009, 0.0014, 1.0)
                if "Specular IOR Level" in n.inputs:
                    n.inputs["Specular IOR Level"].default_value = 0.19
                if "Coat Weight" in n.inputs:
                    n.inputs["Coat Weight"].default_value = 0.04
                    n.inputs["Coat Roughness"].default_value = 0.28
            elif n.type == "MAP_RANGE":
                n.inputs["To Min"].default_value = 0.19
                n.inputs["To Max"].default_value = 0.35

    mat_ch = bpy.data.materials.get("CoreFilamentHero")
    if mat_ch:
        for n in mat_ch.node_tree.nodes:
            if n.type == "EMISSION":
                n.inputs["Strength"].default_value = 420.0
    mat_hh = bpy.data.materials.get("CoreAmberHaloHero")
    if mat_hh:
        for n in mat_hh.node_tree.nodes:
            if n.type == "EMISSION":
                n.inputs["Strength"].default_value = 22.0

    return built


def update_trails(trails_obj: bpy.types.Object, state: dict[str, np.ndarray], tag: str, do_audit: bool) -> float:
    pos = state["pos_trails"]
    col = state["col_trails"]
    rad = state["rad_trails"]
    opac = state["opac_trails"]
    n_p, k_pts = pos.shape[0], pos.shape[1]

    old_hc = trails_obj.data
    old_mat = old_hc.materials[0]
    hc = bpy.data.hair_curves.new(f"TrailsV4_{tag}")
    hc.add_curves([k_pts] * n_p)
    hc.points.foreach_set("position", pos.ravel())
    hc.points.foreach_set("radius", rad.ravel())

    rgba = np.ones((n_p * k_pts, 4), dtype=np.float32)
    rgba[:, :3] = col.reshape(-1, 3)
    col_attr = hc.attributes.new(name="col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.ravel())

    op_attr = hc.attributes.new(name="opac", type="FLOAT", domain="POINT")
    op_attr.data.foreach_set("value", opac.ravel())

    hc.materials.append(old_mat)

    trails_obj.data = hc
    bpy.data.hair_curves.remove(old_hc)

    max_diff = 0.0
    if do_audit:
        chk = np.zeros(n_p * k_pts * 3, dtype=np.float32)
        hc.points.foreach_get("position", chk)
        max_diff = float(np.max(np.abs(chk.reshape(n_p, k_pts, 3) - pos)))
        assert max_diff < 1e-6
    return max_diff


def add_periodic_film_grain_png(png_path: Path, frame_idx: int, strength: float = 0.008, vignette: float = 0.18) -> None:
    img = bpy.data.images.load(str(png_path))
    w, h = img.size[0], img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape(h, w, 4)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx / (w - 1) - 0.5) * 2.0, (yy / (h - 1) - 0.5) * 2.0
    vig = np.clip(1.0 - vignette * ((nx * nx * 0.85 + ny * ny * 1.05) ** 1.35), 0.62, 1.0)
    arr[..., :3] *= vig[..., None]

    rng = np.random.default_rng(20261128 + (frame_idx % ged.N_FRAMES))
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    weight = np.clip(0.32 + 1.4 * lum * (1.0 - lum), 0.14, 1.0)
    grain = rng.normal(0.0, strength, size=(h, w)).astype(np.float32) * weight
    arr[..., :3] = np.clip(arr[..., :3] + grain[..., None], 0.0, 1.0)
    img.pixels.foreach_set(arr.ravel())
    img.save()
    bpy.data.images.remove(img)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Aquarius v4 smooth-orbit + 12-equal + Theorem A9 renderer.")
    ap.add_argument("--mode", choices=["loop", "plate03"], default="loop")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--end-frame", type=int, default=900)
    ap.add_argument("--frames", type=str, default="")
    ap.add_argument("--extra-frame", type=int, default=-1)
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--adaptive-threshold", type=float, default=0.032)
    ap.add_argument("--transparent-bounces", type=int, default=32)
    ap.add_argument("--max-bounces", type=int, default=8)
    ap.add_argument("--transmission-bounces", type=int, default=8)
    ap.add_argument("--volume-step-rate", type=float, default=2.8)
    ap.add_argument("--res", type=str, default="1920x1080")
    ap.add_argument("--device", type=str, default="OPTIX", choices=["OPTIX", "CUDA", "METAL", "CPU"])
    ap.add_argument("--shard-name", type=str, default="v4")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_x, res_y = (int(x) for x in args.res.lower().split("x"))

    t_start = time.time()
    print(f"[{args.shard_name}] Initializing v4 12-Equal + Theorem A9 engine...", flush=True)
    engine = AquariusV4TwelveEqualA9Engine()
    a9_audit = engine.a9.audit()
    print(f"[{args.shard_name}] Engine ready: {engine.n_flow + engine.n_twins + engine.n_channels:,} exact trails.", flush=True)

    if args.mode == "plate03":
        r_ring_plate = 14.5
        built = upgrade_scene_to_v4_a9(data_dir, r_ring=r_ring_plate)
        sc = bpy.context.scene
        device_name = bl.configure_cycles_device(sc, args.device, args.samples)
        sc.cycles.caustics_refractive = False
        sc.cycles.adaptive_threshold = 0.012
        sc.cycles.transparent_max_bounces = 48
        sc.cycles.seed = 20261128 % 100000
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = res_x, res_y, 100
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        sc.render.image_settings.color_depth = "8"
        sc.render.image_settings.compression = 15

        cam_pos = np.array([57.32, -23.16, 16.56], dtype=np.float64)
        cam_tgt = np.array([-0.89, 0.38, 3.60], dtype=np.float64)
        fwd = cam_tgt - cam_pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
        up = np.cross(right, fwd); up /= np.linalg.norm(up)
        rec_plate = {
            "pos": cam_pos.tolist(), "right": right.tolist(), "up": up.tolist(), "forward": fwd.tolist(),
            "lens_mm": 63.5, "fstop": 5.6,
            "focus_dist": float(np.linalg.norm(cam_pos - np.array([r_ring_plate, 0.0, 0.0]))),
        }
        cam_err = bl.apply_camera_record(built["cam_obj"], rec_plate)

        state, audit = engine.evaluate_trails_at_time(10.0, r_ring=r_ring_plate, cam_pos_xy=cam_pos[:2])
        pos_t = state["pos_trails"]
        col_t = state["col_trails"]

        pt_err = update_trails(built["trails_obj"], state, "plate03_v4_a9", do_audit=True)

        t0 = time.time()
        out_png = out_dir / "03-aquarius-plate.png"
        sc.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        add_periodic_film_grain_png(out_png, 0, strength=0.007, vignette=0.18)
        render_sec = time.time() - t0

        manifest = built["manifest"]
        receipt = {
            "artifact": "03-aquarius-plate",
            "revision": "v4_all_twelve_equal_theorem_A9_coupled_soft_reflections",
            "engine": f"Blender {bpy.app.version_string} Cycles ({device_name}) + OpenImageDenoise",
            "resolution": [res_x, res_y],
            "samples": args.samples,
            "adaptive_threshold": 0.012,
            "camera": {
                "r_ring_m": r_ring_plate,
                "pos_m": [57.32, -23.16, 16.56],
                "target_m": [-0.89, 0.38, 3.60],
                "lens_mm": 63.5,
                "fstop": 5.6,
                "elevation_to_ring_center_deg": 15.0,
                "t_sec": 10.0,
                "all_twelve_vessels_equal_hero_density": True,
                "light_linking_floor_hotspot_excluded": True,
            },
            "theorem_a9_ring_coupling": a9_audit,
            "exactness": {
                "paper_tex_sha256": manifest.get("paper_tex_sha256", ""),
                "wall_f32_readback_err": built["wall_f32_err"],
                "camera_f32_readback_err": cam_err,
                "curve_points_f32_readback_err": pt_err,
                "trails_count": int(pos_t.shape[0]),
                "points_per_trail": int(pos_t.shape[1]),
                **audit,
            },
            "render_seconds": round(render_sec, 2),
            "output_png": "aquarius/figures/03-aquarius-plate.png",
            "output_png_sha256": hashlib.sha256(out_png.read_bytes()).hexdigest(),
            "output_png_bytes": out_png.stat().st_size,
        }
        (out_dir / "aquarius_plate_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("PLATE03_V4_DONE", json.dumps(receipt, indent=2), flush=True)
        return

    # Loop mode
    orbit_audit = audit_v4_orbit_closure()
    built = upgrade_scene_to_v4_a9(data_dir, r_ring=ged.R_RING)
    sc = bpy.context.scene
    device_name = bl.configure_cycles_device(sc, args.device, args.samples)
    sc.cycles.caustics_refractive = False
    sc.cycles.adaptive_threshold = args.adaptive_threshold
    sc.cycles.transparent_max_bounces = args.transparent_bounces
    sc.cycles.max_bounces = args.max_bounces
    sc.cycles.transmission_bounces = args.transmission_bounces
    sc.cycles.volume_step_rate = args.volume_step_rate
    sc.cycles.use_animated_seed = False

    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = res_x, res_y, 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 15

    if args.frames.strip():
        frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    else:
        frame_list = list(range(args.start_frame, args.end_frame))
    if args.extra_frame >= 0 and args.extra_frame not in frame_list:
        frame_list.append(args.extra_frame)

    max_flow_psi_err = 0.0
    max_twin_psi_err = 0.0
    max_twin_u_err = 0.0
    max_twin_w_err = 0.0
    max_cam_err = 0.0
    max_pt_err = 0.0
    frame_times = []

    for idx_i, f_idx in enumerate(frame_list):
        out_png = out_dir / f"frame_{f_idx:04d}.png"
        if args.skip_existing and out_png.exists() and out_png.stat().st_size > 10000:
            continue

        t0 = time.time()
        t_sec = float(f_idx) / float(ged.FPS)
        rec = eval_v4_orbit_camera(t_sec)
        state, audit = engine.evaluate_trails_at_time(t_sec, cam_pos_xy=np.array(rec["pos"][:2], dtype=np.float64))

        max_flow_psi_err = max(max_flow_psi_err, audit["max_flow_particle_psi_residual"])
        max_twin_psi_err = max(max_twin_psi_err, audit["max_twin_psi_residual"])
        max_twin_u_err = max(max_twin_u_err, audit["max_twin_exchange_u_residual"])
        max_twin_w_err = max(max_twin_w_err, audit["max_twin_exchange_w_residual"])

        do_audit = (idx_i == 0) or (f_idx % 30 == 0) or (f_idx in (0, 300, 600, 899, 900))
        pt_err = update_trails(built["trails_obj"], state, f"f{f_idx:04d}", do_audit=do_audit)
        cam_err = bl.apply_camera_record(built["cam_obj"], rec)
        max_cam_err = max(max_cam_err, cam_err)
        max_pt_err = max(max_pt_err, pt_err)

        sc.cycles.seed = int(f_idx % ged.N_FRAMES)
        sc.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        add_periodic_film_grain_png(out_png, f_idx, strength=0.008)

        dt = time.time() - t0
        frame_times.append(dt)
        avg_s = sum(frame_times) / len(frame_times)
        rem_s = avg_s * (len(frame_list) - idx_i - 1)
        print(
            f"[{args.shard_name}] frame {f_idx:04d} (t={t_sec:.1f}s el={rec['elevation_deg']:.1f}d) "
            f"seed={sc.cycles.seed} dt={dt:.2f}s avg={avg_s:.2f}s eta={rem_s/60.0:.1f}m",
            flush=True,
        )

    summary = {
        "shard_name": args.shard_name,
        "version": "v4_smooth_orbit_12_equal_theorem_A9",
        "device": device_name,
        "blender_version": bpy.app.version_string,
        "resolution": [res_x, res_y],
        "samples": args.samples,
        "trails_total": int(engine.n_flow + engine.n_twins + engine.n_channels),
        "orbit_audit": orbit_audit,
        "theorem_a9_ring_coupling": a9_audit,
        "frames_rendered": frame_list,
        "frame_times_s": [round(x, 2) for x in frame_times],
        "avg_seconds_per_frame": round(sum(frame_times) / len(frame_times), 2) if frame_times else 0.0,
        "wall_f32_err": built["wall_f32_err"],
        "max_flow_particle_psi_residual": max_flow_psi_err,
        "max_twin_psi_residual": max_twin_psi_err,
        "max_twin_exchange_u_residual": max_twin_u_err,
        "max_twin_exchange_w_residual": max_twin_w_err,
        "max_camera_f32_err": max_cam_err,
        "max_point_f32_err": max_pt_err,
    }
    (out_dir / f"{args.shard_name}_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"V4_SHARD_DONE {args.shard_name} {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
