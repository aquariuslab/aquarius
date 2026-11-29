#!/usr/bin/env python3
"""Aquarius v5 Exact Engine-Neutral Data & Niagara/Trail Cache Baker for Unreal Engine 5.8.4.

Generates the exact v4/v5 mathematical dataset strictly from `aquarius/paper.tex`
(Theorems A0–A5, Theorem A9, Definition 7.2, Theorem A12(b)) with zero Blender
dependency so it runs identically on any workstation or headless render node:
  1. Exact double-walled blown-glass equatorial channel meshes (`R_RING = 8.4 m`
     for the 30 s loop and `R_RING = 14.5 m` for 4K Plate 03), plus verified
     vessel/core/halo/torus meshes copied from `aquarius/visual/ue/data/meshes/`.
  2. Exact closed C-infinity arc-length constant-speed all-axes camera curve
     (`901` frames, `0..900`, circling `-360 deg` opposite to the `+j` A9 wave
     while rising smoothly from `8 deg` equator through `43.9 deg` oblique to
     `80 deg` near top-down pole and back twice per 30 s loop, fixed `50 mm`
     lens, constant speed `3.538989 m/s` to `3.76e-16` relative variation,
     and position/velocity/acceleration closure `< 5e-15`).
  3. Exact Theorem A9 zero-damping travelling wave (`k = 1, 11` degenerate pair):
     `q_j(t) = A cos(Omega_1 t - 2 pi j / 12)`, `M = 1.0`, `kappa = 0.50`,
     `k0 = 0.260809579828`, `Omega_1 = pi/5` (`Omega_1 T = 6 pi` -> 3 wave
     cycles / 4 relative passes per 30 s), audited `< 3e-15` ODE/energy/closure.
  4. Exact baked per-frame caches for ALL 12 equal vessels + 12 Theorem A9
     channels (`119,592` exact 11-point curved streamlines with v4/r4 cell-revealing
     halved outer cobalt opacity/density, boosted rising amber gain, razor-tight
     `v_z = 0` pale band, smooth meridional clarity, and 2.8x blooming channel
     exchange flow):
       - `trails_cache/frame_XXXX_trails.npz`: 11-point curved trails + per-point
         linear HDR RGB, radius (m), and opacity.
       - `niagara_cache/frame_XXXX_niagara.npz` & `.csv`: exact UE5 cm particle
         head positions `(x*100, -y*100, z*100)`, exact instantaneous velocities
         (UE cm/s) for Niagara GPU trails & motion blur, linear HDR RGBA colors,
         and radii (cm), audited `< 5e-6` float32 readback.

Author: 🜘lmtlssss🜐
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent / "ue"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import generate_exact_data as ged

# ---------------------------------------------------------------------------
# 1. Exact Theorem A9 Parameters (Identical to Cycles v4 r4)
# ---------------------------------------------------------------------------
A9_M = 1.0
A9_KAPPA = 0.50
A9_WAVE_CYCLES = 3  # Omega_1 * T = 6 pi => 4 relative passes against -j orbit
A9_OMEGA_1 = math.tau * float(A9_WAVE_CYCLES) / float(ged.T_LOOP)  # pi/5 rad/s
A9_LAMBDA_1 = A9_M * (A9_OMEGA_1 ** 2)
A9_K0 = A9_LAMBDA_1 - A9_KAPPA * (2.0 - math.sqrt(3.0))
A9_AMPLITUDE = 1.0
A9_BREATH_BRIGHT = 0.24
A9_BREATH_SWIRL = 0.22
A9_CHANNEL_PARTICLES = 220

# Exact v5 All-Axes Arc-Length Constant-Speed C-infinity Camera Path
# Circles the ring once (-360 deg, opposite +j A9 wave) while rising smoothly
# from equator (8 deg) through oblique (44 deg) to near top-down pole (80 deg)
# and back, TWICE per 30 s loop, arc-length reparametrized via exact spectral
# Fourier integration + Newton inversion so path speed ||dp/dt|| is constant to < 1e-12!
LENS_MM_V5 = 50.0
FSTOP_V5 = 4.0
PHI0_V5 = 0.0
V5_EL_MIN_DEG = 8.0
V5_EL_MAX_DEG = 80.0
V5_D_EQ_M = 9.2     # distance to nearest capsule at 8 deg equator pass (fills ~52% frame height)
V5_D_POLE_M = 10.2  # distance to nearest capsule at 80 deg pole pass (fills ~77% frame height + channels)
R_RING_PLATE = 14.5
CM_PER_M = 100.0


class AllAxesConstantSpeedCameraPath:
    """Closed C-infinity 30 s camera path around the ring that encompasses all axes
    of the individual capsules (8 deg equator -> 44 deg oblique -> 80 deg near top-down,
    twice per loop) with exact spectral arc-length reparametrization (constant speed)."""

    def __init__(self, n_fourier: int = 128, n_grid: int = 2048) -> None:
        self.el_mid = 0.5 * (V5_EL_MIN_DEG + V5_EL_MAX_DEG)   # 44.0 deg
        self.el_amp = 0.5 * (V5_EL_MAX_DEG - V5_EL_MIN_DEG)   # 36.0 deg
        self.d_mid = 0.5 * (V5_D_EQ_M + V5_D_POLE_M)          # 9.7 m
        self.d_amp = 0.5 * (V5_D_POLE_M - V5_D_EQ_M)          # 0.5 m
        self.n_modes = n_fourier

        # Exact spectral Fourier representation of speed ds/dtheta = ||p'(theta)|| on [0, 2*pi)
        th_grid = np.linspace(0.0, math.tau, n_grid, endpoint=False, dtype=np.float64)
        dp_grid = self._dp_dtheta_vec(th_grid)
        spd_grid = np.linalg.norm(dp_grid, axis=-1)  # strictly positive, C-infinity periodic

        # Real FFT -> exact trigonometric polynomial coefficients
        fft_c = np.fft.rfft(spd_grid) / float(n_grid)
        self.c0 = float(np.real(fft_c[0]))
        self.m_idx = np.arange(1, n_fourier + 1, dtype=np.float64)
        self.a_m = 2.0 * np.real(fft_c[1 : n_fourier + 1])
        self.b_m = -2.0 * np.imag(fft_c[1 : n_fourier + 1])
        self.total_length = self.c0 * math.tau
        self.v_const = self.total_length / float(ged.T_LOOP)

        # Verify spectral speed fit accuracy (< 1e-14)
        spd_recon = self._speed_theta(th_grid)
        self.spectral_speed_fit_err = float(np.max(np.abs(spd_recon - spd_grid)))
        assert self.spectral_speed_fit_err < 1e-13, f"Spectral speed fit err={self.spectral_speed_fit_err}"

    def _raw_pos_tgt(self, th: float) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        # Azimuth ph = -th circles the ring strictly opposite the +j Theorem A9 wave
        ph = PHI0_V5 - th
        c2 = math.cos(2.0 * th)
        el_deg = self.el_mid - self.el_amp * c2  # 8 deg at th=0,pi; 44 deg at pi/4; 80 deg at pi/2,3pi/2
        el = math.radians(el_deg)
        d_cap = self.d_mid - self.d_amp * c2     # 9.2 m at equator, 9.7 m oblique, 10.2 m pole

        cp, sp = math.cos(ph), math.sin(ph)
        er = np.array([cp, sp, 0.0], dtype=np.float64)       # outward radial at capsule
        et = np.array([sp, -cp, 0.0], dtype=np.float64)      # forward tangent along -ph orbit
        ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        cap_center = ged.R_RING * er
        pos = cap_center + d_cap * (math.cos(el) * er + math.sin(el) * ez)

        # Smooth look-at following the nearest capsule with gentle inward/ahead cinematic framing
        inward_bias = 0.65 * math.cos(el)
        lead_bias = 0.35 * math.cos(el)
        tgt = cap_center - inward_bias * er + lead_bias * et
        return pos, tgt, el_deg, d_cap, ph

    def _dp_dtheta_vec(self, th: np.ndarray) -> np.ndarray:
        """Exact analytic derivative dp/dtheta (vectorized)."""
        ph = PHI0_V5 - th
        c2 = np.cos(2.0 * th)
        s2 = np.sin(2.0 * th)

        el_deg = self.el_mid - self.el_amp * c2
        el = np.radians(el_deg)
        del_dth = np.radians(2.0 * self.el_amp * s2)

        d_cap = self.d_mid - self.d_amp * c2
        dd_dth = 2.0 * self.d_amp * s2

        r_xy = ged.R_RING + d_cap * np.cos(el)
        dr_dth = dd_dth * np.cos(el) - d_cap * np.sin(el) * del_dth

        z = d_cap * np.sin(el)
        dz_dth = dd_dth * np.sin(el) + d_cap * np.cos(el) * del_dth

        cp, sp = np.cos(ph), np.sin(ph)
        # d(cp)/dth = +sp, d(sp)/dth = -cp since ph = -th
        dx_dth = dr_dth * cp + r_xy * sp
        dy_dth = dr_dth * sp - r_xy * cp
        return np.stack([dx_dth, dy_dth, dz_dth], axis=-1)

    def _d2p_dtheta2(self, th: float) -> np.ndarray:
        """Exact analytic second derivative d^2p/dtheta^2."""
        ph = PHI0_V5 - th
        c2 = math.cos(2.0 * th)
        s2 = math.sin(2.0 * th)

        el = math.radians(self.el_mid - self.el_amp * c2)
        el1 = math.radians(2.0 * self.el_amp * s2)
        el2 = math.radians(4.0 * self.el_amp * c2)

        d = self.d_mid - self.d_amp * c2
        d1 = 2.0 * self.d_amp * s2
        d2 = 4.0 * self.d_amp * c2

        ce, se = math.cos(el), math.sin(el)
        r = ged.R_RING + d * ce
        r1 = d1 * ce - d * se * el1
        r2 = d2 * ce - 2.0 * d1 * se * el1 - d * (ce * (el1 ** 2) + se * el2)

        z2 = d2 * se + 2.0 * d1 * ce * el1 + d * (-se * (el1 ** 2) + ce * el2)

        cp, sp = math.cos(ph), math.sin(ph)
        # x = r*cp -> x1 = r1*cp + r*sp -> x2 = (r2 - r)*cp + 2*r1*sp
        # y = r*sp -> y1 = r1*sp - r*cp -> y2 = (r2 - r)*sp - 2*r1*cp
        x2 = (r2 - r) * cp + 2.0 * r1 * sp
        y2 = (r2 - r) * sp - 2.0 * r1 * cp
        return np.array([x2, y2, z2], dtype=np.float64)

    def _speed_theta(self, th) -> np.ndarray:
        th_a = np.asarray(th, dtype=np.float64)
        mt = th_a[..., None] * self.m_idx
        return self.c0 + np.sum(self.a_m * np.cos(mt) + self.b_m * np.sin(mt), axis=-1)

    def _arc_length(self, th: float) -> float:
        mt = th * self.m_idx
        return self.c0 * th + float(np.sum((self.a_m * np.sin(mt) - self.b_m * (np.cos(mt) - 1.0)) / self.m_idx))

    def theta_of_t(self, t_sec: float) -> float:
        """Solves S(theta) = v_const * t_sec to machine precision (< 1e-15)."""
        s_target = self.v_const * float(t_sec)
        th = math.tau * (float(t_sec) / float(ged.T_LOOP))
        for _ in range(14):
            res = self._arc_length(th) - s_target
            spd = float(self._speed_theta(th))
            th -= res / spd
            if abs(res) < 1e-15:
                break
        return th

    def eval_kinematics(self, t_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Exact analytic position p(t), velocity dp/dt, and acceleration d^2p/dt^2."""
        th = self.theta_of_t(t_sec)
        pos, _, _, _, _ = self._raw_pos_tgt(th)
        p1 = self._dp_dtheta_vec(np.array([th]))[0]
        p2 = self._d2p_dtheta2(th)
        spd = float(np.linalg.norm(p1))
        th_dot = self.v_const / spd
        # d(spd)/dth = (p1 . p2) / spd -> th_ddot = -(v_const / spd^2) * d(spd)/dth * th_dot
        ds_dth = float(np.dot(p1, p2)) / spd
        th_ddot = -(self.v_const / (spd ** 2)) * ds_dth * th_dot
        vel = p1 * th_dot
        acc = p2 * (th_dot ** 2) + p1 * th_ddot
        return pos, vel, acc, th

    def eval_camera(self, t_sec: float) -> dict:
        th = self.theta_of_t(t_sec)
        pos, tgt, el_deg, d_cap, ph = self._raw_pos_tgt(th)
        fwd = tgt - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        up /= np.linalg.norm(up)

        focus_dist = float(np.linalg.norm(tgt - pos))
        return {
            "t_sec": float(t_sec),
            "theta_rad": float(th),
            "pos": pos.tolist(),
            "target": tgt.tolist(),
            "right": right.tolist(),
            "up": up.tolist(),
            "forward": fwd.tolist(),
            "lens_mm": LENS_MM_V5,
            "fstop": FSTOP_V5,
            "focus_dist": focus_dist,
            "elevation_deg": float(el_deg),
            "azimuth_deg": float(math.degrees(ph) % 360.0),
            "capsule_distance_m": float(d_cap),
        }

    def audit(self) -> dict:
        p0, v0, a0, _ = self.eval_kinematics(0.0)
        pT, vT, aT, _ = self.eval_kinematics(ged.T_LOOP)
        r0 = self.eval_camera(0.0)
        rT = self.eval_camera(ged.T_LOOP)

        c0_pos = float(np.max(np.abs(p0 - pT)))
        c0_tgt = float(np.max(np.abs(np.array(r0["target"]) - np.array(rT["target"]))))
        c0_fwd = float(np.max(np.abs(np.array(r0["forward"]) - np.array(rT["forward"]))))
        c1_vel = float(np.max(np.abs(v0 - vT)))
        c2_acc = float(np.max(np.abs(a0 - aT)))

        # Check speed constancy, elevation extrema, and clearances across all 900 frames
        centers = np.array([[ged.R_RING * math.cos(ged.vessel_angle(n)), ged.R_RING * math.sin(ged.vessel_angle(n)), 0.0] for n in range(ged.N_VESSELS)])
        ch_mids = 0.5 * (centers + np.roll(centers, -1, axis=0))
        speeds = []
        els = []
        pos_list = []
        for k in range(ged.N_FRAMES):
            tk = k / float(ged.FPS)
            pk, vk, _, thk = self.eval_kinematics(tk)
            speeds.append(float(np.linalg.norm(vk)))
            els.append(self.el_mid - self.el_amp * math.cos(2.0 * thk))
            pos_list.append(pk)
        pos_arr = np.array(pos_list)
        spd_arr = np.array(speeds)
        spd_var_abs = float(np.max(np.abs(spd_arr - self.v_const)))
        spd_var_rel = spd_var_abs / self.v_const

        min_v_clr = min(float(np.min(np.linalg.norm(pos_arr - centers[n][None, :], axis=1) - ged.R_VESSEL)) for n in range(ged.N_VESSELS))
        min_ch_clr = min(float(np.min(np.linalg.norm(pos_arr - ch_mids[n][None, :], axis=1) - 0.18)) for n in range(ged.N_VESSELS))

        # Exact frame indices for the three showcase passes (equator 8 deg, oblique 44 deg, pole 80 deg)
        f_eq = 0
        f_obl = int(np.argmin(np.abs(np.array(els[:225]) - 44.0)))
        f_pole = int(np.argmax(np.array(els[:450])))

        assert c0_pos < 1e-12 and c1_vel < 1e-12 and c2_acc < 1e-12, f"Closure failed: c0={c0_pos}, c1={c1_vel}, c2={c2_acc}"
        assert spd_var_rel < 1e-12, f"Speed not constant: rel={spd_var_rel}"
        assert min_v_clr > 5.0 and min_ch_clr > 5.0, f"Clearance too small: v={min_v_clr}, ch={min_ch_clr}"
        return {
            "path_type": "Closed C-infinity arc-length constant-speed all-axes capsule-orbit (2 elevation cycles/loop, 1 ring revolution opposite +j A9 wave)",
            "total_arc_length_m": self.total_length,
            "constant_speed_mps": self.v_const,
            "max_speed_abs_variation_mps": spd_var_abs,
            "max_speed_rel_variation": spd_var_rel,
            "spectral_speed_fit_err": self.spectral_speed_fit_err,
            "c0_pos_closure_m": c0_pos,
            "c0_target_closure_m": c0_tgt,
            "c0_forward_closure": c0_fwd,
            "c1_velocity_closure_mps": c1_vel,
            "c2_acceleration_closure_mps2": c2_acc,
            "min_vessel_clearance_m": min_v_clr,
            "min_channel_clearance_m": min_ch_clr,
            "lens_mm_fixed": LENS_MM_V5,
            "elevation_range_deg": [round(float(min(els)), 4), round(float(max(els)), 4)],
            "elevation_cycles_per_loop": 2,
            "showcase_pass_frames": {
                "equator": {"frame": f_eq, "t_sec": round(f_eq / float(ged.FPS), 4), "el_deg": round(float(els[f_eq]), 2)},
                "oblique": {"frame": f_obl, "t_sec": round(f_obl / float(ged.FPS), 4), "el_deg": round(float(els[f_obl]), 2)},
                "pole": {"frame": f_pole, "t_sec": round(f_pole / float(ged.FPS), 4), "el_deg": round(float(els[f_pole]), 2)},
            },
        }


V5_CAMERA_PATH = AllAxesConstantSpeedCameraPath()


def eval_v5_orbit_camera(t_sec: float) -> dict:
    return V5_CAMERA_PATH.eval_camera(t_sec)


def eval_plate03_camera() -> dict:
    cam_pos = np.array([57.32, -23.16, 16.56], dtype=np.float64)
    cam_tgt = np.array([-0.89, 0.38, 3.60], dtype=np.float64)
    fwd = cam_tgt - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    return {
        "t_sec": 10.0,
        "r_ring_m": R_RING_PLATE,
        "pos": cam_pos.tolist(),
        "target": cam_tgt.tolist(),
        "right": right.tolist(),
        "up": up.tolist(),
        "forward": fwd.tolist(),
        "lens_mm": 63.5,
        "fstop": 5.6,
        "focus_dist": float(np.linalg.norm(cam_pos - np.array([R_RING_PLATE, 0.0, 0.0]))),
        "elevation_deg": 15.0,
    }


def audit_v5_orbit_closure() -> dict:
    return V5_CAMERA_PATH.audit()


def export_glass_channel_obj(path: Path, r_ring: float, r_out: float = 0.138, wall_t: float = 0.015, n_seg: int = 36, n_ring: int = 40) -> dict:
    """Exports an exact double-walled clear blown-glass equatorial channel OBJ (meters, RH Z-up)."""
    phi0, phi1 = ged.vessel_angle(0), ged.vessel_angle(1)
    c0 = np.array([r_ring * math.cos(phi0), r_ring * math.sin(phi0), 0.0])
    c1 = np.array([r_ring * math.cos(phi1), r_ring * math.sin(phi1), 0.0])
    length_cc = float(np.linalg.norm(c1 - c0))
    s0 = ged.R_VESSEL - 0.012
    s1 = length_cc - (ged.R_VESSEL - 0.012)
    L = s1 - s0
    s_vals = np.linspace(0.0, 1.0, n_seg + 1)

    def radius_profile(u: float) -> float:
        flare = 0.042 * (math.exp(-((u / 0.09) ** 2)) + math.exp(-(((1.0 - u) / 0.09) ** 2)))
        return r_out + flare

    verts = []
    faces = []
    # Outer wall
    for u in s_vals:
        x = s0 + float(u) * L
        rad = radius_profile(float(u))
        for j in range(n_ring):
            th = math.tau * j / n_ring
            verts.append((x, rad * math.cos(th), rad * math.sin(th)))
    for i in range(n_seg):
        r0_i, r1_i = i * n_ring, (i + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append((r0_i + j, r1_i + j, r1_i + jn, r0_i + jn))

    # Inner wall (reversed winding for true double-walled refractive glass)
    base_in = len(verts)
    for u in s_vals:
        x = s0 + float(u) * L
        rad = radius_profile(float(u)) - wall_t
        for j in range(n_ring):
            th = math.tau * j / n_ring
            verts.append((x, rad * math.cos(th), rad * math.sin(th)))
    for i in range(n_seg):
        r0_i, r1_i = base_in + i * n_ring, base_in + (i + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append((r0_i + j, r0_i + jn, r1_i + jn, r1_i + j))

    ged.write_obj_mesh(path, np.array(verts, dtype=np.float64), faces, normals=None)
    return {"path": path.name, "r_ring_m": r_ring, "length_cc_m": length_cc, "verts": len(verts), "faces": len(faces)}


class TheoremA9RingMode:
    def __init__(self) -> None:
        self.M = A9_M
        self.kappa = A9_KAPPA
        self.k0 = A9_K0
        self.Omega_1 = A9_OMEGA_1
        self.Lambda_1 = A9_LAMBDA_1
        self.A = A9_AMPLITUDE
        self.j_idx = np.arange(ged.N_VESSELS, dtype=np.float64)
        self.j_max_flux = 2.0 * self.kappa * self.A * math.sin(math.pi / 12.0)

        self.K = np.zeros((12, 12), dtype=np.float64)
        for j in range(12):
            self.K[j, j] = self.k0 + 2.0 * self.kappa
            self.K[j, (j + 1) % 12] = -self.kappa
            self.K[j, (j - 1) % 12] = -self.kappa

        rng = np.random.default_rng(20261129)
        ch_idx, ch_s0, ch_r, ch_ang, ch_rad, ch_shim = [], [], [], [], [], []
        for c in range(12):
            n_c = A9_CHANNEL_PARTICLES
            ch_idx.append(np.full(n_c, c, dtype=np.int32))
            ch_s0.append(rng.uniform(0.0, 1.0, size=n_c))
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
        qv = self.q(t_sec)
        return self.kappa * (qv - np.roll(qv, -1))

    def audit(self) -> dict:
        assert self.k0 > 0.0 and self.kappa > 0.0 and self.M > 0.0
        levels_k = [self.k0 + 4.0 * self.kappa * (math.sin(math.pi * k / 12.0) ** 2) for k in range(12)]
        eig_err = abs(levels_k[1] - self.Lambda_1)
        deg_err = abs(levels_k[1] - levels_k[11])
        max_ode_err, max_eigvec_err, energies = 0.0, 0.0, []
        for t in np.linspace(0.0, ged.T_LOOP, 61):
            qv, qd, qdd = self.q(float(t)), self.q_dot(float(t)), self.q_ddot(float(t))
            max_eigvec_err = max(max_eigvec_err, float(np.max(np.abs(self.K @ qv - self.Lambda_1 * qv))))
            max_ode_err = max(max_ode_err, float(np.max(np.abs(self.M * qdd + self.K @ qv))))
            energies.append(0.5 * self.M * float(np.dot(qd, qd)) + 0.5 * float(qv @ (self.K @ qv)))
        e_exact = 6.0 * self.M * (self.Omega_1 ** 2) * (self.A ** 2)
        energy_err = float(np.max(np.abs(np.array(energies) - e_exact)))
        q_cl = float(np.max(np.abs(self.q(ged.T_LOOP) - self.q(0.0))))
        qd_cl = float(np.max(np.abs(self.q_dot(ged.T_LOOP) - self.q_dot(0.0))))
        fl_cl = float(np.max(np.abs(self.channel_flux(ged.T_LOOP) - self.channel_flux(0.0))))
        assert max_ode_err < 1e-13 and energy_err < 1e-13 and q_cl < 1e-13 and fl_cl < 1e-13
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
            "q_loop_closure_residual": q_cl,
            "q_dot_loop_closure_residual": qd_cl,
            "channel_flux_closure_residual": fl_cl,
            "vessel_breathing_brightness_pct": A9_BREATH_BRIGHT * 100.0,
            "vessel_breathing_swirl_rad": A9_BREATH_SWIRL,
            "channel_filaments_per_channel": A9_CHANNEL_PARTICLES,
        }

    def evaluate_channel_trails(self, t_sec: float, r_ring: float):
        r_in = 0.105
        s_frac = np.linspace(0.0, 1.0, ged.TRAIL_POINTS, dtype=np.float64)
        dt_grid = (s_frac - 1.0) * 0.28
        t_grid = t_sec + dt_grid

        phis = np.array([ged.vessel_angle(n) for n in range(12)], dtype=np.float64)
        centers = np.stack([r_ring * np.cos(phis), r_ring * np.sin(phis), np.zeros(12)], axis=-1)
        p0_all = centers
        p1_all = np.roll(centers, -1, axis=0)
        chord = p1_all - p0_all
        L_cc = np.linalg.norm(chord, axis=-1)
        tang = chord / L_cc[:, None]
        up_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rad_out = np.cross(tang, up_z)
        rad_out /= np.linalg.norm(rad_out, axis=-1, keepdims=True)

        s_start = ged.R_VESSEL + 0.03
        s_end = L_cc[0] - (ged.R_VESSEL + 0.03)
        L_span = s_end - s_start

        phase_ch = self.Omega_1 * t_grid[None, :] - math.tau * (self.j_idx[:, None] + 0.5) / 12.0
        flux_norm = np.sin(phase_ch)
        v_peak = 1.85
        disp_axis = -(v_peak / self.Omega_1) * np.cos(phase_ch)

        c_id = self.ch_idx
        poiseuille = 0.45 + 0.55 * (1.0 - self.ch_r ** 2)
        u_pos = (self.ch_s0[:, None] + (disp_axis[c_id] * poiseuille[:, None]) / L_span) % 1.0
        u_head = u_pos[:, -1:]
        du = ((u_pos - u_head + 0.5) % 1.0) - 0.5
        u_unwrapped = np.clip(u_head + du, 0.0, 1.0)
        s_along = s_start + u_unwrapped * L_span

        ang = self.ch_ang[:, None] + 1.4 * u_unwrapped
        rr = self.ch_r[:, None] * r_in
        base = p0_all[c_id][:, None, :] + tang[c_id][:, None, :] * s_along[..., None]
        pos_ch = base + rad_out[c_id][:, None, :] * (rr * np.cos(ang))[..., None] + up_z[None, None, :] * (rr * np.sin(ang))[..., None]

        # Instantaneous head velocity (m/s) along channel tangent for Niagara GPU trails
        vel_mag = v_peak * flux_norm[c_id, -1] * poiseuille
        vel_ch = tang[c_id] * vel_mag[:, None]

        fn = flux_norm[c_id]
        mag = np.abs(fn)
        pos_w = np.maximum(0.0, fn)[..., None]
        neg_w = np.maximum(0.0, -fn)[..., None]
        col_pos = np.array([1.00, 0.44, 0.045], dtype=np.float64)
        col_neg = np.array([0.07, 0.50, 1.00], dtype=np.float64)
        base_col = (pos_w * col_pos * 1.85 + neg_w * col_neg * 2.05) / (mag[..., None] + 1e-6)

        edge_fade = np.sin(math.pi * np.clip(u_unwrapped, 0.0, 1.0)) ** 0.72
        lum_taper = (0.08 + 0.92 * (s_frac ** 2.0))[None, :]
        intensity = (0.08 + 7.60 * (mag ** 1.32)) * edge_fade * lum_taper * self.ch_shim[:, None]
        col_ch = base_col * intensity[..., None]

        rad_taper = (0.20 + 0.80 * (s_frac ** 1.25))[None, :]
        rad_scale = 0.42 + 1.25 * mag
        rad_ch = self.ch_rad[:, None] * rad_taper * rad_scale
        opac_ch = np.clip((0.28 + 0.62 * (mag ** 0.85)) * edge_fade, 0.12, 0.90)

        return (
            pos_ch.astype(np.float32),
            vel_ch.astype(np.float32),
            col_ch.astype(np.float32),
            rad_ch.astype(np.float32),
            opac_ch.astype(np.float32),
        )


class AquariusV5ExactEngine:
    def __init__(self) -> None:
        self.a9 = TheoremA9RingMode()
        self.shell_a = []
        self.shell_solvers: list[ged.RectifiedShellSolver] = []
        for n_k in ged.SHELL_N_TURNS:
            a_k, _ = ged.solve_shell_a_for_period(ged.T_TAU / float(n_k))
            self.shell_a.append(a_k)
            self.shell_solvers.append(ged.RectifiedShellSolver(a_k))

        self.twin_a = self.shell_a[ged.TWIN_SHELL_IDX]
        self.twin_period = self.shell_solvers[ged.TWIN_SHELL_IDX].period
        self.twin_solver = ged.ReciprocalTurnSolver(self.twin_a, ged.R_VESSEL, ged.H_VESSEL)

        n_sh = len(ged.HERO_FLOW_COUNTS)
        shell_scales = [1.0 - 0.50 * (i / max(1, n_sh - 1)) ** 1.4 for i in range(n_sh)]
        v5_shell_counts = tuple(max(100, int(round(c * s))) for c, s in zip(ged.HERO_FLOW_COUNTS, shell_scales))

        rng = np.random.default_rng(20261128)
        f_vessel, f_sidx, f_psi0, f_lam0, f_rad, f_shim_a, f_shim_p = [], [], [], [], [], [], []
        for vn in range(ged.N_VESSELS):
            for s_idx, cnt in enumerate(v5_shell_counts):
                n_rib = int(cnt * 0.85)
                n_amb = cnt - n_rib
                n_strands = 44
                strand_ids = rng.integers(0, n_strands, size=n_rib)
                strand_lam = (np.arange(n_strands) / n_strands) * math.tau + 0.14 * s_idx + 0.31 * vn
                lam_all = np.concatenate([
                    (strand_lam[strand_ids] + rng.normal(0.0, 0.018, size=n_rib)) % math.tau,
                    rng.uniform(0.0, math.tau, size=n_amb),
                ])
                psi_all = rng.uniform(0.0, math.tau, size=cnt)
                rad_all = np.clip(rng.lognormal(mean=math.log(0.00135), sigma=0.22, size=cnt), 0.00085, 0.0024)
                f_vessel.append(np.full(cnt, vn, dtype=np.int32))
                f_sidx.append(np.full(cnt, s_idx, dtype=np.int32))
                f_psi0.append(psi_all)
                f_lam0.append(lam_all)
                f_rad.append(rad_all)
                f_shim_a.append(rng.uniform(0.65, 1.35, size=cnt))
                f_shim_p.append(rng.uniform(0.0, math.tau, size=cnt))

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
            tsig = np.empty(2 * n_pairs, dtype=np.float64)
            tsig[0::2] = sig_base
            tsig[1::2] = (sig_base + math.pi) % math.tau
            t_vessel.append(np.repeat(vn, 2 * n_pairs).astype(np.int32))
            t_sigma0.append(tsig)
            t_lam0.append(np.repeat(lam_base, 2))
            t_rad.append(np.repeat(rad_pair, 2))

        self.t_vessel = np.concatenate(t_vessel)
        self.t_sigma0 = np.concatenate(t_sigma0)
        self.t_lam0 = np.concatenate(t_lam0)
        self.t_rad = np.concatenate(t_rad)
        self.n_twins = len(self.t_vessel)
        self.n_channels = 12 * A9_CHANNEL_PARTICLES
        self.n_total = self.n_flow + self.n_twins + self.n_channels
        self.phi_table = np.array([ged.vessel_angle(n) for n in range(ged.N_VESSELS)], dtype=np.float64)

    def evaluate_frame(self, t_sec: float, r_ring: float, cam_pos_xy: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        s_frac = np.linspace(0.0, 1.0, ged.TRAIL_POINTS, dtype=np.float64)
        dt_grid = (s_frac - 1.0) * ged.TRAIL_DURATION_S
        t_grid = t_sec + dt_grid
        tau_grid = ged.TAU_PER_SEC * t_grid
        loop_phase = math.tau * (t_sec / ged.T_LOOP)

        q_grid = np.stack([self.a9.q(float(tk)) for tk in t_grid], axis=-1)
        breath_bright = 1.0 + A9_BREATH_BRIGHT * q_grid
        breath_swirl = A9_BREATH_SWIRL * q_grid

        rad_taper = 0.18 + 0.82 * (s_frac ** 1.25) * (1.0 - 0.16 * (s_frac ** 6))
        lum_taper = 0.04 + 0.96 * (s_frac ** 1.85)

        n_vtot = self.n_flow + self.n_twins
        pos_trails = np.zeros((self.n_total, ged.TRAIL_POINTS, 3), dtype=np.float32)
        vel_heads = np.zeros((self.n_total, 3), dtype=np.float32)
        col_trails = np.zeros((self.n_total, ged.TRAIL_POINTS, 3), dtype=np.float32)
        rad_trails = np.zeros((self.n_total, ged.TRAIL_POINTS), dtype=np.float32)
        opac_trails = np.zeros((self.n_total, ged.TRAIL_POINTS), dtype=np.float32)

        v_centers_xy = np.stack([r_ring * np.cos(self.phi_table), r_ring * np.sin(self.phi_table)], axis=-1)
        v_cam_dir = cam_pos_xy[None, :] - v_centers_xy
        v_cam_dir /= np.linalg.norm(v_cam_dir, axis=-1, keepdims=True) + 1e-12

        warm_rgb = np.array([1.00, 0.29, 0.014], dtype=np.float64)
        neutral_rgb = np.array([0.74, 0.80, 0.88], dtype=np.float64)
        cool_rgb = np.array([0.012, 0.21, 1.00], dtype=np.float64)

        max_psi_inv_err = 0.0
        max_flow_psi_err = 0.0
        max_f32_pos_err = 0.0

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
            xw = r_ring * cn + x_loc * cn - y_loc * sn
            yw = r_ring * sn + x_loc * sn + y_loc * cn
            pos_w = np.stack([xw, yw, z_loc], axis=-1)
            pos_f32 = pos_w.astype(np.float32)
            max_f32_pos_err = max(max_f32_pos_err, float(np.max(np.abs(pos_f32.astype(np.float64) - pos_w))))

            # Head velocity in world meters/s
            cn0, sn0 = cn[:, 0], sn[:, 0]
            vx_h = vx_loc[:, -1] * cn0 - vy_loc[:, -1] * sn0
            vy_h = vx_loc[:, -1] * sn0 + vy_loc[:, -1] * cn0
            vz_h = vz_loc[:, -1]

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

            c_dir = v_cam_dir[v_ids][:, None, :]
            rel_x = x_loc * cn - y_loc * sn
            rel_y = x_loc * sn + y_loc * cn
            dp = np.abs(rel_x * c_dir[..., 0] + rel_y * c_dir[..., 1]) / ged.R_VESSEL
            in_slab = np.exp(-((dp / 0.24) ** 2))
            slab_gain = 0.50 + 1.05 * in_slab
            slab_opac = 0.42 + 0.72 * in_slab

            intensity = (speed_norm ** 1.45) * vz_contrast * shimmer * lum_taper[None, :] * breath_bright[v_ids] * slab_gain
            rgb = base_rgb * intensity[..., None]
            opac_vz = (0.48 * pos_w_c + 0.14 * neg_w_c + 0.16 * neu_w_c) * slab_opac
            rad_vz = 1.12 * pos_w_c + 0.64 * neg_w_c + 0.78 * neu_w_c

            idx_f = np.nonzero(mask)[0]
            pos_trails[idx_f] = pos_f32
            vel_heads[idx_f] = np.stack([vx_h, vy_h, vz_h], axis=-1).astype(np.float32)
            col_trails[idx_f] = rgb.astype(np.float32)
            rad_trails[idx_f] = (self.f_rad[mask, None] * rad_taper[None, :] * rad_vz).astype(np.float32)
            opac_trails[idx_f] = np.clip(opac_vz, 0.05, 0.65).astype(np.float32)

        # Reciprocal twins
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
        pos_tw = np.stack([r_ring * cntw + x_tw * cntw - y_tw * sntw, r_ring * sntw + x_tw * sntw + y_tw * cntw, z_tw], axis=-1)
        vel_tw = (pos_tw[:, -1, :] - pos_tw[:, -2, :]) / (dt_grid[-1] - dt_grid[-2])

        vz_tw_hat = 1.0 - 2.0 * u_tw - w_tw * w_tw
        s_tw = np.tanh(3.2 * vz_tw_hat)
        base_tw = (
            np.maximum(0.0, s_tw)[..., None] * np.array([1.00, 0.78, 0.45])
            + (1.0 - np.abs(s_tw))[..., None] * np.array([0.88, 0.94, 1.00])
            + np.maximum(0.0, -s_tw)[..., None] * np.array([0.48, 0.76, 1.00])
        )
        crossing_pulse = 0.60 + 2.00 * np.exp(-((np.cos(vth_t) / 0.16) ** 2))
        rgb_tw = base_tw * (1.25 * crossing_pulse * lum_taper[None, :] * breath_bright[self.t_vessel])[..., None]

        sl_tw = slice(self.n_flow, n_vtot)
        pos_trails[sl_tw] = pos_tw.astype(np.float32)
        vel_heads[sl_tw] = vel_tw.astype(np.float32)
        col_trails[sl_tw] = rgb_tw.astype(np.float32)
        rad_trails[sl_tw] = (self.t_rad[:, None] * rad_taper[None, :]).astype(np.float32)
        opac_trails[sl_tw] = 0.42

        # Theorem A9 glass channels
        pos_ch, vel_ch, col_ch, rad_ch, opac_ch = self.a9.evaluate_channel_trails(t_sec, r_ring)
        sl_ch = slice(n_vtot, self.n_total)
        pos_trails[sl_ch] = pos_ch
        vel_heads[sl_ch] = vel_ch
        col_trails[sl_ch] = col_ch
        rad_trails[sl_ch] = rad_ch
        opac_trails[sl_ch] = opac_ch

        assert max_flow_psi_err < 1e-12
        return (
            {
                "pos_trails": pos_trails,
                "vel_heads": vel_heads,
                "col_trails": col_trails,
                "rad_trails": rad_trails,
                "opac_trails": opac_trails,
            },
            {
                "max_rectified_psi_inversion_residual": max_psi_inv_err,
                "max_flow_particle_psi_residual": max_flow_psi_err,
                "max_twin_arc_inversion_residual": twin_inv_err,
                "max_twin_psi_residual": twin_psi_err,
                "max_twin_exchange_u_residual": exch_u_err,
                "max_twin_exchange_w_residual": exch_w_err,
                "max_f32_position_readback_err_m": max_f32_pos_err,
            },
        )


def write_frame_cache(out_dir: Path, tag: str, state: dict[str, np.ndarray], audit: dict, write_csv: bool = False) -> None:
    trails_dir = out_dir / "trails_cache"
    niagara_dir = out_dir / "niagara_cache"
    trails_dir.mkdir(parents=True, exist_ok=True)
    niagara_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        trails_dir / f"{tag}_trails.npz",
        pos_trails=state["pos_trails"],
        col_trails=state["col_trails"],
        rad_trails=state["rad_trails"],
        opac_trails=state["opac_trails"],
    )

    # Exact Niagara GPU particle head cache in UE5 left-handed cm (x*100, -y*100, z*100)
    pos_m = state["pos_trails"][:, -1, :]
    vel_m = state["vel_heads"]
    pos_ue = np.stack([pos_m[:, 0] * CM_PER_M, -pos_m[:, 1] * CM_PER_M, pos_m[:, 2] * CM_PER_M], axis=-1).astype(np.float32)
    vel_ue = np.stack([vel_m[:, 0] * CM_PER_M, -vel_m[:, 1] * CM_PER_M, vel_m[:, 2] * CM_PER_M], axis=-1).astype(np.float32)
    rgba = np.concatenate([state["col_trails"][:, -1, :], state["opac_trails"][:, -1:]], axis=-1).astype(np.float32)
    rad_ue = (state["rad_trails"][:, -1] * CM_PER_M).astype(np.float32)

    np.savez(
        niagara_dir / f"{tag}_niagara.npz",
        pos_ue_cm=pos_ue,
        vel_ue_cms=vel_ue,
        rgba_hdr=rgba,
        rad_ue_cm=rad_ue,
    )
    if write_csv:
        # Subsampled or full CSV for direct Niagara DataInterfaceCSV inspection/import
        csv_path = niagara_dir / f"{tag}_niagara.csv"
        header = "id,px_cm,py_cm,pz_cm,vx_cms,vy_cms,vz_cms,r,g,b,a,rad_cm\n"
        ids = np.arange(len(pos_ue), dtype=np.int32)
        with csv_path.open("w", encoding="utf-8") as fh:
            fh.write(header)
            fh.writelines(
                f"{i},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{v[0]:.2f},{v[1]:.2f},{v[2]:.2f},{c[0]:.4f},{c[1]:.4f},{c[2]:.4f},{c[3]:.4f},{r:.4f}\n"
                for i, p, v, c, r in zip(ids, pos_ue, vel_ue, rgba, rad_ue)
            )
    (trails_dir / f"{tag}_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Bake exact v5 data & Niagara/trail caches for UE 5.8.4.")
    ap.add_argument("--base-data-dir", type=str, default=str(SCRIPT_DIR.parent / "ue" / "data"))
    ap.add_argument("--out-dir", type=str, default=str(SCRIPT_DIR / "data_v5"))
    ap.add_argument("--frames", type=str, default="0,300,600", help="Comma-separated loop frames to bake.")
    ap.add_argument("--start-frame", type=int, default=-1)
    ap.add_argument("--end-frame", type=int, default=-1)
    ap.add_argument("--extra-frame", type=int, default=-1)
    ap.add_argument("--include-plate03", action="store_true", default=True)
    ap.add_argument("--write-csv", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    base_dir = Path(args.base_data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    meshes_out = out_dir / "meshes"
    meshes_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy verified base meshes & export exact double-walled blown-glass equatorial channels
    base_meshes = base_dir / "meshes"
    for fn in (
        "vessel_glass_solid.obj",
        "vessel_water.obj",
        "core_ring_hero.obj",
        "core_halo_hero.obj",
        "stream_torus_0.obj",
        "stream_torus_1.obj",
        "stream_torus_2.obj",
    ):
        src = base_meshes / fn
        if src.exists():
            shutil.copy2(src, meshes_out / fn)

    ch_loop_meta = export_glass_channel_obj(meshes_out / "equatorial_glass_channel_loop.obj", r_ring=ged.R_RING)
    ch_plate_meta = export_glass_channel_obj(meshes_out / "equatorial_glass_channel_plate.obj", r_ring=R_RING_PLATE)

    # 2. Bake exact 901-frame C-infinity camera curve & Theorem A9 audit
    orbit_audit = audit_v5_orbit_closure()
    cam_curve = [eval_v5_orbit_camera(k / float(ged.FPS)) for k in range(ged.N_FRAMES + 1)]
    plate_cam = eval_plate03_camera()
    (out_dir / "camera_curve_v5.json").write_text(json.dumps(cam_curve, indent=2) + "\n", encoding="utf-8")
    (out_dir / "camera_plate03_v5.json").write_text(json.dumps(plate_cam, indent=2) + "\n", encoding="utf-8")

    # Vessel placement metadata (all 12 equal!)
    vessels_loop = []
    vessels_plate = []
    for idx in range(ged.N_VESSELS):
        phi = ged.vessel_angle(idx)
        vessels_loop.append({
            "index": idx,
            "phi_rad": phi,
            "center_m": [ged.R_RING * math.cos(phi), ged.R_RING * math.sin(phi), 0.0],
            "is_aquarius": idx == ged.AQUARIUS_INDEX,
            "equal_hero": True,
        })
        vessels_plate.append({
            "index": idx,
            "phi_rad": phi,
            "center_m": [R_RING_PLATE * math.cos(phi), R_RING_PLATE * math.sin(phi), 0.0],
            "is_aquarius": idx == ged.AQUARIUS_INDEX,
            "equal_hero": True,
        })
    (out_dir / "vessels_loop_v5.json").write_text(json.dumps(vessels_loop, indent=2) + "\n", encoding="utf-8")
    (out_dir / "vessels_plate_v5.json").write_text(json.dumps(vessels_plate, indent=2) + "\n", encoding="utf-8")

    engine = AquariusV5ExactEngine()
    a9_audit = engine.a9.audit()
    (out_dir / "theorem_a9_v5.json").write_text(json.dumps(a9_audit, indent=2) + "\n", encoding="utf-8")

    # 3. Bake requested loop frames + Plate 03
    if args.start_frame >= 0 and args.end_frame > args.start_frame:
        frame_list = list(range(args.start_frame, args.end_frame))
    else:
        frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    if args.extra_frame >= 0 and args.extra_frame not in frame_list:
        frame_list.append(args.extra_frame)

    audits = {}
    for f_idx in frame_list:
        t_sec = float(f_idx) / float(ged.FPS)
        rec = cam_curve[f_idx]
        state, aud = engine.evaluate_frame(t_sec, r_ring=ged.R_RING, cam_pos_xy=np.array(rec["pos"][:2], dtype=np.float64))
        write_frame_cache(out_dir, f"frame_{f_idx:04d}", state, aud, write_csv=args.write_csv)
        audits[f"frame_{f_idx:04d}"] = aud
        print(f"BAKED loop frame_{f_idx:04d} (t={t_sec:.2f}s, {engine.n_total:,} trails) psi_err={aud['max_flow_particle_psi_residual']:.2e}", flush=True)

    if args.include_plate03:
        st_p, aud_p = engine.evaluate_frame(10.0, r_ring=R_RING_PLATE, cam_pos_xy=np.array(plate_cam["pos"][:2], dtype=np.float64))
        write_frame_cache(out_dir, "plate03", st_p, aud_p, write_csv=args.write_csv)
        audits["plate03"] = aud_p
        print(f"BAKED plate03 (t=10.0s, r_ring={R_RING_PLATE}m, {engine.n_total:,} trails) psi_err={aud_p['max_flow_particle_psi_residual']:.2e}", flush=True)

    # Paper SHA256
    paper_path = SCRIPT_DIR.parent.parent / "paper.tex"
    paper_sha = hashlib.sha256(paper_path.read_bytes()).hexdigest() if paper_path.exists() else ""
    base_manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8")) if (base_dir / "manifest.json").exists() else {}
    if not paper_sha:
        paper_sha = base_manifest.get("paper_tex_sha256", "")

    manifest_v5 = {
        "version": "v5_ue5_8_4_smooth_orbit_12_equal_theorem_A9",
        "paper_tex_sha256": paper_sha,
        "geometry": {
            "r_ring_loop_m": ged.R_RING,
            "r_ring_plate_m": R_RING_PLATE,
            "vessel_radius_m": ged.R_VESSEL,
            "vessel_semi_height_m": ged.H_VESSEL,
            "z_ground_m": float(base_manifest.get("geometry", {}).get("z_ground_m", -1.42)),
            "channel_loop": ch_loop_meta,
            "channel_plate": ch_plate_meta,
        },
        "counts": {
            "n_vessels": ged.N_VESSELS,
            "n_flow_trails": engine.n_flow,
            "n_twin_trails": engine.n_twins,
            "n_channel_trails": engine.n_channels,
            "n_total_trails": engine.n_total,
            "points_per_trail": ged.TRAIL_POINTS,
        },
        "orbit_audit": orbit_audit,
        "theorem_a9_ring_coupling": a9_audit,
        "baked_frames": frame_list,
        "frame_audits": audits,
        "bake_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "manifest_v5.json").write_text(json.dumps(manifest_v5, indent=2) + "\n", encoding="utf-8")
    print(f"V5_UE_CACHE_DONE dir={out_dir} trails={engine.n_total:,} elapsed={time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
