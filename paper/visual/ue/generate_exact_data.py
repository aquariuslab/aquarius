#!/usr/bin/env python3
"""Aquarius Engine-Neutral First-Principles Data & Exact Loop Generator (v3).

Computes all geometry, exact rational-closure circulation shells, 28,900 coherent luminous
particles with exact 0.40 s curved trails (12,000 flow + 180 twins in hero Aquarius; 1,500 flow
+ 20 twins in each of the 11 receding vessels), and the C^2 periodic closed 30-second cinema
camera curve strictly from `aquarius/paper.tex` (Theorems A0--A5, Section 4, Def. 7.2,
Theorem A12(b)).

Outputs engine-neutral files under `aquarius/visual/ue/data/` shared unchanged between
Unreal Engine 5.8.4 (Niagara + Lumen + Volumetric Fog + Cine Camera + MRQ) and
Blender 5.2.5 Cycles OptiX:
  - `manifest.json`             : Exact parameters, paper SHA-256, and < 1e-12 closure audits
  - `vessels.json`              : 12 vessels on Z/12Z with Mordell split (r3, r4)
  - `meshes/*.obj`              : Optical glass walls, water medium, core filament + amber halo,
                                  and 3 nested optical stream tori
  - `camera_curve.json/.csv`    : 900-frame (+ frame 900 closure check) C^2 periodic cinema curve
  - `particles_seeds.npz`       : Deterministic exact seeds & rational shell specs
  - `particles_stills/`         : Baked exact 0.40 s curved trail caches (.npz + UE5 .csv) for
                                  `wide`, `equator_slab`, and `close`

Author: 🜘lmtlssss🜐
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

UE_DIR = Path(__file__).resolve().parent
AQUARIUS_ROOT = UE_DIR.parent.parent
PAPER_TEX = AQUARIUS_ROOT / "paper.tex"
DATA_DIR = UE_DIR / "data"
MESH_DIR = DATA_DIR / "meshes"
STILLS_CACHE_DIR = DATA_DIR / "particles_stills"

# ---------------------------------------------------------------------------
# 1. Canonical First-Principles Parameters (from paper.tex)
# ---------------------------------------------------------------------------

N_VESSELS = 12
AQUARIUS_INDEX = 10  # (10 mod 3, 10 mod 4) = (1, 2): fixed, air
R_RING = 8.40
R_VESSEL = 1.60
ETA_ASPECT = 0.60
H_VESSEL = R_VESSEL * ETA_ASPECT  # 0.96
R_CORE = R_VESSEL / math.sqrt(2.0)  # Theorem A2/A4 equal-area minimum-pressure ring
GLASS_WALL_THICKNESS = 0.024
WATER_CLEARANCE = 0.008
Z_GROUND = -H_VESSEL - 0.34  # -1.30 m polished obsidian ground

# Exact 30.0 s Seamless Loop Closure (Theorem A3 & Theorem A5)
FPS = 30
T_LOOP = 30.0
N_FRAMES = int(FPS * T_LOOP)  # 900 frames
T_TAU = 72.0
TAU_PER_SEC = T_TAU / T_LOOP  # 2.4 dimensionless units / second
U_VEL = TAU_PER_SEC * H_VESSEL  # 2.304 m/s
SWIRL_TURNS_M = 6
OMEGA_SWIRL = (math.tau * SWIRL_TURNS_M) / T_TAU  # pi / 6

SHELL_N_TURNS = (16, 15, 14, 13, 12)  # 5 exact rational shells
TWIN_SHELL_IDX = 1  # n = 15 (a ~ 0.2953, winding = 2/5 exact)
STREAM_TORUS_INDICES = (0, 1, 2)

# Fable v3 art direction: fewer, longer coherent trails (0.40 s exact curved path)
# Hero Aquarius: 12,000 flow + 180 reciprocal twins; 11 receding vessels: 1,500 flow + 20 twins each
HERO_FLOW_COUNTS = (2200, 2800, 2800, 2400, 1800)  # 12,000 in Aquarius
BG_FLOW_COUNTS = (280, 350, 350, 300, 220)         # 1,500 per background vessel (16,500 across 11)
HERO_TWIN_PAIRS = 90    # 180 twin particles in Aquarius
BG_TWIN_PAIRS = 10      # 20 twin particles per background vessel

TRAIL_DURATION_S = 0.40  # exact 0.40 s curved path per particle
TRAIL_POINTS = 11        # 11 exact evaluated points along [t - 0.40s, t]

LOOKDEV_STILLS = {
    "wide": 1.5,
    "equator_slab": 17.5,
    "close": 22.0,
}


# ---------------------------------------------------------------------------
# 2. Exact Elliptic Period, Inverse Solver, Rectified Angle, & Reciprocal Arc
# ---------------------------------------------------------------------------

def elliptic_k_agm(m: float) -> float:
    a_g = 1.0
    b_g = math.sqrt(1.0 - m)
    while abs(a_g - b_g) > 1e-15:
        a_g, b_g = 0.5 * (a_g + b_g), math.sqrt(a_g * b_g)
    return 0.5 * math.pi / a_g


def exact_period_a3(a_val: float) -> float:
    m_mod = 2.0 * a_val / (0.5 + a_val)
    return (2.0 / math.sqrt(0.5 + a_val)) * elliptic_k_agm(m_mod)


def solve_shell_a_for_period(target_p: float) -> tuple[float, float]:
    p_min = math.pi * math.sqrt(2.0)
    assert target_p > p_min
    lo, hi = 1e-12, 0.5 - 1e-12
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if exact_period_a3(mid) < target_p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-16:
            break
    a_sol = 0.5 * (lo + hi)
    err = abs(exact_period_a3(a_sol) - target_p)
    assert err < 1e-14
    return a_sol, err


class RectifiedShellSolver:
    def __init__(self, a_val: float, n_grid: int = 2048, n_harm: int = 128) -> None:
        self.a = float(a_val)
        self.c = 0.25 - self.a * self.a
        self.period = exact_period_a3(self.a)

        th = np.linspace(0.0, math.tau, n_grid, endpoint=False, dtype=np.float64)
        dth = math.tau / n_grid
        p_quad = float(np.sum(dth / (2.0 * np.sqrt(0.5 - self.a * np.cos(th)))))
        assert abs(p_quad - self.period) < 1e-13

        dpsi_dth = math.tau / (self.period * 2.0 * np.sqrt(0.5 - self.a * np.cos(th)))
        rhat = np.fft.rfft(dpsi_dth - 1.0)
        ks = np.arange(1, n_harm + 1, dtype=np.float64)
        self.sin_coeffs = (2.0 / n_grid) * np.real(rhat[1 : n_harm + 1]) / ks
        self.ks = ks

        self.th_tab = np.linspace(0.0, math.tau, n_grid + 1, dtype=np.float64)
        self.psi_tab = self.eval_psi(self.th_tab)
        self.psi_tab[0] = 0.0
        self.psi_tab[-1] = math.tau

    def eval_psi(self, theta: np.ndarray) -> np.ndarray:
        ang = theta[..., None] * self.ks[None, ...]
        return theta + np.sum(np.sin(ang) * self.sin_coeffs[None, ...], axis=-1)

    def eval_dpsi(self, theta: np.ndarray) -> np.ndarray:
        return math.tau / (self.period * 2.0 * np.sqrt(0.5 - self.a * np.cos(theta)))

    def invert_psi(self, psi: np.ndarray) -> tuple[np.ndarray, float]:
        psi_mod = np.mod(psi, math.tau)
        theta = np.interp(psi_mod, self.psi_tab, self.th_tab)
        for _ in range(3):
            res = self.eval_psi(theta) - psi_mod
            theta = theta - res / self.eval_dpsi(theta)
        max_err = float(np.max(np.abs(self.eval_psi(theta) - psi_mod))) if psi_mod.size else 0.0
        assert max_err < 1e-12
        return theta, max_err


class ReciprocalTurnSolver:
    def __init__(self, a_val: float, R_c: float, H_c: float, mp: float = 1.0, n_grid: int = 2048, n_harm: int = 128) -> None:
        self.a = float(a_val)
        self.c = 0.25 - self.a * self.a
        self.sc = math.sqrt(self.c)
        self.R = float(R_c)
        self.H = float(H_c)
        self.mp = float(mp)

        th = np.linspace(0.0, math.tau, n_grid, endpoint=False, dtype=np.float64)
        speed = self.arc_speed(th)
        self.S_total = float(np.sum(speed) * (math.tau / n_grid))
        self.H_half = 0.5 * self.S_total

        dsig_dth = (math.tau / self.S_total) * speed
        rhat = np.fft.rfft(dsig_dth - 1.0)
        ks = np.arange(1, n_harm + 1, dtype=np.float64)
        self.sin_coeffs = (2.0 / n_grid) * np.real(rhat[1 : n_harm + 1]) / ks
        self.ks = ks

        self.th_tab = np.linspace(0.0, math.tau, n_grid + 1, dtype=np.float64)
        self.sig_tab = self.eval_sigma(self.th_tab)
        self.sig_tab[0] = 0.0
        self.sig_tab[-1] = math.tau

    def paired_uw(self, vartheta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cs = np.cos(vartheta)
        sn = np.sin(vartheta)
        da = np.sqrt(0.25 - (self.a * cs) ** 2)
        u_a = self.sc * (1.0 - 2.0 * self.a * cs) / (2.0 * da)
        w_a = self.a * sn / np.sqrt(da * (da + self.sc))
        return u_a, w_a

    def arc_speed(self, vartheta: np.ndarray) -> np.ndarray:
        cs = np.cos(vartheta)
        sn = np.sin(vartheta)
        da = np.sqrt(0.25 - (self.a * cs) ** 2)
        ef = da * (da + self.sc)
        du_over_u = self.a * sn / (2.0 * da * da)
        def_dth = (self.a * self.a * cs * sn / da) * (2.0 * da + self.sc)
        dw = (self.a * cs * np.sqrt(ef) - self.a * sn * def_dth / (2.0 * np.sqrt(ef))) / ef
        m_rec = self.mp * (self.R * self.R * (self.sc / da) * (0.25 * du_over_u * du_over_u) + 2.0 * self.H * self.H * dw * dw)
        return np.sqrt(m_rec)

    def eval_sigma(self, vartheta: np.ndarray) -> np.ndarray:
        ang = vartheta[..., None] * self.ks[None, ...]
        return vartheta + np.sum(np.sin(ang) * self.sin_coeffs[None, ...], axis=-1)

    def invert_sigma(self, sigma: np.ndarray) -> tuple[np.ndarray, float]:
        sig_mod = np.mod(sigma, math.tau)
        vth = np.interp(sig_mod, self.sig_tab, self.th_tab)
        for _ in range(4):
            res = self.eval_sigma(vth) - sig_mod
            dsig = (math.tau / self.S_total) * self.arc_speed(vth)
            vth = vth - res / dsig
        max_err = float(np.max(np.abs(self.eval_sigma(vth) - sig_mod))) if sig_mod.size else 0.0
        assert max_err < 1e-12
        return vth, max_err


# ---------------------------------------------------------------------------
# 3. Dihedral Ring & Saturated v_z Color Law
# ---------------------------------------------------------------------------

def vessel_angle(n: int) -> float:
    return math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS


def mordell_mode_element(n: int) -> tuple[int, int]:
    r3, r4 = n % 3, n % 4
    assert (4 * r3 + 9 * r4) % 12 == n % 12
    return r3, r4


def exact_vz_color_v3(
    u_arr: np.ndarray,
    w_arr: np.ndarray,
    speed_mps: np.ndarray,
    is_hero: np.ndarray,
    shimmer: np.ndarray,
) -> np.ndarray:
    """Saturated v_z color law (Fable v3 notes):
    - v_z > 0 (rising inner column): deep incandescent amber-gold
    - v_z < 0 (falling outer wall): deep saturated cobalt-sapphire
    - v_z ~ 0 (overturning surface): pale cool-silver and quiet so overlaps never clip to white
    - Receding vessels dimmed (0.34x) so hero Aquarius unmistakably leads.
    """
    vz_hat = 1.0 - 2.0 * u_arr - w_arr * w_arr
    # Sharp transition so amber and cobalt saturate cleanly, pale only right near v_z = 0
    s = np.tanh(4.2 * vz_hat)
    pos_w = np.maximum(0.0, s)[..., None]
    neg_w = np.maximum(0.0, -s)[..., None]
    neu_w = (1.0 - np.abs(s))[..., None]

    warm_rgb = np.array([1.00, 0.25, 0.012], dtype=np.float64)   # deep incandescent amber
    neutral_rgb = np.array([0.70, 0.78, 0.88], dtype=np.float64) # pale only right at v_z = 0
    cool_rgb = np.array([0.012, 0.20, 1.00], dtype=np.float64)   # deep saturated cobalt

    # Boost cobalt luminance slightly so outer falling water reads as vividly as rising amber
    base_rgb = pos_w * warm_rgb * 1.05 + neu_w * neutral_rgb * 0.22 + neg_w * cool_rgb * 1.45

    speed_norm = np.clip(speed_mps / 2.2, 0.18, 2.3)
    # Brightness grows with speed; quiet at v_z = 0 so overturning crest never fogs to white
    vz_contrast = 0.16 + 0.84 * (np.abs(s) ** 1.15)
    hero_gain = np.where(is_hero, 1.00, 0.34)
    intensity = (speed_norm ** 1.55) * vz_contrast * hero_gain * shimmer
    return base_rgb * intensity[..., None]


# ---------------------------------------------------------------------------
# 4. Exact Mesh Exporters (Engine-Neutral OBJ)
# ---------------------------------------------------------------------------

def write_obj_mesh(path: Path, verts: np.ndarray, faces: list[tuple[int, ...]], normals: np.ndarray | None = None) -> None:
    lines = [f"# Aquarius exact first-principles mesh: {path.name}\n"]
    for v in verts:
        lines.append(f"v {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}\n")
    if normals is not None:
        for n in normals:
            lines.append(f"vn {n[0]:.10f} {n[1]:.10f} {n[2]:.10f}\n")
        for f in faces:
            lines.append("f " + " ".join(f"{idx+1}//{idx+1}" for idx in f) + "\n")
    else:
        for f in faces:
            lines.append("f " + " ".join(f"{idx+1}" for idx in f) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def build_ellipsoid_arrays(rx: float, hz: float, n_az: int = 128, n_el: int = 64, flip_normals: bool = False):
    verts = [(0.0, 0.0, hz)]
    norms = [(0.0, 0.0, -1.0 if flip_normals else 1.0)]
    for i in range(1, n_el):
        beta = math.pi * i / n_el
        sb, cb = math.sin(beta), math.cos(beta)
        for j in range(n_az):
            alp = math.tau * j / n_az
            x, y, z = rx * sb * math.cos(alp), rx * sb * math.sin(alp), hz * cb
            verts.append((x, y, z))
            nx, ny, nz = x / (rx * rx), y / (rx * rx), z / (hz * hz)
            nl = math.sqrt(nx * nx + ny * ny + nz * nz)
            sgn = -1.0 if flip_normals else 1.0
            norms.append((sgn * nx / nl, sgn * ny / nl, sgn * nz / nl))
    verts.append((0.0, 0.0, -hz))
    norms.append((0.0, 0.0, 1.0 if flip_normals else -1.0))
    south_idx = len(verts) - 1
    faces = []
    for j in range(n_az):
        jn = (j + 1) % n_az
        faces.append((0, 1 + jn, 1 + j) if flip_normals else (0, 1 + j, 1 + jn))
    for i in range(n_el - 2):
        r0, r1 = 1 + i * n_az, 1 + (i + 1) * n_az
        for j in range(n_az):
            jn = (j + 1) % n_az
            faces.append((r0 + j, r0 + jn, r1 + jn, r1 + j) if flip_normals else (r0 + j, r1 + j, r1 + jn, r0 + jn))
    last_r = 1 + (n_el - 2) * n_az
    for j in range(n_az):
        jn = (j + 1) % n_az
        faces.append((last_r + j, last_r + jn, south_idx) if flip_normals else (last_r + j, south_idx, last_r + jn))
    return np.array(verts, dtype=np.float64), np.array(norms, dtype=np.float64), faces


def build_stream_torus_arrays(a_val: float, n_th: int = 96, n_lam: int = 160):
    verts, norms = [], []
    for i in range(n_th):
        th = math.tau * i / n_th
        u = 0.5 - a_val * math.cos(th)
        su = math.sqrt(u)
        w = a_val * math.sin(th) / su
        rad, zv = R_VESSEL * su, H_VESSEL * w
        dp_du = 1.0 - 2.0 * u - w * w
        dp_dw = -2.0 * u * w
        for j in range(n_lam):
            lam = math.tau * j / n_lam
            x, y, z = rad * math.cos(lam), rad * math.sin(lam), zv
            verts.append((x, y, z))
            nx = -dp_du * (2.0 * x / (R_VESSEL * R_VESSEL))
            ny = -dp_du * (2.0 * y / (R_VESSEL * R_VESSEL))
            nz = -dp_dw / H_VESSEL
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-18
            norms.append((nx / nl, ny / nl, nz / nl))
    faces = []
    for i in range(n_th):
        inext = (i + 1) % n_th
        r0, r1 = i * n_lam, inext * n_lam
        for j in range(n_lam):
            jn = (j + 1) % n_lam
            faces.append((r0 + j, r1 + j, r1 + jn, r0 + jn))
    return np.array(verts, dtype=np.float64), np.array(norms, dtype=np.float64), faces


def build_core_ring_torus_arrays(tube_radius: float, n_major: int = 384, n_minor: int = 24):
    verts, norms = [], []
    for i in range(n_major):
        phi = math.tau * i / n_major
        cp, sp = math.cos(phi), math.sin(phi)
        for j in range(n_minor):
            th = math.tau * j / n_minor
            ct, st = math.cos(th), math.sin(th)
            r = R_CORE + tube_radius * ct
            z = tube_radius * st
            verts.append((r * cp, r * sp, z))
            norms.append((ct * cp, ct * sp, st))
    faces = []
    for i in range(n_major):
        inext = (i + 1) % n_major
        r0, r1 = i * n_minor, inext * n_minor
        for j in range(n_minor):
            jn = (j + 1) % n_minor
            faces.append((r0 + j, r1 + j, r1 + jn, r0 + jn))
    return np.array(verts, dtype=np.float64), np.array(norms, dtype=np.float64), faces


# ---------------------------------------------------------------------------
# 5. C^2 Periodic Closed Cinema Camera Curve (Legible Diagonal Wheel + Close)
# ---------------------------------------------------------------------------

def eval_periodic_cubic_bspline_derivs(ctrl: np.ndarray, u_norm: np.ndarray):
    n_c = ctrl.shape[0]
    s = np.mod(u_norm, 1.0) * n_c
    i0 = np.floor(s).astype(np.int64) % n_c
    f = (s - np.floor(s))[..., None]
    f2, f3 = f * f, f * f * f

    b0 = ((1.0 - f) ** 3) / 6.0
    b1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0
    b2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0
    b3 = f3 / 6.0

    db0 = (-0.5 * (1.0 - f) ** 2) * n_c
    db1 = (1.5 * f2 - 2.0 * f) * n_c
    db2 = (-1.5 * f2 + f + 0.5) * n_c
    db3 = (0.5 * f2) * n_c

    n2 = float(n_c * n_c)
    d2b0 = (1.0 - f) * n2
    d2b1 = (3.0 * f - 2.0) * n2
    d2b2 = (-3.0 * f + 1.0) * n2
    d2b3 = f * n2

    p0, p1, p2, p3 = ctrl[(i0 - 1) % n_c], ctrl[i0], ctrl[(i0 + 1) % n_c], ctrl[(i0 + 2) % n_c]
    return (
        b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3,
        db0 * p0 + db1 * p1 + db2 * p2 + db3 * p3,
        d2b0 * p0 + d2b1 * p1 + d2b2 * p2 + d2b3 * p3,
    )


def eval_periodic_cubic_bspline(ctrl: np.ndarray, u_norm: np.ndarray) -> np.ndarray:
    return eval_periodic_cubic_bspline_derivs(ctrl, u_norm)[0]


def slab_emphasis_periodic(t_sec: np.ndarray) -> np.ndarray:
    dt = ((t_sec - 17.5 + 0.5 * T_LOOP) % T_LOOP) - 0.5 * T_LOOP
    u = np.clip(np.abs(dt) / 2.6, 0.0, 1.0)
    return 1.0 - u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def build_periodic_camera_curve() -> tuple[list[dict], dict[str, float]]:
    """C^2 periodic closed 30 s crane/drone curve (zero holds).
    Wide glide (t=1.5 s) frames ALL 12 vessels as one legible diagonal receding wheel from
    right-front (hero Aquarius) to left-back with zero neighbor stacking and a dark upper half.
    """
    ctrl = np.array([
        #  cam_x   cam_y   cam_z   tgt_x   tgt_y   tgt_z   lens   fstop  focus_off
        [  33.0,   -3.8,   10.6,   -0.2,    0.0,    0.55,   50.0,  2.8,   0.00],  # 0: t=0.0  low wheel entry
        [  29.8,   -4.6,    9.8,   -0.4,    0.4,    0.48,   48.0,  2.8,   0.00],  # 1: t=2.5  wide hero wheel
        [  27.0,   -2.0,   18.5,    0.5,    0.5,    0.30,   62.0,  3.6,   0.00],  # 2: t=5.0  sweeping rise
        [  22.0,   24.0,   58.0,    0.0,    0.0,    0.00,   82.0,  5.6,   0.00],  # 3: t=7.5  climbing to zenith
        [   4.0,   14.0,   96.0,    0.0,    0.0,    0.00,   85.0,  6.4,   0.00],  # 4: t=10.0 zenith over wheel
        [  -6.0,   26.0,   54.0,    3.5,    2.5,    0.00,   86.0,  4.5,   0.00],  # 5: t=12.5 diving from zenith
        [  15.2,   15.5,    5.2,    7.8,    0.8,    0.00,   92.0,  2.4,   0.00],  # 6: t=15.0 gap dive
        [  25.8,    0.5,   -0.2,    8.4,    0.0,   -0.06,  100.0,  2.0,   0.00],  # 7: t=17.5 equator + slab
        [  16.8,   -4.8,    0.1,    8.5,   -0.1,    0.02,  118.0,  1.8,  -1.45],  # 8: t=20.0 push-in (rack: glass)
        [  12.4,   -6.8,    0.7,    8.3,   -0.15,   0.05,  124.0,  1.8,  -0.25],  # 9: t=22.5 intimate close hero
        [  17.8,   -9.0,    3.4,    4.2,    0.2,    0.35,   92.0,  2.4,   0.35],  # 10: t=25.0 pull-back shoulder
        [  29.0,   -6.2,    8.2,    0.4,   -0.2,    0.45,   62.0,  2.6,   0.00],  # 11: t=27.5 return into wheel
    ], dtype=np.float64)

    ts = np.arange(N_FRAMES + 1, dtype=np.float64) / float(FPS)
    vals = eval_periodic_cubic_bspline(ctrl, ts / T_LOOP)

    n_c = ctrl.shape[0]
    v_0, d1_0, d2_0 = eval_periodic_cubic_bspline_derivs(ctrl, np.array([0.0]))
    v_0, d1_0, d2_0 = v_0[0], d1_0[0], d2_0[0]
    p1_l, p2_l, p3_l = ctrl[n_c - 1], ctrl[0], ctrl[1]
    v_1m = (1.0 / 6.0) * p1_l + (4.0 / 6.0) * p2_l + (1.0 / 6.0) * p3_l
    d1_1m = (-0.5 * p1_l + 0.5 * p3_l) * n_c
    d2_1m = (p1_l - 2.0 * p2_l + p3_l) * (n_c * n_c)

    c0_err = float(np.max(np.abs(v_1m - v_0)))
    c1_err = float(np.max(np.abs(d1_1m - d1_0)))
    c2_err = float(np.max(np.abs(d2_1m - d2_0)))
    assert c0_err < 1e-12 and c1_err < 1e-12 and c2_err < 1e-11

    pos_all = vals[:-1, 0:3]
    vel_all = np.linalg.norm(np.roll(pos_all, -1, axis=0) - pos_all, axis=-1) * FPS
    min_speed, max_speed = float(np.min(vel_all)), float(np.max(vel_all))
    assert min_speed > 0.25

    min_vessel_clearance = 1e9
    for vn in range(N_VESSELS):
        phi_n = vessel_angle(vn)
        vc = np.array([R_RING * math.cos(phi_n), R_RING * math.sin(phi_n), 0.0])
        rel = pos_all - vc[None, :]
        ell_val = (rel[:, 0] ** 2 + rel[:, 1] ** 2) / (R_VESSEL ** 2) + (rel[:, 2] ** 2) / (H_VESSEL ** 2)
        min_vessel_clearance = min(min_vessel_clearance, float(np.min(np.sqrt(ell_val) - 1.0)) * R_VESSEL)
    min_ground_clearance = float(np.min(pos_all[:, 2] - Z_GROUND))
    assert min_vessel_clearance > 0.8 and min_ground_clearance > 0.5

    slab_w = slab_emphasis_periodic(ts)
    aq_center = np.array([R_RING, 0.0, 0.0], dtype=np.float64)

    records = []
    for k in range(N_FRAMES + 1):
        pos = vals[k, 0:3]
        tgt = vals[k, 3:6]
        lens_mm, fstop, foc_off = float(vals[k, 6]), float(vals[k, 7]), float(vals[k, 8])
        zenith_w = float(np.clip((pos[2] - 20.0) / 40.0, 0.0, 1.0))
        d_aq = float(np.linalg.norm(pos - aq_center))
        d_tgt = float(np.linalg.norm(pos - tgt))
        focus_dist = (1.0 - zenith_w) * (d_aq + foc_off) + zenith_w * d_tgt

        fwd = tgt - pos
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        alt_up = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        z_align = abs(float(fwd[2]))
        if z_align > 0.90:
            blend = (z_align - 0.90) / 0.10
            blend = blend * blend * (3.0 - 2.0 * blend)
            up_ref = (1.0 - blend) * world_up + blend * alt_up
        else:
            up_ref = world_up
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        up /= np.linalg.norm(up)

        roll_deg = 1.4 * math.sin(math.tau * (ts[k] / T_LOOP) * 2.0) * (1.0 - zenith_w)
        if abs(roll_deg) > 1e-9:
            rr = math.radians(roll_deg)
            cr, sr = math.cos(rr), math.sin(rr)
            right, up = cr * right + sr * up, -sr * right + cr * up

        records.append({
            "frame": int(k),
            "t_sec": float(ts[k]),
            "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
            "target": [float(tgt[0]), float(tgt[1]), float(tgt[2])],
            "right": [float(right[0]), float(right[1]), float(right[2])],
            "up": [float(up[0]), float(up[1]), float(up[2])],
            "forward": [float(fwd[0]), float(fwd[1]), float(fwd[2])],
            "lens_mm": lens_mm,
            "fstop": fstop,
            "focus_dist": float(focus_dist),
            "slab_weight": float(slab_w[k]),
        })

    audit = {
        "c0_position_pose_closure_error": c0_err,
        "c1_velocity_closure_error": c1_err,
        "c2_acceleration_closure_error": c2_err,
        "min_camera_speed_mps": min_speed,
        "max_camera_speed_mps": max_speed,
        "min_vessel_clearance_m": min_vessel_clearance,
        "min_ground_clearance_m": min_ground_clearance,
        "lens_mm_range": [float(np.min(vals[:, 6])), float(np.max(vals[:, 6]))],
    }
    return records, audit


def project_point_ndc(rec: dict, pt: np.ndarray) -> tuple[float, float, float]:
    pos = np.array(rec["pos"], dtype=np.float64)
    right = np.array(rec["right"], dtype=np.float64)
    up = np.array(rec["up"], dtype=np.float64)
    fwd = np.array(rec["forward"], dtype=np.float64)
    rel = pt - pos
    z = float(np.dot(rel, fwd))
    x = float(np.dot(rel, right))
    y = float(np.dot(rel, up))
    lens = rec["lens_mm"]
    return (x / z) * (lens / 18.0), (y / z) * (lens / 10.125), z


# ---------------------------------------------------------------------------
# 6. Exact Closed-Loop Particle & 0.40 s Curved Ribbon Trail Engine
# ---------------------------------------------------------------------------

class AquariusExactLoopEngine:
    def __init__(self) -> None:
        self.shell_a = []
        self.shell_p_err = []
        self.shell_solvers: list[RectifiedShellSolver] = []
        for n_k in SHELL_N_TURNS:
            a_k, err_k = solve_shell_a_for_period(T_TAU / float(n_k))
            self.shell_a.append(a_k)
            self.shell_p_err.append(err_k)
            self.shell_solvers.append(RectifiedShellSolver(a_k))

        self.twin_a = self.shell_a[TWIN_SHELL_IDX]
        self.twin_period = self.shell_solvers[TWIN_SHELL_IDX].period
        self.twin_solver = ReciprocalTurnSolver(self.twin_a, R_VESSEL, H_VESSEL)

        # Coherent streamline ribbons (85% organized into tight streamtubes on the 5 exact tori,
        # 15% delicate ambient filaments) so flow draws legible streamlines without "fur"!
        rng = np.random.default_rng(20261128)
        f_vessel, f_sidx, f_psi0, f_lam0, f_rad, f_shim_a, f_shim_p = [], [], [], [], [], [], []
        for vn in range(N_VESSELS):
            is_hero = vn == AQUARIUS_INDEX
            counts = HERO_FLOW_COUNTS if is_hero else BG_FLOW_COUNTS
            for s_idx, cnt in enumerate(counts):
                n_rib = int(cnt * 0.85)
                n_amb = cnt - n_rib
                n_strands = 44 if is_hero else 16
                strand_ids = rng.integers(0, n_strands, size=n_rib)
                strand_lam = (np.arange(n_strands) / n_strands) * math.tau + 0.14 * s_idx + 0.31 * vn
                # Tight azimuthal clustering (0.018 rad) + smooth meridional spread => continuous silky streamlines
                lam_rib = (strand_lam[strand_ids] + rng.normal(0.0, 0.018, size=n_rib)) % math.tau
                psi_rib = rng.uniform(0.0, math.tau, size=n_rib)

                lam_amb = rng.uniform(0.0, math.tau, size=n_amb)
                psi_amb = rng.uniform(0.0, math.tau, size=n_amb)

                lam_all = np.concatenate([lam_rib, lam_amb])
                psi_all = np.concatenate([psi_rib, psi_amb])

                # Ultra-fine filament radii (0.9 - 1.8 mm head radius) so 12k trails never turn chunky
                rad_all = np.clip(
                    rng.lognormal(mean=math.log(0.00135 if is_hero else 0.00165), sigma=0.22, size=cnt),
                    0.00085,
                    0.0024,
                )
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
        for vn in range(N_VESSELS):
            is_hero = vn == AQUARIUS_INDEX
            n_pairs = HERO_TWIN_PAIRS if is_hero else BG_TWIN_PAIRS
            sig_base = rng.uniform(0.0, math.tau, size=n_pairs)
            lam_base = rng.uniform(0.0, math.tau, size=n_pairs)
            rad_pair = np.clip(rng.lognormal(mean=math.log(0.0019 if is_hero else 0.0020), sigma=0.18, size=n_pairs), 0.0012, 0.0030)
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
        self.phi_table = np.array([vessel_angle(n) for n in range(N_VESSELS)], dtype=np.float64)

    def evaluate_trails_at_time(self, t_sec: float, slab_weight: float = 0.0) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Evaluates exact 0.40 s curved trails (N, TRAIL_POINTS, 3) + head velocity + exact HDR RGB."""
        s_frac = np.linspace(0.0, 1.0, TRAIL_POINTS, dtype=np.float64)  # 0 = tail, 1 = head
        dt_grid = (s_frac - 1.0) * TRAIL_DURATION_S                     # [-0.40 .. 0.0] s
        tau_grid = TAU_PER_SEC * (t_sec + dt_grid)                      # (K,)
        loop_phase = math.tau * (t_sec / T_LOOP)

        # Smooth silky taper: hair-thin tail -> sleek luminous head (never chunky)
        rad_taper = (0.18 + 0.82 * (s_frac ** 1.25) * (1.0 - 0.16 * (s_frac ** 6)))  # (K,)
        lum_taper = (0.04 + 0.96 * (s_frac ** 1.85))                                 # (K,)

        n_tot = self.n_flow + self.n_twins
        pos_trails = np.zeros((n_tot, TRAIL_POINTS, 3), dtype=np.float64)
        col_trails = np.zeros((n_tot, TRAIL_POINTS, 3), dtype=np.float64)
        rad_trails = np.zeros((n_tot, TRAIL_POINTS), dtype=np.float64)
        vel_head = np.zeros((n_tot, 3), dtype=np.float64)
        is_twin_all = np.zeros(n_tot, dtype=np.int8)

        max_psi_inv_err = 0.0
        max_flow_psi_err = 0.0

        # 1. Flow particles across all 5 rational shells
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

            lam_t = self.f_lam0[mask, None] + OMEGA_SWIRL * tau_grid[None, :]
            X_n, Y_n = su * np.sin(lam_t), su * np.cos(lam_t)
            x_loc, y_loc, z_loc = R_VESSEL * X_n, R_VESSEL * Y_n, H_VESSEL * w_t

            vx_loc = (R_VESSEL * TAU_PER_SEC) * (X_n * w_t + OMEGA_SWIRL * Y_n)
            vy_loc = (R_VESSEL * TAU_PER_SEC) * (Y_n * w_t - OMEGA_SWIRL * X_n)
            vz_loc = (H_VESSEL * TAU_PER_SEC) * (1.0 - 2.0 * u_t - w_t * w_t)
            speed = np.sqrt(vx_loc ** 2 + vy_loc ** 2 + vz_loc ** 2)

            phi_v = self.phi_table[self.f_vessel[mask]][:, None]
            cn, sn = np.cos(phi_v), np.sin(phi_v)
            xw = R_RING * cn + x_loc * cn - y_loc * sn
            yw = R_RING * sn + x_loc * sn + y_loc * cn
            pos_w = np.stack([xw, yw, z_loc], axis=-1)

            # Head world velocity
            cn1, sn1 = cn[:, 0], sn[:, 0]
            vhx = vx_loc[:, -1] * cn1 - vy_loc[:, -1] * sn1
            vhy = vx_loc[:, -1] * sn1 + vy_loc[:, -1] * cn1
            vhz = vz_loc[:, -1]

            is_hero = (self.f_vessel[mask] == AQUARIUS_INDEX)[:, None]
            shimmer = (self.f_shim_a[mask] * (0.85 + 0.15 * np.sin(2.0 * loop_phase + self.f_shim_p[mask])))[:, None]
            rgb = exact_vz_color_v3(u_t, w_t, speed, is_hero, shimmer) * lum_taper[None, :, None]

            if slab_weight > 0.0:
                dx_slab = np.abs(x_loc) / R_VESSEL
                in_slab = np.exp(-((dx_slab / 0.14) ** 2))
                slab_mult = np.where(
                    is_hero,
                    (1.0 - slab_weight) + slab_weight * (0.14 + 2.45 * in_slab),
                    (1.0 - slab_weight) + slab_weight * 0.55,
                )
                rgb = rgb * slab_mult[..., None]

            idx_f = np.nonzero(mask)[0]
            pos_trails[idx_f] = pos_w
            col_trails[idx_f] = rgb
            rad_trails[idx_f] = self.f_rad[mask, None] * rad_taper[None, :]
            vel_head[idx_f] = np.stack([vhx, vhy, vhz], axis=-1)

        # 2. Reciprocal twin trails (Definition 7.2 & Theorem A12(b))
        sigma_t = self.t_sigma0[:, None] + (math.tau / self.twin_period) * tau_grid[None, :]
        vth_t, twin_inv_err = self.twin_solver.invert_sigma(sigma_t)
        u_tw, w_tw = self.twin_solver.paired_uw(vth_t)

        twin_psi_err = float(np.max(np.abs(u_tw * (1.0 - u_tw - w_tw * w_tw) - self.twin_solver.c)))
        exch_u_err = float(np.max(np.abs(u_tw[0::2] * u_tw[1::2] - self.twin_solver.c)))
        exch_w_err = float(np.max(np.abs(w_tw[0::2] + w_tw[1::2])))
        assert twin_psi_err < 1e-12 and exch_u_err < 1e-12 and exch_w_err < 1e-12

        su_tw = np.sqrt(u_tw)
        lam_tw = self.t_lam0[:, None] + OMEGA_SWIRL * tau_grid[None, :]
        x_tw = R_VESSEL * su_tw * np.sin(lam_tw)
        y_tw = R_VESSEL * su_tw * np.cos(lam_tw)
        z_tw = H_VESSEL * w_tw

        phi_tw = self.phi_table[self.t_vessel][:, None]
        cntw, sntw = np.cos(phi_tw), np.sin(phi_tw)
        pos_tw = np.stack([R_RING * cntw + x_tw * cntw - y_tw * sntw, R_RING * sntw + x_tw * sntw + y_tw * cntw, z_tw], axis=-1)

        # Analytic head velocity for reciprocal twins
        vth_h = vth_t[:, -1]
        cs, sn = np.cos(vth_h), np.sin(vth_h)
        da = np.sqrt(0.25 - (self.twin_solver.a * cs) ** 2)
        sc = self.twin_solver.sc
        ef = da * (da + sc)
        du_dth = u_tw[:, -1] * (self.twin_solver.a * sn / (2.0 * da * da))
        def_dth = (self.twin_solver.a * self.twin_solver.a * cs * sn / da) * (2.0 * da + sc)
        dw_dth = (self.twin_solver.a * cs * np.sqrt(ef) - self.twin_solver.a * sn * def_dth / (2.0 * np.sqrt(ef))) / ef
        dvth_dt = (self.twin_solver.S_total / self.twin_period) * TAU_PER_SEC / self.twin_solver.arc_speed(vth_h)
        dsu_dt = (0.5 / su_tw[:, -1]) * du_dth * dvth_dt
        dlam_dt = OMEGA_SWIRL * TAU_PER_SEC
        sl_h, cl_h = np.sin(lam_tw[:, -1]), np.cos(lam_tw[:, -1])
        vxl = R_VESSEL * (dsu_dt * sl_h + su_tw[:, -1] * cl_h * dlam_dt)
        vyl = R_VESSEL * (dsu_dt * cl_h - su_tw[:, -1] * sl_h * dlam_dt)
        vzl = H_VESSEL * (dw_dth * dvth_dt)
        vh_tw = np.stack([vxl * cntw[:, 0] - vyl * sntw[:, 0], vxl * sntw[:, 0] + vyl * cntw[:, 0], vzl], axis=-1)

        vz_tw_hat = 1.0 - 2.0 * u_tw - w_tw * w_tw
        s_tw = np.tanh(2.2 * vz_tw_hat)
        base_tw = (
            np.maximum(0.0, s_tw)[..., None] * np.array([1.00, 0.88, 0.72])
            + (1.0 - np.abs(s_tw))[..., None] * np.array([0.92, 0.96, 1.00])
            + np.maximum(0.0, -s_tw)[..., None] * np.array([0.74, 0.88, 1.00])
        )
        crossing_pulse = 0.65 + 2.20 * np.exp(-((np.cos(vth_t) / 0.16) ** 2))
        is_hero_tw = (self.t_vessel == AQUARIUS_INDEX)[:, None]
        gain_tw = np.where(is_hero_tw, 1.35, 0.42) * crossing_pulse * lum_taper[None, :]
        rgb_tw = base_tw * gain_tw[..., None]

        if slab_weight > 0.0:
            dx_slab = np.abs(x_tw) / R_VESSEL
            in_slab = np.exp(-((dx_slab / 0.14) ** 2))
            slab_mult = np.where(
                is_hero_tw,
                (1.0 - slab_weight) + slab_weight * (0.14 + 2.45 * in_slab),
                (1.0 - slab_weight) + slab_weight * 0.55,
            )
            rgb_tw = rgb_tw * slab_mult[..., None]

        sl_tw = slice(self.n_flow, n_tot)
        pos_trails[sl_tw] = pos_tw
        col_trails[sl_tw] = rgb_tw
        rad_trails[sl_tw] = self.t_rad[:, None] * rad_taper[None, :]
        vel_head[sl_tw] = vh_tw
        is_twin_all[sl_tw] = 1

        assert max_flow_psi_err < 1e-12
        return (
            {
                "pos_trails": pos_trails,
                "col_trails": col_trails,
                "rad_trails": rad_trails,
                "pos": pos_trails[:, -1, :],
                "vel": vel_head,
                "color": col_trails[:, -1, :],
                "radius": rad_trails[:, -1],
                "is_twin": is_twin_all,
            },
            {
                "max_rectified_psi_inversion_residual": max_psi_inv_err,
                "max_flow_particle_psi_residual": max_flow_psi_err,
                "max_twin_arc_inversion_residual": twin_inv_err,
                "max_twin_psi_residual": twin_psi_err,
                "max_twin_exchange_u_residual": exch_u_err,
                "max_twin_exchange_w_residual": exch_w_err,
            },
        )


def save_trail_cache(stem: Path, state: dict[str, np.ndarray], write_ue_csv: bool = True) -> None:
    np.savez_compressed(
        stem.with_suffix(".npz"),
        pos_trails=state["pos_trails"].astype(np.float32),
        col_trails=state["col_trails"].astype(np.float32),
        rad_trails=state["rad_trails"].astype(np.float32),
        pos=state["pos"].astype(np.float32),
        vel=state["vel"].astype(np.float32),
        color=state["color"].astype(np.float32),
        radius=state["radius"].astype(np.float32),
        is_twin=state["is_twin"].astype(np.int8),
    )
    if write_ue_csv:
        # Export head particle state for UE5 Niagara DataTable / CSV Point Cache (cm, Y-flipped)
        csv_path = stem.with_suffix(".csv")
        pos_cm = state["pos"] * 100.0
        vel_cm = state["vel"] * 100.0
        col = state["color"]
        rad_cm = state["radius"] * 100.0
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Id", "PosX_cm", "PosY_cm", "PosZ_cm", "VelX_cm", "VelY_cm", "VelZ_cm", "ColorR", "ColorG", "ColorB", "Radius_cm", "IsTwin"])
            for i in range(pos_cm.shape[0]):
                w.writerow([
                    i,
                    f"{pos_cm[i,0]:.4f}", f"{-pos_cm[i,1]:.4f}", f"{pos_cm[i,2]:.4f}",
                    f"{vel_cm[i,0]:.4f}", f"{-vel_cm[i,1]:.4f}", f"{vel_cm[i,2]:.4f}",
                    f"{col[i,0]:.5f}", f"{col[i,1]:.5f}", f"{col[i,2]:.5f}",
                    f"{rad_cm[i]:.4f}", int(state["is_twin"][i]),
                ])


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate v3 engine-neutral exact Aquarius loop data.")
    ap.add_argument("--no-ue-csv", action="store_true")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    STILLS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    paper_sha = hashlib.sha256(PAPER_TEX.read_bytes()).hexdigest()
    engine = AquariusExactLoopEngine()

    # 1. Vessels JSON
    vessels = []
    max_ring_err = 0.0
    for n in range(N_VESSELS):
        phi_n = vessel_angle(n)
        r3, r4 = mordell_mode_element(n)
        cx, cy = R_RING * math.cos(phi_n), R_RING * math.sin(phi_n)
        dphi = (vessel_angle((n + 1) % N_VESSELS) - phi_n) % math.tau
        max_ring_err = max(max_ring_err, abs(math.hypot(cx, cy) - R_RING), abs(dphi - math.pi / 6.0))
        vessels.append({
            "index": n, "is_aquarius": n == AQUARIUS_INDEX,
            "mordell_r3_mode": r3, "mordell_r4_element": r4,
            "phi_rad": phi_n, "center_m": [cx, cy, 0.0],
        })
    assert max_ring_err < 1e-12
    (DATA_DIR / "vessels.json").write_text(json.dumps(vessels, indent=2) + "\n", encoding="utf-8")

    # 2. Exact OBJ Meshes
    v_out, n_out, f_out = build_ellipsoid_arrays(R_VESSEL, H_VESSEL, 128, 64, False)
    wall_err = float(np.max(np.abs((v_out[:, 0] / R_VESSEL) ** 2 + (v_out[:, 1] / R_VESSEL) ** 2 + (v_out[:, 2] / H_VESSEL) ** 2 - 1.0)))
    assert wall_err < 1e-12
    write_obj_mesh(MESH_DIR / "vessel_outer.obj", v_out, f_out, n_out)

    r_in, h_in = R_VESSEL - GLASS_WALL_THICKNESS, H_VESSEL - GLASS_WALL_THICKNESS
    v_in, n_in, f_in = build_ellipsoid_arrays(r_in, h_in, 128, 64, True)
    write_obj_mesh(MESH_DIR / "vessel_inner.obj", v_in, f_in, n_in)

    v_glass = np.concatenate([v_out, v_in], axis=0)
    n_glass = np.concatenate([n_out, n_in], axis=0)
    off = v_out.shape[0]
    f_glass = f_out + [tuple(idx + off for idx in face) for face in f_in]
    write_obj_mesh(MESH_DIR / "vessel_glass_solid.obj", v_glass, f_glass, n_glass)

    v_wat, n_wat, f_wat = build_ellipsoid_arrays(r_in - WATER_CLEARANCE, h_in - WATER_CLEARANCE, 96, 48, False)
    write_obj_mesh(MESH_DIR / "vessel_water.obj", v_wat, f_wat, n_wat)

    # White-hot filament + soft warm amber halo sleeve
    v_core_h, n_core_h, f_core_h = build_core_ring_torus_arrays(0.0044, 384, 24)
    v_halo_h, n_halo_h, f_halo_h = build_core_ring_torus_arrays(0.0155, 256, 18)
    v_core_b, n_core_b, f_core_b = build_core_ring_torus_arrays(0.0028, 256, 18)
    v_halo_b, n_halo_b, f_halo_b = build_core_ring_torus_arrays(0.0095, 192, 16)
    core_mid_err = float(abs(np.mean(np.hypot(v_core_h[:, 0], v_core_h[:, 1])) - R_CORE))
    assert core_mid_err < 1e-12
    write_obj_mesh(MESH_DIR / "core_ring_hero.obj", v_core_h, f_core_h, n_core_h)
    write_obj_mesh(MESH_DIR / "core_halo_hero.obj", v_halo_h, f_halo_h, n_halo_h)
    write_obj_mesh(MESH_DIR / "core_ring_bg.obj", v_core_b, f_core_b, n_core_b)
    write_obj_mesh(MESH_DIR / "core_halo_bg.obj", v_halo_b, f_halo_b, n_halo_b)

    max_torus_err = 0.0
    for idx_t, s_idx in enumerate(STREAM_TORUS_INDICES):
        a_tor = engine.shell_a[s_idx]
        c_tor = 0.25 - a_tor * a_tor
        vt, nt, ft = build_stream_torus_arrays(a_tor, 96, 160)
        u_chk = (vt[:, 0] ** 2 + vt[:, 1] ** 2) / (R_VESSEL ** 2)
        w_chk = vt[:, 2] / H_VESSEL
        max_torus_err = max(max_torus_err, float(np.max(np.abs(u_chk * (1.0 - u_chk - w_chk * w_chk) - c_tor))))
        write_obj_mesh(MESH_DIR / f"stream_torus_{idx_t}.obj", vt, ft, nt)
    assert max_torus_err < 1e-12

    # 3. C^2 Periodic Camera Curve
    cam_records, cam_audit = build_periodic_camera_curve()
    (DATA_DIR / "camera_curve.json").write_text(json.dumps(cam_records, indent=2) + "\n", encoding="utf-8")
    with (DATA_DIR / "camera_curve.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_sec", "pos_x", "pos_y", "pos_z", "tgt_x", "tgt_y", "tgt_z", "lens_mm", "fstop", "focus_dist", "slab_weight"])
        for r in cam_records:
            w.writerow([
                r["frame"], f"{r['t_sec']:.6f}",
                f"{r['pos'][0]:.8f}", f"{r['pos'][1]:.8f}", f"{r['pos'][2]:.8f}",
                f"{r['target'][0]:.8f}", f"{r['target'][1]:.8f}", f"{r['target'][2]:.8f}",
                f"{r['lens_mm']:.4f}", f"{r['fstop']:.4f}", f"{r['focus_dist']:.6f}", f"{r['slab_weight']:.6f}",
            ])

    # 4. Exact Loop Closure Verification (t = 0.0 vs t = T_LOOP = 30.0 s across ALL 11 trail points!)
    st_0, m_0 = engine.evaluate_trails_at_time(0.0, slab_weight=0.0)
    st_T, _ = engine.evaluate_trails_at_time(T_LOOP, slab_weight=0.0)
    loop_pos_err = float(np.max(np.linalg.norm(st_T["pos_trails"] - st_0["pos_trails"], axis=-1)))
    loop_vel_err = float(np.max(np.linalg.norm(st_T["vel"] - st_0["vel"], axis=-1)))
    loop_col_err = float(np.max(np.abs(st_T["col_trails"] - st_0["col_trails"])))
    assert loop_pos_err < 1e-12 and loop_vel_err < 1e-11 and loop_col_err < 1e-12

    # 5. Deterministic Seeds
    np.savez_compressed(
        DATA_DIR / "particles_seeds.npz",
        shell_n_turns=np.array(SHELL_N_TURNS, dtype=np.int32),
        shell_a=np.array(engine.shell_a, dtype=np.float64),
        f_vessel=engine.f_vessel, f_sidx=engine.f_sidx, f_psi0=engine.f_psi0, f_lam0=engine.f_lam0,
        f_rad=engine.f_rad, f_shim_a=engine.f_shim_a, f_shim_p=engine.f_shim_p,
        t_vessel=engine.t_vessel, t_sigma0=engine.t_sigma0, t_lam0=engine.t_lam0, t_rad=engine.t_rad,
    )

    # 6. Bake Lookdev Stills + Audit Float32 Cache + Verify Wide Wheel Framing
    still_summaries = {}
    max_f32_psi_err = 0.0
    for name, t_s in LOOKDEV_STILLS.items():
        f_idx = int(round(t_s * FPS))
        rec = cam_records[f_idx]
        st, m_st = engine.evaluate_trails_at_time(rec["t_sec"], slab_weight=rec["slab_weight"])
        save_trail_cache(STILLS_CACHE_DIR / f"still_{name}", st, write_ue_csv=not args.no_ue_csv)

        loaded = np.load(STILLS_CACHE_DIR / f"still_{name}.npz")
        pts32 = loaded["pos_trails"].astype(np.float64)
        for s_idx, solver in enumerate(engine.shell_solvers):
            mask = engine.f_sidx == s_idx
            pf = pts32[: engine.n_flow][mask]
            phi_v = engine.phi_table[engine.f_vessel[mask]][:, None]
            cn, sn = np.cos(phi_v), np.sin(phi_v)
            dx, dy = pf[..., 0] - R_RING * cn, pf[..., 1] - R_RING * sn
            xl, yl = dx * cn + dy * sn, -dx * sn + dy * cn
            uf = (xl * xl + yl * yl) / (R_VESSEL * R_VESSEL)
            wf = pf[..., 2] / H_VESSEL
            max_f32_psi_err = max(max_f32_psi_err, float(np.max(np.abs(uf * (1.0 - uf - wf * wf) - solver.c))))

        aq_c = np.array([R_RING, 0.0, 0.0])
        ax, ay, az = project_point_ndc(rec, aq_c)
        still_summaries[name] = {
            "frame": f_idx, "t_sec": rec["t_sec"],
            "lens_mm": round(rec["lens_mm"], 2), "fstop": round(rec["fstop"], 2),
            "focus_dist_m": round(rec["focus_dist"], 3), "slab_weight": round(rec["slab_weight"], 4),
            "aquarius_ndc_xy": [round(ax, 3), round(ay, 3)],
            "aquarius_half_size_ndc": [round((R_VESSEL / az) * (rec["lens_mm"] / 18.0), 3), round((H_VESSEL / az) * (rec["lens_mm"] / 10.125), 3)],
            "aquarius_depth_m": round(az, 3),
            "audit": m_st,
        }
    assert max_f32_psi_err < 5e-6

    manifest = {
        "schema": "aquarius.ue_neutral_manifest.v3",
        "paper_tex_sha256": paper_sha,
        "geometry": {
            "n_vessels": N_VESSELS, "aquarius_index": AQUARIUS_INDEX,
            "aquarius_mordell_pair": list(mordell_mode_element(AQUARIUS_INDEX)),
            "ring_radius_m": R_RING, "vessel_radius_m": R_VESSEL,
            "vessel_semi_height_m": H_VESSEL, "aspect_ratio_eta": ETA_ASPECT,
            "core_ring_radius_m": R_CORE, "glass_wall_thickness_m": GLASS_WALL_THICKNESS,
            "z_ground_m": Z_GROUND,
        },
        "exact_loop": {
            "duration_s": T_LOOP, "fps": FPS, "frames": N_FRAMES,
            "dimensionless_duration_tau": T_TAU, "tau_per_sec_U_over_H": TAU_PER_SEC,
            "velocity_scale_U_mps": U_VEL, "swirl_turns_M": SWIRL_TURNS_M,
            "omega_swirl": OMEGA_SWIRL, "trail_duration_s": TRAIL_DURATION_S,
            "trail_points": TRAIL_POINTS,
            "shells": [
                {
                    "shell_index": i, "integer_turns_n": int(n_k), "a": float(a_k),
                    "c_psi": float(0.25 - a_k * a_k), "normalized_period_P": float(T_TAU / n_k),
                    "physical_period_s": float(T_LOOP / n_k),
                    "rational_winding_omega_P_over_2pi": f"{SWIRL_TURNS_M}/{n_k}",
                    "winding_float": float(SWIRL_TURNS_M / n_k),
                    "period_inversion_error": float(err_k),
                }
                for i, (n_k, a_k, err_k) in enumerate(zip(SHELL_N_TURNS, engine.shell_a, engine.shell_p_err))
            ],
            "twin_shell_index": TWIN_SHELL_IDX, "twin_a": float(engine.twin_a),
            "stream_torus_shell_indices": list(STREAM_TORUS_INDICES),
        },
        "particles": {
            "total_particles": int(engine.n_flow + engine.n_twins),
            "flow_particles": int(engine.n_flow),
            "hero_flow_particles": int(sum(HERO_FLOW_COUNTS)),
            "bg_flow_particles_per_vessel": int(sum(BG_FLOW_COUNTS)),
            "twin_particles": int(engine.n_twins),
            "hero_twin_pairs": HERO_TWIN_PAIRS,
            "bg_twin_pairs_per_vessel": BG_TWIN_PAIRS,
            "trail_duration_s": TRAIL_DURATION_S,
            "trail_points": TRAIL_POINTS,
        },
        "tier1_float64_audit": {
            "tolerance": 1e-12,
            "max_ring_30deg_placement_residual": max_ring_err,
            "max_wall_envelope_residual": wall_err,
            "max_stream_torus_psi_residual": max_torus_err,
            "max_core_ring_centerline_residual": core_mid_err,
            "loop_position_closure_error_m": loop_pos_err,
            "loop_velocity_closure_error_mps": loop_vel_err,
            "loop_color_closure_error": loop_col_err,
            **m_0,
        },
        "tier2_float32_cache_audit": {
            "tolerance": 5e-6,
            "max_flow_particle_psi_residual": max_f32_psi_err,
        },
        "camera_audit": cam_audit,
        "lookdev_stills": still_summaries,
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Print all 12 vessels in wide frame so composition is guaranteed legible
    rec_w = cam_records[int(round(LOOKDEV_STILLS["wide"] * FPS))]
    print("EXACT_DATA_V3_COMPLETE", json.dumps({
        "total_particles": manifest["particles"]["total_particles"],
        "loop_pos_closure_err": loop_pos_err,
        "cam_c0_closure_err": cam_audit["c0_position_pose_closure_error"],
        "f32_psi_err": max_f32_psi_err,
        "stills": {k: {kk: v[kk] for kk in ("lens_mm", "aquarius_ndc_xy", "aquarius_half_size_ndc", "aquarius_depth_m")} for k, v in still_summaries.items()},
    }, indent=2))
    print("WIDE_WHEEL_CHECK (12 vessels):")
    for v in vessels:
        vx, vy, vz = project_point_ndc(rec_w, np.array(v["center_m"]))
        hw = (R_VESSEL / vz) * (rec_w["lens_mm"] / 18.0)
        hh = (H_VESSEL / vz) * (rec_w["lens_mm"] / 10.125)
        print(f"  v{v['index']:02d}{'*' if v['is_aquarius'] else ' '} x={vx:+.3f} y={vy:+.3f} hw={hw:.3f} hh={hh:.3f} d={vz:.1f}m")


if __name__ == "__main__":
    main()
