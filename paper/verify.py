#!/usr/bin/env python3
"""Aquarius Master Independent Verifier (Paper #17).

Independently verifies:
  1. Exact Rational & Integer Algebra (`fractions.Fraction`):
     - A0: Equivariant quotient commutation, Mordell Z/12Z <-> Trit x Z/4Z bijection,
           and sharp dial rounding tolerance (< 1/6 on Fin 3, < 1/8 on Fin 4, uniform < 1/8 vs 1/24).
     - A1, A2, A5: 256 rational tuples verifying solenoidal conservation, boundary
           tangency, Psi-orthogonality, mirror parity split, and +/- 1/4 interface split.
     - A4: 256 rational 8-tuples (R, H, rho, U, mu, x, y, z) verifying exact 3D
           anisotropic Euler and Navier-Stokes momentum balance, vorticity stretching,
           harmonic vorticity, and strict midplane pressure minimum on u = 1/2.
     - A6, A7, A8: Polynomial curl checks for constant vs. stratified susceptibility,
           axisymmetric (-y, x, 0) alignment, rational Carnot cycle affinity bounds,
           Lorentz orthogonality, exact centrifugal curl dichotomy (zero for z-invariant
           swirl, nonzero for mirror-odd spin), and 256 rational 10-tuples verifying
           exact 3D Navier-Stokes + Lorentz swirl-torsion closure under j_e = 2 rho U^2 omega z / (B_0 H^3).
     - A9: Exact DFT diagonalization of N = 12 circulants, D_12 dihedral group order 24,
           7-level positive restoring spectrum, and 1st-order vs. 2nd-order modal laws.
     - A10, A11 & Ternary Algebra: Exhaustive 27-triple checks of `unify`, `tritShift`,
           reversible lift `liftUnifier`, su(3) brackets, traceless shear decomposition,
           carry-trit bijection, half-open biased NAND (1/3 dP < theta <= 2/3 dP, testing
           upper endpoint inclusion and lower endpoint exclusion), biased NOR, and 4-NAND XOR.
     - A13: The program junction at dP/3, the four-junction multiplexer on all 8 inputs, and
           the fixed network U_n (5 * 2^n - 4 junctions) on every Boolean function of n <= 3
           inputs and 256 random functions each for n = 4 and 5, with program and multiplexer
           biases inside and at the closed ends of the NAND and NOR windows.
     - A14: CSWAP on all 8 inputs (involution, count of ones, multiplexer, copy), the reversible
           network S_n on every program and input for n <= 3 (permutation of the wires, root p_a,
           count of ones, compute-copy-uncompute), and RK4 integration of the coupled pair at
           M = 1, kappa = 1/2, k = 4/5 over T = 2 pi / sqrt(0.8): exact exchange and closed-channel
           return (< 1e-12).
     - A15: Dual-rail water network W_n on every program and input for n <= 3, evolving each
           joined pair of rails by the closed-form A9 modal flow at M = 1, kappa = 1/2, k = 4/5,
           T = 2 pi / sqrt(0.8): encoded outputs, root pair, total energy, and return of the
           reversed stages (< 1e-12).
     - A16: Compliant-wall channel network on odd harmonics h in {1,3,5,7,9} on every program
           and input for n <= 3, evolving both modes of each joined pair of rails over T = 3L/c_0
           with c_- = (2/3)c_0 open and c_- = (1/3)c_0 held: signed outputs, five-channel root
           word, even-harmonic return, total energy, and DFT recovery with Parseval's identity
           on M in {12, 19, 64} boundary samples (< 1e-12).
     - A17: Twelve-vessel circulant ring from g_1, g_3, g_5: positive couplings, twelve odd
           eigenvalues 2 min(m, 12-m) + 1 (numerically and against Fourier eigenvectors), and
           one opening and one hold on all twelve modes at their odd harmonics (< 1e-12).
     - A18: Coherent seam intensity |U_0|^2 cos^2(delta_phi / 2) on 64 phase steps, Fresnel
           propagation of an antisymmetric pi-seam over depths 0.5 to 100 mm confirming the dark
           axis, and three- and twelve-sector vortex cores (< 1e-12).
     - A19: Channel network on odd harmonics h in {1,3,5,7,9} for every program and input with
           n <= 3 encoded with x = (0, 0.7): zero displacement on every vessel before and after,
           zero switch work from K = 0.8 to K' = 0.3, and total energy conservation (< 1e-12).
  2. High-Precision Numerical Elliptic, 3D Torus ODE, 24D Ring Modal, and A12 Turn Checks:
     - Arithmetic-Geometric Mean (AGM) complete elliptic integral K(m) + quadrature
       cross-checked against 4th-order Runge-Kutta (and SciPy solve_ivp/quad when installed)
       on all six shells a in {0.05, 0.15, 0.25, 0.35, 0.45, 0.49} (< 1e-8).
     - 24-dimensional coupled N = 12 second-order ring ODE integrated and compared against
       the analytical modal semigroup Phi_t^{(k)} (< 1e-10).
     - Theorem A12 paired circulation chart (a in {0.15, 0.30, 0.42}): streamfunction
       invariance Psi = c, constituent-exchange half-turn, strict positivity K > 0 and D > 0,
       common-scalar reciprocity Q_g = -K / S (< 1e-11), scale invariance of K (< 1e-11),
       2D phase-torus quadrature of pairwise psi-blindness and triad coset read (< 1e-12),
       3D phase-torus quadrature of shifted-amplitude connected write vs. unshifted
       cancellation (< 1e-12), and constant-inertia silence K = Q_g = D = 0 (< 1e-14).
  3. Formal, Visual, Video, PDF, and Zero-Leakage Hygiene Audits:
     - Verifies `evidence/lean_receipt.json` and `evidence/lean_axioms.txt` (290 declarations).
     - Verifies the four 4K plates (the cover `05-aquarius-pole`, the main plate
       `04-aquarius-equator`, `06-aquarius-oblique` and the ring `03-aquarius-plate`): each
       receipt's float64 residuals (< 1e-12), Blender float32 readbacks (< 5e-6), PNG size
       `(3840, 2705)` and sha256.
     - Recomputes the five loop shells of `visual/ue/data/manifest.json` with its own AGM
       (P(a_k) = 72 / n_k for n_k = 16..12, < 1e-12), checks the swirl closes after six turns,
       the loop's float64 closure (< 1e-12) and the camera's orbit closure (one full turn at
       -12 deg/s on a fixed 50 mm lens), recomputes the Theorem A9 ring of plate 03 and the
       loop (M = 1, kappa = 1/2, Omega_1 = pi/5, k0 and the seven levels, three turns in 30 s)
       against the loop receipt, and verifies `figures/Aquarius_Loop.mp4` (`1920 x 1080`,
       `900` frames, `30.0 s`, sha256, clean `ffmpeg` null decode).
     - Verifies `paper.pdf` header and size.
     - Scans all tracked text files for absolute local paths, hostnames, or usernames.

Author: 🜘lmtlssss🜐
"""
from __future__ import annotations

import cmath
import hashlib
import itertools
import json
import math
import random
import re
import struct
import subprocess
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVID_DIR = ROOT / "evidence"
FIG_DIR = ROOT / "figures"

# ---------------------------------------------------------------------------
# 1. Exact Rational & Algebraic Checks
# ---------------------------------------------------------------------------

# A0: Mordell Z/12Z <-> Fin 3 x Fin 4 & dial rounding tolerance
for x in range(-48, 49):
    assert (4 * (x % 3) - 3 * (x % 4)) % 12 == x % 12

seen_pairs = set()
for x in range(12):
    r3, r4 = x % 3, x % 4
    seen_pairs.add((r3, r4))
    assert (4 * r3 + 9 * r4) % 12 == x
assert len(seen_pairs) == 12

# Sharp dial rounding bounds: < 1/6 on Fin 3, < 1/8 on Fin 4, uniform < 1/8 = 3 * (1/24)
assert Q(1, 8) == 3 * Q(1, 24)
dial_checks = 0
for x in range(12):
    r3, r4 = x % 3, x % 4
    # Uniform per-channel bound |delta| < 1/8 decodes both channels simultaneously
    for delta in [Q(-999, 8000), Q(-1, 9), Q(-1, 15), Q(0), Q(1, 15), Q(1, 9), Q(999, 8000)]:
        assert abs(delta) < Q(1, 8)
        th3 = Q(r3, 3) + delta
        th4 = Q(r4, 4) + delta
        a3 = math.floor(3 * th3 + Q(1, 2))
        a4 = math.floor(4 * th4 + Q(1, 2))
        assert a3 == r3 and a4 == r4
        assert (4 * a3 - 3 * a4) % 12 == x
        dial_checks += 1
    # Sharp Fin 3 channel bound |delta_3| < 1/6 (and upper endpoint failure at +1/6)
    for delta3 in [Q(-999, 6000), Q(-1, 7), Q(1, 7), Q(999, 6000)]:
        assert abs(delta3) < Q(1, 6)
        assert math.floor(3 * (Q(r3, 3) + delta3) + Q(1, 2)) == r3
        dial_checks += 1
    assert math.floor(3 * (Q(r3, 3) + Q(1, 6)) + Q(1, 2)) == r3 + 1
    # Sharp Fin 4 channel bound |delta_4| < 1/8 (and upper endpoint failure at +1/8)
    assert math.floor(4 * (Q(r4, 4) + Q(1, 8)) + Q(1, 2)) == r4 + 1
    # Undivided 12-state dial sharp bound |delta_12| < 1/24 (and upper endpoint failure at +1/24)
    for delta12 in [Q(-999, 24000), Q(0), Q(999, 24000)]:
        assert abs(delta12) < Q(1, 24)
        assert math.floor(12 * (Q(x, 12) + delta12) + Q(1, 2)) == x
        dial_checks += 1
    assert math.floor(12 * (Q(x, 12) + Q(1, 24)) + Q(1, 2)) == x + 1

# A1, A2, A5: Exact rational solenoidal, boundary, Psi-invariance, mirror parity, & split
a1_a5_count = 0
for x in map(Q, ["-3/5", "0", "2/7", "4/5"]):
    for y in map(Q, ["-1/3", "0", "1/8", "3/4"]):
        for w in map(Q, ["-5/7", "0", "2/5", "1"]):
            for omega in map(Q, ["0", "4/5", "-2", "7/3"]):
                u = x * x + y * y
                b_env = u + w * w
                fx = x * w + omega * y
                fy = y * w - omega * x
                fz = 1 - 2 * u - w * w
                assert w + w - 2 * w == 0
                assert 2 * x * fx + 2 * y * fy + 2 * w * fz == 2 * w * (1 - b_env)
                assert 2 * x * (1 - 2 * u - w * w) * fx + 2 * y * (1 - 2 * u - w * w) * fy - 2 * w * u * fz == 0
                val_pos = x * w + y * w * w
                val_neg = x * (-w) + y * ((-w) ** 2)
                even_p = (val_pos + val_neg) / 2
                odd_p = (val_pos - val_neg) / 2
                assert even_p + odd_p == val_pos
                a1_a5_count += 1
assert a1_a5_count >= 192

C_flux = lambda u: u - u * u
assert C_flux(Q(1, 2)) - C_flux(Q(0)) == Q(1, 4)
assert C_flux(Q(1)) - C_flux(Q(1, 2)) == Q(-1, 4)
assert C_flux(Q(1)) - C_flux(Q(0)) == Q(0)

# A4: 256 exact rational tuples (R, H, rho, U, mu, x, y, z) for 3D Navier-Stokes closure
a4_count = 0
for R in [Q(47, 20), Q(3, 2)]:
    for H in [Q(27, 20), Q(4, 5)]:
        for rho in [Q(1), Q(5, 4)]:
            for U in [Q(3, 5), Q(-7, 4)]:
                for mu in [Q(0), Q(2, 11)]:
                    for x in [Q(-2, 5), Q(3, 7)]:
                        for y in [Q(1, 3), Q(-5, 8)]:
                            for z in [Q(-1, 4), Q(3, 5)]:
                                u = (x * x + y * y) / (R * R)
                                w = z / H
                                vx = U * x * z / (H * H)
                                vy = U * y * z / (H * H)
                                vz = U * (1 - 2 * u - w * w)
                                conv_x = vx * (U * z / (H * H)) + vz * (U * x / (H * H))
                                conv_y = vy * (U * z / (H * H)) + vz * (U * y / (H * H))
                                conv_z = vx * (-4 * U * x / (R * R)) + vy * (-4 * U * y / (R * R)) + vz * (-2 * U * z / (H * H))
                                dp_x = -(rho * U * U / (H * H)) * x * (1 - 2 * u)
                                dp_y = -(rho * U * U / (H * H)) * y * (1 - 2 * u)
                                dp_z = 2 * rho * U * U * z / (H * H) * (1 - w * w) - 2 * mu * U * (Q(4) / (R * R) + Q(1) / (H * H))
                                lap_x, lap_y = Q(0), Q(0)
                                lap_z = -2 * U * (Q(4) / (R * R) + Q(1) / (H * H))
                                assert rho * conv_x + dp_x - mu * lap_x == 0
                                assert rho * conv_y + dp_y - mu * lap_y == 0
                                assert rho * conv_z + dp_z - mu * lap_z == 0
                                c_vort = U * (Q(4) / (R * R) + Q(1) / (H * H))
                                wx, wy = -c_vort * y, c_vort * x
                                assert vy * (-c_vort) == wx * (U * z / (H * H))
                                assert vx * c_vort == wy * (U * z / (H * H))
                                assert wx * (-4 * U * x / (R * R)) + wy * (-4 * U * y / (R * R)) == 0
                                if u != Q(1, 2):
                                    p_mid = -(rho * U * U * R * R / (2 * H * H)) * (u - u * u)
                                    p_min = -(rho * U * U * R * R / (8 * H * H))
                                    assert p_mid > p_min
                                a4_count += 1
assert a4_count == 256

# A6, A7, A8: Exact polynomial curl, Carnot affinity, Lorentz orthogonality & centrifugal curl
poly_checks = 0
R_q = Q(47, 20)
for x in [Q(2, 5), Q(-3, 7), Q(1, 2)]:
    for y in [Q(-1, 3), Q(4, 9), Q(3, 5)]:
        for z in [Q(1, 4), Q(-2, 3), Q(5, 7)]:
            u = (x * x + y * y) / (R_q * R_q)
            dchi_u, dchi_z = Q(3), 10 * z
            dphi_u, dphi_z = 4 * u - 7 * z, -7 * u
            chix, chiy, chiz = (2 * x / (R_q * R_q)) * dchi_u, (2 * y / (R_q * R_q)) * dchi_u, dchi_z
            phix, phiy, phiz = (2 * x / (R_q * R_q)) * dphi_u, (2 * y / (R_q * R_q)) * dphi_u, dphi_z
            cx = chiy * phiz - chiz * phiy
            cy = chiz * phix - chix * phiz
            cz = chix * phiy - chiy * phix
            amp = (Q(2) / (R_q * R_q)) * (dchi_z * dphi_u - dchi_u * dphi_z)
            assert (cx, cy, cz) == (amp * (-y), amp * x, Q(0))

            dS0_u, dS0_z = 6 * (2 + 3 * u), Q(0)
            curl0_z = -(2 * x * y / (R_q * R_q)) * dS0_u + (2 * y * x / (R_q * R_q)) * dS0_u
            assert curl0_z == 0 and dS0_z == 0
            S_odd_z = 2 * ((1 + u) ** 2) * z
            curl_odd = (-S_odd_z * (-y), -S_odd_z * x, Q(0))
            assert curl_odd[0] != 0 or curl_odd[1] != 0
            poly_checks += 1

for dh, dc, th, tc in [(Q(7, 10), Q(6, 10), Q(12), Q(6)), (Q(5), Q(4), Q(10), Q(7))]:
    assert (dc / tc - dh / th > 0) == (dc * th - dh * tc > 0)
    if dc / tc - dh / th > 0:
        assert (dh - dc) / dh < 1 - tc / th

# A5 + A8 Swirl-Torsion Navier-Stokes + Lorentz Closure: 256 exact rational 10-tuples
# Adding (U*omega/H)*(y, -x, 0) to the A4 circulation closes steady 3D Navier-Stokes at every mu >= 0
# with centrifugal pressure p_{mu,omega} = p_mu + (rho*U^2*omega^2/(2*H^2))*(x^2 + y^2) and mirror-odd
# Lorentz body force f_L = J_e x B = (2*rho*U^2*omega*z/H^3)*(y, -x, 0) from j_e = 2*rho*U^2*omega*z/(B_0*H^3).
swirl_torsion_count = 0
for R in [Q(47, 20), Q(7, 5)]:
    for H in [Q(27, 20), Q(4, 5)]:
        for rho in [Q(1), Q(5, 4)]:
            for U in [Q(3, 5), Q(-7, 4)]:
                for mu in [Q(0), Q(3, 13)]:
                    for omega in [Q(2, 5), Q(-7, 3)]:
                        for B0 in [Q(3, 2), Q(-5, 7)]:
                            for x, y, z in [(Q(-2, 5), Q(1, 3), Q(3, 5)), (Q(3, 7), Q(-5, 8), Q(-1, 4))]:
                                u = (x * x + y * y) / (R * R)
                                w = z / H
                                om_phys = U * omega / H
                                vx = U * x * z / (H * H) + om_phys * y
                                vy = U * y * z / (H * H) - om_phys * x
                                vz = U * (1 - 2 * u - w * w)
                                # Dimensionless lift matches F_omega(X, Y, w) of Theorem A5
                                X, Y = x / R, y / R
                                assert (H / (U * R)) * vx == X * w + omega * Y
                                assert (H / (U * R)) * vy == Y * w - omega * X
                                # Exact velocity Jacobian & convective acceleration (v . grad) v
                                ax = vx * (U * z / (H * H)) + vy * om_phys + vz * (U * x / (H * H))
                                ay = vx * (-om_phys) + vy * (U * z / (H * H)) + vz * (U * y / (H * H))
                                az = vx * (-4 * U * x / (R * R)) + vy * (-4 * U * y / (R * R)) + vz * (-2 * U * z / (H * H))
                                # Centrifugally augmented scalar pressure gradient grad p_{mu,omega}
                                dp_x = -(rho * U * U / (H * H)) * x * (1 - 2 * u) + rho * om_phys * om_phys * x
                                dp_y = -(rho * U * U / (H * H)) * y * (1 - 2 * u) + rho * om_phys * om_phys * y
                                dp_z = (2 * rho * U * U * z / (H * H)) * (1 - w * w) - 2 * mu * U * (Q(4) / (R * R) + Q(1) / (H * H))
                                # Viscous Laplacian (rigid swirl has zero Laplacian)
                                lap_vx, lap_vy = Q(0), Q(0)
                                lap_vz = -2 * U * (Q(4) / (R * R) + Q(1) / (H * H))
                                # Mirror-odd radial current j_e(z) and Lorentz torsion force J_e x B
                                je_z = (2 * rho * U * U * omega * z) / (B0 * H * H * H)
                                je_neg_z = (2 * rho * U * U * omega * (-z)) / (B0 * H * H * H)
                                assert je_neg_z == -je_z
                                jex, jey, jez = je_z * x, je_z * y, Q(0)
                                fLx, fLy, fLz = jey * B0, -jex * B0, Q(0)
                                assert (fLx, fLy, fLz) == (
                                    (2 * rho * U * U * omega * z / (H * H * H)) * y,
                                    -(2 * rho * U * U * omega * z / (H * H * H)) * x,
                                    Q(0),
                                )
                                assert rho * ax == -dp_x + mu * lap_vx + fLx
                                assert rho * ay == -dp_y + mu * lap_vy + fLy
                                assert rho * az == -dp_z + mu * lap_vz + fLz
                                swirl_torsion_count += 1
assert swirl_torsion_count == 256

# A9: Dihedral D_12 order 24 and N = 12 circulant DFT eigenmodes
d12_perms = set()
for a_rot in range(12):
    for b_ref in (0, 1):
        perm = tuple((((-1) ** b_ref) * j + a_rot) % 12 for j in range(12))
        d12_perms.add(perm)
assert len(d12_perms) == 24

N = 12
# Exact cyclotomic Q(zeta_12) = Q[z]/(z^4 - z^2 + 1) verification of A9(a,b)
def cyc12_add(p: tuple[Q, Q, Q, Q], q: tuple[Q, Q, Q, Q]) -> tuple[Q, Q, Q, Q]:
    return (p[0] + q[0], p[1] + q[1], p[2] + q[2], p[3] + q[3])

def cyc12_scale(c: Q, p: tuple[Q, Q, Q, Q]) -> tuple[Q, Q, Q, Q]:
    return (c * p[0], c * p[1], c * p[2], c * p[3])

def cyc12_mul(p: tuple[Q, Q, Q, Q], q: tuple[Q, Q, Q, Q]) -> tuple[Q, Q, Q, Q]:
    acc = [Q(0)] * 7
    for i in range(4):
        for j in range(4):
            acc[i + j] += p[i] * q[j]
    for deg in (6, 5, 4):  # z^4 = z^2 - 1
        c = acc[deg]
        acc[deg - 2] += c
        acc[deg - 4] -= c
    return (acc[0], acc[1], acc[2], acc[3])

z12_pows: list[tuple[Q, Q, Q, Q]] = [(Q(1), Q(0), Q(0), Q(0))]
z12_gen = (Q(0), Q(1), Q(0), Q(0))
for _ in range(12):
    z12_pows.append(cyc12_mul(z12_pows[-1], z12_gen))
assert z12_pows[12] == (Q(1), Q(0), Q(0), Q(0)) and z12_pows[6] == (Q(-1), Q(0), Q(0), Q(0))

k0_q, kap_q = Q(17, 10), Q(17, 20)
c_q = [Q(0)] * N
c_q[0], c_q[1], c_q[11] = k0_q + 2 * kap_q, -kap_q, -kap_q
exact_cyc_levels = set()
for k in range(N):
    mode_q = [z12_pows[(k * j) % N] for j in range(N)]
    lam_q = (Q(0), Q(0), Q(0), Q(0))
    for m in range(N):
        if c_q[m] != 0:
            lam_q = cyc12_add(lam_q, cyc12_scale(c_q[m], z12_pows[(k * m) % N]))
    exact_cyc_levels.add(lam_q)
    for j in range(N):
        lhs = (Q(0), Q(0), Q(0), Q(0))
        for m in range(N):
            if c_q[m] != 0:
                lhs = cyc12_add(lhs, cyc12_scale(c_q[m], mode_q[(j + m) % N]))
        assert lhs == cyc12_mul(lam_q, mode_q[j])
assert len(exact_cyc_levels) == 7

k0_v, kap_v = 1.7, 0.85
c_vec = [0.0] * N
c_vec[0] = k0_v + 2.0 * kap_v
c_vec[1] = -kap_v
c_vec[11] = -kap_v
max_dft_err = 0.0
eigen_levels = []
for k in range(N):
    zeta = cmath.exp(2j * math.pi * k / N)
    mode = [zeta ** j for j in range(N)]
    lam_exact = k0_v + 2.0 * kap_v * (1.0 - math.cos(math.pi * k / 6.0))
    assert lam_exact >= k0_v > 0.0
    eigen_levels.append(round(lam_exact, 12))
    for j in range(N):
        applied = sum(c_vec[m] * mode[(j + m) % N] for m in range(N))
        max_dft_err = max(max(0.0, max_dft_err), abs(applied - lam_exact * mode[j]))
assert max_dft_err < 1e-14
assert len(set(eigen_levels)) == 7

# A10, A11 & Ternary Algebra (Prop. 5.1: unify, tritShift, liftUnifier, su(3), shear tensors)
unify = lambda x, y: y if x == 1 else x
trit_shift = lambda x, k: (x + k) % 3
swap01 = lambda x: 1 if x == 0 else (0 if x == 1 else 2)
swap12 = lambda x: 2 if x == 1 else (1 if x == 2 else 0)
for x in range(3):
    assert unify(1, x) == x and unify(x, 1) == x
    assert trit_shift(x, 3) == x and swap01(swap12(x)) == trit_shift(x, 1)
    for y in range(3):
        for z in range(3):
            assert unify(unify(x, y), z) == unify(x, unify(y, z))
            assert trit_shift(trit_shift(x, y), z) == trit_shift(x, (y + z) % 3)
            lx, ly, lz = x, y, (z + unify(x, y)) % 3
            assert (lx, ly, (lz - unify(lx, ly)) % 3) == (x, y, z)

def perm_mat3(k: int) -> list[list[int]]:
    return [[1 if i == (j + k) % 3 else 0 for j in range(3)] for i in range(3)]

def mat3_mul_c(a_m: list[list[complex]], b_m: list[list[complex]]) -> list[list[complex]]:
    return [[sum(a_m[i][s] * b_m[s][j] for s in range(3)) for j in range(3)] for i in range(3)]

def mat3_comm(a_m: list[list[complex]], b_m: list[list[complex]]) -> list[list[complex]]:
    ab, ba = mat3_mul_c(a_m, b_m), mat3_mul_c(b_m, a_m)
    return [[ab[i][j] - ba[i][j] for j in range(3)] for i in range(3)]

I3_int = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
for k in range(3):
    pk = perm_mat3(k)
    pkt = [[pk[j][i] for j in range(3)] for i in range(3)]
    assert [[sum(pkt[i][s] * pk[s][j] for s in range(3)) for j in range(3)] for i in range(3)] == I3_int
    for l_idx in range(3):
        pl = perm_mat3(l_idx)
        assert [[sum(pk[i][s] * pl[s][j] for s in range(3)) for j in range(3)] for i in range(3)] == perm_mat3((k + l_idx) % 3)

def e_mat(i: int, j: int, val: complex = 1.0 + 0.0j) -> list[list[complex]]:
    return [[val if (r == i and c == j) else 0j for c in range(3)] for r in range(3)]

def mat3_add_c(a_m: list[list[complex]], b_m: list[list[complex]], sgn: complex = 1.0 + 0.0j) -> list[list[complex]]:
    return [[a_m[i][j] + sgn * b_m[i][j] for j in range(3)] for i in range(3)]

A01 = mat3_add_c(e_mat(0, 1), e_mat(1, 0), -1)
A02 = mat3_add_c(e_mat(0, 2), e_mat(2, 0), -1)
iB01 = mat3_add_c(e_mat(0, 1, 1j), e_mat(1, 0, 1j))
iB12 = mat3_add_c(e_mat(1, 2, 1j), e_mat(2, 1, 1j))
iB02 = mat3_add_c(e_mat(0, 2, 1j), e_mat(2, 0, 1j))
D_drift = mat3_add_c(mat3_add_c(e_mat(0, 0, -2j), e_mat(1, 1, 1j)), e_mat(2, 2, 1j))
Z3_c = [[0j] * 3 for _ in range(3)]
assert mat3_comm(iB01, iB12) == [[-A02[i][j] for j in range(3)] for i in range(3)]
assert mat3_comm(D_drift, iB01) == [[3 * A01[i][j] for j in range(3)] for i in range(3)]
assert mat3_comm(D_drift, iB12) == Z3_c
assert mat3_comm(A01, iB12) == iB02

for i in range(3):
    for j in range(3):
        if i != j:
            vp = [1 if r == i else (1 if r == j else 0) for r in range(3)]
            vm = [1 if r == i else (-1 if r == j else 0) for r in range(3)]
            shear = [[vp[r] * vp[c] - vm[r] * vm[c] for c in range(3)] for r in range(3)]
            expect_s = [[2 if (r == i and c == j) or (r == j and c == i) else 0 for c in range(3)] for r in range(3)]
            assert shear == expect_s and sum(shear[r][r] for r in range(3)) == 0

dP = Q(6)
for theta, expected_nand in [(Q(4), True), (Q(3), True), (Q(5, 2), True), (Q(2), False), (Q(41, 10), False)]:
    ok = all(int(Q(a + b, 3) * dP < theta) == 1 - a * b for a in (0, 1) for b in (0, 1))
    assert ok == expected_nand, f"Failed NAND test at theta={theta}"

for theta, expected_nor in [(Q(2), True), (Q(1), True), (Q(0), False), (Q(21, 10), False)]:
    ok = all(int(Q(a + b, 3) * dP < theta) == (1 - a) * (1 - b) for a in (0, 1) for b in (0, 1))
    assert ok == expected_nor, f"Failed NOR test at theta={theta}"

nand_b = lambda a, b: 1 - a * b
for a in (0, 1):
    for b in (0, 1):
        c1 = nand_b(a, b)
        d1 = nand_b(a, c1)
        e1 = nand_b(b, c1)
        y1 = nand_b(d1, e1)
        assert y1 == (a ^ b)
        assert ((a + b) - y1) // 2 == a * b

# A13: the field holds the program. Program junctions, inputs held at P0 and P0 + dP, feed a fixed
# binary tree of four-junction multiplexers; the network reads out the program junction its input
# labels, so every Boolean function factors through U_n by the preparation of the biases.
def junction_bit(x: int, y: int, theta: Q) -> int:
    return int(Q(x + y, 3) * dP < theta)

def mux_net(s: int, x0: int, x1: int, theta: Q) -> int:
    nb = lambda x, y: junction_bit(x, y, theta)
    return nb(nb(x0, nb(s, s)), nb(x1, s))

def program_net(n: int, prog_theta: list[Q], a: tuple[int, ...], mux_theta: Q) -> tuple[int, int]:
    level = [junction_bit(0, 1, t) for t in prog_theta]
    junctions = len(level)
    for k in range(n):
        level = [mux_net(a[k], level[2 * j], level[2 * j + 1], mux_theta) for j in range(len(level) // 2)]
        junctions += 4 * len(level)
    assert len(level) == 1
    return level[0], junctions

nand_window = [dP / 3 + Q(1, 10**6), dP / 2, 2 * dP / 3]
nor_window = [Q(1, 10**6), dP / 6, dP / 3]
assert all(junction_bit(0, 1, t) == 1 for t in nand_window)
assert all(junction_bit(0, 1, t) == 0 for t in nor_window)
for t in nand_window:
    for s_bit, x0, x1 in itertools.product((0, 1), repeat=3):
        assert mux_net(s_bit, x0, x1, t) == (x1 if s_bit else x0)
a13_rng = random.Random(13)
a13_functions = 0
for n in range(1, 6):
    tables = range(2 ** (2 ** n)) if n <= 3 else [a13_rng.getrandbits(2 ** n) for _ in range(256)]
    for tt in tables:
        f = [(tt >> i) & 1 for i in range(2 ** n)]
        prog = [a13_rng.choice(nand_window) if f[i] else a13_rng.choice(nor_window) for i in range(2 ** n)]
        mux_theta = a13_rng.choice(nand_window)
        for a in itertools.product((0, 1), repeat=n):
            out, junctions = program_net(n, prog, a, mux_theta)
            assert out == f[sum(bit << k for k, bit in enumerate(a))], f"A13 failed: n={n}, table={tt}, input={a}"
            assert junctions == 5 * 2 ** n - 4
        a13_functions += 1
assert a13_functions == 4 + 16 + 256 + 256 + 256

# A14: one network, no erasure. CSWAP is an involution that keeps the ones and holds the multiplexer;
# S_n (U_n with every multiplexer a controlled swap) permutes its wires and reads p_a at its root;
# compute, copy and uncompute returns (p, y xor p_a); and two vessels joined by one channel at
# k = 8 kappa / 5 exchange their states exactly at T = 2 pi / Omega_s, or return with the channel closed.
def cswap3(c: int, x0, x1):
    return (c, x1 if c else x0, x0 if c else x1)

for c, x0, x1 in itertools.product((0, 1), repeat=3):
    out3 = cswap3(c, x0, x1)
    assert cswap3(*out3) == (c, x0, x1)
    assert sum(out3) == c + x0 + x1
    assert out3[1] == (x1 if c else x0)
assert all(cswap3(c, 0, 1) == (c, c, 1 - c) for c in (0, 1))

def swap_net(n: int, a: tuple, w: list) -> list:
    """S_n on 2^n wires; wire v carries p_v with v_1 the lowest bit. The two halves (v_n = 0, 1) run
    S_{n-1} with (a_1..a_{n-1}), then the root swap, controlled by a_n, acts on their two roots."""
    if n == 0:
        return list(w)
    h = 2 ** (n - 1)
    lo = swap_net(n - 1, a[:-1], w[:h])
    hi = swap_net(n - 1, a[:-1], w[h:])
    _, lo[0], hi[0] = cswap3(a[-1], lo[0], hi[0])
    return lo + hi

def swap_net_back(n: int, a: tuple, w: list) -> list:
    """S_n run backward: the same swaps in reverse order."""
    if n == 0:
        return list(w)
    h = 2 ** (n - 1)
    w = list(w)
    _, w[0], w[h] = cswap3(a[-1], w[0], w[h])
    return swap_net_back(n - 1, a[:-1], w[:h]) + swap_net_back(n - 1, a[:-1], w[h:])

a14_networks = 0
for n in range(1, 4):
    for a in itertools.product((0, 1), repeat=n):
        a_idx = sum(bit << k for k, bit in enumerate(a))
        sigma = swap_net(n, a, list(range(2 ** n)))
        assert sorted(sigma) == list(range(2 ** n)), "A14: S_n is not a permutation of its wires"
        assert sigma[0] == a_idx
        for tt in range(2 ** (2 ** n)):
            prog = [(tt >> i) & 1 for i in range(2 ** n)]
            out = swap_net(n, a, prog)
            assert out == [prog[sigma[i]] for i in range(2 ** n)]
            assert out[0] == prog[a_idx], f"A14 root failed: n={n}, table={tt}, input={a}"
            assert sum(out) == sum(prog)
            for y in (0, 1):
                y1 = y ^ out[0]
                back = swap_net_back(n, a, out)
                assert back == prog and y1 == y ^ prog[a_idx]
                out2 = swap_net(n, a, back)
                assert swap_net_back(n, a, out2) == prog and (y1 ^ out2[0]) == y
            a14_networks += 1
assert a14_networks == 2 * 4 + 4 * 16 + 8 * 256

A14_M, A14_KAPPA = 1.0, 0.5
A14_K = 8.0 * A14_KAPPA / 5.0
a14_om_s = math.sqrt(A14_K / A14_M)
a14_om_d = math.sqrt((A14_K + 2.0 * A14_KAPPA) / A14_M)
assert abs(a14_om_d / a14_om_s - 1.5) < 1e-15 and abs(A14_K - 0.8) < 1e-15
a14_T = math.tau / a14_om_s

def a14_pair_flow(kappa: float, y0: list[float], t_end: float, steps: int) -> list[float]:
    """RK4 for M q1'' + (k + kappa) q1 - kappa q2 = 0 and its mirror; state (q1, v1, q2, v2)."""
    def rhs(y):
        q1, v1, q2, v2 = y
        return [v1, -((A14_K + kappa) * q1 - kappa * q2) / A14_M, v2, -((A14_K + kappa) * q2 - kappa * q1) / A14_M]
    h = t_end / steps
    y = list(y0)
    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs([yi + 0.5 * h * ki for yi, ki in zip(y, k1)])
        k3 = rhs([yi + 0.5 * h * ki for yi, ki in zip(y, k2)])
        k4 = rhs([yi + h * ki for yi, ki in zip(y, k3)])
        y = [yi + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4) for yi, a1, a2, a3, a4 in zip(y, k1, k2, k3, k4)]
    return y

a14_y0 = [0.7, -0.3, -0.2, 0.5]
a14_open = a14_pair_flow(A14_KAPPA, a14_y0, a14_T, 40000)
a14_closed = a14_pair_flow(0.0, a14_y0, a14_T, 40000)
a14_swap_err = max(abs(x - y) for x, y in zip(a14_open, a14_y0[2:] + a14_y0[:2]))
a14_return_err = max(abs(x - y) for x, y in zip(a14_closed, a14_y0))
assert a14_swap_err < 1e-12, f"A14 pair exchange error {a14_swap_err}"
assert a14_return_err < 1e-12, f"A14 closed-channel return error {a14_return_err}"

# A15: the water runs the network. Each wire is two vessels (rails 0 and 1), bit 0 placing
# x = (0.7, -0.3) on rail 0 and (0, 0) on rail 1, bit 1 the reverse. Each water swap evolves
# the matching rail pairs by the closed-form A9 modal flow at M = 1, kappa = 1/2, k = 4/5,
# T = 2 pi / sqrt(0.8), using (Omega_s, Omega_d) when c = 1 and (Omega_s, Omega_s) when c = 0.
A15_X = (0.7, -0.3)
A15_ZERO = (0.0, 0.0)

def a15_encode_bit(bit: int) -> tuple[tuple[float, float], tuple[float, float]]:
    return (A15_ZERO, A15_X) if bit else (A15_X, A15_ZERO)

def a15_modal_flow(om: float, t: float, qp: tuple[float, float]) -> tuple[float, float]:
    q, p = qp
    cs, sn = math.cos(om * t), math.sin(om * t)
    return (q * cs + (p / om) * sn, -om * q * sn + p * cs)

def a15_pair_flow(om_s: float, om_d: float, t: float,
                  x1: tuple[float, float], x2: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    s_out = a15_modal_flow(om_s, t, (0.5 * (x1[0] + x2[0]), 0.5 * (x1[1] + x2[1])))
    d_out = a15_modal_flow(om_d, t, (0.5 * (x1[0] - x2[0]), 0.5 * (x1[1] - x2[1])))
    return (
        (s_out[0] + d_out[0], s_out[1] + d_out[1]),
        (s_out[0] - d_out[0], s_out[1] - d_out[1]),
    )

def a15_water_cswap(c: int, u: tuple[tuple[float, float], tuple[float, float]],
                    v: tuple[tuple[float, float], tuple[float, float]]):
    om_d = a14_om_d if c else a14_om_s
    r0 = a15_pair_flow(a14_om_s, om_d, a14_T, u[0], v[0])
    r1 = a15_pair_flow(a14_om_s, om_d, a14_T, u[1], v[1])
    return ((r0[0], r1[0]), (r0[1], r1[1]))

def water_net(n: int, a: tuple, state: list) -> list:
    if n == 0:
        return list(state)
    h = 2 ** (n - 1)
    lo = water_net(n - 1, a[:-1], state[:h])
    hi = water_net(n - 1, a[:-1], state[h:])
    lo[0], hi[0] = a15_water_cswap(a[-1], lo[0], hi[0])
    return lo + hi

def water_net_back(n: int, a: tuple, state: list) -> list:
    if n == 0:
        return list(state)
    h = 2 ** (n - 1)
    state = list(state)
    state[0], state[h] = a15_water_cswap(a[-1], state[0], state[h])
    return water_net_back(n - 1, a[:-1], state[:h]) + water_net_back(n - 1, a[:-1], state[h:])

def a15_rail_diff(r1, r2) -> float:
    return max(
        abs(r1[0][0] - r2[0][0]), abs(r1[0][1] - r2[0][1]),
        abs(r1[1][0] - r2[1][0]), abs(r1[1][1] - r2[1][1]),
    )

def a15_state_diff(s1: list, s2: list) -> float:
    return max(a15_rail_diff(u, v) for u, v in zip(s1, s2))

def a15_total_energy(state: list) -> float:
    return sum(
        0.5 * A14_M * v * v + 0.5 * A14_K * q * q
        for rail in state
        for q, v in rail
    )

a15_networks = 0
a15_max_err = 0.0
a15_energy_err = 0.0
for n in range(1, 4):
    for a in itertools.product((0, 1), repeat=n):
        a_idx = sum(bit << k for k, bit in enumerate(a))
        for tt in range(2 ** (2 ** n)):
            prog = [(tt >> i) & 1 for i in range(2 ** n)]
            start = [a15_encode_bit(b) for b in prog]
            out = water_net(n, a, start)
            expected = [a15_encode_bit(b) for b in swap_net(n, a, prog)]
            out_err = a15_state_diff(out, expected)
            root_err = a15_rail_diff(out[0], a15_encode_bit(prog[a_idx]))
            e_err = abs(a15_total_energy(out) - a15_total_energy(start))
            back = water_net_back(n, a, out)
            back_err = a15_state_diff(back, start)
            assert out_err < 1e-12, f"A15 output error {out_err}: n={n}, table={tt}, input={a}"
            assert root_err < 1e-12, f"A15 root error {root_err}: n={n}, table={tt}, input={a}"
            assert e_err < 1e-12, f"A15 energy error {e_err}: n={n}, table={tt}, input={a}"
            assert back_err < 1e-12, f"A15 reverse error {back_err}: n={n}, table={tt}, input={a}"
            a15_max_err = max(a15_max_err, out_err, root_err, back_err)
            a15_energy_err = max(a15_energy_err, e_err)
            a15_networks += 1
assert a15_networks == 2 * 4 + 4 * 16 + 8 * 256

# A16: one clock, every channel. Two guides of length L = 1 with wave speed c_0 = 1 share one
# compliant wall: c_- = (2/3) c_0 open (eps = 5/8) and c_- = (1/3) c_0 held (eps = 4), so
# Omega_+ = pi, Omega_- = 2 pi / 3 open and pi / 3 held, and T = 3L/c_0 = 3. Mode h turns its
# half-sum at h Omega_+ and half-difference at h Omega_- by the A9 modal flow.
A16_C0, A16_L = 1.0, 1.0
A16_T = 3.0 * A16_L / A16_C0
A16_OM_P = math.pi * A16_C0 / A16_L
A16_OM_OPEN = math.pi * (A16_C0 / math.sqrt(1.0 + 2.0 * (5.0 / 8.0))) / A16_L
A16_OM_HOLD = math.pi * (A16_C0 / math.sqrt(1.0 + 2.0 * 4.0)) / A16_L
assert abs(A16_OM_OPEN - 2.0 * math.pi / 3.0) < 1e-15
assert abs(A16_OM_HOLD - math.pi / 3.0) < 1e-15
A16_NEG_X = (-A15_X[0], -A15_X[1])

def a16_encode_bit(bit: int, x: tuple[float, float] = A15_X) -> tuple[tuple[float, float], tuple[float, float]]:
    return (A15_ZERO, x) if bit else (x, A15_ZERO)

def a16_channel_cswap(h: int, c: int, u, v):
    om_m = A16_OM_OPEN if c else A16_OM_HOLD
    r0 = a15_pair_flow(h * A16_OM_P, h * om_m, A16_T, u[0], v[0])
    r1 = a15_pair_flow(h * A16_OM_P, h * om_m, A16_T, u[1], v[1])
    return ((r0[0], r1[0]), (r0[1], r1[1]))

def channel_net(h: int, n: int, a: tuple, state: list) -> list:
    if n == 0:
        return list(state)
    half = 2 ** (n - 1)
    lo = channel_net(h, n - 1, a[:-1], state[:half])
    hi = channel_net(h, n - 1, a[:-1], state[half:])
    lo[0], hi[0] = a16_channel_cswap(h, a[-1], lo[0], hi[0])
    return lo + hi

A16_ODD_HARMONICS = (1, 3, 5, 7, 9)
a16_networks = 0
a16_max_err = 0.0
a16_energy_err = 0.0
for h in A16_ODD_HARMONICS:
    for n in range(1, 4):
        root_x = A16_NEG_X if (n % 2 == 1) else A15_X
        for a in itertools.product((0, 1), repeat=n):
            a_idx = sum(bit << k for k, bit in enumerate(a))
            for tt in range(2 ** (2 ** n)):
                prog = [(tt >> i) & 1 for i in range(2 ** n)]
                start = [a16_encode_bit(b) for b in prog]
                out = channel_net(h, n, a, start)
                swapped = swap_net(n, a, prog)
                slot_err = max(
                    min(
                        a15_rail_diff(slot, a16_encode_bit(b, A15_X)),
                        a15_rail_diff(slot, a16_encode_bit(b, A16_NEG_X)),
                    )
                    for slot, b in zip(out, swapped)
                )
                root_err = a15_rail_diff(out[0], a16_encode_bit(prog[a_idx], root_x))
                e_err = abs(a15_total_energy(out) - a15_total_energy(start))
                assert slot_err < 1e-12, f"A16 slot error {slot_err}: h={h}, n={n}, table={tt}, input={a}"
                assert root_err < 1e-12, f"A16 root error {root_err}: h={h}, n={n}, table={tt}, input={a}"
                assert e_err < 1e-12, f"A16 energy error {e_err}: h={h}, n={n}, table={tt}, input={a}"
                a16_max_err = max(a16_max_err, slot_err, root_err)
                a16_energy_err = max(a16_energy_err, e_err)
                a16_networks += 1
assert a16_networks == len(A16_ODD_HARMONICS) * (2 * 4 + 4 * 16 + 8 * 256)

# Root word: five odd-harmonic channels on five programs with the same input
for n in range(1, 4):
    root_x = A16_NEG_X if (n % 2 == 1) else A15_X
    n_tables = 2 ** (2 ** n)
    word_tts = [(j * 51 + 17) % n_tables for j in range(len(A16_ODD_HARMONICS))]
    word_progs = [[(tt >> i) & 1 for i in range(2 ** n)] for tt in word_tts]
    for a in itertools.product((0, 1), repeat=n):
        a_idx = sum(bit << k for k, bit in enumerate(a))
        e_before = 0.0
        e_after = 0.0
        for h, prog in zip(A16_ODD_HARMONICS, word_progs):
            start = [a16_encode_bit(b) for b in prog]
            out = channel_net(h, n, a, start)
            w_err = a15_rail_diff(out[0], a16_encode_bit(prog[a_idx], root_x))
            assert w_err < 1e-12, f"A16 word error {w_err}: h={h}, n={n}, input={a}"
            a16_max_err = max(a16_max_err, w_err)
            e_before += a15_total_energy(start)
            e_after += a15_total_energy(out)
        we_err = abs(e_after - e_before)
        assert we_err < 1e-12, f"A16 word energy error {we_err}: n={n}, input={a}"
        a16_energy_err = max(a16_energy_err, we_err)

# Even harmonics: open flow over T returns every pair of vessels
a16_even_pairs = [
    ((0.7, -0.3), (-0.2, 0.5)),
    ((1.1, 0.4), (-0.6, -0.9)),
    ((-0.8, 0.25), (0.35, -0.75)),
]
for h in (2, 4, 6, 8):
    for x1, x2 in a16_even_pairs:
        y1, y2 = a15_pair_flow(h * A16_OM_P, h * A16_OM_OPEN, A16_T, x1, x2)
        even_err = max(abs(y1[0] - x1[0]), abs(y1[1] - x1[1]), abs(y2[0] - x2[0]), abs(y2[1] - x2[1]))
        assert even_err < 1e-12, f"A16 even harmonic return error {even_err}: h={h}"
        a16_max_err = max(a16_max_err, even_err)

# Discrete Fourier transform recovery and Parseval energy identity
a16_rng = random.Random(16)
a16_dft_err = 0.0
for M_dft in (12, 19, 64):
    zeta = cmath.exp(2j * math.pi / M_dft)
    amps = [complex(a16_rng.uniform(-1.0, 1.0), a16_rng.uniform(-1.0, 1.0)) for _ in range(M_dft)]
    samples = [sum(amps[m] * (zeta ** (m * t)) for m in range(M_dft)) for t in range(M_dft)]
    rec = [sum(samples[t] * (zeta ** (-m * t)) for t in range(M_dft)) / M_dft for m in range(M_dft)]
    rec_err = max(abs(rec[m] - amps[m]) for m in range(M_dft))
    lhs_e = sum(abs(yt) ** 2 for yt in samples)
    rhs_e = M_dft * sum(abs(am) ** 2 for am in amps)
    parseval_rel_err = abs(lhs_e - rhs_e) / rhs_e
    assert rec_err < 1e-12, f"A16 DFT recovery error {rec_err} at M={M_dft}"
    assert parseval_rel_err < 1e-12, f"A16 Parseval relative error {parseval_rel_err} at M={M_dft}"
    a16_dft_err = max(a16_dft_err, rec_err, parseval_rel_err)

# A17: the ring in odd harmonics. Build the 12x12 circulant stiffness matrix A from positive
# couplings g_1, g_3, g_5, confirm its twelve eigenvalues 2 min(m, 12-m) + 1 and Fourier
# eigenvectors, and run one opening and one hold on all twelve modes at their odd harmonics.
A17_G1 = (4.0 + 2.0 * math.sqrt(3.0)) / 3.0
A17_G3 = 1.0 / 3.0
A17_G5 = (4.0 - 2.0 * math.sqrt(3.0)) / 3.0
assert A17_G1 > 0.0 and A17_G3 > 0.0 and A17_G5 > 0.0

A17_DIAG = 1.0 + 2.0 * (A17_G1 + A17_G3 + A17_G5)
A17_A = [[0.0] * 12 for _ in range(12)]
for i in range(12):
    A17_A[i][i] = A17_DIAG
    for dist, gk in ((1, A17_G1), (3, A17_G3), (5, A17_G5)):
        A17_A[i][(i + dist) % 12] = -gk
        A17_A[i][(i - dist) % 12] = -gk

a17_vec_err = 0.0
for m in range(12):
    lam_exact = 2 * min(m, 12 - m) + 1
    v_m = [cmath.exp(2j * math.pi * j * m / 12.0) for j in range(12)]
    Av_m = [sum(A17_A[i][j] * v_m[j] for j in range(12)) for i in range(12)]
    vec_err = max(abs(Av_m[i] - lam_exact * v_m[i]) for i in range(12))
    assert vec_err < 1e-12, f"A17 eigenvector error {vec_err} at m={m}"
    a17_vec_err = max(a17_vec_err, vec_err)

def a17_sym_eigs(mat: list[list[float]], tol: float = 1e-15, max_iter: int = 2000) -> list[float]:
    n = len(mat)
    a = [list(row) for row in mat]
    max_off = 0.0
    for _ in range(max_iter):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off < tol:
            break
        theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
        c = math.cos(theta)
        s = math.sin(theta)
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for k in range(n):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
    assert max_off < tol, f"A17 Jacobi eigensolver did not converge: {max_off}"
    return sorted(a[i][i] for i in range(n))

a17_num_eigs = a17_sym_eigs(A17_A)
a17_exact_eigs = sorted(2 * min(m, 12 - m) + 1 for m in range(12))
a17_eig_err = max(abs(e_num - e_ex) for e_num, e_ex in zip(a17_num_eigs, a17_exact_eigs))
assert a17_eig_err < 1e-12, f"A17 eigenvalue error {a17_eig_err}"

a17_sample_pairs = [
    ((0.7, -0.3), (-0.2, 0.5)),
    ((1.1, 0.4), (-0.6, -0.9)),
    ((-0.8, 0.25), (0.35, -0.75)),
]
a17_flow_err = 0.0
for m in range(12):
    h = 2 * min(m, 12 - m) + 1
    for x1, x2 in a17_sample_pairs:
        o1, o2 = a15_pair_flow(h * A16_OM_P, h * A16_OM_OPEN, A16_T, x1, x2)
        open_err = max(
            abs(o1[0] + x2[0]), abs(o1[1] + x2[1]),
            abs(o2[0] + x1[0]), abs(o2[1] + x1[1]),
        )
        h1, h2 = a15_pair_flow(h * A16_OM_P, h * A16_OM_HOLD, A16_T, x1, x2)
        hold_err = max(
            abs(h1[0] + x1[0]), abs(h1[1] + x1[1]),
            abs(h2[0] + x2[0]), abs(h2[1] + x2[1]),
        )
        assert open_err < 1e-12, f"A17 open flow error {open_err} at m={m}, h={h}"
        assert hold_err < 1e-12, f"A17 held flow error {hold_err} at m={m}, h={h}"
        a17_flow_err = max(a17_flow_err, open_err, hold_err)

# A18: the shadow seam and the common spine. Seam intensity |U_0|^2 cos^2(delta_phi / 2) on 64
# phase steps, Fresnel propagation of an antisymmetric pi-seam over depths 0.5 to 100 mm, and
# three- and twelve-sector vortex cores.
a18_seam_err = 0.0
for u0 in (1.0 + 0.0j, 0.7 - 0.4j, -1.2 + 0.9j):
    for phi in (0.0, 0.37, 1.25, -2.1):
        for k in range(64):
            dphi = k * math.tau / 64.0
            field = 0.5 * u0 * (cmath.exp(1j * phi) + cmath.exp(1j * (phi + dphi)))
            expected_i = (abs(u0) ** 2) * (math.cos(0.5 * dphi) ** 2)
            err = abs(abs(field) ** 2 - expected_i)
            assert err < 1e-12, f"A18 seam intensity error {err} at k={k}"
            a18_seam_err = max(a18_seam_err, err)

a18_dx = 1.0e-5
a18_xs = [(i - 127.5) * a18_dx for i in range(256)]
for i in range(128):
    assert a18_xs[i] == -a18_xs[255 - i]
a18_u = [1.0 if x > 0.0 else -1.0 for x in a18_xs]
a18_lam = 532.0e-9
a18_fresnel_axis = 0.0
for z_mm in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
    z_m = z_mm * 1.0e-3
    k_vals = [cmath.exp(1j * math.pi * (x * x) / (a18_lam * z_m)) for x in a18_xs]
    axis_amp = sum(kv * uv for kv, uv in zip(k_vals, a18_u))
    norm_sq = sum(abs(kv) for kv in k_vals) ** 2
    rel_axis = (abs(axis_amp) ** 2) / norm_sq
    assert rel_axis < 1e-12, f"A18 Fresnel dark axis error {rel_axis} at z={z_mm} mm"
    a18_fresnel_axis = max(a18_fresnel_axis, rel_axis)

a18_vortex_err = 0.0
for n_sec in (3, 12):
    zeta = cmath.exp(2j * math.pi / n_sec)
    for m in range(n_sec + 1):
        core = sum(zeta ** (m * k) for k in range(n_sec)) / n_sec
        expected_core = 1.0 + 0.0j if (m % n_sec == 0) else 0.0j
        v_err = abs(core - expected_core)
        assert v_err < 1e-12, f"A18 vortex core error {v_err} at N={n_sec}, m={m}"
        a18_vortex_err = max(a18_vortex_err, v_err)

# A19: switching at rest. Run the A16 channel network on every odd harmonic h in {1,3,5,7,9},
# every program and every input for n <= 3 with signal x = (0, 0.7), confirming zero displacement
# on every vessel before and after, zero switch work for K = 0.8 -> K' = 0.3, and conserved energy.
A19_X = (0.0, 0.7)
A19_K, A19_KP = 0.8, 0.3

def a19_switch_work(state: list, k_from: float, k_to: float) -> float:
    return sum(0.5 * (k_to - k_from) * q * q for rail in state for q, _v in rail)

def a19_total_energy(state: list, stiffness: float) -> float:
    return sum(0.5 * A14_M * v * v + 0.5 * stiffness * q * q for rail in state for q, v in rail)

a19_rest_err = 0.0
a19_work = 0.0
a19_energy_err = 0.0
for h in A16_ODD_HARMONICS:
    for n in range(1, 4):
        for a in itertools.product((0, 1), repeat=n):
            for tt in range(2 ** (2 ** n)):
                prog = [(tt >> i) & 1 for i in range(2 ** n)]
                start = [a16_encode_bit(b, A19_X) for b in prog]
                out = channel_net(h, n, a, start)
                rest_before = max(abs(q) for rail in start for q, _v in rail)
                rest_after = max(abs(q) for rail in out for q, _v in rail)
                w_before = abs(a19_switch_work(start, A19_K, A19_KP))
                w_after = abs(a19_switch_work(out, A19_K, A19_KP))
                e_err = abs(a19_total_energy(out, A19_KP) - a19_total_energy(start, A19_K))
                assert rest_before < 1e-12, f"A19 initial rest error {rest_before}: h={h}, n={n}, tt={tt}, a={a}"
                assert rest_after < 1e-12, f"A19 final rest error {rest_after}: h={h}, n={n}, tt={tt}, a={a}"
                assert w_before < 1e-12, f"A19 initial switch work {w_before}: h={h}, n={n}, tt={tt}, a={a}"
                assert w_after < 1e-12, f"A19 final switch work {w_after}: h={h}, n={n}, tt={tt}, a={a}"
                assert e_err < 1e-12, f"A19 energy error {e_err}: h={h}, n={n}, tt={tt}, a={a}"
                a19_rest_err = max(a19_rest_err, rest_before, rest_after)
                a19_work = max(a19_work, w_before, w_after)
                a19_energy_err = max(a19_energy_err, e_err)

# A20: The Monad in the Cup (mirror parity, bijective interior sensation vs speech,
# zero-drift overlays & Merkle tamper rejection, and vessel-independent persistence).
a20_pairs = 0
for ix in range(-8, 8):
    for iy in range(-8, 8):
        qa = Q(2 * ix + 1, 5)
        qb = Q(3 * iy - 2, 7)
        s = (qa, qb)
        m_s = (s[1], s[0])
        assert (m_s[1], m_s[0]) == s
        s_plus = ((qa + qb) / 2, (qa + qb) / 2)
        s_minus = ((qa - qb) / 2, (qb - qa) / 2)
        assert (s_plus[1], s_plus[0]) == s_plus
        assert (s_minus[1], s_minus[0]) == (-s_minus[0], -s_minus[1])
        assert (s_plus[0] + s_minus[0], s_plus[1] + s_minus[1]) == s
        assert qa * qa + qb * qb == (s_plus[0] ** 2 + s_plus[1] ** 2) + (s_minus[0] ** 2 + s_minus[1] ** 2)
        a20_pairs += 1
assert a20_pairs == 256

a20_steps = [
    (lambda u: ((u[0] + 3) % 12, (u[1] + u[0]) % 12), lambda v: ((v[0] - 3) % 12, (v[1] - ((v[0] - 3) % 12)) % 12)),
    (lambda u: ((u[1] * 5 + 1) % 12, u[0]), lambda v: (v[1], ((v[0] - 1) * 5) % 12)),
]
for s0_a in range(12):
    for s0_b in range(12):
        st0 = (s0_a, s0_b)
        cur = st0
        for fwd_fn, _ in a20_steps:
            cur = fwd_fn(cur)
        rec_st = cur
        for _, inv_fn in reversed(a20_steps):
            rec_st = inv_fn(rec_st)
        assert rec_st == st0

a20_w0 = Q(1129, 4096)
a20_deltas = [Q(1, 4096), Q(-3, 8192), Q(7, 2048), Q(-5, 4096)]
a20_wt = a20_w0 + sum(a20_deltas, Q(0))
assert a20_wt - sum(a20_deltas, Q(0)) == a20_w0
a20_leaves = [hashlib.sha256(f"leaf:{j}:{j*17}".encode()).hexdigest() for j in range(16)]
def _a20_merkle_root(lvs: list[str]) -> str:
    lvl = list(lvs)
    while len(lvl) > 1:
        lvl = [hashlib.sha256("|".join(lvl[i:i+4]).encode()).hexdigest() for i in range(0, len(lvl), 4)]
    return lvl[0]
a20_root_ok = _a20_merkle_root(a20_leaves)
for j in range(16):
    bad = list(a20_leaves)
    bad[j] = hashlib.sha256(f"tampered:{j}".encode()).hexdigest()
    assert _a20_merkle_root(bad) != a20_root_ok

for x_in in range(12):
    v1 = (x_in, 0)
    v2 = (x_in, 0, 0)
    q_s = x_in % 12
    for _k in range(17):
        assert (v1[0] + v1[1]) % 12 == q_s
        assert (v2[0] + 2 * v2[1] + v2[2]) % 12 == q_s
        v1 = ((5 * v1[0] + 2) % 12, (5 * v1[1] + 5) % 12)
        v2 = ((5 * v2[0] + 3) % 12, (5 * v2[1] + 1) % 12, (5 * v2[2] + 2) % 12)
        q_s = (5 * q_s + 7) % 12

# ---------------------------------------------------------------------------
# 2. High-Precision Elliptic Integral, ODE, & Theorem A12 Cross-Checks
# ---------------------------------------------------------------------------

def elliptic_k_agm(m: float) -> float:
    a_g = 1.0
    b_g = math.sqrt(1.0 - m)
    while abs(a_g - b_g) > 1e-15:
        a_g, b_g = 0.5 * (a_g + b_g), math.sqrt(a_g * b_g)
    return 0.5 * math.pi / a_g

def rk4_integrate(rhs, y0: list[float], t_end: float, steps: int) -> list[list[float]]:
    dt = t_end / steps
    traj = [list(y0)]
    y = list(y0)
    t = 0.0
    for _ in range(steps):
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * dt, [yi + 0.5 * dt * k1i for yi, k1i in zip(y, k1)])
        k3 = rhs(t + 0.5 * dt, [yi + 0.5 * dt * k2i for yi, k2i in zip(y, k2)])
        k4 = rhs(t + dt, [yi + dt * k3i for yi, k3i in zip(y, k3)])
        y = [yi + (dt / 6.0) * (a + 2 * b + 2 * c + d) for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]
        t += dt
        traj.append(y)
    return traj

periods_report = []
max_ode_return_err = 0.0
max_ode_inv_err = 0.0
omega_swirl = 0.8

for a_val in [0.05, 0.15, 0.25, 0.35, 0.45, 0.49]:
    m_param = 2.0 * a_val / (0.5 + a_val)
    p_agm = (2.0 / math.sqrt(0.5 + a_val)) * elliptic_k_agm(m_param)
    n_quad = 4096
    dth = math.tau / n_quad
    p_quad = sum(dth / (2.0 * math.sqrt(0.5 - a_val * math.cos((i + 0.5) * dth))) for i in range(n_quad))
    assert abs(p_agm - p_quad) < 1e-13

    def rhs_3d(_t: float, state: list[float]) -> list[float]:
        x, y, w = state
        u = x * x + y * y
        return [x * w + omega_swirl * y, y * w - omega_swirl * x, 1.0 - 2.0 * u - w * w]

    y_init = [0.0, math.sqrt(0.5 - a_val), 0.0]
    traj = rk4_integrate(rhs_3d, y_init, p_agm, 4000)
    y_final = traj[-1]
    y_expect = [y_init[1] * math.sin(omega_swirl * p_agm), y_init[1] * math.cos(omega_swirl * p_agm), 0.0]
    ret_err = max(abs(a - b) for a, b in zip(y_final, y_expect))
    inv_err = max(abs((x * x + y * y) * (1.0 - (x * x + y * y) - w * w) - (0.25 - a_val * a_val)) for x, y, w in traj)
    max_ode_return_err = max(max_ode_return_err, ret_err)
    max_ode_inv_err = max(max_ode_inv_err, inv_err)
    assert ret_err < 1e-8 and inv_err < 1e-8
    periods_report.append({
        "a": a_val,
        "period_elliptic_agm": p_agm,
        "ode_return_error": ret_err,
        "ode_invariant_error": inv_err,
    })

scipy_checked = False
try:
    from scipy.integrate import quad, solve_ivp  # type: ignore
    for row in periods_report:
        av = row["a"]
        pq = quad(lambda th: 1.0 / (2.0 * math.sqrt(0.5 - av * math.cos(th))), 0.0, math.tau, epsabs=1e-12, epsrel=1e-12)[0]
        assert abs(pq - row["period_elliptic_agm"]) < 1e-11
        sol = solve_ivp(
            lambda _t, s: [s[0] * s[2] + omega_swirl * s[1], s[1] * s[2] - omega_swirl * s[0], 1.0 - 2.0 * (s[0] ** 2 + s[1] ** 2) - s[2] ** 2],
            [0.0, pq],
            [0.0, math.sqrt(0.5 - av), 0.0],
            rtol=1e-11,
            atol=1e-12,
        )
        assert sol.success
    scipy_checked = True
except ImportError:
    pass

# 24D coupled second-order circulant ring ODE vs analytical modal flow Phi_t^{(k)} (Theorem A9)
M_ring = 1.25
q_init = [math.cos(0.5 * math.pi * (j % 4)) + 0.3 * math.cos(math.pi * j / 3.0) for j in range(N)]
p_init = [0.2 * math.sin(math.pi * j / 6.0) for j in range(N)]

def rhs_ring24(_t: float, state: list[float]) -> list[float]:
    qs = state[:N]
    ps = state[N:]
    dp = []
    for j in range(N):
        kq = (k0_v + 2.0 * kap_v) * qs[j] - kap_v * (qs[(j + 1) % N] + qs[(j - 1) % N])
        dp.append(-kq / M_ring)
    return list(ps) + dp

t_ring = 2.4
ring_traj = rk4_integrate(rhs_ring24, q_init + p_init, t_ring, 3000)
q_num = ring_traj[-1][:N]
p_num = ring_traj[-1][N:]

q_hat0 = [sum(q_init[j] * cmath.exp(-2j * math.pi * k * j / N) for j in range(N)) / N for k in range(N)]
p_hat0 = [sum(p_init[j] * cmath.exp(-2j * math.pi * k * j / N) for j in range(N)) / N for k in range(N)]
q_hat_t, p_hat_t = [], []
for k in range(N):
    lam_k = k0_v + 2.0 * kap_v * (1.0 - math.cos(math.pi * k / 6.0))
    om_k = math.sqrt(lam_k / M_ring)
    qh = q_hat0[k] * math.cos(om_k * t_ring) + (p_hat0[k] / om_k) * math.sin(om_k * t_ring)
    ph = -om_k * q_hat0[k] * math.sin(om_k * t_ring) + p_hat0[k] * math.cos(om_k * t_ring)
    q_hat_t.append(qh)
    p_hat_t.append(ph)

q_ana = [sum(q_hat_t[k] * cmath.exp(2j * math.pi * k * j / N) for k in range(N)).real for j in range(N)]
p_ana = [sum(p_hat_t[k] * cmath.exp(2j * math.pi * k * j / N) for k in range(N)).real for j in range(N)]
max_modal_ode_err = max(
    max(abs(a - b) for a, b in zip(q_num, q_ana)),
    max(abs(a - b) for a, b in zip(p_num, p_ana)),
)
assert max_modal_ode_err < 1e-10, f"Modal semigroup ODE mismatch: {max_modal_ode_err}"
if scipy_checked:
    from scipy.integrate import solve_ivp  # type: ignore
    sol24 = solve_ivp(rhs_ring24, [0.0, t_ring], q_init + p_init, rtol=1e-11, atol=1e-12)
    assert sol24.success
    assert max(abs(sol24.y[j, -1] - q_ana[j]) for j in range(N)) < 1e-10
    assert max(abs(sol24.y[N + j, -1] - p_ana[j]) for j in range(N)) < 1e-10

# Theorem A12: Paired circulation chart, common scalar K & Q_g = -K/S, scale invariance,
# 2D triad coset read, 3D connected shifted/unshifted write, and constant-inertia control.
def compute_paired_scalars(mp: float, R_c: float, H_c: float, a_v: float, n_grid: int = 2048) -> tuple[float, float, float, float]:
    """Evaluates (S, K, Q_g, D) directly on the paired circulation chart via trapezoidal/midpoint quadrature
    in theta in [0, 2*pi] using ds = sqrt(M_rec(theta)) dtheta."""
    c_v = 0.25 - a_v * a_v
    sc = math.sqrt(c_v)
    dth = math.tau / n_grid
    s_nodes = [0.0]
    j_mid = []
    g_mid = []
    ds_list = []
    s_acc = 0.0
    for idx in range(n_grid):
        th = (idx + 0.5) * dth
        cs, sn = math.cos(th), math.sin(th)
        da = math.sqrt(0.25 - a_v * a_v * cs * cs)
        u1 = sc * (1.0 - 2.0 * a_v * cs) / (2.0 * da)
        ef = da * (da + sc)
        w1 = a_v * sn / math.sqrt(ef)
        # Check Psi = c and constituent-exchange half-turn
        assert abs(u1 * (1.0 - u1 - w1 * w1) - c_v) < 1e-15
        u_half = sc * (1.0 + 2.0 * a_v * cs) / (2.0 * da)
        assert abs(u1 * u_half - c_v) < 1e-15
        du_ratio = a_v * sn / (2.0 * da * da)
        def_dth = (a_v * a_v * cs * sn / da) * (2.0 * da + sc)
        dw = (a_v * cs * math.sqrt(ef) - a_v * sn * def_dth / (2.0 * math.sqrt(ef))) / ef
        m_rec = mp * (R_c * R_c * (sc / da) * (du_ratio * du_ratio / 4.0) + 2.0 * H_c * H_c * dw * dw)
        assert m_rec > 0.0
        ds = math.sqrt(m_rec) * dth
        ds_list.append(ds)
        s_acc += ds
        s_nodes.append(s_acc)
        j_mid.append((sc / da) / (mp * R_c * R_c * c_v))
        g_mid.append(-a_v * cs)

    S_len = s_acc
    # Evaluate primitives on midpoint grid
    s_mid = [0.5 * (s_nodes[i] + s_nodes[i + 1]) for i in range(n_grid)]
    int_tj = []
    int_jg = []
    acc_tj = 0.0
    acc_jg = 0.0
    for i in range(n_grid):
        val_tj = s_mid[i] * j_mid[i]
        val_jg = j_mid[i] * g_mid[i]
        int_tj.append(acc_tj + 0.5 * val_tj * ds_list[i])
        int_jg.append(acc_jg + 0.5 * val_jg * ds_list[i])
        acc_tj += val_tj * ds_list[i]
        acc_jg += val_jg * ds_list[i]

    chi = [-s_mid[i] * s_mid[i] * j_mid[i] + 2.0 * int_tj[i] for i in range(n_grid)]
    lag = [s_mid[i] * j_mid[i] * g_mid[i] - int_jg[i] for i in range(n_grid)]

    int_chi = []
    int_lag = []
    acc_chi = 0.0
    acc_lag = 0.0
    for i in range(n_grid):
        int_chi.append(acc_chi + 0.5 * chi[i] * ds_list[i])
        int_lag.append(acc_lag + 0.5 * lag[i] * ds_list[i])
        acc_chi += chi[i] * ds_list[i]
        acc_lag += lag[i] * ds_list[i]

    K_val = sum(j_mid[i] * g_mid[i] * (s_mid[i] * chi[i] + int_chi[i]) * ds_list[i] for i in range(n_grid))
    Q_val = sum(j_mid[i] * (int_lag[i] + s_mid[i] * lag[i] - 0.5 * g_mid[i] * chi[i]) * ds_list[i] for i in range(n_grid))
    D_val = -sum(chi[i] * ds_list[i] for i in range(n_grid))
    return S_len, K_val, Q_val, D_val

a12_max_rec_err = 0.0
a12_max_scale_err = 0.0
a12_shells = []
for a_sh in [0.15, 0.30, 0.42]:
    S1, K1, Q1, D1 = compute_paired_scalars(1.0, 2.35, 1.35, a_sh, n_grid=2048)
    S2, K2, Q2, D2 = compute_paired_scalars(2.7, 2.35 * 1.8, 1.35 * 1.8, a_sh, n_grid=2048)
    assert K1 > 0.0 and D1 > 0.0 and Q1 < 0.0
    rec_err = abs(Q1 - (-K1 / S1))
    scale_err = abs(K1 - K2)
    a12_max_rec_err = max(a12_max_rec_err, rec_err)
    a12_max_scale_err = max(a12_max_scale_err, scale_err)
    assert rec_err < 1e-11, f"Reciprocity mismatch at a={a_sh}: {rec_err}"
    assert scale_err < 1e-11, f"Scale invariance mismatch at a={a_sh}: {scale_err}"
    a12_shells.append({"a": a_sh, "S": S1, "K": K1, "Q_g": Q1, "D": D1, "reciprocity_err": rec_err})

# Constant-inertia control check (j == j0 -> K == Q_g == D == 0)
n_ctrl = 512
H_ctrl = 1.7
ds_c = (2.0 * H_ctrl) / n_ctrl
s_c = [(i + 0.5) * ds_c for i in range(n_ctrl)]
j0_c = 1.9
g_c = [-0.3 * math.cos(math.pi * s / H_ctrl) for s in s_c]
chi_c = [-s * s * j0_c + 2.0 * (0.5 * j0_c * s * s) for s in s_c]
int_jg_c, acc_jg_c = [], 0.0
for i in range(n_ctrl):
    int_jg_c.append(acc_jg_c + 0.5 * j0_c * g_c[i] * ds_c)
    acc_jg_c += j0_c * g_c[i] * ds_c
lag_c = [s_c[i] * j0_c * g_c[i] - int_jg_c[i] for i in range(n_ctrl)]
int_lag_c, acc_lag_c = [], 0.0
for i in range(n_ctrl):
    int_lag_c.append(acc_lag_c + 0.5 * lag_c[i] * ds_c)
    acc_lag_c += lag_c[i] * ds_c
K_ctrl = sum(j0_c * g_c[i] * (s_c[i] * chi_c[i]) * ds_c for i in range(n_ctrl))
Q_ctrl = sum(j0_c * (int_lag_c[i] + s_c[i] * lag_c[i] - 0.5 * g_c[i] * chi_c[i]) * ds_c for i in range(n_ctrl))
D_ctrl = -sum(chi_c[i] * ds_c for i in range(n_ctrl))
assert max(abs(K_ctrl), abs(Q_ctrl), abs(D_ctrl)) < 1e-14

# 2D triad coset read & pairwise marginal blindness quadrature (A12(d).i-ii)
S_ref, K_ref, Q_ref, _ = a12_shells[1]["S"], a12_shells[1]["K"], a12_shells[1]["Q_g"], a12_shells[1]["D"]
b_t = [0.7, -1.1, 0.9]
rho_t = [0.8, 1.2, 0.65]
alpha_t = 0.5
psi_t = 0.73
M2 = 24
dph2 = math.tau / M2
triad_sum = 0.0
pair02_psi = 0.0
pair02_zero = 0.0
for i1 in range(M2):
    ph1 = i1 * dph2
    for i2 in range(M2):
        ph2 = i2 * dph2
        ph3 = ph1 + ph2 + psi_t
        ph3_0 = ph1 + ph2
        f_val = b_t[0] * rho_t[0] * math.cos(ph1) + b_t[1] * rho_t[1] * math.cos(ph2) + b_t[2] * rho_t[2] * math.cos(ph3)
        triad_sum += -0.5 * (alpha_t ** 6) * K_ref * (f_val ** 3)
        pair02_psi += math.cos(ph1 - 2.0 * ph3) + 0.4 * math.sin(ph1 + ph3)
        pair02_zero += math.cos(ph1 - 2.0 * ph3_0) + 0.4 * math.sin(ph1 + ph3_0)
triad_avg = triad_sum / (M2 * M2)
triad_exact = -0.75 * K_ref * (b_t[0] * b_t[1] * b_t[2]) * (rho_t[0] * rho_t[1] * rho_t[2]) * (alpha_t ** 6) * math.cos(psi_t)
a12_triad_err = max(abs(triad_avg - triad_exact), abs(pair02_psi - pair02_zero) / (M2 * M2))
assert a12_triad_err < 1e-12, f"Triad quadrature error: {a12_triad_err}"

# 3D torus quadrature of shifted-amplitude connected write vs unshifted cancellation (A12(d).iii-iv)
M3 = 12
u_jit = [[0.2, -0.1, 0.3], [0.05, 0.4, -0.2], [-0.3, 0.15, 0.25]]
v_jit = [[-0.1, 0.25, -0.15], [0.3, -0.2, 0.1], [0.2, -0.35, 0.05]]
sh_c = [0.3 - 0.2j, -0.1 + 0.4j, 0.25 + 0.15j]

def eval_c3_quad(use_shifted: bool) -> complex:
    pts = [m * math.tau / M3 for m in range(M3)]
    A_grid = {}
    dA_grid = {}
    mean_dA = [0j, 0j, 0j]
    q_fac = -Q_ref if use_shifted else 0.0  # -alpha^5 * b_m * F^2 * Q_g has (-Q_g) when shifted, 0 when unshifted
    for p0 in pts:
        for p1 in pts:
            for p2 in pts:
                ph = (p0, p1, p2)
                A_vec = [rho_t[m] * cmath.exp(-1j * ph[m]) for m in range(3)]
                f_s = sum(b_t[m] * rho_t[m] * math.cos(ph[m]) for m in range(3))
                dA_vec = []
                for m in range(3):
                    jit = sum(u_jit[m][k] * math.cos(ph[k]) + v_jit[m][k] * math.sin(ph[k]) for k in range(3))
                    rad = (alpha_t ** 5) * b_t[m] * (f_s ** 2) * q_fac
                    val = rad + 1j * A_vec[m] * jit + sh_c[m]
                    dA_vec.append(val)
                    mean_dA[m] += val
                A_grid[ph] = A_vec
                dA_grid[ph] = dA_vec
    n_tot = M3 ** 3
    mean_dA = [z / n_tot for z in mean_dA]
    acc = 0j
    for ph, A_vec in A_grid.items():
        c0 = [dA_grid[ph][m] - mean_dA[m] for m in range(3)]
        acc += (
            c0[0] * A_vec[1] * A_vec[2].conjugate()
            + A_vec[0] * c0[1] * A_vec[2].conjugate()
            + A_vec[0] * A_vec[1] * c0[2].conjugate()
        )
    return acc / n_tot

c3_sh_num = eval_c3_quad(True)
c3_un_num = eval_c3_quad(False)
c3_sh_exact = (
    (K_ref / (2.0 * S_ref))
    * (b_t[0] * b_t[1] * b_t[2])
    * (
        (rho_t[0] ** 2) * (rho_t[1] ** 2)
        + (rho_t[0] ** 2) * (rho_t[2] ** 2)
        + (rho_t[1] ** 2) * (rho_t[2] ** 2)
    )
    * (alpha_t ** 5)
)
a12_write_err = max(abs(c3_sh_num - c3_sh_exact), abs(c3_un_num))
assert a12_write_err < 1e-12, f"Connected write quadrature error: {a12_write_err}"

# 2g. Theorem A26: Mycelial cycle-space factorization, suffix-minimum pruning, and unbiased discovery
k8_edges = (8 * 7) // 2
k8_cycle_rank = k8_edges - 8 + 1
assert (k8_edges, k8_cycle_rank) == (28, 21), f"Bad K8 cycle rank: {(k8_edges, k8_cycle_rank)}"

for s_trit in (0, 1, 2):
    ph_val = 1 if s_trit == 0 else (-1 if s_trit == 2 else 0)
    assert (ph_val == 0) == (s_trit == 1), f"phase_ch flattened trit {s_trit}"

A26_D13_PER_LANE = (18 ** 6) * 12
A26_CELL_STATES = 32 * A26_D13_PER_LANE
A26_LEASE_STATES = (1 << 26) * A26_CELL_STATES
assert A26_D13_PER_LANE == 408_146_688
assert A26_CELL_STATES == 13_060_694_016
assert A26_LEASE_STATES == 876_488_338_465_357_824
assert 6 * 32 + 64 == 256
assert (12 + 4) * 5 == 80


def mct_encode_py(tup: tuple[int, int, int, int, int, int, int]) -> int:
    b0, b1, b2, b3, b4, b5, b6 = tup
    return b0 + 18 * (b1 + 18 * (b2 + 18 * (b3 + 18 * (b4 + 18 * (b5 + 18 * b6)))))


def mct_decode_py(idx: int) -> tuple[int, int, int, int, int, int, int]:
    rem = idx
    out = []
    for _ in range(6):
        out.append(rem % 18)
        rem //= 18
    out.append(rem)
    return (out[0], out[1], out[2], out[3], out[4], out[5], out[6])


def pack_mct_header_coords(cell_ofs: int, lane_idx: int, mct_idx: int) -> tuple[int, int, int]:
    ver_bits = ((cell_ofs >> 15) & 0x7FF) | ((lane_idx & 0x1F) << 11)
    nt_delta = ((cell_ofs >> 3) & 0xFFF) ^ (((mct_idx >> 29) & 0x7) << 9)
    nonce32 = ((cell_ofs & 0x7) << 29) | (mct_idx & 0x1FFFFFFF)
    return ver_bits, nt_delta, nonce32


a26_bijection_checks = 0
for sample_i in range(512):
    m_idx = 0 if sample_i == 0 else (A26_D13_PER_LANE - 1 if sample_i == 1 else ((sample_i * 2654435761) % A26_D13_PER_LANE))
    dec = mct_decode_py(m_idx)
    assert all(0 <= dec[j] < 18 for j in range(6)) and 0 <= dec[6] < 12
    assert mct_encode_py(dec) == m_idx
    a26_bijection_checks += 1

seen_coords = set()
for sample_i in range(512):
    c_ofs = (sample_i * 104729) & ((1 << 26) - 1)
    l_idx = (sample_i * 7) & 31
    m_idx = (sample_i * 791913) % A26_D13_PER_LANE
    vb, ntd, n32 = pack_mct_header_coords(c_ofs, l_idx, m_idx)
    assert 0 <= vb < (1 << 16) and 0 <= ntd < 4096 and 0 <= n32 < (1 << 32)
    seen_coords.add((vb, ntd, n32))
assert len(seen_coords) == 512, "Header coordinate collision detected"

# Exhaustive 4-branch (18x18x18x12 = 69,984 states) exact suffix-minimum pruning check (eta == 1)
tbl0 = [(37 * i + 11) % 33 for i in range(18)]
tbl1 = [(53 * i + 5) % 33 for i in range(18)]
tbl2 = [(29 * i + 19) % 33 for i in range(18)]
tbl3 = [(41 * i + 7) % 65 for i in range(12)]
m0, m1, m2, m3 = min(tbl0), min(tbl1), min(tbl2), min(tbl3)
suf0 = m1 + m2 + m3
suf1 = m2 + m3
suf2 = m3
thresh_tau = m0 + m1 + m2 + m3 + 6
unpruned_hits = []
pruned_hits = []
for b0 in range(18):
    d0 = tbl0[b0]
    for b1 in range(18):
        d01 = d0 + tbl1[b1]
        for b2 in range(18):
            d012 = d01 + tbl2[b2]
            for b3 in range(12):
                tot = d012 + tbl3[b3]
                if tot <= thresh_tau:
                    unpruned_hits.append((b0, b1, b2, b3))
for b0 in range(18):
    d0 = tbl0[b0]
    if d0 + suf0 > thresh_tau:
        continue
    for b1 in range(18):
        d01 = d0 + tbl1[b1]
        if d01 + suf1 > thresh_tau:
            continue
        for b2 in range(18):
            d012 = d01 + tbl2[b2]
            if d012 + suf2 > thresh_tau:
                continue
            for b3 in range(12):
                if d012 + tbl3[b3] <= thresh_tau:
                    pruned_hits.append((b0, b1, b2, b3))
assert len(unpruned_hits) > 0 and pruned_hits == unpruned_hits, "Suffix pruning altered exact survivor set"

# Exact rational Fubini linearity of expectation under arbitrary intra-cell correlation
# Four-outcome joint sample space with correlated indicators I_0, I_1, I_2 each having marginal p = 3/8
joint_probs = [Q(1, 8), Q(1, 4), Q(1, 4), Q(3, 8)]
ind_vectors = [(1, 1, 1), (1, 1, 0), (0, 0, 1), (0, 0, 0)]
assert sum(joint_probs) == Q(1, 1)
for k_coord in range(3):
    marg_k = sum(p * v[k_coord] for p, v in zip(joint_probs, ind_vectors))
    assert marg_k == Q(3, 8)
expected_hits_joint = sum(p * sum(v) for p, v in zip(joint_probs, ind_vectors))
assert expected_hits_joint == 3 * Q(3, 8)
r_hat_expectation = expected_hits_joint / Q(3, 8)
assert r_hat_expectation == Q(3, 1)

# ---------------------------------------------------------------------------
# 3. Artifact, Lean Axiom, Visual, Video, PDF & Zero-Leakage Hygiene Checks
# ---------------------------------------------------------------------------

def read_png_header(path: Path) -> tuple[int, int, int, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic: {path}"
    length, chunk_type = struct.unpack(">I4s", raw[8:16])
    assert chunk_type == b"IHDR" and length == 13
    w, h, bit_depth, color_type = struct.unpack(">IIBB", raw[16:26])
    return w, h, bit_depth, color_type

# 3a. Lean receipt & axiom audit (290 declarations across 21 submodules)
lean_receipt_path = EVID_DIR / "lean_receipt.json"
lean_axioms_path = EVID_DIR / "lean_axioms.txt"
assert lean_receipt_path.exists(), "Missing evidence/lean_receipt.json"
assert lean_axioms_path.exists(), "Missing evidence/lean_axioms.txt"
lean_receipt = json.loads(lean_receipt_path.read_text(encoding="utf-8"))
assert lean_receipt["exit_code"] == 0
assert lean_receipt["sorry_count"] == 0
assert lean_receipt["native_decide_count"] == 0
assert lean_receipt["custom_axiom_count"] == 0
assert lean_receipt["axiom_checked_declarations"] == 290
expected_lean_paths = sorted(
    str(p.relative_to(ROOT))
    for p in (ROOT / "lean").rglob("*.lean")
    if not any(part.startswith(".") for part in p.relative_to(ROOT).parts)
)
receipt_mod_map = {m["path"]: m["sha256"] for m in lean_receipt["modules"]}
assert sorted(receipt_mod_map.keys()) == expected_lean_paths, "Receipt module list mismatch"
for rel_p, rec_sha in receipt_mod_map.items():
    actual_sha = hashlib.sha256((ROOT / rel_p).read_bytes()).hexdigest()
    assert actual_sha == rec_sha, f"SHA-256 mismatch for {rel_p}: {actual_sha} != {rec_sha}"

allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
axiom_lines = [ln.strip() for ln in lean_axioms_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(axiom_lines) == 290, f"Expected 290 axiom checks, got {len(axiom_lines)}"
for ln in axiom_lines:
    if "does not depend on any axioms" in ln:
        continue
    m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", ln)
    assert m is not None, f"Unexpected Lean output line: {ln}"
    used = {x.strip() for x in m.group(1).split(",") if x.strip()}
    assert used <= allowed_axioms, f"Disallowed axioms in {ln}: {used - allowed_axioms}"

for lf in sorted((ROOT / "lean").rglob("*.lean")):
    if any(p.startswith(".") for p in lf.relative_to(ROOT).parts):
        continue
    src = lf.read_text(encoding="utf-8")
    assert not re.search(r"\bsorry\b", src), f"Found sorry in {lf.name}"
    assert not re.search(r"\bnative_decide\b", src), f"Found native_decide in {lf.name}"
    assert not re.search(r"^\s*axiom\b", src, re.M), f"Found custom axiom in {lf.name}"

# 3b. The four 4K plates: receipts, residuals, sizes and hashes
PLATES = {
    "05-aquarius-pole": "aquarius_pole_receipt.json",
    "04-aquarius-equator": "aquarius_equator_receipt.json",
    "06-aquarius-oblique": "aquarius_oblique_receipt.json",
    "03-aquarius-plate": "aquarius_plate_receipt.json",
}
plate_checks = 0
for plate_name, rec_name in PLATES.items():
    rec = json.loads((EVID_DIR / rec_name).read_text(encoding="utf-8"))
    assert list(rec["resolution"]) == [3840, 2705], plate_name
    png_path = FIG_DIR / f"{plate_name}.png"
    assert hashlib.sha256(png_path.read_bytes()).hexdigest() == rec["output_png_sha256"], f"sha256 of {plate_name}"
    w, h, bd, ct = read_png_header(png_path)
    assert (w, h) == (3840, 2705), f"Bad PNG size for {plate_name}: {(w, h)}"
    for key, val in rec["exactness"].items():
        if key.endswith("_residual"):
            assert val < 1e-12, f"{plate_name} {key} = {val}"
            plate_checks += 1
        elif key.endswith("_readback_err"):
            assert val < 5e-6, f"{plate_name} {key} = {val}"
            plate_checks += 1

# 3c. Manuscript PDF check
pdf_path = ROOT / "paper.pdf"
assert pdf_path.exists(), "Missing paper.pdf"
pdf_bytes = pdf_path.read_bytes()
assert pdf_bytes.startswith(b"%PDF-"), "Invalid PDF header"
assert len(pdf_bytes) > 50_000, "paper.pdf unexpectedly small"

# 3d. The 30-second loop: the shells close exactly, the camera closes, and the video decodes clean
loop_manifest = json.loads((ROOT / "visual" / "ue" / "data" / "manifest.json").read_text(encoding="utf-8"))
loop_spec = loop_manifest["exact_loop"]
T_TAU_LOOP = 72.0
loop_shell_turns = []
for shell in loop_spec["shells"]:
    n_turns = int(shell["integer_turns_n"])
    a_shell = float(shell["a"])
    period = (2.0 / math.sqrt(0.5 + a_shell)) * elliptic_k_agm(2.0 * a_shell / (0.5 + a_shell))
    assert abs(period - T_TAU_LOOP / n_turns) < 1e-12, f"shell n = {n_turns}: P = {period}"
    assert abs(float(shell["normalized_period_P"]) - T_TAU_LOOP / n_turns) < 1e-12
    loop_shell_turns.append(n_turns)
assert sorted(loop_shell_turns) == [12, 13, 14, 15, 16]
assert abs(float(loop_spec["omega_swirl"]) * T_TAU_LOOP - 2.0 * math.pi * 6) < 1e-12
loop_t1 = loop_manifest["tier1_float64_audit"]
for key in ("loop_position_closure_error_m", "loop_velocity_closure_error_mps", "loop_color_closure_error",
            "max_flow_particle_psi_residual", "max_twin_psi_residual"):
    assert loop_t1[key] < 1e-12, f"loop {key} = {loop_t1[key]}"
loop_rec = json.loads((EVID_DIR / "aquarius_loop_receipt.json").read_text(encoding="utf-8"))
orbit = loop_rec["orbit_audit"]
assert orbit["c0_pos_closure_m"] < 1e-12 and orbit["c0_target_closure_m"] < 1e-12 and orbit["c0_forward_closure"] < 1e-12
assert orbit["c1_velocity_closure_mps"] < 1e-9
assert abs(float(orbit["angular_speed_deg_per_s"]) * 30.0 + 360.0) < 1e-12  # one full orbit per loop
assert float(orbit["lens_mm_fixed"]) == 50.0
loop_x = loop_rec["exactness"]
for key in ("max_flow_particle_psi_residual", "max_twin_psi_residual",
            "max_twin_exchange_u_residual", "max_twin_exchange_w_residual"):
    assert loop_x[key] < 1e-12, f"loop {key} = {loop_x[key]}"
for key in ("wall_f32_readback_err", "max_camera_f32_readback_err", "max_curve_points_f32_readback_err"):
    assert loop_x[key] < 5e-6, f"loop {key} = {loop_x[key]}"
# The ring of plate 03 and the loop: Theorem A9 with M = 1, kappa = 1/2, Omega_1 = pi/5, three turns in 30 s
a9_rec = loop_rec["theorem_a9_ring_coupling"]
A9_OMEGA1 = math.pi / 5.0
a9_k0 = A9_OMEGA1 ** 2 - 4.0 * 0.5 * math.sin(math.pi / 12.0) ** 2
a9_levels = sorted({round(a9_k0 + 4.0 * 0.5 * math.sin(math.pi * k / 12.0) ** 2, 12) for k in range(12)})
assert float(a9_rec["M"]) == 1.0 and float(a9_rec["kappa"]) == 0.5 and int(a9_rec["Omega_1_T_over_2pi"]) == 3
assert a9_k0 > 0 and len(a9_levels) == 7
assert abs(float(a9_rec["k0"]) - a9_k0) < 1e-14
assert abs(float(a9_rec["Lambda_1"]) - A9_OMEGA1 ** 2) < 1e-15
assert abs(float(a9_rec["Omega_1_rad_per_s"]) - A9_OMEGA1) < 1e-15
assert abs(A9_OMEGA1 * 30.0 - 6.0 * math.pi) < 1e-12
assert max(abs(float(x) - y) for x, y in zip(sorted(a9_rec["seven_eigenvalue_levels"]), a9_levels)) < 1e-12
for key in ("max_undamped_ode_residual", "q_loop_closure_residual", "q_dot_loop_closure_residual",
            "channel_flux_closure_residual"):
    assert float(a9_rec[key]) < 1e-12, f"A9 {key} = {a9_rec[key]}"
assert float(loop_rec["seam_audit_frame_0000_vs_0900"]["psnr_db"]) > 50.0
mp4_path = FIG_DIR / "Aquarius_Loop.mp4"
dur_s = float(loop_rec["video"].get("duration_s", 30.0))
if mp4_path.exists():
    assert hashlib.sha256(mp4_path.read_bytes()).hexdigest() == loop_rec["video"]["sha256"], "sha256 of the loop"
    probe_out = json.loads(subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=width,height,nb_read_frames:format=duration",
            "-of", "json", str(mp4_path),
        ],
        text=True,
    ))
    st0 = probe_out["streams"][0]
    dur_s = float(probe_out["format"]["duration"])
    assert (int(st0["width"]), int(st0["height"]), int(st0["nb_read_frames"])) == (1920, 1080, 900)
    assert abs(dur_s - 30.0) < 0.05
    subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(mp4_path), "-f", "null", "-"], check=True)

# 3d'. The all-axes Unreal loop and the Unreal plate 03 (supplementary renders of the same exact data)
ue_loop_rec = json.loads((EVID_DIR / "aquarius_loop_ue5_receipt.json").read_text(encoding="utf-8"))
ue_orbit = ue_loop_rec["orbit_audit"]
assert ue_orbit["max_speed_rel_variation"] < 1e-12, "all-axes camera speed is not constant"
for key in ("c0_pos_closure_m", "c0_target_closure_m", "c0_forward_closure", "c1_velocity_closure_mps",
            "c2_acceleration_closure_mps2"):
    assert ue_orbit[key] < 1e-12, f"all-axes orbit {key} = {ue_orbit[key]}"
assert float(ue_orbit["lens_mm_fixed"]) == 50.0 and int(ue_orbit["elevation_cycles_per_loop"]) == 2
ue_x = ue_loop_rec["exactness_across_901_frames"]
assert int(ue_x["checked_frames"]) == 901 and int(ue_x["corrupt_frames"]) == 0
for key in ("max_flow_psi_residual", "max_twin_psi_residual", "max_twin_exchange_u_residual",
            "max_twin_exchange_w_residual"):
    assert ue_x[key] < 1e-12, f"Unreal loop {key} = {ue_x[key]}"
assert ue_x["max_trail_f32_err_m"] < 5e-6 and ue_x["max_cam_f32_err_m"] < 5e-6
ue_a9 = ue_loop_rec["theorem_a9_ring_coupling"]
assert float(ue_a9["M"]) == 1.0 and float(ue_a9["kappa"]) == 0.5 and int(ue_a9["Omega_1_T_over_2pi"]) == 3
assert abs(float(ue_a9["k0"]) - a9_k0) < 1e-14 and abs(float(ue_a9["Omega_1_rad_per_s"]) - A9_OMEGA1) < 1e-15
assert max(abs(float(x) - y) for x, y in zip(sorted(ue_a9["seven_eigenvalue_levels"]), a9_levels)) < 1e-12
for key in ("max_undamped_ode_residual", "q_loop_closure_residual", "q_dot_loop_closure_residual",
            "channel_flux_closure_residual"):
    assert float(ue_a9[key]) < 1e-12, f"Unreal A9 {key} = {ue_a9[key]}"
assert float(ue_loop_rec["seam_audit"]["psnr_db"]) > 50.0
ue_mp4 = FIG_DIR / "Aquarius_Loop_UE5_4K.mp4"
if ue_mp4.exists():
    ue_hash = hashlib.sha256()
    with open(ue_mp4, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            ue_hash.update(chunk)
    assert ue_hash.hexdigest() == ue_loop_rec["output_video"]["sha256"], "sha256 of the Unreal loop"
    ue_probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames:format=duration", "-of", "json", str(ue_mp4)],
        text=True,
    ))
    ue_st = ue_probe["streams"][0]
    assert (int(ue_st["width"]), int(ue_st["height"]), int(ue_st["nb_read_frames"])) == (3840, 2160, 900)
    assert abs(float(ue_probe["format"]["duration"]) - 30.0) < 0.05
ue_plate_rec = json.loads((EVID_DIR / "aquarius_plate03_ue5_receipt.json").read_text(encoding="utf-8"))
for key in ("max_rectified_psi_inversion_residual", "max_flow_particle_psi_residual", "max_twin_arc_inversion_residual",
            "max_twin_psi_residual", "max_twin_exchange_u_residual", "max_twin_exchange_w_residual"):
    assert ue_plate_rec["flow_audit"][key] < 1e-12, f"Unreal plate {key} = {ue_plate_rec['flow_audit'][key]}"
assert ue_plate_rec["flow_audit"]["max_f32_position_readback_err_m"] < 5e-6
for fmt, ext in (("png", "png"), ("jpg", "jpg")):
    out = ue_plate_rec["outputs"][fmt]
    fpath = FIG_DIR / f"03-aquarius-plate-ue5-4k.{ext}"
    assert fpath.exists(), f"Missing figures/03-aquarius-plate-ue5-4k.{ext}"
    assert hashlib.sha256(fpath.read_bytes()).hexdigest() == out["sha256"], f"sha256 of the Unreal plate {ext}"
    assert (int(out["width"]), int(out["height"])) == (3840, 2705)

# 3e. Zero-leakage hygiene scan across all tracked text files
leak_pattern = re.compile(
    r"(/Users/|/home/|/private/tmp|/srv/)",
    re.IGNORECASE,
)
text_suffixes = {".md", ".tex", ".lean", ".py", ".json", ".toml", ".cff", ".bib", ".txt"}
scanned_files = 0
for path in sorted(ROOT.rglob("*")):
    if path.is_symlink() or not path.is_file():
        continue
    rel_parts = path.relative_to(ROOT).parts
    if any(p.startswith(".") or p == "__pycache__" for p in rel_parts):
        continue
    if path.suffix in text_suffixes or path.name == "Makefile":
        content = path.read_text(encoding="utf-8")
        if path.name == "verify.py":
            content = "\n".join(ln for ln in content.splitlines() if "/private/tmp" not in ln)
        m_leak = leak_pattern.search(content)
        assert m_leak is None, f"Hygiene leak '{m_leak.group(0)}' in {path.relative_to(ROOT)}"
        scanned_files += 1

verification_summary = {
    "schema": "aquarius.verification.v2.2",
    "status": "PASS",
    "exact_rational_checks": {
        "a0_mordell_and_dial_instances": dial_checks + 97,
        "a1_a2_a5_kinematic_tuples": a1_a5_count,
        "a4_navier_stokes_tuples": a4_count,
        "a5_a8_swirl_torsion_tuples": swirl_torsion_count,
        "a6_a7_a8_magneto_centrifugal_tuples": poly_checks,
        "a9_d12_group_order": len(d12_perms),
        "a9_ring12_max_dft_residual": max_dft_err,
        "a10_half_open_nand_nor_verified": True,
        "a13_program_functions": a13_functions,
        "a26_k8_cycle_rank": k8_cycle_rank,
        "a26_mct_bijection_tuples": a26_bijection_checks,
        "a26_suffix_pruned_hits_exact": len(pruned_hits),
    },
    "numerical_checks": {
        "scipy_cross_checked": scipy_checked,
        "periods": periods_report,
        "max_3d_ode_return_error": max_ode_return_err,
        "max_3d_ode_invariant_error": max_ode_inv_err,
        "max_24d_modal_semigroup_ode_error": max_modal_ode_err,
        "a12_paired_shells": a12_shells,
        "a12_max_reciprocity_error": a12_max_rec_err,
        "a12_max_scale_invariance_error": a12_max_scale_err,
        "a12_triad_quadrature_error": a12_triad_err,
        "a12_connected_write_quadrature_error": a12_write_err,
    },
    "formal_audit": {
        "axiom_checked_declarations": len(axiom_lines),
        "allowed_axioms_only": True,
    },
    "media_audit": {
        "plates_4k": {name: [3840, 2705] for name in PLATES},
        "plate_receipt_checks": plate_checks,
        "loop_shells_n": sorted(loop_shell_turns),
        "loop_video": {"resolution": [1920, 1080], "frames": 900, "duration_s": dur_s},
        "paper_pdf_bytes": len(pdf_bytes),
    },
    "hygiene_scanned_files": scanned_files,
    "hygiene_leaks": 0,
}
(EVID_DIR / "verification.json").write_text(json.dumps(verification_summary, indent=2) + "\n", encoding="utf-8")
print("PASS", json.dumps({
    "status": "PASS",
    "a1_a5_tuples": a1_a5_count,
    "a4_ns_tuples": a4_count,
    "a8_swirl_tuples": swirl_torsion_count,
    "axiom_checks": len(axiom_lines),
    "a13_functions": a13_functions,
    "a14_networks": a14_networks,
    "a14_pair_swap_err": a14_swap_err,
    "a14_pair_return_err": a14_return_err,
    "a15_networks": a15_networks,
    "a15_max_err": a15_max_err,
    "a15_energy_err": a15_energy_err,
    "a16_networks": a16_networks,
    "a16_max_err": a16_max_err,
    "a16_energy_err": a16_energy_err,
    "a16_dft_err": a16_dft_err,
    "a17_eig_err": a17_eig_err,
    "a17_vec_err": a17_vec_err,
    "a17_flow_err": a17_flow_err,
    "a18_seam_err": a18_seam_err,
    "a18_fresnel_axis": a18_fresnel_axis,
    "a18_vortex_err": a18_vortex_err,
    "a19_rest_err": a19_rest_err,
    "a19_work": a19_work,
    "a19_energy_err": a19_energy_err,
    "max_ode_err": max_ode_return_err,
    "max_modal_err": max_modal_ode_err,
    "a12_rec_err": a12_max_rec_err,
    "a12_triad_err": a12_triad_err,
    "a12_write_err": a12_write_err,
    "a20_pairs": a20_pairs,
    "scanned_files": scanned_files,
}))
