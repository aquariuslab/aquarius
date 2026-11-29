import Aquarius.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Theorems A1, A2, A3: Solenoidal Circulation, Interface Split, and Circular Orbits
-/

namespace Aquarius
noncomputable section

def jx (H J0 x z : ℝ) : ℝ := J0 * x * z / H ^ 2
def jy (H J0 y z : ℝ) : ℝ := J0 * y * z / H ^ 2
def jz (R H J0 x y z : ℝ) : ℝ := J0 * (1 - 2 * (x ^ 2 + y ^ 2) / R ^ 2 - z ^ 2 / H ^ 2)

def massFlux (R H J0 : ℝ) (p : Point3) : Point3 :=
  (jx H J0 p.1 p.2.2, jy H J0 p.2.1 p.2.2, jz R H J0 p.1 p.2.1 p.2.2)

theorem jx_hasDerivAt_x (H J0 x z : ℝ) :
    HasDerivAt (fun t : ℝ => jx H J0 t z) (J0 * z / H ^ 2) x := by
  have h : (fun t : ℝ => jx H J0 t z) = (fun t : ℝ => t * (J0 * z / H ^ 2)) := by
    funext t; unfold jx; ring
  rw [h]
  simpa using (hasDerivAt_id x).mul_const (J0 * z / H ^ 2)

theorem jy_hasDerivAt_y (H J0 y z : ℝ) :
    HasDerivAt (fun t : ℝ => jy H J0 t z) (J0 * z / H ^ 2) y := by
  have h : (fun t : ℝ => jy H J0 t z) = (fun t : ℝ => t * (J0 * z / H ^ 2)) := by
    funext t; unfold jy; ring
  rw [h]
  simpa using (hasDerivAt_id y).mul_const (J0 * z / H ^ 2)

theorem jz_hasDerivAt_z (R H J0 x y z : ℝ) :
    HasDerivAt (fun t : ℝ => jz R H J0 x y t) (-2 * J0 * z / H ^ 2) z := by
  have h : (fun t : ℝ => jz R H J0 x y t) =
      (fun t : ℝ => J0 * (1 - 2 * (x ^ 2 + y ^ 2) / R ^ 2) - (J0 / H ^ 2) * t ^ 2) := by
    funext t; unfold jz; ring
  rw [h]
  convert (hasDerivAt_const z (J0 * (1 - 2 * (x ^ 2 + y ^ 2) / R ^ 2))).sub
      (((hasDerivAt_id z).pow 2).const_mul (J0 / H ^ 2)) using 1 <;>
    first | rfl | (funext t; simp [id]; ring) | (simp [id]; ring)

theorem A1_divergence_zero (R H J0 x y z : ℝ) :
    deriv (fun t => jx H J0 t z) x +
    deriv (fun t => jy H J0 t z) y +
    deriv (fun t => jz R H J0 x y t) z = 0 := by
  rw [(jx_hasDerivAt_x H J0 x z).deriv,
      (jy_hasDerivAt_y H J0 y z).deriv,
      (jz_hasDerivAt_z R H J0 x y z).deriv]
  ring

theorem A1_envelope_directional (R H J0 x y z : ℝ) (hR : R ≠ 0) (hH : H ≠ 0) :
    (2 * x / R ^ 2) * jx H J0 x z +
    (2 * y / R ^ 2) * jy H J0 y z +
    (2 * z / H ^ 2) * jz R H J0 x y z =
    (2 * J0 / H) * wCoord H z * (1 - ellipsoidEnvelope R H x y z) := by
  unfold jx jy jz ellipsoidEnvelope uCoord wCoord
  field_simp [hR, hH]
  ring

theorem A1_no_boundary_flux (R H J0 x y z : ℝ) (hR : R ≠ 0) (hH : H ≠ 0)
    (hB : ellipsoidEnvelope R H x y z = 1) :
    (2 * x / R ^ 2) * jx H J0 x z +
    (2 * y / R ^ 2) * jy H J0 y z +
    (2 * z / H ^ 2) * jz R H J0 x y z = 0 := by
  rw [A1_envelope_directional R H J0 x y z hR hH, hB]
  ring

theorem A1_psi_invariant (R H J0 x y z : ℝ) (hR : R ≠ 0) (hH : H ≠ 0) :
    (2 * x / R ^ 2) * (1 - 2 * uCoord R x y - (wCoord H z) ^ 2) * jx H J0 x z +
    (2 * y / R ^ 2) * (1 - 2 * uCoord R x y - (wCoord H z) ^ 2) * jy H J0 y z -
    (2 * z / H ^ 2) * uCoord R x y * jz R H J0 x y z = 0 := by
  unfold jx jy jz uCoord wCoord
  field_simp [hR, hH]
  ring

theorem A1_mirror_flux (R H J0 : ℝ) (p : Point3) :
    massFlux R H J0 (mirrorZ p) =
      (-(massFlux R H J0 p).1, -(massFlux R H J0 p).2.1, (massFlux R H J0 p).2.2) := by
  rcases p with ⟨x, y, z⟩
  unfold massFlux mirrorZ jx jy jz
  refine Prod.ext (by dsimp; ring) (Prod.ext (by dsimp; ring) (by dsimp; ring_nf))

/-! ## Theorem A2: Equal-Area Interface Split and Profile Uniqueness -/

def cumulativeFlux (u : ℝ) : ℝ := u - u ^ 2

theorem A2_cumulative_deriv (u : ℝ) :
    HasDerivAt cumulativeFlux (1 - 2 * u) u := by
  unfold cumulativeFlux
  convert (hasDerivAt_id u).sub ((hasDerivAt_id u).pow 2) using 1 <;>
    first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)

theorem A2_split_unique (u : ℝ) : 1 - 2 * u = 0 ↔ u = 1 / 2 := by
  constructor <;> intro h <;> linarith

theorem A2_split_radius_sq (R : ℝ) (hR : R ≠ 0) :
    ((R / Real.sqrt 2) ^ 2) / R ^ 2 = (1 / 2 : ℝ) := by
  have h2 : (Real.sqrt 2) ^ 2 = (2 : ℝ) := Real.sq_sqrt (by norm_num)
  rw [div_pow, h2]
  field_simp [hR]

theorem A2_equal_area_split :
    cumulativeFlux (1 / 2) = 1 / 4 ∧
    cumulativeFlux (1 / 2) - cumulativeFlux 0 = 1 / 4 ∧
    cumulativeFlux 1 - cumulativeFlux (1 / 2) = -(1 / 4) := by
  norm_num [cumulativeFlux]

theorem A2_integrated_transfer (a b : ℝ) :
    (∫ u in a..b, (1 - 2 * u)) = cumulativeFlux b - cumulativeFlux a := by
  apply intervalIntegral.integral_eq_sub_of_hasDerivAt
  · intro u _
    exact A2_cumulative_deriv u
  · exact (continuous_const.sub (continuous_const.mul continuous_id)).intervalIntegrable a b

theorem A2_integrated_split :
    (∫ u in (0 : ℝ)..(1 / 2), (1 - 2 * u)) = 1 / 4 ∧
    (∫ u in (1 / 2 : ℝ)..1, (1 - 2 * u)) = -(1 / 4) ∧
    (∫ u in (0 : ℝ)..1, (1 - 2 * u)) = 0 := by
  refine ⟨?_, ?_, ?_⟩ <;> rw [A2_integrated_transfer] <;> norm_num [cumulativeFlux]

theorem A2_dimensional_transfers (R J0 : ℝ) :
    let Qpos := Real.pi * R ^ 2 * J0 * (∫ u in (0 : ℝ)..(1 / 2), (1 - 2 * u))
    let Qneg := Real.pi * R ^ 2 * J0 * (∫ u in (1 / 2 : ℝ)..1, (1 - 2 * u))
    Qpos = Real.pi * R ^ 2 * J0 / 4 ∧
    Qneg = -(Real.pi * R ^ 2 * J0 / 4) ∧
    Qpos + Qneg = 0 := by
  intro Qpos Qneg
  rcases A2_integrated_split with ⟨h1, h2, _⟩
  dsimp only [Qpos, Qneg]
  rw [h1, h2]
  refine ⟨by ring, by ring, by ring⟩

theorem A2_quadratic_profile_unique (f : ℝ → ℝ)
    (htan : ∀ u w : ℝ, u + w ^ 2 = 1 → u + (f u - w ^ 2) = 0) :
    ∀ u ∈ Set.Icc (0 : ℝ) 1, f u = 1 - 2 * u := by
  intro u hu
  have h1u : 0 ≤ 1 - u := by linarith [hu.2]
  have hw : u + (Real.sqrt (1 - u)) ^ 2 = 1 := by
    rw [Real.sq_sqrt h1u]
    ring
  have h := htan u (Real.sqrt (1 - u)) hw
  rw [Real.sq_sqrt h1u] at h
  linarith

/-! ## Theorem A3: Circular State Contraction and Exact Phase-ODE Law -/

def orbitU (a θ : ℝ) : ℝ := 1 / 2 - a * Real.cos θ
def orbitV (a θ : ℝ) : ℝ := a * Real.sin θ
def orbitW (a θ : ℝ) : ℝ := orbitV a θ / Real.sqrt (orbitU a θ)

theorem A3_orbit_circle (a θ : ℝ) :
    (orbitU a θ - 1 / 2) ^ 2 + (orbitV a θ) ^ 2 = a ^ 2 := by
  unfold orbitU orbitV
  nlinarith [Real.sin_sq_add_cos_sq θ,
    congrArg (fun s : ℝ => a ^ 2 * s) (Real.sin_sq_add_cos_sq θ)]

theorem A3_orbit_u_pos (a θ : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1 / 2) :
    0 < orbitU a θ := by
  unfold orbitU
  nlinarith [Real.cos_le_one θ, mul_le_mul_of_nonneg_left (Real.cos_le_one θ) ha0]

theorem A3_orbit_physical_invariant (a θ : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1 / 2) :
    streamPsi (orbitU a θ) (orbitW a θ) = 1 / 4 - a ^ 2 := by
  have hp := A3_orbit_u_pos a θ ha0 ha1
  have hs : (Real.sqrt (orbitU a θ)) ^ 2 = orbitU a θ := Real.sq_sqrt hp.le
  have hc := A3_orbit_circle a θ
  unfold streamPsi orbitW
  rw [div_pow, hs]
  field_simp [ne_of_gt hp]
  nlinarith [congrArg (fun s : ℝ => s * orbitU a θ) hc]

theorem A3_orbit_interior (a θ : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1 / 2) :
    orbitU a θ + (orbitW a θ) ^ 2 < 1 := by
  have hp := A3_orbit_u_pos a θ ha0 ha1
  have hpsi := A3_orbit_physical_invariant a θ ha0 ha1
  unfold streamPsi at hpsi
  have hpos : 0 < 1 / 4 - a ^ 2 := by nlinarith
  have hprod : 0 < orbitU a θ * (1 - orbitU a θ - (orbitW a θ) ^ 2) := by linarith
  have hfactor : 0 < 1 - orbitU a θ - (orbitW a θ) ^ 2 :=
    (mul_pos_iff_of_pos_left hp).mp hprod
  linarith

theorem A3_orbit_u_deriv (a θ : ℝ) :
    HasDerivAt (orbitU a) (orbitV a θ) θ := by
  unfold orbitU orbitV
  convert (hasDerivAt_const θ (1 / 2 : ℝ)).sub ((Real.hasDerivAt_cos θ).const_mul a) using 1 <;>
    first | rfl | (funext t; simp; ring) | ring

theorem A3_orbit_v_deriv (a θ : ℝ) :
    HasDerivAt (orbitV a) (1 / 2 - orbitU a θ) θ := by
  unfold orbitV orbitU
  convert (Real.hasDerivAt_sin θ).const_mul a using 1 <;>
    first | rfl | (funext t; simp; ring) | ring

theorem A3_phase_ode_trajectory (a : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1 / 2)
    (θ : ℝ → ℝ) (τ : ℝ)
    (hθ : HasDerivAt θ (2 * Real.sqrt (orbitU a (θ τ))) τ) :
    HasDerivAt (fun s => orbitU a (θ s)) (2 * orbitU a (θ τ) * orbitW a (θ τ)) τ ∧
    HasDerivAt (fun s => orbitV a (θ s)) (Real.sqrt (orbitU a (θ τ)) * (1 - 2 * orbitU a (θ τ))) τ := by
  have hp := A3_orbit_u_pos a (θ τ) ha0 ha1
  have hs : (Real.sqrt (orbitU a (θ τ))) ^ 2 = orbitU a (θ τ) := Real.sq_sqrt hp.le
  have hne : Real.sqrt (orbitU a (θ τ)) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hp)
  constructor
  · have hcu : HasDerivAt (fun s => orbitU a (θ s))
        (orbitV a (θ τ) * (2 * Real.sqrt (orbitU a (θ τ)))) τ :=
      (A3_orbit_u_deriv a (θ τ)).comp τ hθ
    have hval : 2 * orbitU a (θ τ) * orbitW a (θ τ) =
        orbitV a (θ τ) * (2 * Real.sqrt (orbitU a (θ τ))) := by
      unfold orbitW
      field_simp [hne]
      rw [hs]
      ring
    rwa [hval]
  · have hcv : HasDerivAt (fun s => orbitV a (θ s))
        ((1 / 2 - orbitU a (θ τ)) * (2 * Real.sqrt (orbitU a (θ τ)))) τ :=
      (A3_orbit_v_deriv a (θ τ)).comp τ hθ
    have hval2 : Real.sqrt (orbitU a (θ τ)) * (1 - 2 * orbitU a (θ τ)) =
        (1 / 2 - orbitU a (θ τ)) * (2 * Real.sqrt (orbitU a (θ τ))) := by ring
    rwa [hval2]

theorem A3_orbit_periodic (a θ : ℝ) :
    orbitU a (θ + 2 * Real.pi) = orbitU a θ ∧
    orbitV a (θ + 2 * Real.pi) = orbitV a θ := by
  simp [orbitU, orbitV, Real.cos_add_two_pi, Real.sin_add_two_pi]

theorem A3_orbit_mirror (a θ : ℝ) :
    orbitU a (-θ) = orbitU a θ ∧ orbitW a (-θ) = -orbitW a θ := by
  simp [orbitU, orbitW, orbitV, Real.cos_neg, Real.sin_neg, neg_div]

end
end Aquarius
