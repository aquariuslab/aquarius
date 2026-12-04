import Aquarius.Synthesis

/-!
# Theorem A12: Reciprocal Observation, Common Positive Scalar `K`, and Connected Response
-/

namespace Aquarius
noncomputable section

open scoped BigOperators
open MeasureTheory intervalIntegral

/-- Half-period and reflection symmetries of the reciprocal class on a circle of length `S = 2 * H`. -/
structure ReciprocalSymmetry (H : ℝ) where
  hH : 0 < H
  j : ℝ → ℝ
  g : ℝ → ℝ
  hj_cont : Continuous j
  hg_cont : Continuous g
  hj_per : ∀ s, j (s + H) = j s
  hj_refl : ∀ s, j (H - s) = j s
  hg_anti : ∀ s, g (s + H) = -g s
  hg_refl : ∀ s, g (H - s) = -g s

/-- Full nonstationary reciprocal inertial metric class (Definition 7.1 of the paper). -/
structure ReciprocalMetric (H : ℝ) extends ReciprocalSymmetry H where
  hj_pos : ∀ s, 0 < j s
  hj_anti : StrictAntiOn j (Set.Icc 0 (H / 2))
  hg_mono : StrictMonoOn g (Set.Icc 0 (H / 2))
  hg0 : g 0 < 0

/-- Derivative-free form `χ(s) = -s² j(s) + 2 ∫₀ˢ t j(t) dt` (`= ∫₀ˢ t² (-j'(t)) dt` for `C¹` `j`). -/
def metricChi (j : ℝ → ℝ) (s : ℝ) : ℝ :=
  -(s ^ 2) * j s + 2 * ∫ t in (0 : ℝ)..s, t * j t

/-- Geometric coupling scalar `K = ∫₀^{2H} j(s) g(s) [s χ(s) + ∫₀ˢ χ(t) dt] ds`. -/
def scalarK (H : ℝ) (j g : ℝ → ℝ) : ℝ :=
  ∫ s in (0 : ℝ)..(2 * H),
    (j s * g s) * (s * metricChi j s + ∫ t in (0 : ℝ)..s, metricChi j t)

/-- Mixed lag kernel `L_G(s) = s j(s) G(s) - ∫₀ˢ j(t) G(t) dt` for launch profile `G`. -/
def lagKernel (j G : ℝ → ℝ) (s : ℝ) : ℝ :=
  s * j s * G s - ∫ t in (0 : ℝ)..s, j t * G t

/-- Connected-response integral `Q_G = ∫₀^{2H} j(s) [∫₀ˢ L_G(t) dt + s L_G(s) - G(s) χ(s) / 2] ds`. -/
def responseQ (H : ℝ) (j G : ℝ → ℝ) : ℝ :=
  ∫ s in (0 : ℝ)..(2 * H),
    j s * ((∫ t in (0 : ℝ)..s, lagKernel j G t) + s * lagKernel j G s - G s * metricChi j s / 2)

/-- Companion pair-timing scalar `D = -∫₀^{2H} χ(s) ds`. -/
def scalarD (H : ℝ) (j : ℝ → ℝ) : ℝ :=
  -(∫ s in (0 : ℝ)..(2 * H), metricChi j s)

/-- Excess internal-energy quadratic profile `P_μ(s)` for initial canonical momentum `p_c(0) = α μ`. -/
def excessProfile (j : ℝ → ℝ) (μ F s : ℝ) : ℝ :=
  j s * (μ + F * s) ^ 2 / 2 - F * ∫ t in (0 : ℝ)..s, j t * (μ + F * t)

/-- Leading non-affine return-angle functional `(h - h_aff)_lead` at `ℓ = 0`, `p_c(0) = α μ`. -/
def nonAffineAngle (H : ℝ) (j g : ℝ → ℝ) (α μ F : ℝ) : ℝ :=
  (α ^ 6) * ∫ s in (0 : ℝ)..(2 * H),
    (j s * g s) * ((μ + F * s) * excessProfile j μ F s +
      F * ∫ t in (0 : ℝ)..s, excessProfile j μ F t)

/-! ### Paired `A3` Fluid-Parcel Reciprocal Chart (`0 < a < 1/2`, `c = 1/4 - a²`) -/

def recDenom (a ϑ : ℝ) : ℝ := Real.sqrt (1 / 4 - a ^ 2 * (Real.cos ϑ) ^ 2)

def recU (a ϑ : ℝ) : ℝ :=
  Real.sqrt (1 / 4 - a ^ 2) * (1 - 2 * a * Real.cos ϑ) / (2 * recDenom a ϑ)

def recW (a ϑ : ℝ) : ℝ :=
  a * Real.sin ϑ / Real.sqrt (recDenom a ϑ * (recDenom a ϑ + Real.sqrt (1 / 4 - a ^ 2)))

def recParcelMetric (mp R Hcav a ϑ : ℝ) : ℝ :=
  let c := 1 / 4 - a ^ 2
  let u1 := recU a ϑ
  let du1 := deriv (recU a) ϑ
  let dw := deriv (recW a) ϑ
  mp * (R ^ 2 * (u1 + c / u1) * (du1 ^ 2 / (4 * u1 ^ 2)) + 2 * Hcav ^ 2 * dw ^ 2)

def recArcLength (mp R Hcav a ϑ : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..ϑ, Real.sqrt (recParcelMetric mp R Hcav a t)

/-! ### Coupled Arc-Length Internal Energy & Phase-Torus Observables -/

def internalArcEnergy {r : ℕ} (j Jax V : ℝ → ℝ) (ell s q p : ℝ) (A : Fin r → ℂ) : ℝ :=
  j s * p ^ 2 / 2 + V q + (∑ m : Fin r, Complex.normSq (A m)) / 2 + ell ^ 2 / (2 * Jax s)

def seamForce (b ρ φ : Fin 3 → ℝ) : ℝ :=
  ∑ m : Fin 3, b m * ρ m * Real.cos (φ m)

def triadPhases (φ₁ φ₂ ψ : ℝ) : Fin 3 → ℝ :=
  ![φ₁, φ₂, φ₁ + φ₂ + ψ]

def torus2Avg (f : ℝ → ℝ → ℝ) : ℝ :=
  (1 / (2 * Real.pi) ^ 2) * ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
    ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f φ₁ φ₂

def torus3AvgC (f : (Fin 3 → ℝ) → ℂ) : ℂ :=
  ((1 / (2 * Real.pi) ^ 3 : ℝ) : ℂ) *
    ∫ φ₀ in (0 : ℝ)..(2 * Real.pi),
      ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
        ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f ![φ₀, φ₁, φ₂]

def initShiftedAmp (ρ φ : Fin 3 → ℝ) (m : Fin 3) : ℂ :=
  (ρ m : ℂ) * Complex.exp (-Complex.I * (φ m : ℂ))

def leadShiftedTangent (H : ℝ) (j g : ℝ → ℝ) (α : ℝ) (b ρ : Fin 3 → ℝ)
    (u v : Fin 3 → Fin 3 → ℝ) (shift : Fin 3 → ℂ) (φ : Fin 3 → ℝ) (m : Fin 3) : ℂ :=
  let rad : ℝ := -(α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H j g
  let jit : ℝ := ∑ k : Fin 3, (u m k * Real.cos (φ k) + v m k * Real.sin (φ k))
  (rad : ℂ) + Complex.I * initShiftedAmp ρ φ m * (jit : ℂ) + shift m

def leadUnshiftedTangent (H : ℝ) (j g : ℝ → ℝ) (α : ℝ) (b ρ : Fin 3 → ℝ)
    (u v : Fin 3 → Fin 3 → ℝ) (shift : Fin 3 → ℂ) (φ : Fin 3 → ℝ) (m : Fin 3) : ℂ :=
  leadShiftedTangent H j g α b ρ u v shift φ m +
    (((α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H j g : ℝ) : ℂ)

def connectedTripleDeriv (A dA : (Fin 3 → ℝ) → Fin 3 → ℂ) : ℂ :=
  let c0 := fun φ m => dA φ m - torus3AvgC (fun ψ => dA ψ m)
  torus3AvgC fun φ =>
    c0 φ 0 * A φ 1 * star (A φ 2) +
    A φ 0 * c0 φ 1 * star (A φ 2) +
    A φ 0 * A φ 1 * star (c0 φ 2)

/-! ### 1D Calculus, Symmetry-Folding, and Zero-Mean Chebyshev Helpers -/

private def prim0 (f : ℝ → ℝ) (s : ℝ) : ℝ := ∫ t in (0 : ℝ)..s, f t
private def prim1 (f : ℝ → ℝ) (s : ℝ) : ℝ := ∫ t in (0 : ℝ)..s, t * f t
private def prim2 (f : ℝ → ℝ) (s : ℝ) : ℝ := ∫ t in (0 : ℝ)..s, t ^ 2 * f t

private lemma hasDerivAt_prim {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    (f : ℝ → E) (hf : Continuous f) (a s : ℝ) :
    HasDerivAt (fun u => ∫ t in a..u, f t) (f s) s :=
  integral_hasDerivAt_right (hf.intervalIntegrable a s)
    hf.stronglyMeasurable.stronglyMeasurableAtFilter hf.continuousAt

private lemma continuous_prim {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    (f : ℝ → E) (hf : Continuous f) (a : ℝ) :
    Continuous (fun u => ∫ t in a..u, f t) :=
  continuous_iff_continuousAt.mpr fun s => (hasDerivAt_prim f hf a s).continuousAt

private lemma eq_of_hasDerivAt_zero {f : ℝ → ℝ} (hf : ∀ t, HasDerivAt f 0 t) (s : ℝ) :
    f s = f 0 := by
  have h := integral_eq_sub_of_hasDerivAt (fun t _ => hf t) (continuous_const.intervalIntegrable 0 s)
  simp only [intervalIntegral.integral_zero] at h
  linarith

private lemma ibp_prim (f h : ℝ → ℝ) (hf : Continuous f) (hh : Continuous h) (T : ℝ) :
    ∫ s in (0 : ℝ)..T, f s * prim0 h s =
      prim0 f T * prim0 h T - ∫ s in (0 : ℝ)..T, prim0 f s * h s := by
  have hF_cont : Continuous (prim0 f) := continuous_prim f hf 0
  have hH_cont : Continuous (prim0 h) := continuous_prim h hh 0
  have hprod : ∀ s ∈ Set.uIcc (0 : ℝ) T,
      HasDerivAt (fun u => prim0 f u * prim0 h u) (f s * prim0 h s + prim0 f s * h s) s :=
    fun s _ => (hasDerivAt_prim f hf 0 s).mul (hasDerivAt_prim h hh 0 s)
  have hint1 : IntervalIntegrable (fun s => f s * prim0 h s) volume 0 T :=
    (show Continuous (fun s => f s * prim0 h s) from hf.mul hH_cont).intervalIntegrable 0 T
  have hint2 : IntervalIntegrable (fun s => prim0 f s * h s) volume 0 T :=
    (show Continuous (fun s => prim0 f s * h s) from hF_cont.mul hh).intervalIntegrable 0 T
  have hftc := integral_eq_sub_of_hasDerivAt hprod (hint1.add hint2)
  rw [intervalIntegral.integral_add hint1 hint2] at hftc
  have hF0 : prim0 f 0 = 0 := intervalIntegral.integral_same
  rw [hF0, zero_mul, sub_zero] at hftc
  linarith

private lemma split_two_H (H : ℝ) (f : ℝ → ℝ) (hf : Continuous f) :
    ∫ s in (0 : ℝ)..(2 * H), f s = ∫ s in (0 : ℝ)..H, (f s + f (s + H)) := by
  have h1 : ∫ s in (0 : ℝ)..(2 * H), f s =
      (∫ s in (0 : ℝ)..H, f s) + ∫ s in H..(2 * H), f s :=
    (integral_add_adjacent_intervals (hf.intervalIntegrable 0 H)
      (hf.intervalIntegrable H (2 * H))).symm
  have h2 : ∫ s in (0 : ℝ)..H, f (s + H) = ∫ s in H..(2 * H), f s := by
    have hc := integral_comp_add_right f H (a := 0) (b := H)
    have ha : (0 : ℝ) + H = H := by ring
    have hb : H + H = 2 * H := by ring
    rwa [ha, hb] at hc
  have hi2 : IntervalIntegrable (fun s => f (s + H)) volume 0 H :=
    (hf.comp (continuous_id.add continuous_const)).intervalIntegrable 0 H
  rw [h1, ← h2, ← intervalIntegral.integral_add (hf.intervalIntegrable 0 H) hi2]

private lemma split_half_H (H : ℝ) (f : ℝ → ℝ) (hf : Continuous f) :
    ∫ s in (0 : ℝ)..H, f s =
      ∫ z in (0 : ℝ)..(H / 2), (f (H / 2 - z) + f (H / 2 + z)) := by
  have h1 : ∫ s in (0 : ℝ)..H, f s =
      (∫ s in (0 : ℝ)..(H / 2), f s) + ∫ s in (H / 2)..H, f s :=
    (integral_add_adjacent_intervals (hf.intervalIntegrable 0 (H / 2))
      (hf.intervalIntegrable (H / 2) H)).symm
  have hleft : ∫ z in (0 : ℝ)..(H / 2), f (H / 2 - z) = ∫ s in (0 : ℝ)..(H / 2), f s := by
    have hc := integral_comp_sub_left f (H / 2) (a := 0) (b := H / 2)
    have ha : H / 2 - H / 2 = (0 : ℝ) := by ring
    have hb : H / 2 - (0 : ℝ) = H / 2 := by ring
    rwa [ha, hb] at hc
  have hright : ∫ z in (0 : ℝ)..(H / 2), f (H / 2 + z) = ∫ s in (H / 2)..H, f s := by
    have hfun : (fun z => f (H / 2 + z)) = (fun z => f (z + H / 2)) := by
      funext z; congr 1; ring
    rw [hfun]
    have hc := integral_comp_add_right f (H / 2) (a := 0) (b := H / 2)
    have ha : (0 : ℝ) + H / 2 = H / 2 := by ring
    have hb : H / 2 + H / 2 = H := by ring
    rwa [ha, hb] at hc
  have hiL : IntervalIntegrable (fun z => f (H / 2 - z)) volume 0 (H / 2) :=
    (hf.comp (continuous_const.sub continuous_id)).intervalIntegrable 0 (H / 2)
  have hiR : IntervalIntegrable (fun z => f (H / 2 + z)) volume 0 (H / 2) :=
    (hf.comp (continuous_const.add continuous_id)).intervalIntegrable 0 (H / 2)
  rw [h1, ← hleft, ← hright, ← intervalIntegral.integral_add hiL hiR]

private lemma integral_zero_of_anti_refl (H : ℝ) (f : ℝ → ℝ) (hf : Continuous f)
    (hanti : ∀ s, f (H - s) = -f s) :
    ∫ s in (0 : ℝ)..H, f s = 0 := by
  rw [split_half_H H f hf]
  have hzero : (fun z => f (H / 2 - z) + f (H / 2 + z)) = fun _ => (0 : ℝ) := by
    funext z
    have hz : H / 2 + z = H - (H / 2 - z) := by ring
    rw [hz, hanti]
    ring
  rw [hzero, intervalIntegral.integral_zero]

private lemma fold_anti_refl (H : ℝ) (r k : ℝ → ℝ) (hr : Continuous r) (hk : Continuous k)
    (hr_anti : ∀ s, r (s + H) = -r s) (hr_refl : ∀ s, r (H - s) = -r s) :
    ∫ s in (0 : ℝ)..(2 * H), r s * k s =
      ∫ z in (0 : ℝ)..(H / 2), (-r (H / 2 - z)) *
        ((k (H / 2 - z + H) - k (H / 2 - z)) - (k (H / 2 + z + H) - k (H / 2 + z))) := by
  rw [split_two_H H (fun s => r s * k s) (hr.mul hk)]
  have hstep1 : (fun s => r s * k s + r (s + H) * k (s + H)) =
      fun s => (-r s) * (k (s + H) - k s) := by
    funext s; rw [hr_anti]; ring
  rw [hstep1]
  have hcont : Continuous (fun s => (-r s) * (k (s + H) - k s)) :=
    hr.neg.mul ((hk.comp (continuous_id.add continuous_const)).sub hk)
  rw [split_half_H H _ hcont]
  have hstep2 : (fun z => (-r (H / 2 - z)) * (k (H / 2 - z + H) - k (H / 2 - z)) +
        (-r (H / 2 + z)) * (k (H / 2 + z + H) - k (H / 2 + z))) =
      fun z => (-r (H / 2 - z)) *
        ((k (H / 2 - z + H) - k (H / 2 - z)) - (k (H / 2 + z + H) - k (H / 2 + z))) := by
    funext z
    have hz : H / 2 + z = H - (H / 2 - z) := by ring
    have hrz : r (H / 2 + z) = -r (H / 2 - z) := by rw [hz, hr_refl]
    rw [hrz]; ring
  rw [hstep2]

/-- Strict 1D reverse-Chebyshev inequality for a zero-mean strictly decreasing factor `v`
multiplied by a strictly increasing factor `w` on `[0, b]` (`0 < b`). -/
private lemma strict_chebyshev_zero_mean {b : ℝ} (hb : 0 < b) {w v : ℝ → ℝ}
    (hw_cont : ContinuousOn w (Set.Icc 0 b)) (hv_cont : ContinuousOn v (Set.Icc 0 b))
    (hw_mono : StrictMonoOn w (Set.Icc 0 b)) (hv_anti : StrictAntiOn v (Set.Icc 0 b))
    (hv_mean : ∫ z in (0 : ℝ)..b, v z = 0) :
    ∫ z in (0 : ℝ)..b, w z * v z < 0 := by
  have h0_mem : (0 : ℝ) ∈ Set.Icc 0 b := ⟨le_rfl, hb.le⟩
  have hb_mem : b ∈ Set.Icc 0 b := ⟨hb.le, le_rfl⟩
  have hv0_pos : 0 < v 0 := by
    by_contra hnot
    have hle : v 0 ≤ 0 := le_of_not_gt hnot
    have hneg_pos : 0 < ∫ z in (0 : ℝ)..b, -v z := by
      apply integral_pos hb (show ContinuousOn (fun z => -v z) (Set.Icc 0 b) from hv_cont.neg)
      · intro z hz
        have hz_mem : z ∈ Set.Icc 0 b := ⟨hz.1.le, hz.2⟩
        have hlt := @hv_anti 0 h0_mem z hz_mem hz.1
        linarith
      · refine ⟨b, hb_mem, ?_⟩
        have hlt := @hv_anti 0 h0_mem b hb_mem hb
        linarith
    rw [intervalIntegral.integral_neg, hv_mean] at hneg_pos
    linarith
  have hvb_neg : v b < 0 := by
    by_contra hnot
    have hge : 0 ≤ v b := le_of_not_gt hnot
    have hpos : 0 < ∫ z in (0 : ℝ)..b, v z := by
      apply integral_pos hb hv_cont
      · intro z hz
        have hz_mem : z ∈ Set.Icc 0 b := ⟨hz.1.le, hz.2⟩
        by_cases hzb : z = b
        · subst hzb; linarith
        · have hlt := @hv_anti z hz_mem b hb_mem (lt_of_le_of_ne hz.2 hzb)
          linarith
      · exact ⟨0, h0_mem, hv0_pos⟩
    linarith
  have h0_in : (0 : ℝ) ∈ Set.Icc (v b) (v 0) := ⟨hvb_neg.le, hv0_pos.le⟩
  obtain ⟨c, hc_mem, hvc⟩ := intermediate_value_Icc' hb.le hv_cont h0_in
  have hc_pos : 0 < c := by
    apply lt_of_le_of_ne hc_mem.1
    intro h0c
    rw [← h0c] at hvc
    linarith
  have hprod_pos : 0 < ∫ z in (0 : ℝ)..b, -(w z - w c) * v z := by
    apply integral_pos hb
      (show ContinuousOn (fun z => -(w z - w c) * v z) (Set.Icc 0 b) from
        ((hw_cont.sub continuousOn_const).neg.mul hv_cont))
    · intro z hz
      have hz_mem : z ∈ Set.Icc 0 b := ⟨hz.1.le, hz.2⟩
      rcases lt_trichotomy z c with hlt | hzc | hgt
      · have hw_lt := @hw_mono z hz_mem c hc_mem hlt
        have hv_gt := @hv_anti z hz_mem c hc_mem hlt
        rw [hvc] at hv_gt
        nlinarith
      · rw [hzc, hvc]; linarith
      · have hw_gt := @hw_mono c hc_mem z hz_mem hgt
        have hv_lt := @hv_anti c hc_mem z hz_mem hgt
        rw [hvc] at hv_lt
        nlinarith
    · refine ⟨0, h0_mem, ?_⟩
      have hw_lt := @hw_mono 0 h0_mem c hc_mem hc_pos
      nlinarith
  have hint_wv : IntervalIntegrable (fun z => w z * v z) volume 0 b :=
    (show ContinuousOn (fun z => w z * v z) (Set.Icc 0 b) from hw_cont.mul hv_cont).intervalIntegrable_of_Icc hb.le
  have hint_cv : IntervalIntegrable (fun z => w c * v z) volume 0 b :=
    (show ContinuousOn (fun z => w c * v z) (Set.Icc 0 b) from continuousOn_const.mul hv_cont).intervalIntegrable_of_Icc hb.le
  have hsplit : (fun z => -(w z - w c) * v z) =
      fun z => w c * v z - w z * v z := by funext z; ring
  rw [hsplit, intervalIntegral.integral_sub hint_cv hint_wv,
      intervalIntegral.integral_const_mul, hv_mean, mul_zero, zero_sub] at hprod_pos
  linarith

/-! ### Symmetry-Class Identities (`Q_g = -K / S`, Cubic Normal Form, Constant-Inertia Control) -/

section SymmetryIdentities

private lemma hasDerivAt_H_sub (H t : ℝ) : HasDerivAt (fun u => H - u) (-1) t := by
  have h := (hasDerivAt_const t H).sub (hasDerivAt_id t)
  convert h using 1
  · funext u; rfl
  · ring

private lemma sym_moment_shifts {H : ℝ} (S0 : ReciprocalSymmetry H) :
    (∀ s, prim0 S0.j (s + H) = prim0 S0.j H + prim0 S0.j s) ∧
    (∀ s, prim0 S0.j (H - s) = prim0 S0.j H - prim0 S0.j s) ∧
    prim1 S0.j H = H * prim0 S0.j H / 2 ∧
    (∀ s, prim1 S0.j (s + H) = prim1 S0.j s + H * prim0 S0.j s + H * prim0 S0.j H / 2) ∧
    (∀ s, prim1 S0.j (H - s) = prim1 S0.j s - H * prim0 S0.j s + H * prim0 S0.j H / 2) ∧
    (∀ s, prim2 S0.j (s + H) = prim2 S0.j s + 2 * H * prim1 S0.j s + H ^ 2 * prim0 S0.j s + prim2 S0.j H) ∧
    (∀ s, prim2 S0.j (H - s) = prim2 S0.j H - prim2 S0.j s + 2 * H * prim1 S0.j s - H ^ 2 * prim0 S0.j s) ∧
    (∀ s, prim0 (metricChi S0.j) s = 2 * s * prim1 S0.j s - 3 * prim2 S0.j s) := by
  have hj1 : Continuous (fun t => t * S0.j t) := continuous_id.mul S0.hj_cont
  have hj2 : Continuous (fun t => t ^ 2 * S0.j t) := (continuous_id.pow 2).mul S0.hj_cont
  have hC_der : ∀ s, HasDerivAt (prim0 S0.j) (S0.j s) s := hasDerivAt_prim S0.j S0.hj_cont 0
  have hB_der : ∀ s, HasDerivAt (prim1 S0.j) (s * S0.j s) s := hasDerivAt_prim _ hj1 0
  have hM2_der : ∀ s, HasDerivAt (prim2 S0.j) (s ^ 2 * S0.j s) s := hasDerivAt_prim _ hj2 0
  have hC0 : prim0 S0.j 0 = 0 := intervalIntegral.integral_same
  have hB0 : prim1 S0.j 0 = 0 := intervalIntegral.integral_same
  have hM20 : prim2 S0.j 0 = 0 := intervalIntegral.integral_same
  have hC_per : ∀ s, prim0 S0.j (s + H) = prim0 S0.j H + prim0 S0.j s := by
    intro s
    have hd : ∀ t, HasDerivAt (fun u => prim0 S0.j (u + H) - prim0 S0.j u) 0 t := by
      intro t
      have h1 := (hC_der (t + H)).comp t ((hasDerivAt_id t).add_const H)
      convert h1.sub (hC_der t) using 1
      · funext u; rfl
      · rw [S0.hj_per]; ring
    have h0 := eq_of_hasDerivAt_zero hd s
    simp only [zero_add, hC0, sub_zero] at h0
    linarith
  have hC_refl : ∀ s, prim0 S0.j (H - s) = prim0 S0.j H - prim0 S0.j s := by
    intro s
    have hd : ∀ t, HasDerivAt (fun u => prim0 S0.j (H - u) + prim0 S0.j u) 0 t := by
      intro t
      have h1 := (hC_der (H - t)).comp t (hasDerivAt_H_sub H t)
      convert h1.add (hC_der t) using 1
      · funext u; rfl
      · rw [S0.hj_refl]; ring
    have h0 := eq_of_hasDerivAt_zero hd s
    simp only [sub_zero, hC0, add_zero] at h0
    linarith
  have hB_refl_aux : ∀ s, prim1 S0.j (H - s) - prim1 S0.j s + H * prim0 S0.j s = prim1 S0.j H := by
    intro s
    have hd : ∀ t, HasDerivAt (fun u => prim1 S0.j (H - u) - prim1 S0.j u + H * prim0 S0.j u) 0 t := by
      intro t
      have h1 := (hB_der (H - t)).comp t (hasDerivAt_H_sub H t)
      convert (h1.sub (hB_der t)).add ((hC_der t).const_mul H) using 1
      · funext u; rfl
      · rw [S0.hj_refl]; ring
    have h0 := eq_of_hasDerivAt_zero hd s
    simpa [hB0, hC0] using h0
  have hBH : prim1 S0.j H = H * prim0 S0.j H / 2 := by
    have hH := hB_refl_aux H
    simp only [sub_self, hB0, zero_sub] at hH
    linarith
  have hB_per : ∀ s, prim1 S0.j (s + H) = prim1 S0.j s + H * prim0 S0.j s + H * prim0 S0.j H / 2 := by
    intro s
    have hd : ∀ t, HasDerivAt (fun u => prim1 S0.j (u + H) - prim1 S0.j u - H * prim0 S0.j u) 0 t := by
      intro t
      have h1 := (hB_der (t + H)).comp t ((hasDerivAt_id t).add_const H)
      convert (h1.sub (hB_der t)).sub ((hC_der t).const_mul H) using 1
      · funext u; rfl
      · rw [S0.hj_per]; ring
    have h0 := eq_of_hasDerivAt_zero hd s
    simp only [zero_add, hB0, hC0, mul_zero, sub_zero, hBH] at h0
    linarith
  have hB_refl : ∀ s, prim1 S0.j (H - s) = prim1 S0.j s - H * prim0 S0.j s + H * prim0 S0.j H / 2 := by
    intro s
    linarith [hB_refl_aux s]
  have hM2_per : ∀ s, prim2 S0.j (s + H) =
      prim2 S0.j s + 2 * H * prim1 S0.j s + H ^ 2 * prim0 S0.j s + prim2 S0.j H := by
    intro s
    have hd : ∀ t, HasDerivAt (fun u => prim2 S0.j (u + H) - prim2 S0.j u -
        2 * H * prim1 S0.j u - H ^ 2 * prim0 S0.j u) 0 t := by
      intro t
      have h1 := (hM2_der (t + H)).comp t ((hasDerivAt_id t).add_const H)
      convert (((h1.sub (hM2_der t)).sub ((hB_der t).const_mul (2 * H))).sub
        ((hC_der t).const_mul (H ^ 2))) using 1
      · funext u; rfl
      · rw [S0.hj_per]; ring
    have h0 := eq_of_hasDerivAt_zero hd s
    simp only [zero_add, hM20, hB0, hC0, mul_zero, sub_zero] at h0
    linarith
  have hM2_refl : ∀ s, prim2 S0.j (H - s) =
      prim2 S0.j H - prim2 S0.j s + 2 * H * prim1 S0.j s - H ^ 2 * prim0 S0.j s := by
    intro s
    have hd : ∀ t, HasDerivAt (fun u => prim2 S0.j (H - u) + prim2 S0.j u -
        2 * H * prim1 S0.j u + H ^ 2 * prim0 S0.j u) 0 t := by
      intro t
      have h1 := (hM2_der (H - t)).comp t (hasDerivAt_H_sub H t)
      convert (((h1.add (hM2_der t)).sub ((hB_der t).const_mul (2 * H))).add
        ((hC_der t).const_mul (H ^ 2))) using 1
      · funext u; rfl
      · rw [S0.hj_refl]; ring
    have h0 := eq_of_hasDerivAt_zero hd s
    simp only [sub_zero, hM20, hB0, hC0, mul_zero, add_zero] at h0
    linarith
  have hchi_int : ∀ s, prim0 (metricChi S0.j) s = 2 * s * prim1 S0.j s - 3 * prim2 S0.j s := by
    intro s
    have hchi_cont : Continuous (metricChi S0.j) :=
      ((continuous_id.pow 2).neg.mul S0.hj_cont).add (continuous_const.mul (continuous_prim _ hj1 0))
    have hd : ∀ t, HasDerivAt (fun u => prim0 (metricChi S0.j) u -
        (2 * u * prim1 S0.j u - 3 * prim2 S0.j u)) 0 t := by
      intro t
      have h1 := hasDerivAt_prim (metricChi S0.j) hchi_cont 0 t
      have h2 := (((hasDerivAt_id t).const_mul 2).mul (hB_der t)).sub ((hM2_der t).const_mul 3)
      convert h1.sub h2 using 1
      · funext u; rfl
      · unfold metricChi prim1; dsimp [id]; ring
    have h0 := eq_of_hasDerivAt_zero hd s
    have hchi0 : prim0 (metricChi S0.j) 0 = 0 := intervalIntegral.integral_same
    rw [hchi0, hB0, hM20] at h0
    linarith
  exact ⟨hC_per, hC_refl, hBH, hB_per, hB_refl, hM2_per, hM2_refl, hchi_int⟩

private lemma sym_R_vanish {H : ℝ} (S0 : ReciprocalSymmetry H) :
    (∫ s in (0 : ℝ)..H, S0.j s * S0.g s = 0) ∧
    (∫ s in (0 : ℝ)..(2 * H), S0.j s * S0.g s = 0) ∧
    (∫ s in (0 : ℝ)..(2 * H), s * (S0.j s * S0.g s) = 0) ∧
    (∫ s in (0 : ℝ)..(2 * H), (S0.j s * S0.g s) * S0.j s = 0) ∧
    (∫ s in (0 : ℝ)..(2 * H), (S0.j s * S0.g s) * (s * S0.j s) = 0) ∧
    (∫ s in (0 : ℝ)..(2 * H), (S0.j s * S0.g s) * prim0 S0.j s = 0) := by
  have hR_cont : Continuous (fun s => S0.j s * S0.g s) := S0.hj_cont.mul S0.hg_cont
  have hR_anti : ∀ s, S0.j (s + H) * S0.g (s + H) = -(S0.j s * S0.g s) := fun s => by
    rw [S0.hj_per, S0.hg_anti]; ring
  have hR_refl : ∀ s, S0.j (H - s) * S0.g (H - s) = -(S0.j s * S0.g s) := fun s => by
    rw [S0.hj_refl, S0.hg_refl]; ring
  have hC_cont : Continuous (prim0 S0.j) := continuous_prim S0.j S0.hj_cont 0
  rcases sym_moment_shifts S0 with ⟨hC_per, _, _, _, _, _, _, _⟩
  have hRH : ∫ s in (0 : ℝ)..H, S0.j s * S0.g s = 0 :=
    integral_zero_of_anti_refl H _ hR_cont hR_refl
  have hRjH : ∫ s in (0 : ℝ)..H, (S0.j s * S0.g s) * S0.j s = 0 := by
    apply integral_zero_of_anti_refl H (fun s => (S0.j s * S0.g s) * S0.j s) (hR_cont.mul S0.hj_cont)
    intro s; rw [hR_refl, S0.hj_refl]; ring
  refine ⟨hRH, ?_, ?_, ?_, ?_, ?_⟩
  · rw [split_two_H H (fun s => S0.j s * S0.g s) hR_cont]
    have h0 : (fun s => S0.j s * S0.g s + S0.j (s + H) * S0.g (s + H)) = fun _ => (0 : ℝ) := by
      funext s; rw [hR_anti]; ring
    rw [h0, intervalIntegral.integral_zero]
  · rw [split_two_H H (fun s => s * (S0.j s * S0.g s)) (continuous_id.mul hR_cont)]
    have h1 : (fun s => s * (S0.j s * S0.g s) + (s + H) * (S0.j (s + H) * S0.g (s + H))) =
        fun s => (-H) * (S0.j s * S0.g s) := by
      funext s; rw [hR_anti]; ring
    rw [h1, intervalIntegral.integral_const_mul, hRH, mul_zero]
  · rw [split_two_H H (fun s => (S0.j s * S0.g s) * S0.j s) (hR_cont.mul S0.hj_cont)]
    have h0 : (fun s => (S0.j s * S0.g s) * S0.j s + (S0.j (s + H) * S0.g (s + H)) * S0.j (s + H)) =
        fun _ => (0 : ℝ) := by
      funext s; rw [hR_anti, S0.hj_per]; ring
    rw [h0, intervalIntegral.integral_zero]
  · rw [split_two_H H (fun s => (S0.j s * S0.g s) * (s * S0.j s)) (hR_cont.mul (continuous_id.mul S0.hj_cont))]
    have h1 : (fun s => (S0.j s * S0.g s) * (s * S0.j s) +
          (S0.j (s + H) * S0.g (s + H)) * ((s + H) * S0.j (s + H))) =
        fun s => (-H) * ((S0.j s * S0.g s) * S0.j s) := by
      funext s; rw [hR_anti, S0.hj_per]; ring
    rw [h1, intervalIntegral.integral_const_mul, hRjH, mul_zero]
  · rw [split_two_H H (fun s => (S0.j s * S0.g s) * prim0 S0.j s) (hR_cont.mul hC_cont)]
    have h1 : (fun s => (S0.j s * S0.g s) * prim0 S0.j s +
          (S0.j (s + H) * S0.g (s + H)) * prim0 S0.j (s + H)) =
        fun s => (-prim0 S0.j H) * (S0.j s * S0.g s) := by
      funext s; rw [hR_anti, hC_per]; ring
    rw [h1, intervalIntegral.integral_const_mul, hRH, mul_zero]

/-- Exact folded representation of `K`, `Q_g = -K / (2H)`, and the initial-momentum cubic normal form
on the symmetry class `ReciprocalSymmetry H`. -/
private theorem sym_common_identities {H : ℝ} (S0 : ReciprocalSymmetry H) :
    responseQ H S0.j S0.g = -scalarK H S0.j S0.g / (2 * H) ∧
    scalarK H S0.j S0.g = 4 * H ^ 2 * ∫ z in (0 : ℝ)..(H / 2), (-S0.j (H / 2 - z) * S0.g (H / 2 - z)) *
      (-(∫ u in (0 : ℝ)..z, (S0.j (H / 2 - u) - S0.j (H / 2 - z))) -
        2 * z * (prim0 S0.j H / H - S0.j (H / 2 - z))) ∧
    scalarD H S0.j = 2 * ∫ t in (0 : ℝ)..(H / 2), S0.j t * (6 * t ^ 2 - 6 * H * t + H ^ 2) ∧
    (∀ α μ F : ℝ,
      nonAffineAngle H S0.j S0.g α μ F =
        -(α ^ 6) * (scalarK H S0.j S0.g / (2 * H)) * F ^ 2 * (μ + (2 * H) * F / 2)) := by
  have hH0 : H ≠ 0 := ne_of_gt S0.hH
  let R := fun s => S0.j s * S0.g s
  let Pkern := fun s => prim1 S0.j s - 2 * s * prim0 S0.j s + (3 / 2 : ℝ) * s ^ 2 * S0.j s
  let GK := fun s => -(s ^ 3) * S0.j s + 4 * s * prim1 S0.j s - 3 * prim2 S0.j s
  have hR_cont : Continuous R := S0.hj_cont.mul S0.hg_cont
  have hC_cont : Continuous (prim0 S0.j) := continuous_prim S0.j S0.hj_cont 0
  have hB_cont : Continuous (prim1 S0.j) := continuous_prim _ (continuous_id.mul S0.hj_cont) 0
  have hM2_cont : Continuous (prim2 S0.j) := continuous_prim _ ((continuous_id.pow 2).mul S0.hj_cont) 0
  have hP_cont : Continuous Pkern :=
    (hB_cont.sub ((continuous_const.mul continuous_id).mul hC_cont)).add
      ((continuous_const.mul (continuous_id.pow 2)).mul S0.hj_cont)
  have hGK_cont : Continuous GK :=
    (((continuous_id.pow 3).neg.mul S0.hj_cont).add
      ((continuous_const.mul continuous_id).mul hB_cont)).sub (continuous_const.mul hM2_cont)
  have hR_anti : ∀ s, R (s + H) = -R s := fun s => by dsimp [R]; rw [S0.hj_per, S0.hg_anti]; ring
  have hR_refl : ∀ s, R (H - s) = -R s := fun s => by dsimp [R]; rw [S0.hj_refl, S0.hg_refl]; ring
  rcases sym_moment_shifts S0 with ⟨hC_per, hC_refl, hBH, hB_per, hB_refl, hM2_per, hM2_refl, hchi_int⟩
  rcases sym_R_vanish S0 with ⟨_, hR2H, hsR2H, hRj2H, hsRj2H, hRC2H⟩
  -- 1. Express K = ∫ R * GK
  have hK_eq : scalarK H S0.j S0.g = ∫ s in (0 : ℝ)..(2 * H), R s * GK s := by
    unfold scalarK
    congr 1; funext s
    have hc : ∫ t in (0 : ℝ)..s, metricChi S0.j t = prim0 (metricChi S0.j) s := rfl
    rw [hc, hchi_int s]
    dsimp [R, GK]; unfold metricChi prim1; ring
  -- 2. Express Qg = ∫ R * Pkern
  have hQg_eq : responseQ H S0.j S0.g = ∫ s in (0 : ℝ)..(2 * H), R s * Pkern s := by
    have hPR_cont : Continuous (prim0 R) := continuous_prim R hR_cont 0
    have hL_cont : Continuous (lagKernel S0.j S0.g) :=
      ((continuous_id.mul S0.hj_cont).mul S0.hg_cont).sub hPR_cont
    have hIL_eq : ∀ s, prim0 (lagKernel S0.j S0.g) s = 2 * prim1 R s - s * prim0 R s := by
      intro s
      have hd : ∀ t, HasDerivAt (fun u => prim0 (lagKernel S0.j S0.g) u -
          (2 * prim1 R u - u * prim0 R u)) 0 t := by
        intro t
        have h1 := hasDerivAt_prim _ hL_cont 0 t
        have h2 := ((hasDerivAt_prim _ (continuous_id.mul hR_cont) 0 t).const_mul 2).sub
          ((hasDerivAt_id t).mul (hasDerivAt_prim R hR_cont 0 t))
        convert h1.sub h2 using 1
        · funext u; rfl
        · unfold lagKernel; dsimp [R, id]; ring
      have h0 := eq_of_hasDerivAt_zero hd s
      have hIL0 : prim0 (lagKernel S0.j S0.g) 0 = 0 := intervalIntegral.integral_same
      have hQR0 : prim1 R 0 = 0 := intervalIntegral.integral_same
      have hPR0 : prim0 R 0 = 0 := intervalIntegral.integral_same
      rw [hIL0, hQR0, hPR0] at h0
      linarith
    have hIC_eq : ∀ s, prim0 (prim0 S0.j) s = s * prim0 S0.j s - prim1 S0.j s := by
      intro s
      have hd : ∀ t, HasDerivAt (fun u => prim0 (prim0 S0.j) u -
          (u * prim0 S0.j u - prim1 S0.j u)) 0 t := by
        intro t
        have h1 := hasDerivAt_prim (prim0 S0.j) hC_cont 0 t
        have h2 := ((hasDerivAt_id t).mul (hasDerivAt_prim S0.j S0.hj_cont 0 t)).sub
          (hasDerivAt_prim _ (continuous_id.mul S0.hj_cont) 0 t)
        convert h1.sub h2 using 1
        · funext u; rfl
        · unfold prim0; dsimp [id]; ring
      have h0 := eq_of_hasDerivAt_zero hd s
      have hIC0 : prim0 (prim0 S0.j) 0 = 0 := intervalIntegral.integral_same
      have hC0 : prim0 S0.j 0 = 0 := intervalIntegral.integral_same
      have hB0 : prim1 S0.j 0 = 0 := intervalIntegral.integral_same
      rw [hIC0, hC0, hB0] at h0
      linarith
    have hPR2H : prim0 R (2 * H) = 0 := hR2H
    have hQR2H : prim1 R (2 * H) = 0 := hsR2H
    have hIL2H : prim0 (lagKernel S0.j S0.g) (2 * H) = 0 := by
      rw [hIL_eq (2 * H), hQR2H, hPR2H]; ring
    have hibp1 := ibp_prim S0.j (lagKernel S0.j S0.g) S0.hj_cont hL_cont (2 * H)
    rw [hIL2H, mul_zero, zero_sub] at hibp1
    have hibp2 := ibp_prim (prim0 S0.j) R hC_cont hR_cont (2 * H)
    rw [hPR2H, mul_zero, zero_sub] at hibp2
    have hibp3 := ibp_prim (fun s => s * S0.j s) R (continuous_id.mul S0.hj_cont) hR_cont (2 * H)
    rw [hPR2H, mul_zero, zero_sub] at hibp3
    unfold responseQ
    have hsplit1 : (fun s => S0.j s * ((∫ t in (0 : ℝ)..s, lagKernel S0.j S0.g t) +
        s * lagKernel S0.j S0.g s - S0.g s * metricChi S0.j s / 2)) =
      fun s => S0.j s * prim0 (lagKernel S0.j S0.g) s +
        ((s * S0.j s) * (s * R s) - (s * S0.j s) * prim0 R s - R s * metricChi S0.j s / 2) := by
      funext s; unfold lagKernel prim0; dsimp [R]; ring
    have hchi_cont : Continuous (metricChi S0.j) :=
      ((continuous_id.pow 2).neg.mul S0.hj_cont).add (continuous_const.mul hB_cont)
    have hiA : IntervalIntegrable (fun s => S0.j s * prim0 (lagKernel S0.j S0.g) s) volume 0 (2 * H) :=
      (S0.hj_cont.mul (continuous_prim _ hL_cont 0)).intervalIntegrable 0 (2 * H)
    have hiB1 : IntervalIntegrable (fun s => (s * S0.j s) * (s * R s)) volume 0 (2 * H) :=
      ((continuous_id.mul S0.hj_cont).mul (continuous_id.mul hR_cont)).intervalIntegrable 0 (2 * H)
    have hiB2 : IntervalIntegrable (fun s => (s * S0.j s) * prim0 R s) volume 0 (2 * H) :=
      ((continuous_id.mul S0.hj_cont).mul hPR_cont).intervalIntegrable 0 (2 * H)
    have hiB3 : IntervalIntegrable (fun s => R s * metricChi S0.j s / 2) volume 0 (2 * H) :=
      ((hR_cont.mul hchi_cont).div_const 2).intervalIntegrable 0 (2 * H)
    rw [hsplit1, intervalIntegral.integral_add hiA ((hiB1.sub hiB2).sub hiB3),
        intervalIntegral.integral_sub (hiB1.sub hiB2) hiB3,
        intervalIntegral.integral_sub hiB1 hiB2, hibp1]
    have hCL : (fun s => prim0 S0.j s * lagKernel S0.j S0.g s) =
        fun s => (prim0 S0.j s * (s * R s)) - (prim0 S0.j s * prim0 R s) := by
      funext s; unfold lagKernel prim0; dsimp [R]; ring
    have hiC1 : IntervalIntegrable (fun s => prim0 S0.j s * (s * R s)) volume 0 (2 * H) :=
      (hC_cont.mul (continuous_id.mul hR_cont)).intervalIntegrable 0 (2 * H)
    have hiC2 : IntervalIntegrable (fun s => prim0 S0.j s * prim0 R s) volume 0 (2 * H) :=
      (hC_cont.mul hPR_cont).intervalIntegrable 0 (2 * H)
    rw [hCL, intervalIntegral.integral_sub hiC1 hiC2, hibp2]
    have hIC_fun : (fun s => prim0 (prim0 S0.j) s * R s) =
        fun s => (s * prim0 S0.j s - prim1 S0.j s) * R s := by funext s; rw [hIC_eq s]
    have hibp3' : ∫ s in (0 : ℝ)..(2 * H), (s * S0.j s) * prim0 R s =
        -∫ s in (0 : ℝ)..(2 * H), prim1 S0.j s * R s := hibp3
    rw [hIC_fun, hibp3']
    have hiD1 : IntervalIntegrable (fun s => (s * prim0 S0.j s - prim1 S0.j s) * R s) volume 0 (2 * H) :=
      (((continuous_id.mul hC_cont).sub hB_cont).mul hR_cont).intervalIntegrable 0 (2 * H)
    have hiD2 : IntervalIntegrable (fun s => prim1 S0.j s * R s) volume 0 (2 * H) :=
      (hB_cont.mul hR_cont).intervalIntegrable 0 (2 * H)
    have hRHS_split : ∫ s in (0 : ℝ)..(2 * H),
          (-(prim0 S0.j s * (s * R s)) - (s * prim0 S0.j s - prim1 S0.j s) * R s +
           (s * S0.j s) * (s * R s) + prim1 S0.j s * R s - R s * metricChi S0.j s / 2) =
        -((∫ s in (0 : ℝ)..(2 * H), prim0 S0.j s * (s * R s)) -
          -∫ s in (0 : ℝ)..(2 * H), (s * prim0 S0.j s - prim1 S0.j s) * R s) +
        (((∫ s in (0 : ℝ)..(2 * H), (s * S0.j s) * (s * R s)) -
          -∫ s in (0 : ℝ)..(2 * H), prim1 S0.j s * R s) -
          ∫ s in (0 : ℝ)..(2 * H), R s * metricChi S0.j s / 2) := by
      have hiC1n : IntervalIntegrable (fun s => -(prim0 S0.j s * (s * R s))) volume 0 (2 * H) := hiC1.neg
      have hi12 : IntervalIntegrable (fun s => -(prim0 S0.j s * (s * R s)) -
          (s * prim0 S0.j s - prim1 S0.j s) * R s) volume 0 (2 * H) := hiC1n.sub hiD1
      have hi123 : IntervalIntegrable (fun s => -(prim0 S0.j s * (s * R s)) -
          (s * prim0 S0.j s - prim1 S0.j s) * R s + (s * S0.j s) * (s * R s)) volume 0 (2 * H) := hi12.add hiB1
      have hi1234 : IntervalIntegrable (fun s => -(prim0 S0.j s * (s * R s)) -
          (s * prim0 S0.j s - prim1 S0.j s) * R s + (s * S0.j s) * (s * R s) + prim1 S0.j s * R s)
          volume 0 (2 * H) := hi123.add hiD2
      rw [intervalIntegral.integral_sub hi1234 hiB3,
          intervalIntegral.integral_add hi123 hiD2,
          intervalIntegral.integral_add hi12 hiB1,
          intervalIntegral.integral_sub hiC1n hiD1,
          intervalIntegral.integral_neg]
      ring
    rw [← hRHS_split]
    congr 1; funext s
    dsimp [Pkern]; unfold metricChi prim1; ring
  -- 3. Fold both K and Qg to [0, H/2] and compare brackets pointwise
  have hK_fold := fold_anti_refl H R GK hR_cont hGK_cont hR_anti hR_refl
  have hQ_fold := fold_anti_refl H R Pkern hR_cont hP_cont hR_anti hR_refl
  have hCu_eq : ∀ z, prim0 S0.j (H / 2 - z) - prim0 S0.j (H / 2) =
      -∫ u in (0 : ℝ)..z, S0.j (H / 2 - u) := by
    intro z
    have hc := integral_comp_sub_left S0.j (H / 2) (a := 0) (b := z)
    have hb0 : H / 2 - (0 : ℝ) = H / 2 := by ring
    rw [hb0] at hc
    have hadj := integral_add_adjacent_intervals
      (S0.hj_cont.intervalIntegrable (μ := volume) 0 (H / 2 - z))
      (S0.hj_cont.intervalIntegrable (μ := volume) (H / 2 - z) (H / 2))
    unfold prim0; linarith
  have hCH2 : prim0 S0.j (H / 2) = prim0 S0.j H / 2 := by
    have hr := hC_refl (H / 2)
    have hh : H - H / 2 = H / 2 := by ring
    rw [hh] at hr; linarith
  have hgk_left : ∀ z, GK (H / 2 - z + H) - GK (H / 2 - z) =
      (-3 * H * (H / 2 - z) ^ 2 - 3 * H ^ 2 * (H / 2 - z) - H ^ 3) * S0.j (H / 2 - z) -
      2 * H * prim1 S0.j (H / 2 - z) + (4 * H * (H / 2 - z) + H ^ 2) * prim0 S0.j (H / 2 - z) +
      (2 * H * (H / 2 - z) + 2 * H ^ 2) * prim0 S0.j H - 3 * prim2 S0.j H := by
    intro z
    dsimp [GK]
    rw [S0.hj_per, hB_per, hM2_per]; ring
  have hgk_right : ∀ z, GK (H / 2 + z + H) - GK (H / 2 + z) =
      (-3 * H * (H / 2 + z) ^ 2 - 3 * H ^ 2 * (H / 2 + z) - H ^ 3) * S0.j (H / 2 - z) -
      2 * H * (prim1 S0.j (H / 2 - z) - H * prim0 S0.j (H / 2 - z) + H * prim0 S0.j H / 2) +
      (4 * H * (H / 2 + z) + H ^ 2) * (prim0 S0.j H - prim0 S0.j (H / 2 - z)) +
      (2 * H * (H / 2 + z) + 2 * H ^ 2) * prim0 S0.j H - 3 * prim2 S0.j H := by
    intro z
    have hs1 : H / 2 + z = H - (H / 2 - z) := by ring
    dsimp [GK]
    rw [S0.hj_per, hB_per, hM2_per, hs1, S0.hj_refl, hB_refl, hC_refl]; ring
  have hGK_bracket : ∀ z, (GK (H / 2 - z + H) - GK (H / 2 - z)) -
        (GK (H / 2 + z + H) - GK (H / 2 + z)) =
      4 * H ^ 2 * (-(∫ u in (0 : ℝ)..z, (S0.j (H / 2 - u) - S0.j (H / 2 - z))) -
        2 * z * (prim0 S0.j H / H - S0.j (H / 2 - z))) := by
    intro z
    have hiL : IntervalIntegrable (fun u => S0.j (H / 2 - u)) volume 0 z :=
      (S0.hj_cont.comp (continuous_const.sub continuous_id)).intervalIntegrable 0 z
    have hiR : IntervalIntegrable (fun _ : ℝ => S0.j (H / 2 - z)) volume 0 z :=
      continuous_const.intervalIntegrable 0 z
    have hCu' : ∫ u in (0 : ℝ)..z, S0.j (H / 2 - u) =
        -(prim0 S0.j (H / 2 - z) - prim0 S0.j (H / 2)) := by linarith [hCu_eq z]
    have hint_diff : ∫ u in (0 : ℝ)..z, (S0.j (H / 2 - u) - S0.j (H / 2 - z)) =
        -(prim0 S0.j (H / 2 - z) - prim0 S0.j H / 2) - z * S0.j (H / 2 - z) := by
      rw [intervalIntegral.integral_sub hiL hiR,
          intervalIntegral.integral_const, smul_eq_mul, sub_zero, hCu', hCH2]
    rw [hgk_left z, hgk_right z, hint_diff]
    field_simp [hH0]; ring
  have hP_bracket : ∀ z, (Pkern (H / 2 - z + H) - Pkern (H / 2 - z)) -
        (Pkern (H / 2 + z + H) - Pkern (H / 2 + z)) =
      -(1 / (2 * H)) * ((GK (H / 2 - z + H) - GK (H / 2 - z)) -
        (GK (H / 2 + z + H) - GK (H / 2 + z))) := by
    intro z
    have hs1 : H / 2 + z = H - (H / 2 - z) := by ring
    have hp1 : Pkern (H / 2 - z + H) - Pkern (H / 2 - z) =
        -H * prim0 S0.j (H / 2 - z) + (-2 * (H / 2 - z) - 3 * H / 2) * prim0 S0.j H +
        (3 * H * (H / 2 - z) + 3 * H ^ 2 / 2) * S0.j (H / 2 - z) := by
      dsimp [Pkern]; rw [S0.hj_per, hB_per, hC_per]; ring
    have hp2 : Pkern (H / 2 + z + H) - Pkern (H / 2 + z) =
        -H * (prim0 S0.j H - prim0 S0.j (H / 2 - z)) + (-2 * (H / 2 + z) - 3 * H / 2) * prim0 S0.j H +
        (3 * H * (H / 2 + z) + 3 * H ^ 2 / 2) * S0.j (H / 2 - z) := by
      dsimp [Pkern]; rw [S0.hj_per, hB_per, hC_per, hs1, S0.hj_refl, hC_refl]; ring
    rw [hp1, hp2, hgk_left z, hgk_right z]
    field_simp [hH0]; ring
  have hQg_K : responseQ H S0.j S0.g = -scalarK H S0.j S0.g / (2 * H) := by
    rw [hQg_eq, hK_eq, hQ_fold, hK_fold]
    have hpull : (fun z => -R (H / 2 - z) *
          ((Pkern (H / 2 - z + H) - Pkern (H / 2 - z)) -
           (Pkern (H / 2 + z + H) - Pkern (H / 2 + z)))) =
        fun z => (-(1 / (2 * H))) * (-R (H / 2 - z) *
          ((GK (H / 2 - z + H) - GK (H / 2 - z)) -
           (GK (H / 2 + z + H) - GK (H / 2 + z)))) := by
      funext z; rw [hP_bracket z]; ring
    rw [hpull, intervalIntegral.integral_const_mul]
    field_simp [hH0]
  have hK_final : scalarK H S0.j S0.g = 4 * H ^ 2 * ∫ z in (0 : ℝ)..(H / 2),
      (-S0.j (H / 2 - z) * S0.g (H / 2 - z)) *
      (-(∫ u in (0 : ℝ)..z, (S0.j (H / 2 - u) - S0.j (H / 2 - z))) -
        2 * z * (prim0 S0.j H / H - S0.j (H / 2 - z))) := by
    rw [hK_eq, hK_fold]
    have hpull : (fun z => -R (H / 2 - z) *
          ((GK (H / 2 - z + H) - GK (H / 2 - z)) -
           (GK (H / 2 + z + H) - GK (H / 2 + z)))) =
        fun z => (4 * H ^ 2) * ((-S0.j (H / 2 - z) * S0.g (H / 2 - z)) *
          (-(∫ u in (0 : ℝ)..z, (S0.j (H / 2 - u) - S0.j (H / 2 - z))) -
            2 * z * (prim0 S0.j H / H - S0.j (H / 2 - z)))) := by
      funext z; rw [hGK_bracket z]; dsimp [R]; ring
    rw [hpull, intervalIntegral.integral_const_mul]
  -- 4. Express D = 2 * ∫_{0..H/2} j(t) * (6 t² - 6 H t + H²) dt
  have hD_final : scalarD H S0.j =
      2 * ∫ t in (0 : ℝ)..(H / 2), S0.j t * (6 * t ^ 2 - 6 * H * t + H ^ 2) := by
    unfold scalarD
    have hc2H : ∫ s in (0 : ℝ)..(2 * H), metricChi S0.j s = prim0 (metricChi S0.j) (2 * H) := rfl
    rw [hc2H, hchi_int (2 * H)]
    have h2H : 2 * H = H + H := by ring
    have hB2H : prim1 S0.j (2 * H) = 2 * H * prim0 S0.j H := by
      rw [h2H, hB_per H, hBH]; ring
    have hM2_2H : prim2 S0.j (2 * H) = 2 * prim2 S0.j H + 2 * H ^ 2 * prim0 S0.j H := by
      rw [h2H, hM2_per H, hBH]; ring
    rw [hB2H, hM2_2H]
    have hpoly_H : ∫ t in (0 : ℝ)..H, S0.j t * (6 * t ^ 2 - 6 * H * t + H ^ 2) =
        6 * prim2 S0.j H - 6 * H * prim1 S0.j H + H ^ 2 * prim0 S0.j H := by
      have hlin : (fun t => S0.j t * (6 * t ^ 2 - 6 * H * t + H ^ 2)) =
          fun t => 6 * (t ^ 2 * S0.j t) - 6 * H * (t * S0.j t) + H ^ 2 * S0.j t := by
        funext t; ring
      have hi2 : IntervalIntegrable (fun t => 6 * (t ^ 2 * S0.j t)) volume 0 H :=
        (continuous_const.mul ((continuous_id.pow 2).mul S0.hj_cont)).intervalIntegrable 0 H
      have hi1 : IntervalIntegrable (fun t => 6 * H * (t * S0.j t)) volume 0 H :=
        (continuous_const.mul (continuous_id.mul S0.hj_cont)).intervalIntegrable 0 H
      have hi0 : IntervalIntegrable (fun t => H ^ 2 * S0.j t) volume 0 H :=
        (continuous_const.mul S0.hj_cont).intervalIntegrable 0 H
      rw [hlin, intervalIntegral.integral_add (hi2.sub hi1) hi0,
          intervalIntegral.integral_sub hi2 hi1,
          intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
          intervalIntegral.integral_const_mul]
      rfl
    have hsplitH := split_half_H H (fun t => S0.j t * (6 * t ^ 2 - 6 * H * t + H ^ 2))
      (S0.hj_cont.mul (((continuous_const.mul (continuous_id.pow 2)).sub
        ((continuous_const.mul continuous_id))).add continuous_const))
    have hsym_integrand : (fun z => S0.j (H / 2 - z) * (6 * (H / 2 - z) ^ 2 - 6 * H * (H / 2 - z) + H ^ 2) +
          S0.j (H / 2 + z) * (6 * (H / 2 + z) ^ 2 - 6 * H * (H / 2 + z) + H ^ 2)) =
        fun z => 2 * (S0.j (H / 2 - z) * (6 * (H / 2 - z) ^ 2 - 6 * H * (H / 2 - z) + H ^ 2)) := by
      funext z
      have hz : H / 2 + z = H - (H / 2 - z) := by ring
      rw [hz, S0.hj_refl]; ring
    rw [hsym_integrand, intervalIntegral.integral_const_mul] at hsplitH
    have hsub_z := integral_comp_sub_left (fun t => S0.j t * (6 * t ^ 2 - 6 * H * t + H ^ 2))
      (H / 2) (a := 0) (b := H / 2)
    have ha0 : H / 2 - H / 2 = (0 : ℝ) := by ring
    have hb0 : H / 2 - (0 : ℝ) = H / 2 := by ring
    rw [ha0, hb0] at hsub_z
    rw [hsub_z] at hsplitH
    rw [← hsplitH, hpoly_H, hBH]
    ring
  -- 5. Initial-momentum cubic normal form
  have hcubic : ∀ α μ F : ℝ,
      nonAffineAngle H S0.j S0.g α μ F =
        -(α ^ 6) * (scalarK H S0.j S0.g / (2 * H)) * F ^ 2 * (μ + (2 * H) * F / 2) := by
    intro α μ F
    have hPmu_eq : ∀ s, excessProfile S0.j μ F s =
        μ ^ 2 * (S0.j s / 2) + μ * F * (s * S0.j s - prim0 S0.j s) -
          (F ^ 2 / 2) * (-s ^ 2 * S0.j s + 2 * prim1 S0.j s) := by
      intro s
      unfold excessProfile
      have hlin : (fun t => S0.j t * (μ + F * t)) = fun t => μ * S0.j t + F * (t * S0.j t) := by
        funext t; ring
      have hi1 : IntervalIntegrable (fun t => μ * S0.j t) volume 0 s :=
        (continuous_const.mul S0.hj_cont).intervalIntegrable 0 s
      have hi2 : IntervalIntegrable (fun t => F * (t * S0.j t)) volume 0 s :=
        (continuous_const.mul (continuous_id.mul S0.hj_cont)).intervalIntegrable 0 s
      rw [hlin, intervalIntegral.integral_add hi1 hi2,
          intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
      unfold prim0 prim1; ring
    have hIPmu_eq : ∀ s, ∫ t in (0 : ℝ)..s, excessProfile S0.j μ F t =
        μ ^ 2 * (prim0 S0.j s / 2) + μ * F * (2 * prim1 S0.j s - s * prim0 S0.j s) -
          (F ^ 2 / 2) * (2 * s * prim1 S0.j s - 3 * prim2 S0.j s) := by
      intro s
      have hPmu_cont : Continuous (excessProfile S0.j μ F) := by
        have hfun : excessProfile S0.j μ F = fun u =>
            μ ^ 2 * (S0.j u / 2) + μ * F * (u * S0.j u - prim0 S0.j u) -
              (F ^ 2 / 2) * (-u ^ 2 * S0.j u + 2 * prim1 S0.j u) := funext hPmu_eq
        rw [hfun]
        exact (((continuous_const.mul (S0.hj_cont.div_const 2)).add
          (continuous_const.mul ((continuous_id.mul S0.hj_cont).sub hC_cont))).sub
          (continuous_const.mul (((continuous_id.pow 2).neg.mul S0.hj_cont).add
            (continuous_const.mul hB_cont))))
      have hd : ∀ t, HasDerivAt (fun u => prim0 (excessProfile S0.j μ F) u -
          (μ ^ 2 * (prim0 S0.j u / 2) + μ * F * (2 * prim1 S0.j u - u * prim0 S0.j u) -
            (F ^ 2 / 2) * (2 * u * prim1 S0.j u - 3 * prim2 S0.j u))) 0 t := by
        intro t
        have h1 := hasDerivAt_prim _ hPmu_cont 0 t
        have hc_d := hasDerivAt_prim S0.j S0.hj_cont 0 t
        have hb_d := hasDerivAt_prim _ (continuous_id.mul S0.hj_cont) 0 t
        have hm_d := hasDerivAt_prim _ ((continuous_id.pow 2).mul S0.hj_cont) 0 t
        have h2a := (hc_d.div_const 2).const_mul (μ ^ 2)
        have h2b := ((hb_d.const_mul 2).sub ((hasDerivAt_id t).mul hc_d)).const_mul (μ * F)
        have h2c := ((((hasDerivAt_id t).const_mul 2).mul hb_d).sub (hm_d.const_mul 3)).const_mul (F ^ 2 / 2)
        convert h1.sub ((h2a.add h2b).sub h2c) using 1
        · funext u; rfl
        · rw [hPmu_eq t]; unfold prim0 prim1; dsimp [id]; ring
      have h0 := eq_of_hasDerivAt_zero hd s
      have hI0 : prim0 (excessProfile S0.j μ F) 0 = 0 := intervalIntegral.integral_same
      have hC0 : prim0 S0.j 0 = 0 := intervalIntegral.integral_same
      have hB0 : prim1 S0.j 0 = 0 := intervalIntegral.integral_same
      have hM20 : prim2 S0.j 0 = 0 := intervalIntegral.integral_same
      rw [hI0, hC0, hB0, hM20] at h0
      unfold prim0 at h0 ⊢
      linarith
    unfold nonAffineAngle
    have hexpand : (fun s => (S0.j s * S0.g s) *
          ((μ + F * s) * excessProfile S0.j μ F s + F * ∫ t in (0 : ℝ)..s, excessProfile S0.j μ F t)) =
        fun s => ((μ ^ 3 / 2) * (R s * S0.j s) +
          (3 * μ ^ 2 * F / 2) * (R s * (s * S0.j s)) -
          (μ ^ 2 * F / 2) * (R s * prim0 S0.j s)) +
          ((μ * F ^ 2) * (R s * Pkern s) - (F ^ 3 / 2) * (R s * GK s)) := by
      funext s
      rw [hPmu_eq s, hIPmu_eq s]
      dsimp [R, Pkern, GK]; ring
    have hi1 : IntervalIntegrable (fun s => (μ ^ 3 / 2) * (R s * S0.j s)) volume 0 (2 * H) :=
      (continuous_const.mul (hR_cont.mul S0.hj_cont)).intervalIntegrable 0 (2 * H)
    have hi2 : IntervalIntegrable (fun s => (3 * μ ^ 2 * F / 2) * (R s * (s * S0.j s))) volume 0 (2 * H) :=
      (continuous_const.mul (hR_cont.mul (continuous_id.mul S0.hj_cont))).intervalIntegrable 0 (2 * H)
    have hi3 : IntervalIntegrable (fun s => (μ ^ 2 * F / 2) * (R s * prim0 S0.j s)) volume 0 (2 * H) :=
      (continuous_const.mul (hR_cont.mul hC_cont)).intervalIntegrable 0 (2 * H)
    have hi4 : IntervalIntegrable (fun s => (μ * F ^ 2) * (R s * Pkern s)) volume 0 (2 * H) :=
      (continuous_const.mul (hR_cont.mul hP_cont)).intervalIntegrable 0 (2 * H)
    have hi5 : IntervalIntegrable (fun s => (F ^ 3 / 2) * (R s * GK s)) volume 0 (2 * H) :=
      (continuous_const.mul (hR_cont.mul hGK_cont)).intervalIntegrable 0 (2 * H)
    rw [hexpand, intervalIntegral.integral_add ((hi1.add hi2).sub hi3) (hi4.sub hi5),
        intervalIntegral.integral_sub (hi1.add hi2) hi3,
        intervalIntegral.integral_add hi1 hi2,
        intervalIntegral.integral_sub hi4 hi5,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul]
    have hRj2H' : ∫ s in (0 : ℝ)..(2 * H), R s * S0.j s = 0 := hRj2H
    have hsRj2H' : ∫ s in (0 : ℝ)..(2 * H), R s * (s * S0.j s) = 0 := hsRj2H
    have hRC2H' : ∫ s in (0 : ℝ)..(2 * H), R s * prim0 S0.j s = 0 := hRC2H
    rw [hRj2H', hsRj2H', hRC2H', ← hQg_eq, ← hK_eq, hQg_K]
    field_simp [hH0]; ring
  exact ⟨hQg_K, hK_final, hD_final, hcubic⟩

end SymmetryIdentities

/-! ### Theorem A12 Declarations -/

/-- A12(a): Exact coupled arc-length internal-energy exchange law (coupling power cancels). -/
theorem A12_arc_energy_exchange_ode {r : ℕ}
    (j g Jax V V' : ℝ → ℝ) (ω b : Fin r → ℝ) (ell s v js gs Jaxs : ℝ)
    (q p : ℝ → ℝ) (A : Fin r → ℝ → ℂ)
    (hv : v ≠ 0) (hJax0 : Jax s ≠ 0)
    (hj : HasDerivAt j js s) (_hg : HasDerivAt g gs s) (hJax : HasDerivAt Jax Jaxs s)
    (hV : HasDerivAt V (V' (q s)) (q s))
    (hq : HasDerivAt q (j s * p s / v) s)
    (hp : HasDerivAt p (ell * gs + (-V' (q s) + ∑ m : Fin r, b m * (A m s).re) / v) s)
    (hA : ∀ m : Fin r, HasDerivAt (A m)
      (-Complex.I * (ω m : ℂ) * A m s / (v : ℂ) - ((b m * (j s * p s / v) : ℝ) : ℂ)) s) :
    HasDerivAt (fun t => internalArcEnergy j Jax V ell t (q t) (p t) (fun m => A m t))
      (js * (p s) ^ 2 / 2 + ell * j s * p s * gs - ell ^ 2 * Jaxs / (2 * (Jax s) ^ 2)) s := by
  have h1 : HasDerivAt (fun t => j t * (p t) ^ 2 / 2)
      ((js * (p s) ^ 2 + j s * (2 * p s * (ell * gs + (-V' (q s) + ∑ m : Fin r, b m * (A m s).re) / v))) / 2) s := by
    have hp2 : HasDerivAt (fun t => (p t) ^ 2)
        (2 * p s * (ell * gs + (-V' (q s) + ∑ m : Fin r, b m * (A m s).re) / v)) s := by
      convert (hp.pow 2) using 1
      ring
    exact (hj.mul hp2).div_const 2
  have h2 : HasDerivAt (fun t => V (q t)) (V' (q s) * (j s * p s / v)) s := hV.comp s hq
  have h3_each : ∀ m : Fin r, HasDerivAt (fun t => Complex.normSq (A m t))
      (2 * (-b m * (A m s).re * (j s * p s / v))) s := by
    intro m
    let dAm : ℂ := -Complex.I * (ω m : ℂ) * A m s / (v : ℂ) - ((b m * (j s * p s / v) : ℝ) : ℂ)
    have hre : HasDerivAt (fun t => (A m t).re) dAm.re s :=
      Complex.reCLM.hasFDerivAt.comp_hasDerivAt s (hA m)
    have him : HasDerivAt (fun t => (A m t).im) dAm.im s :=
      Complex.imCLM.hasFDerivAt.comp_hasDerivAt s (hA m)
    have hnsq : (fun t => Complex.normSq (A m t)) = fun t => (A m t).re ^ 2 + (A m t).im ^ 2 := by
      funext t; rw [Complex.normSq_apply]; ring
    rw [hnsq]
    convert (hre.pow 2).add (him.pow 2) using 1
    dsimp [dAm]
    simp only [Complex.ofReal_re, Complex.ofReal_im,
      Complex.div_ofReal_re, Complex.div_ofReal_im, Complex.mul_re, Complex.mul_im,
      Complex.neg_re, Complex.neg_im, Complex.I_re, Complex.I_im]
    field_simp [hv]; ring
  have h3_sum : HasDerivAt (fun t => ∑ m : Fin r, Complex.normSq (A m t))
      (∑ m : Fin r, 2 * (-b m * (A m s).re * (j s * p s / v))) s := by
    convert (HasDerivAt.sum fun m (_ : m ∈ (Finset.univ : Finset (Fin r))) => h3_each m) using 1
    funext t; simp
  have h3 : HasDerivAt (fun t => (∑ m : Fin r, Complex.normSq (A m t)) / 2)
      ((∑ m : Fin r, 2 * (-b m * (A m s).re * (j s * p s / v))) / 2) s := h3_sum.div_const 2
  have h4 : HasDerivAt (fun t => ell ^ 2 / (2 * Jax t))
      (-(ell ^ 2 * Jaxs / (2 * (Jax s) ^ 2))) s := by
    have hfn : (fun t => ell ^ 2 / (2 * Jax t)) = fun t => (ell ^ 2 / 2) * (Jax t)⁻¹ := by
      funext t; ring
    rw [hfn]
    convert ((hJax.inv hJax0).const_mul (ell ^ 2 / 2)) using 1
    field_simp [hJax0]
  unfold internalArcEnergy
  convert ((h1.add h2).add h3).add h4 using 1
  have hsum : (∑ m : Fin r, 2 * (-b m * (A m s).re * (j s * p s / v))) =
      -2 * (j s * p s / v) * (∑ m : Fin r, b m * (A m s).re) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro m _; ring
  rw [hsum]
  field_simp [hv, hJax0]; ring

/-! ### Helpers for Paired `A3` Reciprocal Chart (`A12(b)`) -/

private lemma hasDerivAt_sqrt_pos {x : ℝ} (hx : 0 < x) :
    HasDerivAt Real.sqrt (1 / (2 * Real.sqrt x)) x := by
  rw [hasDerivAt_iff_tendsto_slope_zero]
  let g : ℝ → ℝ := fun t => 1 / (Real.sqrt (x + t) + Real.sqrt x)
  have hsqrt_pos : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx
  have hg0 : g 0 = 1 / (2 * Real.sqrt x) := by
    dsimp [g]; rw [add_zero]; ring
  have hg_cont : ContinuousAt g 0 := by
    have hden_cont : ContinuousAt (fun t => Real.sqrt (x + t) + Real.sqrt x) 0 :=
      (Real.continuous_sqrt.comp (continuous_const.add continuous_id)).continuousAt.add continuousAt_const
    have hden_ne : Real.sqrt (x + 0) + Real.sqrt x ≠ 0 := by
      rw [add_zero]; linarith
    exact continuousAt_const.div hden_cont hden_ne
  have hg_tend : Filter.Tendsto g (nhdsWithin 0 {0}ᶜ) (nhds (1 / (2 * Real.sqrt x))) := by
    rw [← hg0]
    exact hg_cont.tendsto.mono_left nhdsWithin_le_nhds
  have hev : g =ᶠ[nhdsWithin 0 {0}ᶜ] fun t => t⁻¹ • (Real.sqrt (x + t) - Real.sqrt x) := by
    have hx_neg : -x < (0 : ℝ) := neg_lt_zero.mpr hx
    have hmem : ({0}ᶜ : Set ℝ) ∩ Set.Ioi (-x) ∈ nhdsWithin (0 : ℝ) {0}ᶜ :=
      inter_mem_nhdsWithin _ (isOpen_Ioi.mem_nhds hx_neg)
    filter_upwards [hmem] with t ht
    have ht0 : t ≠ 0 := ht.1
    have hxt : 0 < x + t := by linarith [Set.mem_Ioi.mp ht.2]
    have hs1_pos : 0 < Real.sqrt (x + t) := Real.sqrt_pos.mpr hxt
    have hsum_ne : Real.sqrt (x + t) + Real.sqrt x ≠ 0 := ne_of_gt (add_pos hs1_pos hsqrt_pos)
    have hsq1 : Real.sqrt (x + t) ^ 2 = x + t := Real.sq_sqrt hxt.le
    have hsq0 : Real.sqrt x ^ 2 = x := Real.sq_sqrt hx.le
    dsimp [g]
    field_simp [ht0, hsum_ne]
    nlinarith
  exact hg_tend.congr' hev

private lemma hasDerivAt_sqrt_comp (f : ℝ → ℝ) {f' ϑ : ℝ}
    (hf_pos : 0 < f ϑ) (hf : HasDerivAt f f' ϑ) :
    HasDerivAt (fun t => Real.sqrt (f t)) (f' / (2 * Real.sqrt (f ϑ))) ϑ := by
  have h : HasDerivAt (fun t => Real.sqrt (f t)) ((1 / (2 * Real.sqrt (f ϑ))) * f') ϑ :=
    (hasDerivAt_sqrt_pos hf_pos).comp ϑ hf
  convert h using 1
  ring

/-- A12(b): Paired `A3` fluid geometry (`0 < a < 1/2`, `c = 1/4 - a²`, `mp, R, Hcav > 0`)
realizes the reciprocal half-return on `streamPsi = c` and inhabits `ReciprocalMetric H`. -/
theorem A12_paired_geometry_instantiates (mp R Hcav a : ℝ)
    (hmp : 0 < mp) (hR : 0 < R) (hHcav : 0 < Hcav) (ha0 : 0 < a) (ha1 : a < 1 / 2) :
    let c := 1 / 4 - a ^ 2
    let H := recArcLength mp R Hcav a Real.pi
    (∀ ϑ, streamPsi (recU a ϑ) (recW a ϑ) = c ∧
          recU a (ϑ + Real.pi) = c / recU a ϑ ∧
          recW a (ϑ + Real.pi) = -recW a ϑ) ∧
    ∃ (ϑOfS : ℝ → ℝ) (M : ReciprocalMetric H),
      Function.LeftInverse ϑOfS (recArcLength mp R Hcav a) ∧
      Function.RightInverse ϑOfS (recArcLength mp R Hcav a) ∧
      (∀ s, M.j s = (recU a (ϑOfS s) + c / recU a (ϑOfS s)) / (mp * R ^ 2 * c)) ∧
      (∀ s, M.g s = (recU a (ϑOfS s) - c / recU a (ϑOfS s)) /
        (2 * (recU a (ϑOfS s) + c / recU a (ϑOfS s)))) := by
  dsimp only
  set c := 1 / 4 - a ^ 2 with hc_def
  have hc_pos : 0 < c := by rw [hc_def]; nlinarith
  have hsc_pos : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc_pos
  have hsc_sq : Real.sqrt c ^ 2 = c := Real.sq_sqrt hc_pos.le
  have hrad_pos : ∀ ϑ, 0 < 1 / 4 - a ^ 2 * (Real.cos ϑ) ^ 2 := by
    intro ϑ
    have hcs := Real.sin_sq_add_cos_sq ϑ
    have hs2 : 0 ≤ (Real.sin ϑ) ^ 2 := sq_nonneg _
    have hc2 : (Real.cos ϑ) ^ 2 ≤ 1 := by linarith
    have ha2c : a ^ 2 * (Real.cos ϑ) ^ 2 ≤ a ^ 2 :=
      mul_le_of_le_one_right (sq_nonneg a) hc2
    linarith
  have hD_pos : ∀ ϑ, 0 < recDenom a ϑ := fun ϑ => Real.sqrt_pos.mpr (hrad_pos ϑ)
  have hD_sq : ∀ ϑ, recDenom a ϑ ^ 2 = 1 / 4 - a ^ 2 * (Real.cos ϑ) ^ 2 :=
    fun ϑ => Real.sq_sqrt (hrad_pos ϑ).le
  have h1m2a_pos : ∀ ϑ, 0 < 1 - 2 * a * Real.cos ϑ := by
    intro ϑ
    have hc1 : Real.cos ϑ ≤ 1 := Real.cos_le_one ϑ
    nlinarith [mul_le_mul_of_nonneg_left hc1 ha0.le]
  have hu_pos : ∀ ϑ, 0 < recU a ϑ := by
    intro ϑ
    unfold recU
    exact div_pos (mul_pos hsc_pos (h1m2a_pos ϑ)) (mul_pos two_pos (hD_pos ϑ))
  have hD_per : ∀ ϑ, recDenom a (ϑ + Real.pi) = recDenom a ϑ := by
    intro ϑ; unfold recDenom; rw [Real.cos_add_pi]; ring_nf
  have hD_refl : ∀ ϑ, recDenom a (Real.pi - ϑ) = recDenom a ϑ := by
    intro ϑ; unfold recDenom; rw [Real.cos_pi_sub]; ring_nf
  have hu_half : ∀ ϑ, recU a (ϑ + Real.pi) = c / recU a ϑ := by
    intro ϑ
    have hu0 : recU a ϑ ≠ 0 := ne_of_gt (hu_pos ϑ)
    have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
    have hprod : recU a (ϑ + Real.pi) * recU a ϑ = c := by
      unfold recU
      rw [show (1 / 4 - a ^ 2 : ℝ) = c from hc_def.symm, hD_per, Real.cos_add_pi]
      field_simp [hD0]
      rw [hsc_sq, hD_sq ϑ]; ring
    field_simp [hu0]
    linarith
  have hu_refl : ∀ ϑ, recU a (Real.pi - ϑ) = c / recU a ϑ := by
    intro ϑ
    have hsame : recU a (Real.pi - ϑ) = recU a (ϑ + Real.pi) := by
      unfold recU
      rw [hD_refl, hD_per, Real.cos_pi_sub, Real.cos_add_pi]
    rw [hsame, hu_half]
  have hw_half : ∀ ϑ, recW a (ϑ + Real.pi) = -recW a ϑ := by
    intro ϑ; unfold recW; rw [hD_per, Real.sin_add_pi]; ring
  have hw_refl : ∀ ϑ, recW a (Real.pi - ϑ) = recW a ϑ := by
    intro ϑ; unfold recW; rw [hD_refl, Real.sin_pi_sub]
  have hu_sum : ∀ ϑ, recU a ϑ + c / recU a ϑ = Real.sqrt c / recDenom a ϑ := by
    intro ϑ
    rw [← hu_half ϑ]
    unfold recU
    rw [show (1 / 4 - a ^ 2 : ℝ) = c from hc_def.symm, hD_per, Real.cos_add_pi]
    have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
    field_simp [hD0]; ring
  have hu_diff : ∀ ϑ, (recU a ϑ - c / recU a ϑ) / (2 * (recU a ϑ + c / recU a ϑ)) =
      -a * Real.cos ϑ := by
    intro ϑ
    rw [hu_sum ϑ, ← hu_half ϑ]
    have hnum : recU a ϑ - recU a (ϑ + Real.pi) =
        -2 * a * Real.cos ϑ * Real.sqrt c / recDenom a ϑ := by
      unfold recU
      rw [show (1 / 4 - a ^ 2 : ℝ) = c from hc_def.symm, hD_per, Real.cos_add_pi]
      have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
      field_simp [hD0]; ring
    rw [hnum]
    have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
    have hsc0 : Real.sqrt c ≠ 0 := ne_of_gt hsc_pos
    field_simp [hD0, hsc0]
  have hpsi : ∀ ϑ, streamPsi (recU a ϑ) (recW a ϑ) = c := by
    intro ϑ
    let E := recDenom a ϑ * (recDenom a ϑ + Real.sqrt c)
    have hE_pos : 0 < E := mul_pos (hD_pos ϑ) (add_pos (hD_pos ϑ) hsc_pos)
    have hE_sq : Real.sqrt E ^ 2 = E := Real.sq_sqrt hE_pos.le
    have hw2 : recW a ϑ ^ 2 = 1 - Real.sqrt c / recDenom a ϑ := by
      unfold recW
      change (a * Real.sin ϑ / Real.sqrt E) ^ 2 = 1 - Real.sqrt c / recDenom a ϑ
      rw [div_pow, hE_sq]
      have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
      have hsum0 : recDenom a ϑ + Real.sqrt c ≠ 0 := ne_of_gt (add_pos (hD_pos ϑ) hsc_pos)
      have hdiff_sq : a ^ 2 * (Real.sin ϑ) ^ 2 =
          (recDenom a ϑ - Real.sqrt c) * (recDenom a ϑ + Real.sqrt c) := by
        have hd2 := hD_sq ϑ
        have hcs := Real.sin_sq_add_cos_sq ϑ
        nlinarith [hsc_sq, hd2, congrArg (fun x => a ^ 2 * x) hcs]
      dsimp [E]
      field_simp [hD0, hsum0]
      linarith [hdiff_sq]
    unfold streamPsi
    rw [hw2, ← hu_sum ϑ]
    have hu0 : recU a ϑ ≠ 0 := ne_of_gt (hu_pos ϑ)
    field_simp [hu0]; ring
  -- Explicit derivatives of recDenom, recU, recW
  have hD_der : ∀ ϑ, HasDerivAt (recDenom a)
      (a ^ 2 * Real.cos ϑ * Real.sin ϑ / recDenom a ϑ) ϑ := by
    intro ϑ
    have hrad_der : HasDerivAt (fun t => 1 / 4 - a ^ 2 * (Real.cos t) ^ 2)
        (2 * a ^ 2 * Real.cos ϑ * Real.sin ϑ) ϑ := by
      have hc2 : HasDerivAt (fun t => (Real.cos t) ^ 2) (2 * Real.cos ϑ * (-Real.sin ϑ)) ϑ := by
        convert (Real.hasDerivAt_cos ϑ).pow 2 using 1; ring
      convert (hasDerivAt_const ϑ (1 / 4 : ℝ)).sub (hc2.const_mul (a ^ 2)) using 1
      ring
    have hs : HasDerivAt (recDenom a)
        ((2 * a ^ 2 * Real.cos ϑ * Real.sin ϑ) / (2 * recDenom a ϑ)) ϑ :=
      hasDerivAt_sqrt_comp (fun t => 1 / 4 - a ^ 2 * (Real.cos t) ^ 2) (hrad_pos ϑ) hrad_der
    convert hs using 1
    have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
    field_simp [hD0]
  let duExp := fun ϑ => Real.sqrt c * a * Real.sin ϑ * (1 - 2 * a * Real.cos ϑ) / (4 * (recDenom a ϑ) ^ 3)
  have hu_der : ∀ ϑ, HasDerivAt (recU a) (duExp ϑ) ϑ := by
    intro ϑ
    have hnum_der : HasDerivAt (fun t => Real.sqrt c * (1 - 2 * a * Real.cos t))
        (Real.sqrt c * (2 * a * Real.sin ϑ)) ϑ := by
      have h1 : HasDerivAt (fun t => 1 - 2 * a * Real.cos t) (2 * a * Real.sin ϑ) ϑ := by
        convert (hasDerivAt_const ϑ (1 : ℝ)).sub ((Real.hasDerivAt_cos ϑ).const_mul (2 * a)) using 1
        ring
      exact h1.const_mul (Real.sqrt c)
    have hden_der : HasDerivAt (fun t => 2 * recDenom a t)
        (2 * (a ^ 2 * Real.cos ϑ * Real.sin ϑ / recDenom a ϑ)) ϑ :=
      (hD_der ϑ).const_mul 2
    have hden0 : 2 * recDenom a ϑ ≠ 0 := ne_of_gt (mul_pos two_pos (hD_pos ϑ))
    have hrecU_fn : recU a = fun t => (Real.sqrt c * (1 - 2 * a * Real.cos t)) / (2 * recDenom a t) := by
      funext t; unfold recU; rw [show (1 / 4 - a ^ 2 : ℝ) = c from hc_def.symm]
    rw [hrecU_fn]
    have hq := hnum_der.div hden_der hden0
    convert hq using 1
    have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
    dsimp [duExp]
    field_simp [hD0]
    rw [hD_sq ϑ]; ring
  let Efun := fun ϑ => recDenom a ϑ * (recDenom a ϑ + Real.sqrt c)
  let dEfun := fun ϑ => (a ^ 2 * Real.cos ϑ * Real.sin ϑ / recDenom a ϑ) *
      (2 * recDenom a ϑ + Real.sqrt c)
  let dwExp := fun ϑ => (a * Real.cos ϑ * Real.sqrt (Efun ϑ) -
      a * Real.sin ϑ * (dEfun ϑ / (2 * Real.sqrt (Efun ϑ)))) / Efun ϑ
  have hE_pos : ∀ ϑ, 0 < Efun ϑ := fun ϑ => mul_pos (hD_pos ϑ) (add_pos (hD_pos ϑ) hsc_pos)
  have hw_der : ∀ ϑ, HasDerivAt (recW a) (dwExp ϑ) ϑ := by
    intro ϑ
    have hE_der : HasDerivAt Efun (dEfun ϑ) ϑ := by
      have hsum_der : HasDerivAt (fun t => recDenom a t + Real.sqrt c)
          (a ^ 2 * Real.cos ϑ * Real.sin ϑ / recDenom a ϑ + 0) ϑ :=
        (hD_der ϑ).add (hasDerivAt_const ϑ (Real.sqrt c))
      have hm : HasDerivAt Efun
          ((a ^ 2 * Real.cos ϑ * Real.sin ϑ / recDenom a ϑ) * (recDenom a ϑ + Real.sqrt c) +
           recDenom a ϑ * (a ^ 2 * Real.cos ϑ * Real.sin ϑ / recDenom a ϑ + 0)) ϑ :=
        (hD_der ϑ).mul hsum_der
      convert hm using 1
      dsimp [dEfun]; ring
    have hsE_der : HasDerivAt (fun t => Real.sqrt (Efun t)) (dEfun ϑ / (2 * Real.sqrt (Efun ϑ))) ϑ :=
      hasDerivAt_sqrt_comp Efun (hE_pos ϑ) hE_der
    have hnum_der : HasDerivAt (fun t => a * Real.sin t) (a * Real.cos ϑ) ϑ :=
      (Real.hasDerivAt_sin ϑ).const_mul a
    have hsE0 : Real.sqrt (Efun ϑ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hE_pos ϑ))
    have hrecW_fn : recW a = fun t => (a * Real.sin t) / Real.sqrt (Efun t) := by
      funext t; unfold recW; dsimp [Efun]
    rw [hrecW_fn]
    have hq := hnum_der.div hsE_der hsE0
    convert hq using 1
    dsimp [dwExp]
    rw [Real.sq_sqrt (hE_pos ϑ).le]
  -- Symmetries, continuity, and strict positivity of recParcelMetric
  have hdu_eq : ∀ ϑ, deriv (recU a) ϑ = duExp ϑ := fun ϑ => (hu_der ϑ).deriv
  have hdw_eq : ∀ ϑ, deriv (recW a) ϑ = dwExp ϑ := fun ϑ => (hw_der ϑ).deriv
  have hdu_ratio : ∀ ϑ, duExp ϑ / recU a ϑ = a * Real.sin ϑ / (2 * (recDenom a ϑ) ^ 2) := by
    intro ϑ
    rw [div_eq_iff (ne_of_gt (hu_pos ϑ))]
    dsimp [duExp]; unfold recU
    rw [show (1 / 4 - a ^ 2 : ℝ) = c from hc_def.symm]
    have hD0 : recDenom a ϑ ≠ 0 := ne_of_gt (hD_pos ϑ)
    field_simp [hD0]; ring
  have hdw_per : ∀ ϑ, dwExp (ϑ + Real.pi) = -dwExp ϑ := by
    intro ϑ
    have h1 : HasDerivAt (fun t => recW a (t + Real.pi)) (dwExp (ϑ + Real.pi)) ϑ := by
      have hc := (hw_der (ϑ + Real.pi)).comp ϑ ((hasDerivAt_id ϑ).add_const Real.pi)
      convert hc using 1
      · funext t; rfl
      · ring
    have hfn : (fun t => recW a (t + Real.pi)) = fun t => -recW a t := funext hw_half
    rw [hfn] at h1
    exact h1.unique (hw_der ϑ).neg
  have hdw_refl : ∀ ϑ, dwExp (Real.pi - ϑ) = -dwExp ϑ := by
    intro ϑ
    have h1 : HasDerivAt (fun t => recW a (Real.pi - t)) (-dwExp (Real.pi - ϑ)) ϑ := by
      have hc : HasDerivAt (fun t => recW a (Real.pi - t)) (dwExp (Real.pi - ϑ) * (-1)) ϑ :=
        (hw_der (Real.pi - ϑ)).comp ϑ (hasDerivAt_H_sub Real.pi ϑ)
      convert hc using 1; ring
    have hfn : (fun t => recW a (Real.pi - t)) = recW a := funext hw_refl
    rw [hfn] at h1
    have heq := h1.unique (hw_der ϑ)
    linarith
  have hM_eq : ∀ ϑ, recParcelMetric mp R Hcav a ϑ =
      mp * (R ^ 2 * (Real.sqrt c / recDenom a ϑ) *
        ((a * Real.sin ϑ / (2 * (recDenom a ϑ) ^ 2)) ^ 2 / 4) +
        2 * Hcav ^ 2 * (dwExp ϑ) ^ 2) := by
    intro ϑ
    unfold recParcelMetric
    dsimp only
    rw [show (1 / 4 - a ^ 2 : ℝ) = c from hc_def.symm, hdu_eq ϑ, hdw_eq ϑ, hu_sum ϑ]
    have hq : duExp ϑ ^ 2 / (4 * recU a ϑ ^ 2) = (duExp ϑ / recU a ϑ) ^ 2 / 4 := by
      have hu0 : recU a ϑ ≠ 0 := ne_of_gt (hu_pos ϑ)
      field_simp [hu0]
    rw [hq, hdu_ratio ϑ]
  have hD_cont : Continuous (recDenom a) :=
    Real.continuous_sqrt.comp (continuous_const.sub (continuous_const.mul (Real.continuous_cos.pow 2)))
  have hE_cont : Continuous Efun := hD_cont.mul (hD_cont.add continuous_const)
  have hdE_cont : Continuous dEfun :=
    (((continuous_const.mul Real.continuous_cos).mul Real.continuous_sin).div hD_cont
      (fun ϑ => ne_of_gt (hD_pos ϑ))).mul ((continuous_const.mul hD_cont).add continuous_const)
  have hdw_cont : Continuous dwExp := by
    refine Continuous.div ?_ hE_cont (fun ϑ => ne_of_gt (hE_pos ϑ))
    exact ((continuous_const.mul Real.continuous_cos).mul (Real.continuous_sqrt.comp hE_cont)).sub
      ((continuous_const.mul Real.continuous_sin).mul
        (hdE_cont.div (continuous_const.mul (Real.continuous_sqrt.comp hE_cont))
          (fun ϑ => ne_of_gt (mul_pos two_pos (Real.sqrt_pos.mpr (hE_pos ϑ))))))
  have hM_cont : Continuous (recParcelMetric mp R Hcav a) := by
    rw [funext hM_eq]
    refine continuous_const.mul (Continuous.add ?_ (continuous_const.mul (hdw_cont.pow 2)))
    refine (continuous_const.mul (continuous_const.div hD_cont (fun ϑ => ne_of_gt (hD_pos ϑ)))).mul ?_
    exact (((continuous_const.mul Real.continuous_sin).div (continuous_const.mul (hD_cont.pow 2))
      (fun ϑ => ne_of_gt (mul_pos two_pos (sq_pos_of_pos (hD_pos ϑ))))).pow 2).div_const 4
  have hM_pos : ∀ ϑ, 0 < recParcelMetric mp R Hcav a ϑ := by
    intro ϑ
    rw [hM_eq ϑ]
    by_cases hsin : Real.sin ϑ = 0
    · have hc2 : (Real.cos ϑ) ^ 2 = 1 := by
        have hcs := Real.sin_sq_add_cos_sq ϑ
        rw [hsin] at hcs; nlinarith
      have hcos_ne : Real.cos ϑ ≠ 0 := by
        intro hc0; rw [hc0] at hc2; norm_num at hc2
      have hdw_ne : dwExp ϑ ≠ 0 := by
        dsimp [dwExp]
        rw [hsin, mul_zero, zero_mul, sub_zero]
        exact div_ne_zero (mul_ne_zero (mul_ne_zero (ne_of_gt ha0) hcos_ne)
          (ne_of_gt (Real.sqrt_pos.mpr (hE_pos ϑ)))) (ne_of_gt (hE_pos ϑ))
      have ht2 : 0 < 2 * Hcav ^ 2 * (dwExp ϑ) ^ 2 :=
        mul_pos (mul_pos two_pos (sq_pos_of_pos hHcav)) (sq_pos_of_ne_zero hdw_ne)
      have ht1 : 0 ≤ R ^ 2 * (Real.sqrt c / recDenom a ϑ) *
          ((a * Real.sin ϑ / (2 * (recDenom a ϑ) ^ 2)) ^ 2 / 4) := by
        rw [hsin]; simp
      exact mul_pos hmp (add_pos_of_nonneg_of_pos ht1 ht2)
    · have hratio_ne : a * Real.sin ϑ / (2 * (recDenom a ϑ) ^ 2) ≠ 0 :=
        div_ne_zero (mul_ne_zero (ne_of_gt ha0) hsin)
          (ne_of_gt (mul_pos two_pos (sq_pos_of_pos (hD_pos ϑ))))
      have ht1 : 0 < R ^ 2 * (Real.sqrt c / recDenom a ϑ) *
          ((a * Real.sin ϑ / (2 * (recDenom a ϑ) ^ 2)) ^ 2 / 4) :=
        mul_pos (mul_pos (sq_pos_of_pos hR) (div_pos hsc_pos (hD_pos ϑ)))
          (div_pos (sq_pos_of_ne_zero hratio_ne) (by norm_num))
      have ht2 : 0 ≤ 2 * Hcav ^ 2 * (dwExp ϑ) ^ 2 := by positivity
      exact mul_pos hmp (add_pos_of_pos_of_nonneg ht1 ht2)
  have hM_per : ∀ ϑ, recParcelMetric mp R Hcav a (ϑ + Real.pi) = recParcelMetric mp R Hcav a ϑ := by
    intro ϑ; rw [hM_eq (ϑ + Real.pi), hM_eq ϑ, hD_per, Real.sin_add_pi, hdw_per]; ring
  have hM_refl : ∀ ϑ, recParcelMetric mp R Hcav a (Real.pi - ϑ) = recParcelMetric mp R Hcav a ϑ := by
    intro ϑ; rw [hM_eq (Real.pi - ϑ), hM_eq ϑ, hD_refl, Real.sin_pi_sub, hdw_refl]; ring
  -- Global diffeomorphism / homeomorphism of recArcLength
  let spd := fun ϑ => Real.sqrt (recParcelMetric mp R Hcav a ϑ)
  let sFun := recArcLength mp R Hcav a
  have hspd_cont : Continuous spd := Real.continuous_sqrt.comp hM_cont
  have hspd_pos : ∀ ϑ, 0 < spd ϑ := fun ϑ => Real.sqrt_pos.mpr (hM_pos ϑ)
  have hspd_per : ∀ ϑ, spd (ϑ + Real.pi) = spd ϑ := fun ϑ => by dsimp [spd]; rw [hM_per]
  have hspd_refl : ∀ ϑ, spd (Real.pi - ϑ) = spd ϑ := fun ϑ => by dsimp [spd]; rw [hM_refl]
  have hs_der : ∀ ϑ, HasDerivAt sFun (spd ϑ) ϑ := hasDerivAt_prim spd hspd_cont 0
  have hs_cont : Continuous sFun := continuous_prim spd hspd_cont 0
  have hs0 : sFun 0 = 0 := intervalIntegral.integral_same
  have hs_mono : StrictMono sFun := by
    intro ϑ₁ ϑ₂ hlt
    have hftc := integral_eq_sub_of_hasDerivAt (fun t _ => hs_der t)
      (hspd_cont.intervalIntegrable ϑ₁ ϑ₂)
    have hint_pos : 0 < ∫ t in ϑ₁..ϑ₂, spd t :=
      integral_pos hlt hspd_cont.continuousOn
        (fun t _ => (hspd_pos t).le) ⟨ϑ₁, ⟨le_rfl, hlt.le⟩, hspd_pos ϑ₁⟩
    linarith
  set H := sFun Real.pi with hH_def
  have hH_pos : 0 < H := by rw [hH_def, ← hs0]; exact hs_mono Real.pi_pos
  have hs_per : ∀ ϑ, sFun (ϑ + Real.pi) = sFun ϑ + H := by
    intro ϑ
    have hd : ∀ t, HasDerivAt (fun u => sFun (u + Real.pi) - sFun u) 0 t := by
      intro t
      have h1 := (hs_der (t + Real.pi)).comp t ((hasDerivAt_id t).add_const Real.pi)
      convert h1.sub (hs_der t) using 1
      · funext u; rfl
      · rw [hspd_per]; ring
    have h0 := eq_of_hasDerivAt_zero hd ϑ
    rw [zero_add, hs0, sub_zero, ← hH_def] at h0
    linarith
  have hs_refl : ∀ ϑ, sFun (Real.pi - ϑ) = H - sFun ϑ := by
    intro ϑ
    have hd : ∀ t, HasDerivAt (fun u => sFun (Real.pi - u) + sFun u) 0 t := by
      intro t
      have h1 := (hs_der (Real.pi - t)).comp t (hasDerivAt_H_sub Real.pi t)
      convert h1.add (hs_der t) using 1
      · funext u; rfl
      · rw [hspd_refl]; ring
    have h0 := eq_of_hasDerivAt_zero hd ϑ
    rw [sub_zero, hs0, add_zero, ← hH_def] at h0
    linarith
  have hs_int : ∀ k : ℤ, sFun ((k : ℝ) * Real.pi) = (k : ℝ) * H := by
    intro k
    induction k using Int.induction_on with
    | zero => simp [hs0]
    | succ n ih =>
      push_cast
      have ih' : sFun ((n : ℝ) * Real.pi) = (n : ℝ) * H := by simpa using ih
      have h1 : ((n : ℝ) + 1) * Real.pi = (n : ℝ) * Real.pi + Real.pi := by ring
      rw [h1, hs_per, ih']; ring
    | pred n ih =>
      push_cast
      have h1 : (-(n : ℝ) - 1) * Real.pi + Real.pi = -(n : ℝ) * Real.pi := by ring
      have hp := hs_per ((-(n : ℝ) - 1) * Real.pi)
      rw [h1] at hp
      have ih' : sFun (-(n : ℝ) * Real.pi) = -(n : ℝ) * H := by simpa using ih
      linarith
  have hs_surj : Function.Surjective sFun := by
    intro y
    let N : ℤ := Int.floor (|y| / H) + 1
    have hN_gt : |y| / H < (N : ℝ) := by
      dsimp [N]; push_cast; linarith [Int.lt_floor_add_one (|y| / H)]
    have hNH_gt : |y| < (N : ℝ) * H := (div_lt_iff₀ hH_pos).mp hN_gt
    have hy_abs := abs_lt.mp hNH_gt
    have hlo : sFun ((-N : ℤ) * Real.pi) ≤ y := by
      rw [hs_int (-N)]; push_cast; linarith [hy_abs.1]
    have hhi : y ≤ sFun ((N : ℤ) * Real.pi) := by
      rw [hs_int N]; linarith [hy_abs.2]
    have hN_pos : (0 : ℝ) < (N : ℝ) := by
      have h0 : 0 ≤ |y| / H := div_nonneg (abs_nonneg y) hH_pos.le
      linarith
    have hab : ((-N : ℤ) : ℝ) * Real.pi ≤ (N : ℝ) * Real.pi := by
      push_cast; nlinarith [Real.pi_pos]
    obtain ⟨ϑ, _, hϑ⟩ := intermediate_value_Icc hab hs_cont.continuousOn ⟨hlo, hhi⟩
    exact ⟨ϑ, hϑ⟩
  let iso := StrictMono.orderIsoOfSurjective sFun hs_mono hs_surj
  let homeo := iso.toHomeomorph
  let ϑOfS : ℝ → ℝ := homeo.symm
  have hleft : Function.LeftInverse ϑOfS sFun := homeo.left_inv
  have hright : Function.RightInverse ϑOfS sFun := homeo.right_inv
  have hϑ_cont : Continuous ϑOfS := homeo.symm.continuous
  have hϑ_mono : StrictMono ϑOfS := iso.symm.strictMono
  have hϑ_per : ∀ s, ϑOfS (s + H) = ϑOfS s + Real.pi := by
    intro s
    apply hs_mono.injective
    rw [hright (s + H), hs_per (ϑOfS s), hright s]
  have hϑ_refl : ∀ s, ϑOfS (H - s) = Real.pi - ϑOfS s := by
    intro s
    apply hs_mono.injective
    rw [hright (H - s), hs_refl (ϑOfS s), hright s]
  have hϑ0 : ϑOfS 0 = 0 := by
    apply hs_mono.injective; rw [hright 0, hs0]
  have hs_pi2 : sFun (Real.pi / 2) = H / 2 := by
    have hr := hs_refl (Real.pi / 2)
    have hp : Real.pi - Real.pi / 2 = Real.pi / 2 := by ring
    rw [hp] at hr; linarith
  have hϑ_H2 : ϑOfS (H / 2) = Real.pi / 2 := by
    apply hs_mono.injective; rw [hright (H / 2), hs_pi2]
  let jFun := fun s => (recU a (ϑOfS s) + c / recU a (ϑOfS s)) / (mp * R ^ 2 * c)
  let gFun := fun s => (recU a (ϑOfS s) - c / recU a (ϑOfS s)) /
      (2 * (recU a (ϑOfS s) + c / recU a (ϑOfS s)))
  have hj_simp : ∀ s, jFun s = Real.sqrt c / (mp * R ^ 2 * c * recDenom a (ϑOfS s)) := by
    intro s; dsimp [jFun]; rw [hu_sum (ϑOfS s)]
    have hD0 : recDenom a (ϑOfS s) ≠ 0 := ne_of_gt (hD_pos _)
    have hmpR : mp * R ^ 2 * c ≠ 0 := ne_of_gt (mul_pos (mul_pos hmp (sq_pos_of_pos hR)) hc_pos)
    field_simp [hD0, hmpR]
  have hg_simp : ∀ s, gFun s = -a * Real.cos (ϑOfS s) := fun s => hu_diff (ϑOfS s)
  have hj_cont : Continuous jFun := by
    rw [funext hj_simp]
    exact continuous_const.div (continuous_const.mul (hD_cont.comp hϑ_cont)) fun s =>
      ne_of_gt (mul_pos (mul_pos (mul_pos hmp (sq_pos_of_pos hR)) hc_pos) (hD_pos _))
  have hg_cont : Continuous gFun := by
    rw [funext hg_simp]
    exact continuous_const.mul (Real.continuous_cos.comp hϑ_cont)
  have hj_anti : StrictAntiOn jFun (Set.Icc 0 (H / 2)) := by
    intro s₁ hs₁ s₂ hs₂ hlt
    rw [hj_simp s₁, hj_simp s₂]
    have hϑ12 : ϑOfS s₁ < ϑOfS s₂ := hϑ_mono hlt
    have hϑ1_lo : 0 ≤ ϑOfS s₁ := by rw [← hϑ0]; exact hϑ_mono.monotone hs₁.1
    have hϑ2_hi : ϑOfS s₂ ≤ Real.pi / 2 := by rw [← hϑ_H2]; exact hϑ_mono.monotone hs₂.2
    have hc_gt : Real.cos (ϑOfS s₂) < Real.cos (ϑOfS s₁) :=
      @Real.strictAntiOn_cos (ϑOfS s₁) ⟨hϑ1_lo, by linarith [Real.pi_pos]⟩
        (ϑOfS s₂) ⟨by linarith, by linarith [Real.pi_pos]⟩ hϑ12
    have hc2_pos : 0 ≤ Real.cos (ϑOfS s₂) :=
      Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos], hϑ2_hi⟩
    have hc_sq_lt : (Real.cos (ϑOfS s₂)) ^ 2 < (Real.cos (ϑOfS s₁)) ^ 2 := by
      nlinarith
    have hrad_lt : 1 / 4 - a ^ 2 * (Real.cos (ϑOfS s₁)) ^ 2 <
        1 / 4 - a ^ 2 * (Real.cos (ϑOfS s₂)) ^ 2 := by
      nlinarith [sq_pos_of_pos ha0]
    have hD_lt : recDenom a (ϑOfS s₁) < recDenom a (ϑOfS s₂) :=
      Real.sqrt_lt_sqrt (hrad_pos _).le hrad_lt
    have hK_pos : 0 < mp * R ^ 2 * c := mul_pos (mul_pos hmp (sq_pos_of_pos hR)) hc_pos
    have hden1_pos : 0 < mp * R ^ 2 * c * recDenom a (ϑOfS s₁) := mul_pos hK_pos (hD_pos _)
    exact div_lt_div_of_pos_left hsc_pos hden1_pos (mul_lt_mul_of_pos_left hD_lt hK_pos)
  have hg_mono : StrictMonoOn gFun (Set.Icc 0 (H / 2)) := by
    intro s₁ hs₁ s₂ hs₂ hlt
    rw [hg_simp s₁, hg_simp s₂]
    have hϑ12 : ϑOfS s₁ < ϑOfS s₂ := hϑ_mono hlt
    have hϑ1_lo : 0 ≤ ϑOfS s₁ := by rw [← hϑ0]; exact hϑ_mono.monotone hs₁.1
    have hϑ2_hi : ϑOfS s₂ ≤ Real.pi / 2 := by rw [← hϑ_H2]; exact hϑ_mono.monotone hs₂.2
    have hc_gt : Real.cos (ϑOfS s₂) < Real.cos (ϑOfS s₁) :=
      @Real.strictAntiOn_cos (ϑOfS s₁) ⟨hϑ1_lo, by linarith [Real.pi_pos]⟩
        (ϑOfS s₂) ⟨by linarith, by linarith [Real.pi_pos]⟩ hϑ12
    nlinarith
  refine ⟨fun ϑ => ⟨hpsi ϑ, hu_half ϑ, hw_half ϑ⟩, ϑOfS,
    { hH := hH_pos
      j := jFun
      g := gFun
      hj_cont := hj_cont
      hg_cont := hg_cont
      hj_per := fun s => by rw [hj_simp (s + H), hj_simp s, hϑ_per, hD_per]
      hj_refl := fun s => by rw [hj_simp (H - s), hj_simp s, hϑ_refl, hD_refl]
      hg_anti := fun s => by rw [hg_simp (s + H), hg_simp s, hϑ_per, Real.cos_add_pi]; ring
      hg_refl := fun s => by rw [hg_simp (H - s), hg_simp s, hϑ_refl, Real.cos_pi_sub]; ring
      hj_pos := fun s => by
        rw [hj_simp s]
        exact div_pos hsc_pos (mul_pos (mul_pos (mul_pos hmp (sq_pos_of_pos hR)) hc_pos) (hD_pos _))
      hj_anti := hj_anti
      hg_mono := hg_mono
      hg0 := by rw [hg_simp 0, hϑ0, Real.cos_zero]; linarith },
    hleft, hright, fun _ => rfl, fun _ => rfl⟩

/-- A12(c): Common-scalar reciprocity `Q_g = -K / S`, initial-momentum cubic normal form,
and strict positivity `0 < K`, `0 < D`, `Q_g < 0` on the reciprocal metric class. -/
theorem A12_common_scalar_and_positivity {H : ℝ} (M : ReciprocalMetric H) :
    let S := 2 * H
    let K := scalarK H M.j M.g
    let Qg := responseQ H M.j M.g
    let D := scalarD H M.j
    0 < K ∧ 0 < D ∧ Qg = -K / S ∧ Qg < 0 ∧
    (∀ α μ F : ℝ,
      nonAffineAngle H M.j M.g α μ F = -(α ^ 6) * (K / S) * F ^ 2 * (μ + S * F / 2) ∧
      HasDerivAt (fun m => nonAffineAngle H M.j M.g α m F)
        (-(α ^ 6) * (K / S) * F ^ 2) 0) ∧
    (∀ j' : ℝ → ℝ, Continuous j' → (∀ t, HasDerivAt M.j (j' t) t) →
      ∀ s, metricChi M.j s = ∫ t in (0 : ℝ)..s, t ^ 2 * (-j' t)) := by
  dsimp only
  rcases sym_common_identities M.toReciprocalSymmetry with ⟨hQg_K, hK_fold, hD_fold, hcubic⟩
  have hH2 : 0 < H / 2 := by linarith [M.hH]
  have hgH2 : M.g (H / 2) = 0 := by
    have hr := M.hg_refl (H / 2)
    have hh : H - H / 2 = H / 2 := by ring
    rw [hh] at hr; linarith
  -- Positivity of K
  have hK_pos : 0 < scalarK H M.j M.g := by
    let rz := fun z => -M.j (H / 2 - z) * M.g (H / 2 - z)
    let jz := fun z => M.j (H / 2 - z)
    let jbar := prim0 M.j H / H
    have hrz_cont : Continuous rz :=
      (M.hj_cont.comp (continuous_const.sub continuous_id)).neg.mul
        (M.hg_cont.comp (continuous_const.sub continuous_id))
    have hjz_cont : Continuous jz := M.hj_cont.comp (continuous_const.sub continuous_id)
    have hjz_mono : StrictMonoOn jz (Set.Icc 0 (H / 2)) := by
      intro z₁ hz₁ z₂ hz₂ hlt
      exact @M.hj_anti (H / 2 - z₂) ⟨by linarith [hz₂.2], by linarith [hz₂.1]⟩
        (H / 2 - z₁) ⟨by linarith [hz₁.2], by linarith [hz₁.1]⟩ (by linarith)
    have hng_pos : ∀ z ∈ Set.Icc (0 : ℝ) (H / 2), 0 < z → 0 < -M.g (H / 2 - z) := by
      intro z hz hzp
      have hlt := @M.hg_mono (H / 2 - z) ⟨by linarith [hz.2], by linarith [hz.1]⟩
        (H / 2) ⟨by linarith [M.hH], le_rfl⟩ (by linarith)
      linarith [hgH2]
    have hrz_pos : ∀ z ∈ Set.Icc (0 : ℝ) (H / 2), 0 < z → 0 < rz z := by
      intro z hz hzp
      dsimp [rz]
      have hj_p := M.hj_pos (H / 2 - z)
      have hg_p := hng_pos z hz hzp
      nlinarith
    let T1 := fun z => -(∫ u in (0 : ℝ)..z, (jz u - jz z))
    have hT1_cont : Continuous T1 := by
      have hfn : T1 = fun z => z * jz z - prim0 jz z := by
        funext z
        dsimp [T1]
        rw [intervalIntegral.integral_sub (hjz_cont.intervalIntegrable 0 z)
          (continuous_const.intervalIntegrable 0 z),
          intervalIntegral.integral_const, smul_eq_mul, sub_zero]
        unfold prim0; ring
      rw [hfn]
      exact (continuous_id.mul hjz_cont).sub (continuous_prim jz hjz_cont 0)
    have hT1_pos_on : ∀ z ∈ Set.Ioc (0 : ℝ) (H / 2), 0 < rz z * T1 z := by
      intro z hz
      have hz_mem : z ∈ Set.Icc 0 (H / 2) := ⟨hz.1.le, hz.2⟩
      have hrz_p := hrz_pos z hz_mem hz.1
      have hT1_p : 0 < T1 z := by
        have hfn : T1 z = ∫ u in (0 : ℝ)..z, (jz z - jz u) := by
          dsimp [T1]
          rw [← intervalIntegral.integral_neg]
          congr 1; funext u; ring
        rw [hfn]
        apply integral_pos hz.1
          (show ContinuousOn (fun u => jz z - jz u) (Set.Icc 0 z) from
            (continuous_const.sub hjz_cont).continuousOn)
        · intro u hu
          by_cases huz : u = z
          · rw [huz]; linarith
          · have hlt := @hjz_mono u ⟨hu.1.le, le_trans hu.2 hz.2⟩ z hz_mem
              (lt_of_le_of_ne hu.2 huz)
            linarith
        · refine ⟨0, ⟨le_rfl, hz.1.le⟩, ?_⟩
          have hlt := @hjz_mono 0 ⟨le_rfl, hH2.le⟩ z hz_mem hz.1
          linarith
      exact mul_pos hrz_p hT1_p
    have hint1_pos : 0 < ∫ z in (0 : ℝ)..(H / 2), rz z * T1 z := by
      apply integral_pos hH2
        (show ContinuousOn (fun z => rz z * T1 z) (Set.Icc 0 (H / 2)) from
          (hrz_cont.mul hT1_cont).continuousOn)
      · intro z hz; exact (hT1_pos_on z hz).le
      · exact ⟨H / 2, ⟨hH2.le, le_rfl⟩, hT1_pos_on (H / 2) ⟨hH2, le_rfl⟩⟩
    let w2 := fun z => 2 * z * rz z
    let v2 := fun z => jbar - jz z
    have hw2_mono : StrictMonoOn w2 (Set.Icc 0 (H / 2)) := by
      intro z₁ hz₁ z₂ hz₂ hlt
      dsimp [w2, rz]
      by_cases hz₁0 : z₁ = 0
      · subst hz₁0
        simp only [mul_zero, zero_mul]
        have hr2 := hrz_pos z₂ hz₂ hlt
        dsimp [rz] at hr2
        nlinarith
      · have hz₁p : 0 < z₁ := lt_of_le_of_ne hz₁.1 (Ne.symm hz₁0)
        have hj1 := M.hj_pos (H / 2 - z₁)
        have hj12 := @hjz_mono z₁ hz₁ z₂ hz₂ hlt
        have hg1 := hng_pos z₁ hz₁ hz₁p
        have hg12 : -M.g (H / 2 - z₁) < -M.g (H / 2 - z₂) := by
          have hm := @M.hg_mono (H / 2 - z₂) ⟨by linarith [hz₂.2], by linarith [hz₂.1]⟩
            (H / 2 - z₁) ⟨by linarith [hz₁.2], by linarith [hz₁.1]⟩ (by linarith)
          linarith
        dsimp [jz] at hj12
        have hrz12 : M.j (H / 2 - z₁) * (-M.g (H / 2 - z₁)) <
            M.j (H / 2 - z₂) * (-M.g (H / 2 - z₂)) := by nlinarith
        have hr1_pos : 0 < M.j (H / 2 - z₁) * (-M.g (H / 2 - z₁)) := mul_pos hj1 hg1
        nlinarith
    have hv2_anti : StrictAntiOn v2 (Set.Icc 0 (H / 2)) := by
      intro z₁ hz₁ z₂ hz₂ hlt
      dsimp [v2]
      linarith [@hjz_mono z₁ hz₁ z₂ hz₂ hlt]
    have hv2_mean : ∫ z in (0 : ℝ)..(H / 2), v2 z = 0 := by
      dsimp [v2, jbar]
      rw [intervalIntegral.integral_sub (continuous_const.intervalIntegrable 0 (H / 2))
        (hjz_cont.intervalIntegrable 0 (H / 2)),
        intervalIntegral.integral_const, smul_eq_mul, sub_zero]
      have hA_split := split_half_H H M.j M.hj_cont
      have hsym : (fun z => M.j (H / 2 - z) + M.j (H / 2 + z)) = fun z => 2 * jz z := by
        funext z
        have hz : H / 2 + z = H - (H / 2 - z) := by ring
        rw [hz, M.hj_refl]; dsimp [jz]; ring
      rw [hsym, intervalIntegral.integral_const_mul] at hA_split
      unfold prim0
      rw [hA_split]
      field_simp [ne_of_gt M.hH]; ring
    have hw2_cont : Continuous w2 := (continuous_const.mul continuous_id).mul hrz_cont
    have hv2_cont : Continuous v2 := continuous_const.sub hjz_cont
    have hcheb2 : ∫ z in (0 : ℝ)..(H / 2), w2 z * v2 z < 0 :=
      strict_chebyshev_zero_mean hH2 hw2_cont.continuousOn hv2_cont.continuousOn
        hw2_mono hv2_anti hv2_mean
    have hK_split : ∫ z in (0 : ℝ)..(H / 2), rz z * (T1 z - 2 * z * v2 z) =
        (∫ z in (0 : ℝ)..(H / 2), rz z * T1 z) - ∫ z in (0 : ℝ)..(H / 2), w2 z * v2 z := by
      have hfn : (fun z => rz z * (T1 z - 2 * z * v2 z)) =
          fun z => rz z * T1 z - w2 z * v2 z := by funext z; dsimp [w2]; ring
      rw [hfn, intervalIntegral.integral_sub
        ((show Continuous (fun z => rz z * T1 z) from hrz_cont.mul hT1_cont).intervalIntegrable 0 (H / 2))
        ((show Continuous (fun z => w2 z * v2 z) from hw2_cont.mul hv2_cont).intervalIntegrable 0 (H / 2))]
    rw [hK_fold]
    change 0 < 4 * H ^ 2 * ∫ z in (0 : ℝ)..(H / 2), rz z * (T1 z - 2 * z * v2 z)
    rw [hK_split]
    have hH_pos : 0 < H := M.hH
    have h4H2 : 0 < 4 * H ^ 2 := by positivity
    have hdiff_pos : 0 < (∫ z in (0 : ℝ)..(H / 2), rz z * T1 z) -
        ∫ z in (0 : ℝ)..(H / 2), w2 z * v2 z := by linarith
    exact mul_pos h4H2 hdiff_pos
  -- Positivity of D
  have hD_pos : 0 < scalarD H M.j := by
    let wD := fun t => -M.j t
    let vD := fun t => 6 * t ^ 2 - 6 * H * t + H ^ 2
    have hwD_cont : Continuous wD := M.hj_cont.neg
    have hvD_cont : Continuous vD :=
      (((continuous_const.mul (continuous_id.pow 2)).sub
        (continuous_const.mul continuous_id)).add continuous_const)
    have hwD_mono : StrictMonoOn wD (Set.Icc 0 (H / 2)) := by
      intro t₁ ht₁ t₂ ht₂ hlt; dsimp [wD]; linarith [@M.hj_anti t₁ ht₁ t₂ ht₂ hlt]
    have hvD_anti : StrictAntiOn vD (Set.Icc 0 (H / 2)) := by
      intro t₁ ht₁ t₂ ht₂ hlt
      dsimp [vD]
      have hdiff : (6 * t₂ ^ 2 - 6 * H * t₂ + H ^ 2) - (6 * t₁ ^ 2 - 6 * H * t₁ + H ^ 2) =
          6 * (t₂ - t₁) * (t₁ + t₂ - H) := by ring
      have hsum_lt : t₁ + t₂ - H < 0 := by linarith [ht₁.2, ht₂.2]
      nlinarith
    have hvD_mean : ∫ t in (0 : ℝ)..(H / 2), vD t = 0 := by
      have hd : ∀ t ∈ Set.uIcc (0 : ℝ) (H / 2),
          HasDerivAt (fun u => 2 * u ^ 3 - 3 * H * u ^ 2 + H ^ 2 * u) (vD t) t := by
        intro t _
        dsimp [vD]
        convert ((((hasDerivAt_id t).pow 3).const_mul 2).sub
          (((hasDerivAt_id t).pow 2).const_mul (3 * H))).add
          ((hasDerivAt_id t).const_mul (H ^ 2)) using 1
        · funext u; rfl
        · dsimp [id]; ring
      rw [integral_eq_sub_of_hasDerivAt hd (hvD_cont.intervalIntegrable 0 (H / 2))]
      ring
    have hchebD : ∫ t in (0 : ℝ)..(H / 2), wD t * vD t < 0 :=
      strict_chebyshev_zero_mean hH2 hwD_cont.continuousOn hvD_cont.continuousOn
        hwD_mono hvD_anti hvD_mean
    rw [hD_fold]
    have hneg_eq : ∫ t in (0 : ℝ)..(H / 2), wD t * vD t =
        -∫ t in (0 : ℝ)..(H / 2), M.j t * (6 * t ^ 2 - 6 * H * t + H ^ 2) := by
      dsimp [wD, vD]
      rw [← intervalIntegral.integral_neg]
      congr 1; funext t; ring
    linarith
  have hQg_neg : responseQ H M.j M.g < 0 := by
    rw [hQg_K, neg_div]
    have hS_pos : 0 < 2 * H := by linarith [M.hH]
    have hdiv_pos : 0 < scalarK H M.j M.g / (2 * H) := div_pos hK_pos hS_pos
    linarith
  refine ⟨hK_pos, hD_pos, hQg_K, hQg_neg, ?_, ?_⟩
  · intro α μ F
    refine ⟨hcubic α μ F, ?_⟩
    have hfn : (fun m => nonAffineAngle H M.j M.g α m F) =
        fun m => (-(α ^ 6) * (scalarK H M.j M.g / (2 * H)) * F ^ 2) * m +
          (-(α ^ 6) * (scalarK H M.j M.g / (2 * H)) * F ^ 2 * ((2 * H) * F / 2)) := by
      funext m; rw [hcubic α m F]; ring
    rw [hfn]
    convert (((hasDerivAt_id (0 : ℝ)).const_mul (-(α ^ 6) * (scalarK H M.j M.g / (2 * H)) * F ^ 2)).add
      (hasDerivAt_const (0 : ℝ) (-(α ^ 6) * (scalarK H M.j M.g / (2 * H)) * F ^ 2 * ((2 * H) * F / 2)))) using 1
    · funext m; rfl
    · ring
  · intro j' hj'_cont hj' s
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) s,
        HasDerivAt (fun u => -(u ^ 2) * M.j u + 2 * prim1 M.j u) (t ^ 2 * (-j' t)) t := by
      intro t _
      have h1 := (((hasDerivAt_id t).pow 2).neg.mul (hj' t)).add
        ((hasDerivAt_prim _ (continuous_id.mul M.hj_cont) 0 t).const_mul 2)
      convert h1 using 1
      · funext u; rfl
      · dsimp [id]; ring
    have hftc := integral_eq_sub_of_hasDerivAt hd
      (((continuous_id.pow 2).mul hj'_cont.neg).intervalIntegrable 0 s)
    have hB0 : prim1 M.j 0 = 0 := intervalIntegral.integral_same
    rw [hB0] at hftc
    unfold metricChi
    have hprim : ∫ t in (0 : ℝ)..s, t * M.j t = prim1 M.j s := rfl
    rw [hprim]
    linarith [show -((0 : ℝ) ^ 2) * M.j 0 + 2 * (0 : ℝ) = 0 by ring]

/-! ### Phase-Torus Trigonometric Helpers (`A12(d)`) -/

private lemma integral_two_pi_shift (f : ℝ → ℝ) (hf : Continuous f)
    (hper : ∀ x, f (x + 2 * Real.pi) = f x) (d : ℝ) :
    ∫ x in (0 : ℝ)..(2 * Real.pi), f (x + d) = ∫ x in (0 : ℝ)..(2 * Real.pi), f x := by
  have hcomp : ∀ s, ∫ x in (0 : ℝ)..(2 * Real.pi), f (x + s) =
      prim0 f (s + 2 * Real.pi) - prim0 f s := by
    intro s
    have hc := integral_comp_add_right f s (a := 0) (b := 2 * Real.pi)
    have ha : (0 : ℝ) + s = s := by ring
    have hb : 2 * Real.pi + s = s + 2 * Real.pi := by ring
    rw [ha, hb] at hc
    have hadj := integral_add_adjacent_intervals
      (hf.intervalIntegrable (μ := volume) 0 s)
      (hf.intervalIntegrable (μ := volume) s (s + 2 * Real.pi))
    unfold prim0; linarith
  have hd : ∀ t, HasDerivAt (fun s => prim0 f (s + 2 * Real.pi) - prim0 f s) 0 t := by
    intro t
    have h1 := (hasDerivAt_prim f hf 0 (t + 2 * Real.pi)).comp t
      ((hasDerivAt_id t).add_const (2 * Real.pi))
    convert h1.sub (hasDerivAt_prim f hf 0 t) using 1
    · funext s; rfl
    · rw [hper t]; ring
  have h0 := eq_of_hasDerivAt_zero hd d
  rw [hcomp d, h0, zero_add]
  have hp0 : prim0 f 0 = 0 := intervalIntegral.integral_same
  rw [hp0, sub_zero]; rfl

private lemma continuous_param_two_pi (Q : ℝ → ℝ → ℝ) (hQ : Continuous (Function.uncurry Q)) :
    Continuous (fun x => ∫ y in (0 : ℝ)..(2 * Real.pi), Q x y) := by
  rw [Metric.continuous_iff]
  intro x₀ ε hε
  let P2 := 2 * Real.pi
  have hP2 : 0 < P2 := by dsimp [P2]; positivity
  have hP21 : 0 < P2 + 1 := by linarith
  let Kset : Set (ℝ × ℝ) := Set.Icc (x₀ - 1) (x₀ + 1) ×ˢ Set.Icc 0 P2
  have huc := (isCompact_Icc.prod isCompact_Icc).uniformContinuousOn_of_continuous
    (hQ.continuousOn : ContinuousOn (Function.uncurry Q) Kset)
  obtain ⟨δ, hδ, hdist⟩ := Metric.uniformContinuousOn_iff.mp huc (ε / (P2 + 1)) (div_pos hε hP21)
  refine ⟨min δ 1, lt_min hδ zero_lt_one, ?_⟩
  intro x hx
  have hx_lt_δ : dist x x₀ < δ := lt_of_lt_of_le hx (min_le_left δ 1)
  have hx_lt_1 : |x - x₀| < 1 := by
    rw [← Real.dist_eq]; exact lt_of_lt_of_le hx (min_le_right δ 1)
  rcases abs_lt.mp hx_lt_1 with ⟨hx_lo, hx_hi⟩
  have hx_mem : x ∈ Set.Icc (x₀ - 1) (x₀ + 1) := ⟨by linarith, by linarith⟩
  have hx0_mem : x₀ ∈ Set.Icc (x₀ - 1) (x₀ + 1) := ⟨by linarith, by linarith⟩
  have hQx_cont : Continuous (fun y => Q x y) := hQ.comp (continuous_const.prodMk continuous_id)
  have hQx0_cont : Continuous (fun y => Q x₀ y) := hQ.comp (continuous_const.prodMk continuous_id)
  have hconst_int : IntervalIntegrable (fun _ : ℝ => ε / (P2 + 1)) volume 0 P2 :=
    continuous_const.intervalIntegrable 0 P2
  have hQdiff_int : IntervalIntegrable (fun y => Q x y - Q x₀ y) volume 0 P2 :=
    (hQx_cont.sub hQx0_cont).intervalIntegrable 0 P2
  have hbound : ∀ y ∈ Set.Icc 0 P2, |Q x y - Q x₀ y| < ε / (P2 + 1) := by
    intro y hy
    have hd_prod : dist (x, y) (x₀, y) < δ := by
      rw [Prod.dist_eq, dist_self, max_eq_left dist_nonneg]; exact hx_lt_δ
    simpa [Function.uncurry, Real.dist_eq] using hdist (x, y) ⟨hx_mem, hy⟩ (x₀, y) ⟨hx0_mem, hy⟩ hd_prod
  have hup : (∫ y in (0 : ℝ)..P2, Q x y) - (∫ y in (0 : ℝ)..P2, Q x₀ y) < P2 * (ε / (P2 + 1)) := by
    have hp : 0 < ∫ y in (0 : ℝ)..P2, (ε / (P2 + 1) - (Q x y - Q x₀ y)) := by
      apply integral_pos hP2
        (show ContinuousOn (fun y => ε / (P2 + 1) - (Q x y - Q x₀ y)) (Set.Icc 0 P2) from
          (continuous_const.sub (hQx_cont.sub hQx0_cont)).continuousOn)
      · intro y hy; linarith [(abs_lt.mp (hbound y ⟨hy.1.le, hy.2⟩)).2]
      · exact ⟨0, ⟨le_rfl, hP2.le⟩, by linarith [(abs_lt.mp (hbound 0 ⟨le_rfl, hP2.le⟩)).2]⟩
    rw [intervalIntegral.integral_sub hconst_int hQdiff_int,
        intervalIntegral.integral_const, smul_eq_mul, sub_zero,
        intervalIntegral.integral_sub (hQx_cont.intervalIntegrable 0 P2)
          (hQx0_cont.intervalIntegrable 0 P2)] at hp
    linarith
  have hlo : -(P2 * (ε / (P2 + 1))) < (∫ y in (0 : ℝ)..P2, Q x y) - (∫ y in (0 : ℝ)..P2, Q x₀ y) := by
    have hp : 0 < ∫ y in (0 : ℝ)..P2, (ε / (P2 + 1) + (Q x y - Q x₀ y)) := by
      apply integral_pos hP2
        (show ContinuousOn (fun y => ε / (P2 + 1) + (Q x y - Q x₀ y)) (Set.Icc 0 P2) from
          (continuous_const.add (hQx_cont.sub hQx0_cont)).continuousOn)
      · intro y hy; linarith [(abs_lt.mp (hbound y ⟨hy.1.le, hy.2⟩)).1]
      · exact ⟨0, ⟨le_rfl, hP2.le⟩, by linarith [(abs_lt.mp (hbound 0 ⟨le_rfl, hP2.le⟩)).1]⟩
    rw [intervalIntegral.integral_add hconst_int hQdiff_int,
        intervalIntegral.integral_const, smul_eq_mul, sub_zero,
        intervalIntegral.integral_sub (hQx_cont.intervalIntegrable 0 P2)
          (hQx0_cont.intervalIntegrable 0 P2)] at hp
    linarith
  have hfrac_lt : P2 * (ε / (P2 + 1)) < ε := by
    have h1 : P2 * ε < ε * (P2 + 1) := by nlinarith
    exact (mul_div_assoc' P2 ε (P2 + 1)).symm ▸ ((div_lt_iff₀ hP21).mpr h1)
  rw [Real.dist_eq, abs_lt]
  dsimp [P2] at hup hlo hfrac_lt
  exact ⟨by linarith, by linarith⟩

private lemma trig_moments_two_pi :
    (∫ φ in (0 : ℝ)..(2 * Real.pi), Real.cos φ = 0) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), Real.sin φ = 0) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 2 = Real.pi) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin φ) ^ 2 = Real.pi) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), Real.cos φ * Real.sin φ = 0) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 3 = 0) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin φ) ^ 3 = 0) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 2 * Real.sin φ = 0) ∧
    (∫ φ in (0 : ℝ)..(2 * Real.pi), Real.cos φ * (Real.sin φ) ^ 2 = 0) := by
  have hc1 : ∫ φ in (0 : ℝ)..(2 * Real.pi), Real.cos φ = 0 := by
    rw [integral_eq_sub_of_hasDerivAt (fun x _ => Real.hasDerivAt_sin x)
      (Real.continuous_cos.intervalIntegrable 0 (2 * Real.pi))]
    simp [Real.sin_two_pi]
  have hs1 : ∫ φ in (0 : ℝ)..(2 * Real.pi), Real.sin φ = 0 := by
    have hd : ∀ x ∈ Set.uIcc (0 : ℝ) (2 * Real.pi), HasDerivAt (fun u => -Real.cos u) (Real.sin x) x := by
      intro x _; convert (Real.hasDerivAt_cos x).neg using 1; ring
    rw [integral_eq_sub_of_hasDerivAt hd (Real.continuous_sin.intervalIntegrable 0 (2 * Real.pi))]
    simp [Real.cos_two_pi]
  have hc2 : ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 2 = Real.pi := by
    have hd : ∀ x ∈ Set.uIcc (0 : ℝ) (2 * Real.pi),
        HasDerivAt (fun u => u / 2 + Real.sin (2 * u) / 4) ((Real.cos x) ^ 2) x := by
      intro x _
      have h2u : HasDerivAt (fun u => 2 * u) 2 x := by
        have h0 : HasDerivAt (fun u => 2 * u) (2 * 1) x := (hasDerivAt_id x).const_mul (2 : ℝ)
        convert h0 using 1; ring
      have hs2 : HasDerivAt (fun u => Real.sin (2 * u)) (Real.cos (2 * x) * 2) x :=
        (Real.hasDerivAt_sin (2 * x)).comp x h2u
      have hsum : HasDerivAt (fun u => u / 2 + Real.sin (2 * u) / 4)
          (1 / 2 + (Real.cos (2 * x) * 2) / 4) x :=
        ((hasDerivAt_id x).div_const 2).add (hs2.div_const 4)
      convert hsum using 1
      rw [Real.cos_two_mul]; ring
    rw [integral_eq_sub_of_hasDerivAt hd ((Real.continuous_cos.pow 2).intervalIntegrable 0 (2 * Real.pi))]
    have hs4 : Real.sin (2 * (2 * Real.pi)) = 0 := by
      rw [show 2 * (2 * Real.pi) = 2 * Real.pi + 2 * Real.pi by ring, Real.sin_add_two_pi, Real.sin_two_pi]
    rw [hs4]; simp
  have hs2 : ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin φ) ^ 2 = Real.pi := by
    have hfn : (fun φ => (Real.sin φ) ^ 2) = fun φ => 1 - (Real.cos φ) ^ 2 := by
      funext φ; linarith [Real.sin_sq_add_cos_sq φ]
    have hi1 : IntervalIntegrable (fun _ : ℝ => (1 : ℝ)) volume 0 (2 * Real.pi) :=
      continuous_const.intervalIntegrable 0 (2 * Real.pi)
    have hi2 : IntervalIntegrable (fun φ => (Real.cos φ) ^ 2) volume 0 (2 * Real.pi) :=
      (Real.continuous_cos.pow 2).intervalIntegrable 0 (2 * Real.pi)
    rw [hfn, intervalIntegral.integral_sub hi1 hi2,
      intervalIntegral.integral_const, smul_eq_mul, hc2]
    ring
  have hcs : ∫ φ in (0 : ℝ)..(2 * Real.pi), Real.cos φ * Real.sin φ = 0 := by
    have hd : ∀ x ∈ Set.uIcc (0 : ℝ) (2 * Real.pi),
        HasDerivAt (fun u => (Real.sin u) ^ 2 / 2) (Real.cos x * Real.sin x) x := by
      intro x _
      convert ((Real.hasDerivAt_sin x).pow 2).div_const 2 using 1; ring
    rw [integral_eq_sub_of_hasDerivAt hd
      ((Real.continuous_cos.mul Real.continuous_sin).intervalIntegrable 0 (2 * Real.pi))]
    simp [Real.sin_two_pi]
  have hc2s : ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 2 * Real.sin φ = 0 := by
    have hd : ∀ x ∈ Set.uIcc (0 : ℝ) (2 * Real.pi),
        HasDerivAt (fun u => -(Real.cos u) ^ 3 / 3) ((Real.cos x) ^ 2 * Real.sin x) x := by
      intro x _
      convert (((Real.hasDerivAt_cos x).pow 3).neg).div_const 3 using 1; ring
    rw [integral_eq_sub_of_hasDerivAt hd
      (((Real.continuous_cos.pow 2).mul Real.continuous_sin).intervalIntegrable 0 (2 * Real.pi))]
    simp [Real.cos_two_pi]
  have hcs2 : ∫ φ in (0 : ℝ)..(2 * Real.pi), Real.cos φ * (Real.sin φ) ^ 2 = 0 := by
    have hd : ∀ x ∈ Set.uIcc (0 : ℝ) (2 * Real.pi),
        HasDerivAt (fun u => (Real.sin u) ^ 3 / 3) (Real.cos x * (Real.sin x) ^ 2) x := by
      intro x _
      convert ((Real.hasDerivAt_sin x).pow 3).div_const 3 using 1; ring
    rw [integral_eq_sub_of_hasDerivAt hd
      ((Real.continuous_cos.mul (Real.continuous_sin.pow 2)).intervalIntegrable 0 (2 * Real.pi))]
    simp [Real.sin_two_pi]
  have hc3 : ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 3 = 0 := by
    have hfn : (fun φ => (Real.cos φ) ^ 3) = fun φ => Real.cos φ - Real.cos φ * (Real.sin φ) ^ 2 := by
      funext φ; nlinarith [Real.sin_sq_add_cos_sq φ, congrArg (fun s => Real.cos φ * s) (Real.sin_sq_add_cos_sq φ)]
    have hi2 : IntervalIntegrable (fun φ => Real.cos φ * (Real.sin φ) ^ 2) volume 0 (2 * Real.pi) :=
      (Real.continuous_cos.mul (Real.continuous_sin.pow 2)).intervalIntegrable 0 (2 * Real.pi)
    rw [hfn, intervalIntegral.integral_sub (Real.continuous_cos.intervalIntegrable 0 (2 * Real.pi)) hi2,
      hc1, hcs2, sub_zero]
  have hs3 : ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin φ) ^ 3 = 0 := by
    have hfn : (fun φ => (Real.sin φ) ^ 3) = fun φ => Real.sin φ - (Real.cos φ) ^ 2 * Real.sin φ := by
      funext φ; nlinarith [Real.sin_sq_add_cos_sq φ, congrArg (fun s => Real.sin φ * s) (Real.sin_sq_add_cos_sq φ)]
    have hi2 : IntervalIntegrable (fun φ => (Real.cos φ) ^ 2 * Real.sin φ) volume 0 (2 * Real.pi) :=
      ((Real.continuous_cos.pow 2).mul Real.continuous_sin).intervalIntegrable 0 (2 * Real.pi)
    rw [hfn, intervalIntegral.integral_sub (Real.continuous_sin.intervalIntegrable 0 (2 * Real.pi)) hi2,
      hs1, hc2s, sub_zero]
  exact ⟨hc1, hs1, hc2, hs2, hcs, hc3, hs3, hc2s, hcs2⟩

private lemma int_cube_harmonic (A B1 B2 : ℝ) :
    ∫ φ in (0 : ℝ)..(2 * Real.pi), (A + B1 * Real.cos φ + B2 * Real.sin φ) ^ 3 =
      2 * Real.pi * A ^ 3 + 3 * Real.pi * A * (B1 ^ 2 + B2 ^ 2) := by
  rcases trig_moments_two_pi with ⟨hc1, hs1, hc2, hs2, hcs, hc3, hs3, hc2s, hcs2⟩
  let P2 := 2 * Real.pi
  have hlin : ∀ (c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 : ℝ),
      ∫ φ in (0 : ℝ)..P2,
        (((c0 + c1 * Real.cos φ) + (c2 * Real.sin φ + c3 * (Real.cos φ) ^ 2)) +
         ((c4 * (Real.sin φ) ^ 2 + c5 * (Real.cos φ * Real.sin φ)) +
          ((c6 * (Real.cos φ) ^ 3 + c7 * (Real.sin φ) ^ 3) +
           (c8 * ((Real.cos φ) ^ 2 * Real.sin φ) + c9 * (Real.cos φ * (Real.sin φ) ^ 2))))) =
      c0 * P2 + c3 * Real.pi + c4 * Real.pi := by
    intro c0 c1 c2 c3 c4 c5 c6 c7 c8 c9
    have hi0 : IntervalIntegrable (fun _ : ℝ => c0) volume 0 P2 := continuous_const.intervalIntegrable 0 P2
    have hi1 : IntervalIntegrable (fun φ => c1 * Real.cos φ) volume 0 P2 :=
      (continuous_const.mul Real.continuous_cos).intervalIntegrable 0 P2
    have hi2 : IntervalIntegrable (fun φ => c2 * Real.sin φ) volume 0 P2 :=
      (continuous_const.mul Real.continuous_sin).intervalIntegrable 0 P2
    have hi3 : IntervalIntegrable (fun φ => c3 * (Real.cos φ) ^ 2) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_cos.pow 2)).intervalIntegrable 0 P2
    have hi4 : IntervalIntegrable (fun φ => c4 * (Real.sin φ) ^ 2) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_sin.pow 2)).intervalIntegrable 0 P2
    have hi5 : IntervalIntegrable (fun φ => c5 * (Real.cos φ * Real.sin φ)) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_cos.mul Real.continuous_sin)).intervalIntegrable 0 P2
    have hi6 : IntervalIntegrable (fun φ => c6 * (Real.cos φ) ^ 3) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_cos.pow 3)).intervalIntegrable 0 P2
    have hi7 : IntervalIntegrable (fun φ => c7 * (Real.sin φ) ^ 3) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_sin.pow 3)).intervalIntegrable 0 P2
    have hi8 : IntervalIntegrable (fun φ => c8 * ((Real.cos φ) ^ 2 * Real.sin φ)) volume 0 P2 :=
      (continuous_const.mul ((Real.continuous_cos.pow 2).mul Real.continuous_sin)).intervalIntegrable 0 P2
    have hi9 : IntervalIntegrable (fun φ => c9 * (Real.cos φ * (Real.sin φ) ^ 2)) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_cos.mul (Real.continuous_sin.pow 2))).intervalIntegrable 0 P2
    rw [intervalIntegral.integral_add ((hi0.add hi1).add (hi2.add hi3))
          ((hi4.add hi5).add ((hi6.add hi7).add (hi8.add hi9))),
        intervalIntegral.integral_add (hi0.add hi1) (hi2.add hi3),
        intervalIntegral.integral_add hi0 hi1,
        intervalIntegral.integral_add hi2 hi3,
        intervalIntegral.integral_add (hi4.add hi5) ((hi6.add hi7).add (hi8.add hi9)),
        intervalIntegral.integral_add hi4 hi5,
        intervalIntegral.integral_add (hi6.add hi7) (hi8.add hi9),
        intervalIntegral.integral_add hi6 hi7,
        intervalIntegral.integral_add hi8 hi9]
    simp only [intervalIntegral.integral_const, smul_eq_mul, sub_zero, intervalIntegral.integral_const_mul]
    dsimp [P2] at hc1 hs1 hc2 hs2 hcs hc3 hs3 hc2s hcs2 ⊢
    rw [hc1, hs1, hc2, hs2, hcs, hc3, hs3, hc2s, hcs2]
    ring
  have hexp : (fun φ => (A + B1 * Real.cos φ + B2 * Real.sin φ) ^ 3) =
      fun φ =>
        (((A ^ 3 + (3 * A ^ 2 * B1) * Real.cos φ) +
          ((3 * A ^ 2 * B2) * Real.sin φ + (3 * A * B1 ^ 2) * (Real.cos φ) ^ 2)) +
         (((3 * A * B2 ^ 2) * (Real.sin φ) ^ 2 + (6 * A * B1 * B2) * (Real.cos φ * Real.sin φ)) +
          (((B1 ^ 3) * (Real.cos φ) ^ 3 + (B2 ^ 3) * (Real.sin φ) ^ 3) +
           ((3 * B1 ^ 2 * B2) * ((Real.cos φ) ^ 2 * Real.sin φ) +
            (3 * B1 * B2 ^ 2) * (Real.cos φ * (Real.sin φ) ^ 2))))) := by
    funext φ; ring
  rw [hexp, hlin]
  dsimp [P2]; ring

private lemma int3_prod (f0 f1 f2 : ℝ → ℂ) :
    ∫ φ₀ in (0 : ℝ)..(2 * Real.pi),
      ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
        ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f0 φ₀ * f1 φ₁ * f2 φ₂ =
      (∫ φ₀ in (0 : ℝ)..(2 * Real.pi), f0 φ₀) *
      (∫ φ₁ in (0 : ℝ)..(2 * Real.pi), f1 φ₁) *
      (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂) := by
  have h1 : ∀ φ₀ φ₁, (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f0 φ₀ * f1 φ₁ * f2 φ₂) =
      (f0 φ₀ * f1 φ₁) * (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂) := fun φ₀ φ₁ =>
    intervalIntegral.integral_const_mul _ _
  have h2 : ∀ φ₀, (∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
        (f0 φ₀ * f1 φ₁) * (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂)) =
      f0 φ₀ * ((∫ φ₁ in (0 : ℝ)..(2 * Real.pi), f1 φ₁) *
        (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂)) := by
    intro φ₀
    have hfn : (fun φ₁ => (f0 φ₀ * f1 φ₁) * (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂)) =
        fun φ₁ => f0 φ₀ * (f1 φ₁ * (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂)) := by
      funext φ₁; ring
    rw [hfn, intervalIntegral.integral_const_mul, intervalIntegral.integral_mul_const]
  simp_rw [h1, h2, intervalIntegral.integral_mul_const, mul_assoc]

private def IsGood3 (F : (Fin 3 → ℝ) → ℂ) : Prop :=
  (∀ φ₀ φ₁, Continuous (fun φ₂ => F ![φ₀, φ₁, φ₂])) ∧
  (∀ φ₀, Continuous (fun φ₁ => ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), F ![φ₀, φ₁, φ₂])) ∧
  Continuous (fun φ₀ => ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
    ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), F ![φ₀, φ₁, φ₂])

private def prod3 (f0 f1 f2 : ℝ → ℂ) (φ : Fin 3 → ℝ) : ℂ :=
  f0 (φ 0) * f1 (φ 1) * f2 (φ 2)

private lemma good_avg_prod3 (f0 f1 f2 : ℝ → ℂ)
    (hf0 : Continuous f0) (hf1 : Continuous f1) (hf2 : Continuous f2) :
    IsGood3 (prod3 f0 f1 f2) ∧
    torus3AvgC (prod3 f0 f1 f2) =
      ((1 / (2 * Real.pi) ^ 3 : ℝ) : ℂ) *
        ((∫ x in (0 : ℝ)..(2 * Real.pi), f0 x) *
         (∫ x in (0 : ℝ)..(2 * Real.pi), f1 x) *
         (∫ x in (0 : ℝ)..(2 * Real.pi), f2 x)) := by
  have hev : ∀ φ₀ φ₁ φ₂, prod3 f0 f1 f2 ![φ₀, φ₁, φ₂] = f0 φ₀ * f1 φ₁ * f2 φ₂ :=
    fun _ _ _ => rfl
  refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
  · intro φ₀ φ₁
    simp only [hev]
    exact (continuous_const : Continuous fun _ : ℝ => f0 φ₀ * f1 φ₁).mul hf2
  · intro φ₀
    simp only [hev]
    have hfn : (fun φ₁ => ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f0 φ₀ * f1 φ₁ * f2 φ₂) =
        fun φ₁ => (f0 φ₀ * f1 φ₁) * (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂) :=
      funext fun φ₁ => intervalIntegral.integral_const_mul _ _
    rw [hfn]
    exact ((continuous_const : Continuous fun _ : ℝ => f0 φ₀).mul hf1).mul continuous_const
  · simp only [hev]
    have hfn : (fun φ₀ => ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
          ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f0 φ₀ * f1 φ₁ * f2 φ₂) =
        fun φ₀ => f0 φ₀ * ((∫ φ₁ in (0 : ℝ)..(2 * Real.pi), f1 φ₁) *
          (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂)) := by
      funext φ₀
      have h1 : (fun φ₁ => ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f0 φ₀ * f1 φ₁ * f2 φ₂) =
          fun φ₁ => f0 φ₀ * (f1 φ₁ * (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), f2 φ₂)) := by
        funext φ₁; rw [intervalIntegral.integral_const_mul]; ring
      rw [h1, intervalIntegral.integral_const_mul, intervalIntegral.integral_mul_const]
    rw [hfn]
    exact hf0.mul continuous_const
  · unfold torus3AvgC
    simp only [hev]
    rw [int3_prod]

private lemma isGood3_add {F G : (Fin 3 → ℝ) → ℂ} (hF : IsGood3 F) (hG : IsGood3 G) :
    IsGood3 (fun φ => F φ + G φ) ∧
    torus3AvgC (fun φ => F φ + G φ) = torus3AvgC F + torus3AvgC G := by
  have h1 : ∀ φ₀ φ₁, (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), (F ![φ₀, φ₁, φ₂] + G ![φ₀, φ₁, φ₂])) =
      (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), F ![φ₀, φ₁, φ₂]) +
      (∫ φ₂ in (0 : ℝ)..(2 * Real.pi), G ![φ₀, φ₁, φ₂]) :=
    fun φ₀ φ₁ => intervalIntegral.integral_add
      ((hF.1 φ₀ φ₁).intervalIntegrable 0 (2 * Real.pi))
      ((hG.1 φ₀ φ₁).intervalIntegrable 0 (2 * Real.pi))
  have h2 : ∀ φ₀, (∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
        ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), (F ![φ₀, φ₁, φ₂] + G ![φ₀, φ₁, φ₂])) =
      (∫ φ₁ in (0 : ℝ)..(2 * Real.pi), ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), F ![φ₀, φ₁, φ₂]) +
      (∫ φ₁ in (0 : ℝ)..(2 * Real.pi), ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), G ![φ₀, φ₁, φ₂]) := by
    intro φ₀
    rw [funext (h1 φ₀)]
    exact intervalIntegral.integral_add
      ((hF.2.1 φ₀).intervalIntegrable 0 (2 * Real.pi))
      ((hG.2.1 φ₀).intervalIntegrable 0 (2 * Real.pi))
  have h3 : (∫ φ₀ in (0 : ℝ)..(2 * Real.pi), ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
        ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), (F ![φ₀, φ₁, φ₂] + G ![φ₀, φ₁, φ₂])) =
      (∫ φ₀ in (0 : ℝ)..(2 * Real.pi), ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
        ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), F ![φ₀, φ₁, φ₂]) +
      (∫ φ₀ in (0 : ℝ)..(2 * Real.pi), ∫ φ₁ in (0 : ℝ)..(2 * Real.pi),
        ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), G ![φ₀, φ₁, φ₂]) := by
    rw [funext h2]
    exact intervalIntegral.integral_add
      (hF.2.2.intervalIntegrable 0 (2 * Real.pi))
      (hG.2.2.intervalIntegrable 0 (2 * Real.pi))
  refine ⟨⟨fun φ₀ φ₁ => (hF.1 φ₀ φ₁).add (hG.1 φ₀ φ₁),
    fun φ₀ => by rw [funext (h1 φ₀)]; exact (hF.2.1 φ₀).add (hG.2.1 φ₀),
    by rw [funext h2]; exact hF.2.2.add hG.2.2⟩, ?_⟩
  unfold torus3AvgC
  rw [h3, mul_add]

private lemma isGood3_sum8 {F1 F2 F3 F4 F5 F6 F7 F8 : (Fin 3 → ℝ) → ℂ}
    (h1 : IsGood3 F1) (h2 : IsGood3 F2) (h3 : IsGood3 F3) (h4 : IsGood3 F4)
    (h5 : IsGood3 F5) (h6 : IsGood3 F6) (h7 : IsGood3 F7) (h8 : IsGood3 F8) :
    IsGood3 (fun φ => ((F1 φ + F2 φ) + (F3 φ + F4 φ)) + ((F5 φ + F6 φ) + (F7 φ + F8 φ))) ∧
    torus3AvgC (fun φ => ((F1 φ + F2 φ) + (F3 φ + F4 φ)) + ((F5 φ + F6 φ) + (F7 φ + F8 φ))) =
      ((torus3AvgC F1 + torus3AvgC F2) + (torus3AvgC F3 + torus3AvgC F4)) +
      ((torus3AvgC F5 + torus3AvgC F6) + (torus3AvgC F7 + torus3AvgC F8)) := by
  rcases isGood3_add h1 h2 with ⟨g12, a12⟩
  rcases isGood3_add h3 h4 with ⟨g34, a34⟩
  rcases isGood3_add g12 g34 with ⟨g14, a14⟩
  rcases isGood3_add h5 h6 with ⟨g56, a56⟩
  rcases isGood3_add h7 h8 with ⟨g78, a78⟩
  rcases isGood3_add g56 g78 with ⟨g58, a58⟩
  rcases isGood3_add g14 g58 with ⟨g18, a18⟩
  refine ⟨g18, ?_⟩
  rw [a18, a14, a12, a34, a58, a56, a78]

private def ampNeg (r x : ℝ) : ℂ :=
  ((r * Real.cos x : ℝ) : ℂ) - ((r * Real.sin x : ℝ) : ℂ) * Complex.I

private def ampPos (r x : ℝ) : ℂ :=
  ((r * Real.cos x : ℝ) : ℂ) + ((r * Real.sin x : ℝ) : ℂ) * Complex.I

private lemma initShiftedAmp_eq (ρ φ : Fin 3 → ℝ) (m : Fin 3) :
    initShiftedAmp ρ φ m = ampNeg (ρ m) (φ m) ∧
    star (initShiftedAmp ρ φ m) = ampPos (ρ m) (φ m) := by
  have hexp : Complex.exp (-Complex.I * (φ m : ℂ)) =
      ((Real.cos (φ m) : ℝ) : ℂ) - ((Real.sin (φ m) : ℝ) : ℂ) * Complex.I := by
    have h1 : -Complex.I * (φ m : ℂ) = ((-(φ m) : ℝ) : ℂ) * Complex.I := by push_cast; ring
    rw [h1, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin, Real.cos_neg, Real.sin_neg]
    push_cast; ring
  have hinit : initShiftedAmp ρ φ m = ampNeg (ρ m) (φ m) := by
    unfold initShiftedAmp ampNeg
    rw [hexp]; push_cast; ring
  refine ⟨hinit, ?_⟩
  rw [hinit]
  unfold ampNeg ampPos
  apply Complex.ext <;> simp

private lemma amp_moments (r : ℝ) :
    (∫ x in (0 : ℝ)..(2 * Real.pi), ampNeg r x = 0) ∧
    (∫ x in (0 : ℝ)..(2 * Real.pi), ampPos r x = 0) ∧
    (∫ x in (0 : ℝ)..(2 * Real.pi), ((Real.cos x : ℝ) : ℂ) * ampNeg r x = ((Real.pi * r : ℝ) : ℂ)) ∧
    (∫ x in (0 : ℝ)..(2 * Real.pi), ((Real.cos x : ℝ) : ℂ) * ampPos r x = ((Real.pi * r : ℝ) : ℂ)) ∧
    (∫ _ in (0 : ℝ)..(2 * Real.pi), (1 : ℂ) = ((2 * Real.pi : ℝ) : ℂ)) := by
  rcases trig_moments_two_pi with ⟨hc1, hs1, hc2, _, hcs, _, _, _, _⟩
  have hint_c : ∀ f g : ℝ → ℝ, Continuous f → Continuous g →
      ∫ x in (0 : ℝ)..(2 * Real.pi), (((f x : ℝ) : ℂ) + ((g x : ℝ) : ℂ) * Complex.I) =
      (((∫ x in (0 : ℝ)..(2 * Real.pi), f x) : ℝ) : ℂ) +
        (((∫ x in (0 : ℝ)..(2 * Real.pi), g x) : ℝ) : ℂ) * Complex.I := by
    intro f g hf hg
    have hfC : IntervalIntegrable (fun x => ((f x : ℝ) : ℂ)) volume 0 (2 * Real.pi) :=
      (Complex.continuous_ofReal.comp hf).intervalIntegrable 0 (2 * Real.pi)
    have hgC : IntervalIntegrable (fun x => ((g x : ℝ) : ℂ) * Complex.I) volume 0 (2 * Real.pi) :=
      ((Complex.continuous_ofReal.comp hg).mul continuous_const).intervalIntegrable 0 (2 * Real.pi)
    rw [intervalIntegral.integral_add hfC hgC,
      intervalIntegral.integral_mul_const, intervalIntegral.integral_ofReal, intervalIntegral.integral_ofReal]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have hfn : (fun x => ampNeg r x) =
        fun x => (((r * Real.cos x : ℝ) : ℂ) + ((-(r * Real.sin x) : ℝ) : ℂ) * Complex.I) := by
      funext x; unfold ampNeg; push_cast; ring
    rw [hfn, hint_c (fun x => r * Real.cos x) (fun x => -(r * Real.sin x))
          (continuous_const.mul Real.continuous_cos) (continuous_const.mul Real.continuous_sin).neg,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_neg, intervalIntegral.integral_const_mul]
    rw [hc1, hs1]; simp
  · rw [show (fun x => ampPos r x) =
          fun x => (((r * Real.cos x : ℝ) : ℂ) + ((r * Real.sin x : ℝ) : ℂ) * Complex.I) from rfl,
        hint_c (fun x => r * Real.cos x) (fun x => r * Real.sin x)
          (continuous_const.mul Real.continuous_cos) (continuous_const.mul Real.continuous_sin),
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
    rw [hc1, hs1]; simp
  · have hfn : (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg r x) =
        fun x => (((r * (Real.cos x) ^ 2 : ℝ) : ℂ) +
          ((-(r * (Real.cos x * Real.sin x)) : ℝ) : ℂ) * Complex.I) := by
      funext x; unfold ampNeg; push_cast; ring
    rw [hfn, hint_c (fun x => r * (Real.cos x) ^ 2) (fun x => -(r * (Real.cos x * Real.sin x)))
          (continuous_const.mul (Real.continuous_cos.pow 2))
          (continuous_const.mul (Real.continuous_cos.mul Real.continuous_sin)).neg,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_neg, intervalIntegral.integral_const_mul]
    rw [hc2, hcs]; push_cast; ring
  · have hfn : (fun x => ((Real.cos x : ℝ) : ℂ) * ampPos r x) =
        fun x => (((r * (Real.cos x) ^ 2 : ℝ) : ℂ) +
          ((r * (Real.cos x * Real.sin x) : ℝ) : ℂ) * Complex.I) := by
      funext x; unfold ampPos; push_cast; ring
    rw [hfn, hint_c (fun x => r * (Real.cos x) ^ 2) (fun x => r * (Real.cos x * Real.sin x))
          (continuous_const.mul (Real.continuous_cos.pow 2))
          (continuous_const.mul (Real.continuous_cos.mul Real.continuous_sin)),
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
    rw [hc2, hcs]; push_cast; ring
  · rw [intervalIntegral.integral_const]; simp

private lemma congr_good_avg {F G : (Fin 3 → ℝ) → ℂ} (hFG : ∀ φ, F φ = G φ) (hG : IsGood3 G) :
    IsGood3 F ∧ torus3AvgC F = torus3AvgC G := by
  have h : F = G := funext hFG
  rw [h]; exact ⟨hG, rfl⟩

private lemma star_slot2_aux (R J : ℝ) (r x : ℝ) (C : ℂ) :
    star ((R : ℂ) + Complex.I * ampNeg r x * (J : ℂ) + C) =
      (R : ℂ) - Complex.I * ampPos r x * (J : ℂ) + star C := by
  unfold ampNeg ampPos
  apply Complex.ext <;> simp

/-- Evaluates each of the three slots of `connectedTripleDeriv` for a general radiated + linear-jitter + shift tangent. -/
private lemma eval_triple_slots (q0 q1 q2 : ℝ) (r ρ : Fin 3 → ℝ)
    (jF : Fin 3 → Fin 3 → ℝ → ℝ) (hjF : ∀ m k, Continuous (jF m k))
    (cShift : Fin 3 → ℂ) :
    let dTan := fun (q : ℝ) (m : Fin 3) (φ : Fin 3 → ℝ) =>
      ((q * (r 0 * Real.cos (φ 0) + r 1 * Real.cos (φ 1) + r 2 * Real.cos (φ 2)) ^ 2 : ℝ) : ℂ) +
      Complex.I * ampNeg (ρ m) (φ m) *
        ((jF m 0 (φ 0) + jF m 1 (φ 1) + jF m 2 (φ 2) : ℝ) : ℂ) + cShift m
    torus3AvgC (fun φ => dTan q0 0 φ * ampNeg (ρ 1) (φ 1) * ampPos (ρ 2) (φ 2) +
        ampNeg (ρ 0) (φ 0) * dTan q1 1 φ * ampPos (ρ 2) (φ 2) +
        ampNeg (ρ 0) (φ 0) * ampNeg (ρ 1) (φ 1) * star (dTan q2 2 φ)) =
      (((q0 * r 1 * r 2 * ρ 1 * ρ 2 / 2 +
         q1 * r 0 * r 2 * ρ 0 * ρ 2 / 2 +
         q2 * r 0 * r 1 * ρ 0 * ρ 1 / 2 : ℝ)) : ℂ) := by
  intro dTan
  have hpi0 : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  have hpiC : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hpi0
  have hcA_neg : ∀ r0, Continuous (ampNeg r0) := fun r0 =>
    (Complex.continuous_ofReal.comp (continuous_const.mul Real.continuous_cos)).sub
      ((Complex.continuous_ofReal.comp (continuous_const.mul Real.continuous_sin)).mul continuous_const)
  have hcA_pos : ∀ r0, Continuous (ampPos r0) := fun r0 =>
    (Complex.continuous_ofReal.comp (continuous_const.mul Real.continuous_cos)).add
      ((Complex.continuous_ofReal.comp (continuous_const.mul Real.continuous_sin)).mul continuous_const)
  have hc_cos : Continuous (fun x : ℝ => ((Real.cos x : ℝ) : ℂ)) :=
    Complex.continuous_ofReal.comp Real.continuous_cos
  have hc_cos2 : Continuous (fun x : ℝ => (((Real.cos x) ^ 2 : ℝ) : ℂ)) :=
    Complex.continuous_ofReal.comp (Real.continuous_cos.pow 2)
  have hc_j : ∀ m k, Continuous (fun x : ℝ => ((jF m k x : ℝ) : ℂ)) :=
    fun m k => Complex.continuous_ofReal.comp (hjF m k)
  -- Evaluate Slot 0 (8 explicit prod3 terms)
  have hslot0 : IsGood3 (fun φ => dTan q0 0 φ * ampNeg (ρ 1) (φ 1) * ampPos (ρ 2) (φ 2)) ∧
      torus3AvgC (fun φ => dTan q0 0 φ * ampNeg (ρ 1) (φ 1) * ampPos (ρ 2) (φ 2)) =
      (((q0 * r 1 * r 2 * ρ 1 * ρ 2 / 2 : ℝ)) : ℂ) := by
    rcases amp_moments (ρ 1) with ⟨hA1_0, _, hA1_c, _, hone⟩
    rcases amp_moments (ρ 2) with ⟨_, hA2_0, _, hA2_c, _⟩
    have s1 := good_avg_prod3
      (fun x => ((q0 * (r 0) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) +
        Complex.I * ampNeg (ρ 0) x * ((jF 0 0 x : ℝ) : ℂ) + cShift 0)
      (ampNeg (ρ 1)) (ampPos (ρ 2))
      (((continuous_const.mul hc_cos2).add ((continuous_const.mul (hcA_neg _)).mul (hc_j 0 0))).add continuous_const)
      (hcA_neg _) (hcA_pos _)
    have s2 := good_avg_prod3 (fun _ => 1)
      (fun x => ((q0 * (r 1) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) * ampNeg (ρ 1) x)
      (ampPos (ρ 2))
      continuous_const ((continuous_const.mul hc_cos2).mul (hcA_neg _)) (hcA_pos _)
    have s3 := good_avg_prod3 (fun _ => 1) (ampNeg (ρ 1))
      (fun x => ((q0 * (r 2) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) * ampPos (ρ 2) x)
      continuous_const (hcA_neg _) ((continuous_const.mul hc_cos2).mul (hcA_pos _))
    have s4 := good_avg_prod3
      (fun x => ((2 * q0 * r 0 * r 1 : ℝ) : ℂ) * ((Real.cos x : ℝ) : ℂ))
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 1) x) (ampPos (ρ 2))
      (continuous_const.mul hc_cos) (hc_cos.mul (hcA_neg _)) (hcA_pos _)
    have s5 := good_avg_prod3
      (fun x => ((2 * q0 * r 0 * r 2 : ℝ) : ℂ) * ((Real.cos x : ℝ) : ℂ))
      (ampNeg (ρ 1)) (fun x => ((Real.cos x : ℝ) : ℂ) * ampPos (ρ 2) x)
      (continuous_const.mul hc_cos) (hcA_neg _) (hc_cos.mul (hcA_pos _))
    have s6 := good_avg_prod3
      (fun _ => ((2 * q0 * r 1 * r 2 : ℝ) : ℂ) * (1 : ℂ))
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 1) x)
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampPos (ρ 2) x)
      continuous_const (hc_cos.mul (hcA_neg _)) (hc_cos.mul (hcA_pos _))
    have s7 := good_avg_prod3
      (fun x => Complex.I * ampNeg (ρ 0) x)
      (fun x => ((jF 0 1 x : ℝ) : ℂ) * ampNeg (ρ 1) x) (ampPos (ρ 2))
      (continuous_const.mul (hcA_neg _)) ((hc_j 0 1).mul (hcA_neg _)) (hcA_pos _)
    have s8 := good_avg_prod3
      (fun x => Complex.I * ampNeg (ρ 0) x)
      (ampNeg (ρ 1)) (fun x => ((jF 0 2 x : ℝ) : ℂ) * ampPos (ρ 2) x)
      (continuous_const.mul (hcA_neg _)) (hcA_neg _) ((hc_j 0 2).mul (hcA_pos _))
    rcases isGood3_sum8 s1.1 s2.1 s3.1 s4.1 s5.1 s6.1 s7.1 s8.1 with ⟨hgood, havg⟩
    rcases congr_good_avg (F := fun φ => dTan q0 0 φ * ampNeg (ρ 1) (φ 1) * ampPos (ρ 2) (φ 2))
      (fun φ => by dsimp only [dTan, prod3]; simp only [Complex.ofReal_add, Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat]; ring)
      hgood with ⟨hFgood, hFavg⟩
    refine ⟨hFgood, ?_⟩
    rw [hFavg, havg, s1.2, s2.2, s3.2, s4.2, s5.2, s6.2, s7.2, s8.2]
    simp only [intervalIntegral.integral_const_mul, hone, hA1_0, hA2_0, hA1_c, hA2_c]
    push_cast; field_simp [hpiC]; ring
  -- Evaluate Slot 1 (8 explicit prod3 terms)
  have hslot1 : IsGood3 (fun φ => ampNeg (ρ 0) (φ 0) * dTan q1 1 φ * ampPos (ρ 2) (φ 2)) ∧
      torus3AvgC (fun φ => ampNeg (ρ 0) (φ 0) * dTan q1 1 φ * ampPos (ρ 2) (φ 2)) =
      (((q1 * r 0 * r 2 * ρ 0 * ρ 2 / 2 : ℝ)) : ℂ) := by
    rcases amp_moments (ρ 0) with ⟨hA0_0, _, hA0_c, _, _⟩
    rcases amp_moments (ρ 2) with ⟨_, hA2_0, _, hA2_c, hone⟩
    have s1 := good_avg_prod3
      (fun x => ((q1 * (r 0) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) * ampNeg (ρ 0) x)
      (fun _ => 1) (ampPos (ρ 2))
      ((continuous_const.mul hc_cos2).mul (hcA_neg _)) continuous_const (hcA_pos _)
    have s2 := good_avg_prod3 (ampNeg (ρ 0))
      (fun x => ((q1 * (r 1) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) +
        Complex.I * ampNeg (ρ 1) x * ((jF 1 1 x : ℝ) : ℂ) + cShift 1)
      (ampPos (ρ 2))
      (hcA_neg _)
      (((continuous_const.mul hc_cos2).add ((continuous_const.mul (hcA_neg _)).mul (hc_j 1 1))).add continuous_const)
      (hcA_pos _)
    have s3 := good_avg_prod3 (ampNeg (ρ 0)) (fun _ => 1)
      (fun x => ((q1 * (r 2) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) * ampPos (ρ 2) x)
      (hcA_neg _) continuous_const ((continuous_const.mul hc_cos2).mul (hcA_pos _))
    have s4 := good_avg_prod3
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 0) x)
      (fun x => ((2 * q1 * r 0 * r 1 : ℝ) : ℂ) * ((Real.cos x : ℝ) : ℂ)) (ampPos (ρ 2))
      (hc_cos.mul (hcA_neg _)) (continuous_const.mul hc_cos) (hcA_pos _)
    have s5 := good_avg_prod3
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 0) x)
      (fun _ => ((2 * q1 * r 0 * r 2 : ℝ) : ℂ) * (1 : ℂ))
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampPos (ρ 2) x)
      (hc_cos.mul (hcA_neg _)) continuous_const (hc_cos.mul (hcA_pos _))
    have s6 := good_avg_prod3 (ampNeg (ρ 0))
      (fun x => ((2 * q1 * r 1 * r 2 : ℝ) : ℂ) * ((Real.cos x : ℝ) : ℂ))
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampPos (ρ 2) x)
      (hcA_neg _) (continuous_const.mul hc_cos) (hc_cos.mul (hcA_pos _))
    have s7 := good_avg_prod3
      (fun x => ((jF 1 0 x : ℝ) : ℂ) * ampNeg (ρ 0) x)
      (fun x => Complex.I * ampNeg (ρ 1) x) (ampPos (ρ 2))
      ((hc_j 1 0).mul (hcA_neg _)) (continuous_const.mul (hcA_neg _)) (hcA_pos _)
    have s8 := good_avg_prod3 (ampNeg (ρ 0))
      (fun x => Complex.I * ampNeg (ρ 1) x)
      (fun x => ((jF 1 2 x : ℝ) : ℂ) * ampPos (ρ 2) x)
      (hcA_neg _) (continuous_const.mul (hcA_neg _)) ((hc_j 1 2).mul (hcA_pos _))
    rcases isGood3_sum8 s1.1 s2.1 s3.1 s4.1 s5.1 s6.1 s7.1 s8.1 with ⟨hgood, havg⟩
    rcases congr_good_avg (F := fun φ => ampNeg (ρ 0) (φ 0) * dTan q1 1 φ * ampPos (ρ 2) (φ 2))
      (fun φ => by dsimp only [dTan, prod3]; simp only [Complex.ofReal_add, Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat]; ring)
      hgood with ⟨hFgood, hFavg⟩
    refine ⟨hFgood, ?_⟩
    rw [hFavg, havg, s1.2, s2.2, s3.2, s4.2, s5.2, s6.2, s7.2, s8.2]
    simp only [intervalIntegral.integral_const_mul, hone, hA0_0, hA2_0, hA0_c, hA2_c]
    push_cast; field_simp [hpiC]; ring
  -- Evaluate Slot 2 (8 explicit prod3 terms)
  have hslot2 : IsGood3 (fun φ => ampNeg (ρ 0) (φ 0) * ampNeg (ρ 1) (φ 1) * star (dTan q2 2 φ)) ∧
      torus3AvgC (fun φ => ampNeg (ρ 0) (φ 0) * ampNeg (ρ 1) (φ 1) * star (dTan q2 2 φ)) =
      (((q2 * r 0 * r 1 * ρ 0 * ρ 1 / 2 : ℝ)) : ℂ) := by
    rcases amp_moments (ρ 0) with ⟨hA0_0, _, hA0_c, _, _⟩
    rcases amp_moments (ρ 1) with ⟨hA1_0, _, hA1_c, _, hone⟩
    have hstar_d2 : ∀ φ, star (dTan q2 2 φ) =
        ((q2 * (r 0 * Real.cos (φ 0) + r 1 * Real.cos (φ 1) + r 2 * Real.cos (φ 2)) ^ 2 : ℝ) : ℂ) -
        Complex.I * ampPos (ρ 2) (φ 2) *
          ((jF 2 0 (φ 0) + jF 2 1 (φ 1) + jF 2 2 (φ 2) : ℝ) : ℂ) + star (cShift 2) :=
      fun φ => star_slot2_aux _ _ _ _ _
    have s1 := good_avg_prod3
      (fun x => ((q2 * (r 0) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) * ampNeg (ρ 0) x)
      (ampNeg (ρ 1)) (fun _ => 1)
      ((continuous_const.mul hc_cos2).mul (hcA_neg _)) (hcA_neg _) continuous_const
    have s2 := good_avg_prod3 (ampNeg (ρ 0))
      (fun x => ((q2 * (r 1) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) * ampNeg (ρ 1) x)
      (fun _ => 1)
      (hcA_neg _) ((continuous_const.mul hc_cos2).mul (hcA_neg _)) continuous_const
    have s3 := good_avg_prod3 (ampNeg (ρ 0)) (ampNeg (ρ 1))
      (fun x => ((q2 * (r 2) ^ 2 : ℝ) : ℂ) * (((Real.cos x) ^ 2 : ℝ) : ℂ) -
        Complex.I * ampPos (ρ 2) x * ((jF 2 2 x : ℝ) : ℂ) + star (cShift 2))
      (hcA_neg _) (hcA_neg _)
      (((continuous_const.mul hc_cos2).sub ((continuous_const.mul (hcA_pos _)).mul (hc_j 2 2))).add continuous_const)
    have s4 := good_avg_prod3
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 0) x)
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 1) x)
      (fun _ => ((2 * q2 * r 0 * r 1 : ℝ) : ℂ) * (1 : ℂ))
      (hc_cos.mul (hcA_neg _)) (hc_cos.mul (hcA_neg _)) continuous_const
    have s5 := good_avg_prod3
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 0) x) (ampNeg (ρ 1))
      (fun x => ((2 * q2 * r 0 * r 2 : ℝ) : ℂ) * ((Real.cos x : ℝ) : ℂ))
      (hc_cos.mul (hcA_neg _)) (hcA_neg _) (continuous_const.mul hc_cos)
    have s6 := good_avg_prod3 (ampNeg (ρ 0))
      (fun x => ((Real.cos x : ℝ) : ℂ) * ampNeg (ρ 1) x)
      (fun x => ((2 * q2 * r 1 * r 2 : ℝ) : ℂ) * ((Real.cos x : ℝ) : ℂ))
      (hcA_neg _) (hc_cos.mul (hcA_neg _)) (continuous_const.mul hc_cos)
    have s7 := good_avg_prod3
      (fun x => ((jF 2 0 x : ℝ) : ℂ) * ampNeg (ρ 0) x) (ampNeg (ρ 1))
      (fun x => -Complex.I * ampPos (ρ 2) x)
      ((hc_j 2 0).mul (hcA_neg _)) (hcA_neg _) (continuous_const.mul (hcA_pos _))
    have s8 := good_avg_prod3 (ampNeg (ρ 0))
      (fun x => ((jF 2 1 x : ℝ) : ℂ) * ampNeg (ρ 1) x)
      (fun x => -Complex.I * ampPos (ρ 2) x)
      (hcA_neg _) ((hc_j 2 1).mul (hcA_neg _)) (continuous_const.mul (hcA_pos _))
    rcases isGood3_sum8 s1.1 s2.1 s3.1 s4.1 s5.1 s6.1 s7.1 s8.1 with ⟨hgood, havg⟩
    rcases congr_good_avg (F := fun φ => ampNeg (ρ 0) (φ 0) * ampNeg (ρ 1) (φ 1) * star (dTan q2 2 φ))
      (fun φ => by rw [hstar_d2 φ]; dsimp only [prod3]; simp only [Complex.ofReal_add, Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat]; ring)
      hgood with ⟨hFgood, hFavg⟩
    refine ⟨hFgood, ?_⟩
    rw [hFavg, havg, s1.2, s2.2, s3.2, s4.2, s5.2, s6.2, s7.2, s8.2]
    simp only [intervalIntegral.integral_const_mul, hone, hA0_0, hA1_0, hA0_c, hA1_c]
    push_cast; field_simp [hpiC]; ring
  rcases isGood3_add hslot0.1 hslot1.1 with ⟨hg01, ha01⟩
  rcases isGood3_add hg01 hslot2.1 with ⟨_, ha012⟩
  rw [ha012, ha01, hslot0.2, hslot1.2, hslot2.2]
  push_cast; ring

private lemma triadPhases_eval (φ₁ φ₂ ψ : ℝ) :
    triadPhases φ₁ φ₂ ψ 0 = φ₁ ∧
    triadPhases φ₁ φ₂ ψ 1 = φ₂ ∧
    triadPhases φ₁ φ₂ ψ 2 = φ₁ + φ₂ + ψ ∧
    triadPhases φ₁ φ₂ ψ ⟨0, by decide⟩ = φ₁ ∧
    triadPhases φ₁ φ₂ ψ ⟨1, by decide⟩ = φ₂ ∧
    triadPhases φ₁ φ₂ ψ ⟨2, by decide⟩ = φ₁ + φ₂ + ψ :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- A12(d): Exact triad coset read, proper-marginal blindness to `ψ`, connected shifted-amplitude
response governed by the same `K`, and unshifted-coordinate `O(α⁵)` cancellation. -/
theorem A12_triad_read_and_connected_response {H : ℝ} (M : ReciprocalMetric H)
    (α : ℝ) (b ρ : Fin 3 → ℝ) (u v : Fin 3 → Fin 3 → ℝ) (shift : Fin 3 → ℂ) (ψ : ℝ) :
    let S := 2 * H
    let K := scalarK H M.j M.g
    (∀ (i k : Fin 3) (_hik : i ≠ k) (P : ℝ → ℝ → ℝ),
      Continuous (Function.uncurry P) →
      (∀ x y, P (x + 2 * Real.pi) y = P x y ∧ P x (y + 2 * Real.pi) = P x y) →
      torus2Avg (fun φ₁ φ₂ => P (triadPhases φ₁ φ₂ ψ i) (triadPhases φ₁ φ₂ ψ k)) =
      torus2Avg (fun φ₁ φ₂ => P (triadPhases φ₁ φ₂ 0 i) (triadPhases φ₁ φ₂ 0 k))) ∧
    torus2Avg (fun φ₁ φ₂ => nonAffineAngle H M.j M.g α 0 (seamForce b ρ (triadPhases φ₁ φ₂ ψ))) =
      -(3 / 4) * K * (b 0 * b 1 * b 2) * (ρ 0 * ρ 1 * ρ 2) * α ^ 6 * Real.cos ψ ∧
    connectedTripleDeriv (initShiftedAmp ρ) (leadShiftedTangent H M.j M.g α b ρ u v shift) =
      (((K / (2 * S)) * (b 0 * b 1 * b 2) *
        (ρ 0 ^ 2 * ρ 1 ^ 2 + ρ 0 ^ 2 * ρ 2 ^ 2 + ρ 1 ^ 2 * ρ 2 ^ 2) * α ^ 5 : ℝ) : ℂ) ∧
    connectedTripleDeriv (initShiftedAmp ρ) (leadUnshiftedTangent H M.j M.g α b ρ u v shift) = 0 := by
  dsimp only
  rcases sym_common_identities M.toReciprocalSymmetry with ⟨hQg_K, _, _, hcubic⟩
  have hH0 : H ≠ 0 := ne_of_gt M.hH
  have hpi0 : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  refine ⟨?_, ?_, ?_, ?_⟩
  -- 1. Proper pairwise marginals on triadPhases are independent of ψ
  · intro i k hik P hP hper
    fin_cases i <;> fin_cases k
    · exact absurd rfl hik
    · simp only [triadPhases_eval]
    · simp only [triadPhases_eval]
      unfold torus2Avg
      congr 1; apply intervalIntegral.integral_congr; intro φ₁ _
      dsimp only
      have hf : Continuous (fun y => P φ₁ y) := hP.comp (continuous_const.prodMk continuous_id)
      have hp : ∀ y, P φ₁ (y + 2 * Real.pi) = P φ₁ y := fun y => (hper φ₁ y).2
      have h1 : (fun φ₂ => P φ₁ (φ₁ + φ₂ + ψ)) = fun φ₂ => P φ₁ (φ₂ + (φ₁ + ψ)) :=
        funext fun φ₂ => congrArg (P φ₁) (by ring)
      have h2 : (fun φ₂ => P φ₁ (φ₁ + φ₂ + 0)) = fun φ₂ => P φ₁ (φ₂ + φ₁) :=
        funext fun φ₂ => congrArg (P φ₁) (by ring)
      rw [h1, h2, integral_two_pi_shift _ hf hp (φ₁ + ψ), integral_two_pi_shift _ hf hp φ₁]
    · simp only [triadPhases_eval]
    · exact absurd rfl hik
    · simp only [triadPhases_eval]
      unfold torus2Avg
      let Q := fun x y => P y (x + y)
      have hQ_cont : Continuous (Function.uncurry Q) :=
        hP.comp (continuous_snd.prodMk (continuous_fst.add continuous_snd))
      let G := fun x => ∫ y in (0 : ℝ)..(2 * Real.pi), Q x y
      have hG_cont : Continuous G := continuous_param_two_pi Q hQ_cont
      have hG_per : ∀ x, G (x + 2 * Real.pi) = G x := by
        intro x; dsimp [G, Q]
        congr 1; funext y
        have hxy : x + 2 * Real.pi + y = (x + y) + 2 * Real.pi := by ring
        rw [hxy, (hper y (x + y)).2]
      have h1 : (fun φ₁ => ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), P φ₂ (φ₁ + φ₂ + ψ)) =
          fun φ₁ => G (φ₁ + ψ) := by
        funext φ₁; dsimp [G, Q]; congr 1; funext φ₂; exact congrArg (P φ₂) (by ring)
      have h2 : (fun φ₁ => ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), P φ₂ (φ₁ + φ₂ + 0)) = G := by
        funext φ₁; dsimp [G, Q]; congr 1; funext φ₂; exact congrArg (P φ₂) (by ring)
      rw [h1, h2, integral_two_pi_shift G hG_cont hG_per ψ]
    · simp only [triadPhases_eval]
      unfold torus2Avg
      congr 1; apply intervalIntegral.integral_congr; intro φ₁ _
      dsimp only
      have hf : Continuous (fun x => P x φ₁) := hP.comp (continuous_id.prodMk continuous_const)
      have hp : ∀ x, P (x + 2 * Real.pi) φ₁ = P x φ₁ := fun x => (hper x φ₁).1
      have h1 : (fun φ₂ => P (φ₁ + φ₂ + ψ) φ₁) = fun φ₂ => P (φ₂ + (φ₁ + ψ)) φ₁ :=
        funext fun φ₂ => congrArg (fun z => P z φ₁) (by ring)
      have h2 : (fun φ₂ => P (φ₁ + φ₂ + 0) φ₁) = fun φ₂ => P (φ₂ + φ₁) φ₁ :=
        funext fun φ₂ => congrArg (fun z => P z φ₁) (by ring)
      rw [h1, h2, integral_two_pi_shift _ hf hp (φ₁ + ψ), integral_two_pi_shift _ hf hp φ₁]
    · simp only [triadPhases_eval]
      unfold torus2Avg
      let Q := fun x y => P (x + y) y
      have hQ_cont : Continuous (Function.uncurry Q) :=
        hP.comp ((continuous_fst.add continuous_snd).prodMk continuous_snd)
      let G := fun x => ∫ y in (0 : ℝ)..(2 * Real.pi), Q x y
      have hG_cont : Continuous G := continuous_param_two_pi Q hQ_cont
      have hG_per : ∀ x, G (x + 2 * Real.pi) = G x := by
        intro x; dsimp [G, Q]
        congr 1; funext y
        have hxy : x + 2 * Real.pi + y = (x + y) + 2 * Real.pi := by ring
        rw [hxy, (hper (x + y) y).1]
      have h1 : (fun φ₁ => ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), P (φ₁ + φ₂ + ψ) φ₂) =
          fun φ₁ => G (φ₁ + ψ) := by
        funext φ₁; dsimp [G, Q]; congr 1; funext φ₂; exact congrArg (fun z => P z φ₂) (by ring)
      have h2 : (fun φ₁ => ∫ φ₂ in (0 : ℝ)..(2 * Real.pi), P (φ₁ + φ₂ + 0) φ₂) = G := by
        funext φ₁; dsimp [G, Q]; congr 1; funext φ₂; exact congrArg (fun z => P z φ₂) (by ring)
      rw [h1, h2, integral_two_pi_shift G hG_cont hG_per ψ]
    · exact absurd rfl hik
  -- 2. Triad coset cubic read
  · rcases trig_moments_two_pi with ⟨hc1, _, hc2, _, hcs, hc3, _, _, _⟩
    let r0 := b 0 * ρ 0
    let r1 := b 1 * ρ 1
    let r2 := b 2 * ρ 2
    have hinner : ∀ φ₁, ∫ φ₂ in (0 : ℝ)..(2 * Real.pi),
          nonAffineAngle H M.j M.g α 0 (seamForce b ρ (triadPhases φ₁ φ₂ ψ)) =
        (-(α ^ 6) * scalarK H M.j M.g / 2) *
          ((2 * Real.pi * r0 ^ 3) * (Real.cos φ₁) ^ 3 +
           (3 * Real.pi * r0 * (r1 ^ 2 + r2 ^ 2)) * Real.cos φ₁ +
           (6 * Real.pi * r0 * r1 * r2 * Real.cos ψ) * (Real.cos φ₁) ^ 2 -
           (6 * Real.pi * r0 * r1 * r2 * Real.sin ψ) * (Real.cos φ₁ * Real.sin φ₁)) := by
      intro φ₁
      have hfn : (fun φ₂ => nonAffineAngle H M.j M.g α 0 (seamForce b ρ (triadPhases φ₁ φ₂ ψ))) =
          fun φ₂ => (-(α ^ 6) * scalarK H M.j M.g / 2) *
            (r0 * Real.cos φ₁ + (r1 + r2 * Real.cos (φ₁ + ψ)) * Real.cos φ₂ +
              (-r2 * Real.sin (φ₁ + ψ)) * Real.sin φ₂) ^ 3 := by
        funext φ₂
        rw [hcubic α 0 (seamForce b ρ (triadPhases φ₁ φ₂ ψ))]
        unfold seamForce
        rw [Fin.sum_univ_three]
        simp only [triadPhases_eval]
        have hadd : φ₁ + φ₂ + ψ = (φ₁ + ψ) + φ₂ := by ring
        rw [hadd, Real.cos_add (φ₁ + ψ) φ₂]
        dsimp [r0, r1, r2]
        field_simp [hH0]; ring
      rw [hfn, intervalIntegral.integral_const_mul,
          int_cube_harmonic (r0 * Real.cos φ₁) (r1 + r2 * Real.cos (φ₁ + ψ)) (-r2 * Real.sin (φ₁ + ψ))]
      have hsq : (r1 + r2 * Real.cos (φ₁ + ψ)) ^ 2 + (-r2 * Real.sin (φ₁ + ψ)) ^ 2 =
          r1 ^ 2 + r2 ^ 2 + 2 * r1 * r2 * (Real.cos φ₁ * Real.cos ψ - Real.sin φ₁ * Real.sin ψ) := by
        calc (r1 + r2 * Real.cos (φ₁ + ψ)) ^ 2 + (-r2 * Real.sin (φ₁ + ψ)) ^ 2
            = r1 ^ 2 + r2 ^ 2 * ((Real.sin (φ₁ + ψ)) ^ 2 + (Real.cos (φ₁ + ψ)) ^ 2) +
                2 * r1 * r2 * Real.cos (φ₁ + ψ) := by ring
          _ = r1 ^ 2 + r2 ^ 2 * 1 +
                2 * r1 * r2 * (Real.cos φ₁ * Real.cos ψ - Real.sin φ₁ * Real.sin ψ) := by
                rw [Real.sin_sq_add_cos_sq, Real.cos_add]
          _ = _ := by ring
      rw [hsq]; ring
    unfold torus2Avg
    simp_rw [hinner]
    rw [intervalIntegral.integral_const_mul]
    let P2 := 2 * Real.pi
    have hiA : IntervalIntegrable (fun φ₁ => (2 * Real.pi * r0 ^ 3) * (Real.cos φ₁) ^ 3) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_cos.pow 3)).intervalIntegrable 0 P2
    have hiB : IntervalIntegrable (fun φ₁ => (3 * Real.pi * r0 * (r1 ^ 2 + r2 ^ 2)) * Real.cos φ₁) volume 0 P2 :=
      (continuous_const.mul Real.continuous_cos).intervalIntegrable 0 P2
    have hiC : IntervalIntegrable (fun φ₁ => (6 * Real.pi * r0 * r1 * r2 * Real.cos ψ) * (Real.cos φ₁) ^ 2) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_cos.pow 2)).intervalIntegrable 0 P2
    have hiD : IntervalIntegrable (fun φ₁ => (6 * Real.pi * r0 * r1 * r2 * Real.sin ψ) * (Real.cos φ₁ * Real.sin φ₁)) volume 0 P2 :=
      (continuous_const.mul (Real.continuous_cos.mul Real.continuous_sin)).intervalIntegrable 0 P2
    change (1 / P2 ^ 2) * ((-(α ^ 6) * scalarK H M.j M.g / 2) *
        ∫ φ₁ in (0 : ℝ)..P2,
          (((2 * Real.pi * r0 ^ 3) * (Real.cos φ₁) ^ 3 +
            (3 * Real.pi * r0 * (r1 ^ 2 + r2 ^ 2)) * Real.cos φ₁ +
            (6 * Real.pi * r0 * r1 * r2 * Real.cos ψ) * (Real.cos φ₁) ^ 2) -
           (6 * Real.pi * r0 * r1 * r2 * Real.sin ψ) * (Real.cos φ₁ * Real.sin φ₁))) = _
    rw [intervalIntegral.integral_sub ((hiA.add hiB).add hiC) hiD,
        intervalIntegral.integral_add (hiA.add hiB) hiC,
        intervalIntegral.integral_add hiA hiB,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
    dsimp [P2, r0, r1, r2] at hc1 hc2 hcs hc3 ⊢
    rw [hc3, hc1, hc2, hcs]
    field_simp [hpi0]; ring
  -- 3. Connected shifted-amplitude response
  · let r : Fin 3 → ℝ := fun m => b m * ρ m
    let jF : Fin 3 → Fin 3 → ℝ → ℝ := fun m k x => u m k * Real.cos x + v m k * Real.sin x
    have hjF : ∀ m k, Continuous (jF m k) := fun m k =>
      (continuous_const.mul Real.continuous_cos).add (continuous_const.mul Real.continuous_sin)
    let avgSh : Fin 3 → ℂ := fun m =>
      torus3AvgC (fun ψ0 => leadShiftedTangent H M.j M.g α b ρ u v shift ψ0 m)
    let cSh : Fin 3 → ℂ := fun m => shift m - avgSh m
    let Qg := responseQ H M.j M.g
    have hslot_pt : ∀ (m : Fin 3) (φ : Fin 3 → ℝ),
        leadShiftedTangent H M.j M.g α b ρ u v shift φ m - avgSh m =
        ((((-(α ^ 5) * b m * Qg) * (r 0 * Real.cos (φ 0) + r 1 * Real.cos (φ 1) + r 2 * Real.cos (φ 2)) ^ 2 : ℝ) : ℂ) +
          Complex.I * ampNeg (ρ m) (φ m) * ((jF m 0 (φ 0) + jF m 1 (φ 1) + jF m 2 (φ 2) : ℝ) : ℂ) + cSh m) := by
      intro m φ
      have hsf : seamForce b ρ φ = r 0 * Real.cos (φ 0) + r 1 * Real.cos (φ 1) + r 2 * Real.cos (φ 2) := by
        unfold seamForce; rw [Fin.sum_univ_three]
      have hrad : -(α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g =
          (-(α ^ 5) * b m * Qg) * (r 0 * Real.cos (φ 0) + r 1 * Real.cos (φ 1) + r 2 * Real.cos (φ 2)) ^ 2 := by
        rw [hsf]; dsimp [Qg]; ring
      have hjit : (∑ k : Fin 3, (u m k * Real.cos (φ k) + v m k * Real.sin (φ k))) =
          jF m 0 (φ 0) + jF m 1 (φ 1) + jF m 2 (φ 2) := by
        rw [Fin.sum_univ_three]
      change (((-(α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ) +
          Complex.I * initShiftedAmp ρ φ m *
            ((∑ k : Fin 3, (u m k * Real.cos (φ k) + v m k * Real.sin (φ k)) : ℝ) : ℂ) + shift m) - avgSh m = _
      rw [hrad, hjit, (initShiftedAmp_eq ρ φ m).1]
      dsimp only [cSh]
      ring
    have hmatch := eval_triple_slots (-(α ^ 5) * b 0 * Qg) (-(α ^ 5) * b 1 * Qg) (-(α ^ 5) * b 2 * Qg)
      r ρ jF hjF cSh
    dsimp only at hmatch
    unfold connectedTripleDeriv
    dsimp only
    have havg_eq : torus3AvgC (fun φ : Fin 3 → ℝ =>
          (leadShiftedTangent H M.j M.g α b ρ u v shift φ 0 - avgSh 0) *
            initShiftedAmp ρ φ 1 * star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 *
            (leadShiftedTangent H M.j M.g α b ρ u v shift φ 1 - avgSh 1) *
            star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 * initShiftedAmp ρ φ 1 *
            star (leadShiftedTangent H M.j M.g α b ρ u v shift φ 2 - avgSh 2)) =
        ((( (-(α ^ 5) * b 0 * Qg) * r 1 * r 2 * ρ 1 * ρ 2 / 2 +
            (-(α ^ 5) * b 1 * Qg) * r 0 * r 2 * ρ 0 * ρ 2 / 2 +
            (-(α ^ 5) * b 2 * Qg) * r 0 * r 1 * ρ 0 * ρ 1 / 2 : ℝ)) : ℂ) := by
      rw [← hmatch]
      congr 1; funext φ
      rw [hslot_pt 0 φ, hslot_pt 1 φ, hslot_pt 2 φ,
          (initShiftedAmp_eq ρ φ 0).1, (initShiftedAmp_eq ρ φ 1).1, (initShiftedAmp_eq ρ φ 2).2]
    change torus3AvgC (fun φ : Fin 3 → ℝ =>
          (leadShiftedTangent H M.j M.g α b ρ u v shift φ 0 - avgSh 0) *
            initShiftedAmp ρ φ 1 * star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 *
            (leadShiftedTangent H M.j M.g α b ρ u v shift φ 1 - avgSh 1) *
            star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 * initShiftedAmp ρ φ 1 *
            star (leadShiftedTangent H M.j M.g α b ρ u v shift φ 2 - avgSh 2)) = _
    rw [havg_eq]
    dsimp [r, Qg]
    rw [hQg_K]
    congr 1
    field_simp [hH0]; ring
  -- 4. Unshifted-coordinate O(α⁵) cancellation
  · let r : Fin 3 → ℝ := fun m => b m * ρ m
    let jF : Fin 3 → Fin 3 → ℝ → ℝ := fun m k x => u m k * Real.cos x + v m k * Real.sin x
    have hjF : ∀ m k, Continuous (jF m k) := fun m k =>
      (continuous_const.mul Real.continuous_cos).add (continuous_const.mul Real.continuous_sin)
    let avgUn : Fin 3 → ℂ := fun m =>
      torus3AvgC (fun ψ0 => leadUnshiftedTangent H M.j M.g α b ρ u v shift ψ0 m)
    let cUn : Fin 3 → ℂ := fun m => shift m - avgUn m
    have hslot_pt : ∀ (m : Fin 3) (φ : Fin 3 → ℝ),
        leadUnshiftedTangent H M.j M.g α b ρ u v shift φ m - avgUn m =
        ((((0 : ℝ) * (r 0 * Real.cos (φ 0) + r 1 * Real.cos (φ 1) + r 2 * Real.cos (φ 2)) ^ 2 : ℝ) : ℂ) +
          Complex.I * ampNeg (ρ m) (φ m) * ((jF m 0 (φ 0) + jF m 1 (φ 1) + jF m 2 (φ 2) : ℝ) : ℂ) + cUn m) := by
      intro m φ
      have hjit : (∑ k : Fin 3, (u m k * Real.cos (φ k) + v m k * Real.sin (φ k))) =
          jF m 0 (φ 0) + jF m 1 (φ 1) + jF m 2 (φ 2) := by
        rw [Fin.sum_univ_three]
      have hcancel : ((-(α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ) +
          (((α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ) =
          (((0 : ℝ) * (r 0 * Real.cos (φ 0) + r 1 * Real.cos (φ 1) + r 2 * Real.cos (φ 2)) ^ 2 : ℝ) : ℂ) := by
        rw [← Complex.ofReal_add]; congr 1; ring
      change (((-(α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ) +
          Complex.I * initShiftedAmp ρ φ m *
            ((∑ k : Fin 3, (u m k * Real.cos (φ k) + v m k * Real.sin (φ k)) : ℝ) : ℂ) + shift m +
          (((α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ)) - avgUn m = _
      rw [hjit, (initShiftedAmp_eq ρ φ m).1]
      dsimp only [cUn]
      calc (((-(α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ) +
              Complex.I * ampNeg (ρ m) (φ m) * ((jF m 0 (φ 0) + jF m 1 (φ 1) + jF m 2 (φ 2) : ℝ) : ℂ) +
              shift m + (((α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ)) - avgUn m
          = (((-(α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ) +
              (((α ^ 5) * b m * (seamForce b ρ φ) ^ 2 * responseQ H M.j M.g : ℝ) : ℂ)) +
              Complex.I * ampNeg (ρ m) (φ m) * ((jF m 0 (φ 0) + jF m 1 (φ 1) + jF m 2 (φ 2) : ℝ) : ℂ) +
              (shift m - avgUn m) := by ring
        _ = _ := by rw [hcancel]
    have hmatch := eval_triple_slots 0 0 0 r ρ jF hjF cUn
    dsimp only at hmatch
    unfold connectedTripleDeriv
    dsimp only
    have havg_eq : torus3AvgC (fun φ : Fin 3 → ℝ =>
          (leadUnshiftedTangent H M.j M.g α b ρ u v shift φ 0 - avgUn 0) *
            initShiftedAmp ρ φ 1 * star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 *
            (leadUnshiftedTangent H M.j M.g α b ρ u v shift φ 1 - avgUn 1) *
            star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 * initShiftedAmp ρ φ 1 *
            star (leadUnshiftedTangent H M.j M.g α b ρ u v shift φ 2 - avgUn 2)) =
        (((0 * r 1 * r 2 * ρ 1 * ρ 2 / 2 +
           0 * r 0 * r 2 * ρ 0 * ρ 2 / 2 +
           0 * r 0 * r 1 * ρ 0 * ρ 1 / 2 : ℝ)) : ℂ) := by
      rw [← hmatch]
      congr 1; funext φ
      rw [hslot_pt 0 φ, hslot_pt 1 φ, hslot_pt 2 φ,
          (initShiftedAmp_eq ρ φ 0).1, (initShiftedAmp_eq ρ φ 1).1, (initShiftedAmp_eq ρ φ 2).2]
    change torus3AvgC (fun φ : Fin 3 → ℝ =>
          (leadUnshiftedTangent H M.j M.g α b ρ u v shift φ 0 - avgUn 0) *
            initShiftedAmp ρ φ 1 * star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 *
            (leadUnshiftedTangent H M.j M.g α b ρ u v shift φ 1 - avgUn 1) *
            star (initShiftedAmp ρ φ 2) +
          initShiftedAmp ρ φ 0 * initShiftedAmp ρ φ 1 *
            star (leadUnshiftedTangent H M.j M.g α b ρ u v shift φ 2 - avgUn 2)) = 0
    rw [havg_eq]
    simp

/-- A12(e): Resonant equal-energy action-simplex reconstruction (`ω · k = 0`) and
constant-inertia metric control (`K = Q_g = D = 0` when reciprocal inertia variation is removed). -/
theorem A12_simplex_duality_and_metric_control
    {r : ℕ} (ω k Istar : Fin r → ℝ) (tb : ℝ) (htb : tb < 0)
    (hres : ∑ m : Fin r, ω m * k m = 0)
    (W : (Fin r → ℝ) → ℂ) (Rk : (Fin r → ℝ) → ℂ)
    (hRk_cont : Continuous fun t : ℝ => Rk (fun m => Istar m + t * k m))
    (hduality : ∀ t ∈ Set.Icc tb 0,
      HasDerivAt (fun s : ℝ => W (fun m => Istar m + s * k m))
        (-Complex.I * Rk (fun m => Istar m + t * k m)) t)
    (hface : W (fun m => Istar m + tb * k m) = 0) :
    (∀ t : ℝ, ∑ m : Fin r, ω m * (Istar m + t * k m) = ∑ m : Fin r, ω m * Istar m) ∧
    (W Istar ≠ 0 → ∃ t ∈ Set.Icc tb 0, Rk (fun m => Istar m + t * k m) ≠ 0) ∧
    (∀ {H : ℝ} (S0 : ReciprocalSymmetry H) (j₀ : ℝ), (∀ s, S0.j s = j₀) →
      scalarK H S0.j S0.g = 0 ∧
      responseQ H S0.j S0.g = 0 ∧
      scalarD H S0.j = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro t
    have hsplit : (∑ m : Fin r, ω m * (Istar m + t * k m)) =
        (∑ m : Fin r, ω m * Istar m) + t * (∑ m : Fin r, ω m * k m) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro m _; ring
    rw [hsplit, hres, mul_zero, add_zero]
  · intro hW0
    by_contra hnot
    have hall : ∀ t ∈ Set.Icc tb 0, Rk (fun m => Istar m + t * k m) = 0 := by
      intro t ht
      by_contra hne
      exact hnot ⟨t, ht, hne⟩
    have huIcc : Set.uIcc tb 0 = Set.Icc tb 0 := Set.uIcc_of_le htb.le
    have hd : ∀ t ∈ Set.uIcc tb 0,
        HasDerivAt (fun s : ℝ => W (fun m => Istar m + s * k m))
          (-Complex.I * Rk (fun m => Istar m + t * k m)) t := by
      intro t ht; rw [huIcc] at ht; exact hduality t ht
    have hftc := integral_eq_sub_of_hasDerivAt hd
      ((continuous_const.mul hRk_cont).intervalIntegrable tb 0)
    have hzero_int : ∫ t in tb..(0 : ℝ), -Complex.I * Rk (fun m => Istar m + t * k m) = 0 := by
      have hcongr : ∫ t in tb..(0 : ℝ), -Complex.I * Rk (fun m => Istar m + t * k m) =
          ∫ _ in tb..(0 : ℝ), (0 : ℂ) := by
        apply intervalIntegral.integral_congr
        intro t ht
        rw [huIcc] at ht
        dsimp only
        rw [hall t ht, mul_zero]
      rw [hcongr, intervalIntegral.integral_zero]
    have hIstar0 : (fun m => Istar m + (0 : ℝ) * k m) = Istar := by
      funext m; ring
    rw [hzero_int, hIstar0, hface, sub_zero] at hftc
    exact hW0 hftc.symm
  · intro H S0 j₀ hj₀
    have hchi0 : ∀ s, metricChi S0.j s = 0 := by
      intro s
      unfold metricChi
      have hj_eq : S0.j = fun _ => j₀ := funext hj₀
      rw [hj_eq]
      have hint : ∫ t in (0 : ℝ)..s, t * j₀ = j₀ * (s ^ 2 / 2) := by
        have hd : ∀ t ∈ Set.uIcc (0 : ℝ) s,
            HasDerivAt (fun u => j₀ * (u ^ 2 / 2)) (t * j₀) t := by
          intro t _
          convert (((hasDerivAt_id t).pow 2).div_const 2).const_mul j₀ using 1
          · funext u; rfl
          · dsimp [id]; ring
        have hftc := integral_eq_sub_of_hasDerivAt hd
          ((continuous_id.mul continuous_const).intervalIntegrable 0 s)
        linarith [show j₀ * ((0 : ℝ) ^ 2 / 2) = 0 by ring]
      rw [hint]; ring
    have hK0 : scalarK H S0.j S0.g = 0 := by
      unfold scalarK
      have h0 : (fun s => (S0.j s * S0.g s) * (s * metricChi S0.j s + ∫ t in (0 : ℝ)..s, metricChi S0.j t)) =
          fun _ => (0 : ℝ) := by
        funext s
        have hc : metricChi S0.j = fun _ => (0 : ℝ) := funext hchi0
        rw [hc, intervalIntegral.integral_zero]; ring
      rw [h0, intervalIntegral.integral_zero]
    have hD0 : scalarD H S0.j = 0 := by
      unfold scalarD
      have hc : metricChi S0.j = fun _ => (0 : ℝ) := funext hchi0
      rw [hc, intervalIntegral.integral_zero, neg_zero]
    rcases sym_common_identities S0 with ⟨hQg_K, _, _, _⟩
    have hQ0 : responseQ H S0.j S0.g = 0 := by
      rw [hQg_K, hK0, neg_zero, zero_div]
    exact ⟨hK0, hQ0, hD0⟩

end
end Aquarius
