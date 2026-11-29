import Aquarius.StateContraction
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Data.ZMod.Basic
import Mathlib.GroupTheory.OrderOfElement
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.Tactic

/-!
# Theorem A9: Circulant Ring Spectrum, Dihedral Symmetry, and Temporal Modal Operator
-/

namespace Aquarius
noncomputable section

open scoped BigOperators

def circulantApply {N : ℕ} [NeZero N] (c q : Fin N → ℂ) (j : Fin N) : ℂ :=
  ∑ m : Fin N, c m * q ⟨(j.val + m.val) % N, Nat.mod_lt _ (NeZero.pos N)⟩

def fourierMode {N : ℕ} (ζ : ℂ) (j : Fin N) : ℂ := ζ ^ j.val

def circulantEigenvalue {N : ℕ} (c : Fin N → ℂ) (ζ : ℂ) : ℂ :=
  ∑ m : Fin N, c m * ζ ^ m.val

theorem pow_mod_eq_pow {N : ℕ} {ζ : ℂ} (hζ : ζ ^ N = 1) (a : ℕ) :
    ζ ^ (a % N) = ζ ^ a := by
  have hd := Nat.div_add_mod a N
  conv_rhs => rw [← hd, pow_add, pow_mul, hζ, one_pow, one_mul]

theorem A9_circulant_eigenvector {N : ℕ} [NeZero N] (c : Fin N → ℂ) (ζ : ℂ)
    (hζ : ζ ^ N = 1) (j : Fin N) :
    circulantApply c (fourierMode ζ) j = circulantEigenvalue c ζ * fourierMode ζ j := by
  unfold circulantApply circulantEigenvalue fourierMode
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro m _
  simp only [pow_mod_eq_pow hζ, pow_add]
  ring

def zetaRoot (N k : ℕ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (k : ℂ) / (N : ℂ))

theorem A9_zetaRoot_pow_N (N k : ℕ) [NeZero N] :
    (zetaRoot N k) ^ N = 1 := by
  unfold zetaRoot
  rw [← Complex.exp_nat_mul]
  have hN : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne N)
  have hmul : (N : ℂ) * (2 * (Real.pi : ℂ) * Complex.I * (k : ℂ) / (N : ℂ)) =
      ((k : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := by
    push_cast
    field_simp [hN]
  rw [hmul]
  exact Complex.exp_int_mul_two_pi_mul_I (k : ℤ)

def rot12 : Equiv.Perm (ZMod 12) := Equiv.addRight 1
def refl12 : Equiv.Perm (ZMod 12) := Equiv.neg (ZMod 12)

theorem rot12_pow_apply (a : ℕ) (x : ZMod 12) : (rot12 ^ a) x = x + a := by
  induction a with
  | zero => simp
  | succ a ih =>
    rw [pow_succ', Equiv.Perm.mul_apply, ih]
    simp only [rot12, Equiv.coe_addRight, Nat.cast_succ]
    ring

theorem A9_dihedral12_relations :
    orderOf rot12 = 12 ∧ orderOf refl12 = 2 ∧ refl12 * rot12 * refl12 = rot12⁻¹ := by
  refine ⟨?_, ?_, ?_⟩
  · rw [orderOf_eq_iff (by norm_num)]
    refine ⟨?_, ?_⟩
    · ext x
      rw [rot12_pow_apply, Equiv.Perm.one_apply]
      have h12 : ((12 : ℕ) : ZMod 12) = 0 := ZMod.natCast_self 12
      rw [h12, add_zero]
    · intro m hm hm0 h
      have h0 := Equiv.congr_fun h 0
      rw [rot12_pow_apply, Equiv.Perm.one_apply, zero_add, ZMod.natCast_eq_zero_iff] at h0
      obtain ⟨c, hc⟩ := h0
      omega
  · rw [orderOf_eq_iff (by norm_num)]
    refine ⟨?_, ?_⟩
    · ext x
      rw [sq, Equiv.Perm.mul_apply]
      simp [refl12]
    · intro m hm hm0 h
      have hm1 : m = 1 := by omega
      subst hm1
      have h1 := Equiv.congr_fun h 1
      rw [pow_one] at h1
      simp [refl12] at h1
      exact absurd h1 (by decide)
  · apply eq_inv_of_mul_eq_one_left
    ext x
    simp only [Equiv.Perm.mul_apply, refl12, Equiv.neg_apply, rot12, Equiv.coe_addRight,
      Equiv.Perm.one_apply]
    ring

def nnEigenvalue12 (c0 c1 : ℝ) (k : Fin 12) : ℝ :=
  c0 + 2 * c1 * Real.cos (Real.pi * (k.val : ℝ) / 6)

def restoringEigenvalue12 (k0 kappa : ℝ) (k : Fin 12) : ℝ :=
  k0 + 2 * kappa * (1 - Real.cos (Real.pi * (k.val : ℝ) / 6))

theorem A9_restoring12_eq_nn (k0 kappa : ℝ) (k : Fin 12) :
    restoringEigenvalue12 k0 kappa k = nnEigenvalue12 (k0 + 2 * kappa) (-kappa) k := by
  unfold restoringEigenvalue12 nnEigenvalue12
  ring

theorem A9_restoring12_pos (k0 kappa : ℝ) (hk0 : 0 < k0) (hkap : 0 ≤ kappa) (k : Fin 12) :
    k0 ≤ restoringEigenvalue12 k0 kappa k ∧ 0 < restoringEigenvalue12 k0 kappa k := by
  unfold restoringEigenvalue12
  have hc : Real.cos (Real.pi * (k.val : ℝ) / 6) ≤ 1 := Real.cos_le_one _
  have hnonneg : 0 ≤ 2 * kappa * (1 - Real.cos (Real.pi * (k.val : ℝ) / 6)) := by
    nlinarith
  constructor <;> linarith

theorem A9_ring12_seven_levels (c0 c1 : ℝ) (k : Fin 12) :
    nnEigenvalue12 c0 c1 k = c0 + 2 * c1 ∨
    nnEigenvalue12 c0 c1 k = c0 + Real.sqrt 3 * c1 ∨
    nnEigenvalue12 c0 c1 k = c0 + c1 ∨
    nnEigenvalue12 c0 c1 k = c0 ∨
    nnEigenvalue12 c0 c1 k = c0 - c1 ∨
    nnEigenvalue12 c0 c1 k = c0 - Real.sqrt 3 * c1 ∨
    nnEigenvalue12 c0 c1 k = c0 - 2 * c1 := by
  unfold nnEigenvalue12
  fin_cases k
  · left; simp
  · right; left
    have h : Real.pi * ((1 : ℕ) : ℝ) / 6 = Real.pi / 6 := by ring
    rw [h, Real.cos_pi_div_six]; ring
  · right; right; left
    have h : Real.pi * ((2 : ℕ) : ℝ) / 6 = Real.pi / 3 := by ring
    rw [h, Real.cos_pi_div_three]; ring
  · right; right; right; left
    have h : Real.pi * ((3 : ℕ) : ℝ) / 6 = Real.pi / 2 := by ring
    rw [h, Real.cos_pi_div_two]; ring
  · right; right; right; right; left
    have h : Real.pi * ((4 : ℕ) : ℝ) / 6 = Real.pi - Real.pi / 3 := by ring
    rw [h, Real.cos_pi_sub, Real.cos_pi_div_three]; ring
  · right; right; right; right; right; left
    have h : Real.pi * ((5 : ℕ) : ℝ) / 6 = Real.pi - Real.pi / 6 := by ring
    rw [h, Real.cos_pi_sub, Real.cos_pi_div_six]; ring
  · right; right; right; right; right; right
    have h : Real.pi * ((6 : ℕ) : ℝ) / 6 = Real.pi := by ring
    rw [h, Real.cos_pi]; ring
  · right; right; right; right; right; left
    have h : Real.pi * ((7 : ℕ) : ℝ) / 6 = -(Real.pi - Real.pi / 6) + 2 * Real.pi := by ring
    rw [h, Real.cos_add_two_pi, Real.cos_neg, Real.cos_pi_sub, Real.cos_pi_div_six]; ring
  · right; right; right; right; left
    have h : Real.pi * ((8 : ℕ) : ℝ) / 6 = -(Real.pi - Real.pi / 3) + 2 * Real.pi := by ring
    rw [h, Real.cos_add_two_pi, Real.cos_neg, Real.cos_pi_sub, Real.cos_pi_div_three]; ring
  · right; right; right; left
    have h : Real.pi * ((9 : ℕ) : ℝ) / 6 = -(Real.pi / 2) + 2 * Real.pi := by ring
    rw [h, Real.cos_add_two_pi, Real.cos_neg, Real.cos_pi_div_two]; ring
  · right; right; left
    have h : Real.pi * ((10 : ℕ) : ℝ) / 6 = -(Real.pi / 3) + 2 * Real.pi := by ring
    rw [h, Real.cos_add_two_pi, Real.cos_neg, Real.cos_pi_div_three]; ring
  · right; left
    have h : Real.pi * ((11 : ℕ) : ℝ) / 6 = -(Real.pi / 6) + 2 * Real.pi := by ring
    rw [h, Real.cos_add_two_pi, Real.cos_neg, Real.cos_pi_div_six]; ring

def firstOrderRelaxation (Ch Λ q0 t : ℝ) : ℝ :=
  Real.exp (-(Λ / Ch) * t) * q0

theorem A9_first_order_relaxation_ode (Ch Λ q0 t : ℝ) (_hCh : Ch ≠ 0) :
    HasDerivAt (firstOrderRelaxation Ch Λ q0) (-(Λ / Ch) * firstOrderRelaxation Ch Λ q0 t) t ∧
    (firstOrderRelaxation Ch Λ q0 t = 0 ↔ q0 = 0) := by
  constructor
  · unfold firstOrderRelaxation
    have hlin : HasDerivAt (fun s => -(Λ / Ch) * s) (-(Λ / Ch)) t := by
      simpa [mul_comm] using (hasDerivAt_id t).const_mul (-(Λ / Ch))
    convert (hlin.exp).mul_const q0 using 1 <;>
      first | rfl | (funext s; simp; ring) | ring
  · unfold firstOrderRelaxation
    exact mul_eq_zero_iff_left (ne_of_gt (Real.exp_pos _))

def modalFreq (M Λ : ℝ) : ℝ := Real.sqrt (Λ / M)

def modalFlow (Ω t : ℝ) (qp : ℝ × ℝ) : ℝ × ℝ :=
  (qp.1 * Real.cos (Ω * t) + (qp.2 / Ω) * Real.sin (Ω * t),
   -Ω * qp.1 * Real.sin (Ω * t) + qp.2 * Real.cos (Ω * t))

def modalEnergy (M Λ : ℝ) (qp : ℝ × ℝ) : ℝ :=
  (1 / 2) * M * qp.2 ^ 2 + (1 / 2) * Λ * qp.1 ^ 2

theorem A9_modalFreq_pos_and_sq (M Λ : ℝ) (hM : 0 < M) (hΛ : 0 < Λ) :
    0 < modalFreq M Λ ∧ (modalFreq M Λ) ^ 2 = Λ / M := by
  unfold modalFreq
  have hdiv : 0 < Λ / M := div_pos hΛ hM
  exact ⟨Real.sqrt_pos.mpr hdiv, Real.sq_sqrt hdiv.le⟩

theorem A9_modalFlow_semigroup (Ω : ℝ) (hΩ : Ω ≠ 0) :
    IsFlowSemigroup (modalFlow Ω) := by
  constructor
  · intro ⟨q, p⟩
    simp [modalFlow]
  · intro t u ⟨q, p⟩
    unfold modalFlow
    have hadd : Ω * (t + u) = Ω * t + Ω * u := by ring
    refine Prod.ext ?_ ?_ <;> simp only [hadd, Real.cos_add, Real.sin_add] <;> (field_simp [hΩ]; ring)

theorem A9_modalFlow_ode_and_energy (M Λ t : ℝ) (hM : 0 < M) (hΛ : 0 < Λ) (qp : ℝ × ℝ) :
    let Ω := modalFreq M Λ
    let qt := fun s => (modalFlow Ω s qp).1
    let pt := fun s => (modalFlow Ω s qp).2
    HasDerivAt qt (pt t) t ∧
    HasDerivAt pt (-(Λ / M) * qt t) t ∧
    M * (-(Λ / M) * qt t) + Λ * qt t = 0 ∧
    modalEnergy M Λ (modalFlow Ω t qp) = modalEnergy M Λ qp := by
  intro Ω qt pt
  rcases A9_modalFreq_pos_and_sq M Λ hM hΛ with ⟨hΩpos, hΩsq⟩
  have hΩ0 : Ω ≠ 0 := ne_of_gt hΩpos
  have hM0 : M ≠ 0 := ne_of_gt hM
  have hΛeq : Λ = M * Ω ^ 2 := by
    have hsq : Ω ^ 2 = Λ / M := hΩsq
    field_simp [hM0] at hsq ⊢
    linarith
  have hdiv : -(Λ / M) = -(Ω ^ 2) := by
    rw [hΛeq]; field_simp [hM0]
  have hlin : HasDerivAt (fun s => Ω * s) Ω t := by
    simpa [mul_comm] using (hasDerivAt_id t).const_mul Ω
  have hcos : HasDerivAt (fun s => Real.cos (Ω * s)) (-Real.sin (Ω * t) * Ω) t :=
    (Real.hasDerivAt_cos (Ω * t)).comp t hlin
  have hsin : HasDerivAt (fun s => Real.sin (Ω * s)) (Real.cos (Ω * t) * Ω) t :=
    (Real.hasDerivAt_sin (Ω * t)).comp t hlin
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp [qt, pt, modalFlow]
    convert (hcos.const_mul qp.1).add (hsin.const_mul (qp.2 / Ω)) using 1
    field_simp [hΩ0]
    try ring
  · dsimp [qt, pt, modalFlow]
    rw [hdiv]
    convert (hsin.const_mul (-Ω * qp.1)).add (hcos.const_mul qp.2) using 1
    field_simp [hΩ0]
    try ring
  · field_simp [hM0]
    ring
  · dsimp [modalEnergy, modalFlow]
    rw [hΛeq]
    have hcs := Real.sin_sq_add_cos_sq (Ω * t)
    have hid : (1 / 2) * M * (-Ω * qp.1 * Real.sin (Ω * t) + qp.2 * Real.cos (Ω * t)) ^ 2 +
        (1 / 2) * (M * Ω ^ 2) * (qp.1 * Real.cos (Ω * t) + qp.2 / Ω * Real.sin (Ω * t)) ^ 2 =
        ((1 / 2) * M * qp.2 ^ 2 + (1 / 2) * (M * Ω ^ 2) * qp.1 ^ 2) *
          ((Real.sin (Ω * t)) ^ 2 + (Real.cos (Ω * t)) ^ 2) := by
      field_simp [hΩ0]
      ring
    rw [hid, hcs, mul_one]

theorem A9_damped_dissipation_and_resonance (M Γ Λ ω : ℝ)
    (hM : 0 < M) (hΓ : 0 < Γ) (hΛ : 0 < Λ) (hω0 : 0 ≤ ω) :
    let Zsq := (Λ - M * ω ^ 2) ^ 2 + (Γ * ω) ^ 2
    0 < Zsq ∧ (Λ - M * ω ^ 2 = 0 ↔ ω = modalFreq M Λ) := by
  intro Zsq
  rcases A9_modalFreq_pos_and_sq M Λ hM hΛ with ⟨_, hΩsq⟩
  have hM0 : M ≠ 0 := ne_of_gt hM
  constructor
  · dsimp [Zsq]
    by_cases h0 : ω = 0
    · subst h0; simp; positivity
    · have hgw : Γ * ω ≠ 0 := mul_ne_zero (ne_of_gt hΓ) h0
      have hpos : 0 < (Γ * ω) ^ 2 := sq_pos_of_ne_zero hgw
      have hnonneg : 0 ≤ (Λ - M * ω ^ 2) ^ 2 := sq_nonneg _
      linarith
  · constructor
    · intro hreact
      have hw2 : ω ^ 2 = Λ / M := by
        field_simp [hM0]
        linarith
      unfold modalFreq
      rw [← hw2, Real.sqrt_sq hω0]
    · intro hωeq
      rw [hωeq, hΩsq]
      field_simp [hM0]
      ring

end
end Aquarius
