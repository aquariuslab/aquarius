import Aquarius.Channels

/-!
# Theorem A17: The ring in odd harmonics

Twelve vessels on a ring, each joined to its neighbours at distance 1, 3, and 5 by positive
couplings `oddG1 = (4 + 2√3)/3`, `oddG3 = 1/3`, `oddG5 = (4 - 2√3)/3` and to ground by a unit
coupling, form a circulant matrix `A` whose Fourier mode `m` (Theorem A9) has eigenvalue
`2 * min m (12 - m) + 1`. Its seven levels sit at `1, 3, 5, 7, 9, 11, 13` — every one odd.

When the necks and walls both carry stiffness proportional to `A`, mode `m` oscillates at
`(2 * ringLevel m + 1) * √(κn * κw)`. Two such rings sharing a compliant wall at every vessel
split every level `3 : 2` when open and `3 : 1` when held, so Theorem A16 exchanges or holds
all twelve modes on one clock opening and reads a 12-bit word in parallel.
-/

namespace Aquarius

open scoped BigOperators

/-! ### 1. Positive ring couplings -/

/-- Distance-1 ring coupling `(4 + 2√3) / 3`. -/
noncomputable def oddG1 : ℝ := (4 + 2 * Real.sqrt 3) / 3

/-- Distance-3 ring coupling `1 / 3`. -/
noncomputable def oddG3 : ℝ := 1 / 3

/-- Distance-5 ring coupling `(4 - 2√3) / 3`. -/
noncomputable def oddG5 : ℝ := (4 - 2 * Real.sqrt 3) / 3

/-- All three couplings of the odd-harmonic ring are strictly positive. -/
theorem A17_couplings_pos : 0 < oddG1 ∧ 0 < oddG3 ∧ 0 < oddG5 := by
  have hsq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hnn : 0 ≤ Real.sqrt 3 := Real.sqrt_nonneg 3
  refine ⟨?_, ?_, ?_⟩
  · unfold oddG1; linarith
  · unfold oddG3; norm_num
  · unfold oddG5; nlinarith

/-! ### 2. Odd-harmonic eigenvalues of the 12-vessel ring -/

/-- The spectral level `min(m, 12 - m) ∈ {0, …, 6}` of mode `m : Fin 12`. -/
def ringLevel (m : Fin 12) : ℕ := min m.val (12 - m.val)

/-- Real eigenvalue of mode `m : Fin 12` for the 12-vessel ring with couplings `oddG1, oddG3, oddG5`
at distances `±1, ±3, ±5` and unit ground coupling. -/
noncomputable def ringOddEig (m : Fin 12) : ℝ :=
  1 + 2 * (oddG1 * (1 - Real.cos (2 * Real.pi * (m.val : ℝ) / 12)) +
           oddG3 * (1 - Real.cos (2 * Real.pi * (3 * (m.val : ℝ)) / 12)) +
           oddG5 * (1 - Real.cos (2 * Real.pi * (5 * (m.val : ℝ)) / 12)))

private lemma cos_add_nat_mul_two_pi (x : ℝ) (k : ℕ) :
    Real.cos (x + (k : ℝ) * (2 * Real.pi)) = Real.cos x := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h : x + ((k + 1 : ℕ) : ℝ) * (2 * Real.pi) =
        (x + (k : ℝ) * (2 * Real.pi)) + 2 * Real.pi := by
      push_cast
      ring
    rw [h, Real.cos_add_two_pi, ih]

private lemma cos_two_pi_sub_arg (d m : ℕ) (hm : m ≤ 12) :
    Real.cos (2 * Real.pi * ((d : ℝ) * ((12 - m : ℕ) : ℝ)) / 12) =
      Real.cos (2 * Real.pi * ((d : ℝ) * (m : ℝ)) / 12) := by
  have h : 2 * Real.pi * ((d : ℝ) * ((12 - m : ℕ) : ℝ)) / 12 =
      -(2 * Real.pi * ((d : ℝ) * (m : ℝ)) / 12) + (d : ℝ) * (2 * Real.pi) := by
    rw [Nat.cast_sub hm]
    push_cast
    ring
  rw [h, cos_add_nat_mul_two_pi, Real.cos_neg]

private lemma ringOddEig_symm (m : Fin 12) (hm : 0 < m.val) :
    ringOddEig m = ringOddEig ⟨12 - m.val, by omega⟩ := by
  have hle : m.val ≤ 12 := le_of_lt m.isLt
  have h1 := cos_two_pi_sub_arg 1 m.val hle
  have h3 := cos_two_pi_sub_arg 3 m.val hle
  have h5 := cos_two_pi_sub_arg 5 m.val hle
  unfold ringOddEig
  dsimp only
  have e1 : 2 * Real.pi * (((12 - m.val : ℕ) : ℝ)) / 12 =
      2 * Real.pi * (((1 : ℕ) : ℝ) * ((12 - m.val : ℕ) : ℝ)) / 12 := by push_cast; ring
  have e1' : 2 * Real.pi * (m.val : ℝ) / 12 =
      2 * Real.pi * (((1 : ℕ) : ℝ) * (m.val : ℝ)) / 12 := by push_cast; ring
  have e3 : 2 * Real.pi * (3 * ((12 - m.val : ℕ) : ℝ)) / 12 =
      2 * Real.pi * (((3 : ℕ) : ℝ) * ((12 - m.val : ℕ) : ℝ)) / 12 := by push_cast; ring
  have e3' : 2 * Real.pi * (3 * (m.val : ℝ)) / 12 =
      2 * Real.pi * (((3 : ℕ) : ℝ) * (m.val : ℝ)) / 12 := by push_cast; ring
  have e5 : 2 * Real.pi * (5 * ((12 - m.val : ℕ) : ℝ)) / 12 =
      2 * Real.pi * (((5 : ℕ) : ℝ) * ((12 - m.val : ℕ) : ℝ)) / 12 := by push_cast; ring
  have e5' : 2 * Real.pi * (5 * (m.val : ℝ)) / 12 =
      2 * Real.pi * (((5 : ℕ) : ℝ) * (m.val : ℝ)) / 12 := by push_cast; ring
  rw [e1, e1', e3, e3', e5, e5', h1, h3, h5]

private lemma ringOddEig_of_val (k : ℕ) (hk : k ≤ 6) :
    ringOddEig ⟨k, by omega⟩ = 2 * (k : ℝ) + 1 := by
  have hsq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  unfold ringOddEig oddG1 oddG3 oddG5
  dsimp only
  interval_cases k
  · -- k = 0
    have e0 : 2 * Real.pi * ((0 : ℕ) : ℝ) / 12 = 0 := by ring
    have e1 : 2 * Real.pi * (3 * ((0 : ℕ) : ℝ)) / 12 = 0 := by ring
    have e2 : 2 * Real.pi * (5 * ((0 : ℕ) : ℝ)) / 12 = 0 := by ring
    rw [e0, e1, e2, Real.cos_zero]
    ring
  · -- k = 1
    have e1 : 2 * Real.pi * ((1 : ℕ) : ℝ) / 12 = Real.pi / 6 := by push_cast; ring
    have e3 : 2 * Real.pi * (3 * ((1 : ℕ) : ℝ)) / 12 = Real.pi / 2 := by push_cast; ring
    have e5 : 2 * Real.pi * (5 * ((1 : ℕ) : ℝ)) / 12 = Real.pi - Real.pi / 6 := by push_cast; ring
    rw [e1, e3, e5, Real.cos_pi_div_six, Real.cos_pi_div_two, Real.cos_pi_sub, Real.cos_pi_div_six]
    ring_nf; rw [hsq]; norm_num
  · -- k = 2
    have e1 : 2 * Real.pi * ((2 : ℕ) : ℝ) / 12 = Real.pi / 3 := by push_cast; ring
    have e3 : 2 * Real.pi * (3 * ((2 : ℕ) : ℝ)) / 12 = Real.pi := by push_cast; ring
    have e5 : 2 * Real.pi * (5 * ((2 : ℕ) : ℝ)) / 12 = -(Real.pi / 3) + 2 * Real.pi := by
      push_cast; ring
    rw [e1, e3, e5, Real.cos_pi_div_three, Real.cos_pi, Real.cos_add_two_pi, Real.cos_neg,
        Real.cos_pi_div_three]
    ring_nf
  · -- k = 3
    have e1 : 2 * Real.pi * ((3 : ℕ) : ℝ) / 12 = Real.pi / 2 := by push_cast; ring
    have e3 : 2 * Real.pi * (3 * ((3 : ℕ) : ℝ)) / 12 = -(Real.pi / 2) + 2 * Real.pi := by
      push_cast; ring
    have e5 : 2 * Real.pi * (5 * ((3 : ℕ) : ℝ)) / 12 = Real.pi / 2 + 2 * Real.pi := by
      push_cast; ring
    rw [e1, e3, e5, Real.cos_add_two_pi, Real.cos_add_two_pi, Real.cos_neg, Real.cos_pi_div_two]
    ring_nf
  · -- k = 4
    have e1 : 2 * Real.pi * ((4 : ℕ) : ℝ) / 12 = Real.pi - Real.pi / 3 := by push_cast; ring
    have e3 : 2 * Real.pi * (3 * ((4 : ℕ) : ℝ)) / 12 = 0 + 2 * Real.pi := by push_cast; ring
    have e5 : 2 * Real.pi * (5 * ((4 : ℕ) : ℝ)) / 12 =
        -(Real.pi - Real.pi / 3) + (2 : ℕ) * (2 * Real.pi) := by push_cast; ring
    rw [e1, e3, e5, Real.cos_pi_sub, Real.cos_add_two_pi, cos_add_nat_mul_two_pi, Real.cos_neg,
        Real.cos_pi_sub, Real.cos_pi_div_three, Real.cos_zero]
    ring_nf
  · -- k = 5
    have e1 : 2 * Real.pi * ((5 : ℕ) : ℝ) / 12 = Real.pi - Real.pi / 6 := by push_cast; ring
    have e3 : 2 * Real.pi * (3 * ((5 : ℕ) : ℝ)) / 12 = Real.pi / 2 + 2 * Real.pi := by
      push_cast; ring
    have e5 : 2 * Real.pi * (5 * ((5 : ℕ) : ℝ)) / 12 =
        Real.pi / 6 + (2 : ℕ) * (2 * Real.pi) := by push_cast; ring
    rw [e1, e3, e5, Real.cos_pi_sub, Real.cos_add_two_pi, cos_add_nat_mul_two_pi,
        Real.cos_pi_div_six, Real.cos_pi_div_two]
    ring_nf; rw [hsq]; norm_num
  · -- k = 6
    have e1 : 2 * Real.pi * ((6 : ℕ) : ℝ) / 12 = Real.pi := by push_cast; ring
    have e3 : 2 * Real.pi * (3 * ((6 : ℕ) : ℝ)) / 12 = Real.pi + 2 * Real.pi := by
      push_cast; ring
    have e5 : 2 * Real.pi * (5 * ((6 : ℕ) : ℝ)) / 12 =
        Real.pi + (2 : ℕ) * (2 * Real.pi) := by push_cast; ring
    rw [e1, e3, e5, Real.cos_add_two_pi, cos_add_nat_mul_two_pi, Real.cos_pi]
    ring_nf

/-- Every Fourier mode `m : Fin 12` of the ring sits at the odd eigenvalue `2 * ringLevel m + 1`,
placing the seven levels at `1, 3, 5, 7, 9, 11, 13`. -/
theorem A17_ring_odd : ∀ m : Fin 12, ringOddEig m = 2 * ringLevel m + 1 := by
  intro m
  by_cases hm : m.val ≤ 6
  · have hl : ringLevel m = m.val := by unfold ringLevel; omega
    rw [hl]
    exact ringOddEig_of_val m.val hm
  · have hm0 : 0 < m.val := by omega
    have hle : 12 - m.val ≤ 6 := by omega
    have hl : ringLevel m = 12 - m.val := by unfold ringLevel; omega
    rw [ringOddEig_symm m hm0, hl]
    exact ringOddEig_of_val (12 - m.val) hle

/-! ### 3. Circulant first row and Fourier eigenvectors -/

/-- Complex first row of the 12-vessel circulant stiffness matrix `A`:
diagonal `1 + 2(g1 + g3 + g5)`, `-g1, -g3, -g5` at distances `±1, ±3, ±5`, and `0` elsewhere. -/
noncomputable def oddRow (j : Fin 12) : ℂ :=
  match j.val with
  | 0 => ((1 + 2 * (oddG1 + oddG3 + oddG5) : ℝ) : ℂ)
  | 1 | 11 => (-(oddG1 : ℝ) : ℂ)
  | 3 | 9 => (-(oddG3 : ℝ) : ℂ)
  | 5 | 7 => (-(oddG5 : ℝ) : ℂ)
  | _ => 0

private lemma sum_fin_twelve (f : Fin 12 → ℂ) :
    ∑ j : Fin 12, f j =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]
  change f 0 + (f 1 + (f 2 + (f 3 + (f 4 + (f 5 + (f 6 + (f 7 + (f 8 + (f 9 + (f 10 + f 11)))))))))) = _
  ring

private lemma zetaRoot12_pair_sum (m d : ℕ) (hd : d ≤ 12) :
    zetaRoot 12 m ^ d + zetaRoot 12 m ^ (12 - d) =
      ((2 * Real.cos (2 * Real.pi * ((d : ℝ) * (m : ℝ)) / 12) : ℝ) : ℂ) := by
  set θ : ℝ := 2 * Real.pi * ((d : ℝ) * (m : ℝ)) / 12 with hθ
  have h1 : zetaRoot 12 m ^ d = Complex.exp ((θ : ℂ) * Complex.I) := by
    unfold zetaRoot
    rw [← Complex.exp_nat_mul]
    congr 1
    rw [hθ]
    push_cast
    ring
  have h2 : zetaRoot 12 m ^ (12 - d) = Complex.exp (((-θ : ℝ) : ℂ) * Complex.I) := by
    unfold zetaRoot
    rw [← Complex.exp_nat_mul]
    have harg : ((12 - d : ℕ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I * (m : ℂ) / ((12 : ℕ) : ℂ)) =
        ((m : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) + (((-θ : ℝ) : ℂ) * Complex.I) := by
      rw [Nat.cast_sub hd, hθ]
      push_cast
      ring
    rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I (m : ℤ), one_mul]
  rw [h1, h2, Complex.exp_mul_I, Complex.exp_mul_I]
  simp only [Complex.ofReal_neg, Complex.cos_neg, Complex.sin_neg]
  push_cast
  ring

/-- The circulant eigenvalue of `oddRow` at `zetaRoot 12 m` equals `ringOddEig m`, so by Theorem A9
(`A9_circulant_eigenvector`) every Fourier mode `m` of `A` is an eigenvector with eigenvalue
`2 * ringLevel m + 1`. -/
theorem A17_eigen (m : Fin 12) :
    circulantEigenvalue oddRow (zetaRoot 12 m.val) = (ringOddEig m : ℂ) ∧
    ∀ j : Fin 12,
      circulantApply oddRow (fourierMode (zetaRoot 12 m.val)) j =
        (2 * (ringLevel m : ℂ) + 1) * fourierMode (zetaRoot 12 m.val) j := by
  have heig : circulantEigenvalue oddRow (zetaRoot 12 m.val) = (ringOddEig m : ℂ) := by
    have hsum : circulantEigenvalue oddRow (zetaRoot 12 m.val) =
        ((1 + 2 * (oddG1 + oddG3 + oddG5) : ℝ) : ℂ) -
        (oddG1 : ℂ) * (zetaRoot 12 m.val ^ 1 + zetaRoot 12 m.val ^ 11) -
        (oddG3 : ℂ) * (zetaRoot 12 m.val ^ 3 + zetaRoot 12 m.val ^ 9) -
        (oddG5 : ℂ) * (zetaRoot 12 m.val ^ 5 + zetaRoot 12 m.val ^ 7) := by
      unfold circulantEigenvalue
      rw [sum_fin_twelve]
      change ((1 + 2 * (oddG1 + oddG3 + oddG5) : ℝ) : ℂ) * zetaRoot 12 m.val ^ 0 +
        (-(oddG1 : ℝ) : ℂ) * zetaRoot 12 m.val ^ 1 +
        0 * zetaRoot 12 m.val ^ 2 +
        (-(oddG3 : ℝ) : ℂ) * zetaRoot 12 m.val ^ 3 +
        0 * zetaRoot 12 m.val ^ 4 +
        (-(oddG5 : ℝ) : ℂ) * zetaRoot 12 m.val ^ 5 +
        0 * zetaRoot 12 m.val ^ 6 +
        (-(oddG5 : ℝ) : ℂ) * zetaRoot 12 m.val ^ 7 +
        0 * zetaRoot 12 m.val ^ 8 +
        (-(oddG3 : ℝ) : ℂ) * zetaRoot 12 m.val ^ 9 +
        0 * zetaRoot 12 m.val ^ 10 +
        (-(oddG1 : ℝ) : ℂ) * zetaRoot 12 m.val ^ 11 = _
      push_cast
      ring
    rw [hsum]
    have hp1 : zetaRoot 12 m.val ^ 1 + zetaRoot 12 m.val ^ 11 =
        ((2 * Real.cos (2 * Real.pi * (m.val : ℝ) / 12) : ℝ) : ℂ) := by
      simpa using zetaRoot12_pair_sum m.val 1 (by omega)
    have hp3 : zetaRoot 12 m.val ^ 3 + zetaRoot 12 m.val ^ 9 =
        ((2 * Real.cos (2 * Real.pi * (3 * (m.val : ℝ)) / 12) : ℝ) : ℂ) := by
      simpa using zetaRoot12_pair_sum m.val 3 (by omega)
    have hp5 : zetaRoot 12 m.val ^ 5 + zetaRoot 12 m.val ^ 7 =
        ((2 * Real.cos (2 * Real.pi * (5 * (m.val : ℝ)) / 12) : ℝ) : ℂ) := by
      simpa using zetaRoot12_pair_sum m.val 5 (by omega)
    rw [hp1, hp3, hp5]
    unfold ringOddEig
    push_cast
    ring
  refine ⟨heig, fun j => ?_⟩
  rw [A9_circulant_eigenvector oddRow (zetaRoot 12 m.val) (A9_zetaRoot_pow_N 12 m.val) j,
      heig, A17_ring_odd m]
  push_cast
  ring

/-! ### 4. Modal frequency of the doubly coupled ring -/

/-- When necks and walls both carry stiffness proportional to `A` with constants `κn, κw > 0`,
mode `m` turns at frequency `(2 * ringLevel m + 1) * √(κn * κw)`. -/
theorem A17_freq (κn κw : ℝ) (hκn : 0 < κn) (hκw : 0 < κw) (m : Fin 12) :
    Real.sqrt (κn * κw * ringOddEig m ^ 2) =
      (2 * (ringLevel m : ℝ) + 1) * Real.sqrt (κn * κw) := by
  rw [A17_ring_odd m, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity), mul_comm]

/-! ### 5–6. Simultaneous exchange on one opening and 12-bit parallel word readout -/

/-- One clock opening exchanges every mode `m : Fin 12` (`(-x₂, -x₁)` when open with
`Ωp T = 3π, Ωm T = 2π`) and holds every mode (`(-x₁, -x₂)` when held with `Ωh T = π`). -/
theorem A17_one_opening (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (x₁ x₂ : ℝ × ℝ) :
    ∀ m : Fin 12,
      pairFlow ((2 * (ringLevel m : ℝ) + 1) * Ωp) ((2 * (ringLevel m : ℝ) + 1) * Ωm) T x₁ x₂ =
        (-x₂, -x₁) ∧
      pairFlow ((2 * (ringLevel m : ℝ) + 1) * Ωp) ((2 * (ringLevel m : ℝ) + 1) * Ωh) T x₁ x₂ =
        (-x₁, -x₂) := by
  intro m
  have hodd : Odd (2 * ringLevel m + 1) := ⟨ringLevel m, rfl⟩
  have hcast : ((2 * ringLevel m + 1 : ℕ) : ℝ) = 2 * (ringLevel m : ℝ) + 1 := by
    push_cast
    ring
  refine ⟨?_, ?_⟩
  · rw [← hcast]
    exact (A16_channel_open Ωp Ωm T hp hm (2 * ringLevel m + 1) x₁ x₂).1 hodd
  · rw [← hcast, A16_channel_hold Ωp Ωh T hp hh (2 * ringLevel m + 1) x₁ x₂,
        hodd.neg_one_pow, neg_one_smul, neg_one_smul]

/-- Parallel 12-bit word readout: with the twelve ring modes as odd-harmonic channels
`2 * ringLevel m + 1` sharing controls `a`, the root of channel `m` holds `P m a`. -/
theorem A17_word (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    {k : ℕ} (a : Fin k → Bool) (x : Fin 12 → ℝ × ℝ) (P : Fin 12 → (Fin k → Bool) → Bool) :
    ∀ m : Fin 12,
      channelNet Ωp Ωm Ωh T (2 * ringLevel m + 1) k a (encodeProg (x m) (P m)) (zeroWord k) =
        encodeBit (((-1 : ℝ) ^ k) • x m) (P m a) :=
  A16_word Ωp Ωm Ωh T hp hm hh (fun m : Fin 12 => 2 * ringLevel m + 1)
    (fun m => ⟨ringLevel m, rfl⟩) a x P

end Aquarius
