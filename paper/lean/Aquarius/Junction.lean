import Aquarius.Basic
import Aquarius.TernaryAlgebra

/-!
# Theorem A10: Three-State Hydrostatic Trit Junction and Half-Open Threshold Projections
-/

namespace Aquarius
noncomputable section

open Classical

def junctionBalance (G P0 dP a b Pj : ℝ) : Prop :=
  G * (P0 + a * dP - Pj) + G * (P0 + b * dP - Pj) + G * (P0 - Pj) = 0

theorem A10_junction_solution (G P0 dP a b Pj : ℝ) (hG : G ≠ 0) :
    junctionBalance G P0 dP a b Pj ↔ Pj - P0 = ((a + b) / 3) * dP := by
  unfold junctionBalance
  have hlin : G * (P0 + a * dP - Pj) + G * (P0 + b * dP - Pj) + G * (P0 - Pj) =
      G * ((a + b) * dP - 3 * (Pj - P0)) := by ring
  rw [hlin, mul_eq_zero]
  constructor
  · intro h
    rcases h with hG0 | hval
    · exact False.elim (hG hG0)
    · linarith
  · intro h
    right
    linarith

def carryTrit (a b : Bool) : Trit :=
  ⟨a.toNat + b.toNat, by cases a <;> cases b <;> decide⟩

def junctionIncrement (dP : ℝ) (a b : Bool) : ℝ :=
  (((carryTrit a b).val : ℝ) / 3) * dP

theorem A10_trit_bijection (dP : ℝ) (hdP : 0 < dP) :
    (∀ a b : Bool, (carryTrit a b).val = (a.xor b).toNat + 2 * (a && b).toNat) ∧
    (∀ t : Trit, ∃ a b : Bool, carryTrit a b = t) ∧
    (∀ a₁ b₁ a₂ b₂ : Bool,
      (carryTrit a₁ b₁).val ≤ (carryTrit a₂ b₂).val ↔
        junctionIncrement dP a₁ b₁ ≤ junctionIncrement dP a₂ b₂) := by
  refine ⟨?_, ?_, ?_⟩
  · intro a b; cases a <;> cases b <;> decide
  · intro t
    fin_cases t
    · exact ⟨false, false, rfl⟩
    · exact ⟨false, true, rfl⟩
    · exact ⟨true, true, rfl⟩
  · intro a₁ b₁ a₂ b₂
    unfold junctionIncrement
    have hdP3 : 0 < dP / 3 := by linarith
    constructor
    · intro h
      have hcast : ((carryTrit a₁ b₁).val : ℝ) ≤ ((carryTrit a₂ b₂).val : ℝ) :=
        Nat.cast_le.mpr h
      nlinarith
    · intro h
      have hcast : ((carryTrit a₁ b₁).val : ℝ) ≤ ((carryTrit a₂ b₂).val : ℝ) := by
        nlinarith
      exact Nat.cast_le.mp hcast

def thresholdReadout (dP dPB Pc : ℝ) (a b : Bool) : ℕ :=
  if junctionIncrement dP a b + dPB < Pc then 1 else 0

theorem A10_biased_nand_iff (dP dPB Pc : ℝ) (hdP : 0 < dP) :
    (∀ a b : Bool, thresholdReadout dP dPB Pc a b = 1 - a.toNat * b.toNat) ↔
      ((1 / 3) * dP < Pc - dPB ∧ Pc - dPB ≤ (2 / 3) * dP) := by
  constructor
  · intro h
    have h01 := h false true
    have h11 := h true true
    unfold thresholdReadout junctionIncrement carryTrit at h01 h11
    simp at h01 h11
    constructor <;> linarith
  · rintro ⟨hlo, hhi⟩ a b
    unfold thresholdReadout junctionIncrement carryTrit
    cases a <;> cases b <;> simp <;> linarith

theorem A10_nand_endpoint_sharpness (dP dPB : ℝ) (hdP : 0 < dP) :
    (∀ a b : Bool, thresholdReadout dP dPB (dPB + (2 / 3) * dP) a b = 1 - a.toNat * b.toNat) ∧
    thresholdReadout dP dPB (dPB + (1 / 3) * dP) false true ≠ 1 := by
  constructor
  · exact (A10_biased_nand_iff dP dPB (dPB + (2 / 3) * dP) hdP).mpr ⟨by linarith, by linarith⟩
  · unfold thresholdReadout junctionIncrement carryTrit
    simp
    linarith

theorem A10_nand_bilateral_margin_iff (dP dPB Pc δ : ℝ) (_hdP : 0 < dP) (_hδ : 0 < δ) :
    ((∀ a b : Bool, a.toNat * b.toNat = 0 → junctionIncrement dP a b + dPB ≤ Pc - δ) ∧
     (junctionIncrement dP true true + dPB ≥ Pc + δ)) ↔
      ((1 / 3) * dP + δ ≤ Pc - dPB ∧ Pc - dPB ≤ (2 / 3) * dP - δ) := by
  constructor
  · rintro ⟨hlow, hhigh⟩
    have h01 := hlow false true (by decide)
    unfold junctionIncrement carryTrit at h01 hhigh
    simp at h01 hhigh
    constructor <;> linarith
  · rintro ⟨hlo, hhi⟩
    constructor
    · intro a b hab
      unfold junctionIncrement carryTrit
      cases a <;> cases b <;> simp at hab ⊢ <;> linarith
    · unfold junctionIncrement carryTrit
      simp
      linarith

theorem A10_biased_nor_iff (dP dPB Pc : ℝ) (_hdP : 0 < dP) :
    (∀ a b : Bool, thresholdReadout dP dPB Pc a b = (1 - a.toNat) * (1 - b.toNat)) ↔
      (0 < Pc - dPB ∧ Pc - dPB ≤ (1 / 3) * dP) := by
  constructor
  · intro h
    have h00 := h false false
    have h01 := h false true
    unfold thresholdReadout junctionIncrement carryTrit at h00 h01
    simp at h00 h01
    constructor <;> linarith
  · rintro ⟨hlo, hhi⟩ a b
    unfold thresholdReadout junctionIncrement carryTrit
    cases a <;> cases b <;> simp <;> linarith

def nandGate (a b : Bool) : Bool := !(a && b)

theorem A10_four_nand_xor_and_carry_recovery (a b : Bool) :
    let c := nandGate a b
    let d := nandGate a c
    let e := nandGate b c
    let y := nandGate d e
    y = a.xor b ∧ ((carryTrit a b).val - y.toNat) / 2 = (a && b).toNat := by
  cases a <;> cases b <;> decide

end
end Aquarius
