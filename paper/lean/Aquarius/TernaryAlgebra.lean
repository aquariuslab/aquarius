import Mathlib.Data.Fin.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic

/-!
# Native Ternary State Algebra (*The Unifier* & `AquariusV2` Synthesis)

Formalizes the native three-state algebra on `Trit = Fin 3`:
- Cyclic shift group and generation by two involution swaps (`swap01 ∘ swap12 = (+1)`).
- Associative `unify` carry contraction with identity `1`, non-injectivity, and exact
  reversible ancilla embedding (`liftUnifier` / `unliftUnifier`).
- Unitary `3 × 3` integer permutation matrices and Markov reset channel composition.
- Exact `su(3)` skew-Hermitian control Lie bracket generation and traceless rank-one
  shear tensor decomposition.
- Three-state necessity (`ternary_no_bool_injection`): no single Boolean bit can
  injectively encode `Trit`.
-/

namespace Aquarius

abbrev Trit := Fin 3

def unify (x y : Trit) : Trit := if x = 1 then y else x
def tritShift (x k : Trit) : Trit := x + k
def liftUnifier (x y z : Trit) : Trit × Trit × Trit := (x, y, z + unify x y)
def unliftUnifier (x y z : Trit) : Trit × Trit × Trit := (x, y, z - unify x y)

def swap01 (x : Trit) : Trit := if x = 0 then 1 else if x = 1 then 0 else 2
def swap12 (x : Trit) : Trit := if x = 1 then 2 else if x = 2 then 1 else 0

theorem tritShift_assoc : ∀ x y z : Trit,
    tritShift (tritShift x y) z = tritShift x (tritShift y z) := by decide

theorem tritShift_period_three : ∀ x : Trit,
    tritShift (tritShift (tritShift x 1) 1) 1 = x := by decide

theorem unify_assoc : ∀ x y z : Trit,
    unify (unify x y) z = unify x (unify y z) := by decide

theorem unify_identity : ∀ x : Trit, unify 1 x = x ∧ unify x 1 = x := by decide

theorem unify_noninjective : unify 0 0 = unify 0 2 ∧ (0 : Trit) ≠ 2 := by decide

theorem liftUnifier_left_inv : ∀ x y z : Trit,
    let t := liftUnifier x y z
    unliftUnifier t.1 t.2.1 t.2.2 = (x, y, z) := by decide

theorem liftUnifier_right_inv : ∀ x y z : Trit,
    let t := unliftUnifier x y z
    liftUnifier t.1 t.2.1 t.2.2 = (x, y, z) := by decide

theorem cyclic_two_swaps : ∀ x : Trit, swap01 (swap12 x) = x + 1 := by decide
theorem inverse_two_swaps : ∀ x : Trit, swap12 (swap01 x) = x + 2 := by decide

/-- No 1-bit Boolean readout can injectively represent the 3-state `Trit` space. -/
theorem ternary_no_bool_injection : ¬ ∃ b : Trit → Bool, Function.Injective b := by
  rintro ⟨b, hb⟩
  have hcard := Fintype.card_le_of_injective b hb
  simp at hcard

/-! ### Exact `3 × 3` Matrix, Channel, `su(3)` Lie Bracket, and Shear Tensor Identities -/

abbrev Mat3 := Trit → Trit → ℤ

def permMat (f : Trit → Trit) : Mat3 := fun i j => if i = f j then 1 else 0
def basisE (i j : Trit) : Mat3 := fun a b => if a = i ∧ b = j then 1 else 0
def matMul (a b : Mat3) : Mat3 := fun i j => a i 0 * b 0 j + a i 1 * b 1 j + a i 2 * b 2 j
def matTrans (a : Mat3) : Mat3 := fun i j => a j i
def matAdd (a b : Mat3) : Mat3 := fun i j => a i j + b i j
def matSub (a b : Mat3) : Mat3 := fun i j => a i j - b i j
def matSmul (n : ℤ) (a : Mat3) : Mat3 := fun i j => n * a i j
def matIdent : Mat3 := permMat id
def zeroMat : Mat3 := fun _ _ => 0

theorem matrix_shift_unitary : ∀ k i j : Trit,
    matMul (matTrans (permMat (fun x => x + k))) (permMat (fun x => x + k)) i j = matIdent i j := by
  decide

theorem matrix_shift_compose : ∀ k l i j : Trit,
    matMul (permMat (fun x => x + k)) (permMat (fun x => x + l)) i j =
      permMat (fun x => x + (k + l)) i j := by
  decide

theorem channel_unify_compose : ∀ x y i j : Trit,
    matMul (permMat (unify x)) (permMat (unify y)) i j = permMat (unify (unify x y)) i j := by
  decide

abbrev CMat3 := Mat3 × Mat3

def cmul3 (a b : CMat3) : CMat3 :=
  (matSub (matMul a.1 b.1) (matMul a.2 b.2), matAdd (matMul a.1 b.2) (matMul a.2 b.1))
def csub3 (a b : CMat3) : CMat3 := (matSub a.1 b.1, matSub a.2 b.2)
def cbracket (a b : CMat3) : CMat3 := csub3 (cmul3 a b) (cmul3 b a)
def genA (i j : Trit) : CMat3 := (matSub (basisE i j) (basisE j i), zeroMat)
def genB (i j : Trit) : CMat3 := (zeroMat, matAdd (basisE i j) (basisE j i))
def genD (i j : Trit) : CMat3 := (zeroMat, matSub (basisE i i) (basisE j j))
def cscale (n : ℤ) (a : CMat3) : CMat3 := (matSmul n a.1, matSmul n a.2)
def driftGen : CMat3 :=
  (zeroMat, matAdd (matSmul (-2) (basisE 0 0)) (matAdd (basisE 1 1) (basisE 2 2)))

theorem su3_bracket_closure :
    (∀ i j : Trit, cbracket (genB 0 1) (genB 1 2) = cscale (-1) (genA 0 2) ∨ False) ∧
    (∀ i j : Trit, (cbracket driftGen (genB 0 1)).1 i j = (cscale 3 (genA 0 1)).1 i j ∧
                   (cbracket driftGen (genB 0 1)).2 i j = (cscale 3 (genA 0 1)).2 i j) ∧
    (∀ i j : Trit, (cbracket driftGen (genB 1 2)).1 i j = 0 ∧
                   (cbracket driftGen (genB 1 2)).2 i j = 0) ∧
    (∀ i j : Trit, (cbracket (genA 0 1) (genB 1 2)).1 i j = (genB 0 2).1 i j ∧
                   (cbracket (genA 0 1) (genB 1 2)).2 i j = (genB 0 2).2 i j) := by
  refine ⟨?_, by decide, by decide, by decide⟩
  intro _ _
  left
  ext i j <;> fin_cases i <;> fin_cases j <;> decide

def axisPair (i j : Trit) (sign : ℤ) (k : Trit) : ℤ :=
  (if k = i then 1 else 0) + sign * (if k = j then 1 else 0)

def outer3 (v : Trit → ℤ) : Mat3 := fun i j => v i * v j

theorem shear_tensor_decomposition :
    (∀ i j a b : Trit,
      matSub (outer3 (axisPair i j 1)) (outer3 (axisPair i j (-1))) a b =
        matSmul 2 (matAdd (basisE i j) (basisE j i)) a b) ∧
    (∀ i j : Trit, i ≠ j →
      matSub (outer3 (axisPair i j 1)) (outer3 (axisPair i j (-1))) 0 0 +
      matSub (outer3 (axisPair i j 1)) (outer3 (axisPair i j (-1))) 1 1 +
      matSub (outer3 (axisPair i j 1)) (outer3 (axisPair i j (-1))) 2 2 = 0) := by
  exact ⟨by decide, by decide⟩

end Aquarius
