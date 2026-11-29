import Aquarius.Junction

/-!
# Theorem A13: One network, every function

Section 8 of the paper, *The field holds the program*.

The junction of Theorem A10, with its output restored to its bit, computes `NAND` when its Kelvin
bias lies in the `NAND` window and `NOR` when it lies in the `NOR` window. A program junction has
its inputs held at `P0` and `P0 + dP`, so its bias alone sets its bit. The network `U_n` has fixed
wiring: program junctions labeled by `v : Fin n → Bool` feed a binary tree of multiplexers, each
made of four `NAND`-window junctions, and the multiplexers at height `k + 1` select with `a k`.
For every bias vector the network reads out the program junction labeled by its input, so every
Boolean function factors through `U_n` by the preparation of the biases to its truth table.
-/

namespace Aquarius
noncomputable section

open Classical

/-- The junction of Theorem A10 with its output restored to its bit. -/
def junctionBit (dP dPB Pc : ℝ) (a b : Bool) : Bool :=
  decide (thresholdReadout dP dPB Pc a b = 1)

/-- In the `NAND` window the restored junction is the `NAND` gate. -/
theorem junctionBit_eq_nand (dP dPB Pc : ℝ) (hdP : 0 < dP)
    (hw : (1 / 3) * dP < Pc - dPB ∧ Pc - dPB ≤ (2 / 3) * dP) (a b : Bool) :
    junctionBit dP dPB Pc a b = nandGate a b := by
  have h := (A10_biased_nand_iff dP dPB Pc hdP).mpr hw a b
  unfold junctionBit nandGate
  rw [h]
  cases a <;> cases b <;> decide

/-- A program junction: its inputs are held at `P0` and `P0 + dP`. -/
def programBit (dP dPB Pc : ℝ) : Bool :=
  junctionBit dP dPB Pc false true

/-- Theorem A13(a): a program junction settles at `dP / 3` and reads `1` exactly when its bias
`Pc - dPB` exceeds `dP / 3`; it reads `1` in the `NAND` window and `0` in the `NOR` window. -/
theorem A13_program_junction (dP dPB Pc : ℝ) :
    junctionIncrement dP false true = (1 / 3) * dP ∧
    (programBit dP dPB Pc = true ↔ (1 / 3) * dP < Pc - dPB) ∧
    ((1 / 3) * dP < Pc - dPB ∧ Pc - dPB ≤ (2 / 3) * dP → programBit dP dPB Pc = true) ∧
    (0 < Pc - dPB ∧ Pc - dPB ≤ (1 / 3) * dP → programBit dP dPB Pc = false) := by
  have hinc : junctionIncrement dP false true = (1 / 3) * dP := by
    unfold junctionIncrement carryTrit
    norm_num
  have hiff : programBit dP dPB Pc = true ↔ (1 / 3) * dP < Pc - dPB := by
    unfold programBit junctionBit thresholdReadout
    rw [hinc]
    by_cases hlt : (1 / 3) * dP + dPB < Pc
    · simp only [hlt, ite_true, decide_true, true_iff]
      linarith
    · simp only [hlt, ite_false, decide_eq_true_eq]
      constructor
      · intro h
        exact absurd h (by norm_num)
      · intro h
        exact absurd (by linarith) hlt
  refine ⟨hinc, hiff, fun hw => hiff.mpr hw.1, fun hw => ?_⟩
  cases hb : programBit dP dPB Pc
  · rfl
  · have := hiff.mp hb
    linarith [hw.2]

/-- The multiplexer of four junctions:
`MUX(s, x0, x1) = NAND(NAND(x0, NAND(s, s)), NAND(x1, s))`. -/
def muxNet (dP dPB Pc : ℝ) (s x0 x1 : Bool) : Bool :=
  junctionBit dP dPB Pc (junctionBit dP dPB Pc x0 (junctionBit dP dPB Pc s s))
    (junctionBit dP dPB Pc x1 s)

/-- Four `NAND`-window junctions select: `MUX(s, x0, x1)` is `x0` at `s = 0` and `x1` at `s = 1`. -/
theorem A13_mux_select (dP dPB Pc : ℝ) (hdP : 0 < dP)
    (hw : (1 / 3) * dP < Pc - dPB ∧ Pc - dPB ≤ (2 / 3) * dP) (s x0 x1 : Bool) :
    muxNet dP dPB Pc s x0 x1 = if s then x1 else x0 := by
  unfold muxNet
  simp only [junctionBit_eq_nand dP dPB Pc hdP hw]
  cases s <;> cases x0 <;> cases x1 <;> decide

/-- The binary tree of multiplexers of height `n` over program bits labeled by `Fin n → Bool`.
The root selects with the last input bit between the subtree on labels ending in `false` and the
subtree on labels ending in `true`; the multiplexers at height `k + 1` select with `a k`. -/
def muxTree (m : Bool → Bool → Bool → Bool) :
    (n : ℕ) → ((Fin n → Bool) → Bool) → (Fin n → Bool) → Bool
  | 0, p, _ => p (fun i => Fin.elim0 i)
  | n + 1, p, a =>
      m (a (Fin.last n))
        (muxTree m n (fun v => p (Fin.snoc v false)) (Fin.init a))
        (muxTree m n (fun v => p (Fin.snoc v true)) (Fin.init a))

/-- A tree of selecting multiplexers reads out the program bit labeled by its input. -/
theorem muxTree_select (m : Bool → Bool → Bool → Bool)
    (hm : ∀ s x0 x1, m s x0 x1 = if s then x1 else x0) :
    ∀ (n : ℕ) (p : (Fin n → Bool) → Bool) (a : Fin n → Bool), muxTree m n p a = p a := by
  intro n
  induction n with
  | zero =>
    intro p a
    simp only [muxTree]
    congr 1
    funext i
    exact Fin.elim0 i
  | succ n ih =>
    intro p a
    simp only [muxTree, ih, hm]
    have key := congrArg p (Fin.snoc_init_self a)
    cases h : a (Fin.last n)
    · rw [h] at key
      simpa using key
    · rw [h] at key
      simpa using key

/-- The network `U_n`: program junctions with Kelvin biases `β v` feed the multiplexer tree,
whose junctions all carry the Kelvin bias `dPBm`. -/
def programNet (dP Pc dPBm : ℝ) (n : ℕ) (β : (Fin n → Bool) → ℝ) (a : Fin n → Bool) : Bool :=
  muxTree (muxNet dP dPBm Pc) n (fun v => programBit dP (β v) Pc) a

/-- Theorem A13(b): with fixed wiring and fixed multiplexer biases, `U_n` reads out the program
junction labeled by its input, for every bias vector of the program junctions. -/
theorem A13_network_reads_program (dP Pc dPBm : ℝ) (hdP : 0 < dP)
    (hm : (1 / 3) * dP < Pc - dPBm ∧ Pc - dPBm ≤ (2 / 3) * dP)
    (n : ℕ) (β : (Fin n → Bool) → ℝ) (a : Fin n → Bool) :
    programNet dP Pc dPBm n β a = programBit dP (β a) Pc :=
  muxTree_select _ (A13_mux_select dP dPBm Pc hdP hm) n _ a

/-- Theorem A13(c): every Boolean function of `n` inputs factors through `U_n` by the preparation
that places the program junction `v` in the `NAND` window when `f v` and in the `NOR` window
otherwise. -/
theorem A13_every_function_factors (dP Pc dPBm bNand bNor : ℝ) (hdP : 0 < dP)
    (hm : (1 / 3) * dP < Pc - dPBm ∧ Pc - dPBm ≤ (2 / 3) * dP)
    (hnand : (1 / 3) * dP < Pc - bNand ∧ Pc - bNand ≤ (2 / 3) * dP)
    (hnor : 0 < Pc - bNor ∧ Pc - bNor ≤ (1 / 3) * dP)
    (n : ℕ) (f : (Fin n → Bool) → Bool) (a : Fin n → Bool) :
    programNet dP Pc dPBm n (fun v => if f v then bNand else bNor) a = f a := by
  rw [A13_network_reads_program dP Pc dPBm hdP hm]
  cases h : f a
  · simp only [Bool.false_eq_true, ite_false]
    exact (A13_program_junction dP bNor Pc).2.2.2 hnor
  · simp only [ite_true]
    exact (A13_program_junction dP bNand Pc).2.2.1 hnand

/-- Theorem A13(c), several outputs: every map `Bool^n → Bool^m` factors through `m` copies of
`U_n`, one prepared to each output. -/
theorem A13_every_map_factors (dP Pc dPBm bNand bNor : ℝ) (hdP : 0 < dP)
    (hm : (1 / 3) * dP < Pc - dPBm ∧ Pc - dPBm ≤ (2 / 3) * dP)
    (hnand : (1 / 3) * dP < Pc - bNand ∧ Pc - bNand ≤ (2 / 3) * dP)
    (hnor : 0 < Pc - bNor ∧ Pc - bNor ≤ (1 / 3) * dP)
    (n m : ℕ) (F : (Fin n → Bool) → (Fin m → Bool)) (a : Fin n → Bool) (j : Fin m) :
    programNet dP Pc dPBm n (fun v => if F v j then bNand else bNor) a = F a j :=
  A13_every_function_factors dP Pc dPBm bNand bNor hdP hm hnand hnor n (fun v => F v j) a

end
end Aquarius
