import Aquarius.Reversible

/-!
# Theorem A15: The water runs the network

Each logical wire of Theorem A14 is realized as a dual-rail pair of vessels (`Rail := (ℝ × ℝ) × (ℝ × ℝ)`),
with `false` encoded on rail 0 and `true` encoded on rail 1. A physical controlled swap connects matching
rails of two dual-rail wires through channels driven by `pairFlow` from Theorem A14: when the control bit
is true the channels open and evolve under `pairFlow Ωs Ωd T` (`Ωs T = 2π`, `Ωd T = 3π`); when the control
bit is false the channels stay closed and evolve under `pairFlow Ωs Ωs T`.

Running the recursive network `waterNet` with these physical controlled swaps carries every encoded
program `p` to the encoding of `swapNet n a p` (with `p a` at the root), conserves the total `modalEnergy`
summed across all slots and both rails, and uncomputes cleanly when run in reverse stage order. With the
Theorem A14 tuning `k = 8κ/5` and `T = 2π/Ωs`, all four properties hold from `A14_coupled_pair_swaps`.
-/

namespace Aquarius

open scoped BigOperators

/-- A dual-rail wire: a pair of vessels (rail 0, rail 1), each with state `(q, p) : ℝ × ℝ`. -/
abbrev Rail := (ℝ × ℝ) × (ℝ × ℝ)

/-- Dual-rail encoding of a bit with fixed signal `x : ℝ × ℝ`:
`false` places `x` on rail 0 and `(0, 0)` on rail 1;
`true` places `(0, 0)` on rail 0 and `x` on rail 1. -/
def encodeBit (x : ℝ × ℝ) : Bool → Rail
  | false => (x, (0, 0))
  | true => ((0, 0), x)

/-- Slot-by-slot dual-rail encoding of a program `p : (Fin n → Bool) → Bool`. -/
def encodeProg {n : ℕ} (x : ℝ × ℝ) (p : (Fin n → Bool) → Bool) : (Fin n → Bool) → Rail :=
  fun w => encodeBit x (p w)

/-- Physical controlled swap on two dual-rail wires `u` and `v`, controlled by bit `c`.
When `c` is true, channels joining matching rails are open and run `pairFlow Ωs Ωd T`.
When `c` is false, both channels are closed and run `pairFlow Ωs Ωs T`. -/
noncomputable def waterCswap (Ωs Ωd T : ℝ) (c : Bool) (u v : Rail) : Rail × Rail :=
  let r0 := if c then pairFlow Ωs Ωd T u.1 v.1 else pairFlow Ωs Ωs T u.1 v.1
  let r1 := if c then pairFlow Ωs Ωd T u.2 v.2 else pairFlow Ωs Ωs T u.2 v.2
  ((r0.1, r1.1), (r0.2, r1.2))

theorem waterCswap_eq (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi) (hd : Ωd * T = 3 * Real.pi)
    (c : Bool) (u v : Rail) :
    waterCswap Ωs Ωd T c u v = if c then (v, u) else (u, v) := by
  cases c
  · simp only [waterCswap, Bool.false_eq_true, ite_false, A14_pair_return Ωs T hs]
  · simp only [waterCswap, ite_true, A14_pair_swap Ωs Ωd T hs hd]

theorem waterCswap_involutive (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi)
    (hd : Ωd * T = 3 * Real.pi) (c : Bool) (u v : Rail) :
    waterCswap Ωs Ωd T c (waterCswap Ωs Ωd T c u v).1 (waterCswap Ωs Ωd T c u v).2 = (u, v) := by
  rw [waterCswap_eq Ωs Ωd T hs hd, waterCswap_eq Ωs Ωd T hs hd]
  cases c <;> rfl

/-- On encoded bits, the physical controlled swap equals the encoding of the logical `cswap`:
open (`true`) it exchanges the two encoded bits, and closed (`false`) it returns them. -/
theorem A15_rail_cswap (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi) (hd : Ωd * T = 3 * Real.pi)
    (x : ℝ × ℝ) (c a b : Bool) :
    waterCswap Ωs Ωd T c (encodeBit x a) (encodeBit x b) =
      (encodeBit x (cswap (c, a, b)).2.1, encodeBit x (cswap (c, a, b)).2.2) ∧
    waterCswap Ωs Ωd T true (encodeBit x a) (encodeBit x b) = (encodeBit x b, encodeBit x a) ∧
    waterCswap Ωs Ωd T false (encodeBit x a) (encodeBit x b) = (encodeBit x a, encodeBit x b) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [waterCswap_eq Ωs Ωd T hs hd]
    cases c <;> rfl
  · rw [waterCswap_eq Ωs Ωd T hs hd]
    rfl
  · rw [waterCswap_eq Ωs Ωd T hs hd]
    rfl

/-- The physical network on `2^n` dual-rail slots, defined by the same recursion as `swapNet`
with each logical `cswap` replaced by `waterCswap`. -/
noncomputable def waterNet (Ωs Ωd T : ℝ) :
    (n : ℕ) → (Fin n → Bool) → ((Fin n → Bool) → Rail) → ((Fin n → Bool) → Rail)
  | 0, _, state => state
  | n + 1, a, state => fun w =>
      if Fin.init w = zeroWord n then
        let u := waterNet Ωs Ωd T n (Fin.init a) (fun v => state (Fin.snoc v false)) (zeroWord n)
        let v := waterNet Ωs Ωd T n (Fin.init a) (fun v => state (Fin.snoc v true)) (zeroWord n)
        if w (Fin.last n) then
          (waterCswap Ωs Ωd T (a (Fin.last n)) u v).2
        else
          (waterCswap Ωs Ωd T (a (Fin.last n)) u v).1
      else
        waterNet Ωs Ωd T n (Fin.init a) (fun v => state (Fin.snoc v (w (Fin.last n)))) (Fin.init w)

/-- The physical network carries the encoded program `p` to the encoding of `swapNet n a p`;
in particular, the root pair carries the encoding of `p a`. -/
theorem A15_net_runs (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi) (hd : Ωd * T = 3 * Real.pi) :
    ∀ (n : ℕ) (a : Fin n → Bool) (x : ℝ × ℝ) (p : (Fin n → Bool) → Bool),
      waterNet Ωs Ωd T n a (encodeProg x p) = encodeProg x (swapNet n a p) ∧
      waterNet Ωs Ωd T n a (encodeProg x p) (zeroWord n) = encodeBit x (p a) := by
  have hruns : ∀ (n : ℕ) (a : Fin n → Bool) (x : ℝ × ℝ) (p : (Fin n → Bool) → Bool),
      waterNet Ωs Ωd T n a (encodeProg x p) = encodeProg x (swapNet n a p) := by
    intro n
    induction n with
    | zero =>
      intro a x p
      rfl
    | succ n ih =>
      intro a x p
      funext w
      by_cases h : Fin.init w = zeroWord n
      · have h0 : waterNet Ωs Ωd T n (Fin.init a)
            (fun v => encodeBit x (p (Fin.snoc v false))) (zeroWord n) =
            encodeBit x (swapNet n (Fin.init a) (fun v => p (Fin.snoc v false)) (zeroWord n)) :=
          congrFun (ih (Fin.init a) x (fun v => p (Fin.snoc v false))) (zeroWord n)
        have h1 : waterNet Ωs Ωd T n (Fin.init a)
            (fun v => encodeBit x (p (Fin.snoc v true))) (zeroWord n) =
            encodeBit x (swapNet n (Fin.init a) (fun v => p (Fin.snoc v true)) (zeroWord n)) :=
          congrFun (ih (Fin.init a) x (fun v => p (Fin.snoc v true))) (zeroWord n)
        simp only [waterNet, encodeProg, swapNet, h, ite_true]
        rw [h0, h1, (A15_rail_cswap Ωs Ωd T hs hd x _ _ _).1]
        cases w (Fin.last n) <;> rfl
      · simp only [waterNet, encodeProg, swapNet, h, ite_false]
        exact congrFun (ih (Fin.init a) x (fun v => p (Fin.snoc v (w (Fin.last n))))) (Fin.init w)
  intro n a x p
  refine ⟨hruns n a x p, ?_⟩
  rw [hruns n a x p]
  simp only [encodeProg, A14_net_root]

/-- The physical network permutes its `2^n` dual-rail slots by a bijection `σ`. -/
theorem waterNet_perm (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi) (hd : Ωd * T = 3 * Real.pi) :
    ∀ (n : ℕ) (a : Fin n → Bool),
      ∃ σ : (Fin n → Bool) → (Fin n → Bool), Function.Bijective σ ∧
        ∀ state : (Fin n → Bool) → Rail, waterNet Ωs Ωd T n a state = state ∘ σ := by
  intro n
  induction n with
  | zero =>
    intro a
    exact ⟨id, Function.bijective_id, fun _ => rfl⟩
  | succ n ih =>
    intro a
    obtain ⟨σ, hσ, hnet⟩ := ih (Fin.init a)
    let s := a (Fin.last n)
    let τ : (Fin (n + 1) → Bool) → (Fin (n + 1) → Bool) := fun w =>
      if Fin.init w = zeroWord n then Fin.snoc (σ (zeroWord n)) (xor (w (Fin.last n)) s)
      else Fin.snoc (σ (Fin.init w)) (w (Fin.last n))
    refine ⟨τ, ?_, ?_⟩
    · rw [← Finite.injective_iff_bijective]
      intro w1 w2 h
      have e1 := Fin.snoc_init_self w1
      have e2 := Fin.snoc_init_self w2
      by_cases h1 : Fin.init w1 = zeroWord n <;> by_cases h2 : Fin.init w2 = zeroWord n <;>
        simp only [τ, h1, h2, ite_true, ite_false] at h
      · obtain ⟨-, hx⟩ := snoc_inj_bool h
        have hl : w1 (Fin.last n) = w2 (Fin.last n) := by
          cases hw1 : w1 (Fin.last n) <;> cases hw2 : w2 (Fin.last n) <;> cases hs' : s <;>
            simp_all
        rw [← e1, ← e2, h1, h2, hl]
      · obtain ⟨hs', -⟩ := snoc_inj_bool h
        exact absurd (hσ.1 hs').symm h2
      · obtain ⟨hs', -⟩ := snoc_inj_bool h
        exact absurd (hσ.1 hs') h1
      · obtain ⟨hs', hx⟩ := snoc_inj_bool h
        rw [← e1, ← e2, hσ.1 hs', hx]
    · intro state
      funext w
      simp only [Function.comp_apply, τ]
      by_cases h1 : Fin.init w = zeroWord n
      · simp only [waterNet, h1, ite_true]
        rw [waterCswap_eq Ωs Ωd T hs hd, hnet, hnet]
        simp only [Function.comp_apply]
        cases hw : w (Fin.last n) <;> cases ha : a (Fin.last n) <;> simp [s, ha]
      · simp only [waterNet, h1, ite_false]
        rw [hnet]
        rfl

/-- Total `modalEnergy` over all `2^n` slots and both rails, for fixed mass `M` and stiffness `k`. -/
noncomputable def totalEnergy {n : ℕ} (M k : ℝ) (state : (Fin n → Bool) → Rail) : ℝ :=
  ∑ w : Fin n → Bool, (modalEnergy M k (state w).1 + modalEnergy M k (state w).2)

/-- The total `modalEnergy` summed over every slot and both rails is conserved by `waterNet`. -/
theorem A15_energy (Ωs Ωd T M k : ℝ) (hs : Ωs * T = 2 * Real.pi) (hd : Ωd * T = 3 * Real.pi)
    (n : ℕ) (a : Fin n → Bool) (state : (Fin n → Bool) → Rail) :
    totalEnergy M k (waterNet Ωs Ωd T n a state) = totalEnergy M k state := by
  obtain ⟨σ, hσ, hnet⟩ := waterNet_perm Ωs Ωd T hs hd n a
  simp only [totalEnergy, hnet, Function.comp_apply]
  exact hσ.sum_comp (fun w => modalEnergy M k (state w).1 + modalEnergy M k (state w).2)

/-- Top-level physical controlled swap acting on the two root slots
`Fin.snoc (zeroWord n) false` and `Fin.snoc (zeroWord n) true`. -/
noncomputable def topWaterSwap (Ωs Ωd T : ℝ) (n : ℕ) (c : Bool)
    (state : (Fin (n + 1) → Bool) → Rail) : (Fin (n + 1) → Bool) → Rail :=
  fun w =>
    if Fin.init w = zeroWord n then
      let res := waterCswap Ωs Ωd T c
        (state (Fin.snoc (zeroWord n) false))
        (state (Fin.snoc (zeroWord n) true))
      if w (Fin.last n) then res.2 else res.1
    else state w

theorem topWaterSwap_involutive (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi)
    (hd : Ωd * T = 3 * Real.pi) (n : ℕ) (c : Bool) (state : (Fin (n + 1) → Bool) → Rail) :
    topWaterSwap Ωs Ωd T n c (topWaterSwap Ωs Ωd T n c state) = state := by
  funext w
  by_cases h : Fin.init w = zeroWord n
  · have h_inv := waterCswap_involutive Ωs Ωd T hs hd c
      (state (Fin.snoc (zeroWord n) false)) (state (Fin.snoc (zeroWord n) true))
    simp only [topWaterSwap, h, ite_true, Fin.init_snoc, Fin.snoc_last, Bool.false_eq_true, ite_false]
    rw [h_inv]
    have key := congrArg state (Fin.snoc_init_self w)
    rw [h] at key
    cases hw : w (Fin.last n)
    · simp only [Bool.false_eq_true, ite_false]
      rw [hw] at key
      exact key
    · simp only [ite_true]
      rw [hw] at key
      exact key
  · simp only [topWaterSwap, h, ite_false]

theorem waterNet_succ_eq (Ωs Ωd T : ℝ) (n : ℕ) (a : Fin (n + 1) → Bool)
    (state : (Fin (n + 1) → Bool) → Rail) :
    waterNet Ωs Ωd T (n + 1) a state =
      topWaterSwap Ωs Ωd T n (a (Fin.last n))
        (fun w => waterNet Ωs Ωd T n (Fin.init a)
          (fun v => state (Fin.snoc v (w (Fin.last n)))) (Fin.init w)) := by
  funext w
  by_cases h : Fin.init w = zeroWord n
  · simp only [waterNet, topWaterSwap, h, ite_true, Fin.init_snoc, Fin.snoc_last]
  · simp only [waterNet, topWaterSwap, h, ite_false]

/-- The physical network with its stages run in reverse order: first the top controlled swap,
then the reverse networks on the two subtrees. -/
noncomputable def waterNetRev (Ωs Ωd T : ℝ) :
    (n : ℕ) → (Fin n → Bool) → ((Fin n → Bool) → Rail) → ((Fin n → Bool) → Rail)
  | 0, _, state => state
  | n + 1, a, state =>
      let state' := topWaterSwap Ωs Ωd T n (a (Fin.last n)) state
      fun w =>
        waterNetRev Ωs Ωd T n (Fin.init a)
          (fun v => state' (Fin.snoc v (w (Fin.last n)))) (Fin.init w)

/-- Each physical controlled swap is its own inverse, and running the stages of `waterNet`
in reverse order (`waterNetRev`) returns any physical state — and in particular any encoded
program — unchanged. -/
theorem A15_uncompute (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi) (hd : Ωd * T = 3 * Real.pi)
    (n : ℕ) (a : Fin n → Bool) :
    (∀ c, Function.Involutive (fun uv : Rail × Rail => waterCswap Ωs Ωd T c uv.1 uv.2)) ∧
    (∀ state : (Fin n → Bool) → Rail,
      waterNetRev Ωs Ωd T n a (waterNet Ωs Ωd T n a state) = state) ∧
    (∀ (x : ℝ × ℝ) (p : (Fin n → Bool) → Bool),
      waterNetRev Ωs Ωd T n a (waterNet Ωs Ωd T n a (encodeProg x p)) = encodeProg x p) := by
  have hrev : ∀ (m : ℕ) (b : Fin m → Bool) (state : (Fin m → Bool) → Rail),
      waterNetRev Ωs Ωd T m b (waterNet Ωs Ωd T m b state) = state := by
    intro m
    induction m with
    | zero =>
      intro b state
      rfl
    | succ m ih =>
      intro b state
      funext w
      dsimp only [waterNetRev]
      rw [waterNet_succ_eq, topWaterSwap_involutive Ωs Ωd T hs hd]
      simp only [Fin.snoc_last, Fin.init_snoc]
      change waterNetRev Ωs Ωd T m (Fin.init b)
          (waterNet Ωs Ωd T m (Fin.init b)
            (fun v' : Fin m → Bool => state (Fin.snoc v' (w (Fin.last m)))))
          (Fin.init w) = state w
      rw [ih]
      exact congrArg state (Fin.snoc_init_self w)
  refine ⟨?_, hrev n a, fun x p => hrev n a (encodeProg x p)⟩
  intro c ⟨u, v⟩
  exact waterCswap_involutive Ωs Ωd T hs hd c u v

/-- With mass `M > 0`, coupling `κ > 0`, ground stiffness `k = 8κ/5`, and duration `T = 2π/Ωs`,
all Theorem A15 results hold from `A14_coupled_pair_swaps`. -/
theorem A15_tuned (M κ : ℝ) (hM : 0 < M) (hκ : 0 < κ) :
    let k := 8 * κ / 5
    let Ωs := modalFreq M k
    let Ωd := modalFreq M (k + 2 * κ)
    let T := 2 * Real.pi / Ωs
    (∀ (x : ℝ × ℝ) (c a b : Bool),
      waterCswap Ωs Ωd T c (encodeBit x a) (encodeBit x b) =
        (encodeBit x (cswap (c, a, b)).2.1, encodeBit x (cswap (c, a, b)).2.2) ∧
      waterCswap Ωs Ωd T true (encodeBit x a) (encodeBit x b) = (encodeBit x b, encodeBit x a) ∧
      waterCswap Ωs Ωd T false (encodeBit x a) (encodeBit x b) = (encodeBit x a, encodeBit x b)) ∧
    (∀ (n : ℕ) (a : Fin n → Bool) (x : ℝ × ℝ) (p : (Fin n → Bool) → Bool),
      waterNet Ωs Ωd T n a (encodeProg x p) = encodeProg x (swapNet n a p) ∧
      waterNet Ωs Ωd T n a (encodeProg x p) (zeroWord n) = encodeBit x (p a)) ∧
    (∀ (n : ℕ) (a : Fin n → Bool) (state : (Fin n → Bool) → Rail),
      totalEnergy M k (waterNet Ωs Ωd T n a state) = totalEnergy M k state) ∧
    (∀ (n : ℕ) (a : Fin n → Bool),
      (∀ c, Function.Involutive (fun uv : Rail × Rail => waterCswap Ωs Ωd T c uv.1 uv.2)) ∧
      (∀ state : (Fin n → Bool) → Rail,
        waterNetRev Ωs Ωd T n a (waterNet Ωs Ωd T n a state) = state) ∧
      (∀ (x : ℝ × ℝ) (p : (Fin n → Bool) → Bool),
        waterNetRev Ωs Ωd T n a (waterNet Ωs Ωd T n a (encodeProg x p)) = encodeProg x p)) := by
  intro k Ωs Ωd T
  have hk : 0 < k := by dsimp only [k]; positivity
  have hpos : 0 < Ωs := (A9_modalFreq_pos_and_sq M k hM hk).1
  have hΩs0 : Ωs ≠ 0 := ne_of_gt hpos
  have hratio : Ωd = (3 / 2) * Ωs := (A14_coupled_pair_swaps M κ hM hκ (0, 0) (0, 0)).1
  have hs : Ωs * T = 2 * Real.pi := by
    dsimp only [T]
    field_simp [hΩs0]
  have hd : Ωd * T = 3 * Real.pi := by
    dsimp only [T]
    rw [hratio]
    field_simp [hΩs0]
  exact ⟨A15_rail_cswap Ωs Ωd T hs hd,
    A15_net_runs Ωs Ωd T hs hd,
    A15_energy Ωs Ωd T M k hs hd,
    A15_uncompute Ωs Ωd T hs hd⟩

end Aquarius
