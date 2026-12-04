import Aquarius.OddRing

/-!
# Theorem A19: Switching at rest

Changing a spring's stiffness from `K` to `K'` at fixed displacement `q` does work
`switchWork K K' q = (K' - K) * q ^ 2 / 2`, which vanishes when `q = 0` (`atRest`).

Under the single-clock tuning of Theorem A16 (`Ωp * T = 3π`, `Ωm * T = 2π`, `Ωh * T = π`), both
the open and held `pairFlow` gates at every harmonic `n` map vessels with zero displacement to
vessels with zero displacement. Encoding every bit with a purely velocity-peaked signal `(0, u)`
therefore keeps every slot and rail of `channelNet` at rest at both gate boundaries, so switching
the wall stiffness at the input and output of `channelNet` does zero work. Across `N` odd-harmonic
channels sharing the controls `a` — and in particular across all twelve modes of the odd-harmonic
ring of Theorem A17 — the channel network together with arbitrary stiffness switches at its start
and end conserves total energy exactly.
-/

namespace Aquarius

open scoped BigOperators

/-! ### 1. Spring energy and switch work -/

/-- Elastic potential energy `K q² / 2` of a spring of stiffness `K` at displacement `q`. -/
noncomputable def springEnergy (K q : ℝ) : ℝ :=
  K * q ^ 2 / 2

/-- Work done in changing a spring's stiffness from `K` to `K'` at fixed displacement `q`. -/
noncomputable def switchWork (K K' q : ℝ) : ℝ :=
  springEnergy K' q - springEnergy K q

/-- Switching stiffness from `K` to `K'` at displacement `q` does work `(K' - K) q² / 2`. -/
theorem A19_switch_work (K K' q : ℝ) :
    switchWork K K' q = (K' - K) * q ^ 2 / 2 := by
  unfold switchWork springEnergy
  ring

/-- Switching stiffness at zero displacement (`q = 0`) does no work. -/
theorem A19_switch_at_rest (K K' : ℝ) :
    switchWork K K' 0 = 0 := by
  rw [A19_switch_work]
  ring

/-! ### 2. Single-gate preservation of zero displacement -/

/-- A vessel state `(q, v) : ℝ × ℝ` is at rest (zero displacement) when `q = 0`. -/
def atRest (x : ℝ × ℝ) : Prop :=
  x.1 = 0

/-- Under the Theorem A16 tuning (`Ωp T = 3π`, `Ωm T = 2π`, `Ωh T = π`), both the open and held
harmonic gates preserve zero displacement at every harmonic `n : ℕ`. -/
theorem A19_gate_keeps_rest (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (x₁ x₂ : ℝ × ℝ) (h₁ : atRest x₁) (h₂ : atRest x₂) :
    (atRest (pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωm) T x₁ x₂).1 ∧
     atRest (pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωm) T x₁ x₂).2) ∧
    (atRest (pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωh) T x₁ x₂).1 ∧
     atRest (pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωh) T x₁ x₂).2) := by
  unfold atRest at h₁ h₂ ⊢
  constructor
  · rcases Nat.even_or_odd n with hn | hn
    · rw [(A16_channel_open Ωp Ωm T hp hm n x₁ x₂).2 hn]
      exact ⟨h₁, h₂⟩
    · rw [(A16_channel_open Ωp Ωm T hp hm n x₁ x₂).1 hn]
      exact ⟨by simp [h₂], by simp [h₁]⟩
  · rw [A16_channel_hold Ωp Ωh T hp hh n x₁ x₂]
    exact ⟨by simp [h₁], by simp [h₂]⟩

/-! ### 3. Channel network preservation of zero displacement -/

/-- A dual-rail wire `r : Rail` is at rest when both of its vessels have zero displacement. -/
def railAtRest (r : Rail) : Prop :=
  atRest r.1 ∧ atRest r.2

private lemma encodeBit_atRest (u : ℝ) (b : Bool) :
    railAtRest (encodeBit (0, u) b) := by
  cases b <;> simp [railAtRest, atRest, encodeBit]

private lemma encodeProg_atRest {k : ℕ} (u : ℝ) (p : (Fin k → Bool) → Bool) (w : Fin k → Bool) :
    railAtRest (encodeProg (0, u) p w) :=
  encodeBit_atRest u (p w)

/-- For odd `n`, the Theorem A16 tuning, and any velocity-peaked encoding `(0, u)`, every slot
at the output of `channelNet` has both rails at rest. -/
theorem A19_net_keeps_rest (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Odd n) (k : ℕ) (a : Fin k → Bool) (u : ℝ) (p : (Fin k → Bool) → Bool) :
    ∀ w : Fin k → Bool,
      railAtRest (channelNet Ωp Ωm Ωh T n k a (encodeProg (0, u) p) w) := by
  obtain ⟨⟨ε, -, hnet⟩, -⟩ :=
    A16_channel_net Ωp Ωm Ωh T hp hm hh n hn k a (0, u) p
  intro w
  rw [hnet w]
  have hsmul : ε w • ((0 : ℝ), u) = (0, ε w * u) := by
    ext <;> simp
  rw [hsmul]
  exact encodeBit_atRest (ε w * u) (swapNet k a p w)

/-! ### 4. Zero switch work at both gate boundaries -/

private lemma sum_switchWork_of_atRest {k : ℕ} (K K' : ℝ) (s : (Fin k → Bool) → Rail)
    (hs : ∀ w, railAtRest (s w)) :
    ∑ w : Fin k → Bool, (switchWork K K' (s w).1.1 + switchWork K K' (s w).2.1) = 0 := by
  refine Finset.sum_eq_zero fun w _ => ?_
  obtain ⟨h1, h2⟩ := hs w
  rw [h1, h2, A19_switch_at_rest, add_zero]

/-- Switching stiffness from `K` to `K'` does zero total work across all slots and both rails,
both at the input and at the output of `channelNet`. -/
theorem A19_no_switch_work (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Odd n) (k : ℕ) (a : Fin k → Bool) (u : ℝ) (p : (Fin k → Bool) → Bool)
    (K K' : ℝ) :
    let sIn := encodeProg (0, u) p
    let sOut := channelNet Ωp Ωm Ωh T n k a sIn
    (∑ w : Fin k → Bool, (switchWork K K' (sIn w).1.1 + switchWork K K' (sIn w).2.1) = 0) ∧
    (∑ w : Fin k → Bool, (switchWork K K' (sOut w).1.1 + switchWork K K' (sOut w).2.1) = 0) := by
  intro sIn sOut
  exact ⟨sum_switchWork_of_atRest K K' sIn (encodeProg_atRest u p),
    sum_switchWork_of_atRest K K' sOut (A19_net_keeps_rest Ωp Ωm Ωh T hp hm hh n hn k a u p)⟩

/-! ### 5. Exact energy conservation through network and stiffness switches -/

private lemma modalEnergy_switch (M Λ Λ' : ℝ) (qp : ℝ × ℝ) :
    modalEnergy M Λ' qp = modalEnergy M Λ qp + switchWork Λ Λ' qp.1 := by
  unfold modalEnergy switchWork springEnergy
  ring

private lemma totalEnergy_switch {k : ℕ} (M Λ Λ' : ℝ) (s : (Fin k → Bool) → Rail) :
    totalEnergy M Λ' s =
      totalEnergy M Λ s +
        ∑ w : Fin k → Bool, (switchWork Λ Λ' (s w).1.1 + switchWork Λ Λ' (s w).2.1) := by
  unfold totalEnergy
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [modalEnergy_switch M Λ Λ' (s w).1, modalEnergy_switch M Λ Λ' (s w).2]
  ring

/-- For `N` odd-harmonic channels sharing controls `a` and encoded at rest with signals `(0, u j)`,
switching the wall from stiffnesses `Λ₀` to `Λ` at the start of the network and from `Λ` to `Λ₁`
at the end does zero work and conserves total `modalEnergy` across all channels, slots, and rails
exactly. -/
theorem A19_energy_through_switches (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    {N k : ℕ} (h : Fin N → ℕ) (hodd : ∀ j, Odd (h j))
    (M Λ₀ Λ Λ₁ : Fin N → ℝ) (a : Fin k → Bool)
    (u : Fin N → ℝ) (P : Fin N → (Fin k → Bool) → Bool) :
    let sIn := fun j => encodeProg (0, u j) (P j)
    let sOut := fun j => channelNet Ωp Ωm Ωh T (h j) k a (sIn j)
    let workIn := ∑ j : Fin N, ∑ w : Fin k → Bool,
      (switchWork (Λ₀ j) (Λ j) (sIn j w).1.1 + switchWork (Λ₀ j) (Λ j) (sIn j w).2.1)
    let workOut := ∑ j : Fin N, ∑ w : Fin k → Bool,
      (switchWork (Λ j) (Λ₁ j) (sOut j w).1.1 + switchWork (Λ j) (Λ₁ j) (sOut j w).2.1)
    workIn = 0 ∧
    workOut = 0 ∧
    (∑ j : Fin N, totalEnergy (M j) (Λ₁ j) (sOut j)) =
      (∑ j : Fin N, totalEnergy (M j) (Λ₀ j) (sIn j)) + workIn + workOut ∧
    (∑ j : Fin N, totalEnergy (M j) (Λ₁ j) (sOut j)) =
      ∑ j : Fin N, totalEnergy (M j) (Λ₀ j) (sIn j) := by
  intro sIn sOut workIn workOut
  have hworkIn : workIn = 0 := by
    refine Finset.sum_eq_zero fun j _ => ?_
    exact (A19_no_switch_work Ωp Ωm Ωh T hp hm hh (h j) (hodd j) k a (u j) (P j) (Λ₀ j) (Λ j)).1
  have hworkOut : workOut = 0 := by
    refine Finset.sum_eq_zero fun j _ => ?_
    exact (A19_no_switch_work Ωp Ωm Ωh T hp hm hh (h j) (hodd j) k a (u j) (P j) (Λ j) (Λ₁ j)).2
  have hnet :
      (∑ j : Fin N, totalEnergy (M j) (Λ j) (sOut j)) =
        ∑ j : Fin N, totalEnergy (M j) (Λ j) (sIn j) :=
    A16_energy Ωp Ωm Ωh T hp hm hh h M Λ a sIn
  have hIn :
      (∑ j : Fin N, totalEnergy (M j) (Λ j) (sIn j)) =
        (∑ j : Fin N, totalEnergy (M j) (Λ₀ j) (sIn j)) + workIn := by
    simp only [workIn, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => totalEnergy_switch (M j) (Λ₀ j) (Λ j) (sIn j)
  have hOut :
      (∑ j : Fin N, totalEnergy (M j) (Λ₁ j) (sOut j)) =
        (∑ j : Fin N, totalEnergy (M j) (Λ j) (sOut j)) + workOut := by
    simp only [workOut, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => totalEnergy_switch (M j) (Λ j) (Λ₁ j) (sOut j)
  have hbal :
      (∑ j : Fin N, totalEnergy (M j) (Λ₁ j) (sOut j)) =
        (∑ j : Fin N, totalEnergy (M j) (Λ₀ j) (sIn j)) + workIn + workOut := by
    rw [hOut, hnet, hIn]
  refine ⟨hworkIn, hworkOut, hbal, ?_⟩
  rw [hbal, hworkIn, hworkOut, add_zero, add_zero]

/-! ### 6. Twelve-mode odd-harmonic ring (Theorem A17) -/

/-- Every mode `m : Fin 12` of the Theorem A17 odd-harmonic ring, at its odd harmonic
`2 * ringLevel m + 1`, keeps every slot of `channelNet` at rest when encoded with `(0, u m)`. -/
theorem A19_ring (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    {k : ℕ} (a : Fin k → Bool) (u : Fin 12 → ℝ) (P : Fin 12 → (Fin k → Bool) → Bool) :
    ∀ (m : Fin 12) (w : Fin k → Bool),
      railAtRest (channelNet Ωp Ωm Ωh T (2 * ringLevel m + 1) k a
        (encodeProg (0, u m) (P m)) w) := by
  intro m
  exact A19_net_keeps_rest Ωp Ωm Ωh T hp hm hh (2 * ringLevel m + 1)
    ⟨ringLevel m, rfl⟩ k a (u m) (P m)


/-! ### 7. Boundary-locked erasure across nested erasure-free channels -/

/-- When `N` odd-harmonic reversible channel computers `P : Fin N → (Fin k → Bool) → Bool`
nest inside one shared boundary whose mandatory Landauer erasure budget is `E_bdy`, every
interior channel performs zero switching work (`workIn = 0`, `workOut = 0`) and conserves
total modal energy identically across the network and its switches; the combined mandatory
erasure plus interior switch work therefore equals `E_bdy` for every `N : ℕ`. -/
theorem A19_nested_boundary_erasure (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    {N k : ℕ} (h : Fin N → ℕ) (hodd : ∀ j, Odd (h j))
    (M Λ₀ Λ Λ₁ : Fin N → ℝ) (a : Fin k → Bool)
    (u : Fin N → ℝ) (P : Fin N → (Fin k → Bool) → Bool) (E_bdy : ℝ) :
    let sIn := fun j => encodeProg (0, u j) (P j)
    let sOut := fun j => channelNet Ωp Ωm Ωh T (h j) k a (sIn j)
    let workIn := ∑ j : Fin N, ∑ w : Fin k → Bool,
      (switchWork (Λ₀ j) (Λ j) (sIn j w).1.1 + switchWork (Λ₀ j) (Λ j) (sIn j w).2.1)
    let workOut := ∑ j : Fin N, ∑ w : Fin k → Bool,
      (switchWork (Λ j) (Λ₁ j) (sOut j w).1.1 + switchWork (Λ j) (Λ₁ j) (sOut j w).2.1)
    E_bdy + workIn + workOut = E_bdy ∧
    (∑ j : Fin N, totalEnergy (M j) (Λ₁ j) (sOut j)) =
      ∑ j : Fin N, totalEnergy (M j) (Λ₀ j) (sIn j) := by
  intro sIn sOut workIn workOut
  have h19 := A19_energy_through_switches Ωp Ωm Ωh T hp hm hh h hodd M Λ₀ Λ Λ₁ a u P
  rcases h19 with ⟨hwIn, hwOut, -, hEn⟩
  refine ⟨?_, hEn⟩
  dsimp only [workIn, workOut]
  rw [hwIn, hwOut, add_zero, add_zero]

end Aquarius
