import Aquarius.FourierRing

/-!
# Theorem A14: One network, no erasure

The multiplexers of Theorem A13 become controlled swaps. The swap is its own inverse and keeps
the number of ones, so the whole network permutes its wires and erases nothing, while its root
still reads the program bit `p a`. Compute, copy, uncompute leaves the program as it was and adds
`p a` to a fresh bit, and the whole operation is its own inverse.

The swap is the paper's own physics. Two vessels coupled by one channel of the Theorem A9 ring
move in a symmetric and an antisymmetric mode under the modal flow of A9. When the antisymmetric
frequency is three halves of the symmetric one, one period of the symmetric mode exchanges the two
vessels exactly, and with the channel closed each vessel returns to itself at that instant.
-/

namespace Aquarius

/-- The controlled swap: when the control is set, the two data wires exchange. -/
def cswap : Bool × Bool × Bool → Bool × Bool × Bool
  | (c, a, b) => (c, if c then b else a, if c then a else b)

theorem A14_cswap_involutive : Function.Involutive cswap := by
  rintro ⟨c, a, b⟩
  cases c <;> rfl

/-- Its first data output is the multiplexer of Theorem A13. -/
theorem A14_cswap_mux (s x0 x1 : Bool) : (cswap (s, x0, x1)).2.1 = if s then x1 else x0 := by
  cases s <;> rfl

/-- The number of ones on three wires. -/
def cswapOnes : Bool × Bool × Bool → ℕ
  | (c, a, b) => c.toNat + a.toNat + b.toNat

/-- The swap keeps the number of ones. -/
theorem A14_cswap_conserves (t : Bool × Bool × Bool) : cswapOnes (cswap t) = cswapOnes t := by
  obtain ⟨c, a, b⟩ := t
  cases c <;> simp [cswap, cswapOnes] <;> omega

/-- With the constants 0 and 1 on its data wires, the swap copies its control. -/
theorem A14_cswap_copy (c : Bool) : cswap (c, false, true) = (c, c, !c) := by
  cases c <;> rfl

/-- The all-zero word, the root slot of a tree. -/
def zeroWord (n : ℕ) : Fin n → Bool := fun _ => false

theorem zeroWord_init (n : ℕ) : Fin.init (zeroWord (n + 1)) = zeroWord n := rfl

/-- The reversible program network on its `2^n` leaf wires: each half of the leaves runs through
its own subtree, then one controlled swap, set by the top input bit, acts on the two roots. -/
def swapNet : (n : ℕ) → (Fin n → Bool) → ((Fin n → Bool) → Bool) → ((Fin n → Bool) → Bool)
  | 0, _, p => p
  | n + 1, a, p => fun w =>
      if Fin.init w = zeroWord n then
        if w (Fin.last n) then
          (cswap (a (Fin.last n), swapNet n (Fin.init a) (fun v => p (Fin.snoc v false)) (zeroWord n),
            swapNet n (Fin.init a) (fun v => p (Fin.snoc v true)) (zeroWord n))).2.2
        else
          (cswap (a (Fin.last n), swapNet n (Fin.init a) (fun v => p (Fin.snoc v false)) (zeroWord n),
            swapNet n (Fin.init a) (fun v => p (Fin.snoc v true)) (zeroWord n))).2.1
      else swapNet n (Fin.init a) (fun v => p (Fin.snoc v (w (Fin.last n)))) (Fin.init w)

/-- The root of the reversible network reads the selected program bit, as in Theorem A13. -/
theorem A14_net_root : ∀ (n : ℕ) (a : Fin n → Bool) (p : (Fin n → Bool) → Bool),
    swapNet n a p (zeroWord n) = p a := by
  intro n
  induction n with
  | zero =>
    intro a p
    simp only [swapNet]
    congr 1
    funext i
    exact Fin.elim0 i
  | succ n ih =>
    intro a p
    have h0 : (zeroWord (n + 1)) (Fin.last n) = false := rfl
    simp only [swapNet, zeroWord_init, ite_true, h0, Bool.false_eq_true, ite_false, cswap, ih]
    have key := congrArg p (Fin.snoc_init_self a)
    cases ha : a (Fin.last n)
    · simp only [Bool.false_eq_true, ite_false]
      rw [ha] at key
      exact key
    · simp only [ite_true]
      rw [ha] at key
      exact key

theorem snoc_inj_bool {n : ℕ} {u v : Fin n → Bool} {x y : Bool}
    (h : (Fin.snoc u x : Fin (n + 1) → Bool) = Fin.snoc v y) : u = v ∧ x = y := by
  constructor
  · have := congrArg Fin.init h
    simpa [Fin.init_snoc] using this
  · have := congrFun h (Fin.last n)
    simpa [Fin.snoc_last] using this

/-- The reversible network permutes its leaf wires: for each input word there is a bijection
`σ` of the leaf slots with `swapNet n a p = p ∘ σ` for every program `p`. -/
theorem A14_net_perm : ∀ (n : ℕ) (a : Fin n → Bool),
    ∃ σ : (Fin n → Bool) → (Fin n → Bool), Function.Bijective σ ∧
      ∀ p : (Fin n → Bool) → Bool, swapNet n a p = p ∘ σ := by
  intro n
  induction n with
  | zero =>
    intro a
    exact ⟨id, Function.bijective_id, fun p => rfl⟩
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
          cases hw1 : w1 (Fin.last n) <;> cases hw2 : w2 (Fin.last n) <;> cases hs : s <;>
            simp_all
        rw [← e1, ← e2, h1, h2, hl]
      · obtain ⟨hs, -⟩ := snoc_inj_bool h
        exact absurd (hσ.1 hs).symm h2
      · obtain ⟨hs, -⟩ := snoc_inj_bool h
        exact absurd (hσ.1 hs) h1
      · obtain ⟨hs, hx⟩ := snoc_inj_bool h
        rw [← e1, ← e2, hσ.1 hs, hx]
    · intro p
      funext w
      simp only [Function.comp_apply, τ]
      by_cases h1 : Fin.init w = zeroWord n
      · simp only [swapNet, h1, ite_true, cswap]
        rw [hnet, hnet]
        simp only [Function.comp_apply]
        cases hw : w (Fin.last n) <;> cases hs : a (Fin.last n) <;> simp [s, hs]
      · simp only [swapNet, h1, ite_false]
        rw [hnet]
        rfl

/-- The number of ones among the leaf wires. -/
def leafOnes {n : ℕ} (p : (Fin n → Bool) → Bool) : ℕ := ∑ v, (p v).toNat

/-- The network keeps the number of ones on its leaves. -/
theorem A14_net_conserves (n : ℕ) (a : Fin n → Bool) (p : (Fin n → Bool) → Bool) :
    leafOnes (swapNet n a p) = leafOnes p := by
  obtain ⟨σ, hσ, hnet⟩ := A14_net_perm n a
  simp only [leafOnes, hnet, Function.comp_apply]
  exact hσ.sum_comp (fun v => (p v).toNat)

/-- Compute, copy, uncompute: the network runs forward, its root is added into a fresh bit, and the
network runs backward. The program comes back unchanged, the fresh bit gains `p a`, and the whole
operation is its own inverse, so it erases nothing. -/
theorem A14_compute_copy_uncompute (n : ℕ) (a : Fin n → Bool) :
    ∃ back : ((Fin n → Bool) → Bool) → ((Fin n → Bool) → Bool),
      (∀ p, back (swapNet n a p) = p) ∧
      (∀ p y, (back (swapNet n a p), xor y (swapNet n a p (zeroWord n))) = (p, xor y (p a))) ∧
      Function.Involutive
        (fun z : ((Fin n → Bool) → Bool) × Bool =>
          (back (swapNet n a z.1), xor z.2 (swapNet n a z.1 (zeroWord n)))) := by
  obtain ⟨σ, hσ, hnet⟩ := A14_net_perm n a
  let e := Equiv.ofBijective σ hσ
  refine ⟨fun q => q ∘ e.symm, ?_, ?_, ?_⟩
  · intro p
    funext v
    simp [hnet, e, Equiv.ofBijective_apply_symm_apply]
  · intro p y
    have hb : (fun q => q ∘ e.symm) (swapNet n a p) = p := by
      funext v
      simp [hnet, e, Equiv.ofBijective_apply_symm_apply]
    simp only [hb, A14_net_root]
  · intro z
    obtain ⟨p, y⟩ := z
    have hb : ∀ q, (swapNet n a q) ∘ e.symm = q := by
      intro q
      funext v
      simp [hnet, e, Equiv.ofBijective_apply_symm_apply]
    simp only [hb, Prod.mk.injEq, true_and]
    cases y <;> cases swapNet n a p (zeroWord n) <;> rfl

/-- Two vessels coupled by one channel, in the modal coordinates of Theorem A9: the symmetric
mode `s = (x₁ + x₂)/2` turns at `Ωs` and the antisymmetric mode `d = (x₁ − x₂)/2` at `Ωd`. Each
vessel's state is its displacement and momentum. -/
noncomputable def pairFlow (Ωs Ωd t : ℝ) (x₁ x₂ : ℝ × ℝ) : (ℝ × ℝ) × (ℝ × ℝ) :=
  ((((modalFlow Ωs t ((x₁.1 + x₂.1) / 2, (x₁.2 + x₂.2) / 2)).1 +
      (modalFlow Ωd t ((x₁.1 - x₂.1) / 2, (x₁.2 - x₂.2) / 2)).1),
    ((modalFlow Ωs t ((x₁.1 + x₂.1) / 2, (x₁.2 + x₂.2) / 2)).2 +
      (modalFlow Ωd t ((x₁.1 - x₂.1) / 2, (x₁.2 - x₂.2) / 2)).2)),
   (((modalFlow Ωs t ((x₁.1 + x₂.1) / 2, (x₁.2 + x₂.2) / 2)).1 -
      (modalFlow Ωd t ((x₁.1 - x₂.1) / 2, (x₁.2 - x₂.2) / 2)).1),
    ((modalFlow Ωs t ((x₁.1 + x₂.1) / 2, (x₁.2 + x₂.2) / 2)).2 -
      (modalFlow Ωd t ((x₁.1 - x₂.1) / 2, (x₁.2 - x₂.2) / 2)).2)))

theorem cos_three_pi : Real.cos (3 * Real.pi) = -1 := by
  have : 3 * Real.pi = Real.pi + 2 * Real.pi := by ring
  rw [this, Real.cos_add_two_pi, Real.cos_pi]

theorem sin_three_pi : Real.sin (3 * Real.pi) = 0 := by
  have : 3 * Real.pi = Real.pi + 2 * Real.pi := by ring
  rw [this, Real.sin_add_two_pi, Real.sin_pi]

/-- The exact swap: when the symmetric mode turns once (`Ωs T = 2π`) while the antisymmetric
mode turns one and a half times (`Ωd T = 3π`), the two vessels exchange their states exactly. -/
theorem A14_pair_swap (Ωs Ωd T : ℝ) (hs : Ωs * T = 2 * Real.pi) (hd : Ωd * T = 3 * Real.pi)
    (x₁ x₂ : ℝ × ℝ) : pairFlow Ωs Ωd T x₁ x₂ = (x₂, x₁) := by
  obtain ⟨q₁, p₁⟩ := x₁
  obtain ⟨q₂, p₂⟩ := x₂
  simp only [pairFlow, modalFlow, hs, hd, Real.cos_two_pi, Real.sin_two_pi, cos_three_pi, sin_three_pi]
  refine Prod.ext (Prod.ext ?_ ?_) (Prod.ext ?_ ?_) <;> simp <;> ring

/-- The closed channel: with no coupling both modes turn at `Ω`, and after one turn each vessel
returns to its own state. -/
theorem A14_pair_return (Ω T : ℝ) (h : Ω * T = 2 * Real.pi) (x₁ x₂ : ℝ × ℝ) :
    pairFlow Ω Ω T x₁ x₂ = (x₁, x₂) := by
  obtain ⟨q₁, p₁⟩ := x₁
  obtain ⟨q₂, p₂⟩ := x₂
  simp only [pairFlow, modalFlow, h, Real.cos_two_pi, Real.sin_two_pi]
  refine Prod.ext (Prod.ext ?_ ?_) (Prod.ext ?_ ?_) <;> simp <;> ring

/-- The pair flow solves the equations of two vessels of stiffness `k` joined by one channel of
coupling `κ`: `M q̈₁ + (k + κ) q₁ − κ q₂ = 0` and `M q̈₂ + (k + κ) q₂ − κ q₁ = 0`, with the
symmetric mode at `√(k/M)` and the antisymmetric mode at `√((k + 2κ)/M)`. -/
theorem A14_pair_flow_ode (M k κ t : ℝ) (hM : 0 < M) (hk : 0 < k) (hκ : 0 ≤ κ) (x₁ x₂ : ℝ × ℝ) :
    let Ωs := modalFreq M k
    let Ωd := modalFreq M (k + 2 * κ)
    HasDerivAt (fun s => (pairFlow Ωs Ωd s x₁ x₂).1.1) (pairFlow Ωs Ωd t x₁ x₂).1.2 t ∧
    HasDerivAt (fun s => (pairFlow Ωs Ωd s x₁ x₂).2.1) (pairFlow Ωs Ωd t x₁ x₂).2.2 t ∧
    HasDerivAt (fun s => (pairFlow Ωs Ωd s x₁ x₂).1.2)
      (-((k + κ) * (pairFlow Ωs Ωd t x₁ x₂).1.1 - κ * (pairFlow Ωs Ωd t x₁ x₂).2.1) / M) t ∧
    HasDerivAt (fun s => (pairFlow Ωs Ωd s x₁ x₂).2.2)
      (-((k + κ) * (pairFlow Ωs Ωd t x₁ x₂).2.1 - κ * (pairFlow Ωs Ωd t x₁ x₂).1.1) / M) t := by
  intro Ωs Ωd
  set S : ℝ × ℝ := ((x₁.1 + x₂.1) / 2, (x₁.2 + x₂.2) / 2) with hS
  set D : ℝ × ℝ := ((x₁.1 - x₂.1) / 2, (x₁.2 - x₂.2) / 2) with hD
  have hkd : 0 < k + 2 * κ := by linarith
  obtain ⟨hs1, hs2, -, -⟩ := A9_modalFlow_ode_and_energy M k t hM hk S
  obtain ⟨hd1, hd2, -, -⟩ := A9_modalFlow_ode_and_energy M (k + 2 * κ) t hM hkd D
  have e11 : (fun s => (pairFlow Ωs Ωd s x₁ x₂).1.1) =
      fun s => (modalFlow Ωs s S).1 + (modalFlow Ωd s D).1 := rfl
  have e21 : (fun s => (pairFlow Ωs Ωd s x₁ x₂).2.1) =
      fun s => (modalFlow Ωs s S).1 - (modalFlow Ωd s D).1 := rfl
  have e12 : (fun s => (pairFlow Ωs Ωd s x₁ x₂).1.2) =
      fun s => (modalFlow Ωs s S).2 + (modalFlow Ωd s D).2 := rfl
  have e22 : (fun s => (pairFlow Ωs Ωd s x₁ x₂).2.2) =
      fun s => (modalFlow Ωs s S).2 - (modalFlow Ωd s D).2 := rfl
  have v11 : (pairFlow Ωs Ωd t x₁ x₂).1.1 = (modalFlow Ωs t S).1 + (modalFlow Ωd t D).1 := rfl
  have v21 : (pairFlow Ωs Ωd t x₁ x₂).2.1 = (modalFlow Ωs t S).1 - (modalFlow Ωd t D).1 := rfl
  have v12 : (pairFlow Ωs Ωd t x₁ x₂).1.2 = (modalFlow Ωs t S).2 + (modalFlow Ωd t D).2 := rfl
  have v22 : (pairFlow Ωs Ωd t x₁ x₂).2.2 = (modalFlow Ωs t S).2 - (modalFlow Ωd t D).2 := rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [e11, v12]; exact hs1.add hd1
  · rw [e21, v22]; exact hs1.sub hd1
  · rw [e12, v11, v21]
    convert hs2.add hd2 using 1
    simp only [Ωs, Ωd]
    field_simp
    ring
  · rw [e22, v11, v21]
    convert hs2.sub hd2 using 1
    simp only [Ωs, Ωd]
    field_simp
    ring

/-- The tuning: a pair with ground stiffness `k = 8κ/5` and coupling `κ` has symmetric eigenvalue
`k` and antisymmetric eigenvalue `k + 2κ`, so the antisymmetric frequency is three halves of the
symmetric one, and one symmetric period `T = 2π/Ωs` swaps the pair exactly. -/
theorem A14_coupled_pair_swaps (M κ : ℝ) (hM : 0 < M) (hκ : 0 < κ) (x₁ x₂ : ℝ × ℝ) :
    let Ωs := modalFreq M (8 * κ / 5)
    let Ωd := modalFreq M (8 * κ / 5 + 2 * κ)
    Ωd = (3 / 2) * Ωs ∧ pairFlow Ωs Ωd (2 * Real.pi / Ωs) x₁ x₂ = (x₂, x₁) ∧
      pairFlow Ωs Ωs (2 * Real.pi / Ωs) x₁ x₂ = (x₁, x₂) := by
  intro Ωs Ωd
  have hpos : 0 < Ωs := (A9_modalFreq_pos_and_sq M (8 * κ / 5) hM (by positivity)).1
  have hratio : Ωd = (3 / 2) * Ωs := by
    show Real.sqrt ((8 * κ / 5 + 2 * κ) / M) = 3 / 2 * Real.sqrt (8 * κ / 5 / M)
    have h : (8 * κ / 5 + 2 * κ) / M = (3 / 2) ^ 2 * (8 * κ / 5 / M) := by field_simp; norm_num
    rw [h, Real.sqrt_mul (by positivity), Real.sqrt_sq (by norm_num)]
  have hT : Ωs * (2 * Real.pi / Ωs) = 2 * Real.pi := by field_simp
  have hD : Ωd * (2 * Real.pi / Ωs) = 3 * Real.pi := by rw [hratio]; field_simp
  exact ⟨hratio, A14_pair_swap Ωs Ωd _ hT hD x₁ x₂, A14_pair_return Ωs _ hT x₁ x₂⟩

end Aquarius
