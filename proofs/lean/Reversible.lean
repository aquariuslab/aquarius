import Mathlib

/-!
# The reversible program network

Theorem A13 builds its network from multiplexers. Here every multiplexer is a controlled swap
(Fredkin's gate). The swap is its own inverse and keeps the number of ones, so the whole network
is a permutation of its wires: it erases nothing. Its root still reads the program bit p(a)
selected by the input word a, as in A13. Compute, copy, uncompute then leaves the program
untouched and adds p(a) to a fresh bit.
-/

namespace AquariusRev

/-- The controlled swap: when the control is set, the two data wires exchange. -/
def cswap : Bool × Bool × Bool → Bool × Bool × Bool
  | (c, a, b) => (c, if c then b else a, if c then a else b)

theorem cswap_involutive : Function.Involutive cswap := by
  rintro ⟨c, a, b⟩
  cases c <;> rfl

theorem cswap_bijective : Function.Bijective cswap := cswap_involutive.bijective

/-- Its first data output is the multiplexer of Theorem A13. -/
theorem cswap_mux (s x0 x1 : Bool) : (cswap (s, x0, x1)).2.1 = if s then x1 else x0 := by
  cases s <;> rfl

/-- The number of ones on three wires. -/
def ones : Bool × Bool × Bool → ℕ
  | (c, a, b) => c.toNat + a.toNat + b.toNat

/-- The swap keeps the number of ones. -/
theorem cswap_conserves (t : Bool × Bool × Bool) : ones (cswap t) = ones t := by
  obtain ⟨c, a, b⟩ := t
  cases c <;> simp [cswap, ones] <;> omega

/-- With the constants 0 and 1 on its data wires, the swap copies its control. -/
theorem cswap_copy (c : Bool) : cswap (c, false, true) = (c, c, !c) := by
  cases c <;> rfl

/-- The all-zero word, the root slot of a tree. -/
def zero (n : ℕ) : Fin n → Bool := fun _ => false

theorem init_zero (n : ℕ) : Fin.init (zero (n + 1)) = zero n := rfl

/-- The reversible program network as a circuit on its `2^n` leaf wires. Each half of the
leaves runs through its own subtree, then one controlled swap, set by the top input bit,
acts on the two subtree roots. -/
def net : (n : ℕ) → (Fin n → Bool) → ((Fin n → Bool) → Bool) → ((Fin n → Bool) → Bool)
  | 0, _, p => p
  | n + 1, a, p => fun w =>
      if Fin.init w = zero n then
        if w (Fin.last n) then
          (cswap (a (Fin.last n), net n (Fin.init a) (fun v => p (Fin.snoc v false)) (zero n),
            net n (Fin.init a) (fun v => p (Fin.snoc v true)) (zero n))).2.2
        else
          (cswap (a (Fin.last n), net n (Fin.init a) (fun v => p (Fin.snoc v false)) (zero n),
            net n (Fin.init a) (fun v => p (Fin.snoc v true)) (zero n))).2.1
      else net n (Fin.init a) (fun v => p (Fin.snoc v (w (Fin.last n)))) (Fin.init w)

/-- The root of the reversible network reads the selected program bit, as in A13. -/
theorem net_root : ∀ (n : ℕ) (a : Fin n → Bool) (p : (Fin n → Bool) → Bool),
    net n a p (zero n) = p a := by
  intro n
  induction n with
  | zero =>
    intro a p
    simp only [net]
    congr 1
    funext i
    exact Fin.elim0 i
  | succ n ih =>
    intro a p
    have h0 : (zero (n + 1)) (Fin.last n) = false := rfl
    simp only [net, init_zero, if_true, h0, Bool.false_eq_true, if_false, cswap, ih]
    have key := congrArg p (Fin.snoc_init_self a)
    cases ha : a (Fin.last n)
    · simp only [Bool.false_eq_true, if_false]
      rw [ha] at key
      exact key
    · simp only [if_true]
      rw [ha] at key
      exact key

theorem snoc_inj {n : ℕ} {u v : Fin n → Bool} {x y : Bool}
    (h : (Fin.snoc u x : Fin (n + 1) → Bool) = Fin.snoc v y) : u = v ∧ x = y := by
  constructor
  · have := congrArg Fin.init h
    simpa [Fin.init_snoc] using this
  · have := congrFun h (Fin.last n)
    simpa [Fin.snoc_last] using this

/-- The reversible network permutes its leaf wires: for each input word there is a bijection σ
of the leaf slots with `net n a p = p ∘ σ` for every program `p`. -/
theorem net_perm : ∀ (n : ℕ) (a : Fin n → Bool),
    ∃ σ : (Fin n → Bool) → (Fin n → Bool), Function.Bijective σ ∧
      ∀ p : (Fin n → Bool) → Bool, net n a p = p ∘ σ := by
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
      if Fin.init w = zero n then Fin.snoc (σ (zero n)) (xor (w (Fin.last n)) s)
      else Fin.snoc (σ (Fin.init w)) (w (Fin.last n))
    refine ⟨τ, ?_, ?_⟩
    · rw [← Finite.injective_iff_bijective]
      intro w1 w2 h
      have e1 := Fin.snoc_init_self w1
      have e2 := Fin.snoc_init_self w2
      by_cases h1 : Fin.init w1 = zero n <;> by_cases h2 : Fin.init w2 = zero n <;>
        simp only [τ, h1, h2, if_true, if_false] at h
      · obtain ⟨-, hx⟩ := snoc_inj h
        have hl : w1 (Fin.last n) = w2 (Fin.last n) := by
          cases hw1 : w1 (Fin.last n) <;> cases hw2 : w2 (Fin.last n) <;> cases hs : s <;>
            simp_all
        rw [← e1, ← e2, h1, h2, hl]
      · obtain ⟨hs, -⟩ := snoc_inj h
        exact absurd (hσ.1 hs).symm h2
      · obtain ⟨hs, -⟩ := snoc_inj h
        exact absurd (hσ.1 hs) h1
      · obtain ⟨hs, hx⟩ := snoc_inj h
        rw [← e1, ← e2, hσ.1 hs, hx]
    · intro p
      funext w
      simp only [Function.comp_apply, τ]
      by_cases h1 : Fin.init w = zero n
      · simp only [net, h1, if_true, cswap]
        rw [hnet, hnet]
        simp only [Function.comp_apply]
        cases hw : w (Fin.last n) <;> cases hs : a (Fin.last n) <;> simp [s, hs]
      · simp only [net, h1, if_false]
        rw [hnet]
        rfl

/-- The number of ones among the leaf wires. -/
def leafOnes {n : ℕ} (p : (Fin n → Bool) → Bool) : ℕ := ∑ v, (p v).toNat

/-- The network keeps the number of ones on its leaves. -/
theorem net_conserves (n : ℕ) (a : Fin n → Bool) (p : (Fin n → Bool) → Bool) :
    leafOnes (net n a p) = leafOnes p := by
  obtain ⟨σ, hσ, hnet⟩ := net_perm n a
  simp only [leafOnes, hnet, Function.comp_apply]
  exact hσ.sum_comp (fun v => (p v).toNat)

/-- Compute, copy, uncompute. The network runs forward, its root is added into a fresh bit, and
the network runs backward. The program comes back unchanged, the fresh bit gains `p a`, and the
whole operation is its own inverse, so it erases nothing. -/
theorem compute_copy_uncompute (n : ℕ) (a : Fin n → Bool) :
    ∃ back : ((Fin n → Bool) → Bool) → ((Fin n → Bool) → Bool),
      (∀ p, back (net n a p) = p) ∧
      (∀ p y, (back (net n a p), xor y (net n a p (zero n))) = (p, xor y (p a))) ∧
      Function.Involutive
        (fun z : ((Fin n → Bool) → Bool) × Bool =>
          (back (net n a z.1), xor z.2 (net n a z.1 (zero n)))) := by
  obtain ⟨σ, hσ, hnet⟩ := net_perm n a
  let e := Equiv.ofBijective σ hσ
  refine ⟨fun q => q ∘ e.symm, ?_, ?_, ?_⟩
  · intro p
    funext v
    simp [hnet, e, Equiv.ofBijective_apply_symm_apply]
  · intro p y
    have hb : (fun q => q ∘ e.symm) (net n a p) = p := by
      funext v
      simp [hnet, e, Equiv.ofBijective_apply_symm_apply]
    simp only [hb, net_root]
  · intro z
    obtain ⟨p, y⟩ := z
    have hb : ∀ q, (net n a q) ∘ e.symm = q := by
      intro q
      funext v
      simp [hnet, e, Equiv.ofBijective_apply_symm_apply]
    simp only [hb, Prod.mk.injEq, true_and]
    cases y <;> cases net n a p (zero n) <;> rfl

end AquariusRev

#print axioms AquariusRev.cswap_involutive
#print axioms AquariusRev.cswap_mux
#print axioms AquariusRev.cswap_conserves
#print axioms AquariusRev.cswap_copy
#print axioms AquariusRev.net_root
#print axioms AquariusRev.net_perm
#print axioms AquariusRev.net_conserves
#print axioms AquariusRev.compute_copy_uncompute
