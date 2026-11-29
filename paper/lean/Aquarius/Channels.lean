import Aquarius.ReversibleWater
import Mathlib.RingTheory.RootsOfUnity.Complex

/-!
# Theorem A16: One clock, every channel

Two identical sealed guides of length `L` share one compliant wall (septum). The symmetric mode
keeps the wave speed `c`; the antisymmetric mode loads the septum and runs at
`septumSpeed c s = c / √(1 + 2 s)`, where `s` is the septum's compliance share. At `s = 5/8`
the speed split is `3 : 2` (`2/3 * c`), and at `s = 4` it is `3 : 1` (`c / 3`).

With the single clock duration `T = 3 L / c`, the fundamental frequencies `Ωp = π c / L`,
`Ωm = π (septumSpeed c (5/8)) / L`, and `Ωh = π (septumSpeed c 4) / L` satisfy
`Ωp T = 3π`, `Ωm T = 2π`, and `Ωh T = π`. Every harmonic `n` is its own channel at frequencies
`n Ωp`, `n Ωm`, `n Ωh`: on every odd harmonic, one clock step `T` executes a signed swap
`(-x₂, -x₁)` when open and a signed hold `(-x₁, -x₂)` when held, so the recursive channel network
computes `swapNet k a p` with a sign `ε w ∈ {1, -1}` on each slot and `(-1)^k` at the root.
Sharing the controls `a` across `N` odd-harmonic channels reads the `N`-bit word `(P j a)_j` in
parallel while conserving total `modalEnergy` across all channels, slots, and rails.

Finally, the photoelastic boundary phase is linear in pressure, and sampling the boundary sum at
`M` equally spaced times over one period recovers every channel amplitude by the discrete Fourier
transform and preserves power by Parseval's identity.
-/

namespace Aquarius

open scoped BigOperators

/-! ### 1–2. Septum wave speed and single-clock tuning -/

/-- Wave speed of the antisymmetric mode loading a compliant septum of compliance share `s`. -/
noncomputable def septumSpeed (c s : ℝ) : ℝ :=
  c / Real.sqrt (1 + 2 * s)

/-- At compliance share `s = 5/8`, the antisymmetric speed is `2/3` of the symmetric speed `c`. -/
theorem A16_split_open (c : ℝ) : septumSpeed c (5 / 8) = 2 / 3 * c := by
  unfold septumSpeed
  have h : (1 : ℝ) + 2 * (5 / 8) = (3 / 2) ^ 2 := by norm_num
  rw [h, Real.sqrt_sq (by norm_num)]
  ring

/-- At compliance share `s = 4`, the antisymmetric speed is `1/3` of the symmetric speed `c`. -/
theorem A16_split_hold (c : ℝ) : septumSpeed c 4 = c / 3 := by
  unfold septumSpeed
  have h : (1 : ℝ) + 2 * (4 : ℝ) = 3 ^ 2 := by norm_num
  rw [h, Real.sqrt_sq (by norm_num)]

/-- With `T = 3 L / c`, the three fundamental frequencies `π c / L`,
`π (septumSpeed c (5/8)) / L`, and `π (septumSpeed c 4) / L` advance by `3π`, `2π`, and `π`. -/
theorem A16_tuned (c L : ℝ) (hc : 0 < c) (hL : 0 < L) :
    let T := 3 * L / c
    let Ωp := Real.pi * c / L
    let Ωm := Real.pi * septumSpeed c (5 / 8) / L
    let Ωh := Real.pi * septumSpeed c 4 / L
    Ωp * T = 3 * Real.pi ∧ Ωm * T = 2 * Real.pi ∧ Ωh * T = Real.pi := by
  intro T Ωp Ωm Ωh
  have hc0 : c ≠ 0 := ne_of_gt hc
  have hL0 : L ≠ 0 := ne_of_gt hL
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [Ωp, T]; field_simp [hc0, hL0]
  · dsimp only [Ωm, T]; rw [A16_split_open]; field_simp [hc0, hL0]
  · dsimp only [Ωh, T]; rw [A16_split_hold]; field_simp [hc0, hL0]

/-! ### 3–4. Harmonic channel pair flows -/

private lemma modalFlow_nat_mul_pi (Ω T : ℝ) (m : ℕ) (h : Ω * T = (m : ℝ) * Real.pi)
    (qp : ℝ × ℝ) :
    modalFlow Ω T qp = ((-1 : ℝ) ^ m) • qp := by
  obtain ⟨q, p⟩ := qp
  simp only [modalFlow, h, Real.cos_nat_mul_pi, Real.sin_nat_mul_pi]
  refine Prod.ext ?_ ?_ <;> simp <;> ring

private lemma neg_one_pow_three_mul (n : ℕ) : (-1 : ℝ) ^ (3 * n) = (-1 : ℝ) ^ n := by
  rw [pow_mul]
  have h3 : (-1 : ℝ) ^ 3 = -1 := by norm_num
  rw [h3]

private lemma neg_one_pow_two_mul (n : ℕ) : (-1 : ℝ) ^ (2 * n) = 1 := by
  rw [pow_mul]
  have h2 : (-1 : ℝ) ^ 2 = 1 := by norm_num
  rw [h2, one_pow]

/-- Open septum (`Ωp T = 3π`, `Ωm T = 2π`): on harmonic `n`, the pair flow produces `(-x₂, -x₁)`
when `n` is odd and `(x₁, x₂)` when `n` is even. -/
theorem A16_channel_open (Ωp Ωm T : ℝ) (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi)
    (n : ℕ) (x₁ x₂ : ℝ × ℝ) :
    (Odd n → pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωm) T x₁ x₂ = (-x₂, -x₁)) ∧
    (Even n → pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωm) T x₁ x₂ = (x₁, x₂)) := by
  have h3 : (n : ℝ) * Ωp * T = ((3 * n : ℕ) : ℝ) * Real.pi := by
    rw [mul_assoc, hp, Nat.cast_mul, Nat.cast_ofNat]; ring
  have h2 : (n : ℝ) * Ωm * T = ((2 * n : ℕ) : ℝ) * Real.pi := by
    rw [mul_assoc, hm, Nat.cast_mul, Nat.cast_ofNat]; ring
  obtain ⟨q₁, p₁⟩ := x₁
  obtain ⟨q₂, p₂⟩ := x₂
  constructor
  · intro hn
    have hpow : (-1 : ℝ) ^ (3 * n) = -1 := by rw [neg_one_pow_three_mul, hn.neg_one_pow]
    simp only [pairFlow, modalFlow_nat_mul_pi _ _ _ h3, modalFlow_nat_mul_pi _ _ _ h2,
      hpow, neg_one_pow_two_mul]
    refine Prod.ext (Prod.ext ?_ ?_) (Prod.ext ?_ ?_) <;> simp <;> ring
  · intro hn
    have hpow : (-1 : ℝ) ^ (3 * n) = 1 := by rw [neg_one_pow_three_mul, hn.neg_one_pow]
    simp only [pairFlow, modalFlow_nat_mul_pi _ _ _ h3, modalFlow_nat_mul_pi _ _ _ h2,
      hpow, neg_one_pow_two_mul]
    refine Prod.ext (Prod.ext ?_ ?_) (Prod.ext ?_ ?_) <;> simp <;> ring

/-- Held septum (`Ωp T = 3π`, `Ωh T = π`): on harmonic `n`, the pair flow multiplies both vessels
by `(-1)^n`. -/
theorem A16_channel_hold (Ωp Ωh T : ℝ) (hp : Ωp * T = 3 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (x₁ x₂ : ℝ × ℝ) :
    pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωh) T x₁ x₂ =
      (((-1 : ℝ) ^ n) • x₁, ((-1 : ℝ) ^ n) • x₂) := by
  have h3 : (n : ℝ) * Ωp * T = ((3 * n : ℕ) : ℝ) * Real.pi := by
    rw [mul_assoc, hp, Nat.cast_mul, Nat.cast_ofNat]; ring
  have h1 : (n : ℝ) * Ωh * T = (n : ℝ) * Real.pi := by
    rw [mul_assoc, hh]
  obtain ⟨q₁, p₁⟩ := x₁
  obtain ⟨q₂, p₂⟩ := x₂
  simp only [pairFlow, modalFlow_nat_mul_pi _ _ _ h3, modalFlow_nat_mul_pi _ _ _ h1,
    neg_one_pow_three_mul]
  refine Prod.ext (Prod.ext ?_ ?_) (Prod.ext ?_ ?_) <;> simp <;> ring

/-! ### 5–8. Harmonic channel controlled swap, network, parallel word readout, and energy -/

/-- Physical controlled swap at harmonic `n`, acting rail by rail: open flow when `c` is true,
hold flow when `c` is false. -/
noncomputable def channelCswap (Ωp Ωm Ωh T : ℝ) (n : ℕ) (c : Bool) (u v : Rail) : Rail × Rail :=
  let r0 := if c then pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωm) T u.1 v.1
            else pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωh) T u.1 v.1
  let r1 := if c then pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωm) T u.2 v.2
            else pairFlow ((n : ℝ) * Ωp) ((n : ℝ) * Ωh) T u.2 v.2
  ((r0.1, r1.1), (r0.2, r1.2))

private lemma channelCswap_odd (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Odd n) (c : Bool) (u v : Rail) :
    channelCswap Ωp Ωm Ωh T n c u v = if c then (-v, -u) else (-u, -v) := by
  cases c
  · simp only [channelCswap, Bool.false_eq_true, ite_false,
      A16_channel_hold Ωp Ωh T hp hh n, hn.neg_one_pow, neg_one_smul]
    rfl
  · simp only [channelCswap, ite_true,
      (A16_channel_open Ωp Ωm T hp hm n _ _).1 hn]
    rfl

private lemma channelCswap_even (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Even n) (c : Bool) (u v : Rail) :
    channelCswap Ωp Ωm Ωh T n c u v = (u, v) := by
  cases c
  · simp only [channelCswap, Bool.false_eq_true, ite_false,
      A16_channel_hold Ωp Ωh T hp hh n, hn.neg_one_pow, one_smul]
  · simp only [channelCswap, ite_true,
      (A16_channel_open Ωp Ωm T hp hm n _ _).2 hn]

private lemma smul_encodeBit (s : ℝ) (x : ℝ × ℝ) (b : Bool) :
    s • encodeBit x b = encodeBit (s • x) b := by
  cases b <;> simp [encodeBit]

private lemma neg_encodeBit (x : ℝ × ℝ) (b : Bool) :
    -encodeBit x b = encodeBit (-x) b := by
  cases b <;> simp [encodeBit]

/-- For odd `n`, `channelCswap` on encoded bits equals the encoding of the logical `cswap`
with negated signal `-x`, both open (`true`) and held (`false`). -/
theorem A16_channel_cswap (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Odd n) (x : ℝ × ℝ) (c a b : Bool) :
    channelCswap Ωp Ωm Ωh T n c (encodeBit x a) (encodeBit x b) =
      (encodeBit (-x) (cswap (c, a, b)).2.1, encodeBit (-x) (cswap (c, a, b)).2.2) ∧
    channelCswap Ωp Ωm Ωh T n true (encodeBit x a) (encodeBit x b) =
      (encodeBit (-x) b, encodeBit (-x) a) ∧
    channelCswap Ωp Ωm Ωh T n false (encodeBit x a) (encodeBit x b) =
      (encodeBit (-x) a, encodeBit (-x) b) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [channelCswap_odd Ωp Ωm Ωh T hp hm hh n hn]
    cases c <;> simp [cswap, neg_encodeBit]
  · rw [channelCswap_odd Ωp Ωm Ωh T hp hm hh n hn]
    simp [neg_encodeBit]
  · rw [channelCswap_odd Ωp Ωm Ωh T hp hm hh n hn]
    simp [neg_encodeBit]

/-- Recursive channel network on `2^k` dual-rail slots at harmonic `n`, matching the recursion
of `waterNet` with `channelCswap`. -/
noncomputable def channelNet (Ωp Ωm Ωh T : ℝ) (n : ℕ) :
    (k : ℕ) → (Fin k → Bool) → ((Fin k → Bool) → Rail) → ((Fin k → Bool) → Rail)
  | 0, _, state => state
  | k + 1, a, state => fun w =>
      if Fin.init w = zeroWord k then
        let u := channelNet Ωp Ωm Ωh T n k (Fin.init a)
          (fun v => state (Fin.snoc v false)) (zeroWord k)
        let v := channelNet Ωp Ωm Ωh T n k (Fin.init a)
          (fun v => state (Fin.snoc v true)) (zeroWord k)
        if w (Fin.last k) then
          (channelCswap Ωp Ωm Ωh T n (a (Fin.last k)) u v).2
        else
          (channelCswap Ωp Ωm Ωh T n (a (Fin.last k)) u v).1
      else
        channelNet Ωp Ωm Ωh T n k (Fin.init a)
          (fun v => state (Fin.snoc v (w (Fin.last k)))) (Fin.init w)

private lemma channelNet_even (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Even n) :
    ∀ (k : ℕ) (a : Fin k → Bool) (state : (Fin k → Bool) → Rail),
      channelNet Ωp Ωm Ωh T n k a state = state := by
  intro k
  induction k with
  | zero =>
    intro a state
    rfl
  | succ k ih =>
    intro a state
    funext w
    by_cases h : Fin.init w = zeroWord k
    · simp only [channelNet, h, ite_true, channelCswap_even Ωp Ωm Ωh T hp hm hh n hn, ih]
      have key := congrArg state (Fin.snoc_init_self w)
      rw [h] at key
      cases hw : w (Fin.last k)
      · simp only [Bool.false_eq_true, ite_false]
        rw [hw] at key
        exact key
      · simp only [ite_true]
        rw [hw] at key
        exact key
    · simp only [channelNet, h, ite_false, ih]
      exact congrArg state (Fin.snoc_init_self w)

private lemma channelNet_odd_signed_perm (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Odd n) :
    ∀ (k : ℕ) (a : Fin k → Bool),
      ∃ (σ : (Fin k → Bool) → (Fin k → Bool)) (ε : (Fin k → Bool) → ℝ),
        Function.Bijective σ ∧
        (∀ w, ε w = 1 ∨ ε w = -1) ∧
        ε (zeroWord k) = (-1 : ℝ) ^ k ∧
        (∀ p : (Fin k → Bool) → Bool, swapNet k a p = p ∘ σ) ∧
        (∀ (state : (Fin k → Bool) → Rail) (w : Fin k → Bool),
          channelNet Ωp Ωm Ωh T n k a state w = ε w • state (σ w)) := by
  intro k
  induction k with
  | zero =>
    intro a
    refine ⟨id, fun _ => 1, Function.bijective_id, fun _ => Or.inl rfl, by simp, fun _ => rfl, ?_⟩
    intro state w
    simp [channelNet]
  | succ k ih =>
    intro a
    obtain ⟨σ, ε, hσ, hε_sign, hε_root, hswap, hnet⟩ := ih (Fin.init a)
    let s := a (Fin.last k)
    let τ : (Fin (k + 1) → Bool) → (Fin (k + 1) → Bool) := fun w =>
      if Fin.init w = zeroWord k then Fin.snoc (σ (zeroWord k)) (xor (w (Fin.last k)) s)
      else Fin.snoc (σ (Fin.init w)) (w (Fin.last k))
    let ε' : (Fin (k + 1) → Bool) → ℝ := fun w =>
      if Fin.init w = zeroWord k then -ε (zeroWord k) else ε (Fin.init w)
    refine ⟨τ, ε', ?_, ?_, ?_, ?_, ?_⟩
    · rw [← Finite.injective_iff_bijective]
      intro w1 w2 h
      have e1 := Fin.snoc_init_self w1
      have e2 := Fin.snoc_init_self w2
      by_cases h1 : Fin.init w1 = zeroWord k <;> by_cases h2 : Fin.init w2 = zeroWord k <;>
        simp only [τ, h1, h2, ite_true, ite_false] at h
      · obtain ⟨-, hx⟩ := snoc_inj_bool h
        have hl : w1 (Fin.last k) = w2 (Fin.last k) := by
          cases hw1 : w1 (Fin.last k) <;> cases hw2 : w2 (Fin.last k) <;> cases hs' : s <;>
            simp_all
        rw [← e1, ← e2, h1, h2, hl]
      · obtain ⟨hs', -⟩ := snoc_inj_bool h
        exact absurd (hσ.1 hs').symm h2
      · obtain ⟨hs', -⟩ := snoc_inj_bool h
        exact absurd (hσ.1 hs') h1
      · obtain ⟨hs', hx⟩ := snoc_inj_bool h
        rw [← e1, ← e2, hσ.1 hs', hx]
    · intro w
      by_cases h1 : Fin.init w = zeroWord k
      · simp only [ε', h1, ite_true]
        rcases hε_sign (zeroWord k) with h0 | h0
        · right; rw [h0]
        · left; rw [h0]; norm_num
      · simp only [ε', h1, ite_false]
        exact hε_sign (Fin.init w)
    · simp only [ε', zeroWord_init, ite_true, hε_root, pow_succ]
      ring
    · intro p
      funext w
      simp only [Function.comp_apply, τ]
      by_cases h1 : Fin.init w = zeroWord k
      · simp only [swapNet, h1, ite_true, cswap]
        rw [hswap, hswap]
        simp only [Function.comp_apply]
        cases hw : w (Fin.last k) <;> cases ha : a (Fin.last k) <;> simp [s, ha]
      · simp only [swapNet, h1, ite_false]
        rw [hswap]
        rfl
    · intro state w
      by_cases h1 : Fin.init w = zeroWord k
      · simp only [channelNet, ε', τ, h1, ite_true]
        rw [channelCswap_odd Ωp Ωm Ωh T hp hm hh n hn, hnet, hnet]
        cases hw : w (Fin.last k) <;> cases ha : a (Fin.last k) <;>
          simp [s, ha, neg_smul]
      · simp only [channelNet, ε', τ, h1, ite_false]
        exact hnet (fun v => state (Fin.snoc v (w (Fin.last k)))) (Fin.init w)

/-- For odd `n`, `channelNet` maps `encodeProg x p` to `encodeBit (ε w • x) (swapNet k a p w)`
for signs `ε w ∈ {1, -1}`, and places `encodeBit ((-1)^k • x) (p a)` at the root `zeroWord k`. -/
theorem A16_channel_net (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n : ℕ) (hn : Odd n) (k : ℕ) (a : Fin k → Bool) (x : ℝ × ℝ) (p : (Fin k → Bool) → Bool) :
    (∃ ε : (Fin k → Bool) → ℝ,
      (∀ w, ε w = 1 ∨ ε w = -1) ∧
      ∀ w, channelNet Ωp Ωm Ωh T n k a (encodeProg x p) w =
        encodeBit (ε w • x) (swapNet k a p w)) ∧
    channelNet Ωp Ωm Ωh T n k a (encodeProg x p) (zeroWord k) =
      encodeBit (((-1 : ℝ) ^ k) • x) (p a) := by
  obtain ⟨σ, ε, -, hε_sign, hε_root, hswap, hnet⟩ :=
    channelNet_odd_signed_perm Ωp Ωm Ωh T hp hm hh n hn k a
  refine ⟨⟨ε, hε_sign, fun w => ?_⟩, ?_⟩
  · rw [hnet (encodeProg x p) w, encodeProg, smul_encodeBit, hswap p]
    rfl
  · rw [hnet (encodeProg x p) (zeroWord k), hε_root, encodeProg, smul_encodeBit]
    have hroot : p (σ (zeroWord k)) = p a := by
      have := congrFun (hswap p) (zeroWord k)
      rw [A14_net_root] at this
      exact this.symm
    rw [hroot]

/-- Parallel word readout: `N` channels at odd harmonics `h j` running programs `P j` under the
shared controls `a` deliver the `N`-bit word `(P j a)_j` at their roots simultaneously. -/
theorem A16_word (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    {N k : ℕ} (h : Fin N → ℕ) (hodd : ∀ j, Odd (h j))
    (a : Fin k → Bool) (x : Fin N → ℝ × ℝ) (P : Fin N → (Fin k → Bool) → Bool) :
    ∀ j : Fin N,
      channelNet Ωp Ωm Ωh T (h j) k a (encodeProg (x j) (P j)) (zeroWord k) =
        encodeBit (((-1 : ℝ) ^ k) • x j) (P j a) := by
  intro j
  exact (A16_channel_net Ωp Ωm Ωh T hp hm hh (h j) (hodd j) k a (x j) (P j)).2

private lemma modalEnergy_smul_sign (M Λ s : ℝ) (hs : s = 1 ∨ s = -1) (qp : ℝ × ℝ) :
    modalEnergy M Λ (s • qp) = modalEnergy M Λ qp := by
  obtain ⟨q, p⟩ := qp
  rcases hs with rfl | rfl <;> simp [modalEnergy]

private lemma channelNet_energy (Ωp Ωm Ωh T M Λ : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    (n k : ℕ) (a : Fin k → Bool) (state : (Fin k → Bool) → Rail) :
    totalEnergy M Λ (channelNet Ωp Ωm Ωh T n k a state) = totalEnergy M Λ state := by
  rcases Nat.even_or_odd n with hn | hn
  · rw [channelNet_even Ωp Ωm Ωh T hp hm hh n hn k a state]
  · obtain ⟨σ, ε, hσ, hε_sign, -, -, hnet⟩ :=
      channelNet_odd_signed_perm Ωp Ωm Ωh T hp hm hh n hn k a
    simp only [totalEnergy]
    have hterm : ∀ w,
        modalEnergy M Λ (channelNet Ωp Ωm Ωh T n k a state w).1 +
          modalEnergy M Λ (channelNet Ωp Ωm Ωh T n k a state w).2 =
        modalEnergy M Λ (state (σ w)).1 + modalEnergy M Λ (state (σ w)).2 := by
      intro w
      rw [hnet state w]
      change modalEnergy M Λ (ε w • (state (σ w)).1) +
          modalEnergy M Λ (ε w • (state (σ w)).2) = _
      rw [modalEnergy_smul_sign M Λ (ε w) (hε_sign w),
        modalEnergy_smul_sign M Λ (ε w) (hε_sign w)]
    simp_rw [hterm]
    exact hσ.sum_comp (fun w => modalEnergy M Λ (state w).1 + modalEnergy M Λ (state w).2)

/-- The total `modalEnergy` summed over all channels, slots, and rails is conserved by the
channel network. -/
theorem A16_energy (Ωp Ωm Ωh T : ℝ)
    (hp : Ωp * T = 3 * Real.pi) (hm : Ωm * T = 2 * Real.pi) (hh : Ωh * T = Real.pi)
    {N k : ℕ} (h : Fin N → ℕ) (M Λ : Fin N → ℝ) (a : Fin k → Bool)
    (state : Fin N → (Fin k → Bool) → Rail) :
    (∑ j : Fin N, totalEnergy (M j) (Λ j) (channelNet Ωp Ωm Ωh T (h j) k a (state j))) =
      ∑ j : Fin N, totalEnergy (M j) (Λ j) (state j) := by
  refine Finset.sum_congr rfl fun j _ => ?_
  exact channelNet_energy Ωp Ωm Ωh T (M j) (Λ j) hp hm hh (h j) k a (state j)

/-! ### 9–10. Linear photoelastic boundary phase and discrete Fourier readout -/

/-- Optical phase written on a probe beam by boundary pressure `p`. -/
noncomputable def photoelasticPhase (lam Lopt κ p : ℝ) : ℝ :=
  2 * Real.pi / lam * Lopt * κ * p

/-- The optical phase of a finite sum of channel pressures is the sum of their phases. -/
theorem A16_boundary_linear {ι : Type*} (s : Finset ι) (lam Lopt κ : ℝ) (p : ι → ℝ) :
    photoelasticPhase lam Lopt κ (∑ i ∈ s, p i) =
      ∑ i ∈ s, photoelasticPhase lam Lopt κ (p i) := by
  simp only [photoelasticPhase, Finset.mul_sum]

/-- Boundary sample at time index `t : Fin M` formed by summing `M` channel amplitudes `A k`
weighted by `ζ ^ (k * t)`. -/
noncomputable def boundarySample (M : ℕ) (ζ : ℂ) (A : Fin M → ℂ) (t : Fin M) : ℂ :=
  ∑ k : Fin M, A k * ζ ^ (k.val * t.val)

/-- Discrete Fourier channel readout recovering amplitude `k : Fin M` from `M` boundary samples. -/
noncomputable def channelRead (M : ℕ) (ζ : ℂ) (y : Fin M → ℂ) (k : Fin M) : ℂ :=
  (1 / (M : ℂ)) * ∑ t : Fin M, y t * ζ⁻¹ ^ (k.val * t.val)

private lemma primitiveRoot_orthogonality {M : ℕ} {ζ : ℂ} (hζ : IsPrimitiveRoot ζ M)
    (j k : Fin M) :
    ∑ t : Fin M, ζ ^ (j.val * t.val) * ζ⁻¹ ^ (k.val * t.val) =
      if j = k then (M : ℂ) else 0 := by
  have hM : M ≠ 0 := Nat.ne_of_gt (Fin.pos j)
  have hζ0 : ζ ≠ 0 := hζ.ne_zero hM
  let w : ℂ := ζ ^ j.val * ζ⁻¹ ^ k.val
  have hterm : ∀ t : Fin M, ζ ^ (j.val * t.val) * ζ⁻¹ ^ (k.val * t.val) = w ^ t.val := by
    intro t
    simp only [w, mul_pow, ← pow_mul]
  simp_rw [hterm]
  by_cases hjk : j = k
  · subst hjk
    have hw : w = 1 := by
      simp only [w, ← mul_pow, mul_inv_cancel₀ hζ0, one_pow]
    simp [hw]
  · simp only [hjk, ite_false]
    have hw_pow : w ^ M = 1 := by
      have h1 : (ζ ^ j.val) ^ M = 1 := by
        rw [← pow_mul, mul_comm, pow_mul, hζ.pow_eq_one, one_pow]
      have h2 : (ζ⁻¹ ^ k.val) ^ M = 1 := by
        rw [← pow_mul, mul_comm, pow_mul, inv_pow, hζ.pow_eq_one, inv_one, one_pow]
      dsimp only [w]
      rw [mul_pow, h1, h2, mul_one]
    have hw_ne : w ≠ 1 := by
      intro hw
      dsimp only [w] at hw
      have hpow_eq : ζ ^ j.val = ζ ^ k.val := by
        calc
          ζ ^ j.val = (ζ ^ j.val * ζ⁻¹ ^ k.val) * ζ ^ k.val := by
            rw [mul_assoc, inv_pow, inv_mul_cancel₀ (pow_ne_zero _ hζ0), mul_one]
          _ = 1 * ζ ^ k.val := by rw [hw]
          _ = ζ ^ k.val := one_mul _
      rcases lt_trichotomy j.val k.val with hlt | heq | hlt
      · have hdiff : ζ ^ (k.val - j.val) = 1 := by
          apply mul_left_cancel₀ (pow_ne_zero j.val hζ0)
          rw [← pow_add, Nat.add_sub_of_le (le_of_lt hlt), hpow_eq, mul_one]
        have hdvd : M ∣ k.val - j.val := (hζ.pow_eq_one_iff_dvd (k.val - j.val)).mp hdiff
        have hle : M ≤ k.val - j.val := Nat.le_of_dvd (by omega) hdvd
        have hklt := k.isLt
        omega
      · exact hjk (Fin.ext heq)
      · have hdiff : ζ ^ (j.val - k.val) = 1 := by
          apply mul_left_cancel₀ (pow_ne_zero k.val hζ0)
          rw [← pow_add, Nat.add_sub_of_le (le_of_lt hlt), ← hpow_eq, mul_one]
        have hdvd : M ∣ j.val - k.val := (hζ.pow_eq_one_iff_dvd (j.val - k.val)).mp hdiff
        have hle : M ≤ j.val - k.val := Nat.le_of_dvd (by omega) hdvd
        have hjlt := j.isLt
        omega
    rw [Fin.sum_univ_eq_sum_range (fun t => w ^ t)]
    have hmul : (∑ t ∈ Finset.range M, w ^ t) * (w - 1) = 0 := by
      rw [geom_sum_mul, hw_pow, sub_self]
    exact (mul_eq_zero.mp hmul).resolve_right (sub_ne_zero.mpr hw_ne)

/-- Exact discrete Fourier readout: if `ζ` is a primitive `M`-th root of unity, then `channelRead`
recovers the channel amplitude vector `A` from `boundarySample M ζ A`. -/
theorem A16_readout (M : ℕ) (ζ : ℂ) (hζ : IsPrimitiveRoot ζ M) (A : Fin M → ℂ) :
    channelRead M ζ (boundarySample M ζ A) = A := by
  funext k
  have hM : (M : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt (Fin.pos k))
  unfold channelRead boundarySample
  have hinner :
      (∑ t : Fin M, (∑ j : Fin M, A j * ζ ^ (j.val * t.val)) * ζ⁻¹ ^ (k.val * t.val)) =
      ∑ j : Fin M, A j * ∑ t : Fin M, ζ ^ (j.val * t.val) * ζ⁻¹ ^ (k.val * t.val) := by
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ => ?_
    ring
  rw [hinner]
  simp_rw [primitiveRoot_orthogonality hζ]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  field_simp [hM]

private lemma conj_eq_inv_of_norm_eq_one {ζ : ℂ} (hnorm : ‖ζ‖ = 1) :
    starRingEnd ℂ ζ = ζ⁻¹ := by
  have hmul : ζ * starRingEnd ℂ ζ = 1 := by
    rw [Complex.mul_conj', hnorm]
    norm_num
  have hζ0 : ζ ≠ 0 := by
    intro h0
    rw [h0, zero_mul] at hmul
    exact zero_ne_one hmul
  exact mul_left_cancel₀ hζ0 (by rw [hmul, mul_inv_cancel₀ hζ0])

/-- Parseval's identity for the boundary samples: if `ζ` is a primitive `M`-th root of unity with
`‖ζ‖ = 1`, then the sum of squared boundary sample norms equals `M` times the sum of squared
channel amplitude norms. -/
theorem A16_parseval (M : ℕ) (ζ : ℂ) (hζ : IsPrimitiveRoot ζ M) (hnorm : ‖ζ‖ = 1)
    (A : Fin M → ℂ) :
    ∑ t : Fin M, ‖boundarySample M ζ A t‖ ^ 2 = (M : ℝ) * ∑ k : Fin M, ‖A k‖ ^ 2 := by
  apply Complex.ofReal_injective
  push_cast
  have hconj : starRingEnd ℂ ζ = ζ⁻¹ := conj_eq_inv_of_norm_eq_one hnorm
  have hterm : ∀ t : Fin M,
      ((‖boundarySample M ζ A t‖ : ℂ) ^ 2) =
        ∑ j : Fin M, ∑ k : Fin M,
          A j * starRingEnd ℂ (A k) * (ζ ^ (j.val * t.val) * ζ⁻¹ ^ (k.val * t.val)) := by
    intro t
    rw [← Complex.mul_conj', boundarySample, map_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [map_mul, map_pow, hconj]
    ring
  simp_rw [hterm]
  rw [Finset.sum_comm]
  have hswap :
      (∑ j : Fin M, ∑ t : Fin M, ∑ k : Fin M,
        A j * starRingEnd ℂ (A k) * (ζ ^ (j.val * t.val) * ζ⁻¹ ^ (k.val * t.val))) =
      ∑ j : Fin M, ∑ k : Fin M,
        A j * starRingEnd ℂ (A k) *
          (∑ t : Fin M, ζ ^ (j.val * t.val) * ζ⁻¹ ^ (k.val * t.val)) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
  rw [hswap]
  simp_rw [primitiveRoot_orthogonality hζ]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Complex.mul_conj']
  ring

/-- Concrete readout and Parseval identity for `ζ = Complex.exp (2 * π * I / M)`. -/
theorem A16_readout_exp (M : ℕ) (hM : M ≠ 0) (A : Fin M → ℂ) :
    let ζ := Complex.exp (2 * Real.pi * Complex.I / M)
    channelRead M ζ (boundarySample M ζ A) = A ∧
    ∑ t : Fin M, ‖boundarySample M ζ A t‖ ^ 2 = (M : ℝ) * ∑ k : Fin M, ‖A k‖ ^ 2 := by
  intro ζ
  have hζ : IsPrimitiveRoot ζ M := Complex.isPrimitiveRoot_exp M hM
  have hnorm : ‖ζ‖ = 1 := by
    have heq : (2 * (Real.pi : ℂ) * Complex.I / (M : ℂ)) =
        (((2 * Real.pi / (M : ℝ)) : ℝ) : ℂ) * Complex.I := by
      push_cast
      ring
    dsimp only [ζ]
    rw [heq]
    exact Complex.norm_exp_ofReal_mul_I _
  exact ⟨A16_readout M ζ hζ A, A16_parseval M ζ hζ hnorm A⟩

end Aquarius
