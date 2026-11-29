import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.EquivFin
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic

/-!
# Theorem A0: Equivariant State Contraction, Universal Flow Factorization, and Mordell Split

Constructs the foundational dynamical synthesis `f_t = D ∘ Φ_t ∘ E` and connects
*The Unifier* / *Exact State Contraction* (`ᑕ.`) to continuous and discrete flows,
together with the Mordell residue splitting `Fin 12 ≃ Fin 3 × Fin 4` (`x ≡ 4(x mod 3) - 3(x mod 4)`)
and bounded phase-dial rounding tolerance.
-/

universe u v w

namespace Aquarius

/-! ## 1. Dynamical Flow Semigroups & Equivariant Quotients -/

/-- One-parameter additive flow semigroup `Φ_0 = id`, `Φ_{t+s} = Φ_t ∘ Φ_s`. -/
def IsFlowSemigroup {S : Type u} (Φ : ℝ → S → S) : Prop :=
  (∀ s, Φ 0 s = s) ∧ (∀ t u s, Φ (t + u) s = Φ t (Φ u s))

/-- Candidate computational map `f_t = D ∘ Φ_t ∘ E`. -/
def evalFlow {X S Y : Type*} (E : X → S) (Φ : ℝ → S → S) (D : S → Y) (t : ℝ) : X → Y :=
  fun x => D (Φ t (E x))

/-- Discrete iteration of a single-step return map `F`. -/
def iterMap {S : Type u} (F : S → S) : ℕ → S → S
  | 0, s => s
  | n + 1, s => F (iterMap F n s)

/-- Kernel invariance of a projection `π : S → Q` under `F : S → S`. -/
def KernelInvariant {S : Type u} {Q : Type v} (π : S → Q) (F : S → S) : Prop :=
  ∀ s₁ s₂, π s₁ = π s₂ → π (F s₁) = π (F s₂)

/-- Flow equivariance `π ∘ Φ_t = Φ̄_t ∘ π` for all `t ∈ ℝ`. -/
def FlowEquivariant {S : Type u} {Q : Type v}
    (π : S → Q) (Φ : ℝ → S → S) (Φbar : ℝ → Q → Q) : Prop :=
  ∀ t s, π (Φ t s) = Φbar t (π s)

/-- Theorem A0(a): For surjective `π`, a reduced map `F̄` intertwining `F` exists iff `ker π` is `F`-invariant. -/
theorem A0_quotient_map_iff {S : Type u} {Q : Type v} (π : S → Q)
    (hsurj : Function.Surjective π) (F : S → S) :
    (∃ Fbar : Q → Q, ∀ s, π (F s) = Fbar (π s)) ↔ KernelInvariant π F := by
  constructor
  · rintro ⟨Fbar, hF⟩ s₁ s₂ hπ
    rw [hF s₁, hF s₂, hπ]
  · intro hinv
    refine ⟨fun q => π (F (Classical.choose (hsurj q))), ?_⟩
    intro s
    apply hinv
    exact (Classical.choose_spec (hsurj (π s))).symm

/-- Uniqueness of the reduced quotient evolution under surjective `π`. -/
theorem A0_quotient_map_unique {S : Type u} {Q : Type v} (π : S → Q)
    (hsurj : Function.Surjective π) (F : S → S) (Fbar₁ Fbar₂ : Q → Q)
    (h₁ : ∀ s, π (F s) = Fbar₁ (π s)) (h₂ : ∀ s, π (F s) = Fbar₂ (π s)) :
    Fbar₁ = Fbar₂ := by
  funext q
  obtain ⟨s, rfl⟩ := hsurj q
  exact (h₁ s).symm.trans (h₂ s)

/-- Theorem A0(b): Any equivariant quotient of a flow semigroup inherits the exact semigroup law. -/
theorem A0_reduced_semigroup {S : Type u} {Q : Type v} (π : S → Q)
    (hsurj : Function.Surjective π) (Φ : ℝ → S → S) (Φbar : ℝ → Q → Q)
    (hsemi : IsFlowSemigroup Φ) (heq : FlowEquivariant π Φ Φbar) :
    IsFlowSemigroup Φbar := by
  rcases hsemi with ⟨h0, hadd⟩
  constructor
  · intro q
    obtain ⟨s, rfl⟩ := hsurj q
    rw [← heq 0 s, h0 s]
  · intro t u q
    obtain ⟨s, rfl⟩ := hsurj q
    rw [← heq (t + u) s, hadd t u s, heq t (Φ u s), heq u s]

/-- Exact equivariance across arbitrary discrete iterates `n ∈ ℕ`. -/
theorem A0_iter_contraction {S : Type u} {Q : Type v} (π : S → Q)
    (F : S → S) (Fbar : Q → Q) (h : ∀ s, π (F s) = Fbar (π s)) (n : ℕ) (s : S) :
    π (iterMap F n s) = iterMap Fbar n (π s) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [iterMap]
    rw [h, ih]

/-- Theorem A0(c): Exact contracted factorization `D ∘ Φ_t ∘ E = D̄ ∘ Φ̄_t ∘ (π ∘ E)` at every horizon `t`. -/
theorem A0_contracted_factorization {X S Q Y : Type*}
    (E : X → S) (Φ : ℝ → S → S) (D : S → Y)
    (π : S → Q) (Φbar : ℝ → Q → Q) (Dbar : Q → Y)
    (heq : FlowEquivariant π Φ Φbar) (hD : ∀ s, D s = Dbar (π s)) (t : ℝ) :
    evalFlow E Φ D t = evalFlow (π ∘ E) Φbar Dbar t := by
  funext x
  unfold evalFlow Function.comp
  rw [hD (Φ t (E x)), heq t (E x)]

/-! ## 2. Observation Quotients & Universal Factorization (Integrated from *The Unifier*) -/

def observationSetoid {X : Type u} {I : Type v}
    {V : I → Type w} (O : (i : I) → X → V i) : Setoid X where
  r x y := ∀ i, O i x = O i y
  iseqv := ⟨
    (by intro _ _; rfl),
    (by intro _ _ h i; exact (h i).symm),
    (by intro _ _ _ h₁ h₂ i; exact (h₁ i).trans (h₂ i))⟩

def retainedBoundary {X : Type u} {B : Type v}
    (s : Setoid X) (b : X → B) : Prop :=
  ∀ x y, b x = b y → s.r x y

def exactBoundary {X : Type u} {B : Type v}
    (s : Setoid X) (b : X → B) : Prop :=
  ∀ x y, s.r x y ↔ b x = b y

theorem A0_quotient_card_le {X : Type u} {B : Type v} [Fintype B]
    (s : Setoid X) [Fintype (Quotient s)]
    (b : X → B) (hb : retainedBoundary s b) :
    Fintype.card (Quotient s) ≤ Fintype.card B := by
  classical
  let r : Set.range b → Quotient s := fun z => Quotient.mk s (Classical.choose z.property)
  have hsurj : Function.Surjective r := by
    intro q
    refine Quotient.inductionOn q ?_
    intro x
    refine ⟨⟨b x, ⟨x, rfl⟩⟩, ?_⟩
    apply Quotient.sound
    apply hb
    exact Classical.choose_spec (show b x ∈ Set.range b from ⟨x, rfl⟩)
  calc
    Fintype.card (Quotient s) ≤ Fintype.card (Set.range b) := Fintype.card_le_of_surjective r hsurj
    _ ≤ Fintype.card B := Fintype.card_subtype_le _

noncomputable def exactBoundaryEquiv {X : Type u} {B : Type v}
    (s : Setoid X) (b : X → B)
    (he : exactBoundary s b) (hs : Function.Surjective b) :
    B ≃ Quotient s :=
  Equiv.ofBijective
    (fun y : B => Quotient.mk s (Classical.choose (hs y)))
    ⟨(by
      intro y z h
      have hr : s.r (Classical.choose (hs y)) (Classical.choose (hs z)) := Quotient.exact h
      have hbe := (he _ _).mp hr
      calc
        y = b (Classical.choose (hs y)) := (Classical.choose_spec (hs y)).symm
        _ = b (Classical.choose (hs z)) := hbe
        _ = z := Classical.choose_spec (hs z)),
     (by
      intro q
      refine Quotient.inductionOn q ?_
      intro x
      refine ⟨b x, ?_⟩
      apply Quotient.sound
      exact (he _ _).mpr (Classical.choose_spec (hs (b x))))⟩

theorem A0_exact_boundary_equiv_unique {X : Type u} {B : Type v}
    (s : Setoid X) (b : X → B)
    (he : exactBoundary s b) (hs : Function.Surjective b)
    (e : B ≃ Quotient s)
    (h : ∀ x, e (b x) = Quotient.mk s x) :
    e = exactBoundaryEquiv s b he hs := by
  apply Equiv.ext
  intro y
  obtain ⟨x, rfl⟩ := hs y
  refine (h x).trans ?_
  symm
  apply Quotient.sound
  exact (he _ _).mpr (Classical.choose_spec (hs (b x)))

/-! ## 3. Mordell 12-Sector Residue Split (`Fin 12 ≃ Fin 3 × Fin 4`) & Dial Rounding -/

/-- Mordell's 12-fold reconstruction `x ≡ 4(x mod 3) - 3(x mod 4) (mod 12)` (*The Unifier* T14). -/
theorem A0_mordell_12_int (x : ℤ) :
    (4 * (x % 3) - 3 * (x % 4)) % 12 = x % 12 := by
  omega

def mordellSplit12 (x : Fin 12) : Fin 3 × Fin 4 :=
  (⟨x.val % 3, Nat.mod_lt _ (by decide)⟩, ⟨x.val % 4, Nat.mod_lt _ (by decide)⟩)

def mordellJoin12 (p : Fin 3 × Fin 4) : Fin 12 :=
  ⟨(4 * p.1.val + 9 * p.2.val) % 12, Nat.mod_lt _ (by decide)⟩

theorem A0_mordell_left_inv (x : Fin 12) :
    mordellJoin12 (mordellSplit12 x) = x := by
  apply Fin.ext
  have hx := x.isLt
  dsimp [mordellJoin12, mordellSplit12]
  omega

theorem A0_mordell_right_inv (p : Fin 3 × Fin 4) :
    mordellSplit12 (mordellJoin12 p) = p := by
  rcases p with ⟨a, b⟩
  have ha := a.isLt
  have hb := b.isLt
  ext <;> dsimp [mordellJoin12, mordellSplit12] <;> omega

/-- Canonical bijection bridging the `N = 12` ring directly to `(Fin 3) × (Fin 4)`. -/
def mordell12Equiv : Fin 12 ≃ Fin 3 × Fin 4 where
  toFun := mordellSplit12
  invFun := mordellJoin12
  left_inv := A0_mordell_left_inv
  right_inv := A0_mordell_right_inv

/-- Rounded dial reader tolerance (*The Unifier* T15): error `< 1 / (2n)` recovers exact tick `a`. -/
theorem A0_dial_rounding_exact (n : ℕ) (hn : 0 < n) (a : ℤ) (θ : ℝ)
    (h : |θ - (a : ℝ) / (n : ℝ)| < 1 / (2 * (n : ℝ))) :
    Int.floor ((n : ℝ) * θ + 1 / 2) = a := by
  have hnpos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hnpos
  rcases abs_lt.mp h with ⟨hlo, hhi⟩
  have h1 : -(1 / 2 : ℝ) < (n : ℝ) * (θ - (a : ℝ) / (n : ℝ)) := by
    have := mul_lt_mul_of_pos_left hlo hnpos
    have hr : (n : ℝ) * (-(1 / (2 * (n : ℝ)))) = -(1 / 2 : ℝ) := by field_simp [hn0]
    linarith
  have h2 : (n : ℝ) * (θ - (a : ℝ) / (n : ℝ)) < 1 / 2 := by
    have := mul_lt_mul_of_pos_left hhi hnpos
    have hr : (n : ℝ) * (1 / (2 * (n : ℝ))) = (1 / 2 : ℝ) := by field_simp [hn0]
    linarith
  have hexp : (n : ℝ) * (θ - (a : ℝ) / (n : ℝ)) = (n : ℝ) * θ - (a : ℝ) := by
    field_simp [hn0]
  rw [hexp] at h1 h2
  rw [Int.floor_eq_iff]
  constructor <;> linarith

/-! ## 4. Bridge Laws & Incompressibility Converse Across the Sixteen Canonical Papers (Prop. 1.1) -/

/-- Prop. 1.1(a): Injective fiber-seed boundary principle (*Three-Bit Cyclic Inversion*, *Winding* W9).
If `b : G → B` is injective on the fiber `{g | F g = y}`, its restriction to the fiber is a retained
boundary for identity on the fiber and bounds the fiber cardinality by `|B|`. -/
theorem A0_fiber_seed_bound {G Y B : Type*} (F : G → Y) (y : Y) (b : G → B)
    (hinj : ∀ {g₁ g₂}, F g₁ = y → F g₂ = y → b g₁ = b g₂ → g₁ = g₂) :
    retainedBoundary (observationSetoid (fun (_ : Unit) (x : {g // F g = y}) => x))
      (fun x => b x.1) ∧
    ∀ [Fintype {g // F g = y}] [Fintype B], Fintype.card {g // F g = y} ≤ Fintype.card B := by
  refine ⟨?_, ?_⟩
  · intro x₁ x₂ hb _
    exact Subtype.ext (hinj x₁.2 x₂.2 hb)
  · intro _ _
    have hsub : Function.Injective (fun x : {g // F g = y} => b x.1) :=
      fun x₁ x₂ hb => Subtype.ext (hinj x₁.2 x₂.2 hb)
    exact Fintype.card_le_of_injective _ hsub

/-- Threshold-indicator vector `c_j(u) = decide (θ_j ≤ u)` for `m` parallel offsets. -/
def thresholdVec {m : ℕ} (θ : Fin m → ℤ) (u : ℤ) : Fin m → Bool :=
  fun j => decide (θ j ≤ u)

/-- Prop. 1.1(b): Ordered threshold-chain frontier bound (*Ordered Carry Frontiers* Theorem 1).
Across any finite prefix set `S : Finset ℤ` (in particular `{0, ..., B^i - 1}`), `m` threshold
indicators move monotonically with `u` and attain at most `m + 1` distinct joint vectors. -/
theorem A0_threshold_chain_bound {m : ℕ} (θ : Fin m → ℤ) :
    (∀ {u v : ℤ}, u ≤ v → ∀ j, thresholdVec θ u j = true → thresholdVec θ v j = true) ∧
    ∀ S : Finset ℤ, by classical exact (S.image (thresholdVec θ)).card ≤ m + 1 := by
  have hmono : ∀ {u v : ℤ}, u ≤ v → ∀ j, thresholdVec θ u j = true → thresholdVec θ v j = true := by
    intro u v huv j hj
    simp only [thresholdVec, decide_eq_true_eq] at hj ⊢
    exact le_trans hj huv
  refine ⟨hmono, ?_⟩
  intro S
  classical
  let C : Finset (Fin m → Bool) := S.image (thresholdVec θ)
  let countTrue : (Fin m → Bool) → Fin (m + 1) := fun w =>
    ⟨(Finset.univ.filter (fun j => w j = true)).card,
      Nat.lt_succ_of_le ((Finset.card_filter_le _ _).trans_eq (Finset.card_fin m))⟩
  have hinj_on : Set.InjOn countTrue (C : Set (Fin m → Bool)) := by
    intro w₁ hw₁ w₂ hw₂ hcnt
    rcases Finset.mem_image.mp hw₁ with ⟨u₁, _, rfl⟩
    rcases Finset.mem_image.mp hw₂ with ⟨u₂, _, rfl⟩
    have hcard : (Finset.univ.filter (fun j => thresholdVec θ u₁ j = true)).card =
        (Finset.univ.filter (fun j => thresholdVec θ u₂ j = true)).card :=
      congrArg Fin.val hcnt
    have heq_set : Finset.univ.filter (fun j => thresholdVec θ u₁ j = true) =
        Finset.univ.filter (fun j => thresholdVec θ u₂ j = true) := by
      rcases le_total u₁ u₂ with h12 | h21
      · apply Finset.eq_of_subset_of_card_le
        · intro j hj
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
          exact hmono h12 j hj
        · exact hcard.ge
      · symm
        apply Finset.eq_of_subset_of_card_le
        · intro j hj
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
          exact hmono h21 j hj
        · exact hcard.le
    funext j
    have hmem : (j ∈ Finset.univ.filter (fun k => thresholdVec θ u₁ k = true)) ↔
        (j ∈ Finset.univ.filter (fun k => thresholdVec θ u₂ k = true)) := by
      rw [heq_set]
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hmem
    cases h1 : thresholdVec θ u₁ j <;> cases h2 : thresholdVec θ u₂ j
    · rfl
    · exfalso; exact Bool.false_ne_true (h1.symm.trans (hmem.mpr h2))
    · exfalso; exact Bool.false_ne_true (h2.symm.trans (hmem.mp h1))
    · rfl
  calc C.card = (C.image countTrue).card := (Finset.card_image_of_injOn hinj_on).symm
    _ ≤ (Finset.univ : Finset (Fin (m + 1))).card := Finset.card_le_card (Finset.subset_univ _)
    _ = m + 1 := Finset.card_fin (m + 1)

/-- Prop. 1.1(c): Cut-defect coboundary identity and linear kernel summary criterion
(*Affine Cycles* Lemma 1 & Lemma 4, *Cyclic-Shift Energies* Theorem 1, *Aquarius* A12(a)). -/
theorem A0_cut_coboundary_and_linear_kernel
    {X G K V W U : Type*} [AddCommGroup G] [Ring K]
    [AddCommGroup V] [Module K V] [AddCommGroup W] [Module K W] [AddCommGroup U] [Module K U]
    (Pk Sk : X → X) (Ck Bk : X → G) (L : V →ₗ[K] W) (a : W) (S : V →ₗ[K] U) :
    (∀ x : X, (Bk (Pk x) + Ck (Sk (Pk x))) - (Ck x + Bk (Pk x)) = Ck (Sk (Pk x)) - Ck x) ∧
    (retainedBoundary (observationSetoid (fun (_ : Unit) (v : V) => L v + a)) (fun v => S v) ↔
      LinearMap.ker S ≤ LinearMap.ker L) := by
  refine ⟨?_, ?_⟩
  · intro x; abel
  · constructor
    · intro hret v hv
      rw [LinearMap.mem_ker] at hv ⊢
      have heq : S v = S 0 := by rw [hv, map_zero]
      have hobs := hret v 0 heq ()
      dsimp only at hobs
      rw [map_zero] at hobs
      exact add_right_cancel hobs
    · intro hker x y hS _
      dsimp only
      have hsub : x - y ∈ LinearMap.ker S := by
        rw [LinearMap.mem_ker, map_sub, sub_eq_zero]
        exact hS
      have hL : x - y ∈ LinearMap.ker L := hker hsub
      rw [LinearMap.mem_ker, map_sub, sub_eq_zero] at hL
      rw [hL]

/-- Prop. 1.1(d): Exact incompressibility converse (*Two Sparse Binary Operators* Corollary 5).
If a family of linear maps `(A_i)` admits only `⊥` and `⊤` as common invariant submodules, then any
affine map `x ↦ Q x + c` intertwining every `A_i` via arbitrary (possibly nonlinear) maps `g_i` has
linear part `Q = 0` or `Q` injective. -/
theorem A0_irreducible_incompressibility
    {K V U ι : Type*} [Ring K] [AddCommGroup V] [Module K V] [AddCommGroup U] [Module K U]
    (A : ι → V →ₗ[K] V)
    (hirr : ∀ W : Submodule K V, (∀ i, ∀ x ∈ W, A i x ∈ W) → W = ⊥ ∨ W = ⊤)
    (Q : V →ₗ[K] U) (c : U) (g : ι → U → U)
    (heq : ∀ i x, Q (A i x) + c = g i (Q x + c)) :
    (∀ x, Q x = 0) ∨ Function.Injective Q := by
  have hinv : ∀ i, ∀ x ∈ LinearMap.ker Q, A i x ∈ LinearMap.ker Q := by
    intro i x hx
    rw [LinearMap.mem_ker] at hx ⊢
    have h0 := heq i 0
    rw [map_zero, map_zero, zero_add] at h0
    have hx_eq := heq i x
    rw [hx, zero_add, ← h0] at hx_eq
    exact add_right_cancel (hx_eq.trans (zero_add c).symm)
  rcases hirr (LinearMap.ker Q) hinv with hbot | htop
  · right
    exact LinearMap.ker_eq_bot.mp hbot
  · left
    intro x
    have hx : x ∈ (⊤ : Submodule K V) := Submodule.mem_top
    rw [← htop, LinearMap.mem_ker] at hx
    exact hx

end Aquarius
