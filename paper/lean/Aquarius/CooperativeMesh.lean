import Aquarius.CorotatingResonance
import Mathlib.Logic.Relation
import Mathlib.Data.Finset.Sort
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.MeasureTheory.Measure.CharacteristicFunction.Basic
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Integration

/-!
# Theorems A23, A24, and A25: Multi-Oscillator Shared-State Equilibrium and Exact Conservation

Aquarius 2.1. Additive to Theorems `A0`--`A22`: nothing upstream is modified.

**Theorem A23 (Counter-Rotating Dual-Lens Dyadic Partition and Harmonic Wave Cancellation).**
  (a) On the manifold `[0, 2^D)` a ledger of dyadic cells (allocated apertures and remaining
      negative space) moves by splitting a free cell into its two buddies, allocating, releasing,
      and merging. Every move preserves the cover count of every state and the total width, so
      every reachable ledger covers each of the `2^D` states exactly once (zero gaps, zero
      overlaps) with widths summing to `2^D`. Carving an aperture any number of levels below a
      free cell is a finite sequence of such moves.
  (b) The mirror lens at `-θ_j` carries the conjugate phasor, the phasor of the lens at
      `θ_{N-j}`. The ideal phasor sum `S_m = ∑_j e^{i m 2π j / N}` is `N` when `N ∣ m` and `0`
      otherwise. For pairwise independent Gaussian phase jitter of variance `σ²`,
      `𝔼 |Z_m|² = N + (|S_m|² - N) e^{-m² σ²}`, which is `N (1 - e^{-m² σ²})` for `1 ≤ m ≤ N-1`.

**Theorem A24 (Order-Independent Co-Rotating Set-Union Convergence and Exact `Q64.64`
Conservation).**
  (a) Event sets under union form a semilattice; the state of a node after any delivery schedule
      is the union of everything delivered, so permutations and duplications of delivered events
      reach the same set and the same canonical sorted commitment root.
  (b) Fixed-point settlement with payout `⌊c / U⌋` and carry `c mod U` conserves
      `U · paid + carry + vault` exactly, per account and in total, for contributor and verifier
      pools together, across every sequence of epochs.

**Theorem A25 (Asymmetric Cooperative Equilibrium Across Heterogeneous Hardware).**
  (a) In the stated payoff model the ring return per joule exceeds the standalone return by
      `(ρ (f + s - f s - s_R) + v + t) / e`, strictly positive for every energy cost.
  (b) A non-empty regime of reward densities makes the separable-tensor device profitable in the
      ring while the legacy device is unprofitable standalone; a verifying node is profitable
      exactly when `β R > ε`; joining is strictly dominant, so the all-ring profile is the unique
      Nash equilibrium and payoff-dominates.

All declarations are proved on the standard axioms alone.
-/

namespace Aquarius

open scoped BigOperators

/-! ## Theorem A23: Counter-Rotating Dual-Lens Dyadic Partition and Harmonic Wave Cancellation -/

/-! ### Part (a): exact fractal partition conservation -/

/-- A dyadic aperture of the manifold `[0, 2^D)`: the cell of zoom depth `depth` and index
    `index` is the aligned interval `[index · 2^(D - depth), (index + 1) · 2^(D - depth))`. -/
structure DyadicCell where
  depth : ℕ
  index : ℕ

namespace DyadicCell

/-- Width `2^(D - d)` of a cell of zoom depth `d`. -/
def width (D : ℕ) (c : DyadicCell) : ℕ := 2 ^ (D - c.depth)

/-- Lower end of a cell: a multiple of its width. -/
def lo (D : ℕ) (c : DyadicCell) : ℕ := c.index * 2 ^ (D - c.depth)

/-- Membership of a state in a cell. -/
def Mem (D : ℕ) (c : DyadicCell) (x : ℕ) : Prop := c.lo D ≤ x ∧ x < c.lo D + c.width D

instance decidableMem (D : ℕ) (c : DyadicCell) (x : ℕ) : Decidable (c.Mem D x) :=
  inferInstanceAs (Decidable (c.lo D ≤ x ∧ x < c.lo D + c.width D))

/-- Left child of a cell. -/
def left (c : DyadicCell) : DyadicCell := ⟨c.depth + 1, 2 * c.index⟩

/-- Right child of a cell: the buddy of the left child. -/
def right (c : DyadicCell) : DyadicCell := ⟨c.depth + 1, 2 * c.index + 1⟩

/-- Every cell is aligned: its lower end is a multiple of its width. -/
theorem aligned (D : ℕ) (c : DyadicCell) : c.width D ∣ c.lo D :=
  Dvd.intro_left c.index rfl

/-- The root cell is the whole manifold. -/
theorem mem_root (D x : ℕ) : (⟨0, 0⟩ : DyadicCell).Mem D x ↔ x < 2 ^ D := by
  simp [Mem, lo, width]

/-- A cell above the finest level is the disjoint union of its two children. -/
theorem split_bounds (D : ℕ) (c : DyadicCell) (h : c.depth < D) :
    ∃ a w : ℕ, c.lo D = 2 * a ∧ c.width D = 2 * w ∧ c.left.lo D = 2 * a ∧ c.left.width D = w ∧
      c.right.lo D = 2 * a + w ∧ c.right.width D = w := by
  have e : 2 ^ (D - c.depth) = 2 * 2 ^ (D - (c.depth + 1)) := by
    have h1 : D - c.depth = (D - (c.depth + 1)) + 1 := by omega
    rw [h1, pow_succ]
    ring
  refine ⟨c.index * 2 ^ (D - (c.depth + 1)), 2 ^ (D - (c.depth + 1)), ?_, ?_, ?_, ?_, ?_, ?_⟩
  · show c.index * 2 ^ (D - c.depth) = 2 * (c.index * 2 ^ (D - (c.depth + 1)))
    rw [e]
    ring
  · exact e
  · show 2 * c.index * 2 ^ (D - (c.depth + 1)) = 2 * (c.index * 2 ^ (D - (c.depth + 1)))
    ring
  · rfl
  · show (2 * c.index + 1) * 2 ^ (D - (c.depth + 1)) =
      2 * (c.index * 2 ^ (D - (c.depth + 1))) + 2 ^ (D - (c.depth + 1))
    ring
  · rfl

/-- Widths add under splitting. -/
theorem width_split (D : ℕ) (c : DyadicCell) (h : c.depth < D) :
    c.left.width D + c.right.width D = c.width D := by
  obtain ⟨a, w, -, h2, -, h4, -, h6⟩ := split_bounds D c h
  omega

/-- A state lies in a cell exactly when it lies in one of the two children, never in both. -/
theorem mem_split (D : ℕ) (c : DyadicCell) (h : c.depth < D) (x : ℕ) :
    (c.Mem D x ↔ c.left.Mem D x ∨ c.right.Mem D x) ∧ ¬ (c.left.Mem D x ∧ c.right.Mem D x) := by
  obtain ⟨a, w, h1, h2, h3, h4, h5, h6⟩ := split_bounds D c h
  unfold Mem
  rw [h1, h2, h3, h4, h5, h6]
  omega

/-- Indicator form of `mem_split`. -/
theorem indicator_split (D : ℕ) (c : DyadicCell) (h : c.depth < D) (x : ℕ) :
    (if c.left.Mem D x then 1 else 0) + (if c.right.Mem D x then 1 else 0) =
      (if c.Mem D x then 1 else 0) := by
  obtain ⟨hiff, hdisj⟩ := mem_split D c h x
  by_cases hl : c.left.Mem D x
  · have hr : ¬ c.right.Mem D x := fun hr => hdisj ⟨hl, hr⟩
    have hc : c.Mem D x := hiff.mpr (Or.inl hl)
    simp [hl, hr, hc]
  · by_cases hr : c.right.Mem D x
    · have hc : c.Mem D x := hiff.mpr (Or.inr hr)
      simp [hl, hr, hc]
    · have hc : ¬ c.Mem D x := fun hc => (hiff.mp hc).elim hl hr
      simp [hl, hr, hc]

end DyadicCell

/-- Number of cells of a family containing the state `x`. -/
def coverCount (D : ℕ) (cells : Multiset DyadicCell) (x : ℕ) : ℕ :=
  Multiset.countP (fun c : DyadicCell => c.Mem D x) cells

/-- Total width of a family of cells. -/
def totalWidth (D : ℕ) (cells : Multiset DyadicCell) : ℕ :=
  (cells.map (DyadicCell.width D)).sum

/-- The aperture ledger: allocated apertures and the remaining negative space. -/
structure ApertureLedger where
  alloc : Multiset DyadicCell
  free : Multiset DyadicCell

/-- The initial ledger: nothing allocated, the whole manifold free. -/
def ApertureLedger.init : ApertureLedger := ⟨0, (⟨0, 0⟩ : DyadicCell) ::ₘ 0⟩

/-- All cells of a ledger. -/
def ApertureLedger.cells (A : ApertureLedger) : Multiset DyadicCell := A.alloc + A.free

/-- One ledger move on the manifold `[0, 2^D)`: split a free cell into its two buddies,
    allocate a free cell, release an allocated cell, or merge two free buddies. -/
inductive LedgerStep (D : ℕ) : ApertureLedger → ApertureLedger → Prop
  | split (A F : Multiset DyadicCell) (c : DyadicCell) (h : c.depth < D) :
      LedgerStep D ⟨A, c ::ₘ F⟩ ⟨A, c.left ::ₘ c.right ::ₘ F⟩
  | allocate (A F : Multiset DyadicCell) (c : DyadicCell) :
      LedgerStep D ⟨A, c ::ₘ F⟩ ⟨c ::ₘ A, F⟩
  | release (A F : Multiset DyadicCell) (c : DyadicCell) :
      LedgerStep D ⟨c ::ₘ A, F⟩ ⟨A, c ::ₘ F⟩
  | merge (A F : Multiset DyadicCell) (c : DyadicCell) (h : c.depth < D) :
      LedgerStep D ⟨A, c.left ::ₘ c.right ::ₘ F⟩ ⟨A, c ::ₘ F⟩

/-- Ledgers reachable from the initial ledger by finitely many moves. -/
def LedgerReachable (D : ℕ) (A : ApertureLedger) : Prop :=
  Relation.ReflTransGen (LedgerStep D) ApertureLedger.init A

/-- **Theorem A23(a), step invariance of the cover.** Every ledger move preserves the number of
    cells containing each state. -/
theorem A23_a_step_cover (D : ℕ) {A B : ApertureLedger} (h : LedgerStep D A B) (x : ℕ) :
    coverCount D B.cells x = coverCount D A.cells x := by
  cases h with
  | split A F c hc =>
    simp only [ApertureLedger.cells, coverCount, Multiset.countP_add, Multiset.countP_cons]
    have := DyadicCell.indicator_split D c hc x
    omega
  | allocate A F c =>
    simp only [ApertureLedger.cells, coverCount, Multiset.countP_add, Multiset.countP_cons]
    omega
  | release A F c =>
    simp only [ApertureLedger.cells, coverCount, Multiset.countP_add, Multiset.countP_cons]
    omega
  | merge A F c hc =>
    simp only [ApertureLedger.cells, coverCount, Multiset.countP_add, Multiset.countP_cons]
    have := DyadicCell.indicator_split D c hc x
    omega

/-- **Theorem A23(a), step invariance of the width.** Every ledger move preserves the sum of
    interval widths over all allocated apertures and all remaining negative space. -/
theorem A23_a_step_width (D : ℕ) {A B : ApertureLedger} (h : LedgerStep D A B) :
    totalWidth D B.cells = totalWidth D A.cells := by
  cases h with
  | split A F c hc =>
    simp only [ApertureLedger.cells, totalWidth, Multiset.map_add, Multiset.map_cons,
      Multiset.sum_add, Multiset.sum_cons]
    have := DyadicCell.width_split D c hc
    omega
  | allocate A F c =>
    simp only [ApertureLedger.cells, totalWidth, Multiset.map_add, Multiset.map_cons,
      Multiset.sum_add, Multiset.sum_cons]
    omega
  | release A F c =>
    simp only [ApertureLedger.cells, totalWidth, Multiset.map_add, Multiset.map_cons,
      Multiset.sum_add, Multiset.sum_cons]
    omega
  | merge A F c hc =>
    simp only [ApertureLedger.cells, totalWidth, Multiset.map_add, Multiset.map_cons,
      Multiset.sum_add, Multiset.sum_cons]
    have := DyadicCell.width_split D c hc
    omega

/-- **Theorem A23(a), exact cover.** In every reachable ledger each state of the manifold lies in
    exactly one cell, and no cell reaches outside the manifold. -/
theorem A23_a_exact_cover (D : ℕ) {A : ApertureLedger} (h : LedgerReachable D A) (x : ℕ) :
    coverCount D A.cells x = if x < 2 ^ D then 1 else 0 := by
  unfold LedgerReachable at h
  induction h with
  | refl =>
    show Multiset.countP (fun c : DyadicCell => c.Mem D x)
      (0 + (⟨0, 0⟩ : DyadicCell) ::ₘ 0) = _
    rw [zero_add, Multiset.countP_cons, Multiset.countP_zero, zero_add]
    simp only [DyadicCell.mem_root]
  | tail _ hstep ih => rw [A23_a_step_cover D hstep x, ih]

/-- **Theorem A23(a), width conservation.** In every reachable ledger the widths of the allocated
    apertures and of the remaining negative space sum to exactly `2^D`. -/
theorem A23_a_width_conservation (D : ℕ) {A : ApertureLedger} (h : LedgerReachable D A) :
    totalWidth D A.alloc + totalWidth D A.free = 2 ^ D := by
  have key : totalWidth D A.cells = 2 ^ D := by
    unfold LedgerReachable at h
    induction h with
    | refl =>
      simp [ApertureLedger.cells, ApertureLedger.init, totalWidth, DyadicCell.width]
    | tail _ hstep ih => rw [A23_a_step_width D hstep, ih]
  simpa [ApertureLedger.cells, totalWidth, Multiset.map_add, Multiset.sum_add] using key

/-- **Theorem A23(a), Kraft's inequality.** The allocated apertures of a reachable ledger satisfy
    `∑ 2^(D - d) ≤ 2^D`, the integer form of Kraft's inequality `∑ 2^(-d) ≤ 1`, and the slack is
    exactly the width of the remaining negative space. -/
theorem A23_a_kraft (D : ℕ) {A : ApertureLedger} (h : LedgerReachable D A) :
    totalWidth D A.alloc ≤ 2 ^ D ∧ 2 ^ D - totalWidth D A.alloc = totalWidth D A.free := by
  have hw := A23_a_width_conservation D h
  refine ⟨Nat.le.intro hw, ?_⟩
  rw [← hw]
  exact Nat.add_sub_cancel_left _ _

/-- **Theorem A23(a), zero gaps.** Every state of the manifold lies in some cell. -/
theorem A23_a_no_gap (D : ℕ) {A : ApertureLedger} (h : LedgerReachable D A) (x : ℕ)
    (hx : x < 2 ^ D) : ∃ c ∈ A.cells, c.Mem D x := by
  have hc : coverCount D A.cells x = 1 := by
    rw [A23_a_exact_cover D h x]
    simp [hx]
  have hpos : 0 < Multiset.countP (fun c : DyadicCell => c.Mem D x) A.cells := by
    unfold coverCount at hc
    omega
  exact Multiset.countP_pos.mp hpos

/-- **Theorem A23(a), zero overlaps.** Two distinct entries of a reachable ledger are disjoint. -/
theorem A23_a_no_overlap (D : ℕ) {A : ApertureLedger} (h : LedgerReachable D A)
    (c₁ c₂ : DyadicCell) (rest : Multiset DyadicCell) (hcells : A.cells = c₁ ::ₘ c₂ ::ₘ rest)
    (x : ℕ) : ¬ (c₁.Mem D x ∧ c₂.Mem D x) := by
  rintro ⟨h1, h2⟩
  have hc := A23_a_exact_cover D h x
  rw [hcells] at hc
  unfold coverCount at hc
  rw [Multiset.countP_cons, Multiset.countP_cons] at hc
  have e1 : (if c₁.Mem D x then 1 else 0) = 1 := by simp [h1]
  have e2 : (if c₂.Mem D x then 1 else 0) = 1 := by simp [h2]
  have hle : (if x < 2 ^ D then 1 else 0) ≤ 1 := by split_ifs <;> omega
  simp only [e1, e2] at hc
  omega

/-- **Theorem A23(a), containment.** Every cell of a reachable ledger lies inside the manifold. -/
theorem A23_a_inside (D : ℕ) {A : ApertureLedger} (h : LedgerReachable D A) (c : DyadicCell)
    (hc : c ∈ A.cells) (x : ℕ) (hx : c.Mem D x) : x < 2 ^ D := by
  by_contra hlt
  have hcov : coverCount D A.cells x = 0 := by
    rw [A23_a_exact_cover D h x]
    simp [hlt]
  have hpos : 0 < Multiset.countP (fun c : DyadicCell => c.Mem D x) A.cells :=
    Multiset.countP_pos.mpr ⟨c, hc, hx⟩
  unfold coverCount at hcov
  omega

/-- Carve along a path of child choices below a cell: the reached cell and the buddies left
    behind as negative space. -/
def carve (c : DyadicCell) : List Bool → DyadicCell × Multiset DyadicCell
  | [] => (c, 0)
  | b :: bs =>
      ((carve (if b then c.right else c.left) bs).1,
        (if b then c.left else c.right) ::ₘ (carve (if b then c.right else c.left) bs).2)

/-- The carved aperture lies `path.length` levels below the cell it is carved from. -/
theorem carve_depth (c : DyadicCell) (path : List Bool) :
    (carve c path).1.depth = c.depth + path.length := by
  induction path generalizing c with
  | nil => simp [carve]
  | cons b bs ih =>
    simp only [carve, List.length_cons]
    rw [ih]
    cases b <;> simp [DyadicCell.left, DyadicCell.right] <;> omega

/-- **Theorem A23(a), carving is a sequence of moves.** Carving an aperture `path.length` levels
    below a free cell and allocating it is a finite sequence of ledger moves. -/
theorem A23_a_carve_steps (D : ℕ) (A F : Multiset DyadicCell) (c : DyadicCell)
    (path : List Bool) (h : c.depth + path.length ≤ D) :
    Relation.ReflTransGen (LedgerStep D) ⟨A, c ::ₘ F⟩
      ⟨(carve c path).1 ::ₘ A, (carve c path).2 + F⟩ := by
  induction path generalizing c F with
  | nil =>
    have e : (⟨(carve c []).1 ::ₘ A, (carve c []).2 + F⟩ : ApertureLedger) = ⟨c ::ₘ A, F⟩ := by
      simp [carve]
    rw [e]
    exact Relation.ReflTransGen.single (LedgerStep.allocate A F c)
  | cons b bs ih =>
    have hlen : c.depth + (bs.length + 1) ≤ D := by simpa using h
    have hc : c.depth < D := by omega
    have hsplit : LedgerStep D ⟨A, c ::ₘ F⟩ ⟨A, c.left ::ₘ c.right ::ₘ F⟩ :=
      LedgerStep.split A F c hc
    cases b with
    | false =>
      have hih := ih (c.right ::ₘ F) c.left (by simp only [DyadicCell.left]; omega)
      have e : (⟨(carve c (false :: bs)).1 ::ₘ A, (carve c (false :: bs)).2 + F⟩ :
          ApertureLedger) = ⟨(carve c.left bs).1 ::ₘ A, (carve c.left bs).2 + c.right ::ₘ F⟩ := by
        simp [carve, Multiset.cons_add, Multiset.add_cons]
      rw [e]
      exact Relation.ReflTransGen.head hsplit hih
    | true =>
      have hih := ih (c.left ::ₘ F) c.right (by simp only [DyadicCell.right]; omega)
      have e : (⟨(carve c (true :: bs)).1 ::ₘ A, (carve c (true :: bs)).2 + F⟩ :
          ApertureLedger) = ⟨(carve c.right bs).1 ::ₘ A, (carve c.right bs).2 + c.left ::ₘ F⟩ := by
        simp [carve, Multiset.cons_add, Multiset.add_cons]
      rw [e]
      rw [Multiset.cons_swap] at hsplit
      exact Relation.ReflTransGen.head hsplit hih

/-- **Theorem A23(a), allocation.** Carving an aperture from the negative space of a reachable
    ledger gives a reachable ledger: disjointness, exact cover, and the width sum survive every
    allocation, whatever the mix of zoom depths. -/
theorem A23_a_carve_reachable (D : ℕ) (A F : Multiset DyadicCell) (c : DyadicCell)
    (path : List Bool) (h : c.depth + path.length ≤ D)
    (hreach : LedgerReachable D ⟨A, c ::ₘ F⟩) :
    LedgerReachable D ⟨(carve c path).1 ::ₘ A, (carve c path).2 + F⟩ :=
  Relation.ReflTransGen.trans hreach (A23_a_carve_steps D A F c path h)

/-- The carved aperture has width `2^(D - d)` at its zoom depth `d`. -/
theorem A23_a_carve_width (D : ℕ) (c : DyadicCell) (path : List Bool) :
    (carve c path).1.width D = 2 ^ (D - (c.depth + path.length)) := by
  unfold DyadicCell.width
  rw [carve_depth]

/-- **Theorem A23(a), buddies left by carving.** Carving `path.length` levels below a cell
    leaves exactly one buddy per level in the negative space. -/
theorem A23_a_carve_buddies (c : DyadicCell) (path : List Bool) :
    Multiset.card (carve c path).2 = path.length := by
  induction path generalizing c with
  | nil => simp [carve]
  | cons b bs ih =>
    simp only [carve, Multiset.card_cons, List.length_cons]
    rw [ih]

/-- **Theorem A23(a), relabelling.** Under any bijection `H` of the manifold onto a labelled
    space (the 3D Hilbert curve onto the lattice cube), every labelled point lies in the image of
    exactly one cell of a reachable ledger. -/
theorem A23_a_hilbert_transport {α : Type*} (D : ℕ) (H : Fin (2 ^ D) ≃ α) {A : ApertureLedger}
    (h : LedgerReachable D A) (y : α) : coverCount D A.cells (H.symm y : ℕ) = 1 := by
  rw [A23_a_exact_cover D h]
  simp [(H.symm y).isLt]

/-- The 36-bit manifold has `68,719,476,736` states. -/
theorem A23_a_manifold_states : (2 : ℕ) ^ 36 = 68719476736 := by norm_num

/-- At zoom depths `d ≤ 24` every aperture of the 36-bit manifold holds at least `4096` states. -/
theorem A23_a_min_aperture {d : ℕ} (hd : d ≤ 24) : 4096 ≤ 2 ^ (36 - d) := by
  calc 4096 = 2 ^ 12 := by norm_num
    _ ≤ 2 ^ (36 - d) := Nat.pow_le_pow_right (by norm_num) (by omega)

/-! ### Part (b): harmonic wave cancellation and the Gaussian phase-jitter identity -/

/-- Unit phasor `e^{i t x}`. -/
noncomputable def jitterPhasor (t x : ℝ) : ℂ :=
  Complex.exp ((t : ℂ) * (x : ℂ) * Complex.I)

/-- Lens phase `θ_j = 2π j / N`. -/
noncomputable def lensPhase (N j : ℕ) : ℝ := 2 * Real.pi * j / N

/-- Unit phasor of harmonic `m` at phase `φ`: `e^{i m φ}`. -/
noncomputable def phasor (m : ℕ) (φ : ℝ) : ℂ := jitterPhasor m φ

/-- Ideal phasor sum `S_m = ∑_{j < N} e^{i m θ_j}`. -/
noncomputable def idealSum (N m : ℕ) : ℂ := ∑ j : Fin N, phasor m (lensPhase N j)

theorem jitterPhasor_norm (t x : ℝ) : ‖jitterPhasor t x‖ = 1 := by
  unfold jitterPhasor
  have h : ((t : ℂ) * (x : ℂ) * Complex.I) = ((t * x : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [h]
  exact Complex.norm_exp_ofReal_mul_I _

theorem jitterPhasor_conj (t x : ℝ) :
    (starRingEnd ℂ) (jitterPhasor t x) = jitterPhasor (-t) x := by
  unfold jitterPhasor
  rw [← Complex.exp_conj]
  congr 1
  simp only [map_mul, Complex.conj_ofReal, Complex.conj_I]
  push_cast
  ring

theorem jitterPhasor_mul_neg (t x : ℝ) : jitterPhasor t x * jitterPhasor (-t) x = 1 := by
  rw [← jitterPhasor_conj, Complex.mul_conj', jitterPhasor_norm]
  norm_num

theorem jitterPhasor_continuous (t : ℝ) : Continuous (jitterPhasor t) := by
  unfold jitterPhasor
  fun_prop

theorem phasor_add (m : ℕ) (θ e : ℝ) : phasor m (θ + e) = phasor m θ * jitterPhasor m e := by
  unfold phasor jitterPhasor
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem phasor_mul_conj (m : ℕ) (θ : ℝ) : phasor m θ * (starRingEnd ℂ) (phasor m θ) = 1 := by
  unfold phasor
  rw [jitterPhasor_conj, jitterPhasor_mul_neg]

/-- The lens phasor is a power of the primitive `N`-th root of unity. -/
theorem phasor_lens (N m j : ℕ) :
    phasor m (lensPhase N j) = Complex.exp (2 * Real.pi * Complex.I / N) ^ (m * j) := by
  unfold phasor jitterPhasor lensPhase
  rw [← Complex.exp_nat_mul]
  congr 1
  push_cast
  ring

theorem idealSum_eq_geom (N m : ℕ) :
    idealSum N m =
      ∑ j ∈ Finset.range N, (Complex.exp (2 * Real.pi * Complex.I / N) ^ m) ^ j := by
  unfold idealSum
  rw [Fin.sum_univ_eq_sum_range (fun j => phasor m (lensPhase N j)) N]
  apply Finset.sum_congr rfl
  intro j _
  rw [phasor_lens, pow_mul]

/-- **Theorem A23(b), harmonic sum.** `S_m = N` when `N ∣ m` and `S_m = 0` otherwise. -/
theorem A23_b_harmonic_sum (N m : ℕ) (hN : 0 < N) :
    idealSum N m = if N ∣ m then (N : ℂ) else 0 := by
  have hζ := Complex.isPrimitiveRoot_exp N hN.ne'
  rw [idealSum_eq_geom]
  split_ifs with hdvd
  · have h1 : Complex.exp (2 * Real.pi * Complex.I / N) ^ m = 1 :=
      (hζ.pow_eq_one_iff_dvd m).mpr hdvd
    simp [h1]
  · have h1 : Complex.exp (2 * Real.pi * Complex.I / N) ^ m ≠ 1 :=
      fun h => hdvd ((hζ.pow_eq_one_iff_dvd m).mp h)
    have h2 : (Complex.exp (2 * Real.pi * Complex.I / N) ^ m) ^ N = 1 := by
      rw [← pow_mul, Nat.mul_comm m N, pow_mul, hζ.pow_eq_one, one_pow]
    rw [geom_sum_eq h1, h2, sub_self, zero_div]

/-- **Theorem A23(b), harmonic wave cancellation.** `S_m = 0` for `1 ≤ m ≤ N - 1`. -/
theorem A23_b_harmonic_cancellation (N m : ℕ) (hm : 1 ≤ m) (hmN : m < N) : idealSum N m = 0 := by
  have hnd : ¬ N ∣ m := fun hdvd => absurd (Nat.le_of_dvd (by omega) hdvd) (by omega)
  simp [A23_b_harmonic_sum N m (by omega), hnd]

/-- **Theorem A23(b), resonance.** `S_N = N`. -/
theorem A23_b_harmonic_resonance (N : ℕ) (hN : 0 < N) : idealSum N N = N := by
  simp [A23_b_harmonic_sum N N hN]

/-- **Theorem A23(b) on the twelve-oscillator ring.** For `N = 12`, the ring of Theorem A9, the
    harmonics `1, …, 11` cancel and the twelfth sums to `12`. -/
theorem A23_b_ring12 :
    (∀ m : ℕ, 1 ≤ m → m ≤ 11 → idealSum 12 m = 0) ∧ idealSum 12 12 = 12 := by
  refine ⟨fun m hm hm' => A23_b_harmonic_cancellation 12 m hm (by omega), ?_⟩
  simpa using A23_b_harmonic_resonance 12 (by norm_num)

/-- **Theorem A23(b), counter-rotating mirror lens.** The mirror lens at `-θ` carries the complex
    conjugate phasor. -/
theorem A23_b_mirror_conj (m : ℕ) (θ : ℝ) :
    phasor m (-θ) = (starRingEnd ℂ) (phasor m θ) := by
  unfold phasor
  rw [jitterPhasor_conj]
  unfold jitterPhasor
  congr 1
  push_cast
  ring

/-- **Theorem A23(b), the mirror is the dihedral reflection.** The mirror lens at `-θ_j` is the
    lens at `θ_{N-j}`: the reflection `j ↦ N - j` of the ring of Theorem A9. -/
theorem A23_b_mirror_lens (N m j : ℕ) (hN : 0 < N) (hj : j ≤ N) :
    phasor m (-(lensPhase N j)) = phasor m (lensPhase N (N - j)) := by
  have hNc : (N : ℂ) ≠ 0 := by exact_mod_cast hN.ne'
  have key : ((m : ℝ) : ℂ) * ((lensPhase N (N - j) : ℝ) : ℂ) * Complex.I =
      ((m : ℝ) : ℂ) * ((-(lensPhase N j) : ℝ) : ℂ) * Complex.I +
        (m : ℂ) * (2 * Real.pi * Complex.I) := by
    unfold lensPhase
    rw [Nat.cast_sub hj]
    push_cast
    field_simp
    ring
  unfold phasor jitterPhasor
  rw [key, Complex.exp_add, Complex.exp_nat_mul_two_pi_mul_I, mul_one]

/-- **Theorem A23(b), dual-lens sum.** A lens and its mirror sum to the real number
    `2 cos (m θ)`. -/
theorem A23_b_dual_lens_real (m : ℕ) (θ : ℝ) :
    phasor m θ + phasor m (-θ) = ((2 * Real.cos (m * θ) : ℝ) : ℂ) := by
  unfold phasor jitterPhasor
  push_cast
  rw [Complex.two_cos]
  congr 2
  ring

/-- Second moment of a sum of unit phasors with pairwise coherence `q`. -/
theorem jitter_second_moment_algebra {N : ℕ} (a : Fin N → ℂ)
    (ha : ∀ j, a j * (starRingEnd ℂ) (a j) = 1) (q : ℂ) :
    ∑ j, ∑ k, a j * (starRingEnd ℂ) (a k) * (if j = k then 1 else q) =
      N * (1 - q) + q * ((∑ j, a j) * (starRingEnd ℂ) (∑ j, a j)) := by
  have h1 : ∀ j k : Fin N, a j * (starRingEnd ℂ) (a k) * (if j = k then 1 else q) =
      q * (a j * (starRingEnd ℂ) (a k)) +
        (if j = k then a j * (starRingEnd ℂ) (a k) * (1 - q) else 0) := by
    intro j k
    split_ifs <;> ring
  have hdiag : ∑ j : Fin N, ∑ k : Fin N,
      (if j = k then a j * (starRingEnd ℂ) (a k) * (1 - q) else 0) = N * (1 - q) := by
    have h2 : ∀ j : Fin N, ∑ k : Fin N,
        (if j = k then a j * (starRingEnd ℂ) (a k) * (1 - q) else 0) = 1 - q := by
      intro j
      rw [Finset.sum_ite_eq Finset.univ j (fun k => a j * (starRingEnd ℂ) (a k) * (1 - q))]
      simp [ha j]
    calc ∑ j : Fin N, ∑ k : Fin N,
          (if j = k then a j * (starRingEnd ℂ) (a k) * (1 - q) else 0)
        = ∑ _j : Fin N, (1 - q) := Finset.sum_congr rfl (fun j _ => h2 j)
      _ = N * (1 - q) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hfull : ∑ j : Fin N, ∑ k : Fin N, q * (a j * (starRingEnd ℂ) (a k)) =
      q * ((∑ j, a j) * (starRingEnd ℂ) (∑ j, a j)) := by
    rw [map_sum, Finset.sum_mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [Finset.mul_sum]
  calc ∑ j, ∑ k, a j * (starRingEnd ℂ) (a k) * (if j = k then 1 else q)
      = ∑ j : Fin N, ∑ k : Fin N, (q * (a j * (starRingEnd ℂ) (a k)) +
          (if j = k then a j * (starRingEnd ℂ) (a k) * (1 - q) else 0)) := by
        apply Finset.sum_congr rfl
        intro j _
        apply Finset.sum_congr rfl
        intro k _
        exact h1 j k
    _ = ∑ j : Fin N, ∑ k : Fin N, q * (a j * (starRingEnd ℂ) (a k)) +
          ∑ j : Fin N, ∑ k : Fin N,
            (if j = k then a j * (starRingEnd ℂ) (a k) * (1 - q) else 0) := by
        simp only [Finset.sum_add_distrib]
    _ = N * (1 - q) + q * ((∑ j, a j) * (starRingEnd ℂ) (∑ j, a j)) := by
        rw [hfull, hdiag]
        ring

/-- Squared modulus of a sum of products as a double sum. -/
theorem jitter_pointwise {N : ℕ} (a u w : Fin N → ℂ)
    (hw : ∀ j, (starRingEnd ℂ) (u j) = w j) :
    (((‖∑ j, a j * u j‖ ^ 2 : ℝ)) : ℂ) =
      ∑ j, ∑ k, a j * (starRingEnd ℂ) (a k) * (u j * w k) := by
  rw [Complex.ofReal_pow, ← Complex.mul_conj', map_sum, Finset.sum_mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro k _
  rw [map_mul, hw]
  ring

open MeasureTheory ProbabilityTheory in
/-- Characteristic function of centred Gaussian jitter: `𝔼 e^{i t X} = e^{-σ² t² / 2}`. -/
theorem gaussian_jitterPhasor_mean {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    (X : Ω → ℝ) (hX : AEMeasurable X P) (v : NNReal) (hlaw : P.map X = gaussianReal 0 v)
    (t : ℝ) :
    ∫ ω, jitterPhasor t (X ω) ∂P = ((Real.exp (-((v : ℝ) * t ^ 2 / 2)) : ℝ) : ℂ) := by
  have h1 : ∫ ω, jitterPhasor t (X ω) ∂P = ∫ x, jitterPhasor t x ∂(P.map X) :=
    (integral_map hX (jitterPhasor_continuous t).aestronglyMeasurable).symm
  have h2 : ∫ x, jitterPhasor t x ∂(gaussianReal 0 v) = charFun (gaussianReal 0 v) t := by
    rw [charFun_apply_real]
    rfl
  rw [h1, hlaw, h2, charFun_gaussianReal, Complex.ofReal_exp]
  congr 1
  push_cast
  ring

open MeasureTheory ProbabilityTheory in
/-- **Theorem A23(b), Gaussian phase-jitter identity.** For pairwise independent phase errors
    `ε_j ~ N(0, σ²)`, the expected squared residual of harmonic `m` is
    `𝔼 |Z_m|² = N + (|S_m|² - N) e^{-m² σ²}`. -/
theorem A23_b_gaussian_jitter {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (N m : ℕ) (v : NNReal) (ε : Fin N → Ω → ℝ)
    (hmeas : ∀ j, AEMeasurable (ε j) P)
    (hindep : Pairwise fun j k => IndepFun (ε j) (ε k) P)
    (hlaw : ∀ j, P.map (ε j) = gaussianReal 0 v) :
    ∫ ω, ‖∑ j : Fin N, phasor m (lensPhase N j + ε j ω)‖ ^ 2 ∂P =
      N + (‖idealSum N m‖ ^ 2 - N) * Real.exp (-((m : ℝ) ^ 2 * v)) := by
  have hfc := jitterPhasor_continuous (m : ℝ)
  have hgc := jitterPhasor_continuous (-(m : ℝ))
  -- pointwise expansion of the squared modulus
  have hpt : ∀ ω, (((‖∑ j : Fin N, phasor m (lensPhase N j + ε j ω)‖ ^ 2 : ℝ)) : ℂ) =
      ∑ j : Fin N, ∑ k : Fin N,
        phasor m (lensPhase N j) * (starRingEnd ℂ) (phasor m (lensPhase N k)) *
          (jitterPhasor m (ε j ω) * jitterPhasor (-(m : ℝ)) (ε k ω)) := by
    intro ω
    have h1 : ∀ j : Fin N, phasor m (lensPhase N j + ε j ω) =
        phasor m (lensPhase N j) * jitterPhasor m (ε j ω) := fun j => phasor_add m _ _
    simp only [h1]
    exact jitter_pointwise (fun j : Fin N => phasor m (lensPhase N j))
      (fun j => jitterPhasor m (ε j ω)) (fun j => jitterPhasor (-(m : ℝ)) (ε j ω))
      (fun j => jitterPhasor_conj _ _)
  -- pair expectations
  have hpair : ∀ j k : Fin N,
      ∫ ω, jitterPhasor m (ε j ω) * jitterPhasor (-(m : ℝ)) (ε k ω) ∂P =
        if j = k then 1 else ((Real.exp (-((m : ℝ) ^ 2 * v)) : ℝ) : ℂ) := by
    intro j k
    split_ifs with hjk
    · subst hjk
      simp [jitterPhasor_mul_neg]
    · rw [(hindep hjk).integral_fun_comp_mul_comp (hmeas j) (hmeas k)
        hfc.aestronglyMeasurable hgc.aestronglyMeasurable,
        gaussian_jitterPhasor_mean P (ε j) (hmeas j) v (hlaw j),
        gaussian_jitterPhasor_mean P (ε k) (hmeas k) v (hlaw k),
        ← Complex.ofReal_mul, ← Real.exp_add]
      congr 2
      ring
  -- integrability of every term
  have hint : ∀ j k : Fin N, Integrable (fun ω =>
      phasor m (lensPhase N j) * (starRingEnd ℂ) (phasor m (lensPhase N k)) *
        (jitterPhasor m (ε j ω) * jitterPhasor (-(m : ℝ)) (ε k ω))) P := by
    intro j k
    refine Integrable.of_bound ?_
      ‖phasor m (lensPhase N j) * (starRingEnd ℂ) (phasor m (lensPhase N k))‖
      (Filter.Eventually.of_forall fun ω => ?_)
    · exact (((hfc.measurable.comp_aemeasurable (hmeas j)).mul
        (hgc.measurable.comp_aemeasurable (hmeas k))).const_mul _).aestronglyMeasurable
    · rw [norm_mul, norm_mul (jitterPhasor _ _), jitterPhasor_norm, jitterPhasor_norm]
      simp
  -- assemble in ℂ
  have hC : ((∫ ω, ‖∑ j : Fin N, phasor m (lensPhase N j + ε j ω)‖ ^ 2 ∂P : ℝ) : ℂ) =
      (N : ℂ) * (1 - ((Real.exp (-((m : ℝ) ^ 2 * v)) : ℝ) : ℂ)) +
        ((Real.exp (-((m : ℝ) ^ 2 * v)) : ℝ) : ℂ) *
          (idealSum N m * (starRingEnd ℂ) (idealSum N m)) := by
    rw [← integral_complex_ofReal]
    simp only [hpt]
    rw [integral_finsetSum _ (fun j _ => integrable_finsetSum _ (fun k _ => hint j k))]
    have h2 : ∀ j : Fin N, ∫ ω, ∑ k : Fin N,
        phasor m (lensPhase N j) * (starRingEnd ℂ) (phasor m (lensPhase N k)) *
          (jitterPhasor m (ε j ω) * jitterPhasor (-(m : ℝ)) (ε k ω)) ∂P =
        ∑ k : Fin N, phasor m (lensPhase N j) * (starRingEnd ℂ) (phasor m (lensPhase N k)) *
          (if j = k then 1 else ((Real.exp (-((m : ℝ) ^ 2 * v)) : ℝ) : ℂ)) := by
      intro j
      rw [integral_finsetSum _ (fun k _ => hint j k)]
      apply Finset.sum_congr rfl
      intro k _
      rw [integral_const_mul, hpair]
    simp only [h2]
    exact jitter_second_moment_algebra (fun j : Fin N => phasor m (lensPhase N j))
      (fun j => phasor_mul_conj m _) _
  -- return to ℝ
  have hR : ((∫ ω, ‖∑ j : Fin N, phasor m (lensPhase N j + ε j ω)‖ ^ 2 ∂P : ℝ) : ℂ) =
      ((N + (‖idealSum N m‖ ^ 2 - N) * Real.exp (-((m : ℝ) ^ 2 * v)) : ℝ) : ℂ) := by
    rw [hC, Complex.mul_conj']
    push_cast
    ring
  exact_mod_cast hR

open MeasureTheory ProbabilityTheory in
/-- **Theorem A23(b), residual on the cancelled harmonics.** For `1 ≤ m ≤ N - 1` and jitter of
    standard deviation `σ`, `𝔼 |Z_m|² = N (1 - e^{-m² σ²})`. -/
theorem A23_b_jitter_residual {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (N m : ℕ) (σ : NNReal) (ε : Fin N → Ω → ℝ)
    (hm : 1 ≤ m) (hmN : m < N)
    (hmeas : ∀ j, AEMeasurable (ε j) P)
    (hindep : Pairwise fun j k => IndepFun (ε j) (ε k) P)
    (hlaw : ∀ j, P.map (ε j) = gaussianReal 0 (σ ^ 2)) :
    ∫ ω, ‖∑ j : Fin N, phasor m (lensPhase N j + ε j ω)‖ ^ 2 ∂P =
      N * (1 - Real.exp (-((m : ℝ) ^ 2 * (σ : ℝ) ^ 2))) := by
  rw [A23_b_gaussian_jitter P N m (σ ^ 2) ε hmeas hindep hlaw,
    A23_b_harmonic_cancellation N m hm hmN]
  push_cast
  simp only [norm_zero]
  ring

/-! ## Theorem A24: Order-Independent Set-Union Convergence and Exact `Q64.64` Conservation -/

/-! ### Part (a): order-independent epoch convergence -/

section SetUnion

variable {E : Type*} [DecidableEq E]

/-- Admit a batch of delivered verified events into the event set of a node. -/
def deliver (s : Finset E) (batch : List E) : Finset E := s ∪ batch.toFinset

/-- Event set of a node after a delivery schedule (a list of batches, in order of arrival). -/
def deliverAll (s : Finset E) (batches : List (List E)) : Finset E := batches.foldl deliver s

/-- **Theorem A24(a), semilattice laws.** Union of event sets is idempotent, commutative, and
    associative. -/
theorem A24_a_merge_semilattice (a b c : Finset E) :
    a ∪ a = a ∧ a ∪ b = b ∪ a ∧ (a ∪ b) ∪ c = a ∪ (b ∪ c) :=
  ⟨Finset.union_idempotent a, Finset.union_comm a b, Finset.union_assoc a b c⟩

/-- The state after a schedule is the union of the initial set and everything delivered. -/
theorem deliverAll_eq (s : Finset E) (batches : List (List E)) :
    deliverAll s batches = s ∪ batches.flatten.toFinset := by
  unfold deliverAll
  induction batches generalizing s with
  | nil => simp
  | cons b bs ih =>
    rw [List.foldl_cons, ih, deliver, List.flatten_cons, List.toFinset_append,
      Finset.union_assoc]

/-- **Theorem A24(a), order independence.** Two delivery schedules that deliver the same events,
    in any order and with any duplication, reach the same event set. -/
theorem A24_a_order_independent (s : Finset E) (B₁ B₂ : List (List E))
    (h : ∀ e, e ∈ B₁.flatten ↔ e ∈ B₂.flatten) : deliverAll s B₁ = deliverAll s B₂ := by
  rw [deliverAll_eq, deliverAll_eq, List.toFinset.ext h]

/-- **Theorem A24(a), permutation invariance.** Any permutation of the delivered batches reaches
    the same event set. -/
theorem A24_a_permutation (s : Finset E) (B₁ B₂ : List (List E)) (h : B₁.Perm B₂) :
    deliverAll s B₁ = deliverAll s B₂ := by
  apply A24_a_order_independent
  intro e
  simp only [List.mem_flatten]
  constructor
  · rintro ⟨l, hl, he⟩
    exact ⟨l, h.mem_iff.mp hl, he⟩
  · rintro ⟨l, hl, he⟩
    exact ⟨l, h.mem_iff.mpr hl, he⟩

/-- **Theorem A24(a), duplication invariance.** Delivering a batch again changes nothing. -/
theorem A24_a_duplication (s : Finset E) (B : List (List E)) (b : List E) (hb : b ∈ B) :
    deliverAll s (b :: B) = deliverAll s B := by
  apply A24_a_order_independent
  intro e
  simp only [List.mem_flatten, List.mem_cons]
  constructor
  · rintro ⟨l, hl | hl, he⟩
    · exact ⟨b, hb, hl ▸ he⟩
    · exact ⟨l, hl, he⟩
  · rintro ⟨l, hl, he⟩
    exact ⟨l, Or.inr hl, he⟩

/-- **Theorem A24(a), disjoint subtrees.** Event sets admitted over disjoint dyadic subtrees are
    disjoint, and their union counts every event once. -/
theorem A24_a_disjoint_subtrees (D : ℕ) (loc : E → ℕ) (c₁ c₂ : DyadicCell)
    (hdisj : ∀ x, ¬ (c₁.Mem D x ∧ c₂.Mem D x)) (s₁ s₂ : Finset E)
    (h₁ : ∀ e ∈ s₁, c₁.Mem D (loc e)) (h₂ : ∀ e ∈ s₂, c₂.Mem D (loc e)) :
    Disjoint s₁ s₂ ∧ (s₁ ∪ s₂).card = s₁.card + s₂.card := by
  have hd : Disjoint s₁ s₂ := by
    rw [Finset.disjoint_left]
    intro e he1 he2
    exact hdisj (loc e) ⟨h₁ e he1, h₂ e he2⟩
  exact ⟨hd, Finset.card_union_of_disjoint hd⟩

end SetUnion

section Commitment

variable {E : Type*} [LinearOrder E]

/-- Canonical sorted commitment `C_h`: the root map applied to the sorted list of admitted
    events. -/
def commitRoot {Dg : Type*} (root : List E → Dg) (s : Finset E) : Dg :=
  root (s.sort (· ≤ ·))

/-- **Theorem A24(a), epoch convergence.** Any permutation or duplication of delivered verified
    events converges to the identical canonical sorted commitment root. -/
theorem A24_a_epoch_convergence {Dg : Type*} (root : List E → Dg) (s : Finset E)
    (B₁ B₂ : List (List E)) (h : ∀ e, e ∈ B₁.flatten ↔ e ∈ B₂.flatten) :
    commitRoot root (deliverAll s B₁) = commitRoot root (deliverAll s B₂) := by
  rw [A24_a_order_independent s B₁ B₂ h]

/-- **Theorem A24(a), commitment binding.** Under an injective root map, two nodes hold the same
    commitment root exactly when they hold the same event set. -/
theorem A24_a_commit_binding {Dg : Type*} (root : List E → Dg)
    (hroot : Function.Injective root) (s t : Finset E) :
    commitRoot root s = commitRoot root t ↔ s = t := by
  constructor
  · intro h
    have h1 : s.sort (· ≤ ·) = t.sort (· ≤ ·) := hroot h
    have h2 := congrArg List.toFinset h1
    rwa [Finset.sort_toFinset, Finset.sort_toFinset] at h2
  · intro h
    rw [h]

end Commitment

/-! ### Part (b): exact `Q64.64` sub-unit and verifier-pool conservation -/

section Conservation

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- `Q64.64` scale: `U = 2^64` sub-units per base unit. -/
def q64 : ℕ := 2 ^ 64

/-- `2^64 = 18,446,744,073,709,551,616` sub-units per base unit. -/
theorem q64_eq : q64 = 18446744073709551616 := by
  unfold q64
  norm_num

/-- A reward pool: retained carry and cumulative settled whole units per account, and the vault
    of undistributed sub-units. -/
structure PoolState (ι : Type*) where
  carry : ι → ℕ
  paid : ι → ℕ
  vault : ℕ

/-- Floor share of the distributable amount `D` at weight `w i`. -/
def poolCredit (D : ℕ) (w : ι → ℕ) (i : ι) : ℕ := D * w i / ∑ j, w j

/-- One settlement epoch with budget `B` sub-units and weights `w`: credit the floor shares of
    budget plus vault, pay `⌊c / U⌋` whole units, keep the carry `c mod U`, return the remainder
    to the vault. -/
def poolEpoch (U B : ℕ) (w : ι → ℕ) (s : PoolState ι) : PoolState ι where
  carry := fun i => (s.carry i + poolCredit (B + s.vault) w i) % U
  paid := fun i => s.paid i + (s.carry i + poolCredit (B + s.vault) w i) / U
  vault := B + s.vault - ∑ i, poolCredit (B + s.vault) w i

/-- Total value of a pool in sub-units: settled whole units, retained carries, and vault. -/
def poolTotal (U : ℕ) (s : PoolState ι) : ℕ :=
  U * ∑ i, s.paid i + ∑ i, s.carry i + s.vault

/-- The floor shares never exceed the distributable amount. -/
theorem poolCredit_sum_le (D : ℕ) (w : ι → ℕ) : ∑ i, poolCredit D w i ≤ D := by
  unfold poolCredit
  rcases Nat.eq_zero_or_pos (∑ j, w j) with h0 | hpos
  · simp [h0]
  · have h1 : (∑ i, D * w i / ∑ j, w j) * (∑ j, w j) ≤ D * ∑ j, w j :=
      calc (∑ i, D * w i / ∑ j, w j) * (∑ j, w j)
          = ∑ i, D * w i / (∑ j, w j) * (∑ j, w j) := Finset.sum_mul _ _ _
        _ ≤ ∑ i, D * w i := Finset.sum_le_sum (fun i _ => Nat.div_mul_le_self _ _)
        _ = D * ∑ j, w j := (Finset.mul_sum _ _ _).symm
    exact Nat.le_of_mul_le_mul_right h1 hpos

/-- **Theorem A24(b), account exactness.** Every credited sub-unit of an account is either
    settled in whole units or retained in its carry: zero rounding drift. -/
theorem A24_b_account_exact (U B : ℕ) (w : ι → ℕ) (s : PoolState ι) (i : ι) :
    U * (poolEpoch U B w s).paid i + (poolEpoch U B w s).carry i =
      U * s.paid i + s.carry i + poolCredit (B + s.vault) w i := by
  show U * (s.paid i + (s.carry i + poolCredit (B + s.vault) w i) / U) +
      (s.carry i + poolCredit (B + s.vault) w i) % U = _
  have h := Nat.div_add_mod (s.carry i + poolCredit (B + s.vault) w i) U
  rw [Nat.mul_add]
  omega

/-- The retained carry of every account stays below one base unit. -/
theorem A24_b_carry_lt (U B : ℕ) (hU : 0 < U) (w : ι → ℕ) (s : PoolState ι) (i : ι) :
    (poolEpoch U B w s).carry i < U :=
  Nat.mod_lt _ hU

/-- **Theorem A24(b), epoch conservation.** One epoch raises the total value of the pool by
    exactly its budget: zero remainder loss. -/
theorem A24_b_epoch_conservation (U B : ℕ) (w : ι → ℕ) (s : PoolState ι) :
    poolTotal U (poolEpoch U B w s) = poolTotal U s + B := by
  have hle := poolCredit_sum_le (B + s.vault) w
  have hacc : ∑ i, (U * (poolEpoch U B w s).paid i + (poolEpoch U B w s).carry i) =
      ∑ i, (U * s.paid i + s.carry i + poolCredit (B + s.vault) w i) :=
    Finset.sum_congr rfl (fun i _ => A24_b_account_exact U B w s i)
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at hacc
  unfold poolTotal
  have hv : (poolEpoch U B w s).vault = B + s.vault - ∑ i, poolCredit (B + s.vault) w i := rfl
  rw [hv]
  omega

/-- Run a sequence of epochs, each with its own budget and weights. -/
def poolRun (U : ℕ) (s : PoolState ι) (epochs : List (ℕ × (ι → ℕ))) : PoolState ι :=
  epochs.foldl (fun s e => poolEpoch U e.1 e.2 s) s

/-- **Theorem A24(b), conservation across arbitrary sequences of epochs.** After any sequence of
    epochs the pool holds exactly its initial value plus the sum of the budgets. -/
theorem A24_b_conservation (U : ℕ) (epochs : List (ℕ × (ι → ℕ))) (s : PoolState ι) :
    poolTotal U (poolRun U s epochs) = poolTotal U s + (epochs.map Prod.fst).sum := by
  unfold poolRun
  induction epochs generalizing s with
  | nil => simp
  | cons e es ih =>
    rw [List.foldl_cons, ih, A24_b_epoch_conservation, List.map_cons, List.sum_cons]
    omega

/-- **Theorem A24(b), dust bound.** With positive total weight the vault retains fewer sub-units
    than there are accounts. -/
theorem A24_b_vault_lt (U B : ℕ) (w : ι → ℕ) (s : PoolState ι) (hW : 0 < ∑ j, w j) :
    (poolEpoch U B w s).vault < Fintype.card ι := by
  show B + s.vault - ∑ i, poolCredit (B + s.vault) w i < Fintype.card ι
  have hle := poolCredit_sum_le (B + s.vault) w
  have hdecomp : (B + s.vault) * ∑ j, w j =
      (∑ i, poolCredit (B + s.vault) w i) * (∑ j, w j) +
        ∑ i, (B + s.vault) * w i % (∑ j, w j) :=
    calc (B + s.vault) * ∑ j, w j = ∑ i, (B + s.vault) * w i := Finset.mul_sum _ _ _
      _ = ∑ i, (poolCredit (B + s.vault) w i * (∑ j, w j) +
            (B + s.vault) * w i % (∑ j, w j)) :=
          Finset.sum_congr rfl (fun i _ => (Nat.div_add_mod' _ _).symm)
      _ = ∑ i, poolCredit (B + s.vault) w i * (∑ j, w j) +
            ∑ i, (B + s.vault) * w i % (∑ j, w j) := Finset.sum_add_distrib
      _ = (∑ i, poolCredit (B + s.vault) w i) * (∑ j, w j) +
            ∑ i, (B + s.vault) * w i % (∑ j, w j) := by rw [Finset.sum_mul]
  have hne : (Finset.univ : Finset ι).Nonempty := by
    rcases Finset.eq_empty_or_nonempty (Finset.univ : Finset ι) with h | h
    · rw [h, Finset.sum_empty] at hW
      exact absurd hW (lt_irrefl 0)
    · exact h
  have hrem : ∑ i, (B + s.vault) * w i % (∑ j, w j) < Fintype.card ι * ∑ j, w j :=
    calc ∑ i, (B + s.vault) * w i % (∑ j, w j) < ∑ _i : ι, ∑ j, w j :=
          Finset.sum_lt_sum_of_nonempty hne (fun i _ => Nat.mod_lt _ hW)
      _ = Fintype.card ι * ∑ j, w j := by simp
  have hmul : (B + s.vault - ∑ i, poolCredit (B + s.vault) w i) * (∑ j, w j) <
      Fintype.card ι * ∑ j, w j := by
    rw [Nat.sub_mul]
    omega
  exact Nat.lt_of_mul_lt_mul_right hmul

/-- **Theorem A24(b), a settled micro-contributor.** Three settled whole units and a retained
    carry of `6,640,827,866,535,438,584` sub-units form a valid settled state (the carry is below
    one base unit) holding exactly `61,981,060,087,664,093,432` credited sub-units. -/
theorem A24_b_micro_contributor :
    6640827866535438584 < q64 ∧ q64 * 3 + 6640827866535438584 = 61981060087664093432 := by
  unfold q64
  norm_num

/-- Contributor pool and low-power verifier pool. -/
structure MeshState (ι κ : Type*) where
  contrib : PoolState ι
  verif : PoolState κ

/-- Verifier budget: the `Q64.64` share `β = b / U` of the epoch reward `R`, rounded down. -/
def verifierBudget (U b R : ℕ) : ℕ := R * b / U

theorem verifierBudget_le (U b R : ℕ) (hb : b ≤ U) : verifierBudget U b R ≤ R := by
  unfold verifierBudget
  apply Nat.div_le_of_le_mul
  rw [Nat.mul_comm U R]
  exact Nat.mul_le_mul_left R hb

/-- One mesh epoch: the verifier pool settles its share of the reward and the contributor pool
    settles the rest. -/
def meshEpoch (U b R : ℕ) (w : ι → ℕ) (ω : κ → ℕ) (s : MeshState ι κ) : MeshState ι κ where
  contrib := poolEpoch U (R - verifierBudget U b R) w s.contrib
  verif := poolEpoch U (verifierBudget U b R) ω s.verif

/-- Total value held by both pools. -/
def meshTotal (U : ℕ) (s : MeshState ι κ) : ℕ := poolTotal U s.contrib + poolTotal U s.verif

/-- **Theorem A24(b), verifier-pool conservation.** One mesh epoch raises the value held by the
    two pools together by exactly the epoch reward. -/
theorem A24_b_mesh_epoch_conservation (U b R : ℕ) (hb : b ≤ U) (w : ι → ℕ) (ω : κ → ℕ)
    (s : MeshState ι κ) : meshTotal U (meshEpoch U b R w ω s) = meshTotal U s + R := by
  have hle := verifierBudget_le U b R hb
  unfold meshTotal meshEpoch
  simp only [A24_b_epoch_conservation]
  omega

/-- Run a sequence of mesh epochs, each with its own reward and weights. -/
def meshRun (U b : ℕ) (s : MeshState ι κ) (epochs : List (ℕ × (ι → ℕ) × (κ → ℕ))) :
    MeshState ι κ :=
  epochs.foldl (fun s e => meshEpoch U b e.1 e.2.1 e.2.2 s) s

/-- **Theorem A24(b), exact conservation.** Across any sequence of epochs, with any contributor
    and verifier weights, settled whole units plus retained carries plus vaults equal the initial
    value plus the rewards issued: zero rounding drift, zero remainder loss. -/
theorem A24_b_mesh_conservation (U b : ℕ) (hb : b ≤ U)
    (epochs : List (ℕ × (ι → ℕ) × (κ → ℕ))) (s : MeshState ι κ) :
    meshTotal U (meshRun U b s epochs) = meshTotal U s + (epochs.map Prod.fst).sum := by
  unfold meshRun
  induction epochs generalizing s with
  | nil => simp
  | cons e es ih =>
    rw [List.foldl_cons, ih, A24_b_mesh_epoch_conservation U b e.1 hb, List.map_cons,
      List.sum_cons]
    omega

/-- **Theorem A24(b) at `U = 2^64`.** The `Q64.64` instance of exact conservation. -/
theorem A24_b_q64_conservation (b : ℕ) (hb : b ≤ q64)
    (epochs : List (ℕ × (ι → ℕ) × (κ → ℕ))) (s : MeshState ι κ) :
    meshTotal q64 (meshRun q64 b s epochs) = meshTotal q64 s + (epochs.map Prod.fst).sum :=
  A24_b_mesh_conservation q64 b hb epochs s

end Conservation

/-! ## Theorem A25: Asymmetric Cooperative Equilibrium Across Heterogeneous Hardware -/

/-! ### Part (a): strict dominance across all fixed-function tiers -/

/-- Net expected return per joule under standalone fee-bearing coordination: reward density `ρ`,
    proportional coordination fee `f`, stale-work loss fraction `s`, payout truncation loss `t`,
    energy cost `e`, no verification income. -/
noncomputable def standaloneReturn (ρ f s t e : ℝ) : ℝ := ((1 - f) * (1 - s) * ρ - t) / e - 1

/-- Net expected return per joule inside the shared-state cooperative ring: no coordination rent,
    residual stale fraction `sR`, no truncation, verification income `v`. -/
noncomputable def ringReturn (ρ sR v e : ℝ) : ℝ := ((1 - sR) * ρ + v) / e - 1

/-- **Theorem A25(a), gain identity.** The ring exceeds standalone coordination by
    `(ρ (f + s - f s - s_R) + v + t) / e` per joule. -/
theorem A25_a_gain_identity (ρ f s sR t v e : ℝ) (he : e ≠ 0) :
    ringReturn ρ sR v e - standaloneReturn ρ f s t e =
      (ρ * (f + s - f * s - sR) + v + t) / e := by
  unfold ringReturn standaloneReturn
  field_simp
  ring

/-- **Theorem A25(a), strict dominance.** Whenever the residual stale fraction of the ring is
    below the combined standalone loss `f + s - f s`, every device earns strictly more per joule
    in the ring, whatever its energy cost. -/
theorem A25_a_strict_dominance (ρ f s sR t v e : ℝ) (he : 0 < e) (hρ : 0 < ρ) (ht : 0 ≤ t)
    (hv : 0 ≤ v) (hsR : sR < f + s - f * s) :
    standaloneReturn ρ f s t e < ringReturn ρ sR v e := by
  have h := A25_a_gain_identity ρ f s sR t v e he.ne'
  have hpos : 0 < (ρ * (f + s - f * s - sR) + v + t) / e := by
    apply div_pos _ he
    have : 0 < ρ * (f + s - f * s - sR) := mul_pos hρ (by linarith)
    linarith
  linarith

/-- **Theorem A25(a), ideal stale suppression.** With `s_R = 0` the ring strictly dominates
    whenever `f + s > 0`. -/
theorem A25_a_dominance_ideal (ρ f s t v e : ℝ) (he : 0 < e) (hρ : 0 < ρ) (hf0 : 0 ≤ f)
    (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (hfs : 0 < f + s) (ht : 0 ≤ t) (hv : 0 ≤ v) :
    standaloneReturn ρ f s t e < ringReturn ρ 0 v e := by
  apply A25_a_strict_dominance ρ f s 0 t v e he hρ ht hv
  rcases hs0.eq_or_lt with h | h
  · subst h
    simpa using hfs
  · have h1 : 0 ≤ f * (1 - s) := mul_nonneg hf0 (by linarith)
    linarith

/-- **Theorem A25(a), asymmetry.** The gain per joule is inversely proportional to the energy
    cost: the more efficient device gains strictly more. -/
theorem A25_a_asymmetric_gain (G e₁ e₂ : ℝ) (hG : 0 < G) (h1 : 0 < e₁) (h12 : e₁ < e₂) :
    G / e₂ < G / e₁ :=
  div_lt_div_of_pos_left hG h1 h12

/-! ### Part (b): positive-margin expansion and the payoff-dominant equilibrium -/

/-- **Theorem A25(b), margin expansion.** For reward densities with `e_ss < (1 - s_R) ρ` and
    `(1 - f)(1 - s) ρ < e_fixed`, the separable-tensor device earns a positive return per joule
    in the ring while the legacy device is unprofitable standalone. -/
theorem A25_b_margin_expansion (ρ f s sR t v ess efix : ℝ) (hess : 0 < ess) (hefix : 0 < efix)
    (ht : 0 ≤ t) (hv : 0 ≤ v) (hlo : ess < (1 - sR) * ρ) (hhi : (1 - f) * (1 - s) * ρ < efix) :
    0 < ringReturn ρ sR v ess ∧ standaloneReturn ρ f s t efix < 0 := by
  unfold ringReturn standaloneReturn
  constructor
  · have h1 : 1 < ((1 - sR) * ρ + v) / ess := (one_lt_div hess).mpr (by linarith)
    linarith
  · have h1 : ((1 - f) * (1 - s) * ρ - t) / efix < 1 := (div_lt_one hefix).mpr (by linarith)
    linarith

/-- **Theorem A25(b), the regime is non-empty.** Whenever `e_ss < e_fixed` and the residual stale
    fraction of the ring is below the combined standalone loss, such reward densities exist. -/
theorem A25_b_regime_nonempty (f s sR ess efix : ℝ) (hess : 0 < ess) (h : ess < efix)
    (hsR1 : sR < 1) (hsR : sR < f + s - f * s) :
    ∃ ρ : ℝ, 0 < ρ ∧ ess < (1 - sR) * ρ ∧ (1 - f) * (1 - s) * ρ < efix := by
  have h1 : 0 < 1 - sR := by linarith
  have hefix : 0 < efix := by linarith
  refine ⟨efix / (1 - sR), div_pos hefix h1, ?_, ?_⟩
  · have e1 : (1 - sR) * (efix / (1 - sR)) = efix := by
      field_simp
    linarith
  · have e2 : (1 - f) * (1 - s) * (efix / (1 - sR)) = (1 - f) * (1 - s) * efix / (1 - sR) := by
      ring
    rw [e2, div_lt_iff₀ h1]
    nlinarith [mul_pos hefix (sub_pos.mpr hsR)]

/-- **Theorem A25(b) at the tabulated energies.** At `e_ss = 2.1951` and `e_fixed = 9.5` joules
    per trillion candidates the regime of `A25_b_margin_expansion` is non-empty. -/
theorem A25_b_tabulated_regime (f s sR : ℝ) (hsR1 : sR < 1) (hsR : sR < f + s - f * s) :
    ∃ ρ : ℝ, 0 < ρ ∧ (2.1951 : ℝ) < (1 - sR) * ρ ∧ (1 - f) * (1 - s) * ρ < 9.5 :=
  A25_b_regime_nonempty f s sR 2.1951 9.5 (by norm_num) (by norm_num) hsR1 hsR

/-- Net return per joule of a low-power verifying node with reward share `β` of the node reward
    `R` and per-epoch verification energy `ε`. -/
noncomputable def verifierReturn (β R ε : ℝ) : ℝ := β * R / ε - 1

/-- **Theorem A25(b), verifier margin.** A verifying node earns a positive return per joule
    exactly when `β R_node > ε_node`. -/
theorem A25_b_verifier_positive (β R ε : ℝ) (hε : 0 < ε) :
    0 < verifierReturn β R ε ↔ ε < β * R := by
  unfold verifierReturn
  rw [sub_pos, one_lt_div hε]

/-- Standalone verification earns nothing: the return per joule is `-1`. -/
theorem A25_b_verifier_standalone (R ε : ℝ) : verifierReturn 0 R ε = -1 := by
  unfold verifierReturn
  simp

section Game

variable {I : Type*} [DecidableEq I]

/-- A participation profile: each device joins the ring (`true`) or coordinates standalone
    (`false`). -/
abbrev Profile (I : Type*) : Type _ := I → Bool

/-- The all-ring profile. -/
def allRing : Profile I := fun _ => true

/-- The all-standalone profile. -/
def allStandalone : Profile I := fun _ => false

/-- Nash equilibrium: no device gains by a unilateral change of its own choice. -/
def IsNash (u : Profile I → I → ℝ) (σ : Profile I) : Prop :=
  ∀ i b, u (Function.update σ i b) i ≤ u σ i

/-- Joining the ring is strictly dominant: whatever the others do, each device earns strictly
    more by joining. -/
def RingStrictlyDominant (u : Profile I → I → ℝ) : Prop :=
  ∀ σ i, u (Function.update σ i false) i < u (Function.update σ i true) i

/-- **Theorem A25(b), strict Nash equilibrium.** Under strict dominance every unilateral
    departure from the all-ring profile is a strict loss. -/
theorem A25_b_strict_nash (u : Profile I → I → ℝ) (h : RingStrictlyDominant u) (i : I) :
    u (Function.update allRing i false) i < u allRing i := by
  have h1 := h allRing i
  have e : Function.update (allRing : Profile I) i true = allRing :=
    Function.update_eq_self i allRing
  rwa [e] at h1

/-- The all-ring profile is a Nash equilibrium. -/
theorem A25_b_all_ring_nash (u : Profile I → I → ℝ) (h : RingStrictlyDominant u) :
    IsNash u allRing := by
  intro i b
  cases b with
  | false => exact (A25_b_strict_nash u h i).le
  | true =>
    have e : Function.update (allRing : Profile I) i true = allRing :=
      Function.update_eq_self i allRing
    rw [e]

/-- **Theorem A25(b), uniqueness.** Under strict dominance the all-ring profile is the only Nash
    equilibrium. -/
theorem A25_b_unique_nash (u : Profile I → I → ℝ) (h : RingStrictlyDominant u) (σ : Profile I)
    (hσ : IsNash u σ) : σ = allRing := by
  funext i
  by_contra hne
  have hfalse : σ i = false := by
    cases hσi : σ i with
    | false => rfl
    | true => exact absurd hσi hne
  have e : Function.update σ i (σ i) = σ := Function.update_eq_self i σ
  rw [hfalse] at e
  have h1 := h σ i
  rw [e] at h1
  exact absurd (hσ i true) (not_le.mpr h1)

/-- **Theorem A25(b), payoff dominance with spillovers.** If joining is strictly dominant and the
    ring payoff of a member never falls when more devices join, every device earns at least as
    much in the all-ring profile as in any other profile. -/
theorem A25_b_payoff_dominant_of_monotone (u : Profile I → I → ℝ) (h : RingStrictlyDominant u)
    (hmono : ∀ (σ σ' : Profile I) (i : I), (∀ j, σ j = true → σ' j = true) → σ i = true →
      u σ i ≤ u σ' i) (σ : Profile I) (i : I) : u σ i ≤ u allRing i := by
  cases hσi : σ i with
  | true => exact hmono σ allRing i (fun _ _ => rfl) hσi
  | false =>
    have e : Function.update σ i (σ i) = σ := Function.update_eq_self i σ
    rw [hσi] at e
    have h1 := h σ i
    rw [e] at h1
    have h2 := hmono (Function.update σ i true) allRing i (fun _ _ => rfl)
      (Function.update_self i true σ)
    linarith

/-- Separable mesh payoff: a device earns its ring return if it joins and its standalone return
    otherwise. -/
noncomputable def meshPayoff (uR uS : I → ℝ) (σ : Profile I) (i : I) : ℝ :=
  if σ i then uR i else uS i

/-- If every device earns strictly more in the ring, joining is strictly dominant. -/
theorem A25_b_mesh_dominant (uR uS : I → ℝ) (h : ∀ i, uS i < uR i) :
    RingStrictlyDominant (meshPayoff uR uS) := by
  intro σ i
  simp [meshPayoff, h i]

omit [DecidableEq I] in
/-- **Theorem A25(b), payoff dominance.** In the separable model the all-ring profile gives every
    device at least its payoff in any other profile and strictly more than the all-standalone
    profile. -/
theorem A25_b_payoff_dominant (uR uS : I → ℝ) (h : ∀ i, uS i < uR i) (σ : Profile I) (i : I) :
    meshPayoff uR uS σ i ≤ meshPayoff uR uS allRing i ∧
      meshPayoff uR uS allStandalone i < meshPayoff uR uS allRing i := by
  constructor
  · cases hσi : σ i <;> simp [meshPayoff, allRing, hσi, (h i).le]
  · simp [meshPayoff, allRing, allStandalone, h i]

/-- **Theorem A25, cooperative equilibrium.** For any population of devices with energy costs
    `e i > 0`, truncation losses `t i ≥ 0`, and verification incomes `v i ≥ 0`, if the residual
    stale fraction of the ring is below the combined standalone loss `f + s - f s`, then joining
    is strictly dominant, the all-ring profile is the unique Nash equilibrium, and it strictly
    payoff-dominates the all-standalone profile. -/
theorem A25_cooperative_equilibrium (ρ f s sR : ℝ) (e t v : I → ℝ) (hρ : 0 < ρ)
    (he : ∀ i, 0 < e i) (ht : ∀ i, 0 ≤ t i) (hv : ∀ i, 0 ≤ v i) (hsR : sR < f + s - f * s) :
    RingStrictlyDominant (meshPayoff (fun i => ringReturn ρ sR (v i) (e i))
        (fun i => standaloneReturn ρ f s (t i) (e i))) ∧
    IsNash (meshPayoff (fun i => ringReturn ρ sR (v i) (e i))
        (fun i => standaloneReturn ρ f s (t i) (e i))) allRing ∧
    (∀ σ, IsNash (meshPayoff (fun i => ringReturn ρ sR (v i) (e i))
        (fun i => standaloneReturn ρ f s (t i) (e i))) σ → σ = allRing) ∧
    (∀ i, meshPayoff (fun i => ringReturn ρ sR (v i) (e i))
        (fun i => standaloneReturn ρ f s (t i) (e i)) allStandalone i <
      meshPayoff (fun i => ringReturn ρ sR (v i) (e i))
        (fun i => standaloneReturn ρ f s (t i) (e i)) allRing i) := by
  have hgain : ∀ i, standaloneReturn ρ f s (t i) (e i) < ringReturn ρ sR (v i) (e i) :=
    fun i => A25_a_strict_dominance ρ f s sR (t i) (v i) (e i) (he i) hρ (ht i) (hv i) hsR
  have hdom := A25_b_mesh_dominant (fun i => ringReturn ρ sR (v i) (e i))
    (fun i => standaloneReturn ρ f s (t i) (e i)) hgain
  exact ⟨hdom, A25_b_all_ring_nash _ hdom, fun σ hσ => A25_b_unique_nash _ hdom σ hσ,
    fun i => (A25_b_payoff_dominant _ _ hgain allStandalone i).2⟩

end Game

end Aquarius
