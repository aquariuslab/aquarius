import Aquarius.MonadInTheCup
import Aquarius.TernaryAlgebra
import Mathlib.Data.BitVec
import Mathlib.Data.Nat.Log
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Finset.Powerset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.InformationTheory.Hamming
import Mathlib.Probability.StrongLaw

/-!
# Theorems A21 and A22: Co-Rotating Conjugate Transport and Separable Binary Tensor Resonance

Aquarius 2.0. Additive to Theorems `A0`--`A20`: nothing upstream is modified.

**Theorem A21 (Co-Rotating Conjugate Transport and Logarithmic Quiet-Step Folding).**
A reversible cavity lattice advances by a tick `F`; an external verifier holds the conjugate
state root `r = π g` of Theorem A0, which advances by the contracted step `F̄` with
`π ∘ F = F̄ ∘ π`. Quiet ticks are folded: the root crosses a quiet span of `n` ticks by binary
lifting over the binary digits of `n`.
  (a) The lifting schedule of `n` has exactly `popcount n` rungs, `2 ^ popcount n ≤ n + 1`, hence
      `popcount (Δk - 1) ≤ ⌊log₂ Δk⌋`; under the doubling law `L (j+1) = L j ∘ L j` (realised by
      repeated squaring of a rotor in any monoid action) the lifted transport equals `n` single
      ticks, composes additively, and tracks the lattice through the quotient of Theorem A0.
      The boundary frame has one fixed width for every span.
  (b) With span-injective transport and injective emission the root after an event determines
      the reported span and observation, and the root transcript determines the whole event
      history: any misreported span, tick index, or observation is a root mismatch.
  (c) Utilisation over `n` emissions spanning `K` ticks is exactly
      `T_osc / (T_osc + T_pack / (K / n))`; for i.i.d. integrable spans it converges almost surely
      to `T_osc / (T_osc + T_pack / 𝔼[Δk])`; a ring buffer of depth `R` never stalls when
      `R · T_osc` exceeds the slot residence time, and the bound is sharp.

**Theorem A22 (Native Cavity Resolution and Separable Binary Tensor Resonance).**
  (a) Eight particles of 56 active bits and one Theorem A17 trit are exactly 448 bits and eight
      trits (`2^448 · 3^8` code words); add--rotate--xor vessel turns on the 128-bit register
      are bijections whose inverse uncomputation restores every input bit.
  (b) `min_{r,c} (a_r + b_c) = min_r a_r + min_c b_c`; the railwise minimisers attain the global
      minimum over all `(r, c, v)`; the two-rail distance is the Hamming distance of the
      concatenated words, an affine function of the bipolar inner product; Hamming shells have
      exactly binomial cardinality, so the two-rail distance of a uniform pair is
      `Binomial(2n, 1/2)`.

All declarations are proved on the standard axioms alone.
-/

namespace Aquarius

open scoped BigOperators

/-! ## Theorem A21: Co-Rotating Conjugate Transport and Logarithmic Quiet-Step Folding -/

/-! ### Part (a): logarithmic step complexity and composition law -/

/-- Number of set bits in the binary representation of `n`. -/
def popcount (n : ℕ) : ℕ :=
  if _h : n = 0 then 0 else n % 2 + popcount (n / 2)
termination_by n
decreasing_by omega

theorem popcount_zero : popcount 0 = 0 := by
  unfold popcount
  simp

theorem popcount_of_ne {n : ℕ} (hn : n ≠ 0) : popcount n = n % 2 + popcount (n / 2) := by
  conv_lhs => unfold popcount
  simp [hn]

/-- The lifting schedule of a quiet span of `n` ticks entered at rung `j`: the rung indices of
    the set bits of `n`, low bit first, offset by `j`. -/
def liftSchedule (j n : ℕ) : List ℕ :=
  if _h : n = 0 then []
  else (if n % 2 = 1 then [j] else []) ++ liftSchedule (j + 1) (n / 2)
termination_by n
decreasing_by omega

theorem liftSchedule_zero (j : ℕ) : liftSchedule j 0 = [] := by
  unfold liftSchedule
  simp

theorem liftSchedule_of_ne (j : ℕ) {n : ℕ} (hn : n ≠ 0) :
    liftSchedule j n = (if n % 2 = 1 then [j] else []) ++ liftSchedule (j + 1) (n / 2) := by
  conv_lhs => unfold liftSchedule
  simp [hn]

/-- Binary-lifted transport entered at rung `j`: fold the ladder rungs of the lifting schedule
    over the root. -/
def corotateFrom {S : Type*} (L : ℕ → S → S) (j n : ℕ) (r : S) : S :=
  (liftSchedule j n).foldl (fun acc i => L i acc) r

/-- The co-rotating state-root map `corotate(r, ℓ, n)`: transport of the conjugate root `r`
    across `n` quiet ticks by the lifting ladder `L = L_ℓ` of the partition `ℓ`. -/
def corotate {S : Type*} (L : ℕ → S → S) (n : ℕ) (r : S) : S :=
  corotateFrom L 0 n r

/-- Doubling law of an associative lifting ladder: rung `j + 1` is rung `j` applied twice. -/
def IsLiftingLadder {S : Type*} (L : ℕ → S → S) : Prop :=
  ∀ j r, L (j + 1) r = L j (L j r)

theorem corotateFrom_zero {S : Type*} (L : ℕ → S → S) (j : ℕ) (r : S) :
    corotateFrom L j 0 r = r := by
  simp [corotateFrom, liftSchedule_zero]

theorem corotateFrom_of_ne {S : Type*} (L : ℕ → S → S) (j : ℕ) {n : ℕ} (hn : n ≠ 0) (r : S) :
    corotateFrom L j n r =
      corotateFrom L (j + 1) (n / 2) (if n % 2 = 1 then L j r else r) := by
  unfold corotateFrom
  rw [liftSchedule_of_ne j hn, List.foldl_append]
  split_ifs <;> rfl

/-- **Theorem A21(a), step count.** The lifting schedule of a quiet span of `n` ticks has exactly
    `popcount n` rungs, whatever the entry rung. -/
theorem A21_a_step_count (j n : ℕ) : (liftSchedule j n).length = popcount n := by
  induction n using Nat.strong_induction_on generalizing j with
  | _ n ih =>
    by_cases hn : n = 0
    · subst hn
      rw [liftSchedule_zero, popcount_zero]
      rfl
    · rw [liftSchedule_of_ne j hn, popcount_of_ne hn, List.length_append,
        ih (n / 2) (by omega) (j + 1)]
      rcases Nat.mod_two_eq_zero_or_one n with h | h <;> simp [h]

/-- **Theorem A21(a), binary expansion.** The rungs of the schedule are the binary digits of the
    span: their weights `2 ^ i` sum to `2 ^ j · n`. -/
theorem A21_a_schedule_sum (j n : ℕ) :
    ((liftSchedule j n).map (fun i => 2 ^ i)).sum = 2 ^ j * n := by
  induction n using Nat.strong_induction_on generalizing j with
  | _ n ih =>
    by_cases hn : n = 0
    · subst hn
      simp [liftSchedule_zero]
    · rw [liftSchedule_of_ne j hn, List.map_append, List.sum_append,
        ih (n / 2) (by omega) (j + 1)]
      have hdm : 2 * (n / 2) + n % 2 = n := Nat.div_add_mod n 2
      rcases Nat.mod_two_eq_zero_or_one n with h | h
      · rw [h] at hdm
        simp only [h, zero_ne_one, ite_false, List.map_nil, List.sum_nil, zero_add]
        calc 2 ^ (j + 1) * (n / 2) = 2 ^ j * (2 * (n / 2) + 0) := by ring
          _ = 2 ^ j * n := by rw [hdm]
      · rw [h] at hdm
        simp only [h, ite_true, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
        calc 2 ^ j + 2 ^ (j + 1) * (n / 2) = 2 ^ j * (2 * (n / 2) + 1) := by ring
          _ = 2 ^ j * n := by rw [hdm]

/-- Every rung of the schedule entered at rung `j` lies at or above `j`. -/
theorem liftSchedule_ge (j n : ℕ) : ∀ i ∈ liftSchedule j n, j ≤ i := by
  induction n using Nat.strong_induction_on generalizing j with
  | _ n ih =>
    by_cases hn : n = 0
    · subst hn
      simp [liftSchedule_zero]
    · intro i hi
      rw [liftSchedule_of_ne j hn, List.mem_append] at hi
      rcases hi with hi | hi
      · split_ifs at hi with h
        · simp only [List.mem_singleton] at hi
          omega
        · simp at hi
      · have h1 := ih (n / 2) (by omega) (j + 1) i hi
        omega

/-- **Theorem A21(a), increasing rungs.** The lifting schedule is strictly increasing: every rung
    is used at most once, in ascending order, so with `A21_a_schedule_sum` the schedule is the
    binary numeral of the span. -/
theorem A21_a_schedule_increasing (j n : ℕ) : (liftSchedule j n).Pairwise (· < ·) := by
  induction n using Nat.strong_induction_on generalizing j with
  | _ n ih =>
    by_cases hn : n = 0
    · subst hn
      rw [liftSchedule_zero]
      exact List.Pairwise.nil
    · rw [liftSchedule_of_ne j hn, List.pairwise_append]
      refine ⟨?_, ih (n / 2) (by omega) (j + 1), ?_⟩
      · split_ifs
        · exact List.pairwise_singleton _ _
        · exact List.Pairwise.nil
      · intro a ha b hb
        have hb' := liftSchedule_ge (j + 1) (n / 2) b hb
        split_ifs at ha with h
        · simp only [List.mem_singleton] at ha
          omega
        · simp at ha

/-- **Theorem A21(a), logarithmic bound.** `2 ^ popcount n ≤ n + 1`. -/
theorem A21_a_two_pow_popcount_le (n : ℕ) : 2 ^ popcount n ≤ n + 1 := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    by_cases hn : n = 0
    · subst hn
      rw [popcount_zero]
      norm_num
    · rw [popcount_of_ne hn, pow_add]
      have h2 := ih (n / 2) (by omega)
      have hdm : 2 * (n / 2) + n % 2 = n := Nat.div_add_mod n 2
      rcases Nat.mod_two_eq_zero_or_one n with h | h
      · rw [h, pow_zero, one_mul]
        omega
      · rw [h, pow_one]
        omega

/-- **Theorem A21(a), logarithmic bound.** `popcount n ≤ ⌊log₂ (n + 1)⌋`. -/
theorem A21_a_popcount_le_log (n : ℕ) : popcount n ≤ Nat.log 2 (n + 1) :=
  Nat.le_log_of_pow_le (by norm_num) (A21_a_two_pow_popcount_le n)

/-- The bound is attained on all-ones spans: `popcount (2 ^ w - 1) = w`. -/
theorem A21_a_popcount_all_ones (w : ℕ) : popcount (2 ^ w - 1) = w := by
  induction w with
  | zero => simpa using popcount_zero
  | succ w ih =>
    have hpos : 0 < 2 ^ w := Nat.pos_of_ne_zero (by positivity)
    have hne : 2 ^ (w + 1) - 1 ≠ 0 := by
      have : 2 ^ (w + 1) = 2 * 2 ^ w := by ring
      omega
    have hmod : (2 ^ (w + 1) - 1) % 2 = 1 := by
      have : 2 ^ (w + 1) = 2 * 2 ^ w := by ring
      omega
    have hdiv : (2 ^ (w + 1) - 1) / 2 = 2 ^ w - 1 := by
      have : 2 ^ (w + 1) = 2 * 2 ^ w := by ring
      omega
    rw [popcount_of_ne hne, hmod, hdiv, ih]
    omega

/-- A span held in a `w`-bit counter folds in at most `w` rungs. -/
theorem A21_a_popcount_le_width {n w : ℕ} (h : n < 2 ^ w) : popcount n ≤ w := by
  have h1 : 2 ^ popcount n ≤ 2 ^ w := (A21_a_two_pow_popcount_le n).trans h
  exact (Nat.pow_le_pow_iff_right (by norm_num)).mp h1

/-- **Theorem A21(a).** A crossing at span `Δk ≥ 1` folds its `Δk - 1` quiet ticks in exactly
    `popcount (Δk - 1) ≤ ⌊log₂ Δk⌋` binary-lifted steps. -/
theorem A21_a_span_steps (Δk : ℕ) (h : 1 ≤ Δk) :
    (liftSchedule 0 (Δk - 1)).length = popcount (Δk - 1) ∧
      popcount (Δk - 1) ≤ Nat.log 2 Δk := by
  refine ⟨A21_a_step_count 0 (Δk - 1), ?_⟩
  have := A21_a_popcount_le_log (Δk - 1)
  rwa [Nat.sub_add_cancel h] at this

/-- Bytes absorbed by the compression function across a quiet span of `n` ticks when every
    lifted step absorbs one block of `b` bytes. -/
def liftBytes (b n : ℕ) : ℕ := b * (liftSchedule 0 n).length

/-- **Theorem A21(a), compression bytes.** With 89-byte steps a crossing at span `Δk ≥ 1` absorbs
    exactly `89 · popcount (Δk - 1) ≤ 89 · ⌊log₂ Δk⌋` bytes. -/
theorem A21_a_lift_bytes (Δk : ℕ) (h : 1 ≤ Δk) :
    liftBytes 89 (Δk - 1) = 89 * popcount (Δk - 1) ∧
      liftBytes 89 (Δk - 1) ≤ 89 * Nat.log 2 Δk := by
  obtain ⟨h1, h2⟩ := A21_a_span_steps Δk h
  unfold liftBytes
  rw [h1]
  exact ⟨rfl, Nat.mul_le_mul_left 89 h2⟩

/-- Under the doubling law, rung `j` is `2 ^ j` single ticks. -/
theorem ladder_rung_eq_iterate {S : Type*} {L : ℕ → S → S} (hL : IsLiftingLadder L)
    (j : ℕ) (r : S) : L j r = (L 0)^[2 ^ j] r := by
  induction j generalizing r with
  | zero => simp
  | succ j ih =>
    rw [hL j r, ih (L j r), ih r, ← Function.iterate_add_apply]
    congr 1
    ring

theorem corotateFrom_eq_iterate {S : Type*} {L : ℕ → S → S} (hL : IsLiftingLadder L)
    (j n : ℕ) (r : S) : corotateFrom L j n r = (L 0)^[2 ^ j * n] r := by
  induction n using Nat.strong_induction_on generalizing j r with
  | _ n ih =>
    by_cases hn : n = 0
    · subst hn
      rw [corotateFrom_zero]
      simp
    · rw [corotateFrom_of_ne L j hn r, ih (n / 2) (by omega)]
      have hdm : 2 * (n / 2) + n % 2 = n := Nat.div_add_mod n 2
      rcases Nat.mod_two_eq_zero_or_one n with h | h
      · rw [h] at hdm
        simp only [h, zero_ne_one, ite_false]
        congr 1
        calc 2 ^ (j + 1) * (n / 2) = 2 ^ j * (2 * (n / 2) + 0) := by ring
          _ = 2 ^ j * n := by rw [hdm]
      · rw [h] at hdm
        simp only [h, ite_true]
        rw [ladder_rung_eq_iterate hL j r, ← Function.iterate_add_apply]
        congr 1
        calc 2 ^ (j + 1) * (n / 2) + 2 ^ j = 2 ^ j * (2 * (n / 2) + 1) := by ring
          _ = 2 ^ j * n := by rw [hdm]

/-- **Theorem A21(a), exactness.** Under the doubling law the binary-lifted transport across `n`
    quiet ticks is exactly `n` single ticks of the root step `L 0`. -/
theorem A21_a_corotate_eq_iterate {S : Type*} {L : ℕ → S → S} (hL : IsLiftingLadder L)
    (n : ℕ) (r : S) : corotate L n r = (L 0)^[n] r := by
  have := corotateFrom_eq_iterate hL 0 n r
  simpa [corotate] using this

/-- **Theorem A21(a), composition law.** Quiet spans compose additively:
    `corotate(corotate(r, m), n) = corotate(r, m + n)`. -/
theorem A21_a_composition {S : Type*} {L : ℕ → S → S} (hL : IsLiftingLadder L)
    (m n : ℕ) (r : S) : corotate L n (corotate L m r) = corotate L (m + n) r := by
  rw [A21_a_corotate_eq_iterate hL, A21_a_corotate_eq_iterate hL, A21_a_corotate_eq_iterate hL,
    ← Function.iterate_add_apply, Nat.add_comm]

/-- The discrete iterate of Theorem A0 is the function iterate. -/
theorem iterMap_eq_iterate {S : Type*} (F : S → S) (n : ℕ) (s : S) : iterMap F n s = F^[n] s := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply', ← ih]; rfl

/-- **Theorem A21(a), co-rotating conjugate transport.** If the commitment `π` intertwines the
    lattice tick `F` with the base rung (`π ∘ F = L 0 ∘ π`, Theorem A0), then the lifted root
    tracks the lattice across every quiet span: `π (F^n g) = corotate(π g, n)`. -/
theorem A21_a_conjugate_transport {G S : Type*} (π : G → S) (F : G → G) (L : ℕ → S → S)
    (hL : IsLiftingLadder L) (hco : ∀ g, π (F g) = L 0 (π g)) (n : ℕ) (g : G) :
    π (iterMap F n g) = corotate L n (π g) := by
  rw [A0_iter_contraction π F (L 0) hco n g, iterMap_eq_iterate, A21_a_corotate_eq_iterate hL]

/-- Repeated-squaring table of a rotor `g`: `g, g², g⁴, …`. -/
def rotorSquares {M : Type*} [Monoid M] (g : M) : ℕ → M
  | 0 => g
  | j + 1 => rotorSquares g j * rotorSquares g j

theorem rotorSquares_eq_pow {M : Type*} [Monoid M] (g : M) (j : ℕ) :
    rotorSquares g j = g ^ 2 ^ j := by
  induction j with
  | zero => simp [rotorSquares]
  | succ j ih =>
    rw [rotorSquares, ih, ← pow_add]
    congr 1
    ring

/-- The lifting ladder of a rotor acting on roots: rung `j` acts by the `j`-th square. -/
def rotorLadder {M S : Type*} [Monoid M] [MulAction M S] (g : M) (j : ℕ) (r : S) : S :=
  rotorSquares g j • r

/-- Associativity of the action gives the doubling law. -/
theorem rotorLadder_isLiftingLadder {M S : Type*} [Monoid M] [MulAction M S] (g : M) :
    IsLiftingLadder (rotorLadder (S := S) g) := by
  intro j r
  simp [rotorLadder, rotorSquares, mul_smul]

/-- **Theorem A21(a), associative binary lifting.** For a rotor `g` acting on roots, the lifted
    transport across `n` quiet ticks is the action of `g ^ n`, reached in `popcount n` steps. -/
theorem A21_a_rotor_corotate {M S : Type*} [Monoid M] [MulAction M S] (g : M) (n : ℕ) (r : S) :
    corotate (rotorLadder g) n r = g ^ n • r := by
  rw [A21_a_corotate_eq_iterate (rotorLadder_isLiftingLadder g)]
  exact smul_iterate_apply g n r

/-- Byte width of the uniform boundary frame. -/
def frameBytes : ℕ := 4096

/-- A boundary frame: exactly `frameBytes` bytes. -/
abbrev BoundaryFrame : Type := Fin frameBytes → Fin 256

/-- **Theorem A21(a), uniform boundary geometry.** Whatever encoder writes the transported root
    and the observation into the frame, the emitted frame has `4096` bytes for every quiet span:
    two spans differ by zero geometry bytes. The statement holds by construction of the frame. -/
theorem A21_a_uniform_frame {S O : Type*} (enc : S → O → BoundaryFrame) (L : ℕ → S → S)
    (r : S) (o₁ o₂ : O) (n₁ n₂ : ℕ) :
    (List.ofFn (enc (corotate L n₁ r) o₁)).length = 4096 ∧
      (List.ofFn (enc (corotate L n₁ r) o₁)).length =
        (List.ofFn (enc (corotate L n₂ r) o₂)).length :=
  ⟨List.length_ofFn, List.length_ofFn.trans List.length_ofFn.symm⟩

/-- Header bytes of the boundary frame. -/
def frameHeaderBytes : ℕ := 184

/-- **Theorem A21(a), the fold fits the frame.** The 89-byte lifting messages of any quiet span
    below `2^43` ticks total at most `3827` bytes, within the `4096 - 184 = 3912` payload bytes
    of one boundary frame. -/
theorem A21_a_lift_fits_frame {n : ℕ} (h : n < 2 ^ 43) :
    liftBytes 89 n ≤ frameBytes - frameHeaderBytes := by
  have h1 : popcount n ≤ 43 := A21_a_popcount_le_width h
  unfold liftBytes frameBytes frameHeaderBytes
  rw [A21_a_step_count]
  omega

/-! ### Part (b): deterministic synchronization invariant -/

/-- Root after a quiet span of `e.1` ticks followed by the emission of the observation `e.2`:
    `r_next = F_next (corotate(r, ℓ, e.1), e.2)`. -/
def emitRoot {S O : Type*} (L : ℕ → S → S) (Fnext : S × O → S) (r : S) (e : ℕ × O) : S :=
  Fnext (corotate L e.1 r, e.2)

/-- Roots committed along a transcript of events, starting from the root `r`. -/
def rootTranscript {S O : Type*} (L : ℕ → S → S) (Fnext : S × O → S) :
    S → List (ℕ × O) → List S
  | _, [] => []
  | r, e :: es => emitRoot L Fnext r e :: rootTranscript L Fnext (emitRoot L Fnext r e) es

/-- A tick reading carried by the root (`τ (F̄ r) = τ r + 1`) makes every orbit injective. -/
theorem A21_b_orbit_injective_of_tick {S : Type*} (Fbar : S → S) (τ : S → ℕ)
    (hτ : ∀ r, τ (Fbar r) = τ r + 1) (r : S) :
    Function.Injective (fun n : ℕ => Fbar^[n] r) := by
  have key : ∀ n : ℕ, τ (Fbar^[n] r) = τ r + n := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => rw [Function.iterate_succ_apply', hτ, ih]; omega
  intro m n h
  have h' := congrArg τ h
  simp only [key] at h'
  omega

/-- An injective root step without periodic points on the orbit of `r` has an injective orbit. -/
theorem A21_b_orbit_injective_of_aperiodic {S : Type*} (Fbar : S → S)
    (hinj : Function.Injective Fbar) (r : S) (hper : ∀ n, 0 < n → Fbar^[n] r ≠ r) :
    Function.Injective (fun n : ℕ => Fbar^[n] r) := by
  have key : ∀ m n : ℕ, m < n → Fbar^[m] r ≠ Fbar^[n] r := by
    intro m n hlt h
    have h2 : Fbar^[m] (Fbar^[n - m] r) = Fbar^[m] r := by
      rw [← Function.iterate_add_apply, Nat.add_sub_cancel' hlt.le]
      exact h.symm
    exact hper (n - m) (by omega) (hinj.iterate m h2)
  intro m n h
  rcases Nat.lt_trichotomy m n with hlt | heq | hgt
  · exact absurd h (key m n hlt)
  · exact heq
  · exact absurd h.symm (key n m hgt)

/-- Under the doubling law an injective orbit of the single tick makes the lifted transport
    injective in the span. -/
theorem A21_b_span_binding {S : Type*} {L : ℕ → S → S} (hL : IsLiftingLadder L) (r : S)
    (horb : Function.Injective (fun n : ℕ => (L 0)^[n] r)) :
    Function.Injective (fun n : ℕ => corotate L n r) := by
  intro m n h
  apply horb
  simpa [A21_a_corotate_eq_iterate hL] using h

/-- **Theorem A21(b), event binding.** With span-injective transport and injective emission, the
    root after an event determines the reported quiet span and the observation. -/
theorem A21_b_event_binding {S O : Type*} (L : ℕ → S → S) (Fnext : S × O → S)
    (hF : Function.Injective Fnext) (r : S)
    (hspan : Function.Injective (fun n : ℕ => corotate L n r)) :
    Function.Injective (emitRoot L Fnext r) := by
  rintro ⟨n, o⟩ ⟨n', o'⟩ h
  have h2 := hF h
  rw [Prod.mk.injEq] at h2
  have h3 : n = n' := hspan h2.1
  have h4 : o = o' := h2.2
  rw [h3, h4]

/-- **Theorem A21(b), mismatch detection.** From a common root, any discrepancy in the reported
    quiet span or observation yields a state-root mismatch. -/
theorem A21_b_mismatch_detected {S O : Type*} (L : ℕ → S → S) (Fnext : S × O → S)
    (hF : Function.Injective Fnext) (r : S)
    (hspan : Function.Injective (fun n : ℕ => corotate L n r))
    (e e' : ℕ × O) (hne : e ≠ e') : emitRoot L Fnext r e ≠ emitRoot L Fnext r e' :=
  fun h => hne (A21_b_event_binding L Fnext hF r hspan h)

/-- **Theorem A21(b), transcript binding.** From a common initial root the transcript of roots
    determines the whole event history: endpoints stay synchronised exactly as long as their
    roots agree. -/
theorem A21_b_transcript_binding {S O : Type*} (L : ℕ → S → S) (Fnext : S × O → S)
    (hF : Function.Injective Fnext)
    (hspan : ∀ r, Function.Injective (fun n : ℕ => corotate L n r)) (r₀ : S) :
    Function.Injective (rootTranscript L Fnext r₀) := by
  intro es
  induction es generalizing r₀ with
  | nil =>
    intro es' h
    cases es' with
    | nil => rfl
    | cons e' es' => simp [rootTranscript] at h
  | cons e es ih =>
    intro es' h
    cases es' with
    | nil => simp [rootTranscript] at h
    | cons e' es' =>
      simp only [rootTranscript, List.cons.injEq] at h
      have he : e = e' := A21_b_event_binding L Fnext hF r₀ (hspan r₀) h.1
      subst he
      rw [ih _ h.2]

/-- **Theorem A21(b), tick index.** With a tick reading carried by the root, the root after an
    event at span `Δk = e.1 + 1` reads the tick index `k + Δk`. -/
theorem A21_b_tick_reading {S O : Type*} {L : ℕ → S → S} (hL : IsLiftingLadder L)
    (Fnext : S × O → S) (τ : S → ℕ) (hτ : ∀ r, τ (L 0 r) = τ r + 1)
    (hτn : ∀ r o, τ (Fnext (r, o)) = τ r + 1) (r : S) (e : ℕ × O) :
    τ (emitRoot L Fnext r e) = τ r + e.1 + 1 := by
  have key : ∀ n : ℕ, τ ((L 0)^[n] r) = τ r + n := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => rw [Function.iterate_succ_apply', hτ, ih]; omega
  unfold emitRoot
  rw [hτn, A21_a_corotate_eq_iterate hL, key]

/-- **Theorem A21(b), tick mismatch.** A reported tick index different from `k + Δk` disagrees
    with the tick reading of the emitted root. -/
theorem A21_b_tick_mismatch {S O : Type*} {L : ℕ → S → S} (hL : IsLiftingLadder L)
    (Fnext : S × O → S) (τ : S → ℕ) (hτ : ∀ r, τ (L 0 r) = τ r + 1)
    (hτn : ∀ r o, τ (Fnext (r, o)) = τ r + 1) (r : S) (e : ℕ × O) (k' : ℕ)
    (hk : k' ≠ τ r + e.1 + 1) : τ (emitRoot L Fnext r e) ≠ k' := by
  rw [A21_b_tick_reading hL Fnext τ hτ hτn r e]
  exact fun h => hk h.symm

/-- **Theorem A21(b), endpoint agreement.** The lattice folding its quiet ticks on chip and the
    verifier lifting the root reach the same root at every emission. -/
theorem A21_b_endpoints_agree {G S O : Type*} (π : G → S) (F : G → G) (E : G × O → G)
    (L : ℕ → S → S) (Fnext : S × O → S) (hL : IsLiftingLadder L)
    (hco : ∀ g, π (F g) = L 0 (π g)) (hem : ∀ g o, π (E (g, o)) = Fnext (π g, o))
    (g : G) (e : ℕ × O) :
    π (E (iterMap F e.1 g, e.2)) = emitRoot L Fnext (π g) e := by
  unfold emitRoot
  rw [hem, A21_a_conjugate_transport π F L hL hco]

/-! ### Part (c): decoupled duty cycle -/

/-- Utilisation over a horizon of `n` emissions spanning `K` oscillation ticks: compute time
    `K · T_osc` over compute time plus packing time `n · T_pack`. -/
noncomputable def dutyCycle (Tosc Tpack K n : ℝ) : ℝ :=
  K * Tosc / (K * Tosc + n * Tpack)

/-- **Theorem A21(c), exact duty cycle.** `U = T_osc / (T_osc + T_pack / (K / n))`: utilisation
    depends on the channel only through the mean span `K / n`. -/
theorem A21_c_duty_identity (Tosc Tpack K n : ℝ) (hK : 0 < K) (hn : 0 < n)
    (hT : 0 < Tosc) (hp : 0 ≤ Tpack) :
    dutyCycle Tosc Tpack K n = Tosc / (Tosc + Tpack / (K / n)) := by
  unfold dutyCycle
  have h1 : 0 < K * Tosc + n * Tpack := by positivity
  have h2 : 0 < Tosc + Tpack / (K / n) := by positivity
  rw [div_eq_div_iff h1.ne' h2.ne']
  field_simp

/-- **Theorem A21(c), limit.** If the mean span converges to `μ > 0`, utilisation converges to
    `T_osc / (T_osc + T_pack / μ)`. -/
theorem A21_c_duty_limit (Tosc Tpack μ : ℝ) (hT : 0 < Tosc) (hp : 0 ≤ Tpack) (hμ : 0 < μ)
    (m : ℕ → ℝ) (hm : Filter.Tendsto m Filter.atTop (nhds μ)) :
    Filter.Tendsto (fun n => Tosc / (Tosc + Tpack / m n)) Filter.atTop
      (nhds (Tosc / (Tosc + Tpack / μ))) := by
  have h2 : Tosc + Tpack / μ ≠ 0 := by positivity
  exact Filter.Tendsto.div tendsto_const_nhds
    (tendsto_const_nhds.add (tendsto_const_nhds.div hm hμ.ne')) h2

/-- **Theorem A21(c), sustained utilisation.** For pairwise independent, identically distributed,
    integrable spans with mean `𝔼[Δk] > 0`, utilisation converges almost surely to
    `T_osc / (T_osc + T_pack / 𝔼[Δk])`. Neither `T_wake` nor `T_rtt` enters. -/
theorem A21_c_duty_cycle_ae {Ω : Type*} [MeasurableSpace Ω] {P : MeasureTheory.Measure Ω}
    (Δ : ℕ → Ω → ℝ) (hint : MeasureTheory.Integrable (Δ 0) P)
    (hindep : Pairwise (Function.onFun (fun X Y => ProbabilityTheory.IndepFun X Y P) Δ))
    (hident : ∀ i, ProbabilityTheory.IdentDistrib (Δ i) (Δ 0) P P)
    (Tosc Tpack : ℝ) (hT : 0 < Tosc) (hp : 0 ≤ Tpack) (hμ : 0 < ∫ ω, Δ 0 ω ∂P) :
    ∀ᵐ ω ∂P, Filter.Tendsto
      (fun n : ℕ => dutyCycle Tosc Tpack (∑ i ∈ Finset.range n, Δ i ω) n) Filter.atTop
      (nhds (Tosc / (Tosc + Tpack / ∫ ω, Δ 0 ω ∂P))) := by
  filter_upwards [ProbabilityTheory.strong_law_ae_real Δ hint hindep hident] with ω hω
  have hlim := A21_c_duty_limit Tosc Tpack _ hT hp hμ _ hω
  refine hlim.congr' ?_
  have hpos : ∀ᶠ n : ℕ in Filter.atTop, 0 < (∑ i ∈ Finset.range n, Δ i ω) / n :=
    hω.eventually (lt_mem_nhds hμ)
  filter_upwards [hpos, Filter.eventually_gt_atTop 0] with n hn hn0
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn0
  have hK : 0 < ∑ i ∈ Finset.range n, Δ i ω := by
    have h := mul_pos hn hn'
    rwa [div_mul_cancel₀ _ hn'.ne'] at h
  exact (A21_c_duty_identity Tosc Tpack _ _ hK hn' hT hp).symm

/-- Emissions at least one oscillation apart are at least `d` oscillations apart after `d`
    emissions. -/
theorem A21_c_gap (t : ℕ → ℝ) (Tosc : ℝ) (hgap : ∀ i, t i + Tosc ≤ t (i + 1)) (j d : ℕ) :
    t j + d * Tosc ≤ t (j + d) := by
  induction d with
  | zero => simp
  | succ d ih =>
    have h := hgap (j + d)
    have e : j + (d + 1) = j + d + 1 := by omega
    rw [e]
    push_cast
    linarith

/-- Number of earlier emissions still holding a ring-buffer slot at the instant of emission `i`,
    when emission `j` holds its slot for the residence time `ρ j`. -/
noncomputable def pendingSlots (t : ℕ → ℝ) (ρ : ℕ → ℝ) (i : ℕ) : ℕ :=
  ((Finset.range i).filter (fun j => t i < t j + ρ j)).card

/-- **Theorem A21(c), the ring never stalls.** If every slot is held for at most `ρmax` and
    `R · T_osc > ρmax`, every emission finds a free slot in a ring buffer of depth `R`: at most
    `R - 1` earlier emissions are still pending. -/
theorem A21_c_ring_never_stalls (t ρ : ℕ → ℝ) (Tosc ρmax : ℝ) (R : ℕ) (hT : 0 < Tosc)
    (hρ0 : 0 ≤ ρmax) (hρ : ∀ j, ρ j ≤ ρmax) (hgap : ∀ i, t i + Tosc ≤ t (i + 1))
    (hR : ρmax < R * Tosc) (i : ℕ) : pendingSlots t ρ i + 1 ≤ R := by
  unfold pendingSlots
  have hR1 : 1 ≤ R := by
    by_contra h
    have h0 : R = 0 := by omega
    subst h0
    simp at hR
    linarith
  have hsub : (Finset.range i).filter (fun j => t i < t j + ρ j) ⊆ Finset.Ico (i + 1 - R) i := by
    intro j hj
    rw [Finset.mem_filter, Finset.mem_range] at hj
    rw [Finset.mem_Ico]
    refine ⟨?_, hj.1⟩
    by_contra hlt
    have hd : R ≤ i - j := by omega
    have h1 := A21_c_gap t Tosc hgap j (i - j)
    rw [Nat.add_sub_cancel' hj.1.le] at h1
    have h2 : (R : ℝ) * Tosc ≤ ((i - j : ℕ) : ℝ) * Tosc :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hd) hT.le
    linarith [hj.2, hρ j]
  have hcard := Finset.card_le_card hsub
  rw [Nat.card_Ico] at hcard
  omega

/-- **Theorem A21(c), sharpness.** If `R · T_osc < ρ`, back-to-back crossings fill all `R` slots:
    the hypothesis of `A21_c_ring_never_stalls` cannot be weakened beyond its boundary. -/
theorem A21_c_ring_sharp (Tosc ρ : ℝ) (R : ℕ) (hT : 0 < Tosc) (hR : (R : ℝ) * Tosc < ρ) :
    pendingSlots (fun i : ℕ => (i : ℝ) * Tosc) (fun _ => ρ) R = R := by
  unfold pendingSlots
  rw [Finset.filter_true_of_mem, Finset.card_range]
  intro j _
  have : (0 : ℝ) ≤ (j : ℝ) * Tosc := by positivity
  linarith

/-- **Theorem A21(c), decoupling.** The decoupled duty cycle strictly exceeds the blocking duty
    cycle, in which every emission also waits out the wake latency and the round trip. -/
theorem A21_c_decoupled_gt_blocking (Tosc Tpack Twake Trtt μ : ℝ) (hT : 0 < Tosc)
    (hp : 0 ≤ Tpack) (hw : 0 ≤ Twake) (hr : 0 < Trtt) (hμ : 0 < μ) :
    Tosc / (Tosc + (Tpack + Twake + Trtt) / μ) < Tosc / (Tosc + Tpack / μ) := by
  apply div_lt_div_of_pos_left hT (by positivity)
  have : Tpack / μ < (Tpack + Twake + Trtt) / μ := by
    apply div_lt_div_of_pos_right _ hμ
    linarith
  linarith

/-! ## Theorem A22: Native Cavity Resolution and Separable Binary Tensor Resonance -/

/-! ### Part (a): bijective native cavity resolution -/

/-- One vessel-local particle: 56 active state bits and one odd-harmonic trit of Theorem A17. -/
abbrev CavityParticle : Type := (Fin 56 → Bool) × Trit

/-- A cavity: eight vessel-local particles. -/
abbrev CavityCode : Type := Fin 8 → CavityParticle

/-- **Theorem A22(a), lossless cavity resolution.** Eight particles are exactly 448 active state
    bits and eight trits: an explicit bijection with no padding coordinate. -/
def cavityEquiv : CavityCode ≃ (Fin 448 → Bool) × (Fin 8 → Trit) :=
  (Equiv.arrowProdEquivProdArrow (Fin 8) (fun _ => Fin 56 → Bool) (fun _ => Trit)).trans
    (Equiv.prodCongr
      (((Equiv.curry (Fin 8) (Fin 56) Bool).symm).trans
        (Equiv.arrowCongr (finProdFinEquiv.trans (finCongr (by norm_num))) (Equiv.refl Bool)))
      (Equiv.refl (Fin 8 → Trit)))

/-- A particle has `2^56 · 3` states (`56 + log₂ 3` bits). -/
theorem A22_a_particle_card : Fintype.card CavityParticle = 2 ^ 56 * 3 := by
  simp [CavityParticle, Trit]

/-- **Theorem A22(a), cavity cardinality.** A cavity has exactly `2^448 · 3^8` states. -/
theorem A22_a_cavity_card : Fintype.card CavityCode = 2 ^ 448 * 3 ^ 8 := by
  rw [Fintype.card_congr cavityEquiv]
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]

set_option exponentiation.threshold 13000 in
/-- **Theorem A22(a), information content.** `57.584 < 56 + log₂ 3 < 57.585` bits per particle
    and `460.679 < 448 + 8 log₂ 3 < 460.680` bits per cavity, as exact integer brackets; in
    particular `2^460 < 2^448 · 3^8 < 2^461`: 461 binary digits hold a cavity and 460 do not. -/
theorem A22_a_information_bracket :
    (2 ^ 1584 < 3 ^ 1000 ∧ 3 ^ 1000 < 2 ^ 1585) ∧
    (2 ^ 12679 < 3 ^ 8000 ∧ 3 ^ 8000 < 2 ^ 12680) ∧
    (2 ^ 460 < 2 ^ 448 * 3 ^ 8 ∧ 2 ^ 448 * 3 ^ 8 < 2 ^ 461) := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> norm_num

/-- The 128-bit cavity register: four 32-bit words. -/
abbrev ArxState : Type := BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32

/-- The register is in bijection with four residues modulo `2^32`. -/
def arxStateEquiv : ArxState ≃ Fin (2 ^ 32) × Fin (2 ^ 32) × Fin (2 ^ 32) × Fin (2 ^ 32) :=
  Equiv.prodCongr BitVec.equivFin.toEquiv
    (Equiv.prodCongr BitVec.equivFin.toEquiv
      (Equiv.prodCongr BitVec.equivFin.toEquiv BitVec.equivFin.toEquiv))

/-- The cavity register has exactly `2^128` states. -/
theorem A22_a_register_card : Nat.card ArxState = 2 ^ 128 := by
  rw [Nat.card_congr arxStateEquiv]
  simp only [Nat.card_eq_fintype_card, Fintype.card_prod, Fintype.card_fin]
  norm_num

/-- Left rotation is undone by right rotation. -/
theorem rotateRight_rotateLeft {w : ℕ} (x : BitVec w) (s : ℕ) :
    (x.rotateLeft s).rotateRight s = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hs : s % w < w := Nat.mod_lt _ (by omega)
  rw [BitVec.getLsbD_rotateRight]
  by_cases h : i < w - s % w
  · have h0 : ¬ (s % w + i < s % w) := by omega
    have h1 : s % w + i < w := by omega
    have h2 : s % w + i - s % w = i := by omega
    simp only [h, ↓reduceIte]
    rw [BitVec.getLsbD_rotateLeft]
    simp only [h0, ↓reduceIte, h1, decide_true, Bool.true_and, h2]
  · have h0 : i - (w - s % w) < s % w := by omega
    have h2 : w - s % w + (i - (w - s % w)) = i := by omega
    simp only [h, ↓reduceIte]
    rw [BitVec.getLsbD_rotateLeft]
    simp only [h0, ↓reduceIte, hi, decide_true, Bool.true_and, h2]

/-- Right rotation is undone by left rotation. -/
theorem rotateLeft_rotateRight {w : ℕ} (x : BitVec w) (s : ℕ) :
    (x.rotateRight s).rotateLeft s = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hs : s % w < w := Nat.mod_lt _ (by omega)
  rw [BitVec.getLsbD_rotateLeft]
  by_cases h : i < s % w
  · have h0 : ¬ (w - s % w + i < w - s % w) := by omega
    have h1 : w - s % w + i < w := by omega
    have h2 : w - s % w + i - (w - s % w) = i := by omega
    simp only [h, ↓reduceIte]
    rw [BitVec.getLsbD_rotateRight]
    simp only [h0, ↓reduceIte, h1, decide_true, Bool.true_and, h2]
  · have h0 : i - s % w < w - s % w := by omega
    have h2 : s % w + (i - s % w) = i := by omega
    simp only [h, ↓reduceIte]
    rw [BitVec.getLsbD_rotateRight]
    simp only [h0, ↓reduceIte, hi, decide_true, Bool.true_and, h2]

/-- Modular addition `a ← a + b (mod 2^32)`. -/
def arxAddAB : BijectiveStep ArxState where
  fwd := fun s => (s.1 + s.2.1, s.2.1, s.2.2.1, s.2.2.2)
  inv := fun s => (s.1 - s.2.1, s.2.1, s.2.2.1, s.2.2.2)
  left_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp
  right_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp

/-- Modular addition `c ← c + d (mod 2^32)`. -/
def arxAddCD : BijectiveStep ArxState where
  fwd := fun s => (s.1, s.2.1, s.2.2.1 + s.2.2.2, s.2.2.2)
  inv := fun s => (s.1, s.2.1, s.2.2.1 - s.2.2.2, s.2.2.2)
  left_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp
  right_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp

/-- Exclusive or `d ← d ⊕ a`. -/
def arxXorDA : BijectiveStep ArxState where
  fwd := fun s => (s.1, s.2.1, s.2.2.1, s.2.2.2 ^^^ s.1)
  inv := fun s => (s.1, s.2.1, s.2.2.1, s.2.2.2 ^^^ s.1)
  left_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [BitVec.xor_assoc]
  right_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [BitVec.xor_assoc]

/-- Exclusive or `b ← b ⊕ c`. -/
def arxXorBC : BijectiveStep ArxState where
  fwd := fun s => (s.1, s.2.1 ^^^ s.2.2.1, s.2.2.1, s.2.2.2)
  inv := fun s => (s.1, s.2.1 ^^^ s.2.2.1, s.2.2.1, s.2.2.2)
  left_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [BitVec.xor_assoc]
  right_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [BitVec.xor_assoc]

/-- Rotation `d ← d ⋘ k`. -/
def arxRotD (k : ℕ) : BijectiveStep ArxState where
  fwd := fun s => (s.1, s.2.1, s.2.2.1, s.2.2.2.rotateLeft k)
  inv := fun s => (s.1, s.2.1, s.2.2.1, s.2.2.2.rotateRight k)
  left_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [rotateRight_rotateLeft]
  right_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [rotateLeft_rotateRight]

/-- Rotation `b ← b ⋘ k`. -/
def arxRotB (k : ℕ) : BijectiveStep ArxState where
  fwd := fun s => (s.1, s.2.1.rotateLeft k, s.2.2.1, s.2.2.2)
  inv := fun s => (s.1, s.2.1.rotateRight k, s.2.2.1, s.2.2.2)
  left_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [rotateRight_rotateLeft]
  right_inv := fun s => by
    obtain ⟨a, b, c, d⟩ := s
    simp [rotateLeft_rotateRight]

/-- One add--rotate--xor vessel turn with rotation amounts `κ = (κ₁, κ₂, κ₃, κ₄)`: twelve
    primitive steps, each a bijection of the register, composed in order. -/
def arxTurn (κ : ℕ × ℕ × ℕ × ℕ) : BijectiveStep ArxState :=
  composeSteps
    [arxAddAB, arxXorDA, arxRotD κ.1, arxAddCD, arxXorBC, arxRotB κ.2.1,
     arxAddAB, arxXorDA, arxRotD κ.2.2.1, arxAddCD, arxXorBC, arxRotB κ.2.2.2]

/-- Two vessel turns. -/
def arxTwoTurns (κ κ' : ℕ × ℕ × ℕ × ℕ) : BijectiveStep ArxState :=
  composeSteps [arxTurn κ, arxTurn κ']

/-- **Theorem A22(a).** One vessel turn is a bijection of the 128-bit register. -/
theorem A22_a_turn_bijective (κ : ℕ × ℕ × ℕ × ℕ) : Function.Bijective (arxTurn κ).fwd :=
  A20_b_interior_bijective _

/-- **Theorem A22(a).** Two vessel turns are a bijection of the 128-bit register: zero interior
    logical bit erasure, no ancilla, no embedded gate network. -/
theorem A22_a_two_turns_bijective (κ κ' : ℕ × ℕ × ℕ × ℕ) :
    Function.Bijective (arxTwoTurns κ κ').fwd :=
  A20_b_interior_bijective _

/-- **Theorem A22(a), exact inverse uncomputation.** Two turns followed by the inverse turns in
    reverse order restore every bit of the register. -/
theorem A22_a_uncompute_exact (κ κ' : ℕ × ℕ × ℕ × ℕ) (s : ArxState) :
    (arxTwoTurns κ κ').inv ((arxTwoTurns κ κ').fwd s) = s :=
  (arxTwoTurns κ κ').left_inv s

/-- **Theorem A22(a), compute, copy, uncompute.** Two turns, an exclusive-or copy of a read word
    into a register, and the inverse turns return the cavity exactly and leave the read word in
    a clear register; a second copy clears it again. -/
theorem A22_a_compute_copy_uncompute {w : ℕ} (κ κ' : ℕ × ℕ × ℕ × ℕ)
    (out : ArxState → BitVec w) (s : ArxState) (reg : BitVec w) :
    ((arxTwoTurns κ κ').inv ((arxTwoTurns κ κ').fwd s),
        0#w ^^^ out ((arxTwoTurns κ κ').fwd s)) =
      (s, out ((arxTwoTurns κ κ').fwd s)) ∧
    (reg ^^^ out ((arxTwoTurns κ κ').fwd s)) ^^^ out ((arxTwoTurns κ κ').fwd s) = reg := by
  refine ⟨?_, ?_⟩
  · rw [(arxTwoTurns κ κ').left_inv s, BitVec.zero_xor]
  · rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- Cavity decode after encode, and encode after decode, are the identity: zero decode
    discrepancies. -/
theorem A22_a_decode_exact (x : CavityCode) (y : (Fin 448 → Bool) × (Fin 8 → Trit)) :
    cavityEquiv.symm (cavityEquiv x) = x ∧ cavityEquiv (cavityEquiv.symm y) = y :=
  ⟨cavityEquiv.symm_apply_apply x, cavityEquiv.apply_symm_apply y⟩

/-- **Theorem A22(a), resolution round trip.** Decode a particle into the register, run two
    vessel turns, uncompute, and re-encode: the particle returns exactly, for every decoder with
    a left inverse. -/
theorem A22_a_resolution_round_trip (dec : CavityParticle → ArxState)
    (enc : ArxState → CavityParticle) (henc : ∀ x, enc (dec x) = x) (κ κ' : ℕ × ℕ × ℕ × ℕ)
    (x : CavityParticle) :
    enc ((arxTwoTurns κ κ').inv ((arxTwoTurns κ κ').fwd (dec x))) = x := by
  rw [(arxTwoTurns κ κ').left_inv, henc]

set_option exponentiation.threshold 1100 in
/-- A particle code fits its 128-bit register and a cavity code fits its 128 bytes. -/
theorem A22_a_code_fits : 2 ^ 56 * 3 ≤ 2 ^ 128 ∧ 2 ^ 448 * 3 ^ 8 ≤ 2 ^ (8 * 128) := by
  refine ⟨?_, ?_⟩
  · calc 2 ^ 56 * 3 ≤ 2 ^ 56 * 2 ^ 2 := by norm_num
      _ = 2 ^ 58 := by rw [← pow_add]
      _ ≤ 2 ^ 128 := Nat.pow_le_pow_right (by norm_num) (by norm_num)
  · calc 2 ^ 448 * 3 ^ 8 ≤ 2 ^ 448 * 2 ^ 13 := by norm_num
      _ = 2 ^ 461 := by rw [← pow_add]
      _ ≤ 2 ^ (8 * 128) := Nat.pow_le_pow_right (by norm_num) (by norm_num)

/-! ### Part (b): Kronecker-separable binary tensor resonance -/

/-- Population count of a binary word. -/
def popc {n : ℕ} (z : Fin n → Bool) : ℕ :=
  (Finset.univ.filter (fun i => z i = true)).card

/-- `d_H(x, y) = popc (x ⊕ y)`. -/
theorem A22_b_hamming_eq_popc_xor {n : ℕ} (x y : Fin n → Bool) :
    hammingDist x y = popc (fun i => xor (x i) (y i)) := by
  unfold hammingDist popc
  refine congrArg Finset.card (Finset.filter_congr ?_)
  intro i _
  show x i ≠ y i ↔ xor (x i) (y i) = true
  cases x i <;> cases y i <;> simp

/-- Two-rail resonance distance `D(r, c, v) = d_H(L_r, P_v) + d_H(R_c, P_v)`. -/
def railDist {n : ℕ} {ι κ β : Type*} (L : ι → Fin n → Bool) (R : κ → Fin n → Bool)
    (P : β → Fin n → Bool) (r : ι) (c : κ) (v : β) : ℕ :=
  hammingDist (L r) (P v) + hammingDist (R c) (P v)

/-- **Theorem A22(b), concatenation.** The two-rail distance is the Hamming distance of the
    concatenated `2n`-bit words. -/
theorem A22_b_concat {m n : ℕ} (x p : Fin m → Bool) (y q : Fin n → Bool) :
    hammingDist (Fin.append x y) (Fin.append p q) = hammingDist x p + hammingDist y q := by
  unfold hammingDist
  rw [Finset.card_filter, Finset.card_filter, Finset.card_filter, Fin.sum_univ_add]
  simp [Fin.append_left, Fin.append_right]

/-- Bipolar value of a bit: `0 ↦ +1`, `1 ↦ -1`. -/
def bipolar (b : Bool) : ℤ := if b then -1 else 1

/-- **Theorem A22(b), binary inner product.** The bipolar inner product of two `n`-bit words is
    `n - 2 d_H`: minimal Hamming distance is maximal correlation. -/
theorem A22_b_inner_product {n : ℕ} (x y : Fin n → Bool) :
    ∑ i, bipolar (x i) * bipolar (y i) = (n : ℤ) - 2 * (hammingDist x y : ℤ) := by
  unfold hammingDist
  rw [Finset.card_filter]
  push_cast
  rw [Finset.mul_sum]
  have hn : (n : ℤ) = ∑ _i : Fin n, (1 : ℤ) := by simp
  rw [hn, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases x i <;> cases y i <;> simp [bipolar]

/-- **Theorem A22(b), additive separation identity.**
    `min_{(r, c)} (a_r + b_c) = min_r a_r + min_c b_c`. -/
theorem A22_b_separation {ι κ : Type*} [Fintype ι] [Fintype κ] [Nonempty ι] [Nonempty κ]
    (a : ι → ℕ) (b : κ → ℕ) :
    Finset.univ.inf' Finset.univ_nonempty (fun p : ι × κ => a p.1 + b p.2) =
      Finset.univ.inf' Finset.univ_nonempty a + Finset.univ.inf' Finset.univ_nonempty b := by
  apply le_antisymm
  · obtain ⟨i, -, hi⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty a
    obtain ⟨j, -, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty b
    rw [hi, hj]
    exact Finset.inf'_le (fun p : ι × κ => a p.1 + b p.2) (Finset.mem_univ (i, j))
  · apply Finset.le_inf'
    intro p _
    exact add_le_add (Finset.inf'_le a (Finset.mem_univ p.1))
      (Finset.inf'_le b (Finset.mem_univ p.2))

/-- **Theorem A22(b), rail separation.** For a lane target `P_v`, the minimum of the two-rail
    distance over all rail pairs is the sum of the two rail minima. -/
theorem A22_b_rail_separation {n : ℕ} {ι κ β : Type*} [Fintype ι] [Fintype κ] [Nonempty ι]
    [Nonempty κ] (L : ι → Fin n → Bool) (R : κ → Fin n → Bool) (P : β → Fin n → Bool) (v : β) :
    Finset.univ.inf' Finset.univ_nonempty (fun p : ι × κ => railDist L R P p.1 p.2 v) =
      Finset.univ.inf' Finset.univ_nonempty (fun r => hammingDist (L r) (P v)) +
      Finset.univ.inf' Finset.univ_nonempty (fun c => hammingDist (R c) (P v)) :=
  A22_b_separation (fun r => hammingDist (L r) (P v)) (fun c => hammingDist (R c) (P v))

/-- **Theorem A22(b), rail separation on the 6-bit rails.** The case `r, c ∈ {0, …, 63}`. -/
theorem A22_b_rail_separation_64 {n : ℕ} {β : Type*} (L R : Fin 64 → Fin n → Bool)
    (P : β → Fin n → Bool) (v : β) :
    Finset.univ.inf' Finset.univ_nonempty (fun p : Fin 64 × Fin 64 => railDist L R P p.1 p.2 v) =
      Finset.univ.inf' Finset.univ_nonempty (fun r => hammingDist (L r) (P v)) +
      Finset.univ.inf' Finset.univ_nonempty (fun c => hammingDist (R c) (P v)) :=
  A22_b_rail_separation L R P v

/-- **Theorem A22(b), global minimum.** Railwise minimisers `r⋆(v)`, `c⋆(v)` and the best lane
    `v⋆` attain the minimum over every candidate `(r, c, v)`. -/
theorem A22_b_global_min {ι κ β : Type*} (a : β → ι → ℕ) (b : β → κ → ℕ)
    (rs : β → ι) (cs : β → κ) (vs : β)
    (hr : ∀ v r, a v (rs v) ≤ a v r) (hc : ∀ v c, b v (cs v) ≤ b v c)
    (hv : ∀ v, a vs (rs vs) + b vs (cs vs) ≤ a v (rs v) + b v (cs v)) :
    ∀ r c v, a vs (rs vs) + b vs (cs vs) ≤ a v r + b v c :=
  fun r c v => (hv v).trans (add_le_add (hr v r) (hc v c))

/-- **Theorem A22(b), existence of the resonance.** Railwise minimisers exist and attain the
    global minimum over all candidates. -/
theorem A22_b_resonance_exists {ι κ β : Type*} [Finite ι] [Nonempty ι] [Finite κ] [Nonempty κ]
    [Finite β] [Nonempty β] (a : β → ι → ℕ) (b : β → κ → ℕ) :
    ∃ (rs : β → ι) (cs : β → κ) (vs : β),
      (∀ v r, a v (rs v) ≤ a v r) ∧ (∀ v c, b v (cs v) ≤ b v c) ∧
      (∀ r c v, a vs (rs vs) + b vs (cs vs) ≤ a v r + b v c) := by
  choose rs hr using fun v => Finite.exists_min (a v)
  choose cs hc using fun v => Finite.exists_min (b v)
  obtain ⟨vs, hv⟩ := Finite.exists_min (fun v => a v (rs v) + b v (cs v))
  exact ⟨rs, cs, vs, hr, hc, A22_b_global_min a b rs cs vs hr hc hv⟩

/-- **Theorem A22(b), work count.** The separable search evaluates `(64 + 64) · B` inner products
    for `64 · 64 · B` candidates: a factor `32` fewer. -/
theorem A22_b_work_count (B : ℕ) :
    Fintype.card ((Fin 64 ⊕ Fin 64) × Fin B) = (64 + 64) * B ∧
    Fintype.card (Fin 64 × Fin 64 × Fin B) = 64 * 64 * B ∧
    64 * 64 * B = 32 * ((64 + 64) * B) := by
  refine ⟨by simp, ?_, by ring⟩
  simp only [Fintype.card_prod, Fintype.card_fin]
  ring

/-- Candidate and inner-product counts for `B = 16` and `B = 32`, and the tile count: every
    `8 × 8` tile holds 64 inner products. -/
theorem A22_b_candidate_counts :
    64 * 64 * 16 = 65536 ∧ 64 * 64 * 32 = 131072 ∧
    (64 + 64) * 16 = 2048 ∧ (64 + 64) * 32 = 4096 ∧
    (64 + 64) * 16 = 32 * (8 * 8) ∧ (64 + 64) * 32 = 64 * (8 * 8) := by
  norm_num

/-- Independent check of a reported candidate against a threshold `θ`: two `n`-bit XOR-popcounts
    and one comparison, whatever the number of candidates. -/
def verifyCandidate {n : ℕ} {ι κ β : Type*} (L : ι → Fin n → Bool) (R : κ → Fin n → Bool)
    (P : β → Fin n → Bool) (θ : ℕ) (r : ι) (c : κ) (v : β) : Bool :=
  decide (popc (fun i => xor (L r i) (P v i)) + popc (fun i => xor (R c i) (P v i)) ≤ θ)

/-- **Theorem A22(b), `O(1)` verification.** The check accepts exactly the candidates whose
    two-rail distance is at most `θ`. -/
theorem A22_b_verify_iff {n : ℕ} {ι κ β : Type*} (L : ι → Fin n → Bool) (R : κ → Fin n → Bool)
    (P : β → Fin n → Bool) (θ : ℕ) (r : ι) (c : κ) (v : β) :
    verifyCandidate L R P θ r c v = true ↔ railDist L R P r c v ≤ θ := by
  unfold verifyCandidate railDist
  rw [decide_eq_true_iff, A22_b_hamming_eq_popc_xor, A22_b_hamming_eq_popc_xor]

/-- **Theorem A22(b), binomial shell.** Exactly `C(n, j)` words lie at Hamming distance `j` from
    any target. -/
theorem A22_b_shell_card {n : ℕ} (t : Fin n → Bool) (j : ℕ) :
    (Finset.univ.filter (fun x : Fin n → Bool => hammingDist x t = j)).card = n.choose j := by
  have h := Finset.card_powersetCard j (Finset.univ : Finset (Fin n))
  rw [Finset.card_univ, Fintype.card_fin] at h
  rw [← h]
  refine Finset.card_bij' (fun x _ => Finset.univ.filter (fun i => x i ≠ t i))
    (fun s _ => fun i => if i ∈ s then !t i else t i) ?_ ?_ ?_ ?_
  · intro x hx
    rw [Finset.mem_filter] at hx
    rw [Finset.mem_powersetCard]
    exact ⟨Finset.subset_univ _, hx.2⟩
  · intro s hs
    rw [Finset.mem_powersetCard] at hs
    rw [Finset.mem_filter]
    refine ⟨Finset.mem_univ _, ?_⟩
    rw [← hs.2]
    unfold hammingDist
    congr 1
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    by_cases hi : i ∈ s <;> simp [hi]
  · intro x _
    funext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    cases hx : x i <;> cases ht : t i <;> simp
  · intro s _
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    by_cases hi : i ∈ s <;> simp [hi]

/-- **Theorem A22(b), binomial tail.** Exactly `∑_{j ≤ θ} C(n, j)` of the `2^n` words lie within
    Hamming distance `θ` of any target. -/
theorem A22_b_tail_card {n : ℕ} (t : Fin n → Bool) (θ : ℕ) :
    (Finset.univ.filter (fun x : Fin n → Bool => hammingDist x t ≤ θ)).card =
      ∑ j ∈ Finset.range (θ + 1), n.choose j := by
  rw [Finset.card_eq_sum_card_fiberwise (f := fun x => hammingDist x t)
    (t := Finset.range (θ + 1))]
  · apply Finset.sum_congr rfl
    intro j hj
    rw [Finset.mem_range] at hj
    rw [← A22_b_shell_card t j]
    congr 1
    ext x
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨_, h⟩
      exact h
    · intro h
      exact ⟨by omega, h⟩
  · intro x hx
    have hx' : hammingDist x t ≤ θ := by simpa using hx
    have hlt : hammingDist x t < θ + 1 := by omega
    simpa using hlt

/-- **Theorem A22(b), `Binomial(2n, 1/2)` calibration.** Among all pairs of `n`-bit rail words,
    exactly `C(2n, j)` have two-rail distance `j` from a lane target: for independent uniform
    rails the two-rail distance is `Binomial(2n, 1/2)`. -/
theorem A22_b_pair_shell_card {n : ℕ} (t : Fin n → Bool) (j : ℕ) :
    (Finset.univ.filter (fun p : (Fin n → Bool) × (Fin n → Bool) =>
        hammingDist p.1 t + hammingDist p.2 t = j)).card = (n + n).choose j := by
  rw [← A22_b_shell_card (Fin.append t t) j]
  apply Finset.card_equiv (Fin.appendEquiv n n)
  intro p
  simp [Fin.appendEquiv, A22_b_concat]

/-- **Theorem A22(b), tail calibration.** Among all `2^(2n)` pairs of rail words, exactly
    `∑_{j ≤ θ} C(2n, j)` have two-rail distance at most `θ` from a lane target. -/
theorem A22_b_pair_tail_card {n : ℕ} (t : Fin n → Bool) (θ : ℕ) :
    (Finset.univ.filter (fun p : (Fin n → Bool) × (Fin n → Bool) =>
        hammingDist p.1 t + hammingDist p.2 t ≤ θ)).card =
      ∑ j ∈ Finset.range (θ + 1), (n + n).choose j := by
  rw [← A22_b_tail_card (Fin.append t t) θ]
  apply Finset.card_equiv (Fin.appendEquiv n n)
  intro p
  simp [Fin.appendEquiv, A22_b_concat]

/-- The number of pairs of 128-bit rail words is `2^256`. -/
theorem A22_b_pair_space_card :
    Fintype.card ((Fin 128 → Bool) × (Fin 128 → Bool)) = 2 ^ 256 := by
  simp only [Fintype.card_prod, Fintype.card_pi, Finset.prod_const, Finset.card_univ,
    Fintype.card_fin, Fintype.card_bool]
  norm_num

end Aquarius
