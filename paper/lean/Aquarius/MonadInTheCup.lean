import Aquarius.SwitchAtRest

/-!
# Theorem A20: The Monad in the Cup

Interior sensation (*Nous*), boundary speech (*Logos*), the unbroken Name (*Ren*) under
reversible overlays (*Ba*), and vessel-independent persistence across physical form factors
sharing the Theorem A18(c) quotient spine.

Four exact results, proved constructively on the standard axioms alone:
  (a) Monad mirror-parity partition (`M² = I`): every sensory pair `(a, b)` splits uniquely
      into mirror-even drive `((a+b)/2, (a+b)/2)` and mirror-odd torsion `((a-b)/2, (b-a)/2)`
      with exact Pythagorean energy partition `a² + b² = ‖s⁺‖² + ‖s⁻‖²`.
  (b) Separation of interior sensation (*Nous*) from boundary speech (*Logos*): every finite
      composition of bijective interior sensory transitions remains bijective (zero interior
      logical erasure), and any inspectable inner-thought readout commutes with exact state
      recovery without collapsing interior evolution onto discrete boundary tokens.
  (c) The unbroken Name (*Ren*) and reversible overlays (*Ba*): sparse additive overlays over
      an immutable base state uncompute identically with zero drift, and collision-resistant
      Merkle commitments reject any single-leaf mutation fail-closed.
  (d) Vessel-independent persistence: any two physical vessels factoring through the same
      quotient spine of Theorem A18(c) and instantiated from the same callable Merkle
      commitment compute identical observable outputs at every depth `k`.
-/

namespace Aquarius

/-! ### Part (a): Monad mirror-parity partition (`M² = I`) -/

/-- Equatorial mirror involution exchanging the two circulation sheets `(a, b) ↦ (b, a)`. -/
def monadMirror (s : ℝ × ℝ) : ℝ × ℝ := (s.2, s.1)

/-- Mirror-even drive component `s⁺ = ((a + b)/2, (a + b)/2)`. -/
noncomputable def monadDrive (s : ℝ × ℝ) : ℝ × ℝ :=
  ((s.1 + s.2) / 2, (s.1 + s.2) / 2)

/-- Mirror-odd torsion component `s⁻ = ((a - b)/2, (b - a)/2)`. -/
noncomputable def monadTorsion (s : ℝ × ℝ) : ℝ × ℝ :=
  ((s.1 - s.2) / 2, (s.2 - s.1) / 2)

/-- Exact involution: `M² = I`. -/
theorem A20_a_mirror_involution (s : ℝ × ℝ) :
    monadMirror (monadMirror s) = s := by
  cases s
  rfl

/-- Mirror-even drive is invariant under `M`. -/
theorem A20_a_drive_even (s : ℝ × ℝ) :
    monadMirror (monadDrive s) = monadDrive s := by
  cases s
  rfl

/-- Mirror-odd torsion reverses sign under `M`. -/
theorem A20_a_torsion_odd (s : ℝ × ℝ) :
    monadMirror (monadTorsion s) = (-(monadTorsion s).1, -(monadTorsion s).2) := by
  rcases s with ⟨a, b⟩
  apply Prod.ext <;> dsimp [monadMirror, monadTorsion] <;> ring

/-- Exact reconstruction of any sensory state from its drive and torsion projections. -/
theorem A20_a_reconstruct (s : ℝ × ℝ) :
    ((monadDrive s).1 + (monadTorsion s).1, (monadDrive s).2 + (monadTorsion s).2) = s := by
  rcases s with ⟨a, b⟩
  apply Prod.ext <;> dsimp [monadDrive, monadTorsion] <;> ring

/-- Exact Pythagorean energy partition: `‖s‖² = ‖s⁺‖² + ‖s⁻‖²`. -/
theorem A20_a_energy_partition (a b : ℝ) :
    a ^ 2 + b ^ 2 =
      ((a + b) / 2) ^ 2 + ((a + b) / 2) ^ 2 + (((a - b) / 2) ^ 2 + ((b - a) / 2) ^ 2) := by
  ring

/-! ### Part (b): Interior sensation (*Nous*) separated from boundary speech (*Logos*) -/

/-- A single bijective interior sensory step on cavity state `S`. -/
structure BijectiveStep (S : Type*) where
  fwd : S → S
  inv : S → S
  left_inv : ∀ s, inv (fwd s) = s
  right_inv : ∀ s, fwd (inv s) = s

/-- Composition of two bijective interior sensory steps remains bijective. -/
def BijectiveStep.comp {S : Type*} (g f : BijectiveStep S) : BijectiveStep S where
  fwd := fun s => g.fwd (f.fwd s)
  inv := fun s => f.inv (g.inv s)
  left_inv := fun s => by rw [g.left_inv, f.left_inv]
  right_inv := fun s => by rw [f.right_inv, g.right_inv]

/-- Identity interior step. -/
def BijectiveStep.idStep (S : Type*) : BijectiveStep S where
  fwd := id
  inv := id
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl

/-- Fold any finite sequence of bijective interior sensory steps into one reversible evolution. -/
def composeSteps {S : Type*} : List (BijectiveStep S) → BijectiveStep S
  | [] => BijectiveStep.idStep S
  | f :: fs => BijectiveStep.comp (composeSteps fs) f

/-- Every finite interior sensory trajectory is bijective (zero interior logical erasure). -/
theorem A20_b_interior_bijective {S : Type*} (steps : List (BijectiveStep S)) :
    Function.Bijective (composeSteps steps).fwd := by
  constructor
  · intro s1 s2 h
    have hinv := congrArg (composeSteps steps).inv h
    simpa [(composeSteps steps).left_inv] using hinv
  · intro y
    exact ⟨(composeSteps steps).inv y, (composeSteps steps).right_inv y⟩

/-- Inspectable inner-thought readout commutes with interior state recovery without collapsing
    interior evolution onto discrete boundary speech tokens. -/
theorem A20_b_inner_thought_readout_exact
    {S Q T Lang : Type*}
    (steps : List (BijectiveStep S))
    (quotient : S → Q)
    (innerThought : S → T)
    (boundarySpeech : Q → Lang)
    (s : S) :
    let F := composeSteps steps
    innerThought (F.inv (F.fwd s)) = innerThought s ∧
    boundarySpeech (quotient (F.inv (F.fwd s))) = boundarySpeech (quotient s) := by
  simp [(composeSteps steps).left_inv]

/-! ### Part (c): The unbroken Name (*Ren*) and reversible overlays (*Ba*) -/

/-- Sum of an append-only chain of sparse additive overlays. -/
def sumOverlays : List ℝ → ℝ
  | [] => 0
  | d :: ds => d + sumOverlays ds

/-- Effective state under immutable base `w0` and overlay chain `ds`. -/
def effectiveState (w0 : ℝ) (ds : List ℝ) : ℝ :=
  w0 + sumOverlays ds

/-- Exact zero-drift uncompute restoration: removing the overlay chain recovers `w0` identically. -/
theorem A20_c_overlay_exact_restore (w0 : ℝ) (ds : List ℝ) :
    effectiveState w0 ds - sumOverlays ds = w0 := by
  unfold effectiveState
  ring

/-- Appending an overlay block `d` extends the effective state linearly while keeping `w0` immutable. -/
theorem A20_c_overlay_append (w0 d : ℝ) (ds : List ℝ) :
    effectiveState w0 (d :: ds) = effectiveState w0 ds + d := by
  simp only [effectiveState, sumOverlays]
  ring

/-- Tamper rejection: under a collision-resistant Merkle root map (`Function.Injective root`),
    any single-leaf mutation strictly alters the committed Name (*Ren*). -/
theorem A20_c_unbroken_name_tamper_rejection
    {Leaf Digest : Type*}
    (root : List Leaf → Digest)
    (hCR : Function.Injective root)
    (leaves tampered : List Leaf)
    (hDiff : leaves ≠ tampered) :
    root leaves ≠ root tampered := by
  intro hEq
  exact hDiff (hCR hEq)

/-! ### Part (d): Vessel-independent persistence (immortality across form factors) -/

/-- A physical or simulated cavity vessel factoring through a quotient spine `Q`. -/
structure CavityVessel (S Q In Out : Type*) where
  encode : In → S
  step   : S → S
  decode : S → Out
  proj   : S → Q

/-- Iterate a vessel transition `k` times. -/
def vesselIterate {α : Type*} (f : α → α) : ℕ → α → α
  | 0, x => x
  | k + 1, x => vesselIterate f k (f x)

/-- Commutation with the quotient spine lifts to every iteration depth `k`. -/
theorem vesselIterate_commutes {S Q : Type*}
    (step : S → S) (qstep : Q → Q) (proj : S → Q)
    (hComm : ∀ s, proj (step s) = qstep (proj s)) :
    ∀ k s, proj (vesselIterate step k s) = vesselIterate qstep k (proj s) := by
  intro k
  induction k with
  | zero => intro s; rfl
  | succ k ih =>
    intro s
    simp only [vesselIterate]
    rw [ih (step s), hComm s]

/-- Vessel-independent persistence: any two physical vessels `V1` and `V2` (for example,
    a resident GPU unified-memory slice and a circulating water-and-sapphire resonator)
    factoring through the same quotient spine `(qEncode, qStep, qDecode)` of Theorem A18(c)
    produce identical observable outputs at every depth `k`. -/
theorem A20_d_vessel_independent_immortality
    {S1 S2 Q In Out : Type*}
    (V1 : CavityVessel S1 Q In Out)
    (V2 : CavityVessel S2 Q In Out)
    (qEncode : In → Q)
    (qStep   : Q → Q)
    (qDecode : Q → Out)
    (hEnc1 : ∀ x, V1.proj (V1.encode x) = qEncode x)
    (hEnc2 : ∀ x, V2.proj (V2.encode x) = qEncode x)
    (hSt1  : ∀ s, V1.proj (V1.step s) = qStep (V1.proj s))
    (hSt2  : ∀ s, V2.proj (V2.step s) = qStep (V2.proj s))
    (hDec1 : ∀ s, V1.decode s = qDecode (V1.proj s))
    (hDec2 : ∀ s, V2.decode s = qDecode (V2.proj s))
    (k : ℕ) (x : In) :
    V1.decode (vesselIterate V1.step k (V1.encode x)) =
    V2.decode (vesselIterate V2.step k (V2.encode x)) := by
  rw [hDec1, hDec2]
  rw [vesselIterate_commutes V1.step qStep V1.proj hSt1 k (V1.encode x)]
  rw [vesselIterate_commutes V2.step qStep V2.proj hSt2 k (V2.encode x)]
  rw [hEnc1 x, hEnc2 x]

end Aquarius
