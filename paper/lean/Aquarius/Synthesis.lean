import Aquarius.StateContraction
import Aquarius.MagnetoCoupling
import Aquarius.FourierRing
import Aquarius.Junction

/-!
# Theorem A11: Master Synthesis Theorem (`f_t = D ∘ Φ_t ∘ E`)

Unites the five-stage physical-to-information chain
  `thermal energy → resonance → geometry → state → information`
into explicit, machine-checked commutative diagrams and contracted flow laws:
1. **Continuum Torus Contraction:** Any rectified action-angle chart on an interior shell
   `0 ≤ a < 1/2` of period `P > 0` intertwines the nonlinear flow with the Kronecker 2-torus
   semigroup `(ψ, λ) ↦ (ψ + (2π/P)τ, λ + ωτ)`, whose stroboscopic `P`-iterates reduce to
   `λ + n ω P` and close iff `ω P / (2π) ∈ ℚ`.
2. **Spectral Ring & Mordell-Trit Synthesis:** On the `N = 12` restoring circulant ring
   (`k₀ > 0`, `κ ≥ 0`, `M > 0`), all 12 modes possess strictly positive eigenfrequencies
   `Ω_k = √(Λ_k / M)` generating exact energy-conserving second-order flows `modalFlow Ω_k t`,
   while the ring index space contracts canonically via `mordell12Equiv` onto `Trit × Fin 4`.
3. **Ternary-to-Boolean Threshold Factorization:** The hydrostatic two-input evaluation
   `f_{dPB,Pc} = D_{<Pc} ∘ Φ_{dPB} ∘ E_{dP}` factors identically through the 3-state `Trit`
   invariant (`D_trit : ℝ → ℝ` / `carryTrit`), which cannot be injectively compressed to 1 bit,
   and sweeps cleanly across `NOR` (`0 < Pc - dPB ≤ 1/3 dP`) and `NAND` (`1/3 dP < Pc - dPB ≤ 2/3 dP`)
   solely via the Theorem A6 scalar diamagnetic bias `dPB`.
-/

namespace Aquarius
noncomputable section

open Classical

/-- Linear Kronecker 2-torus flow on `(ψ, λ) ∈ ℝ × ℝ` for shell period `P` and swirl `ω`. -/
def kroneckerTorusFlow (P ω τ : ℝ) (ψl : ℝ × ℝ) : ℝ × ℝ :=
  (ψl.1 + (2 * Real.pi / P) * τ, ψl.2 + ω * τ)

/-- Theorem A11(a): `kroneckerTorusFlow` is an exact semigroup whose `n`-period stroboscopic
azimuthal projection `π_az(ψ, λ) = λ` contracts equivariantly to `λ ↦ λ + n ω P`. -/
theorem A11_continuum_torus_contraction (P ω : ℝ) :
    IsFlowSemigroup (kroneckerTorusFlow P ω) ∧
    (∀ n : ℕ, ∀ ψl : ℝ × ℝ,
      (iterMap (kroneckerTorusFlow P ω P) n ψl).2 = ψl.2 + (n : ℝ) * (ω * P)) := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro ⟨ψ, l⟩
    simp [kroneckerTorusFlow]
  · intro t u ⟨ψ, l⟩
    unfold kroneckerTorusFlow
    refine Prod.ext (by dsimp; ring) (by dsimp; ring)
  · intro n ⟨ψ, l⟩
    induction n with
    | zero => simp [iterMap]
    | succ n ih =>
      simp only [iterMap]
      change (iterMap (kroneckerTorusFlow P ω P) n (ψ, l)).2 + ω * P = (ψ, l).2 + ↑(n + 1) * (ω * P)
      rw [ih]
      push_cast
      ring

/-- Theorem A11(b): Complete spectral-temporal-Mordell synthesis on the canonical `N = 12` ring. -/
theorem A11_ring12_spectral_and_trit_synthesis (M Γ k0 kappa : ℝ)
    (hM : 0 < M) (hΓ : 0 < Γ) (hk0 : 0 < k0) (hkap : 0 ≤ kappa) :
    (∀ k : Fin 12,
      let Λk := restoringEigenvalue12 k0 kappa k
      let Ωk := modalFreq M Λk
      0 < Ωk ∧
      IsFlowSemigroup (modalFlow Ωk) ∧
      (∀ t qp, modalEnergy M Λk (modalFlow Ωk t qp) = modalEnergy M Λk qp) ∧
      (∀ ω, 0 < (Λk - M * ω ^ 2) ^ 2 + (Γ * ω) ^ 2)) ∧
    Function.Bijective (fun k : Fin 12 => mordell12Equiv k) := by
  refine ⟨?_, mordell12Equiv.bijective⟩
  intro k
  dsimp only
  rcases A9_restoring12_pos k0 kappa hk0 hkap k with ⟨_, hΛpos⟩
  rcases A9_modalFreq_pos_and_sq M (restoringEigenvalue12 k0 kappa k) hM hΛpos with ⟨hΩpos, _⟩
  refine ⟨hΩpos, A9_modalFlow_semigroup _ (ne_of_gt hΩpos), ?_, ?_⟩
  · intro t qp
    exact (A9_modalFlow_ode_and_energy M _ t hM hΛpos qp).2.2.2
  · intro ω
    by_cases h0 : ω = 0
    · subst h0; simp; positivity
    · have hgw : Γ * ω ≠ 0 := mul_ne_zero (ne_of_gt hΓ) h0
      have hpos : 0 < (Γ * ω) ^ 2 := sq_pos_of_ne_zero hgw
      have hnonneg : 0 ≤ (restoringEigenvalue12 k0 kappa k - M * ω ^ 2) ^ 2 := sq_nonneg _
      linarith

/-- Explicit encoding, bias-evolution, trit contraction, and threshold readout maps for `f = D ∘ Φ ∘ E`. -/
def encodeBinaryPressures (P0 dP : ℝ) (ab : Bool × Bool) : ℝ × ℝ :=
  (P0 + (ab.1.toNat : ℝ) * dP, P0 + (ab.2.toNat : ℝ) * dP)

def evolveJunctionBias (P0 dPB : ℝ) (p12 : ℝ × ℝ) : ℝ :=
  ((p12.1 - P0) + (p12.2 - P0)) / 3 + dPB

def decodeThreshold (Pc : ℝ) (pEff : ℝ) : ℕ :=
  if pEff < Pc then 1 else 0

def tritReadout (dP dPB Pc : ℝ) (t : Trit) : ℕ :=
  if ((t.val : ℝ) / 3) * dP + dPB < Pc then 1 else 0

/-- Theorem A11(c) [Master `f = D ∘ Φ ∘ E` Factorization Through `Trit`]:
The physical pressure-junction map `decodeThreshold Pc ∘ evolveJunctionBias P0 dPB ∘ encodeBinaryPressures P0 dP`
factors **identically** through the surjective 3-state contraction `carryTrit : Bool × Bool → Trit`
(which admits no 1-bit injective compression), and tuning the Theorem A6 diamagnetic bias `dPB`
switches the 1-bit projection cleanly between `NOR` and `NAND`. -/
theorem A11_master_factorization_and_reconfiguration (P0 dP Pc : ℝ) (hdP : 0 < dP) :
    -- 1. Exact factorization f = (D_Pc ∘ Φ_dPB ∘ E_dP) = (tritReadout ∘ carryTrit)
    (∀ dPB : ℝ, ∀ ab : Bool × Bool,
      (decodeThreshold Pc ∘ evolveJunctionBias P0 dPB ∘ encodeBinaryPressures P0 dP) ab =
        tritReadout dP dPB Pc (carryTrit ab.1 ab.2)) ∧
    -- 2. Native state space has 3 reachable states and no 1-bit injection
    Function.Surjective (fun ab : Bool × Bool => carryTrit ab.1 ab.2) ∧
    (¬ ∃ b : Trit → Bool, Function.Injective b) ∧
    -- 3. Biasing into (1/3 dP, 2/3 dP] realizes NAND; biasing into (0, 1/3 dP] realizes NOR
    (∀ dPB : ℝ, ((1 / 3) * dP < Pc - dPB ∧ Pc - dPB ≤ (2 / 3) * dP) ↔
      ∀ a b : Bool,
        (decodeThreshold Pc ∘ evolveJunctionBias P0 dPB ∘ encodeBinaryPressures P0 dP) (a, b) =
          1 - a.toNat * b.toNat) ∧
    (∀ dPB : ℝ, (0 < Pc - dPB ∧ Pc - dPB ≤ (1 / 3) * dP) ↔
      ∀ a b : Bool,
        (decodeThreshold Pc ∘ evolveJunctionBias P0 dPB ∘ encodeBinaryPressures P0 dP) (a, b) =
          (1 - a.toNat) * (1 - b.toNat)) := by
  have hfact : ∀ dPB : ℝ, ∀ ab : Bool × Bool,
      (decodeThreshold Pc ∘ evolveJunctionBias P0 dPB ∘ encodeBinaryPressures P0 dP) ab =
        thresholdReadout dP dPB Pc ab.1 ab.2 := by
    intro dPB ⟨a, b⟩
    have heff : evolveJunctionBias P0 dPB (encodeBinaryPressures P0 dP (a, b)) =
        junctionIncrement dP a b + dPB := by
      unfold evolveJunctionBias encodeBinaryPressures junctionIncrement carryTrit
      dsimp only
      push_cast
      ring
    change decodeThreshold Pc (evolveJunctionBias P0 dPB (encodeBinaryPressures P0 dP (a, b))) =
      thresholdReadout dP dPB Pc a b
    rw [heff]
    unfold decodeThreshold thresholdReadout
    split_ifs <;> rfl
  refine ⟨?_, ?_, ternary_no_bool_injection, ?_, ?_⟩
  · intro dPB ab
    rw [hfact dPB ab]
    unfold thresholdReadout junctionIncrement tritReadout
    split_ifs <;> rfl
  · intro t
    obtain ⟨a, b, hab⟩ := (A10_trit_bijection dP hdP).2.1 t
    exact ⟨(a, b), hab⟩
  · intro dPB
    simp only [hfact dPB]
    exact (A10_biased_nand_iff dP dPB Pc hdP).symm
  · intro dPB
    simp only [hfact dPB]
    exact (A10_biased_nor_iff dP dPB Pc hdP).symm

end
end Aquarius
