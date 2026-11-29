import Aquarius.StateContraction
import Aquarius.TernaryAlgebra
import Aquarius.Channels

/-!
# Theorem A18: The Crystalline Shadow Seam and Cross-Medium Isomorphism

Unites monocrystalline sapphire (`α-Al₂O₃`, trigonal class `3̄m`) shadow holography with the
boolean/LUT-6 circuit, GPU multi-channel particle-state, and closed-circulation liquid/acoustic
waveguide realizations under one universal quotient spine (`f_t = D ∘ Φ_t ∘ E` and
`Ψ = ∂Λ/∂t ⟶ ∇E = δφ_s`):

1. **Topological Shadow Seam (`∇E = δφ_s ⟹ I = 0`):** Coherent superposition across a boundary
   phase step `δφ` obeys `‖seamField U₀ φ δφ‖² = ‖U₀‖² cos²(δφ / 2)`, giving full bright
   transmission `‖U₀‖²` at `δφ = 0` and exact zero-intensity shadow extinction at `δφ = π`
   (triggered when the photoelastic energy step satisfies `ΔE = λ / (2 L_opt κ)`). Under any
   symmetric diffraction kernel `K(neg i) = K i`, an antisymmetric `π`-seam field `u(neg i) = -u i`
   vanishes identically on the seam axis at every propagation depth `z`.
2. **Sapphire `3̄m` Vortex Filaments & Birefringent Dual Seams:** Along the threefold `c`-axis
   (`Trit = Fin 3`), discrete vortex charges `m ∈ {1, 2}` vanish identically on axis while `m = 3`
   transmits `U₀`; around the 12-sector basal ring (`Fin 12 ≃ Trit × Fin 4`), every nonzero charge
   `1 ≤ m < 12` forms a dark vortex core; and sapphire's orthogonal ordinary/extraordinary
   polarizations (`n_o`, `n_e`) switch two independent shadow layers whose intensities add without
   cross-talk.
3. **Cross-Medium Conjugacy & Universal Transfer:** Any two physical or computational form factors
   intertwining the same retained quotient spine `(Q, E_Q, Φ_Q, D_Q)` have identical input-output
   maps at every continuous horizon `t` and every discrete cascade depth `k`, and any further
   quotient compression `Q → Q'` transfers across all form factors simultaneously.
-/

namespace Aquarius

open scoped BigOperators

/-! ## 1. Coherent Phase-Step Shadow Seam & Depth-Invariant Extinction -/

/-- Paraxial midpoint complex amplitude across a two-sided phase seam of step `δφ`. -/
noncomputable def seamField (U₀ : ℂ) (φ δφ : ℝ) : ℂ :=
  (U₀ / 2) * (Complex.exp ((φ : ℂ) * Complex.I) + Complex.exp (((φ + δφ : ℝ) : ℂ) * Complex.I))

/-- Unswitched boundary (`δφ = 0`) transmits full bright illumination `U₀ exp(i φ)` of intensity `‖U₀‖²`. -/
theorem A18_seam_bright (U₀ : ℂ) (φ : ℝ) :
    seamField U₀ φ 0 = U₀ * Complex.exp ((φ : ℂ) * Complex.I) ∧
      ‖seamField U₀ φ 0‖ ^ 2 = ‖U₀‖ ^ 2 := by
  have hfield : seamField U₀ φ 0 = U₀ * Complex.exp ((φ : ℂ) * Complex.I) := by
    unfold seamField
    simp only [add_zero]
    ring
  refine ⟨hfield, ?_⟩
  rw [hfield, norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one]

/-- A `π` phase step (`δφ = π`) produces exact destructive cancellation `seamField = 0` (black shadow line). -/
theorem A18_pi_seam_shadow (U₀ : ℂ) (φ : ℝ) :
    seamField U₀ φ Real.pi = 0 ∧ ‖seamField U₀ φ Real.pi‖ ^ 2 = 0 := by
  have hfield : seamField U₀ φ Real.pi = 0 := by
    unfold seamField
    have hexp : Complex.exp (((φ + Real.pi : ℝ) : ℂ) * Complex.I) =
        -Complex.exp ((φ : ℂ) * Complex.I) := by
      rw [Complex.ofReal_add, add_mul, Complex.exp_add, Complex.exp_pi_mul_I]
      ring
    rw [hexp]
    ring
  refine ⟨hfield, ?_⟩
  simp [hfield]

/-- Exact cosine-squared shadow intensity law `‖seamField U₀ φ δφ‖² = ‖U₀‖² cos²(δφ / 2)`. -/
theorem A18_seam_contrast_law (U₀ : ℂ) (φ δφ : ℝ) :
    ‖seamField U₀ φ δφ‖ ^ 2 = ‖U₀‖ ^ 2 * Real.cos (δφ / 2) ^ 2 := by
  unfold seamField
  have hsplit :
      Complex.exp ((φ : ℂ) * Complex.I) + Complex.exp (((φ + δφ : ℝ) : ℂ) * Complex.I) =
        Complex.exp (((φ + δφ / 2 : ℝ) : ℂ) * Complex.I) * (2 * (Real.cos (δφ / 2) : ℂ)) := by
    have hcos : (2 : ℂ) * (Real.cos (δφ / 2) : ℂ) =
        Complex.exp (((δφ / 2 : ℝ) : ℂ) * Complex.I) +
          Complex.exp (((-(δφ / 2) : ℝ) : ℂ) * Complex.I) := by
      rw [Complex.ofReal_cos, Complex.cos]
      push_cast
      ring
    rw [hcos, mul_add, ← Complex.exp_add, ← Complex.exp_add]
    have h1 : ((φ + δφ / 2 : ℝ) : ℂ) * Complex.I + ((δφ / 2 : ℝ) : ℂ) * Complex.I =
        ((φ + δφ : ℝ) : ℂ) * Complex.I := by push_cast; ring
    have h2 : ((φ + δφ / 2 : ℝ) : ℂ) * Complex.I + ((-(δφ / 2) : ℝ) : ℂ) * Complex.I =
        (φ : ℂ) * Complex.I := by push_cast; ring
    rw [h1, h2, add_comm]
  have hrew :
      (U₀ / 2) * (Complex.exp ((φ : ℂ) * Complex.I) + Complex.exp (((φ + δφ : ℝ) : ℂ) * Complex.I)) =
        U₀ * Complex.exp (((φ + δφ / 2 : ℝ) : ℂ) * Complex.I) * (Real.cos (δφ / 2) : ℂ) := by
    rw [hsplit]
    ring
  rw [hrew, norm_mul, norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one, Complex.norm_real,
      Real.norm_eq_abs, mul_pow, sq_abs]

/-- `∇E = δφ_s` shadow threshold: when the internal energy/pressure step satisfies
`ΔE = λ / (2 L_opt κ)`, `photoelasticPhase` equals `π` and extinguishes the seam to zero. -/
theorem A18_energy_gradient_shadow (U₀ : ℂ) (φ lam Lopt κ ΔE : ℝ)
    (hlam : lam ≠ 0) (hL : Lopt ≠ 0) (hκ : κ ≠ 0)
    (hE : ΔE = lam / (2 * Lopt * κ)) :
    photoelasticPhase lam Lopt κ ΔE = Real.pi ∧
      seamField U₀ φ (photoelasticPhase lam Lopt κ ΔE) = 0 := by
  have hph : photoelasticPhase lam Lopt κ ΔE = Real.pi := by
    unfold photoelasticPhase
    rw [hE]
    field_simp [hlam, hL, hκ]
  refine ⟨hph, ?_⟩
  rw [hph]
  exact (A18_pi_seam_shadow U₀ φ).1

/-- Depth-invariant 3D shadow locus: under any symmetric propagation kernel `K(neg i) = K i`
(such as Fresnel diffraction at arbitrary propagation distance `z`), an antisymmetric `π`-seam
field `u(neg i) = -u i` evaluates to exact zero on the seam axis. -/
theorem A18_antisym_dark_all_z {ι : Type*} (s : Finset ι) (K u : ι → ℂ) (neg : ι → ι)
    (hinv : ∀ i ∈ s, neg (neg i) = i) (hmem : ∀ i ∈ s, neg i ∈ s)
    (hK : ∀ i ∈ s, K (neg i) = K i) (hu : ∀ i ∈ s, u (neg i) = -u i) :
    ∑ i ∈ s, K i * u i = 0 := by
  have hsum : ∑ i ∈ s, K (neg i) * u (neg i) = ∑ i ∈ s, K i * u i := by
    refine Finset.sum_bij (fun i _ => neg i) ?_ ?_ ?_ ?_
    · intro i hi; exact hmem i hi
    · intro i₁ hi₁ i₂ hi₂ heq
      have := congrArg neg heq
      rwa [hinv i₁ hi₁, hinv i₂ hi₂] at this
    · intro j hj
      exact ⟨neg j, hmem j hj, hinv j hj⟩
    · intro i _; rfl
  have hneg : ∑ i ∈ s, K (neg i) * u (neg i) = -(∑ i ∈ s, K i * u i) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl ?_
    intro i hi
    rw [hK i hi, hu i hi, mul_neg]
  have htwo : (2 : ℂ) * (∑ i ∈ s, K i * u i) = 0 := by
    linear_combination hsum.symm.trans hneg
  exact (mul_eq_zero.mp htwo).resolve_left (by norm_num)

/-! ## 2. Sapphire `3̄m` Vortex Filaments & Birefringent Dual Channels -/

/-- Axial complex field of an `N`-sector optical vortex with winding charge `m`. -/
noncomputable def vortexCore (N : ℕ) (ζ U₀ : ℂ) (m : ℕ) : ℂ :=
  (U₀ / (N : ℂ)) * ∑ k : Fin N, (ζ ^ m) ^ k.val

private lemma geom_sum_fin_eq_zero {N : ℕ} {w : ℂ} (hwN : w ^ N = 1) (hw1 : w ≠ 1) :
    ∑ k : Fin N, w ^ k.val = 0 := by
  rw [Fin.sum_univ_eq_sum_range (fun k => w ^ k)]
  have hsub : w - 1 ≠ 0 := sub_ne_zero.mpr hw1
  have hmul : (∑ k ∈ Finset.range N, w ^ k) * (w - 1) = 0 := by
    rw [geom_sum_mul, hwN, sub_self]
  exact (mul_eq_zero.mp hmul).resolve_right hsub

/-- Zero-winding (`m = N`) transmits full bright axial amplitude `U₀`. -/
theorem A18_vortex_bright (N : ℕ) (hN : N ≠ 0) (ζ : ℂ) (hζN : ζ ^ N = 1) (U₀ : ℂ) :
    vortexCore N ζ U₀ N = U₀ := by
  unfold vortexCore
  have hsum : ∑ k : Fin N, (ζ ^ N) ^ k.val = (N : ℂ) := by
    simp [hζN]
  rw [hsum]
  have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN
  field_simp [hNc]

/-- Along sapphire's threefold `c`-axis (`N = 3`), charges `m = 1` and `m = 2` produce exact dark
vortex cores (`0`), while `m = 3` (`0 mod 3`) transmits bright `U₀`. -/
theorem A18_trit_vortex_shadow (ζ₃ : ℂ) (hζ₃ : IsPrimitiveRoot ζ₃ 3) (U₀ : ℂ) :
    vortexCore 3 ζ₃ U₀ 1 = 0 ∧ vortexCore 3 ζ₃ U₀ 2 = 0 ∧ vortexCore 3 ζ₃ U₀ 3 = U₀ := by
  have hpow3 : ∀ m : ℕ, (ζ₃ ^ m) ^ 3 = 1 := by
    intro m
    rw [← pow_mul, mul_comm, pow_mul, hζ₃.pow_eq_one, one_pow]
  have h1 : ζ₃ ^ 1 ≠ 1 := by
    rw [pow_one]
    intro hc
    have := hζ₃.dvd_of_pow_eq_one 1 (by simpa using hc)
    omega
  have h2 : ζ₃ ^ 2 ≠ 1 := by
    intro hc
    have := hζ₃.dvd_of_pow_eq_one 2 hc
    omega
  refine ⟨?_, ?_, A18_vortex_bright 3 (by decide) ζ₃ hζ₃.pow_eq_one U₀⟩
  · unfold vortexCore
    rw [geom_sum_fin_eq_zero (hpow3 1) h1, mul_zero]
  · unfold vortexCore
    rw [geom_sum_fin_eq_zero (hpow3 2) h2, mul_zero]

/-- Around the 12-sector sapphire basal ring (`N = 12`), every nonzero topological charge
`1 ≤ m < 12` forms an exact zero-intensity dark vortex core. -/
theorem A18_vortex12_shadow (ζ₁₂ : ℂ) (hζ₁₂ : IsPrimitiveRoot ζ₁₂ 12) (U₀ : ℂ)
    (m : ℕ) (hm0 : 0 < m) (hm12 : m < 12) :
    vortexCore 12 ζ₁₂ U₀ m = 0 := by
  unfold vortexCore
  have hpow12 : (ζ₁₂ ^ m) ^ 12 = 1 := by
    rw [← pow_mul, mul_comm, pow_mul, hζ₁₂.pow_eq_one, one_pow]
  have hne1 : ζ₁₂ ^ m ≠ 1 := by
    intro hc
    have hdvd := hζ₁₂.dvd_of_pow_eq_one m hc
    have hle := Nat.le_of_dvd hm0 hdvd
    omega
  rw [geom_sum_fin_eq_zero hpow12 hne1, mul_zero]

/-- Total intensity of orthogonal ordinary (`o`) and extraordinary (`e`) polarizations in uniaxial sapphire. -/
noncomputable def birefringentIntensity (U₀o U₀e : ℂ) (φo φe δφo δφe : ℝ) : ℝ :=
  ‖seamField U₀o φo δφo‖ ^ 2 + ‖seamField U₀e φe δφe‖ ^ 2

/-- Uniaxial sapphire's `o` and `e` eigenpolarizations switch two independent shadow channels and
reach complete dark extinction (`0`) when both carry `π` phase steps. -/
theorem A18_birefringent_orthogonality (U₀o U₀e : ℂ) (φo φe : ℝ) :
    birefringentIntensity U₀o U₀e φo φe Real.pi 0 = ‖U₀e‖ ^ 2 ∧
      birefringentIntensity U₀o U₀e φo φe 0 Real.pi = ‖U₀o‖ ^ 2 ∧
      birefringentIntensity U₀o U₀e φo φe Real.pi Real.pi = 0 := by
  unfold birefringentIntensity
  rw [(A18_pi_seam_shadow U₀o φo).2, (A18_seam_bright U₀e φe).2,
      (A18_seam_bright U₀o φo).2, (A18_pi_seam_shadow U₀e φe).2]
  exact ⟨by ring, by ring, by ring⟩

/-- Composite discrete state of one sapphire ray combining the 12-sector basal ring,
`c`-axis `Trit` vortex charge, and `{o, e}` polarization channel (`72` topological states). -/
abbrev SapphireRayState := Fin 12 × Trit × Bool

/-- Exact decomposition of `SapphireRayState` via Mordell's `Fin 12 ≃ Trit × Fin 4` crystal split. -/
def sapphireCrystalEquiv : SapphireRayState ≃ (Trit × Fin 4) × Trit × Bool :=
  Equiv.prodCongr mordell12Equiv (Equiv.refl (Trit × Bool))

theorem A18_sapphire_ray_card : Fintype.card SapphireRayState = 72 := by
  decide

/-! ## 3. Universal Cross-Form-Factor Conjugacy Spine -/

/-- Canonical quotient computation spine `(Q, E_Q, Φ_Q, D_Q)` shared across physical and digital media. -/
structure QuotientSpine (X Q Y : Type*) where
  encodeQ : X → Q
  flowQ : ℝ → Q → Q
  decodeQ : Q → Y

/-- A concrete physical or digital form factor (LUT-6 silicon, GPU particle state, liquid waveguide,
or monocrystalline sapphire) implementing `spine : QuotientSpine X Q Y`. -/
structure FormFactor {X Q Y : Type*} (spine : QuotientSpine X Q Y) where
  State : Type*
  encode : X → State
  flow : ℝ → State → State
  decode : State → Y
  proj : State → Q
  encode_eq : ∀ x, proj (encode x) = spine.encodeQ x
  flow_eq : FlowEquivariant proj flow spine.flowQ
  decode_eq : ∀ s, decode s = spine.decodeQ (proj s)

/-- Every form factor evaluates to the exact quotient spine map at every horizon `t ∈ ℝ`. -/
theorem A18_form_factor_eval {X Q Y : Type*} {spine : QuotientSpine X Q Y}
    (F : FormFactor spine) (t : ℝ) :
    evalFlow F.encode F.flow F.decode t = evalFlow spine.encodeQ spine.flowQ spine.decodeQ t := by
  have h := A0_contracted_factorization F.encode F.flow F.decode F.proj spine.flowQ spine.decodeQ
    F.flow_eq F.decode_eq t
  have hcomp : F.proj ∘ F.encode = spine.encodeQ := funext F.encode_eq
  rwa [hcomp] at h

/-- Cross-medium transfer theorem: any two form factors `F₁` and `F₂` sharing `spine` produce
identical input-output maps at every time `t ∈ ℝ` and every discrete cascade depth `k ∈ ℕ`. -/
theorem A18_cross_medium_transfer {X Q Y : Type*} {spine : QuotientSpine X Q Y}
    (F₁ F₂ : FormFactor spine) (t : ℝ) (k : ℕ) (x : X) :
    evalFlow F₁.encode F₁.flow F₁.decode t x = evalFlow F₂.encode F₂.flow F₂.decode t x ∧
      F₁.decode (iterMap (F₁.flow t) k (F₁.encode x)) =
        F₂.decode (iterMap (F₂.flow t) k (F₂.encode x)) := by
  refine ⟨?_, ?_⟩
  · have h1 := congrFun (A18_form_factor_eval F₁ t) x
    have h2 := congrFun (A18_form_factor_eval F₂ t) x
    exact h1.trans h2.symm
  · have hi1 := A0_iter_contraction F₁.proj (F₁.flow t) (spine.flowQ t) (F₁.flow_eq t) k (F₁.encode x)
    have hi2 := A0_iter_contraction F₂.proj (F₂.flow t) (spine.flowQ t) (F₂.flow_eq t) k (F₂.encode x)
    rw [F₁.decode_eq, hi1, F₁.encode_eq, F₂.decode_eq, hi2, F₂.encode_eq]

/-- Universal compression lift: any quotient refinement `qMap : Q → Q'` of `spine` (such as an EPFL
circuit quotient collapse, multi-channel phase packing, or 3:2/3:1 septum schedule) induces a valid
form factor on the compressed spine `spine'` for every physical medium simultaneously. -/
def liftCompression {X Q Q' Y : Type*} (spine : QuotientSpine X Q Y)
    (spine' : QuotientSpine X Q' Y) (qMap : Q → Q')
    (he : ∀ x, qMap (spine.encodeQ x) = spine'.encodeQ x)
    (hf : FlowEquivariant qMap spine.flowQ spine'.flowQ)
    (hd : ∀ q, spine.decodeQ q = spine'.decodeQ (qMap q))
    (F : FormFactor spine) : FormFactor spine' where
  State := F.State
  encode := F.encode
  flow := F.flow
  decode := F.decode
  proj := fun s => qMap (F.proj s)
  encode_eq := fun x => by rw [F.encode_eq x, he x]
  flow_eq := fun t s => by dsimp only; rw [F.flow_eq t s, hf t (F.proj s)]
  decode_eq := fun s => by rw [F.decode_eq s, hd (F.proj s)]

theorem A18_compression_lifts_to_all_media {X Q Q' Y : Type*} (spine : QuotientSpine X Q Y)
    (spine' : QuotientSpine X Q' Y) (qMap : Q → Q')
    (he : ∀ x, qMap (spine.encodeQ x) = spine'.encodeQ x)
    (hf : FlowEquivariant qMap spine.flowQ spine'.flowQ)
    (hd : ∀ q, spine.decodeQ q = spine'.decodeQ (qMap q))
    (F : FormFactor spine) (t : ℝ) :
    evalFlow F.encode F.flow F.decode t = evalFlow spine'.encodeQ spine'.flowQ spine'.decodeQ t :=
  A18_form_factor_eval (liftCompression spine spine' qMap he hf hd F) t

end Aquarius
