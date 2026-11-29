import Aquarius.EulerClosure
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.LocalExtr.Rolle

/-!
# Theorems A5, A6, A7, A8: Azimuthal Tori, Thermo-Magnetic Curl Gate, and Lorentz vs. Centrifugal Dynamics
-/

namespace Aquarius
noncomputable section

def swirlX (ω X Y w : ℝ) : ℝ := X * w + ω * Y
def swirlY (ω X Y w : ℝ) : ℝ := Y * w - ω * X
def swirlZ (X Y w : ℝ) : ℝ := 1 - 2 * (X ^ 2 + Y ^ 2) - w ^ 2

theorem A5_swirl_divergence_zero (ω X Y w : ℝ) :
    deriv (fun t => swirlX ω t Y w) X +
    deriv (fun t => swirlY ω X t w) Y +
    deriv (fun t => swirlZ X Y t) w = 0 := by
  have hx : HasDerivAt (fun t => swirlX ω t Y w) w X := by
    have h : (fun t => swirlX ω t Y w) = (fun t => t * w + ω * Y) := by funext t; unfold swirlX; ring
    rw [h]
    convert ((hasDerivAt_id X).mul_const w).add (hasDerivAt_const X (ω * Y)) using 1 <;>
      first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)
  have hy : HasDerivAt (fun t => swirlY ω X t w) w Y := by
    have h : (fun t => swirlY ω X t w) = (fun t => t * w - ω * X) := by funext t; unfold swirlY; ring
    rw [h]
    convert ((hasDerivAt_id Y).mul_const w).sub (hasDerivAt_const Y (ω * X)) using 1 <;>
      first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)
  have hz : HasDerivAt (fun t => swirlZ X Y t) (-2 * w) w := by
    have h : (fun t => swirlZ X Y t) = (fun t => (1 - 2 * (X ^ 2 + Y ^ 2)) - t ^ 2) := by
      funext t; unfold swirlZ; ring
    rw [h]
    convert (hasDerivAt_const w (1 - 2 * (X ^ 2 + Y ^ 2))).sub ((hasDerivAt_id w).pow 2) using 1 <;>
      first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)
  rw [hx.deriv, hy.deriv, hz.deriv]
  ring

theorem A5_swirl_boundary_and_psi (ω X Y w : ℝ) :
    2 * X * swirlX ω X Y w + 2 * Y * swirlY ω X Y w + 2 * w * swirlZ X Y w =
      2 * w * (1 - (X ^ 2 + Y ^ 2 + w ^ 2)) ∧
    2 * X * (1 - 2 * (X ^ 2 + Y ^ 2) - w ^ 2) * swirlX ω X Y w +
    2 * Y * (1 - 2 * (X ^ 2 + Y ^ 2) - w ^ 2) * swirlY ω X Y w -
    2 * w * (X ^ 2 + Y ^ 2) * swirlZ X Y w = 0 := by
  unfold swirlX swirlY swirlZ
  constructor <;> ring

theorem A5_spiral_slope_mirror_odd (r w ω : ℝ) (hr : r ≠ 0) :
    ((r * w) / r) / ω = w / ω ∧ ((r * (-w)) / r) / ω = -(w / ω) := by
  constructor <;> (field_simp [hr]; try ring)

theorem A5_return_closure_iff (ω P : ℝ) :
    (∃ m : ℕ, 0 < m ∧ ∃ k : ℤ, (m : ℝ) * (ω * P) = (k : ℝ) * (2 * Real.pi)) ↔
    ∃ q : ℚ, ω * P / (2 * Real.pi) = (q : ℝ) := by
  have h2pi : (2 : ℝ) * Real.pi ≠ 0 := mul_ne_zero two_ne_zero Real.pi_ne_zero
  constructor
  · rintro ⟨m, hm, k, hmk⟩
    have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (ne_of_gt hm)
    refine ⟨(k : ℚ) / (m : ℚ), ?_⟩
    push_cast
    field_simp [h2pi, hm0]
    linarith
  · rintro ⟨q, hq⟩
    refine ⟨q.den, q.pos, q.num, ?_⟩
    have hden0 : (q.den : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (ne_of_gt q.pos)
    rw [Rat.cast_def] at hq
    field_simp [h2pi, hden0] at hq
    linarith

theorem A6_kelvin_curl_zero_of_const_chi (chi mu0 : ℝ)
    (φx φy φz : Point3 → ℝ) (x y z : ℝ)
    (φxy φyx φxz φzx φyz φzy : ℝ)
    (hxy : HasDerivAt (fun t => φx (x, t, z)) φxy y)
    (hyx : HasDerivAt (fun t => φy (t, y, z)) φyx x)
    (hxz : HasDerivAt (fun t => φx (x, y, t)) φxz z)
    (hzx : HasDerivAt (fun t => φz (t, y, z)) φzx x)
    (hyz : HasDerivAt (fun t => φy (x, y, t)) φyz z)
    (hzy : HasDerivAt (fun t => φz (x, t, z)) φzy y)
    (hcomm_xy : φxy = φyx) (hcomm_xz : φxz = φzx) (hcomm_yz : φyz = φzy) :
    let c := chi / (2 * mu0)
    deriv (fun t => c * φz (x, t, z)) y - deriv (fun t => c * φy (x, y, t)) z = 0 ∧
    deriv (fun t => c * φx (x, y, t)) z - deriv (fun t => c * φz (t, y, z)) x = 0 ∧
    deriv (fun t => c * φy (t, y, z)) x - deriv (fun t => c * φx (x, t, z)) y = 0 := by
  intro c
  rw [(hzy.const_mul c).deriv, (hyz.const_mul c).deriv,
      (hxz.const_mul c).deriv, (hzx.const_mul c).deriv,
      (hyx.const_mul c).deriv, (hxy.const_mul c).deriv,
      hcomm_xy, hcomm_xz, hcomm_yz]
  refine ⟨by ring, by ring, by ring⟩

theorem A7_kelvin_cross_gradient (mu0 : ℝ)
    (χ φx φy φz : Point3 → ℝ) (x y z : ℝ)
    (χx χy χz φxy φyx φxz φzx φyz φzy : ℝ)
    (hχx : HasDerivAt (fun t => χ (t, y, z)) χx x)
    (hχy : HasDerivAt (fun t => χ (x, t, z)) χy y)
    (hχz : HasDerivAt (fun t => χ (x, y, t)) χz z)
    (hxy : HasDerivAt (fun t => φx (x, t, z)) φxy y)
    (hyx : HasDerivAt (fun t => φy (t, y, z)) φyx x)
    (hxz : HasDerivAt (fun t => φx (x, y, t)) φxz z)
    (hzx : HasDerivAt (fun t => φz (t, y, z)) φzx x)
    (hyz : HasDerivAt (fun t => φy (x, y, t)) φyz z)
    (hzy : HasDerivAt (fun t => φz (x, t, z)) φzy y)
    (hcomm_xy : φxy = φyx) (hcomm_xz : φxz = φzx) (hcomm_yz : φyz = φzy) :
    let k := 1 / (2 * mu0)
    deriv (fun t => k * χ (x, t, z) * φz (x, t, z)) y -
      deriv (fun t => k * χ (x, y, t) * φy (x, y, t)) z =
      k * (χy * φz (x, y, z) - χz * φy (x, y, z)) ∧
    deriv (fun t => k * χ (x, y, t) * φx (x, y, t)) z -
      deriv (fun t => k * χ (t, y, z) * φz (t, y, z)) x =
      k * (χz * φx (x, y, z) - χx * φz (x, y, z)) ∧
    deriv (fun t => k * χ (t, y, z) * φy (t, y, z)) x -
      deriv (fun t => k * χ (x, t, z) * φx (x, t, z)) y =
      k * (χx * φy (x, y, z) - χy * φx (x, y, z)) := by
  intro k
  have p_zy : deriv (fun t => k * χ (x, t, z) * φz (x, t, z)) y =
      k * χy * φz (x, y, z) + k * χ (x, y, z) * φzy := by
    convert ((hχy.const_mul k).mul hzy).deriv using 2 <;> (try (funext t; rfl))
  have p_yz : deriv (fun t => k * χ (x, y, t) * φy (x, y, t)) z =
      k * χz * φy (x, y, z) + k * χ (x, y, z) * φyz := by
    convert ((hχz.const_mul k).mul hyz).deriv using 2 <;> (try (funext t; rfl))
  have p_xz : deriv (fun t => k * χ (x, y, t) * φx (x, y, t)) z =
      k * χz * φx (x, y, z) + k * χ (x, y, z) * φxz := by
    convert ((hχz.const_mul k).mul hxz).deriv using 2 <;> (try (funext t; rfl))
  have p_zx : deriv (fun t => k * χ (t, y, z) * φz (t, y, z)) x =
      k * χx * φz (x, y, z) + k * χ (x, y, z) * φzx := by
    convert ((hχx.const_mul k).mul hzx).deriv using 2 <;> (try (funext t; rfl))
  have p_yx : deriv (fun t => k * χ (t, y, z) * φy (t, y, z)) x =
      k * χx * φy (x, y, z) + k * χ (x, y, z) * φyx := by
    convert ((hχx.const_mul k).mul hyx).deriv using 2 <;> (try (funext t; rfl))
  have p_xy : deriv (fun t => k * χ (x, t, z) * φx (x, t, z)) y =
      k * χy * φx (x, y, z) + k * χ (x, y, z) * φxy := by
    convert ((hχy.const_mul k).mul hxy).deriv using 2 <;> (try (funext t; rfl))
  rw [p_zy, p_yz, p_xz, p_zx, p_yx, p_xy, hcomm_xy, hcomm_xz, hcomm_yz]
  refine ⟨by ring, by ring, by ring⟩

theorem A7_axisymmetric_azimuthal_curl (mu0 R x y : ℝ) (hmu : mu0 ≠ 0) (hR : R ≠ 0)
    (dχ_u dχ_z dφ_u dφ_z : ℝ) :
    let χx := (2 * x / R ^ 2) * dχ_u
    let χy := (2 * y / R ^ 2) * dχ_u
    let χz := dχ_z
    let φx := (2 * x / R ^ 2) * dφ_u
    let φy := (2 * y / R ^ 2) * dφ_u
    let φz := dφ_z
    let k := 1 / (2 * mu0)
    let amp := (1 / (mu0 * R ^ 2)) * (dχ_z * dφ_u - dχ_u * dφ_z)
    k * (χy * φz - χz * φy) = amp * (-y) ∧
    k * (χz * φx - χx * φz) = amp * x ∧
    k * (χx * φy - χy * φx) = 0 := by
  intro χx χy χz φx φy φz k amp
  dsimp only [χx, χy, χz, φx, φy, φz, k, amp]
  refine ⟨?_, ?_, ?_⟩ <;> (field_simp [hmu, hR]; try ring)

theorem A7_thermal_affinity_and_carnot (Δh Δc Th Tc : ℝ) (n : ℤ)
    (hΔh : 0 < Δh) (hTh : 0 < Th) (hTc : 0 < Tc) :
    ((n : ℝ) * Δh = (n : ℝ) * Δc + (n : ℝ) * (Δh - Δc)) ∧
    ((0 < Δc / Tc - Δh / Th) ↔ (0 < Δc * Th - Δh * Tc)) ∧
    (0 < Δc / Tc - Δh / Th → (Δh - Δc) / Δh < 1 - Tc / Th) := by
  have hTh0 : Th ≠ 0 := ne_of_gt hTh
  have hTc0 : Tc ≠ 0 := ne_of_gt hTc
  have hΔh0 : Δh ≠ 0 := ne_of_gt hΔh
  have hprod : 0 < Tc * Th := mul_pos hTc hTh
  refine ⟨by ring, ?_, ?_⟩
  · have heq : Δc / Tc - Δh / Th = (Δc * Th - Δh * Tc) / (Tc * Th) := by
      field_simp [hTc0, hTh0]
    rw [heq, div_pos_iff_of_pos_right hprod]
  · intro haff
    have hcross : 0 < Δc * Th - Δh * Tc := by
      have heq : Δc / Tc - Δh / Th = (Δc * Th - Δh * Tc) / (Tc * Th) := by
        field_simp [hTc0, hTh0]
      rw [heq, div_pos_iff_of_pos_right hprod] at haff
      exact haff
    have hdiff : (1 - Tc / Th) - (Δh - Δc) / Δh = (Δc * Th - Δh * Tc) / (Δh * Th) := by
      field_simp [hTh0, hΔh0]
      ring
    have hden : 0 < Δh * Th := mul_pos hΔh hTh
    have hpos : 0 < (Δc * Th - Δh * Tc) / (Δh * Th) := div_pos hcross hden
    linarith

def lorentzForce (B0 je x y : ℝ) : Point3 := (B0 * je * y, -B0 * je * x, 0)

theorem A8_lorentz_kinematic_orthogonality (R H B0 je x y z : ℝ) :
    (2 * x / R ^ 2) * (lorentzForce B0 je x y).1 +
      (2 * y / R ^ 2) * (lorentzForce B0 je x y).2.1 +
      (2 * z / H ^ 2) * (lorentzForce B0 je x y).2.2 = 0 ∧
    (2 * x / R ^ 2) * (1 - 2 * uCoord R x y - (wCoord H z) ^ 2) * (lorentzForce B0 je x y).1 +
      (2 * y / R ^ 2) * (1 - 2 * uCoord R x y - (wCoord H z) ^ 2) * (lorentzForce B0 je x y).2.1 -
      (2 * z / H ^ 2) * uCoord R x y * (lorentzForce B0 je x y).2.2 = 0 := by
  unfold lorentzForce
  constructor <;> ring

theorem A8_lorentz_divergence_zero (R B0 x y : ℝ) (je : ℝ → ℝ) (je' : ℝ)
    (hje : HasDerivAt je je' (uCoord R x y)) :
    deriv (fun t => B0 * je (uCoord R t y) * y) x +
    deriv (fun t => -B0 * je (uCoord R x t) * x) y = 0 := by
  have hux : HasDerivAt (fun t => uCoord R t y) (2 * x / R ^ 2) x := by
    have hfn : (fun t => uCoord R t y) = (fun t => (1 / R ^ 2) * t ^ 2 + y ^ 2 / R ^ 2) := by
      funext t; unfold uCoord; ring
    rw [hfn]
    convert (((hasDerivAt_id x).pow 2).const_mul (1 / R ^ 2)).add (hasDerivAt_const x (y ^ 2 / R ^ 2)) using 1 <;>
      first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)
  have huy : HasDerivAt (fun t => uCoord R x t) (2 * y / R ^ 2) y := by
    have hfn : (fun t => uCoord R x t) = (fun t => x ^ 2 / R ^ 2 + (1 / R ^ 2) * t ^ 2) := by
      funext t; unfold uCoord; ring
    rw [hfn]
    convert (hasDerivAt_const y (x ^ 2 / R ^ 2)).add (((hasDerivAt_id y).pow 2).const_mul (1 / R ^ 2)) using 1 <;>
      first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)
  have hfx : HasDerivAt (fun t => B0 * je (uCoord R t y) * y)
      (B0 * (je' * (2 * x / R ^ 2)) * y) x := by
    have h1 := ((hje.comp x hux).const_mul B0).mul_const y
    simpa [Function.comp, mul_assoc] using h1
  have hfy : HasDerivAt (fun t => -B0 * je (uCoord R x t) * x)
      (-B0 * (je' * (2 * y / R ^ 2)) * x) y := by
    have h1 := ((hje.comp y huy).const_mul (-B0)).mul_const x
    simpa [Function.comp, mul_assoc] using h1
  rw [hfx.deriv, hfy.deriv]
  ring

theorem A8_lorentz_mirror_parity (B0 x y z : ℝ) (je : ℝ → ℝ) :
    (je (-z) = je z → lorentzForce B0 (je (-z)) x y = lorentzForce B0 (je z) x y) ∧
    (je (-z) = -je z →
      lorentzForce B0 (je (-z)) x y =
        (-(lorentzForce B0 (je z) x y).1, -(lorentzForce B0 (je z) x y).2.1, 0)) := by
  constructor
  · intro he; rw [he]
  · intro ho; rw [ho]; unfold lorentzForce
    refine Prod.ext (by dsimp; ring) (Prod.ext (by dsimp; ring) rfl)

theorem A8_centrifugal_curl (R x y z : ℝ)
    (S : ℝ → ℝ → ℝ) (Su Sz : ℝ)
    (hSu : HasDerivAt (fun u => S u z) Su (uCoord R x y))
    (hSz : HasDerivAt (fun w => S (uCoord R x y) w) Sz z) :
    let ax := fun (tx ty tz : ℝ) => -S (uCoord R tx ty) tz * tx
    let ay := fun (tx ty tz : ℝ) => -S (uCoord R tx ty) tz * ty
    (0 - deriv (fun tz => ay x y tz) z = -Sz * (-y)) ∧
    (deriv (fun tz => ax x y tz) z - 0 = -Sz * x) ∧
    (deriv (fun tx => ay tx y z) x - deriv (fun ty => ax x ty z) y = 0) := by
  intro ax ay
  have hux : HasDerivAt (fun tx => uCoord R tx y) (2 * x / R ^ 2) x := by
    have hfn : (fun tx => uCoord R tx y) = (fun tx => (1 / R ^ 2) * tx ^ 2 + y ^ 2 / R ^ 2) := by
      funext tx; unfold uCoord; ring
    rw [hfn]
    convert (((hasDerivAt_id x).pow 2).const_mul (1 / R ^ 2)).add (hasDerivAt_const x (y ^ 2 / R ^ 2)) using 1 <;>
      first | rfl | (funext tx; simp [id]; ring) | (simp [id]; ring)
  have huy : HasDerivAt (fun ty => uCoord R x ty) (2 * y / R ^ 2) y := by
    have hfn : (fun ty => uCoord R x ty) = (fun ty => x ^ 2 / R ^ 2 + (1 / R ^ 2) * ty ^ 2) := by
      funext ty; unfold uCoord; ring
    rw [hfn]
    convert (hasDerivAt_const y (x ^ 2 / R ^ 2)).add (((hasDerivAt_id y).pow 2).const_mul (1 / R ^ 2)) using 1 <;>
      first | rfl | (funext ty; simp [id]; ring) | (simp [id]; ring)
  have hay_z : HasDerivAt (fun tz => ay x y tz) (-Sz * y) z := by
    dsimp [ay]
    exact (hSz.neg).mul_const y
  have hax_z : HasDerivAt (fun tz => ax x y tz) (-Sz * x) z := by
    dsimp [ax]
    exact (hSz.neg).mul_const x
  have hay_x : HasDerivAt (fun tx => ay tx y z) (-(Su * (2 * x / R ^ 2)) * y) x := by
    dsimp [ay]
    simpa [Function.comp] using ((hSu.comp x hux).neg).mul_const y
  have hax_y : HasDerivAt (fun ty => ax x ty z) (-(Su * (2 * y / R ^ 2)) * x) y := by
    dsimp [ax]
    simpa [Function.comp] using ((hSu.comp y huy).neg).mul_const x
  rw [hay_z.deriv, hax_z.deriv, hay_x.deriv, hax_y.deriv]
  refine ⟨by ring, by ring, by ring⟩

theorem A8_centrifugal_curl_zero_iff (x y Sz : ℝ) (hxy : x ≠ 0 ∨ y ≠ 0) :
    (-Sz * (-y) = 0 ∧ -Sz * x = 0) ↔ Sz = 0 := by
  constructor
  · rintro ⟨h1, h2⟩
    rcases hxy with hx | hy
    · have : Sz * x = 0 := by linarith
      exact (mul_eq_zero.mp this).resolve_right hx
    · have : Sz * y = 0 := by linarith
      exact (mul_eq_zero.mp this).resolve_right hy
  · intro h0; subst h0; simp

theorem A8_mirror_odd_spin_nonconservative (Ωs : ℝ → ℝ) (z₁ : ℝ)
    (hz₁ : 0 < z₁)
    (hodd : ∀ z, Ωs (-z) = -Ωs z)
    (hnz : Ωs z₁ ≠ 0)
    (hdiff : DifferentiableOn ℝ (fun z => (Ωs z) ^ 2) (Set.Icc 0 z₁)) :
    ∃ ξ ∈ Set.Ioo 0 z₁, deriv (fun z => (Ωs z) ^ 2) ξ ≠ 0 := by
  have h0 : Ωs 0 = 0 := by
    have h := hodd 0
    simp at h
    linarith
  let f : ℝ → ℝ := fun z => (Ωs z) ^ 2
  let s : ℝ := (Ωs z₁) ^ 2 / z₁
  let g : ℝ → ℝ := fun z => f z - s * z
  have hz₁0 : z₁ ≠ 0 := ne_of_gt hz₁
  have hgc : ContinuousOn g (Set.Icc 0 z₁) :=
    hdiff.continuousOn.sub (continuousOn_const.mul continuousOn_id)
  have hg01 : g 0 = g z₁ := by
    dsimp [g, f, s]
    rw [h0]
    field_simp [hz₁0]
    ring
  have hg' : ∀ ξ ∈ Set.Ioo 0 z₁, HasDerivAt g (deriv f ξ - s) ξ := by
    intro ξ hξ
    have hdf : HasDerivAt f (deriv f ξ) ξ :=
      ((hdiff.mono Set.Ioo_subset_Icc_self).differentiableAt (isOpen_Ioo.mem_nhds hξ)).hasDerivAt
    have hlin : HasDerivAt (fun z : ℝ => s * z) s ξ := by
      simpa only [id_eq, mul_one] using (hasDerivAt_id ξ).const_mul s
    convert hdf.sub hlin using 1 <;> (try (funext z; rfl))
  obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_zero hz₁ hgc hg01 hg'
  refine ⟨ξ, hξ, ?_⟩
  have hderiv : deriv f ξ = s := by linarith
  have hs_pos : 0 < s := div_pos (sq_pos_of_ne_zero hnz) hz₁
  rw [show (fun z => (Ωs z) ^ 2) = f from rfl, hderiv]
  exact ne_of_gt hs_pos

end
end Aquarius
