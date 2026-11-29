import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Aquarius Basic Geometry & Two-Sheet Mirror Parity

Coordinates, ellipsoidal domain envelope, Stokes streamfunction, and the continuous
counterpart of the *Winding and Mirrored* (W5) mirror-even drive / mirror-odd torsion
decomposition across the equatorial plane `z = 0`.
-/

namespace Aquarius

/-- Three-dimensional Cartesian point `(x, y, z)`. -/
abbrev Point3 := ℝ × ℝ × ℝ

/-- Reflection across the equatorial plane `z = 0`. -/
def mirrorZ (p : Point3) : Point3 := (p.1, p.2.1, -p.2.2)

theorem mirrorZ_involutive (p : Point3) : mirrorZ (mirrorZ p) = p := by
  rcases p with ⟨x, y, z⟩
  simp [mirrorZ]

theorem mirrorZ_midplane (x y : ℝ) : mirrorZ (x, y, 0) = (x, y, 0) := by
  simp [mirrorZ]

/-- Normalized equal-area radial coordinate `u = (x² + y²) / R²`. -/
noncomputable def uCoord (R x y : ℝ) : ℝ := (x ^ 2 + y ^ 2) / R ^ 2

/-- Normalized axial coordinate `w = z / H`. -/
noncomputable def wCoord (H z : ℝ) : ℝ := z / H

/-- Dimensionless ellipsoidal boundary function `B(x,y,z) = u + w²`. -/
noncomputable def ellipsoidEnvelope (R H x y z : ℝ) : ℝ :=
  uCoord R x y + (wCoord H z) ^ 2

/-- Normalized Stokes streamfunction `Ψ(u, w) = u (1 - u - w²)`. -/
def streamPsi (u w : ℝ) : ℝ := u * (1 - u - w ^ 2)

/-- Three-dimensional streamfunction `Ψ(u(x,y), w(z))`. -/
noncomputable def streamPsi3 (R H x y z : ℝ) : ℝ :=
  streamPsi (uCoord R x y) (wCoord H z)

theorem envelope_mirrorZ (R H x y z : ℝ) :
    ellipsoidEnvelope R H x y (-z) = ellipsoidEnvelope R H x y z := by
  unfold ellipsoidEnvelope wCoord
  ring

theorem streamPsi3_mirrorZ (R H x y z : ℝ) :
    streamPsi3 R H x y (-z) = streamPsi3 R H x y z := by
  unfold streamPsi3 streamPsi wCoord
  ring

/-- Mirror-even component (the *drive* in *Winding and Mirrored*) of a scalar field on `ℝ³`. -/
noncomputable def mirrorEven (f : Point3 → ℝ) (p : Point3) : ℝ :=
  (f p + f (mirrorZ p)) / 2

/-- Mirror-odd component (the *torsion* in *Winding and Mirrored*) of a scalar field on `ℝ³`. -/
noncomputable def mirrorOdd (f : Point3 → ℝ) (p : Point3) : ℝ :=
  (f p - f (mirrorZ p)) / 2

theorem mirror_parity_decomp (f : Point3 → ℝ) (p : Point3) :
    f p = mirrorEven f p + mirrorOdd f p := by
  unfold mirrorEven mirrorOdd
  ring

theorem mirrorEven_symm (f : Point3 → ℝ) (p : Point3) :
    mirrorEven f (mirrorZ p) = mirrorEven f p := by
  unfold mirrorEven
  rw [mirrorZ_involutive]
  ring

theorem mirrorOdd_antisymm (f : Point3 → ℝ) (p : Point3) :
    mirrorOdd f (mirrorZ p) = -mirrorOdd f p := by
  unfold mirrorOdd
  rw [mirrorZ_involutive]
  ring

theorem mirrorOdd_midplane_zero (f : Point3 → ℝ) (x y : ℝ) :
    mirrorOdd f (x, y, 0) = 0 := by
  unfold mirrorOdd
  rw [mirrorZ_midplane]
  ring

theorem mirror_parity_unique (f e o : Point3 → ℝ)
    (hsum : ∀ p, f p = e p + o p)
    (he : ∀ p, e (mirrorZ p) = e p)
    (ho : ∀ p, o (mirrorZ p) = -o p) (p : Point3) :
    e p = mirrorEven f p ∧ o p = mirrorOdd f p := by
  have h1 := hsum p
  have h2 := hsum (mirrorZ p)
  rw [he p, ho p] at h2
  unfold mirrorEven mirrorOdd
  constructor <;> linarith

end Aquarius
