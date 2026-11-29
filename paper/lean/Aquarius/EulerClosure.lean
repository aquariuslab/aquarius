import Aquarius.Circulation

/-!
# Theorem A4: Exact Anisotropic 3D Euler and Navier–Stokes Interior Closure
-/

namespace Aquarius
noncomputable section

def vx (U H x z : ℝ) : ℝ := U * x * z / H ^ 2
def vy (U H y z : ℝ) : ℝ := U * y * z / H ^ 2
def vz (U R H x y z : ℝ) : ℝ := U * (1 - 2 * (x ^ 2 + y ^ 2) / R ^ 2 - z ^ 2 / H ^ 2)

def vortX (U R H y : ℝ) : ℝ := -U * (4 / R ^ 2 + 1 / H ^ 2) * y
def vortY (U R H x : ℝ) : ℝ := U * (4 / R ^ 2 + 1 / H ^ 2) * x
def vortZ : ℝ := 0

def eulerPressure (p0 rho U R H x y z : ℝ) : ℝ :=
  let u := uCoord R x y
  let w := wCoord H z
  p0 - (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)) * (u - u ^ 2) +
    rho * U ^ 2 * (w ^ 2 - w ^ 4 / 2)

def navierStokesPressure (mu p0 rho U R H x y z : ℝ) : ℝ :=
  eulerPressure p0 rho U R H x y z - 2 * mu * U * (4 / R ^ 2 + 1 / H ^ 2) * z

theorem vx_dx (U H x z : ℝ) : HasDerivAt (fun t => vx U H t z) (U * z / H ^ 2) x := by
  have h : (fun t => vx U H t z) = (fun t => t * (U * z / H ^ 2)) := by
    funext t; unfold vx; ring
  rw [h]; simpa using (hasDerivAt_id x).mul_const (U * z / H ^ 2)

theorem vx_dy (U H x z y : ℝ) : HasDerivAt (fun _ : ℝ => vx U H x z) 0 y :=
  hasDerivAt_const y (vx U H x z)

theorem vx_dz (U H x z : ℝ) : HasDerivAt (fun t => vx U H x t) (U * x / H ^ 2) z := by
  have h : (fun t => vx U H x t) = (fun t => t * (U * x / H ^ 2)) := by
    funext t; unfold vx; ring
  rw [h]; simpa using (hasDerivAt_id z).mul_const (U * x / H ^ 2)

theorem vy_dx (U H y z x : ℝ) : HasDerivAt (fun _ : ℝ => vy U H y z) 0 x :=
  hasDerivAt_const x (vy U H y z)

theorem vy_dy (U H y z : ℝ) : HasDerivAt (fun t => vy U H t z) (U * z / H ^ 2) y := by
  have h : (fun t => vy U H t z) = (fun t => t * (U * z / H ^ 2)) := by
    funext t; unfold vy; ring
  rw [h]; simpa using (hasDerivAt_id y).mul_const (U * z / H ^ 2)

theorem vy_dz (U H y z : ℝ) : HasDerivAt (fun t => vy U H y t) (U * y / H ^ 2) z := by
  have h : (fun t => vy U H y t) = (fun t => t * (U * y / H ^ 2)) := by
    funext t; unfold vy; ring
  rw [h]; simpa using (hasDerivAt_id z).mul_const (U * y / H ^ 2)

theorem vz_dx (U R H x y z : ℝ) :
    HasDerivAt (fun t => vz U R H t y z) (-4 * U * x / R ^ 2) x := by
  have h : (fun t => vz U R H t y z) =
      (fun t => U * (1 - 2 * y ^ 2 / R ^ 2 - z ^ 2 / H ^ 2) - (2 * U / R ^ 2) * t ^ 2) := by
    funext t; unfold vz; ring
  rw [h]
  convert (hasDerivAt_const x _).sub (((hasDerivAt_id x).pow 2).const_mul (2 * U / R ^ 2)) using 1 <;>
    first | rfl | (funext t; simp [id]; ring) | (simp [id]; ring)

theorem vz_dy (U R H x y z : ℝ) :
    HasDerivAt (fun t => vz U R H x t z) (-4 * U * y / R ^ 2) y := by
  have h : (fun t => vz U R H x t z) =
      (fun t => U * (1 - 2 * x ^ 2 / R ^ 2 - z ^ 2 / H ^ 2) - (2 * U / R ^ 2) * t ^ 2) := by
    funext t; unfold vz; ring
  rw [h]
  convert (hasDerivAt_const y _).sub (((hasDerivAt_id y).pow 2).const_mul (2 * U / R ^ 2)) using 1 <;>
    first | rfl | (funext t; simp [id]; ring) | (simp [id]; ring)

theorem vz_dz (U R H x y z : ℝ) :
    HasDerivAt (fun t => vz U R H x y t) (-2 * U * z / H ^ 2) z := by
  have h : (fun t => vz U R H x y t) =
      (fun t => U * (1 - 2 * (x ^ 2 + y ^ 2) / R ^ 2) - (U / H ^ 2) * t ^ 2) := by
    funext t; unfold vz; ring
  rw [h]
  convert (hasDerivAt_const z _).sub (((hasDerivAt_id z).pow 2).const_mul (U / H ^ 2)) using 1 <;>
    first | rfl | (funext t; simp [id]; ring) | (simp [id]; ring)

def convX (U R H x y z : ℝ) : ℝ :=
  vx U H x z * deriv (fun t : ℝ => vx U H t z) x +
  vy U H y z * deriv (fun _ : ℝ => vx U H x z) y +
  vz U R H x y z * deriv (fun t : ℝ => vx U H x t) z

def convY (U R H x y z : ℝ) : ℝ :=
  vx U H x z * deriv (fun _ : ℝ => vy U H y z) x +
  vy U H y z * deriv (fun t : ℝ => vy U H t z) y +
  vz U R H x y z * deriv (fun t : ℝ => vy U H y t) z

def convZ (U R H x y z : ℝ) : ℝ :=
  vx U H x z * deriv (fun t : ℝ => vz U R H t y z) x +
  vy U H y z * deriv (fun t : ℝ => vz U R H x t z) y +
  vz U R H x y z * deriv (fun t : ℝ => vz U R H x y t) z

theorem A4_curl_velocity_eq_vorticity (U R H x y z : ℝ) :
    deriv (fun t : ℝ => vz U R H x t z) y - deriv (fun t : ℝ => vy U H y t) z = vortX U R H y ∧
    deriv (fun t : ℝ => vx U H x t) z - deriv (fun t : ℝ => vz U R H t y z) x = vortY U R H x ∧
    deriv (fun _ : ℝ => vy U H y z) x - deriv (fun _ : ℝ => vx U H x z) y = vortZ := by
  rw [(vz_dy U R H x y z).deriv, (vy_dz U H y z).deriv,
      (vx_dz U H x z).deriv, (vz_dx U R H x y z).deriv,
      (vy_dx U H y z x).deriv, (vx_dy U H x z y).deriv]
  unfold vortX vortY vortZ
  refine ⟨by ring, by ring, by ring⟩

def lapVx (U H x y z : ℝ) : ℝ :=
  deriv (fun s : ℝ => deriv (fun t : ℝ => vx U H t z) s) x +
  deriv (fun s : ℝ => deriv (fun _ : ℝ => vx U H x z) s) y +
  deriv (fun s : ℝ => deriv (fun t : ℝ => vx U H x t) s) z

def lapVy (U H x y z : ℝ) : ℝ :=
  deriv (fun s : ℝ => deriv (fun _ : ℝ => vy U H y z) s) x +
  deriv (fun s : ℝ => deriv (fun t : ℝ => vy U H t z) s) y +
  deriv (fun s : ℝ => deriv (fun t : ℝ => vy U H y t) s) z

def lapVz (U R H x y z : ℝ) : ℝ :=
  deriv (fun s : ℝ => deriv (fun t : ℝ => vz U R H t y z) s) x +
  deriv (fun s : ℝ => deriv (fun t : ℝ => vz U R H x t z) s) y +
  deriv (fun s : ℝ => deriv (fun t : ℝ => vz U R H x y t) s) z

theorem A4_laplacian_velocity (U R H x y z : ℝ) :
    lapVx U H x y z = 0 ∧
    lapVy U H x y z = 0 ∧
    lapVz U R H x y z = -2 * U * (4 / R ^ 2 + 1 / H ^ 2) := by
  have hvx_x : (fun s : ℝ => deriv (fun t : ℝ => vx U H t z) s) = (fun _ : ℝ => U * z / H ^ 2) := by
    funext s; exact (vx_dx U H s z).deriv
  have hvx_y : (fun s : ℝ => deriv (fun _ : ℝ => vx U H x z) s) = (fun _ : ℝ => (0 : ℝ)) := by
    funext s; exact (vx_dy U H x z s).deriv
  have hvx_z : (fun s : ℝ => deriv (fun t : ℝ => vx U H x t) s) = (fun _ : ℝ => U * x / H ^ 2) := by
    funext s; exact (vx_dz U H x s).deriv
  have hvy_x : (fun s : ℝ => deriv (fun _ : ℝ => vy U H y z) s) = (fun _ : ℝ => (0 : ℝ)) := by
    funext s; exact (vy_dx U H y z s).deriv
  have hvy_y : (fun s : ℝ => deriv (fun t : ℝ => vy U H t z) s) = (fun _ : ℝ => U * z / H ^ 2) := by
    funext s; exact (vy_dy U H s z).deriv
  have hvy_z : (fun s : ℝ => deriv (fun t : ℝ => vy U H y t) s) = (fun _ : ℝ => U * y / H ^ 2) := by
    funext s; exact (vy_dz U H y s).deriv
  have hvz_x : (fun s : ℝ => deriv (fun t : ℝ => vz U R H t y z) s) = (fun s : ℝ => s * (-4 * U / R ^ 2)) := by
    funext s; rw [(vz_dx U R H s y z).deriv]; ring
  have hvz_y : (fun s : ℝ => deriv (fun t : ℝ => vz U R H x t z) s) = (fun s : ℝ => s * (-4 * U / R ^ 2)) := by
    funext s; rw [(vz_dy U R H x s z).deriv]; ring
  have hvz_z : (fun s : ℝ => deriv (fun t : ℝ => vz U R H x y t) s) = (fun s : ℝ => s * (-2 * U / H ^ 2)) := by
    funext s; rw [(vz_dz U R H x y s).deriv]; ring
  have hd_x : deriv (fun s : ℝ => s * (-4 * U / R ^ 2)) x = -4 * U / R ^ 2 := by
    simpa [id_eq] using ((hasDerivAt_id x).mul_const (-4 * U / R ^ 2)).deriv
  have hd_y : deriv (fun s : ℝ => s * (-4 * U / R ^ 2)) y = -4 * U / R ^ 2 := by
    simpa [id_eq] using ((hasDerivAt_id y).mul_const (-4 * U / R ^ 2)).deriv
  have hd_z : deriv (fun s : ℝ => s * (-2 * U / H ^ 2)) z = -2 * U / H ^ 2 := by
    simpa [id_eq] using ((hasDerivAt_id z).mul_const (-2 * U / H ^ 2)).deriv
  unfold lapVx lapVy lapVz
  rw [hvx_x, hvx_y, hvx_z, hvy_x, hvy_y, hvy_z, hvz_x, hvz_y, hvz_z, hd_x, hd_y, hd_z]
  simp only [deriv_const]
  refine ⟨by ring, by ring, by ring⟩

theorem eulerPressure_dx (p0 rho U R H x y z : ℝ) (hR : R ≠ 0) :
    HasDerivAt (fun t => eulerPressure p0 rho U R H t y z)
      (-(rho * U ^ 2 / H ^ 2) * x * (1 - 2 * uCoord R x y)) x := by
  have hu : HasDerivAt (fun t => uCoord R t y) (2 * x / R ^ 2) x := by
    have hfn : (fun t => uCoord R t y) = (fun t => (1 / R ^ 2) * t ^ 2 + y ^ 2 / R ^ 2) := by
      funext t; unfold uCoord; ring
    rw [hfn]
    convert (((hasDerivAt_id x).pow 2).const_mul (1 / R ^ 2)).add
      (hasDerivAt_const x (y ^ 2 / R ^ 2)) using 1 <;>
      first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)
  have hcomp := (A2_cumulative_deriv (uCoord R x y)).comp x hu
  have hfn : (fun t => eulerPressure p0 rho U R H t y z) =
      (fun t => (p0 + rho * U ^ 2 * ((wCoord H z) ^ 2 - (wCoord H z) ^ 4 / 2)) -
        (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)) * cumulativeFlux (uCoord R t y)) := by
    funext t; unfold eulerPressure cumulativeFlux; ring
  rw [hfn]
  have hd := (hasDerivAt_const x (p0 + rho * U ^ 2 * ((wCoord H z) ^ 2 - (wCoord H z) ^ 4 / 2))).sub
      (hcomp.const_mul (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)))
  convert hd using 1 <;>
    first | (funext t; simp only [Function.comp_apply, Pi.sub_apply, Pi.add_apply]) | (field_simp [hR]; ring)

theorem eulerPressure_dy (p0 rho U R H x y z : ℝ) (hR : R ≠ 0) :
    HasDerivAt (fun t => eulerPressure p0 rho U R H x t z)
      (-(rho * U ^ 2 / H ^ 2) * y * (1 - 2 * uCoord R x y)) y := by
  have hu : HasDerivAt (fun t => uCoord R x t) (2 * y / R ^ 2) y := by
    have hfn : (fun t => uCoord R x t) = (fun t => x ^ 2 / R ^ 2 + (1 / R ^ 2) * t ^ 2) := by
      funext t; unfold uCoord; ring
    rw [hfn]
    convert (hasDerivAt_const y (x ^ 2 / R ^ 2)).add
      (((hasDerivAt_id y).pow 2).const_mul (1 / R ^ 2)) using 1 <;>
      first | rfl | (funext t; simp [id]; try ring) | (simp [id]; try ring)
  have hcomp := (A2_cumulative_deriv (uCoord R x y)).comp y hu
  have hfn : (fun t => eulerPressure p0 rho U R H x t z) =
      (fun t => (p0 + rho * U ^ 2 * ((wCoord H z) ^ 2 - (wCoord H z) ^ 4 / 2)) -
        (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)) * cumulativeFlux (uCoord R x t)) := by
    funext t; unfold eulerPressure cumulativeFlux; ring
  rw [hfn]
  have hd := (hasDerivAt_const y (p0 + rho * U ^ 2 * ((wCoord H z) ^ 2 - (wCoord H z) ^ 4 / 2))).sub
      (hcomp.const_mul (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)))
  convert hd using 1 <;>
    first | (funext t; simp only [Function.comp_apply, Pi.sub_apply, Pi.add_apply]) | (field_simp [hR]; ring)

def axialWell (w : ℝ) : ℝ := w ^ 2 - w ^ 4 / 2

theorem axialWell_deriv (w : ℝ) : HasDerivAt axialWell (2 * w * (1 - w ^ 2)) w := by
  unfold axialWell
  convert ((hasDerivAt_id w).pow 2).sub
      (((hasDerivAt_id w).pow 4).mul_const (1 / 2 : ℝ)) using 1 <;>
    first | rfl | (funext s; simp [id]; ring) | (simp [id]; ring)

theorem eulerPressure_dz (p0 rho U R H x y z : ℝ) (hH : H ≠ 0) :
    HasDerivAt (fun t => eulerPressure p0 rho U R H x y t)
      (2 * rho * U ^ 2 * z / H ^ 2 * (1 - (wCoord H z) ^ 2)) z := by
  have hw : HasDerivAt (fun t => wCoord H t) (1 / H) z := by
    have hfn : (fun t => wCoord H t) = (fun t => t * (1 / H)) := by
      funext t; unfold wCoord; ring
    rw [hfn]; simpa using (hasDerivAt_id z).mul_const (1 / H)
  have hcomp := (axialWell_deriv (wCoord H z)).comp z hw
  have hfn : (fun t => eulerPressure p0 rho U R H x y t) =
      (fun t => (p0 - (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)) * (uCoord R x y - (uCoord R x y) ^ 2)) +
        (rho * U ^ 2) * axialWell (wCoord H t)) := by
    funext t; unfold eulerPressure axialWell; ring
  rw [hfn]
  have hd := (hasDerivAt_const z
    (p0 - (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)) * (uCoord R x y - (uCoord R x y) ^ 2))).add
      (hcomp.const_mul (rho * U ^ 2))
  convert hd using 1 <;>
    first | (funext t; simp only [Function.comp_apply, Pi.sub_apply, Pi.add_apply]) | (unfold wCoord; field_simp [hH]; ring)

theorem A4_euler_closure (p0 rho U R H x y z : ℝ) (hR : R ≠ 0) (hH : H ≠ 0) :
    rho * convX U R H x y z = -deriv (fun t => eulerPressure p0 rho U R H t y z) x ∧
    rho * convY U R H x y z = -deriv (fun t => eulerPressure p0 rho U R H x t z) y ∧
    rho * convZ U R H x y z = -deriv (fun t => eulerPressure p0 rho U R H x y t) z := by
  unfold convX convY convZ
  rw [(vx_dx U H x z).deriv, (vx_dy U H x z y).deriv, (vx_dz U H x z).deriv,
      (vy_dx U H y z x).deriv, (vy_dy U H y z).deriv, (vy_dz U H y z).deriv,
      (vz_dx U R H x y z).deriv, (vz_dy U R H x y z).deriv, (vz_dz U R H x y z).deriv,
      (eulerPressure_dx p0 rho U R H x y z hR).deriv,
      (eulerPressure_dy p0 rho U R H x y z hR).deriv,
      (eulerPressure_dz p0 rho U R H x y z hH).deriv]
  unfold vx vy vz uCoord wCoord
  refine ⟨?_, ?_, ?_⟩ <;> (field_simp [hR, hH]; ring)

theorem A4_navier_stokes_closure (mu p0 rho U R H x y z : ℝ) (hR : R ≠ 0) (hH : H ≠ 0) :
    rho * convX U R H x y z =
      -deriv (fun t : ℝ => navierStokesPressure mu p0 rho U R H t y z) x + mu * lapVx U H x y z ∧
    rho * convY U R H x y z =
      -deriv (fun t : ℝ => navierStokesPressure mu p0 rho U R H x t z) y + mu * lapVy U H x y z ∧
    rho * convZ U R H x y z =
      -deriv (fun t : ℝ => navierStokesPressure mu p0 rho U R H x y t) z + mu * lapVz U R H x y z := by
  have hns_x : HasDerivAt (fun t => navierStokesPressure mu p0 rho U R H t y z)
      (-(rho * U ^ 2 / H ^ 2) * x * (1 - 2 * uCoord R x y)) x := by
    unfold navierStokesPressure
    convert (eulerPressure_dx p0 rho U R H x y z hR).sub
      (hasDerivAt_const x (2 * mu * U * (4 / R ^ 2 + 1 / H ^ 2) * z)) using 1 <;>
      first | (funext t; simp; ring) | ring
  have hns_y : HasDerivAt (fun t => navierStokesPressure mu p0 rho U R H x t z)
      (-(rho * U ^ 2 / H ^ 2) * y * (1 - 2 * uCoord R x y)) y := by
    unfold navierStokesPressure
    convert (eulerPressure_dy p0 rho U R H x y z hR).sub
      (hasDerivAt_const y (2 * mu * U * (4 / R ^ 2 + 1 / H ^ 2) * z)) using 1 <;>
      first | (funext t; simp; ring) | ring
  have hns_z : HasDerivAt (fun t => navierStokesPressure mu p0 rho U R H x y t)
      (2 * rho * U ^ 2 * z / H ^ 2 * (1 - (wCoord H z) ^ 2) -
        2 * mu * U * (4 / R ^ 2 + 1 / H ^ 2)) z := by
    unfold navierStokesPressure
    have hlin : HasDerivAt (fun t : ℝ => 2 * mu * U * (4 / R ^ 2 + 1 / H ^ 2) * t)
        (2 * mu * U * (4 / R ^ 2 + 1 / H ^ 2)) z := by
      simpa only [id_eq, mul_one] using (hasDerivAt_id z).const_mul (2 * mu * U * (4 / R ^ 2 + 1 / H ^ 2))
    convert (eulerPressure_dz p0 rho U R H x y z hH).sub hlin using 1 <;>
      first | (funext t; simp; ring) | ring
  rcases A4_euler_closure p0 rho U R H x y z hR hH with ⟨hx, hy, hz⟩
  rcases A4_laplacian_velocity U R H x y z with ⟨hlx, hly, hlz⟩
  rw [(eulerPressure_dx p0 rho U R H x y z hR).deriv] at hx
  rw [(eulerPressure_dy p0 rho U R H x y z hR).deriv] at hy
  rw [(eulerPressure_dz p0 rho U R H x y z hH).deriv] at hz
  rw [hns_x.deriv, hns_y.deriv, hns_z.deriv, hlx, hly, hlz]
  refine ⟨by linarith, by linarith, by linarith⟩

theorem A4_midplane_pressure_strict_min (mu p0 rho U R H x y : ℝ)
    (hrho : 0 < rho) (hU : U ≠ 0) (hR : 0 < R) (hH : 0 < H)
    (hu : uCoord R x y ≠ 1 / 2) :
    p0 - rho * U ^ 2 * R ^ 2 / (8 * H ^ 2) <
      navierStokesPressure mu p0 rho U R H x y 0 := by
  have hU2 : 0 < U ^ 2 := sq_pos_of_ne_zero hU
  have hR2 : 0 < R ^ 2 := sq_pos_of_pos hR
  have hH2 : 0 < H ^ 2 := sq_pos_of_pos hH
  have hcoef : 0 < rho * U ^ 2 * R ^ 2 / (2 * H ^ 2) := by positivity
  have hdiff : (uCoord R x y - 1 / 2) ≠ 0 := sub_ne_zero.mpr hu
  have hsq : 0 < (uCoord R x y - 1 / 2) ^ 2 := sq_pos_of_ne_zero hdiff
  have hid : navierStokesPressure mu p0 rho U R H x y 0 -
      (p0 - rho * U ^ 2 * R ^ 2 / (8 * H ^ 2)) =
      (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)) * (uCoord R x y - 1 / 2) ^ 2 := by
    unfold navierStokesPressure eulerPressure wCoord
    field_simp [ne_of_gt hH]
    ring
  have hpos : 0 < (rho * U ^ 2 * R ^ 2 / (2 * H ^ 2)) * (uCoord R x y - 1 / 2) ^ 2 :=
    mul_pos hcoef hsq
  linarith

theorem A4_vorticity_stretching_and_harmonic (U R H x y z : ℝ) :
    let vx0 := vx U H x z
    let vy0 := vy U H y z
    let vz0 := vz U R H x y z
    let wx := vortX U R H y
    let wy := vortY U R H x
    (vx0 * deriv (fun _ : ℝ => vortX U R H y) x +
     vy0 * deriv (fun t : ℝ => vortX U R H t) y +
     vz0 * deriv (fun _ : ℝ => vortX U R H y) z =
     wx * deriv (fun t : ℝ => vx U H t z) x +
     wy * deriv (fun _ : ℝ => vx U H x z) y) ∧
    (vx0 * deriv (fun t : ℝ => vortY U R H t) x +
     vy0 * deriv (fun _ : ℝ => vortY U R H x) y +
     vz0 * deriv (fun _ : ℝ => vortY U R H x) z =
     wx * deriv (fun _ : ℝ => vy U H y z) x +
     wy * deriv (fun t : ℝ => vy U H t z) y) ∧
    (0 = wx * deriv (fun t : ℝ => vz U R H t y z) x +
         wy * deriv (fun t : ℝ => vz U R H x t z) y) ∧
    deriv (fun s : ℝ => deriv (fun t : ℝ => vortX U R H t) s) y = 0 ∧
    deriv (fun s : ℝ => deriv (fun t : ℝ => vortY U R H t) s) x = 0 := by
  intro vx0 vy0 vz0 wx wy
  have hwx_y : HasDerivAt (fun t : ℝ => vortX U R H t) (-U * (4 / R ^ 2 + 1 / H ^ 2)) y := by
    unfold vortX
    simpa only [id_eq, mul_one] using (hasDerivAt_id y).const_mul (-U * (4 / R ^ 2 + 1 / H ^ 2))
  have hwy_x : HasDerivAt (fun t : ℝ => vortY U R H t) (U * (4 / R ^ 2 + 1 / H ^ 2)) x := by
    unfold vortY
    simpa only [id_eq, mul_one] using (hasDerivAt_id x).const_mul (U * (4 / R ^ 2 + 1 / H ^ 2))
  have hwx_yy : (fun s : ℝ => deriv (fun t : ℝ => vortX U R H t) s) =
      (fun _ : ℝ => -U * (4 / R ^ 2 + 1 / H ^ 2)) := by
    funext s
    have h : HasDerivAt (fun t : ℝ => vortX U R H t) (-U * (4 / R ^ 2 + 1 / H ^ 2)) s := by
      unfold vortX
      simpa only [id_eq, mul_one] using (hasDerivAt_id s).const_mul (-U * (4 / R ^ 2 + 1 / H ^ 2))
    exact h.deriv
  have hwy_xx : (fun s : ℝ => deriv (fun t : ℝ => vortY U R H t) s) =
      (fun _ : ℝ => U * (4 / R ^ 2 + 1 / H ^ 2)) := by
    funext s
    have h : HasDerivAt (fun t : ℝ => vortY U R H t) (U * (4 / R ^ 2 + 1 / H ^ 2)) s := by
      unfold vortY
      simpa only [id_eq, mul_one] using (hasDerivAt_id s).const_mul (U * (4 / R ^ 2 + 1 / H ^ 2))
    exact h.deriv
  dsimp only [vx0, vy0, vz0, wx, wy]
  rw [hwx_yy, hwy_xx]
  simp only [deriv_const, hwx_y.deriv, hwy_x.deriv,
      (vx_dx U H x z).deriv, (vx_dy U H x z y).deriv,
      (vy_dx U H y z x).deriv, (vy_dy U H y z).deriv,
      (vz_dx U R H x y z).deriv, (vz_dy U R H x y z).deriv]
  unfold vx vy vortX vortY
  refine ⟨by ring, by ring, by ring, trivial, trivial⟩

end
end Aquarius
