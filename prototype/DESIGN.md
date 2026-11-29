# Aquarius Benchtop Prototype: Design Specification

## 1. Device Architecture

The Aquarius benchtop prototype is a monolithic CNC-machined cast PMMA split stack housing twelve identical prolate ellipsoidal circulation vessels on a $D_{12}$ dihedral ring, a central volume-matched constant-inertia cylinder ($K = 0$), a corner-free toroidal coupling channel, and an integrated three-branch triodos carry-trit junction. Every geometric dimension, operating point, sensor location, and gate target is derived directly from *Aquarius: Exact Reading and Writing in a Closed Circulation* (`paper.tex`, Theorems A0–A13), verified against the paper's paired circulation chart (`scripts/a12_sweep.py`, `data/a12_sweep_results.json`), and validated in full 3D GPU Navier--Stokes and LBM simulation at $\mathrm{Re}_R = 3500$ (`jobs/triodos_3d_fine/`, `jobs/cavity_3d_re3500/`).

The closed circulation inside each ellipsoid $\Omega = \{(x,y,z) : (x^2+y^2)/R^2 + z^2/H^2 \le 1\}$ carries the normalized streamfunction $\Psi(u,w) = u(1 - u - w^2)$ with $u = (x^2+y^2)/R^2$ and $w = z/H$. This field solves the steady three-dimensional incompressible Euler and Navier--Stokes equations at every dynamic viscosity $\mu \ge 0$ (Theorem A4). One shape constant $K(\gamma, c) > 0$, set by the aspect ratio $\gamma = H/R$ and the measured stream surface $\Psi = c \in (0, 1/4)$ alone, governs both the triad phase-angle read channel and the opposite-sign connected amplitude write channel (Theorem A12).

### Chosen Operating Point (Perfected via Axisymmetric and Full 3D GPU CFD)

| Parameter | Symbol | Value | Derivation / Authority |
|---|---:|---:|---|
| Target inviscid core semi-axis | $R_{\mathrm{eff}}$ | $15.00\text{ mm}$ | Core geometry matching Theorem A2/A4/A12 exact radii |
| Wall displacement compensation | $\delta_{\mathrm{comp}}$ | $+0.32\text{ mm}$ | Axisymmetric no-slip NS CFD at $\mathrm{Re}_R = 3500$ (`sim/cavity_ns.py`) |
| Milled cavity equatorial semi-axis | $R_{\mathrm{cut}}$ | $15.32\text{ mm}$ | $R_{\mathrm{eff}} + \delta_{\mathrm{comp}}$; locks $r_* = 10.614\text{ mm}$ (axisym) / $10.694\text{ mm}$ (3D GPU) |
| Cavity aspect ratio | $\gamma = H/R$ | $2.00$ | Maximizes boundary-layer-clear $K$ inside 3-axis PMMA CNC reach |
| Milled cavity polar semi-axis | $H_{\mathrm{cut}}$ | $30.64\text{ mm}$ | $H_{\mathrm{cut}} = \gamma R_{\mathrm{cut}}$; full cavity height $2H_{\mathrm{cut}} = 61.28\text{ mm}$ |
| Split PMMA stack envelope | $\mathrm{OD} \times L_z$ | $240.0 \times 80.0\text{ mm}$ | Two standard $40.0\text{ mm}$ cast PMMA slabs ($9.36\text{ mm}$ optical floor/roof) |
| Coupling channel diameter | $d_{\mathrm{chan}}$ | $3.00\text{ mm}$ | 3D GPU ring sweep at $\mathrm{Re}_R = 3293$; $0.142\%$ port distortion on $c = 0.10$ |
| Primary circulation drive | Quadrupole AC Lorentz | $2.0\text{ kHz}$, $75\text{ mT}$ | 4 flush $46.8^\circ$ $\mathrm{RuO_2}$-Ti electrodes ($2.14\text{ V}_{\mathrm{pk}}, 2.29\text{ A}_{\mathrm{rms}}$) + 4 MnZn 3C90 poles; $21.1\text{ W/cell}$ ($6.93\text{ W}$ fluid) |
| Measured stream surface | $c = \Psi$ | $0.10$ | Outermost shell clearing 3D GPU $\delta_{99,\mathrm{3D}} = 1.096\text{ mm}$ ($d_{\mathrm{wall}} = 1.191\text{ mm}$) |
| Meridional circle radius | $a = \sqrt{1/4 - c}$ | $0.387298$ | Theorem A3 circle parametrization |
| Paired arc length (normalized) | $S$ | $7.3715$ | Theorem A12(b), $m_p = 1, R = 1, H = \gamma$ |
| Shape constant | $K$ | $936.50$ | Theorem A12(b, c); streamline-traced $K_{\mathrm{NS}} = 980.61$ on no-slip flow |
| Common reciprocity scalar | $Q_g = -K/S$ | $-127.04$ | Theorem A12(c), verified to relative residual $3.2 \times 10^{-13}$ |
| Primitive-variation scalar | $D$ | $23.511$ | Theorem A12(c), $D = -\int_0^S \chi(s)\,\mathrm{d}s > 0$ |
| Normalized meridional period | $P(a)$ | $5.2362$ | Theorem A3 complete elliptic integral $K(m)$ |
| Midplane equal-area ring | $r_* = R_{\mathrm{eff}}/\sqrt{2}$ | $10.607\text{ mm}$ | Theorem A2/A4; axisym $10.614\text{ mm}$, 3D GPU $10.694\text{ mm}$ |
| Shell inner midplane crossing | $r_{\mathrm{in}} = R_{\mathrm{eff}}\sqrt{1/2 - a}$ | $5.036\text{ mm}$ | Inner rising leg of $\Psi = 0.10$ on $z = 0$ (axisym $5.06\text{ mm}$) |
| Shell outer midplane crossing | $r_{\mathrm{out}} = R_{\mathrm{eff}}\sqrt{1/2 + a}$ | $14.129\text{ mm}$ | Outer returning leg of $\Psi = 0.10$ on $z = 0$ ($0.072\text{ mm}$ inside $r_{\mathrm{peak}}^{\mathrm{3D}}$) |
| Shell axial apex | $z_{\max} = H_{\mathrm{eff}}\sqrt{1 - 2\sqrt{c}}$ | $18.188\text{ mm}$ | Occurs at $r = R_{\mathrm{eff}} c^{1/4} = 8.435\text{ mm}$ ($7.39\text{ mm}$ polar wall clearance) |
| Null cylinder radius ($K = 0$) | $R_{\mathrm{ref}} = R_{\mathrm{cut}}\sqrt{2/3}$ | $12.509\text{ mm}$ | Volume-matched to $V_{\mathrm{ell}} = 30{,}122.4\text{ mm}^3$ at height $2H_{\mathrm{cut}} = 61.28\text{ mm}$ |
| Operating Reynolds number | $\mathrm{Re}_R = UR_{\mathrm{eff}}/\nu$ | $3500$ | Steady axisymmetric laminar wall layer ($\mathrm{Re}_L = 8{,}477$) |
| Drive speed (DI water, $25^\circ\mathrm{C}$) | $U_{\mathrm{H_2O}}$ | $0.208\text{ m/s}$ | $\rho = 997\text{ kg/m}^3$, $\nu = 8.93\times 10^{-7}\text{ m}^2/\mathrm{s}$; turn period $T = 0.754\text{ s}$ |
| Drive speed ($1.5\,\mathrm{M}\ \mathrm{MnCl}_2$, $25^\circ\mathrm{C}$) | $U_{\mathrm{MnCl_2}}$ | $0.334\text{ m/s}$ | $\rho = 1152\text{ kg/m}^3$, $\nu = 1.43\times 10^{-6}\text{ m}^2/\mathrm{s}$; turn period $T = 0.470\text{ s}$ |

---

## 2. Physical Determination of the Shell and Aspect Ratio

### No-Slip Boundary Layer, Wall Compensation, and Shell Selection ($c = 0.10$)

The exact Theorem A4 velocity slides along the ellipsoidal boundary $\partial\Omega = \{u + w^2 = 1\}$ with tangential slip speed
$$U_e(\phi) = U \cos\phi \sqrt{\frac{\sin^2\phi}{\gamma^2} + \cos^2\phi},$$
rising from a stagnation point at the north pole ($\phi = \pi/2, U_e = 0$) to maximum wall speed $U_e(0) = U$ at the outer equator ($\phi = 0, u = 1$). On a physical PMMA wall at $\mathrm{Re}_R = 3500$ ($L_{\mathrm{eq}} = 36.33\text{ mm}$, $\mathrm{Re}_L = 8{,}477$), the axisymmetric Mangler--Thwaites integral gives $\delta^*_{\mathrm{eq}} = 0.376\text{ mm}$, $\delta_{99,\mathrm{eq}} = 1.074\text{ mm}$, and polar stagnation thickness $\delta_{99,\mathrm{pole}} = 0.861\text{ mm}$.

Direct no-slip Navier--Stokes simulation of the prolate cavity (`sim/cavity_ns.py` axisymmetric; `jobs/cavity_3d_re3500/run.py` full 3D GPU at $1.372\times 10^6$ fluid nodes, $\mathrm{Re}_R = 3410$) establishes two physical measurements that set the cavity cut and the optimal shell:

1. **Boundary-layer displacement compensation ($R_{\mathrm{cut}} = 15.32\text{ mm}$, $H_{\mathrm{cut}} = 30.64\text{ mm}$):** Expanding the milled cavity wall outward by $\delta_{\mathrm{comp}} = +0.32\text{ mm}$ shifts the inviscid Prandtl--Batchelor core onto $R_{\mathrm{eff}} = 15.00\text{ mm}$ exact ($r_*^{\mathrm{axisym}} = 10.614\text{ mm}$, $r_*^{\mathrm{3D}} = 10.694\text{ mm}$, within $+0.088\text{ mm}$ of $10.607\text{ mm}$) while increasing the physical wall gap of every interior core shell by $+0.32\text{ mm}$.
2. **Full 3D wall-layer boundary ($c = 0.10$):** The 3D GPU simulation measures the equatorial $99\%$ recovery thickness $\delta_{99,\mathrm{3D}} = 1.096\text{ mm}$ (matching Mangler--Thwaites $1.074\text{ mm}$ to $2.0\%$) and downward velocity peak radius $r_{\mathrm{peak}}^{\mathrm{3D}} = 14.201\text{ mm}$ (axisymmetric $\delta_{99,\mathrm{axisym}} = 0.680\text{ mm}$, $r_{\mathrm{peak}}^{\mathrm{axisym}} = 14.672\text{ mm}$). The **$c = 0.10$** shell crosses the equator at $r_{\mathrm{out}} = 14.129\text{ mm}$, sitting $+0.072\text{ mm}$ inside $r_{\mathrm{peak}}^{\mathrm{3D}}$ with wall gap $d_{\mathrm{wall}} = 1.191\text{ mm} = 1.09\,\delta_{99,\mathrm{3D}} = 1.65\,\delta_{99,\mathrm{axisym}}$, 3D velocity fidelity $0.953$, axisymmetric velocity fidelity $0.985$, polar clearance $7.39\text{ mm}$ ($8.58\,\delta_{99,\mathrm{pole}}$), and coupled-ring $+35^\circ$ port distortion $0.142\%$ at $d_{\mathrm{chan}} = 3.00\text{ mm}$. Moving outward to $c = 0.09$ ($r_{\mathrm{out}} = 14.230\text{ mm}$) crosses past $r_{\mathrm{peak}}^{\mathrm{3D}}$, drops to $0.995\,\delta_{99,\mathrm{3D}}$, lowers 3D velocity fidelity to $0.913$, and raises coupled-ring port distortion to $1.596\%$. Thus $c = 0.10$ is the sharp outermost boundary-layer-clear optimum.

### Aspect Ratio Optimization ($\gamma = 2.00$)

At $\gamma = 2.00$ ($H_{\mathrm{cut}} = 30.64\text{ mm}$, $240 \times 80\text{ mm}$ split stack) and $c = 0.10$:

1. **Shape-constant gain:** $K(2.00, 0.10) = 936.50$ (streamline-traced real flow $K_{\mathrm{NS}} = 980.61$) is $2.65\times$ larger than $K(2.00, 0.12) = 353.15$ and $2{,}201\times$ larger than the compact reference point $K(0.75, 0.1875) = 0.4255$.
2. **CNC manufacturability in cast PMMA:** Two standard $40.0\text{ mm}$ cast PMMA slabs machine cleanly to pocket depth $H_{\mathrm{cut}} = 30.64\text{ mm}$ with a $\varnothing 8\text{--}10\text{ mm}$ ball-nose end mill ($L/D = 3.1\text{--}3.8$), leaving a rigid $9.36\text{ mm}$ structural optical roof/floor above every cavity apex.
3. **Midplane pressure contrast:** $\Delta p_{\mathrm{well}}$ reaches $1.35\text{ Pa}$ in DI water ($27.1\times$ the $0.05\text{ Pa}$ MEMS RMS noise floor) and $4.02\text{ Pa}$ in $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ ($80.4\times$ the MEMS noise floor; 3D GPU $\Delta p_{\mathrm{well}}^{\mathrm{3D}} = 6.09\text{ Pa}$), delivering single-cycle Gate G1 resolution.
4. **Axial thermal isolation:** The $61.28\text{ mm}$ cavity height cuts conductive thermal leakage between the top and bottom Peltier plates by $2.72\times$ relative to a $22.5\text{ mm}$ cavity, sustaining $\Delta T = 30\text{ K}$ across Gate G3 with lower drive power.

---

## 3. Mechanical Build (`cad/aquarius_benchtop.scad`)

The parametric OpenSCAD model [`cad/aquarius_benchtop.scad`](cad/aquarius_benchtop.scad) generates both CNC half-plates, the exploded assembly, and the meridional cutaway directly from the derived parameters above. All 32 inter-feature 3D mechanical clearances exceed $0.47\text{ mm}$ (verified by automated 3D geometric audit).

- **Split cast PMMA plates:** Two $240.0\text{ mm}$ OD $\times 40.0\text{ mm}$ slabs meeting at the equatorial symmetry plane $z = 0$ ($80.0\text{ mm}$ total stack height), optically polished on outer faces and cavity interiors and surface-finished with PFPE.
- **Twelve active ellipsoidal cells:** Centered on $R_{\mathrm{ring}} = 90.00\text{ mm}$ at $30^\circ$ intervals (center-to-center chord $46.59\text{ mm}$, solid inter-cavity web $15.95\text{ mm}$), each milled as a boundary-layer-compensated prolate half-ellipsoid ($R_{\mathrm{cut}} = 15.32\text{ mm}$, $H_{\mathrm{cut}} = 30.64\text{ mm}$) so the Prandtl--Batchelor inviscid core realizes $R_{\mathrm{eff}} = 15.00\text{ mm}$ exact.
- **Quadrupole AC Lorentz drive & thermal windows ($\mathrm{Re}_R = 3500$):** Each active cell integrates four flush $0.20\text{ mm}$-recessed curved $\mathrm{RuO_2}$-Ti wall electrodes ($46.8^\circ = \pm 23.4^\circ$ $c_6$-nulling arc width at $0^\circ, 90^\circ, 180^\circ, 270^\circ$, $|z| \le 24.0\text{ mm}$, $2.60\text{ mm}$ arc clearance from the $+35^\circ$ sensor port) paired with four full-stack-height laminated MnZn 3C90 ferrite quadrupole pole pockets at $45^\circ, 135^\circ, 225^\circ, 315^\circ$ ($r_p = 17.2\text{--}20.2\text{ mm}$, $6.0\text{ mm}$ wide, stopping $2.0\text{ mm}$ short of $z = 0$ to preserve unbroken Viton O-ring sealing lands). Driven in phase at $f_{\mathrm{AC}} = 2.0\text{ kHz}$ ($B_{\mathrm{wall}} = 75.0\text{ mT}$, $V_0 = 2.14\text{ V}_{\mathrm{pk}}$, $I_{\mathrm{rms}} = 2.29\text{ A}$, $4 \times 120$ turns resonated with $1.13\,\mu\mathrm{F}$), this produces the exact Theorem A4 curl profile $(\nabla\times\bar{\mathbf{f}}_L)_\phi \propto r$ at $6.93\text{ W}$ fluid Joule heating and $14.14\text{ W}$ external air-cooled coil loss ($21.1\text{ W/cell}$), keeping double-layer overpotential at $|\Delta\phi_{\mathrm{dl}}| = 0.034\text{ V}$ ($36\times$ below $1.23\text{ V}$ water splitting and $40\times$ below $1.36\text{ V}$ $\mathrm{Cl}_2$ evolution). An upper $\varnothing 22.0 \times 7.50\text{ mm}$ recessed sapphire optical/thermal window ($1.53\text{ mm}$ clear of the $r_{\mathrm{out}}$ counterbore) couples the cavity pole to the TEC1-12706 cold plate, holding continuous steady-state fluid rise to $\Delta T_{\mathrm{ss}} = 5.1\text{ K}$ ($+0.026\text{ K}$ across 1-cycle Read, $+1.74\text{ K}$ across 66-cycle Write).
- **Corner-free $D_{12}$ coupling torus:** Circular toroidal channel ($d_{\mathrm{chan}} = 3.00\text{ mm}$, radius $R_{\mathrm{ring}} = 90.00\text{ mm}$) split as semicircular ball-milled grooves on $z = 0$, entering each cell tangentially at local azimuths $\pm 90^\circ$ to realize shift-invariant circulant coupling $\kappa$ (Theorem A9) with $0.142\%$ port distortion on $\Psi = 0.10$ at $\mathrm{Re}_R = 3293$.
- **Sensor ports on the $\Psi = 0.10$ shell and $r_*$:** Three vertical $\varnothing 1.00\text{ mm}$ capillary/pressure bores (with $\varnothing 3.20 \times 5.00\text{ mm}$ outer ferrule counterbores) enter each lower cell strictly clear of the $\pm 90^\circ$ coupling torus:
  - $r_* = 10.607\text{ mm}$ at local azimuth $0^\circ$ (Theorem A4 midplane pressure minimum; axisym $10.614\text{ mm}$, 3D GPU $10.694\text{ mm}$);
  - $r_{\mathrm{out}} = 14.129\text{ mm}$ at local azimuth $+35^\circ$ (outer returning leg of $\Psi = 0.10$; $4.96\text{ mm}$ counterbore web from $r_*$, $0.691\text{ mm}$ bore clearance inside $R_{\mathrm{cut}}$, $0.521\text{ mm}$ ferrule clearance inside $\varnothing 32.5\text{ mm}$ magnet ID);
  - $r_{\mathrm{in}} = 5.036\text{ mm}$ at local azimuth $180^\circ$ (inner rising leg of $\Psi = 0.10$).
  Each upper cell carries a matching collimated optical encoder index pocket directly over $(r_{\mathrm{out}}, +35^\circ)$ inside an unobstructed $\varnothing 32.5\text{ mm}$ optical window.
- **Volume-matched $K = 0$ null control cylinder:** Coaxial at $(0, 0)$ with radius $R_{\mathrm{ref}} = 12.509\text{ mm}$ and height $2H_{\mathrm{cut}} = 61.28\text{ mm}$ ($V = 30{,}122.4\text{ mm}^3$), equipped with identically clocked sensor ports at scaled radii $r_{*,\mathrm{null}} = 8.660\text{ mm}$, $r_{\mathrm{out,null}} = 11.537\text{ mm}$ ($0.472\text{ mm}$ bore clearance inside $R_{\mathrm{ref}}$), and $r_{\mathrm{in,null}} = 4.112\text{ mm}$.
- **Coaxial N52 NdFeB magnet seats:** Annular recesses ($\varnothing 32.5\text{ mm}$ ID $\times \varnothing 40.5\text{ mm}$ OD $\times 5.0\text{ mm}$ deep on active cells; $\varnothing 27.5 \times \varnothing 35.5 \times 5.0\text{ mm}$ on the null cylinder) sit strictly outside the sensor-port envelope and leave $9.36\text{ mm}$ structural PMMA above every cavity apex.
- **Integrated Gate G2 triodos junction:** Placed in the radial annulus at $(R = 42.0\text{ mm}, 300^\circ)$, consisting of three equal-conductance $120^\circ$ branches ($L = 11.0\text{ mm}, d = 2.0\text{ mm}$) meeting at a $\varnothing 3.0\text{ mm}$ central node with bottom pressure taps, a dedicated Viton O-ring seal, and an upper $\varnothing 12.0\text{ mm}$ scalar Kelvin bias coil seat.
- **Seals, alignment, and fasteners:** Three concentric Viton face-seal O-ring grooves on $z = 0$ ($R = 109.0, 68.0, 16.5\text{ mm}$; $2.5 \times 1.8\text{ mm}$), three asymmetric $\varnothing 4.0\text{ mm}$ alignment dowels ($R = 42.0\text{ mm}$ at $15^\circ, 135^\circ, 240^\circ$), and 30 non-magnetic 316SS/Ti M4 socket-head fasteners (12 outer at $R = 114.0\text{ mm}$, 12 inner at $R = 60.0\text{ mm}$, 6 null-clamp at $R = 24.0\text{ mm}$).

---

## 4. Verification Gate Plan (G1–G4)

Every gate directly tests an exact theorem of `paper.tex` using the benchtop instrumentation suite (13$\times$ MEMS differential pressure sensors at $0.05\text{ Pa}$ RMS wideband / $0.01\text{ Pa}$ narrowband on $125\text{ Pa}$ full scale, 4$\times$ optical quadrature/Vernier encoders at $10\,\mu\mathrm{rad}$ / $2\,\mu\mathrm{rad}$, dual TEC1-12706 Peltiers with 4$\times$ PT1000 RTDs, and a 24-bit acquisition interface with ADS1256 ADC at 21-bit ENOB and DAC8562 16-bit bias driver). Coherent cycle counts $N_{\mathrm{coh}}$ are computed for $\mathrm{SNR} \ge 10$ across every channel.

### Gate G1 — Hydrodynamic Circulation Geometry (Theorems A1, A2, A4)

| Sub-Gate | Physical Observable | Paper Prediction at Design Point ($c = 0.10$) | Primary Sensor | Cycles ($N_{\mathrm{coh}}$ for $\mathrm{SNR} \ge 10$) |
|---|---|---|---|---:|
| **G1-01** | Midplane pressure minimum radius $r_*$ and well depth $\Delta p_{\mathrm{well}}$ | $r_* = R_{\mathrm{eff}}/\sqrt{2} = 10.607\text{ mm}$ (3D GPU $10.694\text{ mm}$); $\Delta p_{\mathrm{well}} = \rho U^2/(8\gamma^2) = 1.35\text{ Pa}$ (water) / $4.02\text{ Pa}$ ($\mathrm{MnCl}_2$, 3D GPU $6.09\text{ Pa}$); $p(r_{\mathrm{out}}) - p(r_*) = 0.81\text{ Pa}$ (water) / $2.41\text{ Pa}$ ($\mathrm{MnCl}_2$) | MEMS differential pressure sensors ($0.05\text{ Pa}$ RMS) via ADS1256 | $1$ cycle ($\mathrm{SNR}_1 = 27.1$ water, $80.4$ $\mathrm{MnCl}_2$); $100$ cycles resolves $r_*$ to $\pm 0.08\text{ mm}$ |
| **G1-02** | Equatorial equal-area upward/downward transfer split | Inner disc $r < r_*$ and outer annulus $r_* < r \le R_{\mathrm{eff}}$ each occupy area $\pi R_{\mathrm{eff}}^2/2 = 353.43\text{ mm}^2$ with balanced flux $Q_+ = -Q_- = \pi R_{\mathrm{eff}}^2 J_0 / 4$ (3D GPU split $0.4924$) | Optical PIV ($10\,\mu\mathrm{m}$ tracers through $\varnothing 32.5\text{ mm}$ upper optical window) | $10$ meridional turns ($7.5\text{ s}$ water / $4.7\text{ s}$ $\mathrm{MnCl}_2$) |

### Gate G2 — Triodos Carry Trit, Field-Biased Logic, and Mordell Phase Margin (Theorems A0(d), A6, A10, A11, A13)

| Sub-Gate | Physical Observable | Paper Prediction at Design Point | Primary Sensor | Cycles ($N_{\mathrm{coh}}$ for $\mathrm{SNR} \ge 10$) |
|---|---|---|---|---:|
| **G2-01** | Unloaded triodos junction pressure $P_j - P_0 = \frac{a+b}{3}\Delta P$ for $(a,b) \in \{0,1\}^2$ | Three ordered carry-trit plateaus at $0.0, 10.0, 20.0\text{ Pa}$ for bench swing $\Delta P = 30.0\text{ Pa}$ ($t = 0\text{ KILL}, 1\text{ PROP}, 2\text{ GEN}$); 3D fine GPU max error $0.681\%\,\Delta P$ in Stokes regime | MEMS differential pressure sensor at triodos node ($0.05\text{ Pa}$ RMS) | $1$ cycle ($\mathrm{SNR}_1 = 200$ per $10.0\text{ Pa}$ trit step) |
| **G2-02** | Single-junction $\operatorname{NOR} \leftrightarrow \operatorname{NAND}$ switching via scalar Kelvin bias $\Delta P_B = -\frac{\chi_m}{2\mu_0}\Delta B^2$ | $\operatorname{NOR}$ window $(0, 10.0]\text{ Pa}$ centered at $5.0\text{ Pa}$; $\operatorname{NAND}$ window $(10.0, 20.0]\text{ Pa}$ centered at $15.0\text{ Pa}$; peak bilateral margin $\delta_{\max} = \Delta P/6 = 5.0\text{ Pa}$; switching field $\Delta B^2 = 0.0917\text{ T}^2$ ($B = 0.303\text{ T}$) at $\Delta P = 30.0\text{ Pa}$ ($12.36\text{ mT}$ at $\Delta P = 0.050\text{ Pa}$, 3D fine GPU max err $1.817\%\,\Delta P$) | MEMS differential pressure sensor + DAC8562 Kelvin bias coil | $1$ cycle ($100\sigma$ bilateral margin-to-noise ratio) |
| **G2-03** | Mordell CRT readout $\mathrm{Fin}\,3 \times \mathrm{Fin}\,4 \xrightarrow{\sim} \Z/12\Z$ under injected angular jitter | Uniform per-channel phase tolerance $|\delta| < 1/8$ turn ($3\times$ the $1/24$ tolerance of an undivided 12-state dial); zero decoding error at $\pm 0.10$ turn jitter | Optical quadrature encoders + hardware CRT LUT | $10^6$ decoded ticks ($< 10^{-6}$ BER verification) |

### Gate G3 — Thermomagnetic Vorticity Drive and Carnot Bound (Theorems A7, A8)

| Sub-Gate | Physical Observable | Paper Prediction at Design Point | Primary Sensor | Cycles ($N_{\mathrm{coh}}$ for $\mathrm{SNR} \ge 10$) |
|---|---|---|---|---:|
| **G3-01** | Azimuthal Kelvin vorticity curl $\nabla\times\mathbf{f}_K$ and spin sign reversal under $\Delta T \mapsto -\Delta T$ | In $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ ($\chi_m = +2.74\times 10^{-4}$, $\mathrm{d}\chi_m/\mathrm{d}T = -9.2\times 10^{-7}\text{ K}^{-1}$) with $\Delta T = 30.0\text{ K}$ ($T_H = 318\text{ K}, T_C = 288\text{ K}$) and radial $\Delta|\mathbf{B}|^2 = 0.20\text{ T}^2$: Kelvin buoyancy head $\Delta P_K = 2.20\text{ Pa}$, azimuthal curl $|\nabla\times\mathbf{f}_K|(r_*) = 3{,}449\text{ N/m}^4$, exact $\omega \mapsto -\omega$ sign flip on inverting $\Delta T$ | Optical quadrature encoders + 4$\times$ PT1000 RTDs | $10$ turns per thermal polarity ($\mathrm{SNR} > 100$) |
| **G3-02** | Two-bath thermodynamic efficiency $\eta = \Delta_w / \Delta_h$ | Strict Carnot inequality $\eta < 1 - T_C/T_H = 0.0943$ at $T_H = 318\text{ K}, T_C = 288\text{ K}$ | 4$\times$ PT1000 RTDs + TEC power monitor + ADS1256 | $100$ steady-state thermal frames |

### Gate G4 — Theorem A12 Triad Read, Connected Write, Pairwise Blindness, and $K = 0$ Null Isolation

Predicted signals are evaluated directly from Theorem A12(d) eqs. (546) and (550) at the finalized optimum ($\gamma = 2.00$, $c = 0.10$, $K = 936.50$, $K_{\mathrm{NS}} = 980.61$, $S = 7.3715$, $Q_g = -127.04$) for the standardized triad $b = (1, 1, 1)$, $\rho = (0.60, 0.60, 0.60)$, torsion $\ell = 0.25$, at operating coupling scale $\alpha = 0.10$ (with full $\alpha \in [0.03, 0.114]$ scaling and exact Arc-ODE verification documented in `REPORT.md`):

- **Leading Read channel ($\alpha^6$, remainder $O(\alpha^7)$):**
  $$\langle \Delta\theta_{\mathrm{na}} \rangle_{\T^2} = -\frac{3}{4} K (b_0 b_1 b_2)(\rho_0 \rho_1 \rho_2)\,\alpha^6 \cos\psi = -1.517 \times 10^{-4}\cos\psi\text{ rad}\quad(-159\,\mu\mathrm{rad}\text{ on real no-slip flow}).$$
- **Leading Write channel ($\alpha^5$, remainder $O(\alpha^6)$):**
  $$\kappa_3(\ell) = \ell\,\frac{K}{2S}(b_0 b_1 b_2)\bigl(\rho_0^2\rho_1^2 + \rho_0^2\rho_2^2 + \rho_1^2\rho_2^2\bigr)\,\alpha^5 = +6.174 \times 10^{-5}.$$

| Sub-Gate | Physical Observable | Paper Prediction at Design Point ($c = 0.10$, $\alpha = 0.10$) | Primary Sensor | Cycles ($N_{\mathrm{coh}}$ for $\mathrm{SNR} \ge 10$) |
|---|---|---|---|---:|
| **G4-01** | Triad coset return-angle modulation $\langle \Delta\theta_{\mathrm{na}}\rangle_{\T^2}(\psi)$ | $-151.7\,\mu\mathrm{rad}\cdot\cos\psi$ ($-159\,\mu\mathrm{rad}$ real NS flow) with $\alpha^6$ scaling and $O(\alpha^7)$ remainder ($R^2 \ge 0.95$ across $\psi \in [0, 2\pi)$) | Optical Vernier encoder ($2\,\mu\mathrm{rad}$) / Optical quadrature encoder ($10\,\mu\mathrm{rad}$) | **$1$ cycle** (Vernier, $\mathrm{SNR}_1 = 75.9$) / **$1$ cycle** (quadrature, $\mathrm{SNR}_1 = 15.2$) |
| **G4-02** | Co-mounted volume-matched $K = 0$ null cylinder return angle and write cumulant | $K = 0$, $Q_g = 0$, $D = 0$: zero leading read angle and zero leading write cumulant (Theorem A12(e)) | Optical encoder + ADS1256 differential channel against central cylinder | Matched $N_{\mathrm{coh}}$ ($1$–$66$ cycles); confirms noise-floor readout ($\mathrm{SNR} < 2.0$) |
| **G4-03** | Pairwise marginal blindness on $\T^2$ ($\rho_m = 0$ individually for $m = 0, 1, 2$) | Identically zero $\psi$-dependence for every pair and identically zero leading read $\Delta\theta_{\mathrm{na}}$ when any single mode vanishes (Theorem A12(d)(i, ii)) | Optical Vernier / quadrature encoder | Matched $N_{\mathrm{coh}}$ ($1$ cycle); confirms noise-floor readout ($\mathrm{SNR} < 2.0$) |
| **G4-04** | Shifted-amplitude connected third cumulant $\kappa_3(\ell)$ vs. unshifted canonical coordinates $B_m = A_m + b_m q$ | $\kappa_3^{\mathrm{sh}}(\ell) = +6.174 \times 10^{-5}$ with $\alpha^5$ scaling, opposite sign to Read via $Q_g = -K/S < 0$; unshifted canonical cumulant cancels to $O(\ell\alpha^6)$ (Theorem A12(d)(iii, iv)) | ADS1256 24-bit ADC ($21$-bit ENOB) reading MEMS differential pressure bridges | **$1$ cycle** (ADC floor, $\mathrm{SNR}_1 = 129.5$); **$66$ cycles** (narrowband MEMS floor, $50\text{ s}$ water / $31\text{ s}$ $\mathrm{MnCl}_2$); **$1{,}632$ cycles** (wideband MEMS, $12.8\text{ min}$ $\mathrm{MnCl}_2$) |

At half the coupling scale ($\alpha = 0.05$, deep inside the asymptotic regime where $\alpha^6$ drops $64\times$ and $\alpha^5$ drops $32\times$), the $c = 0.10$ optimum delivers $|\Delta\theta_{\mathrm{na}}| = 2.371\,\mu\mathrm{rad}$ (**$N_{\mathrm{coh}} = 72$ cycles** on the $2\,\mu\mathrm{rad}$ Vernier encoder, $34\text{ s}$ in $\mathrm{MnCl}_2$; $1{,}780$ cycles on the $10\,\mu\mathrm{rad}$ quadrature encoder) and $|\kappa_3(\ell)| = 1.929 \times 10^{-6}$ (**$N_{\mathrm{coh}} = 7$ cycles** at the 24-bit ADC floor, $3.3\text{ s}$ in $\mathrm{MnCl}_2$).
