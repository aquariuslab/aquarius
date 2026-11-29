# Aquarius Physical-Level GPU Simulation Package — Colab Pro+ Runbook

All simulation scripts in `sim/` are self-contained Python programs requiring only standard NumPy (CPU fallback) and PyTorch CUDA (pre-installed on Google Colab Pro+ L4 and A100 runtimes; zero external packages to install).

## Job 1 — Theorem A10 & A6 Triodos Fluid Logic (2D D2Q9 & 3D D3Q19 TRT-LBM)

- **Script:** `sim/triodos_lbm.py`
- **Colab Command (L4 or A100):**
  ```bash
  python3 sim/triodos_lbm.py --profile colab --out data/triodos_lbm_colab.json
  ```
- **Inputs (embedded defaults matching `cad/aquarius_benchtop.scad`):**
  - Prototype channel scale: $d = 2.0\text{ mm}$, $L = 11.0\text{ mm}$, central node $d_{\mathrm{node}} = 3.0\text{ mm}$, $120^\circ$ symmetric branches.
  - Working fluid: $1.5\,\mathrm{M}$ aqueous $\mathrm{MnCl}_2$ ($\rho = 1152\text{ kg/m}^3$, $\mu = 1.65\text{ mPa}\cdot\mathrm{s}$, $\chi_m = +2.74\times 10^{-4}$).
  - Linear low-Re logic swing: $\Delta P = 0.050\text{ Pa}$ ($\mathrm{Re}_d = 0.321$ in 3D, $0.855$ in 2D), fixed detector threshold $P_c = \Delta P / 2 = 0.025\text{ Pa}$, Theorem A6 Kelvin bias shift $\Delta P_B = +\Delta P / 3 = 0.01667\text{ Pa}$ ($B_{\mathrm{jun}} = 12.36\text{ mT}$, $\sigma_B = 1.5\text{ mm}$).
  - Colab mesh: 2D $d = 24$ cells ($\Delta x = 0.083\text{ mm}$, $N_{\mathrm{fluid}} \approx 9{,}100$); 3D $d = 16$ cells ($\Delta x = 0.125\text{ mm}$, $N_{\mathrm{fluid}} \approx 51{,}000$).
- **Expected Runtime:** $< 40\text{ s}$ on L4 / $< 20\text{ s}$ on A100 (FP64).
- **Expected Outputs (`data/triodos_lbm_colab.json`):**
  - 2D and 3D single-junction node levels settling onto $\{0, \Delta P/3, 2\Delta P/3\}$ within $< 0.5\%$ of $\Delta P$ across all four inputs $(a,b)\in\{0,1\}^2$.
  - Theorem A6 Kelvin body force shifting all four node levels by $+\Delta P/3$ at invariant bulk velocity ($< 1\%$ relative velocity difference), switching the fixed $P_c = \Delta P/2$ detector from exact $\operatorname{NAND}$ to exact $\operatorname{NOR}$ with $\approx \Delta P/6$ bilateral margin.
  - Two-junction restored gate chains passing $100\%$: Chain A ($\operatorname{NAND}\to\operatorname{NAND} = \operatorname{AND}$, 4/4), Chain B ($\operatorname{NOR}\to\operatorname{NOR} = \operatorname{OR}$, 4/4, identical geometry reprogrammed solely by the Kelvin field), and Chain C ($\operatorname{NOR}(\operatorname{NAND}(a,b), c)$, 8/8).

## Job 2 — Axisymmetric No-Slip Navier--Stokes Cavity & Direct A12 Read Verification

- **Scripts:** `sim/cavity_ns.py` (5-iteration drive study) and `sim/a12_read_from_ns.py` (final compensated $R_{\mathrm{cut}} = 15.32\text{ mm}, H_{\mathrm{cut}} = 30.64\text{ mm}$ flow + direct streamline-traced $K_{\mathrm{NS}}$ and A12 Read)
- **Command (CPU or Colab):**
  ```bash
  python3 sim/cavity_ns.py
  python3 sim/a12_read_from_ns.py
  ```
- **Expected Runtime:** $\approx 2.5\text{ min}$ CPU (already completed and verified locally).
- **Expected Outputs (`data/cavity_axisym_iterations.json`, `data/a12_read_from_ns.json`):**
  - Theorem A4 exact slip benchmark error $< 10^{-13}$.
  - Compensated no-slip cavity at $\mathrm{Re}_R = 3500$: $r_*^{\mathrm{sim}} = 10.614\text{ mm}$ ($+0.008\text{ mm}$ vs. $10.607\text{ mm}$), $\Delta p_{\mathrm{well}}^{\mathrm{sim}} = 1.88\text{ Pa}$ ($\mathrm{SNR}_1 = 37.6$ on $0.05\text{ Pa}$ MEMS), inner equal-area ratio $= 0.5020$, $\delta_{99,\mathrm{sim}} = 0.68\text{ mm}$, and direct streamline-traced $K_{\mathrm{NS}}$ matching Theorem A12 on $c = 0.12$ with single-cycle Vernier Read.

## Job 3 — Full 3D No-Slip Cavity ($\mathrm{Re}_R = 3500$) & Coupled $D_{12}$ Ring Channel Sweep

- **Script:** `sim/cavity_3d_ring_lbm.py`
- **Colab Command (A100 40GB/80GB recommended; L4 24GB supported):**
  ```bash
  python3 sim/cavity_3d_ring_lbm.py --profile colab --delta-comp-mm 0.32 --out data/cavity_3d_ring_colab.json
  ```
- **Inputs:**
  - Displacement-compensated prolate ellipsoid: $R_{\mathrm{cut}} = 15.32\text{ mm}$, $H_{\mathrm{cut}} = 30.64\text{ mm}$ ($\gamma = 2.00$), $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ at exact unclamped $\mathrm{Re}_R = 3500$ ($U = 0.334\text{ m/s}$).
  - Single 3D cavity grid: $\Delta x = 0.25\text{ mm}$ ($N_R = 61$, $N_{\mathrm{fluid}} \approx 1.9\times 10^6$, $\tau_+ = 0.5026$, 6,000 steps).
  - Coupled two-cell $D_{12}$ ring segment (pitch chord $46.59\text{ mm}$): $\Delta x = 0.40\text{ mm}$ ($N_{\mathrm{fluid}} \approx 8.5\times 10^5$, 4,500 steps), sweeping coupling channel diameter $d_{\mathrm{chan}} \in \{2.5, 3.0, 4.0\}\text{ mm}$.
- **Expected Runtime:** $\approx 3\text{--}5\text{ min}$ on A100 FP64 ($\approx 8\text{--}12\text{ min}$ on L4).
- **Expected Outputs (`data/cavity_3d_ring_colab.json`):**
  - Full 3D confirmation of $r_*^{\mathrm{3D}} = 10.61 \pm 0.05\text{ mm}$, $\Delta p_{\mathrm{well}}^{\mathrm{3D}} \approx 1.9\text{ Pa}$, equatorial $\delta_{99,\mathrm{3D}} \approx 0.7\text{ mm}$, azimuthal velocity distortion $< 1.5\%$ at the $+35^\circ$ sensor port for $d_{\mathrm{chan}} = 3.0\text{ mm}$, and inter-cavity hydraulic coupling flux verifying Theorem A9 ring coupling.
