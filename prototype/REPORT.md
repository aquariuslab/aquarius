# Aquarius Benchtop Prototype: Design and Simulation Report

**Date:** 28 November 2026  
**Code, GPU Jobs & Data:** [`scripts/a12_sweep.py`](scripts/a12_sweep.py), [`sim/triodos_lbm.py`](sim/triodos_lbm.py), [`sim/cavity_ns.py`](sim/cavity_ns.py), [`sim/a12_read_from_ns.py`](sim/a12_read_from_ns.py), [`sim/cavity_3d_ring_lbm.py`](sim/cavity_3d_ring_lbm.py), [`sim/drive_comparison_axisym.py`](sim/drive_comparison_axisym.py), [`sim/gate_energy_budget.py`](sim/gate_energy_budget.py), [`sim/fredkin_valve_design.py`](sim/fredkin_valve_design.py), [`sim/sub_landauer_search.py`](sim/sub_landauer_search.py), [`sim/controlled_swap_300k_search.py`](sim/controlled_swap_300k_search.py), [`sim/cooptimize_controlled_swap_300k.py`](sim/cooptimize_controlled_swap_300k.py), [`sim/a14_network_model.py`](sim/a14_network_model.py), [`sim/a15_s3_network_model.py`](sim/a15_s3_network_model.py), [`sim/acoustic_parametron.py`](sim/acoustic_parametron.py), [`sim/a15_6_hybrid_s3_and_envelope.py`](sim/a15_6_hybrid_s3_and_envelope.py), [`sim/speed_scaling_vs_size.py`](sim/speed_scaling_vs_size.py), [`sim/speed_scaling_regenerated_exact.py`](sim/speed_scaling_regenerated_exact.py), [`sim/frequency_channels_wdm.py`](sim/frequency_channels_wdm.py), [`sim/s18_0_ring12_commensurate.py`](sim/s18_0_ring12_commensurate.py), [`sim/s18_1_exact_hold_3to1.py`](sim/s18_1_exact_hold_3to1.py), [`sim/s18_3_micrometre_exact.py`](sim/s18_3_micrometre_exact.py), [`sim/s18_4_micro_wdm.py`](sim/s18_4_micro_wdm.py), [`sim/s18_5_static_2w.py`](sim/s18_5_static_2w.py), [`sim/s18_6_optical_io.py`](sim/s18_6_optical_io.py), [`jobs/triodos_3d_fine/run.py`](jobs/triodos_3d_fine/run.py), [`jobs/cavity_3d_re3500/run.py`](jobs/cavity_3d_re3500/run.py), [`jobs/drive_3d_compare/run.py`](jobs/drive_3d_compare/run.py), [`jobs/drive_3d_iter2/run.py`](jobs/drive_3d_iter2/run.py), [`jobs/swap_gate_3d/run.py`](jobs/swap_gate_3d/run.py), [`jobs/fredkin_3d/run.py`](jobs/fredkin_3d/run.py), [`jobs/sub_landauer_3d/run.py`](jobs/sub_landauer_3d/run.py), [`jobs/sub_landauer_3d/audit_energy_balance.py`](jobs/sub_landauer_3d/audit_energy_balance.py), [`jobs/coopt_controlled_swap_3d/run.py`](jobs/coopt_controlled_swap_3d/run.py), [`jobs/a14_network_3d/run.py`](jobs/a14_network_3d/run.py), [`jobs/a15_s3_high_alpha_3d/run.py`](jobs/a15_s3_high_alpha_3d/run.py), [`jobs/parametron_2w0_3d/run.py`](jobs/parametron_2w0_3d/run.py), [`jobs/speed_scaling_3d/run.py`](jobs/speed_scaling_3d/run.py), [`jobs/freq_channels_3d/run.py`](jobs/freq_channels_3d/run.py), [`jobs/s18_0_ring12_3d/run.py`](jobs/s18_0_ring12_3d/run.py), [`jobs/s18_1_hold_3to1_3d/run.py`](jobs/s18_1_hold_3to1_3d/run.py), [`jobs/s18_2_n7_n9_fix_3d/run.py`](jobs/s18_2_n7_n9_fix_3d/run.py), [`jobs/s18_3_micro_cells_3d/run.py`](jobs/s18_3_micro_cells_3d/run.py), [`cad/aquarius_benchtop.scad`](cad/aquarius_benchtop.scad), [`DESIGN.md`](DESIGN.md)

---

## 1. Summary of the Design and GPU Verification

Our independent implementation of the Theorem A12 paired circulation chart (`scripts/a12_sweep.py`) computes the full $8 \times 7$ table for $K(\gamma, c)$, satisfies the reciprocity identity $Q_g = -K/S$ to relative residual $3.23 \times 10^{-13}$ across the entire grid, verifies $(m_p, R, H_{\mathrm{cav}})$ scale invariance to relative error $4.85 \times 10^{-13}$, and verifies the `verify.py` reference shells ($a \in \{0.15, 0.30, 0.42\}$) to $< 6 \times 10^{-12}$ absolute error.

Four quantitative findings establish the finalized benchtop optimum **$(R_{\mathrm{eff}} = 15.00\text{ mm},\ R_{\mathrm{cut}} = 15.32\text{ mm},\ H_{\mathrm{cut}} = 30.64\text{ mm},\ \gamma = 2.00,\ c = 0.10,\ d_{\mathrm{chan}} = 3.00\text{ mm},\ \mathrm{Re}_R = 3500)$**:

1. **The paper's exact shape constant $K$ and write prefactor $Q_g = -K/S$ grow sharply with aspect ratio $\gamma$ and outer-shell proximity.** At $(\gamma = 0.75, c = 0.1875)$, Theorem A12 gives $K = 0.4255$; moving outward to $c = 0.05$ at $\gamma = 0.75$ raises $K$ to $789.4$ and $Q_g$ to $-185.8$. Under Theorem A12(d)(iii), the write amplitude factor is $(\rho_0^2\rho_1^2 + \rho_0^2\rho_2^2 + \rho_1^2\rho_2^2) = 3\rho^4 = 0.3888$ at $\rho = 0.60$.
2. **Boundary-layer displacement compensation restores exact Theorem A4 core geometry.** Axisymmetric no-slip Navier--Stokes CFD at $\mathrm{Re}_R = 3500$ (`sim/cavity_ns.py`) reveals an inward Prandtl--Batchelor core shift of $\delta_{\mathrm{disp}} = 0.32\text{ mm}$. Expanding the milled cavity wall to $R_{\mathrm{cut}} = 15.32\text{ mm}, H_{\mathrm{cut}} = 30.64\text{ mm}$ inside the same $240 \times 80\text{ mm}$ cast PMMA stack locks the midplane pressure minimum to $r_* = 10.614\text{ mm}$ (axisymmetric, $+0.008\text{ mm}$) and $10.694\text{ mm}$ (full 3D GPU at $\mathrm{Re}_R = 3410$, $+0.088\text{ mm}$), while adding $+0.32\text{ mm}$ of wall clearance to every core shell.
3. **Full 3D GPU CFD at $\mathrm{Re}_R = 3410$ identifies $c = 0.10$ as the sharp outermost wall-clear shell.** Across $1.372\times 10^6$ fluid nodes on dual Tesla T4 GPUs (`jobs/cavity_3d_re3500/`), the real 3D equatorial boundary layer measures $\delta_{99,\mathrm{3D}} = 1.096\text{ mm}$ (within $2.0\%$ of Mangler--Thwaites $1.074\text{ mm}$) with downward peak velocity at $r_{\mathrm{peak}}^{\mathrm{3D}} = 14.201\text{ mm}$. Moving the measured shell from $c = 0.12$ to **$c = 0.10$** ($r_{\mathrm{out}} = 14.129\text{ mm}$, $d_{\mathrm{wall}} = 1.191\text{ mm} = 1.09\,\delta_{99,\mathrm{3D}}$, $+0.072\text{ mm}$ inside $r_{\mathrm{peak}}^{\mathrm{3D}}$, 3D velocity fidelity $0.953$, coupled-ring port distortion $0.142\%$ at $d_{\mathrm{chan}} = 3.00\text{ mm}$) raises $K$ by **$2.65\times$** to **$K = 936.50$** (real no-slip $K_{\mathrm{NS}} = 980.61$, $2{,}201\times$ the $(\gamma = 0.75, c = 0.1875)$ reference point), delivering **single-cycle Read ($N_{\mathrm{coh}} = 1$) on both encoders** and cutting narrowband MEMS Write averaging $5.8\times$ to **$N_{\mathrm{coh}} = 66$ cycles ($31\text{ s}$ in $\mathrm{MnCl}_2$)**. Stepping further to $c = 0.09$ ($r_{\mathrm{out}} = 14.230\text{ mm}$) crosses past $r_{\mathrm{peak}}^{\mathrm{3D}}$, drops below $1.00\,\delta_{99,\mathrm{3D}}$ ($0.995$), and increases coupled-ring port distortion $11\times$ to $1.596\%$.
4. **Full 3D fine-grid GPU triodos simulation confirms physical-level logic computation.** On dual Tesla T4 GPUs (`jobs/triodos_3d_fine/`, $d = 16$ cells in 3D, $52{,}634$ fluid nodes), the unbiased triodos settles to $0, \Delta P/3, 2\Delta P/3$ within **$0.681\%\,\Delta P$**, live Theorem A6 Kelvin body forcing at $B = 12.36\text{ mT}$ switches $\operatorname{NAND}\to\operatorname{NOR}$ within **$1.817\%\,\Delta P$** ($3.1\times$ tighter than coarse 3D) with bulk velocity invariance $2.37\times 10^{-2}$ ($4.8\times$ tighter), and all three cascaded two-junction chains ($\operatorname{AND}$, $\operatorname{OR}$, and 3-input $\operatorname{NOR}(\operatorname{NAND}(a,b),c)$) pass $100\%$.

---

## 2. Paper-Exact Sweep Tables

All scalars are evaluated by midpoint quadrature on the paired circulation chart of Definition 7.2 and Theorem A12(b) ($N = 4096$; convergence vs. $N = 8192$ is $2.44 \times 10^{-6}$ relative at $c = 0.01, \gamma = 3.00$) in normalized units ($m_p = 1, R = 1, H = \gamma$). Under any physical scaling $\lambda = \sqrt{m_p}\,R$ at fixed $\gamma$: $K$ is invariant, $S \propto \lambda$, $Q_g = -K/S \propto \lambda^{-1}$, and $D \propto \lambda$.

### Table 2.1 — Shape Constant $K(\gamma, c)$ (Scale-Invariant)

| aspect $\gamma = H/R$ | $c = 0.1875$ | $c = 0.12$ | **$c = 0.10$** | $c = 0.08$ | $c = 0.05$ | $c = 0.03$ | $c = 0.02$ | $c = 0.01$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.0730 | 3.216 | 8.657 | 24.24 | 144.9 | 732.3 | 2,314.5 | 14,037 |
| 0.45 | 0.1398 | 6.094 | 16.33 | 45.49 | 268.9 | 1,343.8 | 4,210.1 | 25,184 |
| 0.60 | 0.2512 | 10.87 | 29.06 | 80.63 | 473.1 | 2,344.3 | 7,297.9 | 43,201 |
| 0.75 | 0.4255 | 18.33 | 48.88 | 135.3 | 789.4 | 3,888.1 | 12,046 | 70,740 |
| 1.00 | 0.9179 | 39.33 | 104.7 | 288.8 | 1,674.9 | 8,192.9 | 25,241 | 146,816 |
| 1.50 | 3.161 | 134.7 | 357.6 | 983.9 | 5,668.3 | 27,517 | 84,243 | 484,650 |
| **2.00** | 8.308 | 353.1 | **936.5** | 2,573.3 | 14,778 | 71,472 | 218,123 | 1,247,720 |
| 3.00 | 35.58 | 1,509.1 | 3,998.0 | 10,972 | 62,836 | 302,877 | 921,677 | 5,244,347 |

### Table 2.2 — Paired Full-Turn Arc Length $S(\gamma, c)$

| aspect $\gamma = H/R$ | $c = 0.1875$ | $c = 0.12$ | **$c = 0.10$** | $c = 0.08$ | $c = 0.05$ | $c = 0.03$ | $c = 0.02$ | $c = 0.01$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 1.331 | 2.038 | 2.241 | 2.450 | 2.801 | 3.091 | 3.276 | 3.529 |
| 0.45 | 1.554 | 2.373 | 2.605 | 2.845 | 3.242 | 3.565 | 3.768 | 4.042 |
| 0.60 | 1.799 | 2.742 | 3.008 | 3.281 | 3.730 | 4.091 | 4.316 | 4.615 |
| 0.75 | 2.059 | 3.133 | 3.435 | 3.744 | 4.249 | 4.652 | 4.901 | 5.228 |
| 1.00 | 2.513 | 3.817 | 4.182 | 4.554 | 5.159 | 5.637 | 5.928 | 6.306 |
| 1.50 | 3.463 | 5.253 | 5.750 | 6.257 | 7.075 | 7.714 | 8.099 | 8.589 |
| **2.00** | 4.443 | 6.736 | **7.372** | 8.018 | 9.059 | 9.867 | 10.35 | 10.96 |
| 3.00 | 6.447 | 9.767 | 10.69 | 11.62 | 13.12 | 14.28 | 14.96 | 15.83 |

### Table 2.3 — Reciprocity Scalar $Q_g(\gamma, c) = -K/S$

| aspect $\gamma = H/R$ | $c = 0.1875$ | $c = 0.12$ | **$c = 0.10$** | $c = 0.08$ | $c = 0.05$ | $c = 0.03$ | $c = 0.02$ | $c = 0.01$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | -0.0549 | -1.578 | -3.864 | -9.891 | -51.72 | -236.9 | -706.6 | -3,977.6 |
| 0.45 | -0.0900 | -2.568 | -6.270 | -15.99 | -82.96 | -377.0 | -1,117.3 | -6,230.0 |
| 0.60 | -0.1396 | -3.965 | -9.661 | -24.58 | -126.8 | -573.0 | -1,690.9 | -9,360.4 |
| 0.75 | -0.2067 | -5.849 | -14.23 | -36.13 | -185.8 | -835.8 | -2,457.9 | -13,531 |
| 1.00 | -0.3653 | -10.30 | -25.03 | -63.42 | -324.7 | -1,453.4 | -4,257.5 | -23,281 |
| 1.50 | -0.9127 | -25.64 | -62.18 | -157.2 | -801.1 | -3,567.1 | -10,402 | -56,428 |
| **2.00** | -1.870 | -52.43 | **-127.0** | -320.9 | -1,631.4 | -7,243.8 | -21,074 | -113,842 |
| 3.00 | -5.519 | -154.5 | -374.1 | -944.3 | -4,790.1 | -21,216 | -61,590 | -331,377 |

### Table 2.4 — Primitive-Variation Scalar $D(\gamma, c) = -\int_0^S \chi(s)\,\mathrm{d}s$

| aspect $\gamma = H/R$ | $c = 0.1875$ | $c = 0.12$ | **$c = 0.10$** | $c = 0.08$ | $c = 0.05$ | $c = 0.03$ | $c = 0.02$ | $c = 0.01$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.0321 | 0.4126 | 0.7859 | 1.517 | 4.600 | 12.14 | 23.73 | 65.94 |
| 0.45 | 0.0512 | 0.6513 | 1.237 | 2.376 | 7.144 | 18.68 | 36.27 | 99.68 |
| 0.60 | 0.0779 | 0.9864 | 1.868 | 3.580 | 10.70 | 27.80 | 53.69 | 146.4 |
| 0.75 | 0.1139 | 1.436 | 2.716 | 5.194 | 15.46 | 39.97 | 76.91 | 208.4 |
| 1.00 | 0.1987 | 2.497 | 4.713 | 8.993 | 26.63 | 68.49 | 131.2 | 352.8 |
| 1.50 | 0.4908 | 6.139 | 11.57 | 22.02 | 64.86 | 165.8 | 316.0 | 842.1 |
| **2.00** | 1.001 | 12.49 | **23.51** | 44.70 | 131.3 | 334.7 | 636.2 | 1,687.8 |
| 3.00 | 2.943 | 36.67 | 68.97 | 131.0 | 384.0 | 975.6 | 1,850.4 | 4,887.2 |

### Table 2.5 — Exact Arc-ODE Asymptotic & Weak-Coupling Purity Verification at $(\gamma = 2.00, c = 0.10)$

Integrating the paper's exact arc-parametrized Hamiltonian ODE (Theorem A12(a), eq. (499)) in cancellation-free perturbation and variational tangent form directly on the paired circulation chart verifies every asymptotic law:

- **Asymptotic slopes ($\alpha \in \{5\times 10^{-4}, 10^{-3}\}$):** Read slope $= 6.0000$ (theory $6.0$), Write slope $= 5.0000$ (theory $5.0$); at $c = 0.12$ with unit seam weights: Read $= 5.9993$ (remainder $7.053$), Write $= 4.9947$ (remainder $6.043$, unshifted $8.772$).
- **Sign opposition:** $\Delta\theta_{\mathrm{na}}(\psi = 0) < 0$ and $\partial_\ell\kappa_3^{\mathrm{sh}}(0) > 0$.
- **Pairwise blindness ($\rho_m = 0$ individually):** $\max |\langle\Delta\theta_{\mathrm{na}}\rangle_{\T^2}| = 1.29 \times 10^{-26}\text{ rad}$.
- **Constant-inertia control ($K = Q_g = D = 0$):** algebraic residual $\max(|K|, |Q_g|, |D|) = 5.33 \times 10^{-15}$; Arc-ODE read $= 0.0\text{ rad}$.

In the weak-coupling regime ($b = (0.05, 0.05, 0.05)$ at fixed seam drive $b_m \rho_m = 0.60$, slow modes $\omega_m S = (0.10, 0.13, 0.18)$) at the finalized $(\gamma = 2.00, c = 0.10)$ optimum, the exact Arc-ODE tracks the leading Theorem A12(d) formulas with sub-percent read remainder and $< 0.05\%$ canonical unshifted leakage across the full band:

| $\alpha$ | Leading Read $|\Delta\theta_{\mathrm{na}}|$ (rad) | Read Remainder $\eta_R$ | Leading Write $|\partial_\ell\kappa_3(0)|$ | Write Remainder $\eta_W$ | Unshifted / Shifted | $\max(2\alpha^2 |\Delta E_{\mathrm{int}}|)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.03 | $1.106 \times 10^{-7}$ | 0.19% | $1.200 \times 10^{-5}$ | 1.12% | 0.004% | $1.94 \times 10^{-4}$ |
| 0.05 | $2.371 \times 10^{-6}$ | 0.47% | $1.544 \times 10^{-4}$ | 2.19% | 0.012% | $1.49 \times 10^{-3}$ |
| 0.08 | $3.977 \times 10^{-5}$ | 0.88% | $1.619 \times 10^{-3}$ | 0.07% | 0.030% | $9.72 \times 10^{-3}$ |
| **0.10** | **$1.517 \times 10^{-4}$** | **0.91%** | **$4.939 \times 10^{-3}$** | **7.76%** | **0.044%** | **$2.36 \times 10^{-2}$** |

### Table 2.6 — Sensor SNR and Required Coherent Cycles ($N_{\mathrm{coh}}$ for $\mathrm{SNR} \ge 10$) at Final Optimum $(\gamma = 2.00, c = 0.10)$

Evaluated from Theorem A12(d) for the standardized triad $b = (1, 1, 1)$, $\rho = (0.60, 0.60, 0.60)$, $\ell = 0.25$ across all three benchtop sensor classes: optical Vernier encoder ($2\,\mu\mathrm{rad}$), optical quadrature encoder ($10\,\mu\mathrm{rad}$), ADS1256 24-bit ADC ($21$-bit ENOB, $\sigma = 2^{-21} = 4.77 \times 10^{-7}$), and MEMS differential pressure sensors ($125\text{ Pa}$ FS, $0.01\text{ Pa}$ narrowband / $0.05\text{ Pa}$ wideband RMS, scaled by $\sqrt{3}\rho^2 = 0.6235$ for the triple-cumulant estimator):

| $\alpha$ | $|\Delta\theta_{\mathrm{na}}|$ (rad) | $N_{\mathrm{coh}}$ Vernier ($2\,\mu\mathrm{rad}$) | $N_{\mathrm{coh}}$ Quad ($10\,\mu\mathrm{rad}$) | $|\kappa_3(\ell)|$ | $N_{\mathrm{coh}}$ ADC (21-bit) | $N_{\mathrm{coh}}$ MEMS NB ($0.01\text{ Pa}$) | $N_{\mathrm{coh}}$ MEMS WB ($0.05\text{ Pa}$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.030 | $1.106 \times 10^{-7}$ | 32,702 | 817,531 | $1.500 \times 10^{-7}$ | 1,011 | 11,054,140 | 276,353,483 |
| 0.050 | $2.371 \times 10^{-6}$ | **72** | 1,780 | $1.929 \times 10^{-6}$ | **7** | 66,841 | 1,671,004 |
| 0.080 | $3.977 \times 10^{-5}$ | **1** | **7** | $2.023 \times 10^{-5}$ | **1** | 608 | 15,198 |
| **0.100** | **$1.517 \times 10^{-4}$** | **1** | **1** | **$6.174 \times 10^{-5}$** | **1** | **66** | **1,632** |
| 0.114 | $3.330 \times 10^{-4}$ | 1 | 1 | $1.189 \times 10^{-4}$ | 1 | 18 | 441 |

---

## 3. Aspect Ratio and Wall Boundary-Layer Baseline

### Table 3.1 — Analytical Mangler--Thwaites Boundary Layer Across Aspect Ratio ($R = 15.0\text{ mm}$, $\mathrm{Re}_R = 3500$)

At fixed $\mathrm{Re}_R = 3500$ ($U = 0.208\text{ m/s}$ in DI water, $U = 0.334\text{ m/s}$ in $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$), the axisymmetric Mangler--Thwaites integral along $\partial\Omega$ predicts $\delta_{99,\mathrm{eq}}(\gamma)$ and sets the uncompensated clear shell $c_{\mathrm{clear}}(\gamma)$ before wall displacement compensation ($\delta_{\mathrm{comp}} = +0.32\text{ mm}$):

| $\gamma$ | $H$ (mm) | Stack (mm) | $\delta^*_{\mathrm{eq}}$ (mm) | $\delta_{99,\mathrm{eq}}$ (mm) | $\mathrm{Re}_L$ | Uncomp. $c_{\mathrm{clear}}$ | $K(c_{\mathrm{clear}})$ | $K/S$ | $\Delta p_{\mathrm{well}}$ Water (Pa) | $\Delta p_{\mathrm{well}}$ $\mathrm{MnCl}_2$ (Pa) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.75 | 11.25 | 42.5 | 0.296 | 0.847 | 4,835 | 0.0977 | 54.88 | 15.82 | 9.62 | 28.50 |
| 1.00 | 15.00 | 50.0 | 0.298 | 0.851 | 5,498 | 0.0981 | 115.01 | 27.28 | 5.41 | 16.03 |
| 1.25 | 18.75 | 57.5 | 0.314 | 0.898 | 6,204 | 0.1027 | 176.69 | 36.07 | 3.46 | 10.26 |
| 1.50 | 22.50 | 65.0 | 0.335 | 0.956 | 6,941 | 0.1082 | 239.88 | 43.24 | 2.40 | 7.13 |
| 1.75 | 26.25 | 72.5 | 0.355 | 1.015 | 7,701 | 0.1137 | 304.73 | 49.39 | 1.77 | 5.23 |
| **2.00** | **30.00** | **80.0** | **0.376** | **1.074** | **8,477** | **0.1190** | **370.82** | **54.79** | **1.35** | **4.02** |
| 2.25 | 33.75 | 87.5 | 0.396 | 1.131 | 9,267 | 0.1241 | 437.47 | 59.57 | 1.07 | 3.17 |
| 2.50 | 37.50 | 95.0 | 0.415 | 1.186 | 10,068 | 0.1288 | 503.89 | 63.79 | 0.87 | 2.57 |
| 3.00 | 45.00 | 110.0 | 0.452 | 1.291 | 11,694 | 0.1376 | 633.09 | 70.73 | 0.60 | 1.78 |

Compensating the milled cavity wall by $+0.32\text{ mm}$ ($R_{\mathrm{cut}} = 15.32\text{ mm}, H_{\mathrm{cut}} = 30.64\text{ mm}$) at $\gamma = 2.00$ increases the equatorial wall clearance of every inviscid core shell by $+0.32\text{ mm}$, shifting the wall-clear optimum outward from $c = 0.12$ to **$c = 0.10$** as verified in full 3D GPU simulation (Section 7).

---

## 4. Predicted Gate Signals at the Finalized $c = 0.10$ Optimum (G1–G4)

| Gate | Observable | Paper Prediction ($R_{\mathrm{eff}} = 15.0\text{ mm}, R_{\mathrm{cut}} = 15.32\text{ mm}, \gamma = 2.0, c = 0.10$) | Sensor | Required $N_{\mathrm{coh}}$ ($\mathrm{SNR} \ge 10$) |
|---|---|---|---|---:|
| **G1-01** | Midplane pressure well $r_*$, $\Delta p_{\mathrm{well}}$ | $r_* = 10.607\text{ mm}$ (3D GPU $10.694\text{ mm}$); $\Delta p_{\mathrm{well}} = 1.35\text{ Pa}$ (water) / $4.02\text{ Pa}$ ($\mathrm{MnCl}_2$, 3D GPU $6.09\text{ Pa}$); $p(r_{\mathrm{out}}) - p(r_*) = 0.81\text{ Pa}$ (water) / $2.41\text{ Pa}$ ($\mathrm{MnCl}_2$) | MEMS diff. ($0.05\text{ Pa}$ RMS) | $1$ cycle ($100$ cycles for $\pm 0.08\text{ mm}$ on $r_*$) |
| **G1-02** | Equal-area flow split | Inner disc / outer annulus area $= 353.43\text{ mm}^2$ each; $Q_+ + Q_- = 0$ (3D GPU split $0.4924$) | Optical PIV ($10\,\mu\mathrm{m}$ tracers) | $10$ turns ($7.5\text{ s}$ water / $4.7\text{ s}$ $\mathrm{MnCl}_2$) |
| **G2-01** | Triodos carry-trit plateaus | $0.0, 10.0, 20.0\text{ Pa}$ ($\Delta P = 30.0\text{ Pa}$); 3D fine GPU max error $0.681\%\,\Delta P$ | MEMS diff. at triodos node | $1$ cycle ($\mathrm{SNR}_1 = 200$) |
| **G2-02** | $\operatorname{NOR}\leftrightarrow\operatorname{NAND}$ Kelvin bias | Peak margin $\delta_{\max} = 5.0\text{ Pa}$; $\Delta B^2 = 0.0917\text{ T}^2$ ($B = 0.303\text{ T}$ at $30\text{ Pa}$; $12.36\text{ mT}$ at $0.05\text{ Pa}$, 3D fine GPU max err $1.817\%\,\Delta P$) | MEMS diff. + DAC8562 coil | $1$ cycle ($100\sigma$ margin) |
| **G2-03** | Mordell $\mathrm{Fin}\,3\times\mathrm{Fin}\,4$ phase margin | Uniform tolerance $|\delta| < 1/8$ turn ($3\times$ undivided $1/24$) | Optical encoders + hardware CRT LUT | $10^6$ ticks ($\mathrm{BER} < 10^{-6}$) |
| **G3-01** | Thermomagnetic vorticity sign flip | $\Delta P_K = 2.20\text{ Pa}$, $|\nabla\times\mathbf{f}_K|(r_*) = 3{,}449\text{ N/m}^4$ at $\Delta T = 30\text{ K}$, $\Delta|\mathbf{B}|^2 = 0.20\text{ T}^2$ | Optical encoders + 4$\times$ PT1000 | $10$ turns per polarity |
| **G3-02** | Carnot bound compliance | $\eta = \Delta_w/\Delta_h < 1 - T_C/T_H = 0.0943$ ($T_H = 318\text{ K}, T_C = 288\text{ K}$) | PT1000 + TEC power + ADS1256 | $100$ thermal frames |
| **G4-01** | Triad coset Read ($\alpha = 0.10$) | $\langle\Delta\theta_{\mathrm{na}}\rangle_{\T^2} = -151.7\,\mu\mathrm{rad}\cos\psi$ ($-159\,\mu\mathrm{rad}$ real NS flow; $\alpha^6$, rem $O(\alpha^7)$) | Vernier ($2\,\mu\mathrm{rad}$) / Quad ($10\,\mu\mathrm{rad}$) | **$1$ cycle** (Vernier, $\mathrm{SNR}_1 = 75.9$) / **$1$ cycle** (Quad, $\mathrm{SNR}_1 = 15.2$) |
| **G4-02** | $K = 0$ volume-matched null cylinder | $K = Q_g = D = 0$; noise-floor output ($\mathrm{SNR} < 2.0$) | Optical encoder + ADS1256 | $1$–$66$ cycles |
| **G4-03** | Pairwise blindness ($\rho_m = 0$) | Zero $\psi$-modulation and zero leading read ($\mathrm{SNR} < 2.0$) | Optical encoder | $1$ cycle |
| **G4-04** | Shifted connected Write ($\alpha = 0.10, \ell = 0.25$) | $\kappa_3^{\mathrm{sh}} = +6.174\times 10^{-5}$ ($\alpha^5$, opposite sign via $Q_g = -K/S$); unshifted cancels to $O(\ell\alpha^6)$ | ADS1256 (21-bit) + MEMS NB ($0.01\text{ Pa}$) | **$1$ cycle** (ADC, $\mathrm{SNR}_1 = 129.5$) / **$66$ cycles** (MEMS NB, $31\text{ s}$ $\mathrm{MnCl}_2$) / **$1{,}632$ cycles** (MEMS WB, $12.8\text{ min}$) |

At half the coupling scale ($\alpha = 0.05$), G4-01 Read delivers $|\Delta\theta_{\mathrm{na}}| = 2.371\,\mu\mathrm{rad}$ ($N_{\mathrm{coh}} = 72$ cycles Vernier, $34\text{ s}$ in $\mathrm{MnCl}_2$) and G4-04 Write delivers $|\kappa_3| = 1.929 \times 10^{-6}$ ($N_{\mathrm{coh}} = 7$ cycles at the 24-bit ADC floor, $3.3\text{ s}$ in $\mathrm{MnCl}_2$).

---

## 5. Physical-Level Fluid Computation: Theorem A10 Junction, A6 Kelvin Bias, and Two-Junction Gate Chains (Local & Kaggle Dual-T4 GPU)

The self-contained GPU/CPU Two-Relaxation-Time Lattice Boltzmann solver ([`sim/triodos_lbm.py`](sim/triodos_lbm.py) local; [`jobs/triodos_3d_fine/run.py`](jobs/triodos_3d_fine/run.py) on Kaggle dual Tesla T4 GPUs) simulates the exact prototype triodos geometry ($d = 2.0\text{ mm}$, $L = 11.0\text{ mm}$, central node $d_{\mathrm{node}} = 3.0\text{ mm}$, $120^\circ$ symmetric branches in $1.5\,\mathrm{M}$ aqueous $\mathrm{MnCl}_2$) using FP64 TRT collision ($\Lambda = 3/16$), second-order Bouzidi curved wall bounce-back, Guo--Zheng--Shi orientation-invariant pressure boundaries, and live Guo second-order body forcing for the static Theorem A6 Kelvin force $\mathbf{f}_K = \frac{\chi_m}{2\mu_0}\nabla|\mathbf{B}|^2$ ($\sigma_B = 2.0\text{ mm}$).

At logic swing $\Delta P = 0.050\text{ Pa}$, both 2D and 3D flows remain deep inside the linear Stokes--Poiseuille regime ($\mathrm{Re}_d = 0.68$ in fine 3D, $1.35$ in fine 2D). Fixed threshold $P_c = \Delta P/2 = 0.025\text{ Pa}$ evaluates $\operatorname{NAND}$ at zero bias and switches to $\operatorname{NOR}$ under the live spatial Kelvin field $B_{\mathrm{jun}} = 12.36\text{ mT}$ ($\Delta P_B = +\Delta P/3$).

### Table 5.1 — Single Junction Measured Node Pressures: Local Coarse vs. Kaggle Dual-T4 Fine Profile (`jobs/triodos_3d_fine/kaggle-output/triodos_3d_fine_results.json`, $654.2\text{ s}$ total on 2$\times$ Tesla T4)

| Input $(a, b)$ | Paper Exact | Local 2D ($d=12$) | GPU Fine 2D ($d=24$, $\Delta x = 0.083\text{ mm}$) | Local 3D ($d=8$) | **GPU Fine 3D ($d=16$, $\Delta x = 0.125\text{ mm}$, $52{,}634$ nodes)** | Bit |
|---|---:|---:|---:|---:|---:|---:|
| **Unbiased $(0, 0)$** | 0.0000 | 0.000000 | 0.000000 | 0.000000 | **0.000000** ($0.000\%$) | **1** ($\operatorname{NAND}$) |
| **Unbiased $(0, 1)$** | 0.3333 | 0.334301 | 0.328303 | 0.333136 | **0.330769** ($0.256\%$) | **1** ($\operatorname{NAND}$) |
| **Unbiased $(1, 0)$** | 0.3333 | 0.338479 | 0.349762 | 0.335492 | **0.340141** ($0.681\%$) | **1** ($\operatorname{NAND}$) |
| **Unbiased $(1, 1)$** | 0.6667 | 0.670463 | 0.675838 | 0.668140 | **0.670354** ($0.369\%$) | **0** ($\operatorname{NAND}$) |
| **A6 Biased $(0, 0)$** | 0.3333 | 0.337247 | 0.334290 | 0.386859 | **0.344693** ($1.136\%$) | **1** ($\operatorname{NOR}$) |
| **A6 Biased $(0, 1)$** | 0.6667 | 0.671572 | 0.662589 | 0.719998 | **0.675466** ($0.880\%$) | **0** ($\operatorname{NOR}$) |
| **A6 Biased $(1, 0)$** | 0.6667 | 0.675764 | 0.684055 | 0.722386 | **0.684838** ($1.817\%$) | **0** ($\operatorname{NOR}$) |
| **A6 Biased $(1, 1)$** | 1.0000 | 1.007740 | 1.010132 | 1.055022 | **1.015051** ($1.505\%$) | **0** ($\operatorname{NOR}$) |

**Grid-refinement convergence on Kaggle dual T4:**
- **3D Unbiased trit accuracy:** Maximum deviation across all four inputs is **$0.681\%$ of $\Delta P$** ($24.5\times$ tighter than the $16.67\%$ bilateral margin).
- **3D Live Theorem A6 Kelvin switching:** Refining 3D from $\Delta x = 0.25\text{ mm}$ ($6$ cells per $\sigma_B$) to $\Delta x = 0.125\text{ mm}$ ($16$ cells across $d$, $16$ cells per $\sigma_B$) reduces the live A6 biased pressure error by **$3.07\times$** (from $5.572\%\,\Delta P$ down to **$1.817\%\,\Delta P$**) and tightens Theorem A6 bulk-velocity invariance by **$4.82\times$** (from $1.14 \times 10^{-1}$ down to **$2.366 \times 10^{-2}$**; fine 2D velocity invariance reaches **$2.520 \times 10^{-3}$**).

### Table 5.2 — Two Junctions in Series with Restored Output ($P_{\mathrm{rest}} = P_0 + y_1\Delta P$) on Kaggle Dual-T4 Fine Profile

All three cascaded fluid logic chains execute end-to-end across independent Navier--Stokes LBM domains with $100\%$ truth-table agreement:

| Chain | Physical Configuration | Inputs Tested | GPU Fine 2D Stage-2 ($P_{j2}/\Delta P$) | GPU Fine 3D Stage-2 ($P_{j2}/\Delta P$) | Pass Rate |
|---|---|---:|---|---|---:|
| **Chain A: $\operatorname{AND}(a,b)$** | $\operatorname{NAND}(\operatorname{NAND}(a,b),\operatorname{NAND}(a,b))$ (coils off) | 4 / 4 | $\{0.6758, 0.6758, 0.6758, 0.0000\}$ | $\{0.6704, 0.6704, 0.6704, 0.0000\}$ | **4 / 4** |
| **Chain B: $\operatorname{OR}(a,b)$** | $\operatorname{NOR}(\operatorname{NOR}(a,b),\operatorname{NOR}(a,b))$ (coils energized; identical plumbing) | 4 / 4 | $\{1.0101, 0.3343, 0.3343, 0.3343\}$ | $\{1.0151, 0.3447, 0.3447, 0.3447\}$ | **4 / 4** |
| **Chain C: $\operatorname{NOR}(\operatorname{NAND}(a,b), c)$** | Mixed 2-stage cascade exercising all 3 trit levels in Stage 2 | 8 / 8 | $\{0.6841, 1.0101, \dots, 0.3343, 0.6626\}$ | $\{0.6848, 1.0151, \dots, 0.3447, 0.6755\}$ | **8 / 8** |

---

## 6. Iterative No-Slip Cavity Optimization and Kaggle Dual-T4 Full 3D $\mathrm{Re}_R = 3500$ Ring Verification

To perfect the prototype geometry in simulation before machining, [`sim/cavity_ns.py`](sim/cavity_ns.py) first solves the exact boundary-fitted axisymmetric incompressible Navier--Stokes equations inside the prolate ellipsoid ($\gamma = 2.00$, $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$, $\mathrm{Re}_R = 3500$) using the singularity-free potential formulation $\psi = r^2\Phi$, $\omega_\phi = r\eta$, $\Delta_5\Phi = -\eta$ with radial $\tanh$ boundary-layer clustering ($64 \times 40$ nodes, $\ge 20$ cells inside the wall layer). The exact Theorem A4 slip benchmark matches analytically to **$1.545 \times 10^{-14}$**.

### Table 6.1 — Axisymmetric CFD Design Iteration Log (`data/cavity_axisym_iterations.json`, `data/cavity_axisym_compensated.json`)

| Iteration | Cavity Wall $R_{\mathrm{cut}}$ (mm) | Drive Curl Profile $(\nabla\times\mathbf{f})_\phi / r$ | $\mathrm{Re}_R$ | $r_*^{\mathrm{sim}}$ (mm) | Err vs. $10.607\text{ mm}$ | $\Delta p_{\mathrm{well}}^{\mathrm{sim}}$ (Pa) | Inner Area Ratio | $\delta_{99,\mathrm{sim}}$ (mm) | Shell $c=0.10$ $r_{\mathrm{out}}^{\mathrm{NS}}$ (mm) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Iter 1** | 15.00 | Uniform A7 linear-$r$ ($1$) | 3392 | 10.375 | $-0.231$ | 1.75 | 0.4799 | 0.69 | 13.840 |
| **Iter 2** | 15.00 | Coaxial N52 ring ($1 + 2u^2$) | 3390 | 10.379 | $-0.228$ | 1.75 | 0.4802 | 0.69 | 13.842 |
| **Iter 3** | 15.00 | Outer-boosted N52 ($1 + 4u^2 + 4u^4$) | 3388 | 10.382 | $-0.224$ | 1.76 | 0.4805 | 0.69 | 13.844 |
| **Iter 4** | 15.00 | Shell-compensated ($1 + 12\xi^6$) | 3379 | 10.379 | $-0.228$ | 1.74 | 0.4802 | 0.69 | 13.842 |
| **Iter 5** | 15.00 | Combined ring + shell ($1 + 6u^2 + 18\xi^8$) | 3378 | 10.380 | $-0.227$ | 1.74 | 0.4803 | 0.69 | 13.842 |
| **Iter 6** | 15.33 | Outer-boosted N52 + $+0.33\text{ mm}$ wall comp | 3509 | 10.617 | $+0.010$ | 1.89 | 0.5024 | 0.68 | 14.155 |
| **Iter 7 (Final)** | **15.32** | **Outer-boosted N52 + $+0.32\text{ mm}$ wall comp** | **3501** | **10.614** | **$+0.008$** | **1.88** | **0.5020** | **0.68** | **14.195** |

### Table 6.2 — Direct Streamline-Traced $K_{\mathrm{NS}}$ and Theorem A12 Read on the Real No-Slip Flow (`data/a12_read_from_ns.json`)

Tracing the actual closed no-slip streamlines $\Psi_{\mathrm{NS}}(r, z) = c$ from Iteration 7 and evaluating Definition 7.1–7.2 paired integrals directly on the simulated fluid contours (`sim/a12_read_from_ns.py`; calibrated to $2\text{--}4\%$ on analytical $\Psi_{\mathrm{exact}}$):

| Shell $c$ | $r_{\mathrm{in}}^{\mathrm{NS}}$ (mm) | $r_{\mathrm{out}}^{\mathrm{NS}}$ (mm) | Wall Gap $d_{\mathrm{wall}}$ (mm) | $d_{\mathrm{wall}}/\delta_{99,\mathrm{axisym}}$ | $K_{\mathrm{NS}}$ (Real Flow) | $K_{\mathrm{exact}}$ (Paper) | Ratio $K_{\mathrm{NS}}/K_{\mathrm{exact}}$ | $|\Delta\theta_{\mathrm{na}}|_{\mathrm{NS}}$ ($\alpha=0.10$) | $N_{\mathrm{coh}}$ ($2\,\mu\mathrm{rad}$ / $10\,\mu\mathrm{rad}$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1875 | 7.54 | 13.053 | 2.27 | 3.34 | 9.44 | 8.31 | 1.136 | $1.53\,\mu\mathrm{rad}$ | 172 / 4,279 |
| 0.1400 | 6.19 | 13.744 | 1.58 | 2.32 | 139.89 | 131.17 | 1.067 | $22.7\,\mu\mathrm{rad}$ | 1 / 20 |
| 0.1200 | 5.63 | 13.980 | 1.34 | 1.97 | 380.38 | 353.15 | 1.077 | $61.6\,\mu\mathrm{rad}$ | 1 / 3 |
| **0.1000** | **5.06** | **14.195** | **1.12** | **1.65** | **980.61** | **936.49** | **1.047** | **$159\,\mu\mathrm{rad}$** | **1 / 1** |

### Table 6.3 — Kaggle Dual-T4 Full 3D Unclamped $\mathrm{Re}_R \approx 3500$ Single Cavity & Coupled Two-Cell $D_{12}$ Ring (`jobs/cavity_3d_re3500/kaggle-output/cavity_3d_re3500_results.json`, $1285.5\text{ s}$ total on 2$\times$ Tesla T4)

Executing full 3D FP64 D3Q19 TRT-LBM directly at unclamped $\mathrm{Re}_R \approx 3300\text{--}3410$ ($\tau_+ = 0.50165\text{--}0.50230$, $1.372\times 10^6$ to $1.410\times 10^6$ fluid nodes) validates both the single compensated cavity and the coupled two-cell $D_{12}$ ring across $d_{\mathrm{chan}} \in \{2.5, 3.0, 4.0\}\text{ mm}$. Channel-induced velocity perturbation at the $+35^\circ$ sensor port is isolated cleanly from Cartesian staircasing via the mirror-symmetric differential metric $|v_z(r_{\mathrm{out}}, +35^\circ) - v_z(r_{\mathrm{out}}, -35^\circ)| / \bar{v}_z$:

| 3D GPU Run | $\Delta x$ (mm) | Fluid Nodes | $\mathrm{Re}_R^{\mathrm{3D}}$ | $r_*^{\mathrm{3D}}$ (mm) | $\Delta p_{\mathrm{well}}^{\mathrm{3D}}$ (Pa) | Inner Area Split | $r_{\mathrm{peak}}^{\mathrm{3D}}$ (mm) | $\delta_{99,\mathrm{3D}}$ (mm) | Channel $G_{\mathrm{ch}}$ ($\mathrm{m}^3/(\mathrm{Pa}\cdot\mathrm{s})$) | Channel $u_{\mathrm{rms}}$ (mm/s) | Port $+35^\circ$ Pert. at $c = 0.10$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single Cavity** | **0.28** | **1,372,082** | **3410.3** | **10.694** ($+0.088$) | **6.09** | **0.4924** | **14.201** | **1.096** | — | — | **0.295%** |
| **Ring $d_{\mathrm{chan}} = 2.5\text{ mm}$** | 0.35 | 1,406,842 | 3293.7 | 11.020 | 6.68 | 0.4789 | 13.877 | 1.382 | $3.64 \times 10^{-8}$ | 1.83 | 0.128% |
| **Ring $d_{\mathrm{chan}} = 3.0\text{ mm}$ (Selected)** | **0.35** | **1,407,670** | **3293.3** | **11.020** | **4.50** | **0.4790** | **13.877** | **1.383** | **$7.56 \times 10^{-8}$** | **1.56** | **0.142%** |
| **Ring $d_{\mathrm{chan}} = 4.0\text{ mm}$** | 0.35 | 1,409,694 | 3248.3 | 11.020 | 4.21 | 0.4773 | 13.877 | 1.349 | $2.39 \times 10^{-7}$ | 2.92 | 0.526% |

**Full 3D GPU verification takeaways:**
1. **Single cavity at $\mathrm{Re}_R = 3410$ ($\Delta x = 0.28\text{ mm}$):** The compensated $R_{\mathrm{cut}} = 15.32\text{ mm}$ cavity places the 3D midplane pressure minimum at $r_*^{\mathrm{3D}} = 10.694\text{ mm}$ ($+0.088\text{ mm}$ vs. $10.607\text{ mm}$, well inside the $\pm 0.20\text{ mm}$ Gate G1-01 tolerance), delivers $\Delta p_{\mathrm{well}}^{\mathrm{3D}} = 6.09\text{ Pa}$ ($\mathrm{SNR}_1 = 122$ on $0.05\text{ Pa}$ MEMS), maintains equal-area split $0.4924$, and resolves the equatorial wall layer at $\delta_{99,\mathrm{3D}} = 1.096\text{ mm}$—matching analytical Mangler--Thwaites ($1.074\text{ mm}$) to $2.0\%$.
2. **Coupled two-cell $D_{12}$ ring at $\mathrm{Re}_R \approx 3293$:** Selecting **$d_{\mathrm{chan}} = 3.00\text{ mm}$** delivers $2.07\times$ higher Poiseuille conductance than $2.5\text{ mm}$ while cutting channel port distortion at $c = 0.10$ by **$3.70\times$** relative to $4.0\text{ mm}$ ($0.142\%$ vs. $0.526\%$) and holding wall-opening area $44\%$ smaller than $4.0\text{ mm}$.

---

## 7. Outer-Shell Optimization ($c = 0.12 \to 0.10 \to 0.07$) and Final Choice

To determine the exact outermost shell that stays clear of the physical no-slip wall layer while maximizing Theorem A12 Read/Write signals, we evaluated $c \in \{0.12, 0.11, 0.10, 0.09, 0.085, 0.08, 0.075, 0.07\}$ across all four independent physical criteria: (1) axisymmetric no-slip streamline fidelity & direct $K_{\mathrm{NS}}$ (`data/outer_shell_evaluation.json`), (2) full 3D GPU wall-layer thickness $\delta_{99,\mathrm{3D}} = 1.096\text{ mm}$, downward peak radius $r_{\mathrm{peak}}^{\mathrm{3D}} = 14.201\text{ mm}$, and velocity fidelity (`jobs/cavity_3d_re3500/`), (3) coupled two-cell 3D ring $+35^\circ$ port distortion at $d_{\mathrm{chan}} = 3.00\text{ mm}$, and (4) mechanical CNC clearances of the $\varnothing 1.0\text{ mm}$ active and null bores.

### Table 7.1 — Outer-Shell Trade Study Across Axisymmetric NS, Full 3D GPU CFD ($\mathrm{Re}_R = 3410$), CAD Clearances, and Gate G4 Cycles

| Shell $c$ | $r_{\mathrm{out}}$ (mm) | $d_{\mathrm{wall}}$ (mm) | $d_{\mathrm{wall}}/\delta_{99,\mathrm{3D}}$ | Gap Inside $r_{\mathrm{peak}}^{\mathrm{3D}}$ (mm) | 3D Vel. Fidelity | Ring $3.0\text{ mm}$ Port Pert. | $K_{\mathrm{exact}}$ / $K_{\mathrm{NS}}$ | Active / Null Bore Clear (mm) | G4-01 Read ($\alpha=0.10$) / $N_{\mathrm{coh}}$ (V/Q) | G4-01 $N_{\mathrm{coh}}$ ($\alpha=0.05$, V) | G4-04 $N_{\mathrm{coh}}$ (MEMS NB, $\alpha=0.10$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.12 | 13.915 | 1.405 | 1.282 | $+0.286$ | 1.019 | 2.702% | 353.1 / 380.4 | 0.905 / 0.647 | $57.2\,\mu\mathrm{rad}$ / (1 / 4) | 501 | 384 |
| 0.11 | 14.025 | 1.295 | 1.182 | $+0.177$ | 0.985 | 0.877% | 574.4 / 609.3 | 0.795 / 0.558 | $93.1\,\mu\mathrm{rad}$ / (1 / 2) | 190 | 159 |
| **0.10 (Optimum)** | **14.129** | **1.191** | **1.087** | **$+0.072$** | **0.953** | **0.142%** | **936.5 / 980.6** | **0.691 / 0.472** | **$151.7\,\mu\mathrm{rad}$ / (1 / 1)** | **72** | **66** |
| 0.09 | 14.230 | 1.090 | **0.995** | **$-0.029$** | 0.913 | **1.596%** | 1,540 / 1,583 | 0.590 / 0.390 | $249.5\,\mu\mathrm{rad}$ / (1 / 1) | 27 | 27 |
| 0.08 | 14.327 | 0.993 | **0.906** | **$-0.126$** | 0.848 | 1.320% | 2,573 / 2,626 | 0.493 / 0.311 | $416.9\,\mu\mathrm{rad}$ / (1 / 1) | 10 | 11 |
| 0.07 | 14.421 | 0.899 | **0.820** | **$-0.220$** | — | — | 4,410 / 4,487 | 0.399 / 0.234 | $714.5\,\mu\mathrm{rad}$ / (1 / 1) | 4 | 4 |

### Why **$c = 0.10$** Is the Exact Optimum

1. **Strict 3D wall-layer clearance:** $c = 0.10$ ($r_{\mathrm{out}} = 14.129\text{ mm}$, $d_{\mathrm{wall}} = 1.191\text{ mm}$) is the outermost shell sitting strictly inside both the 3D GPU downward peak ($+0.072\text{ mm}$ inside $r_{\mathrm{peak}}^{\mathrm{3D}} = 14.201\text{ mm}$) and the 3D GPU $99\%$ boundary layer ($d_{\mathrm{wall}} = 1.087\,\delta_{99,\mathrm{3D}} = 1.653\,\delta_{99,\mathrm{axisym}}$), preserving $95.3\%$ 3D velocity fidelity and $98.5\%$ axisymmetric velocity fidelity. At $c = 0.09$, $r_{\mathrm{out}} = 14.230\text{ mm}$ crosses past $r_{\mathrm{peak}}^{\mathrm{3D}}$ into the decelerating viscous shear slope ($d_{\mathrm{wall}}/\delta_{99,\mathrm{3D}} = 0.995 < 1$).
2. **Minimum coupled-ring channel disturbance:** In the full 3D two-cell ring at $\mathrm{Re}_R = 3293$ and $d_{\mathrm{chan}} = 3.00\text{ mm}$, port distortion reaches its sharp minimum of **$0.142\%$** at $c = 0.10$, rising $11.2\times$ to $1.596\%$ at $c = 0.09$.
3. **Full mechanical margin in cast PMMA:** At $c = 0.10$, all 26 CAD clearances in [`cad/aquarius_benchtop.scad`](cad/aquarius_benchtop.scad) remain $\ge 0.472\text{ mm}$ (active $r_{\mathrm{out}}$ bore inside $R_{\mathrm{cut}}$: $0.691\text{ mm}$; active ferrule counterbore inside $\varnothing 32.5\text{ mm}$ magnet ID: $0.521\text{ mm}$; null $r_{\mathrm{out}}$ bore inside $R_{\mathrm{ref}}$: $0.472\text{ mm}$). Below $c = 0.085$, the null-cylinder bore wall thins below $0.35\text{ mm}$.
4. **Decisive Gate G4 improvement over $c = 0.12$:** Moving from $c = 0.12$ to $c = 0.10$ raises $K$ by **$2.65\times$** ($353.15 \to 936.50$; real no-slip $380.38 \to 980.61$) and $|Q_g|$ by **$2.42\times$** ($52.43 \to 127.04$), giving **single-cycle Read ($N_{\mathrm{coh}} = 1$) on both the $2\,\mu\mathrm{rad}$ Vernier ($\mathrm{SNR}_1 = 75.9$) and $10\,\mu\mathrm{rad}$ quadrature ($\mathrm{SNR}_1 = 15.2$) encoders** at $\alpha = 0.10$, **$72$-cycle Read ($34\text{ s}$)** even at $\alpha = 0.05$, and **$66$-cycle narrowband MEMS Write ($31\text{ s}$ in $\mathrm{MnCl}_2$)** at $\alpha = 0.10$.

---

## 8. Drive Architecture Study: Paper Drive Only ($\mathrm{Re}_R \approx 650$) vs. Quadrupole AC Lorentz Drive ($\mathrm{Re}_R = 3500$)

To close the actuation decision in simulation prior to machining, [`sim/drive_comparison_axisym.py`](sim/drive_comparison_axisym.py) (axisymmetric no-slip Navier--Stokes + 3D finite-electrode Laplace + streamline-traced $K_{\mathrm{NS}}$) and two Kaggle dual-T4 full 3D Navier--Stokes GPU runs ([`jobs/drive_3d_compare/run.py`](jobs/drive_3d_compare/run.py) and [`jobs/drive_3d_iter2/run.py`](jobs/drive_3d_iter2/run.py), $1.372\times 10^6$ fluid nodes per run) evaluate both drives head-to-head.

### 8.1 Paper Drive Only: Theorem A7 Thermomagnetic Convection + Theorem A8 Torsion ($\mathrm{Re}_R \approx 650$)

Driving the cell strictly with Theorem A7 thermomagnetic Kelvin convection ($\nabla\times\mathbf{f}_K = \frac{\hat\chi'(T)}{2\mu_0}\nabla T\times\nabla|\mathbf{B}|^2$ at $\Delta T = 30\text{ K}$) plus Theorem A8 mirror-odd Lorentz torsion ($\ell = 0.25$) operates near $\mathrm{Re}_R \approx 610\text{--}650$ ($U \approx 0.058\text{--}0.062\text{ m/s}$, meridional turn period $T \approx 2.53\text{ s}$). Both the $R_{\mathrm{cut}} = 15.32\text{ mm}$ stack and a dedicated $\mathrm{Re} = 650$-compensated cavity ($R_{\mathrm{cut}} = 15.78\text{ mm}, H_{\mathrm{cut}} = 31.56\text{ mm}$) were simulated in axisymmetric NS and full 3D GPU LBM:

- **Boundary-layer thickening and core compression:** At $\mathrm{Re}_R = 609\text{--}650$, analytical Mangler--Thwaites $\delta_{99,\mathrm{eq}} = 2.49\text{ mm}$, axisymmetric $\delta_{99,\mathrm{axisym}} = 1.30\text{ mm}$, and full 3D GPU $\delta_{99,\mathrm{3D}} = 1.879\text{ mm}$ ($r_{\mathrm{peak}}^{\mathrm{3D}} = 13.367\text{ mm}$, inner area split $= 0.4198$). On $R_{\mathrm{cut}} = 15.32\text{ mm}$, $c = 0.10$ ($d_{\mathrm{wall}}/\delta_{99,\mathrm{3D}} = 0.634$) and $c = 0.12$ ($0.748$) sit deep inside the viscous wall layer.
- **Outermost 3D-clear shell:** On $R_{\mathrm{cut}} = 15.32\text{ mm}$, the outermost shell clearing both $\delta_{99,\mathrm{3D}}$ and $r_{\mathrm{peak}}^{\mathrm{3D}}$ is **$c = 0.17$** ($d_{\mathrm{wall}}/\delta_{99,\mathrm{3D}} = 1.090$, $+0.095\text{ mm}$ inside $r_{\mathrm{peak}}^{\mathrm{3D}}$, $K = 25.66$, $K_{\mathrm{NS}} = 28.3$, $S = 5.085$, $Q_g = -5.045$). Expanding the cavity cut to $R_{\mathrm{cut}} = 15.78\text{ mm}$ moves the outermost 3D-clear shell by one step to **$c = 0.16$** ($d_{\mathrm{wall}}/\delta_{99,\mathrm{3D}} = 1.195$, $+0.050\text{ mm}$ inside $r_{\mathrm{peak}}^{\mathrm{3D}} = 13.466\text{ mm}$, $K = 45.57$, $K_{\mathrm{NS}} = 48.3$, $S = 5.431$, $Q_g = -8.390$).
- **Gate impact:** Midplane pressure well depth drops as $\mathrm{Re}_R^2$ to $\Delta p_{\mathrm{well}}^{\mathrm{axisym}} = 0.059\text{ Pa}$ ($\mathrm{SNR}_1 = 1.19$ on $0.05\text{ Pa}$ MEMS, requiring **$72$ cycles** = $3.0\text{ min}$ for G1-01). On Gate G4 ($\alpha = 0.10$), $c = 0.17$ yields $|\Delta\theta_{\mathrm{na}}| = 4.16\,\mu\mathrm{rad}$ (**$24$ cycles** Vernier / **$579$ cycles** quadrature) and $|\kappa_3| = 2.45\times 10^{-6}$ (**$4$ cycles** ADC / **$41{,}385$ cycles = $29.7\text{ hours}$** narrowband MEMS); even on the expanded $R_{\mathrm{cut}} = 15.78\text{ mm}$ cavity ($c = 0.16$), narrowband MEMS Write requires **$14{,}965$ cycles ($10.8\text{ hours}$)**.

### 8.2 Electromagnetic Quadrupole AC Lorentz Drive in $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ ($\mathrm{Re}_R = 3500$)

In conductive $1.5\,\mathrm{M}$ aqueous $\mathrm{MnCl}_2$ ($\sigma = 11.5\text{ S/m}$ at $25^\circ\mathrm{C}$), crossing a synchronous single-phase AC quadrupole electric field $\mathbf{J}(t) = -\sigma E_q (x\,\hat{\mathbf{e}}_x - y\,\hat{\mathbf{e}}_y)\cos(\omega t)$ (from four flush wall electrodes at $0^\circ, 90^\circ, 180^\circ, 270^\circ$) with an in-phase $45^\circ$-rotated external quadrupole AC magnetic field $\mathbf{B}(t) = +G_B(y\,\hat{\mathbf{e}}_x + x\,\hat{\mathbf{e}}_y)\cos(\omega t)$ (from four external laminated MnZn 3C90 ferrite poles at $45^\circ, 135^\circ, 225^\circ, 315^\circ$) yields an exact time-averaged axial Lorentz force and exact Theorem A4 vorticity curl:
$$\bar{\mathbf{f}}_L = \langle \mathbf{J}(t) \times \mathbf{B}(t) \rangle = -\frac{1}{2}\sigma E_q G_B\, r^2\,\hat{\mathbf{e}}_z, \qquad \nabla \times \bar{\mathbf{f}}_L = +\sigma E_q G_B\,(-y, x, 0).$$

This profile matches Theorem A4's exact eigenfunction vorticity everywhere inside the ellipsoid with zero net swirl ($\bar{f}_\phi = 0$), zero internal obstructions, and pure single-phase AC excitation (phase inversion reverses circulation direction cleanly).

**Iterative 3D EM + CFD optimization:**
1. **Multipole order comparison (`m = 2, 3, 4` at $\mathrm{Re}_R = 3500$):** Quadrupole ($m = 2$, 4 poles) achieves the lowest total power ($43\%$ lower than $m = 3$ hexapole and $51\%$ lower than $m = 4$ octupole) and lowest wall current density.
2. **Electrode arc-width optimization (exact mixed Dirichlet/Neumann spectral Laplace):** Setting the four flush curved $\mathrm{RuO_2}$-Ti wall electrodes to exact arc width **$46.8^\circ$ ($\pm 23.4^\circ$, $\text{strip\_frac} = 0.52$)** nulls the $m = 6$ boundary harmonic ($c_6/c_2 = 0.0096$), suppressing the $m = 4$ Lorentz force ripple at $c = 0.10$ to **$0.21\%$**, cutting electrolyte Joule dissipation to **$1.088\times$ ideal**, and leaving **$2.60\text{ mm}$ arc clearance** to the $+35^\circ$ sensor port.
3. **3D axial fringe discovery (`jobs/drive_3d_iter2`):** Short quadrupole poles ($L_p = 26\text{ mm}$) introduce an axial fringe component $B_z \propto r^2\sin(2\phi)f_B'(z)$ that crosses $E_{r,\phi}$ into an $m = 4$ secondary flow ($f_r/f_z = 7.1\%$). Extending the four external MnZn 3C90 ferrite pole shoes across the full $80.0\text{ mm}$ stack height (blind pockets stopping $2.0\text{ mm}$ short of $z = 0$ to preserve unbroken Viton O-ring sealing lands) suppresses axial fringe $B_z$ across the entire fluid volume.
4. **AC frequency, electrochemistry, and power/thermal budget ($f_{\mathrm{AC}} = 2.0\text{ kHz}$):** Using high-capacitance platinized/$\mathrm{RuO_2}$-coated Ti foil electrodes ($C_{\mathrm{dl}} = 1{,}000\,\mu\mathrm{F/cm}^2$) resonated with a single $1.13\,\mu\mathrm{F}$ film capacitor across the $4\times 120$-turn ($5.62\text{ mH}$) quadrupole stator gives the operating table below:

### Table 8.1 — Quadrupole AC Lorentz Drive Operating Points at $\mathrm{Re}_R = 3500$ ($1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$, $f_{\mathrm{AC}} = 2.0\text{ kHz}$, $R_{\mathrm{cut}} = 15.32\text{ mm}$)

| Operating Point | $B_{\mathrm{wall}}$ (mT) | $V_0$ Peak / Diff RMS (V) | $I_{\mathrm{elec,rms}}$ (A) | $J_{\mathrm{mean}}$ ($\mathrm{mA/cm}^2$) | $|\Delta\phi_{\mathrm{dl}}|$ @ $2\text{ kHz}$ (V) | $f_{\min}$ $\mathrm{RuO_2}$-Ti (Hz) | $P_{\mathrm{elec}}$ Fluid (W) | $P_{\mathrm{coil+core}}$ Ext. (W) | $P_{\mathrm{tot}}$ / Cell (W) | Adiab. $\Delta T$ (1-cyc / 66-cyc) | Steady $\Delta T_{\mathrm{ss}}$ (Sapphire Win.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Min. total power | 62.7 | 2.56 / 3.61 | 2.74 | 381 | 0.041 | 327 | 9.90 | 9.92 | 19.83 | $+0.038$ / $+2.49\text{ K}$ | $7.30\text{ K}$ |
| **Selected ($75\text{ mT}$)** | **75.0** | **2.14 / 3.02** | **2.29** | **318** | **0.034** | **274** | **6.93** | **14.18** | **21.12** | **$+0.026$ / $+1.74\text{ K}$** | **$5.11\text{ K}$** |
| Low fluid heat | 95.0 | 1.69 / 2.39 | 1.81 | 251 | 0.027 | 216 | 4.32 | 22.76 | 27.09 | $+0.017$ / $+1.09\text{ K}$ | $3.19\text{ K}$ |

At $f_{\mathrm{AC}} = 2.0\text{ kHz}$ and $B_{\mathrm{wall}} = 75.0\text{ mT}$, the double-layer capacitive overpotential is **$0.034\text{ V}$**—**$36\times$ below the $1.23\text{ V}$ water-splitting threshold and $40\times$ below the $1.36\text{ V}$ $\mathrm{Cl}_2$ evolution threshold**, keeping electrolysis strictly in the non-Faradaic capacitive regime with zero gas evolution. Eddy-current heating is $0.004\text{ W}$ and MnZn 3C90 ferrite core loss is $0.04\text{ W}$.

### Table 8.2 — Head-to-Head Drive Selection Matrix (Axisymmetric + Full 3D Dual-T4 GPU)

| Metric | Paper Drive Only ($R_{\mathrm{cut}} = 15.32\text{ mm}$) | Paper Drive Only ($R_{\mathrm{cut}} = 15.78\text{ mm}$) | **Selected: $2.0\text{ kHz}$ Quadrupole AC Lorentz ($R_{\mathrm{cut}} = 15.32\text{ mm}$)** |
|---|---:|---:|---:|
| Operating $\mathrm{Re}_R$ (3D GPU) | 609 | 523 | **3,410** (target 3,500) |
| 3D wall boundary layer $\delta_{99,\mathrm{3D}}$ | $1.879\text{ mm}$ | $1.979\text{ mm}$ | **$1.096\text{ mm}$** |
| Outermost 3D-clear shell $c$ | $0.17$ | $0.16$ | **$0.10$** |
| Shape constant $K_{\mathrm{exact}}$ / $K_{\mathrm{NS}}$ | $25.66$ / $28.3$ | $45.57$ / $48.3$ | **$936.50$ / $981.9$** |
| G1-01 $\Delta p_{\mathrm{well}}$ (axisym / 3D GPU) | $0.059$ / $0.233\text{ Pa}$ ($N_{\mathrm{coh}} = 72$) | $0.059\text{ Pa}$ ($N_{\mathrm{coh}} = 72$) | **$1.73$ / $6.09\text{ Pa}$ ($N_{\mathrm{coh}} = 1$)** |
| G4-01 Read ($\alpha = 0.10$, Vernier / Quad) | $24$ / $579$ cycles ($62\text{ s}$ / $25\text{ min}$) | $8$ / $184$ cycles ($21\text{ s}$ / $7.9\text{ min}$) | **$1$ / $1$ cycle ($0.47\text{ s}$)** |
| G4-04 Write ($\alpha = 0.10$, ADC / MEMS NB) | $4$ / $41{,}385$ cycles ($29.7\text{ h}$) | $2$ / $14{,}965$ cycles ($10.8\text{ h}$) | **$1$ / $66$ cycles ($31\text{ s}$)** |
| Power / cell (active G1/G4 test) | $\sim 18\text{ W}$ TEC | $\sim 18\text{ W}$ TEC | **$21.1\text{ W}$ ($6.93\text{ W}$ fluid + $14.18\text{ W}$ ext. coils)** |
| Full 12-cell $D_{12}$ ring power | $\sim 120\text{ W}$ TECs | $\sim 120\text{ W}$ TECs | **$253\text{ W}$ ($300\text{ W}$ benchtop PSU + air/TEC cooling)** |

**Build decision:** Adopt the **$2.0\text{ kHz}$ Quadrupole AC Lorentz Drive ($B_{\mathrm{wall}} = 75.0\text{ mT}$, $4\times 46.8^\circ$ flush $\mathrm{RuO_2}$-Ti wall electrodes, $4\times$ full-height MnZn 3C90 poles, upper $\varnothing 22\text{ mm}$ sapphire thermal-optical window)** on the $c = 0.10$, $R_{\mathrm{cut}} = 15.32\text{ mm}$ build while retaining the coaxial N52 ring-magnet counterbores for Gate G3 thermomagnetic sign-flip verification. [`cad/aquarius_benchtop.scad`](cad/aquarius_benchtop.scad) and [`DESIGN.md`](DESIGN.md) are updated with all 32 3D mechanical clearances verified $\ge 0.472\text{ mm}$.

---

## 9. Energy Budget and Live 3D Simulation of One Theorem A9 3:2 Resonant Swap Gate

Two identical $c = 0.10$ cells ($R_{\mathrm{eff}} = 15.0\text{ mm}$, $R_{\mathrm{cut}} = 15.32\text{ mm}$, $\gamma = 2.00$) joined by the $d_{\mathrm{chan}} = 3.00\text{ mm}$, $L_{\mathrm{ch}} = 15.95\text{ mm}$ channel form the Theorem A9 pair. Coupling each cell's local hydraulic compliance $C_h$ and local restoring inertance $M_0$ across the channel of unsteady Bessel--Womersley impedance $Z_{\mathrm{ch}}(\omega) = R_{\mathrm{ch}}(\omega) + i\omega L_{\mathrm{ch}}(\omega)$ yields symmetric ($\Omega_+ = 1/\sqrt{M_0 C_h}$, zero channel flow) and antisymmetric ($\Omega_- = \Omega_+\sqrt{1 + 2 M_0 / L_{\mathrm{ch}}}$) modes. Tuning $M_0 = \frac{5}{8} L_{\mathrm{ch}}$ sets exact 3:2 resonance ($\Omega_- / \Omega_+ = 3/2$, $\kappa / k_0 = 5/8$): at $t = T_{\mathrm{swap}} = 2\pi / \Omega_+$, the open channel swaps Cell 1 into Cell 2 ($p_1 \to 0, p_2 \to A$), and closing the channel returns Cell 1 identically to itself ($p_1 \to A, p_2 \to 0$).

### 9.1 Benchtop Damping, Quality Factor, and Energy per Swap (`data/gate_energy_budget.json`)

The steady no-slip Navier--Stokes field at $\mathrm{Re}_R = 3393$ carries kinetic energy $E_{\mathrm{kin}} = 0.405\text{ mJ}$ and total viscous dissipation $\mathcal{P}_{\mathrm{visc}} = 0.973\text{ mW}$ ($7.03\times$ bulk Theorem A4 dissipation; decay time $\tau = 0.83\text{ s}$). For oscillatory swap modes, exact Bessel--Womersley channel dissipation ($\frac{5}{9}$ kinetic-energy weight in mode $-$) and bulk + Stokes-layer cavity dissipation combine via $Q_-^{-1} = \frac{4}{9} Q_{\mathrm{cav}}^{-1}(\Omega_-) + \frac{5}{9} Q_{\mathrm{ch}}^{-1}(\Omega_-)$ and $\Delta E_{\mathrm{swap}} / E_0 = 1 - \frac{1}{2} e^{-2\pi/Q_+} - \frac{1}{2} e^{-3\pi/Q_-}$:

### Table 9.1 — Benchtop Two-Cell 3:2 Swap Pair Budget ($R = 15.0\text{ mm}$, $d_{\mathrm{chan}} = 3.00\text{ mm}$, $L_{\mathrm{ch}} = 15.95\text{ mm}$)

| Fluid & Tuning | $T_{\mathrm{swap}}$ ($f_+$ / $f_-$) | $\alpha_W$ | $L_{\mathrm{ch}}$ ($\mathrm{kg/m}^4$) | $R_{\mathrm{ch}}$ ($\mathrm{Pa\cdot s/m}^3$) | $Q_+$ / $Q_{\mathrm{ch}}$ / $Q_-$ / $Q_{\mathrm{eff}}$ | $\Delta E / E_0$ (Chan / Cav) | $\Delta p = 0.50\text{ Pa}$ (MEMS $\mathrm{SNR} = 10$): $E_0$ / $E_{\mathrm{diss}}$ | Full G1 Well: $E_0$ / $E_{\mathrm{diss}}$ |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| $\mathrm{MnCl}_2$, turn-matched | $0.470\text{ s}$ ($2.13 / 3.19\text{ Hz}$) | 5.61 | $3.62\times 10^6$ | $1.89\times 10^7$ | 8.0 / 3.85 / 5.31 / **5.40** | **68.8%** (46% / 54%) | $309\text{ pJ}$ / **$213\text{ pJ}$** | $20.0\text{ nJ}$ / **$13.7\text{ nJ}$** |
| $\mathrm{MnCl}_2$, $20\text{ Hz}$ resonant | $50.0\text{ ms}$ ($20 / 30\text{ Hz}$) | 17.2 | $3.23\times 10^6$ | $4.55\times 10^7$ | 28.1 / 13.4 / 18.4 / **17.6** | **30.0%** (51% / 49%) | $3.93\text{ pJ}$ / **$1.18\text{ pJ}$** | $254\text{ pJ}$ / **$76.2\text{ pJ}$** |
| DI Water, turn-matched | $0.754\text{ s}$ ($1.33 / 1.99\text{ Hz}$) | 5.61 | $3.13\times 10^6$ | $1.02\times 10^7$ | 8.0 / 3.85 / 5.31 / **5.40** | **68.8%** (46% / 54%) | $919\text{ pJ}$ / **$632\text{ pJ}$** | $6.70\text{ nJ}$ / **$4.61\text{ nJ}$** |
| DI Water, $20\text{ Hz}$ resonant | $50.0\text{ ms}$ ($20 / 30\text{ Hz}$) | 21.8 | $2.75\times 10^6$ | $3.03\times 10^7$ | 36.2 / 17.1 / 23.6 / **22.4** | **24.4%** (52% / 48%) | $4.60\text{ pJ}$ / **$1.12\text{ pJ}$** | $33.5\text{ pJ}$ / **$8.19\text{ pJ}$** |

### 9.2 Exact Scaling Laws with Cell Size $R$, Drive Amplitude, and Swap Time $T_{\mathrm{swap}}$

Holding geometry geometrically similar ($d_{\mathrm{chan}} / R = 0.20$, $L_{\mathrm{ch}} / R = 1.063$, $\gamma = 2.00$) yields exact closed-form scaling laws in both DI water and $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$:

- **Stored energy:** Since $M_0 = \frac{5}{8}L_{\mathrm{ch}} \propto \rho / R$ and $C_h = (M_0 \Omega_+^2)^{-1} \propto R\,T_{\mathrm{swap}}^2 / \rho$,
  $$E_0 = \frac{1}{2} C_h (\Delta p)^2 \propto \frac{R\,T_{\mathrm{swap}}^2}{\rho}\,(\Delta p)^2 \;\sim\; \rho R^3 U^2.$$
- **Poiseuille regime ($\alpha_W \ll 1$, low frequency):** $Q_{\mathrm{eff}} \propto \frac{\rho R^2}{\mu T_{\mathrm{swap}}}$, giving
  $$E_{\mathrm{diss}}/\text{swap} \propto \frac{\mu\,T_{\mathrm{swap}}^3}{\rho^2 R}\,(\Delta p)^2 \;\sim\; \mu R U^2 T_{\mathrm{swap}}.$$
- **Womersley Stokes-layer regime ($\alpha_W \gg 1$, resonant high-$Q$):** $Q_{\mathrm{eff}} \propto \frac{R}{\sqrt{\nu T_{\mathrm{swap}}}}$, giving
  $$E_{\mathrm{diss}}/\text{swap} \propto \frac{\mu^{1/2}\,T_{\mathrm{swap}}^{5/2}}{\rho^{3/2}}\,(\Delta p)^2 \;\sim\; \sqrt{\rho\mu}\,R^2 U^2 T_{\mathrm{swap}}^{1/2}.$$
- **Self-similar constant-$Q$ scaling (fixed Womersley $\alpha_W = 10 \implies Q_{\mathrm{eff}} = 10.0$, $T_{\mathrm{swap}} \propto R^2 / \nu$):**
  $$E_{\mathrm{diss}}/\text{swap} \propto \frac{\rho}{\mu^2}\,R^5\,(\Delta p)^2 \qquad (\text{or } \frac{\mu^2}{\rho}\,R\,\mathrm{Re}^2 \text{ at fixed }\mathrm{Re}).$$

### 9.3 Scale and Drive Reaching $1\text{ fJ}$ and $1\text{ aJ}$ vs. Landauer's Limit ($k_B T \ln 2$ at $300\text{ K}$)

At $T = 300\text{ K}$, Landauer's bound is $k_B T \ln 2 = 2.871 \times 10^{-21}\text{ J} = 2.871\text{ zJ}$. Thus **$1\text{ fJ} = 3.483 \times 10^5\,k_B T \ln 2$** and **$1\text{ aJ} = 348.3\,k_B T \ln 2$**.

### Table 9.2 — Cell Scale and Operating Amplitude Reaching $1\text{ fJ}$ and $1\text{ aJ}$ per Swap (Constant $Q_{\mathrm{eff}} = 10.0$, $\alpha_W = 10.0$)

| Target $E_{\mathrm{diss}}/\text{swap}$ | Ratio to $k_B T \ln 2$ | Fluid | Drive Regime | Cell Radius $R$ | Channel $d_{\mathrm{chan}}$ | Swap Time $T_{\mathrm{swap}}$ | Pressure $\Delta p$ | Peak $\mathrm{Re}_{\mathrm{ch}}$ |
|---|---:|---|---|---:|---:|---:|---:|---:|
| **$1\text{ fJ}$** ($10^{-15}\text{ J}$) | $3.48 \times 10^5$ | DI Water | MEMS $\mathrm{SNR} = 10$ ($0.50\text{ Pa}$) | **$1.75\text{ mm}$** | $351\,\mu\mathrm{m}$ | $3.25\text{ ms}$ | $0.50\text{ Pa}$ | 0.028 |
| **$1\text{ fJ}$** ($10^{-15}\text{ J}$) | $3.48 \times 10^5$ | $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ | MEMS $\mathrm{SNR} = 10$ ($0.50\text{ Pa}$) | **$2.18\text{ mm}$** | $436\,\mu\mathrm{m}$ | $3.13\text{ ms}$ | $0.50\text{ Pa}$ | 0.015 |
| **$1\text{ fJ}$** ($10^{-15}\text{ J}$) | $3.48 \times 10^5$ | DI Water | Benchtop $R = 15\text{ mm}$, $T = 50\text{ ms}$ | $15.0\text{ mm}$ | $3.00\text{ mm}$ | $50.0\text{ ms}$ | **$14.9\text{ mPa}$** | 0.015 |
| **$1\text{ aJ}$** ($10^{-18}\text{ J}$) | $348.3$ | DI Water | MEMS $\mathrm{SNR} = 10$ ($0.50\text{ Pa}$) | **$441\,\mu\mathrm{m}$** | $88\,\mu\mathrm{m}$ | $0.205\text{ ms}$ | $0.50\text{ Pa}$ | 0.002 |
| **$1\text{ aJ}$** ($10^{-18}\text{ J}$) | $348.3$ | $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ | MEMS $\mathrm{SNR} = 10$ ($0.50\text{ Pa}$) | **$548\,\mu\mathrm{m}$** | $110\,\mu\mathrm{m}$ | $0.198\text{ ms}$ | $0.50\text{ Pa}$ | 0.001 |
| **$1\text{ aJ}$** ($10^{-18}\text{ J}$) | $348.3$ | DI Water | Benchtop $R = 15\text{ mm}$, $T = 50\text{ ms}$ | $15.0\text{ mm}$ | $3.00\text{ mm}$ | $50.0\text{ ms}$ | **$0.472\text{ mPa}$** | $5\times 10^{-4}$ |

Even at $1\text{ aJ}$ ($R = 441\,\mu\mathrm{m}$ in water at $\Delta p = 0.50\text{ Pa}$), the signal remains $45\times$ above the thermal equipartition pressure floor $\Delta p_{\mathrm{th}} = \sqrt{k_B T / C_h} = 0.011\text{ Pa}$; on the $R = 15\text{ mm}$ benchtop cell ($T_{\mathrm{swap}} = 50\text{ ms}$), $\Delta p_{\mathrm{th}} = 10.6\,\mu\mathrm{Pa}$ (water) / $11.5\,\mu\mathrm{Pa}$ ($\mathrm{MnCl}_2$), placing $1\text{ aJ}$ ($0.47\text{ mPa}$) $44\times$ above thermal noise.

### 9.4 Live 3D Navier--Stokes Swap Verification on Kaggle Dual T4 (`jobs/swap_gate_3d/kaggle-output/swap_gate_3d_results.json`)

Running full unsteady 3D FP64 D3Q19 TRT-LBM across both $c = 0.10$ ellipsoidal cavities and the $3.00\text{ mm}$ connecting channel ($\Delta x = 0.34\text{ mm}$, $1{,}535{,}654$ fluid nodes, $T_{\mathrm{swap}} = 50.0\text{ ms}$, initial condition $p_1(0) = 0.50\text{ Pa}, p_2(0) = 0$) directly validates both the open-channel swap and closed-channel self-return in $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ and DI water:

### Table 9.3 — Live 3D Navier--Stokes 3:2 Swap Gate Results vs. Analytical Theory ($\Delta p_0 = 0.50\text{ Pa}$, $T_{\mathrm{swap}} = 50.0\text{ ms}$)

| Fluid & Valve State | Measured $T_{\mathrm{swap}}$ (ms) | Transfer $p_2(T_{\mathrm{sw}})/p_1(0)$ | Return $p_1(T_{\mathrm{sw}})/p_1(0)$ | Swap Contrast $|p_2/p_1|$ | Stored $E_0$ (pJ) | 3D $E_{\mathrm{diss}}/\text{swap}$ (pJ) | 3D $\Delta E / E_0$ (Theory) | 3D $Q_{\mathrm{eff}}$ (Theory) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **$\mathrm{MnCl}_2$ — OPEN** | **49.66** | **85.63%** | $+3.75\%$ | **22.8 : 1** | 3.924 | **1.025** | **26.1%** (30.0%) | **20.75** (17.60) |
| **$\mathrm{MnCl}_2$ — CLOSED** | **49.66** | $-2.1\times 10^{-8}\%$ | **89.44%** | — | 3.924 | **0.778** | **19.8%** (20.1%) | **28.46** (28.10) |
| **DI Water — OPEN** | **50.00** | **89.57%** | $+2.20\%$ | **40.7 : 1** | 4.598 | **0.901** | **19.6%** (24.4%) | **28.82** (22.44) |
| **DI Water — CLOSED** | **50.00** | $-1.8\times 10^{-8}\%$ | **91.82%** | — | 4.598 | **0.721** | **15.7%** (15.9%) | **36.82** (36.20) |

Every 3D simulation matches the analytical Bessel--Womersley model on stored energy ($< 0.03\%$), swap timing ($0.005\%$ in water, $0.69\%$ in $\mathrm{MnCl}_2$), closed-channel self-return ($91.82\%$ vs. $91.7\%$ water; $89.44\%$ vs. $89.4\%$ $\mathrm{MnCl}_2$), and open-channel transfer ($89.57\%$ water, $85.63\%$ $\mathrm{MnCl}_2$) with machine-zero closed-channel crosstalk ($< 3\times 10^{-10}$).

---

## 10. Reversible Control Valve and Full 3D Fredkin (CSWAP) Gate

A controlled swap gate opens and closes the $3.00\text{ mm}$ coupling channel between targets $T_1$ and $T_2$ from a control vessel $C$ that carries a reversible data bit of the machine itself. We evaluate both candidate valve mechanisms analytically and in time-domain ODEs (`sim/fredkin_valve_design.py`, `data/fredkin_valve_design.json`), then simulate the complete three-vessel Fredkin cell ($C, T_1, T_2$, and midpoint elastic valve) in full 3D unsteady compressible viscous Navier--Stokes on Kaggle dual Tesla T4 GPUs (`jobs/fredkin_3d/run.py`, `jobs/fredkin_3d/kaggle-output/fredkin_3d_results.json`) at both the $R = 15.0\text{ mm}$ benchtop scale and the $R = 0.441\text{ mm}$ ($1\text{ aJ}$ bare-swap) microfluidic scale.

### 10.1 Valve Selection: Elastic Slit Membrane vs. Kelvin-Force Magnetic Plug

Theorem A6 proves that the Kelvin body force $\mathbf{f}_K = \frac{\chi_m}{2\mu_0}\nabla B^2$ in a homogeneous paramagnetic liquid is an exact gradient, so its line integral across any symmetric magnetic peak inside a single-phase $1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ channel is identically zero ($\int \mathbf{f}_K\cdot\mathrm{d}\mathbf{l} = 0$, $0\text{ Pa}$ flow blocking). Creating a magnetic pressure barrier requires a two-phase immiscible slug (paramagnetic plug in a non-magnetic carrier), which imposes a magnetic field energy penalty of $1/\chi_m = 3{,}650\times$ relative to hydraulic work, external coil switching power, and irreversible contact-angle hysteresis.

The **pressure-actuated elastic knife-edge slit membrane** placed at the channel midpoint $y = 0$ is selected as the conservative reversible valve:

- **Zero antisymmetric back-action by symmetry:** In the 3:2 Theorem A9 swap, the channel midpoint $y = 0$ is an exact pressure node ($p_- \equiv 0$) of the antisymmetric mode $\Omega_-$. Target flow through the valve modulates the membrane solely through the weaker symmetric mode $p_+(t)$, decoupling target momentum exchange from Control $C$.
- **Conservative elastic energy storage and return:** Pressurizing the backside of the knife-edge PDMS slit ($w_v = 1.25\,d_{\mathrm{chan}}$, $L_v = 0.22\,d_{\mathrm{chan}}$, opening stroke $h_{\mathrm{closed}} = 0.030\,d_{\mathrm{chan}} \to h_{\mathrm{open}} = 0.360\,d_{\mathrm{chan}}$, giving a $12^3 = 1{,}728\times$ slit hydraulic resistance ratio) stores actuation work as reversible elastic strain energy $E_{\mathrm{mem}} = \frac{1}{2} C_m p_{\mathrm{eq}}^2$ and returns it to Control $C$ upon closing, minus only the small Reynolds squeeze-film viscous loss $E_{\mathrm{sq}} = \frac{8\mu w_v L_v^3}{t_{\mathrm{act}}}(h_{\mathrm{closed}}^{-1/2} - h_{\mathrm{open}}^{-1/2})^2$ and $< 10^{-3}$ elastomer hysteresis.

### Table 10.1 — Control Valve Candidate Comparison (`data/fredkin_valve_design.json`)

| Valve Mechanism | Scale & Pressure | Blocking / Ratio | Stored Actuation Energy | Irreversible Actuation Loss | Self-Driven by Identical Vessel $C$ |
|---|---|---:|---:|---:|---|
| Single-phase Kelvin plug ($\mathrm{MnCl}_2$) | $15\text{ mm}$, $4.02\text{ Pa}$ | $0\text{ Pa}$ (Theorem A6) | — | — | Zero blocking |
| Two-phase Kelvin slug ($\chi_m = 2.74\times 10^{-4}$) | $15\text{ mm}$, $4.02\text{ Pa}$ | $B = 192.0\text{ mT}$ | $622\,\mu\mathrm{J}$ ($27{,}100\times E_0$) | Coil $I^2 R$ + pinning | External coil required |
| Two-phase Kelvin slug ($\chi_m = 2.74\times 10^{-4}$) | $0.441\text{ mm}$, $0.50\text{ Pa}$ | $B = 67.7\text{ mT}$ | $1.97\text{ nJ}$ ($8.7\times 10^8 E_0$) | Coil $I^2 R$ + pinning | External coil required |
| **Elastic slit membrane ($y = 0$ node)** | **$15\text{ mm}$, $4.02\text{ Pa}$** | **$1{,}728\times$ ($R_v$ ratio)** | **$3.21\text{ nJ}$ (returned)** | **$0.340\text{ nJ}$ ($1.9\%$ of op)** | **Yes ($\Delta V_m/\Delta V_C = 0.130$)** |
| **Elastic slit membrane ($y = 0$ node)** | **$0.441\text{ mm}$, $13.0\text{ kPa}$** | **$1{,}728\times$ ($R_v$ ratio)** | **$0.252\text{ nJ}$ (returned)** | **$10.70\text{ pJ}$ ($1.2\%$ of op)** | **Yes ($\Delta V_m/\Delta V_C = 0.147$)** |

### 10.2 Full 3D Navier--Stokes Fredkin Cell Verification at $15\text{ mm}$ and $0.441\text{ mm}$ (`jobs/fredkin_3d/kaggle-output/fredkin_3d_results.json`)

We simulate the complete three-vessel 3D Fredkin geometry ($T_1$, $T_2$, $C$, connecting channel, sealed control sense duct, midpoint Darcy/Brinkman slit throat, and strictly passive bilateral elastic membrane volume coupling) using FP64 symplectic staggered-MAC 3D compressible viscous Navier--Stokes across **$1{,}221{,}132$ fluid voxels** ($\Delta x / R = 0.028$: $\Delta x = 0.420\text{ mm}$ at $R = 15.0\text{ mm}$; $\Delta x = 12.35\,\mu\mathrm{m}$ at $R = 0.441\text{ mm}$) across all eight operating cases on Kaggle dual T4 GPUs ($1{,}718\text{ s}$ total wall time):

### Table 10.2 — Live 3D Navier--Stokes Full Fredkin Cell Results ($1{,}221{,}132$ Fluid Voxels, $C = 1$ SWAP and $C = 0$ IDENTITY)

| Regime & Control State | $T_{\mathrm{swap,3D}}$ | Transfer $p_2/p_1(0)$ | Return $p_1/p_1(0)$ | Isolation $1-|p_2/p_1(0)|$ | Target 3D $E_{\mathrm{targ}}$ | Elastic $E_{\mathrm{mem}}$ (Returned) | Squeeze-Film $E_{\mathrm{sq}}$ | Total Op $E_{\mathrm{tot}}$ | Control $C$ Amp. (Energy) Retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **15 mm $\mathrm{MnCl}_2$ self-driven ($4.02\text{ Pa}, 470\text{ ms}$) — $C=1$** | $481.4\text{ ms}$ | **45.70%** | $12.65\%$ | — | $17.27\text{ nJ}$ | $3.21\text{ nJ}$ | $0.340\text{ nJ}$ | **$17.69\text{ nJ}$** | **99.15% (98.31%)** |
| **15 mm $\mathrm{MnCl}_2$ self-driven ($4.02\text{ Pa}, 470\text{ ms}$) — $C=0$** | $470.4\text{ ms}$ | $1.05\%$ | **66.48%** | **98.95%** | $12.62\text{ nJ}$ | $0$ | $0$ | **$12.62\text{ nJ}$** | **100.00% (100.00%)** |
| **15 mm $\mathrm{MnCl}_2$ high-$Q$ ($0.50\text{ Pa}, 50\text{ ms}$) — $C=1$** | $49.66\text{ ms}$ | **84.93%** | $4.42\%$ | — | $1.084\text{ pJ}$ | $481\text{ pJ}$ | $3.200\text{ nJ}$ | **$3.202\text{ nJ}$** | Externally assisted |
| **15 mm $\mathrm{MnCl}_2$ high-$Q$ ($0.50\text{ Pa}, 50\text{ ms}$) — $C=0$** | $49.66\text{ ms}$ | $12.07\%$ | **77.35%** | **87.93%** | $1.522\text{ pJ}$ | $0$ | $0$ | **$1.522\text{ pJ}$** | **100.00% (100.00%)** |
| **$0.441\text{ mm}$ water $1\text{ aJ}$ bare ($0.50\text{ Pa}, 0.205\text{ ms}$) — $C=1$** | $0.2052\text{ ms}$ | **70.06%** | $10.82\%$ | — | **$1.116\text{ aJ}$** | $12.23\text{ fJ}$ | **$10.70\text{ pJ}$** | **$10.70\text{ pJ}$** | Externally assisted |
| **$0.441\text{ mm}$ water $1\text{ aJ}$ bare ($0.50\text{ Pa}, 0.205\text{ ms}$) — $C=0$** | $0.2050\text{ ms}$ | $4.17\%$ | **76.78%** | **95.83%** | **$0.924\text{ aJ}$** | $0$ | $0$ | **$0.924\text{ aJ}$** | **100.00% (100.00%)** |
| **$0.441\text{ mm}$ water self-driven ($13.0\text{ kPa}, 0.205\text{ ms}$) — $C=1$** | $0.2052\text{ ms}$ | **64.50%** | $5.29\%$ | — | $0.877\text{ nJ}$ | $0.252\text{ nJ}$ | $10.70\text{ pJ}$ | **$0.890\text{ nJ}$** | **99.62% (99.24%)** |
| **$0.441\text{ mm}$ water self-driven ($13.0\text{ kPa}, 0.205\text{ ms}$) — $C=0$** | $0.2050\text{ ms}$ | $4.17\%$ | **76.78%** | **95.83%** | $0.624\text{ nJ}$ | $0$ | $0$ | **$0.624\text{ nJ}$** | **100.00% (100.00%)** |

Three quantitative conclusions follow directly from Table 10.2:

1. **Full self-driven Fredkin operation holds on the $15\text{ mm}$ benchtop cell at the G1 operating well ($4.02\text{ Pa}$):** Control $C$ autonomously opens and re-closes the slit membrane using $13.0\%$ of its own fluid volume, achieving $45.70\%$ swap transfer ($3.6:1$ contrast) at $C = 1$, $98.95\%$ isolation and $66.48\%$ return at $C = 0$, $1.9\%$ actuation overhead ($0.340\text{ nJ}$ squeeze-film + $0.068\text{ nJ}$ 3D membrane-duct back-action), and **$99.15\%$ Control $C$ amplitude retention ($98.31\%$ energy retention)** after a complete open--swap--close cycle.
2. **Mechanical pinch actuation exposes a fundamental scaling bottleneck at the $0.441\text{ mm}$, $1\text{ aJ}$ point:** At $R = 0.441\text{ mm}$ and $\Delta p = 0.50\text{ Pa}$, the 3D target fluid swap itself dissipates **$1.116\text{ aJ}$** ($C = 1$, $70.06\%$ transfer) and **$0.924\text{ aJ}$** ($C = 0$, $95.83\%$ isolation), matching the $1\text{ aJ}$ target. However, the target fluid displacement is only $1.4\text{ nm}$ ($\Delta V_T = 8.1\text{ fL}$), while physically pinching the $88.2\,\mu\mathrm{m}$ channel across $h_{\mathrm{open}} = 31.8\,\mu\mathrm{m}$ sweeps $\Delta V_m = 31.1\text{ pL} = 3{,}833\,\Delta V_T$. That fixed geometric stroke incurs a pressure-independent Reynolds squeeze-film viscous loss $E_{\mathrm{sq}} \propto \mu R^3 / t_{\mathrm{act}} = \mathbf{10.70\text{ pJ}}$ at $t_{\mathrm{act}} = 0.103\text{ ms}$ (dropping to $5.35\text{ fJ}$ at adiabatic $t_{\mathrm{act}} = 205\text{ ms}$, `data/fredkin_valve_design.json`).
3. **Self-driven microfluidic Fredkin operation at $0.441\text{ mm}$ locks in at $\Delta p = 13.0\text{ kPa}$:** Raising operating pressure so $\Delta V_C = C_h \Delta p$ exceeds $\Delta V_m$ ($14.7\%$ stroke ratio) restores autonomous self-driven control with **$64.50\%$ swap transfer ($12.2:1$ contrast)**, **$95.83\%$ isolation**, $1.2\%$ squeeze-film overhead ($10.70\text{ pJ}$ out of $0.890\text{ nJ}$), and **$99.62\%$ Control $C$ amplitude retention ($99.24\%$ energy retention)**.

---

## 11. Sub-Landauer ($< k_B T \ln 2$) $300\text{ K}$ Fluidic Swap Gate and 3D Verification

To dissipate strictly less than Landauer's bound $k_B T \ln 2 = 2.8710\text{ zJ}$ per swap at $T = 300\text{ K}$ while holding signal amplitude at $\mathrm{SNR}_{\mathrm{th}} = 10$ above the thermal equipartition noise floor ($E_0 = 50\,k_B T = 207.10\text{ zJ}$), the fractional energy loss per swap must stay below $1.386\%$, requiring an effective swap quality factor $Q_{\mathrm{eff}} > 453$ (modal $Q > 567$). We search across seven fluids, scale $R \in [10, 75]\text{ mm}$, cavity aspect $\gamma \in \{1.0, 1.5, 2.0\}$, neck geometry $(d_{\mathrm{ch}}/R, L_{\mathrm{ch}}/R)$, and rigid acoustic vs. compliant-wall compliance (`sim/sub_landauer_search.py`, `data/sub_landauer_search.json`), and verify the design point in full 3D compressible Navier--Stokes on Kaggle dual T4 GPUs (`jobs/sub_landauer_3d/run.py`, `jobs/sub_landauer_3d/kaggle-output/sub_landauer_3d_results.json`).

### 11.1 Physics Search and Architecture: Hermetically Sealed 4-Cavity Dual-Rail Acoustic Monolith

Three physical mechanisms govern the sub-Landauer optimum at $300\text{ K}$:

1. **Rigid-wall acoustic modes ($C_{\mathrm{wall}} = 1.0$) maximize $Q$ and eliminate diaphragm hysteresis:** Replacing low-frequency compliant membranes with the intrinsic bulk modulus $K = \rho c_0^2$ of a liquid inside rigid monolithic cavities (fused silica, sapphire, or 316SS, $Q_{\mathrm{wall}} \ge 5\times 10^4$) lifts the swap frequency into the $0.8\text{--}2.5\text{ kHz}$ sub-wavelength acoustic band ($k_- \cdot 2R \le 0.80$), raising the Womersley number to $\alpha_W \sim 1{,}000\text{--}4{,}800$ and shrinking the viscous Stokes boundary layer to $\delta_S = \sqrt{2\nu/\omega_-} \approx 15\,\mu\mathrm{m}$. Spherical cavities ($\gamma = 1.0$) minimize surface-to-volume thermal boundary-layer loss.
2. **Hermetic 4-cavity dual-rail closure eliminates acoustic monopole radiation identically:** Any local restoring port $M_0$ vented to an external reservoir radiates acoustic monopole power with $Q_{\mathrm{rad}} = \frac{2\pi L_{\mathrm{eff,0}}}{k_+ A_0} \approx 87$, capping $Q_{\mathrm{eff}} < 90$ and blocking sub-Landauer operation. Encoding each logical bit as the differential pressure $p_A = \frac{1}{2}(p_1 - \bar{p}_1)$ across a sealed twin-sphere pair $(T_1, \bar{T}_1)$ joined by an internal local rail neck ($L_{\mathrm{rail}} = 2 M_0 = \frac{5}{4} L_{\mathrm{ch}}$, exact pressure node at its midpoint), coupled to an identical pair $(T_2, \bar{T}_2)$ by two symmetric necks $L_{\mathrm{ch}}$ inside a single hermetically sealed block, sets external monopole radiation identically to zero ($Q_{\mathrm{rad}} = \infty$). Equipartition on the single differential mode gives $\langle E_{\mathrm{pot}} \rangle = \frac{1}{2} k_B T \implies p_{\mathrm{th}} = \sqrt{k_B T / (2 C_h)}$ and $E_0 = 50\,k_B T = 207.10\text{ zJ}$ at $\mathrm{SNR}_{\mathrm{th}} = 10$.
3. **Complete $300\text{ K}$ analytical loss accounting:** Every candidate in Table 11.1 includes exact Bessel--Womersley viscous pipe shear, Ingard/Rayleigh flanged-end wall shear ($\delta L_{\mathrm{visc}} = 2 a_{\mathrm{ch}}$), Kirchhoff thermal boundary-layer dissipation ($1 + (\gamma_{\mathrm{th}}-1)/\sqrt{\mathrm{Pr}}$) in both necks and spherical cavities, bulk acoustic attenuation $\alpha_{\mathrm{ac}}/f^2$, and monolithic wall structural damping.

### Table 11.1 — Strict Sub-Wavelength ($k_-\cdot 2H \le 0.80$) Pure Rigid-Wall ($C_{\mathrm{wall}} = 1.0$) Dual-Rail Acoustic Optima at $300\text{ K}$ ($R = 75.0\text{ mm}, \gamma = 1.0, d_{\mathrm{ch}} = 37.5\text{ mm}, L_{\mathrm{ch}} = 52.5\text{ mm}$, $E_0 = 50\,k_B T = 207.10\text{ zJ}$)

| Fluid ($300\text{ K}$) | $f_+$ / $f_-$ (Hz) | $T_{\mathrm{swap}}$ (ms) | $\alpha_W$ | $Q_{\mathrm{ch}}$ / $Q_+$ / $Q_-$ | Analytical $Q_{\mathrm{eff}}$ | Analytical Loss | Analytical $E_{\mathrm{diss}}$ (zJ) | $E_{\mathrm{diss}} / k_B T \ln 2$ | $\Delta p_{\mathrm{sig}}$ ($\mathrm{SNR}=10$) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **Liquid Mercury** | $794.6 / 1{,}191.9$ | $1.259$ | $4{,}841$ | $1{,}645 / 1{,}159 / 1{,}537$ | **1,087.9** | $0.576\%$ | **1.193** | **0.415** | $2.582\text{ mPa}$ |
| **Galinstan** | $1{,}501.5 / 2{,}252.3$ | $0.666$ | $3{,}654$ | $1{,}532 / 1{,}121 / 1{,}457$ | **1,040.8** | $0.602\%$ | **1.246** | **0.434** | $3.366\text{ mPa}$ |
| **Acetone** | $638.4 / 957.6$ | $1.566$ | $2{,}340$ | $1{,}301 / 1{,}018 / 1{,}277$ | **927.0** | $0.676\%$ | **1.399** | **0.487** | $0.500\text{ mPa}$ |
| **n-Pentane** | $550.7 / 826.1$ | $1.816$ | $2{,}269$ | $1{,}282 / 1{,}007 / 1{,}260$ | **916.2** | $0.683\%$ | **1.415** | **0.493** | $0.383\text{ mPa}$ |
| **DI Water (Selected)** | **$823.0 / 1{,}234.5$** | **$1.215$** | **$1{,}784$** | **$1{,}174 / 969 / 1{,}180$** | **868.4** | **$0.721\%$** | **1.493** | **0.520** | **$0.513\text{ mPa}$** |
| **$1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$** | $882.1 / 1{,}323.2$ | $1.134$ | $1{,}469$ | $967 / 798 / 972$ | **715.1** | $0.875\%$ | **1.812** | **0.631** | $0.837\text{ mPa}$ |
| Pressurized He ($20\text{ bar}$) | $558.0 / 837.0$ | $1.792$ | $546$ | $198 / 141 / 186$ | 132.3 | $4.637\%$ | 9.603 | 3.345 | $0.028\text{ mPa}$ |

In pure DI water at the same optimal aspect ($\gamma = 1.0, d_{\mathrm{ch}}/R = 0.50, L_{\mathrm{ch}}/R = 0.70, k_-\cdot 2R = 0.775$), sub-Landauer operation begins at **$R = 25.0\text{ mm}$** ($d_{\mathrm{ch}} = 12.5\text{ mm}, f_+ = 2{,}469\text{ Hz}, Q_{\mathrm{eff}} = 500.8, E_{\mathrm{diss}} = 2.582\text{ zJ} = 0.899\,k_B T \ln 2$) and improves monotonically as $Q_{\mathrm{eff}} \propto \sqrt{R}$ through $R = 50\text{ mm}$ ($0.637\,k_B T \ln 2$) to the **$R = 75.0\text{ mm}$** flagship point ($0.520\,k_B T \ln 2$ analytically; $0.432\,k_B T \ln 2$ in full 3D simulation). Pressurized helium gas remains above Landauer ($3.345\,k_B T \ln 2$) due to high kinematic viscosity and thermal boundary-layer dissipation ($\gamma_{\mathrm{th}} = 5/3$).

### 11.2 Live 3D Compressible Navier--Stokes Verification on Kaggle Dual T4 (`jobs/sub_landauer_3d/kaggle-output/sub_landauer_3d_results.json`)

We simulate the entire hermetically sealed 4-cavity dual-rail monolith ($T_1, \bar{T}_1, T_2, \bar{T}_2$, both rail necks, and both coupling necks, zero external ports) in FP64 symplectic staggered-MAC 3D compressible linearized Navier--Stokes at physical sound speeds ($c_0 = 1502\text{ m/s}$ water, $1610\text{ m/s}$ $\mathrm{MnCl}_2$, $1450\text{ m/s}$ mercury), resolving **$247 \times 237 \times 105 = 6{,}146{,}595$ grid voxels ($2{,}170{,}544$ fluid voxels, $\Delta x = 1.50\text{ mm}$, $25.0$ voxels across every $37.5\text{ mm}$ neck, cavity volume accuracy $0.015\%$, Cauchy smooth wall-area accuracy $0.95\%$)**. Every wall-adjacent velocity face carries exact sub-grid Kirchhoff--Stokes oscillatory shear ($\sqrt{\rho\mu\omega/2}\,[1 + (\gamma_{\mathrm{th}}-1)/\sqrt{\mathrm{Pr}}]$) projected onto the smooth Cauchy surface area, alongside physical interior viscosity, cavity thermal boundary-layer loss, bulk acoustic attenuation, and monolithic wall damping.

Zero-drag symplectic tests over three full oscillation cycles verify a relative Hamiltonian energy drift of **$1.27\times 10^{-16}$** (DI water), **$1.69\times 10^{-16}$** ($\mathrm{MnCl}_2$), and **$2.01\times 10^{-16}$** (mercury), proving numerical dissipation is $Q_{\mathrm{num}} > 10^{12}$ ($10^9\times$ cleaner than physical damping). Secant calibration on the 3D fluid mesh locks the rail neck length to **$L_{\mathrm{rail,3D}} = 68.44\text{ mm}$**, setting the true 3D PDE eigenfrequency ratio to $f_{-,3\mathrm{D}} / f_{+,3\mathrm{D}} = \mathbf{1.5005}$ ($k_-\cdot 2R = 0.793 < 0.80$):

### Table 11.2 — Live 3D Compressible Navier--Stokes Sub-Landauer Swap Gate Results ($300\text{ K}$, $2{,}170{,}544$ Fluid Voxels, $\mathrm{SNR}_{\mathrm{th}} = 10$, $E_0 = 50\,k_B T = 207.10\text{ zJ}$)

| Fluid & Gate State | 3D $f_+$ / $f_-$ (Hz) | 3D $Q_+$ / $Q_-$ (Ringdown) | 3D $T_{\mathrm{swap}}$ (ms) | Core Probe Amp. ($0.85R$) | Core Probe Resid. / Iso. | 3D Loss $\Delta E / E_0$ | 3D $Q_{\mathrm{eff}}$ (Modal Check) | 3D $E_{\mathrm{diss}}$ (zJ) | 3D $E_{\mathrm{diss}} / k_B T \ln 2$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **DI Water — OPEN SWAP** | $842.3 / 1{,}263.8$ | $1{,}145.2 / 1{,}423.8$ | $1.1845$ | **99.92%** | $0.12\%$ ($834:1$) | **0.599%** | **1,045.8** ($1{,}038.1$) | **1.241** | **0.432** |
| **DI Water — CLOSED ID** | $842.3$ | $1{,}145.2$ | $1.1811$ | **100.12%** | **99.998%** | **0.540%** | — | **1.119** | **0.390** |
| **$1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ — OPEN SWAP** | $902.8 / 1{,}354.7$ | $940.1 / 1{,}169.4$ | $1.1050$ | **99.86%** | $0.12\%$ ($822:1$) | **0.729%** | **859.2** ($852.4$) | **1.509** | **0.526** |
| **$1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ — CLOSED ID** | $902.8$ | $940.1$ | $1.1019$ | **100.06%** | **99.998%** | **0.658%** | — | **1.363** | **0.475** |
| **Liquid Mercury — OPEN SWAP** | $813.1 / 1{,}220.0$ | $1{,}325.3 / 1{,}672.9$ | $1.2270$ | **99.97%** | $0.12\%$ ($850:1$) | **0.513%** | **1,221.9** ($1{,}211.3$) | **1.062** | **0.370** |
| **Liquid Mercury — CLOSED ID** | $813.1$ | $1{,}325.3$ | $1.2235$ | **100.15%** | **99.998%** | **0.468%** | — | **0.969** | **0.338** |

Direct 3D time-domain OPEN swap dissipation agrees with the independent 3D multi-cycle modal ringdown cross-check to within **$0.7\text{--}0.8\%$** across all three liquids ($0.432$ vs. $0.435\,k_B T \ln 2$ in DI water; $0.526$ vs. $0.530$ in $\mathrm{MnCl}_2$; $0.370$ vs. $0.373$ in mercury). The 3D spherical-junction $Q_{\mathrm{eff}}$ exceeds the conservative 1D flat-flange Ingard bound by $12\text{--}20\%$ because smooth spherical cavity walls around the neck mouths carry gentler corner shear than a razor-sharp $90^\circ$ flat baffle. Both the conservative analytical bound ($0.415\text{--}0.631\,k_B T \ln 2$) and the full 2.17M-fluid-voxel 3D simulation ($0.370\text{--}0.526\,k_B T \ln 2$) establish that a room-temperature ($300\text{ K}$) hermetically sealed dual-rail liquid acoustic swap gate operates strictly below Landauer's bound at $\mathrm{SNR}_{\mathrm{th}} = 10$.

### 11.3 Energy-Balance Reconciliation of Transfer, Return, and Probe Amplitudes (`jobs/sub_landauer_3d/kaggle-output/section11_3_energy_audit.json`)

The core probe amplitude entries of Table 11.2 report local core-sphere ($r \le 0.85 R$) mean pressure amplitudes, where the closed-neck return probe reads $100.12\%$ in DI water beside a $0.541\%$ total energy loss and the open-swap probe reads $99.92\%$ beside a $0.599\%$ energy loss. Any mode-amplitude metric derived from the global energy balance is strictly bounded above by $\sqrt{1 - \eta_{E,\mathrm{diss}}}$ ($99.729\%$ closed and $99.700\%$ open in DI water). To place transfer, return, and dissipation on the identical energy ledger, we partition the exact $247 \times 237 \times 105$ ($2{,}170{,}544$ fluid-voxel, $\Delta x = 1.50\text{ mm}$) symplectic Hamiltonian across the midpoint symmetry plane $y = 0$ into Target 1 half-domain energy $E_{\mathcal{D}_1}$ ($y < 0$) and Target 2 half-domain energy $E_{\mathcal{D}_2}$ ($y > 0$), with the $y = 0$ slice split equally (`jobs/sub_landauer_3d/audit_energy_balance.py`):

$$\eta_{E,\mathrm{xfer}} = \frac{E_{\mathcal{D}_2}(T)}{E_0}, \qquad \eta_{E,\mathrm{ret}} = \frac{E_{\mathcal{D}_1}(T)}{E_0}, \qquad \eta_{E,\mathrm{diss}} = \frac{E_0 - E_{\mathrm{tot}}(T)}{E_0}, \qquad \eta_{E,\mathrm{xfer}} + \eta_{E,\mathrm{ret}} + \eta_{E,\mathrm{diss}} = 1.$$

Across all six runs in Table 11.3, the exact energy-balance identity closes to $\le 1.1 \times 10^{-16}$ (IEEE-754 machine precision):

### Table 11.3 — Exact 3D Modal Energy Fractions vs. Probe Pressure Amplitudes at the Section 11.2 Operating Point ($300\text{ K}$, $\Delta x = 1.50\text{ mm}$, $2{,}170{,}544$ Fluid Voxels)

| Fluid & Gate State | Modal Energy Transfer $\eta_{E,\mathrm{xfer}}$ | Modal Energy Return $\eta_{E,\mathrm{ret}}$ | Energy Loss $\eta_{E,\mathrm{diss}}$ ($E_{\mathrm{diss}} / k_B T \ln 2$) | Modal RMS Amp. $\sqrt{\eta_E}$ | Energy Ceiling $\sqrt{1-\eta_{E,\mathrm{diss}}}$ | Full-Sphere Mean Probe | Core ($0.85R$) Probe Amp. | Energy Closure Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DI Water — OPEN SWAP** | **98.753%** | $0.648\%$ | $0.599\%$ ($0.432$) | **99.375%** | $99.700\%$ | $99.526\%$ | $99.928\%$ | $0.0\times 10^{0}$ |
| **DI Water — CLOSED ID** | $2.1\times 10^{-5}\%$ | **99.459%** | $0.541\%$ ($0.390$) | **99.729%** | $99.729\%$ | $99.811\%$ | $100.122\%$ | $0.0\times 10^{0}$ |
| **$1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ — OPEN SWAP** | **98.624%** | $0.648\%$ | $0.729\%$ ($0.526$) | **99.309%** | $99.635\%$ | $99.461\%$ | $99.862\%$ | $0.0\times 10^{0}$ |
| **$1.5\,\mathrm{M}$ $\mathrm{MnCl}_2$ — CLOSED ID** | $2.1\times 10^{-5}\%$ | **99.342%** | $0.658\%$ ($0.475$) | **99.670%** | $99.670\%$ | $99.752\%$ | $100.062\%$ | $0.0\times 10^{0}$ |
| **Liquid Mercury — OPEN SWAP** | **98.839%** | $0.648\%$ | $0.513\%$ ($0.370$) | **99.418%** | $99.743\%$ | $99.570\%$ | $99.971\%$ | $1.1\times 10^{-16}$ |
| **Liquid Mercury — CLOSED ID** | $2.1\times 10^{-5}\%$ | **99.532%** | $0.468\%$ ($0.337$) | **99.766%** | $99.766\%$ | $99.848\%$ | $100.158\%$ | $0.0\times 10^{0}$ |

Two fluid-independent geometric effects account for the entire difference between the core-sphere probe amplitudes and the exact modal RMS amplitudes $\sqrt{\eta_E}$:

1. **Finite-wavelength ($k_-\cdot 2R = 0.793$) spatial mode shape and initial-ramp cavity overtone ($+0.39\%$ closed, $+0.40\%$ open at the core probe):** The initial state fills each cavity sphere uniformly ($p_0 = 1.000$) with a piecewise-linear ramp across the neck bores. The true 3D Helmholtz eigenmode at $kR \approx 0.40$ depresses pressure near the open neck apertures and peaks gently toward the cavity core ($r \le 0.85 R$), raising the core-sphere probe $+0.311\%$ above the full-sphere volume mean on CLOSED return ($100.122\%$ vs. $99.811\%$ in water; identical $+0.310\%$ in $\mathrm{MnCl}_2$ and mercury). The remaining $+0.082\%$ gap between the full-sphere mean ($99.811\%$) and the exact modal RMS amplitude ($99.729\%$) arises from a low-amplitude standing spherical overtone ($f_{\mathrm{cav}} \sim c_0 / 2R$) excited by the slope discontinuity at the neck mouths, which interferes constructively at $t = T_{\mathrm{ret}}$.
2. **Fluid-independent residual acoustic energy in $\mathcal{D}_1$ during OPEN swap ($\eta_{E,\mathrm{ret}} = 0.648\%$ in all three liquids):** Across DI water ($0.6480\%$), $\mathrm{MnCl}_2$ ($0.6476\%$), and liquid mercury ($0.6480\%$), the residual half-domain energy in Target 1 at $T_{\mathrm{swap}}$ is identical to three significant digits, confirming a purely geometric acoustic origin: $0.135\%$ from the $y > 0$ tail of the initial open-neck pressure ramp, $< 0.001\%$ from the $0.031\%$ mode-ratio detuning ($f_-/f_+ = 1.50047$), and $0.51\%$ in a zero-mean internal dipole overtone inside $\mathcal{D}_1$ (full-sphere RMS $5.97\%$, while its volume-averaged core probe cancels to $0.121\%$). Subtracting both $\eta_{E,\mathrm{ret}} = 0.648\%$ and $\eta_{E,\mathrm{diss}}$ places the true OPEN modal energy transfer strictly at **$98.753\%$** (DI water, $\sqrt{\eta_E} = 99.375\%$), **$98.624\%$** ($\mathrm{MnCl}_2$, $\sqrt{\eta_E} = 99.309\%$), and **$98.839\%$** (mercury, $\sqrt{\eta_E} = 99.418\%$), and CLOSED modal energy return at **$99.459\%$** (water, $\sqrt{\eta_E} = 99.729\%$), **$99.342\%$** ($\mathrm{MnCl}_2$, $\sqrt{\eta_E} = 99.670\%$), and **$99.532\%$** (mercury, $\sqrt{\eta_E} = 99.766\%$), with every CLOSED amplitude matching $\sqrt{1 - \eta_{E,\mathrm{diss}}}$ identically.

---

## 12. Remaining Open Engineering Questions

1. **Equatorial static-pressure probe intrusion:** Measuring $p(r, 0)$ on the equatorial midplane $z = 0$ through the lower wall ($z_{\mathrm{wall}}(r_*) = -22.11\text{ mm}$, $z_{\mathrm{wall}}(r_{\mathrm{out}}) = -11.84\text{ mm}$) requires either flush wall taps corrected by the exact Theorem A4 axial pressure term $+\rho U^2(w^2 - w^4/2) - 2\mu U(4/R^2 + 1/H^2)z$ or retracted $\varnothing 0.8\text{ mm}$ static capillary sleeves. Which method yields lower systematic bias on G1-01 and G4-04?
2. **MEMS narrowband lock-in bandwidth and thermal drift:** Reaching $0.01\text{ Pa}$ narrowband RMS on G4-04 ($N_{\mathrm{coh}} = 66$ cycles, $31\text{ s}$ in $\mathrm{MnCl}_2$) requires temperature-compensated differential pressure bridges. What calibration cadence between the active cells and the central $K = 0$ null cylinder maintains common-mode drift below $0.005\text{ Pa}$ over a 1-minute run?
3. **Optical Vernier seam readout mechanics:** How are the $2\,\mu\mathrm{rad}$ Vernier and $10\,\mu\mathrm{rad}$ quadrature optical encoders coupled to the fluid return angle at $(r_{\mathrm{out}}, +35^\circ)$—via neutrally buoyant reflective micro-rotors/PIV cross-correlation or via an optically tracked phase-locked dye/tracer front—and what tracer density minimizes optical attenuation across the $80\text{ mm}$ PMMA stack?
4. **Cast PMMA slab procurement, $\mathrm{RuO_2}$-Ti strip bonding, and BOM budget:** What is the vendor quote for two $240 \times 40\text{ mm}$ vapor-polished cast PMMA halves, $48\times$ laser-cut $\mathrm{RuO_2}$-Ti foil strips, MnZn 3C90 quadrupole pole bars, and $\varnothing 22\text{ mm}$ sapphire optical/thermal windows under the benchtop build budget?

---

## 13. Controlled Swap at $300\text{ K}$ with Switching Inside the Energy Budget

In Section 11 each run holds the coupling necks permanently open or solid-walled. Here we close the switching loop at $300\text{ K}$: a physical control bit $C \in \{0, 1\}$, held against thermal noise at the identical $\mathrm{SNR}_{\mathrm{th}} = 10$ energy $E_C = E_0 = 50\,k_B T = 207.10\text{ zJ}$, switches both coupling necks between OPEN ($C = 1$) and CLOSED ($C = 0$) during gate operation. Every design variable is co-optimized jointly—working fluid, sphere radius $R$, independent coupling-neck geometry $(d_{\mathrm{ch}}, L_{\mathrm{ch}})$ and rail-neck geometry $(d_{\mathrm{rail}}, L_{\mathrm{rail}})$, cavity wall compliance factor $C_w$, integer beat ratio $(N+1):N$ ($N \in \{1, 2, 4, 6\}$), switching time $t_{\mathrm{sw}}$, and switching mechanism—counting every joule of switching work stored, the share returned, the unreturned mechanical, viscous, control-port, and rarefied-gas losses, any parametric work exchanged with the target acoustic field, and the target swap dissipation (`sim/controlled_swap_300k_search.py`, `sim/cooptimize_controlled_swap_300k.py`, `jobs/coopt_controlled_swap_3d/run.py`).

### 13.1 Switching Mechanism Selection and Joint Co-Optimization (`data/controlled_swap_300k_search.json`, `data/cooptimize_controlled_swap_300k.json`)

Four physical switching families are evaluated on the full energy ledger (Theorem A6 already eliminates a single-phase paramagnetic Kelvin barrier, as verified in Section 10.1):

1. **Pure wet fluidic valves (pinch slit and rotary butterfly vane):** Any solid blade sweeping across a liquid bore of diameter $d_{\mathrm{ch}}$ during time $t_{\mathrm{sw}}$ generates Stokes wall shear scaling as $E_{\mathrm{visc}} \propto \mu d_{\mathrm{ch}}^3 / t_{\mathrm{sw}}$ while the target cavity rings down on timescale $\tau_{\mathrm{cav}} = Q_+ / \Omega_+$. Enforcing $C = 1$ transfer $\ge 50\%$ and $C = 0$ isolation $\ge 90\%$ across all five fluids ($R \in [0.1, 200]\text{ mm}$), the global wet-valve minimum is an n-pentane pinch slit at $R = 0.10\text{ mm}$, $d_{\mathrm{ch}} = 50\,\mu\mathrm{m}$, $t_{\mathrm{sw}} = 8.06\,\mu\mathrm{s}$: **$E_{\mathrm{tot}} = 12.25\text{ pJ} = 4.27 \times 10^9\,k_B T \ln 2$** ($2.72 \times 10^{10}\,k_B T \ln 2$ in DI water; $3.60 \times 10^{10}\,k_B T \ln 2$ in mercury; rotary butterfly vanes sit $26\times$ higher at $1.12 \times 10^{11}\,k_B T \ln 2$ in n-pentane).
2. **Solid-to-solid mechanical contact latch in vacuum:** Even eliminating wet blade drag, closing and peeling a $1.4\,\mu\mathrm{m}^2$ silicon contact pad incurs irreversible van der Waals adhesion $E_{\mathrm{adh}} = 2\gamma_{\mathrm{adh}} A_{\mathrm{pad}} \approx 28\text{ fJ} = 9.8 \times 10^6\,k_B T \ln 2$ per cycle.
3. **Winning mechanism — dry vacuum-backed acoustic septum with contactless monolithic flexure stiffness modulation:** Each coupling neck is hermetically sealed at $y = 0$ by a thin, rigid silicon septum ($t_s = 0.30\text{ mm}$) whose wet face undergoes only the sub-picometer acoustic displacement $x_{\mathrm{ac}} = C_h p_{\mathrm{sig}} / A_{\mathrm{ch}} \sim 1.5\text{ pm}$ (zero macroscopic wet valve stroke and zero solid-to-solid contact). On the $1\text{ mPa}$ vacuum side, a single-stage monolithic silicon flexure lever of mechanical advantage $G$ couples the septum to a transverse stiffness-modulating nanobeam of thickness $h_{\mathrm{flex}}$ (constrained by real continuum mechanics: reflected lever inertia $\frac{1}{3}m_{\mathrm{arm}} G^2 \le 0.08\,M_T$, arm bending stiffness $k_{\mathrm{bend}} \ge 5\,k_{\mathrm{tip}}$, short arm $\ell_1 \ge 5\,\mu\mathrm{m}$, $\ell_2 \le 20\text{ mm}$). Modulating the septum spring between $k_{\mathrm{open}} = 0.005\,k_{\mathrm{neck}}$ and $k_{\mathrm{closed}} = \alpha\,k_{\mathrm{neck}}$ ($\alpha = 20$, giving $1 - (1+\alpha)^{-2} = 99.77\%$ ideal modal energy isolation) sets an exact elastic stiffness-energy floor across the two necks:
   $$E_{\mathrm{sw,stored}} = 2 \cdot \frac{\pi^4}{288}\,\frac{\alpha\,M_T \Omega_-^2}{G^2}\,h_{\mathrm{flex}}^2, \qquad M_T \Omega_-^2 \propto \frac{\rho c_0^2}{C_w}\,R\left(\frac{d_{\mathrm{ch}}}{R}\right)^4.$$
   Decoupling the coupling-neck diameter from the rail-neck diameter ($d_{\mathrm{ch}} < d_{\mathrm{rail}}$) lowers $M_T \Omega_-^2$ as $(d_{\mathrm{ch}}/R)^4$ while keeping rail $Q_+$ high, reducing switching dissipation by **$130\times$** relative to the fixed Section 11 aspect ratio ($d_{\mathrm{ch}} = d_{\mathrm{rail}} = 0.50 R$, $R = 75\text{ mm}$).

Evaluating **Path A** (localized nonlinear element driven strictly by the $50\,k_B T = 207.1\text{ zJ}$ control bit alone, $E_{\mathrm{sw,stored}} \le 50\,k_B T$, zero external switching supply) vs. **Path B** (external conservative flexure clock supplying and reclaiming $E_{\mathrm{sw,stored}}$, steered at the pitchfork bifurcation by the $50\,k_B T$ control bit through a matched $d_{\mathrm{tap}} = d_{\mathrm{rail}}$ control port):

- **Path A (strictly self-driven, $E_{\mathrm{sw,stored}} \le 50\,k_B T$):** With standard $h_{\mathrm{flex}} = 50\text{ nm}$ silicon, zero valid designs exist up to $R = 500\text{ mm}, C_w = 400$ (minimum stored elastic energy $390.5\text{ zJ} = 1.89 \times 50\,k_B T$). At $h_{\mathrm{flex}} = 20\text{ nm}$, a self-driven $50\,k_B T$ point exists at $R = 300\text{ mm}$, $d_{\mathrm{ch}} = 30\text{ mm}$, $d_{\mathrm{rail}} = 105\text{ mm}$, $C_w = 200$ ($f_+ = 4.25\text{ Hz}$, $T_{\mathrm{swap}} = 235.4\text{ ms}$, $t_{\mathrm{sw}} = 30\text{ ms}$), where the low frequency lowers cavity $Q_+$ to $258.6$ and sets total dissipation to **$11.73\text{ zJ} = 4.085\,k_B T \ln 2$** ($94.72\%$ modal energy transfer).
- **Path B (external conservative flexure clock, supplied and returned):** Reclaiming $(1 - 2\pi / Q_{\mathrm{mech}})$ of $E_{\mathrm{sw,stored}}$ opens two distinct $R = 200\text{ mm}$ co-optimized operating regimes (Table 13.1):
  1. **Standard SOI single-crystal silicon ($h_{\mathrm{flex}} = 50\text{ nm}$, $Q_{\mathrm{mech}} = 10^6$, returning $99.99937\%$ of $E_{\mathrm{sw,stored}}$):** Co-optimized n-pentane reaches **$4.388\text{ zJ} = 1.528\,k_B T \ln 2$** in $2:1$ ($N = 1$, $C_w = 100$) and **$5.741\text{ zJ} = 2.000\,k_B T \ln 2$** in phase-preserving $3:2$ ($N = 2$, $C_w = 10$); extending $R$ to $500\text{ mm}$ reaches $3.224\text{ zJ} = 1.123\,k_B T \ln 2$ ($N = 1$) and $3.737\text{ zJ} = 1.301\,k_B T \ln 2$ ($N = 2$).
  2. **High-$Q$ nanomechanical flexure ($h_{\mathrm{flex}} = 20\text{ nm}$, $Q_{\mathrm{mech}} = 10^8$, returning $99.999994\%$ of $E_{\mathrm{sw,stored}}$):** Strictly sub-Landauer across all five liquids at $R = 200\text{ mm}$: **$1.796\text{ zJ} = 0.626\,k_B T \ln 2$** in $2:1$ n-pentane ($2.150\text{ zJ} = 0.749\,k_B T \ln 2$ in DI water; $2.077\text{ zJ} = 0.723\,k_B T \ln 2$ in mercury), and in strictly phase-preserving $3:2$ ($N = 2$) mode **$2.032\text{ zJ} = 0.708\,k_B T \ln 2$** in n-pentane ($2.709\text{ zJ} = 0.943\,k_B T \ln 2$ in DI water; $2.727\text{ zJ} = 0.950\,k_B T \ln 2$ in mercury). Reaching $Q_{\mathrm{mech}} = 10^8$ at $300\text{ K}$ requires tensile dissipation dilution in pre-stressed $\mathrm{Si_3N_4}$ strings/membranes with transverse geometric stiffness modulation (compressive Euler-buckled SOI silicon sits at $Q_{\mathrm{mech}} = 10^6$).

### Table 13.1 — Analytical Co-Optimization Across Switching Mechanisms, Fluids, and Beat Ratios at $300\text{ K}$ ($\mathrm{SNR}_{\mathrm{th}} = 10$, $E_0 = E_C = 207.10\text{ zJ}$)

| Mechanism & Regime | Fluid | $R$ / $d_{\mathrm{ch}}$ / $d_{\mathrm{rail}}$ (mm) | $C_w$, $(N+1):N$ | $t_{\mathrm{sw}}$ ($\mu\mathrm{s}$) | $E_{\mathrm{sw,stored}}$ | Returned Share | $E_{\mathrm{targ}} + E_{\mathrm{hold}}$ (zJ) | $E_{\mathrm{mech}} + E_{\mathrm{ctrl}}$ (zJ) | Total $E_{\mathrm{diss}}$ (zJ) | $E_{\mathrm{diss}} / k_B T \ln 2$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Wet pinch slit (global min)** | n-Pentane | $0.10 / 0.05 / 0.05$ | $1$, $3:2$ | $8.06$ | $414.2\text{ zJ}$ | $99.9\%$ | $179.7$ | $1.23\times 10^{10}$ | $1.23\times 10^{10}$ | $4.27\times 10^{9}$ |
| **Path A: Self-driven ($h=20\text{ nm}$)** | n-Pentane | $300 / 30 / 105$ | $200$, $3:2$ | $30{,}000$ | $207.1\text{ zJ}$ | $99.9994\%$ | $10.97$ | $0.760$ | $11.73$ | $4.085$ |
| **Path B: Std SOI Si ($50\text{ nm}, Q=10^6$)** | n-Pentane | $200 / 64 / 100$ | $100$, $2:1$ | $10{,}000$ | $121.3\text{ aJ}$ | $99.9994\%$ | $3.175$ | $1.213$ | **4.388** | **1.528** |
| **Path B: Std SOI Si ($50\text{ nm}, Q=10^6$)** | DI Water | $200 / 44 / 100$ | $100$, $2:1$ | $10{,}000$ | $172.7\text{ aJ}$ | $99.9994\%$ | $4.554$ | $1.399$ | **5.953** | **2.073** |
| **Path B: Std SOI Si ($50\text{ nm}, Q=10^6$)** | n-Pentane | $200 / 30 / 100$ | $10$, $3:2$ | $3{,}000$ | $269.5\text{ aJ}$ | $99.9994\%$ | $3.773$ | $1.968$ | **5.741** | **2.000** |
| **Path B: High-$Q$ ($20\text{ nm}, Q=10^8$)** | n-Pentane | $200 / 64 / 100$ | $4$, $2:1$ | $3{,}000$ | $1.65\text{ fJ}$ | $99.999994\%$ | $1.582$ | $0.214$ | **1.796** | **0.626** |
| **Path B: High-$Q$ ($20\text{ nm}, Q=10^8$)** | DI Water | $200 / 64 / 100$ | $4$, $2:1$ | $1{,}000$ | $5.93\text{ fJ}$ | $99.999994\%$ | $1.380$ | $0.770$ | **2.150** | **0.749** |
| **Path B: High-$Q$ ($20\text{ nm}, Q=10^8$)** | Mercury | $200 / 44 / 100$ | $4$, $2:1$ | $1{,}000$ | $8.74\text{ fJ}$ | $99.999994\%$ | $1.374$ | $0.704$ | **2.077** | **0.723** |
| **Path B: High-$Q$ ($20\text{ nm}, Q=10^8$)** | n-Pentane | $200 / 44 / 100$ | $1$, $3:2$ | $1{,}000$ | $4.16\text{ fJ}$ | $99.999994\%$ | $1.628$ | $0.404$ | **2.032** | **0.708** |
| **Path B: High-$Q$ ($20\text{ nm}, Q=10^8$)** | DI Water | $200 / 44 / 100$ | $2$, $3:2$ | $1{,}000$ | $3.58\text{ fJ}$ | $99.999994\%$ | $2.286$ | $0.423$ | **2.709** | **0.943** |

### 13.2 Full 3D Dynamic FSI Verification and Complete Joule-by-Joule Energy Ledger (`jobs/coopt_controlled_swap_3d/coopt_controlled_swap_3d_results.json`)

Both flagship $R = 200\text{ mm}$ decoupled-neck $3:2$ n-pentane monoliths are verified in live 3D staggered-MAC fluid--structure interaction (FSI) on GPU ($\Delta x = 6.0\text{ mm}$):

- **Design A (Sub-Landauer high-$Q$ flexure):** $R = 200\text{ mm}$, $d_{\mathrm{ch}} = 64\text{ mm}$, $L_{\mathrm{ch}} = 80\text{ mm}$, $d_{\mathrm{rail}} = 100\text{ mm}$, $L_{\mathrm{rail,3D}} = 346.6\text{ mm}$, $C_w = 2.0$, $193 \times 151 \times 71$ grid ($647{,}734$ fluid voxels), 3D modes $f_+ = 117.30\text{ Hz}$, $f_- = 177.33\text{ Hz}$ ($f_-/f_+ = 1.5118$), lever $G = 689$ ($m_{\mathrm{add}} = 7.59\%\,M_T$), $E_{\mathrm{sw,stored}}(20\text{ nm}) = 3.800\text{ fJ}$ ($23.75\text{ fJ}$ at $50\text{ nm}$), zero-drag FSI symplectic drift $3.58 \times 10^{-16}$.
- **Design B (Standard $Q_m = 10^6$ SOI silicon):** $R = 200\text{ mm}$, $d_{\mathrm{ch}} = 44\text{ mm}$, $L_{\mathrm{ch}} = 60\text{ mm}$, $d_{\mathrm{rail}} = 80\text{ mm}$, $L_{\mathrm{rail,3D}} = 440.9\text{ mm}$, $C_w = 25.0$, $211 \times 147 \times 71$ grid ($641{,}982$ fluid voxels), 3D modes $f_+ = 24.56\text{ Hz}$, $f_- = 37.85\text{ Hz}$ ($f_-/f_+ = 1.5412$), lever $G = 909$ ($m_{\mathrm{add}} = 7.66\%\,M_T$), $E_{\mathrm{sw,stored}}(50\text{ nm}) = 212.8\text{ aJ}$ ($34.0\text{ aJ}$ at $20\text{ nm}$), zero-drag FSI symplectic drift $3.06 \times 10^{-16}$.

During every $C = 1$ run, both coupling septa dynamically ramp their stiffness $k(t)$ exponentially on a raised-cosine profile from $k_{\mathrm{closed}} = 20\,k_{\mathrm{neck}}$ to $k_{\mathrm{open}} = 0.005\,k_{\mathrm{neck}}$ over $[0, t_{\mathrm{sw}}]$, hold OPEN for the phase-matched duration $t_{\mathrm{open}}(t_{\mathrm{sw}})$ computed from the exact WKB beat integral $\int_0^{T_{\mathrm{gate}}} (\omega_-(t) - \omega_+)\,dt = \pi$, and re-lock to $k_{\mathrm{closed}}$ over $[t_{\mathrm{sw}} + t_{\mathrm{open}}, T_{\mathrm{gate}}]$ with the closing spring datum re-anchored at the zero-velocity turnaround displacement $x_s(T_{\mathrm{swap}}) \approx 2 x_{\mathrm{ac}}$ (eliminating spring snap-back pumping). Partitioning the exact discrete FSI Hamiltonian into Target 1 fluid ($E_{\mathcal{D}_1}$), Target 2 fluid ($E_{\mathcal{D}_2}$), coupled septum mechanical energy ($E_{\mathrm{sep}}$), viscous/thermal/bulk/wall dissipation ($E_{\mathrm{fl,3D}}$), and cumulative parametric spring work $W_{\mathrm{param}} = \sum \frac{1}{2}\Delta k\,(x_s - x_{s,\mathrm{lock}})^2$ satisfies the exact conservation identity:

$$\eta_{E,\mathrm{xfer}} + \eta_{E,\mathrm{ret}} + \eta_{E,\mathrm{sep}} + \eta_{E,\mathrm{diss,fl}} = 1 + \frac{W_{\mathrm{param}}}{E_0}$$

to machine precision ($\le 4.4 \times 10^{-16}$) across all 13 live 3D runs in Table 13.2. Non-adiabatic clock kinetic loss ($E_{\mathrm{nonadiab}} \le 4.1\times 10^{-3}\text{ zJ}$) and $1\text{ mPa}$ rarefied-gas drag ($E_{\mathrm{vac}} \le 3.9\times 10^{-9}\text{ zJ}$) are included in every total.

### Table 13.2 — Live 3D Dynamic FSI Controlled Swap vs. Switching Time $t_{\mathrm{sw}}$ at $300\text{ K}$ ($E_0 = E_C = 207.10\text{ zJ}$, Closure Error $\le 4.4 \times 10^{-16}$)

| Design & Control State | $t_{\mathrm{sw}}$ ($\mu\mathrm{s}$) | $T_{\mathrm{gate}}$ (ms) | Modal $\eta_{E,\mathrm{xfer}}$ ($\sqrt{\eta_E}$) | Modal $\eta_{E,\mathrm{ret}}$ / $\eta_{E,\mathrm{sep}}$ | Probe $p_2$ / $p_1$ Amp. | $E_{\mathrm{fl,3D}}$ (zJ) | $W_{\mathrm{param}}$ (zJ) | $E_{\mathrm{mech}}$ (zJ) | $E_{\mathrm{ctrl}}$ (zJ) | Total Irrev. $E_{\mathrm{diss}}$ (zJ) | $E_{\mathrm{diss}} / k_B T \ln 2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A ($C_w=2$, $Q_m=10^8, 20\text{ nm}$) $C=1$** | $100$ | $8.44$ | **98.68%** ($99.34\%$) | $0.31\% / 0.00\%$ | $99.81\% / 4.44\%$ | $1.106$ | $-0.964$ | $0.239$ | $9.017$ | $10.366$ | $3.611$ |
| **A ($C_w=2$, $Q_m=10^8, 20\text{ nm}$) $C=1$** | $300$ | $8.59$ | **98.21%** ($99.10\%$) | $0.66\% / 0.16\%$ | $98.51\% / 4.46\%$ | $1.110$ | $-0.885$ | $0.239$ | $1.735$ | $3.084$ | $1.074$ |
| **A ($C_w=2$, $Q_m=10^8, 20\text{ nm}$) $C=1$** | **$450$** | **$8.70$** | **97.06%** ($98.52\%$) | $1.20\% / 0.97\%$ | $97.68\% / 4.59\%$ | $1.121$ | $-0.482$ | $0.239$ | $0.945$ | **2.305** | **0.803** |
| **A ($C_w=2$, $Q_m=10^8, 20\text{ nm}$) $C=1$** | **$550$** | **$8.78$** | **95.86%** ($97.91\%$) | $1.56\% / 2.19\%$ | $97.77\% / 4.77\%$ | $1.140$ | $+0.327$ | $0.239$ | $0.699$ | **2.078** | **0.724** |
| **A ($C_w=2$, $Q_m=10^8, 20\text{ nm}$) $C=1$** | $750$ | $8.93$ | $92.41\%$ ($96.13\%$) | $1.72\% / 7.26\%$ | $97.93\% / 5.84\%$ | $1.192$ | $+4.080$ | $0.239$ | $0.439$ | $1.870$ | $0.651$ |
| **A ($C_w=2$, $Q_m=10^8, 20\text{ nm}$) $C=1$** | $1{,}500$ | $9.50$ | $84.77\%$ ($92.07\%$) | $7.68\% / 33.25\%$ | $94.67\% / 18.03\%$ | $1.288$ | $+54.507$ | $0.239$ | $0.155$ | $1.682$ | $0.586$ |
| **A ($C_w=2$, $Q_m=10^8, 20\text{ nm}$) $C=1$** | $3{,}000$ | $10.64$ | $86.36\%$ ($92.93\%$) | $44.54\% / 33.08\%$ | $87.00\% / 49.76\%$ | $0.840$ | $+133.339$ | $0.239$ | $0.055$ | $1.134$ | $0.395$ |
| **A ($C_w=2$, Locked Septum) $C=0$** | — | $10.64$ | $1.19\%$ (Iso **98.81%**) | **97.76%** / $0.44\%$ | $8.87\% / 98.88\%$ | $1.277$ | $0.000$ | $0.000$ | $0.000$ | **1.277** | **0.445** |
| **B ($C_w=25$, $Q_m=10^6, 50\text{ nm}$) $C=1$** | $500$ | $38.15$ | **95.60%** ($97.78\%$) | $1.92\% / 0.48\%$ | $97.84\% / 10.40\%$ | $3.181$ | $-0.962$ | $1.337$ | $19.691$ | $24.209$ | $8.432$ |
| **B ($C_w=25$, $Q_m=10^6, 50\text{ nm}$) $C=1$** | $1{,}500$ | $38.91$ | **96.61%** ($98.29\%$) | $0.87\% / 0.64\%$ | $98.28\% / 9.88\%$ | $3.192$ | $-0.722$ | $1.337$ | $3.790$ | $8.318$ | $2.897$ |
| **B ($C_w=25$, $Q_m=10^6, 50\text{ nm}$) $C=1$** | **$3{,}000$** | **$40.04$** | **96.37%** ($98.17\%$) | $1.10\% / 0.15\%$ | $98.17\% / 8.66\%$ | $3.171$ | $-1.767$ | $1.337$ | $1.340$ | **5.847** | **2.037** |
| **B ($C_w=25$, $Q_m=10^6, 50\text{ nm}$) $C=1$** | $6{,}000$ | $42.31$ | $87.44\%$ ($93.51\%$) | $0.82\% / 11.34\%$ | $98.94\% / 7.09\%$ | $3.152$ | $+2.315$ | $1.337$ | $0.474$ | $4.962$ | $1.728$ |
| **B ($C_w=25$, Locked Septum) $C=0$** | — | $40.04$ | $0.77\%$ (Iso **99.23%**) | **93.55%** / $4.30\%$ | $7.87\% / 97.48\%$ | $2.840$ | $0.000$ | $0.000$ | $0.000$ | **2.840** | **0.989** |

Four quantitative findings emerge directly from the live 3D FSI sweep:

1. **Sub-Landauer controlled swap verified in 3D (Design A):** Within the optimal switching window $t_{\mathrm{sw}} \in [450, 550]\,\mu\mathrm{s}$ ($5.2\text{--}6.3\%$ of $T_{\mathrm{gate}}$), Design A delivers **$97.06\%$ modal energy transfer** at $t_{\mathrm{sw}} = 450\,\mu\mathrm{s}$ ($2.305\text{ zJ} = 0.803\,k_B T \ln 2$, $W_{\mathrm{param}} = -0.482\text{ zJ}$) and **$95.86\%$ modal energy transfer** at $t_{\mathrm{sw}} = 550\,\mu\mathrm{s}$ with total irreversible dissipation **$2.078\text{ zJ} = 0.724\,k_B T \ln 2$** ($1.140\text{ zJ}$ 3D fluid+hold+septum loss, $0.239\text{ zJ}$ unreturned flexure loss from $3.800\text{ fJ}$ stored at $99.999994\%$ return, $0.699\text{ zJ}$ control-port Stokes loss, $1.3\times 10^{-4}\text{ zJ}$ non-adiabatic + gas loss). Even counting the entire coherent parametric work $W_{\mathrm{param}} = +0.327\text{ zJ}$ as unreclaimed loss places the worst-case total at **$2.405\text{ zJ} = 0.838\,k_B T \ln 2 < 1.000\,k_B T \ln 2$**. Locked $C = 0$ holds **$98.81\%$ modal energy isolation** ($97.76\%$ return, $1.277\text{ zJ} = 0.445\,k_B T \ln 2$).
2. **Standard $Q_m = 10^6$ SOI silicon controlled swap verified in 3D (Design B):** At $t_{\mathrm{sw}} = 3{,}000\,\mu\mathrm{s}$ ($7.5\%$ of $T_{\mathrm{gate}}$), Design B delivers **$96.37\%$ modal energy transfer** ($98.17\%$ modal RMS amplitude matching the $98.17\%$ core probe) and **$99.23\%$ $C = 0$ modal energy isolation** ($93.55\%$ return, $2.840\text{ zJ} = 0.989\,k_B T \ln 2$), with total $C = 1$ dissipation **$5.847\text{ zJ} = 2.037\,k_B T \ln 2$** ($3.171\text{ zJ}$ 3D fluid+hold, $1.337\text{ zJ}$ unreturned flexure loss from $212.8\text{ aJ}$ stored at $99.99937\%$ return, $1.340\text{ zJ}$ control-port Stokes loss). Increasing $t_{\mathrm{sw}}$ to $6{,}000\,\mu\mathrm{s}$ lowers irreversible dissipation to **$4.962\text{ zJ} = 1.728\,k_B T \ln 2$** while parametric work rises to $+2.315\text{ zJ}$ and modal transfer drops to $87.44\%$.
3. **Physical origin of the two-sided $t_{\mathrm{sw}}$ optimum:** For short switching times ($t_{\mathrm{sw}} \lesssim 300\,\mu\mathrm{s}$ in Design A; $\lesssim 1{,}500\,\mu\mathrm{s}$ in Design B), control-port Womersley-Stokes drag $E_{\mathrm{ctrl}} \propto t_{\mathrm{sw}}^{-3/2}$ dominates ($9.017\text{ zJ}$ at $100\,\mu\mathrm{s}$ in Design A; $19.69\text{ zJ}$ at $500\,\mu\mathrm{s}$ in Design B). For long switching times ($t_{\mathrm{sw}} / T_{\mathrm{gate}} \gtrsim 8\%$), the finite stiffness ramp overlaps macroscopic septum excursion, injecting coherent parametric work $W_{\mathrm{param}}$ ($+4.08\text{ zJ}$ at $750\,\mu\mathrm{s}$, $+54.5\text{ zJ}$ at $1{,}500\,\mu\mathrm{s}$, $+133.3\text{ zJ}$ at $3{,}000\,\mu\mathrm{s}$ in Design A) that stores $7\text{--}33\%$ of $E_0$ in the closing septum spring and reduces modal transfer below $93\%$.
4. **Why modal RMS amplitudes and core probe amplitudes diverge at large $t_{\mathrm{sw}}$ and in $C = 0$:** At $t_{\mathrm{sw}} \le 550\,\mu\mathrm{s}$ (Design A) and $t_{\mathrm{sw}} \le 3{,}000\,\mu\mathrm{s}$ (Design B), the core-sphere probe matches the exact modal RMS amplitude $\sqrt{\eta_E}$ to within $0.01\text{--}0.60\%$ (with the same $+0.3\text{--}0.5\%$ finite-$kR$ Helmholtz core peaking identified in Section 11.3). At $t_{\mathrm{sw}} = 6{,}000\,\mu\mathrm{s}$ in Design B, $11.34\%$ of $E_0$ resides inside the closing septum spring at $t = T_{\mathrm{gate}}$ (giving $\sqrt{\eta_{E,\mathrm{xfer}}} = 93.51\%$), and post-gate ringdown discharges part of that spring energy into Target 2 to raise the post-gate peak probe amplitude to $98.94\%$. In locked $C = 0$, the finite septum compliance ($\alpha = 20$) admits a $1.19\%$ energy leakage in Design A ($0.77\%$ in Design B), corresponding to amplitude leakage $\sqrt{0.0119} = 10.9\%$ ($8.87\%$ at the core probe, i.e., $98.81\%$ energy isolation vs. $91.13\%$ amplitude isolation).

---

## 14. Theorem A14 Reversible Networks ($S_1$ and $S_2$) Built from Design A Gates at $300\text{ K}$

We assemble the Theorem A14 reversible program networks $S_1$ ($n = 1$, $1$ compute CSWAP + $1$ copy CSWAP + $1$ uncompute CSWAP $= 3$ CSWAPs per cycle across $3$ clock stages) and $S_2$ ($n = 2$, $3$ compute CSWAPs + $1$ copy CSWAP + $3$ uncompute CSWAPs $= 7$ CSWAPs per cycle across $5$ clock stages) directly from the Section 13 Design A gate (n-pentane, $R = 200\text{ mm}$, $d_{\mathrm{ch}} = 64\text{ mm}$, $L_{\mathrm{ch}} = 80\text{ mm}$, $d_{\mathrm{rail}} = 100\text{ mm}$, $C_w = 2.0$, $h_{\mathrm{flex}} = 20\text{ nm}$, $Q_{\mathrm{mech}} = 10^8$, $\alpha = 20$). Consistent with Sections 11 and 13, each wire is a hermetically sealed differential resonator pair carrying $E_0 = 50\,k_B T = 207.10\text{ zJ}$ ($\mathrm{SNR}_{\mathrm{th}} = 10$) for logical `1` and quiescent $0$ for logical `0`, and the fresh constant pair $(Y_0, Y_1) = (0, 1)$ forms a dual-rail copy bit carrying total energy $E_0$ whose swap under `cswap(root, 0, 1)` outputs `(root, !root)`. Every stage of $S_1$ (all $8$ program--input pairs) and the $k = 1\text{--}7$ multi-swap chains are verified in full 3D staggered-MAC FSI (`jobs/a14_network_3d/run.py`, `jobs/a14_network_3d/a14_network_3d_results.json`, $648{,}602$ fluid voxels, $\Delta x = 6.0\text{ mm}$, zero-drag symplectic drift $0.0\times 10^0$); $S_2$ (all $64$ program--input pairs) and $S_3$ (all $2{,}048$ pairs, $15$ CSWAPs/cycle) are evaluated in a complex-modal reduced-order FSI model calibrated and validated 1-to-1 against all 3D runs (`sim/a14_network_model.py`, `data/a14_network_300k.json`).

### 14.1 Best Per-Gate Modal Energy Transfer Reachable Under $k_B T \ln 2$

Chaining multiple controlled swaps requires zero inter-stage phase drift and minimal closing-ramp parametric work. Two refinements to Design A lift live 3D per-gate modal transfer strictly below Landauer's bound:

1. **Global clock synchronization ($T_{\mathrm{gate}} = T_{\mathrm{clk}} = 1/f_+$):** Setting $L_{\mathrm{rail,3D}} = 359.02\text{ mm}$ ($f_+ = 115.659\text{ Hz}$, $f_- = 175.534\text{ Hz}$, $f_-/f_+ = 1.5177$, $T_{\mathrm{clk}} = 8.6461\text{ ms}$) compensates the ramp-induced frequency dip so the WKB beat integral $\int_0^{T_{\mathrm{gate}}} (\omega_-(t) - \omega_+)\,dt = \pi$ completes in one clock period ($T_{\mathrm{gate}}/T_{\mathrm{clk}} = 1.0027$ at $t_{\mathrm{sw}} = 375\,\mu\mathrm{s}$).
2. **Start-of-closing turnaround datum latch:** Engaging the closing spring datum $x_{s,\mathrm{lock}} = x_s$ at the start of the closing ramp ($t = t_{\mathrm{sw}} + t_{\mathrm{open}}$, when $k(t) = k_{\mathrm{open}} = 0.005\,k_{\mathrm{neck}}$ and $v_s \approx 0$) eliminates midpoint spring-compression pumping ($W_{\mathrm{param}}$ drops from $+4.08\text{ zJ}$ in Table 13.2 to $-0.72\text{ zJ}$ at $750\,\mu\mathrm{s}$, and septum trapped energy drops from $7.26\%$ to $0.10\text{--}0.16\%$ for $t_{\mathrm{sw}} \le 400\,\mu\mathrm{s}$).

### Table 14.1 — Best Per-Gate Modal Energy Transfer Under $k_B T \ln 2$ at $300\text{ K}$ (Live 3D FSI on Design A + Global Analytical Ceiling, Closure Error $0.0\times 10^0$)

| Gate & Switching Time $t_{\mathrm{sw}}$ | Modal $\eta_{E,\mathrm{xfer}}$ ($\sqrt{\eta_E}$) | Core Probe $p_2$ | Septum $\eta_{E,\mathrm{sep}}$ | $E_{\mathrm{fl,3D}}$ (zJ) | $W_{\mathrm{param}}$ (zJ) | $E_{\mathrm{mech}} + E_{\mathrm{ctrl}}$ (zJ) | Total $E_{\mathrm{diss}}$ (zJ) | $E_{\mathrm{diss}} / k_B T \ln 2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Design A 3D ($300\,\mu\mathrm{s}$, above bound)** | $98.299\%$ ($99.146\%$) | $99.499\%$ | $0.096\%$ | $1.103$ | $-0.732$ | $1.969$ | $3.072$ | $1.070$ |
| **Design A 3D ($340\,\mu\mathrm{s}$, max $< k_B T \ln 2$)** | **98.191%** ($99.091\%$) | $99.290\%$ | $0.104\%$ | $1.101$ | $-0.719$ | $1.672$ | **2.773** | **0.966** |
| **Design A 3D ($375\,\mu\mathrm{s}$, network operating pt)** | **98.024%** ($99.007\%$) | $99.074\%$ | $0.131\%$ | $1.099$ | $-0.736$ | $1.476$ | **2.575** | **0.897** |
| **Design A 3D ($400\,\mu\mathrm{s}$)** | $97.867\%$ ($98.928\%$) | $98.870\%$ | $0.161\%$ | $1.099$ | $-0.767$ | $1.361$ | $2.460$ | $0.857$ |
| **Design A 3D ($450\,\mu\mathrm{s}$)** | $97.483\%$ ($98.733\%$) | $98.273\%$ | $0.248\%$ | $1.097$ | $-0.814$ | $1.179$ | $2.276$ | $0.793$ |
| **Design A 3D ($550\,\mu\mathrm{s}$)** | $96.689\%$ ($98.330\%$) | $96.938\%$ | $0.457\%$ | $1.097$ | $-0.901$ | $0.933$ | $2.030$ | $0.707$ |
| **Design A 3D ($750\,\mu\mathrm{s}$)** | $93.852\%$ ($96.877\%$) | $93.248\%$ | $2.655\%$ | $1.116$ | $-0.721$ | $0.673$ | $1.789$ | $0.623$ |
| **Global ceiling (1D, $R=200\text{ mm}, C_w=1, 3:2$)** | **99.439%** ($99.719\%$) | — | — | $1.162$ | — | $1.643$ | $2.805$ | $0.977$ |
| **Global ceiling (1D, $R=200\text{ mm}, C_w=2, 2:1$)** | **99.639%** ($99.819\%$) | — | — | $0.748$ | — | $1.938$ | $2.686$ | $0.935$ |
| **Global ceiling (1D, $R=300\text{ mm}, C_w=1, 3:2$)** | **99.594%** ($99.797\%$) | — | — | $0.841$ | — | $2.012$ | $2.853$ | $0.994$ |
| **Global ceiling (1D, $R=300\text{ mm}, C_w=2, 2:1$)** | **99.724%** ($99.862\%$) | — | — | $0.572$ | — | $2.018$ | $2.590$ | $0.902$ |

On the exact Section 13 Design A geometry in live 3D FSI, the highest per-gate modal energy transfer strictly below $k_B T \ln 2$ is **$98.191\%$** at $t_{\mathrm{sw}} = 340\,\mu\mathrm{s}$ ($0.966\,k_B T \ln 2$; fine voxel tuning at $L_{\mathrm{rail,3D}} = 358.33\text{ mm}$ reaches $98.496\%$ at $0.967\,k_B T \ln 2$). Selecting $t_{\mathrm{sw}} = 375\,\mu\mathrm{s}$ ($98.024\%$ transfer, $0.897\,k_B T \ln 2$) gives a $10\%$ sub-Landauer margin per gate for network assembly, with 3D locked $C = 0$ single-cycle isolation $99.043\%$ ($97.328\%$ return, $1.056\text{ zJ}$) and 3D single-wire locked idle-hold dissipation $E_{\mathrm{idle}} = 1.0448\text{ zJ}$ ($0.5045\%\,E_0$) per clock period $T_{\mathrm{clk}}$.

### 14.2 Full End-to-End 3D FSI Verification of $S_1$ (Compute $\to$ Copy $\to$ Uncompute, All 8 Cases)

Each of the $8$ `(program, input)` pairs $(p_0 p_1, a_0)$ runs end-to-end in live 3D FSI (`jobs/a14_network_3d/a14_network_3d_results.json`): Program Block P evolves continuously across Stage 1 Compute ($a_0$, duration $T_{\mathrm{gate}} = 8.670\text{ ms}$), Stage 2 locked hold ($C = 0$, duration $T_{\mathrm{clk}} = 8.646\text{ ms}$), and Stage 3 Uncompute ($a_0$, duration $T_{\mathrm{gate}}$), while the physical 3D root pressure $p_{P_0}(T_{\mathrm{gate}})$ steers Copy Block Y initialized to fresh constants $(0, 1)$ during Stage 2 (scaling Copy control-port loss by the actual 3D root energy $E_{\mathrm{root}}$). Every single run satisfies exact Hamiltonian energy closure to $0.0\times 10^0$:

### Table 14.2 — Full End-to-End 3D FSI Results for $S_1$ ($3$ CSWAPs/Cycle, $300\text{ K}$, $648{,}602$ Fluid Voxels, Closure Error $0.0\times 10^0$)

| Program $p_0 p_1$, Input $a_0$ | Root $p_{a_0}$ | Copy Modal $\eta_{E,\mathrm{copy}}$ (Leak / Probe) | Restored Program $\eta_{E,\mathrm{prog}}$ (Wrong / Probes $p_0, p_1$) | Active Cycle $E_{\mathrm{diss}}$ (zJ / $k_B T \ln 2$) | Active $E_{\mathrm{diss}}$ / CSWAP ($k_B T \ln 2$) | With Input Hold / CSWAP ($k_B T \ln 2$) | Cumulative $W_{\mathrm{param,P}}$ (zJ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`00`, $a_0 = 0$** | $0$ | **97.18%** ($1.05\%$ / $98.39\%$) | **100.00%** ($0.00\%$ / $0.00, 0.00$) | $1.055$ ($0.367$) | **0.122** | $0.122$ | $+0.00$ |
| **`00`, $a_0 = 1$** | $0$ | **97.18%** ($1.05\%$ / $98.39\%$) | **100.00%** ($0.00\%$ / $0.00, 0.00$) | $4.006$ ($1.395$) | **0.465** | $0.829$ | $+0.00$ |
| **`01`, $a_0 = 0$** | $0$ | **97.18%** ($1.05\%$ / $98.39\%$) | **91.28%** ($2.79\%$ / $0.05, 0.95$) | $4.196$ ($1.461$) | **0.487** | $0.487$ | $+0.00$ |
| **`01`, $a_0 = 1$** | $1$ | **97.99%** ($0.93\%$ / $99.05\%$) | **89.17%** ($2.07\%$ / $0.06, 0.94$) | $8.519$ ($2.967$) | **0.989** | $1.353$ | $-14.75$ |
| **`10`, $a_0 = 0$** | $1$ | **97.99%** ($0.93\%$ / $99.05\%$) | **91.36%** ($2.77\%$ / $0.95, 0.05$) | $5.685$ ($1.980$) | **0.660** | $0.660$ | $+0.00$ |
| **`10`, $a_0 = 1$** | $0$ | **97.18%** ($1.05\%$ / $98.39\%$) | **89.24%** ($2.06\%$ / $0.94, 0.06$) | $7.027$ ($2.447$) | **0.816** | $1.180$ | $-14.73$ |
| **`11`, $a_0 = 0$** | $1$ | **97.99%** ($0.93\%$ / $99.05\%$) | **98.47%** ($0.00\%$ / $0.99, 0.99$) | $8.803$ ($3.066$) | $1.022$ | $1.022$ | $+0.00$ |
| **`11`, $a_0 = 1$** | $1$ | **97.99%** ($0.93\%$ / $99.05\%$) | **98.47%** ($0.00\%$ / $0.99, 0.99$) | $11.754$ ($4.094$) | $1.365$ | $1.729$ | $+0.00$ |
| **Mean (all 8 cases)** | — | **97.58%** (min $97.18\%$) | **94.75%** (min $89.17\%$) | **$6.381$ ($2.222$)** | **0.741** | **0.923** | — |

Across all $8$ combinations, $S_1$ executes compute--copy--uncompute with **$100\%$ logical accuracy**, **$97.58\%$ mean copied dual-rail bit fidelity** ($\ge 97.18\%$, wrong-rail leakage $\le 1.05\%$), **$94.75\%$ mean restored program modal energy** ($\ge 89.17\%$), and **$0.741\,k_B T \ln 2$ mean active dissipation per controlled swap** (**$0.923\,k_B T \ln 2$/CSWAP** even counting 3-stage input-register $a_0$ hold loss). Only the all-ones program `11` (carrying $2 E_0 = 100\,k_B T$ across both program wires plus $E_0$ in Copy) exceeds $1.00\,k_B T \ln 2$/CSWAP ($1.022$ at $a_0=0$, $1.365$ at $a_0=1$). In the two active asymmetric cases (`01` and `10` at $a_0 = 1$), Stage 3 opens a finite-stiffness ($\alpha = 20$) septum deflected under peak differential pressure after Stage 2 locked hold, reversibly unloading $W_{\mathrm{param}} = -14.74\text{ zJ}$ ($7.12\%\,E_0$) into the flexure clock alongside $1.57\%$ fluid loss and $2.07\%$ wrong-rail leakage, leaving $89.2\%$ restored modal energy ($0.94$ core probe amplitude vs. $0.055$ on the zero wire).

### 14.3 Validated Reduced-Order Network Model for $S_2$ (All 64 Cases) and $S_3$ (All 2,048 Cases)

Calibrating the complex symmetric/antisymmetric gate propagator $(\lambda_{+,C}, \lambda_{-,C}, E_{\mathrm{fl},+}^{(C)}, E_{\mathrm{fl},-}^{(C)})$ directly from the live 3D basis runs and $k = 1\text{--}7$ chains (`sim/a14_network_model.py`, distinguishing fresh undeflected septa on Compute/Copy from previously loaded septa on Uncompute/chained swaps) yields $r_{+,1} = r_{+,0} = 0.99733$, $r_{-,1}^{\mathrm{chain}} = 0.95200$, $\Delta\phi_1 = 0.0540\text{ rad}$, $r_{-,0} = 0.99200$, $\Delta\phi_0 = 0.1050\text{ rad}$, $E_{\mathrm{fl},+}^{(1)} = E_{\mathrm{idle}} = 1.0448\text{ zJ}$, and $E_{\mathrm{fl},-}^{(1)} = 1.1533\text{ zJ}$. Validated 1-to-1 against all $8$ full-3D $S_1$ runs and all $7$ points of the live 3D chain, the reduced model matches full 3D to:

- **Copied dual-rail bit fidelity ($S_1$, 8 cases):** $\max |\Delta \eta_{E,\mathrm{copy}}| = \mathbf{0.150\text{ pp}}$;
- **Restored program modal energy ($S_1$, 8 cases):** $\max |\Delta \eta_{E,\mathrm{prog}}| = \mathbf{0.991\text{ pp}}$;
- **Full-cycle active dissipation ($S_1$, 8 cases):** $\max |\Delta E / E| = \mathbf{2.85\%}$;
- **Consecutive 7-swap 3D chain ($k = 1\text{--}7$):** $\max |\Delta \eta_{E,\mathrm{target}}| = \mathbf{1.955\text{ pp}}$.

Running all **$64$ `(program, input)` pairs of $S_2$** ($7$ CSWAPs across $5$ clock stages, including all idle-wire hold losses on $L_1, R_1$ in Stages 2--4 and on $\mathrm{Root}, M_1$ in Stage 3) and all **$2{,}048$ pairs of $S_3$** ($15$ CSWAPs across $7$ stages) confirms $100\%$ logical accuracy across every single case (`data/a14_network_300k.json`):

### Table 14.3 — End-to-End $S_2$ (All 64 Cases, 7 CSWAPs/Cycle) and $S_3$ (All 2,048 Cases, 15 CSWAPs/Cycle) at $300\text{ K}$

| Network Slice | Cases | Copy Modal $\eta_{E,\mathrm{copy}}$ Mean (Min) | Restored Program $\eta_{E,\mathrm{prog}}$ Mean (Min / Max Wrong) | Active Cycle $E_{\mathrm{diss}}$ ($k_B T \ln 2$) | Active $E_{\mathrm{diss}}$ / CSWAP Mean (Max) ($k_B T \ln 2$) | With Input Hold / CSWAP ($k_B T \ln 2$) |
|---|---:|---:|---:|---:|---:|---:|
| **$S_2$ Input $a = 00$** | $16$ | $97.68\%$ ($97.33\%$) | $93.04\%$ ($87.66\%$ / $6.76\%$) | $4.212$ | **0.602** ($1.156$) | $0.602$ |
| **$S_2$ Input $a = 10$** | $16$ | $97.68\%$ ($97.33\%$) | $91.76\%$ ($85.32\%$ / $5.63\%$) | $6.309$ | **0.901** ($1.450$) | $1.161$ |
| **$S_2$ Input $a = 01$** | $16$ | $97.68\%$ ($97.33\%$) | $92.52\%$ ($85.61\%$ / $5.88\%$) | $5.253$ | **0.750** ($1.303$) | $1.010$ |
| **$S_2$ Input $a = 11$** | $16$ | $97.68\%$ ($97.33\%$) | $91.24\%$ ($83.35\%$ / $4.85\%$) | $7.349$ | $1.050$ ($1.597$) | $1.570$ |
| **$S_2$ All 64 Cases (Mean)** | **$64$** | **$97.68\%$ ($97.33\%$)** | **$92.14\%$ ($83.35\%$ / $6.76\%$)** | **$5.781$** ($16.60\text{ zJ}$) | **0.826** ($1.597$) | **$1.086$** |
| **$S_3$ All 2,048 Cases (Mean)** | **$2{,}048$** | **$97.68\%$ ($97.33\%$)** | **$90.39\%$ ($77.03\%$ / $9.40\%$)** | **$14.252$** ($40.92\text{ zJ}$) | **0.950** ($1.877$) | **$1.205$** |

In $S_2$, active cycle dissipation spans $0.368\,k_B T \ln 2$ (`p=0000, a=00`, $0.053$/CSWAP) to $11.178\,k_B T \ln 2$ (`p=1111, a=11`, $1.597$/CSWAP), averaging **$0.826\,k_B T \ln 2$ per controlled swap** across all 64 cases ($0.273, 0.550, 0.826, 1.102, 1.377\,k_B T \ln 2$/CSWAP for program Hamming weights $w = 0, 1, 2, 3, 4$). The worst-case program restoration occurs on single-bit longest-path `p=0001, a=11` (traversing 4 active OPEN swaps + 1 locked Copy stage), retaining **$83.35\%$** modal energy with $4.19\%$ wrong-wire leakage and $98.02\%$ copied bit fidelity.

### 14.4 Error Growth with Number of Controlled Swaps ($k = 1 \dots 15$)

### Table 14.4 — Error Growth Across $k$ Consecutive Active Controlled Swaps ($300\text{ K}$, Design A $t_{\mathrm{sw}} = 375\,\mu\mathrm{s}$, Live 3D for $k = 1\text{--}7$ vs. Reduced Model for $k = 1\text{--}15$)

| Swap Count $k$ | 3D Target $\eta_E(k)$ | Model Target $\eta_E(k)$ | 3D Total Error $1 - \eta_E$ | 3D Wrong-Rail Leak | Model Damping + Unload Loss | Model Phase Leakage | 3D $C=0$ Return (Leak) | 3D $E_{\mathrm{diss}} / k$ ($k_B T \ln 2$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$1$** | **98.02%** | $98.02\%$ | $1.98\%$ | $0.96\%$ | $1.02\%$ | $0.96\%$ | $97.33\%$ ($0.96\%$) | **0.897** |
| **$2$** | **94.52%** | $92.57\%$ | $5.48\%$ | $2.30\%$ | $5.90\%$ | $1.54\%$ | $92.78\%$ ($1.44\%$) | **0.899** |
| **$3$** | **88.54%** | $87.38\%$ | $11.46\%$ | $3.46\%$ | $10.34\%$ | $2.27\%$ | $91.61\%$ ($2.83\%$) | **0.897** |
| **$4$** | **82.65%** | $82.46\%$ | $17.35\%$ | $3.57\%$ | $14.37\%$ | $3.17\%$ | $93.19\%$ ($4.46\%$) | **0.878** |
| **$5$** | **77.27%** | $77.79\%$ | $22.73\%$ | $4.31\%$ | $18.09\%$ | $4.12\%$ | $91.20\%$ ($6.25\%$) | **0.865** |
| **$6$** | **72.82%** | $73.36\%$ | $27.18\%$ | $4.68\%$ | $21.48\%$ | $5.16\%$ | $86.03\%$ ($9.43\%$) | **0.854** |
| **$7$** | **68.51%** | $69.17\%$ | $31.49\%$ | $5.38\%$ | $24.55\%$ | $6.28\%$ | $79.86\%$ ($12.17\%$) | **0.843** |
| **$10$** | — | $57.92\%$ | — | — | $32.29\%$ | $9.79\%$ | — | $0.836$ (model) |
| **$15$** | — | $43.15\%$ | — | — | $41.43\%$ | $15.42\%$ | — | $0.808$ (model) |

Three distinct error mechanisms govern multi-swap scaling in Table 14.4:

1. **Linear irreversible fluid damping ($0.53\%$/swap):** Viscous Stokes shear, thermal boundary-layer loss, bulk attenuation, and compliant-wall damping remove $0.53\%\,E_0$ per swap ($3.6\%$ cumulative fluid dissipation after $k = 7$ swaps, keeping per-swap dissipation strictly sub-Landauer at $0.843\text{--}0.899\,k_B T \ln 2$ across all $k$).
2. **Coherent finite-$\alpha$ septum unloading on chained openings ($\sim 3.5\%$/chained swap):** Opening a loaded $\alpha = 20$ septum on swaps $k \ge 2$ extracts reversible parametric work $W_{\mathrm{param}} < 0$ ($-41.4\text{ zJ} = -20.0\%\,E_0$ cumulatively by $k = 7$) into the flexure clock, accounting for the bulk of the $31.49\%$ total error at $k = 7$. Raising septum stiffness contrast $\alpha$ suppresses this term as $1/\alpha$.
3. **Quadratic coherent phase-detuning leakage ($\sin^2(k\,\Delta\phi/2)$):** Residual beat detuning $\Delta\phi_1 = 0.054\text{ rad}$ drives wrong-rail leakage quadratically with $k$ ($0.96\%$ at $k=1 \to 5.38\%$ at $k=7$ in 3D $\to 15.42\%$ at $k=15$), while locked $C = 0$ finite-$\alpha$ crosstalk ($\Delta\phi_0 = 0.105\text{ rad}$) grows from $0.96\%$ at $k=1$ to $12.17\%$ at $k=7$. Because an A14 binary tree $S_n$ executes $2^{n+1} - 1$ CSWAPs in depth $2n + 1$, individual program wires traverse at most $2n$ swaps ($2$ in $S_1$, $4$ in $S_2$, $6$ in $S_3$) while the fresh Copy gate runs at depth $1$, keeping minimum restored program fidelity at $89.17\%$ ($S_1$), $83.35\%$ ($S_2$), and $77.03\%$ ($S_3$) with copied bit fidelity $\ge 97.18\%$ throughout.

---

## 15. Holding Restored Program Fidelity Above 95% Through $S_3$ Under $k_B T \ln 2$: High-$\alpha$ Phase-Trimmed Dual-Rail vs. Regenerated Acoustic Parametron

Section 14 isolated the two coherent terms that pulled $S_3$ restored program fidelity down to $90.39\%$ mean ($77.03\%$ minimum): finite-$\alpha$ septum unloading on chained openings ($\propto 1/\alpha$) and quadratic beat-detuning leakage ($\sin^2(k\,\Delta\phi/2)$). Here we test both routes to holding restored program energy above $95\%$ through $S_3$ (depth $15$, all $2{,}048$ `(program, input)` pairs) while keeping every controlled operation strictly under $k_B T \ln 2 = 2.871\text{ zJ}$ at $300\text{ K}$:

1. **Avenue 1 — Dual-Rail High-$\alpha$ Phase-Trimmed Controlled Swap (`Design A-120`):** Scale the sealed n-pentane cell to $R = 300\text{ mm}$, raise septum stiffness contrast $6\times$ to $\alpha = 120$ with full reactive switching accounting, separate pre-gate control steering ($t_{\mathrm{ctrl}} = 850\,\mu\mathrm{s}$) from the GHz flexure stiffness ramp ($t_{\mathrm{ramp}} = 200\,\mu\mathrm{s}$), and apply a direct 3D 3-swap per-stage phase trim (`jobs/a15_s3_high_alpha_3d/run.py`, `sim/a15_s3_network_model.py`).
2. **Avenue 2 — Phase-Encoded Regenerated Acoustic Parametron (Goto / AQFP) & $3\omega_0$ Native Theorem A10 Trit:** Encode each bit as vessel-mode phase $\{0, \pi\}$ and drive cavity-wall compliance at $2\omega_0$ using the existing flexure clock, comparing (a) continuous $2\omega_0$ parametric regeneration, (b) 3-input adiabatic majority gates $\mathrm{MAJ}(a,b,c)$, (c) $3\omega_0$ cubic subharmonic trit regeneration $\{0, 2\pi/3, 4\pi/3\}$, and (d) hybrid phase-encoded `Design A-120` controlled swaps with per-clock $2\omega_0$ regeneration (`sim/acoustic_parametron.py`).

### 15.1 Avenue 1: High-$\alpha$ Switching Ledger and Direct 3D Calibration of Design A-120

Raising $\alpha$ on the $R = 200\text{ mm}$ cell pushes flexure switching energy $E_{\mathrm{sw}} \propto \alpha\,k_{\mathrm{neck}} / G^2$ past $k_B T \ln 2$ above $\alpha = 60$. Scaling the cell $1.5\times$ to $R = 300\text{ mm}$ ($d_{\mathrm{ch}} = 75\text{ mm}$, $L_{\mathrm{ch}} = 75\text{ mm}$, $d_{\mathrm{rail}} = 150\text{ mm}$, $C_w = 2.0$, n-pentane) lowers $k_{\mathrm{neck}}$ and raises acoustic $Q_0$ from $1{,}245.5$ to $1{,}474.0$ ($E_{\mathrm{idle}} = 0.8830\text{ zJ}$ per wire-stage, $0.426\%\,E_0$), accommodating $\alpha = 120$ strictly under $k_B T \ln 2$.

#### Table 15.1 — Full $\alpha$-Contrast Switching Ledger at $R = 300\text{ mm}$ ($C_w = 2.0$, n-Pentane, $Q_m = 10^8$, $h_{\mathrm{flex}} = 20\text{ nm}$, $t_{\mathrm{ctrl}} = 850\,\mu\mathrm{s}$, 1D/3D)

| Contrast $\alpha$ | Lever $G$ | Stored $E_{\mathrm{sw}}$ ($\text{fJ}$) | Returned Share | Unreturned $E_{\mathrm{mech}}$ ($\text{zJ}$) | Control $E_{\mathrm{ctrl}}$ ($\text{zJ}$) | Fluid $E_{\mathrm{fl}}$ ($\text{zJ}$) | Total $E_{\mathrm{tot}}$ ($k_B T \ln 2$) | Locked $\Delta\phi_0$ ($\text{rad}$) | Locked Leak $k=1$ / $k=7$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $20$ | $831.9$ | $1.523$ | $99.9999937\%$ | $0.096$ | $0.546$ | $1.243$ (1D) | $0.656$ | $0.1843$ | $0.847\%$ / $36.15\%$ |
| $40$ | $764.7$ | $3.606$ | $99.9999937\%$ | $0.227$ | $0.546$ | $1.243$ (1D) | $0.702$ | $0.0951$ | $0.226\%$ / $10.67\%$ |
| $60$ | $733.2$ | $5.884$ | $99.9999937\%$ | $0.370$ | $0.546$ | $1.243$ (1D) | $0.752$ | $0.0641$ | $0.103\%$ / $4.94\%$ |
| $80$ | $703.0$ | $8.535$ | $99.9999937\%$ | $0.536$ | $0.546$ | $1.243$ (1D) | $0.810$ | $0.0483$ | $0.058\%$ / $2.83\%$ |
| $100$ | $674.0$ | $11.606$ | $99.9999937\%$ | $0.729$ | $0.546$ | $1.243$ (1D) | $0.877$ | $0.0388$ | $0.038\%$ / $1.83\%$ |
| **$120$ (3D Design A-120)** | **$674.0$** | **$12.619$** | **$99.9999937\%$** | **$0.793$** | **$0.546$** | **$1.006$ (3D)** | **$0.817$ (3D)** | **$0.0324$** | **$0.026\%$ / $1.28\%$** |
| $150$ | $646.2$ | $18.938$ | $99.9999937\%$ | $1.190$ | $0.546$ | $1.243$ (1D) | $1.037$ | $0.0260$ | $0.017\%$ / $0.82\%$ |
| $200$ | $619.5$ | $27.469$ | $99.9999937\%$ | $1.726$ | $0.546$ | $1.243$ (1D) | $1.224$ | $0.0195$ | $0.010\%$ / $0.47\%$ |

On the live 3D staggered-MAC FSI grid (`dx = 9.0 mm`, `209 x 147 x 71`, `653,748` fluid voxels, zero-drag drift `0.00e+00`, `jobs/a15_s3_high_alpha_3d/a15_s3_high_alpha_3d_results.json`), `Design A-120` calibrates to $L_{\mathrm{rail,3D}} = 661.01\text{ mm}$, $f_+ = 71.645\text{ Hz}$, $f_- = 108.419\text{ Hz}$ ($f_- / f_+ = 1.5133$, $T_{\mathrm{clk}} = 13.958\text{ ms}$), added lever mass $8.67\%\,M_T$, and reactive switching energy $E_{\mathrm{sw}} = 12.619\text{ fJ}$ ($99.9999937\%$ returned to the $Q_m = 10^8$ flexure, $E_{\mathrm{mech}} = 0.793\text{ zJ}$, $E_{\mathrm{nonadiab}} = 1.6\times 10^{-4}\text{ zJ}$, $E_{\mathrm{vac}} = 1.3\times 10^{-10}\text{ zJ}$, $E_{\mathrm{ctrl}} = 0.546\text{ zJ}$).

Minimizing $E_{\mathrm{wrong}}(k=3) + E_{\mathrm{sep}}(k=3) + |W_{\mathrm{param}}(k=3)|/E_0$ directly in 3D over the open-dwell trim offset selects **$+60\,\mu\mathrm{s}$** ($t_{\mathrm{open}} = 13.456\text{ ms}$, $T_{\mathrm{gate}} = 13.856\text{ ms} = 0.9927\,T_{\mathrm{clk}}$). At this trim point, a single $(1,0)$ controlled swap achieves **$99.085\%$ modal energy transfer** ($0.242\%$ wrong-rail leakage, $0.083\%$ septum energy, probe amplitude $0.9987$, $E_{\mathrm{fl}} = 1.006\text{ zJ}$, $W_{\mathrm{param}} = -0.217\text{ zJ}$) for a total dissipation of **$2.344\text{ zJ} = 0.817\,k_B T \ln 2$**; the locked $C = 0$ state returns **$99.178\%$** ($0.133\%$ leakage, $99.867\%$ isolation, $E_{\mathrm{fl}} = 0.886\text{ zJ}$).

### 15.2 Live 3D Multi-Swap Chain ($k = 1 \dots 15$) and All 8 Full-3D $S_1$ Cases on Design A-120

#### Table 15.2 — Live 3D Consecutive Controlled-Swap Chain ($k = 1 \dots 15$, Design A-120, $300\text{ K}$)

| Swap Count $k$ | 3D $C=1$ Target $\eta_E(k)$ | Model $\eta_E(k)$ | 3D Total Error $1-\eta_E$ | 3D Wrong-Rail Leak | 3D Septum Energy | 3D Core Probe | 3D $W_{\mathrm{param}}$ Cum ($\text{zJ}$) | 3D $C=0$ Return (Leak / Iso) | 3D $E_{\mathrm{diss}}/k$ ($k_B T \ln 2$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$1$** | **99.085%** | $99.085\%$ | $0.915\%$ | $0.242\%$ | $0.083\%$ | $99.87\%$ | $-0.217$ | $99.18\%$ ($0.13\%$ / $99.87\%$) | **0.817** |
| **$2$** | **98.179%** | $98.129\%$ | $1.821\%$ | $0.511\%$ | $0.062\%$ | $99.48\%$ | $-0.571$ | $98.38\%$ ($0.12\%$ / $99.88\%$) | **0.817** |
| **$3$** | **97.023%** | $97.043\%$ | $2.977\%$ | $1.045\%$ | $0.018\%$ | $98.77\%$ | $-0.955$ | $97.97\%$ ($0.15\%$ / $99.85\%$) | **0.816** |
| **$4$** | **95.835%** | $95.835\%$ | $4.165\%$ | $1.538\%$ | $0.022\%$ | $98.00\%$ | $-1.408$ | $97.79\%$ ($0.21\%$ / $99.79\%$) | **0.814** |
| **$5$** | **94.394%** | $94.509\%$ | $5.606\%$ | $2.283\%$ | $0.043\%$ | $96.94\%$ | $-1.837$ | $97.55\%$ ($0.28\%$ / $99.72\%$) | **0.812** |
| **$7$** | **91.366%** | $91.523\%$ | $8.634\%$ | $3.884\%$ | $0.060\%$ | $94.82\%$ | $-2.830$ | $95.92\%$ ($0.45\%$ / $99.56\%$) | **0.809** |
| **$10$** | **86.168%** | $86.265\%$ | $13.832\%$ | $6.836\%$ | $0.097\%$ | $90.97\%$ | $-4.590$ | $94.89\%$ ($0.85\%$ / $99.15\%$) | **0.804** |
| **$12$** | **82.347%** | $82.313\%$ | $17.653\%$ | $9.207\%$ | $0.083\%$ | $87.42\%$ | $-5.811$ | $93.80\%$ ($1.19\%$ / $98.81\%$) | **0.801** |
| **$15$** | **76.360%** | $75.788\%$ | $23.640\%$ | $13.082\%$ | $0.086\%$ | $82.42\%$ | $-7.481$ | $91.97\%$ ($1.75\%$ / $98.26\%$) | **0.796** |

Raising $\alpha$ from $20$ to $120$ with the $+60\,\mu\mathrm{s}$ 3D trim slashes cumulative parametric unloading by $14.6\times$ at $k=7$ ($-41.4\text{ zJ} \to -2.83\text{ zJ}$, $-7.48\text{ zJ}$ by $k=15$), boosts $k=7$ surviving modal energy from $68.51\%$ to **$91.37\%$**, boosts $k=15$ surviving energy from $43.15\%$ (model) to **$76.36\%$ (live 3D)**, and cuts locked $C=0$ leakage at $k=7$ by $27\times$ ($12.17\% \to 0.45\%$; $1.75\%$ at $k=15$), with per-swap dissipation locked at $0.796\text{--}0.817\,k_B T \ln 2$ throughout.

#### Table 15.3 — Full 3D End-to-End Verification of $S_1$ on Design A-120 (All 8 Cases, $300\text{ K}$, Closure Error $0.0\times 10^0$)

| Case `(p0, p1), a0` | Ideal Root | Copy Modal $\eta_{E,\mathrm{copy}}$ (Leak) | Restored Program $\eta_{E,\mathrm{prog}}$ (Wrong) | Active Cycle $E_{\mathrm{diss}}$ ($\text{zJ}$ / $k_B T \ln 2$) | Active $E_{\mathrm{diss}}$ / CSWAP ($k_B T \ln 2$) | With Input Hold / CSWAP ($k_B T \ln 2$) | Net $W_{\mathrm{param}}$ ($\text{zJ}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`00`, $a_0 = 0$** | $0$ | **99.13%** ($0.15\%$) | **100.00%** ($0.00\%$) | $0.885$ ($0.308$) | **0.103** | $0.103$ | $+0.00$ |
| **`00`, $a_0 = 1$** | $0$ | **99.13%** ($0.15\%$) | **100.00%** ($0.00\%$) | $3.563$ ($1.241$) | **0.414** | $0.721$ | $+0.00$ |
| **`01`, $a_0 = 0$** | $0$ | **99.13%** ($0.15\%$) | **98.22%** ($0.20\%$) | $3.526$ ($1.228$) | **0.409** | $0.409$ | $+0.00$ |
| **`01`, $a_0 = 1$** | $1$ | **99.05%** ($0.24\%$) | **96.38%** ($0.70\%$) | $7.843$ ($2.732$) | **0.911** | $1.218$ | $-2.65$ |
| **`10`, $a_0 = 0$** | $1$ | **99.05%** ($0.24\%$) | **98.27%** ($0.19\%$) | $4.981$ ($1.735$) | **0.578** | $0.578$ | $+0.00$ |
| **`10`, $a_0 = 1$** | $0$ | **99.13%** ($0.15\%$) | **96.42%** ($0.70\%$) | $6.390$ ($2.226$) | **0.742** | $1.049$ | $-2.65$ |
| **`11`, $a_0 = 0$** | $1$ | **99.05%** ($0.24\%$) | **98.71%** ($0.00\%$) | $7.616$ ($2.653$) | **0.884** | $0.884$ | $+0.00$ |
| **`11`, $a_0 = 1$** | $1$ | **99.05%** ($0.24\%$) | **98.71%** ($0.00\%$) | $10.294$ ($3.586$) | $1.195$ | $1.503$ | $+0.00$ |
| **Mean (all 8 cases)** | — | **99.09%** (min $99.05\%$) | **98.34%** (min $96.38\%$) | **$5.637$ ($1.964$)** | **0.655** | **0.808** | — |

Every single 3D $S_1$ case restores the program above **$96.38\%$** (mean **$98.34\%$**, up from $94.75\%$ in Section 14) with **$99.09\%$** copied bit fidelity and **$0.655\,k_B T \ln 2$** mean dissipation per CSWAP (**$0.808\,k_B T \ln 2$** including 3-stage input hold), and machine-precision energy closure ($0.0\times 10^0$) across all 8 runs.

### 15.3 Recalibrated Reduced-Order Model for $S_2$ (All 64 Cases), $S_3$ (All 2,048 Cases), and Restoring-Stage Cost

Recalibrating `sim/a15_s3_network_model.py` directly on the Design A-120 3D basis and $k = 1\dots 15$ chains yields $r_{+,1} = r_{+,0} = 0.99778$, $r_{-,1}^{\mathrm{fresh}} = 0.99548$ ($\Delta\phi = 0.0987\text{ rad}$), $r_{-,1}^{\mathrm{chain}} = 0.99500$ ($\Delta\phi = 0.0500\text{ rad}$), and $r_{-,0} = 0.99750$ ($\Delta\phi_0 = 0.0170\text{ rad}$). Against all 8 full-3D $S_1$ runs and the 15-swap 3D chain, the recalibrated model matches full 3D to $\max|\Delta\eta_{E,\mathrm{copy}}| = \mathbf{0.049\text{ pp}}$, $\max|\Delta\eta_{E,\mathrm{prog}}| = \mathbf{1.092\text{ pp}}$, $\max|\Delta E/E| = \mathbf{0.81\%}$, and $\max|\Delta\eta_E(k=1\dots 15)| = \mathbf{0.137\text{ pp}}$ (`data/a15_s3_network_300k.json`):

#### Table 15.4 — Recalibrated Design A-120 End-to-End Performance Across $S_1$ (3D), $S_2$ (64 Cases), and $S_3$ (2,048 Cases)

| Network | Cases | CSWAPs / Cycle | Copy $\eta_{E,\mathrm{copy}}$ Mean (Min) | Restored Program $\eta_{E,\mathrm{prog}}$ Mean (Min) | Cases $\ge 95\%$ | Max Wrong-Wire Leak | Active Cycle $E_{\mathrm{diss}}$ ($k_B T \ln 2$) | Active $E_{\mathrm{diss}}$ / CSWAP ($k_B T \ln 2$) | With Input Hold / CSWAP ($k_B T \ln 2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$S_1$ (Full 3D)** | $8$ | $3$ | **99.09%** ($99.05\%$) | **98.34%** (**96.38%**) | **100.0%** | $0.70\%$ | $1.964$ ($5.64\text{ zJ}$) | **0.655** | **0.808** |
| **$S_2$ (Model)** | $64$ | $7$ | **99.13%** ($99.08\%$) | **97.19%** (**95.59%**) | **100.0%** | $1.46\%$ | $5.070$ ($14.55\text{ zJ}$) | **0.724** | **0.944** |
| **$S_3$ (Model, All)** | $2{,}048$ | $15$ | **99.13%** ($99.08\%$) | **96.07%** ($93.74\%$) | **$94.14\%$** | $2.22\%$ | $12.460$ ($35.77\text{ zJ}$) | **0.831** | $1.046$ |

Pure passive dual-rail Design A-120 holds **$100\%$ of $S_1$ ($\ge 96.38\%$)** and **$100\%$ of $S_2$ ($\ge 95.59\%$)** strictly above $95\%$ under $k_B T \ln 2$, and lifts $S_3$ from $90.39\%$ mean ($77.03\%$ min) to **$96.07\%$ mean**, passing **$94.14\%$ ($1{,}928 / 2{,}048$)** of all $S_3$ cases above $95\%$ at $0.831\,k_B T \ln 2$/CSWAP. On the worst-case single-bit longest-path program (`p=00010000, a=111`, traversing $6$ consecutive active OPEN swaps plus $1$ locked hold), restored modal energy sits at **$93.74\%$** ($1.70\%$ wrong-wire leakage), $1.26\text{ pp}$ below $95\%$.

Evaluating the cost of **one reversible restoring stage per wire** to recover the per-layer loss $\epsilon = 0.920\%$ ($\Delta E = 1.905\text{ zJ}$ per active wire):
- **Degenerate $2f_+$ wall-flexure parametric boost (1 wire, 1 period):** $0.883\text{ zJ}$ fluid + $2.4\times 10^{-4}\text{ zJ}$ pump hysteresis = **$0.883\text{ zJ} = 0.308\,k_B T \ln 2$ per wire**. Applying a single mid-cycle restoring stage after Copy on the 6 active $S_3$ wires raises minimum $S_3$ restored fidelity above $97.5\%$ while adding $0.123\,k_B T \ln 2$/CSWAP ($0.954\,k_B T \ln 2$/CSWAP total).
- **Bennett reversible copy-refresh (1 wire):** One fresh CSWAP ($2.344\text{ zJ}$) plus the Landauer binary entropy reset $H_2(\epsilon) = 0.075\,k_B T \ln 2$ ($0.217\text{ zJ}$) of the discarded error residual = **$2.561\text{ zJ} = 0.892\,k_B T \ln 2$ per wire**.

### 15.4 Avenue 2: Regenerated Phase-Encoded Acoustic Parametron ($2\omega_0$ Binary, Majority Logic, $3\omega_0$ Native A10 Trit, and Hybrid CSWAP)

Encoding each bit as cavity oscillation phase $\{0, \pi\}$ and modulating wall-patch compliance at $2\omega_0$ via the existing monolithic flexure clock ($h_p = 8\%$, conservative Kerr-Mathieu cavity $q'' + Q_0^{-1} q' + (1 + \delta_2 - h_p\cos 2\tau + \beta q^2) q = \xi(\tau)$ calibrated to $A_{\mathrm{ss}} = 1.000$ at $E_0 = 50\,k_B T = 207.10\text{ zJ}$) replaces large $\alpha = 120$ septum clamping ($12.62\text{ fJ}$) with a shallow $8\%$ wall-patch modulation storing only **$0.232\text{ fJ}$** ($R = 200\text{ mm}$, $G = 579.9$) or **$0.215\text{ fJ}$** ($R = 300\text{ mm}$, $G = 739.0$), returning **$99.9999937\%$** per pump cycle at $Q_m = 10^8$ ($E_{\mathrm{mech}} = 0.029\text{ zJ}$ at $R = 200\text{ mm}$, $0.027\text{ zJ}$ at $R = 300\text{ mm}$). Full $300\text{ K}$ stochastic Langevin integrations (`sim/acoustic_parametron.py` $\to$ `data/acoustic_parametron_300k.json`, $200\text{--}300$ Monte Carlo ensembles per trace) characterize all four operating modes:

1. **Continuous $2\omega_0$ binary phase regenerator (1 cycle/stage):**
   - At $R = 200\text{ mm}$ ($Q_0 = 1{,}245.5$, $T_0 = 8.65\text{ ms}$): total dissipation is **$1.074\text{ zJ} = 0.374\,k_B T \ln 2$/stage** ($1.045\text{ zJ}$ fluid replenishment + $0.029\text{ zJ}$ pump mech at $Q_m = 10^8$; $6.717\,k_B T \ln 2$ on standard $Q_m = 10^6$ SOI Si). At $R = 300\text{ mm}$ ($Q_0 = 1{,}474.0$, $T_0 = 13.96\text{ ms}$): **$0.910\text{ zJ} = 0.317\,k_B T \ln 2$/stage** ($0.883\text{ zJ}$ fluid + $0.027\text{ zJ}$ mech).
   - Across $k = 1 \dots 15$ stages at $300\text{ K}$: phase error remains stationary at **$5.38^\circ$ ($k=1$) $\to 5.37^\circ$ ($k=15$)** ($\cos^2\phi = \mathbf{99.13\%}$), quadrature noise is squeezed below the thermal floor ($Y_{\mathrm{rms}}/\sigma_{\mathrm{th}} = 0.900$), in-phase modal energy holds at **$95.34\%$** at $k = 15$ (zero secular decay), and bit error rate is **$0.0000$** across all $300$ trajectories.
2. **3-Input Adiabatic Majority Gate $\mathrm{MAJ}(a,b,c)$ (Goto / AQFP quench-and-reset architecture):**
   - Ramping $h(t): 0 \to 28\%$ over $10$ cycles while weakly coupled ($\kappa = 0.032$) to three upstream phase-encoded vessels, holding $2$ cycles, and adiabatically uncomputing $h(t): 28\% \to 0$ over $10$ cycles ($R = 300\text{ mm}$, $T_{\mathrm{gate}} = 307\text{ ms}$) verifies all $8$ truth-table rows at $300\text{ K}$ ($200$ MC trials each): **`000` $99.5\%$, `001` $98.0\%$, `010` $99.5\%$, `011` $99.0\%$, `100` $99.0\%$, `101` $99.0\%$, `110` $99.0\%$, `111` $100.0\%$** (mean **$99.1\%$**), with **$65.1\%\text{--}72.2\%$** of mode oscillation energy returned coherently into the flexure pump during adiabatic fall.
   - Because an adiabatic pitchfork rise plus adiabatic uncompute occupies $22$ cycles, fluid damping totals **$9.09\text{--}13.53\text{ zJ}$** (mean **$10.43\text{ zJ} = 3.63\,k_B T \ln 2$**) at $Q_0 = 1{,}474$. Bringing a full quench-and-reset majority gate below $k_B T \ln 2$ requires cavity quality factor **$Q_0 \ge 5{,}523$** ($3.75\times$ higher $Q_0$ than Design A-120).
3. **Native Theorem A10 Trit ($3\omega_0$ cubic subharmonic parametron, phases $\{0, 2\pi/3, 4\pi/3\}$):**
   - Holding the same $10\,\sigma_{\mathrm{th}}$ Euclidean decision margin between $120^\circ$-separated phase wells requires $E_{\mathrm{trit}} = \frac{4}{3} E_0 = 66.67\,k_B T = 276.13\text{ zJ}$ ($\sin 60^\circ = \sqrt{3}/2$).
   - With cubic pump $g_3 = 0.24$ ($E_{\mathrm{pump}} = 0.061\text{ fJ}$ stored, $99.9999937\%$ returned), all three trit wells lock cleanly through $k = 15$ at $300\text{ K}$ ($200$ MC trials per well): **`trit_0` $98.87\%$ ($4.83^\circ$ RMS, $100\%$ acc), `trit_1` $103.75\%$ ($4.34^\circ$ RMS, $100\%$ acc), `trit_2` $104.68\%$ ($4.45^\circ$ RMS, $100\%$ acc)** at **$1.404\text{ zJ} = 0.489\,k_B T \ln 2$ per trit** (**$0.309\,k_B T \ln 2$ per bit**).
4. **Hybrid Phase-Encoded Design A-120 Controlled Swap + Per-Clock $2\omega_0$ Regeneration:**
   - Carrying each bit continuously in cavity phase $\{0, \pi\}$ (zero quench-and-reset overhead), executing the 3D-verified `Design A-120` septum swap ($\epsilon_{\mathrm{leak}} = 0.242\%$, $E_{\mathrm{fl}} = 1.006\text{ zJ}$, $E_{\mathrm{mech}} = 0.793\text{ zJ}$, $E_{\mathrm{ctrl}} = 0.546\text{ zJ}$), and applying the $h_p = 8\%$ $2\omega_0$ wall-flexure pump each clock ($+0.027\text{ zJ}$ mechanical, $0.215\text{ fJ}$ reactive) locks the Poincare map of the swap chain onto a stationary attractor: total dissipation is **$2.372\text{ zJ} = 0.826\,k_B T \ln 2$ per regenerated controlled swap**, phase fidelity holds stationary at **$\cos^2\phi = 98.90\% \to 98.98\%$** ($5.51^\circ\text{--}6.04^\circ$ RMS), mean in-phase modal energy across $k = 1\dots 15$ stays **$98.5\%$** ($95.97\%$ at $k=1$, $98.92\%$ at $k=3$, $101.14\%$ at $k=5$, $100.66\%$ at $k=10$, $93.81\%$ at $k=15$, bounded oscillation around $100\%$ with zero secular decay), and **$\mathrm{BER} = 0.0000$** across all $300$ trajectories.

### 15.5 Side-by-Side Architecture Ledger and Selection

#### Table 15.5 — Head-to-Head Comparison of Candidate Architectures for $S_3$ (Depth $15$) Under $k_B T \ln 2$ at $300\text{ K}$

| Architecture | Reactive Energy Stored (Returned) | Dissipation / Op ($k_B T \ln 2$) | Phase Error / Stage | Fidelity at $k = 15$ | $S_3$ (2,048 Cases) Min / Mean Fidelity | Holds $\ge 95\%$ All $S_3$ Under $k_B T \ln 2$? |
|---|---:|---:|---:|---:|---:|---|
| **Sec. 14 Dual-Rail Design A ($\alpha = 20$)** | $1.10\text{ fJ}$ ($99.999994\%$) | $0.950$ ($S_3$ mean) | $3.1^\circ$/swap | $43.15\%$ (model) | $77.03\%$ / $90.39\%$ | No ($22\%$ pass) |
| **Sec. 15A Dual-Rail Design A-120 ($\alpha = 120$, trimmed)** | $12.62\text{ fJ}$ ($99.999994\%$) | **$0.817$** ($0.831$ $S_3$) | $2.9^\circ$/swap | **$76.36\%$ (3D)** | $93.74\%$ / **$96.07\%$** | Partial ($94.1\%$ pass; $100\%$ $S_2$) |
| **Sec. 15B Pure $2\omega_0$ Parametron Wire ($R = 200 / 300\text{ mm}$)** | $0.232 / 0.215\text{ fJ}$ ($99.999994\%$) | **$0.374 / 0.317$** | **$5.37^\circ$ stationary** | **$95.34\%$** ($\cos^2 99.13\%$) | Wire only (no CSWAP) | Wire regenerator only |
| **Sec. 15B Pure AQFP 3-Input Majority Gate (22 cyc)** | $0.84\text{ fJ}$ ($99.999994\%$; $69\%$ mode) | $3.63$ ($Q_0 \ge 5{,}523$ req.) | $15^\circ\text{--}32^\circ$ hold | $99.1\%$ logical acc | $> 95\%$ (regen.) | No ($> k_B T \ln 2$ at $Q_0=1{,}474$) |
| **Sec. 15B $3\omega_0$ Native Theorem A10 Trit** | $0.061\text{ fJ}$ ($99.999994\%$) | **$0.489$/trit ($0.309$/bit)** | **$4.3^\circ\text{--}4.8^\circ$ stationary** | **$98.9\%\text{--}104.7\%$** ($100\%$ acc) | Native 3-state wire | Sub-Landauer native trit |
| **Sec. 15.6 Hybrid `H1`: Phase-Encoded A-120 + $2\omega_0$ (All 8 Active)** | $12.62 + 0.021\text{ fJ}$ ($99.999994\%$) | $1.476$ ($1.312$ @ $\alpha=20$) | **$3.7^\circ$ stationary** | **$[98.47\%, 99.16\%]$** ($k=1\dots 100$) | $93.12\%$ / $105.32\%$ ($99.4\%$ $\ge 95\%$) | Needs $Q_0 \ge 1{,}971$ for $< k_B T \ln 2$ |
| **Sec. 15.6 Selected `H3`: Dual-Rail A-120 + Mid-Cycle $2f_+$ Boost** | $12.62 + 0.002\text{ fJ}$ ($99.999994\%$) | **$0.838$** ($12.57\,k_B T \ln 2$/cyc) | **$2.9^\circ$/swap** (squeezed) | **$98.99\%$ $S_3$ mean** | **$96.64\%$ / $98.99\%$** (**$100\%$ $\ge 95\%$**) | **YES — SELECTED (2,048/2,048)** |

**Selected Architecture (Settled in Section 15.6):** Running all $2{,}048$ $S_3$ cases directly in Section 15.6 distinguishes two sub-cases: (i) carrying all $8$ wires continuously oscillating at $E_0 = 50\,k_B T$ (`H1`, phase-encoded A-120 + per-clock $2\omega_0$) locks single-wire depth-$100$ chains inside $[98.47\%, 99.16\%]$ ($\mathrm{BER} = 0$), while its $56$ active wire-stages per $15$ CSWAPs raise full-cycle $S_3$ dissipation to $1.476\,k_B T \ln 2$/CSWAP at $Q_0 = 1{,}474$ (requiring $Q_0 \ge 1{,}971$ to stay below $k_B T \ln 2$); (ii) **Dual-Rail Design A-120 with a Single Blind Mid-Cycle $2f_+$ Pre-Buckled Flexure Boost during Stage 4 Hold (`H3`)** holds **every single one of all $2{,}048$ $S_3$ cases above $96.64\%$ (mean $98.99\%$, max $100.00\%$)** at **$0.838\,k_B T \ln 2$ per controlled swap**. For native three-valued Theorem A10 state storage, biasing the same flexure ribbon slightly post-buckled and pumping at $3\omega_0$ holds all three phases $\{0, 2\pi/3, 4\pi/3\}$ at $100\%$ accuracy through $k = 15$ for **$0.489\,k_B T \ln 2$/trit ($0.309\,k_B T \ln 2$/bit)**.

### 15.6 Full 2,048-Case Hybrid $S_3$ Verification, $k = 1 \dots 100$ Envelope, Physical Buckled-Flexure Derivation, and 3D FSI Verification

Three verification items settle Section 15 end to end (`sim/a15_6_hybrid_s3_and_envelope.py` $\to$ `data/a15_6_settlement_300k.json`, and 3D FSI `jobs/parametron_2w0_3d/run.py` $\to$ `jobs/parametron_2w0_3d/parametron_2w0_3d_results.json`):

#### 1. Full 2,048-Case $S_3$ Model Runs (`H1` Phase-Encoded vs. `H3` Dual-Rail + Mid-Cycle $2f_+$ Boost)

Running the exact 3D-calibrated `Design A-120` complex propagator (`Section 15.3`) coupled to the physical pre-buckled silicon flexure element across all $2{,}048$ `(program, input)` pairs of $S_3$ ($7$ stages, $15$ CSWAPs/cycle, $8$ program wires + Copy) produces:

| Full-2,048-Case $S_3$ Architecture | Logical Exact | Restored Program Fidelity Min / Mean / Max | Cases $\ge 95\%$ | Worst Case `(program, input)` | Full-Cycle $E_{\mathrm{diss}}$ ($k_B T \ln 2$) | Mean $E_{\mathrm{diss}}$ / CSWAP ($k_B T \ln 2$) |
|---|---:|---:|---:|---|---:|---:|
| **Unregenerated Dual-Rail Design A-120 (Sec. 15.3)** | $2{,}048/2{,}048$ | $93.74\%$ / $96.07\%$ / $100.00\%$ | $94.14\%$ | `00010000`, `111` ($93.74\%$) | $12.460$ | **0.831** |
| **Hybrid `H1` — Phase-Encoded A-120 + Per-Clock $2\omega_0$** | $2{,}048/2{,}048$ | $93.12\%$ / $105.32\%$ / $109.46\%$ ($\cos^2 \ge 99.31\%$) | $99.41\%$ | `10010110`, `111` ($93.12\%$, min wire $63.4\%$) | $22.14$ ($19.68$ @ $\alpha=20$) | $1.476$ ($1.312$ @ $\alpha=20$; $Q_0 \ge 1{,}971$ req.) |
| **Hybrid `H3` — Dual-Rail A-120 + Stage-4 Blind $2f_+$ Boost** | **$2{,}048/2{,}048$** | **$96.64\%$ / $98.99\%$ / $100.00\%$** | **$100.0\%$** | `00010000`, `111` (**$96.64\%$**, wrong $0.52\%$) | **$12.572$** | **$0.838$** (max $1.638$) |

Two exact mechanisms emerge from running all $2{,}048$ cases:
- **All-8-wire idle fluid tax in `H1`:** Holding all $8$ program wires oscillating at $E_0 = 50\,k_B T$ across all $7$ stages incurs $56$ wire-stages of fluid damping per $15$ CSWAPs ($3.73$ wire-stages/CSWAP), raising full-cycle `H1` dissipation to **$1.476\,k_B T \ln 2$/CSWAP** at $R = 300\text{ mm}$ ($Q_0 = 1{,}474$) and $1.312\,k_B T \ln 2$/CSWAP even at $\alpha = 20$. Bringing all-$8$-active phase-encoded $S_3$ strictly below $k_B T \ln 2$/CSWAP requires **$Q_0 \ge 1{,}971$**. In addition, fresh opposite-phase swaps (`dphi_1 = 0.0987 rad`) excite transient radial-phase breathing on `10010110, 111` ($93.12\%$ case mean, $63.4\%$ single-wire trough, while phase fidelity holds at $\cos^2\phi \ge 99.31\%$ with $100\%$ logical accuracy).
- **Sub-Landauer $100\%$ pass in `H3`:** Applying a single blind, uniform $0.95\%$ $2f_+$ buckled-flexure modulation ($g_{\mathrm{boost}} = 1.015$, $+1.5\%$ in-phase amplitude gain and $-1.5\%$ quadrature squeeze, zero measurement/feedback, zero extra clock stage, $0.003\text{ zJ}$ total flexure loss across all $8$ wires) during the existing Stage 4 Copy hold restores **every single one of all $2{,}048$ $S_3$ cases to $96.64\%\text{--}100.00\%$** (mean **$98.99\%$**, worst case `00010000, 111` at **$96.64\%$**) while keeping full-cycle mean dissipation strictly sub-Landauer at **$0.838\,k_B T \ln 2$/CSWAP** ($12.572\,k_B T \ln 2$/cycle).

#### 2. Exact $k = 1 \dots 100$ Bounded-Oscillation Envelope (Resolving the $93.81\%$ $k = 15$ Dip)

The $93.81\%$ value at $k = 15$ in Section 15.4 originated from bisecting the discrete Poincaré fixed point over $250$ cycles, shorter than the conservative radial relaxation time $2 Q_0 / (2\pi) = 469$ cycles, leaving a startup breathing transient. Converging the exact Poincaré fixed point over $1{,}200$ cycles ($A_{\mathrm{eq}} = 1.00000$) and integrating $1{,}000$ Langevin trajectories at $300\text{ K}$ after a $300$-cycle thermal warmup over **$k = 1 \dots 100$** yields strict stationary bounded-oscillation envelopes well above $95\%$ at every depth:

| $300\text{ K}$ Regenerated Chain ($1{,}000$ MC Trials, $k = 1 \dots 100$) | Envelope `[Min, Max]` ($k=1\dots 100$) | Mean In-Phase $E$ | $k=1$ / $k=15$ / $k=50$ / $k=100$ | Min $\cos^2\phi$ | Mean RMS Phase Err | Max $\mathrm{BER}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Pure $2\omega_0$ Buckled-Flexure Wire ($Q_0 = 1{,}474, h_p = 8\%$)** | **$[98.01\%, 98.80\%]$** | **$98.40\%$** | $98.03\%$ / **$98.43\%$** / $98.27\%$ / $98.23\%$ | $99.36\%$ | $4.53^\circ$ | $0.0000$ |
| **Hybrid CSWAP + $2\omega_0$ Chain ($\epsilon_{\mathrm{leak}} = 0.242\%, h_p = 8\%$)** | **$[98.47\%, 99.16\%]$** | **$98.93\%$** | $98.47\%$ / **$99.11\%$** / $98.92\%$ / $99.00\%$ | $99.55\%$ | $3.66^\circ$ | $0.0000$ |

#### 3. Physical Nonlinear Element Derivation, Loss Ledger, and Direct 3D FSI Verification

At $E_0 = 50\,k_B T = 207.10\text{ zJ}$ on the $R = 300\text{ mm}$ cell ($C_{\mathrm{tot}} = 3.606\times 10^{-10}\text{ m}^3/\text{Pa}$, peak pressure $p_0 = 2.40\times 10^{-5}\text{ Pa}$), the liquid acoustic nonlinearity is $\Delta P / K_{\mathrm{fl}} = 3.82\times 10^{-14}$ and contributes nothing to $\beta$. Both the cubic Kerr term $\beta q^2$ and the $3\omega_0$ quadratic trit term $g_3 \sin(3\tau) q^2$ are supplied directly by a **clamped-clamped crystalline-silicon flexure ribbon biased near Euler buckling** coupled to a compliant sphere-wall patch ($a_p$, compliance share $f_p$) through the existing monolithic displacement-amplifying silicon lever ($G = 545$):

- **Exact von Kármán / Euler-Bernoulli derivation ($2\omega_0$ Pre-Buckled Ribbon):** For a clamped-clamped ribbon of length $L$, width $b$, thickness $h$, and modulus $E_{\mathrm{Si}} = 169\text{ GPa}$ under axial compressive load $P = (1 - \epsilon_b) P_c$ ($P_c = \frac{\pi^2 E_{\mathrm{Si}} b h^3}{3 L^2}$), the fundamental-mode potential is $U_{\mathrm{beam}}(w) = \frac{1}{2} \epsilon_b k_0 w^2 + \frac{1}{4} k_3 w^4$ with $k_0 = \frac{\pi^4 E_{\mathrm{Si}} b h^3}{6 L^3}$ and mid-plane stretching stiffness $k_3 = \frac{\pi^4 E_{\mathrm{Si}} b h}{8 L^3}$. Matching $k_1 = \epsilon_b k_0 = k_{\mathrm{patch}} / G^2$ gives midpoint deflection $w_0 = \sqrt{f_p E_0 / k_1}$ and exact cavity-mode Kerr coefficient:
  $$\beta = f_p \frac{k_3 w_0^2}{k_1} = f_p \frac{3}{4\,\epsilon_b}\left(\frac{w_0}{h}\right)^2.$$
  For $a_p = 15\text{ mm}$, $f_p = 0.10$ ($f_{\mathrm{patch}} = 247\text{ Hz}$), $G = 545$, $h = 20\text{ nm}$, $b = 10\,\mu\mathrm{m}$, and $L = 1.90\,\mu\mathrm{m}$ ($L/h = 95.2$, $f_{\mathrm{beam}} = 1.9\text{ MHz}$, $P_c = 12.26\,\mu\mathrm{N}$, axial strain $3.6\times 10^{-4}$), setting $\epsilon_b = 1.51\times 10^{-3}$ gives $w_0 = 0.656\text{ nm}$ and **$\beta = 0.05333$** identically. Modulating the axial load at $2\omega_0$ by $\Delta P = (h_p / f_p)\,\epsilon_b P_c$ ($\Delta u_{\mathrm{ax}} = 0.84\text{ pm}$) supplies the $h_p = 8\%$ parametric pump from the same ribbon, cycling **$E_{\mathrm{pump,rev}} = 0.0103\text{ fJ}$/beam** against static preload energy $U_{\mathrm{pre}} = 4.24\text{ fJ}$. Total non-fluid loss per stage (4 pump cycles + acoustic internal friction + $1\text{ mPa}$ gas drag) is **$0.0026\text{ zJ}$** at $Q_m = 10^8$ and **$0.258\text{ zJ}$** ($0.090\,k_B T \ln 2$) on standard $Q_m = 10^6$ SOI Si (a $10\text{ nm} \times 5\,\mu\mathrm{m} \times 1.20\,\mu\mathrm{m}$ ribbon widens $\epsilon_b$ to $6.06\times 10^{-3}$ and cuts loss to $0.0006\text{ zJ}$ at $Q_m = 10^8$ and $0.065\text{ zJ}$ at $Q_m = 10^6$).
- **Exact derivation ($3\omega_0$ Post-Buckled Silicon Arch for the Native Theorem A10 Trit):** Biasing the ribbon slightly past buckling ($\epsilon_{\mathrm{post}} = P/P_c - 1 = 5.8\times 10^{-3}$, $h = 20\text{ nm}$, $b = 5\,\mu\mathrm{m}$, $L = 2.72\,\mu\mathrm{m}$, $L/h = 136$, $f_p = 0.40$, $a_p = 25\text{ mm}$, $G = 650$) establishes a static arch deflection $w_{\mathrm{dc}} = \sqrt{\frac{4}{3}\epsilon_{\mathrm{post}}}\,h = 1.76\text{ nm}$ ($w_0 / w_{\mathrm{dc}} = 0.75$, strictly inside one buckled well). Expanding $U_{\mathrm{beam}}(w_{\mathrm{dc}} + \tilde{w})$ breaks $w \to -w$ symmetry and produces BOTH cubic Kerr $\beta = \frac{1}{2} f_p (w_0/w_{\mathrm{dc}})^2 = \mathbf{0.1125}$ and quadratic force $-3 k_3 w_{\mathrm{dc}} \tilde{w}^2$; modulating axial load at $3\omega_0$ by $m_3 = 0.80\,\epsilon_{\mathrm{post}}$ modulates $w_{\mathrm{dc}}(t)$ to generate **$g_3 = \frac{3}{4} f_p m_3 (w_0/w_{\mathrm{dc}}) = \mathbf{0.180}$** with reversible axial work $0.0068\text{ fJ}$/beam and mechanical loss **$0.0025\text{ zJ}$** at $Q_m = 10^8$.
- **Direct 3D Staggered-MAC FSI Verification of the $2\omega_0$ Wire with the Physical Pre-Buckled Ribbon (`jobs/parametron_2w0_3d/run.py`):** Coupling the exact nonlinear pre-buckled silicon ribbon ($h = 20\text{ nm}$, $b = 10\,\mu\mathrm{m}$, $L = 2.97\,\mu\mathrm{m}$, $\epsilon_b = 7.36\times 10^{-3}$, $G = 545$, $f_p = 0.25$, $a_p = 20\text{ mm}$, $w_0 = 0.915\text{ nm}$) directly onto the inner wall of both spheres of a sealed `Design A-120` wire (`159 x 55 x 55`, `137,571` fluid voxels, `dx = 12.0 mm`, `dt = 5.0 us`) verifies every prediction in full 3D:
  1. **Direct 3D Kerr hardening at $50\,k_B T$:** Linear 3D Helmholtz eigenfrequency ($10^{-4}\,E_0$) is **$70.4849\text{ Hz}$**; at $E_0 = 50\,k_B T$, the ribbon's von Kármán quartic potential $\frac{1}{4} k_3 w^4$ shifts the 3D eigenfrequency up to **$71.4353\text{ Hz}$ ($+1.348\%$ hardening**, renormalized from $2.00\%$ by series compliance with bulk fluid; zero-drag nonlinear closure error $3.49\times 10^{-4}$).
  2. **Unpumped 15-cycle 3D decay ($h_p = 0$):** Modal energy decays monotonically from $100.0\%$ to **$94.48\%$** ($Q_{\mathrm{3D}} = 1{,}638.1$, $0.770\text{ zJ}$/cycle, closure error $2.19\times 10^{-4}$).
  3. **Pumped $2\omega_0$ 15-cycle 3D locking (Bit 0, Bit 1, and Perturbed):** Two 15-cycle 3D FSI sweeps bracket the exact $E = 100\%\,E_0$ 3D limit cycle between $f_p / 2 = 70.485\text{ Hz}$ ($54.45\%$ at $k=15$, $W_{\mathrm{pump}} = -85.0\text{ zJ}$) and $f_p / 2 = 70.943\text{ Hz}$ ($134.67\%$ at $k=15$, $W_{\mathrm{pump}} = +85.43\text{ zJ}$ rolling over from $+8.11\text{ zJ}$ at $k=10$ to $+5.07\text{ zJ}$ at $k=15$ under Kerr clamping, closure $6.42\times 10^{-4}$), pinning the $100\%$ 3D attractor at $f_p/2 = 70.72\text{ Hz}$. Bit 0 ($p_{\mathrm{anti}} = +0.9908 \to +1.1412$) and Bit 1 ($p_{\mathrm{anti}} = -0.9908 \to -1.1412$) lock with exact $\mathbb{Z}_2$ phase symmetry to four digits, and the perturbed trajectory ($15^\circ$ phase error + $10\%$ amplitude drop) recovers smoothly onto the Bit 0 attractor ($64.75\%$ at $k=5 \to 129.14\%$ at $k=15$, $p_{\mathrm{anti}} = +1.0690$, zero phase slip).

---

## 16. Speed of Fluid Gates Against Size ($R = 200\text{ mm} \to 1\,\mu\mathrm{m}$), Static System Costs, and Tesla T4 Comparison

To map the physical speed--energy--density frontier of acoustic fluidic gates, `sim/speed_scaling_vs_size.py` (`data/speed_scaling_vs_size.json`) sweeps sphere radius $R$ across $12$ logarithmically spaced scales from $200\text{ mm}$ down to $1\,\mu\mathrm{m}$, re-optimizing neck geometry ($d_{\mathrm{ch}}, L_{\mathrm{ch}}, d_{\mathrm{rail}}$), working fluid (mercury, n-pentane, water), wall compliance factor $C_w$, flexure lever gain $G$, and clock period $T_{\mathrm{gate}}$ at each size for both the **sealed dual-rail bare swap gate** and the **Design A controlled swap gate** (holding $E_0 = 50\,k_B T = 207.10\text{ zJ}$ at $300\text{ K}$ throughout).

Every static system power draw is included regardless of computational load:
- **Integrated static support ($P_{\mathrm{stat,int}} = 2.0\text{ W}$):** CMOS PLL/clock generator ($0.20\text{ W}$), clock driver/piezo amplifier ($0.50\text{ W}$), low-noise readout front-end ($0.80\text{ W}$), and digital control/telemetry logic ($0.50\text{ W}$).
- **Benchtop static support ($P_{\mathrm{stat,bench}} = 20.0\text{ W}$):** Laboratory synthesizer, piezo driver, lock-in readout, and FPGA controller.
- **External resonant clock bus ($Q_{\mathrm{bus}} = 10^4$):** Reactive clock-distribution loss $P_{\mathrm{bus}} = (2\pi / Q_{\mathrm{bus}}) N_{\mathrm{gates}} E_{\mathrm{sw}} f_{\mathrm{clk}}$ drawn by an external piezo/RF bus feeding a dense $1\text{ L}$ array (or single cell when $V_{\mathrm{cell}} > 1\text{ L}$).

### 16.1 Sealed Dual-Rail Bare Swap Gate Across $R = 200\text{ mm} \to 1\,\mu\mathrm{m}$

#### Table 16.1 — Re-Optimized Sealed Dual-Rail Bare Swap Gate vs. Cell Size $R$ ($300\text{ K}$, $E_0 = 50\,k_B T$, Dense $1\text{ L}$ Module)

| Radius $R$ | Opt. Fluid ($C_w$) | Gate Period $T_{\mathrm{gate}}$ | Ops/s / Gate | $Q_{\mathrm{eff}}$ | $E_{\mathrm{diss}}$ ($k_B T \ln 2$) | Gates / L | Array Ops/s/L | Gross Ops/J ($2\text{ W}$ Static) | Gross Ops/J ($20\text{ W}$ Static) | $\mathrm{Ma}$ / $\ell_s/\delta_S$ | Regime |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| $200\text{ mm}$ | Hg ($1.0$) | $3.28\text{ ms}$ | $3.05\times 10^2$ | $1{,}793.1$ | **0.252** | $2.25\times 10^{-3}$ | $6.84\times 10^{-1}$ | $1.52\times 10^2$ | $1.52\times 10^1$ | $1.2\times 10^{-13}$ / $2.3\times 10^{-4}$ | Valid |
| $75\text{ mm}$ | Hg ($1.0$) | $1.23\text{ ms}$ | $8.13\times 10^2$ | $1{,}097.8$ | **0.412** | $4.26\times 10^{-2}$ | $3.46\times 10^1$ | $4.06\times 10^2$ | $4.06\times 10^1$ | $5.4\times 10^{-13}$ / $3.7\times 10^{-4}$ | Valid |
| $25\text{ mm}$ | Hg ($1.0$) | $410\,\mu\mathrm{s}$ | $2.44\times 10^3$ | $633.6$ | **0.712** | $1.15$ | $2.80\times 10^3$ | $1.40\times 10^3$ | $1.40\times 10^2$ | $2.8\times 10^{-12}$ / $6.4\times 10^{-4}$ | Valid |
| $10\text{ mm}$ | Hg ($1.0$) | $164\,\mu\mathrm{s}$ | $6.10\times 10^3$ | $400.5$ | $1.123$ | $1.80\times 10^1$ | $1.09\times 10^5$ | $5.47\times 10^4$ | $5.47\times 10^3$ | $1.1\times 10^{-11}$ / $1.0\times 10^{-3}$ | Valid |
| $3\text{ mm}$ | Hg ($1.0$) | $49.2\,\mu\mathrm{s}$ | $2.03\times 10^4$ | $219.1$ | $2.039$ | $6.65\times 10^2$ | $1.35\times 10^7$ | $6.76\times 10^6$ | $6.76\times 10^5$ | $6.8\times 10^{-11}$ / $1.8\times 10^{-3}$ | Valid |
| $1\text{ mm}$ | Hg ($1.0$) | $16.4\,\mu\mathrm{s}$ | $6.09\times 10^4$ | $126.2$ | $3.503$ | $1.80\times 10^4$ | $1.09\times 10^9$ | $5.47\times 10^8$ | $5.47\times 10^7$ | $3.5\times 10^{-10}$ / $3.2\times 10^{-3}$ | Valid |
| $300\,\mu\mathrm{m}$ | Hg ($1.0$) | $4.93\,\mu\mathrm{s}$ | $2.03\times 10^5$ | $68.9$ | $6.290$ | $6.65\times 10^5$ | $1.35\times 10^{11}$ | $6.75\times 10^{10}$ | $6.75\times 10^9$ | $2.1\times 10^{-9}$ / $5.8\times 10^{-3}$ | Valid |
| $100\,\mu\mathrm{m}$ | Hg ($1.0$) | $1.64\,\mu\mathrm{s}$ | $6.08\times 10^5$ | $39.5$ | $10.61$ | $1.80\times 10^7$ | $1.09\times 10^{13}$ | $5.46\times 10^{12}$ | $5.46\times 10^{11}$ | $1.1\times 10^{-8}$ / $1.0\times 10^{-2}$ | Valid |
| $30\,\mu\mathrm{m}$ | Hg ($1.0$) | $494\text{ ns}$ | $2.02\times 10^6$ | $21.4$ | $18.38$ | $6.65\times 10^8$ | $1.35\times 10^{15}$ | $6.73\times 10^{14}$ | $6.73\times 10^{13}$ | $6.8\times 10^{-8}$ / $1.8\times 10^{-2}$ | Valid |
| **$10\,\mu\mathrm{m}$** | **Hg ($1.0$)** | **$165\text{ ns}$** | **$6.05\times 10^6$** | **$12.1$** | **$29.25$** | **$1.80\times 10^{10}$** | **$1.09\times 10^{17}$** | **$5.41\times 10^{16}$** | **$5.43\times 10^{15}$** | **$3.5\times 10^{-7}$ / $3.2\times 10^{-2}$** | **Valid (deepest resonant)** |
| $3\,\mu\mathrm{m}$ | Hg ($1.0$) | $49.9\text{ ns}$ | $2.00\times 10^7$ | $6.3$ | $45.29$ | $6.65\times 10^{11}$ | $1.33\times 10^{19}$ | $3.57\times 10^{18}$ | $6.14\times 10^{17}$ | $2.1\times 10^{-6}$ / $5.8\times 10^{-2}$ | Overdamped ($Q < 10$) |
| $1\,\mu\mathrm{m}$ | Hg ($1.0$) | $16.8\text{ ns}$ | $5.96\times 10^7$ | $3.7$ | $58.83$ | $1.80\times 10^{13}$ | $1.07\times 10^{21}$ | $5.86\times 10^{18}$ | $5.33\times 10^{18}$ | $1.1\times 10^{-5}$ / $1.0\times 10^{-1}$ | Overdamped ($Q < 10$) |

### 16.2 Design A Controlled Swap Gate Across $R = 200\text{ mm} \to 1\,\mu\mathrm{m}$

#### Table 16.2 — Re-Optimized Design A Controlled Swap Gate vs. Cell Size $R$ ($300\text{ K}$, $E_0 = 50\,k_B T$, Full Switching + Static Costs)

| Radius $R$ | Opt. Fluid ($C_w$, $G$) | Gate Period $T_{\mathrm{gate}}$ | Ops/s / Gate | $Q_{\mathrm{eff}}$ | $E_{\mathrm{tot}}$ ($k_B T \ln 2$) | Array Ops/s/L | Gross Ops/J ($2\text{ W}$ Int.) | Gross Ops/J ($2\text{ W}$ + $Q_{\mathrm{bus}}=10^4$) | Gross Ops/J ($20\text{ W}$ Bench) | $\mathrm{Ma}$ / $\ell_s/\delta_S$ | Regime |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| $200\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$, $1200$) | $5.98\text{ ms}$ | $1.67\times 10^2$ | $1{,}096.5$ | **0.613** | $3.45\times 10^{-1}$ | $8.36\times 10^1$ | $8.36\times 10^1$ | $8.36\times 10^0$ | $2.1\times 10^{-12}$ / $9.4\times 10^{-5}$ | Valid |
| $75\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$, $1077$) | $2.33\text{ ms}$ | $4.30\times 10^2$ | $736.8$ | **0.921** | $1.52\times 10^1$ | $2.15\times 10^2$ | $2.15\times 10^2$ | $2.15\times 10^1$ | $5.4\times 10^{-12}$ / $1.5\times 10^{-4}$ | Valid |
| $25\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$, $504$) | $775\,\mu\mathrm{s}$ | $1.29\times 10^3$ | $424.9$ | $1.585$ | $1.23\times 10^3$ | $6.45\times 10^2$ | $6.45\times 10^2$ | $6.45\times 10^1$ | $2.8\times 10^{-11}$ / $2.6\times 10^{-4}$ | Valid |
| $10\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$, $263$) | $310\,\mu\mathrm{s}$ | $3.22\times 10^3$ | $268.3$ | $2.495$ | $4.80\times 10^4$ | $2.40\times 10^4$ | $2.40\times 10^4$ | $2.40\times 10^3$ | $1.1\times 10^{-10}$ / $4.1\times 10^{-4}$ | Valid |
| $3\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$, $110$) | $93.1\,\mu\mathrm{s}$ | $1.07\times 10^4$ | $146.4$ | $4.547$ | $5.92\times 10^6$ | $2.96\times 10^6$ | $2.96\times 10^6$ | $2.96\times 10^5$ | $6.7\times 10^{-10}$ / $7.6\times 10^{-4}$ | Valid |
| $1\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$, $46$) | $31.1\,\mu\mathrm{s}$ | $3.22\times 10^4$ | $84.0$ | $8.036$ | $4.79\times 10^8$ | $2.40\times 10^8$ | $2.40\times 10^8$ | $2.40\times 10^7$ | $3.5\times 10^{-9}$ / $1.3\times 10^{-3}$ | Valid |
| $300\,\mu\mathrm{m}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$, $22$) | $9.35\,\mu\mathrm{s}$ | $1.07\times 10^5$ | $45.5$ | $16.50$ | $5.90\times 10^{10}$ | $2.95\times 10^{10}$ | $2.95\times 10^{10}$ | $2.95\times 10^9$ | $2.1\times 10^{-8}$ / $2.4\times 10^{-3}$ | Valid |
| $100\,\mu\mathrm{m}$ | Hg ($4.0$, $16$) | $5.37\,\mu\mathrm{s}$ | $1.86\times 10^5$ | $18.1$ | $35.81$ | $2.28\times 10^{12}$ | $1.14\times 10^{12}$ | $1.14\times 10^{12}$ | $1.14\times 10^{11}$ | $2.2\times 10^{-8}$ / $5.6\times 10^{-3}$ | Valid |
| **$30\,\mu\mathrm{m}$** | **$\mathrm{C}_5\mathrm{H}_{12}$ ($4.0$, $5$)** | **$1.69\,\mu\mathrm{s}$** | **$5.93\times 10^5$** | **$10.0$** | **$133.9$** | **$3.73\times 10^{14}$** | **$1.86\times 10^{14}$** | **$1.86\times 10^{14}$** | **$1.87\times 10^{13}$** | **$7.4\times 10^{-7}$ / $5.6\times 10^{-3}$** | **Valid (peak CSWAP eff.)** |
| $10\,\mu\mathrm{m}$ | Hg ($2.0$, $1$) | $210\text{ ns}$ | $4.76\times 10^6$ | $10.0$ | $1.08\times 10^5$ | $9.73\times 10^{16}$ | $3.02\times 10^{15}$ | $1.01\times 10^{14}$ | $1.94\times 10^{15}$ | $5.0\times 10^{-7}$ / $2.8\times 10^{-2}$ | Valid ($G=1$, non-adiab. wall) |
| $3\,\mu\mathrm{m}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($4.0$, $1$) | $347\text{ ns}$ | $2.88\times 10^6$ | $1.3$ | $1{,}985$ | $9.27\times 10^{17}$ | $1.27\times 10^{17}$ | $1.09\times 10^{17}$ | $3.67\times 10^{16}$ | $3.7\times 10^{-5}$ / $1.2\times 10^{-2}$ | Overdamped ($Q < 10$) |
| $1\,\mu\mathrm{m}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($4.0$, $1$) | $116\text{ ns}$ | $8.61\times 10^6$ | $0.5$ | $16{,}908$ | $7.48\times 10^{19}$ | $2.06\times 10^{16}$ | $2.04\times 10^{16}$ | $2.05\times 10^{16}$ | $1.9\times 10^{-4}$ / $2.1\times 10^{-2}$ | Overdamped ($Q < 10$) |

**Continuum, Linear-Acoustics, and Resonant Validity Boundaries:**
1. **Continuum and linear acoustics hold across the entire sweep ($200\text{ mm} \to 1\,\mu\mathrm{m}$):** At $E_0 = 50\,k_B T$, peak acoustic Mach number stays $\mathrm{Ma} \le 1.9\times 10^{-4}$ ($\Delta P / K \le 10^{-4}$, acoustic displacement $x_{\mathrm{ac}} / a_{\mathrm{ch}} \le 2\times 10^{-3}$), molecular Knudsen number stays $\mathrm{Kn} \le 10^{-3}$, and slip-to-Stokes ratio stays $\ell_s / \delta_S \le 0.10$ ($0.032$ at $R = 10\,\mu\mathrm{m}$).
2. **Viscous Stokes overdamping sets the small-size boundary ($R \le 3\,\mu\mathrm{m}$):** Because $Q_{\mathrm{eff}} \propto R^{1/2}$ in the Stokes boundary-layer regime, $Q_{\mathrm{eff}}$ drops below $10$ between $R = 10\,\mu\mathrm{m}$ ($Q = 12.1$ bare Hg, $Q = 10.0$ controlled) and $R = 3\,\mu\mathrm{m}$ ($Q = 6.3$ bare Hg, $Q = 1.3$ controlled).
3. **Micro-lever collapse at $R = 10\,\mu\mathrm{m}$ for Design A CSWAP:** Below $R = 30\,\mu\mathrm{m}$ ($G = 5$, $P_{\mathrm{dyn}} = 0.14\text{ mW}$, $P_{\mathrm{bus}} = 2.34\text{ mW}$ per litre), the micro-lever collapses to $G = 1$, forcing direct actuation of the mercury septum at $210\text{ ns}$ where non-adiabatic flexure ringing ($E_{\mathrm{nonad}} = 309.9\text{ aJ}$) raises module dynamic power to $30.3\text{ W}$ and $Q_{\mathrm{bus}} = 10^4$ bus loss to $935.5\text{ W}$, capping external-bus efficiency at $1.01\times 10^{14}\text{ ops/J}$ vs. $1.86\times 10^{14}\text{ ops/J}$ at $R = 30\,\mu\mathrm{m}$.
4. **Sub-Landauer ceiling ($E < k_B T \ln 2$):** Holds down to $R \approx 13\text{ mm}$ for bare Hg ($1.123\,k_B T \ln 2$ at $10\text{ mm}$ in 1D, **$0.961\,k_B T \ln 2$ in 3D** below) and $R \approx 65\text{ mm}$ for Design A pentane ($0.921\,k_B T \ln 2$ at $75\text{ mm}$). In this centimetre sub-Landauer regime, fixed $2\text{ W}$ static support caps gross system efficiency at $84\text{--}5.5\times 10^4\text{ ops/J}$.

### 16.3 Direct 3D Staggered-MAC Verification Across Four Decades of Size ($R = 10\text{ mm} \to 10\,\mu\mathrm{m}$)

Six representative points spanning four orders of magnitude in $R$ ($10\text{ mm} \to 10\,\mu\mathrm{m}$) were verified directly in full 3D (`jobs/speed_scaling_3d/run.py` $\to$ `jobs/speed_scaling_3d/speed_scaling_3d_results.json`, `138k` fluid voxels per geometry, zero-drag drift $\le 1.6\times 10^{-16}$, energy closure error $\le 1.6\times 10^{-16}$):

#### Table 16.3 — Direct 3D Verification of Multi-Scale Speed, $Q$, Transfer, and Dissipation

| 3D Run | Radius $R$ | Fluid ($C_w$) | 3D $f_+$ ($\text{Hz}$) | 3D $T_{\mathrm{gate}}$ | 3D Modal Transfer | 3D $Q_{\mathrm{eff}}$ (1D Model) | 3D Fluid $E_{\mathrm{fl}}$ ($k_B T \ln 2$) | 3D Drift / Closure Err |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `bare_R10mm_Hg` | $10\text{ mm}$ | Hg ($1.0$) | $6{,}119.6$ | $163.4\,\mu\mathrm{s}$ | **97.68%** | **$468.7$** ($400.5$) | **0.961** ($2.758\text{ zJ}$) | $0.0$ / $0.0$ |
| `bare_R1mm_Hg` | $1\text{ mm}$ | Hg ($1.0$) | $61{,}196.0$ | $16.34\,\mu\mathrm{s}$ | **94.89%** | **$148.6$** ($126.2$) | $2.986$ ($8.574\text{ zJ}$) | $0.0$ / $1.6\times 10^{-16}$ |
| `bare_R100um_Hg` | $100\,\mu\mathrm{m}$ | Hg ($1.0$) | $611{,}960.1$ | $1.634\,\mu\mathrm{s}$ | **86.45%** | **$46.6$** ($39.5$) | $9.107$ ($26.15\text{ zJ}$) | $1.6\times 10^{-16}$ / $0.0$ |
| `bare_R10um_Hg` | $10\,\mu\mathrm{m}$ | Hg ($1.0$) | $6.120\times 10^6$ | $163.4\text{ ns}$ | **63.83%** | **$14.4$** ($12.1$) | $25.50$ ($73.20\text{ zJ}$) | $0.0$ / $0.0$ |
| `ctrl_R1mm_C5H12` (FSI) | $1\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1.0$) | $38{,}614.6$ | $25.90\,\mu\mathrm{s}$ | **93.60%** | **$113.9$** ($84.0$) | $3.871$ ($11.11\text{ zJ}$) | $1.1\times 10^{-16}$ / $0.0$ |
| `ctrl_R100um_Hg` (FSI) | $100\,\mu\mathrm{m}$ | Hg ($4.0$) | $228{,}760.0$ | $4.371\,\mu\mathrm{s}$ | **75.46%** | **$24.7$** ($18.1$) | $16.19$ ($46.48\text{ zJ}$) | $1.6\times 10^{-16}$ / $0.0$ |

Every 3D run confirms the exact $f_+ \propto R^{-1}$ and $Q_{\mathrm{eff}} \propto R^{1/2}$ scaling laws ($Q_{\mathrm{3D}}$ exceeds the conservative 1D boundary-layer estimate by $17\%\text{--}36\%$ across all six scales, pulling `bare_R10mm_Hg` into the sub-Landauer regime at $0.961\,k_B T \ln 2$ and confirming resonant $Q_{\mathrm{3D}} = 14.4$ at $6.12\text{ MHz}$ for $R = 10\,\mu\mathrm{m}$).

### 16.4 Side-by-Side Comparison with Measured NVIDIA Tesla T4 Benchmarks

Table 16.4 places the re-optimized fluidic array operating points directly beside the measured Tesla T4 engine runs (`bench/README.md` and `fixed_domain_results.json`; T4 gross board power $65.9\text{--}68.6\text{ W}$, P0 idle $31.34\text{ W}$, bare card volume $0.208\text{ L}$, cooling envelope $0.450\text{ L}$):

#### Table 16.4 — Fluidic Acoustic Arrays (Counting All Static Power) vs. Measured NVIDIA Tesla T4 Kernels

| Platform / Operating Point | Power (Gross / Net) | Throughput (Ops/s) | Density (Ops/s/L) | Gross Efficiency (Ops/J) | Net / Intrinsic Efficiency (Ops/J) |
|---|---:|---:|---:|---:|---:|
| **T4 — 3D LBM Fluid Engine (`K=256` exact)** | $67.57\text{ W}$ / $36.23\text{ W}$ | $1.124\times 10^1$ | $2.50\times 10^1$ | $1.663\times 10^{-1}$ | $3.103\times 10^{-1}$ |
| **T4 — 200-Junction Fibonacci (`evals/s`)** | $67.11\text{ W}$ / $34.90\text{ W}$ | $1.081\times 10^{11}$ ($2.329\times 10^8$ steps/s) | $2.40\times 10^{11}$ | $1.610\times 10^9$ | $3.095\times 10^9$ ($6.67\times 10^6$ steps/J) |
| **T4 — Direct A10 Junction Law** | $68.03\text{ W}$ / $36.69\text{ W}$ | $1.531\times 10^{12}$ | $3.40\times 10^{12}$ | $2.250\times 10^{10}$ | $4.173\times 10^{10}$ |
| **T4 — 8-Bit Fibonacci Native Kernel (`steps/s`)** | $65.92\text{ W}$ / $33.71\text{ W}$ | $2.918\times 10^{12}$ | $6.48\times 10^{12}$ | $4.427\times 10^{10}$ | $8.658\times 10^{10}$ |
| **T4 — Native Scalar NAND** | $68.64\text{ W}$ / $37.30\text{ W}$ | $3.325\times 10^{12}$ | $7.39\times 10^{12}$ | $4.845\times 10^{10}$ | $8.917\times 10^{10}$ |
| **T4 — Bit-Sliced 32-Bit Packed NAND** | $68.30\text{ W}$ / $36.96\text{ W}$ | **$1.183\times 10^{14}$** | **$2.628\times 10^{14}$** | **$1.731\times 10^{12}$** | **$3.200\times 10^{12}$** |
| **Fluidic Design A CSWAP ($R = 200\text{ mm}$, sub-Landauer)** | $2.00\text{ W}$ ($20\text{ W}$ bench) | $1.67\times 10^2$ (1 cell) | $3.45\times 10^{-1}$ | $8.36\times 10^1$ ($8.36$ bench) | $5.69\times 10^{20}$ (intrinsic) |
| **Fluidic Bare Hg Swap ($R = 10\text{ mm}$, 3D sub-Landauer)** | $2.00\text{ W}$ ($20\text{ W}$ bench) | $1.09\times 10^5$ ($1\text{ L}$) | $1.09\times 10^5$ | $5.47\times 10^4$ ($5.47\times 10^3$ bench) | $3.10\times 10^{20}$ (intrinsic) |
| **Fluidic Design A CSWAP ($R = 100\,\mu\mathrm{m}$, $1\text{ L}$)** | $2.00\text{ W}$ ($20\text{ W}$ bench) | $2.28\times 10^{12}$ | $2.28\times 10^{12}$ | $1.14\times 10^{12}$ ($1.14\times 10^{11}$ bench) | $9.72\times 10^{18}$ (intrinsic) |
| **Fluidic Bare Hg Swap ($R = 100\,\mu\mathrm{m}$, $1\text{ L}$)** | $2.00\text{ W}$ ($20\text{ W}$ bench) | $1.09\times 10^{13}$ | $1.09\times 10^{13}$ | **$5.46\times 10^{12}$** ($5.46\times 10^{11}$ bench) | $3.28\times 10^{19}$ (intrinsic) |
| **Fluidic Design A CSWAP ($R = 30\,\mu\mathrm{m}$, $1\text{ L}$)** | $2.00\text{ W}$ ($20\text{ W}$ bench) | **$3.73\times 10^{14}$** | **$3.73\times 10^{14}$** | **$1.86\times 10^{14}$** ($1.87\times 10^{13}$ bench) | $2.60\times 10^{18}$ (intrinsic) |
| **Fluidic Bare Hg Swap ($R = 10\,\mu\mathrm{m}$, $1\text{ L}$)** | $2.01\text{ W}$ ($20.0\text{ W}$ bench) | **$1.09\times 10^{17}$** | **$1.09\times 10^{17}$** | **$5.41\times 10^{16}$** ($5.43\times 10^{15}$ bench) | $1.19\times 10^{19}$ (intrinsic) |

Three quantitative conclusions govern the size--speed--power landscape:
1. **Static-overhead wall at centimetre sub-Landauer scales:** At $R = 75\text{--}200\text{ mm}$, intrinsic gate energy sits strictly below $k_B T \ln 2$ ($10^{20}\text{--}10^{21}\text{ ops/J}$ intrinsic), while fixed $2\text{ W}$ peripheral electronics cap gross system efficiency at $84\text{--}215\text{ ops/J}$ ($10^{10}\times$ below T4 bit-sliced NAND) because volumetric throughput density scales as $N_{\mathrm{gates}}/V \cdot f_+ \propto R^{-3} \cdot R^{-1} = R^{-4}$.
2. **Exact Tesla T4 crossover radii ($R^{-4}$ volumetric leverage):** Dense $1\text{ L}$ fluidic arrays overtake T4 direct A10 junction law ($2.25\times 10^{10}\text{ ops/J}$ gross) and native scalar NAND ($4.85\times 10^{10}\text{ ops/J}$) around **$R \approx 300\,\mu\mathrm{m}$** ($6.75\times 10^{10}\text{ ops/J}$ bare Hg, $2.95\times 10^{10}\text{ ops/J}$ Design A CSWAP at $2\text{ W}$ static), and overtake T4 32-bit bit-sliced packed NAND ($1.731\times 10^{12}\text{ ops/J}$ gross, $2.628\times 10^{14}\text{ ops/s/L}$) around **$R \approx 130\,\mu\mathrm{m}$** (bare Hg) and **$R \approx 80\,\mu\mathrm{m}$** (Design A CSWAP at $2\text{ W}$ static; $R \approx 65\,\mu\mathrm{m}$ at $20\text{ W}$ benchtop).
3. **Resonant micrometre ceiling ($R = 10\text{--}30\,\mu\mathrm{m}$):** At $R = 30\,\mu\mathrm{m}$ ($Q = 10.0$), a $1\text{ L}$ Design A controlled-swap array reaches **$3.73\times 10^{14}\text{ ops/s/L}$** ($1.42\times$ T4 bit-sliced volumetric density) and **$1.86\times 10^{14}\text{ ops/J}$** ($107\times$ T4 bit-sliced gross efficiency, even with $2\text{ W}$ static support and $Q_{\mathrm{bus}} = 10^4$ external clock bus). At $R = 10\,\mu\mathrm{m}$ ($Q_{\mathrm{3D}} = 14.4$, $6.12\text{ MHz}$/gate), a $1\text{ L}$ bare mercury swap array reaches **$1.09\times 10^{17}\text{ ops/s/L}$** ($415\times$ T4 bit-sliced density) and **$5.41\times 10^{16}\text{ ops/J}$** ($3.1\times 10^4\times$ T4 bit-sliced gross efficiency), before viscous boundary-layer overdamping ($Q < 10$) terminates resonant operation at $R \le 3\,\mu\mathrm{m}$.

### 16.5 Exact-Answer Regenerated Controlled Swaps Across Size Beside the Tesla T4

All Tesla T4 rows in Table 16.4 count exact digital answers. Unregenerated micrometre fluid gates lose $25\%\text{--}52\%$ of their modal energy per swap ($75.5\%$ 3D transfer at $100\,\mu\mathrm{m}$, $48\%$ at $10\text{--}30\,\mu\mathrm{m}$), and bare swaps carry no control. To place fluidic controlled swaps on the same exact-answer footing as the Tesla T4, `sim/speed_scaling_regenerated_exact.py` (`data/speed_scaling_regenerated_exact.json`) evaluates every scale $R = 200\text{ mm} \to 1\,\mu\mathrm{m}$ for the **Design A controlled swap paired with the Section 15 $2\omega_0$ pre-buckled silicon flexure regenerator** across $500$ stochastic $300\text{ K}$ Langevin trajectories over $15$ stages, requiring:
1. Mathieu threshold $h_{\mathrm{th}} = 2 / Q_{\mathrm{eff}} + \epsilon_{\mathrm{leak}}/\pi$ comfortably below the $60\%$ elastic wall-patch modulation ceiling,
2. Single-beat unregenerated transfer $\eta_{\mathrm{gate}} \ge 50\%$ so mid-swap SNR remains above $7\,\sigma_{\mathrm{th}}$ without excessive differential symmetric/antisymmetric swap crosstalk,
3. Depth-$15$ cascade fidelity $\ge 95\%$, $S_3$ minimum restored fidelity $\ge 95\%$, and zero thermal phase flips ($\mathrm{BER} = 0.000$ across $7{,}500$ Monte Carlo gate-stages).

#### Table 16.5 — Per-Gate Transfer, Required $2\omega_0$ Regeneration, Phase Error, and Depth-15 / $S_3$ Fidelity of Design A Controlled Swaps Across Size ($300\text{ K}$)

| Radius $R$ | Opt. Fluid ($C_w$, $G$) | $Q_{\mathrm{eff}}$ (3D) | Unreg. Transfer $\eta_{\mathrm{gate}}$ (3D) | Mathieu $h_{\mathrm{th}}$ / Pump $h_p$ | Pump Rev. Energy / Mech Loss ($Q_m=10^8$) | Regen. CSWAP $E_{\mathrm{tot}}$ ($k_B T \ln 2$) | Steady RMS Phase Err | Depth-15 Cascade Fid. | $S_3$ Min Restored ($\mathrm{BER}$) | Holds $\ge 95\%$ $S_3$ Exact? |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| $200\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1$, $1200$) | $1{,}096.5$ | $99.3\%$ | $0.3\%$ / $8.0\%$ | $0.027\text{ fJ}$ / $0.0033\text{ zJ}$ | **0.614** | $3.8^\circ$ | $99.3\%$ | **$98.3\%$** ($0$) | **YES** |
| $75\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1$, $1077$) | $736.8$ | $99.0\%$ | $0.3\%$ / $8.0\%$ | $0.010\text{ fJ}$ / $0.0013\text{ zJ}$ | **0.922** | $4.0^\circ$ | $98.2\%$ | **$98.1\%$** ($0$) | **YES** |
| $25\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1$, $504$) | $424.9$ | $98.3\%$ | $0.5\%$ / $8.0\%$ | $0.004\text{ fJ}$ / $0.0005\text{ zJ}$ | $1.585$ | $3.8^\circ$ | $97.7\%$ | **$97.7\%$** ($0$) | **YES** |
| $10\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1$, $263$) | $268.3$ | $97.3\%$ | $0.8\%$ / $8.0\%$ | $0.006\text{ fJ}$ / $0.0007\text{ zJ}$ | $2.496$ | $3.9^\circ$ | $98.3\%$ | **$97.7\%$** ($0$) | **YES** |
| $3\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1$, $110$) | $146.4$ | $95.1\%$ | $1.4\%$ / $8.0\%$ | $0.010\text{ fJ}$ / $0.0012\text{ zJ}$ | $4.547$ | $4.1^\circ$ | $98.8\%$ | **$98.8\%$** ($0$) | **YES** |
| $1\text{ mm}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1$, $46$) | $84.0$ ($113.9$) | $91.7\%$ ($93.6\%$) | $2.5\%$ / $8.6\%$ | $0.017\text{ fJ}$ / $0.0021\text{ zJ}$ | $8.037$ | $4.2^\circ$ | $98.3\%$ | **$97.1\%$** ($0$) | **YES** |
| $300\,\mu\mathrm{m}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($1$, $22$) | $45.5$ | $85.2\%$ | $4.5\%$ / $15.7\%$ | $0.013\text{ fJ}$ / $0.0016\text{ zJ}$ | $16.50$ | $4.1^\circ$ | $99.4\%$ | **$96.7\%$** ($0$) | **YES** |
| **$100\,\mu\mathrm{m}$** | **Hg ($4$, $16$)** | **$18.1$ ($24.7$)** | **$67.1\%$ ($75.5\%$)** | **$11.1\%$ / $39.0\%$** | **$0.009\text{ fJ}$ / $0.0012\text{ zJ}$** | **$35.81$** | **$4.0^\circ$** | **$98.0\%$** | **$98.0\%$ ($0$)** | **YES (smallest valid)** |
| $30\,\mu\mathrm{m}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($4$, $5$) | $10.0$ | $48.3\%$ | $20.0\%$ / $60.0\%$ | $0.001\text{ fJ}$ / $0.0001\text{ zJ}$ | $133.9$ | $4.0^\circ$ | $100.0\%$ | — (beat $<50\%$) | **NO** ($\eta_{\mathrm{gate}} < 50\%$, ceiling) |
| $10\,\mu\mathrm{m}$ | Hg ($2$, $1$) | $10.0$ | $47.9\%$ | $20.0\%$ / $60.0\%$ | $0.443\text{ fJ}$ / $0.056\text{ zJ}$ | $1.08\times 10^5$ | $4.0^\circ$ | $97.8\%$ | — (beat $<50\%$) | **NO** ($\eta_{\mathrm{gate}} < 50\%$, $G=1$) |
| $3\,\mu\mathrm{m}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($4$, $1$) | $1.3$ | $1.6\%$ | $157.7\%$ / N/A | N/A | N/A | $90^\circ$ | $0.0\%$ | $0.0\%$ ($0.50$) | **NO** ($h_{\mathrm{th}} > 100\%$) |
| $1\,\mu\mathrm{m}$ | $\mathrm{C}_5\mathrm{H}_{12}$ ($4$, $1$) | $0.5$ | $0.0\%$ | $414.3\%$ / N/A | N/A | N/A | $90^\circ$ | $0.0\%$ | $0.0\%$ ($0.50$) | **NO** ($h_{\mathrm{th}} > 100\%$) |

Requiring exact-answer controlled swaps eliminates bare swaps entirely and pushes the smallest valid cell radius up from $10\text{--}30\,\mu\mathrm{m}$ to **$R = 100\,\mu\mathrm{m}$** ($Q_{\mathrm{1D}} = 18.1$, $Q_{\mathrm{3D}} = 24.7$, $\eta_{\mathrm{gate}} = 67.1\%$ 1D / $75.5\%$ 3D, $h_p = 39.0\%$). At $R = 30\,\mu\mathrm{m}$ and $10\,\mu\mathrm{m}$, single-beat unregenerated transfer falls below $50\%$ ($48.3\%$ and $47.9\%$) while the required parametric modulation hits the $60\%$ elastic wall ceiling; at $R \le 3\,\mu\mathrm{m}$, the Mathieu threshold $h_{\mathrm{th}} = 2/Q_{\mathrm{eff}} \ge 158\%$ exceeds $100\%$ and parametric regeneration is physically impossible.

#### Table 16.6 — Exact-Answer Comparison: Regenerated Fluidic Controlled Swaps ($\ge 95\%$ Through $S_3$, Bare Swaps Omitted) vs. Measured NVIDIA Tesla T4

| Exact-Answer System / Operating Point | Gross Power ($1\text{ L}$ / Board) | Throughput (Ops/s) | Density (Ops/s/L) | Gross Efficiency (Ops/J) | Ratio vs. T4 Bit-Sliced Gross (Ops/J / Density) |
|---|---:|---:|---:|---:|---:|
| **T4 — 3D LBM Fluid Engine (`K=256` exact)** | $67.57\text{ W}$ | $1.124\times 10^1$ | $2.50\times 10^1$ | $1.663\times 10^{-1}$ | $9.6\times 10^{-14}\times$ / $9.5\times 10^{-14}\times$ |
| **T4 — 200-Junction Fibonacci (`evals/s`)** | $67.11\text{ W}$ | $1.081\times 10^{11}$ | $2.40\times 10^{11}$ | $1.610\times 10^9$ | $9.3\times 10^{-4}\times$ / $9.1\times 10^{-4}\times$ |
| **T4 — Direct A10 Junction Law** | $68.03\text{ W}$ | $1.531\times 10^{12}$ | $3.40\times 10^{12}$ | $2.250\times 10^{10}$ | $0.013\times$ / $0.013\times$ |
| **T4 — 8-Bit Fibonacci Native (`steps/s`)** | $65.92\text{ W}$ | $2.918\times 10^{12}$ | $6.48\times 10^{12}$ | $4.427\times 10^{10}$ | $0.026\times$ / $0.025\times$ |
| **T4 — Native Scalar NAND** | $68.64\text{ W}$ | $3.325\times 10^{12}$ | $7.39\times 10^{12}$ | $4.845\times 10^{10}$ | $0.028\times$ / $0.028\times$ |
| **T4 — Bit-Sliced 32-Bit Packed NAND** | $68.30\text{ W}$ | **$1.183\times 10^{14}$** | **$2.628\times 10^{14}$** | **$1.731\times 10^{12}$** | **$1.00\times$ / $1.00\times$** |
| **Regen. CSWAP ($R = 200\text{ mm}$, $0.614\,k_B T \ln 2$)** | $2.00\text{ W}$ ($20\text{ W}$) | $1.67\times 10^2$ (1 cell) | $3.45\times 10^{-1}$ | $8.36\times 10^1$ ($8.36$) | $4.8\times 10^{-11}\times$ / $1.3\times 10^{-15}\times$ |
| **Regen. CSWAP ($R = 75\text{ mm}$, $0.922\,k_B T \ln 2$)** | $2.00\text{ W}$ ($20\text{ W}$) | $4.30\times 10^2$ (1 cell) | $1.52\times 10^1$ | $2.15\times 10^2$ ($21.5$) | $1.2\times 10^{-10}\times$ / $5.8\times 10^{-14}\times$ |
| **Regen. CSWAP ($R = 1\text{ mm}$, $8.04\,k_B T \ln 2$)** | $2.00\text{ W}$ ($20\text{ W}$) | $4.79\times 10^8$ ($1\text{ L}$) | $4.79\times 10^8$ | $2.40\times 10^8$ ($2.40\times 10^7$) | $1.4\times 10^{-4}\times$ / $1.8\times 10^{-6}\times$ |
| **Regen. CSWAP ($R = 300\,\mu\mathrm{m}$, $16.5\,k_B T \ln 2$)** | $2.00\text{ W}$ ($20\text{ W}$) | $5.90\times 10^{10}$ ($1\text{ L}$) | $5.90\times 10^{10}$ | $2.95\times 10^{10}$ ($2.95\times 10^9$) | $0.017\times$ / $2.2\times 10^{-4}\times$ |
| **Regen. CSWAP ($R = 100\,\mu\mathrm{m}$, $35.8\,k_B T \ln 2$)** | $2.00\text{ W}$ ($20\text{ W}$) | **$2.28\times 10^{12}$** ($1\text{ L}$) | **$2.28\times 10^{12}$** | **$1.14\times 10^{12}$** ($1.14\times 10^{11}$) | **$0.66\times$ / $0.0087\times$** |

Restricting the comparison strictly to **exact-answer ($\ge 95\%$ through $S_3$) regenerated controlled swaps** reverses the unregenerated micrometre headline: the deepest valid $1\text{ L}$ regenerated controlled-swap array ($R = 100\,\mu\mathrm{m}$, Hg, $Q_{\mathrm{3D}} = 24.7$, $P_{\mathrm{dyn}} = 0.23\,\mu\mathrm{W}$, $P_{\mathrm{bus}} = 73\,\mu\mathrm{W}$, $2.00\text{ W}$ gross) delivers **$2.28\times 10^{12}\text{ ops/s/L}$** and **$1.14\times 10^{12}\text{ ops/J}$** ($1.14\times 10^{11}\text{ ops/J}$ at $20\text{ W}$ benchtop). At $2\text{ W}$ integrated static power, this exceeds the Tesla T4 direct A10 junction law ($2.25\times 10^{10}\text{ ops/J}$) by **$51\times$** and native scalar NAND ($4.85\times 10^{10}\text{ ops/J}$) by **$24\times$**, while remaining **$1.52\times$ below** T4 32-bit bit-sliced packed NAND in gross energy efficiency ($1.731\times 10^{12}\text{ ops/J}$) and **$115\times$ below** T4 bit-sliced NAND in volumetric throughput density ($2.628\times 10^{14}\text{ ops/s/L}$).

---

## 17. Frequency-Division Multiplexed Acoustic Channels in Sealed Vessels, the Theorem A9 Ring of 12, and Optical Photoelastic Readout

Every sealed liquid vessel supports a discrete ladder of orthogonal acoustic standing modes, and the Theorem A9 ring of twelve Helmholtz chambers supports seven distinct eigenfrequency levels ($12$ orthogonal modes per ring). Treating each mode frequency $f_n$ as an independent data carrier amortizes the controlled-swap flexure overhead across $N_{\mathrm{ch}}$ simultaneous bits in one vessel (`sim/frequency_channels_wdm.py` $\to$ `data/frequency_channels_wdm_300k.json`, verified in full 3D FSI via `jobs/freq_channels_3d/run.py` $\to$ `jobs/freq_channels_3d/freq_channels_3d_results.json`).

### 17.1 Exact Multi-Channel $3:2$ Swap Condition via Uniform Shared Compliant Septum

A single lumped inductive coupling neck between two cavities shifts antisymmetric mode frequencies as $\omega_{n,-}^2 = \omega_n^2 + \Omega_c^2$, shrinking the ratio $\omega_{n,-}/\omega_{n,+}$ toward unity as $n$ increases and breaking the $3:2$ beat condition on higher channels. Replacing the lumped neck with a **uniform shared compliant septum wall** of compliance share $c_s / c_{\mathrm{eff}} = 5/8$ between two identical sealed vessels produces a strictly dispersionless speed split across every mode:
- **Symmetric mode ($p_A = +p_B$):** zero pressure difference across the shared septum leaves effective wave speed $c_+ = c_0 / \sqrt{C_w}$ unchanged, giving $f_{n,+} = n\,c_+ / (2 L)$.
- **Antisymmetric mode ($p_A = -p_B$):** the shared wall adds compliance $+2 c_s$ uniformly along the cavity, lowering the antisymmetric wave speed identically on every harmonic to:
  $$c_- = \frac{c_+}{\sqrt{1 + 2 c_s / c_{\mathrm{eff}}}} = \frac{c_+}{\sqrt{1 + 5/4}} = \frac{2}{3}\,c_+ \implies \frac{f_{n,+}}{f_{n,-}} = \frac{3}{2} \quad \forall\, n = 1, 2, 3, \dots$$

At the single shared gate period $T_{\mathrm{gate}} = 3 / (2 f_{1,+}) = 1 / f_{1,-}$, every **odd longitudinal harmonic** ($n = 1, 3, 5, \dots, 2 N_{\mathrm{ch}} - 1$ below $0.85\,f_\perp$, with first transverse cutoff $f_\perp = 1.841\,c_0 / (2\pi a)$) accumulates beat phase $\Delta\phi_n = 2\pi (f_{n,+} - f_{n,-}) T_{\mathrm{gate}} = n\pi \equiv \pi \pmod{2\pi}$ and **swaps simultaneously in one beat**, while spatial orthogonality $\int_0^L \cos(n\pi x/L)\cos(m\pi x/L)\,dx = 0$ eliminates linear inter-channel crosstalk. Locking the narrow shared septum strip ($w_s = 2.5\text{ mm}$, $16$ distributed monolithic Si levers along $L$) with stiffness contrast $\alpha = 20\text{--}60$ switches all $N_{\mathrm{ch}}$ channels together with one flexure clock and one control bit.

#### Table 17.1 — Multi-Channel Sealed Dual-Rail Waveguide Controlled Swap ($300\text{ K}$, $E_0 = 50\,k_B T$/Channel, $C_w = 4.0$, $Q_m = 10^8$)

| Waveguide Vessel | Channels $N_{\mathrm{ch}}$ (Odd Modes) | $f_{1,+}$ / $T_{\mathrm{gate}}$ | Mean Fluid $E_{\mathrm{fl}}$ ($\text{zJ}$/bit) | Amortized Switch $E_{\mathrm{sw}}/N_{\mathrm{ch}}$ ($\text{zJ}$/bit) | Total $E_{\mathrm{tot}}$ / Bit ($k_B T \ln 2$) | Min Channel Transfer | Bits / J / Vessel | 1% Fab Ripple Crosstalk ($n=1,3$ / $7,9$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Water ($L=1.2\text{ m}, a=55\text{ mm}, \alpha=20$)** | $5$ ($1\dots 9$) | $311.9\text{ Hz}$ / $4.81\text{ ms}$ | $2.072$ | $0.810$ | $1.004$ | $98.59\%$ | $3.47\times 10^{20}$ | $-63.1\text{ dB}$ / $-41.3\text{ dB}$ |
| **Water ($L=1.6\text{ m}, a=65\text{ mm}, \alpha=20$)** | **$3$** ($1, 3, 5$) | $233.9\text{ Hz}$ / $6.41\text{ ms}$ | $1.580$ | $1.020$ | **0.905** | $98.97\%$ | **$3.85\times 10^{20}$** | $-63.1\text{ dB}$ / — |
| **Water ($L=1.6\text{ m}, a=65\text{ mm}, \alpha=20$)** | **$5$** ($1\dots 9$) | $233.9\text{ Hz}$ / $6.41\text{ ms}$ | $2.024$ | $0.612$ | **0.918** | $98.62\%$ | **$3.79\times 10^{20}$** | $-63.1\text{ dB}$ / $-41.3\text{ dB}$ |
| **Water ($L=1.6\text{ m}, a=65\text{ mm}, \alpha=20$)** | **$7$** ($1\dots 13$) | $233.9\text{ Hz}$ / $6.41\text{ ms}$ | $2.388$ | $0.437$ | **0.984** | $98.34\%$ | **$3.54\times 10^{20}$** | $-63.1\text{ dB}$ / $-41.3\text{ dB}$ |
| **n-Pentane ($L=1.2\text{ m}, a=55\text{ mm}, \alpha=20$)** | **$3$** ($1, 3, 5$) | $209.4\text{ Hz}$ / $7.16\text{ ms}$ | $1.459$ | $0.425$ | **0.656** | $99.05\%$ | **$5.31\times 10^{20}$** | $-63.1\text{ dB}$ / — |
| **n-Pentane ($L=1.2\text{ m}, a=55\text{ mm}, \alpha=20$)** | **$5$** ($1\dots 9$) | $209.4\text{ Hz}$ / $7.16\text{ ms}$ | $1.870$ | $0.255$ | **0.740** | $98.72\%$ | **$4.71\times 10^{20}$** | $-63.1\text{ dB}$ / $-41.3\text{ dB}$ |
| **n-Pentane ($L=1.2\text{ m}, a=55\text{ mm}, \alpha=20$)** | **$7$** ($1\dots 13$) | $209.4\text{ Hz}$ / $7.16\text{ ms}$ | $2.206$ | $0.182$ | **0.832** | $98.47\%$ | **$4.19\times 10^{20}$** | $-63.1\text{ dB}$ / $-41.3\text{ dB}$ |
| **n-Pentane ($L=1.6\text{ m}, a=65\text{ mm}, \alpha=60$)** | **$5$** ($1\dots 9$) | $157.0\text{ Hz}$ / $9.55\text{ ms}$ | $1.825$ | $0.651$ | **0.862** | $98.75\%$ | **$4.04\times 10^{20}$** | $-63.1\text{ dB}$ / $-41.3\text{ dB}$ |

In pure water ($L = 1.6\text{ m}, a = 65\text{ mm}$), sharing one flexure lock across **$N_{\mathrm{ch}} = 3\text{--}7$ simultaneous channels** pulls total controlled-swap dissipation strictly below Landauer (**$0.905\text{--}0.984\,k_B T \ln 2$/bit**, **$3.54\text{--}3.85\times 10^{20}\text{ bits/J/vessel}$**); in n-pentane ($L = 1.2\text{ m}, a = 55\text{ mm}$), **$3\text{--}7$ simultaneous channels** operate at **$0.656\text{--}0.832\,k_B T \ln 2$/bit** (**$4.19\text{--}5.31\times 10^{20}\text{ bits/J/vessel}$**). Because the shared gate time $T_{\mathrm{gate}} = 1 / f_{1,-}$ spans $n$ antisymmetric cycles on mode $n$ while Stokes boundary-layer $Q_n$ rises as $\sqrt{n}$, fluid dissipation grows gently as $\sqrt{n}$, setting an interior energy optimum at $N_{\mathrm{ch}} = 3\text{--}7$ channels per vessel.

### 17.2 Theorem A9 Ring-of-12 Dual-Ring: Seven Frequency Levels and Twelve Orthogonal Modes

Coupling two identical Theorem A9 rings of twelve Helmholtz chambers ($C_{12}$ Laplacian eigenvalues $\lambda_m = 2(1 - \cos(2\pi m / 12))$, $m = 0, 1, 2, 3, 4, 5, 6$, degeneracies $1, 2, 2, 2, 2, 2, 1$) node-by-node via $12$ identical shared compliant septa ($c_s / c_0 = 5/8$) preserves circulant symmetry so all $12$ modes across the $7$ levels are mutually orthogonal. On the bare ring ($\omega_0 = 0$), level $m = 6$ ($\lambda_6 = 4$) sits at exactly twice level $m = 2$ ($\lambda_2 = 1$), creating a $2:1$ harmonic clash $f_6 = 2 f_2$. Adding a uniform ground-referenced compliance floor $\omega_0^2 = 0.55\,\Omega_r^2$ activates $m = 0$ and separates all $2:1$ harmonic combinations by $\ge 4.0\%$, while exact $24 \times 24$ generalized eigendecomposition confirms $f_{m,+} / f_{m,-} = \mathbf{1.50000}$ on **all seven levels simultaneously**:

#### Table 17.2 — Theorem A9 Coupled Dual-Ring of 12 in Pure Water ($R_{\mathrm{node}} = 80\text{ mm}$, $25.7\text{ L}$/Ring) and n-Pentane ($R_{\mathrm{node}} = 100\text{ mm}$, $50.3\text{ L}$/Ring)

| Level $m$ (Deg.) | Water $f_{m,+}$ / $f_{m,-}$ ($\text{Hz}$) | Water $Q_m$ | Water 1-Cyc Regen ($k_B T \ln 2$) | Water 3:2 Swap Fluid ($k_B T \ln 2$) | Pentane $f_{m,+}$ / $f_{m,-}$ ($\text{Hz}$) | Pentane $Q_m$ | Pentane 1-Cyc Regen ($k_B T \ln 2$) | Pentane 3:2 Swap Fluid ($k_B T \ln 2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **$m = 0$ ($1$)** | $472.3$ / $314.9$ ($3:2$) | $626.7$ | $0.723$ | $0.904$ | $253.7$ / $169.1$ ($3:2$) | $877.8$ | $0.516$ | $0.645$ |
| **$m = 1$ ($2$)** | $576.0$ / $384.0$ ($3:2$) | $692.0$ | $0.655$ | $0.819$ | $309.4$ / $206.2$ ($3:2$) | $969.4$ | $0.468$ | $0.584$ |
| **$m = 2$ ($2$)** | $792.9$ / $528.6$ ($3:2$) | $811.9$ | $0.558$ | $0.698$ | $425.9$ / $283.9$ ($3:2$) | $1{,}137.4$ | $0.398$ | $0.498$ |
| **$m = 3$ ($2$)** | $1{,}017.0$ / $678.0$ ($3:2$) | $919.5$ | $0.493$ | $0.616$ | $546.2$ / $364.1$ ($3:2$) | $1{,}288.1$ | $0.352$ | $0.440$ |
| **$m = 4$ ($2$)** | $1{,}200.0$ / $800.0$ ($3:2$) | $998.8$ | $0.454$ | $0.567$ | $644.5$ / $429.7$ ($3:2$) | $1{,}399.2$ | $0.324$ | $0.405$ |
| **$m = 5$ ($2$)** | $1{,}317.9$ / $878.6$ ($3:2$) | $1{,}046.8$ | $0.433$ | $0.541$ | $707.8$ / $471.9$ ($3:2$) | $1{,}466.3$ | $0.309$ | $0.386$ |
| **$m = 6$ ($1$)** | $1{,}358.5$ / $905.7$ ($3:2$) | $1{,}062.8$ | $0.426$ | $0.533$ | $729.6$ / $486.4$ ($3:2$) | $1{,}488.8$ | $0.304$ | $0.381$ |
| **Ring Mean ($12$ modes)** | **$7$ levels, $12$ channels** | — | **$0.535$** ($6.51\times 10^{20}\text{ b/J}$) | *Superseded by §18.0* ($0.710$ single-opening amort.) | **$7$ levels, $12$ channels** | — | **$0.382$** ($9.13\times 10^{20}\text{ b/J}$) | *Superseded by §18.0* ($0.496$ single-opening amort.) |

> **Correction (superseded by Section 18.0):** The single-opening amortized controlled-swap totals of $0.710\,k_B T \ln 2$/bit ($4.90\times 10^{20}\text{ bits/J}$, water) and $0.496\,k_B T \ln 2$/bit ($7.02\times 10^{20}\text{ bits/J}$, n-pentane) in Table 17.2 divide one $12$-node septum opening across all $12$ modes, while the seven bare-ring frequencies $f_{m,-}$ stand in incommensurate ratios $[1.000, 1.220, 1.679, 2.153, 2.541, 2.790, 2.876]$. Section 18.0 replaces those totals with the exact one-level-at-a-time totals ($0.954\,k_B T \ln 2$/bit water, $0.603\,k_B T \ln 2$/bit n-pentane) and constructs the commensurate dual ring with $f_{m,-} = (2m+1) f_{0,-}$. Under simultaneous multi-tone $2\omega_m$ parametric phase regeneration (where every active channel holds constant amplitude $A_m^2 = 1.000$ in phase $\{0, \pi\}$, making static cross-phase modulation data-independent), inter-channel crosstalk stays at **$-49.2\text{ dB}$** ($1\%$ node fabrication ripple) and **$-30.7\text{ dB}$** ($1.67^\circ$ thermal XPM phase jitter in water; **$-32.2\text{ dB}$** / $1.41^\circ$ in n-pentane).

### 17.3 Direct 3D Staggered-MAC FSI Verification of a 5-Channel Simultaneous Controlled Swap in Water

To verify multi-channel frequency multiplexing directly in full 3D acoustics and fluid-structure interaction, `jobs/freq_channels_3d/run.py` (`jobs/freq_channels_3d/freq_channels_3d_results.json`) simulates two sealed parallel $L = 1{,}200\text{ mm}$, $a_{\mathrm{eq}} = 55\text{ mm}$ ($C_w = 4.0$) water waveguides coupled by a dynamic shared compliant septum ($c_s / c_{\mathrm{eff}} = 5/8$, $\alpha = 60$, $t_{\mathrm{ramp}} = 16\,\mu\mathrm{s}$, `24,000` fluid voxels, $8\times$ symplectic septum sub-stepping, zero-drag energy closure $5.5\times 10^{-6}$ symmetric / $2.8\times 10^{-5}$ antisymmetric):

#### Table 17.3 — Direct 3D Verification of 5 Simultaneous Odd Water Channels (`n = 1, 3, 5, 7, 9`, Parallel Word Swap `10110` $\leftrightarrow$ `01001` in One Gate Beat $T_{\mathrm{gate}} = 4.8248\text{ ms}$)

| Channel $n$ | 3D $f_{n,+}$ / $f_{n,-}$ ($\text{Hz}$) | 3D Ratio $f_+/f_-$ | 3D OPEN Transfer (Wrong-Rail) | 3D LOCK Return (Isolation) | 3D Fluid $E_{\mathrm{fl}}$ ($\text{zJ}$ / $k_B T \ln 2$) | 3D Uniform Crosstalk | Parallel 5-Bit Swap (`A=10110, B=01001`) Output `(A, B)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **$n = 1$** | $311.867$ / $207.907$ | **1.50003** | **99.62%** ($0.00\%$) | $99.29\%$ ($99.76\%$) | $0.708$ (**0.247**) | $1.2\times 10^{-30}$ | `(0.00%, 99.62%)` (ideal `0, 1`) |
| **$n = 3$** | $935.388$ / $623.489$ | **1.50025** | **100.19%** ($0.03\%$) | $97.11\%$ ($97.89\%$) | $1.229$ (**0.428**) | $2.4\times 10^{-31}$ | `(100.19%, 0.03%)` (ideal `1, 0`) |
| **$n = 5$** | $1{,}558.283$ / $1{,}038.371$ | **1.50070** | **99.63%** ($0.11\%$) | $93.30\%$ ($94.22\%$) | $1.590$ (**0.554**) | $2.2\times 10^{-31}$ | `(0.11%, 99.63%)` (ideal `0, 1`) |
| **$n = 7$** | $2{,}180.140$ / $1{,}452.090$ | **1.50138** | **94.07%** ($0.41\%$) | $87.95\%$ ($88.91\%$) | $1.887$ (**0.657**) | $6.6\times 10^{-31}$ | `(0.41%, 94.07%)` (ideal `0, 1`) |
| **$n = 9$** | $2{,}800.530$ / $1{,}864.185$ | **1.50228** | **80.87%** ($1.74\%$) | $81.28\%$ ($82.18\%$) | $2.147$ (**0.748**) | $2.5\times 10^{-31}$ | `(80.87%, 1.74%)` (ideal `1, 0`) |
| **5-Bit Parallel Mean** | — | **$1.5000\text{--}1.5023$** | **$94.88\%$** ($0.46\%$ wrg) | **$91.79\%$** ($92.59\%$ iso) | **$1.512$ ($0.527$/bit)** | **$\le 3.7\times 10^{-30}$** (`-31.0 dB` @ 1% rip.) | **5/5 bits swapped simultaneously in 3D** |

All five odd water channels hold $f_{n,+}/f_{n,-} = 1.50003\text{--}1.50228$ simultaneously in 3D and execute a parallel 5-bit swap (`10110` $\leftrightarrow$ `01001`) in one gate period ($T_{\mathrm{gate}} = 4.8248\text{ ms}$) at **$1.512\text{ zJ/bit} = 0.527\,k_B T \ln 2$/bit** mean 3D fluid dissipation. Channels $n = 1, 3, 5$ achieve $99.62\%\text{--}100.19\%$ transfer with $\le 0.11\%$ wrong-rail leakage; locked leakage across $n = 1 \dots 9$ follows the exact scaling $\sin^2(n \cdot 15\pi / (16\alpha))$ ($0.24\%, 2.11\%, 5.78\%, 11.09\%, 17.82\%$ at $\alpha = 60$, suppressed $16\times$ by raising $\alpha = 240$). Inter-channel crosstalk in the full $5 \times 5$ 3D matrix is machine zero ($\le 3.7\times 10^{-30}$) for a uniform septum and **$0.0801\%$ ($-31.0\text{ dB}$)** worst-case under a $1\%$ RMS random spatial stiffness ripple along the $1.2\text{ m}$ septum.

### 17.4 Optical Photoelastic Readout at the $50\,k_B T$ Signal Level (Wavelength as a Second Carrier)

An acoustic pressure oscillation $p_0 = \sqrt{E_0 K_{\mathrm{fl}} / (C_w V)}$ modulates the liquid refractive index via the adiabatic piezo-optic coefficient $(\partial n / \partial P)_S$ ($1.46\times 10^{-10}\text{ Pa}^{-1}$ in water, $6.33\times 10^{-10}\text{ Pa}^{-1}$ in n-pentane), imprinting optical phase modulation $\Delta\phi_1 = (2\pi / \lambda)\,L_{\mathrm{opt}}\,\Delta n$ onto a probe beam at $\lambda = 532\text{ nm}$ (water absorption minimum $\alpha_{\mathrm{opt}} = 0.045\text{ m}^{-1}$). Placing optical mirrors around the liquid cell enhances the phase shift by $2\mathcal{F}/\pi$ up to the liquid-absorption-limited finesse $\mathcal{F}_{\max} = \pi / (\alpha_{\mathrm{opt}} L_{\mathrm{opt}} + 10^{-5})$, while using optical wavelength $\lambda_k$ as a second carrier multiplexes $M_\lambda \sim 100$ optical wavelengths (100 GHz spacing over 10 THz) $\times N_{\mathrm{ch}}$ acoustic heterodyne sidebands ($\nu_k \pm f_n$) down a single readout fibre:

#### Table 17.4 — Shot-Noise-Limited Optical Photoelastic Readout Sensitivity at $E_0 = 50\,k_B T$ ($\lambda = 532\text{ nm}$, $\mathrm{SNR}_{\mathrm{opt}} = 10$)

| Sealed Vessel | $p_0$ at $50\,k_B T$ | Index Shift $\Delta n$ | Single-Pass $\Delta\phi_1$ ($\text{rad}$) | Design Finesse $\mathcal{F}$ ($\mathcal{F}_{\max}$) | Cavity $\Delta\phi_{\mathrm{FP}}$ ($\text{rad}$) | Photons $N_{\mathrm{ph}}$ ($\mathrm{SNR}=10$) | Optical Energy ($k_B T \ln 2$) | Liquid Heating $\Delta T$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Water WDM Pipe ($L=0.6\text{ m}, a=45\text{ mm}$)** | $3.48\times 10^{-4}\text{ Pa}$ | $5.08\times 10^{-14}$ | $3.60\times 10^{-7}$ | $58$ ($116$) | $1.33\times 10^{-5}$ | $1.41\times 10^{11}$ | $52.5\text{ pJ}$ ($1.83\times 10^{13}$) | $1.6\times 10^{-12}\text{ K}$ |
| **n-Pentane A-120 ($R=300\text{ mm}, C_w=2$)** | $2.40\times 10^{-5}\text{ Pa}$ | $1.52\times 10^{-14}$ | $1.07\times 10^{-7}$ | $174$ ($349$) | $1.19\times 10^{-5}$ | $1.76\times 10^{11}$ | $65.6\text{ pJ}$ ($2.28\times 10^{13}$) | $2.0\times 10^{-13}\text{ K}$ |
| **Water Micro-Cell ($R=100\,\mu\mathrm{m}, L_{\mathrm{opt}}=200\,\mu\mathrm{m}$)** | **$10.5\text{ Pa}$** | **$1.53\times 10^{-9}$** | **$3.62\times 10^{-6}$** | **$30{,}000$** ($165{,}347$) | **$6.92\times 10^{-2}$** | **$5{,}220$** | **$1.95\text{ fJ}$ ($6.78\times 10^5$)** | **$9.6\times 10^{-12}\text{ K}$** |

Two sharp scaling laws govern photoelastic optical readout at $50\,k_B T$:
1. **Centimetre sub-Landauer vessels ($p_0 \sim 10^{-5}\text{--}10^{-4}\text{ Pa}$):** Water absorption over $0.6\text{ m}$ caps optical finesse at $\mathcal{F} \le 116$, keeping cavity phase shift at $\Delta\phi_{\mathrm{FP}} \approx 1.3\times 10^{-5}\text{ rad}$ and requiring $N_{\mathrm{ph}} \approx 1.4\times 10^{11}$ probe photons ($52.5\text{ pJ}$, $\Delta T = 1.6\text{ pK}$) per $\mathrm{SNR} = 10$ readout.
2. **Micrometre cells ($R = 100\,\mu\mathrm{m}$, $p_0 = 10.5\text{ Pa}$):** Confining $50\,k_B T$ into $4.2\text{ nL}$ boosts $\Delta n$ by $3\times 10^4\times$ to $1.53\times 10^{-9}$ while cutting single-pass optical absorption to $9\times 10^{-6}$, enabling $\mathcal{F} = 30{,}000$, $\Delta\phi_{\mathrm{FP}} = 0.0692\text{ rad}$, and $\mathrm{SNR} = 10$ readout with only **$5{,}220$ photons ($1.95\text{ fJ}$, $\Delta T = 9.6\text{ pK}$)** — a non-invasive, wavelength-multiplexed boundary I/O channel ($M_\lambda \times N_{\mathrm{ch}} \sim 500\text{--}1{,}200$ simultaneous channels per fibre), amortized over deep sub-Landauer acoustic computation at the array edge.

---

## 18. Commensurate Ring Timing, Exact 3:1 Hold, High-Mode Fidelity, and Micrometre Exact-Answer Arrays

All simulations in Section 18 use the fixed $300\text{ K}$, $Q_m = 10^8$, $E_0 = 50\,k_B T = 207.097\text{ zJ}$, and $k_B T \ln 2 = 2.871\text{ zJ}$ conventions of Sections 15–17. Every figure reported in this section is `simulated`.

### 18.0 Gate Timing of the Theorem A9 Dual Ring (Corrects Section 17.2) and Commensurate Dual-Ring Design

#### 18.0.1 Correction of Section 17.2: Per-Level Gate Times, Cross-Level Scrambling, and One-Level-at-a-Time Totals

In the nearest-neighbor Theorem A9 dual ring of Section 17.2 (`sim/s18_0_ring12_commensurate.py` $\to$ `data/s18_0_ring12_commensurate.json`), the seven antisymmetric eigenfrequencies $f_{m,-}$ scale as $\sqrt{2(1 - \cos(2\pi m / 12)) + 0.55}$, giving the fluid-independent ratio vector $[1.000, 1.220, 1.679, 2.153, 2.541, 2.790, 2.876]$. Because those ratios are non-odd-integer, opening the $12$-node shared septum for level $m$'s own gate time $T_m = 1 / f_{m,-}$ imparts beat phase $\Delta\phi_{m', m} = \pi f_{m',-} T_m = \pi (f_{m',-} / f_{m,-})$ and partial lossless transfer $\sin^2(\pi f_{m',-} T_m / 2)$ to every other level $m'$. No single opening swaps all $12$ modes together, and every opening at $T_m$ leaves the remaining six levels in partial superpositions across Ring A and Ring B. Gating one level at a time therefore carries data on the opened level only, with the other six levels idle during that opening.

Gating levels one at a time charges the full $12$-node shared septum switch overhead per opening ($1.4452\text{ zJ} = 0.5034\,k_B T \ln 2$ in water; $0.6472\text{ zJ} = 0.2254\,k_B T \ln 2$ in n-pentane) over that level's degeneracy $g_m \in \{1, 2\}$. The mode-weighted $12$-mode controlled-swap mean rises from the superseded Section 17.2 single-opening figures to **$0.954\,k_B T \ln 2$/bit** ($3.65\times 10^{20}\text{ bits/J}$) in water and **$0.603\,k_B T \ln 2$/bit** ($5.78\times 10^{20}\text{ bits/J}$) in n-pentane, with water levels $m = 0, 1, 6$ exceeding $k_B T \ln 2$/bit while all seven n-pentane levels stay below $k_B T \ln 2$/bit.

#### Table 18.0a — Corrected Theorem A9 Nearest-Neighbor Dual-Ring Timing, Cross-Level Transfer at $T_m$, and One-Level-at-a-Time Energy (`simulated`, $300\text{ K}$, $Q_m = 10^8$)

| Opened Level $m$ ($g_m$) | Water $T_m$ / Pentane $T_m$ ($\text{ms}$) | Beat Phase $\Delta\phi_{m',m}/\pi$ on $m' = 0 \dots 6$ | Lossless Transfer $\sin^2(\Delta\phi/2)$ on $m' = 0 \dots 6$ ($\%$) | Water $E_{\mathrm{fl}} + E_{\mathrm{sw}}/g_m$ ($k_B T \ln 2$/bit) | Pentane $E_{\mathrm{fl}} + E_{\mathrm{sw}}/g_m$ ($k_B T \ln 2$/bit) |
|---|---:|---|---|---:|---:|
| **$m = 0$ ($1$)** | $3.176$ / $5.913$ | `1.00, 1.22, 1.68, 2.15, 2.54, 2.79, 2.88` | `100.0, 88.6, 23.4, 5.7, 56.4, 89.5, 96.3` | $0.904 + 0.503 = \mathbf{1.407}$ | $0.645 + 0.225 = \mathbf{0.871}$ |
| **$m = 1$ ($2$)** | $2.604$ / $4.849$ | `0.82, 1.00, 1.38, 1.77, 2.08, 2.29, 2.36` | `92.2, 100.0, 68.9, 13.0, 1.7, 19.1, 28.5` | $0.819 + 0.252 = \mathbf{1.070}$ | $0.584 + 0.113 = \mathbf{0.697}$ |
| **$m = 2$ ($2$)** | $1.892$ / $3.522$ | `0.60, 0.73, 1.00, 1.28, 1.51, 1.66, 1.71` | `64.8, 82.6, 100.0, 81.6, 47.9, 25.6, 18.9` | $0.698 + 0.252 = \mathbf{0.949}$ | $0.498 + 0.113 = \mathbf{0.611}$ |
| **$m = 3$ ($2$)** | $1.475$ / $2.746$ | `0.46, 0.57, 0.78, 1.00, 1.18, 1.30, 1.34` | `44.4, 60.4, 88.5, 100.0, 92.2, 79.9, 74.7` | $0.616 + 0.252 = \mathbf{0.868}$ | $0.440 + 0.113 = \mathbf{0.553}$ |
| **$m = 4$ ($2$)** | $1.250$ / $2.327$ | `0.39, 0.48, 0.66, 0.85, 1.00, 1.10, 1.13` | `33.6, 46.9, 74.2, 94.4, 100.0, 97.6, 95.8` | $0.567 + 0.252 = \mathbf{0.819}$ | $0.405 + 0.113 = \mathbf{0.518}$ |
| **$m = 5$ ($2$)** | $1.138$ / $2.119$ | `0.36, 0.44, 0.60, 0.77, 0.91, 1.00, 1.03` | `28.5, 40.2, 65.7, 87.7, 98.0, 100.0, 99.8` | $0.541 + 0.252 = \mathbf{0.793}$ | $0.386 + 0.113 = \mathbf{0.499}$ |
| **$m = 6$ ($1$)** | $1.104$ / $2.056$ | `0.35, 0.42, 0.58, 0.75, 0.88, 0.97, 1.00` | `27.0, 38.2, 63.0, 85.2, 96.7, 99.8, 100.0` | $0.533 + 0.503 = \mathbf{1.036}$ | $0.381 + 0.225 = \mathbf{0.606}$ |
| **12-Mode Mean** | $\sum T_m = 12.64$ / $23.53$ | — | All non-diagonal levels partially scrambled | **$0.660 + 0.294 = \mathbf{0.954}$** ($3.65\times 10^{20}\text{ b/J}$) | **$0.471 + 0.132 = \mathbf{0.603}$** ($5.78\times 10^{20}\text{ b/J}$) |

#### 18.0.2 Commensurate Dual Ring ($f_{m,-} = (2m+1) f_{0,-}$ for $m = 0 \dots 6$, Exact $3:2$ Split): Realizability, 1D Model, and Full 3D FSI Verification

Inverting the Theorem A9 circulant spectrum $\lambda_m = c_0 + 2\sum_{j=1}^5 c_j \cos(2\pi j m / 12) + c_6 (-1)^m$ for the odd-harmonic squared target $\lambda_m = (2m+1)^2 = [1, 9, 25, 49, 81, 121, 169]$ gives the unique single-matrix first row:
$$c_0 = \frac{185}{3} = +61.6667,\quad c_1 = -34.8325,\quad c_2 = +8.0000,\quad c_3 = -\frac{14}{3} = -4.6667,\quad c_4 = +\frac{8}{3} = +2.6667,\quad c_5 = -2.5009,\quad c_6 = +2.0000.$$
Every even-neighbor entry ($c_2, c_4, c_6 > 0$) has positive sign (requiring negative passive neck conductances $g_j = -c_j < 0$), and $c_0 = 61.667 < 2\sum_{j=1}^5 |c_j| + |c_6| = 107.333$ violates passive diagonal dominance. A single passive neck matrix paired with uniform scalar node compliance ($C = C_0 I$) is therefore mathematically unrealizable for $\lambda_m = (2m+1)^2$, even with crossed differential necks.

Factoring $\omega_{m,+}^2 = K_{\mathrm{neck}, m} / C_{\mathrm{wall}, m} = K_{\mathrm{neck}, m} K_{\mathrm{wall}, m}$ via the linear square-root operator $A_m = 2m + 1 = [1, 3, 5, 7, 9, 11, 13]$ removes every negative coupling in closed form:
$$g_0 = 1,\quad g_1 = \frac{4 + 2\sqrt{3}}{3} = +2.488034,\quad g_2 = 0,\quad g_3 = \frac{1}{3} = +0.333333,\quad g_4 = 0,\quad g_5 = \frac{4 - 2\sqrt{3}}{3} = +0.178633,\quad g_6 = 0.$$
Every even neighbor vanishes identically and all four active couplings ($j = 0, 1, 3, 5$) are strictly positive. Realizing $K_{\mathrm{neck}} = G_0 A$ with positive fluid necks ($j = 0, 1, 3, 5$), realizing $C_{\mathrm{wall}} = A_w^2 K_{\mathrm{wall}}^{-1}$ with positive inter-piston flexural wall springs ($K_{\mathrm{wall}} = k_{w,0} A$), and coupling Ring A and Ring B by the identical $3$-hop passive spring network scaled by $8/5$ on the $12$ shared septum pistons ($K_{\mathrm{sep}} = \frac{8}{5} k_{w,0} A \implies C_{\mathrm{sep}} = \frac{5}{8} C_{\mathrm{wall}}$) achieves both $f_{m,-} = (2m+1) f_{0,-}$ and $f_{m,+}/f_{m,-} = 3/2$ simultaneously on all seven levels using strictly passive positive necks and springs.

In real compressible liquids ($C_{\mathrm{fl}} = V_{\mathrm{node}} / K_{\mathrm{fl}} > 0$), keeping wall compliance $C_{w,0} = 500\,C_{\mathrm{fl}}$ and trimming the strictly nonnegative passive weights $(g_n, k_w, k_s \ge 0)$ absorbs finite fluid compressibility to $\ge 99.18\%$ lossless transfer across all seven levels (1D wide-neck ring: $R_{\mathrm{node}} = 120\text{ mm}$, $a_1 = 55\text{ mm}$, $L_1 = 60\text{ mm}$, $T_{\mathrm{gate}} = 76.76\text{ ms}$ in water). In full 3D FSI (`jobs/s18_0_ring12_3d/run.py` $\to$ `jobs/s18_0_ring12_3d/s18_0_ring12_3d_results.json`, $24$ sealed flat-pillbox 3D water chambers, $H_z = 0.25\,L_{xy}$, $R_{\mathrm{node}} = 120\text{ mm}$, $a_1 = 38\text{ mm}$, $L_1 = 95\text{ mm}$, $3{,}456$ fluid voxels, Strang symplectic implicit-midpoint integration, zero-drag energy drift $1.55\times 10^{-6}$ symmetric / $9.70\times 10^{-7}$ antisymmetric), the finite 3D chamber acoustic inertance between side-wall neck ports and wall/septum faces ($\mu_+ = M_{\mathrm{cav},+} G_0 = 5.49\times 10^{-3}$, $\mu_- = 3.85\times 10^{-3}$) is absorbed by the same strictly nonnegative passive trim ($g_n = [1.000, 2.631, 0, 0, 0, 0.129, 0]$, $k_w = [1.000, 2.508, 0, 0.767, 0.003, 0.254, 0]$, $k_s = [1.593, 3.760, 0, 1.197, 0.039, 0.394, 0]$). All seven 3D levels align simultaneously at $f_{m,-}/f_{0,-} = [1.000, 3.000, 5.002, 7.069, 9.007, 11.010, 12.980]$ and $f_{m,+}/f_{m,-} = [1.4956\text{--}1.5058]$, executing a simultaneous **12/12-bit parallel Ring A $\leftrightarrow$ Ring B word swap** in one shared opening $T_{\mathrm{gate,3D}} = 116.81\text{ ms}$.

#### Table 18.0b — Commensurate Dual Ring ($f_{m,-} = (2m+1) f_{0,-}$, $3:2$ Split on All 7 Levels): 1D ($R=120\text{ mm}, a_1=55\text{ mm}$) and Full 3D FSI ($R=120\text{ mm}, a_1=38\text{ mm}$ Flat Pillbox) in Water (`simulated`, $C_{w,0}=500$, $300\text{ K}$, $Q_m=10^8$)

| Level $m$ ($g_m$, $n$) | 1D $f_{m,-}$ / $f_+/f_-$ | 1D OPEN Xfer ($\%$) | 1D HOLD ($\alpha=240$ / $3:1$) ($\%$) | 1D $E_{\mathrm{fl}}$ ($k_B T \ln 2$) | 3D $f_{m,-}$ ($f_-/f_{0,-}$) | 3D $f_+/f_-$ | 3D OPEN Xfer (Wrg) ($\%$) | 3D HOLD ($\alpha=240$) ($\%$) | 3D $E_{\mathrm{fl}}$ ($k_B T \ln 2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$m = 0$ ($1, 1$)** | $13.03\text{ Hz}$ / $1.4998$ | $95.56$ | $95.11$ / $96.13$ | $3.204$ | $8.56\text{ Hz}$ ($1.000$) | $1.4998$ | **$91.79$** ($0.00$) | $91.77$ ($0.01$ lk) | $5.922$ |
| **$m = 1$ ($2, 3$)** | $39.11\text{ Hz}$ / $1.4999$ | $93.96$ | $93.26$ / $94.74$ | $4.354$ | $25.68\text{ Hz}$ ($3.000$) | $1.4993$ | **$88.13$** ($0.00$) | $88.02$ ($0.12$ lk) | $8.562$ |
| **$m = 2$ ($2, 5$)** | $65.24\text{ Hz}$ / $1.5007$ | $93.21$ | $92.26$ / $94.01$ | $4.861$ | $42.82\text{ Hz}$ ($5.002$) | $1.5014$ | **$87.65$** ($0.04$) | $87.41$ ($0.32$ lk) | $8.877$ |
| **$m = 3$ ($2, 7$)** | $91.32\text{ Hz}$ / $1.5016$ | $92.43$ | $91.27$ / $93.14$ | $5.298$ | $60.52\text{ Hz}$ ($7.069$) | $1.5058$ | **$83.79$** ($2.06$) | $84.53$ ($0.62$ lk) | $9.637$ |
| **$m = 4$ ($2, 9$)** | $117.35\text{ Hz}$ / $1.5013$ | $91.86$ | $90.21$ / $92.67$ | $5.714$ | $77.11\text{ Hz}$ ($9.007$) | $1.5021$ | **$85.15$** ($0.29$) | $84.60$ ($0.94$ lk) | $10.466$ |
| **$m = 5$ ($2, 11$)** | $143.34\text{ Hz}$ / $1.4996$ | $91.46$ | $89.04$ / $92.55$ | $6.150$ | $94.25\text{ Hz}$ ($11.010$) | $1.4986$ | **$84.48$** ($0.21$) | $83.32$ ($1.35$ lk) | $11.036$ |
| **$m = 6$ ($1, 13$)** | $169.19\text{ Hz}$ / $1.4971$ | $88.79$ | $87.47$ / $88.63$ | $6.813$ | $111.12\text{ Hz}$ ($12.980$) | $1.4956$ | **$80.33$** ($2.47$) | $79.52$ ($1.80$ lk) | $12.117$ |
| **12-Mode Mean** | $T_{\mathrm{gate}} = 76.76\text{ ms}$ | **$92.52$** | $91.22$ / $93.25$ | **$5.231$** ($+0.007$ sw) | $T_{\mathrm{gate}} = 116.81\text{ ms}$ | $1.496\text{--}1.506$ | **$85.88$** (**12/12 bits**) | **$85.46$** ($\le 1.80$ lk) | **$9.599$** ($+0.007$ sw) |

Crosstalk in the full $12 \times 12$ mode matrix is machine zero for a uniform ring ($0$ in 1D; $3.01\times 10^{-23}$ in 3D) and stays at **$-52.3\text{ dB}$** ($0.0006\%$ worst-case) in 1D and **$-24.8\text{ dB}$** ($0.331\%$ worst-case) in 3D under a $1\%$ RMS random spatial stiffness ripple across the $12$ septum nodes. Sharing one opening across all $12$ modes reduces the switch overhead to **$0.0070\,k_B T \ln 2$/bit** (water), while fluid dissipation increases to **$5.231\,k_B T \ln 2$/bit** in 1D water ($5.238$ total, $6.65\times 10^{19}\text{ bits/J}$; **$4.150\,k_B T \ln 2$/bit** in n-pentane; **$2.441\,k_B T \ln 2$/bit** in mercury; **$9.606\,k_B T \ln 2$/bit** in the narrower-neck 3D pillbox) for two physical reasons: accommodating the $13:1$ harmonic span above finite liquid compressibility requires $C_{w,0} \approx 500\,C_{\mathrm{fl}}$ (lowering $f_{0,-}$ and Stokes $Q$), and every higher level $m$ executes $2m+1$ antisymmetric cycles during the shared opening $T = 1/f_{0,-}$ (mean $7$ cycles across the $12$ modes). The nearest-neighbor ring gated one level at a time therefore delivers lower energy per bit ($0.603\,k_B T \ln 2$/bit in n-pentane, $0.954\,k_B T \ln 2$/bit in water), while the commensurate $3$-hop square-root dual ring delivers simultaneous $12$-mode parallel swapping in one opening at $2.44\text{--}5.24\,k_B T \ln 2$/bit in 1D ($9.61\,k_B T \ln 2$/bit in the 3D pillbox).

### 18.1 Exact Hold at 3:1 by Softening the Shared Septum to $s = 4$

In the dispersionless shared-septum twin waveguide of Section 17.3 ($L = 1.20\text{ m}$, $a = 55\text{ mm}$, $C_w = 4.0$, water, $T_{\mathrm{gate}} = 1 / f_{1,-}(5/8) = 4.810\text{ ms}$), the antisymmetric wave speed obeys $r(s) \equiv c_- / c_+ = (1 + 2s)^{-1/2}$ with $s = c_s / c_{\mathrm{eff}}$ (`sim/s18_1_exact_hold_3to1.py` $\to$ `data/s18_1_exact_hold_3to1.json`, verified in full 3D FSI via `jobs/s18_1_hold_3to1_3d/run.py` $\to$ `jobs/s18_1_hold_3to1_3d/s18_1_hold_3to1_3d_results.json`, $24{,}000$ fluid voxels, zero-drag energy closure $8.43\times 10^{-5}$ at $s = 5/8$ and $2.81\times 10^{-5}$ at $s = 4$).
- **OPEN ($s = 5/8$, $3:2$ split):** $r = 2/3$; at $T_{\mathrm{gate}}$ channel $n$ accumulates symmetric phase $3 n \pi$ and antisymmetric phase $2 n \pi$, so every odd harmonic exchanges $(x_1, x_2) \to (-x_2, -x_1)$.
- **HOLD ($s = 4$, $3:1$ split):** Softening the septum compliance by $6.4\times$ ($k_{\mathrm{hold}} = k_{\mathrm{open}} / 6.4$) sets $r = 1/3$; at the identical gate period $T_{\mathrm{gate}}$, channel $n$ accumulates symmetric phase $3 n \pi$ and antisymmetric phase $n \pi$, returning every harmonic identically as $(-1)^n (x_1, x_2)$ with zero coherent leakage.
- **Sensitivity to compliance error ($\Delta s / s = 1\%$):** Differentiating $r(s)$ yields $dr/ds = -(1 + 2s)^{-3/2}$, equal to **$-1/27 = -0.03704$** at $s = 4$ and **$-8/27 = -0.29630$** at $s = 5/8$ ($8\times$ smaller per unit $\Delta s$). For a $1\%$ relative compliance error ($\Delta s = 0.04$ at $s = 4$; $\Delta s = 0.00625$ at $s = 5/8$), the speed-ratio shift $|\Delta r|$ is $1.481\times 10^{-3}$ at $s = 4$ and $1.852\times 10^{-3}$ at $s = 5/8$, giving $1\%$ worst-case $n = 9$ leakage of **$0.389\%$** in 1D (**$0.348\%$** in 3D) at $s = 4$ and **$0.610\%$** in 1D at $s = 5/8$.

#### Table 18.1a — 5-Channel Water Waveguide Hold Return ($n = 1, 3, 5, 7, 9$): Softened $3:1$ Hold ($s = 4$) vs. Stiffened Lock ($\alpha = 60$) in 1D and Full 3D FSI (`simulated`, $300\text{ K}$, $T_{\mathrm{gate}} = 4.810\text{ ms}$)

| Channel $n$ | 3D $f_{n,+}/f_{n,-}(s=4)$ | 1D $\alpha=60$ Lock Ret (Leak) | 1D $s=4$ Hold Ret (Leak) | 3D $\alpha=60$ Lock Ret (Leak) | 3D $s=4$ Hold Ret (Leak) | 1D $1\%$ $s$-Error Leak ($s=4$ / $5/8$) | 3D $+1\%$ $s$-Error Leak ($s=4.04$) | 3D 5-Bit Word Hold (`10110, 01001`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$n = 1$** | $3.00015$ | $99.23\%$ ($0.23\%$) | **$99.57\%$** ($0.000\%$) | $99.25\%$ ($0.23\%$) | **$99.59\%$** ($0.001\%$) | $0.005\%$ / $0.008\%$ | $0.001\%$ | `(99.59%, 0.00%)` |
| **$n = 3$** | $3.00137$ | $97.00\%$ ($2.07\%$) | **$99.26\%$** ($0.000\%$) | $97.07\%$ ($2.03\%$) | **$99.29\%$** ($0.007\%$) | $0.043\%$ / $0.068\%$ | $0.011\%$ | `(0.01%, 99.29%)` |
| **$n = 5$** | $3.00380$ | $93.14\%$ ($5.66\%$) | **$99.04\%$** ($0.000\%$) | $93.28\%$ ($5.56\%$) | **$99.08\%$** ($0.019\%$) | $0.120\%$ / $0.189\%$ | $0.051\%$ | `(99.08%, 0.02%)` |
| **$n = 7$** | $3.00745$ | $87.72\%$ ($10.86\%$) | **$98.87\%$** ($0.000\%$) | $87.94\%$ ($10.70\%$) | **$98.92\%$** ($0.011\%$) | $0.235\%$ / $0.370\%$ | $0.028\%$ | `(98.92%, 0.01%)` |
| **$n = 9$** | $3.01229$ | $80.92\%$ ($17.47\%$) | **$98.72\%$** ($0.000\%$) | $81.20\%$ ($17.28\%$) | **$97.95\%$** ($0.842\%$) | $0.389\%$ / $0.610\%$ | $0.348\%$ | `(0.84%, 97.95%)` |

Softening to $s = 4$ eliminates the $17.28\%$ locked leakage on $n = 9$ at $\alpha = 60$ down to **$0.0003\%$** in 1D and **$0.842\%$** in 3D (a **$20.5\times$** 3D leakage reduction, where the residual $0.842\%$ at $n = 9$ arises solely from finite septum inertia $f_{\mathrm{sep,hold}} = 9.88\text{ kHz}$ raising $f_{9,+}/f_{9,-}$ to $3.01229$), while 3D hold fluid dissipation is $1.779\text{ zJ}$/bit ($0.620\,k_B T \ln 2$/bit).

#### Table 18.1b — Switch Energy Ledger for the $6.4\times$ Compliance Softening Using the Section 15.6 Pre-Buckled Crystalline Silicon Ribbon Across $16$ Distributed Levers ($G = 246.7$, $k_{\mathrm{tip,open}} = 0.724\text{ N/m}$, $k_{\mathrm{tip,hold}} = 0.113\text{ N/m}$, `simulated`, $300\text{ K}$)

Using the Section 15.6 clamped-clamped pre-buckled silicon ribbon ($k_1(P) = k_0(1 - P/P_c) = k_0 \epsilon$) as the septum spring behind each of the $M_{\mathrm{seg}} = 16$ monolithic silicon levers ($G = 246.7$), switching from OPEN ($\epsilon_{\mathrm{open}}$) to HOLD ($\epsilon_{\mathrm{hold}} = \epsilon_{\mathrm{open}} / 6.4$) moves axial preload by $\Delta P = \frac{5.4}{6.4}\epsilon_{\mathrm{open}} P_c$ and reversible axial elastic work $E_{\mathrm{rev,1}} = \frac{5.4}{6.4}\frac{2}{3}(1 - 0.578\epsilon_{\mathrm{open}}) k_{\mathrm{tip,open}} h^2$ per ribbon:

| Pre-Buckled Si Ribbon Variant | $L_b$ ($\mu\mathrm{m}$) | Preload $P_c$ ($\mu\mathrm{N}$) | Axial Stroke $\Delta u_{\mathrm{ax}}$ ($\text{nm}$) | Reversible Work $E_{\mathrm{sw,16}}$ ($\text{fJ}$) | Mech Loss $Q_m = 10^8$ ($\text{zJ}$) | Total Switch + Ctrl ($0.482\text{ zJ}$) / Bit (5 ch) | Duffing Shift at $50\,k_B T$ | Ribbon $f_{\mathrm{beam,hold}}$ ($\text{MHz}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`h=20 nm, b=10 um`, $\epsilon_{\mathrm{open}} = 0.15$** | $3.55$ | $3.49$ | $0.05$ | **$2.38$** | **$0.150$** | **$0.126\text{ zJ}$ ($0.0440\,k_B T \ln 2$)** | $4.07\times 10^{-3}$ | $2.14$ |
| **`h=20 nm, b=10 um`, $\epsilon_{\mathrm{open}} = 0.05$** | $2.46$ | $7.26$ | $0.02$ | $2.53$ | $0.159$ | $0.128\text{ zJ}$ ($0.0447\,k_B T \ln 2$) | $1.22\times 10^{-2}$ | $2.57$ |
| **`h=50 nm, b=10 um`, $\epsilon_{\mathrm{open}} = 0.15$** | $8.88$ | $8.73$ | $0.12$ | $14.88$ | $0.935$ | $0.284\text{ zJ}$ ($0.0987\,k_B T \ln 2$) | $6.51\times 10^{-4}$ | $0.86$ |

Because peak septum stiffness in softening hold is $k_{\mathrm{open}}$ ($60\times$ lower than the $\alpha = 60$ stiffened lock), total switch dissipation across all $16$ levers drops to **$0.632\text{ zJ}$ ($0.126\text{ zJ}$/bit = $0.0440\,k_B T \ln 2$/bit across $5$ channels)** at $Q_m = 10^8$ ($1.076\,k_B T \ln 2$/bit at $Q_m = 10^6$), pulling total $5$-channel controlled-swap dissipation on the $L = 1.2\text{ m}, a = 55\text{ mm}$ water waveguide from $1.004\,k_B T \ln 2$/bit down to **$0.798\,k_B T \ln 2$/bit** while eliminating coherent hold leakage across all five channels.

### 18.2 Root-Cause 3D Diagnosis of the Section 17.3 $n = 7$ and $n = 9$ Loss and Geometry Holding $n = 1 \dots 9$ at $\ge 99\%$

In Table 17.3, the 3D eigenfrequency ratios on $n = 7$ ($1.50138$) and $n = 9$ ($1.50228$) predict under $0.2\%$ coherent transfer loss, yet the 3D open transfer fell to $94.07\%$ ($n = 7$) and $80.87\%$ ($n = 9$). Controlled 3D ablations (`jobs/s18_2_n7_n9_fix_3d/run.py` $\to$ `jobs/s18_2_n7_n9_fix_3d/s18_2_n7_n9_fix_3d_results.json`) isolate all three physical mechanisms separately:

1. **Primary cause of the Section 17.3 drop — the $16\,\mu\mathrm{s}$ peak-pressure $\alpha = 60$ ramp:** In `jobs/freq_channels_3d/run.py`, all five channels start and end at peak pressure ($p = p_{\max}, u = 0$) where the shared septum carries peak deflection $x_s$, and the septum ramps by $60\times$ stiffness over $t_{\mathrm{ramp}} = 16\,\mu\mathrm{s}$ ($3.5\%$ of the $n = 7$ period and $4.5\%$ of the $n = 9$ period). Stiffening the deflected septum at $t = T_{\mathrm{gate}}$ injects parametric work scaling as $n^4$ directly into high-frequency septum ringing ($W_{\mathrm{param}} = -0.11, +3.64, +32.45, +142.55, +459.08\text{ zJ}$ on $n = 1, 3, 5, 7, 9$, summing to $+637.6\text{ zJ}$), draining fluid modal energy from Rail B on $n = 7$ ($94.07\%$) and $n = 9$ ($80.87\%$). Removing the ramp (`A1a`) or switching at the **velocity peak** ($u = u_{\max}, p = 0, x_s = 0$, where all five odd harmonics cross zero pressure and zero septum deflection simultaneously at both $t = 0$ and $t = T_{\mathrm{gate}}$) with the Section 18.1 $3:1$ softened hold ($s = 4 \leftrightarrow 5/8$, $t_{\mathrm{ramp}} = 1\text{--}2\,\mu\mathrm{s}$) cuts $W_{\mathrm{param}}$ to $|W_{\mathrm{param}}| < 0.4\text{ zJ}$ and septum residual energy to $< 0.1\text{ zJ}$.
2. **Discrete spatial sampling by $M = 16$ rigid septum levers:** Section 17.3's 3D grid resolved the septum continuously across all $120$ axial slices. Explicitly discretizing the physical septum into $M$ piecewise-rigid lever segments multiplies the effective modal compliance $s_n$ by $\mathrm{sinc}^2(n / (2M))$. For $M = 16$, $\mathrm{sinc}^2(n / 32)$ drops to $0.8515$ on $n = 7$ and $0.7615$ on $n = 9$, collapsing 3D transfer to **$24.01\%$ ($n = 7$)** and **$5.17\%$ ($n = 9$)**. Raising the segment count to $M = 64$ restores $n = 9$ to $98.12\%$ ($\mathrm{sinc}^2 = 0.9838$), and $M = 192$ ($\mathrm{sinc}^2 = 0.9982$) eliminates sampling error to $< 0.05\%$.
3. **Transverse evanescent inertia near the compliant-wall cutoff $f_{\perp,\mathrm{eff}} = c_+ / (2 W_y)$:** In a compliant-walled square pipe ($L = 1.2\text{ m}, W_y = 97.5\text{ mm}, C_w = 4.0$), $f_{9,+} / f_{\perp,\mathrm{eff}} = 9 W_y / L = \mathbf{0.731}$. Coupling the septum locally to the true $y = 0$ dividing wall (in place of cross-section-averaged pressure) excites $4.13\%$ transverse kinetic energy and disperses $f_{9,-}$, dropping localized-wall 3D transfer to **$8.50\%$** (`A3`). Pulling $f_{9,+} / f_{\perp,\mathrm{eff}}$ below $0.045$ via a **sandwiched A-B-A-B parallel-plate water guide** (both $y = 0$ and $y = W_y$ faces act as shared septa, halving effective transverse path to $W_{\mathrm{eff}} = W_y / 2$) cuts lossless 3D coherent + transverse error on all five channels to $\le 0.12\%$ (`[100.00%, 99.97%, 99.92%, 99.88%, 99.90%]` at $L = 4.0\text{ m}, W_y = 40\text{ mm}, H_z = 1.2\text{ m}$).

#### Table 18.2 — Full 3D FSI Ablation of the $n = 7, 9$ Loss Mechanisms and Verified Geometry Holding $n = 1 \dots 9$ at $\ge 99.0\%$ (`simulated`, Water at $300\text{ K}$)

| 3D Case | $f_9 / f_{\perp,\mathrm{eff}}$ | Levers $M$ / Wall | Ramp / Init | $n = 1$ ($\%$) | $n = 3$ ($\%$) | $n = 5$ ($\%$) | $n = 7$ ($\%$) | $n = 9$ ($\%$) | $W_{\mathrm{param}}$ ($\text{zJ}$) | Transv. $E$ ($\%$) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Section 17.3 ref (`L=1.2m, a=55mm`)** | $0.731$ | $120$ / avg | $16\,\mu\mathrm{s}$ $\alpha=60$ / $p_{\max}$ | $99.62$ | $100.19$ | $99.63$ | $94.07$ | $80.87$ | $+637.6$ | $0.000$ |
| **`A1a`: Static OPEN (no ramp)** | $0.731$ | $120$ / avg | $0\,\mu\mathrm{s}$ / $p_{\max}$ | $99.55$ | $99.22$ | $99.05$ | $99.30$ | $100.78$ | $0.0$ | $0.000$ |
| **`A2`: Discrete $M = 16$ levers** | $0.731$ | **$16$** / avg | $4\,\mu\mathrm{s}$ $s=4$ / $u_{\max}$ | $99.55$ | $98.34$ | $83.06$ | **$24.01$** | **$5.17$** | $-73.2$ | $0.000$ |
| **`A2`: Discrete $M = 32$ levers** | $0.731$ | **$32$** / avg | $4\,\mu\mathrm{s}$ $s=4$ / $u_{\max}$ | $99.55$ | $99.15$ | $98.00$ | $93.05$ | $74.30$ | $-27.2$ | $0.000$ |
| **`A2`: Discrete $M = 64$ levers** | $0.731$ | **$64$** / avg | $4\,\mu\mathrm{s}$ $s=4$ / $u_{\max}$ | $99.55$ | $99.19$ | $98.79$ | $98.45$ | $98.12$ | $-0.1$ | $0.000$ |
| **`A3`: Localized 3D wall (`y=0`)** | **$0.731$** | $64$ / **local** | $4\,\mu\mathrm{s}$ $s=4$ / $u_{\max}$ | $99.52$ | $82.08$ | $16.05$ | $57.63$ | **$8.50$** | $-56.7$ | **$4.127$** |
| **Lossless check (`L=4.0m, W_y=40mm`)** | $0.045$ | $192$ / **2-side** | $1\,\mu\mathrm{s}$ $s=4$ / $u_{\max}$ | $100.00$ | $99.97$ | $99.92$ | $99.88$ | $99.90$ | $-0.01$ | $0.048$ |
| **Damped FIX (`L=11m, W_y=100mm, H_z=2m`)** | **$0.041$** | **$192$ / 2-side** | **$1\,\mu\mathrm{s}$ $s=4$ / $u_{\max}$** | **$99.72$** | **$99.51$** | **$99.37$** | **$99.23$** | **$99.02$** | **$-0.15$** | **$0.007$** |

In the verified damped 3D water fix (`FIX_WATER_99plus_damped_L11_Wy100_Hz2000`, $C_w = 1.05$, $a_{\mathrm{eq}} = 190.5\text{ mm}$, $Q_{9,+} = 8{,}543$, energy closure $2.30\times 10^{-7}$), every odd channel from $n = 1$ to $n = 9$ clears **$99.02\%\text{--}99.72\%$** simultaneously with $\le 0.018\%$ wrong-rail leakage and **$1.243\text{ zJ}$/bit ($0.433\,k_B T \ln 2$/bit)** mean 3D fluid dissipation. Holding $n = 9$ strictly above $99.0\%$ including Stokes boundary-layer damping over $9$ antisymmetric cycles requires $Q_{9,+} \ge 8{,}500$ together with $f_{9,+}/f_{\perp,\mathrm{eff}} \le 0.045$, $M \ge 128$ lever segments (or a continuous membrane), and velocity-peak switching of the $s = 4 \leftrightarrow 5/8$ septum.

### 18.3 Micrometre Exact-Answer Cells: Loss Mechanism Split and the Neckless Septum-Coupled Short Guide Pair

#### 18.3.1 Mechanism-by-Mechanism 3D Loss Split of Design A at $R = 100\,\mu\mathrm{m}$ and $R = 30\,\mu\mathrm{m}$

In Section 16.3, the Design A controlled swap at $R = 100\,\mu\mathrm{m}$ (Hg, $C_w = 4.0$, $d_{\mathrm{ch}} = 0.28\,R$, $d_{\mathrm{rl}} = 0.50\,R$, $L_{\mathrm{rl}} = 1.90\,R$) gates at $186\text{ kHz}$ ($T_{\mathrm{gate}} = 5.37\,\mu\mathrm{s}$) with $Q_{\mathrm{3D}} = 24.7$ even though the sphere boundary-layer bound $R / \delta_v$ is $228$. Instrumenting the exact Section 16.3 3D staggered-MAC geometry with disjoint per-region dissipation integrators (`jobs/s18_3_micro_cells_3d/run.py` $\to$ `jobs/s18_3_micro_cells_3d/s18_3_micro_cells_3d_results.json`, combined with Section 16.2 mechanical/lever switching losses in `sim/s18_3_micrometre_exact.py` $\to$ `data/s18_3_micrometre_exact.json`) separates every joule of loss by physical mechanism:

#### Table 18.3a — Design A Controlled Swap Loss Split by Mechanism at $R = 100\,\mu\mathrm{m}$ and $R = 30\,\mu\mathrm{m}$ (`simulated`, $300\text{ K}$, $Q_m = 10^8$, $C_w = 4.0$)

| Design A Operating Point | 3D Bare $Q_{\mathrm{3D}}$ | Fluid Loss ($\text{zJ}$) / Levers+Sw ($\text{zJ}$) | Neck / Channel Flow (Rail + Ch. + Int. Shear) | Sphere-Wall BL (Visc. + Thermal) | Compliant Patch Friction | Levers & Switch (Mech + Non-Ad. + Ctrl) | Bulk Fluid Attenuation |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`R = 100 um`, Hg (Fluid only)** | $22.9$ | $49.66$ / — | **$71.5\%$** ($45.0 + 22.1 + 4.5\%$) | $28.5\%$ ($14.5 + 13.9\%$) | $0.046\%$ | — | $0.002\%$ |
| **`R = 100 um`, Hg (Total gate)** | $22.9$ | $49.66$ / $31.88$ | **$43.5\%$** ($35.51\text{ zJ}$) | $17.3\%$ ($14.13\text{ zJ}$) | $0.028\%$ | **$39.1\%$** ($31.88\text{ zJ}$) | $0.001\%$ |
| **`R = 30 um`, $\mathrm{C}_5\mathrm{H}_{12}$ (Fluid only)** | $10.8$ | $91.49$ / — | **$86.1\%$** ($40.6 + 21.0 + 24.5\%$) | $13.9\%$ ($9.2 + 4.7\%$) | $0.022\%$ | — | $0.022\%$ |
| **`R = 30 um`, $\mathrm{C}_5\mathrm{H}_{12}$ (Total gate)** | $10.8$ | $91.49$ / $268.26$ | $21.9\%$ ($78.80\text{ zJ}$) | $3.5\%$ ($12.69\text{ zJ}$) | $0.006\%$ | **$74.6\%$** ($268.26\text{ zJ}$) | $0.006\%$ |
| **`R = 30 um`, Hg (Fluid only)** | $12.4$ | $82.14$ / — | **$72.1\%$** ($43.2 + 20.9 + 8.0\%$) | $27.8\%$ ($13.9 + 13.9\%$) | $0.025\%$ | — | $0.004\%$ |

Narrow Helmholtz necks account for **$71.5\%$** of 3D fluid loss at $R = 100\,\mu\mathrm{m}$ in mercury and **$86.1\%$** at $R = 30\,\mu\mathrm{m}$ in n-pentane, because acoustic kinetic energy concentrates inside necks of diameter $0.28\text{--}0.50\,R$ while dragging the fundamental frequency $10\times$ below the cavity wave frequency. At $R = 30\,\mu\mathrm{m}$, shrinking the lever to $G = 4.8$ adds $228.5\text{ zJ}$ of non-adiabatic septum ringing, pushing levers and switching to **$74.6\%$** of total gate dissipation.

#### 18.3.2 Neckless Septum-Coupled Short Guide Pair ($a = 100, 30, 10\,\mu\mathrm{m}$ and Physical Floor) Under All Section 16.5 Exact-Answer Criteria

Replacing the four-sphere Helmholtz cell with a **neckless pair of short sealed guides** (length $L = 2a$, square cross-section $W = H = \sqrt{\pi}\,a$ matching area $\pi a^2$, $C_w = 4.0$, shared compliant septum $s = 5/8$ along $L$ with Section 18.1 exact $3:1$ softened hold $s = 4$ and Section 15 $2\omega_0$ buckled-flexure regeneration) eliminates all neck loss and lifts the first mode to $f_{1,+} = c_+ / (4a) = \mathbf{1.812\text{ MHz}}$ at $a = 100\,\mu\mathrm{m}$ in mercury ($a / \delta_v = 710.5$, zero-drag 3D drift $1.36\times 10^{-8}$). Full 3D staggered-MAC FSI (`jobs/s18_3_micro_cells_3d/run.py`) confirms **$Q_{\mathrm{3D}} = 499.8$** at $a = 100\,\mu\mathrm{m}$ in mercury (**$20.2\times$** Design A's $Q_{\mathrm{3D}} = 24.7$), **$273.6$** at $30\,\mu\mathrm{m}$, **$157.9$** at $10\,\mu\mathrm{m}$, and **$86.4$** at $3\,\mu\mathrm{m}$. Among transparent liquids, **n-pentane** achieves the highest $Q_{\mathrm{3D}}$ ($262.2, 143.5, 82.7, 45.2, 26.2$ at $a = 100, 30, 10, 3, 1\,\mu\mathrm{m}$), while pure water runs $1.49\times$ faster at $21\%$ lower $Q_{\mathrm{3D}}$ ($207.5, 113.6, 65.6, 36.0$).

#### Table 18.3b — Neckless Septum-Coupled Short Guide Pair ($C_w = 4.0$, $f_{\mathrm{pack}} = 0.50$): Full 3D $Q_{\mathrm{3D}}$, Section 16.5 Exact-Answer Verification ($500$ Langevin Trials, $300\text{ K}$), and Gross Throughput/Efficiency (Counting $P_{\mathrm{static}} + P_{\mathrm{dyn}} + P_{\mathrm{bus}}$) Beside Measured Tesla T4 (`simulated`)

| Cell Size $a$ / Fluid | $f_{1,+}$ / $T_{\mathrm{gate}}$ | $Q_{\mathrm{3D}}$ ($a/\delta_v$) | 3D 1-Beat Xfer | $h_{\mathrm{th}}$ / $h_p$ ($\le 60\%$) | $S_3$ Min ($\mathrm{BER}$) | $\ell_s/\delta_v$ ($\le 0.1$) | Valid Exact? | Cells/L ($f_p=0.5$) | Ops/s/L | $P_{\mathrm{dyn}}$ / $P_{\mathrm{bus}}$ ($Q_{\mathrm{bus}}=10^4$) | Gross Ops/J ($2\text{ W}$ / $20\text{ W}$, incl. $P_{\mathrm{bus}}$) | Bus-Free Ops/J ($2\text{ W}$) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **$100\,\mu\mathrm{m}$, Hg** | $1.81\text{ MHz}$ / $828\text{ ns}$ | **$499.8$** ($711$) | **$98.34\%$** | $0.4\%$ / $8.0\%$ | **$98.5\%$** ($0$) | $0.014$ | **YES** | $3.98\times 10^7$ | $4.80\times 10^{13}$ | $0.60\,\mu\mathrm{W}$ / $0.91\text{ mW}$ | **$2.40\times 10^{13}$** / $2.40\times 10^{12}$ | $2.40\times 10^{13}$ |
| **$30\,\mu\mathrm{m}$, Hg** | $6.04\text{ MHz}$ / $248\text{ ns}$ | **$273.6$** ($389$) | **$97.07\%$** | $0.8\%$ / $8.0\%$ | **$98.1\%$** ($0$) | $0.026$ | **YES** | $1.47\times 10^9$ | $5.93\times 10^{15}$ | $53.1\,\mu\mathrm{W}$ / $93.4\text{ mW}$ | **$2.83\times 10^{15}$** / $2.95\times 10^{14}$ | $2.97\times 10^{15}$ |
| **$10\,\mu\mathrm{m}$, Hg** | $18.1\text{ MHz}$ / $82.8\text{ ns}$ | **$157.9$** ($225$) | **$95.04\%$** | $1.3\%$ / $8.0\%$ | **$96.3\%$** ($0$) | $0.045$ | **YES** | $3.98\times 10^{10}$ | **$4.80\times 10^{17}$** | $8.75\text{ mW}$ / $22.7\text{ W}$ | **$1.94\times 10^{16}$** / $1.13\times 10^{16}$ | $2.39\times 10^{17}$ |
| **$3\,\mu\mathrm{m}$, Hg** | $60.4\text{ MHz}$ / $24.8\text{ ns}$ | **$86.4$** ($123$) | **$91.21\%$** | $2.3\%$ / $8.2\%$ | **$98.1\%$** ($0$) | $0.082$ | **YES (Hg min)** | $1.47\times 10^{12}$ | **$5.93\times 10^{19}$** | $1.44\text{ W}$ / $2.12\text{ kW}$ | **$2.80\times 10^{16}$** / $2.77\times 10^{16}$ | $1.72\times 10^{19}$ |
| $1\,\mu\mathrm{m}$, Hg | $181\text{ MHz}$ / $8.28\text{ ns}$ | $49.8$ ($71$) | $85.31\%$ | $4.0\%$ / $14.2\%$ | $96.6\%$ ($0$) | **$0.142$** | **NO (slip)** | $3.98\times 10^{13}$ | — | — | — | — |
| **$100\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$** | $1.26\text{ MHz}$ / $1.19\,\mu\mathrm{s}$ | **$262.2$** ($334$) | **$96.94\%$** | $0.8\%$ / $8.0\%$ | **$100.0\%$** ($0$) | $0.007$ | **YES** | $3.98\times 10^7$ | $3.33\times 10^{13}$ | $0.41\,\mu\mathrm{W}$ / $13.9\,\mu\mathrm{W}$ | **$1.66\times 10^{13}$** / $1.67\times 10^{12}$ | $1.67\times 10^{13}$ |
| **$30\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$** | $4.19\text{ MHz}$ / $359\text{ ns}$ | **$143.5$** ($183$) | **$94.57\%$** | $1.4\%$ / $8.0\%$ | **$98.8\%$** ($0$) | $0.012$ | **YES** | $1.47\times 10^9$ | $4.11\times 10^{15}$ | $47.9\,\mu\mathrm{W}$ / $1.43\text{ mW}$ | **$2.05\times 10^{15}$** / $2.06\times 10^{14}$ | $2.06\times 10^{15}$ |
| **$10\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$** | $12.6\text{ MHz}$ / $119\text{ ns}$ | **$82.7$** ($106$) | **$90.84\%$** | $2.5\%$ / $8.6\%$ | **$99.0\%$** ($0$) | $0.021$ | **YES** | $3.98\times 10^{10}$ | **$3.33\times 10^{17}$** | $6.48\text{ mW}$ / $0.333\text{ W}$ | **$1.42\times 10^{17}$** / $1.64\times 10^{16}$ | $1.66\times 10^{17}$ |
| **$3\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$** | $41.9\text{ MHz}$ / $35.8\text{ ns}$ | **$45.2$** ($58$) | **$83.96\%$** | $4.5\%$ / $15.6\%$ | **$96.5\%$** ($0$) | $0.039$ | **YES** | $1.47\times 10^{12}$ | **$4.11\times 10^{19}$** | $1.38\text{ W}$ / $23.1\text{ W}$ | **$1.55\times 10^{18}$** / $9.24\times 10^{17}$ | $1.22\times 10^{19}$ |
| **$1\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$** | $126\text{ MHz}$ / $11.9\text{ ns}$ | **$26.2$** ($33$) | **$73.95\%$** | $7.7\%$ / $26.9\%$ | **$96.8\%$** ($0$) | $0.067$ | **YES ($\mathrm{C}_5\mathrm{H}_{12}$ min)** | $3.98\times 10^{13}$ | **$3.33\times 10^{21}$** | $181\text{ W}$ / $507\text{ W}$ | **$4.83\times 10^{18}$** / $4.71\times 10^{18}$ | $1.82\times 10^{19}$ |
| **$10\,\mu\mathrm{m}$, Water** | $18.7\text{ MHz}$ / $80.2\text{ ns}$ | **$65.6$** ($81$) | **$88.61\%$** | $3.1\%$ / $10.8\%$ | **$96.5\%$** ($0$) | $0.016$ | **YES** | $3.98\times 10^{10}$ | $4.96\times 10^{17}$ | $12.1\text{ mW}$ / $1.55\text{ W}$ | **$1.39\times 10^{17}$** / $2.30\times 10^{16}$ | $2.47\times 10^{17}$ |
| **T4 — Direct A10 Junction (meas.)** | — | — | Exact | — | $100\%$ ($0$) | — | Meas. | — | $3.40\times 10^{12}$ | $68.0\text{ W}$ gross | $2.25\times 10^{10}$ | — |
| **T4 — Native Scalar NAND (meas.)** | — | — | Exact | — | $100\%$ ($0$) | — | Meas. | — | $7.39\times 10^{12}$ | $68.6\text{ W}$ gross | $4.85\times 10^{10}$ | — |
| **T4 — 32-Bit Packed NAND (meas.)** | — | — | Exact | — | $100\%$ ($0$) | — | Meas. | — | **$2.63\times 10^{14}$** | $68.3\text{ W}$ gross | **$1.73\times 10^{12}$** | — |

Eliminating the Helmholtz necks reverses the Section 16.5 exact-answer conclusion (with gross efficiency counting every watt: $P_{\mathrm{static}} + P_{\mathrm{dyn}} + P_{\mathrm{bus}}$):
- **Even at $a = 100\,\mu\mathrm{m}$**, a $1\text{ L}$ neckless regenerated controlled-swap array clears Tesla T4 32-bit bit-sliced NAND in gross efficiency by **$13.9\times$** in mercury ($2.40\times 10^{13}\text{ ops/J}$ at $2\text{ W}$; $1.39\times$ at $20\text{ W}$) and **$9.6\times$** in transparent n-pentane ($1.66\times 10^{13}\text{ ops/J}$ at $2\text{ W}$).
- **At $a = 30\,\mu\mathrm{m}$**, both mercury ($5.93\times 10^{15}\text{ ops/s/L}$, **$2.83\times 10^{15}\text{ ops/J}$** gross at $2\text{ W}$ / $2.95\times 10^{14}\text{ ops/J}$ at $20\text{ W}$) and n-pentane ($4.11\times 10^{15}\text{ ops/s/L}$, **$2.05\times 10^{15}\text{ ops/J}$** gross at $2\text{ W}$ / $2.06\times 10^{14}\text{ ops/J}$ at $20\text{ W}$) exceed T4 bit-sliced NAND by **$15.6\text{--}22.6\times$** in volumetric throughput density and **$1{,}186\text{--}1{,}637\times$** in gross efficiency with $< 0.1\text{ W/L}$ bus power.
- **At $a = 10\,\mu\mathrm{m}$**, external $Q_{\mathrm{bus}} = 10^4$ clock-bus loss ($22.7\text{ W/L}$) dominates stiff mercury, setting gross efficiency to **$1.94\times 10^{16}\text{ ops/J}$** at $2\text{ W}$ ($1.13\times 10^{16}\text{ ops/J}$ at $20\text{ W}$, $11{,}232\times$ T4 bit-sliced), while softer n-pentane ($P_{\mathrm{bus}} = 0.333\text{ W/L}$) reaches **$1.42\times 10^{17}\text{ ops/J}$** gross at $2\text{ W}$ ($82{,}231\times$ T4 bit-sliced) and water ($P_{\mathrm{bus}} = 1.55\text{ W/L}$) reaches **$1.39\times 10^{17}\text{ ops/J}$**.
- **Smallest valid size:** All three target sizes ($100, 30, 10\,\mu\mathrm{m}$) pass every Section 16.5 criterion in both mercury and transparent liquids. Pushed to the physical floor, the smallest valid continuum cell is **$a = 3\,\mu\mathrm{m}$ in mercury** ($\ell_s/\delta_v = 0.082 \le 0.10$, $5.93\times 10^{19}\text{ ops/s/L}$, gross **$2.80\times 10^{16}\text{ ops/J}$** at $2\text{ W}$ / $2.77\times 10^{16}\text{ ops/J}$ at $20\text{ W}$ with $P_{\mathrm{bus}} = 2.12\text{ kW/L}$; $1\,\mu\mathrm{m}$ crosses $\ell_s/\delta_v = 0.142$) and **$a = 3\,\mu\mathrm{m}$** (low-power bus practical: $P_{\mathrm{dyn}} = 1.38\text{ W/L}$, $P_{\mathrm{bus}} = 23.1\text{ W/L}$, $4.11\times 10^{19}\text{ ops/s/L}$, gross **$1.55\times 10^{18}\text{ ops/J}$** at $2\text{ W}$ / $9.24\times 10^{17}\text{ ops/J}$ at $20\text{ W}$) down to **$a = 1\,\mu\mathrm{m}$** (continuum/acoustic floor: $Q_{\mathrm{3D}} = 26.2$, $S_3 = 96.8\%$, $P_{\mathrm{dyn}} = 181\text{ W/L}$, $P_{\mathrm{bus}} = 507\text{ W/L}$, gross **$4.83\times 10^{18}\text{ ops/J}$** at $2\text{ W}$ / $4.71\times 10^{18}\text{ ops/J}$ at $20\text{ W}$) in transparent **n-pentane**, where n-pentane's $45\times$ lower bulk modulus yields $55\text{--}173\times$ higher gross efficiency than mercury at $a = 1\text{--}3\,\mu\mathrm{m}$.

### 18.4 Multi-Channel Exact Cells at Micrometre Size

Carrying $N_{\mathrm{ch}} \in \{1, 3, 5, 7\}$ simultaneous odd longitudinal harmonics ($n = 1, 3, \dots, n_{\max} = 2 N_{\mathrm{ch}} - 1$) below $0.85\,f_\perp$ ($f_\perp = c_+ / (2 W)$, $W = \sqrt{\pi}\,a$) fixes the micro-guide length to $L(1) = 2a$ and $L(N_{\mathrm{ch}} > 1) = (2 N_{\mathrm{ch}} - 1)\,W / 0.85$ (`sim/s18_4_micro_wdm.py` $\to$ `data/s18_4_micro_wdm.json`, cross-checked in 3D FSI at $N_{\mathrm{ch}} = 5$). Because cell length grows as $(2 N_{\mathrm{ch}} - 1)$, both packing density ($\text{cells/L} \propto L^{-1}$) and gate rate ($1/T_{\mathrm{gate}} \propto L^{-1}$) shrink as $(2 N_{\mathrm{ch}} - 1)^{-1}$, giving the exact volumetric throughput scaling:
$$\frac{\text{ops/s/L}(N_{\mathrm{ch}})}{\text{ops/s/L}(1)} \propto \frac{N_{\mathrm{ch}}}{(2 N_{\mathrm{ch}} - 1)^2} = 1.000,\; 0.110,\; 0.057,\; 0.038 \quad (N_{\mathrm{ch}} = 1, 3, 5, 7).$$
Simultaneous multi-tone $2\omega_n$ parametric regeneration on a shared compliant wall patch requires peak wall-stiffness modulation $h_{\mathrm{coh}} = \sum_{k=1}^{N_{\mathrm{ch}}} h_{p, k}$ (coherent sum) or $h_{\mathrm{Sch}} = \max_t |\sum_k h_{p, k} \cos(2\omega_k t + \phi_k^{\mathrm{Sch}})|$ (Schroeder minimum-crest phases) below the $60\%$ elastic wall ceiling, together with unregenerated single-beat transfer $\ge 50\%$ and regenerated $S_3 \ge 95\%$ on every channel.

#### Table 18.4 — Multi-Channel Septum-Coupled Micro-Guide Pair ($N_{\mathrm{ch}} = 1, 3, 5, 7$ Odd Harmonics Below $0.85\,f_\perp$) at $a = 100\,\mu\mathrm{m}$, $a = 10\,\mu\mathrm{m}$, and Smallest Valid $a = 3\,\mu\mathrm{m}$ (`simulated`, $C_w = 4.0$, $f_{\mathrm{pack}} = 0.50$, $300\text{ K}$; Gross Ops/J Counts $P_{\mathrm{static}} + P_{\mathrm{dyn}} + P_{\mathrm{bus}}$)

| Size $a$ / Fluid | $N_{\mathrm{ch}}$ ($L$, $\mu\mathrm{m}$) | $T_{\mathrm{gate}}$ ($\mu\mathrm{s}$) | Per-Ch. 1-Beat Xfer (`min..max`) | Min $S_3$ Fid. ($\mathrm{BER}$) | Multi-Tone $2\omega$ Pump (`Coh` / `Schroeder` $\le 60\%$) | Cells/L | Ops/s/L (vs. 1-ch) | $P_{\mathrm{bus}}$ ($Q_{\mathrm{bus}}=10^4$) | Gross Ops/J ($2\text{ W}$ / $20\text{ W}$, incl. $P_{\mathrm{bus}}$) | Bus-Free Ops/J ($2\text{ W}$) | Valid Exact? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **$100\,\mu\mathrm{m}$, Hg** | **$1$** ($200$) | $0.828$ | $98.2\%$ | $98.8\%$ ($0$) | $8.0\%$ / $8.0\%$ | $3.98\times 10^7$ | **$4.81\times 10^{13}$** ($1.000\times$) | $0.91\text{ mW}$ | **$2.40\times 10^{13}$** / $2.40\times 10^{12}$ | $2.40\times 10^{13}$ | **YES** |
| $100\,\mu\mathrm{m}$, Hg | $3$ ($1{,}043$) | $4.314$ | $91.7\text{--}96.2\%$ | $97.6\%$ ($0$) | $24.0\%$ / $17.8\%$ | $7.63\times 10^6$ | $5.31\times 10^{12}$ ($0.110\times$) | $0.10\text{ mW}$ | $2.65\times 10^{12}$ / $2.65\times 10^{11}$ | $2.65\times 10^{12}$ | **YES** |
| $100\,\mu\mathrm{m}$, Hg | $5$ ($1{,}877$) | $7.766$ | $85.7\text{--}95.0\%$ | $96.0\%$ ($0$) | $40.0\%$ / $20.4\%$ | $4.24\times 10^6$ | $2.73\times 10^{12}$ ($0.057\times$) | $54\,\mu\mathrm{W}$ | $1.37\times 10^{12}$ / $1.37\times 10^{11}$ | $1.37\times 10^{12}$ | **YES** |
| $100\,\mu\mathrm{m}$, Hg | $7$ ($2{,}711$) | $11.217$ | $80.1\text{--}94.0\%$ | $94.5\%$ ($0$) | $56.0\%$ / $26.7\%$ | $2.94\times 10^6$ | $1.83\times 10^{12}$ ($0.038\times$) | $37\,\mu\mathrm{W}$ | $9.16\times 10^{11}$ / $9.16\times 10^{10}$ | $9.16\times 10^{11}$ | **NO** ($S_3 < 95\%$) |
| **$100\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$** | **$1$** ($200$) | $1.194$ | $97.0\%$ | $96.6\%$ ($0$) | $8.0\%$ / $8.0\%$ | $3.98\times 10^7$ | **$3.33\times 10^{13}$** ($1.000\times$) | $14\,\mu\mathrm{W}$ | **$1.67\times 10^{13}$** / $1.67\times 10^{12}$ | $1.67\times 10^{13}$ | **YES** |
| $100\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$ | $3$ ($1{,}043$) | $6.225$ | $85.6\text{--}93.3\%$ | $97.1\%$ ($0$) | $24.0\%$ / $17.8\%$ | $7.63\times 10^6$ | $3.68\times 10^{12}$ ($0.110\times$) | $1.6\,\mu\mathrm{W}$ | $1.84\times 10^{12}$ / $1.84\times 10^{11}$ | $1.84\times 10^{12}$ | **YES** |
| $100\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$ | $5$ ($1{,}877$) | $11.204$ | $75.7\text{--}91.2\%$ | $96.5\%$ ($0$) | $40.5\%$ / $20.7\%$ | $4.24\times 10^6$ | $1.89\times 10^{12}$ ($0.057\times$) | $0.83\,\mu\mathrm{W}$ | $9.46\times 10^{11}$ / $9.46\times 10^{10}$ | $9.46\times 10^{11}$ | **YES** |
| $100\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$ | $7$ ($2{,}711$) | $16.184$ | $66.9\text{--}89.5\%$ | $95.1\%$ ($0$) | $58.2\%$ / $27.9\%$ | $2.94\times 10^6$ | $1.27\times 10^{12}$ ($0.038\times$) | $0.56\,\mu\mathrm{W}$ | $6.35\times 10^{11}$ / $6.35\times 10^{10}$ | $6.35\times 10^{11}$ | **YES** |
| **$10\,\mu\mathrm{m}$, Hg** | **$1$** ($20.0$) | $0.083$ | $94.5\%$ | $99.3\%$ ($0$) | $8.0\%$ / $8.0\%$ | $3.98\times 10^{10}$ | **$4.81\times 10^{17}$** ($1.000\times$) | $22.7\text{ W}$ | **$1.94\times 10^{16}$** / $1.13\times 10^{16}$ | $2.39\times 10^{17}$ | **YES** |
| $10\,\mu\mathrm{m}$, Hg | $3$ ($104.3$) | $0.431$ | $76.1\text{--}88.5\%$ | $96.7\%$ ($0$) | $27.2\%$ / $18.8\%$ | $7.63\times 10^9$ | $5.31\times 10^{16}$ ($0.110\times$) | $2.55\text{ W}$ | $1.17\times 10^{16}$ / $2.35\times 10^{15}$ | $2.65\times 10^{16}$ | **YES** |
| $10\,\mu\mathrm{m}$, Hg | $5$ ($187.7$) | $0.777$ | $61.4\text{--}85.0\%$ | $95.9\%$ ($0$) | $47.5\%$ / $25.9\%$ | $4.24\times 10^9$ | $2.73\times 10^{16}$ ($0.057\times$) | $1.35\text{ W}$ | $8.15\times 10^{15}$ / $1.28\times 10^{15}$ | $1.36\times 10^{16}$ | **YES** |
| $10\,\mu\mathrm{m}$, Hg | $7$ ($271.1$) | $1.122$ | $49.5\text{--}82.3\%$ | $94.9\%$ ($0$) | $68.2\%$ / $35.0\%$ | $2.94\times 10^9$ | $1.83\times 10^{16}$ ($0.038\times$) | $0.92\text{ W}$ | $6.28\times 10^{15}$ / $8.76\times 10^{14}$ | $9.15\times 10^{15}$ | **NO** ($\eta<50\%$) |
| **$3\,\mu\mathrm{m}$, Hg** | **$1$** ($6.0$) | $0.025$ | $90.1\%$ | $95.3\%$ ($0$) | $9.6\%$ / $9.6\%$ | $1.47\times 10^{12}$ | **$5.94\times 10^{19}$** ($1.000\times$) | $1.93\text{ kW}$ | **$3.07\times 10^{16}$** / $3.04\times 10^{16}$ | $1.67\times 10^{19}$ | **YES** |
| $3\,\mu\mathrm{m}$, Hg | $3$ ($31.3$) | $0.129$ | $60.6\text{--}80.1\%$ | $95.8\%$ ($0$) | $41.4\%$ / $26.4\%$ | $2.83\times 10^{11}$ | $6.55\times 10^{18}$ ($0.110\times$) | $223\text{ W}$ | $2.90\times 10^{16}$ / $2.69\times 10^{16}$ | $2.68\times 10^{18}$ | **YES** |
| $3\,\mu\mathrm{m}$, Hg | $5$ ($56.3$) | $0.233$ | $40.9\text{--}74.4\%$ | $95.1\%$ ($0$) | $74.5\%$ / $43.0\%$ | $1.57\times 10^{11}$ | $3.37\times 10^{18}$ ($0.057\times$) | $118\text{ W}$ | $2.79\times 10^{16}$ / $2.43\times 10^{16}$ | $1.44\times 10^{18}$ | **NO** ($\eta<50\%$) |
| $3\,\mu\mathrm{m}$, Hg | $7$ ($81.3$) | $0.337$ | $27.7\text{--}70.2\%$ | $95.3\%$ ($0$) | $108.1\%$ / $60.1\%$ | $1.09\times 10^{11}$ | $2.26\times 10^{18}$ ($0.038\times$) | $80.6\text{ W}$ | $2.73\times 10^{16}$ / $2.24\times 10^{16}$ | $9.93\times 10^{17}$ | **NO** ($h>60\%$) |
| **$3\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$** | **$1$** ($6.0$) | $0.036$ | $83.3\%$ | $96.5\%$ ($0$) | $16.7\%$ / $16.7\%$ | $1.47\times 10^{12}$ | **$4.11\times 10^{19}$** ($1.000\times$) | $22.4\text{ W}$ | **$1.59\times 10^{18}$** / $9.38\times 10^{17}$ | $1.19\times 10^{19}$ | **YES** |
| $3\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$ | $3$ ($31.3$) | $0.187$ | $40.1\text{--}67.1\%$ | $95.4\%$ ($0$) | $74.7\%$ / $47.7\%$ | $2.83\times 10^{11}$ | $4.54\times 10^{18}$ ($0.110\times$) | $2.98\text{ W}$ | $8.36\times 10^{17}$ / $1.94\times 10^{17}$ | $1.85\times 10^{18}$ | **NO** ($\eta<50\%$) |
| $3\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$ | $5$ ($56.3$) | $0.336$ | $19.5\text{--}58.6\%$ | $95.4\%$ ($0$) | $134.9\%$ / $77.8\%$ | $1.57\times 10^{11}$ | $2.34\times 10^{18}$ ($0.057\times$) | $1.61\text{ W}$ | $5.95\times 10^{17}$ / $1.07\times 10^{17}$ | $1.01\times 10^{18}$ | **NO** ($h>60\%$) |
| $3\,\mu\mathrm{m}$, $\mathrm{C}_5\mathrm{H}_{12}$ | $7$ ($81.3$) | $0.486$ | $9.5\text{--}52.7\%$ | $95.7\%$ ($0$) | $196.2\%$ / $108.9\%$ | $1.09\times 10^{11}$ | $1.57\times 10^{18}$ ($0.038\times$) | $1.10\text{ W}$ | $4.68\times 10^{17}$ / $7.34\times 10^{16}$ | $6.97\times 10^{17}$ | **NO** ($h>60\%$) |

At micrometre scale, **single-channel ($N_{\mathrm{ch}} = 1$) short guide pairs lead in both volumetric throughput density and gross ops/J** across every size and liquid (outperforming $N_{\mathrm{ch}} = 3, 5, 7$ by $9.1\times$, $17.6\times$, and $26.3\times$ in ops/s/L and in static-limited gross ops/J at $a = 100\,\mu\mathrm{m}$; in the bus-limited $a = 3\,\mu\mathrm{m}$ mercury regime, $P_{\mathrm{bus}}$ scales down alongside ops/s/L so $N_{\mathrm{ch}} = 1$ leads $N_{\mathrm{ch}} = 3$ by $1.06\times$ at $3.07\times 10^{16}$ vs. $2.90\times 10^{16}\text{ ops/J}$ gross). At the smallest valid cell size ($a = 3\,\mu\mathrm{m}$), mercury supports up to $N_{\mathrm{ch}} = 3$ channels ($h_{\mathrm{Sch}} = 26.4\%$, $h_{\mathrm{coh}} = 41.4\% \le 60\%$) before $n = 9$ drops below $50\%$ single-beat transfer and $N_{\mathrm{ch}} = 7$ crosses the $60\%$ elastic wall ceiling even with Schroeder phasing ($60.1\%$); transparent n-pentane at $a = 3\,\mu\mathrm{m}$ is strictly single-channel ($N_{\mathrm{ch}} = 1$), while at $a = 10\,\mu\mathrm{m}$ ($N_{\mathrm{ch}} = 3$ pentane, $N_{\mathrm{ch}} = 5$ mercury) and $a = 100\,\mu\mathrm{m}$ ($N_{\mathrm{ch}} = 5$ mercury, $N_{\mathrm{ch}} = 7$ pentane) multi-channel operation stays valid whenever reducing physical vessel and optical-port count per bit is prioritized over peak volumetric density.

### 18.5 Itemization and Physical Floor of the Fixed $2\text{ W}$/L Static Power Budget

The fixed $2.0\text{ W}$/L integrated static power allowance of Section 16.4 (`1.0 W` master clock/PLL/driver plus `1.0 W` $64$-channel boundary readout and control in a getter-sealed $1\text{ L}$ vacuum shell; $20.0\text{ W}$ benchtop with active TEC and vacuum pump) decomposes into six concrete peripheral subsystems (`sim/s18_5_static_2w.py` $\to$ `data/s18_5_static_2w.json`), with a combined **physical subsystem floor of $33.0\text{ mW}$/L** ($60.6\times$ below $2.0\text{ W}$):

#### Table 18.5a — Itemized $2.0\text{ W}$/L Static Power Budget, $20\text{ W}$ Benchtop Budget, and Physical Floor per Subsystem (`simulated`, $300\text{ K}$)

| Peripheral Subsystem | What It Powers | Integrated $2\text{ W}$ Budget ($\text{mW}$) | Benchtop $20\text{ W}$ Budget ($\text{mW}$) | Physical Floor ($\text{mW}$) | Physical Basis of Floor |
|---|---|---:|---:|---:|---|
| **1. Master oscillator & PLL** | Phase-locked $f_{\mathrm{gate}}$ and $2\omega_0$ reference ($\sigma_\phi < 0.5^\circ$) | $250.0$ | $1{,}500.0$ | **$1.2$** | $Q=10^5$ MEMS/xtal osc. + CMOS frac-N PLL at $40\text{--}120\text{ MHz}$ ($-140\text{ dBc/Hz}$) |
| **2. Clock & $2\omega_0$ driver (quiescent)** | Class-E/resonant H-bridge bias & pre-driver for global clock tank | $750.0$ | $3{,}500.0$ | **$8.0$** | CMOS gate-charge + resonant Class-E quiescent bias (load $P_{\mathrm{bus}}$ tracked separately) |
| **3. Boundary optical readout ($64$ ch)** | CW probe laser(s), homodyne/heterodyne detectors & TIAs | $450.0$ | $3{,}000.0$ | **$15.3$** | Shot-noise optical power at $\mathrm{SNR}=10$ ($0.3\text{ mW}$, §18.6) + laser threshold & TIA ($15.0\text{ mW}$) |
| **4. Boundary control & input ($64$ ch)** | Edge-cell excitation & pre-gate control-bit steering DACs | $200.0$ | $2{,}000.0$ | **$3.5$** | $64$-ch low-swing capacitive DAC drivers ($50\text{ fF}$/ch @ $60\text{ MHz}$) |
| **5. Thermal sense & frequency track** | Getter-sealed $1\text{ mPa}$ shell temp sensor & PLL $c_0(T)$ tracking | $150.0$ | $8{,}000.0$ | **$0.5$** | Passive vacuum shell + RTD/bandgap ($0.1\text{ mW}$) + digital PLL trim ($0.4\text{ mW}$; $20\text{ W}$ adds TEC/pump) |
| **6. Host digital I/F & DC-DC** | Sequencing FSM, host serial I/O & buck/LDO conversion loss | $200.0$ | $2{,}000.0$ | **$4.5$** | Low-power ASIC sequencer ($3.0\text{ mW}$) + $95\%$ sync buck overhead ($1.5\text{ mW}$) |
| **Total Static Power ($1\text{ L}$)** | **All load-independent peripherals** | **$2{,}000.0$** | **$20{,}000.0$** | **$33.0$** | **$60.6\times$ reduction from $2\text{ W}$ integrated module** |

#### Table 18.5b — Gross Ops/J (Counting $P_{\mathrm{static}} + P_{\mathrm{dyn}} + P_{\mathrm{bus}}$) and Bus-Free Ops/J Against Static Power ($P_{\mathrm{static}} = 33\text{ mW} \to 100\text{ W}$) for the Smallest Valid Exact Arrays of Section 18.3 (`simulated`, $300\text{ K}$)

| Static Power $P_{\mathrm{static}}$ | Hg $3\,\mu\mathrm{m}$ Gross ($P_{\mathrm{bus}}=2.12\text{ kW}$) | $\mathrm{C}_5\mathrm{H}_{12}$ $3\,\mu\mathrm{m}$ Gross ($P_{\mathrm{bus}}=23.1\text{ W}$) | $\mathrm{C}_5\mathrm{H}_{12}$ $1\,\mu\mathrm{m}$ Gross ($P_{\mathrm{bus}}=507\text{ W}$) | Hg $10\,\mu\mathrm{m}$ Gross ($P_{\mathrm{bus}}=22.7\text{ W}$) | Hg $3\,\mu\mathrm{m}$ Bus-Free | $\mathrm{C}_5\mathrm{H}_{12}$ $3\,\mu\mathrm{m}$ Bus-Free | $\mathrm{C}_5\mathrm{H}_{12}$ $1\,\mu\mathrm{m}$ Bus-Free | Hg $10\,\mu\mathrm{m}$ Bus-Free |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$33.0\text{ mW}$ (Floor)** | **$2.80\times 10^{16}$** | **$1.68\times 10^{18}$** | **$4.84\times 10^{18}$** | **$2.11\times 10^{16}$** | $4.03\times 10^{19}$ | $2.90\times 10^{19}$ | $1.84\times 10^{19}$ | $1.15\times 10^{19}$ |
| $0.10\text{ W}$ | $2.80\times 10^{16}$ | $1.67\times 10^{18}$ | $4.84\times 10^{18}$ | $2.11\times 10^{16}$ | $3.85\times 10^{19}$ | $2.77\times 10^{19}$ | $1.84\times 10^{19}$ | $4.42\times 10^{18}$ |
| $0.50\text{ W}$ | $2.80\times 10^{16}$ | $1.65\times 10^{18}$ | $4.84\times 10^{18}$ | $2.07\times 10^{16}$ | $3.06\times 10^{19}$ | $2.18\times 10^{19}$ | $1.84\times 10^{19}$ | $9.44\times 10^{17}$ |
| **$2.00\text{ W}$ (Integrated)** | **$2.80\times 10^{16}$** | **$1.55\times 10^{18}$** | **$4.83\times 10^{18}$** | **$1.94\times 10^{16}$** | $1.72\times 10^{19}$ | $1.22\times 10^{19}$ | $1.82\times 10^{19}$ | $2.39\times 10^{17}$ |
| **$20.0\text{ W}$ (Benchtop)** | $2.77\times 10^{16}$ | $9.24\times 10^{17}$ | $4.71\times 10^{18}$ | $1.13\times 10^{16}$ | $2.77\times 10^{18}$ | $1.92\times 10^{18}$ | $1.66\times 10^{19}$ | $2.40\times 10^{16}$ |
| $100.0\text{ W}$ | $2.67\times 10^{16}$ | $3.30\times 10^{17}$ | $4.23\times 10^{18}$ | $3.92\times 10^{15}$ | $5.85\times 10^{17}$ | $4.06\times 10^{17}$ | $1.19\times 10^{19}$ | $4.80\times 10^{15}$ |

Counting every watt ($P_{\mathrm{static}} + P_{\mathrm{dyn}} + P_{\mathrm{bus}}$), external $Q_{\mathrm{bus}} = 10^4$ clock-bus loss ($22.7\text{ W/L}$ at $10\,\mu\mathrm{m}$ Hg, $2.12\text{ kW/L}$ at $3\,\mu\mathrm{m}$ Hg, $23.1\text{ W/L}$ at $3\,\mu\mathrm{m}$ $\mathrm{C}_5\mathrm{H}_{12}$, $507\text{ W/L}$ at $1\,\mu\mathrm{m}$ $\mathrm{C}_5\mathrm{H}_{12}$) dominates the smallest valid arrays, so lowering static power from $2.0\text{ W}$ to the **$33.0\text{ mW}$ floor** increases gross efficiency by $8.1\%$ in $3\,\mu\mathrm{m}$ n-pentane (**$1.55\times 10^{18} \to 1.68\times 10^{18}\text{ ops/J}$** gross), $8.7\%$ in $10\,\mu\mathrm{m}$ mercury (**$1.94\times 10^{16} \to 2.11\times 10^{16}\text{ ops/J}$** gross), and $< 0.3\%$ in $3\,\mu\mathrm{m}$ mercury (**$2.80\times 10^{16}\text{ ops/J}$** gross) and $1\,\mu\mathrm{m}$ n-pentane (**$4.84\times 10^{18}\text{ ops/J}$** gross). In the bus-free limit (on-chip resonant clock recovery without external bus dissipation), cutting static power from $2.0\text{ W}$ to $33.0\text{ mW}$ lifts bus-free efficiency by $2.34\text{--}2.39\times$ at $3\,\mu\mathrm{m}$ ($4.03\times 10^{19}\text{ ops/J}$ Hg, $2.90\times 10^{19}\text{ ops/J}$ n-pentane) and $48.1\times$ at $10\,\mu\mathrm{m}$ mercury ($2.39\times 10^{17} \to 1.15\times 10^{19}\text{ ops/J}$).

### 18.6 Optical I/O for the Micrometre Exact-Answer Array

Because liquid mercury is optically opaque, optical readout of the mercury exact-answer cells of Section 18.3 uses a **vacuum-gap micro-Fabry-Perot interferometer** ($\lambda = 1550\text{ nm}$ telecom C+L band, finesse $\mathcal{F} = 30{,}000$) reflecting off the dry outer face of the compliant silicon wall or septum, converting uniform wall displacement $w_0 = C_{\mathrm{wall}} p_0 / A_w$ into cavity phase modulation $\Delta\phi_{\mathrm{FP}} = (8 \mathcal{F} / \lambda)\,w_0$ with zero liquid optical absorption (`sim/s18_6_optical_io.py` $\to$ `data/s18_6_optical_io.json`). For transparent n-pentane, optical readout uses the photoelastic refractive-index shift $\Delta n = (\partial n / \partial P)_S\,p_0$ ($(\partial n / \partial P)_S = 6.33\times 10^{-10}\text{ Pa}^{-1}$) across path $L_{\mathrm{opt}} = W = \sqrt{\pi}\,a$ at $\lambda = 532\text{ nm}$ ($\alpha_{\mathrm{opt}} = 0.02\text{ m}^{-1}$) or telecom $\lambda = 1550\text{ nm}$ ($\alpha_{\mathrm{opt}} = 2.0\text{ m}^{-1}$). Shot-noise-limited homodyne readout at $\mathrm{SNR} = 10$ requires $N_{\mathrm{ph}} = (10 / (2\,\Delta\phi_{\mathrm{FP}}))^2$ photons.

#### Table 18.6a — Shot-Noise-Limited Optical Readout Sensitivity at $E_0 = 50\,k_B T$ ($\mathrm{SNR} = 10$, $\mathcal{F} = 30{,}000$) for the Section 18.3 Exact-Answer Cells (`simulated`, $C_w = 4.0$, $300\text{ K}$)

| Exact Cell & Readout Mode | $p_0$ ($\text{Pa}$) | Signal ($w_0$ or $\Delta n$) | Cavity $\Delta\phi_{\mathrm{FP}}$ ($\text{rad}$) | Photons $N_{\mathrm{ph}}$ ($\mathrm{SNR}=10$) | Optical Energy ($\text{aJ}$ / $k_B T \ln 2$) | Perturbation (Back-Action $\Delta E/E_0$ or $\Delta T$) |
|---|---:|---:|---:|---:|---:|---:|
| **Hg $a=100\,\mu\mathrm{m}$ — Interf. $1550\text{ nm}$** | $15.3$ | $w_0 = 0.286\text{ pm}$ | $0.0443$ | $12{,}736$ | $1{,}632\text{ aJ}$ ($5.69\times 10^5$) | $\Delta E_{\mathrm{BA}}/E_0 = 5.6\times 10^{-16}$ |
| **Hg $a=30\,\mu\mathrm{m}$ — Interf. $1550\text{ nm}$** | $93.2$ | $w_0 = 0.522\text{ pm}$ | $0.0809$ | $3{,}821$ | $489.7\text{ aJ}$ ($1.71\times 10^5$) | $\Delta E_{\mathrm{BA}}/E_0 = 6.2\times 10^{-15}$ |
| **Hg $a=10\,\mu\mathrm{m}$ — Interf. $1550\text{ nm}$** | $484.2$ | $w_0 = 0.905\text{ pm}$ | $0.1401$ | **$1{,}274$** | **$163.2\text{ aJ}$** ($5.69\times 10^4$) | $\Delta E_{\mathrm{BA}}/E_0 = 5.6\times 10^{-14}$ |
| **Hg $a=3\,\mu\mathrm{m}$ — Interf. $1550\text{ nm}$** | **$2{,}947$** | **$w_0 = 1.652\text{ pm}$** | **$0.2558$** | **$382$** | **$49.0\text{ aJ}$** ($1.71\times 10^4$) | **$\Delta E_{\mathrm{BA}}/E_0 = 6.2\times 10^{-13}$** |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=100\,\mu\mathrm{m}$ — Photoel. $532\text{ nm}$** | $2.3$ | $\Delta n = 1.44\times 10^{-9}$ | $0.0575$ | $7{,}552$ | $2{,}820\text{ aJ}$ ($9.82\times 10^5$) | $\Delta T = 2.1\times 10^{-11}\text{ K}$ |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=10\,\mu\mathrm{m}$ — Photoel. $532\text{ nm}$** | $71.9$ | $\Delta n = 4.55\times 10^{-8}$ | $0.1819$ | $755$ | $282.0\text{ aJ}$ ($9.82\times 10^4$) | $\Delta T = 2.1\times 10^{-10}\text{ K}$ |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=3\,\mu\mathrm{m}$ — Photoel. $532\text{ nm}$** | $437.5$ | $\Delta n = 2.77\times 10^{-7}$ | **$0.3322$** | **$227$** | **$84.6\text{ aJ}$** ($2.95\times 10^4$) | **$\Delta T = 7.0\times 10^{-10}\text{ K}$** |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=3\,\mu\mathrm{m}$ — Photoel. $1550\text{ nm}$** | $437.5$ | $\Delta n = 2.77\times 10^{-7}$ | $0.1140$ | $1{,}923$ | $246.5\text{ aJ}$ ($8.59\times 10^4$) | $\Delta T = 2.1\times 10^{-7}\text{ K}$ |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=1\,\mu\mathrm{m}$ — Photoel. $532\text{ nm}$** | **$2{,}273$** | **$\Delta n = 1.44\times 10^{-6}$** | **$0.5753$** | **$75.5$** | **$28.2\text{ aJ}$** ($9.82\times 10^3$) | **$\Delta T = 2.1\times 10^{-9}\text{ K}$** |

#### Table 18.6b — Wavelength $\times$ Acoustic Multiplexed Channels per Optical Fibre (Telecom C+L Band $11.5\text{ THz}$: $100\text{ GHz}$ / $25\text{ GHz}$ DWDM Grid $\times$ Valid $N_{\mathrm{ch}}$ of Section 18.4, `simulated`)

| Exact Array Configuration | Valid Acoustic Channels $N_{\mathrm{ch}}$ | DWDM Wavelengths $M_\lambda$ ($100\text{ GHz}$ / $25\text{ GHz}$) | Total Channels per Fibre ($M_\lambda \times N_{\mathrm{ch}}$) | Aggregate Fibre Readout Rate ($25\text{ GHz}$ Grid) |
|---|---:|---:|---:|---:|
| **Hg $a=3\,\mu\mathrm{m}$ (peak density, 1-ch)** | $1$ | $115$ / $460$ | **$115$** / **$460$** | **$18.5\text{ Gops/s}$/fibre** |
| **Hg $a=3\,\mu\mathrm{m}$ (max WDM, 3-ch)** | $3$ | $115$ / $460$ | **$345$** / **$1{,}380$** | $10.7\text{ Gops/s}$/fibre |
| **Hg $a=10\,\mu\mathrm{m}$ (low-bus WDM, 5-ch)** | $5$ | $115$ / $460$ | **$575$** / **$2{,}300$** | $2.96\text{ Gops/s}$/fibre |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=3\,\mu\mathrm{m}$ (transparent, 1-ch)** | $1$ | $115$ / $460$ | **$115$** / **$460$** | **$12.8\text{ Gops/s}$/fibre** |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=10\,\mu\mathrm{m}$ (transparent WDM, 3-ch)** | $3$ | $115$ / $460$ | **$345$** / **$1{,}380$** | $2.22\text{ Gops/s}$/fibre |
| **$\mathrm{C}_5\mathrm{H}_{12}$ $a=100\,\mu\mathrm{m}$ (transparent WDM, 7-ch)** | $7$ | $115$ / $460$ | **$805$** / **$3{,}220$** | $0.20\text{ Gops/s}$/fibre |

At the smallest valid exact cell size ($a = 3\,\mu\mathrm{m}$), vacuum-gap interferometric wall readout on opaque mercury achieves $\mathrm{SNR} = 10$ with **$382$ telecom photons ($49.0\text{ aJ}$)** and radiation-pressure back-action $6.2\times 10^{-13}\,E_0$, outperforming photoelastic readout in transparent n-pentane at the same size (**$227$ visible $532\text{ nm}$ photons = $84.6\text{ aJ}$**; **$1{,}923$ telecom $1550\text{ nm}$ photons = $246.5\text{ aJ}$**) because the reflective wall cavity operates in vacuum with zero liquid absorption in the C+L band. Across a single telecom fibre ($25\text{ GHz}$ DWDM grid, $460$ wavelengths), boundary readout multiplexes **$460$ channels ($18.5\text{ Gops/s}$)** for the peak-density single-channel $3\,\mu\mathrm{m}$ mercury array and up to **$1{,}380\text{--}3{,}220$ channels** for multi-channel micro-guides.
