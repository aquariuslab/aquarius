# Aquarius Matched-Width Bit-Sliced Engine: Measured Results

1.1× the speed and energy efficiency of matched-width native code, Tesla T4, measured.

Measured on 1× and 2× NVIDIA Tesla T4 GPUs under the full NVML board energy protocol ([results/bench_full_results.json](results/bench_full_results.json), [results/bench_particles_results.json](results/bench_particles_results.json)).

## Hardware and Protocol

- **Hardware:** `2 × NVIDIA Tesla T4` (Turing `sm_75`, 40 SMs / 2,560 INT32 + 2,560 FP32 cores per card, 70 W TDP, 16 GB GDDR6 per card), CUDA `13.0`, PyTorch `2.11.0+cu130`.
- **NVML Energy Protocol:** Matches [../REPORT.md](../REPORT.md) identically: hardware board energy read directly via NVML `nvmlDeviceGetTotalEnergyConsumption` (`libnvidia-ml.so.1`, mJ) before and after every run; P0 CUDA-context idle baseline measured for `65.0 s` before each repeat (`3` repeats); every active benchmark held `≥ 62 s` per repeat (`3` repeats), idle energy `P_idle × dt` subtracted from each repeat's gross board energy.
- **Idle Baselines (3 repeats × 65.0 s, P0 CUDA-context idle):**
  - Logic and AQ-8R session: GPU 0 = **`29.27 ± 1.38 W`**, GPU 1 = **`28.60 ± 1.23 W`**, Combined `2 × T4` = **`57.87 ± 2.60 W`**.
  - Fused particle session: GPU 0 = **`28.16 ± 1.03 W`**, GPU 1 = **`29.59 ± 1.21 W`**, Combined `2 × T4` = **`57.76 ± 2.24 W`**.

## Summary vs. Baseline

| Engine & Tier | Hardware | Throughput | Net Efficiency (Idle-Subtracted) | Gain vs. Baseline |
|---|---|---:|---:|---:|
| **Baseline Way 2** (200-junc Fib, FP32 table loop) | 1× T4 | `2.390 × 10⁸` ticks/s (`1.109 × 10¹¹` je/s) | `6.671 × 10⁶` ticks/J (`3.095 × 10⁹` je/J) | 1.0× (Fib baseline) |
| **Fib Strict-464** (literal 1 `lop3.b32`/junction, 32-wide) | 1× T4 | **`1.019 × 10¹⁴` je/s** (`2.196 × 10¹¹` ticks/s) | **`2.815 × 10¹²` je/J** (`6.067 × 10⁹` ticks/J) | **`919.0×`** speed / **`909.5×`** eff. |
| **Fib Strict-464** (literal 1 `lop3.b32`/junction, 32-wide) | 2× T4 | **`2.040 × 10¹⁴` je/s** (`4.397 × 10¹¹` ticks/s) | **`2.808 × 10¹²` je/J** | **`1,840×`** speed |
| **Fib LUT-3 Netlist** (automated `k=3` mapper, 16 `lop3`/32m) | 1× T4 | **`5.428 × 10¹²` ticks/s** | **`1.445 × 10¹¹` ticks/J** (`1.11×` bit-sliced native) | **`22,709×`** ticks/s / **`21,653×`** ticks/J |
| **Fib LUT-3 Netlist** (automated `k=3` mapper, 16 `lop3`/32m) | 2× T4 | **`1.084 × 10¹³` ticks/s** | **`1.456 × 10¹¹` ticks/J** (`1.09×` bit-sliced native) | **`45,347×`** ticks/s / **`21,819×`** ticks/J |
| **AQ-8R 180,737-junc** (Strict 1 `lop3`/NAND, 64-wide) | 1× T4 | **`4.031 × 10¹³` je/s** (`2.231 × 10⁸` cyc/s) | **`1.028 × 10¹²` je/J** | **`363.5×`** je/s vs Fib baseline |
| **AQ-8R 180,737-junc** (Strict 1 `lop3`/NAND, 64-wide) | 2× T4 | **`8.066 × 10¹³` je/s** (`4.463 × 10⁸` cyc/s) | **`1.026 × 10¹²` je/J** | **`727.4×`** je/s vs Fib baseline |
| **AQ-8R 180,737-junc** (Compiled `LOP3` MUXes, 64-wide) | 2× T4 | **`9.620 × 10¹³` je/s** (`5.323 × 10⁸` cyc/s) | **`1.246 × 10¹²` je/J** | **`867.5×`** je/s vs Fib baseline |
| **Baseline Particles (`job_particles`)** | 1× T4 | `7.000 × 10⁹` upd/s *(adv)* / `2.605 × 10⁹` *(R/W)* | `6.841 × 10⁷` net bits/J (`T=1`, `K=2`) | 1.0× (Particle baseline) |
| **Fused Particles (`rw1`, `K=12` 12-Branch, `T=1`)** | 1× T4 | **`3.664 × 10¹⁰` upd/s** | **`3.371 × 10⁹` net bits/J** | **`5.23×`** upd/s / **`49.3×`** bits/J |
| **Fused Particles (`rw1`, `K=12` 12-Branch, `T=1`)** | 2× T4 | **`7.229 × 10¹⁰` upd/s** | **`3.431 × 10⁹` net bits/J** | **`10.3×`** upd/s / **`50.2×`** bits/J |
| **Fused Particles (Multi-Step Advance + 3D Integral)** | 1× / 2× T4 | **`8.253 × 10¹⁰`** / **`1.602 × 10¹¹` upd/s** | **`2.122 × 10⁹`** net upd/J | **`11.8×`** / **`22.9×`** upd/s |

## 1. 200-Junction Fibonacci Machine: Bit-Sliced Aquarius vs. Matched-Width Bit-Sliced Native

Every row uses the exact same `M = 1,048,576` independent machines per GPU (`W = 32,768` words, 32 distinct initial Fibonacci offsets `(F(l), F(l+1)) mod 256` per word; `M = 2,097,152` on `2× T4`), identical `nvcc -O3 -arch=sm_75` flags, identical 3 × ≥62 s idle-subtracted NVML protocol, and exact `F(offset + k) mod 256` verification across every machine at every ~10.5 s checkpoint (plus post-run FP32 Theorem A10 audit across all `200 × M` junctions on every Aquarius kernel: **`0` mismatches across all runs**).

### 1× Tesla T4 (GPU 0, `M = 1,048,576` machines)

| Width | Kernel | Machine-Ticks / s (Mean ± Stdev) | Junction Evals / s (`× 464` or literal) | Net Machine-Ticks / J (Mean ± Stdev) | Net Junction Evals / J | Gross / Net Power (W) | vs. Matched-Width Native (ticks/s / ticks/J) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **32** | Native bit-sliced 8-bit ripple adder | **4.701 × 10¹²** ± 8.99 × 10¹⁰ | — | **1.298 × 10¹¹** ± 1.89 × 10⁹ | — | 65.50 / 36.23 | 1.00× / 1.00× |
| **32** | Aquarius LUT-3 netlist (`16 lop3`/tick) | **5.223 × 10¹²** ± 8.75 × 10⁹ | `2.423 × 10¹⁵` | **1.445 × 10¹¹** ± 5.45 × 10⁹ | `6.703 × 10¹³` | 65.46 / 36.19 | **1.11×** / **1.11×** |
| **32** | Aquarius Compiled O3 netlist | **3.554 × 10¹²** ± 5.55 × 10⁹ | `1.649 × 10¹⁵` | **9.619 × 10¹⁰** ± 3.48 × 10⁹ | `4.463 × 10¹³` | 66.25 / 36.98 | 0.756× / 0.741× |
| **32** | Aquarius Strict-464 (`464 lop3`/tick) | **2.196 × 10¹¹** ± 4.20 × 10⁸ | `1.019 × 10¹⁴` | **6.067 × 10⁹** ± 2.43 × 10⁸ | `2.815 × 10¹²` | 65.51 / 36.24 | 0.047× / 0.047× |
| **64** | Native bit-sliced 8-bit ripple adder | **4.749 × 10¹²** ± 2.30 × 10¹⁰ | — | **1.250 × 10¹¹** ± 4.72 × 10⁹ | — | 67.29 / 38.02 | 1.00× / 1.00× |
| **64** | Aquarius LUT-3 netlist (`16 lop3`/word) | **5.428 × 10¹²** ± 9.25 × 10⁹ | `2.518 × 10¹⁵` | **1.410 × 10¹¹** ± 4.95 × 10⁹ | `6.542 × 10¹³` | 67.79 / 38.53 | **1.14×** / **1.13×** |
| **64** | Aquarius Compiled O3 netlist | **2.742 × 10¹²** ± 2.48 × 10⁹ | `1.272 × 10¹⁵` | **7.102 × 10¹⁰** ± 2.44 × 10⁹ | `3.295 × 10¹³` | 67.91 / 38.64 | 0.577× / 0.568× |
| **64** | Aquarius Strict-464 (`464 lop3`/word) | **2.151 × 10¹¹** ± 3.22 × 10⁸ | `9.978 × 10¹³` | **5.927 × 10⁹** ± 2.57 × 10⁸ | `2.750 × 10¹²` | 65.60 / 36.33 | 0.045× / 0.047× |
| **128** | Native bit-sliced 8-bit ripple adder | **4.790 × 10¹²** ± 6.31 × 10⁹ | — | **1.250 × 10¹¹** ± 4.45 × 10⁹ | — | 67.61 / 38.34 | 1.00× / 1.00× |
| **128** | Aquarius LUT-3 netlist (`16 lop3`/word) | **5.416 × 10¹²** ± 6.99 × 10⁹ | `2.513 × 10¹⁵` | **1.418 × 10¹¹** ± 5.08 × 10⁹ | `6.579 × 10¹³` | 67.50 / 38.23 | **1.13×** / **1.13×** |

### 2× Tesla T4 (GPU 0 + GPU 1, `M = 2,097,152` machines)

| Width | Kernel | Machine-Ticks / s (Mean ± Stdev) | Junction Evals / s (`× 464` or literal) | Net Machine-Ticks / J (Mean ± Stdev) | Net Junction Evals / J | Gross / Net Power (W) | vs. Matched-Width Native (ticks/s / ticks/J) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **32** | Native bit-sliced 8-bit ripple adder | **9.364 × 10¹²** ± 2.90 × 10⁹ | — | **1.334 × 10¹¹** ± 4.94 × 10⁹ | — | 128.13 / 70.26 | 1.00× / 1.00× |
| **32** | Aquarius LUT-3 netlist (`16 lop3`/tick) | **1.044 × 10¹³** ± 1.15 × 10¹⁰ | `4.846 × 10¹⁵` | **1.456 × 10¹¹** ± 5.01 × 10⁹ | `6.754 × 10¹³` | 129.68 / 71.81 | **1.12×** / **1.09×** |
| **32** | Aquarius Compiled O3 netlist | **7.092 × 10¹²** ± 1.07 × 10¹⁰ | `3.291 × 10¹⁵` | **9.717 × 10¹⁰** ± 3.41 × 10⁹ | `4.509 × 10¹³` | 130.91 / 73.05 | 0.757× / 0.728× |
| **32** | Aquarius Strict-464 (`464 lop3`/tick) | **4.397 × 10¹¹** ± 7.18 × 10⁸ | `2.040 × 10¹⁴` | **6.051 × 10⁹** ± 2.04 × 10⁸ | `2.808 × 10¹²` | 130.59 / 72.72 | 0.047× / 0.045× |
| **64** | Native bit-sliced 8-bit ripple adder | **9.476 × 10¹²** ± 5.61 × 10⁹ | — | **1.246 × 10¹¹** ± 4.24 × 10⁹ | — | 133.97 / 76.10 | 1.00× / 1.00× |
| **64** | Aquarius LUT-3 netlist (`16 lop3`/word) | **1.083 × 10¹³** ± 3.92 × 10¹⁰ | `5.026 × 10¹⁵` | **1.406 × 10¹¹** ± 4.34 × 10⁹ | `6.525 × 10¹³` | 134.94 / 77.08 | **1.14×** / **1.13×** |
| **64** | Aquarius Compiled O3 netlist | **5.486 × 10¹²** ± 6.83 × 10⁹ | `2.545 × 10¹⁵` | **7.039 × 10¹⁰** ± 2.20 × 10⁹ | `3.266 × 10¹³` | 135.86 / 77.99 | 0.579× / 0.565× |
| **64** | Aquarius Strict-464 (`464 lop3`/word) | **4.296 × 10¹¹** ± 5.79 × 10⁸ | `1.993 × 10¹⁴` | **5.911 × 10⁹** ± 2.03 × 10⁸ | `2.743 × 10¹²` | 130.61 / 72.74 | 0.045× / 0.047× |
| **128** | Native bit-sliced 8-bit ripple adder | **9.599 × 10¹²** ± 1.31 × 10⁹ | — | **1.243 × 10¹¹** ± 4.29 × 10⁹ | — | 135.17 / 77.30 | 1.00× / 1.00× |
| **128** | Aquarius LUT-3 netlist (`16 lop3`/word) | **1.084 × 10¹³** ± 1.97 × 10⁹ | `5.029 × 10¹⁵` | **1.405 × 10¹¹** ± 4.88 × 10⁹ | `6.521 × 10¹³` | 135.05 / 77.18 | **1.13×** / **1.13×** |

**Cause of the 1.11× to 1.14× throughput and 1.09× to 1.13× energy ratio at widths 32, 64, and 128:** In SASS (`cuobjdump -sass`), `nvcc -O3` compiles the plain C bitwise ripple adder `fib_native_bs32` to `163` `LOP3` ops per 8 unrolled ticks (`20.4` ops/tick, `74` registers, 75% SM occupancy), while the automated `k=3` feasible-cut LUT-3 mapper maps the 72-junction adder DAG onto `16` single-cycle `LOP3.B32` instructions per tick (`64` registers, `0` spills, 100% SM occupancy). Meanwhile, the **Strict-464** kernel executes all `464` literal `lop3.b32 0x3f` (`~(a & b)`) junction evaluations per tick with zero gate fusion or elision, reaching **`1.019 × 10¹⁴` literal junction evals/s** on `1× T4` (`919×` baseline) and **`2.040 × 10¹⁴` literal junction evals/s** on `2× T4` (`1,839×` baseline) at **`2.815 × 10¹²` net literal junction evals/J** (`909×` baseline).

## 2. Complete 180,737-Junction AQ-8R General-Purpose Computer

Every AQ-8R cycle executes all `180,737` Theorem A10/A13 junctions (`2,391` CPU Core + `163,776` `16 × U_11` Field ROM + `14,570` 240-byte Junction RAM) using block-cooperative 64-wide bit-slicing (`256` threads/block = `64` independent AQ-8R computers/block, `320` groups = `10,240` simultaneous AQ-8R computers per GPU, `20,480` on `2× T4`). The 4 KB Field ROM is preloaded permanently into 4 registers per thread (`0` global/shared ROM traffic during execution), combinational DAG tables use coalesced `__ldg()` L1/TEX reads, and all 6 AQ-8R kernels compile with **`0` bytes stack frame and `0` local memory spills (`STL=0, LDL=0`)**.

- **1,000-Program Differential Exactness Gate (`aq8r_diff_1000.bin.gz`):** `1,000` randomized programs (`seed = 20261128`, `28` instructions + `HALT` + `8` RX bytes) × `24` cycles = `24,000` cycle snapshots; every register `R0..R3`, `PC`, 4-entry hardware stack, `Z`, `C`, `HALT`, and all `240` RAM bytes compared every cycle against `Aq8rRefMachine` and `Aq8rJunctionMachine`: **`0` mismatches** on both CPU (`62.1 ms`) and Tesla T4 GPU (`6.01 ms` strict, `4.57 ms` compiled).

| Configuration | Hardware | Full AQ-8R Cycles / s (Mean ± Stdev) | Junction Evals / s (`× 180,737`) | Net AQ-8R Cycles / J | Net Junction Evals / J | Gross / Net Power (W) | Gain vs. Fib Baseline (`je/s` / `je/J`) |
|---|---|---:|---:|---:|---:|---:|---:|
| AQ-8R Strict (`lop3 0x3f` per NAND) | 1× T4 | **2.231 × 10⁸** ± 5.95 × 10⁵ | **4.031 × 10¹³** | **5.690 × 10⁶** | **1.028 × 10¹²** ± 3.38 × 10¹⁰ | 68.50 / 39.23 | **363.5×** / **332.2×** |
| AQ-8R Compiled (`lop3 0xca` MUXes) | 1× T4 | **2.662 × 10⁸** ± 9.33 × 10⁴ | **4.811 × 10¹³** | **6.689 × 10⁶** | **1.209 × 10¹²** ± 4.36 × 10¹⁰ | 69.10 / 39.83 | **433.8×** / **390.6×** |
| AQ-8R Strict (`lop3 0x3f` per NAND) | 2× T4 | **4.463 × 10⁸** ± 4.46 × 10⁵ | **8.066 × 10¹³** | **5.675 × 10⁶** | **1.026 × 10¹²** ± 3.37 × 10¹⁰ | 136.57 / 78.70 | **727.4×** / **331.4×** |
| AQ-8R Compiled (`lop3 0xca` MUXes) | 2× T4 | **5.323 × 10⁸** ± 3.15 × 10⁵ | **9.620 × 10¹³** | **6.895 × 10⁶** | **1.246 × 10¹²** ± 4.01 × 10¹⁰ | 135.13 / 77.26 | **867.5×** / **402.6×** |

## 3. Custom Fused Aquarius Exact-Circulation Particle Engine

Custom single-pass CUDA kernels ([`particles_fused.cu`](particles_fused.cu)) fuse write, exact rational-closure 3D circulation advance, and 3D geometric read and verification in registers (`N = 983,040` particles/GPU = `60 × 32 × 512`, `1,920` blocks = `24` full SM waves on T4; `N = 1,966,080` on `2× T4`). Measured results are stored in [`results/bench_particles_results.json`](results/bench_particles_results.json).

- **Architecture and Occupancy:** One `(shell, vessel)` pair per 512-thread block covering all 5 rational shells (`n ∈ {16, 15, 14, 13, 12}`) × 12 vessels on `Z/12Z` uniformly; precomputed `float2 {val, slope}` inverse-phase `θ(ψ)` and forward-phase `ψ(θ)` tables (`2,048` entries = `16,384 B` each) in shared memory (single `LDS.64` per lookup, `64 KB` smem carveout on Turing → **`2` blocks/SM = `1,024` threads/SM = `100.0%` SM occupancy** on all 6 kernels); branchless degree-9 minimax `atan2_fast_pos` (`< 1.2 × 10⁻⁵ rad` max error, `> 20,000×` margin for `K = 12`); `29–32` registers, **`0` stack frame, `0` spills (`STL=0, LDL=0`), `0` math `CALL`s**.
- **Anti-DCE and SASS Verification:** Both kernels compile to single stride-1 loops (`IADD3 ... +1`) with an inline-asm 3D fence (`barrier_3d`) preventing ring-transform cancellation. In `particles_fused_rw1_kernel`, every cycle rotates `s = (s_rec + 1) % K` (true loop-carried dependency; `7` `MUFU` + `2` `LDS.64` per step). In `particles_fused_advance_only_kernel`, `#pragma unroll 1` plus a live 3D trajectory sum (`sum_x += xw; sum_y += yw; sum_z += zl;` materialized to `out_chk`) forces all `5` `MUFU` + `1` `LDS.64` ops on every step (`T = 1,000` CPU cross-check across all 60 `(shell, vessel)` pairs: `max_pos_err ≤ 1.27 × 10⁻⁵`, `max_chk_rel_err ≤ 7.03 × 10⁻⁷`).
- **Exactness Gate:** **`0` errors** across **`6.805 × 10¹³` fused write-advance-read state checks** and **`1.398 × 10¹⁴` multi-step circulation updates** across `K ∈ {2, 3, 12}`, `1× T4` and `2× T4`.

| Mode & State Encoding | Hardware | Particle Updates / s (Mean ± Stdev) | Batch Steps / s | Net Bits / J (Mean ± Stdev) | Gross Bits / J | Gross / Net Power (W) | Gain vs. Baseline (`7.0 × 10⁹` upd/s, `6.84 × 10⁷` bits/J) | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`job_particles`, pure advance)** | 1× T4 | `7.044 × 10⁹` *(7.0e9 ref)* | — | — | — | 69.04 / 39.27 | 1.0× updates/s | 0 |
| **Baseline (`job_particles`, `T=1` binary R/W)** | 1× T4 | `2.605 × 10⁹` | — | `6.841 × 10⁷` | `3.863 × 10⁷` | 67.86 / 38.08 | 1.0× bits/J | 0 |
| **Baseline (`job_particles`, `T=1` `Z/12` R/W)** | 1× T4 | `2.931 × 10⁹` | — | `2.790 × 10⁸` | — | 67.36 / 37.68 | 0.42× upd/s, 4.08× bits/J | 0 |
| *Native GPU VRAM R/W (`uint8`, 1 b/B)* | 1× T4 | — | — | `8.267 × 10⁸` | — | 68.36 / 38.59 | 12.1× bits/J | 0 |
| *Native GPU VRAM R/W (`uint32`, 32 b/W)* | 1× T4 | — | — | `1.399 × 10¹⁰` | — | 68.37 / 38.60 | 204.5× bits/J | 0 |
| Fused Write+Advance+Read (`T=1`, **Binary `K=2`**, `1.000` b/p) | 1× T4 | **3.674 × 10¹⁰** ± 6.67 × 10⁸ | 3.737 × 10⁴ | **9.475 × 10⁸** ± 1.37 × 10⁷ | 5.487 × 10⁸ | 66.95 / 38.78 | **5.25×** upd/s, **13.9×** bits/J | **0** |
| Fused Write+Advance+Read (`T=1`, **Ternary `K=3`**, `1.585` b/p) | 1× T4 | **3.658 × 10¹⁰** ± 3.92 × 10⁷ | 3.721 × 10⁴ | **1.499 × 10⁹** ± 4.10 × 10⁷ | 8.670 × 10⁸ | 66.86 / 38.70 | **5.23×** upd/s, **21.9×** bits/J | **0** |
| Fused Write+Advance+Read (`T=1`, **12-Branch `K=12`**, `3.585` b/p) | 1× T4 | **3.664 × 10¹⁰** ± 8.57 × 10⁷ | 3.727 × 10⁴ | **3.371 × 10⁹** ± 9.27 × 10⁷ | 1.956 × 10⁹ | 67.15 / 38.98 | **5.23×** upd/s, **49.3×** bits/J | **0** |
| Fused Multi-Step Advance (**Binary `K=2`** + 3D integral & verify) | 1× T4 | **8.253 × 10¹⁰** ± 2.22 × 10⁷ | 8.395 × 10⁴ | 2.410 × 10³ *(end-check)* | 1.397 × 10³ | 67.08 / 38.91 | **11.8×** upd/s (`2.122 × 10⁹` upd/J) | **0** |
| Fused Multi-Step Advance (**Ternary `K=3`** + 3D integral & verify) | 1× T4 | **8.236 × 10¹⁰** ± 8.22 × 10⁷ | 8.379 × 10⁴ | 3.798 × 10³ *(end-check)* | 2.205 × 10³ | 67.22 / 39.06 | **11.8×** upd/s (`2.110 × 10⁹` upd/J) | **0** |
| Fused Multi-Step Advance (**12-Branch `K=12`** + 3D integral & verify) | 1× T4 | **8.237 × 10¹⁰** ± 5.65 × 10⁷ | 8.379 × 10⁴ | 8.651 × 10³ *(end-check)* | 5.022 × 10³ | 67.20 / 39.04 | **11.8×** upd/s (`2.111 × 10⁹` upd/J) | **0** |
| Fused Write+Advance+Read (`T=1`, **Binary `K=2`**, `1.000` b/p) | 2× T4 | **7.328 × 10¹⁰** ± 6.33 × 10⁷ | 3.727 × 10⁴ | **9.729 × 10⁸** ± 2.81 × 10⁷ | 5.505 × 10⁸ | 133.13 / 75.37 | **10.5×** upd/s, **14.2×** bits/J | **0** |
| Fused Write+Advance+Read (`T=1`, **Ternary `K=3`**, `1.585` b/p) | 2× T4 | **7.313 × 10¹⁰** ± 9.37 × 10⁷ | 3.719 × 10⁴ | **1.528 × 10⁹** ± 4.42 × 10⁷ | 8.672 × 10⁸ | 133.65 / 75.89 | **10.4×** upd/s, **22.3×** bits/J | **0** |
| Fused Write+Advance+Read (`T=1`, **12-Branch `K=12`**, `3.585` b/p) | 2× T4 | **7.229 × 10¹⁰** ± 1.39 × 10⁸ | 3.677 × 10⁴ | **3.431 × 10⁹** ± 1.05 × 10⁸ | 1.944 × 10⁹ | 133.34 / 75.58 | **10.3×** upd/s, **50.2×** bits/J | **0** |
| Fused Multi-Step Advance (**Binary `K=2`** + 3D integral & verify) | 2× T4 | **1.602 × 10¹¹** ± 4.37 × 10⁸ | 8.148 × 10⁴ | 2.445 × 10³ *(end-check)* | 1.379 × 10³ | 132.60 / 74.84 | **22.9×** upd/s (`2.142 × 10⁹` upd/J) | **0** |
| Fused Multi-Step Advance (**Ternary `K=3`** + 3D integral & verify) | 2× T4 | **1.585 × 10¹¹** ± 2.70 × 10⁸ | 8.059 × 10⁴ | 3.836 × 10³ *(end-check)* | 2.163 × 10³ | 132.54 / 74.78 | **22.6×** upd/s (`2.120 × 10⁹` upd/J) | **0** |
| Fused Multi-Step Advance (**12-Branch `K=12`** + 3D integral & verify) | 2× T4 | **1.585 × 10¹¹** ± 2.22 × 10⁸ | 8.064 × 10⁴ | 8.657 × 10³ *(end-check)* | 4.878 × 10³ | 132.42 / 74.66 | **22.6×** upd/s (`2.125 × 10⁹` upd/J) | **0** |

Holding particle state in registers and both phase tables in 100%-occupancy shared memory removes the GDDR6 streaming bottleneck of `job_particles` (`N = 536.9M`). Executing write, exact 3D circulation advance, 3D inverse readback, and exactness verification on every step (`T = 1`) reaches **`3.66–3.67 × 10¹⁰` particle updates/s** on `1× T4` (`5.24×` pure advance and `14.1×` `T = 1` R/W of `job_particles`) and **`7.23–7.33 × 10¹⁰` updates/s** on `2× T4` (`10.4×`). In energy efficiency, `K = 2` reaches **`9.475 × 10⁸` net bits/J** on `1× T4` and `K = 12` reaches **`3.371 × 10⁹` net bits/J** (`1× T4`) and **`3.431 × 10⁹` net bits/J** (`2× T4`) while running full 3D rational-closure circulation (`49.3×–50.2×` above `6.841 × 10⁷` bits/J). On the same card, native GPU VRAM R/W measures **`1.399 × 10¹⁰` net bits/J** packed 32 bits to a word (`uint32`, `4.08×` above `K = 12` on `2× T4`) and **`8.267 × 10⁸` net bits/J** at one bit per byte (`uint8`). Multi-step advance with live 3D trajectory integral verification reaches **`8.253 × 10¹⁰` updates/s** on `1× T4` (`11.8×`) and **`1.602 × 10¹¹` updates/s** on `2× T4` (`22.9×`).

## 4. Exactness Gates and Reproducibility

- **Fibonacci (`M = 1,048,576` per GPU, `2,097,152` on `2× T4`):** All `32` lanes per word initialized to distinct offsets `(F(l), F(l+1)) mod 256`; every machine checked against exact `F(l + k) mod 256` at every ~10.5 s checkpoint during all 3 repeats, plus post-run FP32 Theorem A10 audit `((a + b)/3 < 0.5)` across all `200 × M` junctions (`0` mismatches).
- **AQ-8R (`180,737` junctions):** `1,000` randomized programs × `24` cycles compared bit-for-bit every cycle across `R0..R3`, `PC`, `Stack[0..3]`, `Z`, `C`, `HALT`, and all `240` RAM bytes (`0` mismatches on CPU and GPU), plus 1,000-cycle shared-ROM checkpoint audit against `Aq8rRefMachine`.
- **Fused Particles (`K ∈ {2, 3, 12}`):** `0` state errors across every particle and every cycle on `1× T4` and `2× T4`, automated SASS spill/call/loop-stride audit, and CPU trajectory integral cross-check across all 60 `(shell, vessel)` pairs (`max_chk_rel_err ≤ 7.03 × 10⁻⁷`).
- **Rerun (one-line commands, requiring CUDA `nvcc` for `sm_75`, Python 3.10+, NumPy, PyTorch with CUDA, and NVML):**

```bash
python3 run.py
python3 run_particles.py
```

The CUDA kernels (`fib_bitsliced.cu`, `aq8r_bitsliced.cu`) are generated from `fib_netlist.json` and `aq8r_netlist.json` by `compile_fib.py` and `compile_aq8r.py`; `particles_fused.cu` compiles directly in `run_particles.py`.
