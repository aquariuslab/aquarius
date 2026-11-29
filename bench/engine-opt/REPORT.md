# Aquarius Matched-Width Bit-Sliced Engine: Measured Results

1.1× the speed and energy efficiency of matched-width native code, Tesla T4, measured.

Measured on 1× and 2× NVIDIA Tesla T4 GPUs under the full NVML board energy protocol ([results/bench_full_results.json](results/bench_full_results.json)).

## Hardware and Protocol

- **Hardware:** `2 × NVIDIA Tesla T4` (Turing `sm_75`, 40 SMs / 2,560 INT32 + 2,560 FP32 cores per card, 70 W TDP, 16 GB GDDR6 per card), CUDA `13.0`, PyTorch `2.11.0+cu130`.
- **NVML Energy Protocol:** Matches [../REPORT.md](../REPORT.md) identically: hardware board energy read directly via NVML `nvmlDeviceGetTotalEnergyConsumption` (`libnvidia-ml.so.1`, mJ) before and after every run; P0 CUDA-context idle baseline measured for `65.0 s` before each repeat (`3` repeats); every active benchmark held `≥ 62 s` per repeat (`3` repeats), idle energy `P_idle × dt` subtracted from each repeat's gross board energy.
- **Idle Baselines (3 repeats × 65.0 s, P0 CUDA-context idle):** GPU 0 = **`29.27 ± 1.38 W`**, GPU 1 = **`28.60 ± 1.23 W`**, Combined `2 × T4` = **`57.87 ± 2.60 W`**.

## Summary vs. Baseline

| Engine & Tier | Hardware | Throughput | Net Efficiency (Idle-Subtracted) | Gain vs. Baseline (`2.39 × 10⁸` ticks/s, `1.11 × 10¹¹` je/s, `3.10 × 10⁹` je/J) |
|---|---|---:|---:|---:|
| **Baseline Way 2** (200-junc Fib, FP32 table loop) | 1× T4 | `2.390 × 10⁸` ticks/s (`1.109 × 10¹¹` je/s) | `6.671 × 10⁶` ticks/J (`3.095 × 10⁹` je/J) | 1.0× |
| **Fib Strict-464** (literal 1 `lop3.b32`/junction, 32-wide) | 1× T4 | **`1.019 × 10¹⁴` je/s** (`2.196 × 10¹¹` ticks/s) | **`2.815 × 10¹²` je/J** (`6.067 × 10⁹` ticks/J) | **`919.0×`** speed / **`909.5×`** eff. |
| **Fib Strict-464** (literal 1 `lop3.b32`/junction, 32-wide) | 2× T4 | **`2.040 × 10¹⁴` je/s** (`4.397 × 10¹¹` ticks/s) | **`2.808 × 10¹²` je/J** | **`1,840×`** speed |
| **Fib LUT-3 Netlist** (automated `k=3` mapper, 16 `lop3`/32m) | 1× T4 | **`5.428 × 10¹²` ticks/s** | **`1.445 × 10¹¹` ticks/J** (`1.11×` bit-sliced native) | **`22,709×`** ticks/s / **`21,653×`** ticks/J |
| **Fib LUT-3 Netlist** (automated `k=3` mapper, 16 `lop3`/32m) | 2× T4 | **`1.084 × 10¹³` ticks/s** | **`1.456 × 10¹¹` ticks/J** (`1.09×` bit-sliced native) | **`45,347×`** ticks/s / **`21,819×`** ticks/J |
| **AQ-8R 180,737-junc** (Strict 1 `lop3`/NAND, 64-wide) | 1× T4 | **`4.031 × 10¹³` je/s** (`2.231 × 10⁸` cyc/s) | **`1.028 × 10¹²` je/J** | **`363.5×`** je/s vs Fib baseline |
| **AQ-8R 180,737-junc** (Strict 1 `lop3`/NAND, 64-wide) | 2× T4 | **`8.066 × 10¹³` je/s** (`4.463 × 10⁸` cyc/s) | **`1.026 × 10¹²` je/J** | **`727.4×`** je/s vs Fib baseline |
| **AQ-8R 180,737-junc** (Compiled `LOP3` MUXes, 64-wide) | 2× T4 | **`9.620 × 10¹³` je/s** (`5.323 × 10⁸` cyc/s) | **`1.246 × 10¹²` je/J** | **`867.5×`** je/s vs Fib baseline |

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

## 3. Custom Fused Particle Engine

In progress.

## 4. Exactness Gates and Reproducibility

- **Fibonacci (`M = 1,048,576` per GPU, `2,097,152` on `2× T4`):** All `32` lanes per word initialized to distinct offsets `(F(l), F(l+1)) mod 256`; every machine checked against exact `F(l + k) mod 256` at every ~10.5 s checkpoint during all 3 repeats, plus post-run FP32 Theorem A10 audit `((a + b)/3 < 0.5)` across all `200 × M` junctions (`0` mismatches).
- **AQ-8R (`180,737` junctions):** `1,000` randomized programs × `24` cycles compared bit-for-bit every cycle across `R0..R3`, `PC`, `Stack[0..3]`, `Z`, `C`, `HALT`, and all `240` RAM bytes (`0` mismatches on CPU and GPU), plus 1,000-cycle shared-ROM checkpoint audit against `Aq8rRefMachine`.
- **Rerun (one-line command, requires CUDA `nvcc` for `sm_75`, Python 3.10+, NumPy, PyTorch with CUDA, and NVML):**

```bash
python3 run.py
```

The CUDA kernels (`fib_bitsliced.cu`, `aq8r_bitsliced.cu`) are generated from `fib_netlist.json` and `aq8r_netlist.json` by `compile_fib.py` and `compile_aq8r.py`.
