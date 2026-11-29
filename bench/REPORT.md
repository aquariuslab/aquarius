# GPU Energy per Fibonacci Step: Measured Results

## Hardware & Counter

- **GPU:** NVIDIA Tesla T4 (GPU 0 of Kaggle `T4x2`, Turing architecture, compute capability 7.5, 70 W TDP, 16 GB GDDR6)
- **Driver / Runtime:** NVIDIA Driver `580.178.04`, NVML `580.178`, CUDA `13.0` (`nvcc V13.0.88`), PyTorch `2.11.0+cu130`
- **Energy counter:** `nvidia-smi --query-gpu=energy.consumption --format=csv` is not a valid CLI query field in NVIDIA-SMI `580.178.04` on Kaggle (`Field "energy.consumption" is not a valid field to query.`). The exact underlying board hardware energy counter (millijoules since driver load) was read directly before and after every run via NVML `nvmlDeviceGetTotalEnergyConsumption` (`libnvidia-ml.so.1`) on GPU 0 (`cuda:0`).
- **Measurement protocol:** Every way and the idle baseline ran on GPU 0 for at least 65 seconds per trial, repeated three times. Idle energy for the exact elapsed duration of each active run (`P_idle * dt`) was subtracted from each run's gross board energy.

## Summary: Joules per Fibonacci Step (Idle-Subtracted)

| Way | Description | Mean (J / step) | Stdev (3 runs) | Min – Max (3 runs) | Gross Mean (J / step) |
|---|---|---:|---:|---:|---:|
| **1. Native** | 8-bit `A, B <- B, (A + B) mod 256` CUDA kernel (`M = 1,048,576` machines) | **1.155 × 10⁻¹¹** (11.55 pJ) | 9.84 × 10⁻¹⁴ (0.85%) | 1.146 × 10⁻¹¹ – 1.165 × 10⁻¹¹ | 2.259 × 10⁻¹¹ |
| **2. Junction level** | Levelised 200-junction Aquarius Theorem A10 processor, both clock phases (`464` junction evals/tick, `M = 1,048,576` machines) | **1.499 × 10⁻⁷** (149.9 nJ) | 1.54 × 10⁻⁹ (1.03%) | 1.481 × 10⁻⁷ – 1.509 × 10⁻⁷ | 2.882 × 10⁻⁷ |
| **3. Fluid level (3D `d=8`)** | Unmodified `triodos_lbm.py` 3D D3Q19 (`6,338` nodes, `0.216%` max error < 1% ΔP) × `464` evals/tick | **1.292 × 10⁴** (12.92 kJ) | 1.59 × 10² (1.23%) | 1.274 × 10⁴ – 1.305 × 10⁴ | 3.267 × 10⁴ |
| **3. Fluid level (3D `d=16`)** | Unmodified `triodos_lbm.py` 3D D3Q19 GPU profile (`52,634` nodes, `0.681%` max error < 1% ΔP) × `464` evals/tick | **6.524 × 10⁴** (65.24 kJ) | 5.48 × 10² (0.84%) | 6.469 × 10⁴ – 6.579 × 10⁴ | 1.258 × 10⁵ |

- Per single 3D A10 junction settle (averaged over complete 4-input cycles `{(0,0), (0,1), (1,0), (1,1)}`):
  - **3D `d=8`** (`Δx = 0.250 mm`, `6,338` fluid nodes, mean `687.5` LBM steps/settle): **`27.85 ± 0.34 J/settle`** net (`27.47 – 28.12 J/settle`), `70.42 ± 0.89 J/settle` gross.
  - **3D `d=16`** (`Δx = 0.125 mm`, `52,634` fluid nodes, mean `1,000.0` LBM steps/settle): **`140.60 ± 1.18 J/settle`** net (`139.42 – 141.79 J/settle`), `271.05 ± 0.16 J/settle` gross.

## Ratios Between the Ways (Idle-Subtracted)

| Ratio | Mean (from means) | Per-Repeat Spread (min – max) |
|---|---:|---:|
| **Way 2 (Junction) / Way 1 (Native)** | **1.297 × 10⁴** (12,972×) | 1.292 × 10⁴ – 1.307 × 10⁴ |
| **Way 3 (Fluid 3D `d=8`) / Way 2 (Junction)** | **8.624 × 10¹⁰** | 8.599 × 10¹⁰ – 8.666 × 10¹⁰ |
| **Way 3 (Fluid 3D `d=8`) / Way 1 (Native)** | **1.119 × 10¹⁵** | 1.112 × 10¹⁵ – 1.124 × 10¹⁵ |
| **Way 3 (Fluid 3D `d=16`) / Way 2 (Junction)** | **4.353 × 10¹¹** | 4.323 × 10¹¹ – 4.369 × 10¹¹ |
| **Way 3 (Fluid 3D `d=16`) / Way 1 (Native)** | **5.647 × 10¹⁵** | 5.645 × 10¹⁵ – 5.651 × 10¹⁵ |

## Idle Baseline

Measured on GPU 0 for 65.00 s before each repeat (after a 5 s post-activity settle pause, with CUDA context initialized in P0 idle):

| Repeat | Duration (s) | Board Energy `ΔE` (J) | Mean Idle Power (W) | 1 Hz Sample Mean ± Std (W) | Temp Start / End (°C) |
|---:|---:|---:|---:|---:|---:|
| 1 | 65.004 | 2,073.923 | 31.905 | 31.98 ± 0.45 | 65 / 70 |
| 2 | 65.003 | 2,113.076 | 32.507 | 32.59 ± 0.29 | 72 / 72 |
| 3 | 65.003 | 2,093.996 | 32.214 | 32.25 ± 0.16 | 71 / 69 |
| **Mean ± Stdev** | **65.003** | **2,093.665 ± 19.579** | **32.209 ± 0.301** | — | — |

*Note:* Cold pre-CUDA P8 idle on the same Tesla T4 (before initializing a CUDA context) was measured at `10.19 W` in the initial NVML probe. With a live CUDA context holding VRAM allocations, the T4 stays in P0 idle (`32.21 W`), which is the idle floor active during kernel execution. Both net (P0-idle-subtracted) and gross (unsubtracted) numbers are reported above; using P8 idle instead of P0 idle changes the Way 2 / Way 1 and Way 3 (`d=16`) / Way 2 ratios by less than 2%.

## Per-Repeat Measurements

### Way 1 — Native (`M = 1,048,576`, `184,520,000` ticks/machine = `1.9348 × 10¹⁴` steps/repeat)

| Repeat | Duration (s) | Throughput (steps/s) | Gross Power (W) | Gross `ΔE` (J) | Net `ΔE` (J) | Net J / step |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.326 | 2.917 × 10¹² | 65.90 | 4,371.169 | 2,255.038 | 1.1655 × 10⁻¹¹ |
| 2 | 66.332 | 2.917 × 10¹² | 65.93 | 4,373.325 | 2,217.048 | 1.1459 × 10⁻¹¹ |
| 3 | 66.240 | 2.921 × 10¹² | 65.94 | 4,367.614 | 2,233.763 | 1.1545 × 10⁻¹¹ |

### Way 2 — Junction Level (`M = 1,048,576`, `14,700` ticks/machine = `1.5414 × 10¹⁰` steps/repeat, `464` evals/tick)

| Repeat | Duration (s) | Throughput (steps/s) | Gross Power (W) | Gross `ΔE` (J) | Net `ΔE` (J) | Net J / step |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.393 | 2.322 × 10⁸ | 66.86 | 4,439.313 | 2,321.070 | 1.5058 × 10⁻⁷ |
| 2 | 66.262 | 2.326 × 10⁸ | 66.96 | 4,436.819 | 2,282.814 | 1.4810 × 10⁻⁷ |
| 3 | 65.923 | 2.338 × 10⁸ | 67.50 | 4,449.936 | 2,326.292 | 1.5092 × 10⁻⁷ |

### Way 3 — Fluid Level (`triodos_lbm.py` 3D D3Q19, multiplied by `464` evals/tick)

**3D `d=8` (`6,338` fluid nodes, max error `0.216%` of ΔP, `52` settles = `13` full 4-input cycles/repeat):**

| Repeat | Duration (s) | Gross Power (W) | Gross `ΔE` (J) | Net `ΔE` (J) | Net J / settle | Net J / step (`× 464`) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67.727 | 53.50 | 3,623.259 | 1,462.454 | 28.124 | 13,049.6 |
| 2 | 68.303 | 53.42 | 3,648.607 | 1,428.268 | 27.467 | 12,744.5 |
| 3 | 70.115 | 52.96 | 3,713.043 | 1,454.366 | 27.969 | 12,977.4 |

**3D `d=16` (`52,634` fluid nodes, max error `0.681%` of ΔP, `20` settles = `5` full 4-input cycles/repeat):**

| Repeat | Duration (s) | Gross Power (W) | Gross `ΔE` (J) | Net `ΔE` (J) | Net J / settle | Net J / step (`× 464`) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 80.921 | 66.95 | 5,417.553 | 2,835.774 | 141.789 | 65,790.0 |
| 2 | 80.993 | 66.94 | 5,421.361 | 2,788.498 | 139.425 | 64,693.1 |
| 3 | 81.080 | 66.90 | 5,423.892 | 2,811.998 | 140.600 | 65,238.4 |

## Method & Correctness Verification

1. **Netlist & Levelisation (`fib_netlist.json`, `levelise.py`):**
   - Exported the exact 200-junction Aquarius 8-bit Fibonacci processor (`64` Register A + `64` Register B + `72` Ripple-Carry Adder, `204` total signals including `CONST0`, `CONST1`, `PHI1`, `PHI2`) directly from `aquarius-viewer` (`src/math/computeMachine.ts`, `FIB_MACHINE_SPEC`).
   - Levelised both clock phases via Tarjan SCC decomposition and Kahn topological sort:
     - Phase 1 (`PHI1=1, PHI2=0`): `35` levels, `232` junction evaluations (all `200` junctions plus a second pass on the `32` active Master SR latch junctions so every cross-coupled SR latch settles deterministically).
     - Phase 2 (`PHI1=0, PHI2=1`): `27` levels, `232` junction evaluations (all `200` junctions plus a second pass on the `32` active Slave SR latch junctions).
     - Total: **`464` junction evaluations per Fibonacci tick**.
   - Verified locally on CPU for `1,000` ticks against `F(k) mod 256` with `0/200` Theorem A10 mismatches on both phases.
2. **GPU Kernel & PTX Verification (`job/kernels.cu`, `job/kaggle-output/kernels.ptx`):**
   - Compiled with `nvcc -O3 -arch=sm_75`. Inspected emitted PTX:
     - `fib_native_kernel` executes genuine 8-bit additions (`add.s16` unrolled 8× per loop iteration, ~0.81 steps/core/cycle).
     - `fib_junction_kernel` reads the levelised netlist tables from `__constant__` memory and executes genuine FP32 Theorem A10 evaluations (`cvt.rn.f32.u16`, `add.f32`, `mul.f32 ... 0f3EAAAAAB`, `setp.lt.f32 ... 0f3F000000`, `selp.u16`) on every junction.
3. **Runtime Correctness Checks (passed in all 3 repeats):**
   - **Way 2:** All `21` checkpoints per repeat (`k = 700, 1400, ..., 14700`) matched `F(k) mod 256` across all `1,048,576` machines (`0` mismatches), and the post-run Theorem A10 audit verified `0` mismatches across all `209,715,200` junctions (`200 × 1,048,576`).
   - **Way 1 vs. Way 2 parity:** All `21` Way 2 checkpoints per repeat were compared element-by-element across all `1,048,576` machines against Way 1 (`A` and `B` bit-exact identical). All `14` timed Way 1 checkpoints per repeat (`k = 13,180,000 ... 184,520,000`) matched `F(k) mod 256` across all `1,048,576` machines.
   - **Way 3:** Every LBM settle in all 3 repeats stayed strictly below `1%` of ΔP (`0.216%` max at `d=8`, `0.681%` max at `d=16`) and produced the exact NAND detector truth table on all 4 inputs `(0,0), (0,1), (1,0), (1,1)`.

## Exact Commands

1. Export the 200-junction netlist from `aquarius-viewer` (read-only):
```bash
# Run from bench/ with ../aquarius-viewer checked out alongside this repository
node -e '
const fs = require("fs");
const esbuild = require("../aquarius-viewer/node_modules/esbuild");
const res = esbuild.buildSync({
  entryPoints: ["../aquarius-viewer/src/math/computeMachine.ts"],
  bundle: true, write: false, format: "cjs", platform: "node",
});
const mod = { exports: {} };
new Function("exports", "require", "module", res.outputFiles[0].text)(mod.exports, require, mod);
fs.writeFileSync("fib_netlist.json", JSON.stringify(mod.exports.FIB_MACHINE_SPEC, null, 2));
'
```

2. Verify levelisation locally on CPU over 1,000 ticks:
```bash
python3 levelise.py
```

3. Stage unmodified `triodos_lbm.py`, netlist, leveliser, and CUDA kernels into `job/`:
```bash
mkdir -p job
cp ../prototype/sim/triodos_lbm.py job/triodos_lbm.py
cp fib_netlist.json job/fib_netlist.json
cp levelise.py job/levelise.py
```

4. Run the full 3-repeat Kaggle GPU benchmark (outputs fetched to `job/kaggle-output/energy_bench_results.json` and `job/kaggle-output/kernels.ptx`):
```bash
cd job && python3 run.py
```

---

## Capacity Scaling on One Tesla T4 (GPU 0)

Same card (NVIDIA Tesla T4, GPU 0, Driver `580.178.04`, CUDA `13.0`, PyTorch `2.11.0+cu130`) and same NVML hardware board counter (`nvmlDeviceGetTotalEnergyConsumption`). Every problem size was held for ≥ 32 seconds per trial, idle-subtracted, and repeated three times (`job_capacity/kaggle-output/capacity_results.json`).

- **Idle baseline (3 repeats × 32.0 s, P0 CUDA-context idle):** **`31.46 ± 2.29 W`** (`28.82 W` at 55→54 °C in Repeat 1; `32.80 W` and `32.77 W` at steady 74→72 °C in Repeats 2 and 3). The thermal ramp between Repeat 1 and steady-state Repeats 2–3 accounts for almost all spread (~6–7%); Repeats 2 and 3 agree to < 0.5% across all saturated sizes.
- **Batched LBM equivalence check (`batched_lbm.py` vs. unmodified `triodos_lbm.py` at 3D `d = 8`):** Exact match on all four inputs `(0,0), (0,1), (1,0), (1,1)` at both `N = 1` and `N = 4` (`max |ΔP_node| = 2.81 × 10⁻¹⁶ Pa`, identical step counts, `0.216%` max error vs. paper levels).
- **Correctness across every size and repeat:** Way 1 and Way 2 matched `F(k) mod 256` and each other bit-for-bit across all `M` machines at every checkpoint, with `0` Theorem A10 mismatches across all `200 × M` junctions; every batched fluid run verified `< 1% ΔP` (`0.216%` max) and exact NAND output on all `N` junctions across all four inputs.

### 1. Fluid Level — Batched 3D `d = 8` A10 Junctions (`N = 1 .. 256`)

Each batched run settles `N` independent 3D D3Q19 junctions (`6,338` fluid nodes/junction) simultaneously in FP64; complete 4-input cycles `{(0,0), (0,1), (1,0), (1,1)}` are executed at every `N` (mean `687.5` LBM steps/run).

| `N` Junctions | Total Fluid Nodes | Peak VRAM (MB) | Gross / Net Power (W) | Settles / s | Mean J / Run (Net ± Stdev) | J / 4-Input Cycle (Net) | Mean J / Settle (Net ± Stdev) | Gross J / Settle | Implied J / Fib Step (`× 464`, Net) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 6,338 | 13.4 | 50.82 / 19.36 | 1.012 | **19.13 ± 2.23** | 76.51 | **19.13 ± 2.23** | 50.23 | 8,875.5 |
| **4** | 25,352 | 25.3 | 67.63 / 36.17 | 3.670 | **39.43 ± 2.47** | 157.71 | **9.86 ± 0.62** | 18.43 | 4,573.6 |
| **16** | 101,408 | 68.5 | 67.69 / 36.23 | 4.288 | **135.19 ± 8.62** | 540.75 | **8.45 ± 0.54** | 15.79 | 3,920.4 |
| **64** | 405,632 | 244.9 | 67.41 / 35.94 | 4.484 | **513.01 ± 31.96** | 2,052.05 | **8.02 ± 0.50** | 15.03 | 3,719.3 |
| **256** | 1,622,528 | 953.7 | 64.60 / 33.13 | 4.303 | **1,971.25 ± 136.07** | 7,885.01 | **7.70 ± 0.53** | 15.01 | 3,572.9 |

- **Saturation:** Power saturates at the T4's 70 W board ceiling (`67.6 W`) already at **`N = 4`** (`25,352` FP64 fluid nodes). Throughput reaches 96% of peak at **`N = 16`** (`4.29 settles/s`) and peaks at **`N = 64`** (`4.48 settles/s`). Beyond `N = 16`, joules per run scales linearly with `N`, and joules per junction settle levels out at **`7.70 – 8.02 J/settle`** (`2.48×` cheaper per settle than `N = 1`).

### 2. Junction Level — 200-Junction Aquarius Fibonacci Machine (`M = 1 .. 1,048,576`)

| `M` Machines | Gross / Net Power (W) | Machine-Ticks / s | J / Batch-Tick (Net ± Stdev) | J / Machine-Tick (Net ± Stdev) | Gross J / Machine-Tick |
|---:|---:|---:|---:|---:|---:|
| **1** | 47.28 / 15.82 | 2.587 × 10⁴ | **6.116 × 10⁻⁴ ± 8.98 × 10⁻⁵** | **6.116 × 10⁻⁴ ± 8.98 × 10⁻⁵** | 1.828 × 10⁻³ |
| **16** | 47.68 / 16.22 | 4.140 × 10⁵ | **6.268 × 10⁻⁴ ± 4.40 × 10⁻⁵** | **3.918 × 10⁻⁵ ± 2.75 × 10⁻⁶** | 1.152 × 10⁻⁴ |
| **256** | 49.23 / 17.76 | 6.586 × 10⁶ | **6.904 × 10⁻⁴ ± 1.91 × 10⁻⁵** | **2.697 × 10⁻⁶ ± 7.45 × 10⁻⁸** | 7.475 × 10⁻⁶ |
| **4,096** | 62.05 / 30.59 | 1.058 × 10⁸ | **1.184 × 10⁻³ ± 1.43 × 10⁻⁵** | **2.891 × 10⁻⁷ ± 3.50 × 10⁻⁹** | 5.864 × 10⁻⁷ |
| **65,536** | 67.41 / 35.94 | 2.242 × 10⁸ | **1.051 × 10⁻² ± 6.72 × 10⁻⁴** | **1.603 × 10⁻⁷ ± 1.03 × 10⁻⁸** | 3.006 × 10⁻⁷ |
| **1,048,576** | 67.82 / 36.35 | 2.390 × 10⁸ | **1.595 × 10⁻¹ ± 9.89 × 10⁻³** | **1.521 × 10⁻⁷ ± 9.43 × 10⁻⁹** | 2.838 × 10⁻⁷ |

- **Saturation:** From `M = 1` to `M = 256` (1–2 blocks of 128 threads on 1–2 of 40 SMs), batch-tick cost is nearly flat (`6.12 × 10⁻⁴` to `6.90 × 10⁻⁴ J`), so cost per machine-tick drops `227×`. All 40 SMs fill between `M = 4,096` (32 blocks) and **`M = 65,536`** (512 blocks, 94% of peak throughput and 95% of peak energy efficiency). Above `M = 65,536`, joules per batch-tick scales linearly with `M` (`1.52 × 10⁻⁷ J/machine-tick` at `M = 1,048,576`, a `4,020×` reduction vs. `M = 1`).

### 3. Native — 8-Bit Fibonacci CUDA Kernel (`M = 1 .. 1,048,576`)

| `M` Machines | Gross / Net Power (W) | Machine-Ticks / s | J / Batch-Tick (Net ± Stdev) | J / Machine-Tick (Net ± Stdev) | Gross J / Machine-Tick |
|---:|---:|---:|---:|---:|---:|
| **1** | 48.17 / 16.70 | 3.364 × 10⁸ | **4.967 × 10⁻⁸ ± 6.86 × 10⁻⁹** | **4.967 × 10⁻⁸ ± 6.86 × 10⁻⁹** | 1.432 × 10⁻⁷ |
| **16** | 48.64 / 17.17 | 5.383 × 10⁹ | **5.106 × 10⁻⁸ ± 4.07 × 10⁻⁹** | **3.191 × 10⁻⁹ ± 2.54 × 10⁻¹⁰** | 9.035 × 10⁻⁹ |
| **256** | 50.27 / 18.80 | 7.989 × 10¹⁰ | **6.025 × 10⁻⁸ ± 2.17 × 10⁻¹⁰** | **2.354 × 10⁻¹⁰ ± 8.48 × 10⁻¹³** | 6.292 × 10⁻¹⁰ |
| **4,096** | 68.89 / 37.43 | 1.270 × 10¹² | **1.207 × 10⁻⁷ ± 6.41 × 10⁻⁹** | **2.947 × 10⁻¹¹ ± 1.56 × 10⁻¹²** | 5.424 × 10⁻¹¹ |
| **65,536** | 66.52 / 35.05 | 2.790 × 10¹² | **8.232 × 10⁻⁷ ± 5.11 × 10⁻⁸** | **1.256 × 10⁻¹¹ ± 7.80 × 10⁻¹³** | 2.384 × 10⁻¹¹ |
| **1,048,576** | 66.40 / 34.94 | 3.018 × 10¹² | **1.214 × 10⁻⁵ ± 8.16 × 10⁻⁷** | **1.158 × 10⁻¹¹ ± 7.78 × 10⁻¹³** | 2.200 × 10⁻¹¹ |

- **Saturation:** Identical knee to Way 2: batch-tick cost is nearly flat through `M = 256` (1 block of 256 threads), power hits the 70 W ceiling at `M = 4,096` (16 blocks), and all 40 SMs saturate by **`M = 65,536`** (92% of peak efficiency). Above `M = 65,536`, joules per batch-tick scales linearly with `M` (`1.158 × 10⁻¹¹ J/machine-tick` at `M = 1,048,576`, a `4,290×` reduction vs. `M = 1`).

### Capacity per Joule vs. Problem Size (Idle-Subtracted, Tesla T4 GPU 0)

| Size (`M` or `N`) | Native (machine-ticks / J) | Junction (machine-ticks / J) | Fluid `d=8` (junction settles / J) | Fluid `d=8` (implied Fib ticks / J) |
|---:|---:|---:|---:|---:|
| **1** | 2.042 × 10⁷ | 1.661 × 10³ | 0.0527 | 1.136 × 10⁻⁴ |
| **4** | — | — | 0.1017 | 2.192 × 10⁻⁴ |
| **16** | 3.148 × 10⁸ | 2.561 × 10⁴ | 0.1187 | 2.557 × 10⁻⁴ |
| **64** | — | — | 0.1251 | 2.695 × 10⁻⁴ |
| **256** | 4.249 × 10⁹ | 3.710 × 10⁵ | 0.1303 | 2.807 × 10⁻⁴ |
| **4,096** | 3.399 × 10¹⁰ | 3.459 × 10⁶ | — | — |
| **65,536** | 7.981 × 10¹⁰ | 6.253 × 10⁶ | — | — |
| **1,048,576** | **8.664 × 10¹⁰** | **6.592 × 10⁶** | — | — |

Command run for the capacity sweep:
```bash
cd job_capacity && python3 run.py
```

---

## Upper Ceiling Across Dual Tesla T4 (`T4x2`, 29.12 GiB Total VRAM)

Using **both Tesla T4 GPUs in parallel** (`cuda:0` + `cuda:1`, 29.12 GiB total usable VRAM, NVML `nvmlDeviceGetTotalEnergyConsumption` summed across GPU 0 and GPU 1; `job_ceiling/kaggle-output-t4x2/ceiling_results.json`), each way doubled strictly by powers of 2 until hitting GPU memory OOM.

- **Dual-T4 idle baseline (3 repeats × 32.0 s, P0 CUDA-context idle across both cards):** **`60.08 ± 0.68 W`** (`60.86, 59.74, 59.63 W`).
- **Exactness verified at every ceiling:**
  - Native (`M = 8,589,934,592`): `0` register mismatches across all 8.59 billion machines at every checkpoint in all 3 repeats.
  - Junction (`M = 134,217,728`): `0` register mismatches and `0` Theorem A10 mismatches across all `26,843,545,600` (`26.84` billion) junctions in all 3 repeats.
  - Fluid 3D `d = 8` (`N = 4,096`, `25,960,448` FP64 fluid nodes): `0.216%` max error (< 1% ΔP) and `0` NAND bit errors across all `16,384` junction settles (all 4 inputs `(0,0), (0,1), (1,0), (1,1)` over `1,763.1 s`).

### Top Ceiling Summary (`2 × Tesla T4`, Idle-Subtracted)

| Way | Largest Size Reached | Stopping Limit | Peak VRAM / GPU | Gross Power (2×T4) | J / Run or Batch-Tick (Net) | J / Unit Work (Net) | Capacity / Joule at Top (Net) |
|---|---:|---|---:|---:|---:|---:|---:|
| **1. Native** | **8,589,934,592** machines (`2³³`) | OOM at `2³⁴` (`17.18B`) | 8,193.6 MB | 134.22 W | **1.386 × 10⁻¹ ± 2.91 × 10⁻³** J/batch-tick | **1.613 × 10⁻¹¹ ± 3.39 × 10⁻¹³** J/machine-tick | **6.202 × 10¹⁰** machine-ticks / J |
| **2. Junction** | **134,217,728** machines (`2²⁷`, `26.84B` junctions) | OOM at `2²⁸` (`268.4M`) | 13,057.6 MB | 136.81 W | **22.42 ± 0.24** J/batch-tick | **1.671 × 10⁻⁷ ± 1.79 × 10⁻⁹** J/machine-tick | **5.986 × 10⁶** machine-ticks / J |
| **3. Fluid (`d=8`)** | **4,096** junctions (`25.96M` fluid nodes) | OOM at `8,192` | 7,536.1 MB | 133.93 W | **32,445.3** J/run (`129,781.1` J/4-input cycle) | **7.921** J/settle (`3,675.4` J/Fib tick) | **0.1262** settles / J (`2.721 × 10⁻⁴` Fib ticks / J) |

### Uphill Climb Trace (`2 × Tesla T4`)

- **Native (`M = 2²¹ .. 2³³`):** Capacity per joule holds flat at `6.87 × 10¹⁰ – 7.26 × 10¹⁰` machine-ticks/J from `2M` through `4.29B` machines (`133–135 W`), dipping slightly to `6.20 × 10¹⁰` at `8.59B` (`4.60 × 10¹²` machine-ticks/s) as 8 GiB/GPU register-to-VRAM checkpoint traffic rises.
- **Junction (`M = 2²¹ .. 2²⁷`):** Capacity per joule holds flat at `6.09 × 10⁶ – 6.44 × 10⁶` machine-ticks/J from `2M` through `134.2M` machines (`136–138 W`, `4.59 × 10⁸` machine-ticks/s, `5.99 × 10⁶` machine-ticks/J over 3 repeats at `2²⁷`).
- **Fluid 3D `d = 8` (`N = 512 .. 4,096`):** Linear in `N` throughout saturation (`0.216%` max error at every `N`):
  - `N = 512` (`3.25M` nodes, `0.95 GB/GPU`, `236.1 s`): `4,180.5 J/run`, `8.165 J/settle` (`0.1225` settles/J)
  - `N = 1,024` (`6.49M` nodes, `1.89 GB/GPU`, `467.7 s`): `8,244.4 J/run`, `8.051 J/settle` (`0.1242` settles/J)
  - `N = 2,048` (`12.98M` nodes, `3.77 GB/GPU`, `898.6 s`): `16,243.5 J/run`, `7.931 J/settle` (`0.1261` settles/J)
  - `N = 4,096` (`25.96M` nodes, `7.54 GB/GPU`, `1,763.1 s`): `32,445.3 J/run`, `7.921 J/settle` (`0.1262` settles/J)

Command run for the dual-T4 upper ceiling:
```bash
cd job_ceiling && python3 run.py
```

---

## Fixed-Simulation-Cost Capacity & Engine-vs-Native Crossover (Tesla T4, GPU 0)

One dense 3D D3Q19 TRT-LBM domain was held **completely fixed** in grid size (`120 × 132 × 24 = 380,160` lattice nodes), resolution (`Δx = 0.1667 mm`), step count (`1,500` steps per run), and initial state (zero gauge pressure `P = 0` everywhere, independent of inputs `(a, b)`, so pressure reaches `{ΔP/3, 2ΔP/3}` strictly through open fluid channels). Increasing numbers of shrunk A10 triodos junctions were packed inside that same fixed box with zero voxel overlap, and every density was metered over all four inputs `{(0,0), (0,1), (1,0), (1,1)}` on GPU 0 using the same NVML counter (`nvmlDeviceGetTotalEnergyConsumption`), repeated three times (`job_fixed_domain/kaggle-output/fixed_domain_results.json`).

- **Idle baseline (3 repeats × 32.0 s, P0 CUDA-context idle on GPU 0):** **`31.34 ± 0.66 W`** (`30.61, 31.91, 31.50 W`).
- **Plot:** [`engine_vs_native_crossover.svg`](engine_vs_native_crossover.svg) plots the fixed-domain engine energy line and the native Boolean / direct A10 energy lines against work `K`, marking both breakdown thresholds and the crossover points.

### Engine Energy vs. Native Boolean Energy Across Every Packed Density (Same Card & Protocol)

| Packed Layout (`gx×gy×gz`) | `K` Junctions | Channel `d` (cells) | Engine Net J / Run (± Stdev) | Engine Gross J / Run | Worst Level Err (% ΔP) | Bit Errors (4-Input Cycle) | Exact Bit Answers / Run | Exact `<1% ΔP` Answers / Run | Engine Exact Gate Answers / J (Net) | Native Boolean Net J for Same `K` (Direct Per-`K` Run) | Native Boolean Net J for Same `K` (Saturated Scalar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1×1×1`** | **1** | 12.00 | **820.25 ± 16.18** | 1,529.39 | **0.53%** | **0 / 4** | **1.0 / 1** | **1.0 / 1** | **1.220 × 10⁻³** | 3.577 × 10⁻⁸ | 1.122 × 10⁻¹¹ |
| **`2×2×1`** | **4** | 6.00 | **820.52 ± 15.69** | 1,529.52 | **1.83%** | **0 / 16** | **4.0 / 4** | 2.0 / 4 | **4.876 × 10⁻³** | 3.437 × 10⁻⁸ | 4.486 × 10⁻¹¹ |
| **`4×4×1`** | **16** | 3.00 | **821.73 ± 15.25** | 1,530.80 | **5.24%** | **0 / 64** | **16.0 / 16** | 4.0 / 16 | **1.948 × 10⁻²** | 3.536 × 10⁻⁸ | 1.795 × 10⁻¹⁰ |
| **`8×8×1` (planar)** | **64** | 1.50 | **823.00 ± 15.12** | 1,532.09 | **4.10%** | **0 / 256** | **64.0 / 64** | 32.0 / 64 | **7.778 × 10⁻²** | 3.759 × 10⁻⁸ | 7.178 × 10⁻¹⁰ |
| **`4×4×4` (3D)** | **64** | 3.00 | **827.36 ± 15.03** | 1,541.76 | **5.24%** | **0 / 256** | **64.0 / 64** | 16.0 / 64 | **7.737 × 10⁻²** | 3.759 × 10⁻⁸ | 7.178 × 10⁻¹⁰ |
| **`12×12×1` (planar)** | **144** | 1.00 | **804.55 ± 14.71** | 1,495.23 | **66.66%** | **144 / 576** | **108.0 / 144** | 36.0 / 144 | 1.343 × 10⁻¹ *(broken)* | 5.696 × 10⁻⁸ | 1.615 × 10⁻⁹ |
| **`8×8×4` (3D)** | **256** | 1.50 | **825.24 ± 14.82** | 1,539.21 | **4.10%** | **0 / 1,024** | **256.0 / 256** | 128.0 / 256 | **3.103 × 10⁻¹** | 5.984 × 10⁻⁸ | 2.871 × 10⁻⁹ |
| **`16×16×1` (planar)** | **256** | 0.75 | **799.97 ± 14.54** | 1,481.77 | **100.00%** | **832 / 1,024** | **48.0 / 256** | 16.0 / 256 | 6.002 × 10⁻² *(broken)* | 5.984 × 10⁻⁸ | 2.871 × 10⁻⁹ |

### Direct Comparison: Exact Gate Answers per Joule on the Same Card (Idle-Subtracted)

All three methods were verified across all four NAND inputs `{(0,0), (0,1), (1,0), (1,1)}` in the same three-repeat run on Tesla T4 GPU 0 (`gate_kernels.ptx` confirmed zero compiler folding across gates):

| Method | Gross / Net Power (W) | Exact Gate Answers / s | Net J / Gate | Exact Gate Answers / Joule (Net ± Stdev) | Bit Errors | Ratio vs. Best Exact Fixed-Domain Fluid (`K=256` 3D) |
|---|---:|---:|---:|---:|---:|---:|
| **Fixed-domain fluid (`K=1`, `<1% ΔP`)** | 67.59 / 36.25 | 0.0442 | 820.25 | **1.220 × 10⁻³ ± 2.4 × 10⁻⁵** | 0 / 4 | 0.0039× |
| **Fixed-domain fluid (`K=64` planar, exact bits)** | 67.72 / 36.38 | 2.829 | 12.86 | **7.778 × 10⁻² ± 1.4 × 10⁻³** | 0 / 256 | 0.251× |
| **Fixed-domain fluid (`K=256` 3D `8×8×4`, exact bits)** | 67.57 / 36.23 | 11.24 | 3.224 | **3.103 × 10⁻¹ ± 5.6 × 10⁻³** | 0 / 1,024 | **1.0×** |
| **Direct A10 junction law (`(a+b)/3 < 0.5`)** | 68.03 / 36.69 | 1.531 × 10¹² | 2.397 × 10⁻¹¹ | **4.173 × 10¹⁰ ± 6.99 × 10⁸** | 0 | **1.345 × 10¹¹×** |
| **Native Boolean NAND (scalar, 1 gate/op)** | 68.64 / 37.30 | 3.325 × 10¹² | 1.122 × 10⁻¹¹ | **8.917 × 10¹⁰ ± 1.56 × 10⁹** | 0 | **2.874 × 10¹¹×** |
| **Native Boolean NAND (32-bit packed `~(a&b)`)** | 68.30 / 36.96 | 1.183 × 10¹⁴ | 3.126 × 10⁻¹³ | **3.200 × 10¹² ± 4.12 × 10¹⁰** | 0 | **1.031 × 10¹³×** |

### Where Engine Answers Stop Being Exact vs. Where the Lines Cross

1. **Engine energy stays flat:** Across all exact-bit densities (`K = 1` through `K = 256` 3D), engine cost is constant at **`820.25 – 827.36 J/run`** (mean **`821.4 J/run`** planar exact plateau; runtime `22.62 – 22.79 s/run`).
2. **Where `< 1% ΔP` level accuracy stops:** Exact at **`K = 1`** (`d = 12.0` cells, worst error `0.53% ΔP`); breaks `< 1% ΔP` at **`K = 4`** (`d = 6.0` cells, worst error `1.83% ΔP`) and reaches `4.10–5.24% ΔP` at `d = 1.5–3.0` cells.
3. **Where exact detector bits stop:**
   - **Planar packing:** All `64` junctions remain bit-exact at `K = 64` (`8×8×1`, `d = 1.50` cells, `0/256` bit errors). At **`K = 144` (`12×12×1`, `d = 1.00` cell)**, channels disconnect from the ports at the 1-cell Nyquist cutoff: **`144 / 576` bit errors** (every `(1,1)` evaluation fails, worst level error `66.66% ΔP`). At **`K = 256` (`16×16×1`, `d = 0.75` cells)**, **`832 / 1,024` bit errors** (`100.00%` worst error).
   - **3D volumetric packing:** Stacking 4 Z-layers (`8×8×4`) keeps `d = 1.50` cells up to **`K = 256`** (`0/1,024` bit errors, `0.310` exact gate answers/J), hitting the same `d = 1.00`-cell collapse at `12×12×4 = 576`.
4. **Where the fixed-cost engine line crosses native:**
   - Engine floor (`821.4 J/run`) crosses **direct A10 junction law** (`2.397 × 10⁻¹¹ J/gate`) at **`W_cross = 3.43 × 10¹³` gates/run**.
   - Engine floor crosses **native scalar Boolean NAND** (`1.122 × 10⁻¹¹ J/gate`) at **`W_cross = 7.32 × 10¹³` gates/run**.
   - Engine floor crosses **native 32-bit packed Boolean NAND** (`3.126 × 10⁻¹³ J/gate`) at **`W_cross = 2.63 × 10¹⁵` gates/run**.
   - The fixed 380,160-node domain stops producing exact answers at `K = 4` (`1% ΔP`) and `K = 144` planar / `< 576` 3D (bit errors) — **11 to 13 orders of magnitude below the crossover**, and the crossover exceeds the total number of lattice nodes in the domain (`380,160`) by 8 to 10 orders of magnitude.

Command run for the fixed-domain test and gate baselines:
```bash
cd job_fixed_domain && python3 run.py
```

---

## Virtual Particles Only: Closed-Form Circulation & Static-Load Differential (Tesla T4, GPU 0)

Exact closed-form Aquarius circulation (`generate_exact_data.py` & `FlowParticles.ts`, 5 rational shells `n ∈ {16, 15, 14, 13, 12}`, `W = 2,048` inverse-phase lookup table, 12 vessels on `Z/12Z`, positions `(x_w, y_w, z_l)` only with nothing visual) was run on Tesla T4 GPU 0 using the same NVML counter (`nvmlDeviceGetTotalEnergyConsumption`, idle-subtracted, 3 repeats × ≥ 32 s; `job_particles/kaggle-output/particles_results.json`).

- **Idle baseline (3 repeats × 32.0 s, P0 CUDA-context idle on GPU 0):** **`29.77 ± 0.82 W`** (`28.83, 30.25, 30.24 W`).
- **Maximum particle capacity reached on one Tesla T4:** **`N_max = 536,870,912` (`2²⁹` = 536.9 million particles, `13,312.1 MB` VRAM)**; stopped by VRAM OOM at `N = 2³⁰ = 1,073,741,824`.
- **State encoding & geometric readout:** 1 bit per particle is written as a `+π` rectified meridional phase offset (`psi0 = (psi_base + bit * π) mod 2π`), particles advance by `T` time steps (`dt = 1/30 s`) writing 3D world positions `(x_w, y_w, z_l)` every step, and each bit is read back strictly from `(x_w, y_w, z_l)` by inverting the ring transform and comparing recovered meridional angle `θ` against the two phase branches.
- **Exactness:** **`0` bit errors** across every single particle in every climb step (`N = 2²⁰ .. 2²⁹`) and across all three saturated repeats (`> 2 × 10¹¹` bit write/read checks verified).

### Saturated Particle Throughput, State Throughput & Direct GPU Memory Comparison (`N_max = 536,870,912`, Idle-Subtracted)

| Measurement (Tesla T4 GPU 0, 3 Repeats × ≥ 32 s) | Gross Power (W) | Particle Updates / s | Particle Updates / J (Net) | Bits Written & Read / s | Bits Written & Read / J (Net ± Stdev) | Bit Errors |
|---|---:|---:|---:|---:|---:|---:|
| **Static particle load alone** (`T = 420–440` steps/rep) | 69.04 | **7.044 × 10⁹ ± 2.84 × 10⁸** | **1.794 × 10⁸ ± 2.45 × 10⁶** | — | — | **0** *(verified at final `T`)* |
| **Particle load + state R/W (`T = 1` step)** | 67.86 | 2.605 × 10⁹ | 6.841 × 10⁷ | **2.605 × 10⁹ ± 4.31 × 10⁷** | **6.841 × 10⁷ ± 2.23 × 10⁶** | **0** |
| **Particle load + state R/W (`T = 30` steps = 1.0 s)** | 69.07 | 6.700 × 10⁹ | 1.705 × 10⁸ | **2.233 × 10⁸ ± 9.92 × 10⁵** | **5.685 × 10⁶ ± 1.03 × 10⁵** | **0** |
| **Direct GPU memory R/W (`uint8`, 1 bit/byte)** | 68.36 | — | — | **3.189 × 10¹⁰ ± 1.52 × 10⁷** | **8.267 × 10⁸ ± 1.69 × 10⁷** | **0** |
| **Direct GPU memory R/W (`uint32`, 32 bits/word)** | 68.37 | — | — | **5.398 × 10¹¹ ± 1.98 × 10⁸** | **1.399 × 10¹⁰ ± 3.00 × 10⁸** | **0** |

### Separate Particle-Load Cost vs. Incremental State-Throughput Cost at Saturation (`N_max = 536,870,912`)

Subtracting the static particle-only load energy (`2.9938 ± 0.0406 J` per `536.9M` particle-step update, `5.576 nJ/update`) from the combined particle + state R/W energy isolates the incremental state-throughput cost:

| Cycle Config (`536,870,912` Bits / Cycle) | Total Cycle Cost (Net J) | Static Particle-Load Cost (Net J) | Incremental State-Throughput Cost (Net J) | Incremental Cost / Bit (Net J) | State Throughput / Marginal J (Bits / J) | State Throughput / Total J (Bits / J) | State Throughput (Bits / s) | Bit Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T = 1` step** (`536.9M` updates/cyc) | **7.853 ± 0.261** | **2.994 ± 0.041** | **4.860 ± 0.301** | **9.052 × 10⁻⁹** | **1.108 × 10⁸ ± 6.63 × 10⁶** | 6.841 × 10⁷ | 2.605 × 10⁹ | **0** |
| **`T = 30` steps** (`16.11B` updates/cyc) | **94.463 ± 1.731** | **89.813 ± 1.217** | **4.650 ± 2.936** | **8.662 × 10⁻⁹** | **1.434 × 10⁸ ± 6.64 × 10⁷** | 5.685 × 10⁶ | 2.233 × 10⁸ | **0** |

- **Incremental state step (net of static particle load):** **4.65 to 4.86 J** per **536.9M** bits (**8.9 nJ/bit**, or **1.11 × 10⁸** bits per marginal joule at one step).
- **Same-card GPU memory baselines (measured):** **8.27 × 10⁸** bits/J at one bit per byte (`uint8`), and **1.40 × 10¹⁰** bits/J packed **32** to a word (`uint32`).
- **Fixed-domain fluid comparison (measured):** At one flow step between write and read, the particle tier delivers **2.2 × 10⁸** times the fixed-domain fluid's **0.31** exact answers per joule on the same card.

Command run for the binary virtual-particles test:
```bash
cd job_particles && python3 run_binary.py
```

### Multi-Radix Phase State: Binary (`B = 2`), Ternary Trit (`B = 3`), and `Z/12 = Trit × Z/4` (`B = 12`)

On the same exact closed-form circulation and Tesla T4 GPU 0 (`job_particles/run.py`, `particles_radix_kernels.cu`, `job_particles/results/particles_radix_results.json`), three phase-encoded symbol radices were measured side by side from `N = 1,048,576` up to the VRAM ceiling **`N_max = 536,870,912`** (`13,312.2 MB` VRAM; OOM at `1,073,741,824`), three repeats × ≥ 32 s, NVML idle-subtracted:

- **Idle baseline (3 repeats × 32.0 s, GPU 0):** **`29.68 ± 1.02 W`**.
- **Static particle load alone (`N_max = 536,870,912`):** `67.68 W` gross, `6.920 × 10⁹` updates/s, `1.820 × 10⁸` updates/J (net), **`2.951 ± 0.058 J`** per `536.9M` particle-step update.
- **Radices & 3D-position readout:**
  - **Binary (`B = 2`, `1.00000` bit/sym):** offsets `{0, π}`.
  - **Ternary trit (`B = 3`, `log₂ 3 = 1.58496` bits/sym):** offsets `{0, 2π/3, 4π/3}` (the trit of Theorem A10).
  - **12-branch dial (`B = 12`, `Z/12 = Trit × Z/4`, `log₂ 12 = 3.58496` bits/sym):** offsets `2πk/12` (`k = 0..11`).
  - Each symbol is read back strictly from the 3D world position `(x_w, y_w, z_l)` alone via ring inverse transform → `(u, w)` → meridional angle `θ` → forward shell phase table `ψ(θ)` → nearest branch `k = round(B · Δψ / 2π) mod B`.
- **Exactness:** **`0` symbol errors across all `3,507,747,815,424` (`3.51 × 10¹²`) verified symbol write/advance/readback checks** across every `N`, `T`, radix, and repeat.

#### Throughput & Energy at the VRAM Ceiling (`N_max = 536,870,912`, Idle-Subtracted)

| Radix & Horizon (`N = 536,870,912`) | Bits / Sym | Gross Power (W) | Symbols / s | Bits / s | Symbols / J (Net ± Stdev) | Bits / J Total (Net ± Stdev) | Bits / Marginal J (Above Static Load) | Errors / Checked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Binary `B = 2` (`T = 1`)** | 1.00000 | 67.25 | 2.936 × 10⁹ | 2.936 × 10⁹ | **7.818 × 10⁷ ± 2.17 × 10⁶** | **7.818 × 10⁷ ± 2.17 × 10⁶** | 1.373 × 10⁸ ± 8.48 × 10⁶ | **0** / 2.824 × 10¹¹ |
| **Ternary `B = 3` (`T = 1`)** | 1.58496 | 67.25 | 2.935 × 10⁹ | 4.652 × 10⁹ | **7.817 × 10⁷ ± 2.12 × 10⁶** | **1.239 × 10⁸ ± 3.35 × 10⁶** | 2.176 × 10⁸ ± 1.32 × 10⁷ | **0** / 2.824 × 10¹¹ |
| **`Z/12` `B = 12` (`T = 1`)** | 3.58496 | 67.36 | 2.931 × 10⁹ | 1.051 × 10¹⁰ | **7.782 × 10⁷ ± 2.15 × 10⁶** | **2.790 × 10⁸ ± 7.72 × 10⁶** | 4.883 × 10⁸ ± 2.99 × 10⁷ | **0** / 2.824 × 10¹¹ |
| **Binary `B = 2` (`T = 30`)** | 1.00000 | 67.59 | 2.176 × 10⁸ | 2.176 × 10⁸ | **5.742 × 10⁶ ± 1.59 × 10⁵** | **5.742 × 10⁶ ± 1.59 × 10⁵** | 1.615 × 10⁸ ± 9.64 × 10⁷ | **0** / 2.094 × 10¹⁰ |
| **Ternary `B = 3` (`T = 30`)** | 1.58496 | 67.54 | 2.176 × 10⁸ | 3.448 × 10⁸ | **5.749 × 10⁶ ± 1.56 × 10⁵** | **9.112 × 10⁶ ± 2.47 × 10⁵** | 2.646 × 10⁸ ± 1.59 × 10⁸ | **0** / 2.094 × 10¹⁰ |
| **`Z/12` `B = 12` (`T = 30`)** | 3.58496 | 67.51 | 2.176 × 10⁸ | 7.801 × 10⁸ | **5.754 × 10⁶ ± 1.51 × 10⁵** | **2.063 × 10⁷ ± 5.41 × 10⁵** | 6.189 × 10⁸ ± 3.96 × 10⁸ | **0** / 2.094 × 10¹⁰ |

- **Scaling across `N` (`T = 1`, net bits/J):**
  - `N = 1,048,576`: Binary `8.185 × 10⁷`, Ternary `1.333 × 10⁸`, `Z/12` `2.961 × 10⁸` (`0` errors across `9.00 × 10¹¹` symbols).
  - `N = 16,777,216`: Binary `7.882 × 10⁷`, Ternary `1.257 × 10⁸`, `Z/12` `2.815 × 10⁸` (`0` errors across `8.56 × 10¹¹` symbols).
  - `N = 134,217,728`: Binary `7.810 × 10⁷`, Ternary `1.238 × 10⁸`, `Z/12` `2.792 × 10⁸` (`0` errors across `8.41 × 10¹¹` symbols).
  - `N = 536,870,912`: Binary `7.818 × 10⁷`, Ternary `1.239 × 10⁸`, `Z/12` `2.790 × 10⁸` (`0` errors across `8.47 × 10¹¹` symbols).
- **Multi-radix gain vs. direct GPU memory:** Because O(1) forward-table readout costs the same per particle regardless of `B` (`~7.8 × 10⁷` symbols/J at `T = 1`, `~5.75 × 10⁶` symbols/J at `T = 30`), bits/J scales directly by `log₂ B`: Ternary yields `1.585×` Binary and `Z/12` yields `3.57–3.59×` Binary. At `Z/12` (`T = 1`), total throughput (`2.79 × 10⁸` bits/J) remains `2.96×` below direct `uint8` GPU memory (`8.27 × 10⁸` bits/J) and `50.2×` below packed `uint32` GPU memory (`1.40 × 10¹⁰` bits/J); on marginal state cost alone (`4.88 × 10⁸` bits/marginal-J at `T = 1`, `6.19 × 10⁸` at `T = 30`), it remains `1.69×` / `1.34×` below `uint8` and `28.7×` / `22.6×` below packed `uint32`.

#### Exhaustive Worst-Case Readout Margins Over All `536,870,912` Particles

Every single particle at `N_max = 536,870,912` was audited on GPU for the smallest distance to any adjacent branch against the largest single-particle readout error across all 3 repeats:

| Radix & Horizon (`N = 536,870,912`) | Phase `ψ` Min Branch Sep / Max Err (Ratio) | Phase Half-Margin / Max Err | Meridional `θ` Min Branch Sep / Max Err (Ratio) | 3D Euclidean Min Branch Sep / Max Err (Ratio) |
|---|---:|---:|---:|---:|
| **Binary `B = 2` (`T = 1`)** | **3.1416 rad** / **8.23 × 10⁻⁶ rad** (**381,936×**) | 190,968× | **1.7488 rad** / **8.58 × 10⁻⁶ rad** (**203,752×**) | **0.2933 m** / **1.75 × 10⁻⁶ m** (**167,389×**) |
| **Ternary `B = 3` (`T = 1`)** | **2.0944 rad** / **8.58 × 10⁻⁶ rad** (**244,015×**) | 122,007× | **0.9874 rad** / **8.58 × 10⁻⁶ rad** (**115,046×**) | **0.2525 m** / **1.86 × 10⁻⁶ m** (**135,574×**) |
| **`Z/12` `B = 12` (`T = 1`)** | **0.5236 rad** / **8.70 × 10⁻⁶ rad** (**60,168×**) | 30,084× | **0.2154 rad** / **8.70 × 10⁻⁶ rad** (**24,755×**) | **0.0744 m** / **1.88 × 10⁻⁶ m** (**39,691×**) |
| **Binary `B = 2` (`T = 30`)** | **3.1416 rad** / **8.70 × 10⁻⁶ rad** (**361,008×**) | 180,504× | **1.7488 rad** / **8.82 × 10⁻⁶ rad** (**198,245×**) | **0.2933 m** / **1.84 × 10⁻⁶ m** (**159,528×**) |
| **Ternary `B = 3` (`T = 30`)** | **2.0944 rad** / **8.82 × 10⁻⁶ rad** (**237,420×**) | 118,710× | **0.9874 rad** / **9.06 × 10⁻⁶ rad** (**108,991×**) | **0.2525 m** / **2.11 × 10⁻⁶ m** (**119,949×**) |
| **`Z/12` `B = 12` (`T = 30`)** | **0.5236 rad** / **8.82 × 10⁻⁶ rad** (**59,355×**) | 29,678× | **0.2154 rad** / **9.06 × 10⁻⁶ rad** (**23,778×**) | **0.0744 m** / **2.07 × 10⁻⁶ m** (**35,886×**) |

Command run for the multi-radix (`B = 2, 3, 12`) virtual-particles test:
```bash
cd job_particles && python3 run.py
```

---

## The Particle Engine Computing: 200-Junction Fibonacci Machine in Circulation Particles (Tesla T4, GPU 0)

The complete state of the 200-junction Aquarius Fibonacci processor (`204` signals: `64` Register A + `64` Register B + `72` Ripple-Carry Adder + `CONST0`, `CONST1`, `PHI1`, `PHI2`) was held directly in live particles of the exact closed-form Aquarius circulation (`generate_exact_data.py` & `FlowParticles.ts`, 5 rational shells `n ∈ {16, 15, 14, 13, 12}`, `W = 2,048` inverse-phase lookup table, 12 vessels on `Z/12Z`), with every junction output and latch bit encoded as a `+π` rectified meridional phase offset on its own particle (`204 × M` live circulating particles). On every clock tick:

1. The closed-form circulation flow advances all `204 × M` particles by one time step (`dt = 1/30 s`, modulo the exact 900-frame / 30.0 s rational closure period), writing updated 3D world positions `(x_w, y_w, z_l)`.
2. Across both levelised clock phases (`464` Theorem A10 junction evaluations/tick), every input bit is read strictly from its particle's 3D world position `(x_w, y_w, z_l)` (ring inverse transform → local `(x_l, y_l, z_l)` → `(u, w)` → meridional `atan2` → nearest phase branch), Theorem A10 (`p = (a + b) / 3`, `y = [p < 0.5]`) is evaluated, and every output bit is written back as a `+π` phase offset and updated 3D world position.

Measured on one NVIDIA Tesla T4 (GPU 0, Driver `580.178.04`, CUDA `13.0`, PyTorch `2.11.0+cu130`) using NVML `nvmlDeviceGetTotalEnergyConsumption`, ≥ 32 s per size, idle-subtracted, repeated three times from `M = 1` up to the VRAM ceiling (`job_particle_compute/results/particle_compute_results.json`, `particle_compute_kernels.ptx`).

- **Idle baseline (3 repeats × 32.0 s, P0 CUDA-context idle on GPU 0):** **`29.85 ± 0.27 W`** (`30.16, 29.69, 29.69 W`).
- **Maximum capacity reached on one Tesla T4:** **`M_max = 4,194,304` (`2²²`) parallel 200-junction Fibonacci machines = `855,638,016` live circulating particles (`13,056.1 MB` VRAM)**; stopped by VRAM OOM at `M = 8,388,608` (`1,711,276,032` particles, requiring `25.50 GiB`).
- **Exactness:** **`0` register mismatches** against `F(k) mod 256` across **`2,095,114,363` total verified Fibonacci machine-steps** across all `M` and all 3 repeats, and **`0` Theorem A10 mismatches** across all `200 × M` junctions audited strictly from 3D particle positions after every repeat (including `838,860,800` junctions audited per repeat at `M = 4,194,304`).

### Scaling Curve: `M = 1` to `M = 4,194,304` Machines on One Tesla T4 (Idle-Subtracted)

| `M` Machines | Live Particles (`204 × M`) | VRAM (MB) | Gross / Net Power (W) | Machine-Steps / s | J / Batch-Tick (Net ± Stdev) | J / Fibonacci Step (Net ± Stdev) | Gross J / Step | Machine-Steps / J (Net ± Stdev) | Reg / A10 Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 204 | 0.1 | 47.51 / 17.66 | 1.018 × 10³ | **1.735 × 10⁻² ± 3.40 × 10⁻⁴** | **1.735 × 10⁻² ± 3.40 × 10⁻⁴** | 4.668 × 10⁻² | **5.765 × 10¹ ± 1.13** | 0 / 0 |
| **16** | 3,264 | 0.1 | 47.77 / 17.92 | 1.447 × 10⁴ | **1.982 × 10⁻² ± 7.56 × 10⁻⁴** | **1.239 × 10⁻³ ± 4.72 × 10⁻⁵** | 3.302 × 10⁻³ | **8.081 × 10² ± 31.5** | 0 / 0 |
| **256** | 52,224 | 0.9 | 48.46 / 18.61 | 2.149 × 10⁵ | **2.217 × 10⁻² ± 3.93 × 10⁻⁴** | **8.661 × 10⁻⁵ ± 1.54 × 10⁻⁶** | 2.255 × 10⁻⁴ | **1.155 × 10⁴ ± 2.07 × 10²** | 0 / 0 |
| **4,096** | 835,584 | 12.8 | 68.19 / 38.35 | 2.256 × 10⁶ | **6.963 × 10⁻² ± 7.10 × 10⁻⁴** | **1.700 × 10⁻⁵ ± 1.73 × 10⁻⁷** | 3.023 × 10⁻⁵ | **5.883 × 10⁴ ± 6.03 × 10²** | 0 / 0 |
| **65,536** | 13,369,344 | 204.1 | 66.87 / 37.03 | 4.300 × 10⁶ | **5.643 × 10⁻¹ ± 4.97 × 10⁻³** | **8.610 × 10⁻⁶ ± 7.58 × 10⁻⁸** | 1.555 × 10⁻⁵ | **1.162 × 10⁵ ± 1.03 × 10³** | 0 / 0 |
| **1,048,576** | 213,909,504 | 3,264.1 | 67.05 / 37.21 | 4.690 × 10⁶ | **8.318 ± 0.073** | **7.933 × 10⁻⁶ ± 6.94 × 10⁻⁸** | 1.430 × 10⁻⁵ | **1.261 × 10⁵ ± 1.11 × 10³** | 0 / 0 |
| **2,097,152** | 427,819,008 | 6,528.1 | 67.06 / 37.22 | 4.711 × 10⁶ | **16.57 ± 0.14** | **7.900 × 10⁻⁶ ± 6.46 × 10⁻⁸** | 1.424 × 10⁻⁵ | **1.266 × 10⁵ ± 1.04 × 10³** | 0 / 0 |
| **4,194,304** | **855,638,016** | **13,056.1** | **67.23 / 37.38** | **4.737 × 10⁶** | **33.10 ± 0.14** | **7.891 × 10⁻⁶ ± 3.22 × 10⁻⁸** | **1.419 × 10⁻⁵** | **1.267 × 10⁵ ± 5.18 × 10²** | **0 / 0** |

- **Saturation:** Batch-tick energy is nearly flat from `M = 1` to `M = 256` (`1.74 × 10⁻²` to `2.22 × 10⁻² J/batch-tick`), power hits the T4's board limit (`68.2 W`) at `M = 4,096`, and throughput saturates cleanly from `M = 1,048,576` through the VRAM ceiling at `M = 4,194,304` (`4.69 × 10⁶` to `4.74 × 10⁶` machine-steps/s, `7.891 × 10⁻⁶ J/step` = **`1.267 × 10⁵` machine-steps/J**, a `2,199×` efficiency gain over `M = 1`).

### Four-Tier Comparison on the Same Tesla T4 (GPU 0, Idle-Subtracted)

| Tier (Same Card & NVML Protocol) | Configuration | Net J / Fibonacci Step | Gross J / Step | Machine-Steps / Joule (Net) | Ratio vs. Native | Ratio vs. Particle Engine (`M = 4M`) |
|---|---|---:|---:|---:|---:|---:|
| **1. Native** | 8-bit `A, B ← B, (A + B) mod 256` (`M = 1,048,576`) | **1.155 × 10⁻¹¹** | 2.259 × 10⁻¹¹ | **8.658 × 10¹⁰** | **1.0×** | 1.46 × 10⁻⁶× |
| **2. Junction** | Levelised 200-junction A10 processor (`M = 1,048,576`, `464` evals/tick) | **1.499 × 10⁻⁷** | 2.882 × 10⁻⁷ | **6.671 × 10⁶** | 1.30 × 10⁴× | 1.90 × 10⁻²× (`52.6×` cheaper) |
| **3. Particle Engine** | 200-junction A10 in `204` live circulation particles (`M = 4,194,304`, `855.6M` pts) | **7.891 × 10⁻⁶** | 1.419 × 10⁻⁵ | **1.267 × 10⁵** | **6.83 × 10⁵×** | **1.0×** |
| **3. Particle Engine (matched `M`)** | 200-junction A10 in `204` live circulation particles (`M = 1,048,576`, `213.9M` pts) | **7.933 × 10⁻⁶** | 1.430 × 10⁻⁵ | **1.261 × 10⁵** | 6.87 × 10⁵× | 1.005× |
| **4. Fluid (3D `d=8`, batched)** | Batched 3D D3Q19 `N = 256` (`7.70 J/settle × 464`) | **3.573 × 10³** | 6.965 × 10³ | **2.799 × 10⁻⁴** | 3.09 × 10¹⁴× | **4.53 × 10⁸×** |
| **4. Fluid (3D `d=8`, unbatched)** | Unmodified `triodos_lbm.py` (`27.85 J/settle × 464`) | **1.292 × 10⁴** | 3.267 × 10⁴ | **7.740 × 10⁻⁵** | 1.12 × 10¹⁵× | **1.64 × 10⁹×** |
| **4. Fluid (3D `d=16`, unbatched)** | Unmodified `triodos_lbm.py` (`140.60 J/settle × 464`) | **6.524 × 10⁴** | 1.258 × 10⁵ | **1.533 × 10⁻⁵** | 5.65 × 10¹⁵× | **8.27 × 10⁹×** |

Command run for the particle-engine computing benchmark:
```bash
cd job_particle_compute && python3 run.py
```

---

## Frequency Channels in the Particle State: Two Torus Clocks + Five Rational Shells (Tesla T4, GPU 0)

Each particle of the exact closed-form Aquarius circulation carries up to **three independent channels** encoded simultaneously into a single 3D world position `(x_w, y_w, z_l)` (`job_particle_channels/run.py`, `channels_kernels.cu`, `job_particle_channels/results/channels_results.json`, `channels_kernels.ptx`):

1. **Channel 1 — Meridional clock (`ψ`):** independent symbol in `Z/2`, `Z/3`, or `Z/12` (`2πk / B_ψ` phase offset).
2. **Channel 2 — Swirl clock (`λ`, Theorem A5):** independent symbol in `Z/2`, `Z/3`, or `Z/12` (`2πk / B_λ` phase offset, evolving at `ω_λ = π/6`).
3. **Channel 3 — Rational shell frequency (`s ∈ {0, 1, 2, 3, 4}`):** one of five nested invariant tori with periods `T_ψ = 72 / n` (`n ∈ {16, 15, 14, 13, 12}`) and distinct invariant radii `a_s ∈ {0.128514, 0.293012, 0.372796, 0.422385, 0.454459}` (`min Δa = a₄ - a₃ = 0.032074`).

**Readout strictly from 3D world position `(x_w, y_w, z_l)` alone:** after inverting the vessel ring transform to local `(x_l, y_l, z_l)` and computing `u = (x_l² + y_l²) / R_v²`, `w = z_l / H_v`, all three channels separate algebraically with zero crosstalk:
- **Shell `s`:** invariant torus radius `a_meas = √((0.5 - u)² + u · w²)` decoded against the four exact midpoints `{0.210763, 0.332904, 0.397590, 0.438422}`.
- **Swirl `λ`:** `λ_meas = atan2(x_l, y_l) mod 2π`, independent of shell and meridional angle (strictly nonsingular since `√u ≥ 0.2134` on all 5 shells).
- **Meridional `ψ`:** `θ_meas = atan2(w√u, 0.5 - u) mod 2π`, mapped through the **decoded** shell's forward table `ψ_s(θ_meas)` and shifted by `ω_ψ(s) · τ`.

Measured on one NVIDIA Tesla T4 (GPU 0, Driver `580.178.04`, CUDA `13.0`, PyTorch `2.11.0+cu130`) using NVML `nvmlDeviceGetTotalEnergyConsumption`, ≥ 32 s per configuration, idle-subtracted, repeated three times up to the VRAM ceiling.

- **Idle baseline (3 repeats × 32.0 s, P0 CUDA-context idle on GPU 0):** **`32.04 ± 0.83 W`**.
- **Maximum particle capacity reached on one Tesla T4:** **`N_max = 536,870,912` (`2²⁹` particles, `12,800.2 MB` VRAM, `25 B/particle`)**; stopped by VRAM OOM at `N = 1,073,741,824` (`25.00 GiB`).
- **Static particle load alone (`N_max = 536,870,912`, reading live shell array):** `66.21 W` gross, `5.566 × 10⁹` updates/s, `1.628 × 10⁸` updates/J (net), **`3.299 ± 0.073 J`** per `536.9M` particle-step update.
- **Exactness:** **`0` errors across every single channel (`0` total, `0` `ψ`, `0` `λ`, `0` shell)** over **`2,184,568,635,392` (`2.185 × 10¹²`) verified multi-channel particles** across all 16 configurations and 3 repeats.

### Multi-Channel Capacity & Energy Beside Single-Channel Radices and Direct GPU Memory (`N_max = 536,870,912`, Idle-Subtracted)

| Configuration (Tesla T4 GPU 0, `N = 536,870,912`) | Channels / Particle | States / Particle | Bits / Particle | Horizon `T` | Bits / s | Bits / J Total (Net ± Stdev) | Bits / Marginal J (Above Static Load) | Ratio vs. `uint8` Mem (`8.27×10⁸`) | Ratio vs. `uint32` Mem (`1.40×10¹⁰`) | Errors (`ψ, λ, sh`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1-ch Binary `B = 2`** *(prior radix run)* | 1 | 2 | 1.00000 | 1 | 2.936 × 10⁹ | **7.818 × 10⁷ ± 2.17 × 10⁶** | 1.373 × 10⁸ | 0.095× | 179.0× below | 0 |
| **1-ch Ternary `B = 3`** *(prior radix run)* | 1 | 3 | 1.58496 | 1 | 4.652 × 10⁹ | **1.239 × 10⁸ ± 3.35 × 10⁶** | 2.176 × 10⁸ | 0.150× | 112.9× below | 0 |
| **1-ch `Z/12` `B = 12`** *(prior radix run)* | 1 | 12 | 3.58496 | 1 | 1.051 × 10¹⁰ | **2.790 × 10⁸ ± 7.72 × 10⁶** | 4.883 × 10⁸ | 0.337× | 50.2× below | 0 |
| **1-ch `Z/12` (`12 × 1`)** *(in-run check)* | 1 | 12 | 3.58496 | 1 | 8.345 × 10⁹ | **2.470 × 10⁸ ± 8.28 × 10⁶** | 4.292 × 10⁸ | 0.299× | 56.7× below | **0** (`0, —, —`) |
| **2-ch Binary × Binary (`2 × 2`)** | 2 | 4 | 2.00000 | 1 | 4.346 × 10⁹ | **1.292 × 10⁸ ± 3.08 × 10⁶** | 2.144 × 10⁸ | 0.156× | 108.3× below | **0** (`0, 0, —`) |
| **2-ch Ternary × Ternary (`3 × 3`)** | 2 | 9 | 3.16993 | 1 | 6.768 × 10⁹ | **2.012 × 10⁸ ± 4.67 × 10⁶** | 3.303 × 10⁸ | 0.243× | 69.5× below | **0** (`0, 0, —`) |
| **2-ch `Z/12 × Z/12` (`12 × 12`)** | 2 | 144 | 7.16993 | 1 | 1.530 × 10¹⁰ | **4.561 × 10⁸ ± 1.30 × 10⁷** | 7.500 × 10⁸ | 0.552× | 30.7× below | **0** (`0, 0, —`) |
| **3-ch `2 × 2 × 5`** | 3 | 20 | 4.32193 | 1 | 9.124 × 10⁹ | **2.711 × 10⁸ ± 7.46 × 10⁶** | 4.419 × 10⁸ | 0.328× | 51.6× below | **0** (`0, 0, 0`) |
| **3-ch `3 × 3 × 5`** | 3 | 45 | 5.49185 | 1 | 1.155 × 10¹⁰ | **3.436 × 10⁸ ± 8.94 × 10⁶** | 5.589 × 10⁸ | 0.416× | 40.7× below | **0** (`0, 0, 0`) |
| **3-ch `12 × 12 × 5`** | **3** | **720** | **9.49185** | **1** | **1.993 × 10¹⁰** | **5.940 × 10⁸ ± 1.48 × 10⁷** | **9.664 × 10⁸ ± 5.14 × 10⁷** | **0.719×** *(marg 1.17×)* | **23.6× below** *(marg 14.5×)* | **0** (`0, 0, 0`) |
| **2-ch `2 × 2`** | 2 | 4 | 2.00000 | 30 | 3.475 × 10⁸ | **1.026 × 10⁷ ± 2.68 × 10⁵** | 2.823 × 10⁸ | 0.012× | 1,363× below | **0** (`0, 0, —`) |
| **2-ch `3 × 3`** | 2 | 9 | 3.16993 | 30 | 5.507 × 10⁸ | **1.624 × 10⁷ ± 3.94 × 10⁵** | 4.200 × 10⁸ | 0.020× | 861× below | **0** (`0, 0, —`) |
| **2-ch `12 × 12`** | 2 | 144 | 7.16993 | 30 | 1.245 × 10⁹ | **3.679 × 10⁷ ± 9.45 × 10⁵** | 1.030 × 10⁹ | 0.044× | 380× below | **0** (`0, 0, —`) |
| **3-ch `2 × 2 × 5`** | 3 | 20 | 4.32193 | 30 | 7.561 × 10⁸ | **2.221 × 10⁷ ± 5.88 × 10⁵** | 6.830 × 10⁸ | 0.027× | 630× below | **0** (`0, 0, 0`) |
| **3-ch `3 × 3 × 5`** | 3 | 45 | 5.49185 | 30 | 9.622 × 10⁸ | **2.832 × 10⁷ ± 7.34 × 10⁵** | 1.049 × 10⁹ | 0.034× | 494× below | **0** (`0, 0, 0`) |
| **3-ch `12 × 12 × 5`** | **3** | **720** | **9.49185** | **30** | **1.666 × 10⁹** | **4.895 × 10⁷ ± 1.45 × 10⁶** | **1.907 × 10⁹** | **0.059×** *(marg 2.31×)* | **286× below** *(marg 7.34×)* | **0** (`0, 0, 0`) |
| **Direct GPU memory (`uint8`)** *(same T4)* | — | 2 | 1 / byte | — | 3.189 × 10¹⁰ | **8.267 × 10⁸ ± 1.69 × 10⁷** | — | **1.0×** | 16.9× below | **0** |
| **Direct GPU memory (`uint32`)** *(same T4)* | — | 2³² | 32 / word | — | 5.398 × 10¹¹ | **1.399 × 10¹⁰ ± 3.00 × 10⁸** | — | **16.9×** | **1.0×** | **0** |

- **`N` scaling for 3-channel `12 × 12 × 5` (`9.492` bits/particle, `T = 1`, net bits/J):**
  - `N = 1,048,576`: `6.180 × 10⁸ ± 3.23 × 10⁷` bits/J (`2.087 × 10¹⁰` bits/s, `0` errors across `2.111 × 10¹¹` particles)
  - `N = 16,777,216`: `6.212 × 10⁸ ± 1.25 × 10⁷` bits/J (`2.120 × 10¹⁰` bits/s, `0` errors across `2.144 × 10¹¹` particles)
  - `N = 134,217,728`: `5.881 × 10⁸ ± 3.02 × 10⁶` bits/J (`1.959 × 10¹⁰` bits/s, `0` errors across `1.984 × 10¹¹` particles)
  - `N = 536,870,912`: `5.940 × 10⁸ ± 1.48 × 10⁷` bits/J (`1.993 × 10¹⁰` bits/s, `0` errors across `2.029 × 10¹¹` particles)
- **Channel scaling:** Particle throughput is essentially invariant to the number of channels (`6.26 × 10⁷ – 6.46 × 10⁷` particles/J at `T = 1`; `5.12 × 10⁶ – 5.16 × 10⁶` particles/J at `T = 30`), so total bits/J scales linearly with `bits/particle`. At 3 channels (`12 × 12 × 5`, `9.492` bits/particle, `T = 1`), total throughput reaches **`5.940 × 10⁸` bits/J** (`7.60×` single-channel Binary, `2.13×` single-channel `Z/12`, `71.9%` of direct `uint8` GPU memory, and `23.6×` below packed `uint32` GPU memory). On marginal state energy above the static particle load alone, `3-ch 12 × 12 × 5` delivers **`9.664 × 10⁸` bits/marginal-J** (`T = 1`, `1.17×` `uint8` memory, `14.5×` below `uint32`) and **`1.907 × 10⁹` bits/marginal-J** (`T = 30`, `2.31×` `uint8` memory, `7.34×` below `uint32`).

### Exhaustive Per-Channel Worst-Case Readout Margins Over All `536,870,912` Particles

Every particle at `N_max = 536,870,912` was audited on GPU across all three repeats for the smallest adjacent-branch separation against the largest single-particle readout error on every active channel:

| Configuration (`N = 536,870,912`) | Channel 1: Meridional `ψ` Min Sep / Max Err (Ratio) | Channel 2: Swirl `λ` Min Sep / Max Err (Ratio) | Channel 3: Shell Radius `a` Min Sep / Max Err (Ratio) | Combined 3D Nearest-Neighbor Min Sep / Max Err (Ratio) |
|---|---:|---:|---:|---:|
| **2-ch `2 × 2` (`T = 1`)** | `3.1416` / `8.11 × 10⁻⁶` rad (**387,553×**) | `3.1416` / `2.38 × 10⁻⁶` rad (**1,317,680×**) | — | `0.2933` / `2.22 × 10⁻⁶` m (**132,149×**) |
| **2-ch `3 × 3` (`T = 1`)** | `2.0944` / `8.34 × 10⁻⁶` rad (**250,987×**) | `2.0944` / `3.10 × 10⁻⁶` rad (**675,733×**) | — | `0.2525` / `3.15 × 10⁻⁶` m (**80,224×**) |
| **2-ch `12 × 12` (`T = 1`)** | `0.5236` / `8.46 × 10⁻⁶` rad (**61,863×**) | `0.5236` / `3.34 × 10⁻⁶` rad (**156,867×**) | — | `0.0744` / `3.23 × 10⁻⁶` m (**23,012×**) |
| **3-ch `2 × 2 × 5` (`T = 1`)** | `3.1416` / `9.06 × 10⁻⁶` rad (**346,758×**) | `3.1416` / `2.50 × 10⁻⁶` rad (**1,254,933×**) | `0.032074` / `1.43 × 10⁻⁶` (**22,422×**) | `0.0265` / `2.24 × 10⁻⁶` m (**11,820×**) |
| **3-ch `3 × 3 × 5` (`T = 1`)** | `2.0944` / `8.94 × 10⁻⁶` rad (**234,254×**) | `2.0944` / `2.98 × 10⁻⁶` rad (**702,762×**) | `0.032074` / `1.43 × 10⁻⁶` (**22,422×**) | `0.0265` / `3.17 × 10⁻⁶` m (**8,360×**) |
| **3-ch `12 × 12 × 5` (`T = 1`)** | `0.5236` / `8.58 × 10⁻⁶` rad (**61,004×**) | `0.5236` / `3.10 × 10⁻⁶` rad (**168,933×**) | `0.032074` / `1.43 × 10⁻⁶` (**22,422×**) | `0.0265` / `3.16 × 10⁻⁶` m (**8,383×**) |
| **2-ch `2 × 2` (`T = 30`)** | `3.1416` / `9.06 × 10⁻⁶` rad (**346,758×**) | `3.1416` / `2.74 × 10⁻⁶` rad (**1,145,808×**) | — | `0.2933` / `2.67 × 10⁻⁶` m (**109,772×**) |
| **2-ch `3 × 3` (`T = 30`)** | `2.0944` / `8.58 × 10⁻⁶` rad (**244,015×**) | `2.0944` / `3.10 × 10⁻⁶` rad (**675,733×**) | — | `0.2525` / `3.01 × 10⁻⁶` m (**83,991×**) |
| **2-ch `12 × 12` (`T = 30`)** | `0.5236` / `8.82 × 10⁻⁶` rad (**59,355×**) | `0.5236` / `3.34 × 10⁻⁶` rad (**156,867×**) | — | `0.0744` / `2.99 × 10⁻⁶` m (**24,884×**) |
| **3-ch `2 × 2 × 5` (`T = 30`)** | `3.1416` / `9.54 × 10⁻⁶` rad (**329,420×**) | `3.1416` / `2.62 × 10⁻⁶` rad (**1,197,890×**) | `0.032074` / `1.46 × 10⁻⁶` (**21,964×**) | `0.0620` / `2.60 × 10⁻⁶` m (**23,872×**) |
| **3-ch `3 × 3 × 5` (`T = 30`)** | `2.0944` / `9.18 × 10⁻⁶` rad (**228,170×**) | `2.0944` / `3.10 × 10⁻⁶` rad (**675,733×**) | `0.032074` / `1.46 × 10⁻⁶` (**21,964×**) | `0.0620` / `2.95 × 10⁻⁶` m (**20,982×**) |
| **3-ch `12 × 12 × 5` (`T = 30`)** | `0.5236` / `8.82 × 10⁻⁶` rad (**59,355×**) | `0.5236` / `3.10 × 10⁻⁶` rad (**168,933×**) | `0.032074` / `1.52 × 10⁻⁶` (**21,103×**) | `0.0620` / `3.08 × 10⁻⁶` m (**20,145×**) |

Command run for the multi-channel particle state benchmark:
```bash
cd job_particle_channels && python3 run.py
```
