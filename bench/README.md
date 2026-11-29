# Aquarius GPU Energy Benchmark (`bench/`)

**Author:** 🜘lmtlssss🜐  
**Lab:** aquarius♒︎lab  
**Full Report:** [REPORT.md](REPORT.md)

This directory holds the measured NVIDIA Tesla T4 GPU energy benchmark for advancing independent 8-bit Fibonacci machines (`A, B <- B, (A + B) mod 256`) across three computational tiers, together with capacity scaling, dual-GPU upper-ceiling runs, a fixed-domain crossover study, and a virtual-particles-only benchmark. Every energy number in this folder is **measured** on Tesla T4 hardware through the NVML board energy counter (`nvmlDeviceGetTotalEnergyConsumption`), idle-subtracted against a P0 CUDA-context idle baseline measured under the same protocol, and repeated three times.

## Measured Results

### 1. Three Tiers on One Tesla T4 (`job/kaggle-output/energy_bench_results.json`)

Measured on Tesla T4 GPU 0 (`Driver 580.178.04`, `CUDA 13.0`, `PyTorch 2.11.0+cu130`). Each active tier and the idle baseline (`32.209 ± 0.301 W` over 65.003 s) ran for at least 65 s per repeat across three repeats. All three tiers matched `F(k) mod 256` and Theorem A10 with zero errors.

| Tier (Measured) | Configuration | Net Mean (J / Fibonacci step) | Stdev (3 runs) | Gross Mean (J / step) |
|---|---|---:|---:|---:|
| **1. Native** | 8-bit CUDA kernel (`M = 1,048,576` machines) | **1.155 × 10⁻¹¹** (11.55 pJ) | 9.84 × 10⁻¹⁴ (0.85%) | 2.259 × 10⁻¹¹ |
| **2. Junction level** | Levelised 200-junction Aquarius Theorem A10 processor, both clock phases (`464` junction evaluations/tick, `M = 1,048,576` machines) | **1.499 × 10⁻⁷** (149.9 nJ) | 1.54 × 10⁻⁹ (1.03%) | 2.882 × 10⁻⁷ |
| **3. Fluid level (3D `d=8`)** | 3D D3Q19 `triodos_lbm.py` (`6,338` fluid nodes, `0.216%` max error `< 1% ΔP`, `27.85 ± 0.34 J/settle` net) × `464` evals/tick | **1.292 × 10⁴** (12.92 kJ) | 1.59 × 10² (1.23%) | 3.267 × 10⁴ |
| **3. Fluid level (3D `d=16`)** | 3D D3Q19 `triodos_lbm.py` (`52,634` fluid nodes, `0.681%` max error `< 1% ΔP`, `140.60 ± 1.18 J/settle` net) × `464` evals/tick | **6.524 × 10⁴** (65.24 kJ) | 5.48 × 10² (0.84%) | 1.258 × 10⁵ |

Idle-subtracted measured ratios on one Tesla T4:

- Junction / Native: **1.297 × 10⁴** (`12,972×`)
- Fluid 3D `d=8` / Junction: **8.624 × 10¹⁰**
- Fluid 3D `d=8` / Native: **1.119 × 10¹⁵**
- Fluid 3D `d=16` / Junction: **4.353 × 10¹¹**
- Fluid 3D `d=16` / Native: **5.647 × 10¹⁵**

### 2. Capacity Scaling on One Tesla T4 (`job_capacity/kaggle-output/capacity_results.json`)

Measured across three repeats of at least 32 s per problem size on GPU 0 (idle baseline `31.46 ± 2.29 W`):

- **Batched 3D `d=8` fluid (`N = 1` to `256` junctions):** Net energy per settle drops from **19.13 ± 2.23 J/settle** at `N = 1` to **7.70 ± 0.53 J/settle** at `N = 256` (`3,572.9 J/Fib step`, `0.1303` settles/J).
- **Junction level (`M = 1` to `1,048,576` machines):** Net energy drops from **6.116 × 10⁻⁴ J/machine-tick** at `M = 1` to **1.521 × 10⁻⁷ J/machine-tick** (`6.592 × 10⁶` machine-ticks/J) at `M = 1,048,576`.
- **Native (`M = 1` to `1,048,576` machines):** Net energy drops from **4.967 × 10⁻⁸ J/machine-tick** at `M = 1` to **1.158 × 10⁻¹¹ J/machine-tick** (`8.664 × 10¹⁰` machine-ticks/J) at `M = 1,048,576`.

### 3. Upper Ceiling on Dual Tesla T4 (`job_ceiling/kaggle-output-t4x2/ceiling_results.json`)

Measured across both Tesla T4 GPUs in parallel (`29.12 GiB` usable VRAM, dual-T4 idle baseline `60.08 ± 0.68 W`), doubling problem size by powers of two until VRAM OOM:

| Tier (Measured) | Largest Size Reached | Stopping Limit | Net Energy per Unit Work | Capacity per Joule (Net) |
|---|---|---|---:|---:|
| **1. Native** | **8,589,934,592** machines (`2³³`) | OOM at `2³⁴` | **1.613 × 10⁻¹¹ ± 3.39 × 10⁻¹³** J/machine-tick (`16.1 pJ/step`) | **6.202 × 10¹⁰** machine-ticks / J |
| **2. Junction** | **134,217,728** machines (`2²⁷`, `26.84` billion junctions) | OOM at `2²⁸` | **1.671 × 10⁻⁷ ± 1.79 × 10⁻⁹** J/machine-tick (`0.36 nJ` per junction eval) | **5.986 × 10⁶** machine-ticks / J |
| **3. Fluid (`d=8`)** | **4,096** junctions (`25,960,448` fluid nodes) | OOM at `8,192` | **7.921** J/settle (`3,675.4` J/Fib tick) | **0.1262** settles / J (`2.721 × 10⁻⁴` Fib ticks / J) |

### 4. Fixed-Domain Capacity and Crossover (`job_fixed_domain/kaggle-output/fixed_domain_results.json`)

Measured on Tesla T4 GPU 0 (idle baseline `31.34 ± 0.66 W`) on a fixed `120 × 132 × 24 = 380,160`-node 3D D3Q19 TRT-LBM grid (`1,500` steps/run), packing `K` shrunk A10 triodos junctions into the same box and comparing against direct A10 and native Boolean NAND on the same card. See [engine_vs_native_crossover.svg](engine_vs_native_crossover.svg).

- **Fixed-domain engine energy:** Holds flat across exact-bit densities at **820.25 to 827.36 J/run** (`821.4 J/run` planar exact plateau).
- **Exact `< 1% ΔP` accuracy limit:** Holds at `K = 1` (`0.53% ΔP` worst error) and breaks at `K = 4` (`1.83% ΔP`).
- **Exact detector-bit limit:** Holds through `K = 64` planar (`8×8×1`, `0/256` bit errors, `7.778 × 10⁻²` exact gate answers/J) and `K = 256` 3D (`8×8×4`, `0/1,024` bit errors, `3.103 × 10⁻¹` exact gate answers/J). Planar packing fails at `K = 144` (`12×12×1`, `144/576` bit errors, `66.66% ΔP` worst error) and `K = 256` (`16×16×1`, `832/1,024` bit errors).
- **Same-card gate baselines (net):** Direct A10 junction law delivers **4.173 × 10¹⁰** exact gate answers/J (`2.397 × 10⁻¹¹ J/gate`), native scalar Boolean NAND delivers **8.917 × 10¹⁰** (`1.122 × 10⁻¹¹ J/gate`), and native 32-bit packed Boolean NAND delivers **3.200 × 10¹²** (`3.126 × 10⁻¹³ J/gate`).
- **Crossover points:** The `821.4 J/run` fixed-domain engine floor crosses direct A10 at **W_cross = 3.43 × 10¹³** gates/run, native scalar NAND at **7.32 × 10¹³** gates/run, and native 32-bit packed NAND at **2.63 × 10¹⁵** gates/run, 11 to 13 orders of magnitude above the domain's exact-answer limit.

### 5. Virtual Particles Only on One Tesla T4 (`job_particles/kaggle-output/particles_results.json`)

Measured on one Tesla T4 GPU under the same NVML protocol, running **536,870,912** particles (`2²⁹`) in **13.3 GB** of VRAM. One bit per particle is written as a `+π` phase offset and read back from the 3D position alone, with **0** errors over more than **2 × 10¹¹** checks.

| Tier (Measured) | Configuration | Net Throughput per Joule |
|---|---|---:|
| **5. Virtual particles (updates)** | 536,870,912 particles (`2²⁹`) in 13.3 GB on one Tesla T4 | **1.79 × 10⁸** particle updates / J |
| **5. Virtual particles (state R/W, 1 step)** | `+π` phase offset written and read from 3D position, 1 flow step between | **6.84 × 10⁷** bits written and read / J |
| **5. Virtual particles (state R/W, 30 steps)** | `+π` phase offset written and read from 3D position, 30 flow steps between | **5.69 × 10⁶** bits written and read / J |
| **Same-card GPU memory (1 bit / byte)** | Direct GPU memory write and read-back baseline | **8.27 × 10⁸** bits / J |
| **Same-card GPU memory (32 bits / word)** | Direct GPU memory write and read-back baseline, packed 32 to a word | **1.40 × 10¹⁰** bits / J |

At one flow step between write and read, the **measured** particle tier delivers **2.2 × 10⁸** times the fixed-domain fluid's **0.31** exact answers per joule on the same card.

## Directory Layout

- `REPORT.md`: Full measured tables, per-repeat logs, correctness checks, and commands.
- `fib_netlist.json`: Exact 200-junction Aquarius 8-bit Fibonacci processor netlist.
- `levelise.py`: Tarjan SCC plus Kahn topological leveliser and 1,000-tick CPU verifier.
- `batched_lbm.py`: Vectorized FP64 3D D3Q19 batched LBM solver matching `triodos_lbm.py`.
- `plot_crossover.py` and `engine_vs_native_crossover.svg`: Zero-dependency SVG plot generator and rendered crossover chart.
- `job/`: Single-T4 three-tier benchmark scripts, CUDA kernels, PTX, and measured results.
- `job_capacity/`: Single-T4 capacity scaling sweep scripts, CUDA kernels, and measured results.
- `job_ceiling/`: Dual-T4 upper-ceiling sweep scripts, CUDA kernels, and measured results (`kaggle-output-t4x2/`).
- `job_fixed_domain/`: Fixed-domain packed-junction benchmark scripts, CUDA gate baselines, PTX, and measured results.
- `job_particles/`: Single-T4 virtual-particles-only benchmark scripts, CUDA kernels, PTX, and measured results.
- `engine-opt/`: Matched-width bit-sliced GPU benchmark ([engine-opt/REPORT.md](engine-opt/REPORT.md)): 1.1× the speed and energy efficiency of matched-width native code, Tesla T4, measured (`1.11×` to `1.14×` ticks/s and `1.09×` to `1.13×` ticks/J at widths 32, 64, and 128; `4.031 × 10¹³` junction evals/s at `1.028 × 10¹²` per joule on full AQ-8R on one T4).

## How to Rerun

Rerunning requires Python 3.10+, NumPy, PyTorch with CUDA, `nvcc` (`sm_75` for Tesla T4 or matching GPU architecture), and NVML (`libnvidia-ml.so.1`).

1. Verify the 200-junction levelised netlist locally on CPU over 1,000 ticks:
   ```bash
   python3 levelise.py
   ```
2. Run the single-GPU three-tier benchmark (`~19 min` on one Tesla T4):
   ```bash
   cd job && python3 run.py
   ```
3. Run the single-GPU capacity scaling sweep (`~48 min` on one Tesla T4):
   ```bash
   cd job_capacity && python3 run.py
   ```
4. Run the dual-GPU upper-ceiling sweep (`~66 min` on two Tesla T4 GPUs):
   ```bash
   cd job_ceiling && python3 run.py
   ```
5. Run the fixed-domain capacity and crossover benchmark (`~47 min` on one Tesla T4) and regenerate the SVG plot:
   ```bash
   cd job_fixed_domain && python3 run.py
   cd .. && python3 plot_crossover.py
   ```
6. Run the single-GPU virtual-particles-only benchmark (`~11 min` on one Tesla T4):
   ```bash
   cd job_particles && python3 run.py
   ```
