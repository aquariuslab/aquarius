# Aquarius GPU Energy Benchmark (`bench/`)

**Author:** 🜘lmtlssss🜐  
**Lab:** aquarius♒︎lab  
**Full Reports:** [engine-opt/REPORT.md](engine-opt/REPORT.md) | [REPORT.md](REPORT.md)

This directory holds the measured NVIDIA Tesla T4 GPU speed and energy benchmarks across matched-width bit-sliced native code, the full 180,737-junction AQ-8R computer, the fused on-chip particle engine, multi-channel and multi-radix particle state, particle-engine Fibonacci computing, and the three-tier energy, capacity, dual-T4 ceiling, and fixed-domain crossover runs. Every energy number in this folder is **measured** on Tesla T4 hardware through the NVML board energy counter (`nvmlDeviceGetTotalEnergyConsumption`), idle-subtracted against a P0 CUDA-context idle baseline measured under the same protocol, and repeated three times.

## Primary Native-GPU Baselines (`engine-opt/REPORT.md`)

- **Matched-width bit-sliced Fibonacci (1× and 2× Tesla T4, measured):** 1.1× the speed and energy efficiency of matched-width native code, Tesla T4, measured: **1.11× to 1.14×** faster in machine-ticks/s and **1.09× to 1.13×** more energy-efficient in ticks/J against the matched-width native 8-bit ripple adder across widths `32`, `64`, and `128`, reaching **1.084 × 10¹³** ticks/s and **1.456 × 10¹¹** ticks/J on two T4s (`16` `LOP3` instructions/tick against `20.4` emitted by `nvcc`).
- **Full 180,737-junction AQ-8R computer (1× and 2× Tesla T4, measured):** **4.031 × 10¹³** strict junction evaluations/s (**1.028 × 10¹²** je/J) on one T4 and **8.066 × 10¹³** strict (**9.620 × 10¹³** compiled, **1.246 × 10¹²** je/J) on two T4s (`0` mismatches over `1,000` differential programs × `24` cycles).
- **Fused on-chip particle engine (`engine-opt/results/bench_particles_results.json`, `bench_pass_c_results.json`, `bench_pass_d_results.json`, `bench_pass_e_results.json`, `bench_dram_537m_results.json`, measured on Tesla T4, 0 errors):**
  - Single-channel on-chip (`K = 12`, `T = 1`): **3.664 × 10¹⁰** updates/s and **3.371 × 10⁹** net bits/J on one T4 (**7.229 × 10¹⁰** updates/s and **3.431 × 10⁹** net bits/J on two T4s; `0` errors over `6.805 × 10¹³` checks). Multi-step advance reaches **8.253 × 10¹⁰** updates/s on one T4 and **1.602 × 10¹¹** updates/s on two T4s.
  - Three-channel fused particles (Pass C, `(4096, 4096, 64)`): 30 bits per particle at **7.50×10^9** updates per second (`7.497 × 10⁹`, `1.444 × 10¹⁰` on two T4s) and **6.13×10^9** bits per joule (`6.128 × 10⁹`, `6.022 × 10⁹` on two T4s), with `0` errors over `1.042 × 10¹⁴` checks.
  - Shared-memory three-channel particles (Pass E, `(16384, 16384, 256)`): Three channels per particle at 36 bits: **8.90×10^9** bits per joule on one T4 (`8.901 × 10⁹`) and **8.96×10^9** on two (`8.956 × 10⁹`), measured on Tesla T4 with 0 errors across **6.26×10^13** checks (`6.257 × 10¹³`). Beside it on the same card: the native one-pass byte-per-symbol store at the same twelve-level encoding runs at **8.79×10^9** on one T4 and **8.04×10^9** on two (the particle state is **1.01×** and **1.11×** of it); the native one-pass packed 32-bit store runs at **2.37×10^10** (the particle state reaches **38%** of it).
  - Computing inside particle registers (Pass D): 32-bit adds computed inside particle registers at **6.86×10^9** per second (`6.863 × 10⁹`) and **4.8 nJ** each (`0.004796 µJ`). The 200-junction Fibonacci machine in 13 multi-channel particles runs at **9.3×10^8** steps per second (`9.275 × 10⁸`) and **36 nJ** per step (`0.03604 µJ`), **219×** better than the earlier `7.89 µJ` particle-computing tier.
  - Neutral same-card native baselines: native GPU memory at **1.40×10^10** bits per joule (`2.37×10^10` for single-pass 32-bit words); the native 8-bit Fibonacci kernel at **11.55 pJ** per step at `M = 1,048,576` on one T4; the compiled LUT-3 network at **1.03×10^12** junction evaluations per joule.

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

- Junction / Native: **1.297 × 10⁴** (`12,972×`; legacy scalar FP32 table loop; matched-width bit-sliced LUT-3 netlist runs at **1.11×–1.14×** native speed and **1.09×–1.13×** energy efficiency, see Primary Native-GPU Baselines above)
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
| **Fused on-chip particles (`K = 12`, `1× / 2× T4`, `engine-opt/`)** | Register-resident write + 3D advance + inverse read (`T = 1`) | **3.371 × 10⁹** / **3.431 × 10⁹** bits / J |
| **Native GPU memory (`uint8`, 1 bit / byte)** | Direct GPU memory write and read-back baseline | **8.27 × 10⁸** bits / J |
| **Native GPU memory (`uint32`, 32 bits / word)** | Direct GPU memory write and read-back baseline, packed 32 to a word | **1.40 × 10¹⁰** bits / J |

For the streaming `N = 536.9M` VRAM benchmark, direct binary state R/W runs at **6.84 × 10⁷** bits/J at `T = 1`; keeping state on-chip in [`engine-opt/REPORT.md`](engine-opt/REPORT.md) Section 3 lifts `T = 1` throughput to **3.664 × 10¹⁰** updates/s (`1× T4`) and **7.229 × 10¹⁰** updates/s (`2× T4`) at **3.371 × 10⁹** and **3.431 × 10⁹** net bits/J (`K = 12`).

### 6. Particle Engine Computing on One Tesla T4 (`job_particle_compute/results/particle_compute_results.json`)

Measured on one Tesla T4 GPU (GPU 0, idle baseline `29.85 ± 0.27 W`), holding all **204** signals of the 200-junction Fibonacci machine (`464` Theorem A10 junction evaluations per tick across both clock phases) directly in live particles of the exact closed-form circulation, with every input read back strictly from its 3D world position. At the VRAM ceiling of **4,194,304** machines (`2²²`, **855,638,016** live particles in **13,056.1 MB** VRAM, OOM at `8,388,608` machines), the **measured** particle engine runs at **7.89 µJ** per step (**1.27 × 10⁵** steps/J) with **0** register errors and **0** Theorem A10 errors across **2,095,114,363** (`2.1 × 10⁹`) verified Fibonacci steps.

| Tier (Measured, Same Tesla T4) | Configuration | Net Energy / Fibonacci Step | Machine-Steps / J (Net) |
|---|---|---:|---:|
| **6. Particle engine computing** | 200-junction Fibonacci machine in 204 live circulation particles (`4,194,304` machines, `855,638,016` particles) | **7.891 × 10⁻⁶ J** (`7.89 µJ`) | **1.267 × 10⁵** (`1.27 × 10⁵`) |
| **Native 8-bit add (same card)** | 8-bit `A, B <- B, (A + B) mod 256` (`M = 1,048,576`) | **1.155 × 10⁻¹¹ J** | **8.658 × 10¹⁰** |
| **Discrete junction machine (same card)** | Levelised 200-junction A10 processor (`M = 1,048,576`) | **1.499 × 10⁻⁷ J** | **6.671 × 10⁶** |
| **Batched 3D `d=8` fluid (same card, secondary)** | Batched 3D D3Q19 `N = 256` (`7.70 J/settle × 464`) | **3.573 × 10³ J** | **2.799 × 10⁻⁴** |

### 7. Multi-Radix Particle State on One Tesla T4 (`job_particles/results/particles_radix_results.json`)

Measured on one Tesla T4 GPU (GPU 0, idle baseline `29.68 ± 1.02 W`) across **536,870,912** particles (`2²⁹`, **13,312.2 MB** VRAM, OOM at `1,073,741,824`), encoding binary (`B = 2`, `1.00000` bit/symbol), ternary trit (`B = 3`, `1.58496` bits/symbol), and `Z/12` dial (`B = 12`, `3.58496` bits/symbol) phase states read back strictly from 3D world positions. Across all sizes, horizons, radices, and repeats, the run records **0** errors over **3,507,747,815,424** (`3.51 × 10¹²`) verified checks, with exhaustive worst-case phase separation-to-error readout margins of **60,168×** or more at `T = 1` (**59,355×** or more at `T = 30`).

| Tier (Measured, `N = 536,870,912`) | Configuration | Net Bits / J (`T = 1`) | Net Bits / J (`T = 30`) | Worst-Case Phase Readout Margin (`T = 1`) |
|---|---|---:|---:|---:|
| **7. Binary particle state (`B = 2`)** | Offsets `{0, π}`, `1.00000` bit/symbol | **7.818 × 10⁷** (`7.8 × 10⁷`) | **5.742 × 10⁶** | **381,936×** |
| **7. Ternary trit particle state (`B = 3`)** | Offsets `{0, 2π/3, 4π/3}`, `1.58496` bits/symbol (`1.585×` binary) | **1.239 × 10⁸** (`1.24 × 10⁸`) | **9.112 × 10⁶** | **244,015×** |
| **7. `Z/12` particle state (`B = 12`)** | Offsets `2πk/12`, `3.58496` bits/symbol (`3.57×` binary) | **2.790 × 10⁸** (`2.79 × 10⁸`) | **2.063 × 10⁷** | **60,168×** |
| **Same-card GPU memory (1 bit / byte)** | Direct GPU memory write and read-back baseline | **8.27 × 10⁸** | n/a | n/a |
| **Same-card GPU memory (32 bits / word)** | Direct GPU memory write and read-back baseline, packed 32 to a word | **1.40 × 10¹⁰** | n/a | n/a |

### 8. Frequency Channels in the Particle State on One Tesla T4 (`job_particle_channels/results/channels_results.json`)

Measured on one Tesla T4 GPU (GPU 0, idle baseline `32.04 ± 0.83 W`) across **536,870,912** particles (`2²⁹`, **12,800.2 MB** VRAM, OOM at `1,073,741,824`), encoding up to three independent channels simultaneously in each particle's 3D world position: the meridional clock `ψ` (symbol `k ∈ Z/B` with `B = 2`, `3`, or `12`), the swirl clock `λ` (Theorem A5, `ω_λ = π/6`, symbol `k ∈ Z/B` with `B = 2`, `3`, or `12`), and five rational shells with periods `T_ψ = 72/n` for `n ∈ {16, 15, 14, 13, 12}` (`720` states, **9.49** bits per particle, exact `9.49185`). Across all 16 configurations and 3 repeats, the **measured** run records **0** errors across every channel over **2,184,568,635,392** (`2.2 × 10¹²`) verified checks, with exhaustive worst-case readout margins of **61,004×** (`ψ`), **168,933×** (`λ`), and **22,422×** (shell radius `a`) at `T = 1` for `12 × 12 × 5`.

| Tier (Measured, `N = 536,870,912`, `T = 1`) | Configuration | Bits / Particle | Net Bits / J Total | Net Bits / Marginal J |
|---|---|---:|---:|---:|
| **8. 2-ch `2 × 2`** | Meridional `Z/2` × swirl `Z/2` (`4` states) | `2.00000` | **1.292 × 10⁸** | **2.144 × 10⁸** |
| **8. 2-ch `3 × 3`** | Meridional `Z/3` × swirl `Z/3` (`9` states) | `3.16993` | **2.012 × 10⁸** | **3.303 × 10⁸** |
| **8. 2-ch `12 × 12`** | Meridional `Z/12` × swirl `Z/12` (`144` states) | `7.16993` | **4.561 × 10⁸** | **7.500 × 10⁸** |
| **8. 3-ch `2 × 2 × 5`** | Meridional `Z/2` × swirl `Z/2` × 5 shells (`20` states) | `4.32193` | **2.711 × 10⁸** | **4.419 × 10⁸** |
| **8. 3-ch `3 × 3 × 5`** | Meridional `Z/3` × swirl `Z/3` × 5 shells (`45` states) | `5.49185` | **3.436 × 10⁸** | **5.589 × 10⁸** |
| **8. 3-ch `12 × 12 × 5`** | Meridional `Z/12` × swirl `Z/12` × 5 shells (`720` states) | **9.49** (`9.49185`) | **5.94 × 10⁸** (`5.940 × 10⁸`) | **9.66 × 10⁸** (`9.664 × 10⁸`) |
| **Same-card GPU memory (1 bit / byte)** | Direct GPU memory write and read-back baseline (`uint8`) | `1` / byte | **8.27 × 10⁸** | n/a |
| **Same-card GPU memory (32 bits / word)** | Direct GPU memory write and read-back baseline, packed 32 to a word (`uint32`) | `32` / word | **1.40 × 10¹⁰** | n/a |

At `T = 30` flow steps between write and read, `3-ch 12 × 12 × 5` delivers **4.895 × 10⁷** bits per joule total and **1.907 × 10⁹** bits per marginal joule above the static particle load (`3.299 ± 0.073 J` per `536.9M` particle-step update), with **0** errors.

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
- `job_particles/`: Single-T4 virtual-particles-only binary (`run_binary.py`, `particles_kernels.cu`) and multi-radix (`run.py`, `particles_radix_kernels.cu`, `results/`) benchmark scripts, CUDA kernels, PTX, and measured results.
- `job_particle_compute/`: Single-T4 particle-engine 200-junction Fibonacci computing benchmark scripts, CUDA kernels, PTX, and measured results (`results/`).
- `job_particle_channels/`: Single-T4 multi-channel particle state benchmark (meridional clock `ψ`, swirl clock `λ`, and 5 rational shells `T_ψ = 72/n`) scripts, CUDA kernels, PTX, and measured results (`results/`).
- `engine-opt/`: Matched-width bit-sliced GPU, fused on-chip particle, 537M DRAM-matched, Pass C three-channel (`30` bits per particle at `7.50×10^9` updates/s and `6.13×10^9` bits/J), and Pass D particle-register computing (`32`-bit adds at `6.86×10^9`/s and `4.8 nJ`; 200-junction Fibonacci in 13 multi-channel particles at `9.3×10^8` steps/s and `36 nJ`/step) benchmarks ([engine-opt/REPORT.md](engine-opt/REPORT.md)): 1.1× the speed and energy efficiency of matched-width native code, Tesla T4, measured.

## How to Rerun

Rerunning requires Python 3.10+, NumPy, PyTorch with CUDA, `nvcc` (`sm_75` for Tesla T4 or matching GPU architecture), and NVML (`libnvidia-ml.so.1`).

Verify the 200-junction levelised netlist locally on CPU over 1,000 ticks:

```bash
python3 levelise.py
```

Run the single-GPU three-tier benchmark (`~19 min` on one Tesla T4):

```bash
cd job && python3 run.py
```

Run the single-GPU capacity scaling sweep (`~48 min` on one Tesla T4):

```bash
cd job_capacity && python3 run.py
```

Run the dual-GPU upper-ceiling sweep (`~66 min` on two Tesla T4 GPUs):

```bash
cd job_ceiling && python3 run.py
```

Run the fixed-domain capacity and crossover benchmark (`~47 min` on one Tesla T4) and regenerate the SVG plot:

```bash
cd job_fixed_domain && python3 run.py
cd .. && python3 plot_crossover.py
```

Run the single-GPU virtual-particles-only multi-radix benchmark (`~28 min` on one Tesla T4; use `python3 run_binary.py` for the `~11 min` binary-only run):

```bash
cd job_particles && python3 run.py
```

Run the single-GPU particle-engine Fibonacci computing benchmark (`~16 min` on one Tesla T4):

```bash
cd job_particle_compute && python3 run.py
```

Run the single-GPU multi-channel particle state benchmark (`~31 min` on one Tesla T4):

```bash
cd job_particle_channels && python3 run.py
```

Run the matched-width bit-sliced logic, AQ-8R, fused on-chip particle, 537M DRAM-matched, Pass C 3-channel, and Pass D particle-register benchmarks on `1×` or `2×` Tesla T4:

```bash
cd engine-opt && python3 run.py
cd engine-opt && python3 run_particles.py
cd engine-opt && python3 run_dram_537m.py
cd engine-opt && python3 run_pass_c.py
cd engine-opt && python3 run_pass_d.py
```
