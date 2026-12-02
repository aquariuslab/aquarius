# aquarius gpu and physical benchmarks (`bench/`)

**Author:** 🜘lmtlssss🜐  
**Lab:** aquarius♒︎lab  
**Full Reports:** [engine-opt/REPORT.md](engine-opt/REPORT.md) | [REPORT.md](REPORT.md) | [../prototype/REPORT.md](../prototype/REPORT.md)

This directory holds the measured NVIDIA Tesla T4 GPU speed and energy benchmarks for Aquarius, paired with the Theorem A0 structural contraction receipts and the Prototype 1.5.0 physical hardware crossover against measured Tesla T4 silicon. Every GPU energy figure in this directory is **measured** on Tesla T4 hardware through the NVML board energy counter (`nvmlDeviceGetTotalEnergyConsumption`), idle-subtracted against a P0 CUDA-context idle baseline under the same protocol, repeated three times, and checked for zero errors.

## compounding gains over native silicon

Aquarius delivers orders-of-magnitude gains over native silicon through three compounding layers: physical hardware efficiency in one litre, structural circuit contraction on existing silicon, and native-beating compiled GPU execution.

| Layer | Receipt & Status | Measured / Verified Result vs. Native Tesla T4 |
|---|---|---|
| **Physical Hardware (`Prototype 1.5.0`)** | [`prototype/REPORT.md`](../prototype/REPORT.md) Table 19.2a, DOI [`10.5281/zenodo.24665054`](https://doi.org/10.5281/zenodo.24665054) (`simulated` at `300 K` vs. `measured` T4) | **`6.7 million×`** native Tesla T4 32-bit packed NAND (`1.16 × 10¹⁹` to `1.17 × 10¹⁹` exact controlled swaps/J in one litre of `3 µm` cells with the monocrystalline sapphire clock body against `1.731 × 10¹²` ops/J measured on T4, counting the `2 W` static budget, fluid, and clock bus). With an external `Q = 10⁴` bus (Tables 18.3b and 18.5b): **`13.9×`** at `100 µm` (`2.40 × 10¹³` swaps/J), **`1,635×`** at `30 µm` (`2.83 × 10¹⁵`), **`82,000×`** at `10 µm` (`1.42 × 10¹⁷`), **`895,000×`** at `3 µm` (`1.55 × 10¹⁸`), and **`2.79 million×`** at `1 µm` (`4.83 × 10¹⁸`) in n-pentane. |
| **Live Dual-T4 Theorem A0 Curved-Target Synthesis (`EPFL twenty` & `sixteen`)** | [`engine-opt/REPORT.md`](engine-opt/REPORT.md) Section 10 (`measured`, `3 × ≥62 s` NVML, `0` mismatches across `1.302 × 10¹³` evals) | **`1.135 × 10¹⁶` net** (`5.784 × 10¹⁵` gross) contracted Theorem A10 junctions/J on `1× T4` (`3.853 × 10¹⁷` A10-j/s) and **`1.119 × 10¹⁶` net** (`5.881 × 10¹⁵` gross) on `2× T4` (`7.817 × 10¹⁷` A10-j/s) on EPFL `twenty` (`405.06×`, `37,022,392` proved A10 junctions), with **`1.278 × 10¹⁵` net** (`6.51 × 10¹⁴` gross) contracted LUT-6/J and `6.359 × 10¹⁵` net AIG-AND/J. EPFL `sixteen` (`308.49×`) independently reaches **`8.711 × 10¹⁵` net** (`1× T4`) and **`8.507 × 10¹⁵` net** (`4.440 × 10¹⁵` gross, `2× T4`). |
| **Existing-Silicon Structural Contraction (`Theorem A0`)** | [`lsils/benchmarks#97`](https://github.com/lsils/benchmarks/pull/97), [`#101`](https://github.com/lsils/benchmarks/pull/101), [`#103`](https://github.com/lsils/benchmarks/pull/103) (`submitted`, verified exact) | **`308×`** fewer LUT-6 on EPFL `sixteen` (`3,282,958` to `10,642` LUT-6) and **`405×`** fewer LUT-6 on EPFL `twenty` (`4,166,467` to `10,286` LUT-6) against the 2026 EPFL table baseline, shrinking million-gate workloads by two to three orders of magnitude before a single core fires. |
| **Compiled `LUT-3` GPU Execution (`1×` and `2×` Tesla T4)** | [`engine-opt/REPORT.md`](engine-opt/REPORT.md) Section 1 (`measured`, `0` mismatches) | **`1.11×` to `1.14×`** faster in machine-ticks/s and **`1.09×` to `1.13×`** higher energy efficiency in ticks/J than matched-width native Tesla T4 code across widths `32`, `64`, and `128`, reaching **`1.084 × 10¹³` ticks/s** and **`1.456 × 10¹¹` ticks/J** on two T4s (`16` `LOP3` instructions/tick against `20.4` emitted by `nvcc`). |
| **Full 180,737-Junction `AQ-8R` Computer (`1×` and `2×` Tesla T4)** | [`engine-opt/REPORT.md`](engine-opt/REPORT.md) Section 2 (`measured`, `0` mismatches) | **`4.031 × 10¹³`** strict junction evaluations/s (**`1.028 × 10¹²`** je/J) on one T4, and **`8.066 × 10¹³`** strict / **`9.620 × 10¹³`** compiled junction evaluations/s (**`1.246 × 10¹²`** je/J) on two T4s, verified across `1,000` differential programs × `24` cycles. |

## fixed-ceiling multi-channel particle engine

In the Aquarius particle engine, advancing a circulating particle sets a **fixed energy ceiling per particle-step**. Packing independent orthogonal channels (meridional clock `ψ`, swirl clock `λ`, rational torus shell `s`, and `Z/12` vessel sector) inside that exact closed-form circulation multiplies both information density and throughput per joule inside the same ceiling with zero errors.

### multi-channel particle state scaling (tesla t4, measured, 0 errors)

| Stage (`engine-opt/` & `bench/`) | Bits / Particle | Net Throughput / J (`1×` / `2×` T4) | Verified Checks & Speed |
|---|---:|---:|---|
| **Pass H EFT: 4-channel density ceiling (`262144 × 1048576 × 65536 × Z/12`)** | **`57.585`** | **`1.483 × 10¹⁰`** / **`1.464 × 10¹⁰`** bits/J | **`216.2` quadrillion** distinguishable states/particle; **`9.303 × 10⁹`** (`1×` T4) and **`1.849 × 10¹⁰`** updates/s (`2×` T4); **`1.69×`** / **`1.82×`** native `uint8` GPU DRAM; `0` errors across **`8.357 × 10¹³`** checks, every decode margin `≥ 9.51×` (`engine-opt/REPORT.md` Section 9) |
| **Pass G: Vessel-local 3-channel efficiency peak (`131072 × 1048576 × 32768`)** | **`52.00`** | **`1.841 × 10¹⁰`** / **`1.843 × 10¹⁰`** bits/J | **`269×`** original particle engine; **`2.10×`** (`1×` T4) and **`2.29×`** (`2×` T4) native byte-per-symbol GPU storage; **`1.191 × 10¹⁰`** updates/s (`1×` T4), **`2.380 × 10¹⁰`** updates/s (`2×` T4); `0` errors across **`8.437 × 10¹³`** checks, every decode margin `≥ 8.61×` (`engine-opt/REPORT.md` Section 8) |
| **Pass F: Shared-rsqrt 4-channel (`32768 × 262144 × 8192 × Z/12`)** | **`49.58`** | **`1.703 × 10¹⁰`** / **`1.640 × 10¹⁰`** bits/J | **`249×`** original particle engine; **`1.94×`** (`1×` T4) and **`2.04×`** (`2×` T4) native byte-per-symbol GPU storage; `0` errors across **`8.352 × 10¹³`** checks, every decode margin `≥ 11.5×` (`engine-opt/REPORT.md` Section 7) |
| **Pass E: Shared-memory 3-channel (`16384 × 16384 × 256`)** | **`36.00`** | **`8.901 × 10⁹`** / **`8.956 × 10⁹`** bits/J | **`131×`** initial particle tier; **`1.01×`** (`1×` T4) and **`1.11×`** (`2×` T4) native byte-per-symbol GPU storage at twelve-level encoding (`8.79 × 10⁹` / `8.04 × 10⁹`); `0` errors across **`6.26 × 10¹³`** checks (`engine-opt/REPORT.md` Section 6) |
| **Pass C: Fused 3-channel (`4096 × 4096 × 64`)** | **`30.00`** | **`6.128 × 10⁹`** / **`6.022 × 10⁹`** bits/J | **`7.50 × 10⁹`** updates/s (`1×` T4), **`1.444 × 10¹⁰`** updates/s (`2×` T4); `0` errors across **`1.042 × 10¹⁴`** checks (`engine-opt/REPORT.md` Section 4) |
| **Fused on-chip single-channel (`K = 12`, `T = 1`)** | **`3.58`** | **`3.371 × 10⁹`** / **`3.431 × 10⁹`** bits/J | **`3.664 × 10¹⁰`** updates/s (`1×` T4), **`7.229 × 10¹⁰`** updates/s (`2×` T4); multi-step advance reaches **`1.602 × 10¹¹`** updates/s (`2×` T4); `0` errors across **`6.805 × 10¹³`** checks (`engine-opt/REPORT.md` Section 3) |
| **VRAM 3-channel streaming (`12 × 12 × 5`, `536.9M` particles)** | **`9.49`** | **`5.94 × 10⁸`** total / **`9.66 × 10⁸`** marginal | **`536,870,912`** live particles in VRAM; `0` errors across **`2.18 × 10¹²`** checks (`job_particle_channels/`) |
| **VRAM multi-radix streaming (`Z/12`, `536.9M` particles)** | **`3.58`** | **`2.79 × 10⁸`** bits/J | `0` errors across **`3.51 × 10¹²`** checks; `60,168×` minimum phase readout margin (`job_particles/`) |
| **Initial VRAM binary streaming (`B = 2`, `536.9M` particles)** | **`1.00`** | **`6.84 × 10⁷`** bits/J | **`1.79 × 10⁸`** particle updates/J; `0` errors across **`2 × 10¹¹`** checks (`job_particles/`) |

### particle-register computing (pass d, tesla t4, measured, 0 errors)

- **200-junction Fibonacci in `13` circulating particles (`engine-opt/REPORT.md` Section 5):** Runs at **`9.275 × 10⁸`** steps/s (`9.3 × 10⁸`) and **`36.0 nJ`** per step (`0.03604 µJ`), a **`219×`** energy leap over the initial streaming particle-computing tier (`4,194,304` parallel machines holding `855,638,016` particles in `13.06 GB` VRAM with `0` errors across `2.1 × 10⁹` steps).
- **Direct 32-bit and 8-bit arithmetic inside particle registers:** `32`-bit adds run at **`6.863 × 10⁹`** adds/s (`4.8 nJ` each) and `8`-bit adds run at **`1.35 × 10¹⁰`** adds/s (`2.53 nJ` each, `3,115×` gain), evaluating the Theorem A10 junction law directly inside register-resident circulating particles with `0` errors.

## complete measured reports & directory layout

Full comparative tables covering every raw per-tier measurement, single-card and dual-T4 capacity/ceiling sweeps (`8.59 × 10⁹` native machines and `1.34 × 10⁸` junction machines / `26.84` billion junctions on `2×` T4), same-card native GPU memory baselines, fixed-domain 3D LBM fluid rows, SASS instruction audits, and per-repeat NVML logs live in the full technical reports and raw JSON receipts:

- `engine-opt/REPORT.md`: Complete matched-width bit-sliced GPU, AQ-8R, fused on-chip particle (`Section 3`), Pass C `30` b/p (`Section 4`), Pass D particle-register computing (`Section 5`), Pass E `36` b/p (`Section 6`), Pass F `49.58` b/p (`Section 7`), Pass G `52.00` b/p (`Section 8`), Pass H EFT `57.585` b/p (`Section 9`), and Theorem A0 curved-target EPFL `twenty`/`sixteen` past `10¹⁵` contracted junctions/J (`Section 10`) reports, kernels, PTX/SASS audits, and JSON results.
- `REPORT.md`: Full historical NVML per-repeat logs across the three-tier energy, capacity, dual-T4 ceiling, fixed-domain crossover (`engine_vs_native_crossover.svg`), and VRAM streaming particle sweeps.
- `fib_netlist.json`, `levelise.py`, `batched_lbm.py`, `plot_crossover.py`: Reference 200-junction netlist, Tarjan/Kahn leveliser, batched 3D D3Q19 solver, and chart generator.
- `job/`, `job_capacity/`, `job_ceiling/`, `job_fixed_domain/`, `job_particles/`, `job_particle_compute/`, `job_particle_channels/`: Reproducible CUDA kernels, PTX, Python runners, and measured JSON receipts for every sweep.

## how to rerun

Rerunning requires Python 3.10+, NumPy, PyTorch with CUDA, `nvcc` (`sm_75` for Tesla T4 or matching GPU architecture), and NVML (`libnvidia-ml.so.1`).

Verify the 200-junction levelised netlist locally on CPU over 1,000 ticks:

```bash
python3 levelise.py
```

Run the frontier matched-width bit-sliced logic, AQ-8R, fused on-chip particle, Pass C through Pass H EFT (`30.00` to `57.585` b/p), and Theorem A0 curved-target EPFL `twenty`/`sixteen` (`10¹⁵+` contracted junctions/J) suites on `1×` or `2×` Tesla T4:

```bash
cd engine-opt && python3 run.py
cd engine-opt && python3 run_particles.py
cd engine-opt && python3 run_dram_537m.py
cd engine-opt && python3 run_pass_c.py
cd engine-opt && python3 run_pass_d.py
cd engine-opt && python3 run_pass_e.py
cd engine-opt && python3 run_pass_f.py
cd engine-opt && python3 run_pass_g.py
cd engine-opt && python3 run_pass_h.py
cd engine-opt && python3 compile_epfl_twenty.py --twenty-blif "$EPFL_DIR/twenty_size_2027.blif" --sixteen-blif "$EPFL_DIR/sixteen_size_2027.blif"
```

Run any archived historical sweep directly from its job folder (`job/`, `job_capacity/`, `job_ceiling/`, `job_fixed_domain/`, `job_particles/`, `job_particle_compute/`, or `job_particle_channels/`) via `python3 run.py`.
