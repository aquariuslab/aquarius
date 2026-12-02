# aquarius gpu and physical benchmarks (`bench/`)

**author:** 🜘lmtlssss🜐 · **lab:** aquarius♒︎lab
**full reports:** [engine-opt/REPORT.md](engine-opt/REPORT.md) · [REPORT.md](REPORT.md) · [../prototype/REPORT.md](../prototype/REPORT.md) · [../engine/runtime/receipts/](../engine/runtime/receipts/)

every GPU row in this directory is measured on real NVIDIA Tesla T4 or Apple M1 Metal hardware via hardware NVML board energy counters (`nvmlDeviceGetTotalEnergyConsumption`, P0 idle-subtracted, `3 x >= 62 s`, `0` errors). every physical sapphire row is simulated at `300 K` in 3D fluid-structure and wave-optics solvers counting fluid drag, sapphire clock bus, and static perimeter power (`2 W` and `20 W`), benchmarked directly against measured Tesla T4 32-bit packed NAND (`1.731 TOPS/W` = `1.731 x 10^12` ops/J).

## tops/w across all four build stages

```text
stage / workload (status)             verified tops/w (1 TOPS/W = 10^12 ops/J)
──────────────────────────────────────────────────────────────────────────────────
T4 fixed boundary pass (measured)     1,048,576 particles in 0.4902 ms = 22.04 mJ
                                      44.96 W NVML · 4.17x vs bit-sliced CUDA
                                      (2.50x on M1 Metal, digest cc7d806687d95b82)
├─ M1 reversible Gray (1,000,001/p)   47.6 TOPS/W (4.76e13 transitions/J)
└─ 64-bit CRT x 12 A17 ch (10^15/p)   4.76e10 TOPS/W (4.76e22 CRT-steps/J)

EPFL twenty A0 405x (measured T4)     5,784 TOPS/W gross / 11,355 TOPS/W net
                                      (1.135e16 net A10 junc/J, 0 err / 1.30e13)
EPFL sixteen A0 308x (measured T4)    4,440 TOPS/W gross / 8,711 TOPS/W net
compiled LUT-3 netlist (measured T4)  1.11x-1.14x speed · 1.09x-1.13x eff (~1.9 TOPS/W)
AQ-8R 180,737-junc CPU (measured T4)  9.620e13 je/s · 1.246 TOPS/W (2x T4)

sapphire 3 um n-pentane (300 K sim)   11.7M TOPS/W gate (2 W) · 1.91M TOPS/W (20 W)
                                      23,400 TOPS/W INT8 (2 W) · 3,820 TOPS/W (20 W)
sapphire 3 um water (300 K sim)       11.6M TOPS/W gate (2 W) · 2.63M TOPS/W (20 W)
                                      23,200 TOPS/W INT8 (2 W) · 5,260 TOPS/W (20 W)
sapphire 10 um water (300 K sim)      246,000 TOPS/W gate (2 W) · 492 TOPS/W INT8
                                      (P_bus 4.17 mW/L, dT_core 1.34 mK)
sapphire 10 um n-pentane (300 K sim)  166,000 TOPS/W gate (2 W) · 332 TOPS/W INT8
```

INT8 sapphire figures price each INT8 MAC at a conservative `1,000` reversible CSWAP gates including full Bennett uncompute (`500` CSWAPs per INT8 op).

## fixed-ceiling multi-channel particle state scaling (tesla t4, measured, 0 errors)

the particle volume stays fixed as particle positions evolve, holding board power flat while scaling lossless state density from `1` bit/particle up to `57.585` bits/particle (`216,172,782,113,783,808` distinguishable states/particle):

```text
pass (channels)      bits/particle   net bits/J (2x T4)   vs native u8 DRAM   gain vs base
──────────────────────────────────────────────────────────────────────────────────────────
baseline (1-ch)      1.00            6.841e7 (1x T4)      0.008x              1.0x
fused 1-ch (K=12)    3.585           3.431e9              0.427x              50.2x
Pass C (3-ch)        30.00           6.022e9              0.749x              88.0x
Pass E (3-ch shmem)  36.00           8.956e9              1.114x              130.9x
Pass F (4-ch cheby)  49.585          1.640e10             2.040x              239.8x
Pass G (local 3-ch)  52.00           1.843e10             2.293x              269.3x
Pass H (4-ch EFT)    57.585          density ceiling      216.2e15 states/p   0 err / 8.36e13
```

Pass D executes the `200`-junction Fibonacci machine directly inside `13` circulating particles at `36.0 nJ/step` (`219x` gain over streaming particle updates) and an 8-bit A10 adder at `2.53 nJ/add` (`3,115x` gain).

## reproduce

```bash
curl -fsSL https://aquariuslab.org/install.sh | sh
aq doctor
aq run --a17-anchor
python3 bench/engine-opt/bench_epfl_twenty.py --verify
```

interactive browser WebGPU benchmarks and downloadable CUDA/NVML harnesses live at [https://bench.aquariuslab.org](https://bench.aquariuslab.org).
