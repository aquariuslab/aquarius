# aquarius

**🜘lmtlssss🜐 · 2 December 2026 · paper 1.8.0 · engine 1.4.0**

[paper (`paper.pdf`)](paper/paper.pdf) · [concept doi](https://doi.org/10.5281/zenodo.24620018) · [v1.8.0 doi](https://doi.org/10.5281/zenodo.24756098) · [aquarius♒︎lab](https://aquariuslab.org) · [live computer](https://computer.aquariuslab.org/) · [live prototype](https://visualizer.aquariuslab.org/)

aquarius governs two operating regimes through one exact-contraction law (Theorems A0 and A18(c)). on today's irreversible CMOS silicon (NVIDIA Tesla T4, Apple M1, browser WebGPU), exact state contraction removes redundant intermediate switching before work reaches transistors, delivering `405x` structural circuit contraction (`1.135e16` equivalence-checked original-circuit Theorem A10 junctions/J on EPFL `twenty`), `1.11x` to `1.14x` compiled `LOP3` speed, `57.585` bits/particle lossless state density (`2.29x` DRAM energy), and `10^15` exact CRT logical depth across 12 channels in one resident GPU pass (`2.50x` M1 / `4.17x` T4 wall time vs. bit-sliced native).

on physical reversible media (monocrystalline sapphire and coupled fluidic waveguides, Theorems A14 to A19), the same quotient spine lifts off irreversible silicon into nested erasure-free computers inside one boundary clock. a composition of reversible maps is reversible, so nesting adds zero interior erasure and zero switching work at rest (`A19_nested_boundary_erasure`), locking the mandatory Landauer floor ($k_B T \ln 2$ per erased bit) strictly to the boundary cut and reaching `1.16` to `1.17e19` controlled swaps/J (`6.7 million x` Tesla T4 packed NAND) in 300 K 3D simulation.

all `148` theorems are machine-checked in Lean 4.35.0 across `18` modules with zero `sorry` on the standard axioms alone.

```text
  one quotient spine (Theorems A0 & A18(c)) across two physical regimes
  ──────────────────────────────────────────────────────────────────────

  regime 1 · irreversible CMOS silicon today (measured hardware)
  ├─ Theorem A0 contraction       ──► 405x EPFL twenty (1.135e16 eq. A10 junc/J)
  ├─ compiled LUT-3 lowering      ──► 1.11x-1.14x speed, 1.09x-1.13x eff vs T4
  ├─ Pass G/H state density       ──► 52.00-57.585 bits/particle (2.29x u8 DRAM)
  ├─ resident GPU (M1 / T4)       ──► 10^15 CRT depth x 12 ch (2.50x / 4.17x)
  └─ browser WebGPU               ──► 57.7 s cold RV32IMA Linux + open BIOS

  regime 2 · physical reversible sapphire & fluidics (300 K 3D simulation)
  ├─ nested erasure-free channels ──► zero interior erasure, zero switch work
  ├─ boundary-locked Landauer cut ──► mandatory kT ln 2 confined to I/O boundary
  └─ 1 L sapphire 3 um core       ──► 1.16-1.17e19 swaps/J (6.7M x T4 NAND)
```

## install

### linux / macos

```bash
curl -fsSL https://aquariuslab.org/install.sh | sh
```

inspect first:

```bash
curl -fsSLO https://aquariuslab.org/install.sh
less install.sh
sh install.sh
```

pin a release:

```bash
AQUARIUS_VERSION=v1.4.0 sh install.sh
```

from source:

```bash
git clone https://github.com/aquariuslab/aquarius.git
cd aquarius
npm install
npx aquarius
```

## quick start

run the 180,737-junction AQ-8R monitor or execute an assembly program directly:

```bash
npx aquarius
npx aquarius run examples/fibonacci.asm
npx aquarius reversible
```

run native Metal (macOS arm64) or CUDA (Linux) curved-target kernels via the `aq` CLI and Kernel Library v1 (`@aquarius.kernel`):

```bash
aq doctor
aq run --a17-anchor
aq compile --execute --count 64 --geometry-profile disc-layer-abi-v1-57b
aq boot --instructions 200 --ram-mb 64
```

import the zero-dependency ESM junction library in JavaScript or TypeScript (see [`QUICKSTART.md`](QUICKSTART.md)):

```js
import {
  THETA_NAND_OPTIMAL,
  assembleAq8r,
  carryTritA10,
  evalUniversalNetworkA13,
  junctionPressureA10,
  junctionReadoutA10,
  prepareProgramBiasesA13,
  Aq8rJunctionMachine,
} from 'aquarius';

const trit = carryTritA10(1, 0);
const pressure = junctionPressureA10(1, 0);
const nand = junctionReadoutA10(1, 0, THETA_NAND_OPTIMAL);

const biases = prepareProgramBiasesA13([0, 0, 0, 1, 0, 1, 1, 1]);
const majority = evalUniversalNetworkA13(3, biases, [1, 0, 1]);

const { words } = assembleAq8r('LDI R0, 23\nLDI R1, 89\nADD R0, R1\nHALT\n');
const cpu = new Aq8rJunctionMachine(words);
while (!cpu.snapshot().halt) cpu.stepCycle();
console.log({ trit, pressure, nand, majority, r0: cpu.snapshot().regs[0] });
```

## doctor

```bash
aq doctor
```

```text
check                      requirement
──────────────────────────────────────────────────────────────
node >= 20                 required for CLI and ESM library
apple metal / cuda 13      native GPU acceleration (C++17 ref fallback)
lean 4.35.0 + mathlib      optional, for rebuilding paper/lean/ proofs
python >= 3.10             optional, for verify.py and @aquarius.kernel
```

## benchmarks

every GPU row is measured via hardware NVML board energy counters (idle-subtracted, three repeats >= 62 s, 0 errors) or bare-metal Apple M1 Metal; physical sapphire and fluidic rows are 300 K 3D simulations against the measured Tesla T4 packed NAND baseline (`1.731 × 10¹²` ops/J).

```text
tier (status)                       verified receipt
──────────────────────────────────────────────────────────────
EPFL twenty A0 synthesis (measured) 1.135e16 net A10 junc/J (1x T4, 405x)
                                    1.119e16 net A10 junc/J (2x T4, 0 err)
compiled LUT-3 netlist (measured)   1.11x-1.14x speed, 1.09x-1.13x eff vs T4
AQ-8R 180,737-junc CPU (measured)   9.620e13 je/s, 1.246e12 je/J (2x T4)
Pass G 3-ch particles (measured)    52.00 bits/p, 1.843e10 net b/J (2.29x u8)
Pass H EFT 4-ch (measured)          57.585 bits/p (216.2e15 states/p, 0 err)
Pass D particle compute (measured)  200-junc Fib in 13p at 36.0 nJ/step (219x)
Engine 1.4.0 ABI v2 (measured)      10^15 CRT x 12 ch; 2.50x M1 / 4.17x T4
RV32IMA Linux 6.5.12 (measured)     41,667 core junc, 57.7 s live WebGPU boot
1 L sapphire 3 um core (simulated)  1.16-1.17e19 swaps/J (6.7 million x T4)
```

full tables, raw JSON receipts, and rerun commands live in [`bench/README.md`](bench/README.md), [`bench/engine-opt/REPORT.md`](bench/engine-opt/REPORT.md), and [`prototype/README.md`](prototype/README.md).

## proofs

```bash
make proofs
cd paper/lean && lake build Aquarius && lake env lean Aquarius.lean
python3 paper/verify.py
```

all `148` Lean 4.35.0 declarations across `18` modules (`Aquarius.lean` + `17` submodules, Theorems `A0` through `A19` including `A19_nested_boundary_erasure`) compile with zero `sorry` on the standard axioms alone (`propext`, `Classical.choice`, `Quot.sound`).

## layout

```text
aquarius/
├─ paper/        monograph v1.8.0 (paper.tex, paper.pdf, 18 Lean 4 modules, verify.py)
├─ prototype/    Prototype 1.5.0 CAD, 3D fluid/sapphire simulations (doi:10.5281/zenodo.24665054)
├─ bench/        NVML dual-T4 & Apple M1 Metal benchmarks, Pass C-H & 10^16 EPFL receipts
├─ engine/       Engine 1.4.0 runtime, Kernel Library v1, AQ-8R, installer, tests
├─ include/      C/C++ ABI v2 headers (aquarius.h, aquarius_guest_bridge.h)
├─ bindings/     Python @aquarius.kernel and native SDK bindings
├─ proofs/       standalone reversible swap Lean 4 proofs & Python verifier
└─ scripts/      release hygiene gate (check-release-clean.sh)
```

## license

- paper, figures, and verification documentation: CC BY 4.0 (see [`LICENSE.md`](LICENSE.md))
- engine, kernels, Lean 4 proofs, and scripts: MIT (see [`LICENSE.md`](LICENSE.md))
