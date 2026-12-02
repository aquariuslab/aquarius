# Aquarius

**🜘lmtlssss🜐 · 1 December 2026 · Paper 1.7.0 · Engine 1.4.0**

[Paper (`paper.pdf`)](paper/paper.pdf) · [Concept DOI](https://doi.org/10.5281/zenodo.24620018) · [Version 1.7.0 DOI](https://doi.org/10.5281/zenodo.24660792) · [aquarius♒︎lab](https://aquariuslab.org)

Aquarius simulates a computer built from three-water junctions directly from the theorems in the paper. Every gate and memory latch evaluates the junction law of Theorem A10, $P_j - P_0 = \frac{a + b}{3}\,\Delta P$ with threshold readout $y = [P_j - P_0 < \theta]$, and every fixed-wiring program network evaluates Theorem A13, $U_n(\beta(f), a) = f(a)$ over $5 \cdot 2^n - 4$ junctions with the program held in the field bias.

The engine implements the 180,737-junction AQ-8R computer: a 2,391-junction processor core of Theorem A10 NAND junctions and 95 two-phase master-slave junction latches, a 2,048 × 16-bit ROM of sixteen parallel Theorem A13 $U_{11}$ networks (163,776 junctions), and a 240-byte RAM of 1,920 gated junction SR latches with NAND address decoding and read multiplexers (14,570 junctions). It also includes the standalone 200-junction 8-bit Fibonacci machine and exact evaluators for arbitrary $U_n$ networks.

## Quick start

Node 20 or later is required. Clone the repository, install dependencies, and start the AQ-8R monitor:

```sh
git clone https://github.com/aquariuslab/aquarius.git
cd aquarius
npm install
npx aquarius
```

At the monitor prompt, commands include `help`, `23 + 89`, `fib 12`, `poke 0x10 42`, `peek 0x10`, and `run LDI R0, 'H'; ST R0, [0xF0]; LDI R0, 10; ST R0, [0xF0]; RET`.

Run an AQ-8R assembly file directly:

```sh
npx aquarius run examples/fibonacci.asm
```

The zero-dependency ESM library imports from `aquarius`; see [`QUICKSTART.md`](QUICKSTART.md) and [`examples/library-demo.mjs`](examples/library-demo.mjs):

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

// One junction (Theorem A10)
const trit = carryTritA10(1, 0);
const pressure = junctionPressureA10(1, 0);
const nand = junctionReadoutA10(1, 0, THETA_NAND_OPTIMAL);

// One program network U_3 computing 3-bit majority (Theorem A13)
const biases = prepareProgramBiasesA13([0, 0, 0, 1, 0, 1, 1, 1]);
const majority = evalUniversalNetworkA13(3, biases, [1, 0, 1]);

// One AQ-8R program on all 180,737 junctions
const { words } = assembleAq8r('LDI R0, 23\nLDI R1, 89\nADD R0, R1\nHALT\n');
const cpu = new Aq8rJunctionMachine(words);
while (!cpu.snapshot().halt) cpu.stepCycle();
console.log({ trit, pressure, nand, majority, r0: cpu.snapshot().regs[0] });
```

## Native computational expansion & Kernel Library v1 (Engine 1.4.0, ABI v2)

Engine 1.4.0 extends Aquarius into a user-local native computational expansion engine for existing macOS (`arm64` Apple Metal) and Linux (`NVIDIA CUDA` plus explicit C++17 CPU reference) hosts, running directly inside standard C/C++, Python, and JavaScript/TypeScript applications, the `aq` CLI, localhost REST (`aq serve`), stdio MCP (`aq mcp`), and the real-time Frame-0 Prototype 1.5.0 sapphire visualizer without a separate guest shell or OS replacement.

```sh
curl -fsSL https://aquariuslab.org/install.sh | sh
```

- **Curved-Target Aquarius Kernel Library v1 & `@aquarius.kernel` (`engine/runtime/src/kernels/`, `engine/runtime/src/kernel.ts`, `bindings/python/aquarius/kernel.py`):** Four hardware-dispatched curved-target kernels wired into `aquariusCompiler` and `libaquarius` (`aq-mat` prime-grouped CRT matrix powers & affine recurrences up to `10¹⁵` depth, `aq-synth` BLIF/LUT-6 to Theorem A0 `LOP3` & 12-channel A17 `S_3` lowering, `aq-wave` 12-mode odd-harmonic ring & vessel-local 5D phase oscillator, and `aq-perm` reversible bijective Feistel/modular permutation on the Theorem A14 compute-copy-uncompute boundary), passing `4/4` live Apple M1 Metal E2E checks in both TypeScript and Python with exact cross-language 64-bit GPU digest parity (`0` mismatches).
- **Stacked-Capacity ABI v2 (`include/aquarius.h`, `engine/runtime/kernels/`):** `144`-byte runtime descriptor, `32` bytes/element independent caller input (`20`/`18`/`20`-bit CRT disc residues, `Z/12` vessel sector, `12` independent Theorem A17 phase channels), and `20` bytes/element lossless output (`20`-bit Gray word, `16`-bit recurrence state, `32`-bit Bennett reversible mix, full disc residues, and `12`-bit phase target), with optional `24` bytes/element `5D` coordinate materialization at explicit observation cuts (`POST /v1/stacked/execute`).
- **Measured native GPU acceptance & hardware parity (`engine/runtime/receipts/`):** Bare-metal Apple M1 Metal acceptance passes `6/6` gates (`16 MiB` canonical RV32 AQV2 mailbox `0x80e80000` bridging `64 MiB` expanded GPU particle capacitor pools `0x82801000`/`0x82810000`, `0` audit or oracle errors, `96/96` engine tests). Across all five resident plateau batch sizes (`65,536` to `1,048,576`, exact cross-platform digests `0332d1af7530fb5d` at `65,536` and `cc7d806687d95b82` at `1,048,576`, `0` errors across Apple M1 Metal, Linux NVIDIA Tesla T4 CUDA 13.0, WebGPU WGSL, and C++17 reference), Theorem A0 register-contracted execution delivers **`2.50×`** wall-time speedup over matched bit-sliced native GPU on Apple M1 Metal (`1.0101 ms` vs `2.5223 ms` at `N = 1,048,576`) and **`4.17×`** on NVIDIA Tesla T4 CUDA (`0.4902 ms` vs `2.0445 ms` at `44.96 W` NVML), while holding `10¹⁵` exact CRT algebraic composition depth and `1,000,001` reversible Gray-stride transitions per sweep as an orthogonal represented-depth axis.
- **Browser WebGPU Linux boot & `httpc` airgap:** The `41,667`-junction RV32IMA core with `16 MiB` Theorem A13 junction RAM (`671,088,512` logical RAM junctions) boots Linux `6.5.12` live in WebGPU in `57.7 s` (`47,804,055` instructions, `7/7` SHA-256 lockstep checkpoints, `0` mismatches) behind the airgapped `httpc` shell boundary.

## Reversible form

Replacing every multiplexer in the fixed-wiring network $U_n$ of Theorem A13 with one controlled swap (`cswap`) gives a reversible program network that erases no information.

- `cswap` exchanges its two data wires when the control wire is `1` and passes them unchanged when it is `0`. The gate is its own inverse (`cswap_involutive`), delivers the Theorem A13 multiplexer on its first data output (`cswap_mux`), conserves the number of ones across its three wires (`cswap_conserves`), and copies its control wire onto `(c, !c)` on the constants `(0, 1)` (`cswap_copy`).
- `net` arranges $2^n - 1$ controlled swaps in a binary tree on $2^n$ program leaves. It places the selected program bit $p(a)$ at the root slot (`net_root`), acts as a bijection $\sigma$ on the $2^n$ leaf slots so $\mathrm{net}_n(a, p) = p \circ \sigma$ for every program $p$ (`net_perm`), and conserves the number of ones across all leaves (`net_conserves`).
- Running the tree forward ($2^n - 1$ controlled swaps), adding the root into a fresh target bit $y$, and running the tree backward ($2^n - 1$ controlled swaps) returns $(p, y \oplus p(a))$ with the program leaves unchanged. The cycle is an involution (`compute_copy_uncompute`) and erases zero bits.

All eight theorems are proved in Lean 4.35.0 with Mathlib in `proofs/lean/Reversible.lean`, depending only on the standard axioms `propext`, `Classical.choice`, and `Quot.sound`. Paper 1.3.0 states the network and the two-vessel exchange as Theorem A14 (*One network, no erasure*), proved in `paper/lean/Aquarius/Reversible.lean`. Paper 1.4.0 adds Theorem A15 (*The water runs the network*), holding each wire in a dual-rail pair of vessels so the physical network $W_n$ runs the computation in the water, conserves total modal energy across all $2^{n+1}$ vessels, and uncomputes in reverse stage order, proved in `paper/lean/Aquarius/ReversibleWater.lean`. Paper 1.5.0 adds Theorem A16 (*One clock, every channel*), where two guides sharing one compliant wall split every harmonic three to two so one wall and one clock run the controlled-swap network on every odd harmonic at once, reading a word per clock, keeping the energy, and writing one optical phase at the boundary from which the discrete Fourier transform returns every channel, proved in `paper/lean/Aquarius/Channels.lean`. Paper 1.6.0 adds Theorem A17 (*The ring in odd harmonics*), where twelve vessels on a ring joined at distances one, three, and five by couplings $(4 + 2\sqrt{3})/3$, $1/3$, and $(4 - 2\sqrt{3})/3$ place their seven levels at odd harmonics 1, 3, 5, ..., 13 so two coupled rings exchange all twelve modes on one opening and return them on one hold, proved in `paper/lean/Aquarius/OddRing.lean`. Paper 1.7.0 adds Theorem A18 (*The shadow seam and the common spine*), showing that a $\pi$-phase step holds a dark seam at every depth under any symmetric propagation kernel, sapphire carries dark vortex cores on its threefold axis and on twelve sectors, and any two media projecting onto one quotient spine compute one map, proved in `paper/lean/Aquarius/SapphireFormFactors.lean`; and Theorem A19 (*Switching at rest*), showing that encoding at the velocity peak leaves every vessel of the channel network at rest whenever walls switch so switching does no work and energy returns whole, proved in `paper/lean/Aquarius/SwitchAtRest.lean`.

In the Theorem A9 coupled-vessel model ($M q'' = -k q - \kappa (q - q_{\text{other}})$), two vessels with ground stiffness $k = 0.8$ and coupling $\kappa = 5k/8 = 0.5$ have normal-mode frequencies $\omega_s = 0.894427$ and $\omega_d = 1.341641$ in an exact $3:2$ ratio. At one period of the slower mode ($T = 2\pi / \sqrt{k} = 7.024815$), `proofs/swap_check.py` checks both channel settings:

- with the coupling channel open ($\kappa = 0.5$), the two vessels exchange their phase-space states with maximum error $2.52 \times 10^{-14}$;
- with the coupling channel closed ($\kappa = 0$), each vessel returns to its starting state at $T$ with maximum error $4.64 \times 10^{-14}$.

The same network is implemented in `engine/src/reversible.ts` and tested exhaustively over every program, every input, and both target bits for $n = 1, 2, 3$ ($4$, $16$, and $256$ Boolean functions), with sampled tests across $n = 4$ to $n = 8$.

Run one reversible compute, copy, and uncompute cycle in the terminal:

```sh
npx aquarius reversible
```

Build the Lean proofs, check the two-vessel swap, and run the test suite:

```sh
make proofs
```

## Measured GPU and physical benchmarks

Native GPU silicon is the primary baseline across all published benchmarks.

- **Prototype 1.5.0: monocrystalline sapphire clock body and 3 µm fluidic cells ([`prototype/REPORT.md`](prototype/REPORT.md) Table 19.2a, DOI [`10.5281/zenodo.24665054`](https://doi.org/10.5281/zenodo.24665054), simulated at 300 K vs. measured Tesla T4):** `6.7 million×` native Tesla T4 32-bit packed NAND in one litre (simulated against a measured T4): with a monocrystalline sapphire clock body carrying the gate clock and $2\omega_0$ pump through one crystal (effective $Q = 1.4 \times 10^6$ to $7.6 \times 10^6$, cutting clock-bus power `137×` to `764×`; Table 19.2a), one litre of `3 µm` neckless cells in n-pentane or water (simulated at `300 K`, counting the `2 W` static budget with `33 mW` physical floor, fluid, and bus) delivers `1.16 × 10¹⁹` to `1.17 × 10¹⁹` exact controlled swaps per joule, `6.7 million×` native Tesla T4 32-bit packed NAND (`1.731 × 10¹²` ops/J, measured).
- **Live Dual-T4 NVML Theorem A0 Curved-Target Synthesis past `10¹⁵` contracted junctions/J ([`bench/engine-opt/REPORT.md`](bench/engine-opt/REPORT.md) Section 10, `measured` on `1×` and `2×` Tesla T4 with `0` mismatches across `1.302 × 10¹³` evaluations):** Contracting EPFL `twenty` (`4,166,467` to `10,286` LUT-6, `405.06×`; `20,732,893` AIG AND; `37,022,392` proved Theorem A10 NAND junctions) into a `25.1 KB` shared-memory Theorem A0 hyperbolic CUDA kernel delivers **`1.135 × 10¹⁶` net** (`5.784 × 10¹⁵` gross) contracted Theorem A10 junctions/J on `1× T4` (`3.853 × 10¹⁷` A10-j/s) and **`1.119 × 10¹⁶` net** (`5.881 × 10¹⁵` gross) on `2× T4` (`7.817 × 10¹⁷` A10-j/s), alongside **`1.278 × 10¹⁵` net** (`6.51 × 10¹⁴` gross) contracted LUT-6/J and `6.359 × 10¹⁵` net AIG-AND/J. EPFL `sixteen` (`3,282,958` to `10,642` LUT-6, `308.49×`; `28,344,769` A10 junctions) independently clears `10¹⁵` at **`8.711 × 10¹⁵` net** (`1× T4`) and **`8.507 × 10¹⁵` net** (`4.440 × 10¹⁵` gross, `2× T4`), with `0` mismatches.
- **Theorem A0 structural contraction and matched-width native Tesla T4 ([`lsils/benchmarks#97`](https://github.com/lsils/benchmarks/pull/97), submitted; [`bench/engine-opt/REPORT.md`](bench/engine-opt/REPORT.md), measured):** Theorem A0 contracts EPFL `sixteen` from `3,282,958` to `10,642` LUT-6 (`308×`) and `twenty` from `4,166,467` to `10,286` LUT-6 (`405×`) on existing silicon against the 2026 EPFL table baseline, and the same compiled logic runs `1.11×` to `1.14×` faster in machine-ticks per second and `1.09×` to `1.13×` more energy-efficient in ticks per joule than matched-width native code on Tesla T4 across widths 32, 64, and 128 (`1.084 × 10¹³` ticks/s and `1.456 × 10¹¹` ticks/J on two T4s; `16` `LOP3` instructions per tick against `20.4` emitted by `nvcc` for the plain bitwise adder). The full 180,737-junction AQ-8R computer runs at `4.031 × 10¹³` strict junction evaluations/s and `1.028 × 10¹²` per joule on one T4 (`9.620 × 10¹³` compiled junction evaluations/s on two T4s).
- **Multi-channel particle engine, Pass G & Pass H EFT (`52.00` to `57.585` bits per particle, [`bench/engine-opt/REPORT.md`](bench/engine-opt/REPORT.md) Sections 8–9 and [`bench/README.md`](bench/README.md), measured on Tesla T4 with 0 errors):** Pass G holds three channels per particle at `52.00` bits in vessel-local coordinates, setting the net efficiency peak at `1.841 × 10¹⁰` net bits/J on one T4 (`1.191 × 10¹⁰` updates/s, `2.095×` native `uint8` GPU DRAM) and `1.843 × 10¹⁰` net bits/J on two (`2.380 × 10¹⁰` updates/s, `2.293×` native `uint8` GPU DRAM, `269×` the original particle engine, `0` errors across `8.437 × 10¹³` checks, every decode margin at least `8.61×`). Pass H EFT adds FMA `TwoProd`/`FastTwoSum` error-free transforms to reach **`57.585` bits per particle** (`216.2` quadrillion distinguishable states per particle) at `1.483 × 10¹⁰` net bits/J on one T4 and `1.464 × 10¹⁰` on two (`min_margin 9.51×`, `0` errors across `8.357 × 10¹³` checks). Earlier passes scale monotonically on the same fixed board-power ceiling: Pass F (`49.58` b/p, `1.703 × 10¹⁰` net bits/J), Pass E (`36.00` b/p, `8.956 × 10⁹` net bits/J), Pass C (`30.00` b/p, `6.128 × 10⁹` net bits/J), and fused single-channel `K = 12` (`3.431 × 10⁹` net bits/J).
- **Particle-register computing, Pass D (`200`-junction Fibonacci in `13` particles, [`bench/engine-opt/REPORT.md`](bench/engine-opt/REPORT.md) Section 5, measured on Tesla T4 with 0 errors):** The `200`-junction Fibonacci processor runs in `13` multi-channel particles at `9.3 × 10⁸` steps per second and `36.0 nJ` per step (`219×` gain over the initial streaming particle-computing tier), with `8`-bit word-held A10 adds at `2.53 nJ` (`3,115×` gain) and `32`-bit adds computed inside particle registers at `6.86 × 10⁹` per second and `4.8 nJ` each (`0` errors).

## Files

- `engine/` holds the standalone TypeScript engine package (`aquarius`, zero runtime dependencies, ESM, Node 20+) with the `aquarius` CLI, Theorem A10/A13 primitives (`junction.ts`, `program.ts`, `fibonacci.ts`), AQ-8R ISA, assembler, monitor ROM, junction memory, and netlist (`isa.ts`, `assembler.ts`, `monitorRom.ts`, `junctionMemory.ts`, `netlist.ts`), and the test suite in `engine/tests/`.
- `examples/` contains runnable AQ-8R assembly programs (`hello.asm`, `fibonacci.asm`) and the library example (`library-demo.mjs`).
- `proofs/` holds the Lean 4 proofs of the reversible form (`Reversible.lean`) and the two-vessel swap check (`swap_check.py`).
- `paper/` holds the version 1.7.0 paper bundle (Theorems A0 to A19): `paper.tex`, `paper.pdf`, `verify.py`, the Lean 4.35.0 development in `lean/` (18 files, 147 axiom-audited declarations on the standard axioms alone, zero `sorry`, zero custom axioms), `evidence/`, `figures/`, `visual/`, `CHANGELOG.md`, `CITATION.bib`, `CITATION.cff`, and `VERIFICATION.md`. The 30-second loop `Aquarius_Loop.mp4` for `figures/` is fetched from the Zenodo record.
- `prototype/` holds the version 1.5.0 benchtop circulation prototype and simulated fluidic gate bundle (DOI [`10.5281/zenodo.24665054`](https://doi.org/10.5281/zenodo.24665054), Sections 15–19.5: `DESIGN.md`, `REPORT.md`, parametric CAD in `cad/` including `cad/sapphire_shadow_core.scad`, sweep scripts and data in `scripts/` and `data/`, 2D/3D simulation jobs in `sim/` and `jobs/`, `CITATION.cff`, and `CITATION.bib`).
- `bench/` holds the measured NVIDIA Tesla T4 NVML GPU energy and speed benchmarks (`README.md`, `REPORT.md`, `engine-opt/REPORT.md`, `levelise.py`, `batched_lbm.py`, and benchmark job outputs).
- `QUICKSTART.md` covers the terminal monitor, running `.asm` files, and using the library.
- `installer/install.sh` provides user-local `~/.local` installation with SHA-256 pre-unpack verification, native GPU compilation, upgrade, rollback, and uninstall.
- `include/aquarius.h`, `native/`, and `bindings/python/` provide the C99/C11 shared-library ABI and zero-dependency Python `ctypes` SDK (with runnable native apps in `examples/native_c_app.c`, `examples/native_python_app.py`, and `examples/native_js_app.mjs`).
- `SECURITY.md` documents supported versions, local-only execution guarantees, and vulnerability disclosure.
- `Makefile` defines `build`, `native`, `test`, `verify`, `proofs`, `run`, and `clean` targets.

## Reproduce

```sh
make test
make verify
make run
```

`make test` builds the TypeScript engine and runs the test suite: the 1,000-program differential fuzz test against the instruction-level reference, readback and full-tree equivalence across all 2,048 words of the `16 x U_11` ROM, the 240-byte / 7,680-junction RAM latch audit, the 1,000-tick 200-junction Fibonacci machine audit, and exhaustive Theorem A10 and A13 junction checks (all 16 functions on $U_2$ and all 256 on $U_3$).

`make verify` fetches `paper/figures/Aquarius_Loop.mp4` from the [Zenodo 1.7.0 record](https://doi.org/10.5281/zenodo.24660792) if it is absent, then runs `python3 verify.py` inside `paper/`. `verify.py` checks the exact rational closures, elliptic periods, 24D ring modal semigroup, Theorem A12 reciprocal response, Theorems A14 to A19 reversible, channel, odd-harmonic ring, shadow-seam, and switching-at-rest checks, Lean axiom receipts, four plates and 30-second loop, and prints `PASS`. To rebuild the Lean proofs from source:

```sh
cd paper/lean && lake exe cache get && lake build Aquarius
```

The paper, figures and data are licensed CC BY 4.0, and the TypeScript and Python source MIT; see [`LICENSE.md`](LICENSE.md). Cite the paper with [`paper/CITATION.cff`](paper/CITATION.cff) or [`paper/CITATION.bib`](paper/CITATION.bib).
