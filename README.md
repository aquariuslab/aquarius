# Aquarius

**🜘lmtlssss🜐 · 29 November 2026 · Paper 1.7.0 · Engine 1.2.0**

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

- **Matched-width native Tesla T4 ([`bench/engine-opt/REPORT.md`](bench/engine-opt/REPORT.md), measured):** 1.1× the speed and energy efficiency of matched-width native code, Tesla T4, measured (`1.11×` to `1.14×` faster in machine-ticks per second and `1.09×` to `1.13×` more energy-efficient in ticks per joule across widths 32, 64, and 128; `1.084 × 10¹³` ticks/s and `1.456 × 10¹¹` ticks/J on two T4s; `16` `LOP3` instructions per tick against `20.4` emitted by `nvcc` for the plain bitwise adder). The full 180,737-junction AQ-8R computer runs at `4.031 × 10¹³` strict junction evaluations/s and `1.028 × 10¹²` per joule on one T4 (`9.620 × 10¹³` compiled junction evaluations/s on two T4s).
- **Theorem A0 structural contraction on existing silicon ([`lsils/benchmarks#97`](https://github.com/lsils/benchmarks/pull/97), submitted):** `sixteen` size contracts from `3,282,958` to `10,642` LUTs (`≈ 308×`) and `twenty` size contracts from `4,166,467` to `10,286` LUTs (`≈ 405×`) against the 2026 EPFL benchmark table baseline.
- **Fused on-chip and multi-channel particle engine ([`bench/engine-opt/REPORT.md`](bench/engine-opt/REPORT.md) Sections 3–6 and [`bench/README.md`](bench/README.md), measured on Tesla T4 with 0 errors):** Keeping state in registers and phase tables in shared memory reaches `3.664 × 10¹⁰` particle updates/s and `3.371 × 10⁹` net bits/J on one T4 (`7.229 × 10¹⁰` updates/s and `3.431 × 10⁹` net bits/J on two T4s) at `K = 12` (`T = 1`, `0` errors over `6.805 × 10¹³` checks). Three-channel fused encoding packs 30 bits per particle at `7.50×10^9` updates per second and `6.13×10^9` bits per joule (`0` errors over `1.042 × 10¹⁴` checks). Three channels per particle at 36 bits: `8.90×10^9` bits per joule on one T4 and `8.96×10^9` on two, measured on Tesla T4 with 0 errors across `6.26×10^13` checks; beside it, the native one-pass byte-per-symbol store at the same twelve-level encoding runs at `8.79×10^9` on one T4 and `8.04×10^9` on two (the particle state is `1.01×` and `1.11×` of it), and the native one-pass packed 32-bit store runs at `2.37×10^10` (the particle state reaches `38%` of it). Computing inside particle registers runs 32-bit adds at `6.86×10^9` per second and `4.8 nJ` each, and the 200-junction Fibonacci machine in 13 multi-channel particles at `9.3×10^8` steps per second and `36 nJ` per step, `219×` better than the earlier `7.89 µJ` particle-computing tier. Neutral same-card native baselines measure `1.40×10^10` bits per joule for native GPU memory (`2.37×10^10` for single-pass 32-bit words), `11.55 pJ` per step at `M = 1,048,576` on one T4 for the native 8-bit Fibonacci kernel, and `1.03×10^12` junction evaluations per joule for the compiled LUT-3 network.
- **Neckless micrometre fluidic cells ([`prototype/README.md`](prototype/README.md) Section 9, simulated at 300 K vs. measured Tesla T4):** One litre delivers `13.9×–82,000×` at `100–10 µm` and `895,000×–2.79M×` at `3–1 µm` against native Tesla T4 32-bit packed NAND (`1.731 × 10¹²` ops/J, measured): `2.40 × 10¹³` exact controlled swaps/J at `100 µm` in mercury (`13.9×`), `2.83 × 10¹⁵` at `30 µm` in mercury (`1,635×`), `1.42 × 10¹⁷` at `10 µm` in n-pentane (`82,000×`), `1.55 × 10¹⁸` at `3 µm` in n-pentane (`895,000×`), and `4.83 × 10¹⁸` at `1 µm` in n-pentane (`2.79M×`), counting the `2 W` static budget, fluid, and clock bus (Tables 18.3b and 18.5b).

## Files

- `engine/` holds the standalone TypeScript engine package (`aquarius`, zero runtime dependencies, ESM, Node 20+) with the `aquarius` CLI, Theorem A10/A13 primitives (`junction.ts`, `program.ts`, `fibonacci.ts`), AQ-8R ISA, assembler, monitor ROM, junction memory, and netlist (`isa.ts`, `assembler.ts`, `monitorRom.ts`, `junctionMemory.ts`, `netlist.ts`), and the test suite in `engine/tests/`.
- `examples/` contains runnable AQ-8R assembly programs (`hello.asm`, `fibonacci.asm`) and the library example (`library-demo.mjs`).
- `proofs/` holds the Lean 4 proofs of the reversible form (`Reversible.lean`) and the two-vessel swap check (`swap_check.py`).
- `paper/` holds the version 1.7.0 paper bundle (Theorems A0 to A19): `paper.tex`, `paper.pdf`, `verify.py`, the Lean 4.35.0 development in `lean/` (18 files, 147 axiom-audited declarations on the standard axioms alone, zero `sorry`, zero custom axioms), `evidence/`, `figures/`, `visual/`, `CHANGELOG.md`, `CITATION.bib`, `CITATION.cff`, and `VERIFICATION.md`. The 30-second loop `Aquarius_Loop.mp4` for `figures/` is fetched from the Zenodo record.
- `prototype/` holds the version 1.4.0 benchtop circulation prototype and simulated fluidic gate bundle (`DESIGN.md`, `REPORT.md`, parametric CAD in `cad/`, sweep scripts and data in `scripts/` and `data/`, 2D/3D simulation jobs in `sim/` and `jobs/`, `CITATION.cff`, and `CITATION.bib`).
- `bench/` holds the measured NVIDIA Tesla T4 NVML GPU energy and speed benchmarks (`README.md`, `REPORT.md`, `engine-opt/REPORT.md`, `levelise.py`, `batched_lbm.py`, and benchmark job outputs).
- `QUICKSTART.md` covers the terminal monitor, running `.asm` files, and using the library.
- `Makefile` defines `test`, `verify`, and `run` targets.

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
