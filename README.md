# Aquarius

**🜘lmtlssss🜐 · 27 November 2026 · Version 1.2.0**

[Paper (`paper.pdf`)](paper/paper.pdf) · [Concept DOI](https://doi.org/10.5281/zenodo.24620018) · [Version 1.2.0 DOI](https://doi.org/10.5281/zenodo.24639306) · [aquarius♒︎lab](https://aquariuslab.org)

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

## Files

- `engine/` holds the standalone TypeScript engine package (`aquarius`, zero runtime dependencies, ESM, Node 20+) with the `aquarius` CLI, Theorem A10/A13 primitives (`junction.ts`, `program.ts`, `fibonacci.ts`), AQ-8R ISA, assembler, monitor ROM, junction memory, and netlist (`isa.ts`, `assembler.ts`, `monitorRom.ts`, `junctionMemory.ts`, `netlist.ts`), and the test suite in `engine/tests/`.
- `examples/` contains runnable AQ-8R assembly programs (`hello.asm`, `fibonacci.asm`) and the library example (`library-demo.mjs`).
- `paper/` holds the version 1.2.0 paper bundle: `paper.tex`, `paper.pdf`, `verify.py`, the Lean 4.35.0 development in `lean/` (12 files, 91 axiom-audited declarations), `evidence/`, `figures/`, `visual/`, `CHANGELOG.md`, `CITATION.bib`, `CITATION.cff`, and `VERIFICATION.md`. The 30-second loop `Aquarius_Loop.mp4` for `figures/` is fetched from the Zenodo record.
- `QUICKSTART.md` covers the terminal monitor, running `.asm` files, and using the library.
- `Makefile` defines `test`, `verify`, and `run` targets.

## Reproduce

```sh
make test
make verify
make run
```

`make test` builds the TypeScript engine and runs the test suite: the 1,000-program differential fuzz test against the instruction-level reference, readback and full-tree equivalence across all 2,048 words of the `16 x U_11` ROM, the 240-byte / 7,680-junction RAM latch audit, the 1,000-tick 200-junction Fibonacci machine audit, and exhaustive Theorem A10 and A13 junction checks (all 16 functions on $U_2$ and all 256 on $U_3$).

`make verify` fetches `paper/figures/Aquarius_Loop.mp4` from the [Zenodo 1.2.0 record](https://doi.org/10.5281/zenodo.24639306) if it is absent, then runs `python3 verify.py` inside `paper/`. `verify.py` checks the exact rational closures, elliptic periods, 24D ring modal semigroup, Theorem A12 reciprocal response, Lean axiom receipts, four plates and 30-second loop, and prints `PASS`. To rebuild the Lean proofs from source:

```sh
cd paper/lean && lake exe cache get && lake build Aquarius
```

The paper, figures and data are licensed CC BY 4.0, and the TypeScript and Python source MIT; see [`LICENSE.md`](LICENSE.md). Cite the paper with [`paper/CITATION.cff`](paper/CITATION.cff) or [`paper/CITATION.bib`](paper/CITATION.bib).
