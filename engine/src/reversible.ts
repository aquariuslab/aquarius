import type { Bit } from './junction.ts';

/**
 * Reversible Program Network (Controlled-Swap / Fredkin form of Theorem A13).
 *
 * Replaces every four-junction multiplexer in Theorem A13's fixed-wiring network U_n
 * with a single controlled swap (`cswap`). Because `cswap` is involutive and conserves
 * the number of ones, the entire 2^n-leaf network is a bijection (a wire permutation)
 * that erases nothing while delivering `p(a)` at its root slot 0.
 *
 * Matches `proofs/lean/Reversible.lean` (`AquariusRev`) bit for bit:
 *   - `inputs[0]` is LSB, `inputs[n - 1]` is MSB (`Fin.last`),
 *   - leaf index `v = sum_{k=0}^{n-1} inputs[k] * 2^k`,
 *   - root slot is index `0` (`zero n`).
 */

/** Controlled swap (Fredkin gate): when `c = 1`, `a` and `b` exchange. */
export function cswap(c: Bit, a: Bit, b: Bit): [Bit, Bit, Bit] {
  return c === 1 ? [c, b, a] : [c, a, b];
}

/** Number of ones on three wires (`AquariusRev.ones`). */
export function cswapOnes(t: readonly [Bit, Bit, Bit]): number {
  return t[0] + t[1] + t[2];
}

/** Number of ones across all `2^n` leaf wires (`AquariusRev.leafOnes`). */
export function leafOnes(wires: readonly Bit[]): number {
  let total = 0;
  for (let i = 0; i < wires.length; i++) {
    total += wires[i];
  }
  return total;
}

/** Exact number of controlled swaps in one pass of the n-input tree: `2^n - 1`. */
export function reversibleSwapCount(n: number): number {
  if (!Number.isInteger(n) || n < 0 || n > 20) {
    throw new Error(`Invalid reversible network arity n=${n}`);
  }
  return (1 << n) - 1;
}

function validateArgs(
  n: number,
  inputs: readonly Bit[],
  wires: readonly Bit[]
): number {
  if (!Number.isInteger(n) || n < 0 || n > 20) {
    throw new Error(`Invalid reversible network arity n=${n}`);
  }
  const size = 1 << n;
  if (inputs.length !== n) {
    throw new Error(`Expected ${n} input bits, got ${inputs.length}`);
  }
  if (wires.length !== size) {
    throw new Error(`Expected ${size} leaf wires for n=${n}, got ${wires.length}`);
  }
  return size;
}

/**
 * Forward controlled-swap program network (`AquariusRev.net`):
 * runs each subtree recursively (bottom-up across levels `0 .. n-1`), applying one
 * `cswap` controlled by `inputs[level]` to the pair of subtree roots at every node.
 *
 * Returns all `2^n` output leaf wires; wire `0` is `program[v]` where `v = sum inputs[k] * 2^k`.
 */
export function reversibleNet(
  n: number,
  inputs: readonly Bit[],
  program: readonly Bit[]
): Bit[] {
  const size = validateArgs(n, inputs, program);
  const wires: Bit[] = program.slice();

  for (let level = 0; level < n; level++) {
    const s = inputs[level];
    const half = 1 << level;
    const step = half << 1;
    for (let base = 0; base < size; base += step) {
      const [, out0, out1] = cswap(s, wires[base], wires[base + half]);
      wires[base] = out0;
      wires[base + half] = out1;
    }
  }

  return wires;
}

/**
 * Exact inverse of `reversibleNet` (`back` in `AquariusRev.compute_copy_uncompute`):
 * applies the same `2^n - 1` controlled swaps in reverse level order (`n - 1` down to `0`),
 * restoring the original `2^n` program leaves without erasing a bit.
 */
export function reversibleNetInverse(
  n: number,
  inputs: readonly Bit[],
  wires: readonly Bit[]
): Bit[] {
  const size = validateArgs(n, inputs, wires);
  const restored: Bit[] = wires.slice();

  for (let level = n - 1; level >= 0; level--) {
    const s = inputs[level];
    const half = 1 << level;
    const step = half << 1;
    for (let base = 0; base < size; base += step) {
      const [, out0, out1] = cswap(s, restored[base], restored[base + half]);
      restored[base] = out0;
      restored[base + half] = out1;
    }
  }

  return restored;
}

/**
 * Explicit leaf-slot bijection `sigma` (`AquariusRev.net_perm`) such that for every
 * program `p` and slot `w in 0 .. 2^n - 1`, `reversibleNet(n, inputs, p)[w] === p[sigma[w]]`.
 */
export function reversibleNetPermutation(
  n: number,
  inputs: readonly Bit[]
): number[] {
  if (!Number.isInteger(n) || n < 0 || n > 20) {
    throw new Error(`Invalid reversible network arity n=${n}`);
  }
  if (inputs.length !== n) {
    throw new Error(`Expected ${n} input bits, got ${inputs.length}`);
  }
  const size = 1 << n;
  const slots = Array.from({ length: size }, (_, i) => i);

  for (let level = 0; level < n; level++) {
    if (inputs[level] === 1) {
      const half = 1 << level;
      const step = half << 1;
      for (let base = 0; base < size; base += step) {
        const tmp = slots[base];
        slots[base] = slots[base + half];
        slots[base + half] = tmp;
      }
    }
  }

  return slots;
}

export interface ComputeCopyUncomputeResult {
  /** Restored `2^n` program leaves (identical to input `program`). */
  program: Bit[];
  /** Output target bit `target XOR p(inputs)`. */
  target: Bit;
  /** Value read at the root slot 0 after the forward pass (`p(inputs)`). */
  root: Bit;
  /** Intermediate `2^n` leaf wires right after the forward pass (before uncomputing). */
  forwardWires: Bit[];
  /** Controlled swaps in one pass (`2^n - 1`). */
  swapsPerPass: number;
  /** Total controlled swaps across compute + uncompute (`2 * (2^n - 1)`). */
  totalSwaps: number;
}

/**
 * Compute, copy, uncompute (`AquariusRev.compute_copy_uncompute`):
 *   1. Compute: run `reversibleNet(n, inputs, program)` (`2^n - 1` controlled swaps).
 *   2. Copy: XOR the root slot `0` into `target` (`target ^ p(inputs)`).
 *   3. Uncompute: run `reversibleNetInverse(n, inputs, forwardWires)` (`2^n - 1` swaps).
 *
 * Returns `(program, target XOR p(inputs))` with the program intact and is its own inverse.
 */
export function computeCopyUncompute(
  n: number,
  inputs: readonly Bit[],
  program: readonly Bit[],
  target: Bit
): ComputeCopyUncomputeResult {
  const forwardWires = reversibleNet(n, inputs, program);
  const root = forwardWires[0];
  const targetOut = (target ^ root) as Bit;
  const restored = reversibleNetInverse(n, inputs, forwardWires);
  const swapsPerPass = (1 << n) - 1;

  return {
    program: restored,
    target: targetOut,
    root,
    forwardWires,
    swapsPerPass,
    totalSwaps: 2 * swapsPerPass,
  };
}
