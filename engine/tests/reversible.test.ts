import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import type { Bit } from '../src/junction.js';
import {
  evalUniversalNetworkA13,
  prepareProgramBiasesA13,
} from '../src/program.js';
import {
  computeCopyUncompute,
  cswap,
  cswapOnes,
  leafOnes,
  reversibleNet,
  reversibleNetInverse,
  reversibleNetPermutation,
  reversibleSwapCount,
} from '../src/reversible.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const CLI_PATH = resolve(__dirname, '../../bin/aquarius.js');

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function intToBits(value: number, width: number): Bit[] {
  return Array.from({ length: width }, (_, k) => ((value >> k) & 1) as Bit);
}

describe('Reversible Program Network (Controlled-Swap Form of Theorem A13)', () => {
  it('verifies cswap is involutive, gives the A13 multiplexer, conserves ones, and copies control', () => {
    const seen = new Set<string>();
    for (const c of [0, 1] as Bit[]) {
      for (const a of [0, 1] as Bit[]) {
        for (const b of [0, 1] as Bit[]) {
          const out = cswap(c, a, b);
          seen.add(out.join(''));
          // Involutive
          assert.deepEqual(cswap(out[0], out[1], out[2]), [c, a, b]);
          // First data output is the Theorem A13 multiplexer
          assert.equal(out[1], c === 1 ? b : a);
          // Conserves ones
          assert.equal(cswapOnes(out), cswapOnes([c, a, b]));
        }
      }
      // Copies control on constants (0, 1)
      assert.deepEqual(cswap(c, 0, 1), [c, c, (1 - c) as Bit]);
    }
    // Bijective on {0,1}^3
    assert.equal(seen.size, 8);
  });

  it('exhaustively verifies n = 1, 2, 3 over every program, every input, and both targets', () => {
    for (let n = 1; n <= 3; n++) {
      const size = 1 << n;
      const numPrograms = 1 << size;
      assert.equal(reversibleSwapCount(n), size - 1);

      for (let inputIdx = 0; inputIdx < size; inputIdx++) {
        const inputs = intToBits(inputIdx, n);
        const perm = reversibleNetPermutation(n, inputs);
        // Permutation is a bijection on 0 .. 2^n - 1
        assert.equal(new Set(perm).size, size);
        assert.equal(perm[0], inputIdx);

        for (let mask = 0; mask < numPrograms; mask++) {
          const program = intToBits(mask, size);
          const fwd = reversibleNet(n, inputs, program);

          // Root reads p(a) and agrees with Theorem A13 U_n
          assert.equal(fwd[0], program[inputIdx]);
          const biases = prepareProgramBiasesA13(program);
          assert.equal(fwd[0], evalUniversalNetworkA13(n, biases, inputs));

          // Forward pass equals p o sigma at every leaf slot
          for (let w = 0; w < size; w++) {
            assert.equal(fwd[w], program[perm[w]]);
          }

          // Conserves leaf ones
          assert.equal(leafOnes(fwd), leafOnes(program));

          // Inverse restores program bit-for-bit
          assert.deepEqual(reversibleNetInverse(n, inputs, fwd), program);

          // Compute, copy, uncompute returns (p, y xor p(a)) and is involutive
          for (const y of [0, 1] as Bit[]) {
            const r1 = computeCopyUncompute(n, inputs, program, y);
            assert.deepEqual(r1.program, program);
            assert.equal(r1.root, program[inputIdx]);
            assert.equal(r1.target, (y ^ program[inputIdx]) as Bit);
            assert.equal(r1.swapsPerPass, size - 1);
            assert.equal(r1.totalSwaps, 2 * (size - 1));

            const r2 = computeCopyUncompute(n, inputs, r1.program, r1.target);
            assert.deepEqual(r2.program, program);
            assert.equal(r2.target, y);
          }
        }
      }
    }
  });

  it('verifies sampled programs and inputs for n = 4 through n = 8', () => {
    const rng = mulberry32(20261129);
    const samplesPerN = 64;

    for (let n = 4; n <= 8; n++) {
      const size = 1 << n;
      assert.equal(reversibleSwapCount(n), size - 1);

      for (let sample = 0; sample < samplesPerN; sample++) {
        const program: Bit[] = Array.from({ length: size }, () => (rng() < 0.5 ? 0 : 1));
        const inputIdx = Math.floor(rng() * size);
        const inputs = intToBits(inputIdx, n);
        const y: Bit = rng() < 0.5 ? 0 : 1;

        const perm = reversibleNetPermutation(n, inputs);
        assert.equal(new Set(perm).size, size);

        const fwd = reversibleNet(n, inputs, program);
        assert.equal(fwd[0], program[inputIdx]);
        assert.equal(leafOnes(fwd), leafOnes(program));
        for (let w = 0; w < size; w++) {
          assert.equal(fwd[w], program[perm[w]]);
        }

        // Cross-check root against Theorem A13 U_n
        const biases = prepareProgramBiasesA13(program);
        assert.equal(fwd[0], evalUniversalNetworkA13(n, biases, inputs));

        // Compute, copy, uncompute + involution
        const r1 = computeCopyUncompute(n, inputs, program, y);
        assert.deepEqual(r1.program, program);
        assert.equal(r1.target, (y ^ program[inputIdx]) as Bit);

        const r2 = computeCopyUncompute(n, inputs, r1.program, r1.target);
        assert.deepEqual(r2.program, program);
        assert.equal(r2.target, y);
      }
    }
  });

  it('runs the aquarius reversible CLI command', () => {
    const out = execFileSync(process.execPath, [CLI_PATH, 'reversible'], { encoding: 'utf8' });
    assert.ok(out.includes('Aquarius reversible controlled-swap network (n=3, 7 cswaps/pass)'));
    assert.ok(out.includes('restored=true'));
    assert.ok(out.includes('exact=true'));
  });
});
