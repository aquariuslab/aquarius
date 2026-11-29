import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  DELTA_P,
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  type Bit,
  carryTritA10,
  classifyBiasWindowA10,
  fourNandXorAndCarryA10,
  junctionPressureA10,
  junctionReadoutA10,
} from '../src/junction.js';
import {
  evalMuxA13,
  evalProgramJunctionA13,
  evalUniversalNetworkA13,
  networkJunctionCountA13,
  prepareProgramBiasesA13,
  traceU2A13,
} from '../src/program.js';
import { evaluateU3JunctionLevel } from '../src/fibonacci.js';

describe('Theorem A10 — Three-Water Junction & Carry Trit', () => {
  it('maps (a,b) to exact carry-trit pressures {0, dP/3, 2 dP/3} and sharp NOR/NAND windows', () => {
    const pairs: [Bit, Bit][] = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ];
    for (const [a, b] of pairs) {
      const t = carryTritA10(a, b);
      assert.ok(Math.abs(junctionPressureA10(a, b) - (t / 3) * DELTA_P) < 1e-15);

      const expectedNor: Bit = a === 0 && b === 0 ? 1 : 0;
      assert.equal(junctionReadoutA10(a, b, THETA_NOR_OPTIMAL), expectedNor);
      assert.equal(junctionReadoutA10(a, b, DELTA_P / 3), expectedNor);

      const expectedNand: Bit = a === 1 && b === 1 ? 0 : 1;
      assert.equal(junctionReadoutA10(a, b, THETA_NAND_OPTIMAL), expectedNand);
      assert.equal(junctionReadoutA10(a, b, (2 * DELTA_P) / 3), expectedNand);

      const res = fourNandXorAndCarryA10(a, b);
      assert.equal(res.xor, (a ^ b) as Bit);
      assert.equal(res.carry, (a & b) as Bit);
    }

    assert.equal(classifyBiasWindowA10(0), 'const0');
    assert.equal(classifyBiasWindowA10(THETA_NOR_OPTIMAL), 'nor');
    assert.equal(classifyBiasWindowA10(DELTA_P / 3), 'nor');
    assert.equal(classifyBiasWindowA10(THETA_NAND_OPTIMAL), 'nand');
    assert.equal(classifyBiasWindowA10((2 * DELTA_P) / 3), 'nand');
    assert.equal(classifyBiasWindowA10(DELTA_P), 'const1');
  });
});

describe('Theorem A13 — Universal Programmable Network U_n', () => {
  it('verifies program junction, 4-junction MUX on all 8 inputs, and junction count 5*2^n - 4', () => {
    assert.equal(evalProgramJunctionA13(THETA_NOR_OPTIMAL), 0);
    assert.equal(evalProgramJunctionA13(DELTA_P / 3), 0);
    assert.equal(evalProgramJunctionA13(THETA_NAND_OPTIMAL), 1);
    assert.equal(evalProgramJunctionA13((2 * DELTA_P) / 3), 1);

    for (const s of [0, 1] as Bit[]) {
      for (const x0 of [0, 1] as Bit[]) {
        for (const x1 of [0, 1] as Bit[]) {
          const m = evalMuxA13(s, x0, x1);
          assert.equal(m.out, s === 0 ? x0 : x1);
        }
      }
    }

    assert.equal(networkJunctionCountA13(1), 6);
    assert.equal(networkJunctionCountA13(2), 16);
    assert.equal(networkJunctionCountA13(3), 36);
    assert.equal(networkJunctionCountA13(11), 10236);
  });

  it('exhaustively factors all 16 functions on U_2 and all 256 functions on U_3', () => {
    for (let mask = 0; mask < 16; mask++) {
      const tt: [Bit, Bit, Bit, Bit] = [
        ((mask >> 0) & 1) as Bit,
        ((mask >> 1) & 1) as Bit,
        ((mask >> 2) & 1) as Bit,
        ((mask >> 3) & 1) as Bit,
      ];
      const biases = prepareProgramBiasesA13(tt);
      for (let v = 0; v < 4; v++) {
        const a0 = (v & 1) as Bit;
        const a1 = ((v >> 1) & 1) as Bit;
        assert.equal(evalUniversalNetworkA13(2, biases, [a0, a1]), tt[v]);
        assert.equal(traceU2A13(tt, a0, a1).output, tt[v]);
      }
    }

    for (let mask = 0; mask < 256; mask++) {
      const tt: Bit[] = Array.from({ length: 8 }, (_, i) => ((mask >> i) & 1) as Bit);
      const biases = prepareProgramBiasesA13(tt);
      for (let v = 0; v < 8; v++) {
        const a0 = (v & 1) as Bit;
        const a1 = ((v >> 1) & 1) as Bit;
        const a2 = ((v >> 2) & 1) as Bit;
        assert.equal(evalUniversalNetworkA13(3, biases, [a0, a1, a2]), tt[v]);

        const res = evaluateU3JunctionLevel(tt, a0, a1, a2);
        assert.equal(res.junctions.length, 36);
        assert.equal(res.output, tt[v]);
        for (const j of res.junctions) {
          const pExact = (j.inA + j.inB) / 3;
          assert.ok(Math.abs(j.pressure - pExact) < 1e-12);
          assert.equal(j.out, pExact < j.theta ? 1 : 0);
        }
      }
    }
  });
});
