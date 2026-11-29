import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  FIB_MACHINE_SPEC,
  createFibonacciState,
  readFibonacciRegisters,
  tickFibonacciMachine,
  verifyAllJunctionsA10,
} from '../src/fibonacci.js';

describe('Aquarius 200-Junction 8-Bit Fibonacci Processor (Theorem A10)', () => {
  it('builds the processor from strictly 200 pure Theorem A10 NAND junctions', () => {
    assert.equal(FIB_MACHINE_SPEC.junctionCount, 200);
    const regA = FIB_MACHINE_SPEC.junctions.filter(
      (j) => j.group === 'regA_m' || j.group === 'regA_s'
    );
    const regB = FIB_MACHINE_SPEC.junctions.filter(
      (j) => j.group === 'regB_m' || j.group === 'regB_s'
    );
    const adder = FIB_MACHINE_SPEC.junctions.filter((j) => j.group === 'adder');
    assert.equal(regA.length, 64);
    assert.equal(regB.length, 64);
    assert.equal(adder.length, 72);
    for (const j of FIB_MACHINE_SPEC.junctions) {
      assert.ok(Math.abs(j.theta - 0.5) < 1e-12);
    }
  });

  it('computes F(k) mod 256 exactly for 1,000 clock ticks with all 200 junctions audited against A10', () => {
    const state = createFibonacciState(0, 1);
    let refA = 0;
    let refB = 1;

    const initRegs = readFibonacciRegisters(state);
    assert.equal(initRegs.a, 0);
    assert.equal(initRegs.b, 1);
    assert.equal(initRegs.sum, 1);
    assert.equal(verifyAllJunctionsA10(state).passed, true);

    for (let k = 1; k <= 1000; k++) {
      const nextRefA = refB;
      const nextRefB = (refA + refB) & 0xff;
      refA = nextRefA;
      refB = nextRefB;

      const regs = tickFibonacciMachine(state);
      assert.equal(regs.a, refA);
      assert.equal(regs.b, refB);
      assert.equal(regs.sum, (refA + refB) & 0xff);

      const audit = verifyAllJunctionsA10(state);
      assert.equal(audit.readoutMismatches, 0);
      assert.ok(audit.maxPressureErr < 1e-12);
      assert.equal(audit.passed, true);
    }

    let pA = 0;
    let pB = 1;
    for (let i = 0; i < 1000; i++) {
      const nxt = (pA + pB) & 0xff;
      pA = pB;
      pB = nxt;
    }
    const finalRegs = readFibonacciRegisters(state);
    assert.equal(finalRegs.a, pA);
    assert.equal(finalRegs.b, pB);
  });
});
