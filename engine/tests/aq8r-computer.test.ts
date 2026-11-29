import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { assembleAq8r } from '../src/assembler.js';
import {
  Aq8rRefMachine,
  BR_COND,
  MISC_SUB,
  OP,
  USER_CODE_BASE,
  encodeBr,
  encodeJ,
  encodeMisc,
  encodeR,
} from '../src/isa.js';
import {
  AquariusRamJunctions,
  AquariusRomU11,
  RAM_DECODER_JUNCTIONS,
  RAM_LATCH_JUNCTIONS,
  RAM_READ_MUX_JUNCTIONS,
  RAM_TOTAL_JUNCTIONS,
  ROM_JUNCTIONS_PER_BIT,
  ROM_TOTAL_JUNCTIONS,
} from '../src/junctionMemory.js';
import { MONITOR_ROM_WORDS } from '../src/monitorRom.js';
import {
  AQ8R_NETLIST,
  Aq8rJunctionMachine,
  getAq8rJunctionBreakdown,
} from '../src/netlist.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const CLI_PATH = resolve(__dirname, '../../bin/aquarius.js');
const EXAMPLES_DIR = resolve(__dirname, '../../../examples');

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function assertSnapshotsIdentical(
  ref: ReturnType<Aq8rRefMachine['snapshot']>,
  jn: ReturnType<Aq8rJunctionMachine['snapshot']>,
  context: string
): void {
  assert.equal(jn.pc, ref.pc, `${context}: PC mismatch`);
  assert.deepEqual(jn.regs, ref.regs, `${context}: regs mismatch`);
  assert.deepEqual(jn.stack, ref.stack, `${context}: stack mismatch`);
  assert.equal(jn.z, ref.z, `${context}: Z flag mismatch`);
  assert.equal(jn.c, ref.c, `${context}: C flag mismatch`);
  assert.equal(jn.halt, ref.halt, `${context}: HALT mismatch`);
  for (let i = 0; i < ref.ram.length; i++) {
    assert.equal(
      jn.ram[i],
      ref.ram[i],
      `${context}: RAM[0x${i.toString(16)}] jn=${jn.ram[i]} ref=${ref.ram[i]}`
    );
  }
}

describe('AQ-8R General-Purpose Aquarius Computer (180,737 Junctions)', () => {
  it('compiles strictly from Theorem A10 & A13 junctions and passes the A10 audit', () => {
    const counts = getAq8rJunctionBreakdown();
    assert.equal(counts.cpuStateLatches, 95 * 8);
    assert.equal(counts.cpuTotal, AQ8R_NETLIST.junctionCount);
    assert.equal(counts.romProgramBiases, 16 * 2048);
    assert.equal(counts.romMuxTrees, 16 * 2047 * 4);
    assert.equal(counts.romTotal, ROM_TOTAL_JUNCTIONS);
    assert.equal(counts.ramDecoder, RAM_DECODER_JUNCTIONS);
    assert.equal(counts.ramLatches, RAM_LATCH_JUNCTIONS);
    assert.equal(counts.ramReadMux, RAM_READ_MUX_JUNCTIONS);
    assert.equal(counts.ramTotal, RAM_TOTAL_JUNCTIONS);
    assert.equal(counts.grandTotal, 180737);
    assert.equal(counts.grandTotal, counts.cpuTotal + counts.romTotal + counts.ramTotal);

    const jn = new Aq8rJunctionMachine();
    const audit = jn.verifyAllJunctionsA10();
    assert.equal(audit.mismatches, 0);
    assert.equal(audit.ramLatchMismatches, 0);
    assert.ok(audit.maxPressureErr < 1e-6);
    assert.equal(audit.passed, true);
  });

  it('exhaustively reads back all 2,048 Monitor ROM words through 16 x U_11 and verifies full-tree equivalence', () => {
    const romU11 = new AquariusRomU11(MONITOR_ROM_WORDS);

    for (let addr = 0; addr < 2048; addr++) {
      const expected = addr < MONITOR_ROM_WORDS.length ? MONITOR_ROM_WORDS[addr] : 0;
      const actual = romU11.readWord(addr);
      assert.equal(actual, expected, `ROM U_11 mismatch at addr 0x${addr.toString(16)}`);
    }

    for (const addr of [0, 1, 7, 42, 0x200, 0x214, 0x7ff]) {
      const expectedWord = addr < MONITOR_ROM_WORDS.length ? MONITOR_ROM_WORDS[addr] : 0;
      for (const bit of [0, 5, 11, 15]) {
        const full = romU11.readBitFullTree(bit, addr);
        assert.equal(full.junctionsEvaluated, ROM_JUNCTIONS_PER_BIT);
        assert.equal(full.out, (expectedWord >> bit) & 1);
      }
    }
  });

  it('exhaustively audits all 240 bytes of Junction RAM (7,680 gated SR latches)', () => {
    const ram = new AquariusRamJunctions();
    for (let addr = 0; addr < 240; addr++) {
      const val = (addr * 73 + 19) & 0xff;
      ram.writeByte(addr, val);
    }
    for (let addr = 0; addr < 240; addr++) {
      const expected = (addr * 73 + 19) & 0xff;
      assert.equal(ram.readByte(addr), expected, `Junction RAM mismatch at 0x${addr.toString(16)}`);
    }
    const audit = ram.verifyAllRamLatchesA10();
    assert.equal(audit.latchJunctions, 7680);
    assert.equal(audit.mismatches, 0);
    assert.equal(audit.passed, true);
  });

  it('executes assembled Fibonacci + subroutine + MMIO bit-identically on reference and junction CPU', () => {
    const src = `
      LDI R0, 0
      LDI R1, 1
      LDI R2, 0x10
      LDI R3, 16
    loop:
      STR R0, [R2]
      ST  R0, [0xF0]
      JAL step_fib
      ADDI R2, 1
      ADDI R3, 255
      BNE loop
      HALT

    step_fib:
      ST R2, [0x00]
      MOV R2, R0
      ADD R2, R1
      MOV R0, R1
      MOV R1, R2
      LD R2, [0x00]
      RET
    `;
    const { words } = assembleAq8r(src);
    const ref = new Aq8rRefMachine(words);
    const jn = new Aq8rJunctionMachine(words);

    for (let cyc = 0; cyc < 250; cyc++) {
      ref.step();
      jn.stepCycle();
      assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `fib cycle ${cyc}`);
      if (ref.halt) break;
    }

    assert.equal(ref.halt, 1);
    assert.equal(jn.verifyAllJunctionsA10().passed, true);
    assert.deepEqual(jn.bus.txBuffer, [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 121, 98]);
  });

  it('differential fuzzes 1,000 randomized programs against the instruction-level reference', () => {
    const rng = mulberry32(20261128);
    const progLen = 28;
    const stepsPerProg = 24;

    for (let trial = 0; trial < 1000; trial++) {
      const rom = new Uint16Array(progLen + 2);
      for (let i = 0; i < progLen; i++) {
        const pick = Math.floor(rng() * 19);
        const rd = Math.floor(rng() * 4);
        const rs = Math.floor(rng() * 4);
        const imm = Math.floor(rng() * 256);
        const ramAddr = Math.floor(rng() * 32);
        let w = 0;
        switch (pick) {
          case 0: w = encodeR(OP.LDI, rd, 0, imm); break;
          case 1: w = encodeR(OP.ADD, rd, rs); break;
          case 2: w = encodeR(OP.SUB, rd, rs); break;
          case 3: w = encodeR(OP.AND, rd, rs); break;
          case 4: w = encodeR(OP.XOR, rd, rs); break;
          case 5: w = encodeR(OP.OR, rd, rs); break;
          case 6: w = encodeR(OP.ADDI, rd, 0, imm); break;
          case 7: w = encodeR(OP.CMPI, rd, 0, imm); break;
          case 8: w = encodeR(OP.LD, rd, 0, ramAddr); break;
          case 9: w = encodeR(OP.ST, rd, 0, ramAddr); break;
          case 10: w = encodeR(OP.LDR, rd, rs); break;
          case 11: w = encodeR(OP.STR, rd, rs); break;
          case 12: w = encodeJ(OP.JMP, Math.floor(rng() * progLen)); break;
          case 13: w = encodeJ(OP.JAL, Math.floor(rng() * progLen)); break;
          case 14: {
            const cond = Math.floor(rng() * 4);
            const target = Math.floor(rng() * progLen);
            w = encodeBr(cond as (typeof BR_COND)[keyof typeof BR_COND], target - (i + 1));
            break;
          }
          case 15: w = encodeMisc(MISC_SUB.RET); break;
          case 16: w = encodeMisc(MISC_SUB.MOV, rd, rs); break;
          case 17: w = encodeMisc(MISC_SUB.SHR, rd); break;
          default: {
            const mSub = [MISC_SUB.SHL, MISC_SUB.CMP, MISC_SUB.LDROM][Math.floor(rng() * 3)];
            w = encodeMisc(mSub, rd, rs);
            break;
          }
        }
        rom[i] = w;
      }
      rom[progLen] = encodeMisc(MISC_SUB.HALT);

      const ref = new Aq8rRefMachine(rom);
      const jn = new Aq8rJunctionMachine(rom);

      for (let k = 0; k < 8; k++) {
        const b = Math.floor(rng() * 256);
        ref.bus.rxQueue.push(b);
        jn.bus.rxQueue.push(b);
      }

      for (let cyc = 0; cyc < stepsPerProg; cyc++) {
        ref.step();
        jn.stepCycle();
        assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `trial ${trial} cyc ${cyc}`);
        if (ref.halt) break;
      }

      if (trial % 25 === 0) {
        const audit = jn.verifyAllJunctionsA10();
        assert.equal(audit.passed, true, `trial ${trial} A10 junction audit failed`);
      }
    }
  });

  it('runs the full interactive Monitor Shell ROM identically on both machines', () => {
    const ref = new Aq8rRefMachine(MONITOR_ROM_WORDS);
    const jn = new Aq8rJunctionMachine(MONITOR_ROM_WORDS);

    const userProg = assembleAq8r(
      `
      LDI R0, 'H'
      ST  R0, [0xF0]
      LDI R0, 'I'
      ST  R0, [0xF0]
      LDI R0, 10
      ST  R0, [0xF0]
      RET
    `,
      USER_CODE_BASE
    );
    const hexCmd =
      'run ' +
      Array.from(userProg.words)
        .map((w) => w.toString(16).toUpperCase().padStart(4, '0'))
        .join(' ');

    const session =
      [
        'echo hello aquarius',
        '23 + 89',
        '144 ^ 89',
        'poke 0x10 42',
        'peek 0x10',
        'fib 12',
        hexCmd,
      ].join('\n') + '\n';

    for (let i = 0; i < session.length; i++) {
      const code = session.charCodeAt(i);
      ref.bus.rxQueue.push(code);
      jn.bus.rxQueue.push(code);
    }

    for (let cyc = 0; cyc < 18000; cyc++) {
      ref.step();
      jn.stepCycle();
      if (cyc % 200 === 0) {
        assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `monitor cyc ${cyc}`);
      }
      if (jn.bus.rxQueue.length === 0 && cyc > 6000 && jn.bus.txBuffer.length > 0) {
        const tail = String.fromCharCode(...jn.bus.txBuffer.slice(-2));
        if (tail === '> ') {
          assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `monitor end cyc ${cyc}`);
          break;
        }
      }
    }

    const refOut = String.fromCharCode(...ref.bus.txBuffer);
    const jnOut = String.fromCharCode(...jn.bus.txBuffer);
    assert.equal(jnOut, refOut);
    assert.ok(jnOut.includes('aquarius aq-8r'));
    assert.ok(jnOut.includes('hello aquarius\n'));
    assert.ok(jnOut.includes('112 (0x70)\n'));
    assert.ok(jnOut.includes('201 (0xC9)\n'));
    assert.ok(jnOut.includes('ok\n'));
    assert.ok(jnOut.includes('0x2A (42)\n'));
    assert.ok(jnOut.includes('0 1 1 2 3 5 8 13 21 34 55 89\n'));
    assert.ok(jnOut.includes('HI\n'));
    assert.equal(jn.verifyAllJunctionsA10().passed, true);
  });

  it('drives the aquarius CLI for info, run, and monitor sessions', () => {
    const infoOut = execFileSync(process.execPath, [CLI_PATH, 'info'], { encoding: 'utf8' });
    assert.ok(infoOut.includes('180,737 junctions'));

    const helloOut = execFileSync(
      process.execPath,
      [CLI_PATH, 'run', resolve(EXAMPLES_DIR, 'hello.asm'), '--verify'],
      { encoding: 'utf8' }
    );
    assert.equal(helloOut, 'hello aquarius\n');

    const fibOut = execFileSync(
      process.execPath,
      [CLI_PATH, 'run', resolve(EXAMPLES_DIR, 'fibonacci.asm'), '--verify'],
      { encoding: 'utf8' }
    );
    assert.equal(fibOut, '0 1 1 2 3 5 8 13 21 34 55 89 144 233\n');

    const monOut = execFileSync(process.execPath, [CLI_PATH, 'monitor', '--verify'], {
      input: "23 + 89\nrun LDI R0, 'O'; ST R0, [0xF0]; LDI R0, 'K'; ST R0, [0xF0]; LDI R0, 10; ST R0, [0xF0]; RET\n",
      encoding: 'utf8',
    });
    assert.ok(monOut.includes('aquarius aq-8r\n'));
    assert.ok(monOut.includes('112 (0x70)\n'));
    assert.ok(monOut.includes('OK\n'));
  });
});
