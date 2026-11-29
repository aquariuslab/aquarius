#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { assembleAq8r } from './assembler.js';
import { Aq8rRefMachine, USER_CODE_BASE } from './isa.js';
import type { Bit } from './junction.js';
import { MONITOR_ROM_ASSEMBLED, MONITOR_ROM_WORDS } from './monitorRom.js';
import {
  AQ8R_NETLIST,
  Aq8rJunctionMachine,
  getAq8rJunctionBreakdown,
} from './netlist.js';
import { computeCopyUncompute, leafOnes } from './reversible.js';
import {
  BitSlicedAq8rArray,
  TOTAL_JUNCTIONS_PER_MACHINE,
  formatJunctionRateAscii,
  measureDeviceOperatingPoints,
  runElasticMonitorWorkload,
} from './elasticArray.js';

const VERSION = '1.2.0';
const DEFAULT_CYCLE_LIMIT = 100_000;
const MONITOR_BOOT_LIMIT = 20_000;
const MONITOR_CMD_LIMIT = 250_000;
const RL_WAIT_PC = MONITOR_ROM_ASSEMBLED.labels.rl_wait;

function printHelp(): void {
  process.stdout.write(
    [
      `aquarius ${VERSION} — Aquarius junction-level computer engine`,
      '',
      'Usage:',
      '  aquarius                        Open the interactive AQ-8R monitor',
      '  aquarius monitor [--verify]     Open the interactive AQ-8R monitor',
      '  aquarius fib [N] [--machines M] Run fib N on the elastic AQ-8R array (default N=10)',
      '  aquarius run <file.asm> [opts]  Assemble and run an AQ-8R program',
      '  aquarius run --batch IN1 IN2..  Run a batch on the elastic AQ-8R array',
      '  aquarius bench [cycles]         Measure light and heavy elastic operating points on this device',
      '  aquarius assemble <file.asm>    Assemble AQ-8R source to 16-bit hex words',
      '  aquarius reversible [opts]      Compute, copy, and uncompute on the cswap network',
      '  aquarius info                   Print the AQ-8R breakdown and live elastic device profile',
      '  aquarius --help | --version     Show help or version',
      '',
      'Options for run:',
      '  --cycles <n>     Maximum clock cycles (default: 100000)',
      '  --input <text>   Pre-load ASCII bytes into TERM_IN (0xF1)',
      '  --verify         Run lockstep against the ISA reference and audit all A10 junctions',
      '  --regs           Print final registers, flags, and cycle count to stderr',
      '',
      'Options for reversible:',
      '  --table <bits>   Binary truth table of length 2^n (default: 00010111, 3-bit majority)',
      '  --input <idx>    Input index 0..2^n-1 in LSB-first order (default: 5)',
      '  --target <0|1>   Initial target bit y (default: 0)',
      '',
      'Monitor commands (inside the AQ-8R ROM):',
      '  help | echo <text> | fib [n] | peek <a> | poke <a> <v> | <a> <op> <b> | run <hex|asm>',
      '  exit | quit (or Ctrl-D) to leave the monitor',
      '',
    ].join('\n')
  );
}

function readPc(machine: Aq8rJunctionMachine): number {
  let pc = 0;
  for (let i = 0; i < machine.net.pcQ.length; i++) {
    if (machine.signals[machine.net.pcQ[i]]) pc |= 1 << i;
  }
  return pc;
}

function assertLockstep(
  jn: Aq8rJunctionMachine,
  ref: Aq8rRefMachine,
  cycle: number
): void {
  const j = jn.snapshot();
  const r = ref.snapshot();
  if (j.pc !== r.pc) {
    throw new Error(`Cycle ${cycle}: PC mismatch (junction=${j.pc}, ref=${r.pc})`);
  }
  for (let i = 0; i < 4; i++) {
    if (j.regs[i] !== r.regs[i]) {
      throw new Error(`Cycle ${cycle}: R${i} mismatch (junction=${j.regs[i]}, ref=${r.regs[i]})`);
    }
    if (j.stack[i] !== r.stack[i]) {
      throw new Error(
        `Cycle ${cycle}: stack[${i}] mismatch (junction=${j.stack[i]}, ref=${r.stack[i]})`
      );
    }
  }
  if (j.z !== r.z || j.c !== r.c || j.halt !== r.halt) {
    throw new Error(
      `Cycle ${cycle}: flag mismatch (junction Z=${j.z} C=${j.c} H=${j.halt}, ref Z=${r.z} C=${r.c} H=${r.halt})`
    );
  }
  for (let i = 0; i < r.ram.length; i++) {
    if (j.ram[i] !== r.ram[i]) {
      throw new Error(
        `Cycle ${cycle}: RAM[0x${i.toString(16)}] mismatch (junction=${j.ram[i]}, ref=${r.ram[i]})`
      );
    }
  }
}

function formatMonitorInputLine(rawLine: string): { line: string; error?: string } {
  const trimmed = rawLine.trim();
  const runMatch = /^(?:run|asm)\s+(.+)$/i.exec(trimmed);
  if (runMatch) {
    const arg = runMatch[1].trim();
    const isPureHex = /^[0-9a-fA-F]{4}(\s+[0-9a-fA-F]{4})*$/.test(arg);
    if (!isPureHex) {
      try {
        const normalized = arg
          .split(';')
          .map((s) => s.trim())
          .filter((s) => s.length > 0)
          .join('\n');
        const { words } = assembleAq8r(normalized, USER_CODE_BASE);
        const hex = Array.from(words)
          .map((w) => w.toString(16).toUpperCase().padStart(4, '0'))
          .join(' ');
        return { line: `run ${hex}` };
      } catch (err) {
        return {
          line: '',
          error: err instanceof Error ? err.message : String(err),
        };
      }
    }
  }
  return { line: rawLine };
}

function runMonitor(verify: boolean): void {
  const machine = new Aq8rJunctionMachine(MONITOR_ROM_WORDS, AQ8R_NETLIST);
  const ref = verify ? new Aq8rRefMachine(MONITOR_ROM_WORDS) : null;

  let txBuf = '';
  machine.bus.onTxByte = (byte: number) => {
    txBuf += String.fromCharCode(byte);
  };

  const stepUntilPrompt = (maxCycles: number): string => {
    txBuf = '';
    for (let i = 0; i < maxCycles; i++) {
      if (machine.signals[machine.net.flagHalt] === 1) break;
      if (machine.bus.rxQueue.length === 0 && readPc(machine) === RL_WAIT_PC) {
        break;
      }
      machine.stepCycle();
      if (ref) {
        ref.step();
        if (machine.cycles % 16 === 0 || machine.bus.rxQueue.length === 0) {
          assertLockstep(machine, ref, machine.cycles);
        }
      }
    }
    if (ref) {
      assertLockstep(machine, ref, machine.cycles);
    }
    const out = txBuf;
    txBuf = '';
    return out;
  };

  const bootText = stepUntilPrompt(MONITOR_BOOT_LIMIT);
  const interactive = Boolean(process.stdin.isTTY && process.stdout.isTTY);

  if (interactive) {
    const banner = bootText.endsWith('> ') ? bootText.slice(0, -2) : bootText;
    process.stdout.write(banner);
    const rl = createInterface({
      input: process.stdin,
      output: process.stdout,
      prompt: '> ',
      terminal: true,
    });
    rl.prompt();

    rl.on('line', (rawLine: string) => {
      const trimmed = rawLine.trim();
      if (trimmed === 'exit' || trimmed === 'quit') {
        rl.close();
        return;
      }
      const prepared = formatMonitorInputLine(rawLine);
      if (prepared.error) {
        process.stdout.write(`asm err: ${prepared.error}\n`);
        rl.prompt();
        return;
      }

      const sent = `${prepared.line}\n`;
      for (let i = 0; i < sent.length; i++) {
        const code = sent.charCodeAt(i) & 0xff;
        machine.bus.rxQueue.push(code);
        ref?.bus.rxQueue.push(code);
      }

      let out = stepUntilPrompt(MONITOR_CMD_LIMIT);
      // Strip the ROM's echo of the input line (readline already echoed what the user typed).
      if (out.startsWith(sent)) {
        out = out.slice(sent.length);
      }
      const hasPrompt = out.endsWith('> ');
      if (hasPrompt) {
        out = out.slice(0, -2);
      }
      process.stdout.write(out);

      if (machine.signals[machine.net.flagHalt] === 1) {
        rl.close();
        return;
      }
      rl.prompt();
    });

    rl.on('close', () => {
      if (verify) {
        const audit = machine.verifyAllJunctionsA10();
        if (!audit.passed) {
          process.stderr.write(
            `A10 junction audit failed: mismatches=${audit.mismatches} ram=${audit.ramLatchMismatches}\n`
          );
          process.exitCode = 1;
        }
      }
      process.stdout.write('\n');
    });
    return;
  }

  // Non-interactive / piped mode: stream ROM output verbatim.
  process.stdout.write(bootText);
  const rl = createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  rl.on('line', (rawLine: string) => {
    const trimmed = rawLine.trim();
    if (trimmed === 'exit' || trimmed === 'quit') {
      rl.close();
      return;
    }
    const prepared = formatMonitorInputLine(rawLine);
    if (prepared.error) {
      process.stdout.write(`asm err: ${prepared.error}\n> `);
      return;
    }
    const sent = `${prepared.line}\n`;
    for (let i = 0; i < sent.length; i++) {
      const code = sent.charCodeAt(i) & 0xff;
      machine.bus.rxQueue.push(code);
      ref?.bus.rxQueue.push(code);
    }
    const out = stepUntilPrompt(MONITOR_CMD_LIMIT);
    process.stdout.write(out);
    if (machine.signals[machine.net.flagHalt] === 1) {
      rl.close();
    }
  });

  rl.on('close', () => {
    if (verify) {
      const audit = machine.verifyAllJunctionsA10();
      if (!audit.passed) {
        process.stderr.write(
          `A10 junction audit failed: mismatches=${audit.mismatches} ram=${audit.ramLatchMismatches}\n`
        );
        process.exitCode = 1;
      }
    }
  });
}

function readSourceArg(filePath: string): string {
  if (filePath === '-') {
    return readFileSync(0, 'utf8');
  }
  return readFileSync(filePath, 'utf8');
}

function runProgram(args: string[]): void {
  if (args.includes('--batch') || args.includes('-b')) {
    runElasticBatch(args);
    return;
  }

  let filePath: string | null = null;
  let cycleLimit = DEFAULT_CYCLE_LIMIT;
  let inputText = '';
  let verify = false;
  let showRegs = false;

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--cycles' && i + 1 < args.length) {
      cycleLimit = Number(args[++i]);
      if (!Number.isInteger(cycleLimit) || cycleLimit < 1) {
        throw new Error(`Invalid --cycles value: "${args[i]}"`);
      }
    } else if (arg === '--input' && i + 1 < args.length) {
      inputText = args[++i];
    } else if (arg === '--verify') {
      verify = true;
    } else if (arg === '--regs') {
      showRegs = true;
    } else if (arg.startsWith('-')) {
      throw new Error(`Unknown option: "${arg}"`);
    } else if (!filePath) {
      filePath = arg;
    } else {
      throw new Error(`Unexpected extra argument: "${arg}"`);
    }
  }

  if (!filePath) {
    throw new Error('Missing program path. Usage: aquarius run <file.asm>');
  }

  const source = readSourceArg(filePath);
  const { words } = assembleAq8r(source, 0);
  const machine = new Aq8rJunctionMachine(words, AQ8R_NETLIST);
  const ref = verify ? new Aq8rRefMachine(words) : null;

  for (let i = 0; i < inputText.length; i++) {
    const code = inputText.charCodeAt(i) & 0xff;
    machine.bus.rxQueue.push(code);
    ref?.bus.rxQueue.push(code);
  }

  let txCount = 0;
  machine.bus.onTxByte = (byte: number) => {
    txCount++;
    process.stdout.write(Buffer.from([byte]));
  };

  for (let c = 0; c < cycleLimit; c++) {
    if (machine.signals[machine.net.flagHalt] === 1) break;
    machine.stepCycle();
    if (ref) {
      ref.step();
      assertLockstep(machine, ref, machine.cycles);
    }
  }

  const snap = machine.snapshot();
  let auditPassed: boolean | null = null;
  if (verify) {
    assertLockstep(machine, ref!, machine.cycles);
    const audit = machine.verifyAllJunctionsA10();
    auditPassed = audit.passed;
    if (!audit.passed) {
      throw new Error(
        `Theorem A10 junction audit failed: mismatches=${audit.mismatches}, ramLatches=${audit.ramLatchMismatches}, maxPressureErr=${audit.maxPressureErr}`
      );
    }
  }

  if (showRegs || verify || txCount === 0) {
    const hex2 = (n: number) => `0x${n.toString(16).toUpperCase().padStart(2, '0')}`;
    const hex3 = (n: number) => `0x${n.toString(16).toUpperCase().padStart(3, '0')}`;
    const status = snap.halt ? 'halted' : 'cycle_limit';
    const summary = [
      `aq-8r: ${status}`,
      `cycles=${snap.cycles}`,
      `PC=${hex3(snap.pc)}`,
      `R0=${hex2(snap.regs[0])}`,
      `R1=${hex2(snap.regs[1])}`,
      `R2=${hex2(snap.regs[2])}`,
      `R3=${hex2(snap.regs[3])}`,
      `Z=${snap.z}`,
      `C=${snap.c}`,
      ...(auditPassed !== null ? [`verified=${auditPassed}`] : []),
    ].join(' ');
    process.stderr.write(`${summary}\n`);
  }
}

function runAssemble(args: string[]): void {
  const inline = args.includes('--inline');
  const filePath = args.find((a) => !a.startsWith('-'));
  if (!filePath) {
    throw new Error('Missing source path. Usage: aquarius assemble <file.asm> [--inline]');
  }
  const source = readSourceArg(filePath);
  const { words } = assembleAq8r(source, 0);
  const hexWords = Array.from(words).map((w) => w.toString(16).toUpperCase().padStart(4, '0'));
  process.stdout.write(inline ? `${hexWords.join(' ')}\n` : `${hexWords.join('\n')}\n`);
}

function runElasticBatch(args: string[]): void {
  let requestedMachines: number | undefined;
  const commands: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--batch' || arg === '-b') continue;
    if ((arg === '--machines' || arg === '-m') && i + 1 < args.length) {
      const m = Number(args[++i]);
      if (!Number.isInteger(m) || m < 1) throw new Error(`Invalid --machines value: "${args[i]}"`);
      requestedMachines = m;
    } else if (arg.startsWith('--machines=')) {
      const m = Number(arg.slice('--machines='.length));
      if (!Number.isInteger(m) || m < 1) throw new Error(`Invalid --machines value: "${arg}"`);
      requestedMachines = m;
    } else if (arg.startsWith('-')) {
      throw new Error(`Unknown option for run --batch: "${arg}"`);
    } else {
      commands.push(arg);
    }
  }
  if (commands.length === 0) {
    throw new Error('Missing batch inputs. Usage: aquarius run --batch IN1 IN2 ...');
  }
  const res = runElasticMonitorWorkload(commands, { requestedMachines });
  for (const item of res.items.slice(0, 32)) {
    const tag = item.matched ? 'ok' : `MISMATCH (expected ${item.expected})`;
    process.stdout.write(`m[${item.index}] (${item.input}): ${item.output} [${tag}]\n`);
  }
  if (res.items.length > 32) {
    process.stdout.write(`... (${res.items.length - 32} more batch items verified)\n`);
  }
  process.stdout.write(
    [
      `chosen:       ${res.chosenMachineCount} AQ-8R machines (${res.mode} demand, ${res.queuedItems} queued, ${res.waves} wave${res.waves === 1 ? '' : 's'})`,
      `light point:  ${res.lightPoint.machineCount} machines @ ${res.lightPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine (${formatJunctionRateAscii(res.lightPoint.aggregateJunctionEvalsPerSec)}, verified ${res.lightPoint.verifiedMachines}/${res.lightPoint.machineCount})`,
      `heavy point:  ${res.heavyPoint.machineCount} machines @ ${formatJunctionRateAscii(res.heavyPoint.aggregateJunctionEvalsPerSec)} (${res.heavyPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine, verified ${res.heavyPoint.verifiedMachines}/${res.heavyPoint.machineCount})`,
      `rate:         ${formatJunctionRateAscii(res.junctionEvalsPerSec)} (${res.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine, ${res.elapsedMs} ms)`,
      `verified:     ${res.matchedCount}/${res.totalVerified} machines matched (exact against AQ-8R ISA reference)`,
      '',
    ].join('\n')
  );
  if (!res.exactMatch) process.exitCode = 1;
}

function runFibCli(args: string[]): void {
  let n = 10;
  let requestedMachines: number | undefined;
  let nSeen = false;
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if ((arg === '--machines' || arg === '-m') && i + 1 < args.length) {
      const m = Number(args[++i]);
      if (!Number.isInteger(m) || m < 1) throw new Error(`Invalid --machines value: "${args[i]}"`);
      requestedMachines = m;
    } else if (arg.startsWith('--machines=')) {
      const m = Number(arg.slice('--machines='.length));
      if (!Number.isInteger(m) || m < 1) throw new Error(`Invalid --machines value: "${arg}"`);
      requestedMachines = m;
    } else if (!arg.startsWith('-') && !nSeen) {
      n = Number(arg);
      nSeen = true;
    } else {
      throw new Error(`Unknown option for fib: "${arg}"`);
    }
  }
  if (!Number.isInteger(n) || n < 1 || n > 32) {
    throw new Error(`Invalid fib N: expected integer between 1 and 32`);
  }
  const res = runElasticMonitorWorkload([`fib ${n}`], { requestedMachines });
  const firstOut = res.items[0]?.output ?? '';
  process.stdout.write(
    [
      firstOut,
      `chosen:       ${res.chosenMachineCount} AQ-8R machines (${res.mode} demand)`,
      `light point:  ${res.lightPoint.machineCount} machines @ ${res.lightPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine (${formatJunctionRateAscii(res.lightPoint.aggregateJunctionEvalsPerSec)}, verified ${res.lightPoint.verifiedMachines}/${res.lightPoint.machineCount})`,
      `heavy point:  ${res.heavyPoint.machineCount} machines @ ${formatJunctionRateAscii(res.heavyPoint.aggregateJunctionEvalsPerSec)} (${res.heavyPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine, verified ${res.heavyPoint.verifiedMachines}/${res.heavyPoint.machineCount})`,
      `rate:         ${formatJunctionRateAscii(res.junctionEvalsPerSec)} (${res.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine, ${res.elapsedMs} ms)`,
      `verified:     ${res.matchedCount}/${res.totalVerified} machines matched (exact against AQ-8R ISA reference)`,
      '',
    ].join('\n')
  );
  if (!res.exactMatch) process.exitCode = 1;
}

function runBenchCli(args: string[]): void {
  let cycles = 16;
  let stepBudgetMs = 40;
  let cycSeen = false;
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--budget' && i + 1 < args.length) {
      stepBudgetMs = Number(args[++i]);
      if (!Number.isFinite(stepBudgetMs) || stepBudgetMs < 1) {
        throw new Error(`Invalid --budget value: "${args[i]}"`);
      }
    } else if (!arg.startsWith('-') && !cycSeen) {
      cycles = Number(arg);
      if (!Number.isInteger(cycles) || cycles < 1 || cycles > 2048) {
        throw new Error(`Invalid cycle count: "${arg}"`);
      }
      cycSeen = true;
    } else {
      throw new Error(`Unknown option for bench: "${arg}"`);
    }
  }

  const profile = measureDeviceOperatingPoints({ stepBudgetMs });
  const chosenM = profile.heavyPoint.machineCount;
  const arr = new BitSlicedAq8rArray(chosenM);
  arr.resetSharedRom(MONITOR_ROM_WORDS);
  arr.enqueueRxAll('fib 10\n');
  arr.stepCycles(4);
  const t0 = performance.now();
  arr.stepCycles(cycles);
  const elapsedMs = Math.max(0.05, performance.now() - t0);

  const ref = new Aq8rRefMachine(MONITOR_ROM_WORDS);
  const cmd = 'fib 10\n';
  for (let i = 0; i < cmd.length; i++) ref.bus.rxQueue.push(cmd.charCodeAt(i) & 0xff);
  for (let i = 0; i < 4 + cycles; i++) ref.step();
  const rSnap = ref.snapshot();
  const snaps = arr.readSnapshots(Array.from({ length: chosenM }, (_, i) => i));
  let verifiedMachines = 0;
  for (const s of snaps) {
    if (
      s.pc === rSnap.pc &&
      s.z === rSnap.z &&
      s.c === rSnap.c &&
      s.halt === rSnap.halt &&
      s.regs[0] === rSnap.regs[0] &&
      s.regs[1] === rSnap.regs[1] &&
      s.regs[2] === rSnap.regs[2] &&
      s.regs[3] === rSnap.regs[3]
    ) {
      verifiedMachines++;
    }
  }
  const exact = verifiedMachines === chosenM;
  const totalJunctions = chosenM * cycles * TOTAL_JUNCTIONS_PER_MACHINE;
  const jps = Math.round(totalJunctions / (elapsedMs / 1000));
  const cps = Math.round((cycles / elapsedMs) * 1000);
  const ladder = profile.growthSteps
    .map((s) => `${s.machineCount}${s.accepted ? '' : '!'}`)
    .join(' -> ');

  process.stdout.write(
    [
      `sized to demand: ${chosenM} machines, headroom ${profile.headroomPct}% (${profile.heavyPoint.elapsedMs}ms/${profile.stepBudgetMs}ms budget)`,
      `light point:     ${profile.lightPoint.machineCount} machines @ ${profile.lightPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine (${formatJunctionRateAscii(profile.lightPoint.aggregateJunctionEvalsPerSec)}, verified ${profile.lightPoint.verifiedMachines}/${profile.lightPoint.machineCount})`,
      `heavy point:     ${profile.heavyPoint.machineCount} machines @ ${formatJunctionRateAscii(profile.heavyPoint.aggregateJunctionEvalsPerSec)} (${profile.heavyPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine, verified ${profile.heavyPoint.verifiedMachines}/${profile.heavyPoint.machineCount})`,
      `growth curve:    ${ladder}`,
      `sustained run:   ${chosenM} machines x ${cycles} cycles = ${totalJunctions.toLocaleString('en-US')} junctions in ${elapsedMs.toFixed(2)} ms`,
      `rate:            ${exact ? `${formatJunctionRateAscii(jps)} (${cps.toLocaleString('en-US')} cycles/s/machine)` : 'withheld (verification failed)'}`,
      `verified:        ${verifiedMachines}/${chosenM} machines matched (exact against AQ-8R ISA reference)`,
      '',
    ].join('\n')
  );
  if (!exact) process.exitCode = 1;
}

function runInfo(): void {
  const b = getAq8rJunctionBreakdown();
  const profile = measureDeviceOperatingPoints();
  process.stdout.write(
    [
      'AQ-8R Aquarius Junction Breakdown',
      `  CPU core (Theorem A10):        ${b.cpuTotal.toLocaleString('en-US')}`,
      `    State latches (95 DFFs):     ${b.cpuStateLatches.toLocaleString('en-US')}`,
      `    Instruction decoder:         ${b.cpuDecoder.toLocaleString('en-US')}`,
      `    Register file & mem muxes:   ${b.cpuRegMux.toLocaleString('en-US')}`,
      `    8-bit A10(d) ALU & flags:    ${b.cpuAlu.toLocaleString('en-US')}`,
      `    12-bit PC, branch & stack:   ${b.cpuPcBranch.toLocaleString('en-US')}`,
      `  Monitor ROM (16 x U_11, A13):  ${b.romTotal.toLocaleString('en-US')}`,
      `    Program bias junctions:      ${b.romProgramBiases.toLocaleString('en-US')}`,
      `    4-junction NAND mux trees:   ${b.romMuxTrees.toLocaleString('en-US')}`,
      `  Data RAM (240 B, A10):         ${b.ramTotal.toLocaleString('en-US')}`,
      `    8-to-240 address decoder:    ${b.ramDecoder.toLocaleString('en-US')}`,
      `    1,920 gated SR latches:      ${b.ramLatches.toLocaleString('en-US')}`,
      `    8 x 240:1 read mux trees:    ${b.ramReadMux.toLocaleString('en-US')}`,
      `  Grand total:                   ${b.grandTotal.toLocaleString('en-US')} junctions`,
      '',
      `Elastic array on this device:`,
      `  sized to demand: ${profile.lightPoint.machineCount} machines (light) -> ${profile.heavyPoint.machineCount} machines (heavy), headroom ${profile.headroomPct}%`,
      `  light point:     ${profile.lightPoint.machineCount} machines @ ${profile.lightPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine (${formatJunctionRateAscii(profile.lightPoint.aggregateJunctionEvalsPerSec)}, verified ${profile.lightPoint.verifiedMachines}/${profile.lightPoint.machineCount})`,
      `  heavy point:     ${profile.heavyPoint.machineCount} machines @ ${formatJunctionRateAscii(profile.heavyPoint.aggregateJunctionEvalsPerSec)} (${profile.heavyPoint.perMachineCyclesPerSec.toLocaleString('en-US')} cycles/s/machine, verified ${profile.heavyPoint.verifiedMachines}/${profile.heavyPoint.machineCount})`,
      '',
    ].join('\n')
  );
}

function runReversible(args: string[]): void {
  // Default: 3-bit majority (index v = a0 + 2*a1 + 4*a2), input a = 5 (a0=1, a1=0, a2=1), y = 0.
  let tableStr = '00010111';
  let inputIdx = 5;
  let targetBit: Bit = 0;

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--table' && i + 1 < args.length) {
      tableStr = args[++i].trim();
    } else if (arg === '--input' && i + 1 < args.length) {
      inputIdx = Number(args[++i]);
    } else if (arg === '--target' && i + 1 < args.length) {
      const t = Number(args[++i]);
      if (t !== 0 && t !== 1) throw new Error(`Invalid --target value: "${args[i]}" (expected 0 or 1)`);
      targetBit = t as Bit;
    } else {
      throw new Error(`Unknown option for reversible: "${arg}"`);
    }
  }

  if (!/^[01]+$/.test(tableStr)) {
    throw new Error(`Invalid --table "${tableStr}": expected binary digits 0 and 1`);
  }
  const len = tableStr.length;
  if ((len & (len - 1)) !== 0 || len < 2) {
    throw new Error(`Invalid --table length ${len}: expected 2^n (n >= 1)`);
  }
  const n = Math.round(Math.log2(len));
  if (!Number.isInteger(inputIdx) || inputIdx < 0 || inputIdx >= len) {
    throw new Error(`Invalid --input ${inputIdx}: expected integer in 0..${len - 1}`);
  }

  const program: Bit[] = Array.from(tableStr, (ch) => (ch === '1' ? 1 : 0));
  const inputs: Bit[] = Array.from({ length: n }, (_, k) => ((inputIdx >> k) & 1) as Bit);

  const step1 = computeCopyUncompute(n, inputs, program, targetBit);
  const step2 = computeCopyUncompute(n, inputs, step1.program, step1.target);

  const fmt = (bits: readonly Bit[]) => bits.join('');
  const restoredOk = fmt(step1.program) === fmt(program);
  const involutiveOk = fmt(step2.program) === fmt(program) && step2.target === targetBit;

  process.stdout.write(
    [
      `Aquarius reversible controlled-swap network (n=${n}, ${step1.swapsPerPass} cswaps/pass)`,
      `  program leaves p:        ${fmt(program)}  (ones=${leafOnes(program)})`,
      `  input a (LSB..MSB):      ${inputs.join('')}  (index=${inputIdx}, p(a)=${program[inputIdx]})`,
      `  target y (before):       ${targetBit}`,
      `  1. compute (forward):    ${fmt(step1.forwardWires)}  (root=${step1.root}, ones=${leafOnes(step1.forwardWires)}, ${step1.swapsPerPass} cswaps)`,
      `  2. copy (y xor root):    ${step1.target}`,
      `  3. uncompute (backward): ${fmt(step1.program)}  (restored=${restoredOk}, ones=${leafOnes(step1.program)}, ${step1.swapsPerPass} cswaps)`,
      `  involution check (2x):   p=${fmt(step2.program)} y=${step2.target} (exact=${involutiveOk})`,
      '',
    ].join('\n')
  );
}

function main(): void {
  const argv = process.argv.slice(2);
  const cmd = argv[0];

  if (!cmd) {
    runMonitor(false);
    return;
  }
  if (cmd === '-h' || cmd === '--help' || cmd === 'help') {
    printHelp();
    return;
  }
  if (cmd === '-v' || cmd === '--version' || cmd === 'version') {
    process.stdout.write(`${VERSION}\n`);
    return;
  }
  if (cmd === 'monitor') {
    runMonitor(argv.includes('--verify'));
    return;
  }
  if (cmd === 'fib') {
    runFibCli(argv.slice(1));
    return;
  }
  if (cmd === 'bench') {
    runBenchCli(argv.slice(1));
    return;
  }
  if (cmd === 'run') {
    runProgram(argv.slice(1));
    return;
  }
  if (cmd === 'assemble') {
    runAssemble(argv.slice(1));
    return;
  }
  if (cmd === 'reversible') {
    runReversible(argv.slice(1));
    return;
  }
  if (cmd === 'info') {
    runInfo();
    return;
  }

  throw new Error(`Unknown command: "${cmd}". Run "aquarius --help" for usage.`);
}

try {
  main();
} catch (err) {
  process.stderr.write(`aquarius: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
}
