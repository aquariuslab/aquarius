#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { assembleAq8r } from './assembler.js';
import { Aq8rRefMachine, USER_CODE_BASE } from './isa.js';
import { MONITOR_ROM_ASSEMBLED, MONITOR_ROM_WORDS } from './monitorRom.js';
import {
  AQ8R_NETLIST,
  Aq8rJunctionMachine,
  getAq8rJunctionBreakdown,
} from './netlist.js';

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
      '  aquarius run <file.asm> [opts]  Assemble and run an AQ-8R program',
      '  aquarius assemble <file.asm>    Assemble AQ-8R source to 16-bit hex words',
      '  aquarius info                   Print the AQ-8R junction breakdown',
      '  aquarius --help | --version     Show help or version',
      '',
      'Options for run:',
      '  --cycles <n>     Maximum clock cycles (default: 100000)',
      '  --input <text>   Pre-load ASCII bytes into TERM_IN (0xF1)',
      '  --verify         Run lockstep against the ISA reference and audit all A10 junctions',
      '  --regs           Print final registers, flags, and cycle count to stderr',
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

function runInfo(): void {
  const b = getAq8rJunctionBreakdown();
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
  if (cmd === 'run') {
    runProgram(argv.slice(1));
    return;
  }
  if (cmd === 'assemble') {
    runAssemble(argv.slice(1));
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
