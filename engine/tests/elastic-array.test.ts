import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import {
  BitSlicedAq8rArray,
  LANES_PER_GROUP,
  measureDeviceOperatingPoints,
  runElasticMonitorWorkload,
  Aq8rRefMachine,
  MONITOR_ROM_WORDS,
} from '../src/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CLI_PATH = path.resolve(__dirname, '../../dist/cli.js');

describe('Elastic demand-driven AQ-8R array & CLI', () => {
  it('measures both light and heavy operating points on this device and verifies every machine', () => {
    const profile = measureDeviceOperatingPoints({ stepBudgetMs: 30, probeCycles: 4 });
    assert.equal(profile.lightPoint.machineCount, LANES_PER_GROUP);
    assert.equal(profile.lightPoint.verified, true);
    assert.equal(profile.lightPoint.verifiedMachines, LANES_PER_GROUP);
    assert.ok(profile.lightPoint.perMachineCyclesPerSec > 0);
    assert.ok(profile.lightPoint.aggregateJunctionEvalsPerSec > 0);

    assert.ok(profile.heavyPoint.machineCount >= LANES_PER_GROUP);
    assert.equal(profile.heavyPoint.verified, true);
    assert.equal(profile.heavyPoint.verifiedMachines, profile.heavyPoint.machineCount);
    assert.ok(profile.heavyPoint.aggregateJunctionEvalsPerSec > 0);
    assert.ok(profile.growthSteps.length >= 1);
  });

  it('picks light machine count (32) for single workload and expands for queued batch, verifying every machine', () => {
    const light = runElasticMonitorWorkload(['fib 8'], { stepBudgetMs: 30 });
    assert.equal(light.mode, 'light');
    assert.equal(light.chosenMachineCount, LANES_PER_GROUP);
    assert.equal(light.exactMatch, true);
    assert.equal(light.matchedCount, light.totalVerified);
    assert.equal(light.items[0]?.output, '0 1 1 2 3 5 8 13');
    assert.equal(light.lightPoint.verified, true);
    assert.equal(light.heavyPoint.verified, true);

    const batchInputs = Array.from({ length: 64 }, (_, i) => (i % 2 === 0 ? '23 + 89' : 'fib 6'));
    const heavy = runElasticMonitorWorkload(batchInputs, { stepBudgetMs: 40 });
    assert.equal(heavy.mode, 'heavy');
    assert.equal(heavy.exactMatch, true);
    assert.equal(heavy.matchedCount, heavy.totalVerified);
    assert.ok(heavy.totalVerified >= 64);
    assert.equal(heavy.items[0]?.output, '112 (0x70)');
    assert.equal(heavy.items[1]?.output, '0 1 1 2 3 5');
  });

  it('matches Aq8rRefMachine bit-for-bit across all 64 bit-sliced lanes', () => {
    const arr = new BitSlicedAq8rArray(64);
    arr.resetSharedRom(MONITOR_ROM_WORDS);
    arr.enqueueRxAll('23 + 89\n');
    arr.stepCycles(60);

    const ref = new Aq8rRefMachine(MONITOR_ROM_WORDS);
    for (const ch of '23 + 89\n') ref.bus.rxQueue.push(ch.charCodeAt(0));
    for (let i = 0; i < 60; i++) ref.step();
    const rSnap = ref.snapshot();

    const snaps = arr.readSnapshots(Array.from({ length: 64 }, (_, i) => i));
    for (let m = 0; m < 64; m++) {
      assert.equal(snaps[m].pc, rSnap.pc);
      assert.deepEqual(snaps[m].regs, rSnap.regs);
      assert.equal(snaps[m].z, rSnap.z);
      assert.equal(snaps[m].c, rSnap.c);
      assert.equal(snaps[m].halt, rSnap.halt);
    }
  });

  it('CLI exposes elastic fib, bench, run --batch, and info showing chosen count, both points, rate, and verification', () => {
    const fibOut = execFileSync(process.execPath, [CLI_PATH, 'fib', '8'], { encoding: 'utf8' });
    assert.ok(fibOut.includes('0 1 1 2 3 5 8 13'));
    assert.ok(fibOut.includes('chosen:'));
    assert.ok(fibOut.includes('light point:'));
    assert.ok(fibOut.includes('heavy point:'));
    assert.ok(fibOut.includes('rate:'));
    assert.ok(fibOut.includes('verified:'));

    const benchOut = execFileSync(process.execPath, [CLI_PATH, 'bench', '8', '--budget', '25'], {
      encoding: 'utf8',
    });
    assert.ok(benchOut.includes('sized to demand:'));
    assert.ok(benchOut.includes('light point:'));
    assert.ok(benchOut.includes('heavy point:'));
    assert.ok(benchOut.includes('verified:'));

    const batchOut = execFileSync(
      process.execPath,
      [CLI_PATH, 'run', '--batch', '23 + 89', 'fib 6'],
      { encoding: 'utf8' }
    );
    assert.ok(batchOut.includes('112'));
    assert.ok(batchOut.includes('0 1 1 2 3 5'));
    assert.ok(batchOut.includes('verified:'));

    const infoOut = execFileSync(process.execPath, [CLI_PATH, 'info'], { encoding: 'utf8' });
    assert.ok(infoOut.includes('180,737 junctions'));
    assert.ok(infoOut.includes('sized to demand:'));
  });
});
