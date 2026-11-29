import {
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  assembleAq8r,
  carryTritA10,
  evalUniversalNetworkA13,
  junctionPressureA10,
  junctionReadoutA10,
  networkJunctionCountA13,
  prepareProgramBiasesA13,
  Aq8rJunctionMachine,
} from 'aquarius';

// 1. One Theorem A10 three-water junction
const a = 1;
const b = 0;
console.log('junction:', {
  trit: carryTritA10(a, b),
  pressure: junctionPressureA10(a, b),
  nor: junctionReadoutA10(a, b, THETA_NOR_OPTIMAL),
  nand: junctionReadoutA10(a, b, THETA_NAND_OPTIMAL),
});

// 2. One Theorem A13 universal program network U_3 computing 3-bit majority
const majorityTable = [0, 0, 0, 1, 0, 1, 1, 1];
const biases = prepareProgramBiasesA13(majorityTable);
const out = evalUniversalNetworkA13(3, biases, [1, 0, 1]);
console.log('U_3 majority(1,0,1):', out, 'junctions:', networkJunctionCountA13(3));

// 3. One AQ-8R program executed across all 180,737 junctions
const { words } = assembleAq8r(`
  LDI R0, 23
  LDI R1, 89
  ADD R0, R1
  ST  R0, [0x10]
  HALT
`);
const cpu = new Aq8rJunctionMachine(words);
while (!cpu.snapshot().halt) {
  cpu.stepCycle();
}
const snap = cpu.snapshot();
const audit = cpu.verifyAllJunctionsA10();
console.log('AQ-8R:', {
  cycles: snap.cycles,
  r0: snap.regs[0],
  ram0x10: snap.ram[0x10],
  a10AuditPassed: audit.passed,
});
