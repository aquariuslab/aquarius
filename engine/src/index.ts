export {
  type Bit,
  type Trit,
  DELTA_P,
  THETA_NOR_OPTIMAL,
  THETA_NAND_OPTIMAL,
  junctionPressureA10,
  carryTritA10,
  junctionReadoutA10,
  classifyBiasWindowA10,
  nandGate,
  norGate,
  fourNandXorAndCarryA10,
} from './junction.js';

export {
  type MuxTrace,
  type U2FullState,
  evalProgramJunctionA13,
  evalMuxA13,
  networkJunctionCountA13,
  prepareProgramBiasesA13,
  evalUniversalNetworkA13,
  traceU2A13,
  U2_CANONICAL_PROGRAMS,
} from './program.js';

export {
  type ComputeCopyUncomputeResult,
  cswap,
  cswapOnes,
  leafOnes,
  reversibleSwapCount,
  reversibleNet,
  reversibleNetInverse,
  reversibleNetPermutation,
  computeCopyUncompute,
} from './reversible.js';

export {
  type JunctionKind,
  type JunctionDef,
  type NetlistState,
  type FibonacciMachineSpec,
  type U3JunctionTrace,
  type U3EvaluationResult,
  buildFibonacciMachineSpec,
  FIB_MACHINE_SPEC,
  createFibonacciState,
  settleNetlistPhase,
  tickFibonacciMachine,
  readFibonacciRegisters,
  verifyAllJunctionsA10,
  U3_CANONICAL_PROGRAMS,
  evaluateU3JunctionLevel,
} from './fibonacci.js';

export {
  OP,
  BR_COND,
  MISC_SUB,
  MMIO,
  USER_CODE_BASE,
  USER_CODE_WORDS,
  ROM_WORDS,
  RAM_BYTES,
  encodeR,
  encodeJ,
  encodeBr,
  encodeMisc,
  type Aq8rSnapshot,
  type Aq8rIoBus,
  createIoBus,
  fetchInstruction,
  readDataByte,
  writeDataByte,
  Aq8rRefMachine,
} from './isa.js';

export {
  type AssembleResult,
  assembleAq8r,
  disassembleAq8r,
} from './assembler.js';

export {
  ROM_ADDR_BITS,
  ROM_DATA_BITS,
  ROM_PROG_JUNCTIONS_PER_BIT,
  ROM_MUXES_PER_BIT,
  ROM_MUX_JUNCTIONS_PER_BIT,
  ROM_JUNCTIONS_PER_BIT,
  ROM_TOTAL_PROG_JUNCTIONS,
  ROM_TOTAL_MUX_JUNCTIONS,
  ROM_TOTAL_JUNCTIONS,
  RAM_DECODER_JUNCTIONS,
  RAM_LATCH_BITS,
  RAM_LATCH_JUNCTIONS,
  RAM_READ_MUX_JUNCTIONS_PER_BIT,
  RAM_READ_MUX_JUNCTIONS,
  RAM_TOTAL_JUNCTIONS,
  AquariusRomU11,
  AquariusRamJunctions,
} from './junctionMemory.js';

export {
  EXT,
  type LatchDef,
  type Aq8rNetlist,
  type Aq8rJunctionBreakdown,
  buildAq8rNetlist,
  AQ8R_NETLIST,
  getAq8rJunctionBreakdown,
  Aq8rJunctionMachine,
} from './netlist.js';

export {
  MONITOR_ROM_SOURCE,
  MONITOR_ROM_ASSEMBLED,
  MONITOR_ROM_WORDS,
} from './monitorRom.js';

export {
  LANES_PER_GROUP,
  TOTAL_JUNCTIONS_PER_MACHINE,
  type ArrayMachineSnapshot,
  type OperatingPointMeasurement,
  type ElasticDeviceProfile,
  type ElasticBatchResult,
  BitSlicedAq8rArray,
  measureDeviceOperatingPoints,
  runElasticMonitorWorkload,
  formatJunctionRateAscii,
} from './elasticArray.js';
