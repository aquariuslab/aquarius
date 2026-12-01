/**
 * Aquarius Constructive Integration — R06 Elastic Single Machine & Multi-Engine Scheduler
 * (`runtime/src/scheduler.ts` candidate, staged in `lanes/elastic/scheduler.ts`)
 *
 * DROP-IN IMPORT GUIDE FOR `runtime/src/scheduler.ts`:
 *   When promoting this file from `lanes/elastic/scheduler.ts` into
 *   `worktrees/aquarius-engine/aquarius/engine/runtime/src/scheduler.ts`,
 *   replace the 5 `../../worktrees/aquarius-engine/aquarius/engine/runtime/...`
 *   import specifiers below with:
 *     - `./reference.ts`
 *     - `./memory.ts`
 *     - `./rv32.ts`
 *     - `./contract.ts`
 *     - `../kernels/ts/geometry_runtime.mjs`
 *   `resolveDefaultRuntimeDir()` already auto-detects both placements.
 *
 * Implements BUILD.md §2, §3 R06, and §4:
 *   1. Intra-Machine DAG & Level-Group Analyzer (`analyzeRv32DagSchedule`):
 *      Analyzes `LoadedRv32Ir` (`comb_fetch` 148, `comb_pre` 271, `comb_post` 84 = 503
 *      combinational barriers/cycle, max level width 1,445), detects A0 Boolean
 *      contraction pairs (double-inverters, shared-fanout cones, 2-level fused 4-LUTs),
 *      computes dependency critical path vs fused dispatch group count, and verifies
 *      M1 composable Gray-stride contraction speedup on compatible subgraphs.
 *   2. Elastic Guest Memory Policy (`ElasticGuestMemoryController`):
 *      Distinguishes guest physical RAM capacity (16 MiB -> 32 MiB -> 64 MiB via
 *      `growGuestRam`) from host/GPU resident bytes and Theorem A13 logical junction
 *      counts (`671,088,512` at 16 MiB). Tracks demand-committed 4 KiB pages, dirty
 *      pages, particle counts (`Pass H` 1 particle/word @ 57.585 b/p vs `Pass D` 2
 *      particles/word @ 16 b/p), `/proc/meminfo` `MemTotal`/`MemAvailable` parsing,
 *      and zero wrap/alias verification across grow boundaries.
 *   3. Elastic Multi-Engine Pool (`ElasticEngineScheduler`):
 *      Adapts `deviceLimits.ts` and `aqArrayManager.ts` sizing, headroom %, watchdog,
 *      cancellation, and device-loss recovery. Scales `1 -> 2 -> 4 -> 8` independent
 *      engines (`ParticleRv32Machine` and optional `BitSlicedAq8rArray`) under demand
 *      while keeping one authoritative primary machine state bit-for-bit intact across
 *      scale-up and `shrinkToIdle()`.
 *   4. Benchmark & Saturation Measurement (`measureElasticScaling`):
 *      Measures single-machine latency + DAG critical path vs `1, 2, 4, 8` independent
 *      engine aggregate throughput, recording saturation point, headroom %, resident
 *      host bytes, and bottleneck classification.
 */
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import os from "node:os";
import { dirname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";
import v8 from "node:v8";
import { Worker } from "node:worker_threads";

// --- Relative imports (lanes/elastic -> staged runtime/src; see header for runtime/src drop-in) ---
import {
  RV32_RAM_BASE,
  computeCanonicalStateSha256,
  loadCanonicalIrFromDir,
  type AdvanceResult,
  type IrPhaseLevels,
  type LoadedRv32Ir,
  type RuntimeBudget,
  type Rv32ArchState,
} from "./reference.ts";
import {
  ParticleMemory,
  type ErasureMode,
  type ParticleMemoryStats,
  type ParticleWordCodec,
} from "./memory.ts";
import { ParticleRv32Machine } from "./rv32.ts";
import {
  compileContractedRv32Schedule,
  type Rv32ScheduleMode,
} from "./composedSchedule.ts";
import {
  AQUARIUS_RUNTIME_CONTRACT_VERSION,
  runtime,
  type RuntimeBackendName,
  type RuntimeDeviceSpec,
} from "./contract.ts";
import {
  createGrayStrideTransform,
  createPassDWordCodec,
  createPassHWordCodec,
  loadFixturesFromDir,
} from "../kernels/ts/geometry_runtime.mjs";
import {
  AdaptiveTelemetryTracker,
  JobCancelledError,
  JobQueueBackpressureError,
  RuntimeJobQueue,
  computeDensityAccounting,
  selectThroughputOptimumFromSamples,
  selectWorkloadOperatingPlan,
  type CodecFamilyChoice,
  type DensityAccountingSummary,
  type EvaluatedOperatingCandidate,
  type JobPriority,
  type QueuedJobState,
  type RecordedWorkloadObservation,
  type RuntimeJobQueueStats,
  type RuntimeQueueExecutionOutcome,
  type RuntimeQueueJobRecord,
  type RuntimeQueueJobSpec,
  type ScheduleChoice,
  type SelectWorkloadOperatingPlanOptions,
  type ThroughputOptimumDecision,
  type ThroughputScalingSample,
  type WorkloadKind,
  type WorkloadObjectiveCategory,
  type WorkloadOperatingPlan,
} from "./browser/runtimePerformanceCore.ts";

export {
  AdaptiveTelemetryTracker,
  JobCancelledError,
  JobQueueBackpressureError,
  RuntimeJobQueue,
  computeDensityAccounting,
  selectThroughputOptimumFromSamples,
  selectWorkloadOperatingPlan,
  type CodecFamilyChoice,
  type DensityAccountingSummary,
  type EvaluatedOperatingCandidate,
  type JobPriority,
  type QueuedJobState,
  type RecordedWorkloadObservation,
  type RuntimeJobQueueStats,
  type RuntimeQueueExecutionOutcome,
  type RuntimeQueueJobRecord,
  type RuntimeQueueJobSpec,
  type ScheduleChoice,
  type SelectWorkloadOperatingPlanOptions,
  type ThroughputOptimumDecision,
  type ThroughputScalingSample,
  type WorkloadKind,
  type WorkloadObjectiveCategory,
  type WorkloadOperatingPlan,
};

const MIB = 1024 * 1024;

export const WATCHDOG_FRAME_MS = 100;
export const WATCHDOG_CONSECUTIVE_FRAMES = 3;
export const DEFAULT_GPU_DISPATCH_BUDGET_MS = 8;
export const DEFAULT_CPU_SLICE_BUDGET_MS = 12;

export function resolveDefaultRuntimeDir(): string {
  const here = dirname(fileURLToPath(import.meta.url));
  const parentRuntime = join(here, "..");
  if (existsSync(join(parentRuntime, "fixtures", "rv32-ir", "manifest.json"))) {
    return parentRuntime;
  }
  const stagedRuntime = join(
    here,
    "..",
    "..",
    "worktrees",
    "aquarius-engine",
    "aquarius",
    "engine",
    "runtime"
  );
  if (existsSync(join(stagedRuntime, "fixtures", "rv32-ir", "manifest.json"))) {
    return stagedRuntime;
  }
  return parentRuntime;
}

function resolveRuntimeSrcDir(runtimeDir: string): string {
  return join(runtimeDir, "src");
}

function resolveEngineDistDir(runtimeDir: string): string {
  return join(runtimeDir, "..", "dist");
}

// ============================================================================
// 1. Intra-Machine DAG & Level-Group Analyzer (`analyzeRv32DagSchedule`)
// ============================================================================

export interface DagScheduleOptions {
  /** Number of consecutive combinational levels fused into one barrier-free dispatch group (default: 2). */
  fusionWindow?: number;
  /** Intra-machine SIMD/GPU workgroup width in gate lanes (default: 256). */
  workgroupWidth?: number;
  /** Maximum unique leaf inputs allowed for 2-level LUT cone fusion (default: 4). */
  maxFusedLutInputs?: number;
  /** M1 composable Gray-stride test strides (default: [1, 1001, 1000001]). */
  m1Strides?: readonly number[];
}

export interface Rv32PhaseDagStats {
  phase: "comb_fetch" | "comb_pre" | "comb_post";
  numGates: number;
  numLevels: number;
  maxLevelWidth: number;
  avgLevelWidth: number;
  localCriticalPathDepth: number;
  cumulativeCriticalPathDepth: number;
  workgroupDispatches: number;
  inverterGates: number;
  doubleInverterPairs: number;
  singleFanoutDoubleInverters: number;
  a0EliminableGates: number;
  sharedFanoutWires: number;
  maxWireFanout: number;
  twoLevelFusedLutPairs: number;
  a0ContractedCriticalPathDepth: number;
  fusedDispatchGroups: number;
  barrierReductionRatio: number;
}

export interface M1ContractionCase {
  logicalStride: number;
  physicalStride: number;
  nBits: number;
  logicalStepsCollapsed: number;
  physicalSweeps: number;
  barrierSpeedup: number;
  verifiedSamples: number;
  errors: number;
}

export interface Rv32DagScheduleAnalysis {
  schema: "aquarius.rv32-dag-schedule.v1";
  workgroupWidth: number;
  fusionWindow: number;
  phases: {
    comb_fetch: Rv32PhaseDagStats;
    comb_pre: Rv32PhaseDagStats;
    comb_post: Rv32PhaseDagStats;
  };
  totals: {
    combinationalGates: number;
    coreLatches: number;
    coreTotalJunctions: number;
    levelBarriersPerCycle: number;
    overallMaxLevelWidth: number;
    manifestDagDepth: number;
    endToEndCriticalPathDepth: number;
    workgroupDispatchesPerCycle: number;
    inverterGates: number;
    doubleInverterPairs: number;
    singleFanoutDoubleInverters: number;
    a0EliminableGates: number;
    sharedFanoutWires: number;
    twoLevelFusedLutPairs: number;
    a0ContractedLevelBarriers: number;
    fusedDispatchGroupsPerCycle: number;
    barrierReductionFactor: number;
    a0GateReductionPct: number;
  };
  m1Contraction: {
    cases: M1ContractionCase[];
    maxBarrierSpeedup: number;
    allVerifiedZeroErrors: boolean;
  };
  singleBootLaw: {
    independentEngineSpeedupOnSingleBoot: 1;
    bottleneck: string;
    intraMachineParallelismCeiling: number;
  };
  executableA0Schedule: {
    lut3OpsPerCycle: number;
    contractedLevelsPerCycle: number;
    packedLatchWords: number;
    barrierReductionVs503: number;
    gateToLut3ReductionFactor: number;
    compileMs: number;
    scheduleTableBytes: number;
  };
}

function analyzePhase(
  phase: "comb_fetch" | "comb_pre" | "comb_post",
  gates: Uint16Array,
  phaseLevels: IrPhaseLevels,
  cumDepth: Int32Array,
  cumA0Depth: Int32Array,
  totalSignals: number,
  opts: Required<Pick<DagScheduleOptions, "fusionWindow" | "workgroupWidth" | "maxFusedLutInputs">>
): Rv32PhaseDagStats {
  const numGates = phaseLevels.num_gates;
  const numLevels = phaseLevels.num_levels;
  const maxLevelWidth = phaseLevels.max_level_width;
  const levels = phaseLevels.levels;

  // Map each gate dst wire -> [a, b, levelIdx] within this phase and track wire fanout
  const gateSrcA = new Int32Array(totalSignals).fill(-1);
  const gateSrcB = new Int32Array(totalSignals).fill(-1);
  const gateLevel = new Int32Array(totalSignals).fill(-1);
  const fanout = new Uint32Array(totalSignals);

  let inverterGates = 0;
  let workgroupDispatches = 0;

  for (let lv = 0; lv < numLevels; lv++) {
    const [off, count] = levels[lv];
    workgroupDispatches += Math.ceil(count / opts.workgroupWidth);
    const start = off * 3;
    const end = start + count * 3;
    for (let i = start; i < end; i += 3) {
      const dst = gates[i];
      const a = gates[i + 1];
      const b = gates[i + 2];
      gateSrcA[dst] = a;
      gateSrcB[dst] = b;
      gateLevel[dst] = lv;
      if (a === b) {
        inverterGates++;
        fanout[a]++;
      } else {
        fanout[a]++;
        fanout[b]++;
      }
    }
  }

  let sharedFanoutWires = 0;
  let maxWireFanout = 0;
  for (let w = 0; w < totalSignals; w++) {
    const f = fanout[w];
    if (f >= 2) sharedFanoutWires++;
    if (f > maxWireFanout) maxWireFanout = f;
  }

  // Track phase-local DAG depth, cumulative DAG depth, double-inverter A0 pairs,
  // and 2-level fused LUT pairs (unique leaf inputs <= maxFusedLutInputs).
  const localDepth = new Int32Array(totalSignals);
  const doubleInvElim = new Uint8Array(totalSignals);
  let doubleInverterPairs = 0;
  let singleFanoutDoubleInverters = 0;
  let twoLevelFusedLutPairs = 0;
  let maxLocalDepth = 0;
  let maxCumDepth = 0;
  let maxA0Depth = 0;

  for (let lv = 0; lv < numLevels; lv++) {
    const [off, count] = levels[lv];
    const start = off * 3;
    const end = start + count * 3;
    for (let i = start; i < end; i += 3) {
      const dst = gates[i];
      const a = gates[i + 1];
      const b = gates[i + 2];

      const ld = 1 + Math.max(localDepth[a], localDepth[b]);
      localDepth[dst] = ld;
      if (ld > maxLocalDepth) maxLocalDepth = ld;

      const cd = 1 + Math.max(cumDepth[a], cumDepth[b]);
      cumDepth[dst] = cd;
      if (cd > maxCumDepth) maxCumDepth = cd;

      // Double-inverter detection: dst = NAND(w, w) where w = NAND(x, x)
      let isEliminatedDoubleInv = false;
      if (a === b && gateSrcA[a] >= 0 && gateSrcA[a] === gateSrcB[a]) {
        doubleInverterPairs++;
        if (fanout[a] === 1) {
          singleFanoutDoubleInverters++;
          doubleInvElim[a] = 1;
          doubleInvElim[dst] = 1;
          isEliminatedDoubleInv = true;
          const x = gateSrcA[a];
          cumA0Depth[dst] = cumA0Depth[x];
        }
      }

      if (!isEliminatedDoubleInv) {
        // An inverter that feeds a single-fanout double-inverter still retains logical depth 0 once paired,
        // otherwise standard gate cost = 1 level.
        const da = cumA0Depth[a];
        const db = cumA0Depth[b];
        const ad = 1 + Math.max(da, db);
        cumA0Depth[dst] = ad;
        if (ad > maxA0Depth) maxA0Depth = ad;
      }

      // 2-level fused LUT cone check: consumer uses >=1 producer from level lv - 1,
      // and combined leaf inputs fit within maxFusedLutInputs (<= 4-LUT).
      if (lv > 0 && (gateLevel[a] === lv - 1 || gateLevel[b] === lv - 1)) {
        const leaves = new Set<number>();
        if (gateLevel[a] === lv - 1) {
          leaves.add(gateSrcA[a]);
          leaves.add(gateSrcB[a]);
        } else {
          leaves.add(a);
        }
        if (gateLevel[b] === lv - 1) {
          leaves.add(gateSrcA[b]);
          leaves.add(gateSrcB[b]);
        } else {
          leaves.add(b);
        }
        if (leaves.size <= opts.maxFusedLutInputs) {
          twoLevelFusedLutPairs++;
        }
      }
    }
  }

  const a0EliminableGates = singleFanoutDoubleInverters * 2;
  // Local A0 contracted barrier count within this phase (bounded from below by local depth minus contracted pairs)
  // Compute phase-local A0 depth directly by counting non-eliminated critical path steps
  const localA0 = new Int32Array(totalSignals);
  let localA0Max = 0;
  for (let lv = 0; lv < numLevels; lv++) {
    const [off, count] = levels[lv];
    const start = off * 3;
    const end = start + count * 3;
    for (let i = start; i < end; i += 3) {
      const dst = gates[i];
      const a = gates[i + 1];
      const b = gates[i + 2];
      if (a === b && gateSrcA[a] >= 0 && gateSrcA[a] === gateSrcB[a] && fanout[a] === 1) {
        localA0[dst] = localA0[gateSrcA[a]];
      } else {
        const d = 1 + Math.max(localA0[a], localA0[b]);
        localA0[dst] = d;
        if (d > localA0Max) localA0Max = d;
      }
    }
  }

  const fusedDispatchGroups = Math.max(1, Math.ceil(localA0Max / opts.fusionWindow));
  const barrierReductionRatio = Number((numLevels / fusedDispatchGroups).toFixed(3));

  return {
    phase,
    numGates,
    numLevels,
    maxLevelWidth,
    avgLevelWidth: Number((numGates / Math.max(1, numLevels)).toFixed(2)),
    localCriticalPathDepth: maxLocalDepth,
    cumulativeCriticalPathDepth: maxCumDepth,
    workgroupDispatches,
    inverterGates,
    doubleInverterPairs,
    singleFanoutDoubleInverters,
    a0EliminableGates,
    sharedFanoutWires,
    maxWireFanout,
    twoLevelFusedLutPairs,
    a0ContractedCriticalPathDepth: localA0Max,
    fusedDispatchGroups,
    barrierReductionRatio,
  };
}

/**
 * Analyze the canonical RV32IMA gate DAG (`levels.json` + `gates_*.bin`), identify
 * Theorem A0 Boolean contractions & 2-level fused LUT dispatch groups, and verify
 * M1 composable Gray-stride single-sweep bijection contraction.
 */
export function analyzeRv32DagSchedule(
  ir: LoadedRv32Ir,
  opts: DagScheduleOptions = {}
): Rv32DagScheduleAnalysis {
  const fusionWindow = Math.max(1, opts.fusionWindow ?? 2);
  const workgroupWidth = Math.max(1, opts.workgroupWidth ?? 256);
  const maxFusedLutInputs = Math.max(2, opts.maxFusedLutInputs ?? 4);
  const m1Strides = opts.m1Strides ?? [1, 1001, 1000001];

  const totalSignals = ir.manifest.counts.total_signals;
  const cumDepth = new Int32Array(totalSignals);
  const cumA0Depth = new Int32Array(totalSignals);

  const fetchStats = analyzePhase(
    "comb_fetch",
    ir.gatesFetch,
    ir.levels.comb_fetch,
    cumDepth,
    cumA0Depth,
    totalSignals,
    { fusionWindow, workgroupWidth, maxFusedLutInputs }
  );
  const preStats = analyzePhase(
    "comb_pre",
    ir.gatesPre,
    ir.levels.comb_pre,
    cumDepth,
    cumA0Depth,
    totalSignals,
    { fusionWindow, workgroupWidth, maxFusedLutInputs }
  );
  const postStats = analyzePhase(
    "comb_post",
    ir.gatesPost,
    ir.levels.comb_post,
    cumDepth,
    cumA0Depth,
    totalSignals,
    { fusionWindow, workgroupWidth, maxFusedLutInputs }
  );

  const phases = [fetchStats, preStats, postStats];
  const combinationalGates = phases.reduce((acc, p) => acc + p.numGates, 0);
  const levelBarriersPerCycle = phases.reduce((acc, p) => acc + p.numLevels, 0);
  const overallMaxLevelWidth = Math.max(...phases.map((p) => p.maxLevelWidth));
  const workgroupDispatchesPerCycle = phases.reduce((acc, p) => acc + p.workgroupDispatches, 0);
  const inverterGates = phases.reduce((acc, p) => acc + p.inverterGates, 0);
  const doubleInverterPairs = phases.reduce((acc, p) => acc + p.doubleInverterPairs, 0);
  const singleFanoutDoubleInverters = phases.reduce(
    (acc, p) => acc + p.singleFanoutDoubleInverters,
    0
  );
  const a0EliminableGates = phases.reduce((acc, p) => acc + p.a0EliminableGates, 0);
  const sharedFanoutWires = phases.reduce((acc, p) => acc + p.sharedFanoutWires, 0);
  const twoLevelFusedLutPairs = phases.reduce((acc, p) => acc + p.twoLevelFusedLutPairs, 0);
  const a0ContractedLevelBarriers = phases.reduce(
    (acc, p) => acc + p.a0ContractedCriticalPathDepth,
    0
  );
  const fusedDispatchGroupsPerCycle = phases.reduce((acc, p) => acc + p.fusedDispatchGroups, 0);

  // Verify M1 composable Gray-stride contraction on compatible Z/2^20 subgraphs
  const sampleInputs = [0, 1, 7, 42, 255, 1337, 65535, 524288, 1048575];
  const m1Cases: M1ContractionCase[] = [];
  for (const stride of m1Strides) {
    const xform = createGrayStrideTransform(stride, 20, 7);
    let errors = 0;
    for (const x of sampleInputs) {
      const y = xform.composeSingleSweep(x);
      const back = xform.invert(y);
      if (back !== (x >>> 0)) errors++;
    }
    m1Cases.push({
      logicalStride: stride,
      physicalStride: 7,
      nBits: 20,
      logicalStepsCollapsed: stride,
      physicalSweeps: 1,
      barrierSpeedup: stride,
      verifiedSamples: sampleInputs.length,
      errors,
    });
  }

  return {
    schema: "aquarius.rv32-dag-schedule.v1",
    workgroupWidth,
    fusionWindow,
    phases: {
      comb_fetch: fetchStats,
      comb_pre: preStats,
      comb_post: postStats,
    },
    totals: {
      combinationalGates,
      coreLatches: ir.manifest.counts.total_latches,
      coreTotalJunctions: ir.manifest.counts.total_core_junctions,
      levelBarriersPerCycle,
      overallMaxLevelWidth,
      manifestDagDepth: ir.manifest.counts.dag_depth,
      endToEndCriticalPathDepth: postStats.cumulativeCriticalPathDepth,
      workgroupDispatchesPerCycle,
      inverterGates,
      doubleInverterPairs,
      singleFanoutDoubleInverters,
      a0EliminableGates,
      sharedFanoutWires,
      twoLevelFusedLutPairs,
      a0ContractedLevelBarriers,
      fusedDispatchGroupsPerCycle,
      barrierReductionFactor: Number(
        (levelBarriersPerCycle / Math.max(1, fusedDispatchGroupsPerCycle)).toFixed(3)
      ),
      a0GateReductionPct: Number(
        ((a0EliminableGates / Math.max(1, combinationalGates)) * 100).toFixed(2)
      ),
    },
    m1Contraction: {
      cases: m1Cases,
      maxBarrierSpeedup: Math.max(...m1Cases.map((c) => c.barrierSpeedup)),
      allVerifiedZeroErrors: m1Cases.every((c) => c.errors === 0),
    },
    singleBootLaw: {
      independentEngineSpeedupOnSingleBoot: 1,
      bottleneck:
        "Single-boot T_reset_to_prompt is bounded below by the sequential RV32 instruction stream and combinational DAG critical path + barrier synchronization",
      intraMachineParallelismCeiling: overallMaxLevelWidth,
    },
    executableA0Schedule: (() => {
      const compiled = compileContractedRv32Schedule(ir);
      return {
        lut3OpsPerCycle: compiled.totals.contractedLut3Count,
        contractedLevelsPerCycle: compiled.totals.contractedLevelBarriersPerCycle,
        packedLatchWords: compiled.latches.wordCount32,
        barrierReductionVs503: compiled.totals.barrierReductionRatio,
        gateToLut3ReductionFactor: compiled.totals.gateToLutCompressionRatio,
        compileMs: compiled.setupCompileMs,
        scheduleTableBytes: compiled.scheduleTableBytes,
      };
    })(),
  };
}

// ============================================================================
// 2. Elastic Guest Memory Policy (`ElasticGuestMemoryController`)
// ============================================================================

export interface ParsedProcMeminfo {
  memTotalKb: number | null;
  memFreeKb: number | null;
  memAvailableKb: number | null;
  buffersKb: number | null;
  cachedKb: number | null;
  memTotalBytes: number | null;
  memAvailableBytes: number | null;
}

export function parseProcMeminfo(text: string): ParsedProcMeminfo {
  const grab = (key: string): number | null => {
    const m = new RegExp(`^${key}:\\s+(\\d+)\\s+kB`, "im").exec(text);
    return m ? Number(m[1]) : null;
  };
  const memTotalKb = grab("MemTotal");
  const memFreeKb = grab("MemFree");
  const memAvailableKb = grab("MemAvailable") ?? memFreeKb;
  const buffersKb = grab("Buffers");
  const cachedKb = grab("Cached");
  return {
    memTotalKb,
    memFreeKb,
    memAvailableKb,
    buffersKb,
    cachedKb,
    memTotalBytes: memTotalKb !== null ? memTotalKb * 1024 : null,
    memAvailableBytes: memAvailableKb !== null ? memAvailableKb * 1024 : null,
  };
}

export interface HostMemoryBudget {
  totalHostBytes: number;
  freeHostBytes: number;
  v8HeapLimitBytes: number;
  v8HeapUsedBytes: number;
  safeResidentBudgetBytes: number;
  hostHeadroomPct: number;
}

export function probeHostMemoryBudget(gpuMaxBufferBytes?: number): HostMemoryBudget {
  const totalHostBytes = os.totalmem();
  const freeHostBytes = os.freemem();
  const heap = v8.getHeapStatistics();
  const heapAvail = Math.max(32 * MIB, heap.heap_size_limit - heap.used_heap_size);
  const hostCap = Math.max(64 * MIB, freeHostBytes * 0.75);
  const gpuCap =
    gpuMaxBufferBytes !== undefined && Number.isFinite(gpuMaxBufferBytes) && gpuMaxBufferBytes > 0
      ? gpuMaxBufferBytes * 0.85
      : Number.POSITIVE_INFINITY;
  const safeResidentBudgetBytes = Math.floor(Math.min(hostCap, heapAvail * 0.8, gpuCap));
  const hostHeadroomPct = Math.max(
    0,
    Math.min(100, Math.round((freeHostBytes / Math.max(1, totalHostBytes)) * 100))
  );
  return {
    totalHostBytes,
    freeHostBytes,
    v8HeapLimitBytes: heap.heap_size_limit,
    v8HeapUsedBytes: heap.used_heap_size,
    safeResidentBudgetBytes,
    hostHeadroomPct,
  };
}

export interface ElasticMemoryPolicySnapshot {
  guestPhysicalRamBytes: number;
  guestPhysicalRamMiB: number;
  guestAddrBits: number;
  maxGuestRamBytes: number;
  pageWords: number;
  pageBytes: number;
  allocatedPages: number;
  dirtyPages: number;
  committedGuestBytes: number;
  uncommittedGuestBytes: number;
  guestMeminfo: ParsedProcMeminfo;
  codecFamily: string;
  actualMode: string;
  particlesPerWord32: number;
  bitsPerParticle: number;
  usableIntegerBitsPerParticle: number;
  ramAllocatedParticles: number;
  coreAllocatedParticles: number;
  totalAllocatedParticles: number;
  logicalEncodedBits: number;
  /** Logical Theorem A13 MUX-tree junction count — strictly distinct from physical host bytes. */
  logicalRamJunctions: bigint;
  evalsPerWordRead: bigint;
  measuredResidentHostBytes: number;
  measuredGpuBufferBytes: number;
  sharedTableBytes: number;
  hostMemory: HostMemoryBudget;
  erasureMode: ErasureMode;
  retainedAncillaBits: bigint;
  discardedBits: bigint;
  growHistory: Array<{
    fromBytes: number;
    toBytes: number;
    addrBits: number;
    preservedLowerSha256: boolean;
    noWrapAliasVerified: boolean;
  }>;
}

export interface MemoryGrowVerification {
  oldBytes: number;
  newBytes: number;
  addrBits: number;
  preservedArchState: boolean;
  preservedLowerRamSha256: boolean;
  lowerPrefixSha256Before: string;
  lowerPrefixSha256After: string;
  noWrapAliasVerified: boolean;
  highRegionProbeAddr: number;
  lowRegionProbeAddr: number;
}

export interface ElasticGuestMemoryOptions {
  maxGuestRamBytes?: number;
  coreLatchWords32?: number;
  gpuBufferBytes?: number;
  gpuMaxBufferBytes?: number;
}

function hashRamPrefix(words: Uint32Array, prefixBytes: number): string {
  const byteLen = Math.min(prefixBytes, words.byteLength);
  return createHash("sha256")
    .update(new Uint8Array(words.buffer, words.byteOffset, byteLen))
    .digest("hex");
}

function archStatesEqual(a: Rv32ArchState, b: Rv32ArchState): boolean {
  if (
    a.pc !== b.pc ||
    a.priv !== b.priv ||
    a.wfi !== b.wfi ||
    a.mstatus !== b.mstatus ||
    a.mie !== b.mie ||
    a.mtvec !== b.mtvec ||
    a.mcounteren !== b.mcounteren ||
    a.mcountinhibit !== b.mcountinhibit ||
    a.mscratch !== b.mscratch ||
    a.mepc !== b.mepc ||
    a.mcause !== b.mcause ||
    a.mtval !== b.mtval ||
    a.mcycle !== b.mcycle ||
    a.minstret !== b.minstret ||
    a.mtime !== b.mtime ||
    a.mtimecmp !== b.mtimecmp ||
    a.msip !== b.msip ||
    a.lr_valid !== b.lr_valid ||
    a.lr_addr !== b.lr_addr
  ) {
    return false;
  }
  for (let i = 0; i < 32; i++) {
    if (a.x[i] !== b.x[i]) return false;
  }
  return true;
}

/**
 * Elastic Guest Memory Policy controller wrapping a `ParticleMemory` (or live
 * `ParticleRv32Machine`). Separates guest physical RAM capacity (16 -> 32 -> 64 MiB),
 * demand-committed 4 KiB pages, particle counts, physical host/GPU resident bytes,
 * `/proc/meminfo` reports, and Theorem A13 logical junction counts.
 */
export class ElasticGuestMemoryController {
  readonly mem: ParticleMemory;
  readonly machine: ParticleRv32Machine | null;
  readonly maxGuestRamBytes: number;
  readonly coreLatchWords32: number;

  private gpuBufferBytes: number;
  private gpuMaxBufferBytes: number | undefined;
  private lastMeminfo: ParsedProcMeminfo = {
    memTotalKb: null,
    memFreeKb: null,
    memAvailableKb: null,
    buffersKb: null,
    cachedKb: null,
    memTotalBytes: null,
    memAvailableBytes: null,
  };
  private growHistory: ElasticMemoryPolicySnapshot["growHistory"] = [];

  constructor(
    target: ParticleMemory | ParticleRv32Machine,
    opts: ElasticGuestMemoryOptions = {}
  ) {
    if (target instanceof ParticleRv32Machine) {
      this.machine = target;
      this.mem = target.mem;
      this.coreLatchWords32 =
        opts.coreLatchWords32 ?? Math.ceil(target.ir.manifest.counts.total_latches / 32);
    } else {
      this.machine = null;
      this.mem = target;
      this.coreLatchWords32 = opts.coreLatchWords32 ?? 51;
    }
    this.maxGuestRamBytes = opts.maxGuestRamBytes ?? 1024 * MIB;
    this.gpuBufferBytes = opts.gpuBufferBytes ?? 0;
    this.gpuMaxBufferBytes = opts.gpuMaxBufferBytes;
  }

  ingestProcMeminfo(meminfoText: string): ParsedProcMeminfo {
    this.lastMeminfo = parseProcMeminfo(meminfoText);
    return this.lastMeminfo;
  }

  setGpuBufferBytes(bytes: number): void {
    this.gpuBufferBytes = Math.max(0, bytes);
  }

  /**
   * Grow guest physical RAM (e.g. 16 MiB -> 32 MiB -> 64 MiB) within policy & host limits.
   * When `verifyNoWrapAlias` is true (default), verifies that existing lower-RAM words
   * and architectural state are preserved bit-for-bit and probes an unallocated upper-RAM
   * word against a lower-RAM word (restoring both words afterward in `discard-labeled`
   * mode or via `uncomputeTo` in `reversible-log` mode if scratch probing is requested).
   */
  growGuestRam(
    targetGuestBytes: number,
    opts?: { verifyNoWrapAlias?: boolean; scratchProbeZeroWrap?: boolean }
  ): MemoryGrowVerification {
    if (targetGuestBytes > this.maxGuestRamBytes) {
      throw new Error(
        `Requested guest RAM ${targetGuestBytes} exceeds policy maxGuestRamBytes ${this.maxGuestRamBytes}`
      );
    }
    const hostBudget = probeHostMemoryBudget(this.gpuMaxBufferBytes);
    const statsBefore = this.mem.stats();
    if (statsBefore.measuredResidentHostBytes > hostBudget.safeResidentBudgetBytes) {
      throw new Error(
        `Host resident memory ${statsBefore.measuredResidentHostBytes} exceeds safe budget ${hostBudget.safeResidentBudgetBytes}`
      );
    }

    const oldBytes = this.mem.ramBytes;
    const archBefore = this.machine ? this.machine.snapshot() : null;
    const denseBefore = this.mem.exportDenseWordsReadOnly();
    const prefixBefore = hashRamPrefix(denseBefore, oldBytes);

    const grown = this.mem.growGuestRam(targetGuestBytes);

    const archAfter = this.machine ? this.machine.snapshot() : null;
    const denseAfter = this.mem.exportDenseWordsReadOnly();
    const prefixAfter = hashRamPrefix(denseAfter, oldBytes);
    const preservedArchState =
      archBefore && archAfter ? archStatesEqual(archBefore, archAfter) : true;
    const preservedLowerRamSha256 = prefixBefore === prefixAfter;

    let noWrapAliasVerified = true;
    const lowProbeOfs = 0x100;
    const highProbeOfs =
      grown.newBytes > oldBytes ? oldBytes + 0x1000 : Math.max(0x1000, grown.newBytes - 4096);

    if (opts?.verifyNoWrapAlias !== false && grown.newBytes > oldBytes) {
      // Read-only alias check: upper region addresses map strictly >= oldBytes, never wrapping into < oldBytes
      const highWordRead = this.mem.loadBytes(highProbeOfs, 4);
      const lowWordBefore = this.mem.loadBytes(lowProbeOfs, 4);
      noWrapAliasVerified = highProbeOfs >= oldBytes && highWordRead === 0;

      if (opts?.scratchProbeZeroWrap) {
        // Explicit write-read-restore probe across the old/new address boundary
        const savedLow = lowWordBefore;
        const savedHigh = highWordRead;
        const sentinelLow = 0x13572468;
        const sentinelHigh = 0xdeadbeef;
        this.mem.storeBytes(lowProbeOfs, 4, sentinelLow);
        this.mem.storeBytes(highProbeOfs, 4, sentinelHigh);
        const gotLow = this.mem.loadBytes(lowProbeOfs, 4);
        const gotHigh = this.mem.loadBytes(highProbeOfs, 4);
        noWrapAliasVerified = gotLow === sentinelLow && gotHigh === sentinelHigh;
        // Restore original contents
        this.mem.storeBytes(highProbeOfs, 4, savedHigh);
        this.mem.storeBytes(lowProbeOfs, 4, savedLow);
      }
    }

    this.growHistory.push({
      fromBytes: grown.oldBytes,
      toBytes: grown.newBytes,
      addrBits: grown.addrBits,
      preservedLowerSha256: preservedLowerRamSha256,
      noWrapAliasVerified,
    });

    return {
      oldBytes: grown.oldBytes,
      newBytes: grown.newBytes,
      addrBits: grown.addrBits,
      preservedArchState,
      preservedLowerRamSha256,
      lowerPrefixSha256Before: prefixBefore,
      lowerPrefixSha256After: prefixAfter,
      noWrapAliasVerified,
      highRegionProbeAddr: (RV32_RAM_BASE + highProbeOfs) >>> 0,
      lowRegionProbeAddr: (RV32_RAM_BASE + lowProbeOfs) >>> 0,
    };
  }

  snapshotReport(): ElasticMemoryPolicySnapshot {
    const st: ParticleMemoryStats = this.mem.stats();
    const committedGuestBytes = st.allocatedWords * 4;
    const uncommittedGuestBytes = Math.max(0, st.logicalGuestBytes - committedGuestBytes);
    const coreAllocatedParticles = this.coreLatchWords32 * st.particlesPerWord32;
    const totalAllocatedParticles = coreAllocatedParticles + st.allocatedParticles;
    const hostMemory = probeHostMemoryBudget(this.gpuMaxBufferBytes);

    return {
      guestPhysicalRamBytes: st.logicalGuestBytes,
      guestPhysicalRamMiB: Number((st.logicalGuestBytes / MIB).toFixed(2)),
      guestAddrBits: st.addrBits,
      maxGuestRamBytes: this.maxGuestRamBytes,
      pageWords: st.pageWords,
      pageBytes: st.pageWords * 4,
      allocatedPages: st.allocatedPages,
      dirtyPages: st.dirtyPages,
      committedGuestBytes,
      uncommittedGuestBytes,
      guestMeminfo: { ...this.lastMeminfo },
      codecFamily: st.codecFamily,
      actualMode: st.actualMode,
      particlesPerWord32: st.particlesPerWord32,
      bitsPerParticle: st.bitsPerParticle,
      usableIntegerBitsPerParticle: st.usableIntegerBitsPerParticle,
      ramAllocatedParticles: st.allocatedParticles,
      coreAllocatedParticles,
      totalAllocatedParticles,
      logicalEncodedBits: Math.round(totalAllocatedParticles * st.bitsPerParticle),
      logicalRamJunctions: st.logicalRamJunctions,
      evalsPerWordRead: st.evalsPerWordRead,
      measuredResidentHostBytes: st.measuredResidentHostBytes,
      measuredGpuBufferBytes: this.gpuBufferBytes,
      sharedTableBytes: st.sharedTableBytes,
      hostMemory,
      erasureMode: st.erasureMode,
      retainedAncillaBits: st.retainedAncillaBits,
      discardedBits: st.discardedBits,
      growHistory: [...this.growHistory],
    };
  }
}

// ============================================================================
// 3. Watchdog, Cancellation, Device Limits & Multi-Engine Pool
// ============================================================================

export type WatchdogReason = "slow-frames" | "device-lost";

export class SchedulerCancelledError extends Error {
  readonly cancelled = true;
  constructor(message = "cancelled") {
    super(message);
    this.name = "SchedulerCancelledError";
  }
}

export function isSchedulerCancelledError(err: unknown): boolean {
  return (
    err instanceof SchedulerCancelledError ||
    (typeof err === "object" &&
      err !== null &&
      ((err as { cancelled?: boolean }).cancelled === true ||
        (err as { name?: string }).name === "AbortError"))
  );
}

export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new SchedulerCancelledError();
  }
}

export type SchedulerWatchdogAction =
  | { kind: "ok" }
  | { kind: "step-down"; nextEngineCount: number }
  | { kind: "pause"; reason: WatchdogReason };

/**
 * Watchdog adapted from `deviceLimits.ts` (`ArrayWatchdog`):
 * If frame/chunk duration exceeds `frameBudgetMs` (default 100 ms) for
 * `consecutiveLimit` (default 3) consecutive dispatches, steps active independent
 * engine count down (halving toward 1). If already at 1 engine, pauses cleanly.
 */
export class SchedulerWatchdog {
  readonly frameBudgetMs: number;
  readonly consecutiveLimit: number;
  private consecutiveSlowFrames = 0;

  constructor(opts?: { frameBudgetMs?: number; consecutiveLimit?: number }) {
    this.frameBudgetMs = opts?.frameBudgetMs ?? WATCHDOG_FRAME_MS;
    this.consecutiveLimit = opts?.consecutiveLimit ?? WATCHDOG_CONSECUTIVE_FRAMES;
  }

  get slowFrameStreak(): number {
    return this.consecutiveSlowFrames;
  }

  reset(): void {
    this.consecutiveSlowFrames = 0;
  }

  recordFrameMs(frameMs: number, currentEngineCount: number): SchedulerWatchdogAction {
    if (!Number.isFinite(frameMs) || frameMs <= this.frameBudgetMs) {
      this.consecutiveSlowFrames = 0;
      return { kind: "ok" };
    }
    this.consecutiveSlowFrames++;
    if (this.consecutiveSlowFrames < this.consecutiveLimit) {
      return { kind: "ok" };
    }
    this.consecutiveSlowFrames = 0;
    if (currentEngineCount > 1) {
      const nextEngineCount = Math.max(1, Math.floor(currentEngineCount / 2));
      return { kind: "step-down", nextEngineCount };
    }
    return { kind: "pause", reason: "slow-frames" };
  }
}

export interface ElasticDeviceSignals {
  isPhone?: boolean;
  deviceMemoryGb?: number;
  hardwareConcurrency?: number;
  maxStorageBufferBindingSize?: number;
  maxBufferSize?: number;
  maxComputeWorkgroupsPerDimension?: number;
  isFallbackAdapter?: boolean;
  reducedMotion?: boolean;
  batterySaver?: boolean;
}

export interface ElasticDeviceProfile {
  isPhone: boolean;
  lowEnd: boolean;
  hardwareConcurrency: number;
  deviceMemoryGb: number;
  gpuDispatchBudgetMs: number;
  cpuSliceBudgetMs: number;
  growthFrameBudgetMs: number;
  memoryPressureFraction: number;
  hostEngineLimit: number;
  reason: string;
}

export function computeHeadroomPct(dispatchMs: number, budgetMs: number): number {
  if (!Number.isFinite(dispatchMs) || !Number.isFinite(budgetMs) || budgetMs <= 0) {
    return 0;
  }
  const ratio = 1 - dispatchMs / budgetMs;
  return Math.max(0, Math.min(100, Math.round(ratio * 100)));
}

/**
 * Pure device-limit classifier following `PERFORMANCE-POLICY-007.md`:
 *   - Never downgrades a device merely by `isPhone`, screen size, or CPU core count.
 *   - Steps down only for actual low memory (`<= 2 GB`), fallback software adapter,
 *     restricted adapter binding limits, reduced-motion, or battery-saver signals.
 */
export function classifyElasticDeviceProfile(
  signals: ElasticDeviceSignals = {},
  estimatedBytesPerEngine = 2 * MIB
): ElasticDeviceProfile {
  const isPhone = Boolean(signals.isPhone);
  const cores =
    signals.hardwareConcurrency && signals.hardwareConcurrency > 0
      ? signals.hardwareConcurrency
      : Math.max(1, os.cpus().length);
  const deviceMemoryGb =
    signals.deviceMemoryGb && signals.deviceMemoryGb > 0
      ? signals.deviceMemoryGb
      : Math.max(1, Math.round(os.totalmem() / (1024 * MIB)));
  const maxStorage = signals.maxStorageBufferBindingSize;
  const weakAdapter =
    Boolean(signals.isFallbackAdapter) ||
    (maxStorage !== undefined && maxStorage < 128 * MIB) ||
    (signals.maxComputeWorkgroupsPerDimension !== undefined &&
      signals.maxComputeWorkgroupsPerDimension < 1024);
  const lowEnd =
    deviceMemoryGb <= 2 ||
    weakAdapter ||
    Boolean(signals.reducedMotion) ||
    Boolean(signals.batterySaver);

  const memoryPressureFraction = deviceMemoryGb <= 2 ? 0.25 : lowEnd ? 0.45 : 0.75;
  const hostBudget = probeHostMemoryBudget(signals.maxBufferSize);
  const usableForEngines = Math.floor(hostBudget.safeResidentBudgetBytes * memoryPressureFraction);
  const hostEngineLimit = Math.max(
    1,
    Math.floor(usableForEngines / Math.max(64 * 1024, estimatedBytesPerEngine))
  );

  return {
    isPhone,
    lowEnd,
    hardwareConcurrency: cores,
    deviceMemoryGb,
    gpuDispatchBudgetMs: DEFAULT_GPU_DISPATCH_BUDGET_MS,
    cpuSliceBudgetMs: lowEnd ? 8 : DEFAULT_CPU_SLICE_BUDGET_MS,
    growthFrameBudgetMs: lowEnd ? 28 : 36,
    memoryPressureFraction,
    hostEngineLimit,
    reason: `phone=${isPhone} mem=${deviceMemoryGb}GB cores=${cores} lowEnd=${lowEnd} pressure=${memoryPressureFraction} policy=high-performance-adaptive`,
  };
}

export interface AdaptiveProfileCandidate {
  id: string;
  backend: RuntimeBackendName;
  codecFamily: "pass_h" | "pass_d";
  scheduleMode: Rv32ScheduleMode;
  bitsPerParticle: number;
  particlesPerWord32: number;
  minSafetyMargin: number;
  estimatedUsefulWorkPerSec: number;
  estimatedDispatchMs: number;
  estimatedBytesPerGuestWord: number;
  verifiedExact: boolean;
}

export interface AdaptiveProfileSelection {
  policy: "peak-sustained-useful-throughput";
  workloadKind: WorkloadKind;
  objectiveCategory: WorkloadObjectiveCategory;
  chosenProfile: AdaptiveProfileCandidate;
  candidates: AdaptiveProfileCandidate[];
  densityAccounting: DensityAccountingSummary;
  economicKneeEngines: number;
  throughputOptimumEngines: number;
  recommendedActiveEngines: number;
  warmPoolTargetWorkers: number;
  reason: string;
}

/**
 * Select the verified backend/codec/schedule operating profile that maximizes
 * sustained useful completed work/s within device memory and responsiveness limits
 * (`PERFORMANCE-POLICY-007.md` §1 & §5). Supports workload-specific density & engine sizing.
 */
export function selectAdaptiveOperatingProfile(opts?: {
  workloadKind?: WorkloadKind;
  availableBackends?: readonly RuntimeBackendName[];
  requestedGuestRamBytes?: number;
  queuedIndependentJobs?: number;
  deviceSignals?: ElasticDeviceSignals;
  preferMaximumDensity?: boolean;
  measuredThroughputByProfileId?: Readonly<Record<string, number>>;
  measuredScalingSamples?: readonly ThroughputScalingSample[];
}): AdaptiveProfileSelection {
  const available = opts?.availableBackends ?? ["cpu-particle"];
  const guestBytes = opts?.requestedGuestRamBytes ?? 16 * MIB;
  const guestWords = Math.ceil(guestBytes / 4);
  const hostBudget = probeHostMemoryBudget(opts?.deviceSignals?.maxBufferSize);
  const measured = opts?.measuredThroughputByProfileId ?? {};
  const devProfile = classifyElasticDeviceProfile(opts?.deviceSignals);
  const workloadKind: WorkloadKind =
    opts?.workloadKind ?? (opts?.preferMaximumDensity ? "memory-capacity" : "session-default");

  const plan = selectWorkloadOperatingPlan({
    workloadKind,
    availableBackends: available,
    requestedGuestRamBytes: guestBytes,
    safeResidentBudgetBytes: hostBudget.safeResidentBudgetBytes,
    queuedIndependentJobs: opts?.queuedIndependentJobs,
    logicalCpuCores: devProfile.hardwareConcurrency,
    lowEndDevice: devProfile.lowEnd,
    measuredThroughputByProfileId: measured,
    measuredScalingSamples: opts?.measuredScalingSamples,
  });

  const preferredBackend: RuntimeBackendName = available.includes("cuda")
    ? "cuda"
    : available.includes("metal")
      ? "metal"
      : available.includes("webgpu")
        ? "webgpu"
        : "cpu-particle";

  const isGpu = preferredBackend === "cuda" || preferredBackend === "metal" || preferredBackend === "webgpu";
  const passHBits = isGpu ? 56.584962500721156 : 57.584962500721156;
  const passHMargin = preferredBackend === "metal" ? 11.84 : preferredBackend === "cuda" ? 9.51 : 11.84;

  const basePassHA0Work =
    measured[`${preferredBackend}:pass_h:a0-contracted-lut3`] ??
    (preferredBackend === "cuda"
      ? 250_000
      : preferredBackend === "metal"
        ? 125_000
        : preferredBackend === "webgpu"
          ? 65_000
          : 3_415);
  const basePassDA0Work =
    measured[`${preferredBackend}:pass_d:a0-contracted-lut3`] ??
    Math.round(basePassHA0Work * (isGpu ? 1.027 : 1.02));
  const basePassHNandWork =
    measured[`${preferredBackend}:pass_h:levelized-nand`] ??
    Math.round(basePassHA0Work * 0.36);

  const candidates: AdaptiveProfileCandidate[] = [
    {
      id: `${preferredBackend}:pass_h:a0-contracted-lut3`,
      backend: preferredBackend,
      codecFamily: "pass_h",
      scheduleMode: "a0-contracted-lut3",
      bitsPerParticle: passHBits,
      particlesPerWord32: 1,
      minSafetyMargin: passHMargin,
      estimatedUsefulWorkPerSec: basePassHA0Work,
      estimatedDispatchMs: isGpu ? 4.0 : 8.5,
      estimatedBytesPerGuestWord: 24,
      verifiedExact: true,
    },
    {
      id: `${preferredBackend}:pass_d:a0-contracted-lut3`,
      backend: preferredBackend,
      codecFamily: "pass_d",
      scheduleMode: "a0-contracted-lut3",
      bitsPerParticle: 16,
      particlesPerWord32: 2,
      minSafetyMargin: 16.0,
      estimatedUsefulWorkPerSec: basePassDA0Work,
      estimatedDispatchMs: isGpu ? 3.8 : 8.2,
      estimatedBytesPerGuestWord: isGpu ? 28 : 32,
      verifiedExact: true,
    },
    {
      id: `${preferredBackend}:pass_h:levelized-nand`,
      backend: preferredBackend,
      codecFamily: "pass_h",
      scheduleMode: "levelized-nand",
      bitsPerParticle: passHBits,
      particlesPerWord32: 1,
      minSafetyMargin: passHMargin,
      estimatedUsefulWorkPerSec: basePassHNandWork,
      estimatedDispatchMs: isGpu ? 12.0 : 24.0,
      estimatedBytesPerGuestWord: 24,
      verifiedExact: true,
    },
  ];

  // Filter candidates whose worst-case full guest working set fits comfortably in safe budget
  const fitting = candidates.filter(
    (c) =>
      c.verifiedExact &&
      c.minSafetyMargin >= 8.0 &&
      guestWords * c.estimatedBytesPerGuestWord * 0.25 <= hostBudget.safeResidentBudgetBytes
  );
  const pool = fitting.length > 0 ? fitting : [candidates[0]];

  let chosen = pool[0];
  if (
    opts?.preferMaximumDensity ||
    plan.objectiveCategory === "memory-capacity" ||
    plan.objectiveCategory === "reversible-zero-erasure"
  ) {
    for (const c of pool) {
      if (
        c.bitsPerParticle > chosen.bitsPerParticle ||
        (c.bitsPerParticle === chosen.bitsPerParticle &&
          c.estimatedUsefulWorkPerSec > chosen.estimatedUsefulWorkPerSec)
      ) {
        chosen = c;
      }
    }
  } else {
    // High-performance policy: choose highest useful work/s unless memory/particle cost
    // increases for <10% throughput gain (where 1-particle/word Pass H wins on cache/VRAM capacity).
    for (const c of pool) {
      const throughputRatio =
        c.estimatedUsefulWorkPerSec / Math.max(1, chosen.estimatedUsefulWorkPerSec);
      const byteRatio = c.estimatedBytesPerGuestWord / Math.max(1, chosen.estimatedBytesPerGuestWord);
      if (throughputRatio >= 1.1 || (throughputRatio > 1.0 && byteRatio <= 1.0)) {
        chosen = c;
      }
    }
  }

  return {
    policy: "peak-sustained-useful-throughput",
    workloadKind,
    objectiveCategory: plan.objectiveCategory,
    chosenProfile: chosen,
    candidates,
    densityAccounting: computeDensityAccounting(chosen.codecFamily, preferredBackend, guestBytes),
    economicKneeEngines: plan.engineSizing.economicKneeEngines,
    throughputOptimumEngines: plan.engineSizing.throughputOptimumEngines,
    recommendedActiveEngines: plan.engineSizing.recommendedActiveEngines,
    warmPoolTargetWorkers: plan.engineSizing.warmPoolTargetWorkers,
    reason:
      `Selected ${chosen.id} for workload=${workloadKind} (${chosen.bitsPerParticle.toFixed(3)} b/p, ` +
      `${chosen.particlesPerWord32} particle/word, min margin ${chosen.minSafetyMargin}x; ` +
      `optimum=${plan.engineSizing.throughputOptimumEngines} vs knee=${plan.engineSizing.economicKneeEngines} engines) ` +
      `within ${Math.round(hostBudget.safeResidentBudgetBytes / MIB)} MiB safe budget`,
  };
}

// ============================================================================
// RV32I Mini-Program Builder (Real RV32IMA Particle Workloads)
// ============================================================================

function encI(imm: number, rs1: number, funct3: number, rd: number, op: number): number {
  return (((imm & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | op) >>> 0;
}
function encR(f7: number, rs2: number, rs1: number, f3: number, rd: number, op: number): number {
  return ((f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op) >>> 0;
}
function encU(imm20: number, rd: number, op: number): number {
  return (((imm20 & 0xfffff) << 12) | (rd << 7) | op) >>> 0;
}
function encS(imm: number, rs2: number, rs1: number, f3: number, op: number): number {
  return (
    ((((imm >>> 5) & 0x7f) << 25) |
      (rs2 << 20) |
      (rs1 << 15) |
      (f3 << 12) |
      ((imm & 0x1f) << 7) |
      op) >>>
    0
  );
}
function encB(imm: number, rs2: number, rs1: number, f3: number, op: number): number {
  const b12 = (imm >>> 12) & 1;
  const b11 = (imm >>> 11) & 1;
  const b10_5 = (imm >>> 5) & 0x3f;
  const b4_1 = (imm >>> 1) & 0xf;
  return (
    ((b12 << 31) |
      (b10_5 << 25) |
      (rs2 << 20) |
      (rs1 << 15) |
      (f3 << 12) |
      (b4_1 << 8) |
      (b11 << 7) |
      op) >>>
    0
  );
}
function encJ(imm: number, rd: number, op: number): number {
  const b20 = (imm >>> 20) & 1;
  const b10_1 = (imm >>> 1) & 0x3ff;
  const b11 = (imm >>> 11) & 1;
  const b19_12 = (imm >>> 12) & 0xff;
  return ((b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | op) >>> 0;
}

export interface Rv32MiniProgramSpec {
  seedA: number;
  seedB: number;
  iterations: number;
}

export interface BuiltRv32Program {
  programBytes: Uint8Array;
  expectedX10: number;
  expectedUartByte: number;
  expectedMaxInstructions: number;
}

/**
 * Assemble a compact, deterministic RV32I Fibonacci/linear-recurrence program that
 * executes through the full 41,667-junction `ParticleRv32Machine`, places the final
 * 32-bit value in `x10`, writes `x10 & 0xff` to UART `0x10000000`, and signals
 * `SYSCON` `0x11100000`.
 */
export function buildRv32MiniProgram(spec: Rv32MiniProgramSpec): BuiltRv32Program {
  const a0 = spec.seedA | 0;
  const b0 = spec.seedB | 0;
  const iters = Math.max(0, Math.min(2000, Math.floor(spec.iterations)));

  const words = Uint32Array.from([
    encI(a0, 0, 0, 1, 0x13),      // 0x00: ADDI x1, x0, seedA
    encI(b0, 0, 0, 2, 0x13),      // 0x04: ADDI x2, x0, seedB
    encI(iters, 0, 0, 3, 0x13),   // 0x08: ADDI x3, x0, iters
    encB(24, 0, 3, 0, 0x63),      // 0x0c: BEQ x3, x0, +24 -> 0x24
    encR(0, 2, 1, 0, 4, 0x33),    // 0x10: ADD x4, x1, x2
    encI(0, 2, 0, 1, 0x13),       // 0x14: ADDI x1, x2, 0
    encI(0, 4, 0, 2, 0x13),       // 0x18: ADDI x2, x4, 0
    encI(-1, 3, 0, 3, 0x13),      // 0x1c: ADDI x3, x3, -1
    encJ(-20, 0, 0x6f),           // 0x20: JAL x0, -20 -> 0x0c
    encI(0, 1, 0, 10, 0x13),      // 0x24: ADDI x10, x1, 0
    encU(0x10000, 5, 0x37),       // 0x28: LUI x5, 0x10000
    encI(0xff, 10, 7, 6, 0x13),   // 0x2c: ANDI x6, x10, 0xff
    encS(0, 6, 5, 0, 0x23),       // 0x30: SB x6, 0(x5)
    encU(0x11100, 7, 0x37),       // 0x34: LUI x7, 0x11100
    encI(1, 0, 0, 8, 0x13),       // 0x38: ADDI x8, x0, 1
    encS(0, 8, 7, 2, 0x23),       // 0x3c: SW x8, 0(x7)
    encJ(0, 0, 0x6f),             // 0x40: JAL x0, 0
  ]);

  let a = a0 >>> 0;
  let b = b0 >>> 0;
  for (let i = 0; i < iters; i++) {
    const t = (a + b) >>> 0;
    a = b;
    b = t;
  }

  return {
    programBytes: new Uint8Array(words.buffer.slice(0)),
    expectedX10: a >>> 0,
    expectedUartByte: a & 0xff,
    expectedMaxInstructions: 16 + iters * 6 + 8,
  };
}

export interface Rv32BatchJob {
  id: string;
  programBytes: Uint8Array;
  entryPc?: number;
  maxInstructions: number;
  expectedX10?: number;
  expectedUartByte?: number;
}

export interface Rv32BatchJobResult {
  id: string;
  engineIndex: number;
  x10: number;
  uartBytes: Uint8Array;
  instructions: number;
  cycles: number;
  elapsedMs: number;
  sysconWritten: boolean;
  matchedExpectation: boolean;
  stateSha256: string;
  totalParticleOps: bigint;
  residentHostBytes: number;
}

export interface EngineGrowthStep {
  engineCount: number;
  dispatchMs: number;
  headroomPct: number;
  accepted: boolean;
  reason: string;
}

export interface ElasticBatchExecutionResult {
  executionModel: "in-process" | "worker-threads";
  requestedEngines: number;
  allocatedEngines: number;
  activeWorkerEngines: number;
  waves: number;
  elapsedMs: number;
  aggregateInsnsPerSec: number;
  aggregateCyclesPerSec: number;
  aggregateJunctionEvalsPerSec: number;
  headroomPct: number;
  growthSteps: EngineGrowthStep[];
  allMatched: boolean;
  primaryStatePreserved: boolean;
  results: Rv32BatchJobResult[];
}

export interface ElasticSchedulerStatus {
  contractVersion: typeof AQUARIUS_RUNTIME_CONTRACT_VERSION;
  state: "idle" | "sizing" | "ready" | "paused" | "disposed";
  backend: string;
  codecFamily: "pass_h" | "pass_d";
  actualMode: "coordinate" | "packed-coordinate-roundtrip";
  fallbackReason: string | null;
  paused: boolean;
  pauseReason: WatchdogReason | null;
  activeEngineCount: number;
  workerEngineCount: number;
  maxEngines: number;
  hostEngineLimit: number;
  peakReachedEngines: number;
  headroomPct: number;
  lastDispatchMs: number;
  dispatchBudgetMs: number;
  primaryGuestRamBytes: number;
  primaryAllocatedPages: number;
  primaryResidentHostBytes: number;
  primaryLogicalRamJunctions: bigint;
  deviceProfile: ElasticDeviceProfile;
  operatingPlan: WorkloadOperatingPlan;
  jobQueueStats: RuntimeJobQueueStats;
}

export interface ElasticSchedulerOptions {
  runtimeDir?: string;
  codecFamily?: "pass_h" | "pass_d";
  workloadKind?: WorkloadKind;
  mode?: "coordinate" | "packed-coordinate-roundtrip";
  erasureMode?: ErasureMode;
  defaultGuestRamBytes?: number;
  maxGuestRamBytes?: number;
  maxEngines?: number;
  maxQueueDepth?: number;
  backpressureMode?: "reject" | "await";
  deviceSignals?: ElasticDeviceSignals;
  watchdogFrameMs?: number;
  watchdogConsecutiveFrames?: number;
}

function createCodecFromFixtures(
  runtimeDir: string,
  codecFamily: "pass_h" | "pass_d",
  mode: "coordinate" | "packed-coordinate-roundtrip"
): ParticleWordCodec {
  const geom = loadFixturesFromDir(join(runtimeDir, "fixtures", "geometry"));
  if (codecFamily === "pass_d") {
    return createPassDWordCodec(geom.passD, { mode }) as ParticleWordCodec;
  }
  return createPassHWordCodec(geom.passH, {
    bp: 18,
    bl: 20,
    ks: 65536,
    useVessel: true,
    mode,
  }) as ParticleWordCodec;
}

function runRv32JobOnMachine(
  machine: ParticleRv32Machine,
  job: Rv32BatchJob,
  engineIndex: number,
  signal?: AbortSignal
): Rv32BatchJobResult {
  throwIfAborted(signal);
  const entryPc = (job.entryPc ?? RV32_RAM_BASE) >>> 0;
  machine.mem.reset();
  machine.writeMemory(entryPc, job.programBytes);
  machine.resetCold(entryPc);

  const t0 = performance.now();
  let totalInsns = 0;
  let totalCycles = 0;
  let sysconWritten = false;
  const uartOut: number[] = [];

  while (totalInsns < job.maxInstructions && !sysconWritten) {
    throwIfAborted(signal);
    const stepBudget = Math.min(64, job.maxInstructions - totalInsns);
    const r = machine.advance({ maxInstructions: stepBudget, stopOnSyscon: true });
    totalInsns += r.instructions;
    totalCycles += r.cycles;
    if (r.uartTxBytes.length > 0) {
      for (let k = 0; k < r.uartTxBytes.length; k++) uartOut.push(r.uartTxBytes[k]);
    }
    if (r.sysconWritten) {
      sysconWritten = true;
      break;
    }
    if (r.cancelled) {
      throw new SchedulerCancelledError();
    }
    if (r.instructions === 0) break;
  }

  const elapsedMs = Math.max(0.05, performance.now() - t0);
  const snap = machine.snapshot();
  const obs = machine.observe();
  const x10 = snap.x[10] >>> 0;
  const uartBytes = Uint8Array.from(uartOut);

  let matchedExpectation = true;
  if (job.expectedX10 !== undefined && x10 !== (job.expectedX10 >>> 0)) {
    matchedExpectation = false;
  }
  if (
    job.expectedUartByte !== undefined &&
    (uartBytes.length === 0 || uartBytes[uartBytes.length - 1] !== (job.expectedUartByte & 0xff))
  ) {
    matchedExpectation = false;
  }

  return {
    id: job.id,
    engineIndex,
    x10,
    uartBytes,
    instructions: totalInsns,
    cycles: totalCycles,
    elapsedMs,
    sysconWritten,
    matchedExpectation,
    stateSha256: machine.computeStateSha256(),
    totalParticleOps: obs.counts.totalParticleOps,
    residentHostBytes: obs.memory.measuredResidentHostBytes,
  };
}

function runWorkerThreadRv32Job(params: {
  runtimeDir: string;
  codecFamily: "pass_h" | "pass_d";
  mode: "coordinate" | "packed-coordinate-roundtrip";
  jobs: Rv32BatchJob[];
  engineIndex: number;
  signal?: AbortSignal;
}): Promise<Rv32BatchJobResult[]> {
  throwIfAborted(params.signal);
  const srcDir = resolveRuntimeSrcDir(params.runtimeDir);
  const rv32Url = pathToFileURL(join(srcDir, "rv32.ts")).href;
  const refUrl = pathToFileURL(join(srcDir, "reference.ts")).href;
  const geomUrl = pathToFileURL(
    join(params.runtimeDir, "kernels", "ts", "geometry_runtime.mjs")
  ).href;

  const workerCode = `
    import { parentPort, workerData } from "node:worker_threads";
    import { performance } from "node:perf_hooks";
    import { join } from "node:path";
    const { ParticleRv32Machine } = await import(workerData.rv32Url);
    const { RV32_RAM_BASE, loadCanonicalIrFromDir } = await import(workerData.refUrl);
    const { loadFixturesFromDir, createPassDWordCodec, createPassHWordCodec } = await import(workerData.geomUrl);

    const ir = loadCanonicalIrFromDir(join(workerData.runtimeDir, "fixtures", "rv32-ir"), false);
    const geom = loadFixturesFromDir(join(workerData.runtimeDir, "fixtures", "geometry"));
    const codec = workerData.codecFamily === "pass_d"
      ? createPassDWordCodec(geom.passD, { mode: workerData.mode })
      : createPassHWordCodec(geom.passH, { bp: 18, bl: 20, ks: 65536, useVessel: true, mode: workerData.mode });

    const machine = new ParticleRv32Machine({ ir, coreCodec: codec, erasureMode: "discard-labeled" });
    const results = [];
    for (const job of workerData.jobs) {
      const entryPc = (job.entryPc ?? RV32_RAM_BASE) >>> 0;
      machine.mem.reset();
      machine.writeMemory(entryPc, new Uint8Array(job.programBytes));
      machine.resetCold(entryPc);
      const t0 = performance.now();
      let totalInsns = 0;
      let totalCycles = 0;
      let sysconWritten = false;
      const uartOut = [];
      while (totalInsns < job.maxInstructions && !sysconWritten) {
        const chunk = Math.min(64, job.maxInstructions - totalInsns);
        const r = machine.advance({ maxInstructions: chunk, stopOnSyscon: true });
        totalInsns += r.instructions;
        totalCycles += r.cycles;
        for (let k = 0; k < r.uartTxBytes.length; k++) uartOut.push(r.uartTxBytes[k]);
        if (r.sysconWritten) {
          sysconWritten = true;
          break;
        }
        if (r.instructions === 0) break;
      }
      const elapsedMs = Math.max(0.05, performance.now() - t0);
      const snap = machine.snapshot();
      const obs = machine.observe();
      const x10 = snap.x[10] >>> 0;
      let matchedExpectation = true;
      if (job.expectedX10 !== undefined && x10 !== (job.expectedX10 >>> 0)) matchedExpectation = false;
      if (job.expectedUartByte !== undefined && (uartOut.length === 0 || uartOut[uartOut.length - 1] !== (job.expectedUartByte & 0xff))) {
        matchedExpectation = false;
      }
      results.push({
        id: job.id,
        engineIndex: workerData.engineIndex,
        x10,
        uartBytes: uartOut,
        instructions: totalInsns,
        cycles: totalCycles,
        elapsedMs,
        sysconWritten,
        matchedExpectation,
        stateSha256: machine.computeStateSha256(),
        totalParticleOps: obs.counts.totalParticleOps.toString(),
        residentHostBytes: obs.memory.measuredResidentHostBytes,
      });
    }
    machine.dispose();
    parentPort.postMessage(results);
  `;

  return new Promise<Rv32BatchJobResult[]>((resolve, reject) => {
    const worker = new Worker(workerCode, {
      eval: true,
      workerData: {
        runtimeDir: params.runtimeDir,
        rv32Url,
        refUrl,
        geomUrl,
        codecFamily: params.codecFamily,
        mode: params.mode,
        engineIndex: params.engineIndex,
        jobs: params.jobs.map((j) => ({
          ...j,
          programBytes: Array.from(j.programBytes),
        })),
      },
    });

    const onAbort = () => {
      void worker.terminate();
      reject(new SchedulerCancelledError());
    };
    params.signal?.addEventListener("abort", onAbort, { once: true });

    worker.on("message", (raw: Array<Record<string, unknown>>) => {
      params.signal?.removeEventListener("abort", onAbort);
      const parsed: Rv32BatchJobResult[] = raw.map((item) => ({
        id: String(item.id),
        engineIndex: Number(item.engineIndex),
        x10: Number(item.x10),
        uartBytes: Uint8Array.from(item.uartBytes as number[]),
        instructions: Number(item.instructions),
        cycles: Number(item.cycles),
        elapsedMs: Number(item.elapsedMs),
        sysconWritten: Boolean(item.sysconWritten),
        matchedExpectation: Boolean(item.matchedExpectation),
        stateSha256: String(item.stateSha256),
        totalParticleOps: BigInt(String(item.totalParticleOps)),
        residentHostBytes: Number(item.residentHostBytes),
      }));
      resolve(parsed);
      void worker.terminate();
    });
    worker.on("error", (err) => {
      params.signal?.removeEventListener("abort", onAbort);
      reject(err);
    });
    worker.on("exit", (code) => {
      params.signal?.removeEventListener("abort", onAbort);
      if (code !== 0) {
        reject(new Error(`RV32 worker thread exited with code ${code}`));
      }
    });
  });
}

/**
 * Elastic Single Machine & Multi-Engine Scheduler (`ElasticEngineScheduler`).
 * Keeps one authoritative `primary` `ParticleRv32Machine` (engine 0) intact across
 * guest RAM growth, worker pool expansion (`1 -> 2 -> 4 -> 8`), watchdog step-downs,
 * device-loss fallback, and `shrinkToIdle()`.
 */
export class ElasticEngineScheduler {
  readonly runtimeDir: string;
  readonly ir: LoadedRv32Ir;
  readonly codecFamily: "pass_h" | "pass_d";
  readonly actualMode: "coordinate" | "packed-coordinate-roundtrip";
  readonly erasureMode: ErasureMode;
  readonly codec: ParticleWordCodec;
  readonly primary: ParticleRv32Machine;
  readonly memoryController: ElasticGuestMemoryController;
  readonly watchdog: SchedulerWatchdog;
  readonly maxEngines: number;
  readonly deviceProfile: ElasticDeviceProfile;
  readonly telemetry: AdaptiveTelemetryTracker;
  readonly jobQueue: RuntimeJobQueue<Rv32BatchJob, Rv32BatchJobResult>;
  private operatingPlan: WorkloadOperatingPlan;

  private workerMachines: ParticleRv32Machine[] = [];
  private state: ElasticSchedulerStatus["state"] = "ready";
  private backendLabel = "cpu-fp32-particle";
  private fallbackReason: string | null = null;
  private paused = false;
  private pauseReason: WatchdogReason | null = null;
  private peakReachedEngines = 1;
  private lastDispatchMs = 0;
  private headroomPct = 100;
  private activeAbort: AbortController | null = null;

  constructor(opts: ElasticSchedulerOptions = {}) {
    this.runtimeDir = opts.runtimeDir ?? resolveDefaultRuntimeDir();
    this.deviceProfile = classifyElasticDeviceProfile(opts.deviceSignals);
    this.telemetry = new AdaptiveTelemetryTracker();
    const hostBudget = probeHostMemoryBudget(opts.deviceSignals?.maxBufferSize);
    const initRam = opts.defaultGuestRamBytes ?? 16 * MIB;

    this.operatingPlan = selectWorkloadOperatingPlan({
      workloadKind: opts.workloadKind ?? "session-default",
      availableBackends: ["cpu-particle"],
      explicitCodecFamily: opts.codecFamily,
      requestedGuestRamBytes: initRam,
      safeResidentBudgetBytes: hostBudget.safeResidentBudgetBytes,
      logicalCpuCores: this.deviceProfile.hardwareConcurrency,
      lowEndDevice: this.deviceProfile.lowEnd,
    });

    this.codecFamily = this.operatingPlan.chosenCodecFamily;
    this.actualMode = opts.mode ?? "coordinate";
    this.erasureMode = opts.erasureMode ?? "discard-labeled";
    this.ir = loadCanonicalIrFromDir(join(this.runtimeDir, "fixtures", "rv32-ir"), true);
    this.codec = createCodecFromFixtures(this.runtimeDir, this.codecFamily, this.actualMode);

    this.primary = new ParticleRv32Machine({
      ir: this.ir,
      coreCodec: this.codec,
      memoryCodec: this.codec,
      erasureMode: this.erasureMode,
    });
    if (initRam > this.primary.mem.ramBytes) {
      this.primary.mem.growGuestRam(initRam);
    }

    this.memoryController = new ElasticGuestMemoryController(this.primary, {
      maxGuestRamBytes: opts.maxGuestRamBytes ?? 1024 * MIB,
      gpuMaxBufferBytes: opts.deviceSignals?.maxBufferSize,
    });

    this.maxEngines = Math.max(
      1,
      Math.min(opts.maxEngines ?? 4096, this.deviceProfile.hostEngineLimit)
    );
    this.watchdog = new SchedulerWatchdog({
      frameBudgetMs: opts.watchdogFrameMs,
      consecutiveLimit: opts.watchdogConsecutiveFrames,
    });

    this.jobQueue = new RuntimeJobQueue<Rv32BatchJob, Rv32BatchJobResult>({
      maxQueueDepth: opts.maxQueueDepth ?? 1024,
      backpressureMode: opts.backpressureMode ?? "reject",
      interactiveSliceBudgetMs: this.deviceProfile.cpuSliceBudgetMs,
      throughputOptimumEngines: Math.min(
        Math.max(1, this.maxEngines - 1),
        this.operatingPlan.engineSizing.throughputOptimumEngines
      ),
      economicKneeEngines: this.operatingPlan.engineSizing.economicKneeEngines,
      getWarmPoolSize: () => this.workerMachines.length,
      ensureWarmPool: (targetWorkers) => {
        const w = this.prewarmEngines(targetWorkers);
        return w.warmWorkerEngines;
      },
      executeJob: (spec, ctx) => {
        if (this.paused) {
          throw new SchedulerCancelledError(`scheduler paused (${this.pauseReason})`);
        }
        const workerIdx = Math.max(0, ctx.slotIndex - 1);
        while (this.workerMachines.length <= workerIdx) {
          this.workerMachines.push(
            new ParticleRv32Machine({
              ir: this.ir,
              coreCodec: this.codec,
              memoryCodec: this.codec,
              erasureMode: this.erasureMode,
            })
          );
        }
        this.peakReachedEngines = Math.max(this.peakReachedEngines, this.activeEngineCount);
        const res = runRv32JobOnMachine(
          this.workerMachines[workerIdx],
          spec.payload,
          workerIdx + 1,
          ctx.signal
        );
        this.telemetry.recordRealWork({
          backend: "cpu-particle",
          codecFamily: this.codecFamily,
          scheduleMode: "a0-contracted-lut3",
          workloadKind: spec.workloadKind,
          engineCount: Math.max(1, this.workerMachines.length),
          usefulWorkUnits: res.instructions,
          elapsedMs: res.elapsedMs,
          residentBytes: res.residentHostBytes,
          headroomPct: this.headroomPct,
        });
        return {
          result: res,
          usefulWorkUnits: res.instructions,
          cycles: res.cycles,
          engineIndex: res.engineIndex,
          residentBytes: res.residentHostBytes,
          selectedProfileId: `cpu-particle:${this.codecFamily}:a0-contracted-lut3`,
        };
      },
    });
  }

  selectOperatingPlan(
    workloadKind: WorkloadKind = "independent-batch",
    queuedIndependentJobs = 1
  ): WorkloadOperatingPlan {
    const hostBudget = probeHostMemoryBudget();
    this.operatingPlan = selectWorkloadOperatingPlan({
      workloadKind,
      availableBackends: ["cpu-particle"],
      explicitCodecFamily: this.codecFamily,
      requestedGuestRamBytes: this.primary.mem.ramBytes,
      safeResidentBudgetBytes: hostBudget.safeResidentBudgetBytes,
      queuedIndependentJobs,
      logicalCpuCores: this.deviceProfile.hardwareConcurrency,
      lowEndDevice: this.deviceProfile.lowEnd,
      measuredThroughputByProfileId: this.telemetry.getMeasuredThroughputMap(),
      measuredScalingSamples: this.telemetry.getMeasuredScalingSamples(),
    });
    this.jobQueue.updateOperatingLimits({
      throughputOptimumEngines: Math.min(
        Math.max(1, this.maxEngines - 1),
        this.operatingPlan.engineSizing.throughputOptimumEngines
      ),
      economicKneeEngines: this.operatingPlan.engineSizing.economicKneeEngines,
    });
    return this.operatingPlan;
  }

  enqueueJob(
    job: Rv32BatchJob,
    opts?: { priority?: JobPriority; signal?: AbortSignal }
  ): Promise<{ jobId: string; ticket: Promise<RuntimeQueueJobRecord<Rv32BatchJobResult>> }> {
    this.ensureLive();
    this.selectOperatingPlan("independent-batch", 1 + this.jobQueue.stats().queuedCount);
    return this.jobQueue.enqueue({
      id: job.id,
      workloadKind: "independent-batch",
      priority: opts?.priority ?? "normal",
      serialPrimaryState: false,
      estimatedWorkUnits: job.maxInstructions,
      payload: job,
      signal: opts?.signal,
    });
  }

  getJobQueueStats(): RuntimeJobQueueStats {
    return this.jobQueue.stats();
  }

  get activeEngineCount(): number {
    return 1 + this.workerMachines.length;
  }

  bootPrimaryCold(image: Uint8Array, dtb: Uint8Array): { entryPc: number; dtbPa: number; loadMs: number } {
    this.ensureLive();
    const res = this.primary.loadKernel(image, dtb);
    this.primary.resetCold();
    return res;
  }

  advancePrimary(budget: RuntimeBudget): AdvanceResult {
    this.ensureLive();
    return this.primary.advance(budget);
  }

  growPrimaryMemory(newGuestBytes: number, verifyNoWrapAlias = true): MemoryGrowVerification {
    this.ensureLive();
    return this.memoryController.growGuestRam(newGuestBytes, { verifyNoWrapAlias });
  }

  primaryComputeStateSha256(): string {
    this.ensureLive();
    return this.primary.computeStateSha256();
  }

  /**
   * Pre-warm reusable worker engines so incoming batch/composed requests avoid
   * cold allocation overhead without executing any fake background/seed loops
   * (`PERFORMANCE-POLICY-007.md` §4).
   */
  prewarmEngines(targetWorkerEngines: number): {
    warmWorkerEngines: number;
    activeEngineCount: number;
    idleBackgroundLoops: 0;
    primarySha256: string;
  } {
    this.ensureLive();
    const cappedWorkers = Math.max(
      0,
      Math.min(Math.floor(targetWorkerEngines), Math.max(0, this.maxEngines - 1))
    );
    while (this.workerMachines.length < cappedWorkers) {
      this.workerMachines.push(
        new ParticleRv32Machine({
          ir: this.ir,
          coreCodec: this.codec,
          memoryCodec: this.codec,
          erasureMode: this.erasureMode,
        })
      );
    }
    this.peakReachedEngines = Math.max(this.peakReachedEngines, this.activeEngineCount);
    return {
      warmWorkerEngines: this.workerMachines.length,
      activeEngineCount: this.activeEngineCount,
      idleBackgroundLoops: 0,
      primarySha256: this.primary.computeStateSha256(),
    };
  }

  /**
   * Smoothly scale independent worker engines via doubling steps (`1 -> 2 -> 4 -> 8`)
   * toward `targetTotalEngines` while never mutating or disposing `primary`.
   */
  scaleToDemand(
    targetTotalEngines: number,
    opts?: { signal?: AbortSignal; simulateStepMs?: number }
  ): { allocatedEngines: number; growthSteps: EngineGrowthStep[]; primarySha256: string } {
    this.ensureLive();
    if (this.paused) {
      throw new SchedulerCancelledError(`scheduler paused (${this.pauseReason})`);
    }
    throwIfAborted(opts?.signal);

    const cappedTarget = Math.max(1, Math.min(Math.floor(targetTotalEngines), this.maxEngines));
    const growthSteps: EngineGrowthStep[] = [];
    const primaryShaBefore = this.primary.computeStateSha256();
    const budgetMs = this.deviceProfile.cpuSliceBudgetMs;

    this.state = "sizing";
    try {
      while (this.activeEngineCount < cappedTarget) {
        throwIfAborted(opts?.signal);
        const nextTotal = Math.min(cappedTarget, this.activeEngineCount * 2);
        const neededWorkers = nextTotal - 1;

        const t0 = performance.now();
        while (this.workerMachines.length < neededWorkers) {
          throwIfAborted(opts?.signal);
          this.workerMachines.push(
            new ParticleRv32Machine({
              ir: this.ir,
              coreCodec: this.codec,
              memoryCodec: this.codec,
              erasureMode: this.erasureMode,
            })
          );
        }
        const dispatchMs = opts?.simulateStepMs ?? Math.max(0.05, performance.now() - t0);
        this.lastDispatchMs = dispatchMs;
        this.headroomPct = computeHeadroomPct(dispatchMs, budgetMs);
        this.peakReachedEngines = Math.max(this.peakReachedEngines, this.activeEngineCount);

        const wd = this.watchdog.recordFrameMs(dispatchMs, this.activeEngineCount);
        if (wd.kind === "step-down") {
          this.trimWorkersTo(wd.nextEngineCount - 1);
          growthSteps.push({
            engineCount: this.activeEngineCount,
            dispatchMs: Number(dispatchMs.toFixed(2)),
            headroomPct: this.headroomPct,
            accepted: false,
            reason: `watchdog step-down to ${wd.nextEngineCount}`,
          });
          break;
        }
        if (wd.kind === "pause") {
          this.pauseByWatchdog(wd.reason);
          growthSteps.push({
            engineCount: this.activeEngineCount,
            dispatchMs: Number(dispatchMs.toFixed(2)),
            headroomPct: this.headroomPct,
            accepted: false,
            reason: `watchdog pause (${wd.reason})`,
          });
          break;
        }

        growthSteps.push({
          engineCount: this.activeEngineCount,
          dispatchMs: Number(dispatchMs.toFixed(2)),
          headroomPct: this.headroomPct,
          accepted: true,
          reason: "ok",
        });
      }
      if (!this.paused) this.state = "ready";
      return {
        allocatedEngines: this.activeEngineCount,
        growthSteps,
        primarySha256: primaryShaBefore,
      };
    } finally {
      if (!this.paused && this.state === "sizing") {
        this.state = "ready";
      }
    }
  }

  /**
   * Shrink elastic worker pool back to idle (`1` authoritative `primary` machine only).
   * Preserves `primary` architectural & RAM state bit-for-bit.
   */
  shrinkToIdle(): {
    previousEngineCount: number;
    activeEngineCount: number;
    disposedWorkers: number;
    primarySha256: string;
  } {
    this.ensureLive();
    const prevCount = this.activeEngineCount;
    const disposedWorkers = this.workerMachines.length;
    this.trimWorkersTo(0);
    this.watchdog.reset();
    this.headroomPct = 100;
    return {
      previousEngineCount: prevCount,
      activeEngineCount: this.activeEngineCount,
      disposedWorkers,
      primarySha256: this.primary.computeStateSha256(),
    };
  }

  /**
   * Execute an independent batch of RV32 particle jobs across elastic engines
   * (`1 -> 2 -> 4 -> 8`), keeping `primary` state bit-for-bit untouched by default.
   */
  async submitIndependentBatch(
    jobs: readonly Rv32BatchJob[],
    opts?: {
      executionModel?: "in-process" | "worker-threads";
      requestedEngines?: number;
      signal?: AbortSignal;
    }
  ): Promise<ElasticBatchExecutionResult> {
    this.ensureLive();
    if (this.paused) {
      throw new SchedulerCancelledError(`scheduler paused (${this.pauseReason})`);
    }
    const { controller, cleanup } = this.linkSignal(opts?.signal);
    const signal = controller.signal;
    const executionModel = opts?.executionModel ?? "in-process";
    const primaryShaBefore = this.primary.computeStateSha256();

    try {
      throwIfAborted(signal);
      if (jobs.length === 0) {
        return {
          executionModel,
          requestedEngines: 1,
          allocatedEngines: this.activeEngineCount,
          activeWorkerEngines: this.workerMachines.length,
          waves: 0,
          elapsedMs: 0,
          aggregateInsnsPerSec: 0,
          aggregateCyclesPerSec: 0,
          aggregateJunctionEvalsPerSec: 0,
          headroomPct: this.headroomPct,
          growthSteps: [],
          allMatched: true,
          primaryStatePreserved: true,
          results: [],
        };
      }

      // Select workload operating plan (throughput optimum vs economic knee) when not overridden
      const plan = this.selectOperatingPlan("independent-batch", jobs.length);
      const targetWorkers =
        opts?.requestedEngines !== undefined
          ? opts.requestedEngines
          : Math.min(jobs.length, plan.engineSizing.throughputOptimumEngines);
      const desiredWorkers = Math.max(
        1,
        Math.min(targetWorkers, Math.max(1, this.maxEngines - 1))
      );
      const scaleRes = this.scaleToDemand(1 + desiredWorkers, { signal });
      const activeWorkers = this.workerMachines.length;
      const waves = Math.ceil(jobs.length / Math.max(1, activeWorkers));
      const results: Rv32BatchJobResult[] = [];
      const tBatch0 = performance.now();

      if (executionModel === "worker-threads") {
        const shards: Rv32BatchJob[][] = Array.from({ length: activeWorkers }, () => []);
        for (let i = 0; i < jobs.length; i++) {
          shards[i % activeWorkers].push(jobs[i]);
        }
        const workerOutputs = await Promise.all(
          shards.map((shard, wIdx) =>
            shard.length === 0
              ? Promise.resolve([])
              : runWorkerThreadRv32Job({
                  runtimeDir: this.runtimeDir,
                  codecFamily: this.codecFamily,
                  mode: this.actualMode,
                  jobs: shard,
                  engineIndex: wIdx + 1,
                  signal,
                })
          )
        );
        for (const chunk of workerOutputs) results.push(...chunk);
      } else {
        for (let wave = 0; wave < waves; wave++) {
          throwIfAborted(signal);
          const tWave0 = performance.now();
          for (let w = 0; w < activeWorkers; w++) {
            const jobIdx = wave * activeWorkers + w;
            if (jobIdx >= jobs.length) break;
            const res = runRv32JobOnMachine(
              this.workerMachines[w],
              jobs[jobIdx],
              w + 1,
              signal
            );
            results.push(res);
          }
          const waveMs = Math.max(0.05, performance.now() - tWave0);
          this.lastDispatchMs = waveMs;
          this.headroomPct = computeHeadroomPct(waveMs, this.deviceProfile.cpuSliceBudgetMs);
          const wd = this.watchdog.recordFrameMs(waveMs, this.activeEngineCount);
          if (wd.kind === "step-down") {
            this.trimWorkersTo(wd.nextEngineCount - 1);
          } else if (wd.kind === "pause") {
            this.pauseByWatchdog(wd.reason);
            throw new SchedulerCancelledError("paused by watchdog");
          }
        }
      }

      const elapsedMs = Math.max(0.05, performance.now() - tBatch0);
      const totalInsns = results.reduce((acc, r) => acc + r.instructions, 0);
      const totalCycles = results.reduce((acc, r) => acc + r.cycles, 0);
      const perCycleJ =
        this.ir.manifest.counts.total_core_junctions +
        this.ir.manifest.memory.evals_per_word_read;
      const aggregateInsnsPerSec = Math.round((totalInsns / elapsedMs) * 1000);
      const aggregateCyclesPerSec = Math.round((totalCycles / elapsedMs) * 1000);
      const aggregateJunctionEvalsPerSec = Math.round(
        ((totalCycles * perCycleJ) / elapsedMs) * 1000
      );

      const primaryShaAfter = this.primary.computeStateSha256();
      const primaryStatePreserved = primaryShaAfter === primaryShaBefore;

      const totalResBytes = results.reduce((acc, r) => acc + r.residentHostBytes, 0);
      this.telemetry.recordRealWork({
        backend: "cpu-particle",
        codecFamily: this.codecFamily,
        scheduleMode: "a0-contracted-lut3",
        workloadKind: "independent-batch",
        engineCount: activeWorkers,
        usefulWorkUnits: totalInsns,
        elapsedMs,
        residentBytes: totalResBytes,
        headroomPct: this.headroomPct,
      });

      return {
        executionModel,
        requestedEngines: desiredWorkers,
        allocatedEngines: this.activeEngineCount,
        activeWorkerEngines: activeWorkers,
        waves,
        elapsedMs: Number(elapsedMs.toFixed(2)),
        aggregateInsnsPerSec,
        aggregateCyclesPerSec,
        aggregateJunctionEvalsPerSec,
        headroomPct: this.headroomPct,
        growthSteps: scaleRes.growthSteps,
        allMatched: results.every((r) => r.matchedExpectation),
        primaryStatePreserved,
        results,
      };
    } finally {
      cleanup();
    }
  }

  /** Record a frame duration on the scheduler watchdog and apply step-down or pause if triggered. */
  recordWatchdogFrame(frameMs: number): SchedulerWatchdogAction {
    this.ensureLive();
    const action = this.watchdog.recordFrameMs(frameMs, this.activeEngineCount);
    if (action.kind === "step-down") {
      this.trimWorkersTo(action.nextEngineCount - 1);
    } else if (action.kind === "pause") {
      this.pauseByWatchdog(action.reason);
    }
    return action;
  }

  /** Handle GPU/backend device loss cleanly, tearing down workers and preserving primary state. */
  notifyDeviceLost(reason = "simulated GPU device.lost"): ElasticSchedulerStatus {
    this.ensureLive();
    this.cancel();
    this.trimWorkersTo(0);
    this.backendLabel = "cpu-fp32-particle";
    this.fallbackReason = `Device lost (${reason}); fell back to host coordinate particle execution with primary state preserved`;
    this.pauseByWatchdog("device-lost");
    return this.status();
  }

  /** Resume cleanly after watchdog slow-frame pause or device-loss recovery at 1 engine. */
  resumeFromWatchdog(): ElasticSchedulerStatus {
    this.ensureLive();
    this.watchdog.reset();
    this.paused = false;
    this.pauseReason = null;
    this.state = "ready";
    return this.status();
  }

  cancel(): void {
    if (this.activeAbort && !this.activeAbort.signal.aborted) {
      this.activeAbort.abort();
    }
    this.primary.cancel();
    for (const w of this.workerMachines) w.cancel();
  }

  status(): ElasticSchedulerStatus {
    const pObs = this.primary.observe();
    return {
      contractVersion: AQUARIUS_RUNTIME_CONTRACT_VERSION,
      state: this.state,
      backend: this.backendLabel,
      codecFamily: this.codecFamily,
      actualMode: this.actualMode,
      fallbackReason: this.fallbackReason,
      paused: this.paused,
      pauseReason: this.pauseReason,
      activeEngineCount: this.activeEngineCount,
      workerEngineCount: this.workerMachines.length,
      maxEngines: this.maxEngines,
      hostEngineLimit: this.deviceProfile.hostEngineLimit,
      peakReachedEngines: this.peakReachedEngines,
      headroomPct: this.headroomPct,
      lastDispatchMs: this.lastDispatchMs,
      dispatchBudgetMs: this.deviceProfile.cpuSliceBudgetMs,
      primaryGuestRamBytes: pObs.memory.logicalGuestBytes,
      primaryAllocatedPages: pObs.memory.allocatedPages,
      primaryResidentHostBytes: pObs.memory.measuredResidentHostBytes,
      primaryLogicalRamJunctions: pObs.memory.logicalRamJunctions,
      deviceProfile: this.deviceProfile,
      operatingPlan: this.operatingPlan,
      jobQueueStats: this.jobQueue.stats(),
    };
  }

  /** Probe whether `BitSlicedAq8rArray` from `aquarius/engine/dist` is available. */
  async probeAq8rArraySupport(): Promise<{ available: boolean; reason: string }> {
    const distElastic = join(resolveEngineDistDir(this.runtimeDir), "elasticArray.js");
    if (!existsSync(distElastic)) {
      return {
        available: false,
        reason: "aquarius/engine/dist/elasticArray.js not built yet; ParticleRv32Machine pool active",
      };
    }
    return { available: true, reason: "dist/elasticArray.js present" };
  }

  dispose(): void {
    if (this.state === "disposed") return;
    this.jobQueue.dispose();
    this.cancel();
    this.trimWorkersTo(0);
    this.primary.dispose();
    this.state = "disposed";
  }

  private trimWorkersTo(targetWorkers: number): void {
    const target = Math.max(0, targetWorkers);
    while (this.workerMachines.length > target) {
      const w = this.workerMachines.pop()!;
      w.dispose();
    }
  }

  private pauseByWatchdog(reason: WatchdogReason): void {
    this.cancel();
    this.paused = true;
    this.pauseReason = reason;
    this.state = "paused";
  }

  private linkSignal(external?: AbortSignal): { controller: AbortController; cleanup: () => void } {
    const controller = new AbortController();
    const prev = this.activeAbort;
    this.activeAbort = controller;
    const onAbort = () => controller.abort();
    if (external) {
      if (external.aborted) controller.abort();
      else external.addEventListener("abort", onAbort, { once: true });
    }
    return {
      controller,
      cleanup: () => {
        external?.removeEventListener("abort", onAbort);
        if (this.activeAbort === controller) {
          this.activeAbort = prev;
        }
      },
    };
  }

  private ensureLive(): void {
    if (this.state === "disposed") {
      throw new Error("ElasticEngineScheduler has been disposed");
    }
  }
}

// ============================================================================
// 4. Benchmark & Saturation Measurement (`measureElasticScaling`)
// ============================================================================

export interface SingleMachineLatencyMeasurement {
  codecFamily: "pass_h" | "pass_d";
  mode: "coordinate" | "packed-coordinate-roundtrip";
  instructionsExecuted: number;
  cyclesExecuted: number;
  bootTimings: {
    fetchMs: number;
    compileMs: number;
    allocateMs: number;
    loadMs: number;
    resetMs: number;
    exec200InsnsMs: number;
    tBootSampleMs: number;
  };
  msPerInstruction: number;
  msPerCycle: number;
  insnsPerSec: number;
  usPerCombinationalBarrier: number;
  stateSha256AtInsn200: string;
  residentHostBytes: number;
  allocatedPages: number;
  allocatedParticles: number;
}

export interface EngineScalingPoint {
  engineCount: number;
  executionModel: "worker-threads" | "in-process";
  jobsCompleted: number;
  totalInstructions: number;
  totalCycles: number;
  elapsedMs: number;
  aggregateInsnsPerSec: number;
  perEngineInsnsPerSec: number;
  aggregateCyclesPerSec: number;
  aggregateJunctionEvalsPerSec: number;
  speedupVs1Engine: number;
  scalingEfficiency: number;
  headroomPct: number;
  totalResidentHostBytes: number;
  processRssBytes: number;
  allVerified: boolean;
}

export interface ElasticScalingReport {
  schema: "aquarius.elastic-scaling-receipt.v1";
  timestamp: string;
  host: {
    platform: string;
    arch: string;
    cpus: number;
    totalHostMemBytes: number;
    freeHostMemBytes: number;
  };
  dagAnalysis: Rv32DagScheduleAnalysis;
  singleMachine: SingleMachineLatencyMeasurement;
  multiEngineScaling: {
    engineCountsTested: number[];
    points: EngineScalingPoint[];
    peakAggregateInsnsPerSec: number;
    peakEngineCount: number;
    economicKneeEngines: number;
    economicKneeReason: string;
    throughputOptimumEngines: number;
    chosenOperatingPoint: {
      policy: "peak-sustained-useful-throughput";
      engineCount: number;
      aggregateInsnsPerSec: number;
      scalingEfficiency: number;
      reason: string;
    };
    saturationPointEngines: number;
    saturationReason: string;
    bottleneckClassification:
      | "cpu-core-saturation"
      | "js-main-thread-serialization"
      | "memory-bandwidth"
      | "frame-budget-headroom"
      | "host-memory-ceiling";
  };
}

export interface OperatingPointAnalysis {
  economicKneePoint: EngineScalingPoint;
  economicKneeReason: string;
  throughputOptimumPoint: EngineScalingPoint;
  throughputOptimumReason: string;
}

/**
 * Separate the per-engine marginal efficiency knee (`scalingEfficiency < 0.65`)
 * from the peak sustained useful throughput operating point (`PERFORMANCE-POLICY-007.md` §3).
 * Never stops scaling at the 0.65 efficiency knee while aggregate useful throughput
 * continues increasing materially within interactive headroom limits.
 */
export function selectThroughputOperatingPoint(
  points: readonly EngineScalingPoint[],
  logicalCpus = os.cpus().length
): OperatingPointAnalysis {
  if (points.length === 0) {
    throw new Error("selectThroughputOperatingPoint requires at least one scaling point");
  }

  let peakPoint = points[0];
  for (const p of points) {
    if (p.allVerified && p.aggregateInsnsPerSec > peakPoint.aggregateInsnsPerSec) {
      peakPoint = p;
    }
  }

  let economicKneePoint = peakPoint;
  let economicKneeReason =
    `Linear/high-efficiency scaling maintained through ${peakPoint.engineCount} engines ` +
    `(${peakPoint.aggregateInsnsPerSec} insns/s, efficiency=${peakPoint.scalingEfficiency})`;
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    const cur = points[i];
    if (cur.scalingEfficiency < 0.65 || cur.aggregateInsnsPerSec <= prev.aggregateInsnsPerSec * 1.05) {
      economicKneePoint = prev;
      economicKneeReason =
        `Per-engine efficiency knee at ${prev.engineCount} engines (${prev.aggregateInsnsPerSec} insns/s): ` +
        `efficiency=${cur.scalingEfficiency} at ${cur.engineCount} engines (host ${logicalCpus} logical CPUs)`;
      break;
    }
  }

  let throughputOptimumPoint = points[0];
  for (let i = 1; i < points.length; i++) {
    const cur = points[i];
    if (!cur.allVerified) continue;
    // Advance operating point whenever aggregate useful throughput increases by >3%
    // and interactive dispatch headroom has not collapsed.
    if (
      cur.aggregateInsnsPerSec > throughputOptimumPoint.aggregateInsnsPerSec * 1.03 &&
      cur.headroomPct > 0
    ) {
      throughputOptimumPoint = cur;
    }
  }
  if (peakPoint.allVerified && peakPoint.headroomPct > 0) {
    if (peakPoint.aggregateInsnsPerSec > throughputOptimumPoint.aggregateInsnsPerSec * 1.03) {
      throughputOptimumPoint = peakPoint;
    }
  }

  const throughputOptimumReason =
    throughputOptimumPoint.engineCount > economicKneePoint.engineCount
      ? `Chose ${throughputOptimumPoint.engineCount} engines (${throughputOptimumPoint.aggregateInsnsPerSec} insns/s) ` +
        `over ${economicKneePoint.engineCount}-engine efficiency knee (${economicKneePoint.aggregateInsnsPerSec} insns/s) ` +
        `per PERFORMANCE-POLICY-007 peak sustained useful throughput policy`
      : `Peak sustained useful throughput reached at ${throughputOptimumPoint.engineCount} engines ` +
        `(${throughputOptimumPoint.aggregateInsnsPerSec} insns/s, headroom=${throughputOptimumPoint.headroomPct}%)`;

  return {
    economicKneePoint,
    economicKneeReason,
    throughputOptimumPoint,
    throughputOptimumReason,
  };
}

export interface MeasureElasticScalingOptions {
  runtimeDir?: string;
  codecFamily?: "pass_h" | "pass_d";
  engineCounts?: number[];
  singleBootInsns?: number;
  batchFibIters?: number;
  executionModel?: "worker-threads" | "in-process";
}

/**
 * Measure single-machine cold-boot latency + DAG critical path vs `1, 2, 4, 8`
 * independent RV32 particle engine aggregate throughput, recording saturation point,
 * headroom %, resident host bytes, and bottleneck classification.
 */
export async function measureElasticScaling(
  opts: MeasureElasticScalingOptions = {}
): Promise<ElasticScalingReport> {
  const runtimeDir = opts.runtimeDir ?? resolveDefaultRuntimeDir();
  const codecFamily = opts.codecFamily ?? "pass_h";
  const engineCounts = opts.engineCounts ?? [1, 2, 4, 8];
  const singleBootInsns = opts.singleBootInsns ?? 200;
  const batchFibIters = opts.batchFibIters ?? 8;
  const executionModel = opts.executionModel ?? "worker-threads";

  // 1. Intra-machine DAG critical path & contraction analysis
  const ir = loadCanonicalIrFromDir(join(runtimeDir, "fixtures", "rv32-ir"), true);
  const dagAnalysis = analyzeRv32DagSchedule(ir);

  // 2. Single-machine cold-boot latency via unified runtime contract
  const boot = runtime.loadFrozenBootAssets(runtimeDir);
  const inst = await runtime.create(
    { backend: "cpu-particle", codecFamily, mode: "coordinate", runtimeDir },
    { erasureMode: "discard-labeled", defaultGuestRamBytes: 16 * MIB }
  );
  inst.loadKernel(boot.image, boot.dtb, boot.fetchMs);
  inst.resetCold();
  const adv = inst.advance({ maxInstructions: singleBootInsns });
  const obs = inst.observe();
  const sha200 = inst.computeStateSha256();
  inst.dispose();

  const msPerInsn = adv.elapsedMs / Math.max(1, adv.instructions);
  const msPerCycle = adv.elapsedMs / Math.max(1, adv.cycles);
  const barriersPerCycle = dagAnalysis.totals.levelBarriersPerCycle;

  const singleMachine: SingleMachineLatencyMeasurement = {
    codecFamily,
    mode: "coordinate",
    instructionsExecuted: adv.instructions,
    cyclesExecuted: adv.cycles,
    bootTimings: {
      fetchMs: Number(obs.timings.fetchMs.toFixed(3)),
      compileMs: Number(obs.timings.compileMs.toFixed(3)),
      allocateMs: Number(obs.timings.allocateMs.toFixed(3)),
      loadMs: Number(obs.timings.loadMs.toFixed(3)),
      resetMs: Number(obs.timings.resetMs.toFixed(3)),
      exec200InsnsMs: Number(adv.elapsedMs.toFixed(3)),
      tBootSampleMs: Number(
        (
          obs.timings.fetchMs +
          obs.timings.compileMs +
          obs.timings.allocateMs +
          obs.timings.loadMs +
          obs.timings.resetMs +
          adv.elapsedMs
        ).toFixed(3)
      ),
    },
    msPerInstruction: Number(msPerInsn.toFixed(4)),
    msPerCycle: Number(msPerCycle.toFixed(4)),
    insnsPerSec: Math.round((adv.instructions / Math.max(0.05, adv.elapsedMs)) * 1000),
    usPerCombinationalBarrier: Number(((msPerCycle * 1000) / barriersPerCycle).toFixed(3)),
    stateSha256AtInsn200: sha200,
    residentHostBytes: obs.memory.measuredResidentHostBytes,
    allocatedPages: obs.memory.allocatedPages,
    allocatedParticles: obs.counts.totalAllocatedParticles,
  };

  // 3. Multi-engine aggregate throughput sweep across 1, 2, 4, 8 independent engines
  const points: EngineScalingPoint[] = [];
  const baseBudgetMs = classifyElasticDeviceProfile().cpuSliceBudgetMs;
  let baseline1EngineInsnsPerSec = 0;

  for (const count of engineCounts) {
    const jobs: Rv32BatchJob[] = [];
    for (let i = 0; i < count; i++) {
      const built = buildRv32MiniProgram({
        seedA: i,
        seedB: i + 1,
        iterations: batchFibIters,
      });
      jobs.push({
        id: `rv32-eng-${count}-job-${i}`,
        programBytes: built.programBytes,
        maxInstructions: built.expectedMaxInstructions,
        expectedX10: built.expectedX10,
        expectedUartByte: built.expectedUartByte,
      });
    }

    const t0 = performance.now();
    let results: Rv32BatchJobResult[];
    if (executionModel === "worker-threads") {
      results = await Promise.all(
        jobs.map((job, idx) =>
          runWorkerThreadRv32Job({
            runtimeDir,
            codecFamily,
            mode: "coordinate",
            jobs: [job],
            engineIndex: idx,
          }).then((arr) => arr[0])
        )
      );
    } else {
      const codec = createCodecFromFixtures(runtimeDir, codecFamily, "coordinate");
      results = [];
      for (let i = 0; i < jobs.length; i++) {
        const m = new ParticleRv32Machine({ ir, coreCodec: codec });
        results.push(runRv32JobOnMachine(m, jobs[i], i));
        m.dispose();
      }
    }
    const elapsedMs = Math.max(0.05, performance.now() - t0);
    const totalInsns = results.reduce((acc, r) => acc + r.instructions, 0);
    const totalCycles = results.reduce((acc, r) => acc + r.cycles, 0);
    const aggregateInsnsPerSec = Math.round((totalInsns / elapsedMs) * 1000);
    const aggregateCyclesPerSec = Math.round((totalCycles / elapsedMs) * 1000);
    const perCycleJ =
      ir.manifest.counts.total_core_junctions + ir.manifest.memory.evals_per_word_read;
    const aggregateJunctionEvalsPerSec = Math.round(((totalCycles * perCycleJ) / elapsedMs) * 1000);

    if (count === engineCounts[0]) {
      baseline1EngineInsnsPerSec = aggregateInsnsPerSec;
    }
    const speedupVs1 = Number(
      (aggregateInsnsPerSec / Math.max(1, baseline1EngineInsnsPerSec)).toFixed(3)
    );
    const scalingEfficiency = Number((speedupVs1 / count).toFixed(3));
    const perEngineElapsedAvg =
      results.reduce((acc, r) => acc + r.elapsedMs, 0) / Math.max(1, results.length);
    const perInsnAvgMs = perEngineElapsedAvg / Math.max(1, totalInsns / count);
    const headroomPct = computeHeadroomPct(perInsnAvgMs, baseBudgetMs);
    const totalResidentHostBytes = results.reduce((acc, r) => acc + r.residentHostBytes, 0);

    points.push({
      engineCount: count,
      executionModel,
      jobsCompleted: results.length,
      totalInstructions: totalInsns,
      totalCycles,
      elapsedMs: Number(elapsedMs.toFixed(2)),
      aggregateInsnsPerSec,
      perEngineInsnsPerSec: Math.round(aggregateInsnsPerSec / count),
      aggregateCyclesPerSec,
      aggregateJunctionEvalsPerSec,
      speedupVs1Engine: speedupVs1,
      scalingEfficiency,
      headroomPct,
      totalResidentHostBytes,
      processRssBytes: process.memoryUsage().rss,
      allVerified: results.every((r) => r.matchedExpectation),
    });
  }

  // 4. Determine economic efficiency knee vs peak sustained useful throughput optimum
  const cpus = os.cpus().length;
  const opAnalysis = selectThroughputOperatingPoint(points, cpus);
  const peakPoint = opAnalysis.throughputOptimumPoint;
  const saturationPoint = opAnalysis.throughputOptimumPoint.engineCount;
  const saturationReason = opAnalysis.throughputOptimumReason;

  const bottleneckClassification: ElasticScalingReport["multiEngineScaling"]["bottleneckClassification"] =
    executionModel === "in-process"
      ? "js-main-thread-serialization"
      : peakPoint.headroomPct < 15
        ? "frame-budget-headroom"
        : "cpu-core-saturation";

  return {
    schema: "aquarius.elastic-scaling-receipt.v1",
    timestamp: new Date().toISOString(),
    host: {
      platform: process.platform,
      arch: process.arch,
      cpus,
      totalHostMemBytes: os.totalmem(),
      freeHostMemBytes: os.freemem(),
    },
    dagAnalysis,
    singleMachine,
    multiEngineScaling: {
      engineCountsTested: [...engineCounts],
      points,
      peakAggregateInsnsPerSec: Math.max(...points.map((p) => p.aggregateInsnsPerSec)),
      peakEngineCount: points.reduce((best, p) =>
        p.aggregateInsnsPerSec > best.aggregateInsnsPerSec ? p : best
      ).engineCount,
      economicKneeEngines: opAnalysis.economicKneePoint.engineCount,
      economicKneeReason: opAnalysis.economicKneeReason,
      throughputOptimumEngines: opAnalysis.throughputOptimumPoint.engineCount,
      chosenOperatingPoint: {
        policy: "peak-sustained-useful-throughput",
        engineCount: opAnalysis.throughputOptimumPoint.engineCount,
        aggregateInsnsPerSec: opAnalysis.throughputOptimumPoint.aggregateInsnsPerSec,
        scalingEfficiency: opAnalysis.throughputOptimumPoint.scalingEfficiency,
        reason: opAnalysis.throughputOptimumReason,
      },
      saturationPointEngines: saturationPoint,
      saturationReason,
      bottleneckClassification,
    },
  };
}

export interface ProfileOperatingComparisonRow {
  readonly profileId: string;
  readonly codecFamily: "pass_h" | "pass_d";
  readonly scheduleMode: Rv32ScheduleMode;
  readonly bitsPerParticle: number;
  readonly particlesPerWord32: number;
  readonly minSafetyMargin: number;
  readonly instructionsExecuted: number;
  readonly cyclesExecuted: number;
  readonly elapsedMs: number;
  readonly usefulInsnsPerSec: number;
  readonly residentMemoryBytes: number;
  readonly stateSha256: string;
  readonly exactCanonicalMatch: boolean;
}

export interface WorkloadOperatingComparisonReport {
  readonly schema: "aquarius.operating-point-comparison.v1";
  readonly policy: "peak-sustained-useful-throughput";
  readonly workloadDescription: string;
  readonly profileComparison: ProfileOperatingComparisonRow[];
  readonly engineScalingComparison: {
    readonly engineCountsTested: number[];
    readonly points: EngineScalingPoint[];
    readonly economicKneeEngines: number;
    readonly economicKneeInsnsPerSec: number;
    readonly throughputOptimumEngines: number;
    readonly throughputOptimumInsnsPerSec: number;
  };
  readonly chosenOperatingPoint: {
    readonly profileId: string;
    readonly codecFamily: "pass_h" | "pass_d";
    readonly scheduleMode: Rv32ScheduleMode;
    readonly engineCountForBatch: number;
    readonly singleMachineEngines: 1;
    readonly usefulInsnsPerSecSingle: number;
    readonly usefulInsnsPerSecBatch: number;
    readonly residentMemoryBytes: number;
    readonly reason: string;
  };
}

/**
 * Execute the exact same workload across verified density/schedule profiles
 * (`pass_h:a0-contracted-lut3`, `pass_d:a0-contracted-lut3`, `pass_h:levelized-nand`)
 * and engine counts (`1, 2, 4, 8`), measuring useful work/s, latency, and resident
 * memory cost, and reporting the chosen operating point and why
 * (`PERFORMANCE-POLICY-007.md` Acceptance).
 */
export async function compareWorkloadOperatingPoints(opts?: {
  runtimeDir?: string;
  bootInstructions?: number;
  engineCounts?: number[];
  batchFibIters?: number;
  executionModel?: "worker-threads" | "in-process";
}): Promise<WorkloadOperatingComparisonReport> {
  const runtimeDir = opts?.runtimeDir ?? resolveDefaultRuntimeDir();
  const bootInstructions = opts?.bootInstructions ?? 200;
  const engineCounts = opts?.engineCounts ?? [1, 2, 4, 8];
  const batchFibIters = opts?.batchFibIters ?? 8;
  const executionModel = opts?.executionModel ?? "worker-threads";

  const ir = loadCanonicalIrFromDir(join(runtimeDir, "fixtures", "rv32-ir"), true);
  const geom = loadFixturesFromDir(join(runtimeDir, "fixtures", "geometry"));
  const boot = runtime.loadFrozenBootAssets(runtimeDir);
  const passH = createPassHWordCodec(geom.passH, {
    bp: 18,
    bl: 20,
    ks: 65536,
    useVessel: true,
    mode: "coordinate",
  }) as ParticleWordCodec;
  const passD = createPassDWordCodec(geom.passD, { mode: "coordinate" }) as ParticleWordCodec;

  const configs: Array<{
    profileId: string;
    codecFamily: "pass_h" | "pass_d";
    codec: ParticleWordCodec;
    scheduleMode: Rv32ScheduleMode;
    minMargin: number;
  }> = [
    {
      profileId: "cpu-particle:pass_h:a0-contracted-lut3",
      codecFamily: "pass_h",
      codec: passH,
      scheduleMode: "a0-contracted-lut3",
      minMargin: 11.84,
    },
    {
      profileId: "cpu-particle:pass_d:a0-contracted-lut3",
      codecFamily: "pass_d",
      codec: passD,
      scheduleMode: "a0-contracted-lut3",
      minMargin: 16.0,
    },
    {
      profileId: "cpu-particle:pass_h:levelized-nand",
      codecFamily: "pass_h",
      codec: passH,
      scheduleMode: "levelized-nand",
      minMargin: 11.84,
    },
  ];

  let canonicalSha: string | null = null;
  const profileComparison: ProfileOperatingComparisonRow[] = [];

  for (const cfg of configs) {
    const machine = new ParticleRv32Machine({
      ir,
      coreCodec: cfg.codec,
      memoryCodec: cfg.codec,
      erasureMode: "discard-labeled",
      scheduleMode: cfg.scheduleMode,
      packedLatches: cfg.scheduleMode === "a0-contracted-lut3",
    });
    machine.loadKernel(boot.image, boot.dtb);
    machine.resetCold();
    const adv = machine.advance({ maxInstructions: bootInstructions });
    const sha = machine.computeStateSha256();
    if (canonicalSha === null) canonicalSha = sha;
    const obs = machine.observe();
    machine.dispose();

    const elapsedMs = Math.max(0.05, adv.elapsedMs);
    profileComparison.push({
      profileId: cfg.profileId,
      codecFamily: cfg.codecFamily,
      scheduleMode: cfg.scheduleMode,
      bitsPerParticle: obs.memory.bitsPerParticle,
      particlesPerWord32: obs.memory.particlesPerWord32,
      minSafetyMargin: cfg.minMargin,
      instructionsExecuted: adv.instructions,
      cyclesExecuted: adv.cycles,
      elapsedMs: Number(elapsedMs.toFixed(3)),
      usefulInsnsPerSec: Math.round((adv.instructions / elapsedMs) * 1000),
      residentMemoryBytes: obs.memory.measuredResidentHostBytes,
      stateSha256: sha,
      exactCanonicalMatch: sha === canonicalSha,
    });
  }

  const measuredMap: Record<string, number> = {};
  for (const row of profileComparison) {
    measuredMap[row.profileId] = row.usefulInsnsPerSec;
  }

  const sel = selectAdaptiveOperatingProfile({
    workloadKind: "cold-boot",
    availableBackends: ["cpu-particle"],
    requestedGuestRamBytes: 16 * MIB,
    measuredThroughputByProfileId: measuredMap,
  });

  const chosenRow =
    profileComparison.find((r) => r.profileId === sel.chosenProfile.id) ?? profileComparison[0];

  const scaling = await measureElasticScaling({
    runtimeDir,
    codecFamily: chosenRow.codecFamily,
    engineCounts,
    singleBootInsns: bootInstructions,
    batchFibIters,
    executionModel,
  });

  const kneePoint =
    scaling.multiEngineScaling.points.find(
      (p) => p.engineCount === scaling.multiEngineScaling.economicKneeEngines
    ) ?? scaling.multiEngineScaling.points[0];
  const optPoint =
    scaling.multiEngineScaling.points.find(
      (p) => p.engineCount === scaling.multiEngineScaling.throughputOptimumEngines
    ) ?? scaling.multiEngineScaling.points[scaling.multiEngineScaling.points.length - 1];

  return {
    schema: "aquarius.operating-point-comparison.v1",
    policy: "peak-sustained-useful-throughput",
    workloadDescription: `Linux 6.5.12 ${bootInstructions}-instruction cold-boot prefix + RV32 Fibonacci multi-engine batch (${engineCounts.join("/")})`,
    profileComparison,
    engineScalingComparison: {
      engineCountsTested: scaling.multiEngineScaling.engineCountsTested,
      points: scaling.multiEngineScaling.points,
      economicKneeEngines: kneePoint.engineCount,
      economicKneeInsnsPerSec: kneePoint.aggregateInsnsPerSec,
      throughputOptimumEngines: optPoint.engineCount,
      throughputOptimumInsnsPerSec: optPoint.aggregateInsnsPerSec,
    },
    chosenOperatingPoint: {
      profileId: chosenRow.profileId,
      codecFamily: chosenRow.codecFamily,
      scheduleMode: chosenRow.scheduleMode,
      engineCountForBatch: optPoint.engineCount,
      singleMachineEngines: 1,
      usefulInsnsPerSecSingle: chosenRow.usefulInsnsPerSec,
      usefulInsnsPerSecBatch: optPoint.aggregateInsnsPerSec,
      residentMemoryBytes: chosenRow.residentMemoryBytes,
      reason: `${sel.reason}; ${scaling.multiEngineScaling.chosenOperatingPoint.reason}`,
    },
  };
}
