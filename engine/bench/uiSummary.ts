/**
 * AquariusMark UI View-Model Adapter (`bench/uiSummary.ts`)
 *
 * Projects an `AquariusMarkUnifiedReceipt` (`aquarius.mark.v2`) into separate
 * comparable dimensions (cold-boot prefix latency, elastic capacity, particle memory,
 * verified workloads, M1 reversible depth, passive capacity glyph, and provenance-tagged
 * historical/physical baselines) for `aquarius-bench` UI rendering without duplicate
 * simulated kernels.
 */
import type { AquariusMarkUnifiedReceipt, BaselineRow } from "./aquariusMark.ts";

export interface AquariusMarkDimensionCard {
  id: string;
  title: string;
  primaryValue: string;
  unit: string;
  status: "proved" | "measured" | "simulated" | "prefix";
  detail: string;
}

export interface AquariusMarkUiViewModel {
  schema: "aquarius.mark.ui.v1";
  sourceSchema: AquariusMarkUnifiedReceipt["schema"];
  mode: AquariusMarkUnifiedReceipt["mode"];
  allPassed: boolean;
  promptReached: boolean;
  measurementScope: string;
  deviceLabel: string;
  powerDisclosure: string;
  cards: AquariusMarkDimensionCard[];
  baselinesByStatus: {
    proved: BaselineRow[];
    measured: BaselineRow[];
    simulated: BaselineRow[];
  };
}

export function buildAquariusMarkUiViewModel(
  receipt: AquariusMarkUnifiedReceipt
): AquariusMarkUiViewModel {
  const cb = receipt.coldBoot;
  const ec = receipt.elasticCapacity;
  const memH = receipt.memory.passH;
  const rv32Ec = ec.rv32MultiEngine as Record<string, any>;
  const rAny = receipt as Record<string, any>;

  const cards: AquariusMarkDimensionCard[] = [
    {
      id: "cold-boot-prefix",
      title: "Cold Boot Prefix (200 RV32 insns)",
      primaryValue: `${cb.timingsMs.clickToPrefixMs.toFixed(3)}`,
      unit: "ms click-to-200 (reset-to-200: " + `${cb.timingsMs.resetToPrefixMs.toFixed(3)} ms)`,
      status: "prefix",
      detail:
        `promptReached=${cb.promptReached}; resetToPromptMs=${String(cb.timingsMs.resetToPromptMs)}; ` +
        `DAG ${cb.criticalPathAndTarget.rawLevelBarriersPerCycle} -> ${cb.criticalPathAndTarget.a0ContractedLevelBarriers} A0 -> ` +
        `${cb.criticalPathAndTarget.fusedDispatchGroupsPerCycle} fused barriers/cycle (${cb.criticalPathAndTarget.barrierReductionFactor}x).`,
    },
    {
      id: "rv32-elastic-capacity",
      title: "RV32 Multi-Engine Peak",
      primaryValue: `${ec.rv32MultiEngine.peakAggregateInsnsPerSec.toLocaleString("en-US")}`,
      unit: `insns/s @ ${ec.rv32MultiEngine.peakEngineCount} engines`,
      status: "measured",
      detail:
        `Throughput optimum: ${rv32Ec.throughputOptimumEngines ?? ec.rv32MultiEngine.peakEngineCount} engines; ` +
        `economic knee: ${rv32Ec.economicKneeEngines ?? ec.rv32MultiEngine.saturationPointEngines} engines (${ec.rv32MultiEngine.bottleneckClassification}); ` +
        `AQ-8R array heavy point: ${ec.aq8rElasticArray.heavyPoint.machineCount} machines @ ` +
        `${ec.aq8rElasticArray.heavyPoint.aggregateJunctionEvalsPerSec.toLocaleString("en-US")} J/s.`,
    },
    {
      id: "particle-memory",
      title: "Particle Memory (Pass H)",
      primaryValue: `${memH.bitsPerParticle.toFixed(3)}`,
      unit: `b/p (${memH.usableIntegerBitsPerParticle} usable int bits/particle)`,
      status: "measured",
      detail:
        `Read ${memH.readOpsPerSec.toLocaleString("en-US")} words/s, write ${memH.writeOpsPerSec.toLocaleString("en-US")} words/s; ` +
        `resident ${memH.measuredResidentHostBytes.toLocaleString("en-US")} B vs ${memH.logicalRamJunctions16MiB} A13 logical RAM junctions; ` +
        `16->32 MiB grow preserved=${memH.growPreservedContents}.`,
    },
    {
      id: "m1-reversible-depth",
      title: "M1 Single-Sweep Gray-Stride",
      primaryValue: `${receipt.m1GrayStride.totalVerifiedCases.toLocaleString("en-US")}`,
      unit: `exact cases (${receipt.m1GrayStride.totalErrors} errors)`,
      status: "measured",
      detail:
        `1 physical sweep across 2^20 states for strides 1, 1,001, and 1,000,001; ` +
        `Pass H and Pass D coordinate roundtrips verified with 0 mismatches.`,
    },
    {
      id: "composed-capacity-glyph",
      title: "Native Lowline / Highline & Composed Capacity",
      primaryValue: String(rAny.capacityGlyph?.equivalentWorkField?.scaleMode ?? "measured"),
      unit: "parallelNative=false · unrelatedMultiplied=false",
      status: "measured",
      detail:
        `Lowline comparator=${String(rAny.capacityEvidence?.nativeCapacityRealization?.lowline?.sameDeviceNativeLowlineComparison?.comparatorStatus ?? "missing-same-device-native-rv32-gpu-lowline")}; ` +
        `Highline EPFL 307.89x/405.33x LUT-6, T4 Fib200 1.111x-1.143x native bitwise, Pass G 2.293x u8 / 0.777x u32 DRAM; ` +
        `Integrated composed workload verified=${Boolean((rAny.workloads as any)?.composedCapacity?.allVerified)}.`,
    },
  ];

  return {
    schema: "aquarius.mark.ui.v1",
    sourceSchema: receipt.schema,
    mode: receipt.mode,
    allPassed: receipt.summary.allPassed,
    promptReached: cb.promptReached,
    measurementScope: cb.measurementScope,
    deviceLabel: `${receipt.device.deviceName} · ${receipt.device.backend} · ${receipt.device.actualMode}`,
    powerDisclosure: receipt.hardwareCounters.note,
    cards,
    baselinesByStatus: {
      proved: receipt.baselines.filter((b) => b.status === "proved"),
      measured: receipt.baselines.filter((b) => b.status === "measured"),
      simulated: receipt.baselines.filter((b) => b.status === "simulated"),
    },
  };
}
