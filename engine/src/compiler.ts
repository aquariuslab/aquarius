/**
 * Aquarius Common Mathematical Compiler Bridge (`src/compiler.ts`)
 *
 * Exposes synchronous `compileApplicationPipeline` and async `executeCompiledPipeline`
 * from the top-level `aquarius` package while keeping `src/` self-contained for `tsc`
 * (`rootDir: "./src"`) and delegating hardware execution to `runtime/src/aquariusCompiler.ts`.
 */
import { pathToFileURL } from "node:url";
import { resolveRuntimeDir } from "./localServer.ts";

export type ApplicationOpSpec =
  | {
      readonly kind: "fibonacci-recurrence-mod256";
      readonly ticks: number;
    }
  | {
      readonly kind: "crt-modular-transition";
      readonly moduli?: readonly [number, number, number];
      readonly deltas?: readonly [number, number, number];
      readonly steps: bigint | number | string;
      readonly useVessel?: boolean;
    }
  | {
      readonly kind: "gray-stride-conjugacy";
      readonly oddStride: number;
    }
  | {
      readonly kind: "a17-phase-exchange-12ch";
      readonly phaseTable8?: readonly number[];
      readonly controlMasks3?: readonly [number, number, number];
    }
  | {
      readonly kind: "observe-5d-geometry";
    }
  | {
      readonly kind: "host-scalar-map";
      readonly name: string;
      readonly fn?: (value: number, index: number) => number;
    }
  | {
      readonly kind: "unsupported-noncommuting-op";
      readonly name: string;
      readonly reason?: string;
    };

export interface CompilerInputBatch {
  readonly count: number;
  readonly initialWords?: Uint32Array | readonly number[];
  readonly z?: Uint32Array | readonly number[];
  readonly rho?: Uint32Array | readonly number[];
  readonly phi?: Uint32Array | readonly number[];
  readonly vessel?: Uint8Array | readonly number[];
  readonly phaseTargetInit12?: Uint16Array | readonly number[];
}

export interface LoweredStagePlan {
  readonly stageIndex: number;
  readonly target: "aquarius-stacked-v2" | "host-native-fallback";
  readonly theoremBasis: readonly string[];
  readonly fusedOps: readonly string[];
  readonly reason: string;
  readonly observationCutMaterialized: boolean;
  readonly avoidedIntermediateEncodeDecodeOps: number;
  readonly parameters?: {
    readonly fibTicks: number;
    readonly crtModuli: readonly [number, number, number];
    readonly crtDeltas: readonly [number, number, number];
    readonly crtSteps: string;
    readonly oddStride: number;
    readonly useVessel: boolean;
    readonly retainGeometry: boolean;
  };
}

export interface AquariusCompilationPlan {
  readonly schema: "aquarius.compiler-lowering-plan.v1";
  readonly eligibleOpCount: number;
  readonly fallbackHostOpCount: number;
  readonly fusedDispatchCount: number;
  readonly paddedElementCount: number;
  readonly callerElementCount: number;
  readonly stages: readonly LoweredStagePlan[];
  readonly rawOps: readonly ApplicationOpSpec[];
}

export interface CompiledApplicationResult {
  readonly schema: "aquarius.compiled-execution.v1";
  readonly plan: AquariusCompilationPlan;
  readonly count: number;
  readonly fibOut: Uint16Array;
  readonly zOut: Uint32Array;
  readonly rhoOut: Uint32Array;
  readonly phiOut: Uint32Array;
  readonly vesselOut: Uint8Array;
  readonly gray20Out: Uint32Array;
  readonly phase12Out: Uint16Array;
  readonly hostAuxOut: Float64Array | null;
  readonly geometry5dFloats: Float32Array | null;
  readonly aquariusExecutions: readonly Record<string, unknown>[];
}

const DEFAULT_CRT_MODULI: readonly [number, number, number] = [1048571, 262139, 1048573];
const DEFAULT_CRT_DELTAS: readonly [number, number, number] = [17, 29, 43];
const DEFAULT_FIB_TICKS = 256;

function gcdU32Local(a: number, b: number): number {
  let x = a >>> 0;
  let y = b >>> 0;
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x >>> 0;
}

function toBigStepsLocal(v: bigint | number | string): bigint {
  if (typeof v === "bigint") return v;
  if (typeof v === "number") return BigInt(Math.trunc(v));
  return BigInt(v.trim());
}

export function compileApplicationPipeline(
  ops: readonly ApplicationOpSpec[],
  callerCount: number
): AquariusCompilationPlan {
  if (!Number.isInteger(callerCount) || callerCount < 1 || callerCount > 16_777_216) {
    throw new Error(`Invalid callerCount ${callerCount}; expected integer in [1, 16777216]`);
  }
  const paddedElementCount = Math.max(32, (callerCount + 31) & ~31);
  const stages: LoweredStagePlan[] = [];

  let eligibleOpCount = 0;
  let fallbackHostOpCount = 0;
  let fusedDispatchCount = 0;

  let accOpen = false;
  let accOps: string[] = [];
  let accTheorems = new Set<string>();
  let accTicks = 0;
  let accSteps = 0n;
  let accModuli: [number, number, number] = [...DEFAULT_CRT_MODULI];
  let accDeltas: [number, number, number] = [...DEFAULT_CRT_DELTAS];
  let accStride = 1;
  let hasStride = false;
  let accUseVessel = true;
  let accObserveGeom = false;
  let avoidedEncodeDecode = 0;

  const flushAcc = () => {
    if (!accOpen) return;
    const finalTicks = accTicks > 0 ? accTicks : DEFAULT_FIB_TICKS;
    const finalSteps = accSteps > 0n ? accSteps : 0n;
    const finalStride = hasStride ? accStride : 1;
    accTheorems.add("A0-quotient-contraction");
    stages.push({
      stageIndex: stages.length,
      target: "aquarius-stacked-v2",
      theoremBasis: Array.from(accTheorems),
      fusedOps: [...accOps],
      reason: accObserveGeom
        ? "Fused commuting recurrence/CRT/Gray/A17 spine; 5D geometry materialized once at terminal observation cut."
        : "Fused commuting recurrence/CRT/Gray/A17 spine; Theorem A0 suppresses intermediate 5D FP32 encode/decode.",
      observationCutMaterialized: accObserveGeom,
      avoidedIntermediateEncodeDecodeOps: avoidedEncodeDecode + (accObserveGeom ? 0 : 2),
      parameters: {
        fibTicks: finalTicks,
        crtModuli: [...accModuli],
        crtDeltas: [...accDeltas],
        crtSteps: finalSteps.toString(),
        oddStride: finalStride,
        useVessel: accUseVessel,
        retainGeometry: accObserveGeom,
      },
    });
    fusedDispatchCount++;
    accOpen = false;
    accOps = [];
    accTheorems = new Set<string>();
    accTicks = 0;
    accSteps = 0n;
    accModuli = [...DEFAULT_CRT_MODULI];
    accDeltas = [...DEFAULT_CRT_DELTAS];
    accStride = 1;
    hasStride = false;
    accUseVessel = true;
    accObserveGeom = false;
    avoidedEncodeDecode = 0;
  };

  for (const op of ops) {
    if (op.kind === "fibonacci-recurrence-mod256") {
      if (!Number.isInteger(op.ticks) || op.ticks < 0) {
        flushAcc();
        fallbackHostOpCount++;
        stages.push({
          stageIndex: stages.length,
          target: "host-native-fallback",
          theoremBasis: [],
          fusedOps: [op.kind],
          reason: `Negative or non-integer recurrence ticks (${String(op.ticks)}) routed to host fallback.`,
          observationCutMaterialized: false,
          avoidedIntermediateEncodeDecodeOps: 0,
        });
        continue;
      }
      if (accOpen) avoidedEncodeDecode += 2;
      accOpen = true;
      accOps.push(`fibonacci-recurrence-mod256(${op.ticks})`);
      accTheorems.add("A10-pisano384-lut3-contraction");
      accTicks += op.ticks;
      eligibleOpCount++;
      continue;
    }

    if (op.kind === "crt-modular-transition") {
      const m = op.moduli ?? accModuli;
      const d = op.deltas ?? accDeltas;
      const coprime =
        m[0] >= 2 && m[0] <= 1_048_576 &&
        m[1] >= 2 && m[1] <= 262_144 &&
        m[2] >= 2 && m[2] <= 1_048_576 &&
        gcdU32Local(m[0], m[1]) === 1 &&
        gcdU32Local(m[0], m[2]) === 1 &&
        gcdU32Local(m[1], m[2]) === 1;
      let st = 0n;
      let stepsOk = true;
      try {
        st = toBigStepsLocal(op.steps);
        if (st < 0n || st > 0xffff_ffff_ffff_ffffn) stepsOk = false;
      } catch {
        stepsOk = false;
      }
      const compatibleWithOpen =
        !accOpen ||
        accSteps === 0n ||
        (accModuli[0] === m[0] &&
          accModuli[1] === m[1] &&
          accModuli[2] === m[2] &&
          accDeltas[0] === d[0] &&
          accDeltas[1] === d[1] &&
          accDeltas[2] === d[2]);

      if (!coprime || !stepsOk) {
        flushAcc();
        fallbackHostOpCount++;
        stages.push({
          stageIndex: stages.length,
          target: "host-native-fallback",
          theoremBasis: [],
          fusedOps: [`crt-modular-transition(${String(op.steps)})`],
          reason: !coprime
            ? `Moduli [${m.join(",")}] are non-coprime or exceed disc-layer bounds; preserved on host.`
            : `CRT step count ${String(op.steps)} exceeds uint64; preserved on host.`,
          observationCutMaterialized: false,
          avoidedIntermediateEncodeDecodeOps: 0,
        });
        continue;
      }

      if (!compatibleWithOpen) flushAcc();
      if (accOpen) avoidedEncodeDecode += 2;
      accOpen = true;
      accModuli = [m[0], m[1], m[2]];
      accDeltas = [d[0], d[1], d[2]];
      if (accSteps + st > 0xffff_ffff_ffff_ffffn) {
        flushAcc();
        accOpen = true;
        accModuli = [m[0], m[1], m[2]];
        accDeltas = [d[0], d[1], d[2]];
      }
      accSteps += st;
      if (op.useVessel !== undefined) accUseVessel = op.useVessel;
      accOps.push(`crt-modular-transition(steps=${st.toString()})`);
      accTheorems.add("A18c-prime-crt-conjugacy");
      eligibleOpCount++;
      continue;
    }

    if (op.kind === "gray-stride-conjugacy") {
      if (!Number.isInteger(op.oddStride) || op.oddStride < 1 || (op.oddStride & 1) === 0) {
        flushAcc();
        fallbackHostOpCount++;
        stages.push({
          stageIndex: stages.length,
          target: "host-native-fallback",
          theoremBasis: [],
          fusedOps: [`gray-stride-conjugacy(${String(op.oddStride)})`],
          reason: `Even stride ${String(op.oddStride)} is non-invertible over Z/2^20; routed to host fallback.`,
          observationCutMaterialized: false,
          avoidedIntermediateEncodeDecodeOps: 0,
        });
        continue;
      }
      if (hasStride) flushAcc();
      if (accOpen) avoidedEncodeDecode += 1;
      accOpen = true;
      hasStride = true;
      accStride = op.oddStride >>> 0;
      accOps.push(`gray-stride-conjugacy(${accStride})`);
      accTheorems.add("A18c-m1-gray-bijection");
      eligibleOpCount++;
      continue;
    }

    if (op.kind === "a17-phase-exchange-12ch") {
      if (accOpen) avoidedEncodeDecode += 1;
      accOpen = true;
      accOps.push("a17-phase-exchange-12ch");
      accTheorems.add("A17-s3-compute-copy-uncompute");
      eligibleOpCount++;
      continue;
    }

    if (op.kind === "observe-5d-geometry") {
      accOpen = true;
      accObserveGeom = true;
      accOps.push("observe-5d-geometry");
      accTheorems.add("A0-terminal-observation-cut");
      eligibleOpCount++;
      flushAcc();
      continue;
    }

    flushAcc();
    fallbackHostOpCount++;
    stages.push({
      stageIndex: stages.length,
      target: "host-native-fallback",
      theoremBasis: [],
      fusedOps: [op.kind === "host-scalar-map" ? `host-scalar-map:${op.name}` : `unsupported:${op.name}`],
      reason:
        op.kind === "host-scalar-map"
          ? `Explicit host operation '${op.name}' preserved on native OS CPU.`
          : op.reason ?? `Operation '${op.name}' lacks proven reversible/CRT commutation; executed on host CPU.`,
      observationCutMaterialized: false,
      avoidedIntermediateEncodeDecodeOps: 0,
    });
  }

  flushAcc();

  return {
    schema: "aquarius.compiler-lowering-plan.v1",
    eligibleOpCount,
    fallbackHostOpCount,
    fusedDispatchCount,
    paddedElementCount,
    callerElementCount: callerCount,
    stages,
    rawOps: [...ops],
  };
}

export async function loadAquariusCompiler(runtimeDirOverride?: string) {
  const runtimeDir = resolveRuntimeDir(runtimeDirOverride);
  const compUrl = pathToFileURL(`${runtimeDir}/src/aquariusCompiler.ts`).href;
  return await import(compUrl);
}

export async function executeCompiledPipeline(
  plan: AquariusCompilationPlan,
  input: CompilerInputBatch,
  opts?: {
    backend?: "auto" | "metal" | "cuda" | "webgpu" | "cpu-particle" | "cpu-reference";
    allowFallback?: boolean;
    executionMode?: "fused-common-spine" | "literal-reversible-network";
    runtimeDir?: string;
    metalHostBinaryPath?: string;
    cudaHostBinaryPath?: string;
    phaseTable8?: readonly number[];
    phaseControlMasks3?: readonly [number, number, number];
  }
): Promise<CompiledApplicationResult> {
  const mod = await loadAquariusCompiler(opts?.runtimeDir);
  return await mod.executeCompiledPipeline(plan, input, opts);
}
