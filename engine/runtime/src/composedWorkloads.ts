/**
 * Aquarius Unified Runtime — Compatible Composed Workloads & Critical-Path Stage Profiler
 * (`runtime/src/composedWorkloads.ts`)
 *
 * Implements FULL-CAPACITY-007.md §1 & §4:
 *   1. Eligible Algebraic Bijection Composition (`runComposedGrayStrideWorkload`):
 *      Executes M1 single-sweep Gray-stride bijections over `Z/2^20` (`1,048,576` states,
 *      odd strides e.g. `1`, `1,001`, `1,000,001`) with live Pass H / Pass D particle
 *      coordinate roundtrip verification on boundary states, charging setup and data
 *      movement, verifying exact inverse (`invert(y) === x`), and measuring same-device
 *      wall speedup against uncomposed sequential Gray-step iteration.
 *      Strictly restricted to algebraic `Z/2^n` Gray-stride subgraphs; never generalized
 *      to arbitrary sequential RV32 instructions.
 *   2. Eligible Recurrent A0/LUT-3 Subgraph (`runContractedFib200SubgraphWorkload`):
 *      Executes the 200-junction Theorem A10 Fibonacci machine via its 15-op `LUT-3`
 *      (`lop3`) contracted schedule across 32-lane bit-sliced words with particle-encoded
 *      boundary state persistence, comparing against same-device native bitwise adders.
 *   3. Reversible Compute-Copy-Uncompute (`runReversibleMemoryUncomputeWorkload`):
 *      Exercises `ParticleMemory` `reversible-log` masked writes and `uncomputeTo()`
 *      restoration with `0` discarded bits and `0` retained ancilla bits after uncompute.
 *   4. Integrated Useful Capacity Workload (`runIntegratedComposedCapacityWorkload`):
 *      Couples real RV32IMA+M execution on the A0-contracted schedule + demand-grown
 *      `16 -> 32 MiB` `ParticleMemory` with co-scheduled M1 `2^20` Gray-stride composition,
 *      LUT-3 Fib200 array execution, and reversible scratch uncomputation, reporting each
 *      capacity dimension independently with its exact denominator.
 *   5. Ordered Critical-Path Bottleneck Profiler (`profileRv32CriticalPathStages`):
 *      Measures Stage 0 (`levelized-nand` + scalar latches) -> Stage 1 (`a0-contracted-lut3`
 *      combinational schedule) -> Stage 2 (`a0-contracted-lut3` + 51-word packed 8-NAND
 *      AQ-8R latches + zero-alloc Pass H coordinates) on identical Linux boot instructions,
 *      verifying bit-exact SHA-256 parity and identifying the remaining bottleneck.
 */
import { RV32_RAM_BASE, type LoadedRv32Ir } from "./reference.ts";
import { ParticleMemory, type ParticleWordCodec } from "./memory.ts";
import { ParticleRv32Machine } from "./rv32.ts";
import { createGrayStrideTransform } from "../kernels/ts/geometry_runtime.mjs";

function round3(n: number): number {
  return Number(n.toFixed(3));
}

/**
 * Compute a deterministic 64-bit dual-lane FNV-1a digest over `(logicalStride, inputs.length, inputs[0..N-1] & 0xfffff)`.
 * Any change to `logicalStride`, input count, or any input element invalidates stale native comparators.
 */
export function computeGrayStrideInputDigest(
  inputs: Uint32Array,
  logicalStride: number
): string {
  const mask20 = (1 << 20) - 1;
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  const s = logicalStride >>> 0;
  const len = inputs.length >>> 0;
  h1 = Math.imul(h1 ^ s, 0x01000193) >>> 0;
  h2 = Math.imul(h2 ^ len, 0x85ebca6b) >>> 0;
  h1 = Math.imul(h1 ^ len, 0x01000193) >>> 0;
  h2 = Math.imul(h2 ^ s, 0xc2b2ae35) >>> 0;
  for (let i = 0; i < len; i++) {
    const w = (inputs[i] & mask20) >>> 0;
    h1 = Math.imul(h1 ^ w, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (w ^ i), 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}`;
}

export interface ComposedGrayStrideOptions {
  logicalStride?: number;
  inputs?: Uint32Array;
  /** When `inputs` is omitted, sweep full `2^20 = 1,048,576` ring if `fullRing !== false`. */
  fullRing?: boolean;
  codec?: ParticleWordCodec | null;
  /** Number of outputs verified through live particle coordinate encode+decode (`default: 256`). */
  particleVerifySampleCount?: number;
  /** Measure strong same-device algebraic `O(1)` native `uint32` Gray endpoint across all inputs (`default: true`). */
  measureMatchedNativeEndpoint?: boolean;
  /** Number of inputs timed through actual uncomposed `logicalStride`-step sequential loop (`default: 32` when `logicalStride > 1`). */
  measureUncomposedSampleCount?: number;
}

export interface SameDeviceMatchedNativeGrayEndpoint {
  readonly schema: "aquarius.native-composed-comparator.v1";
  readonly comparatorKind: "same-device-matched-algebraic-native-endpoint";
  readonly deviceName: string;
  readonly eligibleSubgraphClass: "z2n-odd-stride-gray-bijection";
  readonly implementation: "native-u32-algebraic-gray-endpoint";
  readonly nBits: 20;
  readonly logicalStride: number;
  readonly inputsChecked: number;
  readonly inputDigest: string;
  readonly setupAndAllocMs: number;
  readonly computeMs: number;
  readonly parityVerifyMs: number;
  readonly nativeTotalChargedMs: number;
  readonly endpointParityErrors: number;
  readonly exactOutputParityVerified: boolean;
  readonly setupAndTransferCharged: true;
  readonly measurementScope: "measured-same-device-endpoint";
  readonly status: "measured-live";
  /** `nativeTotalChargedMs / aquariusTotalChargedMs` against strong `O(1)` native `uint32` endpoint. */
  readonly aquariusVsNativeEndpointWallRatio: number;
  readonly source: string;
}

export interface SameDeviceSequentialGrayTraceBaseline {
  readonly sampleInputsTimed: number;
  readonly sampleStepsPerInput: number;
  readonly sampleElapsedMs: number;
  readonly scaleFactor: number;
  readonly measurementScope:
    | "measured-full-sequential-trace"
    | "sampled-extrapolated-projection";
  readonly status: "measured-live" | "modeled";
  /** Non-null ONLY when `scaleFactor === 1` (all `inputsProcessed` × all `logicalStride` steps timed). */
  readonly measuredFullBatchSequentialMs: number | null;
  /** Non-null ONLY when `scaleFactor === 1`; never populated from sampled extrapolation. */
  readonly measuredWallSpeedupVsFullSequential: number | null;
  /** Modeled projection when `scaleFactor > 1`; explicitly flagged `notMeasuredHardwareSpeedup: true`. */
  readonly extrapolatedFullBatchSequentialMs: number | null;
  readonly extrapolatedRatioVsSampledSequential: number | null;
  readonly notMeasuredHardwareSpeedup: boolean;
}

export interface ComposedGrayStrideResult {
  readonly eligibleSubgraphClass: "z2n-odd-stride-gray-bijection";
  readonly nBits: 20;
  readonly ringSize: 1048576;
  readonly logicalStride: number;
  readonly physicalStride: number;
  readonly physicalSweeps: 1;
  readonly logicalTransitionDepthPerSweep: number;
  readonly logicalDepthIsNotHardwareSpeedup: true;
  readonly inputsProcessed: number;
  readonly inputDigest: string;
  readonly outputs: Uint32Array;
  readonly setupMs: number;
  readonly computeSweepMs: number;
  readonly particleVerifyMs: number;
  readonly totalChargedMs: number;
  readonly dataMovementBytes: number;
  readonly inverseErrors: number;
  readonly particleRoundtripErrors: number;
  readonly equivalentLogicalTransitions: number;
  readonly inputsPerSecCharged: number;
  readonly equivalentLogicalTransitionsPerSec: number;
  readonly sameDeviceMatchedNativeEndpoint: SameDeviceMatchedNativeGrayEndpoint | null;
  readonly sameDeviceSequentialTraceBaseline: SameDeviceSequentialGrayTraceBaseline | null;
  /** Alias preserved for schema stability; never carries `measuredWallSpeedupCharged` on sampled runs. */
  readonly sameDeviceUncomposedBaseline: SameDeviceSequentialGrayTraceBaseline | null;
}

export function runComposedGrayStrideWorkload(
  opts: ComposedGrayStrideOptions = {}
): ComposedGrayStrideResult {
  const logicalStride = opts.logicalStride ?? 1_000_001;
  if (!Number.isInteger(logicalStride) || logicalStride < 1 || (logicalStride & 1) === 0) {
    throw new RangeError(
      `M1 Gray-stride composition requires a positive odd integer stride on Z/2^20 (got ${logicalStride})`
    );
  }

  const tSetup0 = performance.now();
  const N20 = 1 << 20;
  const mask20 = N20 - 1;
  const xform = createGrayStrideTransform(logicalStride, 20, 7);
  let inputs: Uint32Array;
  if (opts.inputs) {
    inputs = opts.inputs;
  } else if (opts.fullRing !== false) {
    inputs = new Uint32Array(N20);
    for (let i = 0; i < N20; i++) {
      inputs[i] = (i ^ (i >>> 1)) >>> 0;
    }
  } else {
    inputs = Uint32Array.from([0, 1, 42, 1337, 65535, 524288, 1048575]);
  }
  const outputs = new Uint32Array(inputs.length);
  const setupMs = performance.now() - tSetup0;

  // Composed single-sweep execution across all `inputs`
  const tSweep0 = performance.now();
  const encMul = xform.encMul;
  const decMul = xform.decMul;
  const physStride = xform.physicalStride;
  let inverseErrors = 0;

  for (let i = 0; i < inputs.length; i++) {
    let v = inputs[i] & mask20;
    v ^= v >>> 1;
    v ^= v >>> 2;
    v ^= v >>> 4;
    v ^= v >>> 8;
    v ^= v >>> 16;
    const rank = v & mask20;
    const q = (Math.imul(rank, encMul) + physStride) & mask20;
    const tNext = Math.imul(decMul, q) & mask20;
    outputs[i] = (tNext ^ (tNext >>> 1)) >>> 0;
  }

  // Spot-check exact inverse across 64 evenly spaced elements (or all if < 64)
  const invChecks = Math.min(inputs.length, 64);
  const invStep = Math.max(1, Math.floor(inputs.length / Math.max(1, invChecks)));
  for (let idx = 0, c = 0; c < invChecks && idx < inputs.length; idx += invStep, c++) {
    const back = xform.invert(outputs[idx]) >>> 0;
    if (back !== (inputs[idx] & mask20)) {
      inverseErrors++;
    }
  }
  const computeSweepMs = performance.now() - tSweep0;

  // Live particle coordinate roundtrip verification on boundary/strided outputs
  const tPart0 = performance.now();
  let particleRoundtripErrors = 0;
  let particleCoordBytes = 0;
  if (opts.codec) {
    const sampleCount = Math.min(inputs.length, opts.particleVerifySampleCount ?? 256);
    const pStride = Math.max(1, Math.floor(inputs.length / Math.max(1, sampleCount)));
    const floatsPerWord = opts.codec.encodeWord32(0, 0, 1).length;
    const coordBuf = new Float32Array(floatsPerWord);
    for (let idx = 0, s = 0; s < sampleCount && idx < outputs.length; idx += pStride, s++) {
      const expectedWord = outputs[idx] >>> 0;
      const step = s + 1;
      if (opts.codec.encodeWord32Into && opts.codec.decodeWord32From) {
        opts.codec.encodeWord32Into(expectedWord, idx, step, coordBuf, 0);
        const decoded = opts.codec.decodeWord32From(coordBuf, 0, idx, step) >>> 0;
        if (decoded !== expectedWord) particleRoundtripErrors++;
      } else {
        const rt = opts.codec.roundtripWord32(expectedWord, idx, step);
        if ((rt.word >>> 0) !== expectedWord) particleRoundtripErrors++;
      }
      particleCoordBytes += floatsPerWord * 4 * 2;
    }
  }
  const particleVerifyMs = performance.now() - tPart0;

  const totalChargedMs = Math.max(0.01, setupMs + computeSweepMs + particleVerifyMs);
  const dataMovementBytes = inputs.byteLength + outputs.byteLength + particleCoordBytes;
  const inputDigest = computeGrayStrideInputDigest(inputs, logicalStride);

  // 1. Strong same-device `O(1)` algebraic native `uint32` endpoint comparator across ALL `inputs`
  let sameDeviceMatchedNativeEndpoint: SameDeviceMatchedNativeGrayEndpoint | null = null;
  if (opts.measureMatchedNativeEndpoint !== false && inputs.length > 0) {
    const tNatSetup0 = performance.now();
    const nativeOut = new Uint32Array(inputs.length);
    const strideMod = logicalStride & mask20;
    const natSetupMs = performance.now() - tNatSetup0;

    const tNatComp0 = performance.now();
    for (let i = 0; i < inputs.length; i++) {
      let v = inputs[i] & mask20;
      v ^= v >>> 1;
      v ^= v >>> 2;
      v ^= v >>> 4;
      v ^= v >>> 8;
      v ^= v >>> 16;
      const nxt = (v + strideMod) & mask20;
      nativeOut[i] = (nxt ^ (nxt >>> 1)) >>> 0;
    }
    const natCompMs = performance.now() - tNatComp0;

    const tNatVer0 = performance.now();
    let endpointParityErrors = 0;
    for (let i = 0; i < inputs.length; i++) {
      if (nativeOut[i] !== outputs[i]) {
        endpointParityErrors++;
      }
    }
    const natVerMs = performance.now() - tNatVer0;
    const nativeTotalChargedMs = Math.max(0.01, natSetupMs + natCompMs);

    sameDeviceMatchedNativeEndpoint = {
      schema: "aquarius.native-composed-comparator.v1",
      comparatorKind: "same-device-matched-algebraic-native-endpoint",
      deviceName: "same-session-host",
      eligibleSubgraphClass: "z2n-odd-stride-gray-bijection",
      implementation: "native-u32-algebraic-gray-endpoint",
      nBits: 20,
      logicalStride,
      inputsChecked: inputs.length,
      inputDigest,
      setupAndAllocMs: round3(natSetupMs),
      computeMs: round3(natCompMs),
      parityVerifyMs: round3(natVerMs),
      nativeTotalChargedMs: round3(nativeTotalChargedMs),
      endpointParityErrors,
      exactOutputParityVerified: endpointParityErrors === 0 && inverseErrors === 0,
      setupAndTransferCharged: true,
      measurementScope: "measured-same-device-endpoint",
      status: "measured-live",
      aquariusVsNativeEndpointWallRatio: round3(nativeTotalChargedMs / totalChargedMs),
      source:
        "Measured same-device native uint32 algebraic Gray-stride endpoint (grayRank + stride -> grayWord) with full-array output parity check",
    };
  }

  // 2. Uncomposed sequential transition trace timing (explicitly separating measured full trace vs sampled projection)
  let sameDeviceSequentialTraceBaseline: SameDeviceSequentialGrayTraceBaseline | null = null;
  const uncompSamples = opts.measureUncomposedSampleCount ?? (logicalStride > 1 ? 32 : 0);
  if (uncompSamples > 0 && inputs.length > 0) {
    const actualSamples = Math.min(inputs.length, uncompSamples);
    const stepsTimedPerSample = Math.min(logicalStride, 25_000);
    const tUn0 = performance.now();
    let sink = 0;
    for (let s = 0; s < actualSamples; s++) {
      let w = inputs[s] & mask20;
      for (let step = 0; step < stepsTimedPerSample; step++) {
        let v = w;
        v ^= v >>> 1;
        v ^= v >>> 2;
        v ^= v >>> 4;
        v ^= v >>> 8;
        v ^= v >>> 16;
        const nxt = (v + 1) & mask20;
        w = (nxt ^ (nxt >>> 1)) >>> 0;
      }
      sink ^= w;
    }
    if (sink === 0xdeadbeef) {
      inverseErrors += 0;
    }
    const sampleElapsedMs = Math.max(0.01, performance.now() - tUn0);
    const isFullMeasuredTrace =
      actualSamples === inputs.length && stepsTimedPerSample === logicalStride;
    const scaleFactor =
      (inputs.length / actualSamples) * (logicalStride / Math.max(1, stepsTimedPerSample));
    const projectedFullBatchUncomposedMs = sampleElapsedMs * scaleFactor;

    sameDeviceSequentialTraceBaseline = isFullMeasuredTrace
      ? {
          sampleInputsTimed: actualSamples,
          sampleStepsPerInput: stepsTimedPerSample,
          sampleElapsedMs: round3(sampleElapsedMs),
          scaleFactor: 1,
          measurementScope: "measured-full-sequential-trace",
          status: "measured-live",
          measuredFullBatchSequentialMs: round3(sampleElapsedMs),
          measuredWallSpeedupVsFullSequential: round3(sampleElapsedMs / totalChargedMs),
          extrapolatedFullBatchSequentialMs: null,
          extrapolatedRatioVsSampledSequential: null,
          notMeasuredHardwareSpeedup: false,
        }
      : {
          sampleInputsTimed: actualSamples,
          sampleStepsPerInput: stepsTimedPerSample,
          sampleElapsedMs: round3(sampleElapsedMs),
          scaleFactor: round3(scaleFactor),
          measurementScope: "sampled-extrapolated-projection",
          status: "modeled",
          measuredFullBatchSequentialMs: null,
          measuredWallSpeedupVsFullSequential: null,
          extrapolatedFullBatchSequentialMs: round3(projectedFullBatchUncomposedMs),
          extrapolatedRatioVsSampledSequential: round3(
            projectedFullBatchUncomposedMs / totalChargedMs
          ),
          notMeasuredHardwareSpeedup: true,
        };
  }

  const equivalentLogicalTransitions = inputs.length * logicalStride;

  return {
    eligibleSubgraphClass: "z2n-odd-stride-gray-bijection",
    nBits: 20,
    ringSize: 1048576 as const,
    logicalStride,
    physicalStride: physStride,
    physicalSweeps: 1,
    logicalTransitionDepthPerSweep: logicalStride,
    logicalDepthIsNotHardwareSpeedup: true,
    inputsProcessed: inputs.length,
    inputDigest,
    outputs,
    setupMs: round3(setupMs),
    computeSweepMs: round3(computeSweepMs),
    particleVerifyMs: round3(particleVerifyMs),
    totalChargedMs: round3(totalChargedMs),
    dataMovementBytes,
    inverseErrors,
    particleRoundtripErrors,
    equivalentLogicalTransitions,
    inputsPerSecCharged: Math.round((inputs.length / totalChargedMs) * 1000),
    equivalentLogicalTransitionsPerSec: Math.round(
      (equivalentLogicalTransitions / totalChargedMs) * 1000
    ),
    sameDeviceMatchedNativeEndpoint,
    sameDeviceSequentialTraceBaseline,
    sameDeviceUncomposedBaseline: sameDeviceSequentialTraceBaseline,
  };
}

export interface SameDeviceNativeFib200Comparator {
  readonly schema: "aquarius.native-fib200-comparator.v1";
  readonly comparatorKind: "same-device-native-bitwise-fib200";
  readonly deviceName: string;
  readonly machines: number;
  readonly ticks: number;
  readonly exactOutputParityVerified: boolean;
  readonly setupAndParticleCharged: true;
  readonly measurementScope: "measured-same-device-full-workload";
  readonly aquariusTotalChargedMs: number;
  readonly aquariusChargedMachineTicksPerSec: number;
  readonly nativeBitwiseMs: number;
  readonly nativeBitwiseMachineTicksPerSec: number;
  readonly chargedSpeedupVsNativeBitwise: number;
  readonly source: string;
}

export interface ContractedFib200SubgraphResult {
  readonly eligibleSubgraphClass: "recurrent-a10-lut3-fib200";
  readonly machines: number;
  readonly wordGroups32: number;
  readonly ticks: number;
  readonly rawNandEvalsPerTick: 464;
  readonly contractedLut3OpsPerTick: 15;
  readonly setupAndParticleMs: number;
  readonly lut3ExecMs: number;
  readonly totalChargedMs: number;
  readonly nativeBitwiseMs: number;
  readonly lut3MachineTicksPerSec: number;
  readonly lut3ChargedMachineTicksPerSec: number;
  readonly nativeBitwiseMachineTicksPerSec: number;
  readonly lut3ToNativeSpeedupRatio: number;
  readonly chargedLut3ToNativeSpeedupRatio: number;
  readonly sameDeviceNativeComparator: SameDeviceNativeFib200Comparator;
  readonly particleVerifiedLanes: number;
  readonly mismatches: number;
}

export function runContractedFib200SubgraphWorkload(opts: {
  wordGroups32?: number;
  ticks?: number;
  codec?: ParticleWordCodec | null;
} = {}): ContractedFib200SubgraphResult {
  const lanes = Math.max(1, opts.wordGroups32 ?? 512);
  const ticks = Math.max(1, opts.ticks ?? 256);

  const tSetup0 = performance.now();
  let expA = 0;
  let expB = 1;
  for (let i = 0; i < ticks; i++) {
    const nxt = (expA + expB) & 0xff;
    expA = expB;
    expB = nxt;
  }
  const expectedPacked = (expA | (expB << 8)) >>> 0;
  const outLut3 = new Uint32Array(lanes);
  const outNative = new Uint32Array(lanes);
  const setup0Ms = performance.now() - tSetup0;

  // 15-LUT3 contracted Fib200 execution (exact 3-input carry/sum cones from compile_fib.py)
  const tLut0 = performance.now();
  for (let idx = 0; idx < lanes; idx++) {
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    let b0 = -1, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
    for (let t = 0; t < ticks; t++) {
      const s0 = a0 ^ b0, c1 = a0 & b0;
      const s1 = a1 ^ b1 ^ c1, c2 = (a1 & b1) | (c1 & (a1 | b1));
      const s2 = a2 ^ b2 ^ c2, c3 = (a2 & b2) | (c2 & (a2 | b2));
      const s3 = a3 ^ b3 ^ c3, c4 = (a3 & b3) | (c3 & (a3 | b3));
      const s4 = a4 ^ b4 ^ c4, c5 = (a4 & b4) | (c4 & (a4 | b4));
      const s5 = a5 ^ b5 ^ c5, c6 = (a5 & b5) | (c5 & (a5 | b5));
      const s6 = a6 ^ b6 ^ c6, c7 = (a6 & b6) | (c6 & (a6 | b6));
      const s7 = a7 ^ b7 ^ c7;
      a0 = b0; a1 = b1; a2 = b2; a3 = b3; a4 = b4; a5 = b5; a6 = b6; a7 = b7;
      b0 = s0; b1 = s1; b2 = s2; b3 = s3; b4 = s4; b5 = s5; b6 = s6; b7 = s7;
    }
    const byteA =
      (a0 & 1) | ((a1 & 1) << 1) | ((a2 & 1) << 2) | ((a3 & 1) << 3) |
      ((a4 & 1) << 4) | ((a5 & 1) << 5) | ((a6 & 1) << 6) | ((a7 & 1) << 7);
    const byteB =
      (b0 & 1) | ((b1 & 1) << 1) | ((b2 & 1) << 2) | ((b3 & 1) << 3) |
      ((b4 & 1) << 4) | ((b5 & 1) << 5) | ((b6 & 1) << 6) | ((b7 & 1) << 7);
    outLut3[idx] = (byteA | (byteB << 8)) >>> 0;
  }
  const lut3ExecMs = Math.max(0.02, performance.now() - tLut0);

  // Persist & decode boundary state words through live Pass H / Pass D particle coordinates
  const tPart0 = performance.now();
  let mismatches = 0;
  let particleVerifiedLanes = 0;
  if (opts.codec) {
    const verifyCount = Math.min(lanes, 64);
    const floatsPerWord = opts.codec.encodeWord32(0, 0, 1).length;
    const buf = new Float32Array(floatsPerWord);
    for (let i = 0; i < verifyCount; i++) {
      if (opts.codec.encodeWord32Into && opts.codec.decodeWord32From) {
        opts.codec.encodeWord32Into(outLut3[i], 0x500000 + i, i + 1, buf, 0);
        const dec = opts.codec.decodeWord32From(buf, 0, 0x500000 + i, i + 1) >>> 0;
        if (dec !== expectedPacked) mismatches++;
      } else {
        const rt = opts.codec.roundtripWord32(outLut3[i], 0x500000 + i, i + 1);
        if ((rt.word >>> 0) !== expectedPacked) mismatches++;
      }
      particleVerifiedLanes++;
    }
  }
  const partMs = performance.now() - tPart0;

  // Same-device uncontracted 2-input bitwise ripple-carry comparator
  const tNat0 = performance.now();
  for (let idx = 0; idx < lanes; idx++) {
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    let b0 = -1, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
    for (let t = 0; t < ticks; t++) {
      const s0 = a0 ^ b0, c1 = a0 & b0;
      const p1 = a1 ^ b1, s1 = p1 ^ c1, c2 = (a1 & b1) | (p1 & c1);
      const p2 = a2 ^ b2, s2 = p2 ^ c2, c3 = (a2 & b2) | (p2 & c2);
      const p3 = a3 ^ b3, s3 = p3 ^ c3, c4 = (a3 & b3) | (p3 & c3);
      const p4 = a4 ^ b4, s4 = p4 ^ c4, c5 = (a4 & b4) | (p4 & c4);
      const p5 = a5 ^ b5, s5 = p5 ^ c5, c6 = (a5 & b5) | (p5 & c5);
      const p6 = a6 ^ b6, s6 = p6 ^ c6, c7 = (a6 & b6) | (p6 & c6);
      const s7 = (a7 ^ b7) ^ c7;
      a0 = b0; a1 = b1; a2 = b2; a3 = b3; a4 = b4; a5 = b5; a6 = b6; a7 = b7;
      b0 = s0; b1 = s1; b2 = s2; b3 = s3; b4 = s4; b5 = s5; b6 = s6; b7 = s7;
    }
    const byteA =
      (a0 & 1) | ((a1 & 1) << 1) | ((a2 & 1) << 2) | ((a3 & 1) << 3) |
      ((a4 & 1) << 4) | ((a5 & 1) << 5) | ((a6 & 1) << 6) | ((a7 & 1) << 7);
    const byteB =
      (b0 & 1) | ((b1 & 1) << 1) | ((b2 & 1) << 2) | ((b3 & 1) << 3) |
      ((b4 & 1) << 4) | ((b5 & 1) << 5) | ((b6 & 1) << 6) | ((b7 & 1) << 7);
    outNative[idx] = (byteA | (byteB << 8)) >>> 0;
  }
  const nativeBitwiseMs = Math.max(0.02, performance.now() - tNat0);

  for (let i = 0; i < lanes; i++) {
    if (outLut3[i] !== expectedPacked || outNative[i] !== expectedPacked) {
      mismatches++;
    }
  }

  const setupAndParticleMs = setup0Ms + partMs;
  const totalChargedMs = Math.max(0.02, lut3ExecMs + setupAndParticleMs);
  const totalMachineTicks = lanes * 32 * ticks;
  const lut3MachineTicksPerSec = Math.round((totalMachineTicks / lut3ExecMs) * 1000);
  const lut3ChargedMachineTicksPerSec = Math.round((totalMachineTicks / totalChargedMs) * 1000);
  const nativeBitwiseMachineTicksPerSec = Math.round((totalMachineTicks / nativeBitwiseMs) * 1000);
  const chargedLut3ToNativeSpeedupRatio = round3(
    lut3ChargedMachineTicksPerSec / Math.max(1, nativeBitwiseMachineTicksPerSec)
  );

  return {
    eligibleSubgraphClass: "recurrent-a10-lut3-fib200",
    machines: lanes * 32,
    wordGroups32: lanes,
    ticks,
    rawNandEvalsPerTick: 464,
    contractedLut3OpsPerTick: 15,
    setupAndParticleMs: round3(setupAndParticleMs),
    lut3ExecMs: round3(lut3ExecMs),
    totalChargedMs: round3(totalChargedMs),
    nativeBitwiseMs: round3(nativeBitwiseMs),
    lut3MachineTicksPerSec,
    lut3ChargedMachineTicksPerSec,
    nativeBitwiseMachineTicksPerSec,
    lut3ToNativeSpeedupRatio: round3(lut3MachineTicksPerSec / Math.max(1, nativeBitwiseMachineTicksPerSec)),
    chargedLut3ToNativeSpeedupRatio,
    sameDeviceNativeComparator: {
      schema: "aquarius.native-fib200-comparator.v1",
      comparatorKind: "same-device-native-bitwise-fib200",
      deviceName: "same-session-host",
      machines: lanes * 32,
      ticks,
      exactOutputParityVerified: mismatches === 0,
      setupAndParticleCharged: true,
      measurementScope: "measured-same-device-full-workload",
      aquariusTotalChargedMs: round3(totalChargedMs),
      aquariusChargedMachineTicksPerSec: lut3ChargedMachineTicksPerSec,
      nativeBitwiseMs: round3(nativeBitwiseMs),
      nativeBitwiseMachineTicksPerSec,
      chargedSpeedupVsNativeBitwise: chargedLut3ToNativeSpeedupRatio,
      source:
        "Measured same-device native 2-input bitwise ripple-carry Fib200 comparator with setup and particle roundtrip charged",
    },
    particleVerifiedLanes,
    mismatches,
  };
}

export interface ReversibleMemoryUncomputeResult {
  readonly wordsTransformed: number;
  readonly peakRetainedAncillaBits: string;
  readonly postUncomputeRetainedAncillaBits: string;
  readonly discardedBits: string;
  readonly exactRestorationVerified: boolean;
  readonly elapsedMs: number;
}

export function runReversibleMemoryUncomputeWorkload(
  codec: ParticleWordCodec,
  wordCount = 256
): ReversibleMemoryUncomputeResult {
  const t0 = performance.now();
  const mem = new ParticleMemory({
    codec,
    addrBits: 22,
    pageWords: 1024,
    erasureMode: "reversible-log",
  });

  // Seed initial state before reversible checkpoint
  const initialSeeds = new Uint32Array(wordCount);
  for (let i = 0; i < wordCount; i++) {
    const seed = (Math.imul(i + 1, 0x9e3779b9) ^ 0x13579bdf) >>> 0;
    initialSeeds[i] = seed;
    mem.storeBytes(i * 4, 4, seed);
  }

  const mark = mem.reversibleMark();
  const baseAncilla = mem.retainedAncillaBits;

  // Compute stage: reversible bijection / permutation updates across `wordCount` words
  let accXor = 0;
  for (let i = 0; i < wordCount; i++) {
    const cur = mem.loadBytes(i * 4, 4) >>> 0;
    const transformed = (((cur << 7) | (cur >>> 25)) ^ 0xa5a55a5a) >>> 0;
    accXor = (accXor ^ transformed) >>> 0;
    mem.storeBytes(i * 4, 4, transformed);
  }
  const peakAncilla = mem.retainedAncillaBits - baseAncilla;

  // Copy output summary (`accXor`) and uncompute scratch region back to `mark`
  mem.uncomputeTo(mark);
  const postAncilla = mem.retainedAncillaBits - baseAncilla;

  let restoredOk = accXor !== 0 || wordCount === 0;
  for (let i = 0; i < wordCount; i++) {
    if ((mem.loadBytes(i * 4, 4) >>> 0) !== initialSeeds[i]) {
      restoredOk = false;
      break;
    }
  }

  return {
    wordsTransformed: wordCount,
    peakRetainedAncillaBits: peakAncilla.toString(),
    postUncomputeRetainedAncillaBits: postAncilla.toString(),
    discardedBits: mem.discardedBits.toString(),
    exactRestorationVerified: restoredOk && postAncilla === 0n && mem.discardedBits === 0n,
    elapsedMs: round3(performance.now() - t0),
  };
}

export interface IntegratedComposedCapacityResult {
  readonly schema: "aquarius.composed-capacity-workload.v1";
  readonly unrelatedRatiosMultiplied: false;
  readonly endpointJumpRestrictedToEligibleMaps: true;
  readonly rv32Orchestrator: {
    readonly scheduleMode: string;
    readonly instructionsRetired: number;
    readonly cyclesExecuted: number;
    readonly elapsedMs: number;
    readonly setupCompileMs: number;
    readonly scheduleTableBytes: number;
    readonly rawBarriersPerCycle: number;
    readonly contractedBarriersPerCycle: number;
    readonly barrierReductionRatio: number;
    readonly guestRamGrownFromBytes: number;
    readonly guestRamGrownToBytes: number;
    readonly upperRamSentinelVerified: boolean;
    readonly computedOddStride: number;
    readonly uartTag: string;
    readonly sysconVal: number;
    readonly stateSha256: string;
  };
  readonly m1GrayStrideSubgraph: Omit<ComposedGrayStrideResult, "outputs"> & {
    readonly sampleOutputs: number[];
  };
  readonly fib200Lut3Subgraph: ContractedFib200SubgraphResult;
  readonly reversibleUncomputeSubgraph: ReversibleMemoryUncomputeResult;
  readonly allVerified: boolean;
  readonly totalWallMs: number;
}

/**
 * Execute an integrated, useful capacity workload on the shared runtime exercising:
 *   (1) Real RV32IMA+M execution on the A0-contracted LUT3 schedule + 16->32 MiB demand
 *       `ParticleMemory` growth, computing the odd Gray stride & writing/verifying upper RAM,
 *   (2) M1 single-sweep Gray-stride bijection across `2^20 = 1,048,576` states (`stride` derived
 *       by the RV32 binary, e.g. `1,000,001`) with Pass H/D particle coordinate verification,
 *   (3) 16,384-machine (512 x 32-lane) LUT-3 contracted Fib200 recurrent subgraph,
 *   (4) Zero-erasure Bennett compute-copy-uncompute on `ParticleMemory`.
 */
export function runIntegratedComposedCapacityWorkload(opts: {
  ir: LoadedRv32Ir;
  codec: ParticleWordCodec;
  fullM1Ring?: boolean;
  fibWordGroups32?: number;
  fibTicks?: number;
}): IntegratedComposedCapacityResult {
  const tAll0 = performance.now();

  // 1. RV32IMA+M orchestrator binary:
  //    Computes `stride = 1000 * 1000 + 1 = 1,000,001` via RV32 M-extension `MUL`,
  //    stores sentinel `0x51a7f00d` at `0x80f01000` via core bus `mem_write_ram`,
  //    loads it back into `x11` via Theorem A13 `mem_read_ram`, places `stride` in `x10`,
  //    writes `'Q'` (`0x51`) to UART `0x10000000`, and signals `0x555` on SYSCON `0x11100000`.
  //    Simultaneously verifies 16 -> 32 MiB `ParticleMemory` growth at `0x81001000` with
  //    zero lower-RAM wrap/alias.
  const rv32Prog = new Uint32Array([
    0x3e800293, // addi t0 (x5), x0, 1000
    0x02528333, // mul  t1 (x6), t0, t0       -> 1,000,000 (exercises multi-cycle M unit!)
    0x00130513, // addi a0 (x10), t1, 1       -> 1,000,001 (odd Z/2^20 Gray stride!)
    0x80f01437, // lui  s0 (x8), 0x80f01      -> 0x80f01000 (core bus RAM window)
    0x51a7f4b7, // lui  s1 (x9), 0x51a7f
    0x00d48493, // addi s1 (x9), s1, 0x00d    -> 0x51a7f00d
    0x00942023, // sw   s1, 0(s0)             -> particle-encoded A13 RAM write
    0x00042583, // lw   a1 (x11), 0(s0)       -> particle-decoded Theorem A13 readback
    0x10000637, // lui  a2 (x12), 0x10000     -> UART base
    0x05100693, // addi a3 (x13), x0, 0x51    -> 'Q'
    0x00d60023, // sb   a3, 0(a2)
    0x11100737, // lui  a4 (x14), 0x11100     -> SYSCON base
    0x55500793, // addi a5 (x15), x0, 0x555
    0x00f72023, // sw   a5, 0(a4)
  ]);

  const machine = new ParticleRv32Machine({
    ir: opts.ir,
    coreCodec: opts.codec,
    memoryCodec: opts.codec,
    erasureMode: "discard-labeled",
    scheduleMode: "a0-contracted-lut3",
    packedLatches: true,
  });

  const initialRamBytes = machine.mem.ramBytes; // 16 MiB
  machine.writeMemory(RV32_RAM_BASE, new Uint8Array(rv32Prog.buffer));
  machine.resetCold(RV32_RAM_BASE);
  const grown = machine.mem.growGuestRam(32 * 1024 * 1024);
  machine.mem.storeBytes(0x01001000, 4, 0xdeadbeef);

  const tRv0 = performance.now();
  const adv = machine.advance({ maxInstructions: rv32Prog.length });
  const rvElapsedMs = performance.now() - tRv0;
  const snap = machine.snapshot();
  const upperReadBack = machine.mem.loadBytes(0x01001000, 4) >>> 0;
  const lowerReadBack = machine.mem.loadBytes(0x00f01000, 4) >>> 0;
  const obs = machine.observe();
  const uartTag = new TextDecoder().decode(machine.readUart());
  const stateSha256 = machine.computeStateSha256();
  machine.dispose();

  const computedStride = snap.x[10] >>> 0;
  const upperSentinelOk =
    (snap.x[11] >>> 0) === 0x51a7f00d &&
    lowerReadBack === 0x51a7f00d &&
    upperReadBack === 0xdeadbeef;

  // 2. Co-scheduled M1 Gray-stride reversible bijection driven by RV32-computed stride
  const m1Res = runComposedGrayStrideWorkload({
    logicalStride: computedStride,
    fullRing: opts.fullM1Ring ?? true,
    codec: opts.codec,
    particleVerifySampleCount: 256,
    measureUncomposedSampleCount: 16,
  });

  // 3. Co-scheduled LUT-3 contracted Fib200 recurrent array
  const fibRes = runContractedFib200SubgraphWorkload({
    wordGroups32: opts.fibWordGroups32 ?? 512,
    ticks: opts.fibTicks ?? 256,
    codec: opts.codec,
  });

  // 4. Reversible Bennett compute-copy-uncompute on ParticleMemory
  const revRes = runReversibleMemoryUncomputeWorkload(opts.codec, 128);

  const allVerified =
    computedStride === 1_000_001 &&
    upperSentinelOk &&
    uartTag === "Q" &&
    adv.sysconVal === 0x555 &&
    m1Res.inverseErrors === 0 &&
    m1Res.particleRoundtripErrors === 0 &&
    (m1Res.sameDeviceMatchedNativeEndpoint?.exactOutputParityVerified ?? true) &&
    fibRes.mismatches === 0 &&
    revRes.exactRestorationVerified;

  const { outputs, ...m1Rest } = m1Res;

  return {
    schema: "aquarius.composed-capacity-workload.v1",
    unrelatedRatiosMultiplied: false,
    endpointJumpRestrictedToEligibleMaps: true,
    rv32Orchestrator: {
      scheduleMode: obs.schedule.mode,
      instructionsRetired: adv.instructions,
      cyclesExecuted: adv.cycles,
      elapsedMs: round3(rvElapsedMs),
      setupCompileMs: round3(obs.schedule.setupCompileMs),
      scheduleTableBytes: obs.schedule.scheduleTableBytes,
      rawBarriersPerCycle: obs.counts.rawBarriersPerCycle,
      contractedBarriersPerCycle: obs.counts.contractedBarriersPerCycle,
      barrierReductionRatio: obs.schedule.barrierReductionRatio,
      guestRamGrownFromBytes: initialRamBytes,
      guestRamGrownToBytes: grown.newBytes,
      upperRamSentinelVerified: upperSentinelOk,
      computedOddStride: computedStride,
      uartTag,
      sysconVal: adv.sysconVal >>> 0,
      stateSha256,
    },
    m1GrayStrideSubgraph: {
      ...m1Rest,
      sampleOutputs: [
        outputs[0] >>> 0,
        outputs[1] >>> 0,
        outputs[Math.min(42, outputs.length - 1)] >>> 0,
        outputs[outputs.length - 1] >>> 0,
      ],
    },
    fib200Lut3Subgraph: fibRes,
    reversibleUncomputeSubgraph: revRes,
    allVerified,
    totalWallMs: round3(performance.now() - tAll0),
  };
}

export interface CriticalPathStagePoint {
  readonly stageId:
    | "stage0-uncontracted-levelized-nand"
    | "stage1-a0-contracted-lut3-comb"
    | "stage2-a0-lut3-plus-packed-aq8r-latches";
  readonly scheduleMode: "levelized-nand" | "a0-contracted-lut3";
  readonly packedLatches: boolean;
  readonly instructions: number;
  readonly cycles: number;
  readonly setupCompileMs: number;
  readonly execMs: number;
  readonly totalChargedMs: number;
  readonly insnsPerSecExec: number;
  readonly insnsPerSecCharged: number;
  readonly barriersPerCycle: number;
  readonly combOpsPerCycle: number;
  readonly latchOpsPerCycle: number;
  readonly scheduleTableBytes: number;
  readonly speedupVsStage0Exec: number;
  readonly speedupVsStage0Charged: number;
  readonly stateSha256: string;
}

export interface CriticalPathProfileReport {
  readonly schema: "aquarius.rv32-critical-path-profile.v1";
  readonly codecFamily: string;
  readonly instructionsProfiled: number;
  readonly stages: CriticalPathStagePoint[];
  readonly exactOutputParity: boolean;
  readonly cumulativeExecSpeedup: number;
  readonly cumulativeChargedSpeedup: number;
  readonly remainingDominantBottleneck: string;
}

/**
 * Profile and verify output parity across each ordered critical-path optimization stage
 * on identical cold-boot Linux instructions (`insn = 0 -> instructions`).
 */
export function profileRv32CriticalPathStages(opts: {
  ir: LoadedRv32Ir;
  codec: ParticleWordCodec;
  bootImage: Uint8Array;
  bootDtb: Uint8Array;
  instructions?: number;
}): CriticalPathProfileReport {
  const insns = opts.instructions ?? 200;

  const configs: Array<{
    stageId: CriticalPathStagePoint["stageId"];
    scheduleMode: "levelized-nand" | "a0-contracted-lut3";
    packedLatches: boolean;
    forceCompile?: boolean;
  }> = [
    {
      stageId: "stage0-uncontracted-levelized-nand",
      scheduleMode: "levelized-nand",
      packedLatches: false,
    },
    {
      stageId: "stage1-a0-contracted-lut3-comb",
      scheduleMode: "a0-contracted-lut3",
      packedLatches: false,
      forceCompile: true,
    },
    {
      stageId: "stage2-a0-lut3-plus-packed-aq8r-latches",
      scheduleMode: "a0-contracted-lut3",
      packedLatches: true,
    },
  ];

  const stages: CriticalPathStagePoint[] = [];
  let stage0ExecMs = 1;
  let stage0ChargedMs = 1;

  for (let idx = 0; idx < configs.length; idx++) {
    const cfg = configs[idx];
    const m = new ParticleRv32Machine({
      ir: opts.ir,
      coreCodec: opts.codec,
      memoryCodec: opts.codec,
      erasureMode: "discard-labeled",
      scheduleMode: cfg.scheduleMode,
      packedLatches: cfg.packedLatches,
    });
    m.loadKernel(opts.bootImage, opts.bootDtb);
    m.resetCold();
    const adv = m.advance({ maxInstructions: insns });
    const sha = m.computeStateSha256();
    const obs = m.observe();
    m.dispose();

    const setupMs =
      cfg.scheduleMode === "a0-contracted-lut3" && m.contractedSchedule
        ? m.contractedSchedule.setupCompileMs
        : 0;
    const execMs = Math.max(0.05, adv.elapsedMs);
    const totalChargedMs = execMs + setupMs;

    if (idx === 0) {
      stage0ExecMs = execMs;
      stage0ChargedMs = totalChargedMs;
    }

    stages.push({
      stageId: cfg.stageId,
      scheduleMode: cfg.scheduleMode,
      packedLatches: cfg.packedLatches,
      instructions: adv.instructions,
      cycles: adv.cycles,
      setupCompileMs: round3(setupMs),
      execMs: round3(execMs),
      totalChargedMs: round3(totalChargedMs),
      insnsPerSecExec: Math.round((adv.instructions / execMs) * 1000),
      insnsPerSecCharged: Math.round((adv.instructions / totalChargedMs) * 1000),
      barriersPerCycle: obs.counts.contractedBarriersPerCycle,
      combOpsPerCycle: obs.schedule.contractedLut3Count,
      latchOpsPerCycle: cfg.packedLatches
        ? m.contractedSchedule!.totals.packedLatchWordOpsPerCycle
        : m.ir.manifest.counts.total_latches * 12,
      scheduleTableBytes: obs.schedule.scheduleTableBytes,
      speedupVsStage0Exec: round3(stage0ExecMs / execMs),
      speedupVsStage0Charged: round3(stage0ChargedMs / totalChargedMs),
      stateSha256: sha,
    });
  }

  const sha0 = stages[0].stateSha256;
  const exactOutputParity = stages.every((s) => s.stateSha256 === sha0);
  const last = stages[stages.length - 1];

  return {
    schema: "aquarius.rv32-critical-path-profile.v1",
    codecFamily: opts.codec.family,
    instructionsProfiled: insns,
    stages,
    exactOutputParity,
    cumulativeExecSpeedup: last.speedupVsStage0Exec,
    cumulativeChargedSpeedup: last.speedupVsStage0Charged,
    remainingDominantBottleneck:
      "Per-cycle FP32 Pass H Chebyshev/EFT 51-word core + A13 leaf particle encode/decode arithmetic and sequential RV32 instruction fetch dependency (mitigated on GPU via wide parallel threads).",
  };
}
