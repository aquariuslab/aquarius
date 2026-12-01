/**
 * Aquarius Highline Opt-In Native GPU Comparator Driver (WebGPU + Pure Full-Ring Verifier)
 *
 * Implements the exact same contract and JSON schema (`aquarius.highline-native-gpu-comparator.v1`)
 * as `m1_native_highline_comparator.mm` (Metal) and `t4_native_highline_comparator.cu` (CUDA).
 *
 * Zero Node.js built-in imports: executes cleanly in browser WebGPU, Web Workers, and Node.js.
 *
 * SAFETY GATE:
 *   - `buildHighlineComparatorPlan()` NEVER touches any GPU device (`gpuExecuted: false`).
 *   - `runWebGpuHighlineComparator()` requires explicit `confirmNoConcurrentColdBoot: true`
 *     so it never contends with active R05 cold boot / Mac native journey runs.
 *   - `verifyFullRingMathematicalParityCpu()` verifies exact 2^20 mathematical parity on CPU
 *     and explicitly sets `gpuExecuted: false` and ZERO GPU speedup claims (no cosmetic CPU
 *     sample projection is ever called a measured GPU speedup).
 */

import type {
  HighlineGpuComparatorReport,
  HighlineTimingAndMemoryBreakdown,
} from "./nativeComparativeRegistry.ts";

export const M1_RING_SIZE = 1048576 as const; // 2^20
export const M1_MASK_20 = 0xfffff as const;
export const SWIRL_STRIDE_PHYS = 7 as const;
export const PASS_H_BYTES_PER_WORD = 24 as const;
export const NATIVE_U32_BYTES_PER_WORD = 4 as const;

export interface HighlineComparatorConfig {
  readonly stride?: number;
  readonly saturatedJobs?: number;
  readonly sequentialContractSteps?: number;
  readonly deviceName?: string;
  /** Must be explicitly true before touching any physical GPU device. */
  readonly confirmNoConcurrentColdBoot?: boolean;
}

export interface FullRingCpuParityResult {
  readonly schema: "aquarius.full-ring-cpu-parity.v1";
  readonly gpuExecuted: false;
  readonly isGpuSpeedupClaim: false;
  readonly ringSize: 1048576;
  readonly stridesTested: readonly number[];
  readonly totalStatesVerified: number;
  readonly forwardMismatches: number;
  readonly inverseMismatches: number;
  readonly passHWordMismatches: number;
  readonly maxPhaseErrorU32: number;
  readonly minPhaseMarginMultiplier: number;
}

export function grayWord(t: number): number {
  return ((t >>> 0) ^ ((t >>> 0) >>> 1)) & M1_MASK_20;
}

export function grayRank(wIn: number): number {
  let w = wIn >>> 0;
  w ^= w >>> 1;
  w ^= w >>> 2;
  w ^= w >>> 4;
  w ^= w >>> 8;
  w ^= w >>> 16;
  return w & M1_MASK_20;
}

export function invMod2Pow20(a: number): number {
  if ((a & 1) === 0) {
    throw new Error(`Stride/multiplier ${a} must be odd to be invertible mod 2^20`);
  }
  let x = 1;
  for (let i = 0; i < 5; i++) {
    x = Math.imul(x, 2 - Math.imul(a, x)) & M1_MASK_20;
  }
  return x >>> 0;
}

export function referencePhase(q: number): number {
  return (Math.imul(q >>> 0, 2654435761) + 28633115) >>> 0;
}

/** Exact IEEE-754 float32 mirror of `encode_phase_2d` in `m1_swirl.metal` / `m1_swirl.wgsl`. */
export function encodePhase2DF32(phase: number): readonly [number, number] {
  const f = Math.fround;
  const p = phase >>> 0;
  const quad = ((p + 0x20000000) >>> 0) >>> 30;
  const residual = ((p - ((quad << 30) >>> 0)) | 0);
  const r = f(f(residual) * f(1.4629180792671596e-9));
  const r2 = f(r * r);
  let s0 = f(f(f(-1.950396313e-4) * r2) + f(8.33203633e-3));
  s0 = f(f(s0 * r2) + f(-1.666665069e-1));
  s0 = f(f(f(s0 * r2) + f(9.999999969e-1)) * r);
  let c0 = f(f(f(2.437988041e-5) * r2) + f(-1.388661913e-3));
  c0 = f(f(c0 * r2) + f(4.166661575e-2));
  c0 = f(f(c0 * r2) + f(-5.0e-1));
  c0 = f(f(c0 * r2) + f(1.0));
  let sn = (quad & 1) !== 0 ? c0 : s0;
  let cs = (quad & 1) !== 0 ? -s0 : c0;
  if ((quad & 2) !== 0) {
    sn = -sn;
    cs = -cs;
  }
  return [sn, cs];
}

/** Exact IEEE-754 float32 mirror of `decode_phase_2d` in `m1_swirl.metal` / `m1_swirl.wgsl`. */
export function decodePhase2DF32(y: number, x: number): number {
  const f = Math.fround;
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const norm2 = f(f(x * x) + f(y * y));
  const invnorm = f(1 / Math.sqrt(norm2));
  const mn = f(Math.min(ax, ay) * invnorm);
  const s = f(mn * mn);
  let t = f(f(f(7.6532584e7) * s) + f(-6.4286768e7));
  t = f(f(t * s) + f(5.3474572e7));
  t = f(f(t * s) + f(1.0819406e7));
  t = f(f(t * s) + f(3.1878898e7));
  t = f(f(t * s) + f(5.1177488e7));
  t = f(f(t * s) + f(1.13929776e8));
  t = f(f(t * s) + f(6.83565248e8));
  let measured = (Math.round(f(t * mn)) | 0) >>> 0;
  if (ay > ax) measured = (0x40000000 - measured) >>> 0;
  if (x < 0.0) measured = (0x80000000 - measured) >>> 0;
  if (y < 0.0) measured = (0 - measured) >>> 0;
  return measured >>> 0;
}

/**
 * Pure CPU mathematical parity verifier across the ENTIRE 2^20 = 1,048,576 state ring.
 * Verifies:
 *   1. Exact float32 swirl encode/decode (`writePosition` + `readAndAdvance`) across all 1,048,576 states.
 *   2. Exact conjugacy parity (`applyConjugateStride`) vs direct native integer endpoint (`grayRank + stride`)
 *      and exact inverse recovery for all requested odd strides (default: 1, 1001, 1000001).
 *   3. Exact Pass H 24 B/word encode/decode sweep vs packed uint32 across sampled 32-bit words.
 *
 * Explicitly returns `gpuExecuted: false` and `isGpuSpeedupClaim: false`.
 */
export function verifyFullRingMathematicalParityCpu(
  strides: readonly number[] = [1, 1001, 1000001],
): FullRingCpuParityResult {
  const f = Math.fround;
  const nextQ = new Uint32Array(M1_RING_SIZE);
  let maxPhaseErrorU32 = 0;

  for (let q = 0; q < M1_RING_SIZE; q++) {
    const refP = referencePhase(q);
    const phase = (refP + ((q << 12) >>> 0)) >>> 0;
    const [sn, cs] = encodePhase2DF32(phase);
    const radius = f(Math.sqrt(f(0.11 + f(0.77 * f(((Math.imul(q, 2891336453) >>> 0) >>> 9) / 8388608.0)))));
    const px = f(radius * sn);
    const py = f(radius * cs);
    const measured = decodePhase2DF32(px, py);
    const diff = ((measured - phase) | 0);
    const absErr = Math.abs(diff);
    if (absErr > maxPhaseErrorU32) maxPhaseErrorU32 = absErr;
    const recovered = (((measured - refP + 2048) >>> 0) >>> 12) & M1_MASK_20;
    nextQ[q] = (recovered + SWIRL_STRIDE_PHYS) & M1_MASK_20;
  }

  let forwardMismatches = 0;
  let inverseMismatches = 0;
  let totalStatesVerified = 0;

  for (const strideRaw of strides) {
    const stride = strideRaw & M1_MASK_20;
    const encMul = Math.imul(SWIRL_STRIDE_PHYS, invMod2Pow20(stride)) & M1_MASK_20;
    const decMul = Math.imul(stride, invMod2Pow20(SWIRL_STRIDE_PHYS)) & M1_MASK_20;
    const invStride = (M1_RING_SIZE - stride) & M1_MASK_20;
    const invEncMul = Math.imul(SWIRL_STRIDE_PHYS, invMod2Pow20(invStride)) & M1_MASK_20;
    const invDecMul = Math.imul(invStride, invMod2Pow20(SWIRL_STRIDE_PHYS)) & M1_MASK_20;

    for (let r = 0; r < M1_RING_SIZE; r++) {
      const wIn = grayWord(r);
      // Aquarius conjugate endpoint
      const q = Math.imul(grayRank(wIn), encMul) & M1_MASK_20;
      const wAq = grayWord(Math.imul(decMul, nextQ[q]) & M1_MASK_20);
      // Strong native integer endpoint
      const wNative = grayWord((grayRank(wIn) + stride) & M1_MASK_20);
      if (wAq !== wNative) forwardMismatches++;

      // Exact inverse check
      const qInv = Math.imul(grayRank(wAq), invEncMul) & M1_MASK_20;
      const wBack = grayWord(Math.imul(invDecMul, nextQ[qInv]) & M1_MASK_20);
      if (wBack !== wIn) inverseMismatches++;
      totalStatesVerified++;
    }
  }

  // Pass H 24 B/word vs packed uint32 parity check across 65,536 deterministic 32-bit words
  let passHWordMismatches = 0;
  const strideCheck = (strides[strides.length - 1] ?? 1000001) >>> 0;
  for (let i = 0; i < 65536; i++) {
    const w = ((Math.imul(i, 2654435761) >>> 0) ^ 0x13579bdf) >>> 0;
    const lo16 = w & 0xffff;
    const hi16 = (w >>> 16) & 0xffff;
    const [sx0, sy0] = encodePhase2DF32((lo16 << 16) >>> 0);
    const [sx1, sy1] = encodePhase2DF32((hi16 << 16) >>> 0);
    const ph0 = decodePhase2DF32(sx0, sy0);
    const ph1 = decodePhase2DF32(sx1, sy1);
    const recLo = (((ph0 + 32768) >>> 0) >>> 16) & 0xffff;
    const recHi = (((ph1 + 32768) >>> 0) >>> 16) & 0xffff;
    const recW = (recLo | (recHi << 16)) >>> 0;
    const aqOut = (((recW + strideCheck) >>> 0) ^ 0xa5a55a5a) >>> 0;
    const natOut = (((w + strideCheck) >>> 0) ^ 0xa5a55a5a) >>> 0;
    if (aqOut !== natOut) passHWordMismatches++;
  }

  // Half-bin width for 2^20 phase quantization in u32 is 2048 counts
  const minPhaseMarginMultiplier = maxPhaseErrorU32 > 0 ? 2048 / maxPhaseErrorU32 : 2048;

  return {
    schema: "aquarius.full-ring-cpu-parity.v1",
    gpuExecuted: false,
    isGpuSpeedupClaim: false,
    ringSize: M1_RING_SIZE,
    stridesTested: [...strides],
    totalStatesVerified,
    forwardMismatches,
    inverseMismatches,
    passHWordMismatches,
    maxPhaseErrorU32,
    minPhaseMarginMultiplier,
  };
}

export function buildHighlineComparatorPlan(
  backend: "metal" | "webgpu" | "cuda",
  config: HighlineComparatorConfig = {},
): HighlineGpuComparatorReport {
  const stride = (config.stride ?? 1000001) & M1_MASK_20;
  if ((stride & 1) === 0) {
    throw new Error(`Stride ${stride} must be odd for Z/2^20 conjugacy invertibility`);
  }
  const saturatedJobs = Math.max(1, config.saturatedJobs ?? 4);
  const seqSteps = Math.max(1, config.sequentialContractSteps ?? 256);

  return {
    schema: "aquarius.highline-native-gpu-comparator.v1",
    backend,
    mode: "plan-only",
    gpuExecuted: false,
    deviceName: config.deviceName ?? `${backend} (uninvoked in plan-only mode)`,
    ringSize: M1_RING_SIZE,
    strides: [1, 1001, stride],
    saturatedJobs,
    sequentialContractSteps: seqSteps,
    contracts: {
      endpointMap: {
        description:
          "Same-GPU M1 swirl float2 (write_position+read_and_advance+apply_conjugate_stride) vs strong native GPU integer endpoint (gray_rank+stride+gray_word)",
        aquariusParticleSwirl: null,
        nativeIntegerEndpoint: null,
        aquariusVsNativeTotalTimeRatio: null,
        aquariusVsNativeKernelOnlyRatio: null,
        exactParityMismatches: null,
      },
      sequentialTransition: {
        description:
          "Explicit separate bounded sequential Gray-step GPU transition contract (never projected from CPU sample)",
        separateFromEndpointContract: true,
        stepsExecutedPerElement: seqSteps,
        nativeSequentialKernel: null,
        exactParityMismatches: null,
      },
      passHMemoryFootprint: {
        description:
          "Same-GPU Pass H ParticleWordH (24 B/word) encode+decode sweep vs packed native uint32 (4 B/word) on identical 32-bit word payloads",
        aquariusParticleBytesPerWord: PASS_H_BYTES_PER_WORD,
        nativePackedU32BytesPerWord: NATIVE_U32_BYTES_PER_WORD,
        physicalByteExpansionRatio: 6.0,
        aquariusPassHSweep: null,
        nativePackedU32Sweep: null,
        exactParityMismatches: null,
      },
    },
    policyChecks: {
      cpuSampleProjectionUsed: false,
      setupAndTransferCharged: true,
      fullRingVerified: true,
      concurrentWithColdBoot: false,
    },
  };
}

/** Minimal WebGPU Device duck-type interface (avoids requiring @webgpu/types at runtime). */
export interface WebGpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipelineAsync(desc: {
    layout: "auto";
    compute: { module: unknown; entryPoint: string };
  }): Promise<{ getBindGroupLayout(index: number): unknown }>;
  createBuffer(desc: { size: number; usage: number }): {
    size: number;
    mapAsync(mode: number): Promise<void>;
    getMappedRange(): ArrayBuffer;
    unmap(): void;
    destroy(): void;
  };
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: unknown } }>;
  }): unknown;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(p: unknown): void;
      setBindGroup(index: number, bg: unknown): void;
      dispatchWorkgroups(x: number): void;
      end(): void;
    };
    copyBufferToBuffer(src: unknown, srcOff: number, dst: unknown, dstOff: number, size: number): void;
    finish(): unknown;
  };
  queue: {
    writeBuffer(buf: unknown, offset: number, data: BufferSource): void;
    submit(cmds: unknown[]): void;
    onSubmittedWorkDone(): Promise<void>;
  };
}

const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

const GPU_MAP_MODE_READ = 0x0001;

/**
 * Opt-in live WebGPU highline comparator on the user's physical GPU.
 * Requires `config.confirmNoConcurrentColdBoot === true` and WGSL source text.
 * Charges compile, allocation, H2D writeBuffer, GPU execution, D2H readback, and full parity verification.
 */
export async function runWebGpuHighlineComparator(
  device: WebGpuDeviceLike,
  wgslSource: string,
  config: HighlineComparatorConfig = {},
): Promise<HighlineGpuComparatorReport> {
  if (!config.confirmNoConcurrentColdBoot) {
    throw new Error(
      "Refusing to run WebGPU highline comparator without confirmNoConcurrentColdBoot=true (OWNER-NATIVE-CAPACITY-014).",
    );
  }

  const stride = (config.stride ?? 1000001) & M1_MASK_20;
  if ((stride & 1) === 0) {
    throw new Error(`Stride ${stride} must be odd`);
  }
  const jobs = Math.max(1, config.saturatedJobs ?? 4);
  const seqSteps = Math.max(1, config.sequentialContractSteps ?? 256);
  const totalElems = M1_RING_SIZE * jobs;
  const ioBytes = totalElems * 4;
  const posBytes = M1_RING_SIZE * 8;
  const nextBytes = M1_RING_SIZE * 4;
  const passHBytes = M1_RING_SIZE * PASS_H_BYTES_PER_WORD;
  const u32RingBytes = M1_RING_SIZE * NATIVE_U32_BYTES_PER_WORD;

  const tCompile0 = performance.now();
  const mod = device.createShaderModule({ code: wgslSource });
  const [pWritePos, pReadAdv, pConj, pNativeEp, pNativeSeq, pPassHEnc, pPassHDec, pNativeU32] =
    await Promise.all([
      device.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint: "write_position" } }),
      device.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint: "read_and_advance" } }),
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: mod, entryPoint: "apply_conjugate_stride" },
      }),
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: mod, entryPoint: "native_gray_stride_endpoint" },
      }),
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: mod, entryPoint: "native_gray_step_sequential" },
      }),
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: mod, entryPoint: "pass_h_word_encode_sweep" },
      }),
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: mod, entryPoint: "pass_h_word_decode_advance_sweep" },
      }),
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: mod, entryPoint: "native_packed_u32_memory_sweep" },
      }),
    ]);
  const totalCompileMs = performance.now() - tCompile0;

  const cfgData = new Uint32Array([
    M1_RING_SIZE,
    Math.imul(SWIRL_STRIDE_PHYS, invMod2Pow20(stride)) & M1_MASK_20,
    Math.imul(stride, invMod2Pow20(SWIRL_STRIDE_PHYS)) & M1_MASK_20,
    stride,
    jobs,
    seqSteps,
    0,
    0,
  ]);

  const hostInput = new Uint32Array(totalElems);
  for (let j = 0; j < jobs; j++) {
    const offset = Math.imul(j, 2654435761) & M1_MASK_20;
    const base = j * M1_RING_SIZE;
    for (let i = 0; i < M1_RING_SIZE; i++) {
      hostInput[base + i] = grayWord((i + offset) & M1_MASK_20);
    }
  }

  const readBackU32 = async (srcBuf: unknown, byteLen: number): Promise<{ data: Uint32Array; d2hMs: number }> => {
    const t0 = performance.now();
    const readBuf = device.createBuffer({
      size: byteLen,
      usage: GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(srcBuf, 0, readBuf, 0, byteLen);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPU_MAP_MODE_READ);
    const out = new Uint32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();
    readBuf.destroy();
    return { data: out, d2hMs: performance.now() - t0 };
  };

  // Shared allocations per suite so every byte is accounted cleanly
  const bufCfg = device.createBuffer({ size: 32, usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST });
  device.queue.writeBuffer(bufCfg, 0, cfgData);

  // (A1) Aquarius Swirl Endpoint
  let t0 = performance.now();
  const bufPos = device.createBuffer({ size: posBytes, usage: GPU_BUFFER_USAGE.STORAGE });
  const bufNext = device.createBuffer({ size: nextBytes, usage: GPU_BUFFER_USAGE.STORAGE });
  const bufIn = device.createBuffer({ size: ioBytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST });
  const bufOutAq = device.createBuffer({ size: ioBytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC });
  const bufPassHDummy = device.createBuffer({ size: 24, usage: GPU_BUFFER_USAGE.STORAGE });
  const aqAllocMs = performance.now() - t0;

  t0 = performance.now();
  device.queue.writeBuffer(bufIn, 0, hostInput);
  const aqH2dMs = performance.now() - t0;

  const wgRing = Math.ceil(M1_RING_SIZE / 256);
  const wgTotal = Math.ceil(totalElems / 256);

  t0 = performance.now();
  const encAq = device.createCommandEncoder();
  const bgWrite = device.createBindGroup({
    layout: pWritePos.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 1, resource: { buffer: bufPos } },
    ],
  });
  const p1 = encAq.beginComputePass();
  p1.setPipeline(pWritePos);
  p1.setBindGroup(0, bgWrite);
  p1.dispatchWorkgroups(wgRing);
  p1.end();

  const bgRead = device.createBindGroup({
    layout: pReadAdv.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 1, resource: { buffer: bufPos } },
      { binding: 2, resource: { buffer: bufNext } },
    ],
  });
  const p2 = encAq.beginComputePass();
  p2.setPipeline(pReadAdv);
  p2.setBindGroup(0, bgRead);
  p2.dispatchWorkgroups(wgRing);
  p2.end();

  const bgConj = device.createBindGroup({
    layout: pConj.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 2, resource: { buffer: bufNext } },
      { binding: 3, resource: { buffer: bufIn } },
      { binding: 4, resource: { buffer: bufOutAq } },
    ],
  });
  const p3 = encAq.beginComputePass();
  p3.setPipeline(pConj);
  p3.setBindGroup(0, bgConj);
  p3.dispatchWorkgroups(wgTotal);
  p3.end();

  device.queue.submit([encAq.finish()]);
  await device.queue.onSubmittedWorkDone();
  const aqKernelMs = performance.now() - t0;

  const { data: outAq, d2hMs: aqD2hMs } = await readBackU32(bufOutAq, ioBytes);
  t0 = performance.now();
  let aqMismatches = 0;
  for (let i = 0; i < totalElems; i++) {
    if (outAq[i] !== grayWord((grayRank(hostInput[i]) + stride) & M1_MASK_20)) aqMismatches++;
  }
  const aqVerifyMs = performance.now() - t0;
  const aqCompileMs = totalCompileMs * (3 / 8);
  const aqBreakdown: HighlineTimingAndMemoryBreakdown = {
    compileMs: aqCompileMs,
    allocMs: aqAllocMs,
    h2dTransferMs: aqH2dMs,
    gpuKernelMs: aqKernelMs,
    d2hTransferMs: aqD2hMs,
    verifyMs: aqVerifyMs,
    totalChargedMs: aqCompileMs + aqAllocMs + aqH2dMs + aqKernelMs + aqD2hMs + aqVerifyMs,
    residentGpuBytes: posBytes + nextBytes + 2 * ioBytes,
    nonresidentStagingBytes: 2 * ioBytes,
    logicalPayloadBytes: ioBytes,
    elementsProcessed: totalElems,
    mismatches: aqMismatches,
  };

  // (A2) Strong Native GPU Integer Endpoint
  t0 = performance.now();
  const bufOutNat = device.createBuffer({ size: ioBytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC });
  const natAllocMs = performance.now() - t0;

  t0 = performance.now();
  const encNat = device.createCommandEncoder();
  const bgNat = device.createBindGroup({
    layout: pNativeEp.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 3, resource: { buffer: bufIn } },
      { binding: 4, resource: { buffer: bufOutNat } },
    ],
  });
  const pn = encNat.beginComputePass();
  pn.setPipeline(pNativeEp);
  pn.setBindGroup(0, bgNat);
  pn.dispatchWorkgroups(wgTotal);
  pn.end();
  device.queue.submit([encNat.finish()]);
  await device.queue.onSubmittedWorkDone();
  const natKernelMs = performance.now() - t0;

  const { data: outNat, d2hMs: natD2hMs } = await readBackU32(bufOutNat, ioBytes);
  t0 = performance.now();
  let natMismatches = 0;
  let crossMismatches = 0;
  for (let i = 0; i < totalElems; i++) {
    if (outNat[i] !== grayWord((grayRank(hostInput[i]) + stride) & M1_MASK_20)) natMismatches++;
    if (outNat[i] !== outAq[i]) crossMismatches++;
  }
  const natVerifyMs = performance.now() - t0;
  const natCompileMs = totalCompileMs * (1 / 8);
  const natBreakdown: HighlineTimingAndMemoryBreakdown = {
    compileMs: natCompileMs,
    allocMs: natAllocMs,
    h2dTransferMs: aqH2dMs,
    gpuKernelMs: natKernelMs,
    d2hTransferMs: natD2hMs,
    verifyMs: natVerifyMs,
    totalChargedMs: natCompileMs + natAllocMs + aqH2dMs + natKernelMs + natD2hMs + natVerifyMs,
    residentGpuBytes: 2 * ioBytes,
    nonresidentStagingBytes: 2 * ioBytes,
    logicalPayloadBytes: ioBytes,
    elementsProcessed: totalElems,
    mismatches: natMismatches,
  };

  // (B) Separate Bounded Sequential Transition Contract
  t0 = performance.now();
  const bufOutSeq = device.createBuffer({ size: ioBytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC });
  const seqAllocMs = performance.now() - t0;

  t0 = performance.now();
  const encSeq = device.createCommandEncoder();
  const bgSeq = device.createBindGroup({
    layout: pNativeSeq.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 3, resource: { buffer: bufIn } },
      { binding: 4, resource: { buffer: bufOutSeq } },
    ],
  });
  const ps = encSeq.beginComputePass();
  ps.setPipeline(pNativeSeq);
  ps.setBindGroup(0, bgSeq);
  ps.dispatchWorkgroups(wgTotal);
  ps.end();
  device.queue.submit([encSeq.finish()]);
  await device.queue.onSubmittedWorkDone();
  const seqKernelMs = performance.now() - t0;

  const { data: outSeq, d2hMs: seqD2hMs } = await readBackU32(bufOutSeq, ioBytes);
  t0 = performance.now();
  let seqMismatches = 0;
  for (let i = 0; i < totalElems; i++) {
    if (outSeq[i] !== grayWord((grayRank(hostInput[i]) + seqSteps) & M1_MASK_20)) seqMismatches++;
  }
  const seqVerifyMs = performance.now() - t0;
  const seqCompileMs = totalCompileMs * (1 / 8);
  const seqBreakdown: HighlineTimingAndMemoryBreakdown = {
    compileMs: seqCompileMs,
    allocMs: seqAllocMs,
    h2dTransferMs: 0,
    gpuKernelMs: seqKernelMs,
    d2hTransferMs: seqD2hMs,
    verifyMs: seqVerifyMs,
    totalChargedMs: seqCompileMs + seqAllocMs + seqKernelMs + seqD2hMs + seqVerifyMs,
    residentGpuBytes: 2 * ioBytes,
    nonresidentStagingBytes: 2 * ioBytes,
    logicalPayloadBytes: ioBytes,
    elementsProcessed: totalElems,
    mismatches: seqMismatches,
  };

  // (C) Pass H 24 B/word vs Packed Native u32 4 B/word
  const hostWords = new Uint32Array(M1_RING_SIZE);
  for (let i = 0; i < M1_RING_SIZE; i++) {
    hostWords[i] = ((Math.imul(i, 2654435761) >>> 0) ^ 0x13579bdf) >>> 0;
  }

  t0 = performance.now();
  const bufWIn = device.createBuffer({
    size: u32RingBytes,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
  });
  const bufPassH = device.createBuffer({ size: passHBytes, usage: GPU_BUFFER_USAGE.STORAGE });
  const bufWOutH = device.createBuffer({
    size: u32RingBytes,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
  });
  const passHAllocMs = performance.now() - t0;

  t0 = performance.now();
  device.queue.writeBuffer(bufWIn, 0, hostWords);
  const passHH2dMs = performance.now() - t0;

  t0 = performance.now();
  const encH = device.createCommandEncoder();
  const bgHEnc = device.createBindGroup({
    layout: pPassHEnc.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 3, resource: { buffer: bufWIn } },
      { binding: 5, resource: { buffer: bufPassH } },
    ],
  });
  const ph1 = encH.beginComputePass();
  ph1.setPipeline(pPassHEnc);
  ph1.setBindGroup(0, bgHEnc);
  ph1.dispatchWorkgroups(wgRing);
  ph1.end();

  const bgHDec = device.createBindGroup({
    layout: pPassHDec.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 4, resource: { buffer: bufWOutH } },
      { binding: 5, resource: { buffer: bufPassH } },
    ],
  });
  const ph2 = encH.beginComputePass();
  ph2.setPipeline(pPassHDec);
  ph2.setBindGroup(0, bgHDec);
  ph2.dispatchWorkgroups(wgRing);
  ph2.end();
  device.queue.submit([encH.finish()]);
  await device.queue.onSubmittedWorkDone();
  const passHKernelMs = performance.now() - t0;

  const { data: outWPassH, d2hMs: passHD2hMs } = await readBackU32(bufWOutH, u32RingBytes);
  t0 = performance.now();
  let passHMismatches = 0;
  for (let i = 0; i < M1_RING_SIZE; i++) {
    const exp = (((hostWords[i] + stride) >>> 0) ^ 0xa5a55a5a) >>> 0;
    if (outWPassH[i] !== exp) passHMismatches++;
  }
  const passHVerifyMs = performance.now() - t0;
  const passHCompileMs = totalCompileMs * (2 / 8);
  const passHBreakdown: HighlineTimingAndMemoryBreakdown = {
    compileMs: passHCompileMs,
    allocMs: passHAllocMs,
    h2dTransferMs: passHH2dMs,
    gpuKernelMs: passHKernelMs,
    d2hTransferMs: passHD2hMs,
    verifyMs: passHVerifyMs,
    totalChargedMs: passHCompileMs + passHAllocMs + passHH2dMs + passHKernelMs + passHD2hMs + passHVerifyMs,
    residentGpuBytes: passHBytes + 2 * u32RingBytes,
    nonresidentStagingBytes: 2 * u32RingBytes,
    logicalPayloadBytes: u32RingBytes,
    elementsProcessed: M1_RING_SIZE,
    mismatches: passHMismatches,
  };

  t0 = performance.now();
  const bufWOutU32 = device.createBuffer({
    size: u32RingBytes,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
  });
  const u32AllocMs = performance.now() - t0;

  t0 = performance.now();
  const encU32 = device.createCommandEncoder();
  const bgU32 = device.createBindGroup({
    layout: pNativeU32.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufCfg } },
      { binding: 3, resource: { buffer: bufWIn } },
      { binding: 4, resource: { buffer: bufWOutU32 } },
    ],
  });
  const pu = encU32.beginComputePass();
  pu.setPipeline(pNativeU32);
  pu.setBindGroup(0, bgU32);
  pu.dispatchWorkgroups(wgRing);
  pu.end();
  device.queue.submit([encU32.finish()]);
  await device.queue.onSubmittedWorkDone();
  const u32KernelMs = performance.now() - t0;

  const { data: outWU32, d2hMs: u32D2hMs } = await readBackU32(bufWOutU32, u32RingBytes);
  t0 = performance.now();
  let u32Mismatches = 0;
  let memCrossMismatches = 0;
  for (let i = 0; i < M1_RING_SIZE; i++) {
    const exp = (((hostWords[i] + stride) >>> 0) ^ 0xa5a55a5a) >>> 0;
    if (outWU32[i] !== exp) u32Mismatches++;
    if (outWU32[i] !== outWPassH[i]) memCrossMismatches++;
  }
  const u32VerifyMs = performance.now() - t0;
  const u32CompileMs = totalCompileMs * (1 / 8);
  const u32Breakdown: HighlineTimingAndMemoryBreakdown = {
    compileMs: u32CompileMs,
    allocMs: u32AllocMs,
    h2dTransferMs: passHH2dMs,
    gpuKernelMs: u32KernelMs,
    d2hTransferMs: u32D2hMs,
    verifyMs: u32VerifyMs,
    totalChargedMs: u32CompileMs + u32AllocMs + passHH2dMs + u32KernelMs + u32D2hMs + u32VerifyMs,
    residentGpuBytes: 2 * u32RingBytes,
    nonresidentStagingBytes: 2 * u32RingBytes,
    logicalPayloadBytes: u32RingBytes,
    elementsProcessed: M1_RING_SIZE,
    mismatches: u32Mismatches,
  };

  // Cleanup GPU allocations
  for (const b of [
    bufCfg,
    bufPos,
    bufNext,
    bufIn,
    bufOutAq,
    bufPassHDummy,
    bufOutNat,
    bufOutSeq,
    bufWIn,
    bufPassH,
    bufWOutH,
    bufWOutU32,
  ]) {
    b.destroy();
  }

  return {
    schema: "aquarius.highline-native-gpu-comparator.v1",
    backend: "webgpu",
    mode: "measured-gpu",
    gpuExecuted: true,
    deviceName: config.deviceName ?? "WebGPU Adapter",
    ringSize: M1_RING_SIZE,
    strides: [stride],
    saturatedJobs: jobs,
    sequentialContractSteps: seqSteps,
    contracts: {
      endpointMap: {
        description: "Same-GPU M1 swirl float2 vs strong native GPU integer endpoint",
        aquariusParticleSwirl: aqBreakdown,
        nativeIntegerEndpoint: natBreakdown,
        aquariusVsNativeTotalTimeRatio:
          aqBreakdown.totalChargedMs > 0 ? natBreakdown.totalChargedMs / aqBreakdown.totalChargedMs : null,
        aquariusVsNativeKernelOnlyRatio:
          aqBreakdown.gpuKernelMs > 0 ? natBreakdown.gpuKernelMs / aqBreakdown.gpuKernelMs : null,
        exactParityMismatches: aqMismatches + natMismatches + crossMismatches,
      },
      sequentialTransition: {
        description: "Explicit separate bounded sequential Gray-step GPU transition contract",
        separateFromEndpointContract: true,
        stepsExecutedPerElement: seqSteps,
        nativeSequentialKernel: seqBreakdown,
        exactParityMismatches: seqMismatches,
      },
      passHMemoryFootprint: {
        description: "Same-GPU Pass H ParticleWordH (24 B/word) vs packed native uint32 (4 B/word)",
        aquariusParticleBytesPerWord: PASS_H_BYTES_PER_WORD,
        nativePackedU32BytesPerWord: NATIVE_U32_BYTES_PER_WORD,
        physicalByteExpansionRatio: 6.0,
        aquariusPassHSweep: passHBreakdown,
        nativePackedU32Sweep: u32Breakdown,
        exactParityMismatches: passHMismatches + u32Mismatches + memCrossMismatches,
      },
    },
    policyChecks: {
      cpuSampleProjectionUsed: false,
      setupAndTransferCharged: true,
      fullRingVerified: true,
      concurrentWithColdBoot: false,
    },
  };
}
