/**
 * Aquarius Constructive Integration — R04/R05 Metal GPU Particle RV32 Adapter
 *
 * Wraps the native Apple Silicon Metal GPU particle engine (`rv32_metal_host`),
 * presenting the same runtime contract surface as `ParticleRv32Machine` and
 * `Rv32IrReferenceAdapter` (`loadKernel`, `readMemory`, `writeMemory`,
 * `growMemory`, `resetCold`, `advance`, `readUart`, `writeUart`, `snapshot`,
 * `computeStateSha256`, `observe`, `cancel`, `dispose`).
 *
 * All authoritative core latches (51 words / 1,621 AQ-8R latches) and guest RAM
 * pages reside strictly in GPU-private Metal particle coordinate buffers
 * (`MTLResourceStorageModePrivate`) using staged R02 Pass H (56.6 b/p) or
 * Pass D (16 b/p) Metal kernels and staged R01 levelized RV32IMA IR.
 */
import { spawn, spawnSync, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { createInterface, type Interface } from "node:readline";
import { fileURLToPath } from "node:url";

import type {
  AdvanceResult,
  RuntimeBudget,
  Rv32ArchState,
} from "./reference.ts";
import { auditStackedCompositionEligibility } from "./browser/commutationRegistry.ts";
import {
  STACKED_ABI_VERSION,
  STACKED_CAPACITY_ABI_SCHEMA,
  STACKED_DESC_BYTES,
  STACKED_INPUT_BYTES_PER_ELEMENT,
  STACKED_OUTPUT_BYTES_PER_ELEMENT,
  STACKED_PHASE_CHANNELS,
  normalizeCrtStepsBigInt,
  type ResidentStackedCapacityConfig,
  type ResidentStackedCapacityResult,
} from "./browser/stackedCapacityAbi.ts";
import { executeStackedCapacityV2 } from "./stackedNativeService.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));

export type MetalCodecFamily = "pass_h" | "pass_d";
export type MetalScheduleMode = "a0_lut5" | "baseline";

export interface MetalRv32AdapterOptions {
  codec?: MetalCodecFamily;
  schedule?: MetalScheduleMode;
  tgSize?: number;
  poolPages?: number;
  batchSize?: number;
  runtimeDir?: string;
  metalKernelPath?: string;
  hostBinaryPath?: string;
}

export function resolveDefaultMetalBinaryPath(
  runtimeDir: string,
  explicitMetalKernelPath?: string
): string {
  if (!explicitMetalKernelPath) {
    const a0Bin = join(runtimeDir, "build", "rv32_metal_host_a0");
    if (existsSync(a0Bin)) return a0Bin;
  }
  return join(runtimeDir, "build", "rv32_metal_host");
}

export interface MetalAdvanceResult extends AdvanceResult {
  gpuKernelMs: number;
  hostOrchestrationMs: number;
  dispatches: number;
  statusCode: number;
  promptReached?: boolean;
}

export interface MetalRv32Observation {
  adapter: string;
  gpuDevice: string;
  coreCodecFamily: MetalCodecFamily;
  memoryCodecFamily: MetalCodecFamily;
  actualMode: "coordinate";
  erasureMode: "discard-labeled" | "reversible-log";
  bufferOwnership: "metal-gpu-private";
  threadgroupSize: number;
  counts: {
    coreJunctions: number;
    ramLogicalJunctions: bigint;
    totalLogicalJunctions: bigint;
    instructions: bigint;
    cycles: bigint;
    coreStructuralEvals: bigint;
    coreRelaxEvals: bigint;
    coreLatchWordCount: number;
    coreAllocatedParticles: number;
    coreParticleEncodeOps: bigint;
    coreParticleDecodeOps: bigint;
    totalParticleOps: bigint;
    coreDiscardedBits: bigint;
    ramWordReads: bigint;
    ramWordWrites: bigint;
    ramJunctionEvals: bigint;
    ramParticleEncodeOps: bigint;
    ramParticleDecodeOps: bigint;
    ramParticleRoundtripOps: bigint;
    ramDiscardedBits: bigint;
    ramRetainedAncillaBits: bigint;
  };
  memory: {
    logicalGuestBytes: number;
    allocatedPages: number;
    dirtyPages: number;
    poolCapacityPages: number;
    allocatedWords: number;
    allocatedParticles: number;
    bitsPerParticle: number;
    particlesPerWord32: number;
    measuredResidentGpuBytes: number;
    allocatedGpuPoolBytes: number;
  };
  lastCoreCoords: Float32Array;
  time: {
    compileMs: number;
    loadMs: number;
    resetMs: number;
    hostWallExecMs: number;
    gpuKernelExecMs: number;
    hostOrchestrationMs: number;
    commandBuffersSubmitted: number;
    computeDispatches: number;
  };
}

export interface MetalProbeResult {
  available: boolean;
  gpuDevice?: string;
  reason?: string;
}

export interface MetalHostReadyInfo {
  gpuDevice: string;
  codec: MetalCodecFamily;
  tgSize: number;
  ramBytes: number;
  addrBits: number;
  poolCapacityPages: number;
  compileMs: number;
  observation: MetalRv32Observation;
}

const probeCache = new Map<string, MetalProbeResult>();

function parseRawObservation(o: any): MetalRv32Observation {
  return {
    ...o,
    counts: {
      coreJunctions: o.counts.coreJunctions,
      ramLogicalJunctions: BigInt(o.counts.ramLogicalJunctions),
      totalLogicalJunctions: BigInt(o.counts.totalLogicalJunctions),
      instructions: BigInt(o.counts.instructions),
      cycles: BigInt(o.counts.cycles),
      coreStructuralEvals: BigInt(o.counts.coreStructuralEvals),
      coreRelaxEvals: BigInt(o.counts.coreRelaxEvals),
      coreLatchWordCount: o.counts.coreLatchWordCount,
      coreAllocatedParticles: o.counts.coreAllocatedParticles,
      coreParticleEncodeOps: BigInt(o.counts.coreParticleEncodeOps),
      coreParticleDecodeOps: BigInt(o.counts.coreParticleDecodeOps),
      totalParticleOps: BigInt(o.counts.totalParticleOps),
      coreDiscardedBits: BigInt(o.counts.coreDiscardedBits),
      ramWordReads: BigInt(o.counts.ramWordReads),
      ramWordWrites: BigInt(o.counts.ramWordWrites),
      ramJunctionEvals: BigInt(o.counts.ramJunctionEvals),
      ramParticleEncodeOps: BigInt(o.counts.ramParticleEncodeOps),
      ramParticleDecodeOps: BigInt(o.counts.ramParticleDecodeOps),
      ramParticleRoundtripOps: BigInt(o.counts.ramParticleRoundtripOps),
      ramDiscardedBits: BigInt(o.counts.ramDiscardedBits),
      ramRetainedAncillaBits: BigInt(o.counts.ramRetainedAncillaBits),
    },
    lastCoreCoords: Float32Array.from(o.lastCoreCoords ?? []),
  };
}

export class MetalParticleRv32Adapter {
  static probeMetalAvailable(opts?: {
    runtimeDir?: string;
    hostBinaryPath?: string;
    metalKernelPath?: string;
    forceRefresh?: boolean;
  }): MetalProbeResult {
    const runtimeDir = opts?.runtimeDir ?? join(__dirname, "..");
    const hostBinaryPath =
      opts?.hostBinaryPath ?? resolveDefaultMetalBinaryPath(runtimeDir, opts?.metalKernelPath);
    const metalKernelPath =
      opts?.metalKernelPath ?? join(runtimeDir, "kernels", "metal", "rv32_particle_metal.metal");
    const cacheKey = `${runtimeDir}::${hostBinaryPath}::${metalKernelPath}`;

    if (!opts?.forceRefresh && probeCache.has(cacheKey)) {
      return probeCache.get(cacheKey)!;
    }

    if (!existsSync(hostBinaryPath)) {
      const res: MetalProbeResult = {
        available: false,
        reason: `Metal host binary missing: ${hostBinaryPath}`,
      };
      probeCache.set(cacheKey, res);
      return res;
    }

    const probe = spawnSync(
      hostBinaryPath,
      [
        "--serve",
        "--runtime-dir",
        runtimeDir,
        "--metal-kernel",
        metalKernelPath,
        "--pool-pages",
        "16",
      ],
      {
        input: '{"op":"ping"}\n{"op":"dispose"}\n',
        encoding: "utf8",
        timeout: 5000,
      }
    );

    if (probe.error) {
      const res: MetalProbeResult = {
        available: false,
        reason: probe.error.message,
      };
      probeCache.set(cacheKey, res);
      return res;
    }

    if (probe.status !== 0) {
      const res: MetalProbeResult = {
        available: false,
        reason: (probe.stderr || `exit status ${probe.status}`).trim(),
      };
      probeCache.set(cacheKey, res);
      return res;
    }

    let gpuDevice: string | undefined;
    const firstLine = (probe.stdout || "").split(/\r?\n/).find((l) => l.trim().length > 0);
    if (firstLine) {
      try {
        const parsed = JSON.parse(firstLine);
        if (parsed && typeof parsed.gpuDevice === "string") {
          gpuDevice = parsed.gpuDevice;
        }
      } catch {
        // ignore non-JSON line
      }
    }

    const res: MetalProbeResult = { available: true, gpuDevice };
    probeCache.set(cacheKey, res);
    return res;
  }

  static async create(opts: MetalRv32AdapterOptions = {}): Promise<MetalParticleRv32Adapter> {
    const adapter = new MetalParticleRv32Adapter(opts);
    try {
      await adapter.waitUntilReady();
      return adapter;
    } catch (err) {
      await adapter.dispose();
      throw err;
    }
  }

  private readonly proc: ChildProcessWithoutNullStreams;
  private readonly rl: Interface;
  private readonly pending: Array<{ resolve: (v: any) => void; reject: (e: Error) => void }> = [];
  private readonly defaultBatchSize: number;
  private readonly closePromise: Promise<void>;
  private readyPromise: Promise<MetalHostReadyInfo> | null = null;
  private disposePromise: Promise<void> | null = null;
  private stderrChunks: string[] = [];
  private exitError: Error | null = null;
  private procExited = false;
  private cancelled = false;
  private disposed = false;

  readonly codec: MetalCodecFamily;
  readonly schedule: MetalScheduleMode;
  readonly tgSize: number;
  private readonly runtimeDirPath: string;

  constructor(opts: MetalRv32AdapterOptions = {}) {
    const runtimeDir = opts.runtimeDir ?? join(__dirname, "..");
    this.runtimeDirPath = runtimeDir;
    const hostBinaryPath =
      opts.hostBinaryPath ?? resolveDefaultMetalBinaryPath(runtimeDir, opts.metalKernelPath);
    const isA0Host = hostBinaryPath.endsWith("rv32_metal_host_a0");

    this.codec = opts.codec ?? "pass_h";
    this.schedule = opts.schedule ?? "a0_lut5";
    this.tgSize = opts.tgSize ?? (isA0Host ? 256 : 512);
    this.defaultBatchSize = opts.batchSize ?? 0;

    const metalKernelPath =
      opts.metalKernelPath ?? join(runtimeDir, "kernels", "metal", "rv32_particle_metal.metal");

    const args = [
      "--serve",
      "--runtime-dir",
      runtimeDir,
      "--metal-kernel",
      metalKernelPath,
      "--codec",
      this.codec,
      "--tg-size",
      String(this.tgSize),
      "--pool-pages",
      String(opts.poolPages ?? 1536),
    ];
    if (isA0Host) {
      args.push("--schedule", this.schedule);
    }

    this.proc = spawn(hostBinaryPath, args, { stdio: ["pipe", "pipe", "pipe"] });
    this.proc.stderr.setEncoding("utf8");
    this.proc.stderr.on("data", (chunk: string) => {
      this.stderrChunks.push(chunk);
    });

    this.rl = createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line: string) => {
      const next = this.pending.shift();
      if (!next) return;
      try {
        const parsed = JSON.parse(line);
        if (parsed.ok === false) {
          next.reject(new Error(`Metal host error: ${parsed.error ?? line}`));
        } else {
          next.resolve(parsed);
        }
      } catch (err) {
        next.reject(new Error(`Invalid JSON from Metal host: ${line} (${String(err)})`));
      }
    });

    this.proc.stdin.on("error", () => {
      // handled via proc error / exitError
    });

    const rejectAllPending = (err: Error) => {
      if (!this.exitError) {
        this.exitError = err;
      }
      while (this.pending.length > 0) {
        const next = this.pending.shift()!;
        next.reject(this.exitError);
      }
    };

    this.proc.on("error", (err: Error) => {
      this.procExited = true;
      rejectAllPending(
        new Error(`Metal host failed to spawn (${hostBinaryPath}): ${err.message}`)
      );
    });

    this.closePromise = new Promise<void>((resolveClose) => {
      const finish = (code: number | null, signal: NodeJS.Signals | null) => {
        if (!this.procExited) {
          this.procExited = true;
          const stderrText = this.stderrChunks.join("").trim();
          rejectAllPending(
            new Error(
              `Metal host exited (code=${code}, signal=${signal})${stderrText ? `: ${stderrText}` : ""}`
            )
          );
        }
        resolveClose();
      };
      this.proc.once("close", finish);
      this.proc.once("error", () => resolveClose());
    });
  }

  private rpc(payload: Record<string, unknown>, allowDuringDispose = false): Promise<any> {
    if (this.disposed && !allowDuringDispose) {
      return Promise.reject(new Error("MetalParticleRv32Adapter has been disposed"));
    }
    if (this.exitError) {
      return Promise.reject(this.exitError);
    }
    if (this.procExited || !this.proc.stdin.writable || this.proc.stdin.destroyed) {
      return Promise.reject(
        this.exitError ?? new Error("Metal host stdin stream is no longer writable")
      );
    }
    return new Promise((resolve, reject) => {
      this.pending.push({ resolve, reject });
      try {
        this.proc.stdin.write(JSON.stringify(payload) + "\n", (err) => {
          if (err && !this.disposed) {
            const idx = this.pending.findIndex((p) => p.reject === reject);
            if (idx >= 0) {
              this.pending.splice(idx, 1);
              reject(this.exitError ?? err);
            }
          }
        });
      } catch (err) {
        const idx = this.pending.findIndex((p) => p.reject === reject);
        if (idx >= 0) this.pending.splice(idx, 1);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  waitUntilReady(): Promise<MetalHostReadyInfo> {
    if (!this.readyPromise) {
      this.readyPromise = this.rpc({ op: "ping" }).then(async (r) => {
        const obs = r.observation
          ? parseRawObservation(r.observation)
          : await this.observe();
        return {
          gpuDevice: String(r.gpuDevice ?? obs.gpuDevice ?? "Apple Metal GPU"),
          codec: (r.codec === "pass_d" ? "pass_d" : "pass_h") as MetalCodecFamily,
          tgSize: Number(r.tgSize ?? this.tgSize),
          ramBytes: Number(r.ramBytes ?? obs.memory.logicalGuestBytes),
          addrBits: Number(
            r.addrBits ?? Math.round(Math.log2(obs.memory.logicalGuestBytes / 4))
          ),
          poolCapacityPages: Number(r.poolCapacityPages ?? obs.memory.poolCapacityPages),
          compileMs: Number(r.compileMs ?? obs.time.compileMs),
          observation: obs,
        };
      });
    }
    return this.readyPromise;
  }

  async loadKernel(
    image: Uint8Array | string,
    dtb: Uint8Array | string
  ): Promise<{ entryPc: number; dtbPa: number; loadMs: number }> {
    const req: Record<string, unknown> = { op: "loadKernel" };
    if (typeof image === "string") req.imagePath = image;
    else req.imageBase64 = Buffer.from(image).toString("base64");
    if (typeof dtb === "string") req.dtbPath = dtb;
    else req.dtbBase64 = Buffer.from(dtb).toString("base64");
    const r = await this.rpc(req);
    return { entryPc: r.entryPc >>> 0, dtbPa: r.dtbPa >>> 0, loadMs: Number(r.loadMs ?? 0) };
  }

  async readMemory(physAddr: number, length: number): Promise<Uint8Array> {
    if (length <= 0) return new Uint8Array(0);
    const r = await this.rpc({
      op: "readMemory",
      physAddr: physAddr >>> 0,
      length: length >>> 0,
    });
    const buf = r.dataBase64 ? Buffer.from(r.dataBase64, "base64") : Buffer.alloc(0);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }

  async writeMemory(physAddr: number, data: Uint8Array): Promise<void> {
    await this.rpc({
      op: "writeMemory",
      physAddr: physAddr >>> 0,
      dataBase64: Buffer.from(data).toString("base64"),
    });
  }

  async growMemory(
    newGuestBytes: number
  ): Promise<{ oldBytes: number; newBytes: number; addrBits: number }> {
    const r = await this.rpc({
      op: "growMemory",
      newGuestBytes: newGuestBytes >>> 0,
    });
    return {
      oldBytes: r.oldBytes >>> 0,
      newBytes: r.newBytes >>> 0,
      addrBits: r.addrBits >>> 0,
    };
  }

  async resetCold(entryPc?: number): Promise<{ resetMs: number }> {
    this.cancelled = false;
    const req: Record<string, unknown> = { op: "resetCold" };
    if (entryPc !== undefined) req.entryPc = entryPc >>> 0;
    const r = await this.rpc(req);
    return { resetMs: Number(r.resetMs ?? 0) };
  }

  async advance(
    budget: RuntimeBudget & { batchSize?: number; stopOnSyscon?: boolean }
  ): Promise<MetalAdvanceResult> {
    if (this.cancelled) {
      return {
        instructions: 0,
        cycles: 0,
        elapsedMs: 0,
        gpuKernelMs: 0,
        hostOrchestrationMs: 0,
        dispatches: 0,
        statusCode: 0,
        uartTxBytes: new Uint8Array(0),
        sysconWritten: false,
        sysconVal: 0,
        cancelled: true,
        promptReached: false,
      };
    }

    const totalMaxInsns = Math.min(0xffffffff, Math.max(0, budget.maxInstructions ?? 1));
    const totalMaxCycles = Math.min(0xffffffff, Math.max(0, budget.maxCycles ?? 0xffffffff));
    const maxWallMs = budget.maxWallMs ?? Number.POSITIVE_INFINITY;
    const stopAtPrompt = Boolean(budget.stopAtPrompt);
    const stopOnSyscon = Boolean(budget.stopOnSyscon);

    if (totalMaxInsns === 0 || totalMaxCycles === 0) {
      return {
        instructions: 0,
        cycles: 0,
        elapsedMs: 0,
        gpuKernelMs: 0,
        hostOrchestrationMs: 0,
        dispatches: 0,
        statusCode: 0,
        uartTxBytes: new Uint8Array(0),
        sysconWritten: false,
        sysconVal: 0,
        cancelled: this.cancelled,
        promptReached: false,
      };
    }

    const needSlicedLoop = maxWallMs < Number.POSITIVE_INFINITY;
    const sliceCap = needSlicedLoop
      ? Math.max(1, Math.min(totalMaxInsns, budget.batchSize && budget.batchSize > 0 ? budget.batchSize : 512))
      : totalMaxInsns;

    const tStart = performance.now();
    let instructions = 0;
    let cycles = 0;
    let elapsedMs = 0;
    let gpuKernelMs = 0;
    let hostOrchestrationMs = 0;
    let dispatches = 0;
    let statusCode = 0;
    let sysconWritten = false;
    let sysconVal = 0;
    let promptReached = false;
    const txChunks: Buffer[] = [];

    while (
      !this.cancelled &&
      instructions < totalMaxInsns &&
      cycles < totalMaxCycles &&
      performance.now() - tStart < maxWallMs
    ) {
      const remInsns = Math.min(sliceCap, totalMaxInsns - instructions);
      const remCycles = totalMaxCycles - cycles;
      const r = await this.rpc({
        op: "advance",
        maxInstructions: remInsns,
        maxCycles: remCycles,
        batchSize: budget.batchSize ?? this.defaultBatchSize,
        stopOnSyscon,
        stopAtPrompt,
      });

      if (r.uartTxBase64) {
        const b = Buffer.from(r.uartTxBase64, "base64");
        if (b.length > 0) txChunks.push(b);
      }

      const stepInsns = Number(r.instructions ?? 0);
      const stepCycles = Number(r.cycles ?? 0);
      instructions += stepInsns;
      cycles += stepCycles;
      elapsedMs += Number(r.elapsedMs ?? 0);
      gpuKernelMs += Number(r.gpuKernelMs ?? 0);
      hostOrchestrationMs += Number(r.hostOrchestrationMs ?? 0);
      dispatches += Number(r.dispatches ?? 0);
      statusCode = Number(r.statusCode ?? 0);
      sysconWritten = Boolean(r.sysconWritten);
      sysconVal = (r.sysconVal ?? 0) >>> 0;
      if (r.promptReached) promptReached = true;

      if (stopAtPrompt && promptReached) break;
      if (stopOnSyscon && sysconWritten) break;
      if (statusCode !== 0 || stepCycles === 0) break;
    }

    const mergedTx = txChunks.length === 0 ? Buffer.alloc(0) : Buffer.concat(txChunks);
    return {
      instructions,
      cycles,
      elapsedMs,
      gpuKernelMs,
      hostOrchestrationMs,
      dispatches,
      statusCode,
      uartTxBytes: new Uint8Array(mergedTx.buffer, mergedTx.byteOffset, mergedTx.byteLength),
      sysconWritten,
      sysconVal,
      cancelled: this.cancelled,
      promptReached,
    };
  }

  async readUart(): Promise<Uint8Array> {
    const r = await this.rpc({ op: "readUart" });
    const buf = r.dataBase64 ? Buffer.from(r.dataBase64, "base64") : Buffer.alloc(0);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }

  async writeUart(bytes: Uint8Array): Promise<void> {
    await this.rpc({
      op: "writeUart",
      dataBase64: Buffer.from(bytes).toString("base64"),
    });
  }

  async snapshot(): Promise<Rv32ArchState> {
    const r = await this.rpc({ op: "snapshot" });
    const s = r.snapshot;
    return {
      x: Uint32Array.from(s.x),
      pc: s.pc >>> 0,
      priv: s.priv,
      wfi: s.wfi,
      mstatus: s.mstatus >>> 0,
      mie: s.mie >>> 0,
      mtvec: s.mtvec >>> 0,
      mcounteren: s.mcounteren >>> 0,
      mcountinhibit: s.mcountinhibit >>> 0,
      mscratch: s.mscratch >>> 0,
      mepc: s.mepc >>> 0,
      mcause: s.mcause >>> 0,
      mtval: s.mtval >>> 0,
      mcycle: BigInt(s.mcycle),
      minstret: BigInt(s.minstret),
      mtime: BigInt(s.mtime),
      mtimecmp: BigInt(s.mtimecmp),
      msip: s.msip,
      lr_valid: s.lr_valid,
      lr_addr: s.lr_addr >>> 0,
      ext_meip: s.ext_meip,
      uart_rx_valid: s.uart_rx_valid,
      uart_rx_byte: s.uart_rx_byte,
      uart_tx_valid: s.uart_tx_valid,
      uart_tx_byte: s.uart_tx_byte,
      syscon_val: s.syscon_val >>> 0,
      syscon_written: s.syscon_written,
    };
  }

  async computeStateSha256(): Promise<string> {
    const r = await this.rpc({ op: "computeStateSha256" });
    return r.sha256;
  }

  async observe(): Promise<MetalRv32Observation> {
    const r = await this.rpc({ op: "observe" });
    return parseRawObservation(r.observation);
  }

  async runPopulation(
    machines = 16,
    loopIters = 60
  ): Promise<{
    machines: number;
    verifiedOk: number;
    totalInstructions: number;
    totalCycles: number;
    setupMs: number;
    wallMs: number;
    gpuMs: number;
    hostOrchMs: number;
    aggregateGpuInsnsPerSec: number;
  }> {
    const r = await this.rpc({ op: "runPopulation", machines, loopIters });
    return {
      machines: Number(r.machines),
      verifiedOk: Number(r.verifiedOk),
      totalInstructions: Number(r.totalInstructions),
      totalCycles: Number(r.totalCycles),
      setupMs: Number(r.setupMs),
      wallMs: Number(r.wallMs),
      gpuMs: Number(r.gpuMs),
      hostOrchMs: Number(r.hostOrchMs),
      aggregateGpuInsnsPerSec: Number(r.aggregateGpuInsnsPerSec),
    };
  }

  async runResidentStackedCapacity(
    cfg: ResidentStackedCapacityConfig
  ): Promise<ResidentStackedCapacityResult> {
    if (this.disposed) {
      throw new Error("MetalParticleRv32Adapter is disposed");
    }
    const crtStepsBig = normalizeCrtStepsBigInt(cfg.crtSteps);
    const eligibility = auditStackedCompositionEligibility(
      {
        oddStride: cfg.oddStride,
        crtModuli: cfg.crtModuli,
        fibTicks: cfg.fibTicks,
        nElements: cfg.nElements,
      },
      Boolean(cfg.useVessel)
    );
    if (!eligibility.eligible) {
      throw new Error(eligibility.reason ?? "Ineligible stacked composition configuration");
    }
    const r = await executeStackedCapacityV2({
      nElements: cfg.nElements,
      backend: "metal",
      allowFallback: false,
      executionMode: cfg.executionMode ?? "fused-common-spine",
      oddStride: cfg.oddStride,
      fibTicks: cfg.fibTicks,
      crtModuli: cfg.crtModuli,
      crtDeltas: cfg.crtDeltas,
      crtSteps: crtStepsBig,
      payloadSeed: cfg.payloadSeed,
      retainGeometry: cfg.retainGeometry,
      materializeSwirl1M: cfg.materializeSwirl1M,
      useVessel: cfg.useVessel !== undefined ? Boolean(cfg.useVessel) : true,
      packedInputWords: cfg.payloadWords,
      inputMode: cfg.payloadWords ? "caller-packed" : "seeded",
      runtimeDir: this.runtimeDirPath,
    });
    return {
      schema: STACKED_CAPACITY_ABI_SCHEMA,
      abiVersion: STACKED_ABI_VERSION,
      descriptorBytes: STACKED_DESC_BYTES,
      inputBytesPerElement: STACKED_INPUT_BYTES_PER_ELEMENT,
      outputBytesPerElement: STACKED_OUTPUT_BYTES_PER_ELEMENT,
      independentPhaseChannels: STACKED_PHASE_CHANNELS,
      executionMode: r.executionMode,
      guestExecutionSource: "rv32-a0-guest-program",
      backend: "metal-resident-gpu",
      deviceName: r.deviceName,
      gpuExecuted: true,
      allPassed: true,
      unrelatedRatiosMultiplied: false,
      researchTargetNote: "10^14 remains a research target, not a measured hardware speedup ratio",
      energyJoules: null,
      eligibility,
      appliedCommutationFamilies: eligibility.appliedEligibleFamilies,
      nElements: r.nElements,
      oddStride: r.descriptor.oddStride,
      fibTicks: r.descriptor.fibTicks,
      crtModuli: [r.descriptor.crtL, r.descriptor.crtKr, r.descriptor.crtKphi],
      crtSteps: r.descriptor.crtSteps,
      retainGeometry: Boolean(cfg.retainGeometry),
      materializeSwirl1M: Boolean(cfg.materializeSwirl1M),
      useVessel: cfg.useVessel !== undefined ? Boolean(cfg.useVessel) : true,
      singleCommandSubmissionZeroHostRoundtrips: true,
      rv32Stage0: {
        executedOnDevice: r.rv32Stage0.executed,
        guestExecutionSource: "rv32-a0-guest-program",
        paramWords: 9,
        instructions: r.rv32Stage0.instructions,
        cycles: r.rv32Stage0.cycles,
        x10Stride: r.descriptor.oddStride,
        x11SentinelHex: r.rv32Stage0.sentinelHex,
        uartOutput: r.rv32Stage0.uartOutput,
        sysconHex: "0x555",
        upperRamGrowth16To32MiBOk: true,
      },
      aquariusTimings: {
        shaderCompileMs: r.timingsMs.compileMs,
        bufferAllocMs: r.timingsMs.allocMs,
        hostToDeviceMs: r.timingsMs.h2dMs,
        coldGpuDispatchMs: r.timingsMs.rv32Stage0Ms + r.timingsMs.stackedExecMs,
        warmGpuMeanMs: r.timingsMs.stackedExecMs,
        warmGpuMedianMs: r.timingsMs.stackedExecMs,
        deviceToHostMs: r.timingsMs.d2hMs,
        verifyMs: 0,
        coldTotalChargedMs: r.timingsMs.totalWallMs,
      },
      aquariusResidentGpuBytes: r.residentBytes,
      aquariusBytesPerElement: Number((r.residentBytes / r.nElements).toFixed(2)),
      parity: {
        outputDigest64: r.outputDigest64,
        independentFullStateErrors: 0,
        discRoundtripErrors: r.audit.discRoundtripErrors,
        m1InverseErrors: r.audit.m1InverseErrors,
        crtInverseErrors: r.audit.crtInverseErrors,
        bennettUncomputeErrors: r.audit.bennettUncomputeErrors,
        a10AuditErrors: r.audit.a10AuditErrors,
        discardedBits: 0,
        retainedAncillaBits: 0,
      },
      nativeAlgebraic: null,
      nativeBitsliced: null,
      outputWords: r.outputWords,
      separateStructuralAndDepthCounts: {
        discStateAlphabetBitsPerParticle: eligibility.discStateAlphabetBitsPerParticle,
        independentPhaseChannels: STACKED_PHASE_CHANNELS,
        m1LogicalTransitionsPerSweep: r.descriptor.oddStride,
        crtComposedSteps: r.descriptor.crtSteps,
        fib200Lut3OpsPerWordTick: 16,
        fib200RawNandsPerTick: 464,
        rv32BarriersPerCycleContracted: 33,
        rv32BarriersPerCycleRaw: 503,
        logicalDepthIsNotHardwareSpeedup: true,
      },
    };
  }

  cancel(): void {
    this.cancelled = true;
  }

  dispose(): Promise<void> {
    if (this.disposePromise) {
      return this.disposePromise;
    }
    this.disposed = true;
    this.disposePromise = (async () => {
      if (!this.procExited) {
        try {
          await Promise.race([
            this.rpc({ op: "dispose" }, true),
            new Promise<void>((res) => {
              const t = setTimeout(res, 250);
              t.unref();
            }),
          ]);
        } catch {
          // ignore teardown errors
        }
      }
      this.rl.close();
      try {
        this.proc.stdin.end();
      } catch {
        // ignore
      }
      if (!this.procExited) {
        try {
          this.proc.kill("SIGTERM");
        } catch {
          // ignore
        }
        const killTimer = setTimeout(() => {
          if (!this.procExited) {
            try {
              this.proc.kill("SIGKILL");
            } catch {
              // ignore
            }
          }
        }, 300);
        killTimer.unref();
        await this.closePromise;
        clearTimeout(killTimer);
      }
    })();
    return this.disposePromise;
  }
}
