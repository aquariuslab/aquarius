/**
 * Aquarius Constructive Integration — Wave 009 CUDA A0 Particle RV32 Adapter
 *
 * Wraps the native NVIDIA CUDA GPU particle engine (`rv32_cuda_host --serve`),
 * presenting the exact same runtime surface as `MetalParticleRv32Adapter` and
 * `ParticleRv32Machine` (`loadKernel`, `readMemory`, `writeMemory`, `growMemory`,
 * `resetCold`, `advance`, `readUart`, `writeUart`, `snapshot`, `computeStateSha256`,
 * `observe`, `cancel`, `dispose`).
 *
 * Defaults to Theorem A0 contracted LUT5 dispatch (`a0-lut5`, 35 TG barriers vs
 * 503 baseline, 8.7 KiB SMEM) while preserving strict `cuda-gpu-private` particle
 * coordinate ownership (`cudaMalloc`, zero shadow integer state arrays).
 */
import { spawn, spawnSync, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { createInterface, type Interface } from "node:readline";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import type {
  AdvanceResult,
  Rv32ArchState,
  RuntimeBudget,
} from "./reference.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));

export type CudaCodecFamily = "pass_h" | "pass_d";
export type CudaScheduleMode = "a0-lut5" | "a0-lut3" | "a0-vec" | "baseline";

export interface CudaRv32AdapterOptions {
  codec?: CudaCodecFamily;
  schedule?: CudaScheduleMode;
  a0ArtifactsDir?: string;
  blockSize?: number;
  poolPages?: number;
  batchSize?: number;
  deviceId?: number;
  runtimeDir?: string;
  hostBinaryPath?: string;
  /** Optional custom spawn argv override (used by static/mock protocol tests). */
  spawnArgsOverride?: string[];
}

export interface CudaAdvanceResult extends AdvanceResult {
  gpuKernelMs: number;
  hostOrchestrationMs: number;
  dispatches: number;
  statusCode: number;
  promptReached: boolean;
}

export interface CudaRv32Observation {
  adapter: string;
  gpuDevice: string;
  cudaComputeCapability: string;
  scheduleMode?: CudaScheduleMode;
  barriersPerCycle?: number;
  coreCodecFamily: CudaCodecFamily;
  memoryCodecFamily: CudaCodecFamily;
  actualMode: "coordinate";
  erasureMode: "discard-labeled" | "reversible-log";
  bufferOwnership: "cuda-gpu-private";
  blockSize: number;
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
    usableWordBits?: number;
    particlesPerWord32: number;
    measuredResidentGpuBytes: number;
    allocatedGpuPoolBytes: number;
  };
  lastCoreCoords: Float32Array;
  time: {
    fetchMs: number;
    compileMs: number;
    allocateMs: number;
    loadMs: number;
    resetMs: number;
    hostWallExecMs: number;
    gpuKernelExecMs: number;
    hostOrchestrationMs: number;
    kernelLaunches: number;
  };
}

export function resolveDefaultCudaBinaryPath(): string {
  const stagedBin = join(__dirname, "..", "build", "rv32_cuda_host");
  if (existsSync(stagedBin)) return stagedBin;
  const laneBin = join(__dirname, "..", "..", "..", "..", "..", "lanes", "gpu", "build", "rv32_cuda_host");
  if (existsSync(laneBin)) return laneBin;
  return stagedBin;
}

export function resolveDefaultRuntimeDir(): string {
  return join(__dirname, "..");
}

export function resolveDefaultA0ArtifactsDir(): string {
  const stagedA0 = join(__dirname, "..", "fixtures", "a0-schedule");
  if (existsSync(stagedA0)) return stagedA0;
  return join(__dirname, "..", "..", "..", "..", "..", "lanes", "gpu-optimization", "artifacts");
}

export interface CudaProbeResult {
  available: boolean;
  gpuDevice?: string;
  reason?: string;
}

const cudaProbeCache = new Map<string, CudaProbeResult>();

export class CudaParticleRv32Adapter {
  /**
   * Local-only check for a compiled `rv32_cuda_host` binary on the current host.
   * Never invokes remote GPU rack inventory tools.
   */
  static probeCudaAvailable(opts?: {
    runtimeDir?: string;
    a0ArtifactsDir?: string;
    hostBinaryPath?: string;
    schedule?: CudaScheduleMode;
    forceRefresh?: boolean;
  }): CudaProbeResult {
    const runtimeDir = opts?.runtimeDir ?? resolveDefaultRuntimeDir();
    const a0ArtifactsDir = opts?.a0ArtifactsDir ?? resolveDefaultA0ArtifactsDir();
    const hostBinaryPath = opts?.hostBinaryPath ?? resolveDefaultCudaBinaryPath();
    const schedule = opts?.schedule ?? "a0-lut5";
    const key = `${runtimeDir}::${hostBinaryPath}::${schedule}`;
    if (!opts?.forceRefresh && cudaProbeCache.has(key)) {
      return cudaProbeCache.get(key)!;
    }
    if (!existsSync(hostBinaryPath)) {
      const res: CudaProbeResult = {
        available: false,
        reason: `Local CUDA host binary not built on this machine (${hostBinaryPath})`,
      };
      cudaProbeCache.set(key, res);
      return res;
    }
    const args = [
      "--serve",
      "--runtime-dir",
      runtimeDir,
      "--schedule",
      schedule,
      "--pool-pages",
      "16",
    ];
    if (existsSync(a0ArtifactsDir)) {
      args.push("--a0-artifacts-dir", a0ArtifactsDir);
    }
    const probe = spawnSync(hostBinaryPath, args, {
      input: '{"op":"observe"}\n{"op":"dispose"}\n',
      encoding: "utf8",
      timeout: 5000,
    });
    if (probe.error || probe.status !== 0) {
      const res: CudaProbeResult = {
        available: false,
        reason: probe.error?.message ?? (probe.stderr || `exit status ${probe.status}`).trim(),
      };
      cudaProbeCache.set(key, res);
      return res;
    }
    let gpuDevice: string | undefined;
    const firstLine = (probe.stdout || "").split(/\r?\n/).find((l) => l.trim().length > 0);
    if (firstLine) {
      try {
        const parsed = JSON.parse(firstLine);
        gpuDevice = parsed?.observation?.gpuDevice;
      } catch {
        // ignore
      }
    }
    const res: CudaProbeResult = { available: true, gpuDevice };
    cudaProbeCache.set(key, res);
    return res;
  }

  static async create(opts: CudaRv32AdapterOptions = {}): Promise<CudaParticleRv32Adapter> {
    const adapter = new CudaParticleRv32Adapter(opts);
    try {
      await adapter.observe();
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
  private stderrChunks: string[] = [];
  private exitError: Error | null = null;
  private cancelled = false;
  private disposed = false;

  readonly codec: CudaCodecFamily;
  readonly schedule: CudaScheduleMode;
  readonly blockSize: number;
  readonly hostBinaryPath: string;

  constructor(opts: CudaRv32AdapterOptions = {}) {
    this.codec = opts.codec ?? "pass_h";
    this.schedule = opts.schedule ?? "a0-lut5";
    this.blockSize = opts.blockSize ?? (this.schedule === "a0-vec" ? 64 : 256);
    this.defaultBatchSize = opts.batchSize ?? 0;

    const runtimeDir = opts.runtimeDir ?? resolveDefaultRuntimeDir();
    const a0ArtifactsDir = opts.a0ArtifactsDir ?? resolveDefaultA0ArtifactsDir();
    this.hostBinaryPath = opts.hostBinaryPath ?? resolveDefaultCudaBinaryPath();

    if (!opts.spawnArgsOverride && !existsSync(this.hostBinaryPath)) {
      throw new Error(
        `CUDA RV32 host binary not found at ${this.hostBinaryPath}. ` +
          `Build it on a CUDA host with 'make -C lanes/gpu/cuda' (never silently falling back to CPU).`
      );
    }

    const args = opts.spawnArgsOverride ?? [
      "--serve",
      "--runtime-dir",
      runtimeDir,
      "--a0-artifacts-dir",
      a0ArtifactsDir,
      "--schedule",
      this.schedule,
      "--codec",
      this.codec,
      "--block-size",
      String(this.blockSize),
      "--pool-pages",
      String(opts.poolPages ?? 4096),
      "--device",
      String(opts.deviceId ?? 0),
    ];

    this.proc = spawn(this.hostBinaryPath, args, { stdio: ["pipe", "pipe", "pipe"] });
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
          next.reject(new Error(`CUDA host error: ${parsed.error ?? line}`));
        } else {
          next.resolve(parsed);
        }
      } catch (err) {
        next.reject(new Error(`Invalid JSON from CUDA host: ${line} (${String(err)})`));
      }
    });

    this.proc.stdin.on("error", () => {
      // handled via exitError
    });

    this.proc.on("error", (err: Error) => {
      this.exitError = new Error(`CUDA host failed to spawn (${this.hostBinaryPath}): ${err.message}`);
      while (this.pending.length > 0) {
        const next = this.pending.shift()!;
        next.reject(this.exitError);
      }
    });

    this.proc.on("exit", (code, signal) => {
      this.exitError = new Error(
        `CUDA host exited unexpectedly (code=${code}, signal=${signal}): ${this.stderrChunks.join("")}`
      );
      while (this.pending.length > 0) {
        const next = this.pending.shift()!;
        next.reject(this.exitError);
      }
    });
  }

  private rpc(payload: Record<string, unknown>): Promise<any> {
    if (this.disposed) {
      return Promise.reject(new Error("CudaParticleRv32Adapter has been disposed"));
    }
    if (this.exitError) {
      return Promise.reject(this.exitError);
    }
    return new Promise((resolve, reject) => {
      this.pending.push({ resolve, reject });
      this.proc.stdin.write(JSON.stringify(payload) + "\n");
    });
  }

  async loadKernel(
    image: Uint8Array | string,
    dtb: Uint8Array | string
  ): Promise<{ entryPc: number; dtbPa: number; fetchMs: number; loadMs: number }> {
    const req: Record<string, unknown> = { op: "loadKernel" };
    if (typeof image === "string") req.imagePath = image;
    else req.imageBase64 = Buffer.from(image).toString("base64");
    if (typeof dtb === "string") req.dtbPath = dtb;
    else req.dtbBase64 = Buffer.from(dtb).toString("base64");
    const r = await this.rpc(req);
    return {
      entryPc: r.entryPc >>> 0,
      dtbPa: r.dtbPa >>> 0,
      fetchMs: r.fetchMs ?? 0,
      loadMs: r.loadMs ?? 0,
    };
  }

  async writeMemory(physAddr: number, data: Uint8Array): Promise<void> {
    await this.rpc({
      op: "writeMemory",
      physAddr: physAddr >>> 0,
      dataBase64: Buffer.from(data).toString("base64"),
    });
  }

  async readMemory(physAddr: number, length: number): Promise<Uint8Array> {
    const r = await this.rpc({
      op: "readMemory",
      physAddr: physAddr >>> 0,
      length: length >>> 0,
    });
    const buf = r.dataBase64 ? Buffer.from(r.dataBase64, "base64") : Buffer.alloc(0);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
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
    return { resetMs: r.resetMs };
  }

  async advance(
    budget: RuntimeBudget & {
      batchSize?: number;
      stopOnSyscon?: boolean;
      stopOnPrompt?: boolean;
    }
  ): Promise<CudaAdvanceResult> {
    if (this.cancelled) {
      return {
        instructions: 0,
        cycles: 0,
        elapsedMs: 0,
        gpuKernelMs: 0,
        hostOrchestrationMs: 0,
        dispatches: 0,
        statusCode: 0,
        promptReached: false,
        uartTxBytes: new Uint8Array(0),
        sysconWritten: false,
        sysconVal: 0,
        cancelled: true,
      };
    }
    const r = await this.rpc({
      op: "advance",
      maxInstructions: budget.maxInstructions ?? 1,
      maxCycles: budget.maxCycles ?? 0xffffffff,
      batchSize: budget.batchSize ?? this.defaultBatchSize,
      stopOnSyscon: budget.stopOnSyscon ?? false,
      stopOnPrompt: budget.stopOnPrompt ?? false,
    });
    const txBuf = r.uartTxBase64 ? Buffer.from(r.uartTxBase64, "base64") : Buffer.alloc(0);
    return {
      instructions: r.instructions,
      cycles: r.cycles,
      elapsedMs: r.elapsedMs,
      gpuKernelMs: r.gpuKernelMs,
      hostOrchestrationMs: r.hostOrchestrationMs,
      dispatches: r.dispatches,
      statusCode: r.statusCode,
      promptReached: Boolean(r.promptReached),
      uartTxBytes: new Uint8Array(txBuf.buffer, txBuf.byteOffset, txBuf.byteLength),
      sysconWritten: Boolean(r.sysconWritten),
      sysconVal: r.sysconVal >>> 0,
      cancelled: this.cancelled,
    };
  }

  async readUart(): Promise<Uint8Array> {
    const r = await this.rpc({ op: "readUart" });
    const buf = r.dataBase64 ? Buffer.from(r.dataBase64, "base64") : Buffer.alloc(0);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }

  async writeUart(bytes: Uint8Array | string): Promise<void> {
    const buf = typeof bytes === "string" ? Buffer.from(bytes, "utf8") : Buffer.from(bytes);
    await this.rpc({
      op: "writeUart",
      dataBase64: buf.toString("base64"),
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

  async observe(): Promise<CudaRv32Observation> {
    const r = await this.rpc({ op: "observe" });
    const o = r.observation;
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
      lastCoreCoords: Float32Array.from(o.lastCoreCoords),
    };
  }

  cancel(): void {
    this.cancelled = true;
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    try {
      await this.rpc({ op: "dispose" });
    } catch {
      // ignore on teardown
    }
    this.disposed = true;
    this.rl.close();
    this.proc.stdin.end();
    this.proc.kill();
  }
}
