/**
 * Aquarius Constructive Integration — R04 Particle RV32 Candidate (`rv32.ts`)
 *
 * Maps the generated canonical RV32IMA IR (`aquarius.rv32ima-ir.v1`: 28,699
 * levelized combinational Theorem A10 NAND gates + 1,621 AQ-8R two-phase latches)
 * and R03 `ParticleMemory` through live R02 geometric particle transitions
 * (`Pass D` or `Pass H` `ParticleWordCodec`).
 *
 * Single authoritative state:
 *   - All 1,621 core latch Q/QB bits are persisted as 51 particle-encoded 32-bit
 *     state words (`coreLatchCoords` in `'coordinate'` mode, or geometric roundtrip
 *     words in `'packed-coordinate-roundtrip'` mode) — decoded into the combinational
 *     wire evaluator at cycle start and re-encoded into particle coordinates after
 *     exact 4-phase x 3-pass AQ-8R latch relaxation.
 *   - All guest instruction fetches and RAM loads/stores execute through R03
 *     `ParticleMemory` with exact Theorem A13 addressed-path semantics.
 *   - `snapshot()` and `computeStateSha256()` are strictly read-only projections.
 */
import {
  RV32_RAM_BASE,
  RV32_UART_BASE,
  computeCanonicalStateSha256,
  loadCanonicalIrFromDir,
  type AdvanceResult,
  type LoadedRv32Ir,
  type Rv32ArchState,
  type RuntimeBudget,
} from "./reference.ts";
import {
  ParticleMemory,
  type ErasureMode,
  type ParticleMemoryStats,
  type ParticleWordCodec,
} from "./memory.ts";
import {
  compileContractedRv32Schedule,
  createPackedLatchWorkspace,
  evalContractedLut3Phase,
  scatterPackedLatchesToWires,
  settlePackedLatches32,
  type CompiledContractedRv32Schedule,
  type PackedLatchWorkspace,
  type Rv32ScheduleMode,
} from "./composedSchedule.ts";

const MSTATUS_MIE_BIT = 1 << 3;
const MSTATUS_MPIE_BIT = 1 << 7;
const MSTATUS_MPP_MASK = 3 << 11;
const MIP_MSIP_BIT = 1 << 3;
const MIP_MTIP_BIT = 1 << 7;
const MIP_MEIP_BIT = 1 << 11;

export interface ParticleRv32Options {
  ir: LoadedRv32Ir;
  coreCodec: ParticleWordCodec;
  memoryCodec?: ParticleWordCodec;
  erasureMode?: ErasureMode;
  pageWords?: number;
  scheduleMode?: Rv32ScheduleMode;
  packedLatches?: boolean;
}

export interface ParticleRv32Observation {
  adapter: string;
  coreCodecFamily: string;
  memoryCodecFamily: string;
  actualMode: string;
  scheduleMode: Rv32ScheduleMode;
  erasureMode: ErasureMode;
  bufferOwnership: "host-typed-array";
  counts: {
    coreJunctions: number;
    ramLogicalJunctions: bigint;
    totalLogicalJunctions: bigint;
    instructions: bigint;
    cycles: bigint;
    coreStructuralEvals: bigint;
    coreRelaxEvals: bigint;
    contractedLut3Evals: bigint;
    rawBarriersPerCycle: number;
    contractedBarriersPerCycle: number;
    coreLatchWordCount: number;
    coreAllocatedParticles: number;
    coreParticleEncodeOps: bigint;
    coreParticleDecodeOps: bigint;
    coreParticleRoundtripOps: bigint;
    totalParticleOps: bigint;
    coreDiscardedBits: bigint;
  };
  schedule: {
    mode: Rv32ScheduleMode;
    packedLatches: boolean;
    setupCompileMs: number;
    scheduleTableBytes: number;
    dataMovementBytes: bigint;
    rawCombGates: number;
    contractedLut3Count: number;
    barrierReductionRatio: number;
  };
  memory: ParticleMemoryStats;
  lastCoreCoords: Float32Array | null;
  time: {
    compileMs: number;
    loadMs: number;
    resetMs: number;
    execMs: number;
  };
}

export class ParticleRv32Machine {
  readonly ir: LoadedRv32Ir;
  readonly coreCodec: ParticleWordCodec;
  readonly mem: ParticleMemory;
  readonly scheduleMode: Rv32ScheduleMode;
  readonly packedLatches: boolean;
  readonly contractedSchedule: CompiledContractedRv32Schedule | null;

  private readonly sig: Uint8Array;
  private readonly latchWords32: number;
  private readonly latchWs: PackedLatchWorkspace;
  private readonly coreFloatsPerWord: number;
  private readonly coreLatchCoords: Float32Array | null;
  private readonly coreLatchPacked: Uint32Array | null;
  private readonly coreScratchCoords: Float32Array;
  private readonly coreWordSteps: Uint32Array;
  private readonly busAddrWires: Uint16Array;
  private readonly busWdataWires: Uint16Array;
  private lastCoreCoordBuf: Float32Array | null = null;
  private lastCoreCoordOffset = 0;

  private stepCounter = 1;
  private extMeip = 0;
  private uartRxQueue: number[] = [];
  private uartRxValid = 0;
  private uartRxByte = 0;
  private uartTxValid = 0;
  private uartTxByte = 0;
  private uartTxBuffer: number[] = [];
  private uartPromptTail = "";
  private sysconVal = 0;
  private sysconWritten = 0;

  private loadedImage: Uint8Array | null = null;
  private loadedDtb: Uint8Array | null = null;
  private entryPc = RV32_RAM_BASE;
  private dtbPa = 0;
  private cancelled = false;
  private disposed = false;

  totalCycles = 0n;
  totalInstructions = 0n;
  totalCoreStructuralEvals = 0n;
  totalCoreRelaxEvals = 0n;
  totalContractedLut3Evals = 0n;
  coreParticleEncodeOps = 0n;
  coreParticleDecodeOps = 0n;
  coreParticleRoundtripOps = 0n;
  coreDiscardedBits = 0n;
  lastCoreCoords: Float32Array | null = null;

  private compileMs = 0;
  private loadMs = 0;
  private resetMs = 0;
  private execMs = 0;

  constructor(opts: ParticleRv32Options) {
    this.ir = opts.ir;
    this.coreCodec = opts.coreCodec;
    this.scheduleMode = opts.scheduleMode ?? "a0-contracted-lut3";
    this.packedLatches = opts.packedLatches ?? (this.scheduleMode === "a0-contracted-lut3");
    if (this.scheduleMode === "a0-contracted-lut3" || this.packedLatches) {
      const tComp = performance.now();
      this.contractedSchedule = compileContractedRv32Schedule(opts.ir);
      const elapsedComp = performance.now() - tComp;
      this.compileMs = elapsedComp > 0.05 ? elapsedComp : this.contractedSchedule.setupCompileMs;
    } else {
      this.contractedSchedule = null;
    }

    this.mem = new ParticleMemory({
      codec: opts.memoryCodec ?? opts.coreCodec,
      addrBits: opts.ir.manifest.memory.ram_addr_bits,
      pageWords: opts.pageWords ?? 1024,
      erasureMode: opts.erasureMode ?? "discard-labeled",
    });

    this.sig = new Uint8Array(opts.ir.manifest.counts.total_signals);
    this.latchWords32 = Math.ceil(opts.ir.manifest.counts.total_latches / 32);
    this.latchWs = createPackedLatchWorkspace(this.latchWords32);
    const probe = this.coreCodec.encodeWord32(0, 0, 1);
    this.coreFloatsPerWord = probe.length;
    this.coreScratchCoords = new Float32Array(this.coreFloatsPerWord);

    const isCoord = this.coreCodec.mode === "coordinate";
    this.coreLatchCoords = isCoord
      ? new Float32Array(this.latchWords32 * this.coreFloatsPerWord)
      : null;
    this.coreLatchPacked = isCoord ? null : new Uint32Array(this.latchWords32);
    this.coreWordSteps = new Uint32Array(this.latchWords32);

    this.busAddrWires = Uint16Array.from(opts.ir.manifest.bus_io.mem_addr);
    this.busWdataWires = Uint16Array.from(opts.ir.manifest.bus_io.mem_wdata);
  }

  static createFromIrDir(
    irDir: string,
    coreCodec: ParticleWordCodec,
    opts?: {
      memoryCodec?: ParticleWordCodec;
      erasureMode?: ErasureMode;
      pageWords?: number;
      scheduleMode?: Rv32ScheduleMode;
      packedLatches?: boolean;
    }
  ): ParticleRv32Machine {
    const ir = loadCanonicalIrFromDir(irDir, true);
    return new ParticleRv32Machine({
      ir,
      coreCodec,
      memoryCodec: opts?.memoryCodec,
      erasureMode: opts?.erasureMode,
      pageWords: opts?.pageWords,
      scheduleMode: opts?.scheduleMode,
      packedLatches: opts?.packedLatches,
    });
  }

  private writeCoreWord(wordIdx: number, wordVal: number): void {
    const step = this.stepCounter++;
    const slot = 0x70000000 + wordIdx; // disjoint geometric slot space from RAM words
    if (this.coreCodec.mode === "coordinate") {
      const off = wordIdx * this.coreFloatsPerWord;
      const coordsBuf = this.coreLatchCoords!;
      if (this.coreCodec.encodeWord32Into) {
        this.coreCodec.encodeWord32Into(wordVal >>> 0, slot, step, coordsBuf, off);
        this.coreWordSteps[wordIdx] = step;
        this.coreParticleEncodeOps++;
        this.lastCoreCoordBuf = coordsBuf;
        this.lastCoreCoordOffset = off;
      } else {
        const c = this.coreCodec.encodeWord32(wordVal >>> 0, slot, step);
        coordsBuf.set(c, off);
        this.coreWordSteps[wordIdx] = step;
        this.coreParticleEncodeOps++;
        this.lastCoreCoords = c;
        this.lastCoreCoordBuf = coordsBuf;
        this.lastCoreCoordOffset = off;
      }
    } else if (this.coreCodec.encodeWord32Into && this.coreCodec.decodeWord32From) {
      this.coreCodec.encodeWord32Into(wordVal >>> 0, slot, step, this.coreScratchCoords, 0);
      this.coreLatchPacked![wordIdx] =
        this.coreCodec.decodeWord32From(this.coreScratchCoords, 0, slot, step) >>> 0;
      this.coreWordSteps[wordIdx] = step;
      this.coreParticleEncodeOps++;
      this.coreParticleDecodeOps++;
      this.coreParticleRoundtripOps++;
      this.lastCoreCoordBuf = this.coreScratchCoords;
      this.lastCoreCoordOffset = 0;
    } else {
      const rt = this.coreCodec.roundtripWord32(wordVal >>> 0, slot, step);
      this.coreLatchPacked![wordIdx] = rt.word >>> 0;
      this.coreWordSteps[wordIdx] = step;
      this.coreParticleEncodeOps++;
      this.coreParticleDecodeOps++;
      this.coreParticleRoundtripOps++;
      this.lastCoreCoords = rt.coords;
      this.lastCoreCoordBuf = rt.coords;
      this.lastCoreCoordOffset = 0;
    }
  }

  private readCoreWord(wordIdx: number): number {
    const slot = 0x70000000 + wordIdx;
    if (this.coreCodec.mode === "coordinate") {
      const wStep = this.coreWordSteps[wordIdx];
      const off = wordIdx * this.coreFloatsPerWord;
      const coordsBuf = this.coreLatchCoords!;
      if (this.coreCodec.decodeWord32From) {
        const val = this.coreCodec.decodeWord32From(coordsBuf, off, slot, wStep);
        this.coreParticleDecodeOps++;
        this.lastCoreCoordBuf = coordsBuf;
        this.lastCoreCoordOffset = off;
        return val >>> 0;
      }
      const slice = coordsBuf.subarray(off, off + this.coreFloatsPerWord);
      const val = this.coreCodec.decodeWord32(slice, slot, wStep);
      this.coreParticleDecodeOps++;
      this.lastCoreCoords = slice;
      this.lastCoreCoordBuf = coordsBuf;
      this.lastCoreCoordOffset = off;
      return val >>> 0;
    } else if (this.coreCodec.encodeWord32Into && this.coreCodec.decodeWord32From) {
      const step = this.stepCounter++;
      this.coreCodec.encodeWord32Into(
        this.coreLatchPacked![wordIdx],
        slot,
        step,
        this.coreScratchCoords,
        0
      );
      const val = this.coreCodec.decodeWord32From(this.coreScratchCoords, 0, slot, step);
      this.coreParticleEncodeOps++;
      this.coreParticleDecodeOps++;
      this.coreParticleRoundtripOps++;
      this.lastCoreCoordBuf = this.coreScratchCoords;
      this.lastCoreCoordOffset = 0;
      return val >>> 0;
    } else {
      const step = this.stepCounter++;
      const rt = this.coreCodec.roundtripWord32(this.coreLatchPacked![wordIdx], slot, step);
      this.coreParticleEncodeOps++;
      this.coreParticleDecodeOps++;
      this.coreParticleRoundtripOps++;
      this.lastCoreCoords = rt.coords;
      this.lastCoreCoordBuf = rt.coords;
      this.lastCoreCoordOffset = 0;
      return rt.word >>> 0;
    }
  }

  /** Sync authoritative particle-encoded latch state into signal wires before combinational eval. */
  private decodeLatchesFromParticles(): void {
    const qWords = this.latchWs.q;
    for (let w = 0; w < this.latchWords32; w++) {
      qWords[w] = this.readCoreWord(w);
    }
    if (this.scheduleMode === "a0-contracted-lut3" && this.contractedSchedule) {
      scatterPackedLatchesToWires(this.sig, qWords, this.contractedSchedule.latches);
      return;
    }
    const s = this.sig;
    const L = this.ir.latches;
    const nLatches = this.ir.manifest.counts.total_latches;
    for (let w = 0; w < this.latchWords32; w++) {
      const bits = qWords[w];
      const baseLi = w * 32;
      const count = Math.min(32, nLatches - baseLi);
      for (let k = 0; k < count; k++) {
        const q = (bits >>> k) & 1;
        const qb = 1 - q;
        const off = (baseLi + k) * 10;
        s[L[off + 0]] = 1;
        s[L[off + 1]] = 1;
        s[L[off + 2]] = q;
        s[L[off + 3]] = qb;
        s[L[off + 4]] = 1;
        s[L[off + 5]] = 1;
        s[L[off + 6]] = q;
        s[L[off + 7]] = qb;
      }
    }
  }

  /** Persist settled AQ-8R latch Q bits back into authoritative particle coordinates. */
  private encodeLatchesToParticles(): void {
    const nLatches = this.ir.manifest.counts.total_latches;
    const qWords = this.latchWs.q;
    if (this.packedLatches) {
      for (let w = 0; w < this.latchWords32; w++) {
        this.writeCoreWord(w, qWords[w] >>> 0);
      }
      this.coreDiscardedBits += BigInt(nLatches);
      return;
    }
    const s = this.sig;
    const L = this.ir.latches;
    for (let w = 0; w < this.latchWords32; w++) {
      let bits = 0;
      const baseLi = w * 32;
      const count = Math.min(32, nLatches - baseLi);
      for (let k = 0; k < count; k++) {
        if (s[L[(baseLi + k) * 10 + 6]]) {
          bits |= 1 << k;
        }
      }
      qWords[w] = bits >>> 0;
      this.writeCoreWord(w, bits >>> 0);
    }
    this.coreDiscardedBits += BigInt(nLatches);
  }

  loadKernel(image: Uint8Array, dtb: Uint8Array): { entryPc: number; dtbPa: number; loadMs: number } {
    this.ensureNotDisposed();
    const t0 = performance.now();
    const ramSize = this.mem.ramBytes;
    if (image.byteLength === 0 || image.byteLength > ramSize - 4096) {
      throw new Error(`Kernel image size ${image.byteLength} exceeds RAM ${ramSize}`);
    }
    this.loadedImage = new Uint8Array(image);
    this.loadedDtb = new Uint8Array(dtb);
    const dtbPtr = ((ramSize - dtb.byteLength - 256) & ~15) >>> 0;
    this.entryPc = RV32_RAM_BASE;
    this.dtbPa = (RV32_RAM_BASE + dtbPtr) >>> 0;
    this.loadMs = performance.now() - t0;
    return { entryPc: this.entryPc, dtbPa: this.dtbPa, loadMs: this.loadMs };
  }

  writeMemory(physAddr: number, data: Uint8Array): void {
    this.ensureNotDisposed();
    this.mem.loadImageBytes((physAddr >>> 0) - RV32_RAM_BASE, data);
  }

  resetCold(entryPc?: number): void {
    this.ensureNotDisposed();
    const t0 = performance.now();
    this.cancelled = false;
    this.sig.fill(0);
    const ext = this.ir.manifest.external_wires;
    this.sig[ext.const0] = 0;
    this.sig[ext.const1] = 1;
    this.sig[ext.phi1] = 0;
    this.sig[ext.phi2] = 0;

    this.extMeip = 0;
    this.uartRxQueue = [];
    this.uartRxValid = 0;
    this.uartRxByte = 0;
    this.uartTxValid = 0;
    this.uartTxByte = 0;
    this.uartTxBuffer = [];
    this.uartPromptTail = "";
    this.sysconVal = 0;
    this.sysconWritten = 0;
    this.totalCycles = 0n;
    this.totalInstructions = 0n;
    this.totalCoreStructuralEvals = 0n;
    this.totalCoreRelaxEvals = 0n;
    this.totalContractedLut3Evals = 0n;
    this.coreParticleEncodeOps = 0n;
    this.coreParticleDecodeOps = 0n;
    this.coreParticleRoundtripOps = 0n;
    this.coreDiscardedBits = 0n;
    this.lastCoreCoords = null;
    this.lastCoreCoordBuf = null;
    this.lastCoreCoordOffset = 0;
    this.execMs = 0;

    // Initialize latches from IR reset vector, then override PC and (if Linux loaded) a0/a1
    const L = this.ir.latches;
    const nLatches = this.ir.manifest.counts.total_latches;
    const initWords = new Uint32Array(this.latchWords32);
    for (let i = 0; i < nLatches; i++) {
      if (L[i * 10 + 9]) {
        initWords[i >>> 5] |= 1 << (i & 31);
      }
    }

    const pc = (entryPc ?? this.entryPc) >>> 0;
    const pcOff = this.ir.manifest.arch_state.pc.latch_offset;
    for (let bit = 0; bit < 32; bit++) {
      const li = pcOff + bit;
      if ((pc >>> bit) & 1) initWords[li >>> 5] |= 1 << (li & 31);
      else initWords[li >>> 5] &= ~(1 << (li & 31));
    }

    if (this.loadedImage && this.loadedDtb) {
      this.mem.reset();
      this.mem.loadImageBytes(0, this.loadedImage);
      this.mem.loadImageBytes((this.dtbPa - RV32_RAM_BASE) >>> 0, this.loadedDtb);
      // Reset memory read/write/junction counters after staging so boot execution counters match C boot_linux
      this.mem.totalWordReads = 0n;
      this.mem.totalWordWrites = 0n;
      this.mem.totalJunctionEvals = 0n;

      // a0 = 0, a1 = dtbPa
      const a0Off = this.ir.manifest.arch_state.regs.latch_offset + 10 * 32;
      const a1Off = this.ir.manifest.arch_state.regs.latch_offset + 11 * 32;
      for (let bit = 0; bit < 32; bit++) {
        initWords[(a0Off + bit) >>> 5] &= ~(1 << ((a0Off + bit) & 31));
        if ((this.dtbPa >>> bit) & 1) initWords[(a1Off + bit) >>> 5] |= 1 << ((a1Off + bit) & 31);
        else initWords[(a1Off + bit) >>> 5] &= ~(1 << ((a1Off + bit) & 31));
      }
    }

    for (let w = 0; w < this.latchWords32; w++) {
      this.writeCoreWord(w, initWords[w]);
    }
    this.decodeLatchesFromParticles();
    this.resetMs = performance.now() - t0;
  }

  private evalLevelizedPhase(gates: Uint16Array, levels: [number, number][]): void {
    const s = this.sig;
    // Dispatch level-by-level (each level's gates are mutually independent!)
    for (let lv = 0; lv < levels.length; lv++) {
      const [gateOff, count] = levels[lv];
      let idx = gateOff * 3;
      const end = idx + count * 3;
      for (; idx < end; idx += 3) {
        s[gates[idx]] = (s[gates[idx + 1]] & s[gates[idx + 2]]) ^ 1;
      }
    }
  }

  private settleLatches(phi1: number, phi2: number): void {
    const s = this.sig;
    const L = this.ir.latches;
    const ext = this.ir.manifest.external_wires;
    s[ext.phi1] = phi1;
    s[ext.phi2] = phi2;
    const len = L.length;
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < len; i += 10) {
        const sm = L[i], rm = L[i + 1], qm = L[i + 2], qmb = L[i + 3];
        const ss = L[i + 4], rs = L[i + 5], q = L[i + 6], qb = L[i + 7], dIn = L[i + 8];
        s[sm] = (s[dIn] & phi1) ^ 1;
        s[rm] = (s[sm] & phi1) ^ 1;
        s[qm] = (s[sm] & s[qmb]) ^ 1;
        s[qmb] = (s[rm] & s[qm]) ^ 1;
        s[ss] = (s[qm] & phi2) ^ 1;
        s[rs] = (s[ss] & phi2) ^ 1;
        s[q] = (s[ss] & s[qb]) ^ 1;
        s[qb] = (s[rs] & s[q]) ^ 1;
      }
    }
  }

  private readWiresU32(wires: Uint16Array): number {
    const s = this.sig;
    let v = 0;
    for (let i = 0; i < wires.length; i++) {
      if (s[wires[i]]) v |= 1 << i;
    }
    return v >>> 0;
  }

  private readLatchBitsU32(latchOffset: number, width: number): number {
    const w = latchOffset >>> 5;
    const sh = latchOffset & 31;
    const qWords = this.latchWs.q;
    let v = qWords[w] >>> sh;
    if (sh + width > 32 && w + 1 < this.latchWords32) {
      v |= qWords[w + 1] << (32 - sh);
    }
    const mask = width >= 32 ? 0xffffffff : ((1 << width) - 1);
    return (v & mask) >>> 0;
  }

  private readLatchBitsU64(latchOffset: number): bigint {
    const lo = BigInt(this.readLatchBitsU32(latchOffset, 32));
    const hi = BigInt(this.readLatchBitsU32(latchOffset + 32, 32));
    return (hi << 32n) | lo;
  }

  private readLatchBit(latchOffset: number): number {
    return (this.latchWs.q[latchOffset >>> 5] >>> (latchOffset & 31)) & 1;
  }

  private writeExt32(baseWire: number, val: number): void {
    const s = this.sig;
    const v = val >>> 0;
    for (let i = 0; i < 32; i++) {
      s[baseWire + i] = (v >>> i) & 1;
    }
  }

  stepCycle(): void {
    // 1. Decode authoritative particle-encoded latch state into core words & wires
    this.decodeLatchesFromParticles();

    const ext = this.ir.manifest.external_wires;
    const s = this.sig;
    s[ext.const0] = 0;
    s[ext.const1] = 1;

    if (!this.uartRxValid && this.uartRxQueue.length > 0) {
      this.uartRxByte = this.uartRxQueue.shift()! & 0xff;
      this.uartRxValid = 1;
    }
    s[ext.meip] = this.extMeip & 1;

    if (this.scheduleMode === "a0-contracted-lut3" && this.contractedSchedule) {
      const cSched = this.contractedSchedule;
      const cBus = cSched.bus;

      // 2. Phase 1: A0-contracted LUT3 comb_fetch
      evalContractedLut3Phase(s, cSched.phases.comb_fetch);

      if (s[cBus.needFetch]) {
        const pc = this.readLatchBitsU32(this.ir.manifest.arch_state.pc.latch_offset, 32);
        const irWord = this.mem.readWord(((pc - RV32_RAM_BASE) >>> 0) >>> 2);
        this.writeExt32(ext.instr_base, irWord);
      }

      // 3. Phase 2: A0-contracted LUT3 comb_pre
      evalContractedLut3Phase(s, cSched.phases.comb_pre);

      const addr = this.readWiresU32(cBus.memAddr);
      const szCode = s[cBus.memSize0] | (s[cBus.memSize1] << 1);
      const size = szCode === 0 ? 1 : szCode === 1 ? 2 : 4;

      let memVal = 0;
      if (s[cBus.memReadRam]) {
        memVal = this.mem.loadBytes((addr - RV32_RAM_BASE) >>> 0, size);
      } else if (s[cBus.memReadUart]) {
        if (addr === RV32_UART_BASE) {
          if (this.uartRxValid) {
            memVal = this.uartRxByte;
            this.uartRxValid = 0;
          }
        } else if (addr === RV32_UART_BASE + 5) {
          memVal = 0x60 | (this.uartRxValid ? 1 : 0);
        }
      }
      this.writeExt32(ext.mem_in_base, memVal);

      // 4. Phase 3: A0-contracted LUT3 comb_post
      evalContractedLut3Phase(s, cSched.phases.comb_post);

      if (s[cBus.memWriteRam]) {
        const wdata = this.readWiresU32(cBus.memWdata);
        this.mem.storeBytes((addr - RV32_RAM_BASE) >>> 0, size, wdata);
      } else if (s[cBus.memWriteUart]) {
        const wdata = this.readWiresU32(cBus.memWdata);
        this.uartTxValid = 1;
        this.uartTxByte = wdata & 0xff;
        this.uartTxBuffer.push(this.uartTxByte);
        if (this.uartTxByte !== 0) {
          this.uartPromptTail += String.fromCharCode(this.uartTxByte);
          if (this.uartPromptTail.length > 128) {
            this.uartPromptTail = this.uartPromptTail.slice(-64);
          }
        }
      } else if (s[cBus.memWriteSyscon]) {
        const wdata = this.readWiresU32(cBus.memWdata);
        this.sysconWritten = 1;
        this.sysconVal = wdata >>> 0;
      }

      // 5. Phase 4: Exact 51-word packed 4-phase x 3-pass x 8-NAND AQ-8R latch relaxation -> particle encode
      if (this.packedLatches) {
        settlePackedLatches32(s, cSched.latches, this.latchWs);
      } else {
        this.settleLatches(1, 0);
        this.settleLatches(0, 0);
        this.settleLatches(0, 1);
        this.settleLatches(0, 0);
      }
      this.encodeLatchesToParticles();

      this.totalCycles++;
      this.totalCoreStructuralEvals += BigInt(this.ir.manifest.counts.core_structural_evals_per_cycle);
      this.totalCoreRelaxEvals += BigInt(this.ir.manifest.counts.core_relax_evals_per_cycle);
      this.totalContractedLut3Evals += BigInt(cSched.totals.contractedLut3Count);
      return;
    }

    const bus = this.ir.manifest.bus_io;

    // 2. Phase 1: levelized comb_fetch
    this.evalLevelizedPhase(this.ir.gatesFetch, this.ir.levels.comb_fetch.levels);

    if (s[bus.need_fetch]) {
      const pc = this.readLatchBitsU32(this.ir.manifest.arch_state.pc.latch_offset, 32);
      const irWord = this.mem.readWord(((pc - RV32_RAM_BASE) >>> 0) >>> 2);
      this.writeExt32(ext.instr_base, irWord);
    }

    // 3. Phase 2: levelized comb_pre
    this.evalLevelizedPhase(this.ir.gatesPre, this.ir.levels.comb_pre.levels);

    const addr = this.readWiresU32(this.busAddrWires);
    const szCode = s[bus.mem_size[0]] | (s[bus.mem_size[1]] << 1);
    const size = szCode === 0 ? 1 : szCode === 1 ? 2 : 4;

    let memVal = 0;
    if (s[bus.mem_read_ram]) {
      memVal = this.mem.loadBytes((addr - RV32_RAM_BASE) >>> 0, size);
    } else if (s[bus.mem_read_uart]) {
      if (addr === RV32_UART_BASE) {
        if (this.uartRxValid) {
          memVal = this.uartRxByte;
          this.uartRxValid = 0;
        }
      } else if (addr === RV32_UART_BASE + 5) {
        memVal = 0x60 | (this.uartRxValid ? 1 : 0);
      }
    }
    this.writeExt32(ext.mem_in_base, memVal);

    // 4. Phase 3: levelized comb_post
    this.evalLevelizedPhase(this.ir.gatesPost, this.ir.levels.comb_post.levels);

    if (s[bus.mem_write_ram]) {
      const wdata = this.readWiresU32(this.busWdataWires);
      this.mem.storeBytes((addr - RV32_RAM_BASE) >>> 0, size, wdata);
    } else if (s[bus.mem_write_uart]) {
      const wdata = this.readWiresU32(this.busWdataWires);
      this.uartTxValid = 1;
      this.uartTxByte = wdata & 0xff;
      this.uartTxBuffer.push(this.uartTxByte);
      if (this.uartTxByte !== 0) {
        this.uartPromptTail += String.fromCharCode(this.uartTxByte);
        if (this.uartPromptTail.length > 128) {
          this.uartPromptTail = this.uartPromptTail.slice(-64);
        }
      }
    } else if (s[bus.mem_write_syscon]) {
      const wdata = this.readWiresU32(this.busWdataWires);
      this.sysconWritten = 1;
      this.sysconVal = wdata >>> 0;
    }

    // 5. Phase 4: Exact 4-phase x 3-pass AQ-8R latch relaxation -> re-encode into particles
    if (this.packedLatches && this.contractedSchedule) {
      settlePackedLatches32(s, this.contractedSchedule.latches, this.latchWs);
    } else {
      this.settleLatches(1, 0);
      this.settleLatches(0, 0);
      this.settleLatches(0, 1);
      this.settleLatches(0, 0);
    }
    this.encodeLatchesToParticles();

    this.totalCycles++;
    this.totalCoreStructuralEvals += BigInt(this.ir.manifest.counts.core_structural_evals_per_cycle);
    this.totalCoreRelaxEvals += BigInt(this.ir.manifest.counts.core_relax_evals_per_cycle);
  }

  private isMActive(): boolean {
    if (this.packedLatches && this.contractedSchedule) {
      const b = this.contractedSchedule.bus;
      if (b.mActiveLatchWord >= 0) {
        return (this.latchWs.q[b.mActiveLatchWord] & b.mActiveLatchMask) !== 0;
      }
      return this.sig[b.mActiveFallbackWire] !== 0;
    }
    return this.sig[this.ir.manifest.bus_io.m_active] !== 0;
  }

  stepInstruction(): number {
    this.uartTxValid = 0;
    this.sysconWritten = 0;
    let cyc = 0;
    do {
      this.stepCycle();
      cyc++;
    } while (this.isMActive() && cyc < 64);
    this.totalInstructions++;
    return cyc;
  }

  advance(budget: RuntimeBudget): AdvanceResult {
    this.ensureNotDisposed();
    const t0 = performance.now();
    const maxInsns = budget.maxInstructions ?? Number.POSITIVE_INFINITY;
    const maxCycles = budget.maxCycles ?? Number.POSITIVE_INFINITY;
    const maxWallMs = budget.maxWallMs ?? Number.POSITIVE_INFINITY;
    const txStart = this.uartTxBuffer.length;
    let insns = 0;
    let cycles = 0;

    while (!this.cancelled && insns < maxInsns && cycles < maxCycles) {
      const c = this.stepInstruction();
      insns++;
      cycles += c;
      if (budget.stopOnSyscon && this.sysconWritten !== 0) {
        break;
      }
      if (budget.stopAtPrompt && this.uartTxValid && /(?:^|[\r\n])(?:~|\/) # $/.test(this.uartPromptTail)) {
        break;
      }
      if (maxWallMs < Number.POSITIVE_INFINITY && (insns & 15) === 0) {
        if (performance.now() - t0 >= maxWallMs) break;
      }
    }

    const elapsedMs = performance.now() - t0;
    this.execMs += elapsedMs;
    return {
      instructions: insns,
      cycles,
      elapsedMs,
      uartTxBytes: Uint8Array.from(this.uartTxBuffer.slice(txStart)),
      sysconWritten: this.sysconWritten !== 0,
      sysconVal: this.sysconVal,
      cancelled: this.cancelled,
    };
  }

  readUart(): Uint8Array {
    const out = Uint8Array.from(this.uartTxBuffer);
    this.uartTxBuffer.length = 0;
    return out;
  }

  writeUart(bytes: Uint8Array): void {
    for (let i = 0; i < bytes.length; i++) {
      this.uartRxQueue.push(bytes[i]);
    }
  }

  /** Read-only architectural snapshot derived from authoritative particle state. */
  snapshot(): Rv32ArchState {
    const a = this.ir.manifest.arch_state;
    const x = new Uint32Array(32);
    for (let r = 0; r < 32; r++) {
      x[r] = this.readLatchBitsU32(a.regs.latch_offset + r * 32, 32);
    }
    const mstatus =
      (this.readLatchBit(a.mstatus.mie.latch_offset) ? MSTATUS_MIE_BIT : 0) |
      (this.readLatchBit(a.mstatus.mpie.latch_offset) ? MSTATUS_MPIE_BIT : 0) |
      (this.readLatchBit(a.mstatus.mpp.latch_offset) ? MSTATUS_MPP_MASK : 0);
    const mie =
      (this.readLatchBit(a.mie.msie.latch_offset) ? MIP_MSIP_BIT : 0) |
      (this.readLatchBit(a.mie.mtie.latch_offset) ? MIP_MTIP_BIT : 0) |
      (this.readLatchBit(a.mie.meie.latch_offset) ? MIP_MEIP_BIT : 0);
    const mtvec =
      ((this.readLatchBitsU32(a.mtvec.base.latch_offset, a.mtvec.base.width) << (a.mtvec.base.shift_left ?? 2)) |
        this.readLatchBit(a.mtvec.mode.latch_offset)) >>> 0;
    const mcountinhibit =
      (this.readLatchBit(a.mcountinhibit.cy.latch_offset) ? 1 : 0) |
      (this.readLatchBit(a.mcountinhibit.ir.latch_offset) ? 4 : 0);

    return {
      x,
      pc: this.readLatchBitsU32(a.pc.latch_offset, 32),
      priv: this.readLatchBit(a.priv.latch_offset),
      wfi: this.readLatchBit(a.wfi.latch_offset),
      mstatus: mstatus >>> 0,
      mie: mie >>> 0,
      mtvec,
      mcounteren: this.readLatchBitsU32(a.mcounteren.latch_offset, a.mcounteren.width),
      mcountinhibit,
      mscratch: this.readLatchBitsU32(a.mscratch.latch_offset, 32),
      mepc: (this.readLatchBitsU32(a.mepc.latch_offset, a.mepc.width) << (a.mepc.shift_left ?? 2)) >>> 0,
      mcause: this.readLatchBitsU32(a.mcause.latch_offset, 32),
      mtval: this.readLatchBitsU32(a.mtval.latch_offset, 32),
      mcycle: this.readLatchBitsU64(a.mcycle.latch_offset),
      minstret: this.readLatchBitsU64(a.minstret.latch_offset),
      mtime: this.readLatchBitsU64(a.mtime.latch_offset),
      mtimecmp: this.readLatchBitsU64(a.mtimecmp.latch_offset),
      msip: this.readLatchBit(a.msip.latch_offset),
      lr_valid: this.readLatchBit(a.lr_valid.latch_offset),
      lr_addr: (this.readLatchBitsU32(a.lr_addr.latch_offset, a.lr_addr.width) << (a.lr_addr.shift_left ?? 2)) >>> 0,
      ext_meip: this.extMeip,
      uart_rx_valid: this.uartRxValid,
      uart_rx_byte: this.uartRxByte,
      uart_tx_valid: this.uartTxValid,
      uart_tx_byte: this.uartTxByte,
      syscon_val: this.sysconVal,
      syscon_written: this.sysconWritten,
    };
  }

  computeStateSha256(): string {
    return computeCanonicalStateSha256(this.snapshot(), this.mem.exportDenseWordsReadOnly());
  }

  observe(): ParticleRv32Observation {
    const mStats = this.mem.stats();
    const coreJ = this.ir.manifest.counts.total_core_junctions;
    const totalParticleOps =
      this.coreParticleEncodeOps +
      this.coreParticleDecodeOps +
      mStats.particleEncodeOps +
      mStats.particleDecodeOps;
    const rawBarriers =
      this.ir.levels.comb_fetch.num_levels +
      this.ir.levels.comb_pre.num_levels +
      this.ir.levels.comb_post.num_levels;
    const cSched = this.contractedSchedule;
    const contractedBarriers =
      this.scheduleMode === "a0-contracted-lut3" && cSched
        ? cSched.totals.contractedLevelBarriersPerCycle
        : rawBarriers;
    const rawCombGates = this.ir.manifest.counts.combinational_junctions;
    const contractedLut3Count =
      this.scheduleMode === "a0-contracted-lut3" && cSched
        ? cSched.totals.contractedLut3Count
        : rawCombGates;
    const coordBytesPerWord = this.coreFloatsPerWord * 4;
    const dataMovementBytes =
      (this.coreParticleEncodeOps +
        this.coreParticleDecodeOps +
        mStats.particleEncodeOps +
        mStats.particleDecodeOps) *
        BigInt(coordBytesPerWord) +
      this.totalCycles * BigInt(cSched ? cSched.scheduleTableBytes : rawCombGates * 6);
    const materializedCoreCoords = this.lastCoreCoordBuf
      ? this.lastCoreCoordBuf.slice(
          this.lastCoreCoordOffset,
          this.lastCoreCoordOffset + this.coreFloatsPerWord
        )
      : this.lastCoreCoords
        ? new Float32Array(this.lastCoreCoords)
        : null;
    this.lastCoreCoords = materializedCoreCoords;

    return {
      adapter: `particle-rv32-${this.coreCodec.family}-${this.coreCodec.mode}`,
      coreCodecFamily: this.coreCodec.family,
      memoryCodecFamily: this.mem.codec.family,
      actualMode: this.coreCodec.mode,
      scheduleMode: this.scheduleMode,
      erasureMode: this.mem.erasureMode,
      bufferOwnership: "host-typed-array",
      counts: {
        coreJunctions: coreJ,
        ramLogicalJunctions: mStats.logicalRamJunctions,
        totalLogicalJunctions: BigInt(coreJ) + mStats.logicalRamJunctions,
        instructions: this.totalInstructions,
        cycles: this.totalCycles,
        coreStructuralEvals: this.totalCoreStructuralEvals,
        coreRelaxEvals: this.totalCoreRelaxEvals,
        contractedLut3Evals: this.totalContractedLut3Evals,
        rawBarriersPerCycle: rawBarriers,
        contractedBarriersPerCycle: contractedBarriers,
        coreLatchWordCount: this.latchWords32,
        coreAllocatedParticles: this.latchWords32 * this.coreCodec.particlesPerWord32,
        coreParticleEncodeOps: this.coreParticleEncodeOps,
        coreParticleDecodeOps: this.coreParticleDecodeOps,
        coreParticleRoundtripOps: this.coreParticleRoundtripOps,
        totalParticleOps,
        coreDiscardedBits: this.coreDiscardedBits,
      },
      schedule: {
        mode: this.scheduleMode,
        packedLatches: this.packedLatches,
        setupCompileMs: this.compileMs,
        scheduleTableBytes: cSched ? cSched.scheduleTableBytes : rawCombGates * 6,
        dataMovementBytes,
        rawCombGates,
        contractedLut3Count,
        barrierReductionRatio:
          this.scheduleMode === "a0-contracted-lut3" && cSched
            ? cSched.totals.barrierReductionRatio
            : 1,
      },
      memory: mStats,
      lastCoreCoords: materializedCoreCoords,
      time: {
        compileMs: this.compileMs,
        loadMs: this.loadMs,
        resetMs: this.resetMs,
        execMs: this.execMs,
      },
    };
  }

  cancel(): void {
    this.cancelled = true;
  }

  dispose(): void {
    this.disposed = true;
    this.loadedImage = null;
    this.loadedDtb = null;
    this.mem.reset();
  }

  private ensureNotDisposed(): void {
    if (this.disposed) {
      throw new Error("ParticleRv32Machine has been disposed");
    }
  }
}
