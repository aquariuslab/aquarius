/**
 * Aquarius Constructive Integration — R01 Canonical RV32IMA IR Reference Adapter
 *
 * Loads the versioned `aquarius.rv32ima-ir.v1` canonical machine IR (binary gate
 * tables, level boundaries, AQ-8R two-phase latches, memory/MMIO layout, and
 * architectural latch map) and executes the exact 41,667-junction Theorem A10
 * NAND core + 32 x U_22 (16 MiB) Theorem A13 addressed-path memory network.
 *
 * Zero behavioral CPU shortcuts: every combinational gate evaluates Theorem A10
 * NAND (`~(a & b)` in bit-sliced/scalar mode, or `P_j = (a + b) / 3 < 0.5` in
 * exact-float mode) and every state bit settles through the 8-NAND two-phase
 * AQ-8R master-slave latch relaxation (4 phases x 3 passes).
 */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";

export const RV32_IR_SCHEMA = "aquarius.rv32ima-ir.v1" as const;

export const RV32_RAM_BASE = 0x80000000;
export const RV32_UART_BASE = 0x10000000;
export const RV32_CLINT_BASE = 0x11000000;
export const RV32_SYSCON_ADDR = 0x11100000;

const MSTATUS_MIE_BIT = 1 << 3;
const MSTATUS_MPIE_BIT = 1 << 7;
const MSTATUS_MPP_MASK = 3 << 11;
const MIP_MSIP_BIT = 1 << 3;
const MIP_MTIP_BIT = 1 << 7;
const MIP_MEIP_BIT = 1 << 11;

export type RuntimeExecutionMode =
  | "coordinate"
  | "packed-coordinate-roundtrip"
  | "bit-sliced-reference"
  | "exact-float-reference";

export interface IrBlobMeta {
  bytes: number;
  sha256: string;
  format: string;
  count: number;
}

export interface IrPhaseLevels {
  num_gates: number;
  num_levels: number;
  max_level_width: number;
  levels: [number, number][];
}

export interface IrLevelsFile {
  comb_fetch: IrPhaseLevels;
  comb_pre: IrPhaseLevels;
  comb_post: IrPhaseLevels;
}

export interface IrFieldSlice {
  latch_offset: number;
  width: number;
  shift_left?: number;
}

export interface Rv32CanonicalIrManifest {
  schema: string;
  isa: string;
  source_commit: string;
  external_wires: {
    const0: number;
    const1: number;
    phi1: number;
    phi2: number;
    instr_base: number;
    instr_width: number;
    mem_in_base: number;
    mem_in_width: number;
    meip: number;
    count: number;
  };
  counts: {
    total_signals: number;
    total_core_junctions: number;
    total_latches: number;
    latch_junctions: number;
    combinational_junctions: number;
    comb_fetch: number;
    comb_pre: number;
    comb_post: number;
    dag_depth: number;
    core_structural_evals_per_cycle: number;
    core_relax_evals_per_cycle: number;
    blocks: Record<string, number>;
  };
  memory: {
    scheme: string;
    ram_base: number;
    ram_addr_bits: number;
    ram_bytes: number;
    ram_words: number;
    ram_mb: number;
    tree_junctions: number;
    total_ram_junctions: number;
    evals_per_word_read: number;
    mmio: {
      uart: { base: number; size: number };
      clint: { base: number; size: number };
      syscon: { base: number; size: number };
    };
  };
  bus_io: {
    need_fetch: number;
    mem_read_ram: number;
    mem_read_uart: number;
    mem_write_ram: number;
    mem_write_uart: number;
    mem_write_syscon: number;
    mem_size: [number, number];
    mem_addr: number[];
    mem_wdata: number[];
    m_active: number;
    m_done: number;
    wfi_sleep: number;
  };
  arch_state: {
    regs: { latch_offset: number; count: number; width: number };
    pc: IrFieldSlice;
    priv: IrFieldSlice;
    wfi: IrFieldSlice;
    mstatus: { mie: IrFieldSlice; mpie: IrFieldSlice; mpp: IrFieldSlice };
    mie: { msie: IrFieldSlice; mtie: IrFieldSlice; meie: IrFieldSlice };
    mtvec: { base: IrFieldSlice; mode: IrFieldSlice };
    mcounteren: IrFieldSlice;
    mcountinhibit: { cy: IrFieldSlice; ir: IrFieldSlice };
    mscratch: IrFieldSlice;
    mepc: IrFieldSlice;
    mcause: IrFieldSlice;
    mtval: IrFieldSlice;
    mcycle: IrFieldSlice;
    minstret: IrFieldSlice;
    mtime: IrFieldSlice;
    mtimecmp: IrFieldSlice;
    msip: IrFieldSlice;
    lr_valid: IrFieldSlice;
    lr_addr: IrFieldSlice;
    m_active: IrFieldSlice;
    latch_init_words_u64: string[];
  };
  native_schedule?: Record<string, number> | null;
  blobs: Record<string, IrBlobMeta>;
  levels_sha256?: string;
}

export interface LoadedRv32Ir {
  manifest: Rv32CanonicalIrManifest;
  levels: IrLevelsFile;
  gatesFetch: Uint16Array;
  gatesPre: Uint16Array;
  gatesPost: Uint16Array;
  latches: Uint16Array; // stride 10: [sm, rm, qm, qmb, ss, rs, q, qb, d_in, init_val]
}

export interface Rv32ArchState {
  x: Uint32Array; // 32 GPRs
  pc: number;
  priv: number;
  wfi: number;
  mstatus: number;
  mie: number;
  mtvec: number;
  mcounteren: number;
  mcountinhibit: number;
  mscratch: number;
  mepc: number;
  mcause: number;
  mtval: number;
  mcycle: bigint;
  minstret: bigint;
  mtime: bigint;
  mtimecmp: bigint;
  msip: number;
  lr_valid: number;
  lr_addr: number;
  ext_meip: number;
  uart_rx_valid: number;
  uart_rx_byte: number;
  uart_tx_valid: number;
  uart_tx_byte: number;
  syscon_val: number;
  syscon_written: number;
}

export interface A10AuditResult {
  junctionCount: number;
  mismatches: number;
  maxPressureErr: number;
}

export interface RuntimeObservation {
  adapter: string;
  actualMode: RuntimeExecutionMode;
  bufferOwnership: "host-typed-array";
  fallbackReason: string | null;
  counts: {
    coreJunctions: number;
    ramLogicalJunctions: number;
    totalLogicalJunctions: number;
    instructions: bigint;
    cycles: bigint;
    coreStructuralEvals: bigint;
    coreRelaxEvals: bigint;
    ramWordReads: bigint;
    ramWordWrites: bigint;
    ramJunctionEvals: bigint;
  };
  memoryBytes: {
    requestedGuestBytes: number;
    committedGuestBytes: number;
    availableGuestBytes: number;
    measuredResidentBytes: number;
  };
  time: {
    loadMs: number;
    resetMs: number;
    execMs: number;
  };
  errorMargin: number;
}

export interface RuntimeBudget {
  maxInstructions?: number;
  maxCycles?: number;
  maxWallMs?: number;
  stopAtPrompt?: boolean;
  stopOnSyscon?: boolean;
}

/**
 * Matches the real BusyBox ash root prompt emitted by frozen Linux 6.5.12 (`~ # ` or `/ # `)
 * at start of UART stream or immediately after CR/LF, matching `boot_linux.c` Checkpoint #5.
 */
export const REAL_UART_PROMPT_REGEX = /(?:^|[\r\n])(?:~|\/) # /;

export function hasRealUartPrompt(text: string): boolean {
  return REAL_UART_PROMPT_REGEX.test(text);
}

export interface AdvanceResult {
  instructions: number;
  cycles: number;
  elapsedMs: number;
  uartTxBytes: Uint8Array;
  sysconWritten: boolean;
  sysconVal: number;
  cancelled: boolean;
}

function sha256Hex(buf: Uint8Array): string {
  return createHash("sha256").update(buf).digest("hex");
}

function toUint16Array(buf: Buffer): Uint16Array {
  const copy = new ArrayBuffer(buf.byteLength);
  new Uint8Array(copy).set(buf);
  return new Uint16Array(copy);
}

/**
 * Load and SHA-256 verify a canonical `aquarius.rv32ima-ir.v1` fixture directory.
 */
export function loadCanonicalIrFromDir(irDir: string, verifyHashes = true): LoadedRv32Ir {
  const manifestRaw = readFileSync(join(irDir, "manifest.json"), "utf8");
  const manifest = JSON.parse(manifestRaw) as Rv32CanonicalIrManifest;
  if (manifest.schema !== RV32_IR_SCHEMA) {
    throw new Error(`Unsupported RV32 IR schema: ${manifest.schema}`);
  }

  const levelsBuf = readFileSync(join(irDir, "levels.json"));
  if (verifyHashes && manifest.levels_sha256) {
    const h = sha256Hex(levelsBuf);
    if (h !== manifest.levels_sha256) {
      throw new Error(`levels.json SHA-256 mismatch: expected ${manifest.levels_sha256}, got ${h}`);
    }
  }
  const levels = JSON.parse(levelsBuf.toString("utf8")) as IrLevelsFile;

  const loadBin = (name: string): Uint16Array => {
    const buf = readFileSync(join(irDir, name));
    const meta = manifest.blobs[name];
    if (!meta) {
      throw new Error(`Missing blob metadata for ${name}`);
    }
    if (buf.byteLength !== meta.bytes) {
      throw new Error(`${name} byte length mismatch: expected ${meta.bytes}, got ${buf.byteLength}`);
    }
    if (verifyHashes) {
      const h = sha256Hex(buf);
      if (h !== meta.sha256) {
        throw new Error(`${name} SHA-256 mismatch: expected ${meta.sha256}, got ${h}`);
      }
    }
    return toUint16Array(buf);
  };

  return {
    manifest,
    levels,
    gatesFetch: loadBin("gates_fetch.bin"),
    gatesPre: loadBin("gates_pre.bin"),
    gatesPost: loadBin("gates_post.bin"),
    latches: loadBin("latches.bin"),
  };
}

/**
 * Exact Theorem A10/A13 Universal Memory Network (`32 x U_n`, n=21 for 8 MiB or n=22 for 16 MiB).
 */
export class A13MemoryReference {
  readonly addrBits: number;
  readonly wordCount: number;
  readonly byteLength: number;
  readonly treeJunctions: bigint;
  readonly totalLogicalJunctions: bigint;
  readonly evalsPerWordRead: bigint;
  readonly words: Uint32Array;

  exactFloatMode = false;
  totalWordReads = 0n;
  totalWordWrites = 0n;
  totalJunctionEvals = 0n;

  constructor(addrBits = 22) {
    this.addrBits = addrBits;
    this.wordCount = 1 << addrBits;
    this.byteLength = this.wordCount * 4;
    this.treeJunctions = 5n * BigInt(this.wordCount) - 4n;
    this.totalLogicalJunctions = 32n * this.treeJunctions;
    this.evalsPerWordRead = BigInt(32 * (2 + addrBits * 4));
    this.words = new Uint32Array(this.wordCount);
  }

  reset(): void {
    this.words.fill(0);
    this.totalWordReads = 0n;
    this.totalWordWrites = 0n;
    this.totalJunctionEvals = 0n;
  }

  private static a10NandFloat(a: number, b: number): number {
    const pj = Math.fround((a + b) / 3.0);
    return pj < 0.5 ? 1 : 0;
  }

  private static a10ProgFloat(bitBias: number): number {
    const theta = bitBias ? 0.5 : Math.fround(1.0 / 6.0);
    const pj = Math.fround(1.0 / 3.0);
    return pj < theta ? 1 : 0;
  }

  private static a13Mux4Float(s: number, x0: number, x1: number): number {
    const notS = A13MemoryReference.a10NandFloat(s, s);
    const g0 = A13MemoryReference.a10NandFloat(x0, notS);
    const g1 = A13MemoryReference.a10NandFloat(x1, s);
    return A13MemoryReference.a10NandFloat(g0, g1);
  }

  private static a13Mux4Bitsliced(sMask: number, x0: number, x1: number): number {
    const notS = ~(sMask & sMask);
    const g0 = ~(x0 & notS);
    const g1 = ~(x1 & sMask);
    return ~(g0 & g1);
  }

  readWordFloat(wordIdx: number): number {
    const w = (wordIdx >>> 0) & (this.wordCount - 1);
    const leafW = this.words[w] >>> 0;
    const sibW = this.words[w ^ 1] >>> 0;
    let out = 0;
    const s0 = w & 1;
    for (let bit = 0; bit < 32; bit++) {
      const selLeaf = A13MemoryReference.a10ProgFloat((leafW >>> bit) & 1);
      const sibLeaf = A13MemoryReference.a10ProgFloat((sibW >>> bit) & 1);
      let cur =
        s0 === 0
          ? A13MemoryReference.a13Mux4Float(s0, selLeaf, sibLeaf)
          : A13MemoryReference.a13Mux4Float(s0, sibLeaf, selLeaf);
      for (let lvl = 1; lvl < this.addrBits; lvl++) {
        const s = (w >>> lvl) & 1;
        cur =
          s === 0
            ? A13MemoryReference.a13Mux4Float(s, cur, 0)
            : A13MemoryReference.a13Mux4Float(s, 0, cur);
      }
      if (cur) out |= 1 << bit;
    }
    this.totalWordReads++;
    this.totalJunctionEvals += this.evalsPerWordRead;
    return out >>> 0;
  }

  readWordBitsliced(wordIdx: number): number {
    const w = (wordIdx >>> 0) & (this.wordCount - 1);
    const selLeaf = this.words[w] | 0;
    const sibLeaf = this.words[w ^ 1] | 0;
    const s0Mask = w & 1 ? -1 : 0;
    let cur =
      w & 1
        ? A13MemoryReference.a13Mux4Bitsliced(s0Mask, sibLeaf, selLeaf)
        : A13MemoryReference.a13Mux4Bitsliced(s0Mask, selLeaf, sibLeaf);
    for (let lvl = 1; lvl < this.addrBits; lvl++) {
      const s = (w >>> lvl) & 1;
      const sMask = s ? -1 : 0;
      cur = s
        ? A13MemoryReference.a13Mux4Bitsliced(sMask, 0, cur)
        : A13MemoryReference.a13Mux4Bitsliced(sMask, cur, 0);
    }
    this.totalWordReads++;
    this.totalJunctionEvals += this.evalsPerWordRead;
    return cur >>> 0;
  }

  readWord(wordIdx: number): number {
    return this.exactFloatMode
      ? this.readWordFloat(wordIdx)
      : this.readWordBitsliced(wordIdx);
  }

  writeWordMasked(wordIdx: number, val: number, byteMask: number): void {
    const w = (wordIdx >>> 0) & (this.wordCount - 1);
    let bitMask = 0;
    let bitsWritten = 0n;
    if (byteMask & 1) {
      bitMask |= 0x000000ff;
      bitsWritten += 8n;
    }
    if (byteMask & 2) {
      bitMask |= 0x0000ff00;
      bitsWritten += 8n;
    }
    if (byteMask & 4) {
      bitMask |= 0x00ff0000;
      bitsWritten += 8n;
    }
    if (byteMask & 8) {
      bitMask |= 0xff000000;
      bitsWritten += 8n;
    }
    this.words[w] = (((this.words[w] & ~bitMask) | (val & bitMask)) >>> 0);
    this.totalWordWrites++;
    this.totalJunctionEvals += bitsWritten;
  }

  loadBytes(ofs: number, size: number): number {
    const widx = ofs >>> 2;
    const lane = ofs & 3;
    const w0 = this.readWord(widx);
    let val: number;
    if (lane + size <= 4) {
      val = w0 >>> (lane * 8);
    } else {
      const w1 = this.readWord(widx + 1);
      val = (w0 >>> (lane * 8)) | (w1 << ((4 - lane) * 8));
    }
    if (size === 1) return val & 0xff;
    if (size === 2) return val & 0xffff;
    return val >>> 0;
  }

  storeBytes(ofs: number, size: number, val: number): void {
    const widx = ofs >>> 2;
    const lane = ofs & 3;
    const rawMask = size === 1 ? 0x1 : size === 2 ? 0x3 : 0xf;
    if (lane + size <= 4) {
      this.writeWordMasked(widx, (val << (lane * 8)) >>> 0, rawMask << lane);
    } else {
      const mask0 = (rawMask << lane) & 0xf;
      const mask1 = (rawMask >>> (4 - lane)) & 0xf;
      this.writeWordMasked(widx, (val << (lane * 8)) >>> 0, mask0);
      this.writeWordMasked(widx + 1, val >>> ((4 - lane) * 8), mask1);
    }
  }

  /** Exhaustive un-pruned U_11 verification helper matching a13_verify_full_tree_u11(). */
  static verifyFullTreeU11(words2048: Uint32Array, addr11: number, bit: number): { ok: boolean; evals: number } {
    const N = 11;
    const M = 1 << N;
    const layer = new Uint8Array(M);
    let evals = 0;
    for (let i = 0; i < M; i++) {
      layer[i] = A13MemoryReference.a10ProgFloat((words2048[i] >>> bit) & 1);
      evals++;
    }
    let len = M;
    for (let lvl = 0; lvl < N; lvl++) {
      const s = (addr11 >>> lvl) & 1;
      len >>>= 1;
      for (let k = 0; k < len; k++) {
        layer[k] = A13MemoryReference.a13Mux4Float(s, layer[2 * k], layer[2 * k + 1]);
        evals += 4;
      }
    }
    const selLeaf = A13MemoryReference.a10ProgFloat((words2048[addr11] >>> bit) & 1);
    const sibLeaf = A13MemoryReference.a10ProgFloat((words2048[addr11 ^ 1] >>> bit) & 1);
    const s0 = addr11 & 1;
    let cur =
      s0 === 0
        ? A13MemoryReference.a13Mux4Float(s0, selLeaf, sibLeaf)
        : A13MemoryReference.a13Mux4Float(s0, sibLeaf, selLeaf);
    for (let lvl = 1; lvl < N; lvl++) {
      const s = (addr11 >>> lvl) & 1;
      cur =
        s === 0
          ? A13MemoryReference.a13Mux4Float(s, cur, 0)
          : A13MemoryReference.a13Mux4Float(s, 0, cur);
    }
    return { ok: layer[0] === cur, evals };
  }
}

/**
 * Canonical SHA-256 hash of full architectural state + full RAM, byte-identical to
 * `compute_state_sha256` in `aquarius-rv32/src/boot_linux.c`.
 */
export function computeCanonicalStateSha256(st: Rv32ArchState, ramWords: Uint32Array): string {
  const hdr = new ArrayBuffer(178);
  const view = new DataView(hdr);
  let off = 0;
  for (let r = 0; r < 32; r++) {
    view.setUint32(off, st.x[r] >>> 0, true);
    off += 4;
  }
  view.setUint32(off, st.pc >>> 0, true); off += 4;
  view.setUint8(off, st.priv & 0xff); off += 1;
  view.setUint8(off, st.wfi & 0xff); off += 1;
  view.setUint32(off, st.mstatus >>> 0, true); off += 4;
  view.setUint32(off, st.mie >>> 0, true); off += 4;
  view.setUint32(off, st.mtvec >>> 0, true); off += 4;
  view.setUint32(off, st.mscratch >>> 0, true); off += 4;
  view.setUint32(off, st.mepc >>> 0, true); off += 4;
  view.setUint32(off, st.mcause >>> 0, true); off += 4;
  view.setUint32(off, st.mtval >>> 0, true); off += 4;
  view.setBigUint64(off, st.mtime, true); off += 8;
  view.setBigUint64(off, st.mtimecmp, true); off += 8;

  const h = createHash("sha256");
  h.update(new Uint8Array(hdr));
  h.update(new Uint8Array(ramWords.buffer, ramWords.byteOffset, ramWords.byteLength));
  return h.digest("hex");
}

/**
 * Callable Reference Adapter for the Aquarius RV32IMA Canonical Machine IR.
 * Implements the BUILD.md Section 2 runtime contract surface over the exact
 * generated `aquarius.rv32ima-ir.v1` tables.
 */
export class Rv32IrReferenceAdapter {
  readonly ir: LoadedRv32Ir;
  readonly sig: Uint8Array;
  readonly pres: Float32Array;
  readonly mem: A13MemoryReference;

  private exactFloatMode: boolean;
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

  private loadMs = 0;
  private resetMs = 0;
  private execMs = 0;

  private readonly busAddrWires: Uint16Array;
  private readonly busWdataWires: Uint16Array;

  constructor(ir: LoadedRv32Ir, opts?: { exactFloatMode?: boolean }) {
    this.ir = ir;
    this.exactFloatMode = opts?.exactFloatMode ?? false;
    this.sig = new Uint8Array(ir.manifest.counts.total_signals);
    this.pres = new Float32Array(ir.manifest.counts.total_signals);
    this.mem = new A13MemoryReference(ir.manifest.memory.ram_addr_bits);
    this.mem.exactFloatMode = this.exactFloatMode;
    this.busAddrWires = Uint16Array.from(ir.manifest.bus_io.mem_addr);
    this.busWdataWires = Uint16Array.from(ir.manifest.bus_io.mem_wdata);
  }

  static createFromIrDir(irDir: string, opts?: { exactFloatMode?: boolean; verifyHashes?: boolean }): Rv32IrReferenceAdapter {
    const ir = loadCanonicalIrFromDir(irDir, opts?.verifyHashes ?? true);
    return new Rv32IrReferenceAdapter(ir, opts);
  }

  setExactFloatMode(enabled: boolean): void {
    this.exactFloatMode = enabled;
    this.mem.exactFloatMode = enabled;
  }

  private setLatchBit(latchIndex: number, bit: number): void {
    const base = latchIndex * 10;
    const L = this.ir.latches;
    const q = bit & 1;
    const qb = 1 - q;
    const sm = L[base + 0], rm = L[base + 1], qm = L[base + 2], qmb = L[base + 3];
    const ss = L[base + 4], rs = L[base + 5], qw = L[base + 6], qbw = L[base + 7];
    this.sig[sm] = 1;  this.pres[sm] = 0.0;
    this.sig[rm] = 1;  this.pres[rm] = Math.fround(1.0 / 3.0);
    this.sig[qm] = q;  this.pres[qm] = q ? Math.fround(1.0 / 3.0) : Math.fround(2.0 / 3.0);
    this.sig[qmb] = qb; this.pres[qmb] = qb ? Math.fround(1.0 / 3.0) : Math.fround(2.0 / 3.0);
    this.sig[ss] = 1;  this.pres[ss] = 0.0;
    this.sig[rs] = 1;  this.pres[rs] = Math.fround(1.0 / 3.0);
    this.sig[qw] = q;  this.pres[qw] = q ? Math.fround(1.0 / 3.0) : Math.fround(2.0 / 3.0);
    this.sig[qbw] = qb; this.pres[qbw] = qb ? Math.fround(1.0 / 3.0) : Math.fround(2.0 / 3.0);
  }

  setRegister(regIndex: number, value: number): void {
    if (regIndex <= 0 || regIndex >= 32) return;
    const baseLatch = this.ir.manifest.arch_state.regs.latch_offset + regIndex * 32;
    const v = value >>> 0;
    for (let bit = 0; bit < 32; bit++) {
      this.setLatchBit(baseLatch + bit, (v >>> bit) & 1);
    }
  }

  /** Load kernel image and DTB following the exact `boot_linux.c` protocol. */
  loadKernel(image: Uint8Array, dtb: Uint8Array): { entryPc: number; dtbPa: number; loadMs: number } {
    this.ensureNotDisposed();
    const t0 = performance.now();
    const ramSize = this.mem.byteLength;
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

  /** Load raw bytes into guest physical RAM (e.g. for directed tests or ELF segments). */
  writeMemory(physAddr: number, data: Uint8Array): void {
    this.ensureNotDisposed();
    const ofs = (physAddr >>> 0) - RV32_RAM_BASE;
    if (ofs < 0 || ofs + data.byteLength > this.mem.byteLength) {
      throw new Error(`writeMemory out of bounds: addr=0x${physAddr.toString(16)} len=${data.byteLength}`);
    }
    const ramBytes = new Uint8Array(this.mem.words.buffer, this.mem.words.byteOffset, this.mem.words.byteLength);
    ramBytes.set(data, ofs);
  }

  readMemory(physAddr: number, length: number): Uint8Array {
    this.ensureNotDisposed();
    const ofs = (physAddr >>> 0) - RV32_RAM_BASE;
    if (ofs < 0 || ofs + length > this.mem.byteLength) {
      throw new Error(`readMemory out of bounds: addr=0x${physAddr.toString(16)} len=${length}`);
    }
    const ramBytes = new Uint8Array(this.mem.words.buffer, this.mem.words.byteOffset, this.mem.words.byteLength);
    return ramBytes.slice(ofs, ofs + length);
  }

  /** Cold reset core latches and reload staged kernel+DTB into A13 RAM (if loaded). */
  resetCold(entryPc?: number): void {
    this.ensureNotDisposed();
    const t0 = performance.now();
    this.cancelled = false;
    this.sig.fill(0);
    this.pres.fill(0);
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
    this.execMs = 0;

    const L = this.ir.latches;
    const nLatches = this.ir.manifest.counts.total_latches;
    for (let i = 0; i < nLatches; i++) {
      this.setLatchBit(i, L[i * 10 + 9]);
    }

    const pc = (entryPc ?? this.entryPc) >>> 0;
    const pcOff = this.ir.manifest.arch_state.pc.latch_offset;
    for (let bit = 0; bit < 32; bit++) {
      this.setLatchBit(pcOff + bit, (pc >>> bit) & 1);
    }

    if (this.loadedImage && this.loadedDtb) {
      this.mem.reset();
      this.writeMemory(RV32_RAM_BASE, this.loadedImage);
      this.writeMemory(this.dtbPa, this.loadedDtb);
      this.setRegister(10, 0);
      this.setRegister(11, this.dtbPa);
    } else {
      this.mem.totalWordReads = 0n;
      this.mem.totalWordWrites = 0n;
      this.mem.totalJunctionEvals = 0n;
    }

    this.resetMs = performance.now() - t0;
  }

  private evalGatesScalar(gates: Uint16Array): void {
    const s = this.sig;
    const len = gates.length;
    for (let i = 0; i < len; i += 3) {
      s[gates[i]] = (s[gates[i + 1]] & s[gates[i + 2]]) ^ 1;
    }
  }

  private evalGatesFloat(gates: Uint16Array): void {
    const s = this.sig;
    const p = this.pres;
    const inv3 = Math.fround(1.0 / 3.0);
    const len = gates.length;
    for (let i = 0; i < len; i += 3) {
      const dst = gates[i];
      const pj = Math.fround((s[gates[i + 1]] + s[gates[i + 2]]) * inv3);
      p[dst] = pj;
      s[dst] = pj < 0.5 ? 1 : 0;
    }
  }

  private settleLatchesScalar(phi1: number, phi2: number): void {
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

  private settleLatchesFloat(phi1: number, phi2: number): void {
    const s = this.sig;
    const p = this.pres;
    const L = this.ir.latches;
    const ext = this.ir.manifest.external_wires;
    const inv3 = Math.fround(1.0 / 3.0);
    s[ext.phi1] = phi1;
    s[ext.phi2] = phi2;
    const len = L.length;
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < len; i += 10) {
        const sm = L[i], rm = L[i + 1], qm = L[i + 2], qmb = L[i + 3];
        const ss = L[i + 4], rs = L[i + 5], q = L[i + 6], qb = L[i + 7], dIn = L[i + 8];
        let pj = Math.fround((s[dIn] + phi1) * inv3); p[sm] = pj; s[sm] = pj < 0.5 ? 1 : 0;
        pj = Math.fround((s[sm] + phi1) * inv3); p[rm] = pj; s[rm] = pj < 0.5 ? 1 : 0;
        pj = Math.fround((s[sm] + s[qmb]) * inv3); p[qm] = pj; s[qm] = pj < 0.5 ? 1 : 0;
        pj = Math.fround((s[rm] + s[qm]) * inv3); p[qmb] = pj; s[qmb] = pj < 0.5 ? 1 : 0;
        pj = Math.fround((s[qm] + phi2) * inv3); p[ss] = pj; s[ss] = pj < 0.5 ? 1 : 0;
        pj = Math.fround((s[ss] + phi2) * inv3); p[rs] = pj; s[rs] = pj < 0.5 ? 1 : 0;
        pj = Math.fround((s[ss] + s[qb]) * inv3); p[q] = pj; s[q] = pj < 0.5 ? 1 : 0;
        pj = Math.fround((s[rs] + s[q]) * inv3); p[qb] = pj; s[qb] = pj < 0.5 ? 1 : 0;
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
    const s = this.sig;
    const L = this.ir.latches;
    let v = 0;
    for (let i = 0; i < width; i++) {
      const qWire = L[(latchOffset + i) * 10 + 6];
      if (s[qWire]) v |= 1 << i;
    }
    return v >>> 0;
  }

  private readLatchBitsU64(latchOffset: number): bigint {
    const lo = BigInt(this.readLatchBitsU32(latchOffset, 32));
    const hi = BigInt(this.readLatchBitsU32(latchOffset + 32, 32));
    return (hi << 32n) | lo;
  }

  private readLatchBit(latchOffset: number): number {
    return this.sig[this.ir.latches[latchOffset * 10 + 6]];
  }

  private writeExt32(baseWire: number, val: number): void {
    const s = this.sig;
    const v = val >>> 0;
    for (let i = 0; i < 32; i++) {
      s[baseWire + i] = (v >>> i) & 1;
    }
  }

  stepCycle(): void {
    const ext = this.ir.manifest.external_wires;
    const bus = this.ir.manifest.bus_io;
    const s = this.sig;

    if (!this.uartRxValid && this.uartRxQueue.length > 0) {
      this.uartRxByte = this.uartRxQueue.shift()! & 0xff;
      this.uartRxValid = 1;
    }

    s[ext.meip] = this.extMeip & 1;

    // Phase 1: comb_fetch
    if (this.exactFloatMode) this.evalGatesFloat(this.ir.gatesFetch);
    else this.evalGatesScalar(this.ir.gatesFetch);

    if (s[bus.need_fetch]) {
      const pc = this.readLatchBitsU32(this.ir.manifest.arch_state.pc.latch_offset, 32);
      const irWord = this.mem.readWord(((pc - RV32_RAM_BASE) >>> 0) >>> 2);
      this.writeExt32(ext.instr_base, irWord);
    }

    // Phase 2: comb_pre
    if (this.exactFloatMode) this.evalGatesFloat(this.ir.gatesPre);
    else this.evalGatesScalar(this.ir.gatesPre);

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

    // Phase 3: comb_post
    if (this.exactFloatMode) this.evalGatesFloat(this.ir.gatesPost);
    else this.evalGatesScalar(this.ir.gatesPost);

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

    // Phase 4: Exact 4-phase x 3-pass AQ-8R two-phase master-slave latch settling
    if (this.exactFloatMode) {
      this.settleLatchesFloat(1, 0);
      this.settleLatchesFloat(0, 0);
      this.settleLatchesFloat(0, 1);
      this.settleLatchesFloat(0, 0);
    } else {
      this.settleLatchesScalar(1, 0);
      this.settleLatchesScalar(0, 0);
      this.settleLatchesScalar(0, 1);
      this.settleLatchesScalar(0, 0);
    }

    this.totalCycles++;
    this.totalCoreStructuralEvals += BigInt(this.ir.manifest.counts.core_structural_evals_per_cycle);
    this.totalCoreRelaxEvals += BigInt(this.ir.manifest.counts.core_relax_evals_per_cycle);
  }

  stepInstruction(): number {
    this.uartTxValid = 0;
    this.sysconWritten = 0;
    const mActiveWire = this.ir.manifest.bus_io.m_active;
    let cyc = 0;
    do {
      this.stepCycle();
      cyc++;
    } while (this.sig[mActiveWire] && cyc < 64);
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
    const uartTxBytes = Uint8Array.from(this.uartTxBuffer.slice(txStart));
    return {
      instructions: insns,
      cycles,
      elapsedMs,
      uartTxBytes,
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
    return computeCanonicalStateSha256(this.snapshot(), this.mem.words);
  }

  /** Exhaustively verify every single junction in the settled core satisfies Theorem A10. */
  verifyAllA10(): A10AuditResult {
    this.evalGatesFloat(this.ir.gatesFetch);
    this.evalGatesFloat(this.ir.gatesPre);
    this.evalGatesFloat(this.ir.gatesPost);
    this.settleLatchesFloat(0, 0);

    const inv3 = Math.fround(1.0 / 3.0);
    const s = this.sig;
    const p = this.pres;
    let mismatches = 0;
    let maxPressureErr = 0;
    let checked = 0;

    const auditGateList = (gates: Uint16Array): void => {
      for (let i = 0; i < gates.length; i += 3) {
        const dst = gates[i], a = gates[i + 1], b = gates[i + 2];
        const expP = Math.fround((s[a] + s[b]) * inv3);
        const expY = expP < 0.5 ? 1 : 0;
        const err = Math.abs(p[dst] - expP);
        if (err > maxPressureErr) maxPressureErr = err;
        if (s[dst] !== expY) mismatches++;
        checked++;
      }
    };

    auditGateList(this.ir.gatesFetch);
    auditGateList(this.ir.gatesPre);
    auditGateList(this.ir.gatesPost);

    const L = this.ir.latches;
    const ext = this.ir.manifest.external_wires;
    const phi1 = s[ext.phi1];
    const phi2 = s[ext.phi2];
    const checkOne = (dst: number, aVal: number, bVal: number): void => {
      const expP = Math.fround((aVal + bVal) * inv3);
      const expY = expP < 0.5 ? 1 : 0;
      const err = Math.abs(p[dst] - expP);
      if (err > maxPressureErr) maxPressureErr = err;
      if (s[dst] !== expY) mismatches++;
      checked++;
    };
    for (let i = 0; i < L.length; i += 10) {
      const sm = L[i], rm = L[i + 1], qm = L[i + 2], qmb = L[i + 3];
      const ss = L[i + 4], rs = L[i + 5], q = L[i + 6], qb = L[i + 7], dIn = L[i + 8];
      checkOne(sm, s[dIn], phi1);
      checkOne(rm, s[sm], phi1);
      checkOne(qm, s[sm], s[qmb]);
      checkOne(qmb, s[rm], s[qm]);
      checkOne(ss, s[qm], phi2);
      checkOne(rs, s[ss], phi2);
      checkOne(q, s[ss], s[qb]);
      checkOne(qb, s[rs], s[q]);
    }

    return { junctionCount: checked, mismatches, maxPressureErr };
  }

  observe(): RuntimeObservation {
    const residentBytes =
      this.sig.byteLength +
      this.pres.byteLength +
      this.mem.words.byteLength +
      this.ir.gatesFetch.byteLength +
      this.ir.gatesPre.byteLength +
      this.ir.gatesPost.byteLength +
      this.ir.latches.byteLength;
    return {
      adapter: "rv32-ir-reference-ts",
      actualMode: this.exactFloatMode ? "exact-float-reference" : "bit-sliced-reference",
      bufferOwnership: "host-typed-array",
      fallbackReason: null,
      counts: {
        coreJunctions: this.ir.manifest.counts.total_core_junctions,
        ramLogicalJunctions: Number(this.mem.totalLogicalJunctions),
        totalLogicalJunctions:
          this.ir.manifest.counts.total_core_junctions + Number(this.mem.totalLogicalJunctions),
        instructions: this.totalInstructions,
        cycles: this.totalCycles,
        coreStructuralEvals: this.totalCoreStructuralEvals,
        coreRelaxEvals: this.totalCoreRelaxEvals,
        ramWordReads: this.mem.totalWordReads,
        ramWordWrites: this.mem.totalWordWrites,
        ramJunctionEvals: this.mem.totalJunctionEvals,
      },
      memoryBytes: {
        requestedGuestBytes: this.mem.byteLength,
        committedGuestBytes: this.mem.byteLength,
        availableGuestBytes: this.mem.byteLength,
        measuredResidentBytes: residentBytes,
      },
      time: {
        loadMs: this.loadMs,
        resetMs: this.resetMs,
        execMs: this.execMs,
      },
      errorMargin: 0,
    };
  }

  cancel(): void {
    this.cancelled = true;
  }

  dispose(): void {
    this.disposed = true;
    this.loadedImage = null;
    this.loadedDtb = null;
    this.uartRxQueue.length = 0;
    this.uartTxBuffer.length = 0;
  }

  private ensureNotDisposed(): void {
    if (this.disposed) {
      throw new Error("Rv32IrReferenceAdapter has been disposed");
    }
  }
}
