/**
 * Aquarius Constructive Integration — Wave 009 R05 Cold Boot Harness & Receipt Verifier
 *
 * Orchestrates and validates R05 real cold boot runs (`rv32_cuda_host --boot-linux`)
 * directly against S3-mounted frozen assets (`Image` + `aquarius_16mb.dtb`),
 * checking:
 *   1. Real cold reset default from original image/DTB (explicitly labeled if `--resume`)
 *   2. Exact 7 canonical checkpoints from `aquarius-rv32/boot/receipt.json`
 *   3. BUILD.md §4 timing law & nullable actual prompt timings (never 0.0 before prompt):
 *        T_click_to_prompt = T_fetch + T_compile + T_alloc + T_load + T_reset_to_prompt
 *   4. False-positive-free post-prompt live UART shell & R05 command verification
 *      (`pwd`, `uname -a`, `cat /proc/meminfo`, `free`, `/tmp/r05.txt`, `42881`)
 *   5. Distinct accounting of A13 logical junction counts vs resident GPU bytes.
 */
import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  resolveDefaultA0ArtifactsDir,
  resolveDefaultCudaBinaryPath,
  resolveDefaultRuntimeDir,
  type CudaCodecFamily,
  type CudaScheduleMode,
} from "./cudaRv32Adapter.ts";

export const EXPECTED_BOOT_ASSETS = {
  imageBytes: 2492128,
  imageSha256: "fde1da0e0853490161a01b1cda0aa15901d36678ec4779f5295b4d617562ec56",
  dtbBytes: 2048,
  dtbSha256: "281f31c17a144cc5968b4e5f4ce3348fafb8a6c0586d3b6c5d261a545e2dc1d6",
  insn0Sha256: "af8982f5042a851c4cb35eba281ce82e3efaad6c6819e4555926c058d05f5ad4",
  insn200Sha256: "03bdf588f8e810b4ce4208f12dff71be49756e196ba12189b75bbe93c3324602",
  insn2000Sha256: "71c4324b8abc426beacb302c4ef419f3aa4a17241b7d5af83c93779f9b55047e",
} as const;

export interface CanonicalCheckpoint {
  index: number;
  event: "checkpoint" | "prompt" | "complete";
  instructions: number;
  cycles: number;
  fullStateSha256: string;
}

/** Exact 7 checkpoints from `aquarius-rv32/boot/receipt.json` (commit `5d5d6ec`). */
export const CANONICAL_R05_CHECKPOINTS: readonly CanonicalCheckpoint[] = [
  {
    index: 1,
    event: "checkpoint",
    instructions: 10000000,
    cycles: 11024485,
    fullStateSha256: "988ee507975a9e5b0a9cc37a8e567ad7beef80a3c2490e26aae09e570fe42190",
  },
  {
    index: 2,
    event: "checkpoint",
    instructions: 20000000,
    cycles: 21857768,
    fullStateSha256: "9b1bf5e3f4a67fd142e357e86a9f21118af0289f2b0d311497d35a05731394d9",
  },
  {
    index: 3,
    event: "checkpoint",
    instructions: 30000000,
    cycles: 35035008,
    fullStateSha256: "0b44867e1b1c9dd26fba795db81066fb06c42cf3bc0059a60ce7cceb465cd9f7",
  },
  {
    index: 4,
    event: "checkpoint",
    instructions: 40000000,
    cycles: 46473709,
    fullStateSha256: "c97948fd46686dd92fe006b64aaf7fdfd00abf4d14d0e0231818061beb4408f5",
  },
  {
    index: 5,
    event: "prompt",
    instructions: 47804055,
    cycles: 55392603,
    fullStateSha256: "5e72d2ef980b428f522c50cac0e81e7a28bb83efbd554f562ecee8ec8c5458d1",
  },
  {
    index: 6,
    event: "checkpoint",
    instructions: 50000000,
    cycles: 57833078,
    fullStateSha256: "6978f1fc7b0af218b2bfac62e8db89f7443e7bbfb0f493b509b07d2f2ad37b73",
  },
  {
    index: 7,
    event: "complete",
    instructions: 51304055,
    cycles: 59329721,
    fullStateSha256: "a3a78a6adaa54f128c4a08d63264d73cb4c392e17109247f860cd7c4e68c5620",
  },
] as const;

export const R05_REFERENCE_CMD = "uname -a; cat /proc/cpuinfo; free\n";
export const R05_ACCEPTANCE_CMD =
  "pwd; uname -a; cat /proc/meminfo; free; echo aquarius_r05_ok > /tmp/r05.txt && cat /tmp/r05.txt; echo $((137 * 313))\n";

export interface GuestMeminfo {
  parsed: boolean;
  memTotalKb: number | null;
  memFreeKb: number | null;
  memAvailableKb: number | null;
}

export function parseGuestMeminfo(uartText: string): GuestMeminfo {
  let memTotalKb: number | null = null;
  let memFreeKb: number | null = null;
  let memAvailableKb: number | null = null;
  for (const rawLine of uartText.split(/\r?\n/)) {
    const line = rawLine.trimEnd();
    const tot = /^MemTotal:\s+(\d+)\s+kB$/i.exec(line);
    if (tot) memTotalKb = Number(tot[1]);
    const free = /^MemFree:\s+(\d+)\s+kB$/i.exec(line);
    if (free) memFreeKb = Number(free[1]);
    const avail = /^MemAvailable:\s+(\d+)\s+kB$/i.exec(line);
    if (avail) memAvailableKb = Number(avail[1]);
  }
  if (memAvailableKb === null) memAvailableKb = memFreeKb;
  return {
    parsed: memTotalKb !== null && memTotalKb > 0 && memFreeKb !== null,
    memTotalKb,
    memFreeKb,
    memAvailableKb,
  };
}

export interface ShellTranscriptCheck {
  hasPrompt: boolean;
  hasKernelBanner: boolean;
  hasUname: boolean;
  hasPwd: boolean;
  hasMeminfo: boolean;
  hasFree: boolean;
  hasFileRoundtrip: boolean;
  hasDeterministicMath: boolean;
  meminfo: GuestMeminfo;
  allRequiredPassed: boolean;
}

/**
 * False-positive-free R05 shell transcript verifier.
 * Evaluates command outputs ONLY on lines emitted AFTER the first shell prompt
 * (skipping the echoed command line itself) so echoed `echo aquarius_r05_ok`
 * or the kernel boot banner can never falsely satisfy live command checks.
 */
export function verifyR05ShellTranscript(
  uartText: string,
  profile: "reference" | "r05" = "r05"
): ShellTranscriptCheck {
  const hasKernelBanner = uartText.includes("Linux version 6.5.12mini-rv32ima");
  const idxTilde = uartText.indexOf("~ # ");
  const idxSlash = uartText.indexOf("/ # ");
  const promptIdx =
    idxTilde >= 0 && idxSlash >= 0
      ? Math.min(idxTilde, idxSlash)
      : Math.max(idxTilde, idxSlash);
  const hasPrompt = promptIdx >= 0;

  let hasPwd = false;
  let hasUname = false;
  let hasFree = false;
  let hasFileRoundtrip = false;
  let hasDeterministicMath = false;
  let meminfo: GuestMeminfo = {
    parsed: false,
    memTotalKb: null,
    memFreeKb: null,
    memAvailableKb: null,
  };

  if (hasPrompt) {
    const postPrompt = uartText.slice(promptIdx + 4);
    meminfo = parseGuestMeminfo(postPrompt);
    const lines = postPrompt.split(/\r?\n/);
    let sawFreeHeader = false;
    // Skip lines[0], which is the echoed command typed immediately after "~ # "
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i].trimEnd();
      if (line === "/" || line === "/root") hasPwd = true;
      if (line.startsWith("Linux ") && line.includes("6.5.12mini-rv32ima")) {
        hasUname = true;
      }
      if (line.includes("total") && line.includes("used") && line.includes("free")) {
        sawFreeHeader = true;
      }
      if (sawFreeHeader && /^Mem:\s+\d+\s+\d+\s+\d+/.test(line)) {
        hasFree = true;
      }
      if (line === "aquarius_r05_ok") hasFileRoundtrip = true;
      if (line === "42881") hasDeterministicMath = true;
    }
  }

  const hasMeminfo = meminfo.parsed;
  const allRequiredPassed =
    profile === "reference"
      ? hasPrompt && hasKernelBanner && hasUname && hasFree
      : hasPrompt &&
        hasKernelBanner &&
        hasUname &&
        hasPwd &&
        hasMeminfo &&
        hasFree &&
        hasFileRoundtrip &&
        hasDeterministicMath;

  return {
    hasPrompt,
    hasKernelBanner,
    hasUname,
    hasPwd,
    hasMeminfo,
    hasFree,
    hasFileRoundtrip,
    hasDeterministicMath,
    meminfo,
    allRequiredPassed,
  };
}

export interface ColdBootReceiptCheckpoint {
  index: number;
  event: string;
  instructions: number;
  cycles: number;
  wallMs: number;
  gpuMs: number;
  observedSha256: string;
  expectedSha256: string;
  matched: boolean;
}

export interface ColdBootReceipt {
  schema: "aquarius.r05-cold-boot-receipt.v1";
  node: "R05";
  timestamp: string;
  profile: string;
  coldBootDefault: boolean;
  executionOrigin?: "cold-reset" | "checkpoint-resume";
  resumedFromCheckpoint?: boolean;
  resumeCheckpointPath?: string | null;
  checkpointDir?: string | null;
  savedCheckpoints?: number;
  backend: string;
  scheduleMode?: CudaScheduleMode;
  barriersPerCycle?: number;
  gpuDevice: string;
  cudaComputeCapability?: string;
  codecFamily: CudaCodecFamily;
  actualMode: "coordinate";
  bufferOwnership: string;
  blockSize: number;
  assets: {
    imageBytes: number;
    imageSha256: string;
    imageSha256Match: boolean;
    dtbBytes: number;
    dtbSha256: string;
    dtbSha256Match: boolean;
  };
  timings: {
    fetchMs: number;
    compileMs: number;
    allocateMs: number;
    loadMs: number;
    resetMs: number;
    resetToPrefixMs?: number | null;
    clickToPrefixMs?: number | null;
    resetToPromptMs: number | null;
    promptGpuMs: number | null;
    clickToPromptMs: number | null;
    totalRunWallMs: number;
    totalGpuKernelMs: number;
    totalHostOrchestrationMs: number;
    kernelLaunches: number;
  };
  prompt: {
    reached: boolean;
    instructions: number;
    cycles: number;
    afterPromptCommand: string;
    r05CommandsVerified: boolean;
  };
  guestMeminfo: {
    parsed: boolean;
    memTotalKb: number;
    memFreeKb: number;
    memAvailableKb: number;
  };
  checkpoints: ColdBootReceiptCheckpoint[];
  finalStateSha256: string;
  uartBytesTotal: number;
  observation: {
    counts: {
      coreJunctions: number;
      ramLogicalJunctions: number;
      instructions: number;
      cycles: number;
      totalParticleOps: number;
    };
    memory: {
      logicalGuestBytes: number;
      allocatedPages: number;
      measuredResidentGpuBytes: number;
    };
  };
  failures: number;
  allPassed: boolean;
}

export interface ReceiptValidationResult {
  valid: boolean;
  errors: string[];
}

/**
 * Validates an emitted `cold-boot.json` receipt against BUILD.md §4 & R05 gates.
 */
export function validateColdBootReceipt(receipt: ColdBootReceipt): ReceiptValidationResult {
  const errors: string[] = [];

  if (receipt.schema !== "aquarius.r05-cold-boot-receipt.v1") {
    errors.push(`Unexpected receipt schema: ${receipt.schema}`);
  }
  if (!receipt.coldBootDefault) {
    errors.push("Default boot route must be real cold reset (coldBootDefault=true)");
  }
  if (receipt.resumedFromCheckpoint && receipt.executionOrigin !== "checkpoint-resume") {
    errors.push("Resumed runs must be explicitly labeled executionOrigin='checkpoint-resume'");
  }
  if (!receipt.assets.imageSha256Match || receipt.assets.imageSha256 !== EXPECTED_BOOT_ASSETS.imageSha256) {
    errors.push("Kernel Image SHA-256 mismatch against pinned frozen image");
  }
  if (!receipt.assets.dtbSha256Match || receipt.assets.dtbSha256 !== EXPECTED_BOOT_ASSETS.dtbSha256) {
    errors.push("DTB SHA-256 mismatch against pinned aquarius_16mb.dtb");
  }
  if (receipt.actualMode !== "coordinate") {
    errors.push(`Expected coordinate mode, got ${receipt.actualMode}`);
  }
  if (receipt.observation.counts.ramLogicalJunctions !== 671088512) {
    errors.push("A13 logical RAM junction count must equal 671,088,512 (32 x U_22)");
  }
  if (receipt.observation.memory.measuredResidentGpuBytes <= 0) {
    errors.push("Measured resident GPU bytes must be > 0");
  }
  if (receipt.observation.memory.measuredResidentGpuBytes === receipt.observation.counts.ramLogicalJunctions) {
    errors.push("Physical resident bytes must remain distinct from A13 logical junction count");
  }

  for (const cp of receipt.checkpoints) {
    if (!cp.matched) {
      errors.push(
        `Checkpoint #${cp.index} (${cp.event} @ ${cp.instructions}) SHA-256 mismatch: ` +
          `got ${cp.observedSha256}, expected ${cp.expectedSha256}`
      );
    }
  }

  const t = receipt.timings;
  if (!receipt.prompt.reached) {
    if (t.resetToPromptMs !== null || t.clickToPromptMs !== null) {
      errors.push("Actual prompt timings must be null until UART prompt is reached");
    }
  } else if (!receipt.resumedFromCheckpoint) {
    if (t.resetToPromptMs === null || t.clickToPromptMs === null) {
      errors.push("Cold boot reaching prompt must report non-null resetToPromptMs and clickToPromptMs");
    } else {
      const expectedClick = t.fetchMs + t.compileMs + t.allocateMs + t.loadMs + t.resetToPromptMs;
      if (Math.abs(t.clickToPromptMs - expectedClick) > 1e-2) {
        errors.push(
          `Timing law violation: clickToPromptMs (${t.clickToPromptMs}) != ` +
            `fetch+compile+alloc+load+resetToPrompt (${expectedClick})`
        );
      }
      if (t.resetToPromptMs < t.resetMs) {
        errors.push("resetToPromptMs cannot be smaller than resetMs");
      }
    }
  }

  if (receipt.profile === "r05" && receipt.prompt.reached && !receipt.prompt.r05CommandsVerified) {
    errors.push("R05 profile reached prompt but required live shell/memory commands did not verify");
  }
  if (receipt.failures !== 0 || !receipt.allPassed) {
    errors.push(`Receipt reported failures=${receipt.failures}, allPassed=${receipt.allPassed}`);
  }

  return { valid: errors.length === 0, errors };
}

export interface RunCudaColdBootOptions {
  outDir: string;
  checkpointDir?: string;
  resumePath?: string;
  profile?: "reference" | "r05" | "custom";
  schedule?: CudaScheduleMode;
  a0ArtifactsDir?: string;
  codec?: CudaCodecFamily;
  blockSize?: number;
  poolPages?: number;
  batchInsns?: number;
  maxInsns?: number;
  postPromptInsns?: number;
  afterPromptCmd?: string;
  deviceId?: number;
  runtimeDir?: string;
  hostBinaryPath?: string;
  stopAtPrompt?: boolean;
}

export async function runCudaColdBootCli(opts: RunCudaColdBootOptions): Promise<ColdBootReceipt> {
  const binPath = opts.hostBinaryPath ?? resolveDefaultCudaBinaryPath();
  if (!existsSync(binPath)) {
    throw new Error(
      `CUDA host binary missing at ${binPath}. Build on a CUDA host via 'make -C lanes/gpu/cuda'.`
    );
  }
  const runtimeDir = opts.runtimeDir ?? resolveDefaultRuntimeDir();
  const a0ArtifactsDir = opts.a0ArtifactsDir ?? resolveDefaultA0ArtifactsDir();
  const schedule = opts.schedule ?? "a0-lut5";
  const args = [
    "--boot-linux",
    "--runtime-dir",
    runtimeDir,
    "--a0-artifacts-dir",
    a0ArtifactsDir,
    "--schedule",
    schedule,
    "--out-dir",
    opts.outDir,
    "--profile",
    opts.profile ?? "reference",
    "--codec",
    opts.codec ?? "pass_h",
    "--block-size",
    String(opts.blockSize ?? (schedule === "a0-vec" ? 64 : 256)),
    "--pool-pages",
    String(opts.poolPages ?? 4096),
    "--batch-insns",
    String(opts.batchInsns ?? 100000),
    "--device",
    String(opts.deviceId ?? 0),
  ];
  if (opts.checkpointDir) args.push("--checkpoint-dir", opts.checkpointDir);
  if (opts.resumePath) args.push("--resume", opts.resumePath);
  if (opts.maxInsns !== undefined) args.push("--max-insns", String(opts.maxInsns));
  if (opts.postPromptInsns !== undefined) args.push("--post-prompt-insns", String(opts.postPromptInsns));
  if (opts.afterPromptCmd) args.push("--after-prompt-cmd", opts.afterPromptCmd);
  if (opts.stopAtPrompt) args.push("--stop-at-prompt");

  await new Promise<void>((resolve, reject) => {
    const child = spawn(binPath, args, { stdio: "inherit" });
    child.on("error", reject);
    child.on("exit", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`rv32_cuda_host --boot-linux exited with code ${code}`));
    });
  });

  const receiptPath = join(opts.outDir, "cold-boot.json");
  const receipt = JSON.parse(readFileSync(receiptPath, "utf8")) as ColdBootReceipt;
  const check = validateColdBootReceipt(receipt);
  if (!check.valid) {
    throw new Error(`Cold boot receipt validation failed: ${check.errors.join("; ")}`);
  }
  return receipt;
}
