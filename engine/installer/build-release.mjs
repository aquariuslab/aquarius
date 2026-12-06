#!/usr/bin/env node
/**
 * Aquarius Deterministic Release Candidate Packager
 * (`installer/build-release.mjs`)
 *
 * Pure-Node POSIX USTAR + PAX extended-header + RFC 1952 zero-MTIME gzip packager.
 *
 * Determinism & safety guarantees (Wave 018 QC hardened):
 *   - Pure-JS POSIX USTAR + PAX writer (zero bsdtar/GNU tar drift, zero Mac SSD /tmp staging).
 *   - Lexicographical UTF-8 byte-order sorting of all archive entries.
 *   - Fixed mtime = 0 (1970-01-01T00:00:00Z), uid = 0, gid = 0, uname = "root", gname = "wheel".
 *   - Deterministic permissions (0755 for directories/executables, 0644 for regular files).
 *   - RFC 1952 gzip header MTIME zeroed (bytes 4..7 = 0) and OS byte normalized (byte 9 = 3).
 *   - Portable clean package by default (`--no-native-bins` default, excluding host-specific Mach-O
 *     binaries, build scratch, intermediate wave trace logs, and internal runner scripts).
 *   - Fail-closed canonical R05 verification: requires verified recovery/uninterrupted chain,
 *     all 7 exact canonical Linux 6.5.12 checkpoints, all 6 live BusyBox shell checks, and
 *     preserves `clickToPromptMs: null` whenever `uninterruptedColdBoot !== true`.
 *   - Automated pre-archive leak & secret scanner: fails closed if any packaged text file
 *     contains private host paths, internal domains/provider URLs, or credential patterns.
 */
import { createHash } from "node:crypto";
import {
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, extname, join, posix, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const __dirname = dirname(fileURLToPath(import.meta.url));
const defaultEngineDir = resolve(__dirname, "..");
const defaultOutDir = join(defaultEngineDir, "release", "ship023");

const CANONICAL_R05_CHECKPOINTS = [
  {
    index: 1,
    instructions: 10_000_000,
    expectedSha256: "988ee507975a9e5b0a9cc37a8e567ad7beef80a3c2490e26aae09e570fe42190",
  },
  {
    index: 2,
    instructions: 20_000_000,
    expectedSha256: "9b1bf5e3f4a67fd142e357e86a9f21118af0289f2b0d311497d35a05731394d9",
  },
  {
    index: 3,
    instructions: 30_000_000,
    expectedSha256: "0b44867e1b1c9dd26fba795db81066fb06c42cf3bc0059a60ce7cceb465cd9f7",
  },
  {
    index: 4,
    instructions: 40_000_000,
    expectedSha256: "c97948fd46686dd92fe006b64aaf7fdfd00abf4d14d0e0231818061beb4408f5",
  },
  {
    index: 5,
    instructions: 47_804_055,
    expectedSha256: "5e72d2ef980b428f522c50cac0e81e7a28bb83efbd554f562ecee8ec8c5458d1",
  },
  {
    index: 6,
    instructions: 50_000_000,
    expectedSha256: "6978f1fc7b0af218b2bfac62e8db89f7443e7bbfb0f493b509b07d2f2ad37b73",
  },
  {
    index: 7,
    instructions: 51_304_055,
    expectedSha256: "a3a78a6adaa54f128c4a08d63264d73cb4c392e17109247f860cd7c4e68c5620",
  },
];

const REQUIRED_R05_SHELL_CHECKS = ["pwd", "uname", "meminfo", "free", "fileRw", "calc"];

function verifyR05CanonicalReceipt(rawReceipt) {
  if (!rawReceipt || typeof rawReceipt !== "object") {
    throw new Error("Missing or invalid runtime/receipts/R05.json receipt");
  }
  const cpList = Array.isArray(rawReceipt.checkpoints) ? rawReceipt.checkpoints : [];
  const missing = [];
  let verifiedCount = 0;

  for (const canon of CANONICAL_R05_CHECKPOINTS) {
    const hit = cpList.find((cp) => {
      if (!cp || typeof cp !== "object") return false;
      if (cp.index !== undefined && Number(cp.index) !== canon.index) return false;
      if (Number(cp.instructions) !== canon.instructions) return false;
      if (cp.matched !== true) return false;
      const obsSha = String(cp.observedSha256 ?? cp.sha ?? "").toLowerCase();
      if (obsSha !== canon.expectedSha256) return false;
      if (cp.sha !== undefined && String(cp.sha).toLowerCase() !== canon.expectedSha256) {
        return false;
      }
      return true;
    });
    if (hit) {
      verifiedCount += 1;
    } else {
      missing.push(`checkpoint#${canon.index}@${canon.instructions}`);
    }
  }

  if (Number(rawReceipt.checkpointsVerified) !== CANONICAL_R05_CHECKPOINTS.length) {
    missing.push(`checkpointsVerified=${String(rawReceipt.checkpointsVerified)}!=7`);
  }

  const checksObj = rawReceipt.r05Checks;
  const allSixChecksTrue =
    Boolean(checksObj && typeof checksObj === "object") &&
    REQUIRED_R05_SHELL_CHECKS.every((k) => checksObj[k] === true);
  if (rawReceipt.r05CommandsVerified !== true || !allSixChecksTrue) {
    const missingCmds = REQUIRED_R05_SHELL_CHECKS.filter(
      (k) => !checksObj || checksObj[k] !== true
    );
    missing.push(
      `six shell commands (r05CommandsVerified=${String(rawReceipt.r05CommandsVerified)}, missingChecks=[${missingCmds.join(",")}])`
    );
  }

  const uninterruptedColdBoot = rawReceipt.uninterruptedColdBoot === true;
  const chainVerified = rawReceipt.verifiedRecoveryChain === true || uninterruptedColdBoot;
  if (!chainVerified) {
    missing.push("verifiedRecoveryChain===true || uninterruptedColdBoot===true");
  }

  if (rawReceipt.promptReached !== true) {
    missing.push("promptReached!==true");
  }
  if (typeof rawReceipt.resetToPromptMs !== "number" || !(rawReceipt.resetToPromptMs > 0)) {
    missing.push("resetToPromptMs must be positive number");
  }
  if (!uninterruptedColdBoot && rawReceipt.clickToPromptMs !== null) {
    missing.push(
      `clickToPromptMs must remain null when uninterruptedColdBoot===false (got ${String(rawReceipt.clickToPromptMs)})`
    );
  }

  if (missing.length > 0) {
    throw new Error(
      `R05 release gate failed strict verification (${verifiedCount}/7 checkpoints): ${missing.join("; ")}`
    );
  }

  return {
    verifiedCheckpointsReached: verifiedCount,
    uninterruptedColdBoot,
    clickToPromptMs: uninterruptedColdBoot ? rawReceipt.clickToPromptMs : null,
  };
}

const SCANNABLE_TEXT_EXTS = new Set([
  ".ts",
  ".mts",
  ".cts",
  ".js",
  ".mjs",
  ".cjs",
  ".json",
  ".jsonl",
  ".md",
  ".sh",
  ".wgsl",
  ".metal",
  ".cu",
  ".cuh",
  ".c",
  ".cc",
  ".cpp",
  ".mm",
  ".h",
  ".hpp",
  ".py",
  ".txt",
  ".yaml",
  ".yml",
]);

const LEAK_RULES = [
  { id: "private-macos-home", re: /\/Users\/[A-Za-z0-9._-]+/ },
  { id: "private-linux-home", re: /\/home\/[A-Za-z0-9._-]+/ },
  { id: "private-srv-path", re: /\/srv\/[A-Za-z0-9._-]+/ },
  { id: "internal-s3-workspace-key", re: /\bs3_workspace\b/ },
  { id: "internal-schema-domain", re: /\.internal\b/i },
  { id: "aws-access-key", re: /\bAKIA[0-9A-Z]{16}\b/ },
  { id: "github-pat", re: /\bghp_[A-Za-z0-9]{36}\b/ },
  { id: "private-pem-key", re: /-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----/ },
];

function scanEntriesForLeaksAndSecrets(entries) {
  const violations = [];
  for (const entry of entries) {
    const ext = extname(entry.archivePath).toLowerCase();
    if (!SCANNABLE_TEXT_EXTS.has(ext)) continue;
    const text = entry.content.toString("utf8");
    for (const rule of LEAK_RULES) {
      const m = rule.re.exec(text);
      if (m) {
        violations.push(`${entry.archivePath}: matched ${rule.id} ("${m[0]}")`);
      }
    }
  }
  if (violations.length > 0) {
    throw new Error(
      `Pre-archive leak/secret scan failed (${violations.length} violation(s)):\n  - ${violations.join("\n  - ")}`
    );
  }
}

function parseArgs(argv) {
  let sourceRoot = defaultEngineDir;
  let snapshotPath = null;
  let outDir = defaultOutDir;
  let overlayMode = "none";
  let overlayDir = null;
  let includeNativeBins = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--source-root" && i + 1 < argv.length) {
      sourceRoot = resolve(argv[++i]);
    } else if (a === "--snapshot" && i + 1 < argv.length) {
      snapshotPath = resolve(argv[++i]);
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      outDir = resolve(argv[++i]);
    } else if (a === "--overlay-mode" && i + 1 < argv.length) {
      overlayMode = argv[++i];
      if (overlayMode !== "none" && overlayMode !== "wave009") {
        throw new Error(`Invalid --overlay-mode "${overlayMode}" (expected none | wave009)`);
      }
    } else if (a === "--overlay-dir" && i + 1 < argv.length) {
      overlayDir = resolve(argv[++i]);
    } else if (a === "--no-native-bins") {
      includeNativeBins = false;
    } else if (a === "--include-native-bins") {
      includeNativeBins = true;
    } else if (a === "-h" || a === "--help") {
      process.stdout.write(
        [
          "Usage: node build-release.mjs [options]",
          "  --source-root <dir>        Integrated engine root (default: engine root)",
          "  --snapshot <manifest.json> Optional snapshot manifest JSON",
          "  --out-dir <dir>            Output release directory (default: release/wave020)",
          "  --overlay-mode <mode>      none (default) | wave009",
          "  --overlay-dir <dir>        Optional overlay directory when --overlay-mode wave009",
          "  --no-native-bins           Exclude host-specific native binaries (default)",
          "  --include-native-bins      Include runtime/build/* native binaries if present",
          "",
        ].join("\n")
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  let snapshotMeta = null;
  if (snapshotPath) {
    if (!existsSync(snapshotPath)) {
      throw new Error(`Snapshot manifest not found: ${snapshotPath}`);
    }
    const rawSnap = JSON.parse(readFileSync(snapshotPath, "utf8"));
    snapshotMeta = {
      filename: basename(snapshotPath),
      sha256: sha256Buffer(readFileSync(snapshotPath)),
      id: rawSnap.id ?? rawSnap.snapshotId ?? rawSnap.revision ?? basename(snapshotPath),
      timestamp: rawSnap.timestamp ?? rawSnap.createdAtIso ?? null,
    };
    const snapEngineRoot = rawSnap.engineRoot ?? rawSnap.sourceRoot;
    if (snapEngineRoot && sourceRoot === defaultEngineDir) {
      sourceRoot = resolve(dirname(snapshotPath), snapEngineRoot);
    }
  }

  return { sourceRoot, snapshotMeta, outDir, overlayMode, overlayDir, includeNativeBins };
}

function sha256Buffer(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function writeOctal(buf, offset, length, value) {
  const oct = Math.max(0, Math.floor(value)).toString(8);
  const field = oct.padStart(length - 1, "0").slice(-(length - 1));
  buf.write(field, offset, length - 1, "ascii");
  buf[offset + length - 1] = 0;
}

function buildPaxRecord(key, value) {
  const body = ` ${key}=${value}\n`;
  let len = Buffer.byteLength(body, "utf8") + 1;
  while (true) {
    const line = `${len}${body}`;
    const actual = Buffer.byteLength(line, "utf8");
    if (actual === len) return Buffer.from(line, "utf8");
    len = actual;
  }
}

function buildUstarHeader({ name, prefix = "", mode, size, typeflag }) {
  const header = Buffer.alloc(512, 0);
  header.write(name, 0, Math.min(100, Buffer.byteLength(name, "utf8")), "utf8");
  writeOctal(header, 100, 8, mode);
  writeOctal(header, 108, 8, 0);
  writeOctal(header, 116, 8, 0);
  writeOctal(header, 124, 12, size);
  writeOctal(header, 136, 12, 0);
  header.fill(0x20, 148, 156);
  header[156] = typeflag.charCodeAt(0);
  header.write("ustar", 257, 5, "ascii");
  header[262] = 0;
  header.write("00", 263, 2, "ascii");
  header.write("root", 265, 4, "ascii");
  header.write("wheel", 297, 5, "ascii");
  writeOctal(header, 329, 8, 0);
  writeOctal(header, 337, 8, 0);
  if (prefix.length > 0) {
    header.write(prefix, 345, Math.min(155, Buffer.byteLength(prefix, "utf8")), "utf8");
  }

  let chksum = 0;
  for (let i = 0; i < 512; i++) chksum += header[i];
  const chkStr = chksum.toString(8).padStart(6, "0");
  header.write(chkStr, 148, 6, "ascii");
  header[154] = 0;
  header[155] = 0x20;
  return header;
}

function splitUstarPath(entryPath) {
  const bytes = Buffer.byteLength(entryPath, "utf8");
  if (bytes <= 100) {
    return { needsPax: false, name: entryPath, prefix: "" };
  }
  const slashIdx = entryPath.indexOf("/", Math.max(0, entryPath.length - 100));
  if (slashIdx > 0 && slashIdx < entryPath.length - 1) {
    const prefix = entryPath.slice(0, slashIdx);
    const name = entryPath.slice(slashIdx + 1);
    if (Buffer.byteLength(prefix, "utf8") <= 155 && Buffer.byteLength(name, "utf8") <= 100) {
      return { needsPax: false, name, prefix };
    }
  }
  const safeBase = basename(entryPath).slice(0, 90);
  return { needsPax: true, name: safeBase || "entry", prefix: "" };
}

function pad512(buf) {
  const rem = buf.length % 512;
  if (rem === 0) return buf;
  return Buffer.concat([buf, Buffer.alloc(512 - rem, 0)]);
}

function createDeterministicTarGz(entries) {
  const dirSet = new Set();
  for (const e of entries) {
    const parts = e.archivePath.split("/");
    for (let i = 1; i < parts.length; i++) {
      dirSet.add(parts.slice(0, i).join("/") + "/");
    }
  }

  const allItems = [];
  for (const d of dirSet) {
    allItems.push({ archivePath: d, isDir: true, mode: 0o755, content: null });
  }
  for (const f of entries) {
    allItems.push({ archivePath: f.archivePath, isDir: false, mode: f.mode, content: f.content });
  }

  allItems.sort((a, b) =>
    Buffer.compare(Buffer.from(a.archivePath, "utf8"), Buffer.from(b.archivePath, "utf8"))
  );

  const chunks = [];
  for (const item of allItems) {
    const split = splitUstarPath(item.archivePath);
    if (split.needsPax) {
      const paxPayload = buildPaxRecord("path", item.archivePath);
      const paxName = `PaxHeaders.0/${split.name}`.slice(0, 100);
      chunks.push(
        buildUstarHeader({
          name: paxName,
          mode: 0o644,
          size: paxPayload.length,
          typeflag: "x",
        })
      );
      chunks.push(pad512(paxPayload));
    }

    if (item.isDir) {
      chunks.push(
        buildUstarHeader({
          name: split.name,
          prefix: split.prefix,
          mode: 0o755,
          size: 0,
          typeflag: "5",
        })
      );
    } else {
      chunks.push(
        buildUstarHeader({
          name: split.name,
          prefix: split.prefix,
          mode: item.mode,
          size: item.content.length,
          typeflag: "0",
        })
      );
      if (item.content.length > 0) {
        chunks.push(pad512(item.content));
      }
    }
  }

  chunks.push(Buffer.alloc(1024, 0));
  const tarBuf = Buffer.concat(chunks);
  const gzBuf = gzipSync(tarBuf, { level: 9 });
  gzBuf[4] = 0;
  gzBuf[5] = 0;
  gzBuf[6] = 0;
  gzBuf[7] = 0;
  gzBuf[9] = 3;
  return gzBuf;
}

const EXCLUDED_NAMES = new Set([
  ".DS_Store",
  ".git",
  ".gitignore",
  "node_modules",
  "dist",
  "dist-tests",
  "lib",
  "__pycache__",
  "aquarius_native.egg-info",
  "_stage",
  "_verify_install",
  "_verified_install",
  "verify_m1_composable_metal",
  "machine-lane.md",
  "FULL-CAPACITY-007.json",
  "RECOVERY-006.json",
  "R05-REFERENCE-017.json",
  "r05_t4_checkpoint_trace_013.jsonl",
  "run_colab_r05.sh",
  "run_colab_r05_a0.sh",
]);

function isExcludedName(name) {
  if (EXCLUDED_NAMES.has(name)) return true;
  if (name.startsWith("._")) return true;
  if (
    name.endsWith(".tsbuildinfo") ||
    name.endsWith(".o") ||
    name.endsWith(".dSYM") ||
    name.endsWith(".dylib") ||
    name.endsWith(".so") ||
    name.endsWith(".pyc") ||
    name.endsWith(".egg-info")
  ) {
    return true;
  }
  if (name.endsWith(".tmp") || name.endsWith(".log") || name.endsWith(".jsonl")) return true;
  return false;
}

function collectDirectoryFiles(diskDir, archivePrefix, fileMap, opts = {}) {
  if (!existsSync(diskDir)) return;
  const names = readdirSync(diskDir).sort((a, b) =>
    Buffer.compare(Buffer.from(a, "utf8"), Buffer.from(b, "utf8"))
  );
  for (const name of names) {
    if (isExcludedName(name)) continue;
    if (opts.excludeTopDirs && opts.excludeTopDirs.has(name)) continue;
    const full = join(diskDir, name);
    const st = lstatSync(full);
    if (st.isSymbolicLink()) continue;
    const relArchive = posix.join(archivePrefix, name);
    if (st.isDirectory()) {
      collectDirectoryFiles(full, relArchive, fileMap, {
        ...opts,
        excludeTopDirs: undefined,
      });
    } else if (st.isFile()) {
      const content = readFileSync(full);
      const isExec =
        opts.forceExecutable === true ||
        (st.mode & 0o111) !== 0 ||
        name.endsWith(".sh");
      fileMap.set(relArchive, {
        archivePath: relArchive,
        content,
        mode: isExec ? 0o755 : 0o644,
        sourceTag: opts.sourceTag ?? "integrated",
      });
    }
  }
}

function addSingleFile(diskPath, archivePath, fileMap, opts = {}) {
  if (!existsSync(diskPath)) {
    if (opts.required) {
      throw new Error(`Required packaging input missing: ${diskPath}`);
    }
    return false;
  }
  const st = statSync(diskPath);
  const content = readFileSync(diskPath);
  const isExec = opts.forceExecutable === true || (st.mode & 0o111) !== 0;
  fileMap.set(archivePath, {
    archivePath,
    content,
    mode: isExec ? 0o755 : 0o644,
    sourceTag: opts.sourceTag ?? "integrated",
  });
  return true;
}

function main() {
  const { sourceRoot, snapshotMeta, outDir, overlayMode, overlayDir, includeNativeBins } =
    parseArgs(process.argv.slice(2));
  const resolveSharedAsset = (...segs) =>
    existsSync(join(sourceRoot, ...segs))
      ? join(sourceRoot, ...segs)
      : join(resolve(sourceRoot, ".."), ...segs);

  const requiredPaths = [
    join(sourceRoot, "package.json"),
    join(sourceRoot, "src", "index.ts"),
    join(sourceRoot, "src", "localServer.ts"),
    join(sourceRoot, "src", "cli.ts"),
    join(sourceRoot, "src", "compiler.ts"),
    resolveSharedAsset("include", "aquarius.h"),
    resolveSharedAsset("native", "Makefile"),
    resolveSharedAsset("native", "aquarius_c_sdk.cpp"),
    resolveSharedAsset("bindings", "python", "aquarius", "__init__.py"),
    resolveSharedAsset("examples", "native_c_app.c"),
    resolveSharedAsset("examples", "native_python_app.py"),
    resolveSharedAsset("examples", "native_js_app.mjs"),
    join(sourceRoot, "runtime", "manifest.json"),
    join(sourceRoot, "runtime", "src", "contract.ts"),
    join(sourceRoot, "runtime", "src", "capacityEvidence.ts"),
    join(sourceRoot, "runtime", "src", "nativeComparativeRegistry.ts"),
    join(sourceRoot, "runtime", "src", "composedWorkloads.ts"),
    join(sourceRoot, "runtime", "src", "stackedNativeService.ts"),
    join(sourceRoot, "runtime", "src", "aquariusCompiler.ts"),
    join(sourceRoot, "runtime", "src", "stacked_capacity_metal_host.mm"),
    join(sourceRoot, "runtime", "src", "browser", "midpointCapacityController.ts"),
    join(sourceRoot, "runtime", "src", "browser", "runtimePerformanceCore.ts"),
    join(sourceRoot, "runtime", "src", "browser", "stackedCapacityAbi.ts"),
    join(sourceRoot, "runtime", "src", "browser", "webgpuStackedExecutor.ts"),
    join(sourceRoot, "runtime", "kernels", "common", "stacked_capacity_abi.h"),
    join(sourceRoot, "runtime", "kernels", "metal", "Makefile"),
    join(sourceRoot, "runtime", "kernels", "metal", "stacked_capacity_resident.metal"),
    join(sourceRoot, "runtime", "kernels", "cuda", "Makefile"),
    join(sourceRoot, "runtime", "kernels", "cuda", "stacked_capacity_resident.cuh"),
    join(sourceRoot, "runtime", "kernels", "cuda", "stacked_capacity_cuda_host.cu"),
    join(sourceRoot, "runtime", "kernels", "wgsl", "stacked_capacity_resident.wgsl"),
    join(sourceRoot, "runtime", "fixtures", "rv32-ir", "manifest.json"),
    join(sourceRoot, "runtime", "fixtures", "boot", "Image"),
    join(sourceRoot, "runtime", "fixtures", "boot", "aquarius_16mb.dtb"),
    join(sourceRoot, "runtime", "fixtures", "a0-schedule", "a0_lut5_schedule.bin"),
    join(sourceRoot, "runtime", "receipts", "R05.json"),
    join(sourceRoot, "runtime", "receipts", "M1-NATIVE-HIGHLINE-018.json"),
    join(sourceRoot, "runtime", "receipts", "M1-NATIVE-HIGHLINE-019-J8.json"),
    join(sourceRoot, "runtime", "receipts", "MIDPOINT-PERFORMANCE-019.json"),
    join(sourceRoot, "runtime", "receipts", "FIXED-COST-CAPACITY-020.json"),
    join(sourceRoot, "runtime", "receipts", "STACKED-METAL-V2-022.json"),
    join(sourceRoot, "runtime", "receipts", "STACKED-METAL-FUSED-022.json"),
    join(sourceRoot, "runtime", "receipts", "STACKED-METAL-A0-CONTRACTED-023.json"),
    join(sourceRoot, "runtime", "receipts", "STACKED-CUDA-V2-023.json"),
    join(sourceRoot, "runtime", "receipts", "DISC-LAYER-NATIVE-017.json"),
    join(sourceRoot, "runtime", "receipts", "A0-METAL-HARDWARE-008.json"),
    join(sourceRoot, "runtime", "receipts", "A0-METAL-DISPATCH-008.json"),
    join(sourceRoot, "runtime", "receipts", "a0_metal_hardware_verify.json"),
    join(sourceRoot, "runtime", "receipts", "cuda_a0_t4_verify_013.json"),
  ];
  for (const reqPath of requiredPaths) {
    if (!existsSync(reqPath)) {
      throw new Error(`Integrated runtime asset missing: ${reqPath}`);
    }
  }

  // Enforce strict R05 gate before packaging (7 exact checkpoints + 6 shell commands + verified chain + null click)
  const r05ReceiptPath = join(sourceRoot, "runtime", "receipts", "R05.json");
  const r05Raw = JSON.parse(readFileSync(r05ReceiptPath, "utf8"));
  const verifiedR05 = verifyR05CanonicalReceipt(r05Raw);

  const pkg = JSON.parse(readFileSync(join(sourceRoot, "package.json"), "utf8"));
  const version = pkg.version;
  const pkgName = `aquarius-${version}`;
  const tarballName = `aquarius-${version}.tar.gz`;
  const candidateAliasName = `aquarius-${version}-candidate.tar.gz`;

  const fileMap = new Map();

  collectDirectoryFiles(join(sourceRoot, "src"), posix.join(pkgName, "src"), fileMap, {
    sourceTag: "integrated-engine-src",
  });
  collectDirectoryFiles(resolveSharedAsset("include"), posix.join(pkgName, "include"), fileMap, {
    sourceTag: "integrated-c-sdk-include",
  });
  collectDirectoryFiles(resolveSharedAsset("native"), posix.join(pkgName, "native"), fileMap, {
    sourceTag: "integrated-c-sdk-native",
  });
  collectDirectoryFiles(resolveSharedAsset("bindings"), posix.join(pkgName, "bindings"), fileMap, {
    sourceTag: "integrated-python-sdk",
  });
  collectDirectoryFiles(resolveSharedAsset("examples"), posix.join(pkgName, "examples"), fileMap, {
    sourceTag: "integrated-examples",
  });
  addSingleFile(
    join(sourceRoot, "bin", "aquarius.js"),
    posix.join(pkgName, "bin", "aquarius.js"),
    fileMap,
    { required: true, forceExecutable: true, sourceTag: "integrated-bin" }
  );
  addSingleFile(
    join(sourceRoot, "package.json"),
    posix.join(pkgName, "package.json"),
    fileMap,
    { required: true, sourceTag: "integrated-package-json" }
  );
  for (const cfg of ["tsconfig.json"]) {
    addSingleFile(join(sourceRoot, cfg), posix.join(pkgName, cfg), fileMap, {
      required: false,
      sourceTag: "integrated-config",
    });
  }

  const runtimeExcludeTop = new Set(["tests"]);
  if (!includeNativeBins) {
    runtimeExcludeTop.add("build");
  }
  collectDirectoryFiles(join(sourceRoot, "runtime"), posix.join(pkgName, "runtime"), fileMap, {
    excludeTopDirs: runtimeExcludeTop,
    sourceTag: "integrated-runtime",
  });

  const overlayAppliedFiles = [];
  if (overlayMode === "wave009" && overlayDir) {
    for (const rel of ["localServer.ts", "cli.ts"]) {
      if (
        addSingleFile(
          join(overlayDir, "src", rel),
          posix.join(pkgName, "src", rel),
          fileMap,
          { required: false, sourceTag: "wave009-overlay" }
        )
      ) {
        overlayAppliedFiles.push(`src/${rel}`);
      }
    }
  }

  addSingleFile(
    join(sourceRoot, "runtime", "src", "aquariusMark.ts"),
    posix.join(pkgName, "bench", "aquariusMark.ts"),
    fileMap,
    { required: true, sourceTag: "integrated-runtime-bench" }
  );
  addSingleFile(
    join(sourceRoot, "runtime", "src", "uiSummary.ts"),
    posix.join(pkgName, "bench", "uiSummary.ts"),
    fileMap,
    { required: true, sourceTag: "integrated-runtime-bench" }
  );

  const installerPath = join(__dirname, "install.sh");
  const installerRaw = readFileSync(installerPath, "utf8");
  const verMatch = installerRaw.match(/^VERSION="([^"]+)"/m);
  if (!verMatch || verMatch[1] !== version) {
    throw new Error(
      `install.sh VERSION (${verMatch?.[1] ?? "missing"}) does not match package.json version (${version})`
    );
  }
  addSingleFile(installerPath, posix.join(pkgName, "installer", "install.sh"), fileMap, {
    required: true,
    forceExecutable: true,
    sourceTag: "integrated-installer",
  });
  addSingleFile(
    join(__dirname, "README.md"),
    posix.join(pkgName, "installer", "README.md"),
    fileMap,
    { required: false, sourceTag: "integrated-installer" }
  );

  const sortedEntries = Array.from(fileMap.values()).sort((a, b) =>
    Buffer.compare(Buffer.from(a.archivePath, "utf8"), Buffer.from(b.archivePath, "utf8"))
  );

  // Fail-closed pre-archive leak, private host path, internal URL, and secret scan
  scanEntriesForLeaksAndSecrets(sortedEntries);

  const treeDigestLines = [];
  const nativeBinaries = [];
  let totalUncompressedBytes = 0;
  for (const e of sortedEntries) {
    const fileSha = sha256Buffer(e.content);
    treeDigestLines.push(`${e.archivePath}\0${e.mode.toString(8)}\0${fileSha}\n`);
    totalUncompressedBytes += e.content.length;
    if (e.archivePath.startsWith(`${pkgName}/runtime/build/`)) {
      nativeBinaries.push({
        path: e.archivePath.slice(pkgName.length + 1),
        bytes: e.content.length,
        sha256: fileSha,
      });
    }
  }
  const sourceTreeSha256 = sha256Buffer(Buffer.from(treeDigestLines.join(""), "utf8"));

  mkdirSync(outDir, { recursive: true });
  const tarballPath = join(outDir, tarballName);
  const candidateAliasPath = join(outDir, candidateAliasName);
  const gzBuf = createDeterministicTarGz(sortedEntries);
  writeFileSync(tarballPath, gzBuf);
  writeFileSync(candidateAliasPath, gzBuf);

  const installerBuf = readFileSync(installerPath);
  writeFileSync(join(outDir, "install.sh"), installerBuf, { mode: 0o755 });

  const tarballSha256 = sha256Buffer(gzBuf);
  const tarballBytes = gzBuf.length;
  const installerSha256 = sha256Buffer(installerBuf);

  const checksumsText = [
    `${tarballSha256}  ${tarballName}`,
    `${tarballSha256}  ${candidateAliasName}`,
    `${installerSha256}  install.sh`,
    "",
  ].join("\n");
  writeFileSync(join(outDir, "SHA256SUMS"), checksumsText, "utf8");

  const runtimeManifest = JSON.parse(
    readFileSync(join(sourceRoot, "runtime", "manifest.json"), "utf8")
  );

  const prerequisiteR05 = {
    status: r05Raw.status,
    verifiedRecoveryChain: Boolean(r05Raw.verifiedRecoveryChain),
    uninterruptedColdBoot: verifiedR05.uninterruptedColdBoot,
    verifiedCheckpointsReached: verifiedR05.verifiedCheckpointsReached,
    promptInstructions: r05Raw.instructions,
    referenceInstructions: r05Raw.referenceInstructions,
    liveShellFinalInstructions: r05Raw.liveShellFinalInstructions,
    promptReached: true,
    r05CommandsVerified: true,
    r05Checks: r05Raw.r05Checks,
    resetToPromptMs: r05Raw.resetToPromptMs,
    clickToPromptMs: verifiedR05.clickToPromptMs,
    requiredBootInstructions: 47_804_055,
    note: "Verified 7/7 exact canonical Linux 6.5.12 checkpoints + all 6 live BusyBox shell commands on Tesla T4 CUDA A0 (recovered chain; clickToPromptMs preserved null).",
  };

  const manifest = {
    schema: "aquarius.release-manifest.v2",
    wave: "SHIP-023",
    package: pkg.name,
    version,
    contractVersion: runtimeManifest.contract_version ?? "aquarius.runtime.v1",
    canonicalNaming: {
      hvcp: "HVCP (hvcp.aquariuslab.org, Human Value Contribution & Prosperity)",
    },
    outboundPosture: "VERIFIED_READY_FOR_SUPERVISOR_DEPLOY",
    localExecutionOnly: true,
    remoteWorkloadCalls: 0,
    securityAndHygieneAudit: {
      preArchiveLeakScanPassed: true,
      hostNativeBinariesExcludedByDefault: !includeNativeBins,
      strictR05CanonicalGatePassed: true,
    },
    deterministicPackaging: {
      archiveFormat: "posix-ustar-pax-gzip",
      fixedMtimeEpoch: 0,
      fixedUid: 0,
      fixedGid: 0,
      sortedUtf8Paths: true,
      gzipHeaderMtimeZeroed: true,
      sourceTreeSha256,
      packagedFileCount: sortedEntries.length,
      totalUncompressedBytes,
    },
    sourceSnapshot: {
      consumedReadOnly: true,
      runtimeManifestUpdated: runtimeManifest.updated ?? null,
      runtimeManifestStatus: runtimeManifest.status ?? null,
      overlayMode,
      overlayAppliedFiles,
      carbonSnapshot: snapshotMeta,
      includedNativeBinaries: nativeBinaries,
    },
    prerequisiteR05,
    artifacts: {
      tarball: {
        filename: tarballName,
        bytes: tarballBytes,
        sha256: tarballSha256,
      },
      installer: {
        filename: "install.sh",
        sha256: installerSha256,
      },
      checksumsFile: "SHA256SUMS",
    },
    cliCommands: [
      "aq boot",
      "aq info",
      "aq capacity",
      "aq run",
      "aq compile",
      "aq bench",
      "aq serve",
      "aq mcp",
    ],
    restRoutes: [
      "GET /v1/health",
      "GET /v1/info",
      "GET /v1/capacity",
      "POST /v1/boot",
      "POST /v1/advance",
      "POST /v1/submit",
      "POST /v1/stacked",
      "POST /v1/stacked/execute",
      "POST /v1/compile",
      "GET|POST /v1/queue",
      "GET|POST /v1/operating-points",
      "GET|POST /v1/memory",
      "GET|POST /v1/bench",
      "GET /v1/openapi.json",
    ],
    mcpTools: [
      "aquarius_info",
      "aquarius_capacity",
      "aquarius_cold_boot",
      "aquarius_advance",
      "aquarius_submit",
      "aquarius_stacked_capacity",
      "aquarius_compile",
      "aquarius_memory",
      "aquarius_bench",
      "aquarius_queue",
      "aquarius_operating_points",
    ],
    installPreviewCommand: `sh installer/install.sh --preview --version ${version}`,
    offlineInstallCommand: `sh installer/install.sh --from-tarball release/ship023/${tarballName} --checksum-file release/ship023/SHA256SUMS`,
  };

  writeFileSync(
    join(outDir, "release-manifest.json"),
    JSON.stringify(manifest, null, 2) + "\n",
    "utf8"
  );

  process.stdout.write(JSON.stringify(manifest, null, 2) + "\n");
}

main();
