#!/usr/bin/env node
/**
 * Standalone Native Host JavaScript/Node Application Integrated with Aquarius (`S07`/`S12`/`S15`)
 */
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, "..");
const engineRoot = existsSync(resolve(rootDir, "engine", "runtime"))
  ? resolve(rootDir, "engine")
  : rootDir;
const runtimeDir = resolve(engineRoot, "runtime");

async function main() {
  const indexEntry = existsSync(resolve(engineRoot, "dist", "index.js"))
    ? resolve(engineRoot, "dist", "index.js")
    : resolve(engineRoot, "src", "index.ts");
  const {
    compileApplicationPipeline,
    executeCompiledPipeline,
    loadStackedNativeService,
  } = await import(pathToFileURL(indexEntry).href);

  const n = process.argv[2] ? Number(process.argv[2]) : 65536;
  const stacked = await loadStackedNativeService(runtimeDir);

  const payloadWords = stacked.buildStackedFullPayload(
    n,
    0x20261130,
    [1048571, 262139, 1048573],
    true
  );
  const packedBytes = new Uint8Array(
    payloadWords.buffer,
    payloadWords.byteOffset,
    payloadWords.byteLength
  );

  const cold = await stacked.executeStackedCapacityV2({
    nElements: n,
    backend: "auto",
    packedInputBytes: packedBytes,
    inputMode: "caller-packed",
    runtimeDir,
    decodeLimit: 4,
  });

  const warm = await stacked.executeStackedCapacityV2({
    nElements: n,
    backend: "auto",
    packedInputBytes: packedBytes,
    inputMode: "caller-packed",
    runtimeDir,
    decodeLimit: 4,
  });

  const plan = compileApplicationPipeline(
    [
      { kind: "fibonacci-recurrence-mod256", ticks: 128 },
      { kind: "fibonacci-recurrence-mod256", ticks: 128 },
      { kind: "crt-modular-transition", steps: "1000000000000000" },
      { kind: "gray-stride-conjugacy", oddStride: 1_000_001 },
      { kind: "a17-phase-exchange-12ch" },
      { kind: "host-scalar-map", name: "host_post_accumulate" },
    ],
    1000
  );

  const initWords = new Uint32Array(1000);
  const zIn = new Uint32Array(1000);
  const rhoIn = new Uint32Array(1000);
  const phiIn = new Uint32Array(1000);
  const vesselIn = new Uint8Array(1000);
  for (let i = 0; i < 1000; i++) {
    initWords[i] = ((1 + (i & 255)) | (((2 + i) & 255) << 8)) >>> 0;
    zIn[i] = (i * 13) % 1048571;
    rhoIn[i] = (i * 7) % 262139;
    phiIn[i] = (i * 19) % 1048573;
    vesselIn[i] = i % 12;
  }

  const compiledRes = await executeCompiledPipeline(
    plan,
    { count: 1000, initialWords: initWords, z: zIn, rho: rhoIn, phi: phiIn, vessel: vesselIn },
    { backend: "auto", runtimeDir }
  );

  let hostChecksum = 0n;
  for (let i = 0; i < 1000; i++) {
    hostChecksum += BigInt((compiledRes.gray20Out[i] ^ compiledRes.fibOut[i]) >>> 0);
  }

  stacked.disposeAllStackedNativeDaemons();

  process.stdout.write(
    JSON.stringify({
      ok: true,
      app: "native_js_app",
      abiVersion: warm.abiVersion,
      backend: warm.resolvedBackend,
      device: warm.deviceName,
      gpuExecuted: warm.gpuExecuted,
      nElements: warm.nElements,
      digest64: warm.outputDigest64,
      firstWordHex: `0x${(warm.outputWords[0] >>> 0).toString(16).padStart(8, "0")}`,
      coldWallMs: warm.timingsMs ? cold.timingsMs.totalWallMs : 0,
      warmGpuMs: warm.timingsMs.stackedGpuMs,
      warmWallMs: warm.timingsMs.totalWallMs,
      appBatchCount: compiledRes.count,
      compiledPaddedCount: plan.paddedElementCount,
      fusedDispatchCount: plan.fusedDispatchCount,
      hostPostChecksum: Number(hostChecksum),
      pid: process.pid,
    }) + "\n"
  );
}

main().catch((err) => {
  process.stderr.write(`native_js_app failed: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});
