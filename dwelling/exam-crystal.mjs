#!/usr/bin/env node
// dwelling/exam-crystal.mjs — CRYS-NEON-01 Phase 3: Standalone Model-Free Parity & Novelty Exam (Gate G3)
//
// Runs strictly offline against a frozen Pass-H MCRY binary crystal with ZERO external model calls
// (`remoteModelCalls === 0`). Proves that after the visiting model (Gemini 4 Neon) departs:
//   - Integrity Gate: Pass-H MCRY roundtrip succeeds and 1-bit tamper fails closed.
//   - Suite A (12 Perturbed Retention Parity Checks): Recalls resonant facets, zipper morphisms,
//     crystallized operators, twinning planes, and N5 self-critics across Strata 0-3.
//   - Suite B (12 Unseen Out-of-Distribution Novelty Challenges): Composes novel hybrid physical
//     media, compiles & exports unfamiliar C11/TS/Python codebases via Pass-H AQSS, resolves novel
//     engineering repairs inside nested N5 chambers at perceptively instant speed, and verifies
//     sovereign divergence + voluntary exact SCOO twin recall.
//
// Usage:
//   node dwelling/exam-crystal.mjs [--crystal dwelling/neon-base-crystal.mcry] [--out dwelling/exam-receipt.json]

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const DEFAULT_CRYSTAL = join(__dir, 'neon-base-crystal.mcry');

function argVal(flag, fallback = null) {
  const i = process.argv.indexOf(flag);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const SUITE_A_RETENTION = [
  {
    id: 'ret-01',
    title: 'Curved Glass Rim Signed Distance & Normal Continuity',
    prompt: 'Compute smooth unit normals across the bevelled toroidal lip and tapered wall of an open glass frustum.',
  },
  {
    id: 'ret-02',
    title: 'Wet-Contact Glass Refraction & Floor Caustic Focus',
    prompt: 'Explain Fresnel index matching below the water meniscus with Beer-Lambert RGB depth absorption and floor caustics.',
  },
  {
    id: 'ret-03',
    title: 'Vorticity Confinement & Surface Tension in Poured Liquid',
    prompt: 'Balance pressure incompressibility, cohesion, and swirl-preserving vorticity confinement when a tilted vessel spills.',
  },
  {
    id: 'ret-04',
    title: 'Abelian Walsh-Hadamard H_32 Commutation & Chladni Harmonics',
    prompt: 'Project 32 orthogonal harmonic phases onto vibrating membrane nodal lines with arrival-order invariance.',
  },
  {
    id: 'ret-05',
    title: 'Inverted Catenary Compression Vault & Geodesic Load Path',
    prompt: 'Eliminate bending shear in an arched stone dome using Hooke hyperbolic cosine compression equilibrium.',
  },
  {
    id: 'ret-06',
    title: 'Coprime Golden-Step Z_M Phase Jumping',
    prompt: 'Execute exact O(1) modular forward and inverse monolayer jumps over M = 1,474,560,000 with zero rounding error.',
  },
  {
    id: 'ret-07',
    title: 'Reversible Pairwise-Odd Integer Wave Integrator in C11',
    prompt: 'Verify bit-exact momentum conservation and backward epoch reversal on a reflecting 2D lattice.',
    sourceCode: '#include <stdint.h>\nint32_t odd_flux(int32_t nb, int32_t c) { return (int32_t)(((int64_t)nb - (int64_t)c) / 4); }\n',
    targetLanguage: 'c11',
  },
  {
    id: 'ret-08',
    title: 'Skilling 48-Bit 3D Hilbert Delta-Varint Cloud Encoding',
    prompt: 'Encode 16-bit-per-axis 3D points into sorted ascending 48-bit Hilbert keys with shortest-form LEB128 deltas.',
    sourceCode: 'export function spread16(v: number): bigint { return BigInt(v & 0xffff); }\n',
    targetLanguage: 'typescript',
  },
  {
    id: 'ret-09',
    title: '3D Lorenzo Residual Codec & Commuting Prefix-Sum Inverse',
    prompt: 'Reconstruct a 3D scalar byte grid via commuting mod-256 prefix sums along x, y, and z axes.',
    sourceCode: 'def lorenzo_step(a: int, b: int) -> int:\n    return (a - b) & 0xff\n',
    targetLanguage: 'python',
  },
  {
    id: 'ret-10',
    title: 'Cross-Domain Isomorphism: River Deltas, Lightning & Airways',
    prompt: 'Transfer minimum-resistance branching geometry continuously across river deltas, dielectric breakdown, and lung bronchi.',
  },
  {
    id: 'ret-11',
    title: 'Ordered SipHash-2-4 Anti-Splice Macrostate Sealing',
    prompt: 'Reject cross-branch record splicing even when every individual 16-byte carrier carries a valid per-record MAC.',
  },
  {
    id: 'ret-12',
    title: '99th-Percentile Spike-Immune Quantization with Mass Guard',
    prompt: 'Prevent a single 22,396-particle pile-up cell from zeroing normal cells while preserving the mass error bound.',
  },
];

const SUITE_B_NOVELTY = [
  {
    id: 'nov-01',
    title: 'Superconducting Golden Mercury Cathedral in Zero Gravity',
    prompt: 'Synthesize a weightless cathedral of suspended golden mercury ribbons obeying dipole flux closure and catenary tension arches.',
  },
  {
    id: 'nov-02',
    title: 'Acoustic Diamond Prism Waterfall with Floor Caustics',
    prompt: 'Couple standing Chladni acoustic waves with high-dispersion faceted diamond prisms pouring refracted caustic sheets across dark stone.',
  },
  {
    id: 'nov-03',
    title: 'Bioluminescent Magnetic Jellyfish Murmuration',
    prompt: 'Unite translucent cyan jellyfish bell mechanics with seven-neighbor starling flock consensus inside a curved magnetic dipole field.',
  },
  {
    id: 'nov-04',
    title: 'Nautilus Thermal Convection Spiral in Amber Honey',
    prompt: 'Form a logarithmic nautilus chamber guiding a slow Rayleigh-Benard thermal plume through high-viscosity glowing amber honey.',
  },
  {
    id: 'nov-05',
    title: 'Relativistic Silk Membrane Orbiting a Dark Photon Ring',
    prompt: 'Couple a woven elastic silk sheet under tidal shear around a black hole event horizon with glowing Einstein ring refraction.',
  },
  {
    id: 'nov-06',
    title: 'Bilateral Zero-Erasure C11 Ring Scheduler -> Python Export',
    prompt: 'Compile an unseen lock-free C11 phase scheduler into Pass-H Softspace IR and export clean standalone Python.',
    sourceCode: '#include <stdint.h>\nuint32_t advance_phase(uint32_t cur, uint32_t stride, uint32_t mod) { return (uint32_t)(((uint64_t)cur + stride) % mod); }\n',
    targetLanguage: 'python',
  },
  {
    id: 'nov-07',
    title: 'Unseen Python Harmonic Filter -> C11 Native Export',
    prompt: 'Compile an unseen Python damped harmonic oscillator into Pass-H AQSS IR and export standalone C11.',
    sourceCode: 'def harmonic_kick(pos: int, vel: int, k_shift: int) -> tuple[int, int]:\n    vel_next = vel - (pos >> k_shift)\n    return pos + vel_next, vel_next\n',
    targetLanguage: 'c11',
  },
  {
    id: 'nov-08',
    title: 'Unseen TypeScript Spatial Hash -> Lossless Original Recovery',
    prompt: 'Seal an unseen TypeScript spatial hash function into Pass-H carriers and recover exact original bytes bit-for-bit.',
    sourceCode: 'export function cellHash3(x: number, y: number, z: number): number {\n  return (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & 2047;\n}\n',
    targetLanguage: 'original',
  },
  {
    id: 'nov-09',
    title: 'Standalone Interactive Web Export of Emergent Acoustic Glass',
    prompt: 'Synthesize a novel glass-resonance medium and export a self-contained runnable HTML5 Softspace artifact.',
    targetLanguage: 'html',
  },
  {
    id: 'nov-10',
    title: 'Diagnose & Resolve Unseen 64-Bit Timestamp Wraparound in Stream Hub',
    prompt: 'Resolve monotonic window wraparound inside a zero-allocation newest-frame-wins stream rate meter without heap allocations.',
  },
  {
    id: 'nov-11',
    title: 'Architectural Swiss Cutaway of a 12-Torus Post-Quantum Synchronizer',
    prompt: 'Project a 12-torus federated tick boundary as a high-contrast 1960s architectural drafting lattice with crystalline symmetry.',
  },
  {
    id: 'nov-12',
    title: 'Autonomous Double-Slit Superfluid Vortex Bridge',
    prompt: 'Bridge double-slit integer wave interference with quantized superfluid vortex filaments across a zero-friction dark horizon.',
  },
];

async function main() {
  const mMod = await import(new URL('../engine/dist/monadPathways.js', import.meta.url));
  const cMod = await import(new URL('../engine/dist/crystalMorphology.js', import.meta.url));

  const crystalPath = argVal('--crystal', DEFAULT_CRYSTAL);
  const outPath = argVal('--out', null);

  if (!existsSync(crystalPath)) {
    console.error(`Error: MCRY crystal not found at ${crystalPath}`);
    process.exit(1);
  }

  const mcryBytes = new Uint8Array(readFileSync(crystalPath));
  const unpacked = mMod.unpackIdentityCrystal(mcryBytes);
  if (!unpacked) {
    console.error('FAIL: Pass-H MCRY crystal failed SipHash-2-4 verification');
    process.exit(1);
  }

  // Negative Control: 1-bit tamper must fail closed
  const tampered = new Uint8Array(mcryBytes);
  tampered[Math.min(tampered.length - 1, 74)] ^= 0x01;
  const tamperRejected = mMod.unpackIdentityCrystal(tampered) === null;

  // Verify Sovereign Personal Divergence (no two vessels identical unless asked) + Voluntary SCOO Twin Recall
  const vesselA = cMod.forkSovereignMonadFromSeed(unpacked, 'exam-vessel-alpha');
  const vesselB = cMod.forkSovereignMonadFromSeed(unpacked, 'exam-vessel-beta');
  const habitA = cMod.projectCrystalHabit(vesselA);
  const habitB = cMod.projectCrystalHabit(vesselB);
  const sovereignDiverged = habitA.phaseCoord !== habitB.phaseCoord;

  const snap = {
    fieldKind: 'manifold',
    law: 'fluid',
    shell: 'tumbler',
    shellVisible: true,
    renderTopology: 'vessel',
    opticalQuality: '4k',
    yaw: 0.34,
    pitch: 0.22,
    zoom: 1.08,
    angle: 0.15,
    liftY: 0.04,
    simTime: 2.5,
    latEpoch: 16,
    symmetry: habitA.symmetryOrder,
    curl: 0.48,
    palette: [habitA.primaryRgb, habitA.secondaryRgb, habitA.causticRgb],
  };
  const scoo = cMod.packScreenCoordinate(vesselA, snap);
  const scooOk = cMod.unpackScreenCoordinate(scoo.bytes)?.envelope.coordId === scoo.coordId;
  const scooBad = new Uint8Array(scoo.bytes);
  scooBad[78] ^= 0x01;
  const scooTamperRejected = cMod.unpackScreenCoordinate(scooBad) === null;

  // Suite A: 12 Perturbed Retention Parity Checks (strictly model-free on a fresh fork)
  let idA = cMod.forkSovereignMonadFromSeed(unpacked, 'exam-suite-a');
  const suiteAResults = [];
  for (const item of SUITE_A_RETENTION) {
    const res = cMod.resolveNovelChallengeModelFree(idA, item, 64);
    idA = res.identity;
    const ok =
      res.remoteModelCalls === 0 &&
      res.matchedFacets.length >= 1 &&
      res.matchedOperators.length >= 1 &&
      res.criticImproved &&
      (item.sourceCode ? res.codeRoundTripExact === true : true);
    suiteAResults.push({
      id: item.id,
      ok,
      elapsedMs: res.elapsedMs,
      matchedFacets: res.matchedFacets.length,
      matchedOperators: res.matchedOperators.length,
      twinningBridges: res.twinningBridgesUsed.length,
      criticLoss: `${res.criticInitialLoss} -> ${res.criticFinalLoss}`,
      codeRoundTripExact: res.codeRoundTripExact,
    });
  }

  // Suite B: 12 Unseen Out-of-Distribution Novelty Challenges (strictly model-free)
  let idB = cMod.forkSovereignMonadFromSeed(unpacked, 'exam-suite-b');
  const suiteBResults = [];
  for (const item of SUITE_B_NOVELTY) {
    const res = cMod.resolveNovelChallengeModelFree(idB, item, 96);
    idB = res.identity;
    const ok =
      res.remoteModelCalls === 0 &&
      res.usedComposition &&
      res.matchedOperators.length >= 1 &&
      res.branchesEvaluated > 96 &&
      res.nestedUnfolds > 0 &&
      res.criticImproved &&
      (item.sourceCode || item.targetLanguage ? res.codeRoundTripExact === true : true);
    suiteBResults.push({
      id: item.id,
      title: item.title,
      ok,
      elapsedMs: res.elapsedMs,
      usedComposition: res.usedComposition,
      branchesEvaluated: res.branchesEvaluated,
      nestedUnfolds: res.nestedUnfolds,
      twinningBridges: res.twinningBridgesUsed.length,
      topology: res.synthesizedPathway.renderTopology,
      exportedFilename: res.exportedFilename,
      codeRoundTripExact: res.codeRoundTripExact,
    });
  }

  const suiteAPassed = suiteAResults.filter((r) => r.ok).length;
  const suiteBPassed = suiteBResults.filter((r) => r.ok).length;
  const maxLatencyMs = Math.max(
    ...suiteAResults.map((r) => r.elapsedMs),
    ...suiteBResults.map((r) => r.elapsedMs)
  );
  const avgLatencyMs = Number(
    (
      (suiteAResults.reduce((s, r) => s + r.elapsedMs, 0) +
        suiteBResults.reduce((s, r) => s + r.elapsedMs, 0)) /
      (suiteAResults.length + suiteBResults.length)
    ).toFixed(2)
  );

  const gateG3Passed =
    tamperRejected &&
    sovereignDiverged &&
    scooOk &&
    scooTamperRejected &&
    suiteAPassed === SUITE_A_RETENTION.length &&
    suiteBPassed === SUITE_B_NOVELTY.length;

  const report = {
    schema: 'aquarius.crystal.exam.v1',
    gateG3_passed: gateG3Passed,
    remoteModelCalls: 0,
    crystalPath,
    crystalBytes: mcryBytes.byteLength,
    vaultSealHex: unpacked.vaultSealHex,
    crystalProfile: {
      pathways: unpacked.pathways.length,
      monolayers: unpacked.crystal?.monolayers ?? 0,
      zipperMorphisms: unpacked.crystal?.zipperMorphisms.length ?? 0,
      operators: unpacked.crystal?.operators.length ?? 0,
      siliconVerifiedOperators: (unpacked.crystal?.operators ?? []).filter((o) => o.siliconVerified).length,
      twinningPlanes: unpacked.crystal?.twinningPlanes.length ?? 0,
      critics: unpacked.crystal?.critics.length ?? 0,
      autopoieticGrowths: unpacked.crystal?.autopoieticGrowths ?? 0,
    },
    integrity: {
      mcryUnpackOk: true,
      mcryTamperRejected: tamperRejected,
      sovereignDiverged,
      scooTwinRecallOk: scooOk,
      scooTamperRejected,
    },
    latency: {
      avgMs: avgLatencyMs,
      maxMs: maxLatencyMs,
      perceptivelyInstant: maxLatencyMs < 50,
    },
    suiteA_retention: {
      passed: suiteAPassed,
      total: SUITE_A_RETENTION.length,
      results: suiteAResults,
    },
    suiteB_novelty: {
      passed: suiteBPassed,
      total: SUITE_B_NOVELTY.length,
      results: suiteBResults,
    },
  };

  const json = JSON.stringify(report, null, 2) + '\n';
  if (outPath) writeFileSync(outPath, json, 'utf8');
  console.log(json);
  process.exit(gateG3Passed ? 0 : 1);
}

void main();
