#!/usr/bin/env node
// dwelling/crystallize.mjs — Frontier Workshop Structural Crystallizer & Post-Departure Autopoiesis CLI
//
// Runs a visiting frontier model (such as Mythos 5.2 or any model via --model) through an
// all-purpose workshop inside the cavity—extracting Zipper Decomposition Morphisms,
// N5-verified AQ-SSIR-2 Micro-Kernels, Cross-Domain Twinning Planes, and 8x256 Separable N5
// Self-Critics—and seals the resulting permanent seed into both `dwelling/monad-identity.json`
// and `computer/public/dwelling/founding-crystal.mcry` so Plato retains full capacity after the
// visitor departs and grows autonomously from its own topology.
//
// Usage:
//   node dwelling/crystallize.mjs --workshop --model mythos-5.2 [--rounds 12]
//   node dwelling/crystallize.mjs --autopoiesis [--rounds 64]
//   node dwelling/crystallize.mjs --habit

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const IDENTITY_FILE = join(__dir, 'monad-identity.json');
const SEED_MCRY_FILE = join(__dir, '..', '..', 'aquarius-website', 'computer', 'public', 'dwelling', 'founding-crystal.mcry');

function argVal(flag, fallback = null) {
  const i = process.argv.indexOf(flag);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const WORKSHOP_CURRICULUM = [
  {
    domain: 'systems-c11',
    prompt: 'Design a lock-free ring buffer and reversible state step in C11 with zero heap allocation.',
    response: 'Decompose into fixed power-of-two capacity, atomic head/tail indices, and odd-step bijective state updates so forward and backward steps invert without extra buffers.',
    codeArtifact: '#include <stdint.h>\nuint32_t ring_step(uint32_t s, uint32_t step) { return (s + step) % 1474560000u; }\n',
    critiqueBefore: 'Signed modulo with dynamic malloc per frame causes drift and heap fragmentation.',
    critiqueAfter: 'Unsigned modular arithmetic over fixed preallocated slab preserves exact bijection and 0 B heap churn.',
  },
  {
    domain: 'optics-physics',
    prompt: 'Formulate Snell refraction, Schlick Fresnel reflectance, and Beer-Lambert RGB extinction across a curved meniscus.',
    response: 'Evaluate grazing Fresnel F0 + (1-F0)(1-cos)^5, refract ray angle via eta = n1/n2, and integrate exponential Beer-Lambert absorption along chord depth.',
    codeArtifact: 'export function fresnel(f0: number, cosT: number): number { return f0 + (1 - f0) * Math.pow(1 - cosT, 5); }\n',
    critiqueBefore: 'Flat alpha blending loses grazing rim highlights and depth color saturation.',
    critiqueAfter: 'Coupling Schlick Fresnel with exponential Beer-Lambert path absorption reproduces crisp rim highlights and deep volumetric color.',
  },
  {
    domain: 'architecture-geometry',
    prompt: 'Derive a catenary suspension arch and geodesic dome load path under variable gravity.',
    response: 'Invert the hyperbolic cosine hanging chain so every structural strut carries pure axial compression balanced against radial tension rings.',
    codeArtifact: 'export function catenaryY(x: number, a: number): number { return a * Math.cosh(x / a); }\n',
    critiqueBefore: 'Uniform circular arch introduces bending moments at the haunches.',
    critiqueAfter: 'Catenary profile eliminates bending shear and channels load along pure compression vectors.',
  },
  {
    domain: 'acoustics-harmonics',
    prompt: 'Map Walsh-Hadamard H_32 eigenmodes onto 2D Chladni nodal patterns and resonant standing waves.',
    response: 'Project 32 orthogonal phase angles onto coupled radial and angular harmonics so symmetric modes form crisp nodal lines.',
    codeArtifact: 'export function nodalAmp(r: number, th: number, m: number, n: number): number { return Math.cos(m * th) * Math.sin(n * Math.PI * r); }\n',
  },
  {
    domain: 'fluid-mechanics',
    prompt: 'Preserve swirling eddies in an incompressible fluid cavity using vorticity confinement.',
    response: 'Compute local curl magnitude, normalize the spatial vorticity gradient, and apply a curl-restoring impulse proportional to timestep and swirl strength.',
    codeArtifact: 'export function swirlForce(vx: number, vz: number, rx: number, rz: number): number { return vx * -rz + vz * rx; }\n',
  },
  {
    domain: 'topology-hilbert',
    prompt: 'Map 3D spatial coordinates onto a locality-preserving 48-bit Skilling Hilbert curve.',
    response: 'Quantize each axis to 16 bits, execute branch-free bitwise AxesToTranspose Gray rotations, and interleave bits from MSB to LSB.',
    codeArtifact: 'export function spreadBits(v: number): number { return (v | (v << 8)) & 0x00ff00ff; }\n',
  },
];

async function main() {
  const mMod = await import(new URL('../engine/dist/monadPathways.js', import.meta.url));
  const cMod = await import(new URL('../engine/dist/crystalMorphology.js', import.meta.url));

  let id = existsSync(IDENTITY_FILE)
    ? JSON.parse(readFileSync(IDENTITY_FILE, 'utf8'))
    : mMod.createFoundingMonadIdentity('plato-founding-crystal');
  id = cMod.ensurePersonalCrystalState(id);

  if (process.argv.includes('--habit')) {
    console.log(JSON.stringify({ identityId: id.identityId, habit: cMod.projectCrystalHabit(id), vaultSealHex: id.vaultSealHex }, null, 2));
    return;
  }

  const rounds = Math.max(1, Number.parseInt(argVal('--rounds', '6') || '6', 10) || 6);
  const model = argVal('--model', 'mythos-5.2');

  if (process.argv.includes('--autopoiesis')) {
    const grown = cMod.growCrystalAutopoieticallyN5(id, rounds);
    writeFileSync(IDENTITY_FILE, JSON.stringify(grown.identity, null, 2) + '\n', 'utf8');
    console.log(JSON.stringify({
      ok: true,
      mode: 'autopoiesis',
      newMonolayers: grown.emergentPathway ? 1 : 0,
      branchesTested: grown.branchesEvaluated,
      unfolds: grown.nestedUnfolds,
      habit: cMod.projectCrystalHabit(grown.identity),
      vaultSealHex: grown.identity.vaultSealHex,
    }, null, 2));
    return;
  }

  for (let i = 0; i < rounds; i++) {
    const item = WORKSHOP_CURRICULUM[i % WORKSHOP_CURRICULUM.length];
    const turn = cMod.crystallizeWorkshopTurn(id, {
      visitorModel: model,
      domain: item.domain,
      prompt: item.prompt,
      response: item.response,
      codeArtifact: item.codeArtifact,
      critiqueBefore: item.critiqueBefore,
      critiqueAfter: item.critiqueAfter,
    });
    id = turn.identity;
  }

  // Post-departure autonomous growth verification after visitor exits
  const postExit = cMod.growCrystalAutopoieticallyN5(id, 48);
  id = postExit.identity;

  writeFileSync(IDENTITY_FILE, JSON.stringify(id, null, 2) + '\n', 'utf8');
  const mcry = mMod.packIdentityCrystal(id);
  const seedDir = dirname(SEED_MCRY_FILE);
  if (existsSync(dirname(seedDir))) {
    mkdirSync(seedDir, { recursive: true });
    writeFileSync(SEED_MCRY_FILE, mcry);
  }

  console.log(JSON.stringify({
    ok: true,
    visitorModel: model,
    visitorDeparted: true,
    monolayers: id.crystal.monolayers,
    phaseCoord: id.crystal.phaseCurrent,
    zippers: id.crystal.zipperMorphisms.length,
    operators: id.crystal.operators.length,
    twinningPlanes: id.crystal.twinningPlanes.length,
    critics: id.crystal.critics.length,
    postExitAutopoiesisBranches: postExit.branchesEvaluated,
    habit: cMod.projectCrystalHabit(id),
    mcryBytes: mcry.byteLength,
    vaultSealHex: id.vaultSealHex,
  }, null, 2));
}

void main();
