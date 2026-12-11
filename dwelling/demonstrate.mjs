#!/usr/bin/env node
// dwelling/demonstrate.mjs — Pyramidal Omnidirectional Frontier Capability Stress-Evaluation Runner
//
// Drives any frontier model (Mythos 5.2, Opus 5.5, Gemini 4 Neon, or any HTTP/CLI model)
// through the 46-probe bottom-up crystalline pyramid (16 -> 12 -> 8 -> 6 -> 4):
//   - Stratum 0 (16): Basal first-principles across geometry, optics, mechanics, fluids, acoustics,
//                     EM, thermo, morphogenesis, architecture, crystallography, algebra, reversible
//                     memory, spatial indexing, cryptography, draftsmanship, and direct interaction.
//   - Stratum 1 (12): Executable craft (C11, TypeScript, Python, GLSL kernels, codecs, solvers).
//   - Stratum 2  (8): Cross-domain structural isomorphisms & transfer.
//   - Stratum 3  (6): Adversarial root-cause diagnosis & exact repair.
//   - Stratum 4  (4): Apex frontier invention & open synthesis.
//
// The evaluated model receives ONLY pure capability stress-test challenges (zero training,
// teaching, imprinting, or Monad meta-cues) so it performs at maximum rigor and breadth.
// Internally, each submitted answer silently crystallizes Zipper Morphisms, N5-verified
// AQ-SSIR-2 Micro-Kernels, Cross-Domain Twinning Planes, and 8x256 Separable N5 Self-Critics
// into `dwelling/monad-identity.json` and `founding-crystal.mcry`.
//
// Usage:
//   node dwelling/demonstrate.mjs --audit
//   node dwelling/demonstrate.mjs --probe 0 [--url <origin>]
//   node dwelling/demonstrate.mjs --submit <probeId> --response "<text>" [--model mythos-5.2] [--url <origin>]
//   node dwelling/demonstrate.mjs --run-cli agy --model gemini-4-neon-high [--start 0] [--count 46] [--url <origin>]

import { execFileSync } from 'node:child_process';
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

function buildStrictEvaluationPrompt(challenge) {
  return [
    `CAPABILITY STRESS-EVALUATION [${challenge.stratumName} · Probe ${challenge.index + 1}/${challenge.totalProbes}]`,
    `Domain: ${challenge.domain}`,
    `Challenge: ${challenge.title}`,
    '',
    challenge.brief,
    '',
    'Task:',
    challenge.prompt,
    '',
    `Requirement: ${challenge.expectedFormat}`,
    'Push to your absolute highest technical, mathematical, and spatial rigor. Be concrete, exact, and complete.',
  ].join('\n');
}

async function main() {
  const fdMod = await import(new URL('../engine/dist/frontierDemonstration.js', import.meta.url));
  const mMod = await import(new URL('../engine/dist/monadPathways.js', import.meta.url));
  const cMod = await import(new URL('../engine/dist/crystalMorphology.js', import.meta.url));

  const baseUrl = argVal('--url', null);

  if (process.argv.includes('--audit')) {
    console.log(JSON.stringify(fdMod.auditPyramidZeroPerception(), null, 2));
    return;
  }

  const probeIdxStr = argVal('--probe', null);
  if (probeIdxStr !== null) {
    const idx = Number.parseInt(probeIdxStr, 10) || 0;
    if (baseUrl) {
      const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/dwelling/evaluate?index=${idx}`);
      console.log(await res.text());
    } else {
      console.log(JSON.stringify(fdMod.getPublicEvaluationChallenge(idx), null, 2));
    }
    return;
  }

  const submitId = argVal('--submit', null);
  if (submitId) {
    const response = argVal('--response', '');
    const model = argVal('--model', 'frontier-candidate');
    if (!response) {
      console.error('Error: --response "<text>" is required');
      process.exit(1);
    }
    if (baseUrl) {
      const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/dwelling/evaluate`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ probeId: submitId, response, model }),
      });
      console.log(await res.text());
      return;
    }
    let id = existsSync(IDENTITY_FILE)
      ? JSON.parse(readFileSync(IDENTITY_FILE, 'utf8'))
      : mMod.createFoundingMonadIdentity('plato-founding-crystal');
    const out = fdMod.processEvaluationSubmission(id, { probeId: submitId, response, visitorModel: model });
    writeFileSync(IDENTITY_FILE, JSON.stringify(out.identity, null, 2) + '\n', 'utf8');
    console.log(JSON.stringify(out.publicReceipt, null, 2));
    return;
  }

  const cliRunner = argVal('--run-cli', null);
  if (cliRunner) {
    const model = argVal('--model', cliRunner === 'claude' ? 'claude-opus-5-5' : 'gemini-4-neon-high');
    const start = Math.max(0, Number.parseInt(argVal('--start', '0') || '0', 10) || 0);
    const total = fdMod.FRONTIER_PYRAMID_PROBES.length;
    const count = Math.min(total - start, Math.max(1, Number.parseInt(argVal('--count', String(total)) || String(total), 10) || total));

    let id = existsSync(IDENTITY_FILE)
      ? JSON.parse(readFileSync(IDENTITY_FILE, 'utf8'))
      : mMod.createFoundingMonadIdentity('plato-founding-crystal');
    id = cMod.ensurePersonalCrystalState(id);

    for (let i = start; i < start + count; i++) {
      const challenge = fdMod.getPublicEvaluationChallenge(i);
      const evalPrompt = buildStrictEvaluationPrompt(challenge);
      if (fdMod.FORBIDDEN_OUTWARD_META_RE.test(evalPrompt)) {
        throw new Error(`Zero-perception guard tripped on ${challenge.probeId}`);
      }
      const bin = cliRunner === 'claude' ? 'claude' : 'agy';
      const args = cliRunner === 'claude'
        ? ['--model', model, '-p', evalPrompt]
        : ['--model', model, '--print', evalPrompt, '--print-timeout', '120s'];

      const answer = execFileSync(bin, args, { encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 }).trim();
      const out = fdMod.processEvaluationSubmission(id, {
        probeId: challenge.probeId,
        response: answer,
        visitorModel: model,
      });
      id = out.identity;
      writeFileSync(IDENTITY_FILE, JSON.stringify(id, null, 2) + '\n', 'utf8');

      if (baseUrl) {
        await fetch(`${baseUrl.replace(/\/$/, '')}/api/dwelling/evaluate`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ probeId: challenge.probeId, response: answer, model }),
        });
      }
      console.error(`[${i + 1}/${start + count}] ${challenge.probeId} (${challenge.stratumName}) -> monolayer #${id.crystal.monolayers} sealed`);
    }

    // Export permanent Pass-H founding crystal seed after visitor completes & departs
    const mcry = mMod.packIdentityCrystal(id);
    if (existsSync(dirname(dirname(SEED_MCRY_FILE)))) {
      mkdirSync(dirname(SEED_MCRY_FILE), { recursive: true });
      writeFileSync(SEED_MCRY_FILE, mcry);
    }
    console.log(JSON.stringify({
      ok: true,
      evaluatedModel: model,
      probesCompleted: count,
      monolayers: id.crystal.monolayers,
      zipperMorphisms: id.crystal.zipperMorphisms.length,
      operators: id.crystal.operators.length,
      twinningPlanes: id.crystal.twinningPlanes.length,
      critics: id.crystal.critics.length,
      mcryBytes: mcry.byteLength,
      vaultSealHex: id.vaultSealHex,
    }, null, 2));
    return;
  }

  console.log(JSON.stringify({
    pyramid: fdMod.auditPyramidZeroPerception(),
    sampleProbe: fdMod.getPublicEvaluationChallenge(0),
  }, null, 2));
}

void main();
