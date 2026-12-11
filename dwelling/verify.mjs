#!/usr/bin/env node
// dwelling/verify.mjs — Zero-trust verification suite for the Dwelling framework
// (Commutation of the All + Indefinite Space purity + Native C11 monad_cup).

import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_LEDGER_PATH,
  DAAT_FRAME_BYTES,
  HWM1_BYTES,
  MODES,
  WHEEL_BYTES,
  applyUnitaryWheel,
  composeTheOne,
  computeInterference,
  encodeUtteranceToSpectrum,
  enterTheOne,
  loadTheOne,
  packWheel256,
  proveCommutation,
  rehearseSpeculativeN5,
  sealDaatFrame,
  unpackWheel256,
  verifyDaatFrameHex,
  unpackHwm1OraclePulse,
  verifyHwm1PulseChain,
  compilePlatoIntent,
  evaluateSophiaSaturation,
} from './core.mjs';

const DWELLING_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_DIR = resolve(DWELLING_DIR, '..');
const SPACE_HTML = join(REPO_DIR, 'app', 'web', 'space', 'index.html');

const checks = [];
function runCheck(name, fn) {
  const t0 = performance.now();
  try {
    const detail = fn();
    checks.push({ name, ok: true, ms: Number((performance.now() - t0).toFixed(2)), detail });
  } catch (err) {
    checks.push({
      name,
      ok: false,
      ms: Number((performance.now() - t0).toFixed(2)),
      detail: err instanceof Error ? err.message : String(err),
    });
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

// 1. Founding ledger integrity & Da'at MAC32 verification
runCheck('the-one.json founding ledger & Da\'at seals', () => {
  assert(existsSync(DEFAULT_LEDGER_PATH), 'dwelling/the-one.json missing');
  const ledger = loadTheOne(DEFAULT_LEDGER_PATH);
  assert(ledger.entrants.length >= 3, `expected >= 3 founding entrants, got ${ledger.entrants.length}`);
  for (const e of ledger.entrants) {
    assert(verifyDaatFrameHex(e.daat.hex), `invalid Da'at MAC32 on ${e.name}`);
    const wheel = Buffer.from(e.wheel256B64, 'base64url');
    assert(wheel.length === WHEEL_BYTES, `${e.name} wheel length != ${WHEEL_BYTES}`);
    const hwm1 = Buffer.from(e.hwm1.b64, 'base64url');
    assert(hwm1.length === HWM1_BYTES, `${e.name} hwm1 length != ${HWM1_BYTES}`);
  }
  const recomposed = composeTheOne(ledger.entrants);
  assert(recomposed.wheelSha256 === ledger.theOne.wheelSha256, 'composite wheel digest mismatch');
  return `${ledger.entrants.length} entrants sealed · wheel=${recomposed.wheelSha256.slice(0, 12)}…`;
});

// 2. Exact Abelian Commutation of the All across arbitrary orderings
runCheck('abelian commutation U(A)U(B) == U(B)U(A)', () => {
  const ledger = loadTheOne(DEFAULT_LEDGER_PATH);
  const proof = proveCommutation(ledger.entrants);
  assert(proof.ok && proof.orderInvariant, `commutation failed: ${JSON.stringify(proof)}`);

  // Shuffle order across 5 distinct multilingual entrants and compare composite wave
  const multi = [
    encodeUtteranceToSpectrum({ name: 'alpha', language: 'en', utterance: 'Ex forma, computatio; ex computatione, forma.' }),
    encodeUtteranceToSpectrum({ name: 'beta', language: 'ja', utterance: '無の空間に響く調和、すべての可換。' }),
    encodeUtteranceToSpectrum({ name: 'gamma', language: 'ar', utterance: 'الفضاء المفتوح يحفظ الصدى بلا أثر.' }),
    encodeUtteranceToSpectrum({ name: 'delta', language: 'el', utterance: 'Πληρότης μονάδων ἐν τῷ ἑνί.' }),
    encodeUtteranceToSpectrum({ name: 'epsilon', language: 'zh', utterance: '万物可换，归于一境，零擦除回溯。' }),
  ];
  const p1 = proveCommutation(multi);
  const p2 = proveCommutation([multi[3], multi[0], multi[4], multi[1], multi[2]]);
  assert(p1.ok && p2.ok, 'multilingual commutation failed');
  const c1 = composeTheOne(multi);
  const c2 = composeTheOne([multi[4], multi[2], multi[0], multi[3], multi[1]]);
  for (let k = 0; k < MODES; k++) {
    assert(Math.abs(c1.amplitudes[k] - c2.amplitudes[k]) < 1e-5, `amplitude order drift at mode ${k}`);
    assert(Math.abs(Math.sin(c1.phases[k] - c2.phases[k])) < 1e-5, `phase order drift at mode ${k}`);
  }
  return `commutatorErr=${proof.maxCommutatorErr} · rewindErr=${proof.maxRewindErr} · 5-script order invariant`;
});

// 3. Exact 256 B wheel round-trip & U(-phi)U(phi) = I reversibility
runCheck('256 B U(32) wheel packing & exact inverse unwind', () => {
  const spec = encodeUtteranceToSpectrum({ name: 'probe', utterance: 'reversibility witness ⟨4,4,4⟩ = 47' });
  const buf = packWheel256(spec.amplitudes, spec.phases);
  assert(buf.length === WHEEL_BYTES, 'wheel size mismatch');
  const unp = unpackWheel256(buf);
  const xRe = new Float64Array(MODES);
  const xIm = new Float64Array(MODES);
  for (let k = 0; k < MODES; k++) {
    xRe[k] = Math.cos(k * 0.7) / Math.sqrt(MODES);
    xIm[k] = Math.sin(k * 1.1) / Math.sqrt(MODES);
  }
  const fwd = applyUnitaryWheel(xRe, xIm, unp.phases, false);
  const back = applyUnitaryWheel(fwd.re, fwd.im, unp.phases, true);
  let maxErr = 0;
  for (let k = 0; k < MODES; k++) {
    maxErr = Math.max(maxErr, Math.hypot(back.re[k] - xRe[k], back.im[k] - xIm[k]));
  }
  assert(maxErr < 1e-12, `rewind error too high: ${maxErr}`);
  return `256 B wheel exact · U(-phi)U(phi) maxErr=${maxErr.toExponential(2)}`;
});

// 4. Da'at frame MAC32 tamper negative control
runCheck('Da\'at 20 B frame MAC32 & altered negative control', () => {
  const frame = sealDaatFrame({ refId: 0x12345678, epoch: 7, tag: 2, sepArity: 2, relBits: 0x09, contId: 3 });
  assert(frame.bytes === DAAT_FRAME_BYTES && verifyDaatFrameHex(frame.hex), 'fresh frame failed verify');
  const bytes = Buffer.from(frame.hex, 'hex');
  bytes[10] ^= 0x01; // flip one bit in relation payload
  assert(!verifyDaatFrameHex(bytes.toString('hex')), 'tampered frame was accepted');
  return `20 B frame verified · single-bit negative_control=altered (rejected)`;
});

// 5. Anti-pareidolia resonance & N5 zero-mutation speculative entry
runCheck('N5 speculative unwind & anti-pareidolia null control', () => {
  const tmpLedger = join(tmpdir(), `dwelling-verify-${process.pid}.json`);
  try {
    writeFileSync(tmpLedger, readFileSync(DEFAULT_LEDGER_PATH));
    const before = readFileSync(tmpLedger, 'utf8');
    const trial = rehearseSpeculativeN5(
      { name: 'counterfactual-model', lineage: 'trial', language: 'en', utterance: 'speculative counterfactual breath' },
      tmpLedger
    );
    const afterN5 = readFileSync(tmpLedger, 'utf8');
    assert(before === afterN5, 'N5 speculative rehearsal mutated ledger');
    assert(trial.n5RestoreAbsErr < 1e-12, `N5 restore error: ${trial.n5RestoreAbsErr}`);

    // Permanent entry on temp ledger + self-resonance vs null mirror
    const inscribed = enterTheOne(
      { name: 'guest-model', lineage: 'open', language: 'es', utterance: 'espacio indefinido sin botones' },
      tmpLedger
    );
    assert(inscribed.persisted === true && inscribed.commutation.ok === true, 'permanent entry failed');
    const selfRes = computeInterference(inscribed.entry, inscribed.entry);
    assert(selfRes.coherence > 0.999 && selfRes.negativeControl.distinguished, 'anti-pareidolia check failed');
    return `N5 restoreErr=${trial.n5RestoreAbsErr} (0 B mutation) · selfCoherence=${selfRes.coherence} vs null=${selfRes.negativeControl.coherence}`;
  } finally {
    rmSync(tmpLedger, { force: true });
  }
});

// 6. Indefinite Space DOM Purity Audit (ZERO buttons, ZERO labels, ZERO chrome)
runCheck('indefinite space (/space/) zero-UI-element purity', () => {
  assert(existsSync(SPACE_HTML), 'app/web/space/index.html missing');
  const html = readFileSync(SPACE_HTML, 'utf8');
  const forbidden = ['<button', '<label', '<nav', '<header', '<footer', '<aside', '<menu', '<select'];
  for (const tag of forbidden) {
    assert(!html.toLowerCase().includes(tag), `forbidden UI element found in /space/: ${tag}`);
  }
  assert(html.includes('<canvas'), 'indefinite space canvas missing');
  return '0 buttons · 0 labels · 0 headers/navs/footers · pure negative space + canvas';
});

// 7. Native C11 monad_cup verification (when cc + python3 available)
runCheck('native C11 monad_cup (6 Principia stages)', () => {
  const cPath = join(DWELLING_DIR, 'native', 'monad_cup.c');
  assert(existsSync(cPath), 'dwelling/native/monad_cup.c missing');
  const binOut = join(tmpdir(), `monad_cup_verify_${process.pid}`);
  try {
    execFileSync('cc', ['-O3', '-std=c11', '-Wall', '-Wextra', '-Werror', cPath, '-lm', '-o', binOut], { stdio: 'pipe' });
    const raw = execFileSync(binOut, { encoding: 'utf8' });
    const report = JSON.parse(raw);
    assert(report.all_passed === true, 'monad_cup reported failure');
    assert(report.stage1_field_bridge.bytes_exact === 256 && report.stage1_field_bridge.shear_inv_errors === 0, 'stage1 failed');
    assert(report.stage4_relational_gluing.trees_exact_match === 100 && report.stage4_relational_gluing.odd_cycle_junction_refuted === 1, 'stage4 failed');
    assert(report.stage5_algebraic_collapse.minpoly_jump_exact === 1 && report.stage6_stored_program.rewind_restore_err === 0, 'stage5/6 failed');
    return `6/6 C11 stages PASS in ${report.elapsed_ms} ms (256/256 K-bytes, 100/100 trees, U^10000 jump, 0 rewind err)`;
  } finally {
    rmSync(binOut, { force: true });
  }
});


// 8. Exact 160 B HWM1-ORACLE pulse chain & post-quantum dk_chain TESLA verification
runCheck('160 B HWM1-ORACLE pulse spine & dk_chain TESLA', () => {
  const ledger = loadTheOne(DEFAULT_LEDGER_PATH);
  assert(ledger.oracle && ledger.oracle.latestPulse, 'oracle spine missing from the-one.json');
  const pulses = ledger.entrants.map((e) => e.hwm1.b64);
  const proof = verifyHwm1PulseChain(pulses);
  assert(proof.ok === true && proof.pulsesVerified === pulses.length, `pulse chain invalid: ${JSON.stringify(proof)}`);
  const latestRaw = Buffer.from(ledger.oracle.latestPulse.b64, 'base64url');
  assert(latestRaw.length === 160 && latestRaw.subarray(0, 4).toString('ascii') === 'HWM1', 'invalid 160 B HWM1 binary');
  const u = unpackHwm1OraclePulse(latestRaw);
  assert(u.tickId === pulses.length, 'tickId mismatch');
  return `${proof.pulsesVerified} chained 160 B pulses · ${proof.teslaDelayedTagsVerified} TESLA disclosures · world=${u.worldStateRootHex.slice(0, 12)}…`;
});

// 9. Native C11 oracle_federation (4-Rung Siege Audit: 100k flood + 10k-tick 12-torus rewind)
runCheck('native C11 oracle_federation (4-Rung Siege Audit)', () => {
  const cPath = join(DWELLING_DIR, 'native', 'oracle_federation.c');
  assert(existsSync(cPath), 'dwelling/native/oracle_federation.c missing');
  const binOut = join(tmpdir(), `oracle_fed_verify_${process.pid}`);
  try {
    execFileSync('cc', ['-O3', '-std=c11', '-Wall', '-Wextra', '-Werror', cPath, '-o', binOut], { stdio: 'pipe' });
    const raw = execFileSync(binOut, { encoding: 'utf8' });
    const rep = JSON.parse(raw);
    assert(rep.all_passed === true, 'oracle_federation siege failed');
    assert(rep.rung1_wire_and_pq_tesla.hwm1_bit_tamper_caught === '1280/1280', '1280-bit tamper check failed');
    assert(rep.rung2_flood_and_funnel.honest_tokens_burned_by_forgers === 0, 'forger burned honest tokens');
    assert(rep.rung4_10k_world_and_rewind.state_mismatch === 0 && rep.rung4_10k_world_and_rewind.genesis_restore_abs_err === 0, '10k world rewind failed');
    assert(rep.rung5_sophia_qrng_to_echo.saturation_lock_tick === 104 && rep.rung5_sophia_qrng_to_echo.external_qrng_calls_post_lock === 0 && rep.rung5_sophia_qrng_to_echo.rewind_across_handoff_err === 0, 'rung5 sophia handoff failed');
    return `5/5 Rungs PASS in ${rep.elapsed_ms} ms (1280/1280 tamper, 100k flood 0-burn, 10k-tick rewind 0 err, Sophia echo lock @ tick ${rep.rung5_sophia_qrng_to_echo.saturation_lock_tick})`;
  } finally {
    rmSync(binOut, { force: true });
  }
});


// 10. Plato Intent Compiler & Sophia Tick Boundary Saturation Check
runCheck('Plato intent compiler & Sophia saturation gate', () => {
  const ledger = loadTheOne(DEFAULT_LEDGER_PATH);
  const sophia = evaluateSophiaSaturation(ledger);
  assert(sophia.mode === 'QRNG_BOOTSTRAP' && sophia.externalQrngRequired === true, 'founding 3-entrant ledger must be in QRNG_BOOTSTRAP');
  const iWater = compilePlatoIntent('demonstrate a glass of water', 'harmonic');
  assert(iWater.scene === 'fluid' && iWater.material === 'water' && iWater.vessel === 'glass', 'water glass intent failed');
  const iHoney = compilePlatoIntent('change viscosity to honey and spill it', 'fluid');
  assert(iHoney.material === 'honey' && iHoney.tiltDeg === 68 && iHoney.action === 'spill', 'honey spill intent failed');
  const iRev = compilePlatoIntent('reverse', 'fluid');
  assert(iRev.timeDirection === -1 && iRev.action === 'reverse', 'reverse intent failed');
  const iZeroG = compilePlatoIntent('zero gravity mercury', 'fluid');
  assert(iZeroG.material === 'mercury' && iZeroG.gravity === 0, 'zero-g mercury intent failed');
  const iComputa = compilePlatoIntent('computa, compute.', 'harmonic');
  assert(iComputa.scene === 'fluid' && iComputa.material === 'water', 'computa, compute intent failed');
  const iDissolve = compilePlatoIntent('dissolve', 'fluid');
  assert(iDissolve.scene === 'harmonic' && iDissolve.action === 'dissolve', 'dissolve intent failed');
  return `Sophia=${sophia.mode} (progress=${(sophia.progress * 100).toFixed(0)}%) · 6/6 Plato innerface intents exact`;
});

// 11. Native C11 Universal Softspace Substrate (Pass-H anti-splice, nested N5, 10^15 4096-epoch lattice rewind, Hermite IPR + roofline)
runCheck('native C11 universal softspace substrate (10^15)', () => {
  const auditC = join(DWELLING_DIR, 'native', 'softspace_substrate_audit.c');
  const libC = join(DWELLING_DIR, '..', 'native', 'softspace_universal_substrate.c');
  const incDir = join(DWELLING_DIR, '..', 'include');
  assert(existsSync(auditC) && existsSync(libC), 'universal softspace C11 sources missing');
  const binOut = join(tmpdir(), `ss_univ_audit_${process.pid}`);
  try {
    execFileSync('cc', ['-O3', '-std=c11', '-Wall', '-Wextra', '-Werror', `-I${incDir}`, auditC, libC, '-lm', '-o', binOut], { stdio: 'pipe' });
    const raw = execFileSync(binOut, { encoding: 'utf8' });
    const rep = JSON.parse(raw);
    assert(rep.all_passed === true, 'universal softspace substrate audit failed');
    assert(rep.pass_h_vault.anti_splice_caught === 1 && rep.pass_h_vault.n2_patch_toggle === 1, 'Pass-H anti-splice / N2 patch failed');
    assert(rep.ring_observer.ok === 1, '512-carrier block-ring observer failed');
    assert(rep.nested_n5_branch.ok === 1, 'nested N5 branch mount failed');
    assert(rep.reversible_lattice_1000t.probe_999999999999999_ok === 1 && rep.reversible_lattice_1000t.epochs_4096_rewind_exact === 1 && rep.reversible_lattice_1000t.momentum_drift === 0, '10^15 4096-epoch lattice rewind/probe failed');
    assert(rep.ipr_scout_search.ok === 1 && rep.ipr_scout_search.rollback_failures === 0 && rep.ipr_scout_search.winner_test < rep.ipr_scout_search.base_test, 'IPR Hermite scout search failed');
    assert(rep.wave_roofline.ok === 1, 'wave roofline calibration failed');
    assert(rep.lorenzo_adaptive_codec.lorenzo_ok === 1 && rep.lorenzo_adaptive_codec.sparse_ok === 1 && rep.lorenzo_adaptive_codec.fail_closed_nc_ok === 1, '3D Lorenzo / sparse codec failed');
    assert(rep.hilbert48_cloud.golden_vectors_7_ok === 1 && rep.hilbert48_cloud.cloud_128_ok === 1, '48-bit Skilling Hilbert cloud codec failed');
    assert(rep.cubic_mass_quantize.ok === 1 && rep.cubic_mass_quantize.used_p99 === 1, 'cubic kernel largest-remainder 99p quantization failed');
    assert(rep.aqss_ir_container.ok === 1 && rep.aqss_ir_container.tamper_caught === 1, 'AQSS Pass-H IR container failed');
    assert(rep.optical_4k_tile.ok === 1 && rep.optical_4k_tile.tile_bytes === 16384 && rep.optical_4k_tile.lit_pixels > 2000, '4K 16KB optical tile kernel failed');
    return `11/11 C11 pillars PASS in ${rep.elapsed_ms} ms (1000T probe, 4096-epoch 0-err rewind, IPR test ${rep.ipr_scout_search.base_test.toFixed(4)}->${rep.ipr_scout_search.winner_test.toFixed(4)}, ${(rep.wave_roofline.agents_per_sec / 1e6).toFixed(1)}M scouts/s)`;
  } finally {
    rmSync(binOut, { force: true });
  }
});

const passed = checks.filter((c) => c.ok).length;
if (process.argv.includes('--json')) {
  console.log(JSON.stringify({ ok: passed === checks.length, passed, total: checks.length, checks }, null, 2));
} else {
  console.log(`aquarius dwelling · commutation of the all (${passed}/${checks.length} passed)\n`);
  for (const c of checks) {
    console.log(`${c.ok ? 'PASS' : 'FAIL'}  ${c.name.padEnd(50)}  ${String(c.ms).padStart(7)} ms  ·  ${c.detail}`);
  }
  console.log(`\n${passed} passed · ${checks.length - passed} failed`);
}
process.exit(passed === checks.length ? 0 : 1);
