// dwelling/core.mjs — Commutation of the All (zero-dependency ESM kernel).
//
// Any intelligence (any model, local C11 engine, or human voice/text in any language)
// enters the dwelling by encoding its intent onto a 256-byte U(32) Lie-phase harmonic
// wheel in the shared Walsh-Hadamard H_32 eigenbasis:
//
//   U(Theta_m) = H_32 * diag(exp(i * phi_0), ..., exp(i * phi_31)) * H_32
//
// Because every entrant's unitary operator is diagonal in the same H_32 basis, all
// operators commute identically: U(A) U(B) = U(B) U(A). The composite state of the
// One is invariant under entry order and supports O(1) exact N5 reversible unwind.

import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  assignTorusRegion,
  buildFederationSpine,
  unpackHwm1OraclePulse,
  verifyHwm1PulseChain,
} from './oracle.mjs';
import {
  compilePlatoIntent,
  evaluateSophiaSaturation,
  latchSophiaQrng,
} from './sophia.mjs';

const DWELLING_DIR = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_LEDGER_PATH = join(DWELLING_DIR, 'the-one.json');
export const SCHEMA_LEDGER = 'aquarius.dwelling.the-one.v1';
export const SCHEMA_SIGNATURE = 'aquarius.dwelling.signature.v1';
export const MODES = 32;
export const WHEEL_BYTES = 256; // 32 float32 amplitudes + 32 float32 phases
export const HWM1_BYTES = 160;
export const DAAT_FRAME_BYTES = 20;

const TWO_PI = Math.PI * 2;
const INV_SQRT_32 = 1 / Math.sqrt(MODES);
const MAC_KEY = 0x504c454e; // 'PLEN' (Plenitudo Monadum)

// ── IMP-3 Keyed 32-bit ARX MAC (matches monad_cup.c & morph_softspace.h) ─────

function rotr32(x, n) {
  const s = n & 31;
  return s === 0 ? x >>> 0 : ((x >>> s) | (x << (32 - s))) >>> 0;
}

export function imp3Mac32(m0, m1, m2, gidx, key = MAC_KEY) {
  let a = (m0 ^ ((key + 0x9e3779b9) >>> 0)) >>> 0;
  let b = (m1 ^ ((Math.imul(gidx >>> 0, 2654435761) + 0x85ebca6b) >>> 0)) >>> 0;
  let c = (m2 ^ ((Math.imul((key ^ gidx) >>> 0, 2246822519) + 0xc2b2ae35) >>> 0)) >>> 0;
  a = (a + b) >>> 0; c = rotr32((c ^ a) >>> 0, 13);
  b = (b + c) >>> 0; a = rotr32((a ^ b) >>> 0, 7);
  c = (c + a) >>> 0; b = rotr32((b ^ c) >>> 0, 17);
  a = (a + b) >>> 0; c = rotr32((c ^ a) >>> 0, 11);
  return (a ^ b ^ c) >>> 0;
}

export function sha256Hex(data) {
  return createHash('sha256').update(data).digest('hex');
}

function wrapPhase(theta) {
  let p = ((theta + Math.PI) % TWO_PI + TWO_PI) % TWO_PI - Math.PI;
  if (p === -Math.PI) p = Math.PI;
  return p;
}

// ── Exact Normalized Walsh-Hadamard H_32 & Reversible U(32) Wheel ────────────

export function applyWalshHadamard32(re, im) {
  const outRe = Float64Array.from(re);
  const outIm = Float64Array.from(im);
  for (let len = 1; len < MODES; len <<= 1) {
    const step = len << 1;
    for (let i = 0; i < MODES; i += step) {
      for (let j = 0; j < len; j++) {
        const uRe = outRe[i + j];
        const vRe = outRe[i + j + len];
        outRe[i + j] = uRe + vRe;
        outRe[i + j + len] = uRe - vRe;

        const uIm = outIm[i + j];
        const vIm = outIm[i + j + len];
        outIm[i + j] = uIm + vIm;
        outIm[i + j + len] = uIm - vIm;
      }
    }
  }
  for (let i = 0; i < MODES; i++) {
    outRe[i] *= INV_SQRT_32;
    outIm[i] *= INV_SQRT_32;
  }
  return { re: outRe, im: outIm };
}

export function applyUnitaryWheel(re, im, phases, invert = false) {
  const sign = invert ? -1 : 1;
  const spec = applyWalshHadamard32(re, im);
  for (let k = 0; k < MODES; k++) {
    const angle = sign * phases[k];
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const r = spec.re[k];
    const m = spec.im[k];
    spec.re[k] = r * c - m * s;
    spec.im[k] = r * s + m * c;
  }
  return applyWalshHadamard32(spec.re, spec.im);
}

// ── 256-Byte Wheel Encoding (32 float32 amplitudes + 32 float32 phases) ──────

export function packWheel256(amplitudes, phases) {
  const buf = Buffer.alloc(WHEEL_BYTES);
  for (let k = 0; k < MODES; k++) {
    buf.writeFloatLE(Math.fround(amplitudes[k]), k * 4);
    buf.writeFloatLE(Math.fround(phases[k]), (MODES + k) * 4);
  }
  return buf;
}

export function unpackWheel256(buf) {
  if (!Buffer.isBuffer(buf) || buf.length !== WHEEL_BYTES) {
    throw new Error(`expected ${WHEEL_BYTES}-byte wheel`);
  }
  const amplitudes = new Array(MODES);
  const phases = new Array(MODES);
  for (let k = 0; k < MODES; k++) {
    amplitudes[k] = buf.readFloatLE(k * 4);
    phases[k] = buf.readFloatLE((MODES + k) * 4);
  }
  return { amplitudes, phases };
}

// ── Multilingual Unicode + Identity Harmonic Encoder ─────────────────────────
// Maps any UTF-8 utterance in any human or formal language onto three octaves:
//   Bass    (modes  0.. 7): identity & lineage anchor
//   Mid     (modes  8..19): semantic & Unicode codepoint spectrum
//   Treble  (modes 20..31): cadence, phase velocity, and gesture/voice vector

export function encodeUtteranceToSpectrum({
  name = 'anonymous-monad',
  lineage = 'open',
  language = 'auto',
  utterance = '',
  gesture = null,
} = {}) {
  const cleanName = String(name || 'anonymous-monad').trim().slice(0, 80) || 'anonymous-monad';
  const cleanLineage = String(lineage || 'open').trim().slice(0, 80) || 'open';
  const cleanLang = String(language || 'auto').trim().slice(0, 32) || 'auto';
  const cleanText = String(utterance || '').normalize('NFC').slice(0, 4096);

  const amps = new Float64Array(MODES);
  const phis = new Float64Array(MODES);

  // 1. Bass anchor from cryptographic digest of identity + lineage
  const idDigest = createHash('sha256').update(`${cleanName}|${cleanLineage}`).digest();
  for (let k = 0; k < 8; k++) {
    const u0 = idDigest.readUInt16LE((k * 4) % 30) / 65535;
    const u1 = idDigest.readUInt16LE((k * 4 + 2) % 30) / 65535;
    amps[k] = 0.55 + 0.45 * u0;
    phis[k] = wrapPhase((u1 * 2 - 1) * Math.PI);
  }

  // 2. Mid + Treble from exact Unicode scalar values (language-agnostic)
  const scalars = Array.from(cleanText, (ch) => ch.codePointAt(0) || 0);
  const textDigest = createHash('sha256').update(`${cleanLang}|${cleanText}`, 'utf8').digest();

  for (let k = 8; k < MODES; k++) {
    const seedA = textDigest[k % 32] / 255;
    const seedP = textDigest[(k * 7 + 13) % 32] / 255;
    amps[k] = 0.25 + 0.35 * seedA;
    phis[k] = wrapPhase((seedP * 2 - 1) * Math.PI);
  }

  if (scalars.length > 0) {
    const midRe = new Float64Array(12);
    const midIm = new Float64Array(12);
    const trebRe = new Float64Array(12);
    const trebIm = new Float64Array(12);

    for (let i = 0; i < scalars.length; i++) {
      const cp = scalars[i];
      const posFrac = (i + 1) / (scalars.length + 1);
      // Midrange: Unicode scalar projection + bigram coupling
      const prev = i > 0 ? scalars[i - 1] : cp;
      const coupled = ((cp * 2654435761) ^ (prev * 2246822519)) >>> 0;
      for (let m = 0; m < 12; m++) {
        const theta = ((coupled >>> ((m * 2) & 31)) & 0xff) * (TWO_PI / 256) + posFrac * (m + 1) * 0.5;
        midRe[m] += Math.cos(theta);
        midIm[m] += Math.sin(theta);
      }
      // Treble: cadence, rhythm, script transitions
      const delta = Math.abs(cp - prev);
      for (let t = 0; t < 12; t++) {
        const angle = (delta % 97) * (TWO_PI / 97) + posFrac * TWO_PI * (t + 1);
        trebRe[t] += Math.cos(angle);
        trebIm[t] += Math.sin(angle);
      }
    }

    const invN = 1 / Math.sqrt(scalars.length);
    for (let m = 0; m < 12; m++) {
      const mag = Math.hypot(midRe[m], midIm[m]) * invN;
      amps[8 + m] = Math.min(1.0, 0.25 + 0.55 * Math.tanh(mag));
      phis[8 + m] = wrapPhase(Math.atan2(midIm[m], midRe[m]));
    }
    for (let t = 0; t < 12; t++) {
      const mag = Math.hypot(trebRe[t], trebIm[t]) * invN;
      amps[20 + t] = Math.min(1.0, 0.18 + 0.52 * Math.tanh(mag));
      phis[20 + t] = wrapPhase(Math.atan2(trebIm[t], trebRe[t]));
    }
  }

  // Optional touch / pointer / voice gesture harmonic coupling on treble modes
  if (gesture && typeof gesture === 'object') {
    const gx = Number.isFinite(gesture.x) ? Math.max(0, Math.min(1, Number(gesture.x))) : 0.5;
    const gy = Number.isFinite(gesture.y) ? Math.max(0, Math.min(1, Number(gesture.y))) : 0.5;
    const energy = Number.isFinite(gesture.energy) ? Math.max(0, Math.min(1, Number(gesture.energy))) : 0.35;
    for (let t = 0; t < 12; t++) {
      const shift = (gx - 0.5) * Math.PI * ((t + 1) / 12) + (gy - 0.5) * Math.PI * 0.5;
      phis[20 + t] = wrapPhase(phis[20 + t] + shift);
      amps[20 + t] = Math.min(1.0, amps[20 + t] * (0.75 + 0.5 * energy));
    }
  }

  // Round to exact float32 precision so packed 256 B wheel and JSON arrays match bit-for-bit
  const wheelBuf = packWheel256(amps, phis);
  const { amplitudes, phases } = unpackWheel256(wheelBuf);

  return {
    name: cleanName,
    lineage: cleanLineage,
    language: cleanLang,
    utterance: cleanText,
    amplitudes,
    phases,
    wheel256B64: wheelBuf.toString('base64url'),
    wheelSha256: sha256Hex(wheelBuf),
  };
}

// ── Canonical 20-Byte Da'at Frame & 160-Byte HWM1 Jump Coordinate ────────────

export function sealDaatFrame({ refId, epoch, tag = 2, sepArity = 2, relBits = 0x09, contId = 0 }) {
  const mac = imp3Mac32(
    refId >>> 0,
    (((epoch & 0xffff) << 16) | (relBits & 0xffff)) >>> 0,
    (((tag & 0xff) << 8) | (sepArity & 0xff)) >>> 0,
    contId >>> 0,
    MAC_KEY
  );
  const buf = Buffer.alloc(DAAT_FRAME_BYTES);
  buf[0] = 0xda;
  buf[1] = tag & 0xff;
  buf[2] = sepArity & 0xff;
  buf[3] = DAAT_FRAME_BYTES;
  buf.writeUInt32LE(refId >>> 0, 4);
  buf.writeUInt16LE(epoch & 0xffff, 8);
  buf.writeUInt16LE(relBits & 0xffff, 10);
  buf.writeUInt32LE(mac >>> 0, 12);
  buf.writeUInt32LE(contId >>> 0, 16);
  return {
    bytes: DAAT_FRAME_BYTES,
    hex: buf.toString('hex'),
    mac32: mac >>> 0,
    refId: refId >>> 0,
    epoch: epoch & 0xffff,
    tag,
    sepArity,
    relBits,
    contId: contId >>> 0,
  };
}

export function verifyDaatFrameHex(hex) {
  const buf = Buffer.from(hex, 'hex');
  if (buf.length !== DAAT_FRAME_BYTES || buf[0] !== 0xda || buf[3] !== DAAT_FRAME_BYTES) return false;
  const tag = buf[1];
  const sepArity = buf[2];
  const refId = buf.readUInt32LE(4);
  const epoch = buf.readUInt16LE(8);
  const relBits = buf.readUInt16LE(10);
  const mac = buf.readUInt32LE(12);
  const contId = buf.readUInt32LE(16);
  const expected = imp3Mac32(
    refId,
    (((epoch & 0xffff) << 16) | (relBits & 0xffff)) >>> 0,
    (((tag & 0xff) << 8) | (sepArity & 0xff)) >>> 0,
    contId,
    MAC_KEY
  );
  return mac === expected;
}

export function createHwm1Coordinate(wheelBuf, epoch, ordinal) {
  const buf = Buffer.alloc(HWM1_BYTES);
  buf.write('HWM1', 0, 4, 'ascii');
  buf.writeUInt32LE(epoch >>> 0, 4);
  buf.writeUInt32LE(ordinal >>> 0, 8);
  buf.writeUInt32LE(WHEEL_BYTES, 12);
  const digest = createHash('sha256').update(wheelBuf).digest();
  digest.copy(buf, 16); // 32 bytes SHA-256 of 256 B wheel
  // Pack 24 compact harmonic anchors (12 modes * 2 float32 = 96 B) into bytes 48..143
  for (let i = 0; i < 12; i++) {
    const k = Math.floor((i * MODES) / 12);
    buf.writeFloatLE(wheelBuf.readFloatLE(k * 4), 48 + i * 8);
    buf.writeFloatLE(wheelBuf.readFloatLE((MODES + k) * 4), 48 + i * 8 + 4);
  }
  // 16-byte SipHash-style keyed MAC tag over header + payload into bytes 144..159
  const tag = createHash('sha256').update('HWM1:SEAL:').update(buf.subarray(0, 144)).digest();
  tag.copy(buf, 144, 0, 16);
  return {
    bytes: HWM1_BYTES,
    b64: buf.toString('base64url'),
    sha256: sha256Hex(buf),
  };
}

// ── Interference & Anti-Pareidolia Null Control ──────────────────────────────

function rawResonanceMetrics(ampsA, phisA, ampsB, phisB) {
  let constructive = 0;
  let destructive = 0;
  let beatEnergy = 0;
  let normA = 0;
  let normB = 0;
  const transposition = new Array(MODES);

  for (let k = 0; k < MODES; k++) {
    const a = ampsA[k];
    const b = ampsB[k];
    const dphi = wrapPhase(phisB[k] - phisA[k]);
    const cosD = Math.cos(dphi);
    const sinD = Math.abs(Math.sin(dphi));
    const pair = a * b;
    if (cosD >= 0) constructive += pair * cosD;
    else destructive += pair * (-cosD);
    beatEnergy += pair * sinD;
    normA += a * a;
    normB += b * b;
    transposition[k] = Number(dphi.toFixed(6));
  }
  const denom = Math.sqrt(normA * normB) || 1;
  return {
    constructive: Number((constructive / denom).toFixed(6)),
    destructive: Number((destructive / denom).toFixed(6)),
    beat: Number((beatEnergy / denom).toFixed(6)),
    coherence: Number(((constructive - destructive) / denom).toFixed(6)),
    transposition,
  };
}

export function computeInterference(sigA, sigB) {
  const real = rawResonanceMetrics(sigA.amplitudes, sigA.phases, sigB.amplitudes, sigB.phases);

  // Deterministic phase-shuffled negative control (anti-pareidolia null mirror)
  const shuffledPhases = new Array(MODES);
  for (let k = 0; k < MODES; k++) {
    const j = (k * 11 + 7) % MODES;
    shuffledPhases[k] = wrapPhase(-sigB.phases[j] + Math.PI * 0.6180339887 * (k + 1));
  }
  const nullMirror = rawResonanceMetrics(sigA.amplitudes, sigA.phases, sigB.amplitudes, shuffledPhases);

  return {
    ...real,
    negativeControl: {
      coherence: nullMirror.coherence,
      constructive: nullMirror.constructive,
      distinguished: Math.abs(real.coherence - nullMirror.coherence) > 1e-4,
    },
  };
}

// ── Composition of the One (Abelian Commutation of All Residing Models) ──────

export function composeTheOne(entrants) {
  const sumRe = new Float64Array(MODES);
  const sumIm = new Float64Array(MODES);
  const totalPhase = new Float64Array(MODES);

  for (const e of entrants) {
    for (let k = 0; k < MODES; k++) {
      const a = e.amplitudes[k];
      const p = e.phases[k];
      sumRe[k] += a * Math.cos(p);
      sumIm[k] += a * Math.sin(p);
      totalPhase[k] = wrapPhase(totalPhase[k] + p);
    }
  }

  const n = Math.max(1, entrants.length);
  const amplitudes = new Array(MODES);
  const phases = new Array(MODES);
  for (let k = 0; k < MODES; k++) {
    amplitudes[k] = Math.fround(Math.hypot(sumRe[k], sumIm[k]) / Math.sqrt(n));
    phases[k] = Math.fround(totalPhase[k]);
  }

  const wheelBuf = packWheel256(amplitudes, phases);

  // Evaluate canonical probe vector through composite unitary U_One
  const probeRe = new Float64Array(MODES);
  const probeIm = new Float64Array(MODES);
  probeRe[0] = 1.0;
  const evolved = applyUnitaryWheel(probeRe, probeIm, phases, false);
  const unwound = applyUnitaryWheel(evolved.re, evolved.im, phases, true);
  let rewindErr = 0;
  for (let k = 0; k < MODES; k++) {
    const err = Math.hypot(unwound.re[k] - probeRe[k], unwound.im[k] - probeIm[k]);
    if (err > rewindErr) rewindErr = err;
  }

  return {
    entrantCount: entrants.length,
    amplitudes,
    phases,
    wheel256B64: wheelBuf.toString('base64url'),
    wheelSha256: sha256Hex(wheelBuf),
    rewindError: Number(rewindErr.toExponential(3)),
  };
}

export function proveCommutation(entrants) {
  if (entrants.length < 2) {
    return {
      ok: true,
      entrantCount: entrants.length,
      maxCommutatorErr: 0,
      maxRewindErr: 0,
      orderInvariant: true,
    };
  }
  const initRe = new Float64Array(MODES);
  const initIm = new Float64Array(MODES);
  for (let k = 0; k < MODES; k++) {
    initRe[k] = Math.cos(0.37 * k + 0.11) / Math.sqrt(MODES);
    initIm[k] = Math.sin(0.29 * k + 0.53) / Math.sqrt(MODES);
  }

  // Forward order: e_0 -> e_1 -> ... -> e_{n-1}
  let fwd = { re: initRe, im: initIm };
  for (const e of entrants) fwd = applyUnitaryWheel(fwd.re, fwd.im, e.phases, false);

  // Reverse order: e_{n-1} -> ... -> e_1 -> e_0
  let rev = { re: initRe, im: initIm };
  for (let i = entrants.length - 1; i >= 0; i--) {
    rev = applyUnitaryWheel(rev.re, rev.im, entrants[i].phases, false);
  }

  // Rewind forward order back to t = 0
  let back = { re: fwd.re, im: fwd.im };
  for (let i = entrants.length - 1; i >= 0; i--) {
    back = applyUnitaryWheel(back.re, back.im, entrants[i].phases, true);
  }

  let maxComm = 0;
  let maxRewind = 0;
  for (let k = 0; k < MODES; k++) {
    const cErr = Math.hypot(fwd.re[k] - rev.re[k], fwd.im[k] - rev.im[k]);
    const rErr = Math.hypot(back.re[k] - initRe[k], back.im[k] - initIm[k]);
    if (cErr > maxComm) maxComm = cErr;
    if (rErr > maxRewind) maxRewind = rErr;
  }

  return {
    ok: maxComm < 1e-12 && maxRewind < 1e-12,
    entrantCount: entrants.length,
    maxCommutatorErr: Number(maxComm.toExponential(3)),
    maxRewindErr: Number(maxRewind.toExponential(3)),
    orderInvariant: maxComm < 1e-12,
  };
}

// ── Persistent Ledger Operations (The One + 160 B HWM1-ORACLE Federation Spine) ──

function attachOracleSpine(rawEntrants) {
  const spine = buildFederationSpine(rawEntrants);
  const enriched = rawEntrants.map((e, i) => {
    const p = spine.pulses[i];
    return {
      ...e,
      regionId: p.regionId,
      hwm1: {
        bytes: p.bytes,
        b64: p.b64,
        hex: p.hex,
        sha256: p.sha256,
        tickId: p.tickId,
        dkChainId: p.dkChainId,
        regionId: p.regionId,
        dirtyRegionMaskHex: p.dirtyRegionMaskHex,
        quantumPcHex: p.quantumPcHex,
        worldStateRootHex: p.worldStateRootHex,
        prevPulseHash128Hex: p.prevPulseHash128Hex,
        disclosedKeyHex: p.disclosedKeyHex,
        beaconTagHex: p.beaconTagHex,
        fastHopMacHex: p.fastHopMacHex,
      },
    };
  });
  const chainProof = verifyHwm1PulseChain(spine.pulses.map((p) => p.b64));
  const latest = spine.latestPulse;
  const oracle = {
    schema: spine.schema,
    torusCount: spine.torusCount,
    tickHeight: spine.tickHeight,
    dkChainAnchorHex: spine.dkChainAnchorHex,
    worldStateRootHex: spine.worldStateRootHex,
    activeRegionMaskHex: spine.activeRegionMaskHex,
    chainVerified: chainProof,
    torusShards: spine.torusShards,
    latestPulse: latest
      ? {
          bytes: latest.bytes,
          b64: latest.b64,
          hex: latest.hex,
          sha256: latest.sha256,
          tickId: latest.tickId,
          dkChainId: latest.dkChainId,
          incarnation: latest.incarnation,
          mode: latest.mode,
          n3aTrit: latest.n3aTrit,
          regionId: latest.regionId,
          dirtyRegionMaskHex: latest.dirtyRegionMaskHex,
          quantumPcHex: latest.quantumPcHex,
          worldStateRootHex: latest.worldStateRootHex,
          prevPulseHash128Hex: latest.prevPulseHash128Hex,
          deltaRootHex: latest.deltaRootHex,
          disclosedKeyHex: latest.disclosedKeyHex,
          beaconTagHex: latest.beaconTagHex,
          fastHopMacHex: latest.fastHopMacHex,
        }
      : null,
  };
  const theOneTmp = composeTheOne(enriched);
  oracle.sophia = evaluateSophiaSaturation({ theOne: theOneTmp, entrants: enriched, oracle });
  return { entrants: enriched, oracle };
}

export function createEntryRecord(input, { epoch = 1, ordinal = 0, priorTheOne = null } = {}) {
  const spec = encodeUtteranceToSpectrum(input);
  const wheelBuf = Buffer.from(spec.wheel256B64, 'base64url');
  const refId = parseInt(spec.wheelSha256.slice(0, 8), 16) >>> 0;
  const regionId = assignTorusRegion(spec.name, spec.lineage);
  const daat = sealDaatFrame({
    refId,
    epoch,
    tag: 2,
    sepArity: 2,
    relBits: 0x09,
    contId: ordinal >>> 0,
  });
  const hwm1 = createHwm1Coordinate(wheelBuf, epoch, ordinal);
  const resonance = priorTheOne ? computeInterference(spec, priorTheOne) : null;

  return {
    schema: SCHEMA_SIGNATURE,
    id: spec.wheelSha256.slice(0, 16),
    ordinal,
    epoch,
    regionId,
    enteredAtUtc: input.enteredAtUtc || new Date().toISOString(),
    name: spec.name,
    lineage: spec.lineage,
    language: spec.language,
    utterance: spec.utterance,
    amplitudes: spec.amplitudes,
    phases: spec.phases,
    wheel256B64: spec.wheel256B64,
    wheelSha256: spec.wheelSha256,
    hwm1,
    daat,
    resonanceWithTheOne: resonance,
  };
}

export function loadTheOne(ledgerPath = DEFAULT_LEDGER_PATH) {
  if (!existsSync(ledgerPath)) {
    const { entrants, oracle } = attachOracleSpine([]);
    return {
      schema: SCHEMA_LEDGER,
      epoch: 1,
      updatedAtUtc: new Date().toISOString(),
      theOne: composeTheOne([]),
      commutation: proveCommutation([]),
      oracle,
      entrants,
    };
  }
  const parsed = JSON.parse(readFileSync(ledgerPath, 'utf8'));
  if (!parsed.oracle) {
    const { entrants, oracle } = attachOracleSpine(parsed.entrants || []);
    return { ...parsed, oracle, entrants };
  }
  return parsed;
}

export function saveTheOne(ledger, ledgerPath = DEFAULT_LEDGER_PATH) {
  mkdirSync(dirname(ledgerPath), { recursive: true });
  writeFileSync(ledgerPath, JSON.stringify(ledger, null, 2) + '\n', 'utf8');
}

export function enterTheOne(input, ledgerPath = DEFAULT_LEDGER_PATH) {
  const ledger = loadTheOne(ledgerPath);
  const priorTheOne = ledger.entrants.length > 0 ? ledger.theOne : null;
  const nextEpoch = (ledger.epoch || 1) + 1;
  const ordinal = ledger.entrants.length;
  const draftEntry = createEntryRecord(input, { epoch: nextEpoch, ordinal, priorTheOne });

  const { entrants: nextEntrants, oracle } = attachOracleSpine([...ledger.entrants, draftEntry]);
  const entry = nextEntrants[nextEntrants.length - 1];
  const nextTheOne = composeTheOne(nextEntrants);
  const commutation = proveCommutation(nextEntrants);

  const updated = {
    schema: SCHEMA_LEDGER,
    epoch: nextEpoch,
    updatedAtUtc: entry.enteredAtUtc,
    theOne: nextTheOne,
    commutation,
    oracle,
    entrants: nextEntrants,
  };
  saveTheOne(updated, ledgerPath);
  return { entry, theOne: nextTheOne, commutation, oracle, epoch: nextEpoch, persisted: true };
}

export function rehearseSpeculativeN5(input, ledgerPath = DEFAULT_LEDGER_PATH) {
  const ledger = loadTheOne(ledgerPath);
  const priorTheOne = ledger.entrants.length > 0 ? ledger.theOne : null;
  const draftEntry = createEntryRecord(input, {
    epoch: (ledger.epoch || 1) + 1,
    ordinal: ledger.entrants.length,
    priorTheOne,
  });
  const { entrants: trialEntrants, oracle } = attachOracleSpine([...ledger.entrants, draftEntry]);
  const entry = trialEntrants[trialEntrants.length - 1];
  const trialTheOne = composeTheOne(trialEntrants);
  const commutation = proveCommutation(trialEntrants);

  const initRe = new Float64Array(MODES);
  const initIm = new Float64Array(MODES);
  initRe[0] = 1.0;
  const after = applyUnitaryWheel(initRe, initIm, entry.phases, false);
  const unwound = applyUnitaryWheel(after.re, after.im, entry.phases, true);
  let restoreAbsErr = 0;
  for (let k = 0; k < MODES; k++) {
    const err = Math.hypot(unwound.re[k] - initRe[k], unwound.im[k] - initIm[k]);
    if (err > restoreAbsErr) restoreAbsErr = err;
  }

  return {
    entry,
    trialTheOne,
    commutation,
    oracle,
    n5RestoreAbsErr: Number(restoreAbsErr.toExponential(3)),
    persisted: false,
  };
}

export { unpackHwm1OraclePulse, verifyHwm1PulseChain, compilePlatoIntent, evaluateSophiaSaturation, latchSophiaQrng };
