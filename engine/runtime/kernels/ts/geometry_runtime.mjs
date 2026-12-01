// Reusable R02 Geometric Kernel Runtime (Pass D, Pass G, Pass H, M1 Composable Gray-Stride).
// Exact FP32 (Math.fround) reference + fixture loader + machine-lane ParticleWordCodec adapters.
// Zero external dependencies; runs identically in Node.js and modern browsers.

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { evalFib200A10_464, extractFibAB } from './fib200_a10_eval.mjs';

const f32 = Math.fround;

// ============================================================================
// Exact Constants (Pass D / Pass G / Pass H / M1)
// ============================================================================
export const PASS_D_CONSTANTS = Object.freeze({
  TAU_F: f32(6.28318530717958647692),
  PI_F: f32(3.14159265358979323846),
  HALF_PI_F: f32(1.57079632679489661923),
  INV_TAU_F: f32(0.15915494309189533577),
  R_VESSEL_F: f32(1.60),
  INV_R_VESSEL2_F: f32(1.0 / (1.60 * 1.60)),
  H_VESSEL_F: f32(0.96),
  INV_H_VESSEL_F: f32(1.0 / 0.96),
  R_RING_F: f32(8.40),
  DT_TAU_F: f32((1.0 / 30.0) * 2.4),
  SWIRL_TURN_DT_F: f32(((Math.PI / 6.0) * ((1.0 / 30.0) * 2.4)) / (2.0 * Math.PI)),
  TABLE_W: 2048,
  INV_TAU_TAB_F: f32(0.15915494309189533577 * 2048.0),
});

export const PASS_GH_CONSTANTS = Object.freeze({
  A_MIN: f32(0.12),
  A_MAX: f32(0.40),
  TWO32_F: f32(4294967296.0),
  TAU_OVER_2_32_F: f32(1.46291811997656396e-09),
  TAN15_F: f32(0.26794919243112270647),
  TAN75_F: f32(3.73205080756887729353),
  INV_AUX_SCALE_F: f32(1.0 / 65536.0),
  W_HALF: 1024,
  SWIRL_U32_DT: 28633115,
});

// Single-rounding FP32 FMA using IEEE-754 float64 intermediate (exact for f32 * f32 + f32
// since 24+24=48 < 53 bits of f64 significand; handles TwoProd & FastTwoSum faithfully!).
export function fma32(a, b, c) {
  return f32(f32(a) * f32(b) + f32(c));
}

// Round-to-nearest-even matching CUDA rintf / __float2int_rn / Metal rint / WGSL round
export function rintEven(x) {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff > 0.5) return f + 1;
  if (diff < 0.5) return f;
  return (f % 2 === 0) ? f : (f + 1);
}

// IEEE-754 binary16 -> f32 decoder matching Metal half / WGSL unpack2x16float
export function f16ToF32(h) {
  const s = (h >>> 15) & 1;
  const e = (h >>> 10) & 0x1F;
  const m = h & 0x3FF;
  let val;
  if (e === 0) {
    val = m === 0 ? 0.0 : (m / 1024.0) * Math.pow(2, -14);
  } else if (e === 31) {
    val = m === 0 ? Infinity : NaN;
  } else {
    val = (1.0 + m / 1024.0) * Math.pow(2, e - 15);
  }
  return f32(s ? -val : val);
}

// ============================================================================
// Fixture Loader
// ============================================================================
function readTyped(path, TypedArrayCtor) {
  const buf = readFileSync(path);
  return new TypedArrayCtor(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
}

export function loadFixturesFromDir(fixturesDir) {
  const manifest = JSON.parse(readFileSync(join(fixturesDir, 'tables_manifest.json'), 'utf8'));
  const passD = {
    shellA: new Float32Array(manifest.pass_d.shell_a),
    shellInvA: new Float32Array(manifest.pass_d.shell_inv_a),
    shellOmTdt: new Float32Array(manifest.pass_d.shell_om_tdt),
    vesselCos: new Float32Array(manifest.pass_d.vessel_cos),
    vesselSin: new Float32Array(manifest.pass_d.vessel_sin),
    sigPsi: readTyped(join(fixturesDir, 'pass_d_sig_psi.bin'), Float32Array),
    sigLam: readTyped(join(fixturesDir, 'pass_d_sig_lam.bin'), Float32Array),
    tabThF2: readTyped(join(fixturesDir, 'pass_d_tab_th_f2.bin'), Float32Array),
    tabPsiTF2: readTyped(join(fixturesDir, 'pass_d_tab_psi_t_f2.bin'), Float32Array),
    fib200Init32: readTyped(join(fixturesDir, 'pass_d_fib200_init32.bin'), Uint32Array),
  };
  const passG = {
    tabThU32: readTyped(join(fixturesDir, 'pass_g_tab_th.bin'), Uint32Array),
    tabPsiU32: readTyped(join(fixturesDir, 'pass_g_tab_psi.bin'), Uint32Array),
    polyOm: new Float32Array(manifest.pass_g.poly_om),
    rParams: new Float32Array(manifest.pass_g.r_params),
    qScales: new Float32Array(manifest.pass_g.q_scales),
    vXring: new Float32Array(manifest.pass_g.v_xring),
    vYring: new Float32Array(manifest.pass_g.v_yring),
  };
  const passH = {
    tabThU32: readTyped(join(fixturesDir, 'pass_h_tab_th.bin'), Uint32Array),
    tabPsiU32: readTyped(join(fixturesDir, 'pass_h_tab_psi.bin'), Uint32Array),
    polyOm: new Float32Array(manifest.pass_h.poly_om),
    rParams: new Float32Array(manifest.pass_h.r_params),
    scales: new Float32Array(manifest.pass_h.scales),
    vXring: new Float32Array(manifest.pass_h.v_xring),
    vYring: new Float32Array(manifest.pass_h.v_yring),
  };
  return { passD, passG, passH, manifest };
}

// ============================================================================
// PASS D: World-Frame Particle Encode / Decode + A10 Carry-Trit + Fib200
// ============================================================================
function lookupF2Turns(tab, shellOffset, turns) {
  const u = f32(turns * 2048.0);
  const fl = Math.floor(u);
  const i0 = (fl | 0) & 2047;
  const frac = f32(u - fl);
  const base = shellOffset + (i0 << 1);
  return fma32(frac, tab[base + 1], tab[base]);
}

export function atan2FastPos(y, x) {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const mx = Math.max(ax, ay);
  const mn = Math.min(ax, ay);
  const a = f32(mn / mx);
  const s = f32(a * a);
  let r = fma32(f32(0.0208351), s, f32(-0.0851330));
  r = fma32(r, s, f32(0.1801410));
  r = fma32(r, s, f32(-0.3302995));
  r = fma32(r, s, f32(0.9998660));
  r = f32(r * a);
  if (ay > ax) r = f32(PASS_D_CONSTANTS.HALF_PI_F - r);
  if (x < 0.0) r = f32(PASS_D_CONSTANTS.PI_F - r);
  if (y < 0.0) r = f32(PASS_D_CONSTANTS.TAU_F - r);
  return r;
}

export function makePassDGeom(tables, shell, vessel) {
  const aVal = tables.shellA[shell];
  const invA = tables.shellInvA[shell];
  const cn = tables.vesselCos[vessel];
  const snp = tables.vesselSin[vessel];
  return {
    shell,
    vessel,
    shellOffset: shell * 2048 * 2,
    aVal,
    invA,
    halfInvA: f32(0.5 * invA),
    invHInvA: f32(PASS_D_CONSTANTS.INV_H_VESSEL_F * invA),
    omTdt: tables.shellOmTdt[shell],
    cn,
    snp,
    xRing: f32(cn * PASS_D_CONSTANTS.R_RING_F),
    yRing: f32(snp * PASS_D_CONSTANTS.R_RING_F),
  };
}

export function encodePassDWord(wordIn, K, bits, pbT, lbT, omT, swT, geom, tables) {
  const invK = f32(1.0 / K);
  const mask = K - 1;
  const kp = wordIn & mask;
  const kl = (wordIn >>> bits) & mask;

  const psiT = f32(fma32(kp, invK, pbT) + omT);
  const theta = lookupF2Turns(tables.tabThF2, geom.shellOffset, psiT);
  const sn = f32(Math.sin(theta));
  const cs = f32(Math.cos(theta));
  const u = Math.max(fma32(f32(-geom.aVal), cs, f32(0.5)), f32(1e-6));
  const rsu = f32(1.0 / Math.sqrt(u));
  const su = f32(u * rsu);
  const w = f32(f32(geom.aVal * sn) * rsu);

  let lamT = f32(fma32(kl, invK, lbT) + swT);
  lamT = f32(lamT - Math.floor(lamT));
  const lamRad = f32(lamT * PASS_D_CONSTANTS.TAU_F);
  const snl = f32(Math.sin(lamRad));
  const csl = f32(Math.cos(lamRad));

  const suR = f32(su * PASS_D_CONSTANTS.R_VESSEL_F);
  const xl = f32(suR * snl);
  const yl = f32(suR * csl);
  const zl = f32(w * PASS_D_CONSTANTS.H_VESSEL_F);
  const xw = fma32(xl, geom.cn, fma32(f32(-yl), geom.snp, geom.xRing));
  const yw = fma32(xl, geom.snp, fma32(yl, geom.cn, geom.yRing));
  return { xw, yw, zl };
}

export function decodePassDWord(pos, K, bits, pbT, lbT, omT, swT, geom, tables) {
  const dx = f32(pos.xw - geom.xRing);
  const dy = f32(pos.yw - geom.yRing);
  const xlR = fma32(dx, geom.cn, f32(dy * geom.snp));
  const ylR = fma32(f32(-dx), geom.snp, f32(dy * geom.cn));

  const lamMT = f32(atan2FastPos(xlR, ylR) * PASS_D_CONSTANTS.INV_TAU_F);
  const tl = f32(lamMT - f32(lbT + swT));
  const fracL = f32(tl - Math.floor(tl));
  let klRec = rintEven(f32(fracL * K));
  if (klRec >= K) klRec = 0;

  const uR = f32(fma32(xlR, xlR, f32(ylR * ylR)) * PASS_D_CONSTANTS.INV_R_VESSEL2_F);
  const uRc = Math.max(uR, f32(1e-6));
  const suR = f32(uRc * f32(1.0 / Math.sqrt(uRc)));
  const cosTh = fma32(f32(-uR), geom.invA, geom.halfInvA);
  const sinTh = f32(f32(pos.zl * suR) * geom.invHInvA);
  const thMeas = atan2FastPos(sinTh, cosTh);

  const uP = f32(thMeas * PASS_D_CONSTANTS.INV_TAU_TAB_F);
  const flP = Math.floor(uP);
  const j0 = (flP | 0) & 2047;
  const base = geom.shellOffset + (j0 << 1);
  const psiMT = fma32(f32(uP - flP), tables.tabPsiTF2[base + 1], tables.tabPsiTF2[base]);

  const tp = f32(psiMT - f32(pbT + omT));
  const fracP = f32(tp - Math.floor(tp));
  let kpRec = rintEven(f32(fracP * K));
  if (kpRec >= K) kpRec = 0;

  return ((kpRec | 0) | ((klRec | 0) << bits)) >>> 0;
}

export function a10TritAdd8(a, b) {
  const g = (a & b) >>> 0;
  const p = (a ^ b) >>> 0;
  let g0 = g, p0 = p;
  g0 = (g0 | (p0 & (g0 << 1))) >>> 0; p0 = (p0 & (p0 << 1)) >>> 0;
  g0 = (g0 | (p0 & (g0 << 2))) >>> 0; p0 = (p0 & (p0 << 2)) >>> 0;
  g0 = (g0 | (p0 & (g0 << 4))) >>> 0;
  const cIn = (g0 << 1) & 0xFF;
  return (p ^ cIn) & 0xFF;
}

export function a10TritAdd32(a, b) {
  const g = (a & b) >>> 0;
  const p = (a ^ b) >>> 0;
  let g0 = g, p0 = p;
  g0 = (g0 | (p0 & (g0 << 1))) >>> 0;  p0 = (p0 & (p0 << 1)) >>> 0;
  g0 = (g0 | (p0 & (g0 << 2))) >>> 0;  p0 = (p0 & (p0 << 2)) >>> 0;
  g0 = (g0 | (p0 & (g0 << 4))) >>> 0;  p0 = (p0 & (p0 << 4)) >>> 0;
  g0 = (g0 | (p0 & (g0 << 8))) >>> 0;  p0 = (p0 & (p0 << 8)) >>> 0;
  g0 = (g0 | (p0 & (g0 << 16))) >>> 0;
  const cIn = (g0 << 1) >>> 0;
  return (p ^ cIn) >>> 0;
}

export function stepPassDFib200Packed13(words7, pm, lm, step, geom, tables) {
  const sf = f32((step % 900) + 1);
  let omT = f32(sf * geom.omTdt); omT = f32(omT - Math.floor(omT));
  let swT = f32(sf * PASS_D_CONSTANTS.SWIRL_TURN_DT_F); swT = f32(swT - Math.floor(swT));

  for (let w = 0; w < 6; w++) {
    const pIdx = w * 2;
    let pb0 = f32(pm + tables.sigPsi[pIdx]); pb0 = f32(pb0 - Math.floor(pb0));
    let lb0 = f32(lm + tables.sigLam[pIdx]); lb0 = f32(lb0 - Math.floor(lb0));
    let pb1 = f32(pm + tables.sigPsi[pIdx + 1]); pb1 = f32(pb1 - Math.floor(pb1));
    let lb1 = f32(lm + tables.sigLam[pIdx + 1]); lb1 = f32(lb1 - Math.floor(lb1));
    const p0 = encodePassDWord(words7[w] & 0xFFFF, 256, 8, pb0, lb0, omT, swT, geom, tables);
    const p1 = encodePassDWord(words7[w] >>> 16, 256, 8, pb1, lb1, omT, swT, geom, tables);
    const lo = decodePassDWord(p0, 256, 8, pb0, lb0, omT, swT, geom, tables);
    const hi = decodePassDWord(p1, 256, 8, pb1, lb1, omT, swT, geom, tables);
    words7[w] = (lo | (hi << 16)) >>> 0;
  }
  let pb12 = f32(pm + tables.sigPsi[12]); pb12 = f32(pb12 - Math.floor(pb12));
  let lb12 = f32(lm + tables.sigLam[12]); lb12 = f32(lb12 - Math.floor(lb12));
  const p12 = encodePassDWord(words7[6] & 0xFF, 256, 8, pb12, lb12, omT, swT, geom, tables);
  words7[6] = decodePassDWord(p12, 256, 8, pb12, lb12, omT, swT, geom, tables) & 0xFF;

  evalFib200A10_464(words7, 0);
  return extractFibAB(words7, 0);
}

// ============================================================================
// PASS G & H Shared Minimax Trig / Vessel Helpers
// ============================================================================
export function sincosU32Exact(tU) {
  const tu = tU >>> 0;
  const q = ((tu + 0x20000000) >>> 0) >>> 30;
  const octI = ((tu - ((q << 30) >>> 0)) | 0);
  const r = f32(f32(octI) * PASS_GH_CONSTANTS.TAU_OVER_2_32_F);
  const r2 = f32(r * r);
  let s0 = fma32(f32(-1.950396313e-04), r2, f32(8.332036330e-03));
  s0 = fma32(s0, r2, f32(-1.666665069e-01));
  s0 = f32(fma32(s0, r2, f32(9.999999969e-01)) * r);
  let c0 = fma32(f32(2.437988041e-05), r2, f32(-1.388661913e-03));
  c0 = fma32(c0, r2, f32(4.166661575e-02));
  c0 = fma32(c0, r2, f32(-5.000000000e-01));
  c0 = fma32(c0, r2, f32(1.000000000e+00));
  let sOut = (q & 1) ? c0 : s0;
  let cOut = (q & 1) ? f32(-s0) : c0;
  if (q & 2) { sOut = f32(-sOut); cOut = f32(-cOut); }
  return { sn: sOut, cs: cOut };
}

export function atan2U32FromInvNorm(y, x, invNorm) {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const mn = f32(Math.min(ax, ay) * invNorm);
  const s = f32(mn * mn);
  let r = fma32(f32(7.653258400e+07), s, f32(-6.428676800e+07));
  r = fma32(r, s, f32(5.347457200e+07));
  r = fma32(r, s, f32(1.081940600e+07));
  r = fma32(r, s, f32(3.187889800e+07));
  r = fma32(r, s, f32(5.117748800e+07));
  r = fma32(r, s, f32(1.139297760e+08));
  r = fma32(r, s, f32(6.835652480e+08));
  let rU = (rintEven(f32(r * mn)) | 0) >>> 0;
  if (ay > ax) rU = (0x40000000 - rU) >>> 0;
  if (x < 0.0) rU = (0x80000000 - rU) >>> 0;
  if (y < 0.0) rU = (0 - rU) >>> 0;
  return rU;
}

export function decodeVesselSec(xr, yr) {
  const ax = Math.abs(xr);
  const ay = Math.abs(yr);
  const q = (ay >= f32(PASS_GH_CONSTANTS.TAN15_F * ax) ? 1 : 0) +
            (ay >= ax ? 1 : 0) +
            (ay >= f32(PASS_GH_CONSTANTS.TAN75_F * ax) ? 1 : 0);
  if (xr >= 0.0) return yr >= 0.0 ? q : (q === 0 ? 0 : 12 - q);
  return yr >= 0.0 ? (6 - q) : (6 + q);
}

function evalOmU32(polyOm, z) {
  let p = polyOm[0];
  p = fma32(p, z, polyOm[1]);
  p = fma32(p, z, polyOm[2]);
  p = fma32(p, z, polyOm[3]);
  p = fma32(p, z, polyOm[4]);
  return (rintEven(p) | 0) >>> 0;
}

function rsqrtNr(x) {
  const y = f32(1.0 / Math.sqrt(x));
  return fma32(y, fma32(f32(-0.5 * x), f32(y * y), f32(0.5)), y);
}

// Reinterpret uint32 as float32
const _u32View = new Uint32Array(1);
const _f32View = new Float32Array(_u32View.buffer);
function u32AsF32(u) { _u32View[0] = u; return _f32View[0]; }

// ============================================================================
// PASS G: Even/Odd Deg-6 Chebyshev Encode / Decode
// ============================================================================
function evalCheb6G(tU, z, aOverR, isPsi, tables) {
  const tab = isPsi ? tables.tabPsiU32 : tables.tabThU32;
  const neg = (tU >>> 31) !== 0;
  const tfU = (tU ^ ((tU | 0) >> 31)) >>> 0;
  const i0 = tfU >>> 21;
  const i1 = (i0 + 1) & 1023;
  const fr = f32((tfU & 0x1FFFFF) * (1.0 / 2097152.0));
  const isOdd = (i0 & 1) !== 0;

  const o0 = i0 << 2, o1 = i1 << 2;
  const b0_0 = u32AsF32(tab[o0]), b1_0 = u32AsF32(tab[o0 + 1]);
  const b0_1 = u32AsF32(tab[o1]), b1_1 = u32AsF32(tab[o1 + 1]);
  const q2_0 = (tab[o0 + 2] << 16) >> 16, q3_0 = (tab[o0 + 2] | 0) >> 16;
  const q2_1 = (tab[o1 + 2] << 16) >> 16, q3_1 = (tab[o1 + 2] | 0) >> 16;
  const auxEven = isOdd ? tab[o1 + 3] : tab[o0 + 3];
  const auxOdd = isOdd ? tab[o0 + 3] : tab[o1 + 3];
  const b4 = f16ToF32(auxEven & 0xFFFF), b5 = f16ToF32(auxEven >>> 16);
  const b6 = f16ToF32(auxOdd & 0xFFFF), d20 = f16ToF32(auxOdd >>> 16);

  let c0 = fma32(fr, f32(b0_1 - b0_0), b0_0);
  c0 = fma32(f32(fr * f32(fr - 1.0)), f32(d20 * PASS_GH_CONSTANTS.INV_AUX_SCALE_F), c0);
  const c1 = fma32(fr, f32(b1_1 - b1_0), b1_0);
  const s2 = isPsi ? tables.qScales[2] : tables.qScales[0];
  const s3 = isPsi ? tables.qScales[3] : tables.qScales[1];
  const c2 = f32(fma32(fr, f32(q2_1 - q2_0), f32(q2_0)) * s2);
  const c3 = f32(fma32(fr, f32(q3_1 - q3_0), f32(q3_0)) * s3);

  const twoZ = f32(2.0 * z);
  const r6s = b6;
  const r5s = fma32(twoZ, r6s, b5);
  const r4s = fma32(twoZ, r5s, f32(b4 - r6s));
  const r4 = f32(r4s * PASS_GH_CONSTANTS.INV_AUX_SCALE_F);
  const r3 = fma32(twoZ, r4, fma32(f32(-PASS_GH_CONSTANTS.INV_AUX_SCALE_F), r5s, c3));
  const r2 = fma32(twoZ, r3, f32(c2 - r4));
  const r1 = fma32(twoZ, r2, f32(c1 - r3));
  const val = f32(fma32(z, r1, f32(c0 - r2)) * aOverR);
  return neg ? f32(-val) : val;
}

export function encodePassG(st, pbU, lbU, stepU, cfg, tables) {
  const { bp, bl, ks, useVessel } = cfg;
  const da = f32((PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN) / (ks - 1));
  const aVal = fma32(st.sh, da, PASS_GH_CONSTANTS.A_MIN);
  const oma = f32(0.5 - aVal);
  const invRW = f32(1.0 / Math.sqrt(oma));
  const zW = f32(f32(f32(oma * invRW) - tables.rParams[0]) * tables.rParams[1]);
  const omU = evalOmU32(tables.polyOm, zW);

  const psiU = (pbU + Math.imul(stepU, omU) + ((st.kp << (32 - bp)) >>> 0)) >>> 0;
  const lamU = (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT) + ((st.kl << (32 - bl)) >>> 0)) >>> 0;
  const dthT = evalCheb6G(psiU, zW, f32(aVal * invRW), false, tables);
  const thU = (psiU + (rintEven(f32(dthT * PASS_GH_CONSTANTS.TWO32_F)) | 0)) >>> 0;

  const scTh = sincosU32Exact(thU);
  const scLm = sincosU32Exact(lamU);
  const u = Math.max(fma32(f32(-aVal), scTh.cs, f32(0.5)), f32(1e-6));
  let rsu = f32(1.0 / Math.sqrt(u));
  rsu = f32(rsu * fma32(f32(-0.5 * u), f32(rsu * rsu), f32(1.5)));
  const su = f32(u * rsu);
  const w = f32(f32(aVal * scTh.sn) * rsu);
  return {
    xv: f32(su * scLm.sn),
    yv: f32(su * scLm.cs),
    zv: w,
    xr: useVessel ? tables.vXring[st.sec] : f32(0.0),
    yr: useVessel ? tables.vYring[st.sec] : f32(0.0),
    psiU, lamU, aVal,
  };
}

export function decodePassG(c, pbU, lbU, stepU, cfg, tables) {
  const { bp, bl, ks, useVessel } = cfg;
  const da = f32((PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN) / (ks - 1));
  const invDa = f32((ks - 1) / (PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN));
  const pShift = 32 - bp, lShift = 32 - bl;
  const pHalf = (1 << (31 - bp)) >>> 0, lHalf = (1 << (31 - bl)) >>> 0;
  const kpMask = ((1 << bp) - 1) >>> 0, klMask = ((1 << bl) - 1) >>> 0;

  const uR = fma32(c.xv, c.xv, f32(c.yv * c.yv));
  let invR = f32(1.0 / Math.sqrt(Math.max(uR, f32(1e-12))));
  invR = f32(invR * fma32(f32(-0.5 * uR), f32(invR * invR), f32(1.5)));
  const suR = f32(uR * invR);
  const du = f32(0.5 - uR);

  const a2 = fma32(du, du, f32(f32(uR * c.zv) * c.zv));
  let invA = f32(1.0 / Math.sqrt(Math.max(a2, f32(1e-12))));
  invA = f32(invA * fma32(f32(-0.5 * a2), f32(invA * invA), f32(1.5)));
  const aMeas = f32(a2 * invA);

  let shI = rintEven(f32(f32(aMeas - PASS_GH_CONSTANTS.A_MIN) * invDa));
  if (shI < 0) shI = 0; else if (shI >= ks) shI = ks - 1;

  const lamMU = atan2U32FromInvNorm(c.xv, c.yv, invR);
  const swBase = (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT)) >>> 0;
  const klRec = (((lamMU - swBase + lHalf) >>> 0) >>> lShift) & klMask;

  const thMU = atan2U32FromInvNorm(f32(c.zv * suR), du, invA);
  const aRec = fma32(shI, da, PASS_GH_CONSTANTS.A_MIN);
  const omaR = f32(0.5 - aRec);
  const invRR = f32(1.0 / Math.sqrt(omaR));
  const zR = f32(f32(f32(omaR * invRR) - tables.rParams[0]) * tables.rParams[1]);
  const dpsiT = evalCheb6G(thMU, zR, f32(aRec * invRR), true, tables);
  const psiMU = (thMU + (rintEven(f32(dpsiT * PASS_GH_CONSTANTS.TWO32_F)) | 0)) >>> 0;
  const omUR = evalOmU32(tables.polyOm, zR);
  const kpRec = (((psiMU - ((pbU + Math.imul(stepU, omUR)) >>> 0) + pHalf) >>> 0) >>> pShift) & kpMask;
  const secRec = useVessel ? decodeVesselSec(c.xr, c.yr) : 0;

  return { kp: kpRec, kl: klRec, sh: shI, sec: secRec, psiMU, lamMU, aMeas };
}

// ============================================================================
// PASS H (v2): EFT Meridional Arithmetic + Pre-Scaled 2^32 ChebEntryH
// ============================================================================
function evalCheb6H(tU, z, aOverR, isPsi, tables) {
  const tab = isPsi ? tables.tabPsiU32 : tables.tabThU32;
  const sb = isPsi ? 5 : 0;
  const neg = (tU >>> 31) !== 0;
  const tfU = (tU ^ ((tU | 0) >> 31)) >>> 0;
  const i0 = tfU >>> 21;
  const i1 = (i0 + 1) & 1023;
  const fr = f32((tfU & 0x1FFFFF) * (1.0 / 2097152.0));
  const isOdd = (i0 & 1) !== 0;

  const o0 = i0 << 2, o1 = i1 << 2;
  const b0_0 = u32AsF32(tab[o0]), b1_0 = u32AsF32(tab[o0 + 1]);
  const b0_1 = u32AsF32(tab[o1]), b1_1 = u32AsF32(tab[o1 + 1]);
  const q2_0 = (tab[o0 + 2] << 16) >> 16, q3_0 = (tab[o0 + 2] | 0) >> 16;
  const q2_1 = (tab[o1 + 2] << 16) >> 16, q3_1 = (tab[o1 + 2] | 0) >> 16;
  const h4_0 = f16ToF32(tab[o0 + 3] & 0xFFFF);
  const h4_1 = f16ToF32(tab[o1 + 3] & 0xFFFF);
  const wEven = isOdd ? tab[o1 + 3] : tab[o0 + 3];
  const wOdd = isOdd ? tab[o0 + 3] : tab[o1 + 3];
  const b5I = (wEven << 8) >> 24;
  const b6I = (wEven | 0) >> 24;
  const d20I = (wOdd << 8) >> 24;

  const b5 = f32(b5I * tables.scales[sb + 2]);
  const b6 = f32(b6I * tables.scales[sb + 3]);
  const d20 = f32(d20I * tables.scales[sb + 4]);

  const c0 = fma32(f32(fr * f32(fr - 1.0)), d20, fma32(fr, f32(b0_1 - b0_0), b0_0));
  const c1 = fma32(fr, f32(b1_1 - b1_0), b1_0);
  const c2 = f32(fma32(fr, f32(q2_1 - q2_0), f32(q2_0)) * tables.scales[sb + 0]);
  const c3 = f32(fma32(fr, f32(q3_1 - q3_0), f32(q3_0)) * tables.scales[sb + 1]);
  const c4 = f32(fma32(fr, f32(h4_1 - h4_0), h4_0) * f32(65536.0));

  const twoZ = f32(2.0 * z);
  const r5 = fma32(twoZ, b6, b5);
  const r4 = fma32(twoZ, r5, f32(c4 - b6));
  const r3 = fma32(twoZ, r4, f32(c3 - r5));
  const r2 = fma32(twoZ, r3, f32(c2 - r4));
  const r1 = fma32(twoZ, r2, f32(c1 - r3));
  const val = f32(fma32(z, r1, f32(c0 - r2)) * aOverR);
  return rintEven(neg ? f32(-val) : val) | 0;
}

export function encodePassH(st, pbU, lbU, stepU, cfg, tables) {
  const { bp, bl, ks, useVessel } = cfg;
  const da = f32((PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN) / (ks - 1));
  const aVal = fma32(st.sh, da, PASS_GH_CONSTANTS.A_MIN);
  const oma = f32(0.5 - aVal);
  const invRW = f32(1.0 / Math.sqrt(oma));
  const zW = f32(f32(f32(oma * invRW) - tables.rParams[0]) * tables.rParams[1]);
  const omU = evalOmU32(tables.polyOm, zW);

  const psiU = (pbU + Math.imul(stepU, omU) + ((st.kp << (32 - bp)) >>> 0)) >>> 0;
  const lamU = (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT) + ((st.kl << (32 - bl)) >>> 0)) >>> 0;
  const thU = (psiU + evalCheb6H(psiU, zW, f32(aVal * invRW), false, tables)) >>> 0;

  const scTh = sincosU32Exact(thU);
  const scLm = sincosU32Exact(lamU);

  const pHi = f32(f32(-aVal) * scTh.cs);
  const pLo = fma32(f32(-aVal), scTh.cs, f32(-pHi));
  const uHi = f32(0.5 + pHi);
  const uLo = f32(f32(f32(0.5 - uHi) + pHi) + pLo);

  const rsu = rsqrtNr(uHi);
  const suHi = f32(uHi * rsu);
  const suLo = f32(f32(0.5 * rsu) * f32(fma32(f32(-suHi), suHi, uHi) + uLo));

  return {
    xv: fma32(suHi, scLm.sn, f32(suLo * scLm.sn)),
    yv: fma32(suHi, scLm.cs, f32(suLo * scLm.cs)),
    zv: f32(f32(aVal * scTh.sn) * rsu),
    xr: useVessel ? tables.vXring[st.sec] : f32(0.0),
    yr: useVessel ? tables.vYring[st.sec] : f32(0.0),
    psiU, lamU, aVal,
  };
}

export function decodePassH(c, pbU, lbU, stepU, cfg, tables) {
  const { bp, bl, ks, useVessel } = cfg;
  const da = f32((PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN) / (ks - 1));
  const invDa = f32((ks - 1) / (PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN));
  const negAminInvDa = f32(-PASS_GH_CONSTANTS.A_MIN * invDa);
  const pShift = 32 - bp, lShift = 32 - bl;
  const pHalf = (1 << (31 - bp)) >>> 0, lHalf = (1 << (31 - bl)) >>> 0;
  const kpMask = ((1 << bp) - 1) >>> 0, klMask = ((1 << bl) - 1) >>> 0;

  const pxHi = f32(c.xv * c.xv);
  const pxLo = fma32(c.xv, c.xv, f32(-pxHi));
  const pyHi = f32(c.yv * c.yv);
  const pyLo = fma32(c.yv, c.yv, f32(-pyHi));
  const mxP = Math.max(pxHi, pyHi);
  const mnP = Math.min(pxHi, pyHi);
  const sU = f32(mxP + mnP);
  const uLoR = f32(f32(mnP - f32(sU - mxP)) + f32(pxLo + pyLo));

  const duHi = f32(0.5 - sU);
  const duLo = f32(f32(f32(0.5 - duHi) - sU) - uLoR);
  const dHi = f32(duHi + duLo);
  const dLo = f32(duLo - f32(dHi - duHi));

  const uR = f32(sU + uLoR);
  const zv2 = f32(c.zv * c.zv);
  const a2 = fma32(dHi, dHi, fma32(f32(2.0 * dHi), dLo, fma32(uLoR, zv2, f32(sU * zv2))));

  const invR = rsqrtNr(uR);
  const invA = rsqrtNr(a2);

  const yTh = f32(c.zv * f32(uR * invR));
  const aM0 = f32(a2 * invA);
  const aMeas = fma32(f32(0.5 * invA), fma32(f32(-aM0), aM0, a2), aM0);

  let shI = rintEven(fma32(aMeas, invDa, negAminInvDa));
  if (shI < 0) shI = 0; else if (shI >= ks) shI = ks - 1;

  const lamMU = atan2U32FromInvNorm(c.xv, c.yv, invR);
  const swBase = (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT)) >>> 0;
  const klRec = (((lamMU - swBase + lHalf) >>> 0) >>> lShift) & klMask;

  const thMU = atan2U32FromInvNorm(yTh, dHi, invA);
  const aRec = fma32(shI, da, PASS_GH_CONSTANTS.A_MIN);
  const omaR = f32(0.5 - aRec);
  const invRR = f32(1.0 / Math.sqrt(omaR));
  const zR = f32(f32(f32(omaR * invRR) - tables.rParams[0]) * tables.rParams[1]);
  const psiMU = (thMU + evalCheb6H(thMU, zR, f32(aRec * invRR), true, tables)) >>> 0;
  const omUR = evalOmU32(tables.polyOm, zR);
  const kpRec = (((psiMU - ((pbU + Math.imul(stepU, omUR)) >>> 0) + pHalf) >>> 0) >>> pShift) & kpMask;
  const secRec = useVessel ? decodeVesselSec(c.xr, c.yr) : 0;

  return { kp: kpRec, kl: klRec, sh: shI, sec: secRec, psiMU, lamMU, aMeas };
}

// ============================================================================
// M1 Composable Gray-Stride Bijection Compiler Transform (Theorem A0 / A18(c))
// ============================================================================
export function invertOddModPow2(odd, nBits = 20) {
  if ((odd & 1) === 0) throw new RangeError('Stride must be odd for Z/2^n bijection');
  const mask = ((1 << nBits) - 1) >>> 0;
  let inv = 1;
  for (let i = 0; i < 5; i++) {
    inv = Math.imul(inv, (2 - Math.imul(odd, inv)) >>> 0) >>> 0;
  }
  return (inv & mask) >>> 0;
}

export function grayWord(t) {
  return ((t >>> 0) ^ ((t >>> 0) >>> 1)) >>> 0;
}

export function grayRank(w, nBits = 20) {
  let v = w >>> 0;
  for (let k = 1; k < nBits; k <<= 1) v = (v ^ (v >>> k)) >>> 0;
  return (v & (((1 << nBits) - 1) >>> 0)) >>> 0;
}

export function createGrayStrideTransform(logicalStride, nBits = 20, physicalStride = 7) {
  const mask = ((1 << nBits) - 1) >>> 0;
  const invLogical = invertOddModPow2(logicalStride >>> 0, nBits);
  const invPhysical = invertOddModPow2(physicalStride >>> 0, nBits);
  const encMul = Math.imul(physicalStride >>> 0, invLogical) & mask;
  const decMul = Math.imul(logicalStride >>> 0, invPhysical) & mask;
  const defaultPhysStep = (q) => ((q + physicalStride) & mask) >>> 0;
  const defaultPhysInv = (q) => ((q - physicalStride) & mask) >>> 0;
  return {
    nBits,
    mask,
    physicalStride,
    logicalStride: logicalStride >>> 0,
    encMul: encMul >>> 0,
    decMul: decMul >>> 0,
    encode(grayWordInput) {
      return (Math.imul(grayRank(grayWordInput, nBits), encMul) & mask) >>> 0;
    },
    decode(physicalIndex) {
      return grayWord((Math.imul(decMul, physicalIndex >>> 0) & mask) >>> 0);
    },
    composeSingleSweep(grayWordInput, physicalStepFn = defaultPhysStep) {
      const q = (Math.imul(grayRank(grayWordInput, nBits), encMul) & mask) >>> 0;
      const qNext = physicalStepFn(q) & mask;
      return grayWord((Math.imul(decMul, qNext) & mask) >>> 0);
    },
    invert(grayWordOutput, physicalInvFn = defaultPhysInv) {
      const qNext = (Math.imul(grayRank(grayWordOutput, nBits), encMul) & mask) >>> 0;
      const qPrev = physicalInvFn(qNext) & mask;
      return grayWord((Math.imul(decMul, qPrev) & mask) >>> 0);
    },
  };
}

// ============================================================================
// Stable Machine-Lane ParticleWordCodec Adapters (for R03 Particle Memory & R04 RV32)
// ============================================================================
export function createPassDWordCodec(tables, options = {}) {
  const shell = options.shell ?? 0;
  const vessel = options.vessel ?? 0;
  const mode = options.mode ?? 'packed-coordinate-roundtrip';
  const geom = makePassDGeom(tables, shell, vessel);
  const inv256 = f32(1.0 / 256.0);
  const footprint = {
    sharedTableBytes: 2 * 2048 * 8,
    sharedConstantBytes: 1756,
    residentBytesPerParticle: mode === 'coordinate' ? 12 : 10,
    temporaryCoordBytesPerParticle: 12,
    logicalBitsPerParticle: 16,
    usableIntegerBitsPerParticle: 16,
  };
  function encodeHalfInto(word16, pbT, lbT, omT, swT, out, off) {
    const kp = word16 & 255;
    const kl = (word16 >>> 8) & 255;
    const psiT = f32(fma32(kp, inv256, pbT) + omT);
    const theta = lookupF2Turns(tables.tabThF2, geom.shellOffset, psiT);
    const sn = f32(Math.sin(theta));
    const cs = f32(Math.cos(theta));
    const u = Math.max(fma32(f32(-geom.aVal), cs, f32(0.5)), f32(1e-6));
    const rsu = f32(1.0 / Math.sqrt(u));
    const su = f32(u * rsu);
    const w = f32(f32(geom.aVal * sn) * rsu);
    let lamT = f32(fma32(kl, inv256, lbT) + swT);
    lamT = f32(lamT - Math.floor(lamT));
    const lamRad = f32(lamT * PASS_D_CONSTANTS.TAU_F);
    const snl = f32(Math.sin(lamRad));
    const csl = f32(Math.cos(lamRad));
    const suR = f32(su * PASS_D_CONSTANTS.R_VESSEL_F);
    const xl = f32(suR * snl);
    const yl = f32(suR * csl);
    out[off] = fma32(xl, geom.cn, fma32(f32(-yl), geom.snp, geom.xRing));
    out[off + 1] = fma32(xl, geom.snp, fma32(yl, geom.cn, geom.yRing));
    out[off + 2] = f32(w * PASS_D_CONSTANTS.H_VESSEL_F);
  }
  function decodeHalfFrom(buf, off, pbT, lbT, omT, swT) {
    const dx = f32(buf[off] - geom.xRing);
    const dy = f32(buf[off + 1] - geom.yRing);
    const zl = buf[off + 2];
    const xlR = fma32(dx, geom.cn, f32(dy * geom.snp));
    const ylR = fma32(f32(-dx), geom.snp, f32(dy * geom.cn));
    const lamMT = f32(atan2FastPos(xlR, ylR) * PASS_D_CONSTANTS.INV_TAU_F);
    const tl = f32(lamMT - f32(lbT + swT));
    const fracL = f32(tl - Math.floor(tl));
    let klRec = rintEven(f32(fracL * 256));
    if (klRec >= 256) klRec = 0;
    const uR = f32(fma32(xlR, xlR, f32(ylR * ylR)) * PASS_D_CONSTANTS.INV_R_VESSEL2_F);
    const uRc = Math.max(uR, f32(1e-6));
    const suR = f32(uRc * f32(1.0 / Math.sqrt(uRc)));
    const cosTh = fma32(f32(-uR), geom.invA, geom.halfInvA);
    const sinTh = f32(f32(zl * suR) * geom.invHInvA);
    const thMeas = atan2FastPos(sinTh, cosTh);
    const uP = f32(thMeas * PASS_D_CONSTANTS.INV_TAU_TAB_F);
    const flP = Math.floor(uP);
    const j0 = (flP | 0) & 2047;
    const base = geom.shellOffset + (j0 << 1);
    const psiMT = fma32(f32(uP - flP), tables.tabPsiTF2[base + 1], tables.tabPsiTF2[base]);
    const tp = f32(psiMT - f32(pbT + omT));
    const fracP = f32(tp - Math.floor(tp));
    let kpRec = rintEven(f32(fracP * 256));
    if (kpRec >= 256) kpRec = 0;
    return ((kpRec | 0) | ((klRec | 0) << 8)) >>> 0;
  }
  return {
    family: 'pass_d',
    mode,
    bitsPerParticle: 16,
    particlesPerWord32: 2,
    footprint,
    encodeWord32Into(word, slotIndex, step, outCoords, outOffset = 0) {
      const sf = f32((step % 900) + 1);
      let omT = f32(sf * geom.omTdt); omT = f32(omT - Math.floor(omT));
      let swT = f32(sf * PASS_D_CONSTANTS.SWIRL_TURN_DT_F); swT = f32(swT - Math.floor(swT));
      const sig0 = ((slotIndex * 2) % 200);
      const sig1 = ((slotIndex * 2 + 1) % 200);
      encodeHalfInto(word & 0xFFFF, tables.sigPsi[sig0], tables.sigLam[sig0], omT, swT, outCoords, outOffset);
      encodeHalfInto((word >>> 16) & 0xFFFF, tables.sigPsi[sig1], tables.sigLam[sig1], omT, swT, outCoords, outOffset + 3);
    },
    decodeWord32From(coords, offset, slotIndex, step) {
      const sf = f32((step % 900) + 1);
      let omT = f32(sf * geom.omTdt); omT = f32(omT - Math.floor(omT));
      let swT = f32(sf * PASS_D_CONSTANTS.SWIRL_TURN_DT_F); swT = f32(swT - Math.floor(swT));
      const sig0 = ((slotIndex * 2) % 200);
      const sig1 = ((slotIndex * 2 + 1) % 200);
      const lo = decodeHalfFrom(coords, offset, tables.sigPsi[sig0], tables.sigLam[sig0], omT, swT);
      const hi = decodeHalfFrom(coords, offset + 3, tables.sigPsi[sig1], tables.sigLam[sig1], omT, swT);
      return ((lo & 0xFFFF) | ((hi & 0xFFFF) << 16)) >>> 0;
    },
    encodeWord32(word, slotIndex, step) {
      const out = new Float32Array(6);
      this.encodeWord32Into(word, slotIndex, step, out, 0);
      return out;
    },
    decodeWord32(coords, slotIndex, step) {
      return this.decodeWord32From(coords, 0, slotIndex, step);
    },
    roundtripWord32(word, slotIndex, step) {
      const coords = this.encodeWord32(word, slotIndex, step);
      return { word: this.decodeWord32From(coords, 0, slotIndex, step), coords };
    },
  };
}

export function createPassHWordCodec(tables, options = {}) {
  const bp = options.bp ?? 18;
  const bl = options.bl ?? 20;
  const ks = options.ks ?? 65536;
  const useVessel = options.useVessel ?? false;
  const mode = options.mode ?? 'packed-coordinate-roundtrip';
  const cfg = { bp, bl, ks, useVessel };
  const ksBits = Math.log2(ks);
  const logicalBits = bp + bl + ksBits + (useVessel ? Math.log2(12) : 0);
  const da = f32((PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN) / (ks - 1));
  const invDa = f32((ks - 1) / (PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN));
  const negAminInvDa = f32(-PASS_GH_CONSTANTS.A_MIN * invDa);
  const pShift = 32 - bp, lShift = 32 - bl;
  const pHalf = (1 << (31 - bp)) >>> 0, lHalf = (1 << (31 - bl)) >>> 0;
  const kpMask = ((1 << bp) - 1) >>> 0, klMask = ((1 << bl) - 1) >>> 0;
  // Precompute exact FP32 shell=0 constants (default sh=0 fast path, bit-identical to fma32(0, da, A_MIN))
  const aVal0 = fma32(0, da, PASS_GH_CONSTANTS.A_MIN);
  const oma0 = f32(0.5 - aVal0);
  const invRW0 = f32(1.0 / Math.sqrt(oma0));
  const zW0 = f32(f32(f32(oma0 * invRW0) - tables.rParams[0]) * tables.rParams[1]);
  const aOverR0 = f32(aVal0 * invRW0);
  const omU0 = evalOmU32(tables.polyOm, zW0);

  // Holds a full 32-bit RV32 word in a SINGLE Pass H particle:
  //   bits[0..15]  -> kp (16 of 18 bits)
  //   bits[16..31] -> kl (16 of 20 bits)
  //   plus sh (16 bits) available for tag / version / auxiliary reversible state!
  const footprint = {
    sharedTableBytes: 32768,
    sharedConstantBytes: 164,
    residentBytesPerParticle: mode === 'coordinate' ? (useVessel ? 20 : 12) : 16,
    temporaryCoordBytesPerParticle: useVessel ? 20 : 12,
    logicalBitsPerParticle: logicalBits,
    usableIntegerBitsPerParticle: bp + bl + Math.floor(ksBits),
  };
  return {
    family: 'pass_h',
    mode,
    bitsPerParticle: logicalBits,
    particlesPerWord32: 1,
    footprint,
    encodeWord32Into(word, slotIndex, step, outCoords, outOffset = 0, auxTag16 = 0, sec = 0) {
      const s1 = (slotIndex + 1) >>> 0;
      const pbU = Math.imul(s1, 2654435761) >>> 0;
      const lbU = Math.imul(s1, 2246822519) >>> 0;
      const stepU = ((step % 900) + 1) >>> 0;
      const kp = word & 0xFFFF;
      const kl = (word >>> 16) & 0xFFFF;
      const sh = auxTag16 & (ks - 1);

      let aVal, zW, aOverR, omU;
      if (sh === 0) {
        aVal = aVal0; zW = zW0; aOverR = aOverR0; omU = omU0;
      } else {
        aVal = fma32(sh, da, PASS_GH_CONSTANTS.A_MIN);
        const oma = f32(0.5 - aVal);
        const invRW = f32(1.0 / Math.sqrt(oma));
        zW = f32(f32(f32(oma * invRW) - tables.rParams[0]) * tables.rParams[1]);
        aOverR = f32(aVal * invRW);
        omU = evalOmU32(tables.polyOm, zW);
      }

      const psiU = (pbU + Math.imul(stepU, omU) + ((kp << pShift) >>> 0)) >>> 0;
      const lamU = (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT) + ((kl << lShift) >>> 0)) >>> 0;
      const thU = (psiU + evalCheb6H(psiU, zW, aOverR, false, tables)) >>> 0;

      // Inline sincosU32Exact(thU) & sincosU32Exact(lamU) without object allocation
      let tu = thU >>> 0;
      let q = ((tu + 0x20000000) >>> 0) >>> 30;
      let octI = ((tu - ((q << 30) >>> 0)) | 0);
      let r = f32(f32(octI) * PASS_GH_CONSTANTS.TAU_OVER_2_32_F);
      let r2 = f32(r * r);
      let s0 = fma32(f32(-1.950396313e-04), r2, f32(8.332036330e-03));
      s0 = fma32(s0, r2, f32(-1.666665069e-01));
      s0 = f32(fma32(s0, r2, f32(9.999999969e-01)) * r);
      let c0 = fma32(f32(2.437988041e-05), r2, f32(-1.388661913e-03));
      c0 = fma32(c0, r2, f32(4.166661575e-02));
      c0 = fma32(c0, r2, f32(-5.000000000e-01));
      c0 = fma32(c0, r2, f32(1.000000000e+00));
      let snTh = (q & 1) ? c0 : s0;
      let csTh = (q & 1) ? f32(-s0) : c0;
      if (q & 2) { snTh = f32(-snTh); csTh = f32(-csTh); }

      tu = lamU >>> 0;
      q = ((tu + 0x20000000) >>> 0) >>> 30;
      octI = ((tu - ((q << 30) >>> 0)) | 0);
      r = f32(f32(octI) * PASS_GH_CONSTANTS.TAU_OVER_2_32_F);
      r2 = f32(r * r);
      s0 = fma32(f32(-1.950396313e-04), r2, f32(8.332036330e-03));
      s0 = fma32(s0, r2, f32(-1.666665069e-01));
      s0 = f32(fma32(s0, r2, f32(9.999999969e-01)) * r);
      c0 = fma32(f32(2.437988041e-05), r2, f32(-1.388661913e-03));
      c0 = fma32(c0, r2, f32(4.166661575e-02));
      c0 = fma32(c0, r2, f32(-5.000000000e-01));
      c0 = fma32(c0, r2, f32(1.000000000e+00));
      let snLm = (q & 1) ? c0 : s0;
      let csLm = (q & 1) ? f32(-s0) : c0;
      if (q & 2) { snLm = f32(-snLm); csLm = f32(-csLm); }

      const pHi = f32(f32(-aVal) * csTh);
      const pLo = fma32(f32(-aVal), csTh, f32(-pHi));
      const uHi = f32(0.5 + pHi);
      const uLo = f32(f32(f32(0.5 - uHi) + pHi) + pLo);
      const rsu = rsqrtNr(uHi);
      const suHi = f32(uHi * rsu);
      const suLo = f32(f32(0.5 * rsu) * f32(fma32(f32(-suHi), suHi, uHi) + uLo));

      outCoords[outOffset] = fma32(suHi, snLm, f32(suLo * snLm));
      outCoords[outOffset + 1] = fma32(suHi, csLm, f32(suLo * csLm));
      outCoords[outOffset + 2] = f32(f32(aVal * snTh) * rsu);
      if (useVessel) {
        const sSec = sec % 12;
        outCoords[outOffset + 3] = tables.vXring[sSec];
        outCoords[outOffset + 4] = tables.vYring[sSec];
      }
    },
    decodeWord32From(coords, offset, slotIndex, step) {
      const s1 = (slotIndex + 1) >>> 0;
      const pbU = Math.imul(s1, 2654435761) >>> 0;
      const lbU = Math.imul(s1, 2246822519) >>> 0;
      const stepU = ((step % 900) + 1) >>> 0;

      const xv = coords[offset];
      const yv = coords[offset + 1];
      const zv = coords[offset + 2];

      const pxHi = f32(xv * xv);
      const pxLo = fma32(xv, xv, f32(-pxHi));
      const pyHi = f32(yv * yv);
      const pyLo = fma32(yv, yv, f32(-pyHi));
      const mxP = Math.max(pxHi, pyHi);
      const mnP = Math.min(pxHi, pyHi);
      const sU = f32(mxP + mnP);
      const uLoR = f32(f32(mnP - f32(sU - mxP)) + f32(pxLo + pyLo));

      const duHi = f32(0.5 - sU);
      const duLo = f32(f32(f32(0.5 - duHi) - sU) - uLoR);
      const dHi = f32(duHi + duLo);
      const dLo = f32(duLo - f32(dHi - duHi));

      const uR = f32(sU + uLoR);
      const zv2 = f32(zv * zv);
      const a2 = fma32(dHi, dHi, fma32(f32(2.0 * dHi), dLo, fma32(uLoR, zv2, f32(sU * zv2))));

      const invR = rsqrtNr(uR);
      const invA = rsqrtNr(a2);

      const yTh = f32(zv * f32(uR * invR));
      const aM0 = f32(a2 * invA);
      const aMeas = fma32(f32(0.5 * invA), fma32(f32(-aM0), aM0, a2), aM0);

      let shI = rintEven(fma32(aMeas, invDa, negAminInvDa));
      if (shI < 0) shI = 0; else if (shI >= ks) shI = ks - 1;

      const lamMU = atan2U32FromInvNorm(xv, yv, invR);
      const swBase = (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT)) >>> 0;
      const klRec = (((lamMU - swBase + lHalf) >>> 0) >>> lShift) & klMask;

      const thMU = atan2U32FromInvNorm(yTh, dHi, invA);
      let zR, aOverRR, omUR;
      if (shI === 0) {
        zR = zW0; aOverRR = aOverR0; omUR = omU0;
      } else {
        const aRec = fma32(shI, da, PASS_GH_CONSTANTS.A_MIN);
        const omaR = f32(0.5 - aRec);
        const invRR = f32(1.0 / Math.sqrt(omaR));
        zR = f32(f32(f32(omaR * invRR) - tables.rParams[0]) * tables.rParams[1]);
        aOverRR = f32(aRec * invRR);
        omUR = evalOmU32(tables.polyOm, zR);
      }
      const psiMU = (thMU + evalCheb6H(thMU, zR, aOverRR, true, tables)) >>> 0;
      const kpRec = (((psiMU - ((pbU + Math.imul(stepU, omUR)) >>> 0) + pHalf) >>> 0) >>> pShift) & kpMask;
      // Execute vessel sector decode when active so 5D channel margin/readout path stays live
      if (useVessel) {
        decodeVesselSec(coords[offset + 3], coords[offset + 4]);
      }
      return ((kpRec & 0xFFFF) | ((klRec & 0xFFFF) << 16)) >>> 0;
    },
    encodeWord32(word, slotIndex, step, auxTag16 = 0, sec = 0) {
      const out = new Float32Array(useVessel ? 5 : 3);
      this.encodeWord32Into(word, slotIndex, step, out, 0, auxTag16, sec);
      return out;
    },
    decodeWord32(coords, slotIndex, step) {
      return this.decodeWord32From(coords, 0, slotIndex, step);
    },
    decodeFull(coords, slotIndex, step) {
      const s1 = (slotIndex + 1) >>> 0;
      const pbU = Math.imul(s1, 2654435761) >>> 0;
      const lbU = Math.imul(s1, 2246822519) >>> 0;
      const c = {
        xv: coords[0],
        yv: coords[1],
        zv: coords[2],
        xr: useVessel ? coords[3] : f32(0.0),
        yr: useVessel ? coords[4] : f32(0.0),
      };
      const rec = decodePassH(c, pbU, lbU, (step % 900) + 1, cfg, tables);
      return {
        word32: ((rec.kp & 0xFFFF) | ((rec.kl & 0xFFFF) << 16)) >>> 0,
        auxTag: rec.sh,
        sec: rec.sec,
      };
    },
    roundtripWord32(word, slotIndex, step, auxTag16 = 0, sec = 0) {
      const coords = this.encodeWord32(word, slotIndex, step, auxTag16, sec);
      return { word: this.decodeWord32From(coords, 0, slotIndex, step), coords };
    },
  };
}

export { evalFib200A10_464, extractFibAB };
