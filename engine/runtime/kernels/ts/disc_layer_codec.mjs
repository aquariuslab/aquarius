// Wave 015 Spatial Fracture: Disc-Layer Position Engine & Prime-Grouped CRT Codec (FP32 Reference)
// Reuses exact Pass H EFT & minimax trig primitives from ../../kernels/ts/geometry_runtime.mjs
// without modifying the frozen R02 baseline. Zero hidden per-particle storage arrays.

import {
  fma32,
  rintEven,
  sincosU32Exact,
  atan2U32FromInvNorm,
  decodeVesselSec,
  loadFixturesFromDir,
  encodePassH,
  decodePassH,
} from '../../kernels/ts/geometry_runtime.mjs';

const f32 = Math.fround;

export const DISC_LAYER_CONSTANTS = Object.freeze({
  Z_MAX_NORM: f32(0.85),        // Axial stack bounds [-0.85, +0.85] -> r_max(z) >= 0.5267827
  RHO_MIN_FRAC: f32(0.20),      // Inner pole exclusion fraction of r_max(z)
  RHO_MAX_FRAC: f32(0.94),      // Outer boundary-layer clearance (matches §6 c=0.10 clear shell)
  OM_BASE_U32: 6287551,         // Layer-0 circulation step increment (matches Pass H order)
  OM_SHEAR_F: f32(528000.75),   // Layer-dependent circulation shear
  V_XRING: new Float32Array([
    8.399999618530273, 7.274613380432129, 4.199999809265137, 5.143516516159909e-16,
    -4.199999809265137, -7.274613380432129, -8.399999618530273, -7.274613380432129,
    -4.199999809265137, -1.5430549548479727e-15, 4.199999809265137, 7.274613380432129,
  ]),
  V_YRING: new Float32Array([
    0.0, 4.199999809265137, 7.274613380432129, 8.399999618530273,
    7.274613380432129, 4.199999809265137, 1.0287033032319818e-15, -4.199999809265137,
    -7.274613380432129, -8.399999618530273, -7.274613380432129, -4.199999809265137,
  ]),
});

export const DEFAULT_ACOUSTIC_LENS = Object.freeze({
  modeLabel: 'sapphire_monolithic_k0_12p47MHz_water_10um',
  frequencyHz: 12.47e6,
  stroboscopicPhaseLockRad: 0.35, // Locked stroboscopic acoustic phase phi_ac
  epsRadialMag: f32(0.018),       // Curved-interface / photoelastic radial lensing amplitude
  alphaZCurv: f32(0.25),          // Parabolic axial curvature coupling (1 - alphaZ * z^2)
  epsAxialShift: f32(0.012),      // Stroboscopic axial lens focus shift (normalized units)
});

// Single-step Newton-refined FP32 rsqrt matching Pass H rsqrt_nr
export function rsqrtNr32(x) {
  const y = f32(1.0 / Math.sqrt(x));
  return fma32(y, fma32(f32(-0.5 * x), f32(y * y), f32(0.5)), y);
}

// EFT sqrt(1 - z^2) returning compensated pair { hi, lo } in FP32
export function eftSphereRadiusMax(zNorm) {
  const z = f32(zNorm);
  const z2Hi = f32(z * z);
  const z2Lo = fma32(z, z, f32(-z2Hi));
  // FastTwoSum(1.0, -z2Hi) -> Exact since |1.0| > |z2Hi| for |z| <= 0.85
  const sHi = f32(1.0 - z2Hi);
  const sLo = f32(f32(f32(1.0 - sHi) - z2Hi) - z2Lo);
  const rinv = rsqrtNr32(sHi);
  const hi = f32(sHi * rinv);
  const lo = f32(f32(0.5 * rinv) * f32(fma32(f32(-hi), hi, sHi) + sLo));
  return { hi, lo };
}

// Layer-dependent angular circulation speed om_u(z) in u32 turns/step
export function evalLayerOmU32(zNorm) {
  const d = f32(zNorm * DISC_LAYER_CONSTANTS.OM_SHEAR_F);
  return (DISC_LAYER_CONSTANTS.OM_BASE_U32 + (rintEven(d) | 0)) >>> 0;
}

// Acoustic lens forward magnification M(z, phi_ac) and axial shift dz(phi_ac)
export function evalAcousticLensTerms(zNorm, lens = DEFAULT_ACOUSTIC_LENS) {
  const cosPhi = f32(Math.cos(lens.stroboscopicPhaseLockRad));
  const dz = f32(lens.epsAxialShift * cosPhi);
  const z2 = f32(zNorm * zNorm);
  const curv = fma32(f32(-lens.alphaZCurv), z2, f32(1.0));
  const mag = fma32(f32(lens.epsRadialMag * cosPhi), curv, f32(1.0));
  return { mag, dz };
}

// ============================================================================
// 1. Spatial Fracture Disc-Layer FP32 Codec (Encode / Materialize / Decode)
//    - Supports arbitrary integer alphabets (L, Kr, Kphi) OR prime moduli!
//    - Decodes STRICTLY from materialized FP32 observation (x_obs, y_obs, z_obs [, xr, yr]).
// ============================================================================
export function encodeDiscLayerFP32(st, pbU, stepU, cfg, lens = DEFAULT_ACOUSTIC_LENS) {
  const { L, Kr, Kphi, useVessel = false } = cfg;
  const zMax = DISC_LAYER_CONSTANTS.Z_MAX_NORM;
  const dzStep = f32((2.0 * zMax) / (L - 1));
  const zLayer = fma32(f32(st.layer), dzStep, f32(-zMax));

  const rhoMin = DISC_LAYER_CONSTANTS.RHO_MIN_FRAC;
  const rhoSpan = f32(DISC_LAYER_CONSTANTS.RHO_MAX_FRAC - rhoMin);
  const drhoStep = f32(rhoSpan / (Kr - 1));
  const rhoFrac = fma32(f32(st.ring), drhoStep, rhoMin);

  // EFT sphere bound r_max(z) = sqrt(1 - z^2) and in-disc radius rho = r_max(z) * rhoFrac
  const rMax = eftSphereRadiusMax(zLayer);
  const rhoHi = f32(rMax.hi * rhoFrac);
  const rhoLo = fma32(rMax.hi, rhoFrac, f32(-rhoHi));
  const rhoLoTot = f32(rhoLo + f32(rMax.lo * rhoFrac));

  // Azimuthal phase: works for both power-of-two Kphi and prime Kphi!
  const omU = evalLayerOmU32(zLayer);
  const phiOffset = Math.round((st.phi * 4294967296.0) / Kphi) >>> 0;
  const phiU = (pbU + Math.imul(stepU >>> 0, omU) + phiOffset) >>> 0;
  const sc = sincosU32Exact(phiU);

  // Apply acoustic eigenmode lens magnification & axial focus shift in FP32
  const { mag, dz } = evalAcousticLensTerms(zLayer, lens);
  const mRhoHi = f32(rhoHi * mag);
  const mRhoLo = f32(fma32(rhoHi, mag, f32(-mRhoHi)) + f32(rhoLoTot * mag));

  const xObs = fma32(mRhoHi, sc.sn, f32(mRhoLo * sc.sn));
  const yObs = fma32(mRhoHi, sc.cs, f32(mRhoLo * sc.cs));
  const zObs = f32(zLayer + dz);

  return {
    xObs,
    yObs,
    zObs,
    xr: useVessel ? DISC_LAYER_CONSTANTS.V_XRING[st.sec] : f32(0.0),
    yr: useVessel ? DISC_LAYER_CONSTANTS.V_YRING[st.sec] : f32(0.0),
    // Diagnostics only (NEVER passed into decodeDiscLayerFP32!)
    _diag: { zLayer, rMaxHi: rMax.hi, rhoFrac, phiU, mag, dz },
  };
}

export function decodeDiscLayerFP32(obs, pbU, stepU, cfg, lens = DEFAULT_ACOUSTIC_LENS) {
  const { L, Kr, Kphi, useVessel = false } = cfg;
  const zMax = DISC_LAYER_CONSTANTS.Z_MAX_NORM;
  const dzStep = f32((2.0 * zMax) / (L - 1));
  const invDzStep = f32((L - 1) / (2.0 * zMax));

  // Step 1: Recover axial disc layer strictly from zObs and known acoustic phase
  const cosPhi = f32(Math.cos(lens.stroboscopicPhaseLockRad));
  const dz = f32(lens.epsAxialShift * cosPhi);
  const zMeas = f32(obs.zObs - dz);
  let layerRec = rintEven(fma32(f32(zMeas + zMax), invDzStep, f32(0.0)));
  if (layerRec < 0) layerRec = 0;
  else if (layerRec >= L) layerRec = L - 1;

  // Step 2: Recompute canonical disc plane z_l, sphere radius r_max(z_l), and lens magnification
  // STRICTLY from layerRec (never from hidden IDs)
  const zLayerRec = fma32(f32(layerRec), dzStep, f32(-zMax));
  const { mag } = evalAcousticLensTerms(zLayerRec, lens);
  const rMaxRec = eftSphereRadiusMax(zLayerRec);

  // Step 3: EFT radial norm sqrt(xObs^2 + yObs^2) using Pass H TwoProd + FastTwoSum + rsqrtNr
  const pxHi = f32(obs.xObs * obs.xObs);
  const pxLo = fma32(obs.xObs, obs.xObs, f32(-pxHi));
  const pyHi = f32(obs.yObs * obs.yObs);
  const pyLo = fma32(obs.yObs, obs.yObs, f32(-pyHi));
  const mxP = Math.max(pxHi, pyHi);
  const mnP = Math.min(pxHi, pyHi);
  const sR2 = f32(mxP + mnP);
  const r2Lo = f32(f32(mnP - f32(sR2 - mxP)) + f32(pxLo + pyLo));
  const r2Tot = Math.max(f32(sR2 + r2Lo), f32(1e-12));

  const invRObs = rsqrtNr32(r2Tot);
  const rObs0 = f32(r2Tot * invRObs);
  const rObs = fma32(f32(0.5 * invRObs), f32(fma32(f32(-rObs0), rObs0, sR2) + r2Lo), rObs0);

  // Step 4: Recover normalized in-disc radial ring k_r
  const denom = fma32(rMaxRec.hi, mag, f32(rMaxRec.lo * mag));
  const rhoFracMeas = f32(rObs / denom);
  const rhoMin = DISC_LAYER_CONSTANTS.RHO_MIN_FRAC;
  const invDrho = f32((Kr - 1) / (DISC_LAYER_CONSTANTS.RHO_MAX_FRAC - rhoMin));
  let ringRec = rintEven(f32(f32(rhoFracMeas - rhoMin) * invDrho));
  if (ringRec < 0) ringRec = 0;
  else if (ringRec >= Kr) ringRec = Kr - 1;

  // Step 5: Recover azimuthal phase using Pass H exact atan2U32FromInvNorm
  const phiMU = atan2U32FromInvNorm(obs.xObs, obs.yObs, invRObs);
  const omURec = evalLayerOmU32(zLayerRec);
  const diffU = (phiMU - ((pbU + Math.imul(stepU >>> 0, omURec)) >>> 0)) >>> 0;
  // Works for both power-of-2 and prime Kphi (exact rounding mod Kphi)
  let phiRec = Math.round((diffU / 4294967296.0) * Kphi) % Kphi;
  if (phiRec < 0) phiRec += Kphi;

  const secRec = useVessel ? decodeVesselSec(obs.xr, obs.yr) : 0;

  return {
    layer: layerRec,
    ring: ringRec,
    phi: phiRec,
    sec: secRec,
    zMeas,
    rhoFracMeas,
    phiMU,
  };
}

// ============================================================================
// 2. Deterministic Phase-Locked Fractal/Harmonic Point Cloud Materializer
//    - Generates M static stroboscopic points driven by the acoustic eigenmode.
//    - Stores ZERO additional independent bits (pure redundant spatial signature).
//    - Provides observation-only decode from noisy cloud points (SNR gain ~ sqrt(M)).
// ============================================================================
export function materializePhaseLockedCloud(obs, lens = DEFAULT_ACOUSTIC_LENS, cloudCfg = {}) {
  const k1 = cloudCfg.branch1 ?? 6;
  const k2 = cloudCfg.branch2 ?? 2;
  const scale1 = f32(cloudCfg.scale1 ?? 0.032);
  const scale2 = f32(cloudCfg.scale2 ?? 0.011);
  const phiLock = lens.stroboscopicPhaseLockRad;

  const points = [{ x: obs.xObs, y: obs.yObs, z: obs.zObs }];
  for (let i = 0; i < k1; i++) {
    const a1 = (2.0 * Math.PI * i) / k1 + phiLock;
    const dx1 = f32(scale1 * Math.cos(a1));
    const dy1 = f32(scale1 * Math.sin(a1));
    const dz1 = f32(0.5 * scale1 * Math.cos(3.0 * a1)); // sum over i=0..k1-1 == 0 for k1=6
    const p1x = f32(obs.xObs + dx1);
    const p1y = f32(obs.yObs + dy1);
    const p1z = f32(obs.zObs + dz1);
    points.push({ x: p1x, y: p1y, z: p1z });

    for (let j = 0; j < k2; j++) {
      const a2 = a1 + (Math.PI * (2 * j + 1)) / k2; // antipodal/symmetric sub-cluster -> zero mean offset
      const dx2 = f32(scale2 * Math.cos(a2));
      const dy2 = f32(scale2 * Math.sin(a2));
      const dz2 = f32(0.5 * scale2 * Math.sin(a2));
      points.push({
        x: f32(p1x + dx2),
        y: f32(p1y + dy2),
        z: f32(p1z + dz2),
      });
    }
  }
  return {
    points,
    pointsPerState: points.length,
    fractalLevels: 2,
    storedExtraIndependentBits: 0, // Explicitly 0: deterministic expansion of (xObs, yObs, zObs)
  };
}

export function decodeFromPointCloudObservation(noisyPoints, xr, yr, pbU, stepU, cfg, lens = DEFAULT_ACOUSTIC_LENS) {
  // Coherent zero-mean symmetry inversion: centroid recovers the exact primary observation
  // with noise variance reduced by 1 / M (amplitude SNR gain = sqrt(M))
  let sx = 0.0, sy = 0.0, sz = 0.0;
  const m = noisyPoints.length;
  for (let i = 0; i < m; i++) {
    sx += noisyPoints[i].x;
    sy += noisyPoints[i].y;
    sz += noisyPoints[i].z;
  }
  const estObs = {
    xObs: f32(sx / m),
    yObs: f32(sy / m),
    zObs: f32(sz / m),
    xr: f32(xr),
    yr: f32(yr),
  };
  return decodeDiscLayerFP32(estObs, pbU, stepU, cfg, lens);
}

// ============================================================================
// 3. Exact Prime-Grouped Chinese Remainder Theorem (CRT) Codec
//    - Supports pairwise coprime moduli (primes or prime powers)
//    - BigInt-exact Garner/Euclidean reconstruction + carry-free modular arithmetic
// ============================================================================
function gcdBig(a, b) {
  let x = a < 0n ? -a : a;
  let y = b < 0n ? -b : b;
  while (y !== 0n) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

function modInverseBig(a, m) {
  let t = 0n, newT = 1n;
  let r = m, newR = ((a % m) + m) % m;
  while (newR !== 0n) {
    const q = r / newR;
    [t, newT] = [newT, t - q * newT];
    [r, newR] = [newR, r - q * newR];
  }
  if (r !== 1n) throw new RangeError(`No modular inverse for ${a} mod ${m}`);
  return t < 0n ? t + m : t;
}

export function createPrimeGroupCRT(moduliNumbers) {
  const moduli = moduliNumbers.map((m) => BigInt(m));
  for (let i = 0; i < moduli.length; i++) {
    if (moduli[i] < 2n) throw new RangeError(`Modulus must be >= 2, got ${moduli[i]}`);
    for (let j = i + 1; j < moduli.length; j++) {
      if (gcdBig(moduli[i], moduli[j]) !== 1n) {
        throw new RangeError(`Moduli not pairwise coprime: gcd(${moduli[i]}, ${moduli[j]}) != 1`);
      }
    }
  }
  const M = moduli.reduce((acc, m) => acc * m, 1n);
  const terms = moduli.map((mi) => {
    const Mi = M / mi;
    const inv = modInverseBig(Mi, mi);
    return { mi, Mi, inv };
  });
  const bits = moduliNumbers.reduce((acc, m) => acc + Math.log2(m), 0);

  return {
    moduliNumbers: [...moduliNumbers],
    moduli,
    M,
    bits,
    toResidues(xBig) {
      const x = ((BigInt(xBig) % M) + M) % M;
      return moduli.map((mi) => Number(x % mi));
    },
    fromResidues(residues) {
      let acc = 0n;
      for (let i = 0; i < terms.length; i++) {
        const ri = BigInt(residues[i]) % terms[i].mi;
        acc = (acc + ri * terms[i].Mi * terms[i].inv) % M;
      }
      return acc;
    },
    addResidues(rA, rB) {
      return moduliNumbers.map((m, i) => (rA[i] + rB[i]) % m);
    },
    mulResidues(rA, rB) {
      return moduliNumbers.map((m, i) => Number((BigInt(rA[i]) * BigInt(rB[i])) % BigInt(m)));
    },
  };
}

// ============================================================================
// 4. Unified Single-Particle Prime-Grouped Disc-Layer Codec (12 B / 20 B FP32)
//    Maps a single integer state X in [0, m_z * m_rho * m_phi) via CRT onto
//    (layer, ring, phi) with carry-free modular residue arithmetic and ZERO
//    hidden arrays.
// ============================================================================
export function createPrimeDiscParticleCodec(options = {}) {
  // Default pairwise coprime primes safely within FP32 EFT margins:
  // m_z = 524287 (2^19 - 1, Mersenne prime)
  // m_rho = 262139 (prime < 2^18)
  // m_phi = 1048573 (prime < 2^20)
  // Product M = 144,111,636,780,016,821 -> 57.0000 exact independent bits in 12 B!
  const mZ = options.mZ ?? 524287;
  const mRho = options.mRho ?? 262139;
  const mPhi = options.mPhi ?? 1048573;
  const useVessel = options.useVessel ?? false;
  const lens = options.lens ?? DEFAULT_ACOUSTIC_LENS;
  const crt = createPrimeGroupCRT([mZ, mRho, mPhi]);
  const cfg = { L: mZ, Kr: mRho, Kphi: mPhi, useVessel };

  const residentBytes = useVessel ? 20 : 12;
  const vesselBits = useVessel ? Math.log2(12) : 0;

  return {
    cfg,
    crt,
    lens,
    footprint: {
      residentBytesPerParticle: residentBytes,
      sharedCodebookBytes: 128, // Only scalar lens/bounds constants + 12x2 ring floats (96 B)
      hiddenPerParticleArrays: 0,
      layerSelectionBits: Math.log2(mZ),
      inDiscRadialBits: Math.log2(mRho),
      inDiscAzimuthBits: Math.log2(mPhi),
      vesselSectorBits: vesselBits,
      simultaneousMultilayerExtraBits: 0,
      deterministicCloudExtraBits: 0,
      totalIndependentBits: crt.bits + vesselBits,
    },
    encodeState(xBig, sec, pbU, stepU) {
      const [layer, ring, phi] = crt.toResidues(xBig);
      return encodeDiscLayerFP32({ layer, ring, phi, sec: useVessel ? (sec % 12) : 0 }, pbU, stepU, cfg, lens);
    },
    decodeState(obs, pbU, stepU) {
      const rec = decodeDiscLayerFP32(obs, pbU, stepU, cfg, lens);
      const xRec = crt.fromResidues([rec.layer, rec.ring, rec.phi]);
      return { x: xRec, sec: rec.sec, residues: [rec.layer, rec.ring, rec.phi], raw: rec };
    },
  };
}

// Re-export Pass H helpers for direct baseline verification
export { loadFixturesFromDir, encodePassH, decodePassH };
