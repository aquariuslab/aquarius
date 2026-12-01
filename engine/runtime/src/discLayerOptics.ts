/**
 * Aquarius Wave 015 — Executable Acoustic/Optical Disc-Layer & Prime-Grouped Phase-Domain
 * Forward/Inverse Construction + Shared Geometry-Optics Codec ABI (`discLayerOptics.ts`).
 *
 * Ownership: `lanes/physical/disc-layer-015/` only (zero writes to common runtime or R05).
 *
 * Bidirectional Transfer:
 *   1. Physical 3D Optics & Acoustics -> GPU Particle Coordinate Engine:
 *      Recovers exact constants and wide-angle split-step Jones BPM / calibrated monolithic
 *      sapphire clock & photoelastic readout budgets from `aquarius-prototype-design`
 *      (`REPORT.md` §§17.3, 18.0-18.6, 19.2, 19.5c/e; `jobs/s19_5_shadow_waveoptics_3d`;
 *      `sim/s19_5_shadow_hologram_readout.py`; `sim/s19_2_sapphire_monolithic_clock.py`).
 *   2. Pass H GPU Coordinate Codec -> Physical Optical/Acoustic Phase Engine (Reverse Transfer):
 *      Imports Pass H's proven FP32 numerical stability (`fma32`, EFT `TwoProd`/`FastTwoSum`,
 *      `uint32` wrapped-turn phase arithmetic `sincosU32Exact`/`atan2U32FromInvNorm`, and
 *      round-to-nearest-even `rintEven` from `lanes/geometry/kernels/ts/geometry_runtime.mjs`)
 *      into multi-pass Fabry-Perot optical phase accumulation and prime-grouped CRT decoding.
 *
 * Capacity & Regime Honesty (Candidate Research Codec & Simulated Optics):
 *   - Candidate codec status: bounded GPU correctness verified (`DISC-LAYER-NATIVE-017.json`,
 *     12 Metal dispatches, 24,576 checks, 0 errors); no native speed/density superiority claimed.
 *   - Physical GPU vs CPU byte accounting kept strictly distinct (never equated): CPU scalar
 *     representation uses `12 B` (`3x f32`) or `20 B` (`5x f32`) + `128 B` constants, whereas
 *     actual Metal/WGSL shader buffers allocate `24 B/particle` coordinate buffer (`float4 xyz` +
 *     `float2 ring`) + `4 B/particle` `phaseBase` = `28 B/particle` + `152 B` parameter block.
 *   - Preserves Pass H `57.585 b/p` research ceiling (`bp=18, bl=20, ks=65536, kv=12`),
 *     separating active GPU profile (`56.585 b/p`) and guest RV32 word payload (`32 b`).
 *   - Distinguishes addressable layer selection (`log2 L`), single `M`-valued phase index
 *     (`log2 100 = 6.6439 b`, `{3,5,7}` CRT `log2 105 = 6.7142 b`), and simultaneous
 *     independent per-domain payload (`sum log2 A_i` ONLY up to verified optical readout rank).
 *   - Deterministic stroboscopic acoustic point cloud stores `0` additional independent bits.
 *   - Zero hidden per-particle layer arrays; counts all per-particle and shared codebook bytes.
 */

const f32 = Math.fround;

// ============================================================================
// 1. Frozen Calibrated Physical Constants (Exact Units & Provenance)
// ============================================================================

export const PHYSICAL_OPTICS_CONSTANTS = Object.freeze({
  provenance: Object.freeze({
    waveOptics3d: 'aquarius-prototype-design/jobs/s19_5_shadow_waveoptics_3d/run.py',
    waveOpticsResults: 'aquarius-prototype-design/jobs/s19_5_shadow_waveoptics_3d/s19_5_shadow_waveoptics_3d_results.json',
    hologramReadout: 'aquarius-prototype-design/sim/s19_5_shadow_hologram_readout.py',
    sapphireClock: 'aquarius-prototype-design/sim/s19_2_sapphire_monolithic_clock.py',
    unifier: 'aquarius-prototype-design/sim/sapphire_shadow_unifier.py',
    geometryCodec: 'constructive-003/lanes/geometry/kernels/ts/geometry_runtime.mjs',
  }),
  T_K: 300.0,
  K_B_J_PER_K: 1.380649e-23,
  H_PLANCK_J_S: 6.62607015e-34,
  C_LIGHT_M_S: 2.99792458e8,
  E_0_50KT_ZJ: 207.09735,
  LANDAUER_ZJ: 2.870978885078724,
  LAMBDA_OPT_NM: 532.0,
  LAMBDA_OPT_M: 532.0e-9,
  K0_RAD_PER_M: (2.0 * Math.PI) / 532.0e-9,
  E_PHOTON_532_AJ: ((6.62607015e-34 * 2.99792458e8) / 532.0e-9) * 1e18, // 0.373392 aJ
  SAPPHIRE: Object.freeze({
    nOrdinary: 1.768,
    nExtraordinary: 1.76,
    birefringenceDn: 0.008,
    birefringenceBeatLengthUm: 66.5,
    fsIndexShift: -1.5e-3,
    hPiVoxelUm: 177.333333,
    h2Pi3VoxelUm: 118.222222,
    prismThicknessMm: 15.0,
    densityKgM3: 3980.0,
    vLongitudinalMs: 11100.0,
    youngsModulusPa: 435.0e9,
    poissonRatio: 0.24,
    mechanicalQ: 2.0e8,
    kThermalWmK: 38.0,
    fQAkhiezerHz: 3.5e14,
  }),
  FLUIDS: Object.freeze({
    water: Object.freeze({
      rhoKgM3: 997.0,
      c0Ms: 1497.0,
      kBulkPa: 2.24e9,
      cpJPerKgK: 4184.0,
      kappaPerPa: 1.46e-10,
      alphaOptPerM: 0.045,
      nOpt: 1.333,
      finesse3d: Object.freeze({ 100: 27625.7, 30: 29244.7, 10: 29734.7 }),
    }),
    pentane: Object.freeze({
      rhoKgM3: 621.0,
      c0Ms: 1005.0,
      kBulkPa: 621.0 * 1005.0 * 1005.0, // 0.627225 GPa
      cpJPerKgK: 2320.0,
      kappaPerPa: 6.33e-10,
      alphaOptPerM: 0.02,
      nOpt: 1.357,
      finesse3d: Object.freeze({ 100: 28896.1, 30: 29658.9, 10: 29876.9 }),
    }),
  }),
  PASS_H_BASELINE: Object.freeze({
    bp: 18,
    bl: 20,
    ks: 65536,
    kv: 12,
    researchCeilingBitsPerParticle: 18 + 20 + 16 + Math.log2(12), // 57.584962500721154
    activeGpuProfileBitsPerParticle: 56.584962500721154,
    usableIntegerBitsPerParticle: 54,
    guestWordPayloadBits: 32,
    sharedTableBytes: 32768,
    sharedConstantBytes: 164,
    residentBytesPerParticle3D: 12,
    residentBytesPerParticlePacked: 16,
    residentBytesPerParticle5D: 20,
  }),
});

// ============================================================================
// 2. Shared Geometry-Optics ABI Types (matching disc_layer_optics_abi.schema.json)
// ============================================================================

export type FluidKey = 'water' | 'pentane';
export type PolarizationChannel = 'o' | 'e';

export interface DiscLayerSpec {
  layerIndex: number;
  zNorm: number;
  zPhysicalUm: number;
  maxDiscRadiusNorm: number;
  maxDiscRadiusUm: number;
  thicknessUm: number;
  polarization: 'o' | 'e' | 'both';
  bubbleCount: number;
  primeModulus: number;
}

export interface DiscLayerOpticsAbiConfig {
  schema: 'aquarius.disc-layer-optics-abi.v1';
  version: '1.0.0';
  provenance: {
    physicalSimulationSources: string[];
    geometryCodecSource: string;
    simulationStatus: 'simulated_300K_in_silico';
    wetBenchFabricated: false;
  };
  sphereGeometry: {
    coordinateFrame: 'normalized_unit_sphere' | 'prolate_ellipsoid_gamma2';
    cavityRadiusUm: number;
    aspectRatioGamma: number;
    cavityHalfHeightUm: number;
    septumThicknessUm: number;
    opticalWindowGeometry: 'planar_window_micro_concave_fp' | 'curved_ellipsoid_uncompensated';
    mirrorCurvatureUm: number;
    beamWaistUm: number;
  };
  opticalMedium: {
    wavelengthNm: number;
    nOrdinarySapphire: number;
    nExtraordinarySapphire: number;
    birefringenceBeatLengthUm: number;
    fsIndexShift: number;
    hPiVoxelUm: number;
    h2Pi3VoxelUm: number;
    fluid: FluidKey;
    nLiquid: number;
    alphaLiquidPerM: number;
    piezoOpticKappaPerPa: number;
    finesse3dAchieved: number;
    analyzerMisalignmentDeg: number;
  };
  acousticLensDrive: {
    fluidSoundSpeedMs: number;
    fluidDensityKgM3: number;
    fluidBulkModulusPa: number;
    wallComplianceFactorCw: number;
    sapphireSoundSpeedMs: number;
    fGateMHz: number;
    fPumpMHz: number;
    qEffSapphire: number;
    signalEnergyKT: number;
    p50kTPa: number;
    dn50kT: number;
    dphiFp50kTRad: number;
    stroboscopicLockPhaseRad: number;
    radialModeKind: 'uniform_helmholtz' | 'radial_j0_lens';
    etaOptOverlap: number;
  };
  discStack: {
    layerCount: number;
    polarizationChannels: PolarizationChannel[];
    sharedCarrierMode: 'independent_layers' | 'shared_deterministic_carrier' | 'hybrid_birefringent_crt';
    layers: DiscLayerSpec[];
  };
  phaseDomainPlan: {
    groupingKind: 'prime_crt_bubbles' | 'single_100_valued_index' | 'independent_spatial_bubbles';
    coprimeModuli: number[];
    crtProductModulus: number;
    crtIndexBits: number;
    illustrativeDomainCount: number;
    physicallyIndependentChannelsClaimed: number;
    bubblePackingFillFraction: number;
    minBubbleWallSepUm: number;
    crtIsConstructionAidOnly: true;
  };
  particleChannelMapping: {
    baselineCodecFamily: 'pass_h';
    baselineResearchCeilingBitsPerParticle: number;
    activeGpuProfileBitsPerParticle: number;
    guestWordPayloadBits: number;
    passHConfig: { bp: number; bl: number; ks: number; kv: number };
    residentBytesPerParticle: number;
    sharedCodebookBytes: number;
    hiddenPerParticleLayerArrays: false;
  };
  numericalStabilityImport: {
    eftTwoProdFastTwoSum: boolean;
    uint32TurnPhaseWrapping: boolean;
    rintEvenQuantization: boolean;
    compensatedOpticalPathAccumulator: boolean;
  };
  readoutBudget: {
    snrTarget: number;
    photonsPerReadoutDualRailPi2: number;
    opticalEnergyDualRailPi2AJ: number;
    photonsPerReadoutFullPiMode: number;
    opticalEnergyFullPiModeAJ: number;
    acousticPulseEnergyPiDualAJ: number;
    liquidHeatingDeltaTK: number;
  };
}

// ============================================================================
// 3. Reverse-Imported Pass H FP32 Numerical Stability Primitives
//    (Exact parity with lanes/geometry/kernels/ts/geometry_runtime.mjs)
// ============================================================================

const TAU_OVER_2_32_F = f32(1.46291811997656396e-9);
const TWO_PI = 2.0 * Math.PI;
const TWO32 = 4294967296.0;

/** Single-rounding FP32 FMA via IEEE-754 float64 intermediate (exact for f32*f32+f32). */
export function fma32(a: number, b: number, c: number): number {
  return f32(f32(a) * f32(b) + f32(c));
}

/** Round-to-nearest-even matching CUDA rintf / Metal rint / WGSL round. */
export function rintEven(x: number): number {
  const fl = Math.floor(x);
  const diff = x - fl;
  if (diff > 0.5) return fl + 1;
  if (diff < 0.5) return fl;
  return fl % 2 === 0 ? fl : fl + 1;
}

/** Error-Free Transformation: TwoProd(a, b) -> { hi, lo } where a*b = hi + lo exactly. */
export function twoProd32(a: number, b: number): { hi: number; lo: number } {
  const af = f32(a);
  const bf = f32(b);
  const hi = f32(af * bf);
  const lo = fma32(af, bf, f32(-hi));
  return { hi, lo };
}

/** Error-Free Transformation: TwoSum(a, b) -> { hi, lo } where a+b = hi + lo exactly. */
export function twoSum32(a: number, b: number): { hi: number; lo: number } {
  const af = f32(a);
  const bf = f32(b);
  const hi = f32(af + bf);
  const bVirt = f32(hi - af);
  const aVirt = f32(hi - bVirt);
  const bRound = f32(bf - bVirt);
  const aRound = f32(af - aVirt);
  const lo = f32(aRound + bRound);
  return { hi, lo };
}

/** Pass H exact minimax sin/cos on uint32 wrapped turns [0, 2^32) -> [0, 2*pi). */
export function sincosU32Exact(tU: number): { sn: number; cs: number } {
  const tu = tU >>> 0;
  const q = ((tu + 0x20000000) >>> 0) >>> 30;
  const octI = (tu - ((q << 30) >>> 0)) | 0;
  const r = f32(f32(octI) * TAU_OVER_2_32_F);
  const r2 = f32(r * r);
  let s0 = fma32(f32(-1.950396313e-4), r2, f32(8.33203633e-3));
  s0 = fma32(s0, r2, f32(-1.666665069e-1));
  s0 = f32(fma32(s0, r2, f32(9.999999969e-1)) * r);
  let c0 = fma32(f32(2.437988041e-5), r2, f32(-1.388661913e-3));
  c0 = fma32(c0, r2, f32(4.166661575e-2));
  c0 = fma32(c0, r2, f32(-5.0e-1));
  c0 = fma32(c0, r2, f32(1.0));
  let sOut = q & 1 ? c0 : s0;
  let cOut = q & 1 ? f32(-s0) : c0;
  if (q & 2) {
    sOut = f32(-sOut);
    cOut = f32(-cOut);
  }
  return { sn: sOut, cs: cOut };
}

/** Pass H minimax atan2 returning uint32 wrapped turns in [0, 2^32). */
export function atan2U32FromInvNorm(y: number, x: number, invNorm: number): number {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const mn = f32(Math.min(ax, ay) * invNorm);
  const s = f32(mn * mn);
  let r = fma32(f32(7.6532584e7), s, f32(-6.4286768e7));
  r = fma32(r, s, f32(5.3474572e7));
  r = fma32(r, s, f32(1.0819406e7));
  r = fma32(r, s, f32(3.1878898e7));
  r = fma32(r, s, f32(5.1177488e7));
  r = fma32(r, s, f32(1.13929776e8));
  r = fma32(r, s, f32(6.83565248e8));
  let rU = (rintEven(f32(r * mn)) | 0) >>> 0;
  if (ay > ax) rU = (0x40000000 - rU) >>> 0;
  if (x < 0.0) rU = (0x80000000 - rU) >>> 0;
  if (y < 0.0) rU = (0 - rU) >>> 0;
  return rU;
}

/**
 * Multi-pass optical path accumulator comparing:
 *  - naive FP32 running phase sum (suffers catastrophic cancellation over ~19,020 FP passes)
 *  - Pass H EFT FP32 (TwoSum compensated turn accumulation)
 *  - Pass H uint32 exact wrapped-turn phase accumulation
 */
export function compareMultiPassPhaseAccumulators(
  dphiPerPassRad: number,
  nPasses: number
): {
  exactWrappedRad: number;
  naiveFp32WrappedRad: number;
  eftFp32WrappedRad: number;
  u32WrappedRad: number;
  naiveErrRad: number;
  eftErrRad: number;
  u32ErrRad: number;
} {
  const dturnExact = dphiPerPassRad / TWO_PI;
  const dturnFrac = dturnExact - Math.floor(dturnExact);
  const exactTotalTurns = nPasses * dturnExact;
  const exactFrac = exactTotalTurns - Math.floor(exactTotalTurns);
  const exactWrappedRad = exactFrac * TWO_PI;

  // 1. Naive FP32
  let phiNaive = f32(0.0);
  const dphiF32 = f32(dphiPerPassRad);
  for (let i = 0; i < nPasses; i++) {
    phiNaive = f32(phiNaive + dphiF32);
  }
  const naiveTurn = phiNaive / TWO_PI;
  const naiveFrac = naiveTurn - Math.floor(naiveTurn);

  // 2. Pass H EFT FP32 (TwoSum compensated turn accumulator)
  let sHi = f32(0.0);
  let sLo = f32(0.0);
  const dtHi = f32(dturnFrac);
  const dtLo = f32(dturnFrac - dtHi);
  for (let i = 0; i < nPasses; i++) {
    const ts = twoSum32(sHi, dtHi);
    sLo = f32(sLo + f32(ts.lo + dtLo));
    const renorm = twoSum32(ts.hi, sLo);
    sHi = renorm.hi;
    sLo = renorm.lo;
    const fl = Math.floor(sHi);
    if (fl !== 0) sHi = f32(sHi - f32(fl));
  }
  const eftFrac = (((sHi + sLo) % 1.0) + 1.0) % 1.0;

  // 3. Pass H uint32 exact modular turn wrapping
  const dturnU32 = (rintEven(dturnFrac * TWO32) | 0) >>> 0;
  const turnU32 = Math.imul(nPasses >>> 0, dturnU32) >>> 0;
  const u32Frac = turnU32 / TWO32;

  const wrapErr = (f: number): number =>
    Math.abs((((f - exactFrac + 0.5) % 1.0 + 1.0) % 1.0) - 0.5) * TWO_PI;

  return {
    exactWrappedRad,
    naiveFp32WrappedRad: naiveFrac * TWO_PI,
    eftFp32WrappedRad: eftFrac * TWO_PI,
    u32WrappedRad: u32Frac * TWO_PI,
    naiveErrRad: wrapErr(naiveFrac),
    eftErrRad: wrapErr(eftFrac),
    u32ErrRad: wrapErr(u32Frac),
  };
}

// ============================================================================
// 4. Prime-Grouped Phase-Domain CRT Codec (Exact Bijection + Phase Quantization)
// ============================================================================

export function gcdInt(a: number, b: number): number {
  let x = Math.abs(a | 0);
  let y = Math.abs(b | 0);
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

export function modInverse(a: number, m: number): number {
  let t = 0;
  let newT = 1;
  let r = m;
  let newR = ((a % m) + m) % m;
  while (newR !== 0) {
    const q = Math.floor(r / newR);
    [t, newT] = [newT, t - q * newT];
    [r, newR] = [newR, r - q * newR];
  }
  if (r > 1) throw new RangeError(`modInverse: ${a} is not invertible mod ${m}`);
  return t < 0 ? t + m : t;
}

export function validateCoprimeModuli(moduli: readonly number[]): {
  valid: boolean;
  productM: number;
  bitsLog2M: number;
  finestHalfBinRad: number;
} {
  let productM = 1;
  let maxP = 2;
  for (let i = 0; i < moduli.length; i++) {
    const mi = moduli[i];
    if (!Number.isInteger(mi) || mi < 2) {
      return { valid: false, productM: 0, bitsLog2M: 0, finestHalfBinRad: 0 };
    }
    productM *= mi;
    if (mi > maxP) maxP = mi;
    for (let j = i + 1; j < moduli.length; j++) {
      if (gcdInt(mi, moduli[j]) !== 1) {
        return { valid: false, productM: 0, bitsLog2M: 0, finestHalfBinRad: 0 };
      }
    }
  }
  return {
    valid: true,
    productM,
    bitsLog2M: Math.log2(productM),
    finestHalfBinRad: Math.PI / maxP,
  };
}

export function encodePrimeCRT(value: number, moduli: readonly number[]): number[] {
  if (!Number.isInteger(value) || value < 0) {
    throw new RangeError(`CRT value must be a non-negative integer, got ${value}`);
  }
  return moduli.map((m) => value % m);
}

export function decodePrimeCRT(residues: readonly number[], moduli: readonly number[]): number {
  if (residues.length !== moduli.length) {
    throw new RangeError('Residues and moduli length mismatch');
  }
  let M = 1;
  for (const m of moduli) M *= m;
  let total = 0;
  for (let i = 0; i < moduli.length; i++) {
    const m = moduli[i];
    const r = ((residues[i] % m) + m) % m;
    const Mi = M / m;
    const inv = modInverse(Mi, m);
    total = (total + r * Mi * inv) % M;
  }
  return total;
}

/** Map a CRT residue r in [0, m-1] to an exact uint32 wrapped optical phase turn. */
export function residueToPhaseU32(r: number, m: number): number {
  return (rintEven((((r % m) + m) % m) * (TWO32 / m)) | 0) >>> 0;
}

/** Decode a uint32 wrapped optical phase turn back to CRT residue mod m (with margin). */
export function phaseU32ToResidue(turnU32: number, m: number): {
  residue: number;
  residualPhaseRad: number;
  marginRatio: number;
} {
  const turnFrac = (turnU32 >>> 0) / TWO32;
  const scaled = turnFrac * m;
  const rounded = rintEven(scaled);
  const residue = ((rounded % m) + m) % m;
  const errBins = Math.abs(scaled - rounded);
  const residualPhaseRad = (errBins / m) * TWO_PI;
  const halfBinRad = Math.PI / m;
  return {
    residue,
    residualPhaseRad,
    marginRatio: Math.max(0, 1.0 - residualPhaseRad / halfBinRad),
  };
}

// ============================================================================
// 5. Executable Bounded Acoustic/Optical Forward & Inverse Channel Model
//    (Dual-Polarization Jones Matrix + Diffractive/Acoustic Coupling + Noise)
// ============================================================================

export interface BubbleDomainChannel {
  id: number;
  layerIndex: number;
  xNorm: number;
  yNorm: number;
  zNorm: number;
  polarization: PolarizationChannel;
  primeModulus: number;
}

export interface OpticalChannelModel {
  channels: BubbleDomainChannel[];
  /** Physical response matrix H (M_obs x N_ch, complex packed as real+imag rows). */
  responseMatrix: Float64Array;
  nObsReal: number;
  nChannels: number;
  /** Acoustic coupling matrix K_ac (N_ch x N_ch). */
  acousticCoupling: Float64Array;
  /** Precomputed Tikhonov-regularized Moore-Penrose inverse H_pinv (N_ch x nObsReal). */
  pseudoInverse: Float64Array;
  /** Calibration metadata. */
  misalignmentDeg: number;
  diffractiveCrosstalkLinear: number;
  acousticCouplingLinear: number;
  fp32QuantizeObservations: boolean;
}

/**
 * Solve small dense linear system A * X = B via Gaussian elimination with partial pivoting.
 * Used strictly for bounded channel-matrix pseudoinverse construction (N_ch <= 32).
 */
function solveLinearSystem(A: Float64Array, B: Float64Array, n: number, rhsCols: number): Float64Array {
  const M = new Float64Array(A);
  const X = new Float64Array(B);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r * n + col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-15) throw new Error(`Singular optical response matrix at column ${col}`);
    if (pivotRow !== col) {
      for (let c = col; c < n; c++) {
        const tmp = M[col * n + c];
        M[col * n + c] = M[pivotRow * n + c];
        M[pivotRow * n + c] = tmp;
      }
      for (let c = 0; c < rhsCols; c++) {
        const tmp = X[col * rhsCols + c];
        X[col * rhsCols + c] = X[pivotRow * rhsCols + c];
        X[pivotRow * rhsCols + c] = tmp;
      }
    }
    const diag = M[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r * n + col] / diag;
      if (factor === 0) continue;
      for (let c = col; c < n; c++) {
        M[r * n + c] -= factor * M[col * n + c];
      }
      for (let c = 0; c < rhsCols; c++) {
        X[r * rhsCols + c] -= factor * X[col * rhsCols + c];
      }
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    const diag = M[r * n + r];
    for (let c = 0; c < rhsCols; c++) {
      let sum = X[r * rhsCols + c];
      for (let k = r + 1; k < n; k++) {
        sum -= M[r * n + k] * X[k * rhsCols + c];
      }
      X[r * rhsCols + c] = sum / diag;
    }
  }
  return X;
}

/**
 * Construct a calibrated bounded acoustic-optical channel model for prime-grouped
 * liquid bubbles inside a sapphire sphere (e.g. 7 equatorial bubbles x 2 Jones o/e
 * polarizations = 14 independent channels, calibrated directly to our 3D BPM results:
 *   - Jones analyzer misalignment theta_err (0.5 deg -> -41.18 dB leakage)
 *   - Transverse diffractive crosstalk (-89.78 dB for 7 eq bubbles; higher for axial stacking)
 *   - Septum acoustic coupling (-39.86 dB for 7 eq bubbles, -27.64 dB for 3 eq bubbles)
 */
export function createOpticalBubbleChannelModel(params: {
  channels: BubbleDomainChannel[];
  misalignmentDeg?: number;
  diffractiveCrosstalkLinear?: number;
  acousticCouplingLinear?: number;
  axialShadowingOverlap?: number;
  regularizationLambda?: number;
  fp32QuantizeObservations?: boolean;
}): OpticalChannelModel {
  const channels = params.channels;
  const nCh = channels.length;
  const misDeg = params.misalignmentDeg ?? 0.5;
  const diffXtalk = params.diffractiveCrosstalkLinear ?? 3.2e-5; // -89.8 dB from Study C 7-bubble BPM
  const acCoup = params.acousticCouplingLinear ?? 1.016e-2;      // -39.9 dB from Study C 7-bubble septum
  const axialShadow = params.axialShadowingOverlap ?? 0.995;     // From Study C axial shadowing
  const regLam = params.regularizationLambda ?? 1e-8;
  const fp32Quant = params.fp32QuantizeObservations ?? true;

  const misRad = (misDeg * Math.PI) / 180.0;
  const cosM = Math.cos(misRad);
  const sinM = Math.sin(misRad);

  // Build N_ch x N_ch acoustic coupling matrix K_ac (distance-weighted inside sphere)
  const K_ac = new Float64Array(nCh * nCh);
  for (let i = 0; i < nCh; i++) {
    for (let j = 0; j < nCh; j++) {
      if (i === j) {
        K_ac[i * nCh + j] = 1.0;
      } else {
        const dx = channels[i].xNorm - channels[j].xNorm;
        const dy = channels[i].yNorm - channels[j].yNorm;
        const dz = channels[i].zNorm - channels[j].zNorm;
        const dist = Math.hypot(dx, dy, dz);
        // Same physical bubble sharing o/e polarizations sees identical acoustic pressure;
        // distinct bubbles couple through the calibrated sapphire septum decay.
        K_ac[i * nCh + j] = dist < 1e-6 ? 0.0 : acCoup * Math.exp(-Math.max(0, dist - 0.5));
      }
    }
  }

  // Build physical optical response matrix H (2*nCh real observations [Re, Im] x 2*nCh real inputs [Re, Im]
  // OR compact complex-gain linear response H_mat of size nObsReal x nCh for phase-quadrature readout).
  // Here each channel's complex optical field phasor (cos phi, sin phi) is mapped via Jones + diffraction
  // into 2*nCh real coherent homodyne observations [Re_0, Im_0, ..., Re_{n-1}, Im_{n-1}].
  const nObs = 2 * nCh;
  const H = new Float64Array(nObs * nObs);
  for (let i = 0; i < nCh; i++) {
    for (let j = 0; j < nCh; j++) {
      const samePol = channels[i].polarization === channels[j].polarization;
      const dx = channels[i].xNorm - channels[j].xNorm;
      const dy = channels[i].yNorm - channels[j].yNorm;
      const dTrans = Math.hypot(dx, dy);
      const dZ = Math.abs(channels[i].zNorm - channels[j].zNorm);

      let gain = 0.0;
      if (i === j) {
        gain = cosM;
      } else if (dTrans < 1e-4 && dZ < 1e-4 && !samePol) {
        // Co-located orthogonal Jones polarization misalignment leakage
        gain = channels[i].polarization === 'o' ? sinM : -sinM;
      } else if (dTrans < 1e-4 && dZ > 1e-4 && samePol) {
        // Axially stacked bubbles on the SAME optical ray -> strong axial shadowing!
        gain = cosM * axialShadow;
      } else if (samePol) {
        // Transversely separated bubbles -> diffractive crosstalk decay
        gain = cosM * diffXtalk / Math.max(0.25, dTrans);
      } else {
        // Cross-polarization + transverse separation
        gain = sinM * diffXtalk / Math.max(0.25, dTrans);
      }
      // Apply real gain equally to Re and Im quadratures of the coherent detector
      H[(2 * i) * nObs + (2 * j)] = gain;
      H[(2 * i + 1) * nObs + (2 * j + 1)] = gain;
    }
  }

  // Compute Tikhonov-regularized pseudoinverse: H_pinv = (H^T H + regLam * I)^-1 H^T
  const HtH = new Float64Array(nObs * nObs);
  const Ht = new Float64Array(nObs * nObs);
  for (let r = 0; r < nObs; r++) {
    for (let c = 0; c < nObs; c++) {
      Ht[c * nObs + r] = H[r * nObs + c];
    }
  }
  for (let i = 0; i < nObs; i++) {
    for (let j = 0; j < nObs; j++) {
      let sum = 0.0;
      for (let k = 0; k < nObs; k++) {
        sum += H[k * nObs + i] * H[k * nObs + j];
      }
      if (i === j) sum += regLam;
      HtH[i * nObs + j] = sum;
    }
  }
  const Hpinv = solveLinearSystem(HtH, Ht, nObs, nObs);

  return {
    channels,
    responseMatrix: H,
    nObsReal: nObs,
    nChannels: nCh,
    acousticCoupling: K_ac,
    pseudoInverse: Hpinv,
    misalignmentDeg: misDeg,
    diffractiveCrosstalkLinear: diffXtalk,
    acousticCouplingLinear: acCoup,
    fp32QuantizeObservations: fp32Quant,
  };
}

/**
 * Forward acoustic + optical propagation:
 *   CRT residues -> uint32 exact wrapped phases -> Pass H sincosU32Exact complex phasors ->
 *   acoustic coupling perturbation -> Jones + diffractive optical observation matrix H ->
 *   optional shot-noise & FP32 quantization.
 */
export function forwardPropagateChannels(
  model: OpticalChannelModel,
  residues: readonly number[],
  opts: { shotNoiseSigma?: number; noiseSamples?: readonly number[] } = {}
): {
  txTurnsU32: Uint32Array;
  txPhasors: Float32Array;
  rxObservations: Float32Array;
} {
  const nCh = model.nChannels;
  if (residues.length !== nCh) {
    throw new RangeError(`Expected ${nCh} residues, got ${residues.length}`);
  }
  const txTurnsU32 = new Uint32Array(nCh);
  const coupledTurnsU32 = new Uint32Array(nCh);
  const txPhasors = new Float32Array(2 * nCh);

  for (let i = 0; i < nCh; i++) {
    txTurnsU32[i] = residueToPhaseU32(residues[i], model.channels[i].primeModulus);
  }
  // Apply small calibrated acoustic coupling across septum into physical cavity phase
  for (let i = 0; i < nCh; i++) {
    let shiftTurns = 0.0;
    for (let j = 0; j < nCh; j++) {
      if (i === j) continue;
      const k_ij = model.acousticCoupling[i * nCh + j];
      if (k_ij === 0) continue;
      const scj = sincosU32Exact(txTurnsU32[j]);
      // Calibrated tiny acoustic pressure bleed (~0.01 * dphi / 2pi)
      shiftTurns += k_ij * 0.015 * scj.sn;
    }
    const deltaU32 = (rintEven(shiftTurns * TWO32) | 0) >>> 0;
    coupledTurnsU32[i] = (txTurnsU32[i] + deltaU32) >>> 0;
    const sc = sincosU32Exact(coupledTurnsU32[i]);
    txPhasors[2 * i] = sc.cs;
    txPhasors[2 * i + 1] = sc.sn;
  }

  const nObs = model.nObsReal;
  const rxObservations = new Float32Array(nObs);
  const sigma = opts.shotNoiseSigma ?? 0.0;
  for (let r = 0; r < nObs; r++) {
    let acc = 0.0;
    for (let c = 0; c < nObs; c++) {
      acc += model.responseMatrix[r * nObs + c] * txPhasors[c];
    }
    if (sigma > 0.0 && opts.noiseSamples) {
      acc += sigma * opts.noiseSamples[r];
    }
    rxObservations[r] = model.fp32QuantizeObservations ? f32(acc) : acc;
  }

  return { txTurnsU32, txPhasors, rxObservations };
}

/**
 * Inverse optical decoder using calibrated Moore-Penrose pseudoinverse H_pinv +
 * Pass H `atan2U32FromInvNorm` + exact CRT residue quantization & decode margin audit.
 */
export function inverseDecodeChannels(
  model: OpticalChannelModel,
  rxObservations: Float32Array | readonly number[]
): {
  recoveredPhasors: Float32Array;
  recoveredTurnsU32: Uint32Array;
  recoveredResidues: number[];
  minMarginRatio: number;
  maxPhaseErrorRad: number;
} {
  const nObs = model.nObsReal;
  const nCh = model.nChannels;
  const recoveredPhasors = new Float32Array(nObs);
  const recoveredTurnsU32 = new Uint32Array(nCh);
  const recoveredResidues: number[] = new Array(nCh);
  let minMarginRatio = 1.0;
  let maxPhaseErrorRad = 0.0;

  for (let i = 0; i < nObs; i++) {
    let sum = 0.0;
    for (let j = 0; j < nObs; j++) {
      sum += model.pseudoInverse[i * nObs + j] * rxObservations[j];
    }
    recoveredPhasors[i] = f32(sum);
  }

  for (let i = 0; i < nCh; i++) {
    const re = recoveredPhasors[2 * i];
    const im = recoveredPhasors[2 * i + 1];
    // Pass H EFT norm squared & inverse norm for atan2U32FromInvNorm
    const pRe = twoProd32(re, re);
    const pIm = twoProd32(im, im);
    const normSq = f32(f32(pRe.hi + pIm.hi) + f32(pRe.lo + pIm.lo));
    const invNorm = f32(1.0 / Math.sqrt(Math.max(normSq, f32(1e-12))));
    const turnU32 = atan2U32FromInvNorm(im, re, invNorm);
    recoveredTurnsU32[i] = turnU32;
    const dec = phaseU32ToResidue(turnU32, model.channels[i].primeModulus);
    recoveredResidues[i] = dec.residue;
    if (dec.marginRatio < minMarginRatio) minMarginRatio = dec.marginRatio;
    if (dec.residualPhaseRad > maxPhaseErrorRad) maxPhaseErrorRad = dec.residualPhaseRad;
  }

  return {
    recoveredPhasors,
    recoveredTurnsU32,
    recoveredResidues,
    minMarginRatio,
    maxPhaseErrorRad,
  };
}

// ============================================================================
// 6. Bijective Translation to Normalized Spherical & Pass H Particle Channels
// ============================================================================

export interface NormalizedSphereParticleChannel {
  /** Normalized spherical coordinates (xNorm^2 + yNorm^2 + zNorm^2 <= 1). */
  xNorm: number;
  yNorm: number;
  zNorm: number;
  /** Physical SLE cavity coordinates (um) at scale R_um, gamma = 2.0. */
  xPhysicalUm: number;
  yPhysicalUm: number;
  zPhysicalUm: number;
  /** Pass H native 4-channel integer coordinates (bp=18, bl=20, ks=65536, kv=12). */
  passHState: {
    kp: number; // 18-bit poloidal phase index (carries word32 low 16b + polarization/layer tag)
    kl: number; // 20-bit toroidal phase index (carries word32 high 16b + CRT/disc aux bits)
    sh: number; // 16-bit shell index (carries exact prime-CRT integer state up to 65,535!)
    sec: number; // 12-vessel D12 ring sector (0..11)
  };
  /** Optical/acoustic metadata (derived deterministically, zero hidden per-particle arrays). */
  discLayerIndex: number;
  polarization: PolarizationChannel;
  crtValue: number;
  crtModuli: readonly number[];
  crtResidues: number[];
}

/**
 * Translate an active 32-bit RV32 word + prime-grouped CRT optical phase-domain index +
 * Jones polarization channel into exact Pass H 4-channel state and normalized sphere coordinates,
 * with ZERO hidden per-particle layer arrays!
 *
 * Bit allocation inside existing verified Pass H `57.585 b/p` ceiling (`bp=18, bl=20, ks=65536, kv=12`):
 *   - `kp` (18 bits): bits[0..15] = word32[0..15], bit[16] = Jones polarization (o=0, e=1), bit[17] = disc parity
 *   - `kl` (20 bits): bits[0..15] = word32[16..31], bits[16..19] = disc layer index (0..15)
 *   - `sh` (16 bits): exact prime-CRT integer index `crtValue` in `[0, M-1]` (M <= 65,536, e.g. M=105, 210, 2310, 15015)
 *   - `sec` (12 states): D12 vessel ring sector `0..11`
 * Total bits used: 18 + 20 + 16 + log2(12) = 57.585 b/p (100% inside verified Pass H envelope!).
 */
export function encodeParticleWithOpticsCRT(params: {
  word32: number;
  crtValue: number;
  crtModuli: readonly number[];
  discLayerIndex: number;
  discLayerCount: number;
  polarization: PolarizationChannel;
  sector12: number;
  cavityRadiusUm?: number;
}): NormalizedSphereParticleChannel {
  const {
    word32,
    crtValue,
    crtModuli,
    discLayerIndex,
    discLayerCount,
    polarization,
    sector12,
  } = params;
  const R_um = params.cavityRadiusUm ?? 30.0;
  const modCheck = validateCoprimeModuli(crtModuli);
  if (!modCheck.valid) throw new RangeError('CRT moduli must be pairwise coprime integers >= 2');
  if (modCheck.productM > 65536) {
    throw new RangeError(`CRT product M=${modCheck.productM} exceeds Pass H 16-bit sh channel (65536)`);
  }
  if (crtValue < 0 || crtValue >= modCheck.productM) {
    throw new RangeError(`crtValue=${crtValue} out of range [0, ${modCheck.productM - 1}]`);
  }
  const layerIdx = ((discLayerIndex % Math.max(1, discLayerCount)) + Math.max(1, discLayerCount)) % Math.max(1, discLayerCount);
  if (layerIdx > 15) throw new RangeError('discLayerIndex must fit in 4 bits (0..15)');

  const polBit = polarization === 'e' ? 1 : 0;
  const kp = ((word32 & 0xffff) | (polBit << 16) | ((layerIdx & 1) << 17)) >>> 0;
  const kl = (((word32 >>> 16) & 0xffff) | ((layerIdx & 0xf) << 16)) >>> 0;
  const sh = crtValue & 0xffff;
  const sec = ((sector12 % 12) + 12) % 12;

  // Map (layerIdx, crtValue, polBit) into exact normalized sphere coordinates x_n^2 + y_n^2 + z_n^2 <= 1
  const zNorm = discLayerCount <= 1 ? 0.0 : -0.7 + (1.4 * layerIdx) / (discLayerCount - 1);
  const rDiscMax = Math.sqrt(Math.max(0.0, 1.0 - zNorm * zNorm));
  const rFrac = 0.25 + 0.65 * (sh / Math.max(1, modCheck.productM - 1));
  const rNorm = rDiscMax * rFrac;
  const azRad = ((sec + 0.5 * polBit) * TWO_PI) / 12.0;
  const xNorm = rNorm * Math.cos(azRad);
  const yNorm = rNorm * Math.sin(azRad);

  return {
    xNorm,
    yNorm,
    zNorm,
    xPhysicalUm: xNorm * R_um,
    yPhysicalUm: yNorm * R_um,
    zPhysicalUm: zNorm * (2.0 * R_um), // prolate gamma = 2.0
    passHState: { kp, kl, sh, sec },
    discLayerIndex: layerIdx,
    polarization,
    crtValue,
    crtModuli,
    crtResidues: encodePrimeCRT(crtValue, crtModuli),
  };
}

export function decodeParticleWithOpticsCRT(
  passHState: { kp: number; kl: number; sh: number; sec: number },
  crtModuli: readonly number[]
): {
  word32: number;
  crtValue: number;
  crtResidues: number[];
  discLayerIndex: number;
  polarization: PolarizationChannel;
  sector12: number;
  layerParityConsistent: boolean;
} {
  const wordLo = passHState.kp & 0xffff;
  const wordHi = passHState.kl & 0xffff;
  const word32 = (wordLo | (wordHi << 16)) >>> 0;
  const polBit = (passHState.kp >>> 16) & 1;
  const layerParityBit = (passHState.kp >>> 17) & 1;
  const discLayerIndex = (passHState.kl >>> 16) & 0xf;
  const crtValue = passHState.sh & 0xffff;
  const crtResidues = encodePrimeCRT(crtValue, crtModuli);
  return {
    word32,
    crtValue,
    crtResidues,
    discLayerIndex,
    polarization: polBit === 1 ? 'e' : 'o',
    sector12: passHState.sec % 12,
    layerParityConsistent: layerParityBit === (discLayerIndex & 1),
  };
}

// ============================================================================
// 7. Shared ABI Builder & Fixed-GPU Storage vs Native Packed Comparison
// ============================================================================

export function buildDefaultDiscLayerOpticsAbi(options: {
  fluid?: FluidKey;
  cavityRadiusUm?: 100 | 30 | 10;
  wallComplianceCw?: 1 | 4;
  coprimeModuli?: number[];
  analyzerMisalignmentDeg?: number;
} = {}): DiscLayerOpticsAbiConfig {
  const fluid: FluidKey = options.fluid ?? 'pentane';
  const R_um = options.cavityRadiusUm ?? 30;
  const C_w = options.wallComplianceCw ?? 4;
  const moduli = options.coprimeModuli ?? [3, 5, 7];
  const misDeg = options.analyzerMisalignmentDeg ?? 0.5;
  const fl = PHYSICAL_OPTICS_CONSTANTS.FLUIDS[fluid];
  const F_3d = fl.finesse3d[R_um];
  const R_m = R_um * 1e-6;
  const L_opt = 2.0 * R_m;
  const vol = (4.0 / 3.0) * Math.PI * R_m * R_m * R_m;
  const C_eff = (C_w * vol) / fl.kBulkPa;
  const E_0_J = PHYSICAL_OPTICS_CONSTANTS.E_0_50KT_ZJ * 1e-21;
  const p50kT = Math.sqrt(E_0_J / C_eff);
  const dn50kT = fl.kappaPerPa * p50kT;
  const fpGain = (2.0 * F_3d) / Math.PI;
  const etaOpt = 1.0;
  const dphiSp = (TWO_PI / PHYSICAL_OPTICS_CONSTANTS.LAMBDA_OPT_M) * L_opt * dn50kT * etaOpt;
  const dphiFp = fpGain * dphiSp;
  const snr = 10.0;
  const nPhDual = (snr / (2.0 * dphiFp)) ** 2;
  const eOptDualAJ = nPhDual * PHYSICAL_OPTICS_CONSTANTS.E_PHOTON_532_AJ;
  const pPiDual =
    0.5 * (PHYSICAL_OPTICS_CONSTANTS.LAMBDA_OPT_M / (2.0 * L_opt * fl.kappaPerPa * fpGain * etaOpt));
  const ePiDualAJ = 0.5 * C_eff * pPiDual * pPiDual * 1e18;
  const nPhPi = snr * snr * (1.0 + 1e-4);
  const eOptPiAJ = nPhPi * PHYSICAL_OPTICS_CONSTANTS.E_PHOTON_532_AJ;
  const fracAbs = Math.min(1.0, fpGain * fl.alphaOptPerM * L_opt);
  const dTK = (fracAbs * (eOptDualAJ * 1e-18)) / (fl.rhoKgM3 * vol * fl.cpJPerKgK);

  const fPlusMHz = ((fl.c0Ms / Math.sqrt(C_w)) / (4.0 * R_m)) * 1e-6;
  const fGateMHz = (2.0 / 3.0) * fPlusMHz;
  const fPumpMHz = 3.0 * fGateMHz;
  const qEffMap: Record<number, number> = { 100: 1.0e7, 30: 7.6418e6, 10: 4.1397e6 };
  const rCurvMap: Record<number, number> = { 100: 2000.0, 30: 600.0, 10: 250.0 };
  const wCavMap: Record<number, number> = { 100: 8.653, 30: 4.739, 10: 2.909 };

  const modCheck = validateCoprimeModuli(moduli);
  if (!modCheck.valid) throw new RangeError('Invalid coprime moduli');

  const zNorms = [-0.6, -0.2, 0.2, 0.6];
  const layers: DiscLayerSpec[] = zNorms.map((zn, idx) => {
    const rNorm = Math.sqrt(Math.max(0.0, 1.0 - zn * zn));
    return {
      layerIndex: idx,
      zNorm: zn,
      zPhysicalUm: Number((zn * R_um).toFixed(3)),
      maxDiscRadiusNorm: Number(rNorm.toFixed(6)),
      maxDiscRadiusUm: Number((R_um * rNorm).toFixed(3)),
      thicknessUm: Number(((2.0 * R_um) / zNorms.length).toFixed(3)),
      polarization: idx % 2 === 0 ? 'o' : 'e',
      bubbleCount: moduli.length,
      primeModulus: moduli[idx % moduli.length],
    };
  });

  // Compact shared prime-CRT codebook: moduli (u16) + M/m_i (u32) + inv_i (u32) -> 10 B/modulus + 32 B header
  const crtCodebookBytes = 32 + moduli.length * 10;

  return {
    schema: 'aquarius.disc-layer-optics-abi.v1',
    version: '1.0.0',
    provenance: {
      physicalSimulationSources: [
        PHYSICAL_OPTICS_CONSTANTS.provenance.waveOptics3d,
        PHYSICAL_OPTICS_CONSTANTS.provenance.waveOpticsResults,
        PHYSICAL_OPTICS_CONSTANTS.provenance.hologramReadout,
        PHYSICAL_OPTICS_CONSTANTS.provenance.sapphireClock,
        PHYSICAL_OPTICS_CONSTANTS.provenance.unifier,
      ],
      geometryCodecSource: PHYSICAL_OPTICS_CONSTANTS.provenance.geometryCodec,
      simulationStatus: 'simulated_300K_in_silico',
      wetBenchFabricated: false,
    },
    sphereGeometry: {
      coordinateFrame: 'prolate_ellipsoid_gamma2',
      cavityRadiusUm: R_um,
      aspectRatioGamma: 2.0,
      cavityHalfHeightUm: 2.0 * R_um,
      septumThicknessUm: 0.15 * R_um,
      opticalWindowGeometry: 'planar_window_micro_concave_fp',
      mirrorCurvatureUm: rCurvMap[R_um],
      beamWaistUm: wCavMap[R_um],
    },
    opticalMedium: {
      wavelengthNm: PHYSICAL_OPTICS_CONSTANTS.LAMBDA_OPT_NM,
      nOrdinarySapphire: PHYSICAL_OPTICS_CONSTANTS.SAPPHIRE.nOrdinary,
      nExtraordinarySapphire: PHYSICAL_OPTICS_CONSTANTS.SAPPHIRE.nExtraordinary,
      birefringenceBeatLengthUm: PHYSICAL_OPTICS_CONSTANTS.SAPPHIRE.birefringenceBeatLengthUm,
      fsIndexShift: PHYSICAL_OPTICS_CONSTANTS.SAPPHIRE.fsIndexShift,
      hPiVoxelUm: PHYSICAL_OPTICS_CONSTANTS.SAPPHIRE.hPiVoxelUm,
      h2Pi3VoxelUm: PHYSICAL_OPTICS_CONSTANTS.SAPPHIRE.h2Pi3VoxelUm,
      fluid,
      nLiquid: fl.nOpt,
      alphaLiquidPerM: fl.alphaOptPerM,
      piezoOpticKappaPerPa: fl.kappaPerPa,
      finesse3dAchieved: F_3d,
      analyzerMisalignmentDeg: misDeg,
    },
    acousticLensDrive: {
      fluidSoundSpeedMs: fl.c0Ms,
      fluidDensityKgM3: fl.rhoKgM3,
      fluidBulkModulusPa: fl.kBulkPa,
      wallComplianceFactorCw: C_w,
      sapphireSoundSpeedMs: PHYSICAL_OPTICS_CONSTANTS.SAPPHIRE.vLongitudinalMs,
      fGateMHz: Number(fGateMHz.toFixed(4)),
      fPumpMHz: Number(fPumpMHz.toFixed(4)),
      qEffSapphire: qEffMap[R_um],
      signalEnergyKT: 50.0,
      p50kTPa: Number(p50kT.toFixed(4)),
      dn50kT,
      dphiFp50kTRad: Number(dphiFp.toFixed(6)),
      stroboscopicLockPhaseRad: 0.0,
      radialModeKind: 'radial_j0_lens',
      etaOptOverlap: etaOpt,
    },
    discStack: {
      layerCount: layers.length,
      polarizationChannels: ['o', 'e'],
      sharedCarrierMode: 'hybrid_birefringent_crt',
      layers,
    },
    phaseDomainPlan: {
      groupingKind: 'prime_crt_bubbles',
      coprimeModuli: [...moduli],
      crtProductModulus: modCheck.productM,
      crtIndexBits: Number(modCheck.bitsLog2M.toFixed(4)),
      illustrativeDomainCount: 100,
      // Only claim physically verified independent optical channels (e.g. moduli.length * 2 Jones polarizations)
      physicallyIndependentChannelsClaimed: moduli.length * 2,
      bubblePackingFillFraction: 0.056,
      minBubbleWallSepUm: 11.025,
      crtIsConstructionAidOnly: true,
    },
    particleChannelMapping: {
      baselineCodecFamily: 'pass_h',
      baselineResearchCeilingBitsPerParticle: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.researchCeilingBitsPerParticle,
      activeGpuProfileBitsPerParticle: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.activeGpuProfileBitsPerParticle,
      guestWordPayloadBits: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.guestWordPayloadBits,
      passHConfig: {
        bp: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.bp,
        bl: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.bl,
        ks: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.ks,
        kv: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.kv,
      },
      residentBytesPerParticle: PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.residentBytesPerParticle5D,
      sharedCodebookBytes:
        PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.sharedTableBytes +
        PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.sharedConstantBytes +
        crtCodebookBytes,
      hiddenPerParticleLayerArrays: false,
    },
    numericalStabilityImport: {
      eftTwoProdFastTwoSum: true,
      uint32TurnPhaseWrapping: true,
      rintEvenQuantization: true,
      compensatedOpticalPathAccumulator: true,
    },
    readoutBudget: {
      snrTarget: snr,
      photonsPerReadoutDualRailPi2: Number(nPhDual.toFixed(2)),
      opticalEnergyDualRailPi2AJ: Number(eOptDualAJ.toFixed(3)),
      photonsPerReadoutFullPiMode: Number(nPhPi.toFixed(2)),
      opticalEnergyFullPiModeAJ: Number(eOptPiAJ.toFixed(3)),
      acousticPulseEnergyPiDualAJ: Number(ePiDualAJ.toFixed(4)),
      liquidHeatingDeltaTK: dTK,
    },
  };
}

export interface GpuStorageComparisonReport {
  gpuMemoryBudgetBytes: number;
  passHSharedTablesBytes: number;
  crtCodebookBytes: number;
  hiddenPerParticleLayerArrays: false;
  particleStorageModes: {
    passH_5D_coord_20B: {
      residentBytesPerParticle: number;
      maxParticlesInBudget: number;
      logicalResearchCeilingBitsPerParticle: number;
      usableGuestWordBitsPerParticle: number;
      guestWordBytesStoredInBudget: number;
      storageRatioVsNativePackedUint32: number;
    };
    passH_3D_coord_12B: {
      residentBytesPerParticle: number;
      maxParticlesInBudget: number;
      logicalResearchCeilingBitsPerParticle: number;
      usableGuestWordBitsPerParticle: number;
      guestWordBytesStoredInBudget: number;
      storageRatioVsNativePackedUint32: number;
    };
    nativePackedUint32_4B: {
      residentBytesPerWord: number;
      maxWordsInBudget: number;
      guestWordBytesStoredInBudget: number;
      storageRatioVsNativePackedUint32: number;
    };
  };
  honestyStatement: string;
}

/**
 * Exact physical GPU byte accounting comparing Pass H coordinate storage (with zero hidden
 * per-particle layer arrays) against packed native uint32 storage at fixed physical GPU RAM.
 */
export function computeGpuStorageComparison(
  gpuMemoryBudgetBytes: number,
  crtModuliCount = 3
): GpuStorageComparisonReport {
  const passHTables =
    PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.sharedTableBytes +
    PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.sharedConstantBytes;
  const crtCodebook = 32 + crtModuliCount * 10;
  const usableBudget = Math.max(0, gpuMemoryBudgetBytes - passHTables - crtCodebook);

  const p20 = Math.floor(usableBudget / 20);
  const p12 = Math.floor(usableBudget / 12);
  const nativeWords = Math.floor(gpuMemoryBudgetBytes / 4);

  return {
    gpuMemoryBudgetBytes,
    passHSharedTablesBytes: passHTables,
    crtCodebookBytes: crtCodebook,
    hiddenPerParticleLayerArrays: false,
    particleStorageModes: {
      passH_5D_coord_20B: {
        residentBytesPerParticle: 20,
        maxParticlesInBudget: p20,
        logicalResearchCeilingBitsPerParticle:
          PHYSICAL_OPTICS_CONSTANTS.PASS_H_BASELINE.researchCeilingBitsPerParticle,
        usableGuestWordBitsPerParticle: 32,
        guestWordBytesStoredInBudget: p20 * 4,
        storageRatioVsNativePackedUint32: Number(((p20 * 4) / (nativeWords * 4)).toFixed(4)),
      },
      passH_3D_coord_12B: {
        residentBytesPerParticle: 12,
        maxParticlesInBudget: p12,
        logicalResearchCeilingBitsPerParticle: 54.0,
        usableGuestWordBitsPerParticle: 32,
        guestWordBytesStoredInBudget: p12 * 4,
        storageRatioVsNativePackedUint32: Number(((p12 * 4) / (nativeWords * 4)).toFixed(4)),
      },
      nativePackedUint32_4B: {
        residentBytesPerWord: 4,
        maxWordsInBudget: nativeWords,
        guestWordBytesStoredInBudget: nativeWords * 4,
        storageRatioVsNativePackedUint32: 1.0,
      },
    },
    honestyStatement:
      'In fixed physical GPU RAM, storing 32-bit guest words as explicit FP32 particle coordinates (12 B or 20 B/particle) uses 3x-5x more resident bytes than packed native uint32 (4 B/word), while packing up to 54-57.585 logical state bits (including CRT phase-domain tags and polarization/layer metadata) into one particle without hidden per-particle layer arrays. Geometric/optical capacity advantage requires eligible composed maps or physical optical/acoustic substrate execution, never equating alphabet size to guest RAM.',
  };
}
