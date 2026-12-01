/**
 * Aquarius Constructive Integration — R11 Physical Form-Factor Projection (`physicalProjection.ts`)
 *
 * Ready to stage into `runtime/src/physicalProjection.ts`.
 *
 * Implements Theorem A18(c) cross-medium quotient projection (`f_t = D o Phi_t o E = D_Q o Phi_Q o E_Q`)
 * mapping virtualized GPU/host particle states (Pass D 3D world `[xw, yw, zl]` and Pass H 5D
 * local+ring `[xv, yv, zv, xr, yr]`, 57.585 b/p) and RV32 latch state transitions onto:
 *   1. Monocrystalline c-plane alpha-Al2O3 Sapphire Shadow-Holographic Core (`sapphire_shadow_core.scad`)
 *      - Stage 1 passive 30.0 x 15.0 mm fs-inscribed prism (`RING_RADIUS = 10.5 mm`, `h_pi = 177.333 um`)
 *      - Stage 2 monolithic SLE-etched 12-vessel core (`CAVITY_R = 100 um`, `gamma = 2.00`, `SLE_RING_R = 850 um`)
 *   2. Cast PMMA 240 x 80 mm D12 benchtop split-stack (`aquarius_benchtop.scad`, `c = 0.10`, `Re_R = 3500`)
 *   3. Multi-channel acoustic waveguides & commensurate ring (`freq_channels_3d_results.json`, `REPORT.md` §17-19)
 *
 * Strictly separates three disjoint energy / cost regimes (never conflating them):
 *   (a) `measuredHostSilicon` — host board watts / NVML telemetry / host wall timers
 *   (b) `simulatedPhysicalFluid` — 300 K CFD/FSI hydraulic ΔP·Q and viscous dissipation (explicitly `simulated`)
 *   (c) `physicalFabricationCursor` — CAD + CFD verification state vs next wet-bench fabrication milestone
 */

const f32 = Math.fround;

// ============================================================================
// 1. Frozen Physical Form-Factor Geometry & CFD Constants
// ============================================================================

/** Cast PMMA 240 x 80 mm D12 benchtop prototype (`cad/aquarius_benchtop.scad`, `DESIGN.md`). */
export const BENCHTOP_PMMA_GEOMETRY = Object.freeze({
  stackOuterDiameterMm: 240.0,
  stackOuterRadiusMm: 120.0,
  plateHalfThicknessMm: 40.0,
  stackHeightMm: 80.0,
  plateFloorThicknessMm: 9.36,
  nCells: 12,
  ringRadiusMm: 90.0,
  cellPitchChordMm: 46.59,
  interCavityWebMm: 15.95,
  rEffMm: 15.0,
  deltaCompMm: 0.32,
  rCutMm: 15.32,
  gammaAspect: 2.0,
  hCutMm: 30.64,
  cShell: 0.1,
  aShell: Math.sqrt(0.25 - 0.1), // 0.3872983346207417
  shapeConstantKExact: 936.5,
  shapeConstantKNoSlip: 980.61,
  pairedArcLengthS: 7.3715,
  reciprocityScalarQg: -127.04,
  primitiveVariationD: 23.511,
  rStarMm: 15.0 / Math.SQRT2, // 10.606601717798213
  rStarAxisymMm: 10.614,
  rStar3dGpuMm: 10.694,
  rShellInMm: 15.0 * Math.sqrt(0.5 - Math.sqrt(0.15)), // 5.0357
  rShellOutMm: 15.0 * Math.sqrt(0.5 + Math.sqrt(0.15)), // 14.1295
  zShellMaxMm: 30.0 * Math.sqrt(1 - 2 * Math.sqrt(0.1)), // 18.1876
  dChanMm: 3.0,
  nullCylRadiusMm: 15.32 * Math.sqrt(2 / 3), // 12.5087
  triodosRingRadiusMm: 42.0,
  triodosAzimuthDeg: 300.0,
  triodosBranchLengthMm: 11.0,
  triodosChannelDiameterMm: 2.0,
  triodosNodeDiameterMm: 3.0,
});

/** Monocrystalline c-plane alpha-Al2O3 Sapphire Shadow-Holographic Core (`cad/sapphire_shadow_core.scad`, `sapphire_shadow_unifier.json`). */
export const SAPPHIRE_CORE_GEOMETRY = Object.freeze({
  material: 'alpha-Al2O3 (c-plane, trigonal 3bar-m)',
  nOrdinary: 1.768,
  nExtraordinary: 1.76,
  probeWavelengthNm: 532.0,
  longitudinalSoundSpeedMs: 11100.0,
  densityKgM3: 3980.0,
  youngsModulusGPa: 435.0,
  poissonRatio: 0.24,
  mechanicalQ: 2.0e8,
  thermalConductivityWmK: 38.0,
  effective3dThermalConductivityWmK: 15.2,
  cavityFinesseDesign: 30000.0,
  rayTopologicalStatesPerLambda: 72, // Fin 12 x Trit x Bool
  prismFlatToFlatMm: 30.0,
  prismCircumradiusMm: 30.0 / Math.sqrt(3), // 17.320508075688775
  prismHeightMm: 15.0,
  prismChamferMm: 0.4,
  stage1RingRadiusMm: 10.5,
  vesselCount: 12,
  stage1SeamSlotWidthMm: 0.12,
  stage1SectorRingOuterMm: 1.6,
  stage1SectorRingInnerMm: 1.13,
  stage1FsIndexShift: -1.5e-3,
  stage1PiVoxelDepthMm: 0.1773,
  stage1PiVoxelDepthUmExact: 177.333,
  stage1TritVoxelDepthMm: 0.1182,
  stage1TritVoxelDepthUmExact: 118.222,
  stage1BirefringenceBeatLengthUm: 66.5,
  stage1BraggPitchNm45Deg: 393.15,
  stage2SleScaleDefault: 1.0,
  stage2CavityRadiusMm: 0.1,
  stage2CavityRadiusUm: 100.0,
  stage2CavityHeightMm: 0.2,
  stage2CavityHeightUm: 200.0,
  stage2GammaAspect: 2.0,
  stage2SeptumThicknessMm: 0.015,
  stage2SeptumThicknessUm: 15.0,
  stage2RingRadiusMm: 0.85,
  stage2RingRadiusUm: 850.0,
  stage2NullCylRadiusMm: 0.0834,
  stage2NullCylRadiusUm: 83.4,
  stage2OperatingPoints: Object.freeze([
    {
      radiusUm: 100.0,
      cavityVolumePL: 4188.7902,
      waterNecklessModeMHz: 3.743,
      sapphireLatticeModeMHz: 27.75,
      finesse3dWater: 27626,
      finesse3dPentane: 28896,
      pPiPa: 476.98,
      ePiFj: 0.2127,
      deltaPhiFp50kTRad: 0.0693,
    },
    {
      radiusUm: 30.0,
      cavityVolumePL: 113.0973,
      waterNecklessModeMHz: 12.475,
      sapphireLatticeModeMHz: 92.5,
      finesse3dWater: 29245,
      finesse3dPentane: 29659,
      pPiPa: 1589.92,
      ePiFj: 0.0638,
      deltaPhiFp50kTRad: 0.1265,
    },
    {
      radiusUm: 10.0,
      cavityVolumePL: 4.1888,
      waterNecklessModeMHz: 37.425,
      sapphireLatticeModeMHz: 277.5,
      finesse3dWater: 29735,
      finesse3dPentane: 29877,
      pPiPa: 4769.77,
      ePiFj: 0.0213,
      deltaPhiFp50kTRad: 0.2192,
    },
  ]),
  stage2MonolithicClock3um: Object.freeze({
    pentane: {
      cellRadiusUm: 3.0,
      fGateMHz: 27.9,
      fPumpMHz: 83.72,
      qEff: 1.67e6,
      sleSeptumOpenNm: 79,
      sleSeptumHoldNm: 42,
      pBusWPerL: 0.139,
      grossCswapPerJ_2WStatic: 1.17e19,
    },
    water: {
      cellRadiusUm: 3.0,
      fGateMHz: 41.55,
      fPumpMHz: 124.7,
      qEff: 1.48e6,
      sleSeptumOpenNm: 120,
      sleSeptumHoldNm: 65,
      pBusWPerL: 0.755,
      grossCswapPerJ_2WStatic: 1.16e19,
    },
  }),
});

/** Frozen channel frequencies from `freq_channels_3d_results.json` and `REPORT.md` §19.1. */
export const ACOUSTIC_CHANNEL_SPECTRA = Object.freeze({
  water5ChOddHarmonics: Object.freeze([
    { modeN: 1, fPlusHz: 311.86658999953784, fMinusHz: 207.90688077021113, ratio3d: 1.5000301521729242, qWater: 1649.1349353302255, eFluidZJ: 0.7080991947249196 },
    { modeN: 3, fPlusHz: 935.3881965061512, fMinusHz: 623.4886950744526, ratio3d: 1.5002488479674099, qWater: 2849.0415386585682, eFluidZJ: 1.2286091553162344 },
    { modeN: 5, fPlusHz: 1558.282918590654, fMinusHz: 1038.3708413689126, ratio3d: 1.5006998044516804, qWater: 3670.8623432401128, eFluidZJ: 1.5898456858515426 },
    { modeN: 7, fPlusHz: 2180.1399477792393, fMinusHz: 1452.090190441477, ratio3d: 1.5013805355412628, qWater: 4335.602465857586, eFluidZJ: 1.8868683154442587 },
    { modeN: 9, fPlusHz: 2800.530177491765, fMinusHz: 1864.185363743887, ratio3d: 1.5022809598007973, qWater: 4907.443596893153, eFluidZJ: 2.147452357876996 },
  ]),
  commensurateRing12LevelsHz3dHg: Object.freeze([
    { levelM: 0, degeneracy: 1, harmonicN: 1, fMinusHz: 3.45 },
    { levelM: 1, degeneracy: 2, harmonicN: 3, fMinusHz: 10.35 },
    { levelM: 2, degeneracy: 2, harmonicN: 5, fMinusHz: 17.26 },
    { levelM: 3, degeneracy: 2, harmonicN: 7, fMinusHz: 24.17 },
    { levelM: 4, degeneracy: 2, harmonicN: 9, fMinusHz: 31.07 },
    { levelM: 5, degeneracy: 2, harmonicN: 11, fMinusHz: 37.96 },
    { levelM: 6, degeneracy: 1, harmonicN: 13, fMinusHz: 44.84 },
  ]),
});

/** Frozen Reynolds numbers and torus-curvature Dean numbers from `DESIGN.md` & `REPORT.md`. */
export const PHYSICAL_REYNOLDS_DEAN_METRICS = Object.freeze({
  cavityDesignTargetReR: 3500.0,
  cavityAxisymIter7ReR: 3501.0,
  cavity3dSingleReR: 3410.3,
  coupledRing3dReR_d3mm: 3293.3,
  coupledRingChannelConductance_m3_per_Pa_s: 7.56e-8,
  coupledRingChannelUrmsMmS: 1.56,
  // De = Re * sqrt(d_chan / (2 * R_ring)) for toroidal coupling channel (d_chan=3.0mm, R_ring=90.0mm, nu_MnCl2=1.43e-6 m^2/s)
  coupledRingChannelRe_rms: (1.56e-3 * 3.0e-3) / 1.43e-6, // ~3.2727
  coupledRingChannelDean_rms:
    ((1.56e-3 * 3.0e-3) / 1.43e-6) * Math.sqrt(3.0 / (2.0 * 90.0)), // ~0.4225
  triodos3dFineRe_d: 0.68,
  triodos2dFineRe_d: 1.35,
  triodosLogicSwingPa: 0.05,
  triodosBenchSwingPa: 30.0,
});

// Virtual Pass D / Pass H kernel domain parameters (`geometry_runtime.mjs` / `tables_manifest.json`)
const VIRTUAL_PASS_D = Object.freeze({
  R_VESSEL: f32(1.6),
  H_VESSEL: f32(0.96),
  R_RING: f32(8.4),
});

const VIRTUAL_PASS_GH = Object.freeze({
  R_RING: f32(8.4),
  TAN15: f32(0.26794919243112270647),
  TAN75: f32(3.73205080756887729353),
});

// ============================================================================
// 2. Types & Interfaces (Compatible with `runtime/src/memory.ts` & `interface.d.ts`)
// ============================================================================

export interface ParticleWordCodecLike {
  readonly family: string;
  readonly mode: string;
  readonly bitsPerParticle: number;
  readonly particlesPerWord32: number;
  encodeWord32(word: number, slotIndex: number, step: number, auxTag16?: number, sec?: number): Float32Array;
  decodeWord32(coords: Float32Array, slotIndex: number, step: number): number;
  decodeFull?(
    coords: Float32Array,
    slotIndex: number,
    step: number
  ): { word32: number; auxTag: number; sec: number };
}

export interface SapphireRayState {
  sector12: number; // Fin 12 (0..11)
  mordellTrit: number; // Fin 3 (0..2) via Fin 12 ~= Trit x Fin 4
  mordellFin4: number; // Fin 4 (0..3)
  cAxisTrit: number; // Fin 3 (0..2)
  polarization: 'o' | 'e';
  stateIndex72: number; // 0..71
  seamPhaseRad: number; // 0 or pi
  seamIntensityNorm: number; // cos^2(deltaPhi / 2)
}

export interface ChannelAssignment {
  vesselSector: number; // 0..11
  oddHarmonicModeN: number; // 1, 3, 5, 7, 9
  oddHarmonicFPlusHz: number;
  oddHarmonicFMinusHz: number;
  ringEigenLevelM: number; // 0..6
  ringLevelFMinusHz: number;
  sapphireStage2WaterModeMHz: number;
  sapphireStage2LatticeModeMHz: number;
  opticalRay: SapphireRayState;
}

export interface PassDParticlePhysicalProjection {
  family: 'pass_d';
  halfIndex: 0 | 1;
  vesselIndex: number;
  vesselCos: number;
  vesselSin: number;
  virtualWorld: { xw: number; yw: number; zl: number };
  normalizedCore: { xNorm: number; yNorm: number; wNorm: number; uNorm: number; psi: number };
  stage1PrismMm: { xMm: number; yMm: number; zMm: number; localRadiusMm: number };
  stage2SleUm: {
    xRingUm: number;
    yRingUm: number;
    xLocalUm: number;
    yLocalUm: number;
    zLocalUm: number;
    xTotalUm: number;
    yTotalUm: number;
    zTotalUm: number;
    railSign: -1 | 1;
  };
  benchtopPmmaMm: { xMm: number; yMm: number; zMm: number };
  channel: ChannelAssignment;
}

export interface PassDWordPhysicalProjection {
  family: 'pass_d';
  slotIndex: number;
  step: number;
  originalWord32: number;
  particles: [PassDParticlePhysicalProjection, PassDParticlePhysicalProjection];
}

export interface PassHPhysicalProjection {
  family: 'pass_h';
  slotIndex: number;
  step: number;
  originalWord32: number;
  auxTag16: number;
  virtualLocal5D: { xv: number; yv: number; zv: number; xr: number; yr: number };
  normalizedCore: { uNorm: number; aMeas: number; cShell: number; wNorm: number; psi: number };
  stage1PrismMm: {
    xRingMm: number;
    yRingMm: number;
    xLocalMm: number;
    yLocalMm: number;
    zLocalMm: number;
  };
  stage2SleUm: {
    xRingUm: number;
    yRingUm: number;
    xLocalUm: number;
    yLocalUm: number;
    zLocalUm: number;
    xTotalUm: number;
    yTotalUm: number;
    zTotalUm: number;
    railSign: -1 | 1;
  };
  benchtopPmmaMm: {
    xRingMm: number;
    yRingMm: number;
    xLocalMm: number;
    yLocalMm: number;
    zLocalMm: number;
  };
  channel: ChannelAssignment;
}

export interface MeasuredHostSiliconCost {
  regime: 'measured-host-silicon';
  hostDevice: string;
  hostArch: string;
  wattsMeasuredOnCurrentHost: boolean;
  boardWatts: number | null;
  hostWallTimeMs: number;
  operationsExecuted: number;
  localAppleM1MetalReceipt: {
    device: string;
    passD_fib200Ms: number;
    passH_57_6bpMs: number;
    passH_particles: number;
    passH_cyclesPerCfg: number;
    m1_positions: number;
    boardWattsReported: null;
  };
  referenceTeslaT4Nvml: {
    status: 'measured_external_reference_nvml';
    grossBoardWattsRange: [number, number];
    idleP0Watts: number;
    passH_57_6bp_grossNjPerUpdate: [number, number];
    passH_57_6bp_netBitsPerJ_1xT4: number;
    passD_fib200_njPerStep: number;
    packedNand32_grossOpsPerJ: number;
    packedNand32_grossWatts: number;
  };
}

export interface SimulatedPhysicalFluidCost {
  regime: 'simulated-physical-fluid';
  status: 'simulated_300K_in_silico';
  temperatureK: number;
  landauerBoundZJ: number;
  operationsModeled: {
    cswapCount: number;
    wdmParallel5BitSwaps: number;
    opticalReadouts: number;
    triodosLogicEvaluations: number;
  };
  benchtopHydraulicModel: {
    triodosLogicSwingPa: number;
    triodosBenchSwingPa: number;
    channelConductanceM3PerPaS: number;
    hydraulicDeltaPQWattsAtLogicSwing: number;
    hydraulicDeltaPQWattsAtBenchSwing: number;
    steadyCavityViscousDissipationMw: number;
    benchtop3to2SwapMnCl2_pJ: number;
    benchtop3to2SwapWater_pJ: number;
  };
  cooptControlledSwap3dReceipt: {
    source: 'coopt_controlled_swap_3d_results.json';
    operatingGateTswUs: number;
    eFluid3dZJ: number;
    eMechQ1e8ZJ: number;
    eCtrlZJ: number;
    eTotalQ1e8ZJ: number;
    eTotalOverKtLn2: number;
    modalTransferPct: number;
    c0LockedZJ: number;
  };
  a14NetworkS1SummaryReceipt: {
    source: 'a14_network_3d_results.json';
    meanCycleActiveZJ: number;
    meanPerCswapActiveKtLn2: number;
    meanPerCswapWithInputKtLn2: number;
    maxClosureErr: number;
  };
  freqChannels5BitWaterReceipt: {
    source: 'freq_channels_3d_results.json';
    tGateMs: number;
    totalDiss5BitsZJ: number;
    meanDissPerBitZJ: number;
    meanDissPerBitKtLn2: number;
  };
  sapphire3umMonolithicReceipt: {
    source: 'SCHEDULE-A-JOULES.md';
    pentaneGrossCswapPerJ_2WStatic: number;
    waterGrossCswapPerJ_2WStatic: number;
    ratioVsMeasuredT4Nand: number;
    opticalDualRailPi2Photons: number;
    opticalDualRailPi2EnergyAJ: number;
    opticalFullContrastPiPhotons: number;
    opticalFullContrastPiEnergyAJ: number;
  };
  projectedSimulatedTotalsForWorkload: {
    cswapFluidPlusSwitchZJ: number;
    cswapOverKtLn2: number;
    wdm5BitTotalZJ: number;
    opticalReadoutPi2AJ: number;
  };
}

export interface PhysicalFabricationCursor {
  regime: 'physical-fabrication-cursor';
  cadComplete: boolean;
  cfdVerifiedInSilico: boolean;
  waveOpticsVerifiedInSilico: boolean;
  leanProofsVerifiedZeroSorry: boolean;
  leanDeclarationsCount: number;
  wetBenchFabricated: boolean;
  currentCursor: string;
  nextMilestone: string;
  subsequentMilestone: string;
  blockingLocalSoftwareProduct: boolean;
}

export interface ThreeRegimeEnergyCostReport {
  measuredHostSilicon: MeasuredHostSiliconCost;
  simulatedPhysicalFluid: SimulatedPhysicalFluidCost;
  physicalFabricationCursor: PhysicalFabricationCursor;
}

export interface QuotientParitySummary {
  family: 'pass_d' | 'pass_h';
  operation: string;
  wordsChecked: number;
  bitMismatches: number;
  auxMismatches: number;
  sectorMismatches: number;
  maxStage2CoordRoundtripUlp: number;
  sampleProjection: PassDWordPhysicalProjection | PassHPhysicalProjection;
}

// ============================================================================
// 3. Channel Assignment & Sapphire Ray Helpers
// ============================================================================

export function decodeSectorFromRingXY(xr: number, yr: number): number {
  const ax = Math.abs(xr);
  const ay = Math.abs(yr);
  const q =
    (ay >= f32(VIRTUAL_PASS_GH.TAN15 * ax) ? 1 : 0) +
    (ay >= ax ? 1 : 0) +
    (ay >= f32(VIRTUAL_PASS_GH.TAN75 * ax) ? 1 : 0);
  if (xr >= 0.0) return yr >= 0.0 ? q : q === 0 ? 0 : 12 - q;
  return yr >= 0.0 ? 6 - q : 6 + q;
}

export function buildChannelAssignment(
  sector12: number,
  word32: number,
  auxTag16 = 0
): ChannelAssignment {
  const sec = ((sector12 % 12) + 12) % 12;
  const mordellTrit = sec % 3;
  const mordellFin4 = Math.floor(sec / 3);
  const cAxisTrit = ((word32 ^ auxTag16) >>> 0) % 3;
  const polBit = ((word32 >>> 31) ^ (auxTag16 & 1)) & 1;
  const polarization: 'o' | 'e' = polBit === 1 ? 'e' : 'o';
  const stateIndex72 = sec * 6 + cAxisTrit * 2 + polBit;

  const seamPhaseRad = polBit === 1 ? Math.PI : 0.0;
  const cosHalf = Math.cos(seamPhaseRad * 0.5);
  const seamIntensityNorm = cosHalf * cosHalf;

  const oddSpec = ACOUSTIC_CHANNEL_SPECTRA.water5ChOddHarmonics[(word32 >>> 0) % 5];
  const ringSpec = ACOUSTIC_CHANNEL_SPECTRA.commensurateRing12LevelsHz3dHg[((word32 >>> 16) >>> 0) % 7];
  const s2Op = SAPPHIRE_CORE_GEOMETRY.stage2OperatingPoints[sec % 3];

  return {
    vesselSector: sec,
    oddHarmonicModeN: oddSpec.modeN,
    oddHarmonicFPlusHz: oddSpec.fPlusHz,
    oddHarmonicFMinusHz: oddSpec.fMinusHz,
    ringEigenLevelM: ringSpec.levelM,
    ringLevelFMinusHz: ringSpec.fMinusHz,
    sapphireStage2WaterModeMHz: s2Op.waterNecklessModeMHz,
    sapphireStage2LatticeModeMHz: s2Op.sapphireLatticeModeMHz,
    opticalRay: {
      sector12: sec,
      mordellTrit,
      mordellFin4,
      cAxisTrit,
      polarization,
      stateIndex72,
      seamPhaseRad,
      seamIntensityNorm,
    },
  };
}

// ============================================================================
// 4. Theorem A18(c) Quotient Projection & Exact Decode (Pass D & Pass H)
// ============================================================================

export interface ProjectionGeometryOptions {
  vessel?: number;
  vesselCos?: number;
  vesselSin?: number;
  railSign?: -1 | 1;
  stage2Scale?: number;
}

/**
 * Projects a Pass D 32-bit word (encoded as 2 virtual 3D particles `[xw0,yw0,zl0, xw1,yw1,zl1]`)
 * onto physical Sapphire Shadow Core (Stage 1 prism mm & Stage 2 SLE um) and Benchtop PMMA (mm).
 */
export function projectPassDWord32ToPhysical(
  codec: ParticleWordCodecLike,
  word32: number,
  slotIndex: number,
  step: number,
  opts: ProjectionGeometryOptions = {}
): PassDWordPhysicalProjection {
  const coords = codec.encodeWord32(word32 >>> 0, slotIndex, step);
  const vesselIdx = ((opts.vessel ?? 0) % 12 + 12) % 12;
  // Pass D `tables_manifest.json` orders vessels counterclockwise from +60 deg: (vessel + 2) * 30 deg
  const defaultAng = ((vesselIdx + 2) * Math.PI) / 6;
  const cn = f32(opts.vesselCos ?? Math.cos(defaultAng));
  const snp = f32(opts.vesselSin ?? Math.sin(defaultAng));
  const xRingV = f32(cn * VIRTUAL_PASS_D.R_RING);
  const yRingV = f32(snp * VIRTUAL_PASS_D.R_RING);

  const s2Scale = opts.stage2Scale ?? SAPPHIRE_CORE_GEOMETRY.stage2SleScaleDefault;
  const sleRingUm = SAPPHIRE_CORE_GEOMETRY.stage2RingRadiusUm * s2Scale;
  const sleCavRUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityRadiusUm * s2Scale;
  const sleCavHSemiUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityHeightUm * s2Scale;
  const sleSepHalfUm = 0.5 * SAPPHIRE_CORE_GEOMETRY.stage2SeptumThicknessUm * s2Scale;

  const projectHalf = (halfIndex: 0 | 1): PassDParticlePhysicalProjection => {
    const off = halfIndex * 3;
    const xw = coords[off];
    const yw = coords[off + 1];
    const zl = coords[off + 2];

    const dx = xw - xRingV;
    const dy = yw - yRingV;
    const xl = dx * cn + dy * snp;
    const yl = -dx * snp + dy * cn;

    const xNorm = xl / VIRTUAL_PASS_D.R_VESSEL;
    const yNorm = yl / VIRTUAL_PASS_D.R_VESSEL;
    const wNorm = zl / VIRTUAL_PASS_D.H_VESSEL;
    const uNorm = xNorm * xNorm + yNorm * yNorm;
    const psi = uNorm * (1.0 - uNorm - wNorm * wNorm);

    // Stage 1 passive 30 mm prism (RING_RADIUS = 10.5 mm, sector node R = 1.60 mm, z in +/- h_pi/2)
    const s1RingX = cn * SAPPHIRE_CORE_GEOMETRY.stage1RingRadiusMm;
    const s1RingY = snp * SAPPHIRE_CORE_GEOMETRY.stage1RingRadiusMm;
    const s1Scale = SAPPHIRE_CORE_GEOMETRY.stage1SectorRingOuterMm / VIRTUAL_PASS_D.R_VESSEL;
    const s1HalfZ = 0.5 * SAPPHIRE_CORE_GEOMETRY.stage1PiVoxelDepthMm;

    // Stage 2 SLE sapphire core (um): exact bijective lift of (xw - xRingV, yw - yRingV, zl)
    const railSign: -1 | 1 = halfIndex === 0 ? (opts.railSign ?? -1) : 1;
    const dualRailOffsetR = railSign * (sleCavRUm + sleSepHalfUm);
    const xRingUm = cn * sleRingUm - snp * dualRailOffsetR;
    const yRingUm = snp * sleRingUm + cn * dualRailOffsetR;
    const sleScaleXY = sleCavRUm / VIRTUAL_PASS_D.R_VESSEL;
    const sleScaleZ = sleCavHSemiUm / VIRTUAL_PASS_D.H_VESSEL;
    const xLocalUm = dx * sleScaleXY;
    const yLocalUm = dy * sleScaleXY;
    const zLocalUm = zl * sleScaleZ;

    // Benchtop PMMA (mm): R_ring = 90.0 mm, R_eff = 15.0 mm, H_eff = 30.0 mm
    const benchScaleXY = BENCHTOP_PMMA_GEOMETRY.rEffMm / VIRTUAL_PASS_D.R_VESSEL;
    const benchScaleZ = (BENCHTOP_PMMA_GEOMETRY.rEffMm * BENCHTOP_PMMA_GEOMETRY.gammaAspect) / VIRTUAL_PASS_D.H_VESSEL;

    const halfWord = halfIndex === 0 ? word32 & 0xffff : (word32 >>> 16) & 0xffff;
    const channel = buildChannelAssignment((vesselIdx + halfIndex) % 12, word32, halfWord);

    return {
      family: 'pass_d',
      halfIndex,
      vesselIndex: vesselIdx,
      vesselCos: cn,
      vesselSin: snp,
      virtualWorld: { xw, yw, zl },
      normalizedCore: { xNorm, yNorm, wNorm, uNorm, psi },
      stage1PrismMm: {
        xMm: s1RingX + dx * s1Scale,
        yMm: s1RingY + dy * s1Scale,
        zMm: wNorm * s1HalfZ,
        localRadiusMm: Math.sqrt(uNorm) * SAPPHIRE_CORE_GEOMETRY.stage1SectorRingOuterMm,
      },
      stage2SleUm: {
        xRingUm,
        yRingUm,
        xLocalUm,
        yLocalUm,
        zLocalUm,
        xTotalUm: xRingUm + xLocalUm,
        yTotalUm: yRingUm + yLocalUm,
        zTotalUm: zLocalUm,
        railSign,
      },
      benchtopPmmaMm: {
        xMm: cn * BENCHTOP_PMMA_GEOMETRY.ringRadiusMm + dx * benchScaleXY,
        yMm: snp * BENCHTOP_PMMA_GEOMETRY.ringRadiusMm + dy * benchScaleXY,
        zMm: zl * benchScaleZ,
      },
      channel,
    };
  };

  return {
    family: 'pass_d',
    slotIndex,
    step,
    originalWord32: word32 >>> 0,
    particles: [projectHalf(0), projectHalf(1)],
  };
}

/**
 * Theorem A18(c) Quotient Decode from physical Stage 2 SLE Sapphire coordinates back to
 * the exact 32-bit state word via the Pass D quotient spine.
 */
export function quotientDecodePassDFromPhysical(
  codec: ParticleWordCodecLike,
  projection: PassDWordPhysicalProjection,
  opts: { stage2Scale?: number } = {}
): number {
  const s2Scale = opts.stage2Scale ?? SAPPHIRE_CORE_GEOMETRY.stage2SleScaleDefault;
  const sleCavRUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityRadiusUm * s2Scale;
  const sleCavHSemiUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityHeightUm * s2Scale;
  const sleScaleXY = sleCavRUm / VIRTUAL_PASS_D.R_VESSEL;
  const sleScaleZ = sleCavHSemiUm / VIRTUAL_PASS_D.H_VESSEL;

  const virtualCoords = new Float32Array(6);
  for (let h = 0; h < 2; h++) {
    const p = projection.particles[h];
    const xRingV = f32(p.vesselCos * VIRTUAL_PASS_D.R_RING);
    const yRingV = f32(p.vesselSin * VIRTUAL_PASS_D.R_RING);
    const xLocalUm = p.stage2SleUm.xTotalUm - p.stage2SleUm.xRingUm;
    const yLocalUm = p.stage2SleUm.yTotalUm - p.stage2SleUm.yRingUm;
    const zLocalUm = p.stage2SleUm.zTotalUm;

    virtualCoords[h * 3 + 0] = f32(xRingV + xLocalUm / sleScaleXY);
    virtualCoords[h * 3 + 1] = f32(yRingV + yLocalUm / sleScaleXY);
    virtualCoords[h * 3 + 2] = f32(zLocalUm / sleScaleZ);
  }
  return codec.decodeWord32(virtualCoords, projection.slotIndex, projection.step) >>> 0;
}

/**
 * Projects a Pass H 32-bit word (57.585 b/p 5D `[xv, yv, zv, xr, yr]`) onto physical
 * Sapphire Shadow Core (Stage 1 prism mm & Stage 2 SLE um) and Benchtop PMMA (mm).
 */
export function projectPassHWord32ToPhysical(
  codec: ParticleWordCodecLike,
  word32: number,
  slotIndex: number,
  step: number,
  auxTag16 = 0,
  sec = 0,
  opts: { railSign?: -1 | 1; stage2Scale?: number } = {}
): PassHPhysicalProjection {
  const coords = codec.encodeWord32(word32 >>> 0, slotIndex, step, auxTag16, sec);
  const xv = coords[0];
  const yv = coords[1];
  const zv = coords[2];
  const xr = coords.length >= 5 ? coords[3] : VIRTUAL_PASS_GH.R_RING;
  const yr = coords.length >= 5 ? coords[4] : f32(0.0);

  const uNorm = xv * xv + yv * yv;
  const du = 0.5 - uNorm;
  const aMeas = Math.sqrt(du * du + uNorm * zv * zv);
  const cShell = 0.25 - aMeas * aMeas;
  const psi = uNorm * (1.0 - uNorm - zv * zv);

  const s2Scale = opts.stage2Scale ?? SAPPHIRE_CORE_GEOMETRY.stage2SleScaleDefault;
  const sleRingUm = SAPPHIRE_CORE_GEOMETRY.stage2RingRadiusUm * s2Scale;
  const sleCavRUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityRadiusUm * s2Scale;
  const sleCavHSemiUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityHeightUm * s2Scale;
  const sleSepHalfUm = 0.5 * SAPPHIRE_CORE_GEOMETRY.stage2SeptumThicknessUm * s2Scale;

  const ringInv = 1.0 / VIRTUAL_PASS_GH.R_RING;
  const cn = xr * ringInv;
  const sn = yr * ringInv;
  const railSign: -1 | 1 = opts.railSign ?? (auxTag16 & 1 ? 1 : -1);
  const dualRailOffset = railSign * (sleCavRUm + sleSepHalfUm);

  const xRingUm = xr * (sleRingUm * ringInv);
  const yRingUm = yr * (sleRingUm * ringInv);
  const xLocalUm = xv * sleCavRUm;
  const yLocalUm = yv * sleCavRUm;
  const zLocalUm = zv * sleCavHSemiUm;

  const detectedSec = coords.length >= 5 ? decodeSectorFromRingXY(xr, yr) : sec % 12;
  const channel = buildChannelAssignment(detectedSec, word32 >>> 0, auxTag16);

  return {
    family: 'pass_h',
    slotIndex,
    step,
    originalWord32: word32 >>> 0,
    auxTag16: auxTag16 & 0xffff,
    virtualLocal5D: { xv, yv, zv, xr, yr },
    normalizedCore: { uNorm, aMeas, cShell, wNorm: zv, psi },
    stage1PrismMm: {
      xRingMm: xr * (SAPPHIRE_CORE_GEOMETRY.stage1RingRadiusMm * ringInv),
      yRingMm: yr * (SAPPHIRE_CORE_GEOMETRY.stage1RingRadiusMm * ringInv),
      xLocalMm: xv * SAPPHIRE_CORE_GEOMETRY.stage1SectorRingOuterMm,
      yLocalMm: yv * SAPPHIRE_CORE_GEOMETRY.stage1SectorRingOuterMm,
      zLocalMm: zv * (0.5 * SAPPHIRE_CORE_GEOMETRY.stage1PiVoxelDepthMm),
    },
    stage2SleUm: {
      xRingUm,
      yRingUm,
      xLocalUm,
      yLocalUm,
      zLocalUm,
      xTotalUm: xRingUm - sn * dualRailOffset + xLocalUm,
      yTotalUm: yRingUm + cn * dualRailOffset + yLocalUm,
      zTotalUm: zLocalUm,
      railSign,
    },
    benchtopPmmaMm: {
      xRingMm: xr * (BENCHTOP_PMMA_GEOMETRY.ringRadiusMm * ringInv),
      yRingMm: yr * (BENCHTOP_PMMA_GEOMETRY.ringRadiusMm * ringInv),
      xLocalMm: xv * BENCHTOP_PMMA_GEOMETRY.rEffMm,
      yLocalMm: yv * BENCHTOP_PMMA_GEOMETRY.rEffMm,
      zLocalMm: zv * (BENCHTOP_PMMA_GEOMETRY.rEffMm * BENCHTOP_PMMA_GEOMETRY.gammaAspect),
    },
    channel,
  };
}

/**
 * Theorem A18(c) Quotient Decode from physical Stage 2 SLE Sapphire coordinates back to
 * the exact 32-bit word (+ auxTag + sector) via the Pass H quotient spine.
 */
export function quotientDecodePassHFromPhysical(
  codec: ParticleWordCodecLike,
  projection: PassHPhysicalProjection,
  opts: { stage2Scale?: number; hasVesselCoords?: boolean } = {}
): { word32: number; auxTag: number; sec: number; coordDiffUlpMax: number } {
  const s2Scale = opts.stage2Scale ?? SAPPHIRE_CORE_GEOMETRY.stage2SleScaleDefault;
  const sleRingUm = SAPPHIRE_CORE_GEOMETRY.stage2RingRadiusUm * s2Scale;
  const sleCavRUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityRadiusUm * s2Scale;
  const sleCavHSemiUm = SAPPHIRE_CORE_GEOMETRY.stage2CavityHeightUm * s2Scale;
  const hasVessel = opts.hasVesselCoords ?? true;

  const xv = f32(projection.stage2SleUm.xLocalUm / sleCavRUm);
  const yv = f32(projection.stage2SleUm.yLocalUm / sleCavRUm);
  const zv = f32(projection.stage2SleUm.zLocalUm / sleCavHSemiUm);
  const xr = f32(projection.stage2SleUm.xRingUm * (VIRTUAL_PASS_GH.R_RING / sleRingUm));
  const yr = f32(projection.stage2SleUm.yRingUm * (VIRTUAL_PASS_GH.R_RING / sleRingUm));

  const coordDiffUlpMax = Math.max(
    Math.abs(xv - projection.virtualLocal5D.xv),
    Math.abs(yv - projection.virtualLocal5D.yv),
    Math.abs(zv - projection.virtualLocal5D.zv)
  );

  const coords = hasVessel ? new Float32Array([xv, yv, zv, xr, yr]) : new Float32Array([xv, yv, zv]);
  if (codec.decodeFull) {
    const full = codec.decodeFull(coords, projection.slotIndex, projection.step);
    return { ...full, coordDiffUlpMax };
  }
  return {
    word32: codec.decodeWord32(coords, projection.slotIndex, projection.step) >>> 0,
    auxTag: 0,
    sec: 0,
    coordDiffUlpMax,
  };
}

/**
 * Theorem A18(c) Quotient Decode from Stage 1 passive Sapphire prism coordinates (mm)
 * back to the Pass D 32-bit state word.
 */
export function quotientDecodePassDFromStage1Prism(
  codec: ParticleWordCodecLike,
  projection: PassDWordPhysicalProjection
): number {
  const s1Scale = SAPPHIRE_CORE_GEOMETRY.stage1SectorRingOuterMm / VIRTUAL_PASS_D.R_VESSEL;
  const s1HalfZ = 0.5 * SAPPHIRE_CORE_GEOMETRY.stage1PiVoxelDepthMm;

  const virtualCoords = new Float32Array(6);
  for (let h = 0; h < 2; h++) {
    const p = projection.particles[h];
    const xRingV = f32(p.vesselCos * VIRTUAL_PASS_D.R_RING);
    const yRingV = f32(p.vesselSin * VIRTUAL_PASS_D.R_RING);
    const s1RingX = p.vesselCos * SAPPHIRE_CORE_GEOMETRY.stage1RingRadiusMm;
    const s1RingY = p.vesselSin * SAPPHIRE_CORE_GEOMETRY.stage1RingRadiusMm;

    virtualCoords[h * 3 + 0] = f32(xRingV + (p.stage1PrismMm.xMm - s1RingX) / s1Scale);
    virtualCoords[h * 3 + 1] = f32(yRingV + (p.stage1PrismMm.yMm - s1RingY) / s1Scale);
    virtualCoords[h * 3 + 2] = f32((p.stage1PrismMm.zMm / s1HalfZ) * VIRTUAL_PASS_D.H_VESSEL);
  }
  return codec.decodeWord32(virtualCoords, projection.slotIndex, projection.step) >>> 0;
}

/**
 * Theorem A18(c) Quotient Decode from Stage 1 passive Sapphire prism coordinates (mm)
 * back to the Pass H 32-bit state word (+ auxTag + sector).
 */
export function quotientDecodePassHFromStage1Prism(
  codec: ParticleWordCodecLike,
  projection: PassHPhysicalProjection,
  opts: { hasVesselCoords?: boolean } = {}
): { word32: number; auxTag: number; sec: number } {
  const ringInv = 1.0 / VIRTUAL_PASS_GH.R_RING;
  const ringToPrism = SAPPHIRE_CORE_GEOMETRY.stage1RingRadiusMm * ringInv;
  const s1HalfZ = 0.5 * SAPPHIRE_CORE_GEOMETRY.stage1PiVoxelDepthMm;
  const hasVessel = opts.hasVesselCoords ?? true;

  const xv = f32(projection.stage1PrismMm.xLocalMm / SAPPHIRE_CORE_GEOMETRY.stage1SectorRingOuterMm);
  const yv = f32(projection.stage1PrismMm.yLocalMm / SAPPHIRE_CORE_GEOMETRY.stage1SectorRingOuterMm);
  const zv = f32(projection.stage1PrismMm.zLocalMm / s1HalfZ);
  const xr = f32(projection.stage1PrismMm.xRingMm / ringToPrism);
  const yr = f32(projection.stage1PrismMm.yRingMm / ringToPrism);

  const coords = hasVessel ? new Float32Array([xv, yv, zv, xr, yr]) : new Float32Array([xv, yv, zv]);
  if (codec.decodeFull) {
    return codec.decodeFull(coords, projection.slotIndex, projection.step);
  }
  return {
    word32: codec.decodeWord32(coords, projection.slotIndex, projection.step) >>> 0,
    auxTag: 0,
    sec: 0,
  };
}

export interface Rv32TransitionPhysicalProjectionResult {
  family: 'pass_d' | 'pass_h';
  step: number;
  latchWordCount: number;
  bitMismatchesStage2Sle: number;
  bitMismatchesStage1Prism: number;
  auxMismatchesStage2Sle: number;
  sectorMismatchesStage2Sle: number;
  maxStage2CoordDelta: number;
  sampleWordProjections: Array<PassDWordPhysicalProjection | PassHPhysicalProjection>;
}

/**
 * Projects an entire RV32 latch word snapshot (e.g., 51 words covering 1,621 AQ-8R latches
 * or architectural register file) into physical Sapphire Shadow Core coordinates and verifies
 * exact Theorem A18(c) quotient decode parity on both Stage 2 SLE and Stage 1 Prism targets.
 */
export function verifyRv32LatchSnapshotParity(
  codec: ParticleWordCodecLike,
  latchWords: Uint32Array | readonly number[],
  step: number,
  opts: ProjectionGeometryOptions & { auxTagSeed?: number } = {}
): Rv32TransitionPhysicalProjectionResult {
  const isPassD = codec.family === 'pass_d';
  const auxSeed = opts.auxTagSeed ?? 0;
  let bitMismatchesStage2Sle = 0;
  let bitMismatchesStage1Prism = 0;
  let auxMismatchesStage2Sle = 0;
  let sectorMismatchesStage2Sle = 0;
  let maxStage2CoordDelta = 0;
  const sampleWordProjections: Array<PassDWordPhysicalProjection | PassHPhysicalProjection> = [];

  for (let i = 0; i < latchWords.length; i++) {
    const word = latchWords[i] >>> 0;
    if (isPassD) {
      const proj = projectPassDWord32ToPhysical(codec, word, i, step, {
        ...opts,
        vessel: opts.vessel ?? 0,
      });
      const recSle = quotientDecodePassDFromPhysical(codec, proj, opts);
      const recPrism = quotientDecodePassDFromStage1Prism(codec, proj);
      if (recSle !== word) bitMismatchesStage2Sle++;
      if (recPrism !== word) bitMismatchesStage1Prism++;
      if (i < 3) sampleWordProjections.push(proj);
    } else {
      const auxTag = (auxSeed + i * 257) & 0xffff;
      const sec = i % 12;
      const proj = projectPassHWord32ToPhysical(codec, word, i, step, auxTag, sec, opts);
      const recSle = quotientDecodePassHFromPhysical(codec, proj, opts);
      const recPrism = quotientDecodePassHFromStage1Prism(codec, proj);
      if (recSle.word32 !== word) bitMismatchesStage2Sle++;
      if (recPrism.word32 !== word) bitMismatchesStage1Prism++;
      if (recSle.auxTag !== auxTag) auxMismatchesStage2Sle++;
      if (recSle.sec !== sec) sectorMismatchesStage2Sle++;
      if (recSle.coordDiffUlpMax > maxStage2CoordDelta) maxStage2CoordDelta = recSle.coordDiffUlpMax;
      if (i < 3) sampleWordProjections.push(proj);
    }
  }

  return {
    family: isPassD ? 'pass_d' : 'pass_h',
    step,
    latchWordCount: latchWords.length,
    bitMismatchesStage2Sle,
    bitMismatchesStage1Prism,
    auxMismatchesStage2Sle,
    sectorMismatchesStage2Sle,
    maxStage2CoordDelta,
    sampleWordProjections,
  };
}

// ============================================================================
// 5. Strict Three-Regime Energy & Cost Accounting (Never Conflated!)
// ============================================================================

export function buildThreeRegimeCostReport(params: {
  hostDevice: string;
  hostArch: string;
  hostWallTimeMs: number;
  operationsExecuted: number;
  cswapCount?: number;
  wdmParallel5BitSwaps?: number;
  opticalReadouts?: number;
  triodosLogicEvaluations?: number;
}): ThreeRegimeEnergyCostReport {
  const cswapCount = params.cswapCount ?? params.operationsExecuted;
  const wdmSwaps = params.wdmParallel5BitSwaps ?? Math.ceil(params.operationsExecuted / 5);
  const opticalReadouts = params.opticalReadouts ?? 1;
  const triodosEvals = params.triodosLogicEvaluations ?? params.operationsExecuted;

  // Frozen 300 K Landauer & simulated FSI figures from JSON receipts
  const landauerZJ = 2.870978885078724;
  const cooptCswapZJ = 2.5750698892860426; // `network_operating_gate` t_sw=375us
  const wdm5BitTotalZJ = 7.560874709213952; // `parallel_5bit_open_3d.E_diss_zJ`
  const opticalDualRailPi2AJ = 148.9; // Table 19.5f S2 C5H12 R=10um Cw=4 (399 photons)
  const gCh = PHYSICAL_REYNOLDS_DEAN_METRICS.coupledRingChannelConductance_m3_per_Pa_s;
  const dpLogic = PHYSICAL_REYNOLDS_DEAN_METRICS.triodosLogicSwingPa;
  const dpBench = PHYSICAL_REYNOLDS_DEAN_METRICS.triodosBenchSwingPa;

  return {
    measuredHostSilicon: {
      regime: 'measured-host-silicon',
      hostDevice: params.hostDevice,
      hostArch: params.hostArch,
      wattsMeasuredOnCurrentHost: false,
      boardWatts: null,
      hostWallTimeMs: params.hostWallTimeMs,
      operationsExecuted: params.operationsExecuted,
      localAppleM1MetalReceipt: {
        device: 'Apple M1',
        passD_fib200Ms: 29.192,
        passH_57_6bpMs: 18.48,
        passH_particles: 262144,
        passH_cyclesPerCfg: 16,
        m1_positions: 1048576,
        boardWattsReported: null,
      },
      referenceTeslaT4Nvml: {
        status: 'measured_external_reference_nvml',
        grossBoardWattsRange: [65.92, 68.64],
        idleP0Watts: 31.34,
        passH_57_6bp_grossNjPerUpdate: [6.88, 7.21],
        passH_57_6bp_netBitsPerJ_1xT4: 1.483e10,
        passD_fib200_njPerStep: 36.0,
        packedNand32_grossOpsPerJ: 1.731e12,
        packedNand32_grossWatts: 68.3,
      },
    },
    simulatedPhysicalFluid: {
      regime: 'simulated-physical-fluid',
      status: 'simulated_300K_in_silico',
      temperatureK: 300.0,
      landauerBoundZJ: landauerZJ,
      operationsModeled: {
        cswapCount,
        wdmParallel5BitSwaps: wdmSwaps,
        opticalReadouts,
        triodosLogicEvaluations: triodosEvals,
      },
      benchtopHydraulicModel: {
        triodosLogicSwingPa: dpLogic,
        triodosBenchSwingPa: dpBench,
        channelConductanceM3PerPaS: gCh,
        // Hydraulic power P_hyd = dP * Q = dP^2 * G_ch
        hydraulicDeltaPQWattsAtLogicSwing: dpLogic * dpLogic * gCh,
        hydraulicDeltaPQWattsAtBenchSwing: dpBench * dpBench * gCh,
        steadyCavityViscousDissipationMw: 0.973,
        benchtop3to2SwapMnCl2_pJ: 1.025,
        benchtop3to2SwapWater_pJ: 0.901,
      },
      cooptControlledSwap3dReceipt: {
        source: 'coopt_controlled_swap_3d_results.json',
        operatingGateTswUs: 375.0,
        eFluid3dZJ: 1.0993521094547711,
        eMechQ1e8ZJ: 0.23873367296109946,
        eCtrlZJ: 1.2417595006872681,
        eTotalQ1e8ZJ: cooptCswapZJ,
        eTotalOverKtLn2: 0.8969309745430024,
        modalTransferPct: 98.02389860942355,
        c0LockedZJ: 1.277387348247634,
      },
      a14NetworkS1SummaryReceipt: {
        source: 'a14_network_3d_results.json',
        meanCycleActiveZJ: 6.380609309297093,
        meanPerCswapActiveKtLn2: 0.7408169320992333,
        meanPerCswapWithInputKtLn2: 0.9227699768436302,
        maxClosureErr: 0.0,
      },
      freqChannels5BitWaterReceipt: {
        source: 'freq_channels_3d_results.json',
        tGateMs: 4.824845620767352,
        totalDiss5BitsZJ: wdm5BitTotalZJ,
        meanDissPerBitZJ: 1.5121749418427904,
        meanDissPerBitKtLn2: 0.5267105579413837,
      },
      sapphire3umMonolithicReceipt: {
        source: 'SCHEDULE-A-JOULES.md',
        pentaneGrossCswapPerJ_2WStatic: 1.17e19,
        waterGrossCswapPerJ_2WStatic: 1.16e19,
        ratioVsMeasuredT4Nand: 6.7e6,
        opticalDualRailPi2Photons: 399,
        opticalDualRailPi2EnergyAJ: opticalDualRailPi2AJ,
        opticalFullContrastPiPhotons: 100,
        opticalFullContrastPiEnergyAJ: 37.34,
      },
      projectedSimulatedTotalsForWorkload: {
        cswapFluidPlusSwitchZJ: cswapCount * cooptCswapZJ,
        cswapOverKtLn2: (cswapCount * cooptCswapZJ) / landauerZJ,
        wdm5BitTotalZJ: wdmSwaps * wdm5BitTotalZJ,
        opticalReadoutPi2AJ: opticalReadouts * opticalDualRailPi2AJ,
      },
    },
    physicalFabricationCursor: {
      regime: 'physical-fabrication-cursor',
      cadComplete: true,
      cfdVerifiedInSilico: true,
      waveOpticsVerifiedInSilico: true,
      leanProofsVerifiedZeroSorry: true,
      leanDeclarationsCount: 147,
      wetBenchFabricated: false,
      currentCursor: 'CAD + 3D CFD/FSI/BPM verified in silico; zero physical wet-bench hardware fabricated yet',
      nextMilestone:
        'CNC cast-PMMA 240x80 mm D12 benchtop stack + Stage 1 30x15 mm fs-written c-plane sapphire prism (Gates G1-G4)',
      subsequentMilestone:
        'Stage 2 SLE-etched 10 um / 3 um sapphire monolithic micro-core with planar c-plane Fabry-Perot micro-mirrors (F~30,000)',
      blockingLocalSoftwareProduct: false,
    },
  };
}
