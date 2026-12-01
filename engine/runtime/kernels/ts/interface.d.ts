// Stable R02 Geometric Kernel Interface for R03 (Particle Memory), R04 (Particle RV32),
// R08 (Visual Computer), R10 (AquariusMark), and R11 (Physical Projection).

export type KernelFamily = 'pass_d' | 'pass_g' | 'pass_h' | 'm1_swirl';

export type ExecutionBackend = 'cuda' | 'metal' | 'wgsl' | 'cpu-fp32-reference';

export type RepresentationMode =
  | 'coordinate'
  | 'packed-coordinate-roundtrip'
  | 'bit-sliced-reference'
  | 'unsupported';

export interface StorageFootprint {
  sharedTableBytes: number;
  sharedConstantBytes: number;
  residentBytesPerParticle: number;
  temporaryCoordBytesPerParticle: number;
  logicalBitsPerParticle: number;
  usableIntegerBitsPerParticle: number;
}

export interface PrecisionMarginReport {
  marginPsi: number;
  marginLam: number;
  marginShell: number;
  maxErrPsiRad: number;
  maxErrLamRad: number;
  maxErrShellA: number;
  checksExecuted: number;
  errors: number;
}

export interface GeometryBackendCapabilities {
  family: KernelFamily;
  backend: ExecutionBackend;
  mode: RepresentationMode;
  deviceName: string;
  supportsFmaEft: boolean;
  maxWorkgroupStorageBytes: number;
  selectedDensity: {
    kp: number;
    kl: number;
    ks: number;
    kv: number;
    bitsPerParticle: number;
  };
  footprint: StorageFootprint;
  fallbackReason?: string;
}

export interface PassDWorldCoord {
  xw: number;
  yw: number;
  zl: number;
}

export interface PassDMachineState {
  shell: number;
  vessel: number;
  pbA: number;
  lbA: number;
  pbB: number;
  lbB: number;
  step: number;
}

export interface LocalParticleState {
  kp: number;
  kl: number;
  sh: number;
  sec: number;
}

export interface LocalCoords5D {
  xv: number;
  yv: number;
  zv: number;
  xr: number;
  yr: number;
}

export interface GrayStrideTransform {
  readonly nBits: number;
  readonly mask: number;
  readonly physicalStride: number;
  readonly logicalStride: number;
  readonly encMul: number;
  readonly decMul: number;
  encode(grayWordInput: number): number;
  decode(physicalIndex: number): number;
  composeSingleSweep(grayWordInput: number, physicalStepFn?: (q: number) => number): number;
  invert(grayWordOutput: number, physicalInvFn?: (q: number) => number): number;
}

export interface ParticleWordCodec {
  readonly family: KernelFamily;
  readonly mode: RepresentationMode;
  readonly bitsPerParticle: number;
  readonly particlesPerWord32: number;
  readonly footprint: StorageFootprint;
  encodeWord32(word: number, slotIndex: number, step: number): Float32Array;
  decodeWord32(coords: Float32Array, slotIndex: number, step: number): number;
  roundtripWord32(word: number, slotIndex: number, step: number): {
    word: number;
    coords: Float32Array;
  };
}

export interface PassDTables {
  shellA: Float32Array;
  shellInvA: Float32Array;
  shellOmTdt: Float32Array;
  vesselCos: Float32Array;
  vesselSin: Float32Array;
  sigPsi: Float32Array;
  sigLam: Float32Array;
  tabThF2: Float32Array;
  tabPsiTF2: Float32Array;
  fib200Init32: Uint32Array;
}

export interface PassGTables {
  tabThU32: Uint32Array;
  tabPsiU32: Uint32Array;
  polyOm: Float32Array;
  rParams: Float32Array;
  qScales: Float32Array;
  vXring: Float32Array;
  vYring: Float32Array;
}

export interface PassHTables {
  tabThU32: Uint32Array;
  tabPsiU32: Uint32Array;
  polyOm: Float32Array;
  rParams: Float32Array;
  scales: Float32Array;
  vXring: Float32Array;
  vYring: Float32Array;
}

export function loadFixturesFromDir(fixturesDir: string): {
  passD: PassDTables;
  passG: PassGTables;
  passH: PassHTables;
  manifest: Record<string, unknown>;
};

export function createPassDWordCodec(
  tables: PassDTables,
  options?: { shell?: number; vessel?: number; mode?: 'coordinate' | 'packed-coordinate-roundtrip' }
): ParticleWordCodec;

export function createPassHWordCodec(
  tables: PassHTables,
  options?: { bp?: number; bl?: number; ks?: number; useVessel?: boolean; mode?: 'coordinate' | 'packed-coordinate-roundtrip' }
): ParticleWordCodec;

export function createGrayStrideTransform(
  logicalStride: number,
  nBits?: number,
  physicalStride?: number
): GrayStrideTransform;
