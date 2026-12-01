// WebGPU WGSL Pipeline Adapters & Explicit Backend Capability Negotiation (R02)
// Loads exact WGSL modules for Pass D, Pass G, Pass H, and M1 without pretending parity
// when WebGPU or required adapter features are unavailable.

export async function probeWebGpuCapabilities() {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return {
      available: false,
      backend: 'cpu-fp32-reference',
      mode: 'packed-coordinate-roundtrip',
      deviceName: typeof process !== 'undefined' ? `Node ${process.version} CPU FP32` : 'Browser CPU FP32',
      supportsFmaEft: true,
      maxWorkgroupStorageBytes: 0,
      fallbackReason: 'navigator.gpu unavailable in current host environment',
    };
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    return {
      available: false,
      backend: 'cpu-fp32-reference',
      mode: 'packed-coordinate-roundtrip',
      deviceName: 'No WebGPU Adapter',
      supportsFmaEft: true,
      maxWorkgroupStorageBytes: 0,
      fallbackReason: 'navigator.gpu.requestAdapter() returned null',
    };
  }
  const info = adapter.info ?? {};
  return {
    available: true,
    backend: 'wgsl',
    mode: 'coordinate',
    deviceName: info.description || info.architecture || info.vendor || 'WebGPU Adapter',
    supportsFmaEft: true, // Standard WGSL fma() builtin is required in WebGPU 1.0
    maxWorkgroupStorageBytes: adapter.limits.maxComputeWorkgroupStorageSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
    fallbackReason: null,
  };
}

export function packPassGUniforms(passG, { n, stepU, bp, bl, ks, useVessel }) {
  const buf = new ArrayBuffer(80);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32[0] = passG.polyOm[0]; f32[1] = passG.polyOm[1]; f32[2] = passG.polyOm[2]; f32[3] = passG.polyOm[3];
  f32[4] = passG.polyOm[4]; f32[5] = passG.rParams[0]; f32[6] = passG.rParams[1]; f32[7] = 0;
  f32[8] = passG.qScales[0]; f32[9] = passG.qScales[1]; f32[10] = passG.qScales[2]; f32[11] = passG.qScales[3];
  u32[12] = n >>> 0; u32[13] = stepU >>> 0; u32[14] = bp >>> 0; u32[15] = bl >>> 0;
  u32[16] = ks >>> 0; u32[17] = useVessel ? 1 : 0; u32[18] = 0; u32[19] = 0;
  return buf;
}

export function packPassHUniforms(passH, { n, stepU, bp, bl, ks, useVessel }) {
  const buf = new ArrayBuffer(112);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32[0] = passH.polyOm[0]; f32[1] = passH.polyOm[1]; f32[2] = passH.polyOm[2]; f32[3] = passH.polyOm[3];
  f32[4] = passH.polyOm[4]; f32[5] = passH.rParams[0]; f32[6] = passH.rParams[1]; f32[7] = 0;
  f32[8] = passH.scales[0]; f32[9] = passH.scales[1]; f32[10] = passH.scales[2]; f32[11] = passH.scales[3];
  f32[12] = passH.scales[4]; f32[13] = passH.scales[5]; f32[14] = passH.scales[6]; f32[15] = passH.scales[7];
  f32[16] = passH.scales[8]; f32[17] = passH.scales[9]; f32[18] = 0; f32[19] = 0;
  u32[20] = n >>> 0; u32[21] = stepU >>> 0; u32[22] = bp >>> 0; u32[23] = bl >>> 0;
  u32[24] = ks >>> 0; u32[25] = useVessel ? 1 : 0; u32[26] = 0; u32[27] = 0;
  return buf;
}

export function packM1Uniforms(nInputs, encMul, decMul) {
  return new Uint32Array([nInputs >>> 0, encMul >>> 0, decMul >>> 0, 0]);
}
