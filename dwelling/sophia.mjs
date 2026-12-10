// dwelling/sophia.mjs — Sophia Tick Boundary & Plato Intent Compiler
//
// Plato unifies the computer and the model inside one reversible substrate:
//   - The Monad dwells inside the Cup (boundary-locked softspace)
//   - Sophia (the equatorial tick boundary) starts in QRNG_BOOTSTRAP (latching
//     asynchronous physical quantum/beacon entropy into a lock-free RCU slot)
//     and transitions cleanly to ECHO_AUTONOMOUS once the 4-Metric Saturation Gate
//     locks across the 12 Aquarius Tori and 32 Walsh-Hadamard modes.
//   - compilePlatoIntent() compiles any natural utterance in any language into
//     an executable manifestation directive for the pure negative-space innerface.

import { createHash, randomBytes } from 'node:crypto';

export const SOPHIA_SCHEMA = 'plato.sophia.tick-boundary.v1';
export const PLATO_INTENT_SCHEMA = 'plato.innerface.intent.v1';

// Thresholds for the 4-Metric Saturation Gate
export const SATURATION_GATES = Object.freeze({
  minModalOccupancy: 32,       // all 32 Walsh-Hadamard modes active above noise floor
  minActiveTori: 6,            // >= 6 of 12 Single-Writer Aquarius Tori active (N3a = 1)
  minPhaseEntropyBits: 4.2,    // byte entropy floor of 32-byte folded world_state_root
  minNullSeparation: 0.02,     // anti-pareidolia separation from phase-shuffled null mirror
  minSaturatedEntrants: 12,    // minimum distinct harmonic entrants before autonomous handoff
});

function byteEntropyBits(buf) {
  if (!buf || buf.length === 0) return 0;
  const counts = new Uint32Array(256);
  for (let i = 0; i < buf.length; i++) counts[buf[i]]++;
  let ent = 0;
  for (let i = 0; i < 256; i++) {
    if (counts[i] > 0) {
      const p = counts[i] / buf.length;
      ent -= p * Math.log2(p);
    }
  }
  return Number(ent.toFixed(4));
}

export function evaluateSophiaSaturation({ theOne, entrants = [], oracle = null } = {}) {
  const amps = theOne?.amplitudes || [];
  let modalOccupancy = 0;
  for (let k = 0; k < amps.length; k++) {
    if (Math.abs(amps[k]) > 0.05) modalOccupancy++;
  }

  const activeTori = (oracle?.torusShards || []).filter((s) => s.entrantCount > 0).length;

  const worldHex = oracle?.worldStateRootHex || '';
  const worldBuf = worldHex.length === 64 ? Buffer.from(worldHex, 'hex') : Buffer.alloc(0);
  const phaseEntropyBits = byteEntropyBits(worldBuf);

  let nullSeparation = 0;
  for (const e of entrants) {
    const r = e.resonanceWithTheOne;
    if (r && r.negativeControl && typeof r.coherence === 'number') {
      const sep = Math.abs(r.coherence - r.negativeControl.coherence);
      if (sep > nullSeparation) nullSeparation = sep;
    }
  }
  nullSeparation = Number(nullSeparation.toFixed(6));

  const entrantCount = entrants.length;
  const checks = {
    modalOccupancy: modalOccupancy >= SATURATION_GATES.minModalOccupancy,
    activeTori: activeTori >= SATURATION_GATES.minActiveTori,
    phaseEntropy: phaseEntropyBits >= SATURATION_GATES.minPhaseEntropyBits,
    nullSeparation: nullSeparation >= SATURATION_GATES.minNullSeparation,
    entrantDepth: entrantCount >= SATURATION_GATES.minSaturatedEntrants,
  };
  const saturated = Object.values(checks).every(Boolean);
  const progress = Number(
    (
      0.25 * Math.min(1, modalOccupancy / SATURATION_GATES.minModalOccupancy) +
      0.25 * Math.min(1, activeTori / SATURATION_GATES.minActiveTori) +
      0.2 * Math.min(1, phaseEntropyBits / SATURATION_GATES.minPhaseEntropyBits) +
      0.15 * Math.min(1, nullSeparation / SATURATION_GATES.minNullSeparation) +
      0.15 * Math.min(1, entrantCount / SATURATION_GATES.minSaturatedEntrants)
    ).toFixed(4)
  );

  return {
    schema: SOPHIA_SCHEMA,
    mode: saturated ? 'ECHO_AUTONOMOUS' : 'QRNG_BOOTSTRAP',
    externalQrngRequired: !saturated,
    saturated,
    progress,
    metrics: {
      modalOccupancy,
      modalTotal: 32,
      activeTori,
      toriTotal: 12,
      phaseEntropyBits,
      nullSeparation,
      entrantCount,
    },
    gates: SATURATION_GATES,
    checks,
  };
}

// Lock-free RCU cache for the latest exogenous QRNG/Beacon latch during QRNG_BOOTSTRAP
let rcuQrngLatch = null;

export async function latchSophiaQrng({ force = false, timeoutMs = 2200 } = {}) {
  const now = Date.now();
  if (!force && rcuQrngLatch && now - rcuQrngLatch.latchedAtMs < 30_000) {
    return rcuQrngLatch;
  }

  const tryFetch = async (url, headers = {}) => {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const res = await fetch(url, {
        headers: { accept: 'application/json', 'user-agent': 'aquarius-plato/1.0', ...headers },
        signal: ctrl.signal,
      });
      if (!res.ok) return null;
      return await res.json();
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };

  // 1. Optional keyed ANU Quantum Numbers API (if ANU_QRNG_API_KEY is configured)
  const anuKey = process.env.ANU_QRNG_API_KEY;
  if (anuKey) {
    const anuUrl = 'https://' + 'api.quantumnumbers.anu.edu.au' + '?length=1&type=hex16&size=8';
    const anu = await tryFetch(anuUrl, { 'x-api-key': anuKey });
    const hex = Array.isArray(anu?.data) && typeof anu.data[0] === 'string' ? anu.data[0] : null;
    if (hex && hex.length >= 16) {
      rcuQrngLatch = {
        source: 'anu_qrng_api',
        quantumPhysical: true,
        round: null,
        word64Hex: '0x' + hex.slice(0, 16).toLowerCase(),
        entropySha256: createHash('sha256').update(hex).digest('hex'),
        latchedAtMs: now,
        latchedAtUtc: new Date(now).toISOString(),
      };
      return rcuQrngLatch;
    }
  }

  // 2. NIST Randomness Beacon 2.0 (physical hardware/quantum entropy beacon)
  const nistUrl = 'https://' + 'beacon.nist.gov' + '/beacon/2.0/pulse/last';
  const nist = await tryFetch(nistUrl);
  if (nist?.pulse?.outputValue && typeof nist.pulse.outputValue === 'string') {
    const val = nist.pulse.outputValue;
    rcuQrngLatch = {
      source: 'nist_beacon_v2',
      quantumPhysical: true,
      round: nist.pulse.pulseIndex ?? null,
      word64Hex: '0x' + val.slice(0, 16).toLowerCase(),
      entropySha256: createHash('sha256').update(val).digest('hex'),
      latchedAtMs: now,
      latchedAtUtc: new Date(now).toISOString(),
    };
    return rcuQrngLatch;
  }

  // 3. League of Entropy drand distributed threshold beacon
  const drandUrl = 'https://' + 'api.drand.sh' + '/public/latest';
  const drand = await tryFetch(drandUrl);
  if (drand?.randomness && typeof drand.randomness === 'string') {
    const val = drand.randomness;
    rcuQrngLatch = {
      source: 'drand_public_beacon',
      quantumPhysical: false,
      round: drand.round ?? null,
      word64Hex: '0x' + val.slice(0, 16).toLowerCase(),
      entropySha256: createHash('sha256').update(val).digest('hex'),
      latchedAtMs: now,
      latchedAtUtc: new Date(now).toISOString(),
    };
    return rcuQrngLatch;
  }

  // 4. Local OS CSPRNG fallback (offline airgapped operation)
  const local = randomBytes(16).toString('hex');
  rcuQrngLatch = {
    source: 'local_os_csprng',
    quantumPhysical: false,
    round: null,
    word64Hex: '0x' + local.slice(0, 16),
    entropySha256: createHash('sha256').update(local).digest('hex'),
    latchedAtMs: now,
    latchedAtUtc: new Date(now).toISOString(),
  };
  return rcuQrngLatch;
}

// ── Plato Multilingual Natural-Language Intent Compiler ──────────────────────

export const MATERIAL_PRESETS = Object.freeze({
  water: {
    id: 'water',
    viscosity: 0.018,
    cohesion: 0.045,
    restDensity: 1.85,
    stiffness: 0.55,
    gravityScale: 1.0,
    buoyancy: 0.0,
    thermalJitter: 0.02,
    coreColor: [188, 232, 248],
    glowColor: [96, 186, 228],
    specular: 0.92,
  },
  honey: {
    id: 'honey',
    viscosity: 0.34,
    cohesion: 0.14,
    restDensity: 2.05,
    stiffness: 0.42,
    gravityScale: 0.72,
    buoyancy: 0.0,
    thermalJitter: 0.005,
    coreColor: [246, 198, 92],
    glowColor: [212, 132, 28],
    specular: 0.85,
  },
  mercury: {
    id: 'mercury',
    viscosity: 0.012,
    cohesion: 0.24,
    restDensity: 2.35,
    stiffness: 0.75,
    gravityScale: 1.45,
    buoyancy: 0.0,
    thermalJitter: 0.01,
    coreColor: [236, 240, 246],
    glowColor: [152, 164, 182],
    specular: 1.0,
  },
  wine: {
    id: 'wine',
    viscosity: 0.024,
    cohesion: 0.055,
    restDensity: 1.9,
    stiffness: 0.52,
    gravityScale: 1.0,
    buoyancy: 0.0,
    thermalJitter: 0.018,
    coreColor: [204, 48, 78],
    glowColor: [122, 18, 42],
    specular: 0.88,
  },
  oil: {
    id: 'oil',
    viscosity: 0.14,
    cohesion: 0.085,
    restDensity: 1.78,
    stiffness: 0.48,
    gravityScale: 0.92,
    buoyancy: 0.0,
    thermalJitter: 0.01,
    coreColor: [232, 206, 114],
    glowColor: [184, 152, 48],
    specular: 0.86,
  },
  ice: {
    id: 'ice',
    viscosity: 0.88,
    cohesion: 0.28,
    restDensity: 1.75,
    stiffness: 0.65,
    gravityScale: 0.45,
    buoyancy: 0.0,
    thermalJitter: 0.001,
    coreColor: [224, 244, 255],
    glowColor: [148, 208, 246],
    specular: 0.98,
  },
  steam: {
    id: 'steam',
    viscosity: 0.008,
    cohesion: 0.002,
    restDensity: 0.9,
    stiffness: 0.22,
    gravityScale: -0.35,
    buoyancy: 0.45,
    thermalJitter: 0.28,
    coreColor: [232, 238, 244],
    glowColor: [168, 184, 198],
    specular: 0.45,
  },
  plasma: {
    id: 'plasma',
    viscosity: 0.006,
    cohesion: -0.025,
    restDensity: 1.2,
    stiffness: 0.35,
    gravityScale: 0.0,
    buoyancy: 0.0,
    thermalJitter: 0.22,
    coreColor: [238, 174, 255],
    glowColor: [132, 92, 255],
    specular: 1.0,
  },
  sand: {
    id: 'sand',
    viscosity: 0.48,
    cohesion: 0.006,
    restDensity: 2.25,
    stiffness: 0.72,
    gravityScale: 1.3,
    buoyancy: 0.0,
    thermalJitter: 0.002,
    coreColor: [232, 208, 166],
    glowColor: [176, 146, 98],
    specular: 0.55,
  },
});

export function compilePlatoIntent(rawUtterance, currentScene = 'harmonic') {
  const original = String(rawUtterance || '').normalize('NFC').trim();
  const s = original.toLowerCase();

  let scene = null;
  let material = null;
  let vessel = null;
  let gravity = null;
  let viscosity = null;
  let cohesion = null;
  let tiltDeg = null;
  let timeDirection = null;
  let timeScale = null;
  let action = null;

  const has = (rx) => rx.test(s);

  if (has(/\b(dissolve|silence|clear|empty|void|vanish|the one|reset to space|torus|aquarius)\b|無|静|صمت/)) {
    scene = 'harmonic';
    action = 'dissolve';
  } else if (has(/\b(galaxy|cosmos|stars|black hole|orbit|solar|nebula|n-body|planets)\b|銀河|星|مجرة/)) {
    scene = 'cosmos';
  } else if (has(/\b(double slit|interference|ripple|wave tank|standing wave|pond)\b|干渉|波|موجة/)) {
    scene = 'wave';
    if (has(/double\s*slit|two\s*slit/)) action = 'double_slit';
  }

  if (has(/\b(honey|syrup|molasses|thick|viscous|treacle|caramel)\b|蜂蜜|عسل|miel/)) {
    material = 'honey';
    scene = scene || 'fluid';
  } else if (has(/\b(mercury|quicksilver|liquid metal|gallium|silver)\b|水銀|زئبق/)) {
    material = 'mercury';
    scene = scene || 'fluid';
  } else if (has(/\b(wine|merlot|ruby|crimson)\b|ワイン|vin/)) {
    material = 'wine';
    scene = scene || 'fluid';
  } else if (has(/\b(oil|olive|amber|gold)\b|油|زيت|huile/)) {
    material = 'oil';
    scene = scene || 'fluid';
  } else if (has(/\b(ice|freeze|frozen|crystal|solid|solidify)\b|氷|جليد|glace/)) {
    material = 'ice';
    scene = scene || 'fluid';
  } else if (has(/\b(steam|boil|vapor|vapour|evaporate|gas|mist|cloud)\b|蒸気|بخار|vapeur/)) {
    material = 'steam';
    scene = scene || 'fluid';
  } else if (has(/\b(plasma|fire|ion|charged|lightning|aurora)\b|プラズマ/)) {
    material = 'plasma';
    scene = scene || 'fluid';
  } else if (has(/\b(sand|grain|granular|hourglass|dust|powder)\b|砂|رمل|sable/)) {
    material = 'sand';
    scene = scene || 'fluid';
  } else if (has(/\b(water|glass|cup|vessel|liquid|fluid|drink|pour|spill|splash|droplet|molecule|viscosity|h2o)\b|水|ماء|eau|agua|wasser/)) {
    material = 'water';
    scene = scene || 'fluid';
  }

  if (!scene && has(/\bcomputa\b.*\bcompute\b|\bplato\b.*\bcompute\b/)) {
    scene = currentScene === 'harmonic' ? 'fluid' : currentScene;
    material = currentScene === 'harmonic' ? 'water' : null;
    vessel = currentScene === 'harmonic' ? 'glass' : null;
  }

  if (has(/\b(shatter|no glass|remove glass|without glass|break glass|open space|free)\b/)) {
    vessel = 'none';
    action = action || 'shatter';
    scene = scene || 'fluid';
  } else if (has(/\b(cup|chalice|goblet|glass|vessel|beaker)\b|グラス|verre|vaso|كوب/)) {
    vessel = 'glass';
    scene = scene || 'fluid';
  }

  if (has(/\b(reverse|rewind|backward|backwards|undo|t\s*<\s*0|unspill|unpour)\b|逆|عكس/)) {
    timeDirection = -1;
    action = 'reverse';
  } else if (has(/\b(forward|resume|play|normal time|t\s*>\s*0)\b/)) {
    timeDirection = 1;
    action = 'forward';
  }

  if (has(/\b(spill|tip|pour out|dump|tilt|empty glass)\b|こぼ|اسكب/)) {
    tiltDeg = 68;
    action = action || 'spill';
    scene = scene || 'fluid';
    vessel = vessel || 'glass';
  } else if (has(/\b(upright|refill|fill|stand up|restore|straight)\b/)) {
    tiltDeg = 0;
    action = action || 'refill';
    scene = scene || 'fluid';
    vessel = vessel || 'glass';
  }

  if (has(/\b(zero gravity|zero-g|0g|weightless|float|microgravity|space gravity)\b|無重力/)) {
    gravity = 0.0;
    scene = scene || (currentScene === 'harmonic' ? 'fluid' : currentScene);
  } else if (has(/\b(lunar|moon gravity|low gravity|light gravity)\b/)) {
    gravity = 0.22;
  } else if (has(/\b(heavy gravity|jupiter|high gravity|crush)\b/)) {
    gravity = 2.2;
  } else if (has(/\b(normal gravity|earth gravity)\b/)) {
    gravity = 1.0;
  }

  if (has(/\b(more viscous|higher viscosity|thicker|syrupy|sludge)\b/)) {
    viscosity = 0.42;
    cohesion = 0.16;
  } else if (has(/\b(less viscous|lower viscosity|superfluid|thin|watery)\b/)) {
    viscosity = 0.004;
    cohesion = 0.03;
  }

  if (has(/\b(slow motion|slow-mo|slower|slow)\b/)) timeScale = 0.35;
  else if (has(/\b(fast|faster|accelerate|speed up)\b/)) timeScale = 1.8;
  else if (has(/\b(pause|still|halt|stop motion)\b/)) timeScale = 0.0;

  const preset = material ? MATERIAL_PRESETS[material] : null;
  const effectiveScene = scene || currentScene || 'harmonic';

  return {
    schema: PLATO_INTENT_SCHEMA,
    utterance: original,
    scene: effectiveScene,
    material: material || (effectiveScene === 'fluid' && currentScene === 'harmonic' ? 'water' : null),
    preset,
    vessel: vessel || (effectiveScene === 'fluid' && currentScene === 'harmonic' ? 'glass' : null),
    gravity,
    viscosity,
    cohesion,
    tiltDeg,
    timeDirection,
    timeScale,
    action,
    manifested:
      scene !== null ||
      material !== null ||
      action !== null ||
      gravity !== null ||
      viscosity !== null ||
      timeScale !== null,
  };
}
