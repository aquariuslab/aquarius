# aquarius unified runtime (`aquarius.runtime.v1`)

local-first particle computer runtime executing the Theorem A18(c) quotient spine across Apple M1 Metal, NVIDIA CUDA 13, WebGPU WGSL, and C++17 reference backends with exact 64-bit cross-platform digest parity (`cc7d806687d95b82` at `N = 1,048,576`, `0` errors across `8` inverse, Bennett, and CRT audits).

```text
  fixed-cost resident GPU pass (1,048,576 particles)
  ──────────────────────────────────────────────────────────────────────
  NVIDIA Tesla T4 (NVML 44.96 W)   0.4902 ms · 22.04 mJ/pass · 4.17x vs bit-sliced
  Apple M1 Metal (6/6 gates PASS)  1.0101 ms · 61.87 MB      · 2.50x vs bit-sliced
  ├─ M1 reversible Gray transitions  1,000,001 steps/p ──► 47.6 TOPS/W (T4)
  ├─ 64-bit CRT x 12 A17 channels    10^15 steps/p     ──► 4.76e10 TOPS/W (T4)
  └─ Pass H EFT local-frame density  57.585 bits/p     ──► 216.2e15 states/p
```

## five verified subsystems

- **canonical rv32ima machine ir (`aquarius.rv32ima-ir.v1`):** `41,667` Theorem A10 three-water core junctions (`1,621` two-phase AQ-8R latches + `28,699` levelized combinational NAND gates) plus `32 x U_n` Theorem A13 addressed-path RAM (`671,088,512` logical junctions at `16 MiB`, booting unmodified Linux `6.5.12` in `57.7 s`).
- **geometric particle kernels:** Pass D (`16` b/p world-frame), Pass G/H (`52.00` to `57.585` logical b/p local-frame EFT + degree-6 Chebyshev, `11.84x` minimum safety margin on Apple Metal across `4,194,304` checks, `0` errors), and M1 composable Gray-stride depth (`1,000,001` reversible transitions per pass).
- **curved-target kernel library v1 (`@aquarius.kernel`):** hardware-dispatched `aq-mat` (`10^15` CRT matrix powers), `aq-synth` (BLIF/LUT-6 to Theorem A0 `LOP3` and 12-channel A17 `S_3` lowering), `aq-wave` (12-mode coupled odd-harmonic ring), and `aq-perm` (reversible bijective Feistel/modular permutation), passing `4/4` live Apple M1 Metal E2E checks in TypeScript and Python.
- **particle memory and rv32 execution (`memory.ts`, `rv32.ts`):** demand-paged `4 KiB` particle memory (`586` particles/page at `56`-bit / `7`-byte Pass H full state), reversible write log (`undoLastWrite` / `uncomputeTo`), and `AQV2` guest mailbox bridging `64 MiB` GPU particle capacitor pools.
- **elastic single-machine and multi-engine scheduler (`scheduler.ts`):** intra-machine DAG level fusion for cold-boot latency and independent multi-engine scaling for aggregate throughput.

## verification

```bash
node --test runtime/tests/*.test.ts
```
