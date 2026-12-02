# Aquarius Unified Runtime (`aquarius.runtime.v1`)

Local-first particle computer runtime composing five verified subsystems:

- **Canonical RV32IMA Machine IR (`aquarius.rv32ima-ir.v1`):** `41,667` Theorem A10 three-water core junctions (`1,621` two-phase AQ-8R latches + `28,699` levelized combinational NAND gates across `comb_fetch` `148` levels, `comb_pre` `271` levels, `comb_post` `84` levels) + `32 × U_n` Theorem A13 addressed-path RAM (`671,088,512` logical junctions at 16 MiB, `2,880` evaluations per 32-bit word read).
- **Geometric Particle Kernels:**
  - **Pass D:** World-frame toroidal coordinates (`16` bits/particle, `2` particles per 32-bit word, Metal/CUDA/WGSL/FP32).
  - **Pass G / Pass H:** Local-frame EFT + degree-6 even/odd Chebyshev `4`-channel vessel encoding (`57.585` logical bits/particle, `54` usable integer bits/particle, `1` particle per 32-bit word, `11.84x` minimum safety margin on Apple Metal across `4,194,304` checks with `0` errors).
  - **M1 Composable Depth Bijection:** Exact single-sweep Gray-stride affine map across `2^20` inputs (`1`, `1,001`, `1,000,001` steps).
- **Curved-Target Aquarius Kernel Library v1 & `@aquarius.kernel` (`src/kernels/`, `src/kernel.ts`, `bindings/python/aquarius/kernel.py`):** Hardware-dispatched `aq-mat` (`10¹⁵` CRT matrix powers), `aq-synth` (BLIF/LUT-6 to Theorem A0 `LOP3` & 12-channel A17 `S_3` lowering), `aq-wave` (12-mode coupled odd-harmonic ring & 5D phase oscillator), and `aq-perm` (reversible bijective Feistel/modular permutation), passing `4/4` live Apple M1 Metal E2E checks in TypeScript and Python with exact cross-language 64-bit GPU digest parity (`0` mismatches).
- **Particle Memory & RV32 Execution (`memory.ts`, `rv32.ts`):** Demand-paged 4 KiB particle memory (`coordinate` and `packed-coordinate-roundtrip` modes), reversible write log (`undoLastWrite` / `uncomputeTo`) with explicit discard accounting, elastic `growGuestRam` up to `64 MiB` GPU pools, and bit-exact Linux `6.5.12` execution (`6/6` bare-metal Apple M1 Metal acceptance PASS).
- **Elastic Single Machine & Multi-Engine Scheduler (`scheduler.ts`):** Intra-machine DAG level fusion for single cold-boot latency (`T_boot = T_fetch + T_compile + T_alloc + T_load + T_reset_to_prompt`) and independent multi-engine scaling for aggregate throughput.

## Quick Verification

```bash
node --test runtime/tests/*.test.ts
```
