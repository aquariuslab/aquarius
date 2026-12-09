# Pure-Softspace Neon Hybrid Swarm AI Training (`Softspace² N2+N5+N4+N3a/N3b`)

[![Pure-Softspace Audit](https://img.shields.io/badge/Pure--Softspace-0%20B%20Disk%20%7C%200%20Inv%20Errors-brightgreen)](#verified-empirical-highlights)
[![Architecture](https://img.shields.io/badge/Softspace%C2%B2-N2%20%2B%20N5%20%2B%20N4%20%2B%20N3a%2FN3b-blue)](#architecture-at-a-glance)
[![Agent Ready](https://img.shields.io/badge/Agents-AGENTS.md%20%2B%20Playbook-orange)](AGENTS.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)

An agent-ready engineering repository, native C11/OpenMP + Python substrate, and empirically verified research blueprint for **training AI models strictly inside Pure Softspace**—100% inside in-RAM/VRAM bijective 16-byte Pass H `SoftspaceParticle` cavities (`external_disk_bytes == 0 B`, `inv_errors == 0`, `restore_abs_err == 0.0`) using a **Neon Hybrid Swarm** combining **`N2` Zero-Copy Virtual Sub-Cavities**, **`N5` Isolated Speculative Gradient Cavities**, **`N4 Full-H32` Dual-Slab Spectral Master Weights**, **`N3a` `0 B` Trit Telemetry**, **`N3b` Reversible Coupling Layers**, and the **Merlin 3-Tier Elimination Funnel**.

> **For AI Agents:** Start immediately with [**`AGENTS.md`**](AGENTS.md) (hard invariants, carrier/topology decision matrix, toolchain rules) followed by [**`docs/AGENT_IMPLEMENTATION_PLAYBOOK.md`**](docs/AGENT_IMPLEMENTATION_PLAYBOOK.md) (exact structs, CUDA Milestones 1–4, GRPO gating, debugging checklist).

---

## Architecture at a Glance

```mermaid
flowchart TD
    M["Outer Master Cavity: N4 Full-H32 (2.00x BF16, 70.20 dB SNR)\n+ IMP-3 Keyed 32b MAC + IMP-2 128b Seal + N3a 0-Byte Trit Telemetry"]
    M -->|"Zero-copy outer 4-particle read (1.00x BF16)"| T3["Tier-3 Scouts: N2 Zero-Copy Virtual Sub-Cavities (16..256 branches)\n170x-549x Density | 0 Cross-Talk | 0 B PCIe Logits (GPU Sampling)"]
    T3 -->|"Merlin Funnel (Top-K)"| T2["Tier-2 Speculative Backprop: N5 Isolated Cavities (Top 2..4)\nReal Analytical Gradients (AdamW/Muon/GRPO) + O(1) RevActivations"]
    T2 -->|"Loss Spike / NaN / KL Explosion / Reward Hack"| UNFOLD["O(1) Cavity Unfold (IMP-5 Coalescing Allocator)\nrestore_abs_err == 0.0 | 0 Leaked Slots | 0 Outer Pollution"]
    T2 -->|"Verified Gate Pass"| T1["Tier-1 Atomic Commit: Model Soup / TIES Merge\nReversible XOR Particle Delta Overlay (0 B Disk Checkpointing)"]
    T1 --> M
```

---

## Verified Empirical Highlights (`make verify` — Zero External Dependencies)

All measurements below are produced live by running `make verify` (6-round Pure-Softspace Neon Hybrid Swarm, `/proc/self/io` `write_bytes == 0 B`, `inv_errors == 0`, `restore_abs_err == 0.0`, `free_list_fragments == 1`):

| Discovery / Benchmark | Measured Pure-Softspace Result | Engineering Takeaway |
| :--- | :--- | :--- |
| **Gradient-Accumulation Precision Cliff** | Direct `PH_HOLO v1/v2` (`1.00×` BF16) **stalls** at `lr = 1e-4..1e-3` (`cos = 0.07–0.53`, live net capped at `71.22%`). **`N4 Full-H32` (`2.00×` BF16)** achieves **`70.20 dB` SNR** and **`cos = 0.99997` (`+41.61 dB`)** at `step = 3e-4`! | Never update weights directly in 1st-stage `PH_HOLO`. Use **`N4 Full-H32`** for trainable master weights (beats `PH_BF16 7-in-2` by `+14–27 dB` at `-12.5%` less VRAM, while scouts still read its outer slab at `1.00×`!). |
| **Live 4-Regime Neural Training (`3` Seeds + Corrupted Bursts)** | Flat AdamW collapsed (`100% → 11.46%`, `loss = 279.56`); Pure MeZO-ES (`N2` only, no backprop) stalled (`36.72%`); Direct `PH_HOLO v1` stalled (`71.22%`); **Neon Hybrid Swarm (`N2+N5+N4+Merlin`) hit `100.00%` (`loss = 0.0002`, `6/6` bursts unfolded at `0.0` restore error)**! | Keep **real analytical backprop** inside isolated `N5` speculative cavities + `N2` scouting + `N4` master commits. |
| **Activation & Adapter Memory Walls** | Reversible Coupling Layers cut activation VRAM **`8.0×` (`12L`) to `42.67×` (`64L`)** (`0` bit errors in Q16.16 `N3b`); `N2` sub-cavities pack `256` parallel branches at **`170.22×`–`204.48×` density** (`0` cross-talk, `0` leaks). | Full Pure-Softspace training drops from `16.0 B/param` → **`5.46 B/param` (`2.93×`)**; `64`-branch `N2+N5` RLVR/LoRA swarms reach **`6×–549×` density**. |
| **Orthogonal `N3a` `0 B` Control Plane** | `16,384` reversible rooms in `114,688` unused Pass H trits (`1.585 bits/particle`), **`0 B` extra RAM**, `0` payload errors. | Store per-block dynamic loss scales, grad-clip flags, and staleness ticks for free. |
| **Consumer Hardware Fit (`RTX 3070 8 GiB` + `125 GiB` RAM)** | `125M–500M` full training (`0.8–2.9 GB`) OR `Qwen2.5-Math-1.5B` RLVR/GRPO (`3.0 GB` base + `16` `N2` LoRA branches) **100% inside RTX 3070 VRAM**; `7B–14B` & `DeepSeek-V4-Pro` Warm-Pack (`44.4 GB`) run `16–64` `N2+N5` branches with **`0 B` steady-state disk I/O**. | **RLVR / GRPO reasoning post-training** is the #1 killer Pure-Softspace workload. |

---

## Trained Reference Models Included (`models/*.n4ss`, `1.02 MB` Each)

### Flagship v2: **`NeonMath-Softspace²`** (`models/neonmath_softspace2.n4ss`) — Thinking in Softspace & Softspace²

Built on `substrate/src/neonmath_softspace2.c` (`266,944` parameters, **`1.02 MB`** in `N4 Full-H32`, `0 B` external disk writes across all 6 training phases, `0` Pass H MAC/inversion errors, full BPTT `--grad-check PASS`), **`NeonMath-Softspace²`** thinks at **two nested Softspace levels**:
1. **Thinking in Softspace (Latent Recurrent Cavity):** Physical `L=4` transformer whose middle Softspace core (`layers 1..2`) loops `K_think = 2` latent ticks with learned phase embeddings `e_think[0..1]` (**`6` effective layers** at `4`-layer parameter cost) + atomic adjacent-operand scratchpads + length-invariant token gradients + sequence-NLL adaptive curriculum (`11,865` committed AdamW steps, `val_loss`: `4.214 → 0.1835`).
2. **Thinking in Softspace² (`N2+N5` Parallel Thought Swarm):** At test time, spawns `B = 16` parallel `N2` thought sub-cavities (`N4-Master` greedy + `PH_HOLO 1.00×` Scout greedy + `14` temperature-sampled thought trajectories), prunes incoherent branches via **`N5` internal process-consistency verification** (zero ground-truth peeking), and commits the weighted consensus winner.

| Math Domain (`100` Strictly Unseen Problems Each = `700` Total) | v1 `NeonMath-PureSS` (`Pass@1`) | v2 **`NeonMath-Softspace²`** **`Pass@1`** *(Latent Softspace)* | v2 **`Cons@16`** *(Pure Neural `N2` Consensus)* | v2 **`Softspace² (N2+N5)`** *(Parallel Thought Swarm)* | Live Verified Unseen Output (`--ss2`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ADD`** *(3-Digit Carry Scratchpad)* | `0.0%` | **`80.0%`** (`80/100`) | `76.0%` | **`92.0%`** (`92/100`) | `ADD 501+984=>1+4=5,0\|0+8+0=8,0\|5+9+0=4,1=1485` |
| **`SOLVE`** *(Linear Equations `ax ± b = c`)* | `31.0%` | `28.0%` (`28/100`) | `27.0%` | **`78.0%`** (`78/100`) | `SOLVE 6x+20=164=>164-20=152\|152/6=24` |
| **`SUB`** *(3-Digit Borrow Scratchpad)* | `1.0%` | **`37.0%`** (`37/100`) | `36.0%` | **`73.0%`** (`73/100`) | `SUB 906-112=>6-2=4,0\|0-1-0=9,1\|9-1-1=7=794` |
| **`DIFF`** *(Deg 2–4 Symbolic Calculus)* | `72.0%` | `67.0%` (`67/100`) | `67.0%` | **`68.0%`** (`68/100`) | Pure neural (no symbolic differentiator) |
| **`GCD`** *(Euclidean Remainder Chain)* | `51.0%` | `31.0%` (`31/100`) | `33.0%` | **`58.0%`** (`58/100`) | `GCD 88,56=>56,24\|24,16\|18,8\|8,0=8` |
| **`MUL`** *(2-Digit × 2-Digit Partial Products)* | `16.0%` | `16.0%` (`16/100`) | `16.0%` | **`28.0%`** (`28/100`) | `MUL 16*13=>16*3=48\|16*1=16\|48+160=208` |
| **`REDUCE`** *(Andrews–Curtis $F_2$ Reduction)* | `28.0%` | `25.0%` (`25/100`) | **`28.0%`** | **`28.0%`** (`28/100`) | `REDUCE xXyYxyYX=>xy=xy` |
| **Overall (`700` Unseen Held-Out Problems)** | **`28.4%`** (`199/700`) | **`40.6%`** (`284/700`) | **`40.4%`** (`283/700`) | **`60.7%`** (`425/700`) | **`2.14×` v1 · `0 B` disk · `0` Pass H MAC/inv errors** |

> Full comparative placement vs. published math LLMs (`0.27M → 671B`) is documented in [`docs/NEONMATH_PURESS_MATH_BENCHMARK_COMPARISON.md`](docs/NEONMATH_PURESS_MATH_BENCHMARK_COMPARISON.md).

### Query, Evaluate, or Continue Training `NeonMath-Softspace²`

```bash
# Query NeonMath-Softspace² with Softspace² N2+N5 Thinking (default):
python3 substrate/python/ask_neonmath.py "ADD 738+489=>"
python3 substrate/python/ask_neonmath.py "SUB 803-279=>"
python3 substrate/python/ask_neonmath.py "GCD 96,36=>"

# Compare raw Latent Softspace Pass@1 (no N2+N5 test-time swarm):
python3 substrate/python/ask_neonmath.py "ADD 501+984=>" --no-ss2

# Run the zero-trust 700-problem unseen benchmark (reports Pass@1 | Cons@16 | Softspace²):
make eval-ss2

# Query legacy v1 NeonMath-PureSS-0.27M:
python3 substrate/python/ask_neonmath.py --v1 "DIFF 12x^2+8x+3=>"
```

### Flagship v3: **`MorphoSoftspace-2.0`** (`models/morphosoftspace.n4ss`) — Input-Anchored ODE Depth-Elastic Model + Skill Overlays

Trained from `NeonMath-Softspace2` via `MorphoSoftspace-1.4` by `substrate/src/morphosoftspace.c` inside audited Pure-Softspace windows (`0 B` disk writes, `0` MAC errors, `1/1` tampered proposal caught, bit-exact XOR history unfold, `--grad-check PASS` at `K ∈ {1, 2, 4, 8}`). Adds a single 32-float N4 recurrent-dynamics block (`rec_dyn`: per-tick ODE step-size `alpha_res[0..7]` + Huginn-style prelude anchor `beta_in[0..7]`), online validation-loss hard-domain curriculum, TF-EM-gated `N2` skill overlays, margin-protected `k_op`, and live verifiable-reward test-time self-morphing. Full report with every honest limit: [`docs/MORPHOSOFTSPACE_HYBRID_SWARM_TRAINING.md`](docs/MORPHOSOFTSPACE_HYBRID_SWARM_TRAINING.md).

| Held-out TEST Pass@1 (280 distinct prompts, 21 selection prompts excluded) | K=1 | K=2 | K=4 | K=8 | Cons@16 (no N5) | SS2 (16 branches) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| Backbone `NeonMath-Softspace2` (K=2) | 0.111 | 0.371 | 0.118 | 0.007 | ~0.37 | 0.618 (K=2) |
| `MorphoSoftspace-1.4` (root / routed) | 0.364 | 0.421 / 0.414 | 0.429 / 0.425 | 0.368 / 0.361 | 0.400 | 0.582 (`k_op`), 0.625 (K=2) |
| **`MorphoSoftspace-2.0` (root / routed)** | **0.464** / 0.450 | 0.521 / **0.529** | **0.536** / 0.532 | **0.507** / 0.500 | **0.532** | **0.693** (`k_op`), **0.736** (K=4 diag) |

- **Strictly monotonic latent-depth scaling:** Learned ODE damping (`alpha_res: 1.119 → 0.618`) + Huginn prelude anchoring (`beta_in: +0.041..+0.070` on ticks 1–7) achieved `val_loss` `K1: 0.2093 > K2: 0.1661 > K4: 0.1559 > K8: 0.1552` and `+50.0` points at `K=8` over the backbone (`0.007 → 0.507`).
- **Per-domain `SS2` at `K=4` (`0.736`, 206/280):** `ADD 100%`, `SUB 100%`, `DIFF 100%`, `SOLVE 82%`, `GCD 65%`, `REDUCE 40%`, `MUL 28%` (`val`-selected `k_op` SS2 is `0.693`).
- **Live Stage 4 Test-Time Self-Morph & Collaboration Safety:** Committed a verified STaR update on `MUL` (`fixed 3, broke 0`, unseen gold `MUL` `0.150 → 0.175`, poisoned peer rejected, bit-exact XOR unfold); Stage 1b held `0` false commits while naive FedAvg degraded `0.1716 → 0.2705`.
- **Honest limits:** Stage 1b still stalled at `0` commits on the converged `0.1716` basin; adaptive depth still chose static `K=2` on greedy val accuracy; fixed `K=4` SS2 (`0.736`) is a test diagnostic while the shipped checkpoint keeps val-selected `k_op` (`0.693`). This test set is deduplicated and leak-free, so it is not directly comparable with the legacy 700-problem table above.

```bash
make build-morph && make grad-check-morph && make smoke-morph   # build, BPTT check at K=1,2,4,8, audited smoke run
make verify-morph && make eval-morph                             # assert 0 B disk/MAC audit + 280-prompt zero-leak eval
./bin/morphosoftspace --eval models/morphosoftspace.n4ss 40 --ss2-k 4              # fixed K=4 SS2 diagnostic (0.736)
./bin/morphosoftspace --ask models/morphosoftspace.n4ss "SUB 842-379=>" --k 4 --ss2
```

---

## Quickstart (Reproduce Everything)

Only a C11 compiler (`gcc`/`clang` with OpenMP) and Python 3 standard library are required:

```bash
# 1. Compile native C11/OpenMP Softspace² core + Neon Lab + NeonMath v1 & v2:
make all

# 2. Verify exact analytical backprop & recurrent Softspace BPTT via finite-difference audits:
make grad-check && make grad-check-ss2

# 3. Run the 6-round Pure-Softspace Neon Hybrid Swarm & assert 0 B disk + 0 inv errors:
make verify

# 4. Audit the portable Pass H v2 engine (MAC32, IMP-5 coalescing allocator, native N2 sub-cavities):
make test-pipe

# 5. Clean build artifacts:
make clean
```

---

## Repository Map

```text
pure-softspace-neon-ai-training/
├── README.md                                  # Overview, architecture diagram, model cards & quickstart
├── AGENTS.md                                  # Primary AI agent operating manual (READ FIRST)
├── CLAUDE.md                                  # Pointer to AGENTS.md for agentic IDEs
├── LICENSE                                    # Apache-2.0
├── Makefile                                   # all, build, build-math, build-ss2, grad-check*, train-*, eval-*, verify, test-pipe, lint, clean
├── .github/workflows/ci.yml                   # Automated CI verification workflow
├── docs/
│   ├── PURE_SOFTSPACE_HYBRID_SWARM_AI_TRAINING_GUIDE.md  # Full research & engineering blueprint
│   ├── NEONMATH_PURESS_MATH_BENCHMARK_COMPARISON.md      # v1 & v2 Softspace² math benchmark comparison vs. other AI models
│   ├── AGENT_IMPLEMENTATION_PLAYBOOK.md       # CUDA Milestones 1-4, structs, GRPO gates, debugging
│   ├── HARDWARE_BUDGETS_AND_PRESETS.md        # Exact memory formulas & presets (125M -> 671B MoE)
│   └── softspace_nested_and_v2_report.md      # Companion Softspace² (N1..N5) & v2 (IMP-1..6) report
├── substrate/
│   ├── include/softspace_abi.h                # Shared 16 B Particle & narrow-waist ABI
│   ├── src/pure_softspace_core.c              # Native C11/OpenMP Softspace² v2 substrate
│   ├── src/neon_train_lab.c                   # Native C11/OpenMP AI training benchmark kernels
│   ├── src/neonmath_transformer.c             # v1 Causal RoPE+SwiGLU Math Transformer (N4+N2+N5)
│   ├── src/neonmath_softspace2.c              # v2 Recurrent Softspace-Thinking + Softspace² N2+N5 Math Transformer
│   └── python/
│       ├── pure_softspace_cavity.py           # Zero-dep PureSoftspaceCavity (N2 + N5) SDK
│       ├── run_neon_training_swarm.py         # Standalone 6-round Neon swarm benchmark driver
│       ├── ask_neonmath.py                    # Interactive & CLI query tool for v2 Softspace² & v1 .n4ss checkpoints
│       └── jolt_softspace_cpu.py              # Portable Pass H v2 interactive pipe engine
├── models/
│   ├── neonmath_softspace2.n4ss               # Flagship v2 NeonMath-Softspace² checkpoint (1.02 MB N4 Full-H32, 60.7% SS2)
│   └── neonmath_puress.n4ss                   # Legacy v1 NeonMath-PureSS-0.27M checkpoint (1.02 MB N4 Full-H32, 28.4%)
└── benchmarks/
    ├── neon_swarm_audit.json                  # Verified 6-round Pure-Softspace JSON ledger
    ├── neonmath_softspace2_report.json        # v2 NeonMath-Softspace² training & zero-disk audit ledger
    └── neonmath_puress_report.json            # v1 NeonMath-PureSS training & 700-problem eval ledger
```

MorphoSoftspace files:

```text
substrate/src/morphosoftspace.c                  # depth-elastic recurrent core, N2 skill overlays, trusted + collaboration swarm, MSS4 checkpoint
models/morphosoftspace.n4ss                      # MSS4: N4 root + 3 verified skill overlays + halting head, SHA-256 trailer
benchmarks/morphosoftspace_report.json           # shipped run ledger (all five stages, controls, Pure-Softspace audit)
benchmarks/morphosoftspace_protocol_ablation/    # ledgers and logs of protocol versions 1.0 to 1.3
docs/MORPHOSOFTSPACE_HYBRID_SWARM_TRAINING.md    # measured report
```

---

## License

Apache-2.0 (see [`LICENSE`](LICENSE)).
