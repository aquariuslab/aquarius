# harmonic-cavity

A standalone, zero-agent, bit-exact reproducible copy of the reversible flip
cavity calibrated in `fable-alchemical-quest/crucible/`.  Copy this directory to
a host with a C11 compiler and it keeps running with the same calibrated
parameters.  Built and measured with Apple clang on arm64.  The scan has a
NEON path for arm64 and a scalar path for every other host; `make portable`
runs the scalar path here and checks it against the same sealed digests.  The
disk counter reads `proc_pid_rusage` on macOS and `/proc/self/io` on Linux.

## What it is

One slab of `S = M*K*N` coordinate slots with three register banks `(u, v, w)`
over F_2.  The slab carries the bilinear tensor `tau = sum_s u_s (x) v_s (x) w_s`
locked to the matrix-multiplication tensor `<M,K,N>` at every clock `t` in Z.

* **Interior.**  At clock `t` a counter PRF draws `(p, i, j)`; when
  `reg_p[i] == reg_p[j]` the flip `reg_q[i] ^= reg_q[j]; reg_r[j] ^= reg_r[i]`
  (`q = p+1`, `r = p+2` mod 3) runs.  The draw reads only the clock and the
  `p` bank, so each step is an involution: the inverse is the same map at the
  same clock, with 0 B of history, for every `t` including `t < 0`.
* **Boundary.**  A stalker folds every linear dependency it meets, blanks the
  slot and exports the one register the remaining slab cannot regenerate into a
  64-byte album event.  With the album the whole trajectory rewinds bit for bit.
* **Zero-album interior.**  On a ghost tick (rate `ghost16/65536`) a slot `z`
  with a zero register in bank `q` takes `reg_p[z] ^= reg_p[s]` from a live
  slot `s`, `p != q`; every other tick is a flip; a flip whose image would
  exceed the rank ceiling is replaced by the identity.  Each tick is still an
  involution, so reductions and plus transitions both run inside the slab with
  0 B of album, on `t >= 0` and on `t <= -1`.  A rank is read by observation
  (the live slots are copied across the cut) and the orbit is rewound.
* **Hunt.**  Depth 0 holds schemes that passed the exact tensor gate; Depth 1
  sub-cavities walk private copies on forward (`t >= 0`) and backward
  (`t <= -1`) clocks; a rank-lowering candidate is replayed from its anchor and
  rewound to it before promotion.  With `--audit-all` every admission is
  replayed and rewound, and the receipt lists the champion's ancestry: its own
  chain of bursts back to the schoolbook slab, link by link.

## Use

    make            # zero warnings under -O3 -std=c11 -Wall -Wextra -Werror
    make test       # seal, self-test, sealed vectors, quick recipes, oracles, controls
    make gold       # regenerate every champion (schoolbook slab or sealed border), full ancestry audited
    make portable   # the same checks through the scalar scan path (-DST_PORTABLE)
    make border     # bordered starting slabs regenerated from gold/ against the sealed ones
    make census     # exact census of the <2,2,2> component in three graphs (census-python: the same in Python)
    make metal      # macOS: N2 sub-cavities on Apple Metal against the CPU engine
    make orbits     # python3: rank-47 <4,4,4> orbits under GL(4,F_2)^3 x| S_3
    make -s export TENSOR="4 4 5" BUDGET=120 | your-transport

    ./bin/athanor interior 3 3 3 --steps 400000 --back 400000 --ghost 8192      # one dual-clock zero-album orbit
    ./bin/athanor farm 4 4 4 --lineages 64 --steps 8000000                       # lineage farm, isolated-vertex retirement
    ./bin/athanor border gold/fmm_4x4x5_f2.json 4 5 5 border_4x5x5.json          # ignite a wide slab from a block
    ./bin/athanor thermal 2 2 2 0x7E57 40000000 1000000 0 --ghost 16384 --sample 200 --walks 2   # stationary law, collision census

## Sealed champions

| tensor | schoolbook | sealed rank | lowest published F_2 rank (sources read 2026-12-08) | origin slab | ancestry links | certificate sha256 |
|---|---|---|---|---|---|---|
| `<2,2,2>` | 8 | **7** | 7 | schoolbook | 1 | `8ff82d073424c2a3…` |
| `<2,2,3>` | 12 | **11** | 11 | schoolbook | 1 | `71f44285e73e582e…` |
| `<2,3,3>` | 18 | **15** | 15 | schoolbook | 1 | `ee575650fe2adc08…` |
| `<3,3,3>` | 27 | **23** | 23 | schoolbook | 1 | `48a0061204f8e182…` |
| `<3,3,4>` | 36 | **29** | 29 | schoolbook | 1 | `31af96fde1594f23…` |
| `<3,4,4>` | 48 | **38** | 38 | schoolbook | 3 | `558b38a50e1067e0…` |
| `<3,4,5>` | 60 | **47** | 47 | schoolbook | 8 | `a2d5d9d077705e2a…` |
| `<4,4,4>` | 64 | **47** | 47 | schoolbook | 1 | `6c338028b8ccb5f8…` |
| `<4,4,5>` | 80 | **60** | 60 | `border/border_4x4x5_rank63.json` (rank 63) | 3 | `1345063b453f064c…` |
| `<4,5,5>` | 100 | **74** | 73 | `border/border_4x5x5_rank82.json` (rank 82) | 10 | `071717b7ccfac80a…` |
| `<5,5,5>` | 125 | **99** | 93 | `border/border_5x5x5_rank99.json` (rank 99) | 0 | `1013e07d3fdb13c9…` |

Stages (sealed schemes above the champion of their format; a wider champion is bordered from each):

| tensor | rank | origin slab | ancestry links | certificate | sha256 |
|---|---|---|---|---|---|
| `<4,4,5>` | 62 | schoolbook | 15 | `stages/fmm_4x4x5_f2_rank62.json` | `0a026812b43bde22…` |

A staged champion starts from a border: the scheme of a smaller format plus one
schoolbook term for every index triple outside its block.  `make border`
regenerates each border from its sealed source, and the staged recipe replays
from it.

`make test` checks, on the host it runs on:

| claim | check |
|---|---|
| bundle intact | `seal-check`: every file against `MANIFEST.sha256`, with the engine's own SHA-256 |
| `inv_err = 0`, `interior_bits_erased = 0` | every arc, every vector and every burst on a champion's ancestry is rewound; the meter counts slab bits that differ from the origin |
| meter is live | `negative_control`: one altered album bit leaves hundreds of slab bits unrecovered |
| checkers are live | `--negative-control`: one altered register bit per certificate, reported by the engine gate and by each oracle |
| ancestry reproduces | `recipes ... --audit-all`: links and garbage bits across the cut equal the sealed values |
| prehistory rewind | arcs run `t = 0 -> +n -> 0 -> -k -> 0 -> +n`; backward-clock vectors start at `t = -1` |
| `external_disk_bytes = 0` | the operating system's own per-process disk counter around each run |
| SHA-256 parity with an independent oracle | `vectors`: digests sealed by the pure-Python model; `oracle`: independent C checker; `recipes`: champions regenerated bit for bit |
| zero-album interior | `selftest`: arcs `t = 0 -> +n -> 0 -> -n -> (through the origin) -> +n -> 0` with ghost copies, interior reductions and plus transitions, `album_bytes = 0`; a wall arc from a hunted anchor; one altered interior bit lands away from the origin; a zero-album hunt; sealed interior vectors from the Python model |
| scheduler | `selftest`: a lineage resting on an isolated vertex is retired; four lineages side by side reproduce their solo certificates |
| counting law | `census`: 284,121 / 5,832 (flips only), 308,565 / 25,956 (ghost copies), 282,645 / 36 (quotient), exhaustively; ghost fibres 721, 6,001, 68,993, 784,897 for `<2,2,2>`, `<2,2,3>`, `<2,3,3>`, `<3,3,3>`; the rank-11 layer of `<2,2,3>`: 6 flip components of 576,072 schemes and 6,048 of 9 (3,510,864 schemes, two orbits of components); the rank-15 layer of `<2,3,3>`: 112,896 isolated schemes in two orbits (84,672 and 28,224) |
| Metal lane (`make metal`, macOS) | particle, digest, ledger and observation parity of every sub-cavity against the CPU engine; `restore_abs_err = 0.0`, `leaked_slots = 0`, `outer_cross_talk_errors = 0`; one altered delta bit stays in its own sub-cavity |

## Boundary interface

`athanor hunt M K N --export-candidates [--quiet]` writes one JSON object per
line to stdout and nothing else:

    {"type":"candidate","tensor":[M,K,N],"field":"F_2","rank":R,"sha256":"...",
     "round":..,"self":..,"clock":"t>0","band":..,"L_plus":..,"key":"0x...",
     "anchor_rank":..,"anchor_sha256":"...","steps_to_seal":..,
     "tensor_mismatches":0,"replay_err":0,"inv_err":0,"u":[...],"v":[...],"w":[...]}
    {"type":"summary", ... ,"reproduce":"athanor hunt ..."}

A candidate line is emitted only after the exact tensor gate, the replay from
its anchor and the rewind to its anchor have all passed.  Bit `i*K+k` of `u`
addresses `A[i][k]`, bit `k*N+j` of `v` addresses `B[k][j]`, bit `i*N+j` of
`w` addresses `C[i][j]`.  The mathematical core is pure computation; transport
and credentials live in the host layer that reads the pipe.

## Files

| file | role |
|---|---|
| `stone.h` | the cavity: step law, ghost copies, rank ceiling, stalker, album, SHA-256, Pass H carrier |
| `athanor.c` | the furnace: hunt, lineage farm, border, zero-album interior orbit, thermal law, ancestry audit, self-test, vectors, recipes, seal |
| `oracle.c` | independent C oracle (own JSON scan, own SHA-256, explicit matrix products, negative control) |
| `census.c` | independent exact census of a flip-graph component (three graphs, shares no code with the engine) |
| `model.py`, `parity.py`, `oracle.py` | independent Python model and oracle (optional on the host) |
| `scheme_equivalence.py`, `strassen_orbit.py`, `orbits/` | orbit classification under `GL(4,F_2)^3 x| S_3`; the `orbits/` certificates are four farm arrivals and one published reference |
| `metal/` | `interior.metal` (the step law in the Metal Shading Language), `lattice.m` (host and checks), `Makefile` |
| `census222.py` | independent pure-Python census of the `<2,2,2>` component, four graphs (`make census-python`) |
| `gold/` | certificates, schema of `fmm_flip/certs_verified` plus a `reproduce` line |
| `stages/` | sealed schemes that a wider champion is bordered from, each with its own recipe |
| `border/` | bordered starting slabs of the staged champions (regenerated by `make border`) |
| `harmonic_calibration.json` | tuned parameters, seed coordinates, recipes, verification vectors |
| `MANIFEST.sha256` | SHA-256 of every file above |
