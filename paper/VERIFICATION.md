# Verification contract

The mathematical proofs in `paper.tex` cover every case. The Lean 4 development in `lean/` checks every formal statement of the paper, and `verify.py` supplements both with exact rational arithmetic, high-precision numerical integration, and artifact audits.

Failure modes guarded against:

- rounding half to even in place of exact rational dial rounding on $\mathbb{Z}/12\mathbb{Z} \cong \mathsf{Trit} \times \mathbb{Z}/4\mathbb{Z}$;
- floating-point approximations in place of exact `fractions.Fraction` checks for the Euler, Navier--Stokes, Kelvin, and Lorentz closures (Theorems A1--A8);
- mistaking the half-open bias windows $(0, \Delta P/3]$ (NOR) and $(\Delta P/3, 2\Delta P/3]$ (NAND) for open or closed intervals at their endpoints in Theorem A10;
- evaluating $U_n$ by direct table lookup instead of cascading four-junction NAND multiplexers over field-biased program junctions at $\Delta P/3$ in Theorem A13;
- evaluating the network $S_n$ by direct table lookup instead of running its tree of controlled swaps, or checking the two-vessel exchange away from the $3:2$ tuning $k = 8\kappa/5$ in Theorem A14;
- evaluating the dual-rail water network $W_n$ by direct logical substitution instead of evolving matching rail pairs under the Theorem A9 modal flow at $k = 8\kappa/5$ and $T = 2\pi/\Omega_s$, or omitting total energy conservation and reverse-stage uncomputation in Theorem A15;
- neglecting the shifted-amplitude connected write cancellation or constant-inertia silence ($K = Q_g = D = 0$) in Theorem A12;
- unverified axioms, `sorry`, or `native_decide` in the Lean 4 proof tree;
- local path or environment leakage into tracked text files.

`verify.py` uses Python's standard library (`fractions.Fraction`, AGM elliptic integrals, 4th-order Runge--Kutta, and 2D/3D phase-torus quadrature, with optional SciPy cross-checks when installed) to check:

1. Exact rational identities and finite network sweeps for A0 (265 Mordell and dial instances), A1/A2/A5 (256 kinematic tuples), A4 (256 Navier--Stokes tuples), A5/A8 (256 swirl-torsion tuples), A6--A8 (27 magneto-centrifugal tuples), A9 ($D_{12}$ order 24 and 12-vessel DFT diagonalization), A10/A11 (ternary algebra, carry-trit bijection, half-open NOR/NAND endpoints, 4-NAND XOR), A13 (788 Boolean functions across $U_1$--$U_5$), A14 (`CSWAP` on all 8 inputs; 2,120 network checks of $S_n$ over every program and input for $n \le 3$), and A15 (dual-rail water network $W_n$ over all 2,120 water networks for $n \le 3$ exact to 4.6e-15, checking encoded outputs, root pair, total modal energy conservation, and reverse-stage return under the closed-form Theorem A9 modal flow at $M = 1$, $\kappa = 1/2$, $k = 4/5$, $T = 2\pi/\sqrt{0.8}$).
2. High-precision numerical checks for the six rational/interior shells $a \in \{0.05, 0.15, 0.25, 0.35, 0.45, 0.49\}$ (3D torus ODE return and $\Psi$-invariant errors $< 10^{-11}$), the 24D coupled ring modal semigroup ODE ($< 10^{-12}$), Theorem A12 paired-shell reciprocity, scale invariance, triad read, and connected write quadrature, and Theorem A14 two-vessel exchange and closed-channel return (4th-order Runge--Kutta errors $< 10^{-12}$).
3. Formal and media audits: `evidence/lean_receipt.json` and `evidence/lean_axioms.txt` (108 declarations across 14 Lean files using only `propext`, `Classical.choice`, and `Quot.sound`), the four 4K plates (`03-aquarius-plate`, `04-aquarius-equator`, `05-aquarius-pole`, `06-aquarius-oblique`; 36 receipt checks), `paper.pdf`, the 30-second 900-frame 1920×1080 loop (`figures/Aquarius_Loop.mp4`, sha256 `0bc154edfb93b3318ea654ce24232ae8e1ac59284aaaa4303b67d3e81152a12e`, fetched from the Zenodo 1.4.0 record by `make verify` when absent), its Theorem A9/A3 loop closure receipts, the 4K all-axes Unreal loop (`figures/Aquarius_Loop_UE5_4K.mp4`, 3840×2160, 900 frames, sha256 `65281522e23d1438091384ea0f2652bd36bc24bfa6a6e54dcf3b185d6f59c53d`, fetched the same way), Unreal plate 03 (`figures/03-aquarius-plate-ue5-4k.png` and `.jpg`), their receipts, and a zero-leakage scan across all tracked text files.

Running `python3 verify.py` inside `paper/` writes `evidence/verification.json` and prints `PASS` with a JSON summary. General validity follows from the proofs.
