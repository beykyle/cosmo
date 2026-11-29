# Performance

All numbers on this page are measured, on MSU ICER nodes: AMD EPYC 9654 CPUs, NVIDIA H200
(141 GB) and A100 (80 GB) GPUs, up to 8 H200 in one node with NVLink. KSHELL
{cite:p}`kshell` is the GaffaSnobb fork at commit 41ea03a, built with gfortran and OpenMP, and
reads the same converted `.snt` files as this code. CoSMo {cite:p}`cosmo` is built with
`-O3 -march=x86-64-v3 -DNDEBUG` unless stated otherwise.

:::{admonition} Comparison policy
:class: important

A speedup against KSHELL or CoSMo is quoted only when both codes stop on the same rule with the
same tolerance and, where the codes allow it, the same block, basis and restart sizes; each
table states them. Per-multiply rates and setup times do not depend on the stopping rule and
are compared directly. CoSMo's Davidson cannot be put on KSHELL's rule, so its end-to-end times
are context, not like-for-like speedups. See {doc}`physics/lanczos`.
:::

## One GPU against KSHELL, like for like

10 states, end to end from the interaction file to $J$, both codes on KSHELL's rule
(eigenvalue change below $10^{-8}$), block 4, 60 Lanczos vectors, 15 kept. KSHELL on AMD EPYC
9654 nodes.

| Case | $D$ | One H200 | One A100 (matvecs) | KSHELL, 16 cores (matvecs) | KSHELL, 192 cores |
| --- | --- | --- | --- | --- | --- |
| 48Cr KB3G | $1.96\times10^6$ | 3.3 s | 5.6 s (408) | 88 s (412) | 28 s |
| 24Mg spsdpf 1ħω⁻ | $9.8\times10^5$ | 3.3 s | 5.1 s (872) | 164 s (1,060) | 42 s |
| 28Si spsdpf 1ħω⁻ | $3.83\times10^6$ | 11.9 s | 21.1 s (960) | 661 s (1,100) | 168 s |

The matvec counts in brackets are those of the A100 runs. One H200 is 26–56× faster than KSHELL on 16 cores and 8–14× faster than KSHELL on a whole
192-core node; one A100 is 16–32× and 5–8× faster. Energies agree to $10^{-8}$ MeV, and under
the same rule this solver needs slightly fewer matvecs than KSHELL.

## Several GPUs against a KSHELL node, like for like

KSHELL on a full 192-core node, both codes on KSHELL's rule with tolerance $10^{-10}$, 80
Lanczos vectors, 15 kept; KSHELL single-vector Lanczos, matvecs counted per vector
(measured with `tools/matched_bench.py` and KSHELL's own runs):

| Case | $D$ | KSHELL, 192 cores | 4× H200, block 1 | 4× H200, block 4 |
| --- | --- | --- | --- | --- |
| 24Mg spsdpf 1–3ħω⁻ | $2.06\times10^8$ | 8,433 s (8,122 s solve, 698 matvecs) | 662 s (451 s, 687): **12.7×** | 644 s (427 s, 1,936): **13.1×** |
| 52Fe KB3G | $1.10\times10^8$ | 1,110 s (1,057 s, 257) | 78 s (71 s, 256): **14×** | 67 s (59 s, 560): **17×** |
| 54Fe KB3G | $3.45\times10^8$ | 3,668 s (3,559 s, 290) | not run | 221 s (202 s, 524): **17×** |

- All ten energies agree with KSHELL to its six printed decimals, and all $J$ are identical.
- Block 1 is KSHELL's setting exactly (the same matvec count to within 1%). Block 4 needs 2 to
  3× more vector products under this rule, but each costs a third as much, so it is 3 to 16%
  faster.
- This code's times include building the operator tables on the host: 209 s for 24Mg 1–3ħω⁻
  (a third of the run), 7 s for 52Fe and 17 s for 54Fe.

## Against CoSMo

spsdpf with FSU9, 1ħω⁻; CoSMo `DEXHVJTcsb -n 10` on 16 OpenMP threads of an AMD EPYC 9654
node. CoSMo builds $H$ once and stores it (12 bytes per stored nonzero, upper triangle):

| | 22Na | 24Mg | 28Si |
| --- | --- | --- | --- |
| Dimension | 218,924 | 978,948 | 3,834,452 |
| Nonzeros of $H$ | $7.6\times10^7$ (349 per row) | $4.5\times10^8$ (456 per row) | $2.2\times10^9$ (576 per row) |
| CoSMo: stored $H$ | 0.46 GB | 2.7 GB | 13.3 GB |
| CoSMo: build $H$ (optimized) | 159 s | 501 s | 2,984 s |
| CoSMo: one stored multiply, 1 vector | 11.8 ms | 73 ms | 365 ms |
| CoSMo: whole run, 400 Davidson iterations | 220 s | 857 s | about 75 min (projected) |

Rule-independent comparisons:

- **One multiply, 28Si 1ħω⁻, 4 vectors:** CoSMo 1.46 s (4 × 365 ms) against 32 ms on one H200:
  **45×**.
- **Setup, 28Si 1ħω⁻:** CoSMo's stored-$H$ build takes 50 min; this code's tables take 2.7 s
  (3.2 s in the stage-3 CPU benchmark): about **1,000×**. Tables scale with the single-species
  dimensions, not with the nonzeros of $H$.
- **Memory:** no stored $H$. At CoSMo's 12 bytes per nonzero and 600 or more per row, $D = 10^8$
  would need about 400 GB and $10^9$ about 4 TB.

For context, end to end: 24Mg 1ħω⁻, 10 states, takes 3.4 s on one H200 against CoSMo's 857 s
(about 250×; about 1,000× against CoSMo's default build, which has no optimization flags and
takes 3,559 s). CoSMo's run includes its 501 s build of $H$ and stops after 400 Davidson
iterations, before its upper states converge (at 400 iterations only the lowest one to three
states reach eigenvector errors below $10^{-5}$), so these are not like-for-like numbers.

CoSMo's default build is worth 3 to 4× from compiler flags alone (`-O3`): most of the gain is
outside the stored multiply, in Davidson's vector operations.

## Matvec rates

Matvec on a block of 4 vectors, same `.snt` input (measured with `tools/stage3_bench.py` and
`tools/stage4_bench.py`; GPU times are interleaved A/B medians at full clock):

| Case | H200 | A100 | This code, CPU 16 / 192 threads | KSHELL 16 / 192 threads | CoSMo stored (×4, 16 threads) |
| --- | --- | --- | --- | --- | --- |
| 48Cr KB3G | 15.6 ms | 28.9 ms | 0.61 / 0.15 s | 0.73 / 0.097 s | |
| 24Mg 1ħω⁻ | 7.3 ms | 12.4 ms | 0.31 / 0.076 s | 0.56 / 0.056 s | 0.29 s |
| 28Si 1ħω⁻ | 32.2 ms | 60.7 ms | 1.42 / 0.38 s | 2.18 / 0.23 s | 1.46 s |

One H200 sustains 440 G multiply-adds/s on 28Si 1ħω⁻ (234 G on the A100); the CPU kernel about
10 G on 16 cores, the same cost per CoSMo nonzero as CoSMo's stored multiply, without storing
$H$. See {doc}`gpu/kernel` for the optimization history, including a measured change that
was not adopted (skipping empty pn tasks by a warp vote: 3–6% slower).

## Multi-GPU scaling

One node of H200s, matvec on a block of 4 vectors (measured with `tools/stage5_bench.py`); in brackets
the kernels alone:

| Case | $D$ | 4 GPUs | 8 GPUs | 8 against 4 |
| --- | --- | --- | --- | --- |
| 22Na spsdpf 1–3ħω⁻ | $4.8\times10^7$ | 164 ms (155) | 99.6 ms (80.8) | 1.65× |
| 24Mg spsdpf 1–3ħω⁻ | $2.1\times10^8$ | 827 ms (786) | 506 ms (397) | 1.63× |
| 52Fe KB3G | $1.1\times10^8$ | 383 ms (361) | 227 ms (176) | 1.69× |
| 54Fe KB3G | $3.5\times10^8$ | 1.42 s (1.35) | 0.87 s (0.67) | 1.64× |
| 56Ni GXPF1A | $1.09\times10^9$ | 5.48 s (5.24) | 3.17 s (2.44) | 1.73× |

On 8 GPUs the matvec sustains 2.0 to 2.4 T multiply-adds/s. 22Na runs 3.96× faster on 4 GPUs
and 6.5× faster on 8 than on one (650 ms). The exchange is hidden behind the kernels; the
remaining gap at 8 GPUs is load imbalance per ring step, addressed by the cost-dealt layout (see
{doc}`gpu/multigpu`).

:::{admonition} TODO: 8× H200 timing of the cost-dealt layout
:class: warning

The table above was measured with the contiguous layout; the 8× H200 benchmark of the
cost-dealt layout is queued.
:::

## The 56Ni run

56Ni in the full pf shell with GXPF1A {cite:p}`gxpf1a`: $D = 1{,}087{,}455{,}228$, the largest
case run so far, and the physically meaningful $10^9$ case (a single major shell, so no
spurious center-of-mass states).

| | |
| --- | --- |
| Hardware | one node, 8× H200 |
| Settings | 10 states, block 4, 60 Lanczos vectors, residual tolerance $10^{-8}$, warm start from at most 5 nucleons outside 0f7/2 |
| Matvecs | 732 |
| Time | 673 s end to end: 61 s tables, 610 s solve, 2 s $J$ |
| Peak device memory | 98 GB per GPU |
| Result | $0^+$ ground state at −205.7078 MeV, first $2^+$ at 2.60 MeV, all 10 states with good $J$ |
| Checkpoint/resume | a run killed after its first checkpoint resumed to the same energies, residuals and matvec count |
| Checkpoint cost | 25 GB per rank, 380 to 450 s to write |

The full level list is in {doc}`tutorials/05-multi-gpu`.

## Every state of a small space

All 85,665 states of 23, 24 and 25Mg (sd, USDB), with all neutron spectroscopic amplitudes
between them and both sum rules closed to $10^{-11}$: 2.1 h on one 32-core CPU node (see
{doc}`gpu/dense`).
