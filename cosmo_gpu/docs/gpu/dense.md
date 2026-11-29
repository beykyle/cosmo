# Every state: dense solves

Lanczos gives the lowest states. For a small space, every state (and every spectroscopic
amplitude between all of them) is in reach of a dense diagonalization (`spectroscopy.py`).

## Two dense paths

- **Small solves in every command.** At 2,000 states or fewer, every `--matvec` path builds
  $H$ from the operator tables and diagonalizes it densely; no Lanczos is run.
- **All states of a space** up to $D \approx 60{,}000$ (`spectroscopy.all_states`): two
  $D\times D$ FP64 arrays (31 GB at $D = 44{,}133$; about $3D^2$ doubles at the peak, 86 GB at
  60,000, plus LAPACK workspace), with LAPACK on the CPU or cuSOLVER (through CuPy) on the GPU.

## Good J for every state

The all-states solver diagonalizes $H + \alpha J^2$ instead of $H$. The two commute, so the
eigenvectors are the same, and states of different $J$ that are degenerate in $H$ are split by
$\alpha[J(J+1) - J'(J'+1)]$; the energies are $E = \lambda - \alpha J(J+1)$, with $J$ read from
$\langle J^2\rangle = \lVert J_+\psi\rVert^2 + M(M+1)$.

That alone left some states $J$-mixed at the $10^{-8}$ level: LAPACK mixes close eigenvalues of
different $J$ (22Ne has a $J = 1$ and a $J = 7$ state within $1.3\times10^{-7}$ MeV of each
other after the shift). So each $J$ sector is projected with a polynomial in $J^2$ ($J^2$
applied on the fly as an M-scheme operator) and $H$ is re-diagonalized in it. Every eigenvector
then has good $J$ to $10^{-11}$.

## Batched spectroscopic amplitudes

Instead of a loop over pairs of states, for each orbit and species one sparse
$a^\dagger_{j,m}$ is applied to all initial eigenvectors and one dense GEMM is taken against all
final eigenvectors, then a Clebsch-Gordan factor per pair from the $J$ labels (a second $M$
component, or $J_+$ ladders, when that coefficient vanishes). The output is $A$ and $S$ for
every (initial, final, orbit), and both sum rules for every initial state:

$$
\sum_f S_{\text{removal}} = n_j,\qquad
\sum_f \frac{2J_f+1}{2J_i+1}\,S_{\text{addition}} = (2j+1) - n_j.
$$

## The cuSOLVER limit

cuSOLVER's `syevd` fails with `CUSOLVER_STATUS_INVALID_VALUE` at $D = 44{,}133$ (25Mg sd, on an
H200), while $D = 28{,}503$ runs (in 233 s against 2,592 s on 32 CPU cores). Above
`DENSE_MAX_GPU = 40,000` a GPU request therefore diagonalizes on the CPU with LAPACK and warns
(`tests/test_spectroscopy.py` checks the fallback without CuPy).

## Measured: every state of 23, 24 and 25Mg

sd shell, USDB, one 32-core CPU node (`tools/mg_spectroscopy.py`,
`tools/mg_spectroscopy_cpu.json`):

| Nucleus | $D$ | Diagonalization | Worst $J$ purity | Ground state (MeV) |
| --- | --- | --- | --- | --- |
| 23Mg | 13,029 | 429 s | $4.6\times10^{-12}$ | −70.749690 |
| 24Mg | 28,503 | 2,592 s | $7.5\times10^{-12}$ | −87.104449 |
| 25Mg | 44,133 | 4,196 s | $1.1\times10^{-11}$ | −94.401280 |

All 85,665 states, then all neutron amplitudes 23 ↔ 24 ↔ 25 in 398 s: 2.1 h in total. Both sum
rules close for every 24Mg state and orbit, to $1.8\times10^{-12}$ (removal) and
$7.1\times10^{-12}$ (addition). The 25Mg ground state agrees with BIGSTICK's published
reference (−94.40128 MeV) and the lowest ten energies of each nucleus with Lanczos to
$10^{-10}$ MeV.

For CoSMo, `DEXHVJTcsb -l` sets the dimension below which it builds a dense matrix and
diagonalizes it with Eigen's serial solver; its $J$ shift exists as an optional `JJ` attribute,
off by default. Its spectroscopic factors (`XSHLSF`) are a per-pair loop without sum rules.

:::{admonition} TODO: H200 timing
:class: warning

The GPU timing of the same all-states run (24Mg on cuSOLVER, 23Mg and 25Mg as the limit
allows) is pending.
:::
