# Validation

cosmo_gpu is checked against CoSMo {cite:p}`cosmo`, KSHELL {cite:p}`kshell`, the published
PSDPF {cite:p}`psdpf` and JUN45 {cite:p}`jun45` results and a brute-force reference that stores $H$ element by element.
Most of these checks run as automated tests.

## Summary

| Reference | Agreement |
| --- | --- |
| KSHELL, same interaction file | $10^{-8}$ MeV (lowest 10 states per tested case; lowest 8 in the multi-GPU $10^8$-state check), identical $J$ |
| CoSMo energies | $6\times10^{-7}$ MeV (its printed digits), identical $J$ |
| CoSMo operators | B(E2) $2\times10^{-5}$ relative, occupations $6\times10^{-6}$, spectroscopic factors $2\times10^{-5}$, M1 within $5\times10^{-5}$; stage-7 runs (E1-E4, M1-M3, GT, F, moments) to CoSMo's 6 printed digits |
| PSDPF paper | all printed digits |
| JUN45 paper | 93 of 102 printed values to all digits; 9 about one unit off in the last digit (at most 0.93 keV, $1.2\times10^{-3}\,\mu_N$) |
| Internal | tables and kernels $10^{-13}$ relative; sum rules $10^{-10}$ |
| Level densities | stochastic $N(E)$ and $\rho(E)$, total and per $J$, within 4 standard errors of the exact level counts (20Ne, 22Na, 24Mg) |

## KSHELL

Both codes read the same KSHELL interaction file, converted from the repository's files by
KSHELL's own converter; KSHELL's energies are read at full precision.

| Quantity | Cases | Agreement |
| --- | --- | --- |
| Dimensions, energies, $J$ | sd USDB: 20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si | $10^{-8}$ MeV |
| | pf KB3G: 44Ti, 46Ti, 48Cr | $10^{-8}$ MeV |
| | spsdpf FSU9: 33Al 0ħω⁺ and 1ħω⁻, 20Ne and 22Na 1ħω⁻ | $10^{-8}$ MeV |
| | f5pg9 (jj44) JUN45 (KSHELL's `jun45.snt`): 60Zn, 62Ni (both parities), 64Ni, 68Ni, 63Cu, 62Zn, 64Zn, 66Zn, 64Ge; JJ44B: 62Ni, 64Ni, 66Ni, 62Zn, 66Zn, 64Ge (up to $2.45\times10^6$ states) | $10^{-8}$ MeV |
| | the catalogue `f5pg9 jun45` itself (OXBASH file, $(58/A)^{0.3}$ from its header) against KSHELL on the same file converted by `nushell2snt.py`: 60Zn, 62Ni, 62Zn | $10^{-8}$ MeV; KSHELL's own `jun45.snt` is the catalogue file rounded to 5 decimals (checked element by element, with the same mass factor) |
| With a Lawson term | psdpf 1ħω⁻: 17O, 20Ne; spsdpf 1ħω⁻: 20Ne; spsdpf 0–2ħω⁺: 12C, 16O | $10^{-8}$ MeV; $\langle O\rangle$ to KSHELL's printed digits |
| Several GPUs, $10^8$ states | spsdpf 1–3ħω⁻: 24Mg ($2.06\times10^8$); pf KB3G: 52Fe and 54Fe ($1.1\times10^8$, $3.5\times10^8$) | lowest 8 states to $10^{-8}$ MeV, identical $J$ (passes) |
| B(E2), B(M1) | 20Ne, 24Mg, 44Ti, 33Al 0ħω⁺, 60Zn and 62Ni JUN45, 62Ni JJ44B, against KSHELL's `transit.exe` | $10^{-7} + 10^{-4}\,|B|$ |
| Occupations | the same cases | KSHELL's printed digits |

## CoSMo

Against CoSMo's `DEXHVJTcsb` (energies), `XSHLEMB` (E$\lambda$, M$\lambda$, GT, F),
`XSHLAO` (occupations) and `XSHLSF` (spectroscopic factors), with interaction files read in
single precision as CoSMo reads them. States CoSMo did not converge are not compared; states
are matched by CoSMo's names ($J^\pi(k)$), and only the pairs CoSMo printed
(`test_cosmo_ops.py`, `test_cosmo_stage7.py`).

| Quantity | Cases | Agreement |
| --- | --- | --- |
| Energies and $J$ | sd USDB: 18O, 19O, 20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si | $6\times10^{-7}$ MeV |
| | spsdpf FSU9: 33Al 0ħω⁺ and 1ħω⁻, 20Ne 1ħω⁻, 22Na 1ħω⁻ (2 converged CoSMo states) | $6\times10^{-7}$ MeV |
| | f5pg9 JUN45 (CoSMo's $(58/A)^{0.3}$ `formulascale`): 60Zn, 62Ni, with their B(E2) | $6\times10^{-7}$ MeV; B(E2) $2\times10^{-5}$ relative |
| Basis dimensions | every committed CoSMo system file, plus the 22Na, 24Mg, 28Si 1ħω⁻ dimensions of CoSMo runs (up to 3,834,452) | exact |
| Occupation truncation | 24Mg USDB, at most 2 nucleons in 1s1/2 + 0d3/2 | 2,829 states, exact |
| Operators | sd USDB | as in the summary |
| Units of B, Weisskopf units | E2, M1 of 20Ne, 22Na, 24Mg, 25Mg; E4, M3; E1, M2, E3 of 33Al | CoSMo's `Bu` and `W` exact to its printed digits |
| B(E4), B(M3); E2, M1 at 2M = 2 | sd USDB: 20Ne, 22Na (2M = 2: the odd $J_i + K + J_f$ pairs CoSMo leaves out at M = 0) | $5\times10^{-6}$ relative (tolerance $2\times10^{-5}$ E, $5\times10^{-5}$ M) |
| Parity-changing, across shells | spsdpf FSU9 1ħω⁻ → 0ħω⁺: E1, M2, E3 of 33Al; E1 of 20Ne | $5\times10^{-6}$ relative (404 pairs) |
| Moments Q, μ | 20Ne, 22Na (also 2M = 2), 24Mg, 25Mg | $2\times10^{-5}$ (E2), $5\times10^{-5}$ (M1) |
| B(GT), B(F), log ft (GT: CoSMo's; F: CoSMo's + $\log_{10}1.27^2$, its error) | 20F → 20Ne (β⁻, 2M = 0 and 2), 22Mg → 22Na (GT, F), 22Na → 22Ne (β⁺, 2M = 0 and 2) | B $5\times10^{-6}$ relative, log ft $10^{-5}$ |
| TT and JJ terms | 22Na USDB with CoSMo's `<matrix TT=1>` and `<matrix JJ=0.2>` | $6\times10^{-7}$ MeV, matched by $(J, T)$ |
| SDI and Coulomb ({doc}`how-it-works/interactions`) | `Delta`: 20Ne (alone, with USDB s.p.), 22Na USDB; `Coulomb`: 18Ne, 20Ne USDB, 20Ne FSU9 1ħω⁻ | $6\times10^{-7}$ MeV |
| Neutron transfer around 24Mg | PSDPF, 76 states matched by label | $\Delta A^2 \le 2.9\times10^{-4}$, $\Delta E_x \le 5.8$ keV |

In our transfer runs around 24Mg (see {doc}`tutorials/04-mg-transfer`), every sum rule closes
to $6\times10^{-15}$, and proton transfer equals neutron transfer to $3.4\times10^{-12}$, as
isospin symmetry requires without Coulomb.

Strength functions read without folding (`strength.estimate`, `--grid`; 20Ne E2 and
20Ne → 21Ne, 60 reorthogonalized steps, against the dense spectra): every line lies within its
residual of an eigenvalue of its $J$ and, where the residual is below $10^{-6}$, carries that
state's exact strength ($10^{-9}$); the exact cumulative strength lies within the bounds at
3,001 energies; the cumulative reaches each total (the sum rule, $10^{-10}$); and $S(E) \ge 0$
with PCHIP in $L$.

## Level densities

`density` is checked against counting discrete levels (`test_level_density.py`). The exact
levels of 20Ne and 22Na (dimensions 640 and 6,116) come from the dense all-states reference
({doc}`how-it-works/observables`), and those of 24Mg below about 200 levels from block Lanczos.
$N(E)$ and $\rho(E)$ are the unsmoothed estimates of
{ref}`Reconstructing S(E) and ρ(E) <peaks-to-densities>`, compared with exact level counts.

| Check | Agreement |
| --- | --- |
| Weights of a pivot | sum to $D$ to $10^{-12}$; moments $\langle r\vert H^m\vert r\rangle$, $m < 2N$, to $10^{-9}$ |
| Reorthogonalized, $N = D$ (20Ne) | the Ritz values are all 640 levels ($10^{-9}$ MeV), the weights $\lvert\langle n\vert r\rangle\rvert^2$ |
| Converged Ritz values | exact steps: per pivot $N(E) = \sum_{E_n \le E} \lvert\langle n\vert r\rangle\rvert^2$ to $10^{-9}$ (20Ne, $N = D$ reorthogonalized; 20Ne $J$ parts that converge, $2J = 12$ to 16), $\rho = 0$ between them |
| Chebyshev-Markov-Stieltjes bounds | hold for every pivot of a 30-step 20Ne run, at 400 energies |
| $N(E)$ of 20Ne, 22Na; 24Mg (slow) | within 4 standard errors on an energy grid (on 60 energies up to 30 MeV of excitation, 32 pivots: largest deviation 2.3 standard errors for 20Ne at 100 steps, 1.9 for 22Na at 150; the four interpolations are compared in {ref}`peaks-to-densities`) |
| Anchor fraction | 0 and 1 give the step values just below and above each unconverged node; PCHIP stays monotone |
| $\rho(E)$ of 20Ne, 22Na | nonnegative; its integral plus the converged levels gives the increase of $N(E)$ to $10^{-4}$ |
| $N(E)$ of 56Fe, fp, GXPF1A ($D = 5\times10^{8}$, 32 pivots of 100 steps, 4 GPUs) | against the 150 lowest levels: within 3.1 standard errors at 25 energies up to 6.3 MeV of excitation (exact steps at the two lowest levels; a one-off check, not in the test suite) |
| Error versus pivots (22Na) | the spread of 8-pivot means is 4 times (within 2.8–5.5) the error of 128 pivots: $1/\sqrt{R}$ |
| $J$ parts | sum to the pivot (checked to $10^{-6}$; measured $2\times10^{-12}$ in 22Na, $5\times10^{-10}$ in 46Ti fp, slow test); their weights to $D$, moments to the total's ($10^{-10}$) |
| $\rho_J$ of 20Ne, 22Na | every $J$: weight share and $N_J(E)$ within 4 standard errors of the exact counts per $J$ (22Na, 100 steps, 60 energies: largest deviation 2.8) |
| CPU, GPU, several GPUs (and thread ranks) | the same pivots bitwise; Ritz values to $10^{-11}$ MeV (short runs); moments to $10^{-10}$; $N_J(E)$ of $J$ parts to 0.4% (their unconverged Ritz values move with rounding) |

## Published results

The binding energies, shell gaps and the 40Ca 0⁻ state of the PSDPF paper are reproduced to all
printed digits; see {doc}`tutorials/03-psdpf-published`.

From the JUN45 paper {cite:p}`jun45` (its Table III), the calculated excitation energies and the
magnetic moments with free and with quenched ($0.7 g_s$) spin g factors of 34 states in
57–65Ni, 57–65Cu and 62–65Zn, full f5pg9 space (`test_published_jun45.py`; neither depends on
the oscillator length). 93 of the 102 printed values agree to every digit; nine are about one
unit off in the last digit: both moments of the 60Ni 2⁺ (ours $-0.2712$, $-0.1899$; printed
$-0.270$, $-0.189$) and seven excitation energies, by at most 0.93 keV (65Ni 9/2⁺, 62Cu 4⁺, 64Cu
1⁺ and 6⁻, 65Cu 5/2⁻, 64Zn 2⁺, 65Zn 3/2⁻). Rounding the printed matrix elements to 4 decimals
moves these values by about $10^{-4}$, so it does not account for them.

## Running the tests

From `cosmo_gpu/`:

| Suite | Command | What |
| --- | --- | --- |
| CPU | `uv run pytest` | everything not marked slow |
| Slow | `uv run pytest -m slow` (in a job: `sbatch slurm/cpu_job.sb pytest -m slow`) | larger physics checks |
| GPU | `sbatch slurm/gpu_tests.sb` | the GPU tests, one GPU |
| Several GPUs | `sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/dist_tests.sb` | the multi-GPU tests; `-m slow -k kshell` for the $10^8$-state KSHELL check |

GPU tests skip unless a GPU is visible; multi-GPU tests skip unless run under `srun` with
several GPU tasks.

:::{dropdown} What each test module checks

- `test_kshell.py`, `test_cosmo_usdb.py`, `test_cosmo_fsu9.py`, `test_cosmo_ops.py`,
  `test_cosmo_xml.py`, `test_published.py`: the agreements above.
- `test_reference_csr.py`: the brute-force stored $H$ (symmetric, commutes with $J_+$, exact
  $J$).
- `test_operator_tables.py`, `test_transfer_tables.py`, `test_one_body_species.py`,
  `test_matvec_refs.py`, `test_onthefly.py`: tables and the CPU kernel against the stored $H$
  and frozen references.
- `test_gpu.py`, `test_multigpu.py`, `test_distributed.py`, `test_checkpoint.py`,
  `test_backend_memory.py`: the GPU kernel, distributed solves (also with threads standing in
  for GPUs), checkpoints and the host-memory limit.
- `test_lanczos.py`, `test_solver_options.py`, `test_progress.py`: the solver and its options.
- `test_operators.py`, `test_strength.py`, `test_one_nucleon.py`, `test_spectroscopy.py`,
  `test_center_of_mass.py`: sum rules, strength functions, the dense all-states reference, the
  Lawson term.
- `test_level_density.py`: level densities against the exact level counts.
- `test_basis.py`, `test_truncation.py`, `test_interaction.py`, `test_snt.py`,
  `test_modelspace.py`, `test_input_errors.py`, `test_edge_cases.py`: inputs (including the
  refused ones), basis and truncations.
- `test_cli_ops.py`, `test_docs_examples.py`, `test_plan.py`: the commands, including every CPU
  example on this site.
:::
