# Validation

cosmo_gpu is written from published algorithms, not translated from another code. CoSMo
{cite:p}`cosmo` and KSHELL {cite:p}`kshell` are its numerical oracles, and a test-side
reference implementation that builds $H$ element by element from bitstrings, with no
factorization, checks every table and kernel.

## Code-to-code agreement

### CoSMo

Against CoSMo's `DEXHVJTcsb` (energies, $J$, dimensions) and its `XSHLEMB`, `XSHLAO` and
`XSHLSF` (operators), with interaction-file numbers rounded to single precision as CoSMo reads
them. CoSMo prints six decimals; states CoSMo did not converge (eigenvector error above
$10^{-6}$) are not compared.

| Quantity | Cases | Agreement |
| --- | --- | --- |
| Energies and $J$, sd USDB | 18O, 19O, 20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si | $6\times10^{-7}$ MeV |
| Energies and $J$, spsdpf FSU9 | 33Al 0ħω⁺ and 1ħω⁻, 20Ne 1ħω⁻, 22Na 1ħω⁻ (slow) | $6\times10^{-7}$ MeV |
| Basis dimensions | every committed CoSMo system file, up to 28Si spsdpf 1ħω⁻ (3,834,452) | exact |
| Occupation truncation | 24Mg USDB, at most 2 nucleons in 1s1/2 + 0d3/2 | 2,829 states, exact |
| B(E2), occupations | sd USDB | 6 significant digits |
| B(M1) | sd USDB | $5\times10^{-5}$ relative (see below) |
| Spectroscopic factors | 24Mg ↔ 25Mg, sd USDB (slow) | $2\times10^{-5}$ relative |
| Neutron $A^2$ around 24Mg, PSDPF (25Mg 0ħω⁺/1ħω⁻, 23Mg 0ħω⁺) | 76 states matched by label; 48 more matched to converged strength-function peaks | $\Delta A^2 \le 2.9\times10^{-4}$, $\Delta E_x \le 5.8$ keV; $\Delta A^2 \le 7.9\times10^{-6}$ (see {doc}`tutorials/04-mg-transfer`) |
| Center-of-mass files | `com.int`, `spsdpfcm.int`, `psdcm.int`, `sdpfcm.int`, `sdf7p3cm.int` | equal to this code's $O$ to their printed digits |

With double-precision inputs the energies stay within $3\times10^{-6}$ MeV of CoSMo's.
BIGSTICK's 25Mg USDB reference (ground state −94.40128 MeV) is matched as well.

CoSMo behaviours found while validating, which matter when comparing with it:

- It parses interaction files in single precision (`std::stof`), which shifts levels by about
  $10^{-6}$ MeV; `--cosmo-float32` reproduces it.
- Its Nħω reference configuration is the first $n$ m-orbits in file order (harmless for spaces
  listed in ascending quanta, such as `spsdpf`).
- Some Davidson states stop unconverged at its iteration cap (24Mg USDB $3^+_1$, eigenvector
  error 0.21).
- Its M1 strengths are uniformly $2.5\times10^{-5}$ (relative) lower than this code's and
  KSHELL's, a constant inside its operator; this code matches KSHELL to $10^{-7}$.
- `XSHLSF` requires the parent to have one nucleon more than the daughter.

### KSHELL

Same `.snt` input in both codes, double precision throughout. The `.snt` files are converted
from the repository's OXBASH files by KSHELL's own `nushell2snt.py`
(`tests/data/kshell/make_snt.py`), and KSHELL's energies are read at full precision from its
`.wav` files (its log prints only five or six decimals).

| Quantity | Cases | Agreement |
| --- | --- | --- |
| Dimensions, energies, $J$ | sd USDB: 20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si | $10^{-8}$ MeV |
| | pf KB3G: 44Ti, 46Ti; 48Cr ($D = 1{,}963{,}461$, on the fly, CPU and GPU; slow) | $10^{-8}$ MeV |
| | spsdpf FSU9: 33Al 0ħω⁺ and 1ħω⁻, 20Ne and 22Na 1ħω⁻ | $10^{-8}$ MeV |
| With the Lawson term, 1ħω | 17O and 20Ne psdpf 1ħω⁻ (4He core folded, $\beta_\mathrm{cm} = 10$ MeV); 20Ne spsdpf 1ħω⁻ (FSU9 with its own `spsdpfcm.int` plus `beta_cm` = 10 on both sides: $20\,O$) | $10^{-8}$ MeV; $\langle O\rangle$ to KSHELL's printed digits |
| With the Lawson term, 2ħω | 12C ($D = 17{,}725$) and 16O ($D = 1{,}245$) spsdpf 0–2ħω⁺, FSU9 converted without its `spsdpfcm.int`, $\beta_\mathrm{cm} = 10$ MeV | $10^{-8}$ MeV for the lowest 10 states; $\langle O\rangle$ to KSHELL's printed digits |
| Multi-GPU, $10^8$ states | 24Mg spsdpf 1–3ħω⁻ ($2.1\times10^8$), 52Fe and 54Fe KB3G ($3.5\times10^8$) | six printed decimals, identical $J$ |
| Isospin-to-pn conversion | every coupled matrix element, USDB, KB3G, FSU9 | $10^{-7}$ (8 printed decimals) |
| B(E2), B(M1) | against `transit.exe`, same charges, g factors and $b$ | $10^{-7}$ + $10^{-4}$ relative (KSHELL prints 8 decimals and its eigenvectors are good to about $\sqrt{\mathrm{tol}}$) |
| Occupations | against KSHELL's printed occupations | its printed digits |

The multi-GPU row compares with KSHELL's printed energies. Against KSHELL's float64 energies,
the slow multi-GPU test `test_large_case_matches_kshell` (`sbatch ... slurm/dist_tests.sb
-m slow -k kshell`) solves 24Mg spsdpf 1–3ħω⁻ ($D = 2.06\times10^8$), 52Fe and 54Fe KB3G
($1.10\times10^8$, $3.45\times10^8$) on four GPUs and checks the lowest 8 energies to
$10^{-8}$ MeV and their $J$. It passed on 4× A100 (Nov 29, 2026): 21, 3 and 9 minutes.

In the 2ħω cases KSHELL is asked for 15 states and the comparison keeps the lowest 10: under
its eigenvalue-change rule KSHELL's highest requested states stayed $2\times10^{-8}$ MeV (16O,
solved densely here) and $1.4\times10^{-7}$ MeV (12C) away from convergence. The 20Ne spsdpf 1ħω⁻ case is named
`20Ne_1hw-_cm20` in the reference file, because both sides carry $20\,O$: FSU9's own
center-of-mass file and `beta_cm` = 10.

KSHELL's own partitions (`gen_partition`) give the same truncated dimensions as this code and
CoSMo. Converting `fp/kb3g.int` exposed a header that declared 194 matrix elements and listed
195, so the converter silently dropped one ($p_{1/2}^2$, $J=1$, $T=0$); the header is fixed in
the repository and the conversion script checks every file's count.

### Published results

The PSDPF paper {cite:p}`psdpf` (section 5) is reproduced with the catalogue's `psdpf psdpf`
Hamiltonian (`tests/test_published.py`, CPU, about 30 s; walk-through in
{doc}`tutorials/03-psdpf-published`):

| Quantity | This code | Published |
| --- | --- | --- |
| Binding energies ($BE = -E$) of 15O, 16O, 17O | 104.297, 118.703, 121.840 MeV | 104.3, 118.7, 121.84 MeV |
| Binding energies of 39Ca, 40Ca, 41Ca | 338.849, 352.139, 358.194 MeV | 338.85, 352.14, 358.19 MeV |
| 0p1/2–0d5/2 gap at 16O, $2BE(A) - BE(A+1) - BE(A-1)$ | 11.270 MeV (11.26 from the rounded BEs) | 11.26 MeV |
| 0d3/2–0f7/2 gap at 40Ca | 7.236 MeV (7.24 from the rounded BEs) | 7.24 MeV |
| First $0^-$ of 40Ca above the $0^+$ ground state | 5.373 MeV | 5.37 MeV |

Every binding energy agrees to the printed digits; the paper evidently took its gaps from its
rounded binding energies.

### Internal consistency

- Operator tables reproduce the test-side stored $H$ and $J_+$ to $10^{-13}$ relative (sd, pf
  from `.snt`, spsdpf 1ħω⁻); rectangular tables ($a^\dagger$, $a$, charge exchange) equal the
  stored operators exactly.
- The CPU and GPU kernels reproduce frozen random-vector matvec references to $10^{-13}$
  relative, as one call, split into source chunks and on destination sub-ranges; repeated calls
  are bitwise equal.
- Sum rules (E2 and M1 to all final states, Ikeda, Macfarlane-French, both one-nucleon rules)
  hold to $10^{-10}$ or better.
- One-nucleon strength around 24Mg in psdpf and spsdpf (from the 0⁺₁, 2⁺₁ and 4⁺₁): every sum
  rule to $6\times10^{-15}$; proton addition and removal (25Al, 23Na) equal the neutron channels
  to $3\times10^{-12}$, as isospin symmetry requires without Coulomb.
- Distributed runs match single-device runs and are bitwise repeatable on a fixed layout.

## Test suites

All tests live in `cosmo_gpu/tests/` and run with pytest from `cosmo_gpu/`.

| Suite | Command | Where | What |
| --- | --- | --- | --- |
| CPU (default) | `uv run pytest` | laptop, CI | everything not marked slow; GPU tests skip themselves |
| Slow | `uv run pytest -m slow` | a Slurm job (`sbatch slurm/cpu_job.sb pytest -m slow`) | larger physics checks: KSHELL cases above 20,000 states (48Cr, 28Si, ...), CoSMo 26Al, 28Si and 22Na 1ħω, operators of 24Mg and 25Mg, 24↔25Mg spectroscopic factors |
| GPU | `sbatch slurm/gpu_tests.sb` | one GPU | `tests/test_gpu.py`, slow tests included |
| Multi-GPU | `sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/dist_tests.sb` | one task per GPU | `tests/test_multigpu.py`; `-m slow -k kshell` for the KSHELL check at scale |

The GPU tests skip unless CuPy sees a device; the multi-GPU tests skip unless run under `srun`
with several GPU tasks (every rank runs the same tests in the same order, since they are
collectives).

### What each module checks

**Reference and oracles**

`test_reference_csr.py`
: The test-side stored $H$ (built from bitstrings, no factorization): symmetric, commutes with
  $J_+$ (also for odd $A$ and truncated cross-shell bases, a strict check of signs and phases),
  exact spins, $J_+$ annihilates the top $M$; the indexed kernel equals brute force.

`test_cosmo_usdb.py`, `test_cosmo_fsu9.py`, `test_cosmo_ops.py`, `test_cosmo_xml.py`
: Agreement with CoSMo, as in the tables above; the 33Al merged spectrum (5/2⁺ ground state at
  −303.079 MeV, 1/2⁻ at 1.947 MeV); BIGSTICK's 25Mg ground state; CoSMo system files
  (dimensions, attributes, rejections, defaults, the refused `JJ` shift).

`test_kshell.py`
: Agreement with KSHELL on the same `.snt` files, as in the tables above.

`test_published.py`
: The published PSDPF binding energies, gaps and the 40Ca $0^-$, as in the table above.

`test_docs_examples.py`
: The CPU commands shown on this site (getting started, tutorials 1 to 3), rerun through the
  command line; the energies, $J$, $B(E2)$ values and dimensions printed on the pages must match
  to the digits shown, so the pages cannot drift from the code.

**Model space, interaction and basis**

`test_modelspace.py`, `test_interaction.py`, `test_snt.py`
: Orbits, nucleus parsing, catalogue lookup; Clebsch-Gordan values and orthogonality, mass
  scaling as CoSMo, exchange symmetry, antisymmetry and hermiticity of the M-scheme elements;
  `.snt` round trip, mass scaling, exchange phases of neutron-first pairs, refusal of
  unsupported layouts, `.snt` against catalogue names.

`test_basis.py`, `test_truncation.py`, `test_edge_cases.py`
: Sub-block homogeneity, lookups, dimensions; Nħω quanta, partition-first building against full
  enumeration, psdpf dimensions against CoSMo, occupation rejection against CoSMo; edge cases
  from code review (charge exchange with a rebuilt truncation window, `.snt` without a core,
  mixed-parity final states, malformed OXBASH headers).

**Operator tables and kernels**

`test_operator_tables.py`, `test_transfer_tables.py`
: Tables reproduce the stored $H$ and $J_+$ to $10^{-13}$; the task list is well formed; tables
  are much smaller than the stored $H$; rectangular tables (even to odd $A$, both species,
  parity-changing truncated bases, $Z = 0$ chains, permuted multi-GPU layouts) equal the stored
  operators.

`test_matvec_refs.py`, `test_onthefly.py`
: Frozen random-vector references: one call, source chunks (first overwrites, the rest
  accumulate), destination ranges; the on-the-fly operator equals the stored one and is
  deterministic.

`test_gpu.py` (GPU)
: The CUDA kernel against frozen references, the CPU kernel and the stored $J_+$, bitwise
  determinism, launch configurations and wider blocks, rectangular tables and one-nucleon
  strength on the device, GPU levels equal to CPU levels, chunked cuBLAS products against
  NumPy, and (slow) 48Cr against KSHELL.

**Solver**

`test_lanczos.py`, `test_solver_options.py`, `test_start_vectors.py`, `test_progress.py`
: Lanczos against `eigsh`, degenerate spectra, KSHELL's stopping rule, honest residuals for
  nearly invariant start blocks, rank loss from repeated start rows, restart limits; the basis
  plan and the convergence-cliff warning; warm starts embed exactly, give the same levels with
  fewer matvecs, and still find levels of $J$ absent from the start vectors; the stall warning.

**Observables**

`test_operators.py`, `test_strength.py`, `test_one_nucleon.py`, `test_spectroscopy.py`
: Radial integrals, E2/M1 and Gamow-Teller sum rules, Ikeda and Macfarlane-French rules, E2
  from one-body densities, $M$-independence of reduced matrix elements; strength-function
  totals, moments, continued fraction and smoothing; one-nucleon pivots against dense
  amplitudes and both sum rules, $J$ parts, remainders, exact strengths of converged peaks;
  dense all-states solves with good $J$ for every vector and both sum rules for every state,
  and the CPU fallback above the cuSOLVER limit.

`test_center_of_mass.py`
: The center-of-mass operator: spectra in complete 1ħω and 0–2ħω spaces, the catalogue files,
  the folded 4He core against `com.int` and against spsdpf with 0s full, built-in terms and the
  refusal of a second one, warnings for incomplete shells.

`test_cli_ops.py`
: The subcommands end to end: `transitions`, `sf` (including a parity-flipping p-shell case),
  `strength`, `transfer` (sum rules, removal against `sf`, flags for unmeasurable $J_f$), usage
  errors with exit status 2, and the multi-task rules.

**Distribution and checkpoints**

`test_distributed.py`, `test_checkpoint.py`
: Ranks run as threads of one process (no GPU, no MPI): the distributed matvec, $J_+$ and
  Lanczos equal single-rank results and are independent of the rank count and deterministic;
  ring buffer reuse; cost-dealt layouts give the same operator and levels; distributed
  one-nucleon strength; checkpoint generations, killed saves, damaged files, failures and
  layout changes handled on every rank together; resume equals an uninterrupted run.

`test_multigpu.py` (multi-GPU)
: The same on real GPUs over NCCL: frozen references, single-GPU equality and determinism,
  checkpoint and resume, warm starts, the early refusal of a basis that does not fit,
  distributed transfer and one-nucleon strength, and (slow) KSHELL at $10^8$ states.

The test references the suites read are committed with the code; how to regenerate each is on
{doc}`development/references`. Benchmark and validation runs are made with the tools of
{doc}`tools`, which write their records outside the repository (`--out`).

Tolerances in brief: $10^{-13}$ relative for tables and kernels; $10^{-8}$ MeV against KSHELL;
$6\times10^{-7}$ MeV against CoSMo's printed energies; $10^{-10}$ for sum rules and
strength-function moments.
