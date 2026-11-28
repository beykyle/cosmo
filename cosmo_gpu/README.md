# cosmo_gpu

An M-scheme shell-model CI code written in Python, with a factorized on-the-fly matvec: Numba on
CPU and CuPy on GPU. It lives inside a fork of [CoSMo](https://github.com/alvolya/cosmo). It reads
CoSMo's interaction catalogue (`../interactions`) and KSHELL `.snt` files, and uses CoSMo and
KSHELL as numerical oracles. The design and staged plan are in
[`docs/design-plan.md`](docs/design-plan.md).

## Status

Stages 1 (CPU reference), 0b (GPU smoke test), 2 (operator layer), 3 (on-the-fly CPU kernel) and 4 (GPU kernel) are complete; stage 5 (multi-GPU) is in validation, with its simplification (5.1) done, two of three multi-GPU speedups (5.2) in, all-states spectroscopy for small spaces (5b) done and the Lawson term (stage 6) in. The code has:

- valence spaces and OXBASH isospin interactions (multi-file, scaled, mass-dependent) from
  CoSMo's `int.xml`, KSHELL `.snt` proton-neutron interactions (`--snt`), and CoSMo system
  XML files (nucleus, space, Hamiltonian and truncations of a CoSMo job);
- Nħω and orbit-occupation truncations with CoSMo's semantics, and mixed-parity spaces;
- M-scheme basis as proton × neutron blocks of (partition, M) sub-blocks, built partition by
  partition so a truncated space is never enumerated in full;
- block thick-restart Lanczos behind a vector-backend interface (NumPy and CuPy backends);
- operator tables for H and J+ (jump, coupling, same-species and task tables) and the
  block costs for multi-GPU layouts;
- an on-the-fly matvec (Numba) that applies H and J+ from those tables without storing H, with
  the kernel ABI's source/destination ranges and accumulate flag (`--matvec otf`, the default above
  2,000 states, below which H is diagonalized densely); 48Cr in the pf shell (D = 1,963,461) matches KSHELL to 1e-8 MeV;
- the same matvec as one CUDA kernel with the Lanczos solve on the GPU (`--matvec gpu`, needs the
  `gpu` extra): 28Si spsdpf 1ħω (D = 3.8 x 10^6, 10 states) in 21 s on one A100, 31x faster
  than KSHELL on 16 cores and 7.9x faster than KSHELL on a 192-core node, with both codes on
  KSHELL's stopping rule and solver sizes;
- multi-GPU solves (one process per GPU in an `srun` step, NCCL ring exchange, single node and
  across nodes) with checkpoint/resume, blocks dealt to ranks by cost, and warm starts from
  smaller truncations: 56Ni in the full pf shell (D = 1.09 x 10^9) solves in 11 minutes on 8
  H200; 52Fe and 54Fe (pf) and 24Mg spsdpf 1-3ħω (D up to 3.5 x 10^8) match KSHELL with
  identical J and run 13 to 17x faster on 4 H200 than KSHELL on a 192-core node (same stopping
  rule and solver sizes);
- E2, M1, Gamow-Teller, occupations, one-body densities and spectroscopic factors with reduced
  matrix elements (particle-conserving operators on the operator tables), and Lanczos strength
  functions;
- every state of a small space (D up to about 6 x 10^4) by dense diagonalization of H + alpha J^2
  with exact J sectors, batched spectroscopic amplitudes and both sum rules
  (`spectroscopy.py`): 23Mg, 24Mg, 25Mg sd in 2.1 h on one CPU node, sum rules to 1e-11;
- the Lawson term (`--lawson BETA_CM`, KSHELL's beta_cm), with an inert core folded in as
  KSHELL does (equal to the Strasbourg `com.int` that CoSMo's psdpf Hamiltonian carries);
  Hamiltonians that already carry one (psdpf, CoSMo's `Lawson=` attribute) apply it on
  reading, refuse a second `--lawson` and report N_cm per level;
- one-nucleon addition and removal strength (`transfer`): rectangular operator tables,
  J-resolved Lanczos strength functions, resolved spectroscopic factors and sum rules.

Agreement with CoSMo, to its printed precision (`tests/test_cosmo_*.py`):
- sd USDB: 18O, 19O, 20Ne, 22Na, 24Mg, 25Mg, 26Al and 28Si;
- psdpf (`spsdpf`) FSU9: 33Al at 0ħω and 1ħω, 20Ne at 1ħω, and 22Na at 1ħω (slow test);
- basis dimensions up to 28Si at 1ħω (3,834,452).

Agreement with KSHELL on the same `.snt` input, to 1e-8 MeV (`tests/test_kshell.py`): sd USDB,
pf KB3G (44Ti, 46Ti) and psdpf FSU9 cases; B(E2), B(M1) and occupations against `transit.exe`.
See the KSHELL section below.

Operators: sum rules to 1e-10 (`tests/test_operators.py`, `tests/test_strength.py`); E2, M1,
occupations and spectroscopic factors against CoSMo `XSHLEMB`, `XSHLAO` and `XSHLSF`
(`tests/test_cosmo_ops.py`).

## Install and run

The package is a [uv](https://docs.astral.sh/uv/) project. Python ≥ 3.12 is required, and
`uv.lock` pins every dependency. From `cosmo_gpu/`:

```bash
uv sync                                     # creates .venv with the package and dev tools
uv run cosmo-gpu levels 24Mg sd usdb -n 10  # or: uv run python -m cosmo_gpu levels ...
uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10
uv run cosmo-gpu levels 48Cr fp kb3g -n 10   # H on the fly, never stored (use a Slurm job)
uv run cosmo-gpu levels 48Cr fp kb3g --matvec gpu -n 10   # on a GPU node, with the gpu extra
uv sync --extra gpu                         # add CuPy (also: mpi, io)
uv run cosmo-gpu levels 24Mg --snt tests/data/kshell/snt/usdb_from_int.snt  # a KSHELL file
uv run cosmo-gpu levels tests/data/cosmo_fsu9/33Al_1hw-.xml   # rerun a CoSMo system file
uv run cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 -n 6
uv run cosmo-gpu sf 24Mg 25Mg sd usdb -n 3                    # adding one neutron
uv run cosmo-gpu strength 20Ne sd usdb --op M1 --steps 100
```

Interaction files are found through `$SMINTPATH` (as set by CoSMo's `cosmovar.sh`), otherwise
in `$COSMO/interactions`, otherwise in this repository's `interactions/`.

## Multi-GPU runs

Inside an `srun` step with several tasks, `--matvec gpu` distributes the solve over one GPU per
task. `tools/gpu/levels.sb` wraps this with checkpoints; resubmitting the same command resumes:

```bash
sbatch --nodes=1 --ntasks-per-node=8 --gpus-per-node=h200:8 tools/gpu/levels.sb CKPT_DIR \
  56Ni fp gx1a -n 10 --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

Solver options (all paths): `--ncv` (Lanczos basis size), `--n-keep` (Ritz vectors kept at a
restart), `--block`, `--tol`, `--criterion residual|eigenvalue` (`eigenvalue` is KSHELL's
stopping rule, for like-for-like comparisons), `--start-hw MIN:MAX` and `--start-rejection ...`
(start from the lowest states of a smaller truncation), `--max-restarts`, `--vectors DIR`.
Multi-GPU only: `--checkpoint DIR`, `--resume`, `--checkpoint-every SECONDS` (default 3600).
The Lanczos basis and working blocks must fit on the GPUs: a run that does not fit stops before
the solve and says how many GPUs it needs (56Ni, D = 1.09 x 10^9, 10 states: one 8x H200 node).
The solver warns when the basis is too small for the number of states (fewer than two new blocks
per restart cycle), which can stall convergence. Multi-GPU tests: `tools/gpu/dist_tests.sb`.
Job scripts in `tools/` write their logs to `logs/<job-name>-<job-id>.out`.

For scale: 56Ni in the full pf shell (GXPF1A, D = 1.09 x 10^9, 10 states) takes 11 minutes on
one 8x H200 node. A checkpoint at that size is about 25 GB per rank and takes 6 to 8 minutes to
write, so keep the default hourly interval unless the job is short of time.

## Checks

Run all of these from `cosmo_gpu/`. Every commit must pass them, and CI runs the same set:

```bash
uv run ruff check .          # lint (rules in pyproject.toml)
uv run ruff format --check . # formatting
uv run mypy                  # strict type checking
uv run pytest                # fast tests; `uv run pytest -m slow` for 28Si (use a Slurm job)
```

`uvx pre-commit install` at the repository root runs ruff and mypy on staged `cosmo_gpu` files.

Conventions: angular momenta are stored doubled (`j2`, `m2`), so they are integers. Arrays carry
their dtype in the type (`NDArray[np.uint64]`, `NDArray[np.int64]`, ...), because index widths
are part of the kernel ABI. Numba kernels live in `*_kernels.py`, and typed wrappers carry the
public API.

## KSHELL references

KSHELL (fork GaffaSnobb/kshell, pinned commit) is the second oracle: double precision, the same
`.snt` input, and the same thick-restart block Lanczos family. Its license is unclear, so it is
built outside this repository and only its outputs are committed.

```bash
tools/kshell/build_kshell.sh                                 # clone + build into ~/kshell
uv run python tests/data/kshell/make_snt.py                  # repo .int -> snt/ (KSHELL's nushell2snt)
sbatch tests/data/kshell/kshell.sb                           # run kshell.exe -> kshell_reference.json
```

`KSHELL_DIR` overrides `~/kshell`. `run_kshell.py` writes partitions with KSHELL's
`gen_partition`, so truncated dimensions are KSHELL's own, and reads eigenvalues at full
precision from the `.wav` header (the log prints only 5–6 decimals).

## GPU checks

GPU runs need a separate environment with the `gpu` extra, created once on the login node:
`UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu`. `tools/gpu/gpu_tests.sb` runs
`tests/test_gpu.py` on one GPU. The stage-0b smoke test (an FP64 CSR gather `RawKernel` and
block Lanczos on `CupyBackend` against NumPy, on V100, V100S, A100, L40S and H200) is recorded
in `tools/gpu/smoke_results.jsonl` and summarized in `docs/design-plan.md`; its script was
removed in stage 5.1.
