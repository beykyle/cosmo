# Tools

Besides the `cosmo-gpu` command, `cosmo_gpu/tools/` holds the scripts behind the benchmarks and
validation runs on this site. All run from `cosmo_gpu/` and take `-h`. They write their records
(JSON, CSV, Markdown) to `--out DIR`, read earlier records from `--records DIR` and put external
work directories (KSHELL runs) in `--runs DIR`; each defaults to the current directory, created
if missing. Keep these directories outside the repository: records are not committed.

Every tool runs under one of the generic Slurm templates in `cosmo_gpu/slurm/`: fill in your
site's partition, account and memory lines in the marked block, then submit from `cosmo_gpu/`.

| Template | Runs |
| --- | --- |
| `slurm/cpu_job.sb CMD ...` | a CPU tool, the slow tests or a reference regeneration (`uv run --locked CMD ...`); with `COSMO_SETUP=1`, a CoSMo command |
| `slurm/bench.sb SCRIPT ARGS...` | a GPU tool on one GPU, or one task per GPU (`--gpus-per-node=N --ntasks-per-node=N`) |
| `slurm/levels.sb CKPT_DIR ARGS...` | a multi-GPU `cosmo-gpu levels` with checkpoints (see {doc}`user-guide/gpu-runs`) |
| `slurm/gpu_tests.sb`, `slurm/dist_tests.sb` | the GPU and multi-GPU test suites; the first run creates `.venv-gpu` |

The GPU templates use the `.venv-gpu` environment, which the first `slurm/gpu_tests.sb` run
creates.

## `cosmo-gpu plan`

Predicts the device memory of a `levels` run per GPU count and recommends a setting that fits,
without building tables or using a GPU. A subcommand of `cosmo-gpu`, not a script: see
{doc}`user-guide/plan`.

```console
$ uv run cosmo-gpu plan 56Ni fp gx1a -n 10 --gpus 1,4,8 --device h200
```

Runs anywhere; 21 to 37 s for 56Ni ($10^9$ states), seconds for smaller problems.

## `tools/capacity.py`

Operator-table sizes and build cost at scale: for each case the basis size, host table build
time and peak RSS, bytes per table family, the task count and the remote fraction at 4 and 8
ranks.

```console
$ uv run python tools/capacity.py [NUCLEUS ...] [--out DIR]
$ sbatch slurm/cpu_job.sb python tools/capacity.py 24Mg 28Si --out runs/records
```

- Cases: spsdpf FSU9 1–3ħω⁻ 20Ne, 22Na, 24Mg, 26Al, 28Si (the default) and pf KB3G 52Fe, 54Fe;
  run smallest first.
- Output: `capacity_1-3hw.json` in `--out`, merged into an existing one and written after each
  case, so a case that runs out of memory leaves the smaller ones.
- Hardware: one large-memory CPU node. 28Si 1–3ħω⁻ takes 690 s and 90 GB of host memory (see
  {doc}`gpu/memory`).

## `tools/remote_fraction.py`

Table sizes and the remote fraction of $H$ (the share of the input vector a rank needs from
others) at 2, 4 and 8 ranks, for spsdpf FSU9 1ħω⁻ cases (see {doc}`gpu/multigpu`).

```console
$ uv run python tools/remote_fraction.py [NUCLEUS ...] > remote_fraction.txt
$ sbatch slurm/cpu_job.sb python tools/remote_fraction.py 28Si
```

- Default cases 24Mg and 28Si; a Markdown report on stdout, no files written.
- Hardware: a CPU node (a Slurm job for 28Si).

## `tools/stage3_bench.py`

The CPU kernel against KSHELL: on-the-fly matvec timings per block of 4 vectors and a solver
comparison (matvec counts and convergence histories) at KSHELL's sizes (block 4,
`max_lanc_vec` 60, `n_restart_vec` 15, tolerance $10^{-8}$; KSHELL on its eigenvalue rule, this
code on the residual).

```console
$ KSHELL_DIR=<path>/kshell uv run python tools/stage3_bench.py [CASE ...] [--out DIR] [--runs DIR]
$ KSHELL_DIR=<path>/kshell sbatch slurm/cpu_job.sb python tools/stage3_bench.py \
    --out runs/records --runs runs/kshell
```

- Cases: `24Mg_sd`, `28Si_sd`, `48Cr_kb3g`, `24Mg_1hw-`, `28Si_1hw-` (default: all). Needs a
  KSHELL build (see {doc}`development/references`).
- Output: `stage3_bench[_<BENCH_TAG>].json` and `.md` in `--out`; KSHELL works in
  `<runs>/<case>_bench<BENCH_TAG>/`. `BENCH_TAG` names a run (e.g. one per thread count);
  `BENCH_SOLVE=case,case` adds solves to timing-only cases.
- Hardware: one CPU node; the site's numbers are for 16 threads and a full 192-core node.

## `tools/stage4_bench.py`

The GPU kernel on one GPU: CPU table build, upload and device memory; the kernel alone (CUDA
events) at 1, 4, 8 and 16 vectors; and a 10-state solve (block 4, tolerance $10^{-8}$) timed end
to end from the interaction file to $J$.

```console
$ sbatch slurm/bench.sb tools/stage4_bench.py [CASE ...] --out runs/records
```

- Cases: `24Mg_sd`, `28Si_sd`, `48Cr_kb3g`, `24Mg_1hw-`, `28Si_1hw-` (default: all).
- Output: `stage4_bench_<gpu>.json` in `--out`.
- Hardware: one GPU (needs CuPy: the `.venv-gpu` environment). Each case takes seconds to a
  minute (28Si 1ħω⁻ solves in 13.9 s on an H200).

## `tools/stage5_bench.py`

The multi-GPU matvec, one rank per GPU: host table build and upload per rank, then the
4-vector matvec timed three ways after a barrier (the full ring with kernel and exchange
overlapped, the same kernel calls without the exchange, and the exchange alone), and optionally
a 10-state solve.

```console
$ sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/bench.sb tools/stage5_bench.py \
    22Na_1-3hw-:solve --out runs/records
$ sbatch --nodes=2 --gpus-per-node=4 --ntasks-per-node=4 slurm/bench.sb tools/stage5_bench.py \
    28Si_1-3hw-:solve:40 --out runs/records
```

- `CASE[:solve[:ncv]]`, one or more, from `28Si_1hw-`, `22Na_1-3hw-`, `24Mg_1-3hw-`,
  `26Al_1-3hw-`, `28Si_1-3hw-` (spsdpf FSU9), `52Fe_kb3g`, `54Fe_kb3g`, `56Ni_kb3g`,
  `56Ni_gx1a` (pf).
- Output: rank 0 merges the record into `stage5_bench_<gpu>.json` in `--out`, under
  `<case>/<ranks>x<nodes>`.
- Hardware: N GPUs on one or several nodes. The matvec of 56Ni takes 3 to 6 s on 4 or 8 H200;
  the table build per rank up to a few minutes (see {doc}`gpu/multigpu`).

## `tools/matched_bench.py`

Like-for-like solves against KSHELL: this code with KSHELL's stopping rule, tolerance, block,
basis and restart sizes (`--criterion eigenvalue`, block 4, 60 vectors, 15 kept, $10^{-8}$) on
the same `.snt` files, with end-to-end time, matvecs and energies next to KSHELL's (see
{doc}`performance`).

```console
$ sbatch slurm/bench.sb tools/matched_bench.py gpu --records runs/records --out runs/records
$ uv run python tools/matched_bench.py otf [CASE ...] --records runs/records --out runs/records
```

- `gpu` (one GPU) or `otf` (the CPU on-the-fly path); cases `48Cr_kb3g`, `24Mg_1hw-`,
  `28Si_1hw-` (default: all).
- Input: the KSHELL records of `tools/stage3_bench.py` (`stage3_bench_t16.json`,
  `stage3_bench_fullnode.json`) in `--records`.
- Output: `matched_bench_<tag>.json` in `--out` (created, or updated).
- Hardware: one GPU, or a CPU node for `otf`. Seconds per case on a GPU (3 to 21 s).

## `tools/mg_transfer.py`

One-nucleon addition and removal around 24Mg with PSDPF (psdpf) or FSU (spsdpf), every channel
of {doc}`tutorials/04-mg-transfer`: from the ground state and from the 2⁺₁ and 4⁺₁, the proton
mirror check, and (psdpf) the Lawson-strength variants, with every gate checked; exits 1 if a
gate fails.

```console
$ sbatch slurm/bench.sb tools/mg_transfer.py psdpf gpu [cosmo_overlaps.csv] --out runs/records
$ sbatch slurm/bench.sb tools/mg_transfer.py fsu9 gpu --out runs/records
$ uv run python tools/mg_transfer.py compare psdpf cosmo_overlaps.csv --records runs/records
$ uv run python tools/mg_transfer.py window
```

- `NAME [cpu|gpu] [cosmo.csv]` runs everything for `psdpf` or `fsu9`; a CoSMo overlap CSV
  (psdpf only) adds the comparison with CoSMo. `compare` redoes that comparison from a saved
  record; `window` compares CoSMo's 25Mg⁻ window with this code's 1ħω⁻ basis.
- Output: `mg_transfer_<name>.json` and `mg_transfer_<name>.csv` ($A^2$ per final state, in
  the column layout of CoSMo's overlap files), and with a CoSMo CSV
  `mg_transfer_vs_cosmo_<name>.json`, in `--out`. `docs/_scripts/mg_spectral.py extract
  --records DIR` turns the two records into the tutorial's figure data.
- Hardware: one GPU: 3.6 min (psdpf) and 2.8 min (fsu9) on an H200. A `cpu` mode exists; the
  1ħω⁻ final spaces have up to $1.6\times10^6$ states.

## `tools/mg_one_nucleon.py`

The gate of the one-nucleon method in the sd shell: 24Mg → 25Mg addition and 24Mg → 23Mg
removal (USDB) from the three lowest 24Mg states, against the dense all-states results. It checks
the resolved strengths of the 50 lowest final states, both sum rules from the pivots, and the
strength-function moments $0$ to $2N-1$.

```console
$ uv run python tools/mg_one_nucleon.py [cpu|gpu] [--out DIR]
$ sbatch slurm/cpu_job.sb python tools/mg_one_nucleon.py cpu --out runs/records
```

- Output: `mg_one_nucleon_<device>.json` (timings and the largest deviations) in `--out`.
- Hardware: a CPU node (default) or one GPU. On a CPU node it takes about 1.5 h, almost all in
  the dense reference solves; the one-nucleon part takes about a minute.

## `tools/mg_spectroscopy.py`

The all-states gate: every state of 23Mg, 24Mg and 25Mg (sd, USDB) by dense diagonalization,
all neutron spectroscopic amplitudes between them, and both sum rules for every 24Mg state (see
{doc}`gpu/dense`).

```console
$ uv run python tools/mg_spectroscopy.py cpu|gpu [--out DIR]
```

- `cpu` uses LAPACK, `gpu` cuSOLVER (one GPU; 25Mg is above cuSOLVER's limit and falls back to
  the CPU).
- Output: `mg_spectroscopy_<device>.json` (timings and the largest sum-rule violations) in
  `--out`.
- Hardware: a CPU node with memory for a few dense $44{,}133^2$ matrices (about 50 GB at the
  peak): 2.1 h on 32 cores.

## `tools/freeze_matvec.py`

Writes the frozen random-vector matvec references that the kernel tests compare with, from the
test-side stored $H$: for each reference case 3 random vectors $X$, $Y = XH^T$, the dimension,
the seed and a hash of the block layout.

```console
$ uv run python tools/freeze_matvec.py [--out DIR]
```

- Output: `<case>.npz` in `--out`, by default `tests/data/matvec_refs/` (the committed
  references; see {doc}`development/references`).
- Hardware: any machine; seconds.

## `tools/kshell/build_kshell.sh`

Clones KSHELL (the GaffaSnobb/kshell fork) at the pinned commit 41ea03a into `KSHELL_DIR`
(default `$HOME/kshell`), builds `kshell.exe`, `transit.exe` and `count_dim.exe` with gfortran
and OpenMP, and writes `BUILD_INFO`. KSHELL's license is unclear, so it is built outside the
repository and only its outputs are used.

```console
$ KSHELL_DIR=<path>/kshell tools/kshell/build_kshell.sh
```

`FC` selects the Fortran compiler (default `gfortran`); BLAS and LAPACK are taken from the
compiler's own `lib` directory.

## Reference generators

The scripts that regenerate the committed test references (`tests/data/kshell/make_snt.py`,
`tests/data/kshell/run_kshell.py`, `tests/data/extract_cosmo.py`,
`tests/data/cosmo_ops/extract_ops.py` and `tools/freeze_matvec.py`) are described on
{doc}`development/references`.
