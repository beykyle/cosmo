# Running on GPUs

GPU runs need the `gpu` extra (CuPy and NCCL, see {doc}`../getting-started`). On a cluster,
create a separate environment once on the login node and point uv at it in job scripts:

```console
$ UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu
```

## One GPU: `--matvec gpu`

```console
$ cosmo-gpu levels 48Cr fp kb3g --matvec gpu -n 10
$ cosmo-gpu levels 28Si spsdpf fsu9 --parity -1 --hw 1:1 --matvec gpu -n 10
```

The operator tables are built on the host (Numba), uploaded once, and applied by one CUDA
kernel (see {doc}`../gpu/kernel`). The Lanczos basis, the working blocks and every vector
operation stay on the device; only small projected matrices come back to the host. The
$J$ of every level is computed on the device as well. `transitions`, `sf` and `strength` solve
for the levels on the device and evaluate their operators on the host; `transfer` runs its pivots, $J$ split and strength
functions on the device with `--matvec gpu`.

For scale: 28Si spsdpf 1ħω⁻ ($D = 3.8\times10^6$, 10 states) solves end to end in 13.9 s on
one H200 and peaks at 3.8 GB of device memory (see {doc}`../gpu/memory`).

## Several GPUs: inside `srun`

Inside an `srun` step with several tasks, `levels --matvec gpu` distributes the solve over one
GPU per task. Nothing else changes on the command line:

```console
$ srun --ntasks-per-node=4 --gpus-per-node=4 uv run --no-sync \
    cosmo-gpu levels 52Fe fp kb3g -n 10 --matvec gpu
```

- Rank and size come from `SLURM_PROCID` and `SLURM_STEP_NUM_TASKS`. Each task uses either
  the one GPU it is given (`--gpus-per-task=1`) or, when all of the node's GPUs are visible,
  the GPU numbered by its `SLURM_LOCALID`.
- Rank 0 writes the NCCL id to a file in the submission directory (`.nccl-id-<job>.<step>.<n>`)
  and the others read it, so no MPI library is needed. NCCL uses NVLink within a node and
  InfiniBand across nodes; the same command runs on one node or several.
- Only `levels` runs on several tasks; the other subcommands, or `levels` without
  `--matvec gpu`, refuse to start in a multi-task step (otherwise every rank would run the
  whole command). Multi-GPU `transfer` is planned (see the {ref}`roadmap <roadmap>`).
- Every rank builds the operator tables on the host (60 s for 56Ni; 209 s for 24Mg spsdpf
  1–3ħω⁻) and keeps only its share of the task list.
- Rank 0 prints the levels and sets the exit status.
- Right after the tables are uploaded, the run checks that the Lanczos basis and working
  blocks fit on the GPUs. If they do not, every rank stops before the solve with a message
  giving the number of GPUs that would fit. 56Ni ($D = 1.09\times10^9$, 10 states) at the
  default settings needs 8 H200; on 4 it fits only at block 2 with a smaller basis. Check this
  before submitting with {doc}`cosmo-gpu plan <plan>`, which predicts the memory per GPU on a
  CPU node without building the tables.
- `scancel --signal=USR1 <job>` dumps the Python stacks of every rank, to locate a hang.

How the work is split is described on {doc}`../gpu/multigpu`.

## Job scripts

The Slurm templates in `slurm/` hold only portable settings; add your site's partition and
account lines. They are submitted from `cosmo_gpu/`. They write logs to `logs/<job-name>-<job-id>.out` and exit with the run's status.

| Script | Runs |
| --- | --- |
| `slurm/levels.sb CKPT_DIR ARGS...` | a multi-GPU `levels` run with checkpoints; resubmitting the same command resumes |
| `slurm/gpu_tests.sb` | the single-GPU test suite (`tests/test_gpu.py`) |
| `slurm/dist_tests.sb` | the multi-GPU test suite (`tests/test_multigpu.py`), one task per GPU |
| `slurm/bench.sb tools/matched_bench.py gpu` | like-for-like solves against KSHELL on one GPU |
| `slurm/bench.sb tools/stage5_bench.py CASE` | the multi-GPU matvec and solve benchmark |

The 56Ni run, for example:

```console
$ sbatch --gpus-per-node=8 --ntasks-per-node=8 slurm/levels.sb CKPT_DIR \
    56Ni fp gx1a -n 10 --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

`levels.sb` adds `--matvec gpu --checkpoint CKPT_DIR --resume` to the arguments and launches
one task per GPU with `srun --kill-on-bad-exit=1`.

## Checkpoints and resume

Multi-GPU runs only:

`--checkpoint DIR`
: Save the solver state at the first thick restart after every `--checkpoint-every` seconds
  (default 3600).

`--resume`
: Continue from the newest checkpoint in `DIR` that every rank holds complete; start cold if
  there is none.

`--max-restarts N`
: Counts across resumes, so a resubmitted job does not start the count again.

Each save is a numbered generation per rank: the rank's rows of the kept basis plus the small
state (the projected matrix, counters, metadata). Files are named after a fingerprint of the
basis, Hamiltonian, rank count and Lanczos sizes, so a run only ever sees its own. Saves and
loads are confirmed by all ranks together: an I/O failure, a metadata mismatch, a damaged file
or ranks disagreeing on the counters fail on every rank at once or fall back to the newest
generation every rank holds. The newest two generations are kept. A checkpoint from another
block layout starts cold.

A 56Ni run that was killed after its first checkpoint resumed to the same energies, residuals
and matvec count as the uninterrupted run. At that size a checkpoint is about 25 GB per rank
and took 380 to 450 s to write to scratch (about 0.5 GB/s in total), so the default hourly
interval costs about 10% of the run; lower `--checkpoint-every` only when the job is short of
time.

(warm-starts)=
## Warm starts

A random start spends the first thousand or more matvecs of a large solve finding the
low-lying region (28Si spsdpf 1–3ħω⁻: $E_0$ from −183 to −289 MeV over about 5,000 matvecs).
The lowest eigenvectors of a smaller truncation of the same space are close to it, cheap to
compute, and embed exactly:

```console
$ cosmo-gpu levels 24Mg spsdpf fsu9 --parity -1 --hw 1:3 --start-hw 1:1 --matvec gpu
$ cosmo-gpu levels 56Ni fp gx1a --start-rejection 0f5,1p3,1p1:pn:0:5 --matvec gpu
```

The start truncation is an Nħω window (`--start-hw`), occupation windows
(`--start-rejection`), or both, applied on top of the run's own truncation. Windows up to
2,000 states are solved densely; larger ones by Lanczos on the same device.

```{warning}
Start vectors from a smaller truncation have good $J$ (and $T$), and $H$ conserves both, so the
Krylov space would reach other $J$ only through rounding: a 12C case once reported convergence
with a $J = 4$ level missing. Every warm-start row therefore gets a seeded random admixture of
$10^{-6}$ of its norm, and `tests/test_start_vectors.py` checks that a 0ħω start
($J = 0, 2, 0, 1$) still finds the $J = 4$ level among the lowest six. Still, compare a warm
start with a random start on a smaller case before trusting it for a new space.
```

## Writing eigenvectors

`--vectors DIR` writes the eigenvectors. On one device: `vectors.npy` (rows) and
`levels.npz` (energies, spins). On several GPUs each rank writes its shard and rank 0 writes
`layout.npz` and the levels, which is what is needed to reassemble the vectors in the built
basis order; the shards are written after the levels are printed, so a full disk does not lose
the result.
