# Large runs on GPUs

Spaces beyond a few million states are best run on GPUs. This page covers one GPU, several GPUs
under Slurm, checkpoints and warm starts, and how to check beforehand with `cosmo-gpu plan`
whether a run fits.

GPU runs need the `gpu` extra. On a cluster, create a separate environment for it once, on the
login node; the job templates use it:

```console
$ UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu
```

## One GPU

Add `--matvec gpu` to any command:

```console
$ cosmo-gpu levels 28Si spsdpf fsu9 --parity -1 --hw 1:1 --matvec gpu -n 10
```

The operator tables are built on the CPU and uploaded once; the solve then runs entirely on the
GPU. `transitions`, `strength` and `transfer` accept `--matvec gpu` as well.

## Several GPUs

Inside a Slurm job step with several tasks, `levels --matvec gpu` spreads the solve over the
GPUs, one GPU per task. The command line does not change, and no MPI library is needed; the
run can span one node or several:

```console
$ srun --kill-on-bad-exit=1 --ntasks-per-node=4 --gpus-per-node=4 uv run --no-sync \
    cosmo-gpu levels 52Fe fp kb3g -n 10 --matvec gpu
```

Always pass `--kill-on-bad-exit=1`, as the job templates do. A failure the ranks can detect
together (a table build or upload that runs out of memory on one GPU, an unwritable checkpoint
directory) stops every rank with the same error, but a task that crashes outright cannot tell
the others, which would wait for it until the time limit; with this option Slurm ends the
whole step instead.

Only `levels` runs on several GPUs. If the Lanczos basis does not fit in GPU memory, the run
stops before the solve and says how many GPUs it needs; you can check this in advance with
`cosmo-gpu plan` (below).

With `--vectors DIR` each rank writes its share of every eigenvector to `DIR`
(`vectors_rank<r>.npy` with a small `.json` beside it), and rank 0 then writes `layout.npz`,
which also holds the `energies`, `spins` and `converged` flag. Read the eigenvectors back, one
row per level in the basis order of `cosmo_gpu.basis.build_basis`, with

```python
from pathlib import Path
from cosmo_gpu.distributed import read_vectors

vectors = read_vectors(Path("DIR"))
```

Every run writes a fresh run id into its shards and `layout.npz`, and `layout.npz` only once
all ranks have written theirs, so `read_vectors` refuses a directory that mixes the shards of
two runs (a rerun into an old directory in which one rank failed to write) instead of
silently combining them.

## Job templates

`cosmo_gpu/slurm/` holds generic Slurm templates. Add your site's partition and account lines
in the marked block of each, and submit from `cosmo_gpu/`:

| Template | Runs |
| --- | --- |
| `slurm/levels.sb CKPT_DIR ARGS...` | `cosmo-gpu levels` on several GPUs, with checkpoints |
| `slurm/cpu_job.sb CMD ...` | any CPU command, e.g. `cosmo-gpu levels ...` or `pytest -m slow` |
| `slurm/gpu_tests.sb` | the GPU tests; its first run creates `.venv-gpu` |
| `slurm/dist_tests.sb` | the multi-GPU tests, one task per GPU |

```console
$ sbatch --gpus-per-node=8 --ntasks-per-node=8 slurm/levels.sb CKPT_DIR \
    56Ni fp gx1a -n 10 --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

## Checkpoints

Long multi-GPU runs can save their state and resume after a job's time limit. With
`--checkpoint DIR`, the solver saves its state at the first restart after every
`--checkpoint-every` seconds (default 3600), and `--resume` continues from the newest saved
state. `levels.sb` uses both, so resubmitting the same command resumes the run. A resume never
deletes files: if the directory holds checkpoints of this run that cannot be loaded (damaged, or
written by another code version), it stops with the reason, and you remove them or choose
another directory. Jobs whose runs differ only in the tolerance, convergence criterion, kept
vectors or seed would share checkpoint files, so a run locks its checkpoints with a
`<fingerprint>.lock` file in `DIR`, and a second such job running at the same time stops with an
error. A lock left by a job that was killed is taken over once Slurm reports that job finished;
when that cannot be checked, the error names the lock file to delete. Checkpoints are
large, about one vector's share per kept Lanczos vector on each GPU, so keep the hourly default
unless the job is short of time.

## Warm starts

A random start spends many matvecs just finding the low-lying states. A warm start instead
begins from the lowest states of a smaller truncation of the same space, given with
`--start-hw` or `--start-rejection`:

```console
$ cosmo-gpu levels 24Mg spsdpf fsu9 --parity -1 --hw 1:3 --start-hw 1:1 --matvec gpu
```

The start vectors get a 10% random admixture so that states of every $J$ remain reachable.
When warm-starting a new kind of problem, compare with a random start on a small case first.

## Planning a run: `cosmo-gpu plan`

`cosmo-gpu plan` tells you, on any CPU machine, whether a `levels` run fits on a given number of
GPUs. It builds the basis, counts the operator tables without building them, and applies the
solver's own memory check for each GPU count.

```console
$ uv run cosmo-gpu plan 56Ni --snt <path>/gxpf1a.snt -n 10 --gpus 1,4,8 --device h200
```

```text
# 56Ni: D = 1,087,455,228 in 114,848 blocks (0.1 s)
# per GPU: h200, 150.8 GB, of which 140.1 GB usable (CUDA context and the solver's margin of 4 GB + 4% kept free)
# requested: 10 states, block 4, ncv 60, 35 kept at restart
#  GPUs  tables/GPU  vector/GPU  peak/GPU  fits  recommendation
      1     2.98 GB     8.70 GB   734.3 GB   no   does not fit: more GPUs
      4     1.51 GB     2.18 GB   210.9 GB   no   --block 2 --ncv 45 (27 kept): 139.1 GB
      8     1.31 GB     1.09 GB   106.3 GB   yes  as requested
# the requested setting needs at least 7 GPU(s)
```

For each GPU count, the table gives the peak memory per GPU of the requested setting and
whether it fits. When it does not, the plan recommends the largest Lanczos basis that fits
without stalling the restarts, first at the requested block size, then at 2, then at 1. Here 8
H200 hold the default settings, and 4 H200 need a smaller basis at block size 2 (see
{doc}`../tutorials/05-multi-gpu`). The printed peak is an upper bound, typically 1–17% above
the measured one.

`plan` takes the system options of `levels`, the solver settings `--block`, `--ncv` and
`--n-keep`, the GPU counts `--gpus` (default `1,2,4,8`), and either a GPU model with `--device`
(`a100-40`, `a100-80`, `h100`, `h200`) or the memory per GPU with
`--gpu-mem GB`. `nvidia-smi` reports memory in MiB; multiply by 1.048576×10⁻³ for GB.
