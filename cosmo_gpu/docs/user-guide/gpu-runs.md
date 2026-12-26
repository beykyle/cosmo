# Large runs on GPUs

Spaces beyond a few million states are best run on GPUs. This page covers one GPU, several GPUs
under Slurm, checkpoints, and how to check beforehand with `cosmo-gpu plan`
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
GPU. `transitions`, `strength`, `transfer` and `density` accept `--matvec gpu` as well.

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

Only `levels`, `density` and `transfer` run on several GPUs. For transitions and moments of
a basis too large for one GPU, `levels --transitions E2 M1 --moments` computes them from the
sharded eigenvectors before the job ends; they agree with one-GPU `transitions` on the same
states to $10^{-11}$ (see {doc}`../how-it-works/observables`). Their vectors (a few per GPU
on the bases at the other $M$ the operator reaches) are checked against each GPU's free memory
before the first one is built. A density run deals the basis to the GPUs as
a solve does; its pivots are drawn at each amplitude's place in the basis as built, so they are
the vectors of a one-GPU run, and its CSV agrees with the one-GPU file to rounding (Ritz values
to about $10^{-11}$ MeV for short runs; for long plain runs and `--by-j` parts the unconverged
Ritz values move with rounding while the moments agree and the counts $N(E)$ agree far within
their statistical error). Rank 0 writes
the files:

```console
$ srun --kill-on-bad-exit=1 --ntasks-per-node=4 --gpus-per-node=4 uv run --no-sync \
    cosmo-gpu density 24Mg spsdpf fsu9 --parity -1 --hw 1:1 --matvec gpu \
    --out 24Mg-1hw-density --pivots 32 --steps 200
```

A transfer run solves the initial nucleus on all GPUs and keeps its eigenvectors there, split
by blocks as the solve dealt them; then, for each final parity, it solves the final nucleus the
same way (unless `--resolved 0`) and forms and splits the pivots on the GPUs, each basis in the
block order of its own solve. Rank 0 prints the one-GPU report. On the same states the two
agree to rounding; since each run solves its own states, they agree to the convergence of
the solves: at the default `--tol 1e-8`, sum rules and $S$ to about $10^{-8}$, and the inner
peaks of a strength function (unconverged Ritz values, sensitive to the pivot) to about
$10^{-3}$ MeV; with `--tol 1e-11`, $S$ to $10^{-10}$ and the peaks to $10^{-6}$ MeV (24Mg to
25Mg 1ħω⁻ on 4 GPUs). A small basis (at most 2,000 states) is solved on the host, as on one GPU, and shared
out; a basis with fewer blocks than GPUs leaves some GPUs without a share of it, which a
transfer run allows. Before the pivots are split, every rank checks that the vectors of the
run fit beside its tables (`cosmo-gpu plan --transfer`, below), and all ranks stop together if
one does not:

```console
$ srun --kill-on-bad-exit=1 --ntasks-per-node=4 --gpus-per-node=4 uv run --no-sync \
    cosmo-gpu transfer 24Mg 25Mg spsdpf fsu9 --parity 1 --hw 0:0 --final-parity -1 \
    --final-hw 1:1 --resolved 40 --steps 400 --matvec gpu
```

With a Lawson term added by `--lawson`, a multi-GPU run of `levels` or `transfer` reports the
energies as eigenvalues of $H + \beta_\mathrm{cm}O$, without the per-level $N_\mathrm{cm}$
shift (the eigenvectors stay on the GPUs); `transfer` says so in its header. A built-in Lawson
term (`fsu9`, `psdpf`) is never taken off, so these runs are unaffected.

If the Lanczos basis does not fit in GPU memory, the run
stops before the solve and says how many GPUs it needs; you can check this in advance with
`cosmo-gpu plan` (below). A step with more tasks on a node than visible GPUs, or with more GPUs
than the basis has blocks with work, is refused as well.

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
    56Ni fp gx1a -n 10 --max-restarts 20000
```

## Checkpoints

Long multi-GPU runs can save their state and resume after a job's time limit. With
`--checkpoint DIR` (a bare `--checkpoint` means the current directory; `DIR` is created if
needed), the solver saves its state at the first restart after every `--checkpoint-every`
seconds (default 3600), and `--resume` continues from the newest saved state. `levels.sb` uses
both, so resubmitting the same command resumes the run, and its first submission starts cold.
Checkpoint files are named after the run (basis, interaction, GPU count and solver settings), so
runs with other settings never share them. A run without `--resume` refuses to start if `DIR`
already holds files of this run; a resume never deletes files, and if this run's checkpoints
cannot be loaded (damaged, or written by another code version) it stops with the reason, and you
remove them or choose another directory. Checkpoints are
large, about one vector's share per kept Lanczos vector on each GPU, so keep the hourly default
unless the job is short of time.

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
#  GPUs  tables/GPU  vector/GPU  peak/GPU  host/rank  fits  recommendation
      1     2.98 GB     8.70 GB   734.3 GB     6.4 GB   no   does not fit: more GPUs
      4     1.51 GB     2.18 GB   210.9 GB     6.4 GB   no   --block 2 --ncv 45 (27 kept): 139.1 GB
      8     1.31 GB     1.09 GB   106.3 GB     6.4 GB   yes  as requested
# the requested setting needs at least 7 GPU(s)
```

For each GPU count, the table gives the peak memory per GPU of the requested setting and
whether it fits, and `host/rank` the peak host memory of the table build on the busiest rank
(each rank builds the proton–neutron tables in full and the same-species tables of its own
blocks only, see {doc}`../how-it-works/gpus`). When it does not, the plan recommends the largest Lanczos basis that fits
without stalling the restarts, first at the requested block size, then at 2, then at 1. Here 8
H200 hold the default settings, and 4 H200 need a smaller basis at block size 2 (see
{doc}`../tutorials/05-multi-gpu`). The printed peak is an upper bound, typically 1–17% above
the measured one. On one GPU it includes the tables of $T$ (and $N_\mathrm{cm}$ with a Lawson
term), computed after the solve while the Hamiltonian's tables are still on the device. With
CoSMo's TT or JJ terms (`--add tt=`, `jj=` or a system file's), the rows of several GPUs read
`refused`: a multi-GPU run keeps the eigenvectors sharded and cannot take the terms off.

With `--density`, `plan` sizes a `density` run instead: the Hamiltonian's tables (and with
`--by-j` the $J^2$ tables, resident beside them), a few blocks of `--block` pivots (default 8),
with `--reorthogonalize` the `--steps` blocks of the kept basis, and on several GPUs the ring's
receive buffers. A multi-GPU density run checks the same count before it starts.

With `--transfer FINAL`, `plan` sizes a `transfer` run from the nucleus to `FINAL`, with its
`--initial`, `--resolved`, `--final-parity` and `--final-hw`: per final parity and GPU count,
the peak per GPU of the initial solve, the final solve and the strength run (the $J^2$ tables
of both nuclei, the final Hamiltonian's, the pivots, the $J^2$ Krylov basis of their split, the
parts, the strength-function blocks and the ring's buffers). It bounds the number of pivot parts
by $2j+1$ per orbit and initial state, since the initial $J$ are not yet known, and assumes
strength functions (`--steps` above 0), so it is an upper bound:

```console
$ uv run cosmo-gpu plan 24Mg spsdpf fsu9 --parity 1 --hw 0:0 --transfer 25Mg --final-hw 1:1 \
    --initial 2 --resolved 6 --gpus 1,4 --device a100-80
```

```text
# 24Mg: D = 28,503 in 1,020 blocks (2.3 s)
# per GPU: a100-80, 85.9 GB, of which 77.9 GB usable (CUDA context and a margin of 4 GB + 4% kept free)
# requested: transfer to 25Mg, 2 initial and 6 resolved states, block 4, strength functions (H kept)
# final parity -1: D = 1,558,790 in 15,197 blocks; at most 12 pivots and 52 J parts
#  GPUs  initial solve  final solve  strength run  fits
      1         0.6 GB       1.5 GB        4.9 GB   yes
      4         0.6 GB       0.9 GB        2.7 GB   yes
# fits on 1 GPU(s) of those planned
# final parity +1: the basis is empty: this parity/truncation admits no configuration
```

`plan` takes the system options of `levels`, the solver settings `--m2`, `--block`, `--ncv`
and `--n-keep`, the GPU counts `--gpus` (default `1,2,4,8`), and either a GPU model with
`--device` (`a100-40`, `a100-80`, `h100`, `h200`) or the memory per GPU with `--gpu-mem GB`. `nvidia-smi` reports memory in MiB; multiply by 1.048576×10⁻³ for GB.
