# Large runs on GPUs

GPU runs need the `gpu` extra. On a cluster, create a separate environment once on the login
node; the job templates use it:

```console
$ UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu
```

## One GPU

```console
$ cosmo-gpu levels 48Cr fp kb3g --matvec gpu -n 10
$ cosmo-gpu levels 28Si spsdpf fsu9 --parity -1 --hw 1:1 --matvec gpu -n 10
```

The tables are built on the CPU and uploaded once; the solve then runs entirely on the GPU.
`transitions`, `sf`, `strength` and `transfer` also accept `--matvec gpu`.

## Several GPUs

Inside a Slurm job step with several tasks, `levels --matvec gpu` spreads the solve over the
GPUs. The command line does not change:

```console
$ srun --ntasks-per-node=4 --gpus-per-node=4 uv run --no-sync \
    cosmo-gpu levels 52Fe fp kb3g -n 10 --matvec gpu
```

- One GPU per Slurm task; no MPI is needed. It runs on one node or several.
- Only `levels` runs on several GPUs.
- If the basis does not fit, the run stops before the solve and says how many GPUs it needs.
  Check first with `cosmo-gpu plan` (below).

## Job templates

`cosmo_gpu/slurm/` holds generic Slurm templates. Add your site's partition and account lines
in the marked block, and submit from `cosmo_gpu/`.

| Template | Runs |
| --- | --- |
| `slurm/levels.sb CKPT_DIR ARGS...` | `cosmo-gpu levels` on several GPUs with checkpoints; resubmitting resumes |
| `slurm/bench.sb SCRIPT ARGS...` | a GPU tool from `tools/`, on one or several GPUs |
| `slurm/cpu_job.sb CMD ...` | a CPU tool, the slow tests or a CoSMo command |
| `slurm/gpu_tests.sb` | the GPU tests (its first run creates `.venv-gpu`) |
| `slurm/dist_tests.sb` | the multi-GPU tests, one task per GPU |

```console
$ sbatch --gpus-per-node=8 --ntasks-per-node=8 slurm/levels.sb CKPT_DIR \
    56Ni fp gx1a -n 10 --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

## Checkpoints

On several GPUs, `--checkpoint DIR` saves the solver state at the first restart after every
`--checkpoint-every` seconds (default 3600), and `--resume` continues from the newest
checkpoint every GPU holds. Checkpoints are large (about one vector shard per kept vector per
rank), so keep the hourly default unless the job is short of time. `--max-restarts` counts
across resumes.

## Warm starts

A random start spends many matvecs just finding the low-lying states. A warm start begins from
the lowest states of a smaller truncation of the same space:

```console
$ cosmo-gpu levels 24Mg spsdpf fsu9 --parity -1 --hw 1:3 --start-hw 1:1 --matvec gpu
$ cosmo-gpu levels 56Ni fp gx1a --start-rejection 0f5,1p3,1p1:pn:0:5 --matvec gpu
```

Warm starts add a tiny random admixture so all $J$ values are reachable; compare with a random
start on a small case first.

`--vectors DIR` writes the eigenvectors (on several GPUs, one file per GPU plus the layout
needed to reassemble them).

## Planning: `cosmo-gpu plan`

`cosmo-gpu plan` tells you, on any CPU machine, whether a `levels` run fits on a given number of
GPUs. It builds the basis, counts the operator tables without building them, and applies the
solver's own memory check for each GPU count. No GPU is needed.

```console
$ uv run cosmo-gpu plan 56Ni --snt <path>/gxpf1a.snt -n 10 --gpus 1,4,8 --device h200
```

```text
# 56Ni: D = 1,087,455,228 in 114,848 blocks (0.1 s)
# H tables 2.36 GB (76,988,612 tasks), counted in 37.4 s; every rank builds them on the host: about 6.4 GB of host memory per rank at the build
# per GPU: h200, 150.8 GB, of which 140.1 GB usable (CUDA context and the solver's margin of 4 GB + 4% kept free)
# requested: 10 states, block 4, ncv 60, 35 kept at restart
#  GPUs  tables/GPU  vector/GPU  peak/GPU  fits  recommendation
      1     2.98 GB     8.70 GB   734.3 GB   no   does not fit: more GPUs
      4     1.51 GB     2.18 GB   210.9 GB   no   --block 2 --ncv 45 (27 kept): 139.1 GB
      8     1.31 GB     1.09 GB   106.3 GB   yes  as requested
# the requested setting needs at least 7 GPU(s)
```

Options: the system options of `levels` (including a CoSMo `.xml` and `--system`), `--block`,
`--ncv`, `--n-keep`, `--gpus N[,N...]` (default `1,2,4,8`), and either `--device
{v100,a100-40,l40s,a100-80,h100,h200}` or `--gpu-mem GB`. `nvidia-smi` reports `memory.total`
in MiB: GB = MiB × 1.048576×10⁻³ (H200: 143,771 MiB = 150.8 GB). Problems of at most 2,000
states are diagonalized directly and need no plan.

Reading the output:

- The header gives $D$, the table size and the host memory each GPU's process needs to build
  the tables, and the usable memory per GPU.
- Per GPU count: the largest per-GPU table and vector size, the **peak** per GPU of the
  requested setting, whether it **fits**, and a **recommendation**. The last line gives the
  fewest GPUs that fit.
- If the request does not fit, it suggests the largest Lanczos basis that fits without stalling,
  at the requested block size, then 2, then 1.

Here 4 H200 cannot hold the defaults; `--gpus 4 --block 2 --ncv 36` prints
`4  1.51 GB  2.18 GB  119.6 GB  yes  as requested`, and that run converged on 4 H200 (see
{doc}`../tutorials/05-multi-gpu`).

The printed peak (it includes about 0.6 GB for the CUDA context) is an upper bound: 4–17% above
measured on 4 A100, 14% above for 56Ni on 4 H200 (119.6 vs 104.7 GB), 1–17% on one GPU (see
{doc}`../how-it-works/gpus`).
