# Planning a run: `cosmo-gpu plan`

A large solve has to fit its Lanczos basis and working blocks on the GPUs, and a multi-GPU run
that does not fit stops right after building and uploading its tables, which at $10^9$ states
already costs minutes. `cosmo-gpu plan` answers the question beforehand, on any CPU node or
laptop: for a given problem, solver setting and GPU model, how much device memory each GPU
needs, whether it fits, what to change if it does not, and how many GPUs the request needs.
No operator tables are built and no GPU is used.

```console
$ uv run cosmo-gpu plan 56Ni fp gx1a -n 10 --gpus 1,4,8 --device h200
```

## What it does

1. **Builds the basis** of the problem (nucleus, space, Hamiltonian, parity, truncation, $M$),
   as `levels` would.
2. **Counts the operator tables without building their task lists.** The per-block task pass is
   run with a scratch buffer and keeps only each block's task count and multiply-add cost; the
   species tables are counted entry by entry. The byte counts equal those of the built tables
   exactly, and the device bytes mirror what the GPU operator uploads, both for one GPU and for
   one rank's share (task list split by source owner).
3. **Deals the blocks to ranks as the solver does** (by cost, the same deal function), so each
   rank's share of the tables and of every vector is the one the run will have.
4. **Applies the solver's own memory formula** (the same function the multi-GPU solver checks
   after its upload), per rank:

   $$
   \text{peak} = \text{tables}_r + 8\,\text{B}\times\Big[(n_\mathrm{cv} + 6b)\,w_r
   + 3b\,w_\mathrm{max}\Big],
   $$

   where $w_r$ is the rank's share of the basis (amplitudes), $w_\mathrm{max}$ the widest
   share, $b$ the block size: $n_\mathrm{cv}$ basis vectors and 6 working blocks of the rank's
   share, plus (on several GPUs) 3 ring receive buffers of $b$ rows of the widest share. On one
   GPU the tables of $H$ and $J_+$ are both counted, since both are on the device during the
   solve; on several GPUs $J_+$ comes after $H$ is freed and is far smaller.
5. **Compares with the usable memory:** the device total less about 0.6 GB of CUDA context and
   the solver's margin of 4 GB + 4% of the total.

It also reports the host memory of the table build: every rank builds the full tables on the
host before keeping its share, at about 2.7× the table bytes per rank.

## Options

`NUCLEUS` and the system options
: As for `levels`: `SPACE HAMILTONIAN`, `--snt FILE` or a CoSMo XML (with `--system`),
  `-n/--nev`, `--parity`, `--hw`, `--rejection`, `--lawson`, `--cosmo-float32`, `--m2`
  (see {doc}`cli`).

`--gpus N[,N...]`
: GPU counts to plan for (default `1,2,4,8`).

`--device {v100,a100-40,l40s,a100-80,h100,h200}`
: The GPU model, for its memory (default `h200`).

`--gpu-mem GB`
: Memory per GPU in GB ($10^9$ bytes) instead of a model, as `nvidia-smi
  --query-gpu=memory.total` reports it.

`--block B`, `--ncv N`, `--n-keep K`
: The solver setting to check (default block 4 and the solver's default basis and keep sizes,
  as for `levels`).

Below 2,000 states the problem is solved densely on the host and there is nothing to fit.

## Reading the output

The planned 56Ni run in the full pf shell with GXPF1A ($D = 1.09\times10^9$), from a CPU node:

```text
$ uv run cosmo-gpu plan 56Ni --snt <path>/gxpf1a.snt -n 10 --gpus 1,4,8 --device h200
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

- The header gives the dimension and number of blocks, the size of $H$'s tables on the host and
  the host memory each rank needs while building them, and the usable memory per GPU.
- **requested** is the setting checked: here the solver's defaults for 10 states (block 4,
  $n_\mathrm{cv} = 60$, 35 Ritz vectors kept at a restart).
- Per GPU count: **tables/GPU** is the largest rank's device table bytes, **vector/GPU** one
  vector's share on the widest rank, **peak/GPU** the formula above for the requested setting,
  **fits** whether that peak is within the usable memory on every rank, and the
  **recommendation**.
- The last line is the fewest GPUs on which the requested setting fits.

A setting that fits but would add fewer than two blocks per restart cycle is flagged on an extra
line (it fits but stalls; see {ref}`the convergence cliff <convergence-cliff>`).

## How the recommendation is chosen

1. The requested setting, if it fits and does not stall: *as requested*.
2. Otherwise, the solver's defaults at the requested block if they fit; else the largest
   $n_\mathrm{cv}$ at that block that fits without a restart stall; then the same at block 2,
   then at block 1. Larger bases restart less often and larger blocks give the kernel more work
   per launch, so the first setting found is the preferred one.
3. If nothing fits: *does not fit: more GPUs*.

In the example, 4 H200 cannot hold the defaults (211 GB per GPU), and block 2 with
$n_\mathrm{cv} = 45$ is the largest setting that fits. A smaller basis at block 2 leaves more
room:

```text
$ uv run cosmo-gpu plan 56Ni --snt <path>/gxpf1a.snt -n 10 --gpus 4 --device h200 --block 2 --ncv 36
...
      4     1.51 GB     2.18 GB   119.6 GB   yes  as requested
```

:::{admonition} TODO: 56Ni on 4 H200 at block 2, ncv 36
:class: warning

A 4-H200 run of 56Ni with `--block 2 --ncv 36` is queued. Pending: its matvec count, its
matvecs per second against the 8-GPU run at the defaults, and its measured peak memory per GPU
against the predicted 119.6 GB.
:::

## Accuracy

- **Tables:** each rank's table bytes are exact; the counts equal the built tables for $H$ and
  $J_+$, and on a GPU the predicted upload equals the operator's device bytes, whole and per
  rank (`tests/test_plan.py`, and the GPU and multi-GPU suites).
- **Peak:** the predicted peak is an upper bound, a little above the measured one, because it
  counts every working block at full size. Measured on 4 A100 (worst rank, default settings):

  | Case | $D$ | Predicted | Measured | Above |
  | --- | --- | --- | --- | --- |
  | 24Mg spsdpf 1ħω⁻ | $9.8\times10^5$ | 0.26 GB | 0.25 GB | 4% |
  | 28Si spsdpf 1ħω⁻ | $3.8\times10^6$ | 0.91 GB | 0.83 GB | 10% |
  | 52Fe KB3G | $1.1\times10^8$ | 21.5 GB | 18.4 GB | 17% |

  For 56Ni on 8 H200 the plan predicts 106 GB per GPU; an earlier run peaked at 98 GB. The
  multi-GPU suite checks that the prediction bounds the measured peak within 20%.
- **Time:** counting the 56Ni tables takes 21 to 37 s on a CPU node; smaller problems take
  seconds.

The same check runs inside every multi-GPU solve after its upload: a run that does not fit stops
before the solve and says how many GPUs it needs (see {doc}`gpu-runs` and
{doc}`../gpu/memory`).
