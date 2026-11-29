# Tutorial 5: 56Ni on several GPUs

**Goal:** the ten lowest states of 56Ni in the full pf shell with GXPF1A {cite:p}`gxpf1a`, a
basis of $D = 1{,}087{,}455{,}228$ states, on one node of GPUs with Slurm. The pf shell is a
single major shell, so there are no spurious center-of-mass states.

You need the GPU environment and the job template `slurm/levels.sb` (see
{doc}`../user-guide/gpu-runs`). The example uses KSHELL's `gxpf1a.snt`; `fp gx1a` from the
catalogue works the same way.

## 1. Plan

```console
$ uv run cosmo-gpu plan 56Ni --snt <path>/gxpf1a.snt -n 10 --gpus 4,8 --device h200
```

At the default settings (block 4, 60 Lanczos vectors) the run needs 8 H200 (106.3 GB per GPU
predicted). On 4 H200 the plan suggests a smaller basis at block 2; `--block 2 --ncv 36` is
predicted at 119.6 GB per GPU, which fits. The full output is explained in
{doc}`../user-guide/gpu-runs`.

## 2. Eight GPUs

```console
$ sbatch --gpus-per-node=8 --ntasks-per-node=8 slurm/levels.sb ckpt-56ni \
    56Ni --snt <path>/gxpf1a.snt -n 10 \
    --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

`--start-rejection` is a warm start: the solve begins from the lowest states of the space with
at most 5 nucleons outside 0f7/2. `levels.sb` checkpoints every hour; resubmit the same command
after a time limit and it resumes.

Result: 732 matvecs, 673 s end to end, peak 98 GB per GPU, all states converged to a relative
residual of $10^{-8}$:

| k | E (MeV) | $E_x$ (MeV) | $J^\pi$ | | k | E (MeV) | $E_x$ (MeV) | $J^\pi$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | −205.707781 | 0.0000 | 0⁺ | | 6 | −200.766725 | 4.9411 | 0⁺ |
| 2 | −203.110607 | 2.5972 | 2⁺ | | 7 | −200.608437 | 5.0993 | 5⁺ |
| 3 | −202.099717 | 3.6081 | 0⁺ | | 8 | −200.547333 | 5.1604 | 2⁺ |
| 4 | −202.021011 | 3.6868 | 4⁺ | | 9 | −200.449085 | 5.2587 | 4⁺ |
| 5 | −200.961065 | 4.7467 | 3⁺ | | 10 | −200.419050 | 5.2887 | 6⁺ |

## 3. Four GPUs

```console
$ sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/levels.sb ckpt-56ni-4 \
    56Ni --snt <path>/gxpf1a.snt -n 10 --block 2 --ncv 36 --max-restarts 20000
```

This run starts from random vectors (a cold start). It converged all 10 states in 516 matvecs
and 1,096 s of solve (32 s of table build), with a peak of 104.7 GB per GPU (the plan predicted
119.6 GB). It reproduced the energies and $J$ of the 8-GPU warm-start run to all six printed
decimals.

## Reading the job log

Job templates write `logs/<job-name>-<job-id>.out`. The first GPU's process prints the levels;
progress lines warn when the solve stalls. If a run seems stuck, `scancel --signal=USR1 <job>`
writes every process's Python stack to the log.
