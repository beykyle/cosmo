# Tutorial 5: 56Ni on several GPUs

56Ni has 28 protons and 28 neutrons, which fill the 0f7/2 orbit in the simplest picture. In the
full pf shell, where all four orbits are open, its basis has $D = 1{,}087{,}455{,}228$ states. In this tutorial you find its
ten lowest states with the GXPF1A interaction {cite:p}`gxpf1a` on one node of GPUs: first you
check how many GPUs the run needs, then you submit it with Slurm. The pf shell is a single
major shell, so there are no spurious center-of-mass states to worry about.

You need the GPU environment and the job template `slurm/levels.sb` (see
{doc}`../user-guide/gpu-runs`). The commands use KSHELL's `gxpf1a.snt`; the catalogue's
`fp gx1a` works the same way.

## Check what fits

`cosmo-gpu plan` predicts the memory per GPU without running anything on a GPU:

```console
$ uv run cosmo-gpu plan 56Ni --snt <path>/gxpf1a.snt -n 10 --gpus 4,8 --device h200
```

```text
#  GPUs  tables/GPU  vector/GPU  peak/GPU  fits  recommendation
      4     1.51 GB     2.18 GB   210.9 GB   no   --block 2 --ncv 45 (27 kept): 139.1 GB
      8     1.31 GB     1.09 GB   106.3 GB   yes  as requested
```

At the default settings the run fits on 8 H200. On 4 H200 the plan suggests a smaller Lanczos
basis at block size 2; `--block 2 --ncv 36` also fits, at 119.6 GB per GPU.

## Run on eight GPUs

```console
$ sbatch --gpus-per-node=8 --ntasks-per-node=8 slurm/levels.sb ckpt-56ni \
    56Ni --snt <path>/gxpf1a.snt -n 10 \
    --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

`--start-rejection` makes this a warm start: the solve begins from the lowest states of a
smaller space with at most five nucleons outside 0f7/2, which saves the early iterations. The
template saves a checkpoint every hour; if the job hits its time limit, submit the same command
again and it resumes.

The run takes 11 minutes and uses at most 98 GB per GPU:

| k | E (MeV) | $E_x$ (MeV) | $J^\pi$ |
| --- | --- | --- | --- |
| 1 | −205.707781 | 0.0000 | 0⁺ |
| 2 | −203.110607 | 2.5972 | 2⁺ |
| 3 | −202.099717 | 3.6081 | 0⁺ |
| 4 | −202.021011 | 3.6868 | 4⁺ |

## Or on four GPUs

```console
$ sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/levels.sb ckpt-56ni-4 \
    56Ni --snt <path>/gxpf1a.snt -n 10 --block 2 --ncv 36 --max-restarts 20000
```

This run starts from random vectors and takes longer (about 18 minutes of solve), but it
reaches the same energies and spins to all six printed decimals, with a peak of 104.7 GB per
GPU, below the 119.6 GB the plan predicted.

If a run seems stuck, `scancel --signal=USR1 <job>` writes each process's Python stack to the
job log, `logs/<job-name>-<job-id>.out`.
