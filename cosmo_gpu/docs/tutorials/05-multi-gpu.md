# Tutorial 5: 52Fe and 56Ni on several GPUs

**Goal:** solve pf-shell nuclei of $10^8$ and $10^9$ states on one node of several GPUs with
Slurm: 52Fe with KB3G {cite:p}`kb3g` on 4 GPUs ($D = 1.1\times10^8$) and 56Ni with GXPF1A
{cite:p}`gxpf1a` on 8 H200 ($D = 1.09\times10^9$). The pf shell is a single major shell, so
there are no spurious center-of-mass states.

Prerequisites: the GPU environment (`UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra
gpu`, once on the login node) and the job script `tools/gpu/levels.sb` (see
{doc}`../user-guide/gpu-runs`). The examples use KSHELL's own `.snt` files, as the recorded runs
did, so that the energies can be compared with KSHELL digit for digit; `fp kb3g` and `fp gx1a`
from the catalogue work the same way.

## 52Fe on 4 GPUs, like for like with KSHELL

```console
$ sbatch --nodes=1 --ntasks-per-node=4 --gpus-per-node=h200:4 tools/gpu/levels.sb ckpt-52fe \
    52Fe --snt ~/kshell/snt/kb3g.snt -n 10 \
    --criterion eigenvalue --tol 1e-10 --ncv 80 --n-keep 15 --block 1
```

The solver options put the run on KSHELL's settings: its stopping rule (eigenvalue change below
$10^{-10}$), 80 Lanczos vectors, 15 kept at a restart, single-vector Lanczos. Recorded output
(`tools/matched_kshell_scale.json`), $D = 109{,}954{,}620$:

| k | E (MeV) | $J^\pi$ | | k | E (MeV) | $J^\pi$ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | −154.213521 | 0⁺ | | 6 | −150.335620 | 4⁺ |
| 2 | −153.285996 | 2⁺ | | 7 | −149.834615 | 3⁺ |
| 3 | −151.634200 | 4⁺ | | 8 | −149.819816 | 6⁺ |
| 4 | −151.104567 | 2⁺ | | 9 | −149.690981 | 0⁺ |
| 5 | −150.540708 | 3⁺ | | 10 | −149.599401 | 4⁺ |

All ten agree with KSHELL to its six printed decimals, with identical $J$. Timing on 4 H200:
78 s end to end (7 s of table build, 71 s of solve, 256 matvecs), against 1,110 s for KSHELL on
a full 192-core node: 14×. With `--block 4` the run needs 560 vector products but takes 67 s
(17×).

## 56Ni on 8 H200

```console
$ sbatch --nodes=1 --ntasks-per-node=8 --gpus-per-node=h200:8 tools/gpu/levels.sb ckpt-56ni \
    56Ni --snt ~/kshell/snt/gxpf1a.snt -n 10 \
    --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

- Default solver settings: block 4, 60 Lanczos vectors, residual tolerance $10^{-8}$.
- `--start-rejection 0f5,1p3,1p1:pn:0:5` starts from the lowest states of the space with at
  most 5 nucleons outside 0f7/2, solved first on the same GPUs (see
  {ref}`warm starts <warm-starts>`).
- The basis does not fit on 4 H200; the run checks this before the solve and says how many
  GPUs it needs.
- `levels.sb` checkpoints every hour; resubmit the same command after a time limit and it
  resumes.

Recorded result (`tools/stage5_56ni.json`), $D = 1{,}087{,}455{,}228$, 732 matvecs, 11 minutes
end to end (61 s of table build, 610 s of solve), peak 98 GB per GPU:

| k | E (MeV) | $E_x$ (MeV) | $J^\pi$ | | k | E (MeV) | $E_x$ (MeV) | $J^\pi$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | −205.707781 | 0.0000 | 0⁺ | | 6 | −200.766725 | 4.9411 | 0⁺ |
| 2 | −203.110607 | 2.5972 | 2⁺ | | 7 | −200.608437 | 5.0993 | 5⁺ |
| 3 | −202.099717 | 3.6081 | 0⁺ | | 8 | −200.547333 | 5.1604 | 2⁺ |
| 4 | −202.021011 | 3.6868 | 4⁺ | | 9 | −200.449085 | 5.2587 | 4⁺ |
| 5 | −200.961065 | 4.7467 | 3⁺ | | 10 | −200.419050 | 5.2887 | 6⁺ |

A run killed after its first checkpoint (written at restart 10, after 300 matvecs) and
resubmitted reached the same energies, residuals and matvec count.

:::{admonition} TODO: pending checks
:class: warning

- The independent random-start 56Ni solve on 8 H200 (agreement with the warm start to
  $10^{-8}$ MeV).
- Comparison with the published GXPF1A spectrum of 56Ni {cite:p}`gxpf1a` (values to be added).
- The 1e-8 MeV comparison against KSHELL's float64 energies at $10^8$ states (the slow
  multi-GPU test).
:::

## Reading the job log

Job scripts write `logs/<job-name>-<job-id>.out`. Rank 0 prints the levels; the progress lines
of the solve warn when the ground-state residual has not fallen tenfold in 3,000 matvecs. If a
run seems stuck, `scancel --signal=USR1 <job>` dumps every rank's Python stacks into the log.
