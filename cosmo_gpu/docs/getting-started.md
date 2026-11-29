# Getting started

## Install

cosmo_gpu is a [uv](https://docs.astral.sh/uv/) project in the `cosmo_gpu/` folder of the
repository. It needs Python 3.12 or newer; `uv.lock` pins every dependency.

```console
$ git clone https://github.com/beykyle/cosmo.git
$ cd cosmo/cosmo_gpu
$ uv sync                 # CPU only
$ uv sync --extra gpu     # add CuPy and NCCL for one or several NVIDIA GPUs
```

The GPU extra brings the CUDA runtime as Python wheels: only an NVIDIA driver is needed. On a
cluster, create a separate GPU environment once on the login node; the job templates in
`slurm/` use it:

```console
$ UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu
```

Interaction files are found in `$SMINTPATH`, then in `$COSMO/interactions`, then in the
repository's `interactions/` folder (CoSMo's catalogue). See {doc}`user-guide/inputs`.

## The `cosmo-gpu` command

| Command | Computes |
| --- | --- |
| `levels` | the lowest levels of a nucleus, with $J$ |
| `transitions` | B(E2) or B(M1) among the lowest levels |
| `sf` | spectroscopic factors for adding one nucleon |
| `strength` | an E2 or M1 strength function from the ground state |
| `transfer` | one-nucleon addition or removal strength |
| `plan` | whether a large run fits on a given number of GPUs |

All options are on {doc}`user-guide/cli`.

## A first run

The five lowest states of 24Mg in the sd shell with the USDB interaction {cite:p}`usdb`:

```console
$ uv run cosmo-gpu levels 24Mg sd usdb -n 5
```

```text
# 24Mg sd usdb  2M=0 parity=+
# truncation none
# dimension 28503  blocks 1020  matvecs 256
# timings interaction=0.01s  basis=0.00s  build_tables=0.53s  solve=0.89s
#   k        E (MeV)         Ex      J   residual
    1     -87.104449     0.0000     0+   1.85e-12
    2     -85.602148     1.5023     2+   1.06e-10
    3     -82.988299     4.1161     2+   6.29e-08
    4     -82.732013     4.3724     4+   3.14e-07
    5     -82.034079     5.0704     3+   3.46e-07
```

The header gives the basis dimension $D$ (28,503 states) and the number of matvecs (one
matvec is one multiplication of $H$ by a vector, the unit of solver cost). Energies and $J$ are
machine-independent; `residual` shows how well each state is converged. The run uses $M = 0$,
so every $J$ appears in one solve.

## Next steps

- {doc}`tutorials/01-sd-usdb`: levels, B(E2) values and a strength function.
- {doc}`tutorials/02-cross-shell-fsu`: spaces spanning several shells.
- {doc}`user-guide/gpu-runs`: large runs on one or many GPUs.
