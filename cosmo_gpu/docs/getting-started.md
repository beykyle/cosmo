# Getting started

## Install

```console
$ git clone https://github.com/beykyle/cosmo.git
$ cd cosmo/cosmo_gpu
$ uv sync                 # add --extra gpu for NVIDIA GPUs
```

See {doc}`installation` for requirements, cluster setup and how to check the install.

## The `cosmo-gpu` command

Installing the package provides one command, `cosmo-gpu`, with six subcommands:

| Command | Computes |
| --- | --- |
| `levels` | the lowest levels of a nucleus, with $J$ and $T$ |
| `transitions` | B(Eλ) or B(Mλ) among the lowest levels, static moments; B(GT), B(F) and log ft to a neighbouring nucleus (`--final`) |
| `strength` | an Eλ or Mλ strength function from the ground state (parity-conserving operators) |
| `transfer` | one-nucleon addition or removal strength, with spectroscopic factors |
| `density` | the level density (total or per $J$) by stochastic Lanczos quadrature, written as raw data |
| `plan` | whether a large run fits on a given number of GPUs |

Every option is described in {doc}`user-guide/cli`.

## A first run

As a first example, compute the lowest states of 24Mg in the sd shell with the USDB
interaction {cite:p}`usdb`:

```console
$ uv run cosmo-gpu levels 24Mg sd usdb -n 5
```

```text
# 24Mg sd usdb  2M=0 parity=+
# dimension 28503  blocks 1020  matvecs 256
#   k        E (MeV)         Ex      J      T   residual
    1     -87.104449     0.0000     0+      0   1.85e-12
    2     -85.602148     1.5023     2+      0   1.06e-10
    3     -82.988299     4.1161     2+      0   6.29e-08
    4     -82.732013     4.3724     4+      0   3.14e-07
```

The header gives the basis dimension (28,503 states) and the number of matvecs, that is,
multiplications of the Hamiltonian by a vector, which is what the solver spends its time on.
Each line then lists a state's energy, its excitation energy, its spin and parity, its isospin
$T$ and its residual, a measure of how well the state is converged. Because the run uses $M = 0$, states of
every $J$ appear in the same solve.

## Next steps

The tutorials build on this: {doc}`tutorials/01-sd-usdb` adds transitions and a strength
function, and {doc}`tutorials/02-cross-shell-fsu` moves to spaces that span several shells. For
large problems, see {doc}`user-guide/gpu-runs`.
