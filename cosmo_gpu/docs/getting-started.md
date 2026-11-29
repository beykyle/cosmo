# Getting started

## Install

cosmo_gpu is a [uv](https://docs.astral.sh/uv/) project in the `cosmo_gpu/` folder of the
repository. It needs Python 3.12 or newer, and `uv.lock` pins every dependency.

```console
$ git clone https://github.com/beykyle/cosmo.git
$ cd cosmo/cosmo_gpu
$ uv sync                 # CPU: creates .venv with the package and the dev tools
```

The base install (NumPy, SciPy, Numba) runs everything on the CPU. Optional extras:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `gpu` | CuPy (`cupy-cuda12x[ctk]`, which brings NVRTC and the CUDA runtime as wheels) and NCCL (`nvidia-nccl-cu12`) | `--matvec gpu` on one GPU, and multi-GPU runs |
| `mpi` | mpi4py | not needed by the multi-GPU path (NCCL is bootstrapped through a file) |
| `io` | h5py | HDF5 I/O |

```console
$ uv sync --extra gpu     # one or several NVIDIA GPUs (CuPy + NCCL)
```

No CUDA module has to be loaded: the CuPy wheels carry the runtime and only an NVIDIA driver is
needed. On a cluster, keep the GPU environment separate from the CPU one and create it once on
the login node:

```console
$ UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu
```

The job scripts in `tools/gpu/` use `.venv-gpu`.

## Where interactions come from

Interaction files are searched for in `$SMINTPATH` (colon-separated, as set by CoSMo's
`cosmovar.sh`), then in `$COSMO/interactions`, then in the repository's own `interactions/`
folder, which holds CoSMo's catalogue (`int.xml`). See {doc}`user-guide/inputs`.

## The `cosmo-gpu` command

Installing the package provides the `cosmo-gpu` command (also `python -m cosmo_gpu`). It has
five subcommands, described in {doc}`user-guide/cli`:

| Command | Computes |
| --- | --- |
| `levels` | the lowest levels of a nucleus, with J and residuals |
| `transitions` | B(E2) or B(M1) among the lowest levels |
| `sf` | spectroscopic factors for adding one nucleon |
| `strength` | a Lanczos strength function (E2 or M1) from the ground state |
| `transfer` | one-nucleon addition or removal strength, resolved and as strength functions |

## A first run

The five lowest states of 24Mg in the sd shell with USDB {cite:p}`usdb`:

```console
$ uv run cosmo-gpu levels 24Mg sd usdb -n 5
```

The M-scheme dimension is 28,503, so this runs in seconds on a laptop. The output starts with
a header (system, $2M$, parity, truncation, dimension, number of blocks and matvecs, timings)
followed by one line per level:

```text
# 24Mg sd usdb  2M=0 parity=+
# truncation none
# dimension 28503  blocks ...  matvecs ...
# timings ...
#   k        E (MeV)         Ex      J   residual
    1     -87.104449     0.0000     0+        ...
```

:::{admonition} TODO: paste the full output
:class: warning

The complete printed output of this command (block count, matvec count, timings and residuals)
is pending. The ground state is −87.104449 MeV (the same code's dense all-states run,
`tools/mg_spectroscopy_cpu.json`). The other energies are known: CoSMo's `DEXHVJTcsb` gives the levels below for the same
Hamiltonian, and cosmo_gpu matches them to $6\times10^{-7}$ MeV with `--cosmo-float32`
(within $3\times10^{-6}$ MeV without it, because CoSMo reads interaction files in single
precision; `tests/test_cosmo_usdb.py`).
:::

| k | E (MeV), CoSMo | J^π |
| --- | --- | --- |
| 1 | −87.104448 | 0⁺ |
| 2 | −85.602147 | 2⁺ |
| 3 | −82.988298 | 2⁺ |
| 4 | −82.732013 | 4⁺ |
| 5 | −82.032216 | 3⁺ (unconverged in CoSMo's Davidson run, eigenvector error 0.21) |

The run is at $M = 0$, so every $J$ appears in one solve; each level's $J$ is read from
$\langle J^2\rangle$ (see {doc}`physics/mscheme`).

## Next steps

- More examples: {doc}`user-guide/cli`, and the tutorials starting with
  {doc}`tutorials/01-sd-usdb`.
- Cross-shell spaces need a truncation: {doc}`user-guide/truncations` and
  {doc}`user-guide/lawson`.
- Large spaces: {doc}`user-guide/gpu-runs`.
