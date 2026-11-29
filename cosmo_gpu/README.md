# cosmo_gpu

cosmo_gpu computes nuclear shell-model spectra and transitions. It works in the M-scheme (a
basis of Slater determinants with fixed total angular-momentum projection M). It applies the
Hamiltonian on the fly from small tables instead of storing it, on a CPU or on one or many
NVIDIA GPUs. It reads the interaction catalogue and system files of
[CoSMo](https://github.com/alvolya/cosmo), in whose fork it lives, and KSHELL interaction files
(`.snt`). Energies agree with KSHELL to 1e-8 MeV for the tested cases.

**Documentation: <https://beykyle.github.io/cosmo/>**

## Install

A [uv](https://docs.astral.sh/uv/) project (Python 3.12 or newer). From `cosmo_gpu/`:

```bash
uv sync                  # CPU only
uv sync --extra gpu      # one or several NVIDIA GPUs
```

Requirements, cluster setup and how to verify the install are on the
[Installation](https://beykyle.github.io/cosmo/installation.html) page.

## Quick start

```bash
uv run cosmo-gpu levels 24Mg sd usdb -n 10                            # sd shell, USDB
uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10   # cross-shell, FSU
uv run cosmo-gpu levels 48Cr fp kb3g --matvec gpu -n 10               # on a GPU
uv run cosmo-gpu plan 56Ni fp gx1a -n 10 --gpus 4,8 --device h200     # does it fit?
```

Slurm templates for GPU runs, tests and tools are in `slurm/`; the benchmark and validation
scripts are described on the [Tools](https://beykyle.github.io/cosmo/tools.html) page.

## Checks

From `cosmo_gpu/`; CI runs the same:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run --group docs sphinx-build -W -b html docs docs/_build/html
```
