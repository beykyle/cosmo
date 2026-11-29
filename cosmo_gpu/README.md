# cosmo_gpu

An M-scheme nuclear shell-model (configuration-interaction) code that never stores the
Hamiltonian: small proton and neutron tables are applied on the fly, by Numba on the CPU or by
one CUDA kernel (CuPy) on one or many NVIDIA GPUs. It is written in Python and lives inside a
fork of [CoSMo](https://github.com/alvolya/cosmo), whose interaction catalogue (`../interactions`)
and system XML files it reads, along with KSHELL `.snt` files. CoSMo and KSHELL are its
numerical oracles: energies agree with KSHELL to 1e-8 MeV on the same input and with CoSMo to
its printed precision.

**Documentation: <https://beykyle.github.io/cosmo/>** (user guide, physics and GPU notes,
tutorials, validation, performance and the API reference; source in [`docs/`](docs/)).

## Install

A [uv](https://docs.astral.sh/uv/) project; Python 3.12 or newer, every dependency pinned in
`uv.lock`. From `cosmo_gpu/`:

```bash
uv sync                  # CPU: the package and the dev tools in .venv
uv sync --extra gpu      # one or several NVIDIA GPUs (CuPy with its CUDA runtime, NCCL)
```

On a cluster, keep a separate GPU environment, created once on the login node:
`UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu` (the GPU job templates in
`slurm/` use it).

## Quick start

```bash
uv run cosmo-gpu levels 24Mg sd usdb -n 10                       # sd shell, USDB
uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10   # 1ħω intruders, FSU
uv run cosmo-gpu levels 48Cr fp kb3g --matvec gpu -n 10          # on a GPU node
uv run cosmo-gpu levels 24Mg --snt tests/data/kshell/snt/usdb_from_int.snt   # a KSHELL file
uv run cosmo-gpu levels tests/data/cosmo_fsu9/33Al_1hw-.xml       # a CoSMo system file
uv run cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 --b 1.708 -n 6
uv run cosmo-gpu transfer 24Mg 25Mg sd usdb --resolved 10 --steps 100
```

Several GPUs: run `levels --matvec gpu` inside an `srun` step with one task per GPU;
`slurm/levels.sb` adds checkpoints, and resubmitting the same command resumes:

```bash
sbatch --gpus-per-node=8 --ntasks-per-node=8 slurm/levels.sb CKPT_DIR \
  56Ni fp gx1a -n 10 --start-rejection 0f5,1p3,1p1:pn:0:5 --max-restarts 20000
```

Interaction files are found through `$SMINTPATH`, then `$COSMO/interactions`, then this
repository's `interactions/`.

## Checks

From `cosmo_gpu/`; every commit passes them, and CI runs the same set:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run --group docs sphinx-build -W -b html docs docs/_build/html   # the documentation site
```

Slow, GPU and multi-GPU suites run in Slurm jobs (`uv run pytest -m slow`,
`slurm/gpu_tests.sb`, `slurm/dist_tests.sb`; the templates in `slurm/` hold only portable
settings, add your site's partition and account lines). `uvx pre-commit install` at the
repository root runs ruff and mypy on staged files.

## KSHELL references

KSHELL (fork GaffaSnobb/kshell, pinned commit) has an unclear license, so it is built outside
this repository and only its outputs are committed:

```bash
tools/kshell/build_kshell.sh                      # clone and build into ~/kshell (KSHELL_DIR overrides)
uv run python tests/data/kshell/make_snt.py       # repository .int files -> snt/ (KSHELL's nushell2snt)
sbatch slurm/cpu_job.sb python tests/data/kshell/run_kshell.py --runs runs/kshell
                                                  # run kshell.exe -> kshell_reference.json
```

`run_kshell.py` writes partitions with KSHELL's `gen_partition`, so truncated dimensions are
KSHELL's own, and reads eigenvalues at full precision from the `.wav` header.
