# Installation

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/), the package manager the project
  uses. Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- For GPUs: an NVIDIA GPU on Linux and a driver that supports CUDA 12. The CUDA libraries
  come with the `gpu` extra as Python packages; no CUDA toolkit install is needed. A recent
  driver is safest (the GPU tests run on driver 610).

## Install

```console
$ git clone https://github.com/beykyle/cosmo.git
$ cd cosmo/cosmo_gpu
$ uv sync                 # CPU only
$ uv sync --extra gpu     # add CuPy and NCCL for one or several GPUs
```

`uv.lock` pins every dependency, so every install gets the same versions. The interaction
files come with the repository (`interactions/`, CoSMo's catalogue).

## Check the install

Run a small case:

```console
$ uv run cosmo-gpu levels 24Mg sd usdb -n 5
```

The first level is the 0⁺ ground state at −87.104449 MeV. The first run takes longer: Numba
compiles the CPU kernels once and caches them.

On a GPU node, check that CuPy sees the GPU:

```console
$ uv run --extra gpu python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount(), 'GPU(s)')"
```

To verify the whole install, run the test suites: see
[Running the tests](validation.md#running-the-tests). The CPU suite takes about 15 minutes
on 16 cores. In an environment without CuPy it reports two skipped modules (the GPU tests);
that is expected.

## On a cluster

- **Two environments.** Keep the CPU environment (`.venv`) and create a GPU one once, on a login
  node: `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu`. The job templates in
  `slurm/` use `.venv-gpu` and run with `uv run --no-sync`, so compute nodes need no network.
- **uv's cache.** uv keeps downloaded packages in `~/.cache/uv`. If your home quota is small,
  set `UV_CACHE_DIR` to a larger filesystem. When the cache and the project are on different
  filesystems, uv warns that it cannot hardlink and copies instead; set `UV_LINK_MODE=copy` to
  silence the warning.
- **Job templates.** The templates hold only portable settings; add your site's partition and
  account lines. See {doc}`user-guide/gpu-runs`.

## Environment variables

| Variable | Used for |
| --- | --- |
| `SMINTPATH`, `COSMO` | where interaction files are found: `$SMINTPATH`, then `$COSMO/interactions`, then the repository's `interactions/` |
| `NUMBA_NUM_THREADS` | CPU threads (the templates set it from Slurm) |
| `UV_PROJECT_ENVIRONMENT` | which environment `uv` uses (`.venv-gpu` in the GPU templates) |
| `NCCL_DEBUG` | multi-GPU diagnostics (`WARN` by default in the templates, `INFO` for more) |
| `DIST_TESTS_TIMEOUT` | time limit of the multi-GPU tests, in seconds (default 1800) |
| `KSHELL_DIR` | KSHELL install (default `~/kshell`), only to regenerate test references |
| `COSMO_ROOT`, `COSMO_SETUP` | CoSMo binaries for `slurm/cpu_job.sb`, only to regenerate test references |

## Optional

- **Docs.** `uv sync --group docs`, then
  `uv run --group docs sphinx-build -b html docs docs/_build/html`.
- **CoSMo and KSHELL.** Needed only to regenerate the committed test references; see
  {doc}`development/references`.

## Troubleshooting

- **CuPy reports no CUDA device or an old driver.** Run on a GPU node and check `nvidia-smi`;
  update the driver if it predates CUDA 12.
- **The GPU tests are skipped.** The environment has no CuPy (use `.venv-gpu`), or no GPU is
  visible to the job.
- **A multi-GPU run stops with "use at least N GPUs".** The run does not fit; see what does with
  `cosmo-gpu plan` ({doc}`user-guide/gpu-runs`).
