# Development

## Checks

Run these from `cosmo_gpu/`. Every commit must pass them, and CI runs the same set on Python
3.12 and 3.13:

```console
$ uv run ruff check .            # lint
$ uv run ruff format --check .   # formatting
$ uv run mypy                    # strict type checking
$ uv run pytest                  # fast CPU tests
```

`uvx pre-commit install` at the repository root runs ruff and mypy on staged `cosmo_gpu` files.

Lint
: ruff with pycodestyle, pyflakes, isort, pep8-naming, pyupgrade, bugbear, comprehensions,
  simplify, ruff-specific, NumPy, pytest-style, performance, pylint, pydocstyle (NumPy
  convention) and annotation rules; line length 100. Physics names (`J`, `M`, `V`, `Hpp`, `D`)
  are allowed as arguments and locals, and `l` is the orbital angular momentum. Numba kernel
  modules (`*_kernels.py`) relax the performance and complexity rules. Docstrings are
  NumPy-style; they are what the {doc}`API reference <api/cosmo_gpu/index>` shows.

Types
: mypy in strict mode on `src/cosmo_gpu` and `tests` (tests relaxed to checked untyped defs).
  Arrays carry their dtype in the type (`NDArray[np.uint64]`, `NDArray[np.int64]`, ...),
  because index widths are part of the kernel interface. Numba kernels live in
  `*_kernels.py`, and typed wrappers carry the public API.

Conventions
: Angular momenta are stored doubled (`j2`, `m2`), so they are integers. The solver never
  imports NumPy or CuPy for vector work; it goes through a backend object.

## Tests

| Suite | Command | Notes |
| --- | --- | --- |
| CPU | `uv run pytest` | not slow; GPU and multi-GPU tests skip themselves |
| Slow | `uv run pytest -m slow` | in a Slurm job (`sbatch slurm/cpu_job.sb pytest -m slow`) |
| GPU | `sbatch slurm/gpu_tests.sb` | `tests/test_gpu.py` on one GPU (V100, A100, H200, ...) |
| Multi-GPU | `sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/dist_tests.sb` | `tests/test_multigpu.py`, one task per GPU; extra arguments go to pytest |

The GPU scripts use a separate environment created once on the login node with
`UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu`. What each test module checks is
listed on {doc}`validation`.

Reference data lives in `tests/data/`: CoSMo system XMLs and the references extracted from
CoSMo's output, KSHELL `.snt` files and reference energies (KSHELL itself is built outside the
repository; its license is unclear, so only its outputs are committed), and frozen
random-vector matvec references. How to regenerate each, and when, is on
{doc}`development/references`. The benchmark and validation tools are described on
{doc}`tools`, and the Slurm templates in `slurm/` on the same page.

## Documentation

This site is built with Sphinx, MyST Markdown and the Furo theme; the API reference is generated
by sphinx-autoapi from the source by static analysis (the package, CuPy and the GPU are never
imported). Pages live in `cosmo_gpu/docs/`.

```console
$ uv run --group docs sphinx-build -W -b html docs docs/_build/html
```

Warnings are errors. Numbers on the site must come from measured runs or tests; a result that is
pending gets a clearly marked TODO admonition rather than an estimate.

## CI

Two GitHub Actions workflows at the repository root run on pushes and pull requests that touch
`cosmo_gpu/`:

- `.github/workflows/cosmo_gpu.yml`: lint, format, type check and the CPU tests, on Python 3.12
  and 3.13, with uv and the locked dependencies;
- `.github/workflows/docs.yml`: builds this site with warnings as errors and, on pushes to
  `gpu-rewrite` or `main`, deploys it to GitHub Pages.

GPU tests do not run in CI; run the Slurm scripts above before merging GPU changes.

(roadmap)=
## Roadmap

Done: the CPU reference, the operator layer, the CPU and GPU kernels, multi-GPU solves with
checkpoints, all-states spectroscopy for small spaces, the Lawson term with inert cores, and
one-nucleon strength (stages 1 to 6b). Next:

Stage 7: CoSMo feature parity
: - isospin $T$ reported per state;
  - beta decay: Gamow-Teller and Fermi strengths with $ft$ values;
  - more electromagnetic multipoles, in Weisskopf and other standard units;
  - interactions built from formulas: delta, $|r_i - r_j|^k$, pairing and quadrupole-quadrupole
    forces.

Stage 8: larger spaces
: - jj model spaces (jj44, jj45, jj55, jj56), generating same-species tables on the fly where
    they do not fit;
  - `transfer` on several GPUs (today only `levels` runs multi-GPU; `transfer` runs on one GPU
    or the CPU).

Possible later
: The continuum shell model {cite:p}`volya2006`, which needs a non-Hermitian solver.

## Branch and data layout

Everything lives on one branch, `gpu-rewrite` (merged into `main`): `src/`, the tests and the
small committed references they read, the tools in `tools/`, the Slurm templates in `slurm/`
and this site. Pull requests target it. Run logs and benchmark records are not committed: the
tools write them to a directory given with `--out` (and read earlier ones with `--records` or
`--runs`), outside the repository. See {doc}`tools` and, for the committed test references,
{doc}`development/references`.
