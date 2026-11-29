# Development

## Checks

Run these from `cosmo_gpu/`. Every commit must pass them; CI runs them on Python 3.12 and 3.13:

```console
$ uv run ruff check .            # lint (config in pyproject.toml, line length 100)
$ uv run ruff format --check .   # formatting
$ uv run mypy                    # strict type checking
$ uv run pytest                  # CPU tests
```

`uvx pre-commit install` at the repository root runs ruff and mypy on staged files. Docstrings
follow the NumPy style; they make up the {doc}`API reference <api/cosmo_gpu/index>`. Angular
momenta are stored doubled (`j2`, `m2`), so they are integers.

The slow, GPU and multi-GPU test suites and what they check are on {doc}`validation`. How to
regenerate the committed test references is on {doc}`development/references`.

## Documentation

This site uses Sphinx, MyST Markdown and the Furo theme; the API reference is generated from the
source without importing it. Build it with warnings as errors:

```console
$ uv run --group docs sphinx-build -W -b html docs docs/_build/html
```

The CPU examples shown on the site are rerun by `tests/test_docs_examples.py`.

## CI

Two GitHub Actions workflows run on pushes and pull requests that touch `cosmo_gpu/`:
`cosmo_gpu.yml` (lint, format, types and CPU tests) and `docs.yml` (builds this site and, from
`gpu-rewrite` or `main`, deploys it to GitHub Pages). GPU tests do not run in CI.

## Layout

Everything lives on one branch, `gpu-rewrite`, merged into `main`: `src/`, the tests and the
small references they read, `tools/`, the Slurm templates in `slurm/`, and this site. Run logs
and benchmark records are not committed: the tools write them outside the repository with
`--out` (see {doc}`tools`).

(roadmap)=
## Roadmap

Done
: CPU and GPU solvers, several GPUs with checkpoints, every state of small spaces, the Lawson
  term with inert cores, one-nucleon strength, and `cosmo-gpu plan`.

Next
: CoSMo feature parity: isospin per state, beta decay with $ft$ values, more electromagnetic
  multipoles and units, interactions built from formulas (delta, $|r_i - r_j|^k$, pairing,
  quadrupole-quadrupole).

Then
: jj model spaces, and `transfer` on several GPUs.

Later, perhaps
: The continuum shell model {cite:p}`volya2006`.
