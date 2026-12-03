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

The slow, GPU and multi-GPU test suites and what they check are described on {doc}`validation`.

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

`src/` holds the package, `tests/` the test suites and the small references they compare with,
`slurm/` the job templates, and `docs/` this site.
