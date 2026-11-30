"""Solver options: basis planning, the convergence-cliff warning, CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu import cli, solve
from cosmo_gpu.lanczos import (
    cliff_warning,
    new_blocks_per_cycle,
    planned_basis,
)


def test_planned_basis_and_cycle_blocks():
    # every restart keeps (ncv + nev) // 2 = 35 Ritz vectors by default
    assert planned_basis(10, 4, 10**6, None, None) == (60, 35)
    assert new_blocks_per_cycle(60, 4, 10, None) == 5
    assert new_blocks_per_cycle(30, 4, 10, None) == 1
    assert new_blocks_per_cycle(40, 4, 10, None) == 2


def test_cliff_warning_flags_small_basis_only():
    assert cliff_warning(10, 4, 10**6, 60, None) is None
    assert cliff_warning(10, 4, 10**6, 40, None) is None
    msg = cliff_warning(10, 4, 10**6, 30, None)
    assert msg is not None
    assert "1 new block" in msg
    assert cliff_warning(10, 4, 10**6, 30, 12) is None  # keeping fewer Ritz vectors helps


def test_nonzero_rank_exits_zero_when_unconverged(monkeypatch, ti46):
    _, big = ti46
    unconverged = solve.Levels(big, np.zeros(2), np.zeros(2), np.ones(2), False, 10, {})
    monkeypatch.setattr(cli, "compute_levels", lambda *a, **k: unconverged)
    argv = ["levels", "46Ti", "fp", "kb3g", "--matvec", "gpu"]  # several tasks: one GPU each
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    monkeypatch.setenv("SLURM_PROCID", "1")
    assert cli.main(argv) == 0
    monkeypatch.setenv("SLURM_PROCID", "0")
    assert cli.main(argv) == 1


def test_cli_vectors(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """``--vectors`` writes the states and levels."""
    vec_dir = tmp_path / "vec"
    assert cli.main(["levels", "46Ti", "fp", "kb3g", "-n", "4", "--vectors", str(vec_dir)]) == 0
    assert "E (MeV)" in capsys.readouterr().out
    assert np.load(vec_dir / "vectors.npy").shape[0] == 4
    assert np.load(vec_dir / "levels.npz")["energies"].shape == (4,)
