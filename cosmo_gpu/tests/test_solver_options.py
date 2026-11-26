"""Solver options: basis planning, the convergence-cliff warning, truncation warm starts, CLI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu import cli
from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.basis import build_basis
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.lanczos import (
    block_lanczos,
    cliff_warning,
    new_blocks_per_cycle,
    planned_basis,
)
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space
from cosmo_gpu.onthefly import hamiltonian_operator
from cosmo_gpu.start_vectors import embed_positions, smaller_basis, window_start

F72 = "0f5,1p3,1p1:pn:0:1"  # at most one nucleon outside 0f7/2


def test_planned_basis_and_cycle_blocks():
    # restarts after the first see k < ncv and keep 34, not 35 (the host rows' limit)
    assert planned_basis(10, 4, 10**6, None, None) == (60, 34)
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


@pytest.fixture(scope="module")
def ti46():
    fp = load_model_space("fp")
    inter = to_mscheme(read_interaction(load_hamiltonian_spec("kb3g", "fp"), fp, 6))
    return inter, build_basis(fp, 2, 4)


def test_occupation_truncation_embeds_exactly(ti46):
    inter, big = ti46
    small = smaller_basis(big, None, (F72,))
    assert 0 < small.dim < big.dim
    pos = embed_positions(small, big)
    x = np.random.default_rng(5).standard_normal((2, small.dim))
    xe = np.zeros((2, big.dim))
    xe[:, pos] = x
    y_big = hamiltonian_operator(big, inter).matvec(xe)[:, pos]
    np.testing.assert_allclose(
        y_big, hamiltonian_operator(small, inter).matvec(x), rtol=1e-12, atol=1e-10
    )


def test_truncation_warm_start_same_levels(ti46):
    inter, big = ti46
    op = hamiltonian_operator(big, inter)
    vecs, pos = window_start(big, inter, None, 4, rejections=(F72,))
    start = np.zeros((4, big.dim))
    start[: len(vecs), pos] = vecs
    be = NumpyBackend()
    cold = block_lanczos(op.matvec, big.dim, 6, be, ncv=40, tol=1e-9)
    warm = block_lanczos(op.matvec, big.dim, 6, be, ncv=40, tol=1e-9, start=start)
    assert warm.converged
    np.testing.assert_allclose(warm.eigenvalues, cold.eigenvalues, atol=1e-9)


def test_smaller_basis_needs_a_truncation(ti46):
    _, big = ti46
    with pytest.raises(ValueError, match="smaller truncation"):
        smaller_basis(big)


def test_cli_vectors_and_start_rejection(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "vec"
    args = ["levels", "46Ti", "fp", "kb3g", "-n", "4", "--matvec", "otf", "--vectors", str(out)]
    code = cli.main([*args, "--start-rejection", F72])
    assert code == 0
    vecs = np.load(out / "vectors.npy")
    levels = np.load(out / "levels.npz")
    assert vecs.shape[0] == 4
    assert levels["energies"].shape == (4,)
    assert "E (MeV)" in capsys.readouterr().out


def test_nonzero_rank_exits_zero_when_unconverged(monkeypatch, ti46):
    _, big = ti46
    unconverged = cli.Levels(big, np.zeros(2), np.zeros(2), np.ones(2), False, 10, {})
    monkeypatch.setattr(cli, "compute_levels", lambda *a, **k: unconverged)
    monkeypatch.setitem(os.environ, "SLURM_PROCID", "1")
    assert cli.main(["levels", "46Ti", "fp", "kb3g"]) == 0
    monkeypatch.setitem(os.environ, "SLURM_PROCID", "0")
    assert cli.main(["levels", "46Ti", "fp", "kb3g"]) == 1


def test_start_window_respects_the_runs_truncation(ti46):
    """A start truncation applies on top of the run's own (it is always a sub-basis)."""
    inter, _ = ti46
    fp = load_model_space("fp")
    from cosmo_gpu.truncation import make_truncation, parse_rejection

    run = build_basis(
        fp, 2, 4, truncation=make_truncation(fp, 2, 4, None, (parse_rejection("1p3:pn:0:0", fp),))
    )
    small = smaller_basis(run, None, (F72,))
    pos = embed_positions(small, run)  # raised "missing from the larger" before
    assert len(np.unique(pos)) == small.dim
    assert small.dim < run.dim


def test_cli_warm_start_takes_fewer_matvecs(capsys: pytest.CaptureFixture[str]):
    """The warm start is actually used: fewer matvecs than a random start, same levels."""

    def matvecs(extra: list[str]) -> tuple[int, str]:
        assert cli.main(["levels", "46Ti", "fp", "kb3g", "-n", "4", "--matvec", "otf", *extra]) == 0
        out = capsys.readouterr().out
        line = next(x for x in out.splitlines() if "matvecs" in x)
        return int(line.split("matvecs")[1].split()[0]), out

    cold, out_cold = matvecs([])
    warm, out_warm = matvecs(["--start-rejection", F72])
    assert warm < cold

    def energies(out: str) -> list[str]:
        return [x.split()[1] for x in out.splitlines() if x.strip()[:1].isdigit()]

    assert energies(out_warm) == energies(out_cold)
