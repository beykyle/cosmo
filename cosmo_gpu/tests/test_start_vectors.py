"""Start vectors embedded from a smaller Nħω window."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from cosmo_gpu.basis import build_basis
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space
from cosmo_gpu.onthefly import hamiltonian_operator
from cosmo_gpu.start_vectors import embed_positions, embed_rows, smaller_basis
from cosmo_gpu.truncation import make_truncation

F72 = "0f5,1p3,1p1:pn:0:1"  # 46Ti: at most one nucleon outside 0f7/2


@pytest.fixture(scope="module")
def c12():
    """12C in spsdpf (empty core): 0ħω (D = 51) inside 0-2ħω positive parity (D = 17,725)."""
    space = load_model_space("spsdpf")
    inter = to_mscheme(read_interaction(load_hamiltonian_spec("fsu9", "spsdpf"), space, 12))
    big = build_basis(space, 6, 6, parity=1, truncation=make_truncation(space, 6, 6, (0, 2)))
    return space, inter, big, smaller_basis(big, (0, 0))


def test_embedding_is_exact_projection(c12):
    _, inter, big, small = c12
    pos = embed_positions(small, big)
    assert len(np.unique(pos)) == small.dim
    x = np.random.default_rng(3).standard_normal((2, small.dim))
    xe = np.zeros((2, big.dim))
    xe[:, pos] = x
    y_big = hamiltonian_operator(big, inter).matvec(xe)[:, pos]  # P H P x
    y_small = hamiltonian_operator(small, inter).matvec(x)
    np.testing.assert_allclose(y_big, y_small, rtol=1e-12, atol=1e-10)


def test_embed_rows_shards_reassemble(c12):
    _, _, big, small = c12
    pos = embed_positions(small, big)
    v = np.random.default_rng(4).standard_normal((3, small.dim))
    cuts = [0, big.dim // 3, 2 * big.dim // 3, big.dim]
    full = np.concatenate(
        [embed_rows(v, pos, a, b - a) for a, b in itertools.pairwise(cuts)], axis=1
    )
    np.testing.assert_array_equal(full[:, pos], v)
    assert np.count_nonzero(full) == np.count_nonzero(v)


def test_embedding_rejects_other_parity(c12):
    space, _, big, _ = c12
    other = build_basis(space, 6, 6, parity=-1, truncation=make_truncation(space, 6, 6, (1, 1)))
    with pytest.raises(ValueError, match="parity"):
        embed_positions(other, big)


@pytest.mark.parametrize(
    ("system", "hw", "rejections", "nev", "tol", "fewer"),
    [("c12", (0, 0), (), 4, 1e-8, True), ("ti46", None, (F72,), 6, 1e-9, False)],
    ids=["12C_hw_window", "46Ti_occupation_window"],
)
def test_window_start_same_levels_fewer_matvecs(
    request: pytest.FixtureRequest,
    system: str,
    hw: tuple[int, int] | None,
    rejections: tuple[str, ...],
    nev: int,
    tol: float,
    fewer: bool,
):
    """Warm start from a smaller ħω (12C) or occupation (46Ti) window: same levels.

    Fewer matvecs is asserted for 12C only; for 46Ti at 6 states it is not (the CLI test in
    test_solver_options checks it at 4 states)."""
    from cosmo_gpu.backend import NumpyBackend
    from cosmo_gpu.lanczos import SolverOptions, block_lanczos
    from cosmo_gpu.start_vectors import window_start

    sys_ = request.getfixturevalue(system)
    inter, big = (sys_[1], sys_[2]) if system == "c12" else sys_
    op = hamiltonian_operator(big, inter)
    vecs, pos = window_start(big, inter, hw, 4, rejections=rejections)
    start = np.zeros((4, big.dim))
    start[: len(vecs), pos] = vecs
    be = NumpyBackend()
    cold = block_lanczos(op.matvec, big.dim, nev, be, SolverOptions(block=4, tol=tol, ncv=40))
    warm = block_lanczos(
        op.matvec, big.dim, nev, be, SolverOptions(block=4, tol=tol, ncv=40), start=start
    )
    assert warm.converged
    np.testing.assert_allclose(warm.eigenvalues, cold.eigenvalues, atol=tol)
    if fewer:
        assert warm.n_matvec < cold.n_matvec


def test_warm_start_finds_levels_of_other_j(c12):
    """A 0ħω start (J = 0, 2, 0, 1) still finds the J = 4 level among the lowest 6.

    Without the random admixture the Krylov space stays in the start's J sectors and the
    solver reported convergence with the J = 4 level missing (review of Nov 25, 2026).
    """
    from cosmo_gpu.backend import NumpyBackend
    from cosmo_gpu.lanczos import SolverOptions, block_lanczos
    from cosmo_gpu.start_vectors import window_start

    _, inter, big, _ = c12
    op = hamiltonian_operator(big, inter)
    vecs, pos = window_start(big, inter, (0, 0), 4)
    start = np.zeros((4, big.dim))
    start[:, pos] = vecs
    be = NumpyBackend()
    cold = block_lanczos(op.matvec, big.dim, 6, be, SolverOptions(block=4, tol=1e-8))
    warm = block_lanczos(op.matvec, big.dim, 6, be, SolverOptions(block=4, tol=1e-8), start=start)
    assert warm.converged
    np.testing.assert_allclose(warm.eigenvalues, cold.eigenvalues, atol=1e-8)  # was 0.45 MeV off


def test_start_block_must_match_the_lanczos_block(c12):
    from cosmo_gpu.backend import NumpyBackend
    from cosmo_gpu.lanczos import SolverOptions, block_lanczos

    _, inter, big, _ = c12
    op = hamiltonian_operator(big, inter)
    with pytest.raises(ValueError, match="start block"):
        block_lanczos(
            op.matvec,
            big.dim,
            2,
            NumpyBackend(),
            SolverOptions(block=4),
            start=np.ones((2, big.dim)),
        )
