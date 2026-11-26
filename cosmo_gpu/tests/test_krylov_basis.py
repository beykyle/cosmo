"""Lanczos basis storage: ``SplitBasis`` (leading rows on the host) against one dense array."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.distributed import DistributedBackend, ThreadComm
from cosmo_gpu.krylov_basis import DeviceBasis, SplitBasis
from cosmo_gpu.lanczos import block_lanczos
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import hamiltonian_tables

from .systems import build_system
from .test_distributed import _dist_h, run_ranks

NROWS, DIM, B = 12, 257, 4


def _filled(n_host: int) -> tuple[SplitBasis, np.ndarray]:
    rng = np.random.default_rng(n_host)
    ref = rng.standard_normal((NROWS, DIM))
    sb = SplitBasis(NROWS, DIM, n_host, NumpyBackend())
    for i in range(0, NROWS, B):
        sb.put(i, ref[i : i + B].copy())
    return sb, ref


@pytest.mark.parametrize("n_host", [0, 1, 4, 6, 11])
def test_split_basis_operations_match_dense(n_host: int):
    sb, ref = _filled(n_host)
    rng = np.random.default_rng(99)
    for i, n in [(0, 4), (2, 4), (5, 3), (8, 4)]:
        np.testing.assert_array_equal(sb.get(i, n), ref[i : i + n])
    w = rng.standard_normal((B, DIM))
    for k in (3, 7, NROWS):
        np.testing.assert_allclose(sb.inner(k, w), ref[:k] @ w.T, rtol=1e-13, atol=1e-12)
        c = rng.standard_normal((B, k))
        w1 = w.copy()
        sb.subtract(w1, c, k)
        np.testing.assert_allclose(w1, w - c @ ref[:k], rtol=1e-13, atol=1e-12)
    coeffs = rng.standard_normal((7, 10))
    sb.mix(coeffs, 10, B)
    ref[:7] = coeffs @ ref[:10]
    np.testing.assert_allclose(np.array([sb.view(NROWS)[i] for i in range(NROWS)]), ref, atol=1e-12)
    np.testing.assert_allclose(sb.view(9)[2:9], ref[2:9], atol=1e-12)


def test_split_basis_rejects_bad_split():
    with pytest.raises(ValueError, match="n_host"):
        SplitBasis(5, 10, 5, NumpyBackend())


@pytest.fixture(scope="module")
def al33():
    s = build_system("33Al", "spsdpf", "fsu9", parity=-1, hw=(1, 1))
    return s, hamiltonian_tables(s.basis, s.inter)


@pytest.mark.parametrize("n_host", [8, 20])
def test_lanczos_with_split_basis_matches_device_basis(al33, n_host: int):
    s, t = al33
    op, dim, be = OnTheFlyOperator(t), s.basis.dim, NumpyBackend()
    ref = block_lanczos(op.matvec, dim, 6, be, ncv=40, tol=1e-9)
    split = block_lanczos(
        op.matvec, dim, 6, be, ncv=40, tol=1e-9, basis=lambda n: SplitBasis(n, dim, n_host, be)
    )
    assert split.converged
    np.testing.assert_allclose(split.eigenvalues, ref.eigenvalues, atol=1e-10)
    vecs = np.array([split.eigenvectors[i] for i in range(6)])
    overlap = np.abs(np.einsum("ij,ij->i", vecs, np.asarray(ref.eigenvectors)))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-6)
    assert isinstance(DeviceBasis(4, dim, be).view(2), np.ndarray)


def test_distributed_lanczos_with_split_basis(al33):
    _, t = al33
    lock = threading.Lock()

    def solve(comm: ThreadComm, n_host: int):
        op = _dist_h(t, comm, lock)
        be = DistributedBackend(NumpyBackend(), comm, op.src)

        def basis(n: int) -> SplitBasis:
            return SplitBasis(n, be.width, n_host, be.local, comm.allreduce)

        return block_lanczos(
            op, t.dst.dim, 6, be, ncv=40, tol=1e-9, basis=basis if n_host else None
        )

    dev = run_ranks(2, lambda c: solve(c, 0))
    split = run_ranks(2, lambda c: solve(c, 16))
    assert all(r.converged for r in split)
    np.testing.assert_allclose(split[0].eigenvalues, dev[0].eigenvalues, atol=1e-10)
    np.testing.assert_array_equal(split[0].eigenvalues, split[1].eigenvalues)


@pytest.mark.parametrize("criterion", ["residual", "eigenvalue"])
def test_split_basis_resume_matches_uninterrupted(criterion: str):
    """Checkpoint/resume through a SplitBasis (state views of host and device rows)."""
    from cosmo_gpu.lanczos import LanczosState

    rng = np.random.default_rng(8)
    a = rng.standard_normal((600, 600))
    H = (a + a.T) / 2
    be = NumpyBackend()

    def mv(X):
        return np.ascontiguousarray((H @ X.T).T)

    saved: list[LanczosState] = []

    def keep(st):
        if not saved:
            rows = np.array([st.basis[i] for i in range(st.k)])
            saved.append(LanczosState(rows, st.T.copy(), st.k, st.cur, st.n_matvec, st.restart))

    def split(n: int) -> SplitBasis:
        return SplitBasis(n, 600, 10, be)

    kw = {"ncv": 24, "tol": 1e-10, "criterion": criterion, "basis": split}
    full = block_lanczos(mv, 600, 4, be, checkpoint=keep, **kw)  # type: ignore[arg-type]
    again = block_lanczos(mv, 600, 4, be, resume=saved[0], **kw)  # type: ignore[arg-type]
    np.testing.assert_array_equal(again.eigenvalues, full.eigenvalues)
    assert again.n_matvec == full.n_matvec
