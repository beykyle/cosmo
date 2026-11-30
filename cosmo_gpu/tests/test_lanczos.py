from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.lanczos import SolverOptions, block_lanczos


def _random_symmetric(n, density, seed):
    A = sp.random(n, n, density=density, random_state=seed, format="csr")
    return (A + A.T) * 0.5 + sp.diags(np.linspace(-5, 5, n))


@pytest.mark.parametrize(("block", "nev"), [(1, 4), (4, 6), (3, 10)])
def test_matches_eigsh(block, nev):
    H = _random_symmetric(2000, 0.002, 7)
    res = block_lanczos(
        lambda X: (H @ X.T).T,
        H.shape[0],
        nev,
        NumpyBackend(),
        SolverOptions(block=block, tol=1e-11),
    )
    assert res.converged
    ref = np.sort(spla.eigsh(H, k=nev, which="SA", tol=1e-13)[0])
    np.testing.assert_allclose(res.eigenvalues, ref, atol=1e-10)
    Y = res.eigenvectors
    true_res = np.linalg.norm((H @ Y.T).T - res.eigenvalues[:, None] * Y, axis=1)
    assert np.all(true_res < 1e-9)
    np.testing.assert_allclose(Y @ Y.T, np.eye(nev), atol=1e-10)


def test_degenerate_spectrum():
    d = np.repeat(np.arange(300.0), 3)  # every eigenvalue triply degenerate
    H = sp.diags(d) + sp.random(900, 900, density=0.0, random_state=1)
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.standard_normal((900, 900)))
    Hd = Q @ H.toarray() @ Q.T
    res = block_lanczos(
        lambda X: (Hd @ X.T).T, 900, 6, NumpyBackend(), SolverOptions(block=4, tol=1e-10)
    )
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, [0, 0, 0, 1, 1, 1], atol=1e-9)


def test_too_small_raises():
    # nev = 4, b = 4 needs ncv >= 12 and dim > ncv + b
    with pytest.raises(ValueError, match="dense"):
        block_lanczos(lambda X: X, 14, 4, NumpyBackend())


def test_default_ncv_is_capped_by_dimension():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((20, 20))
    A = A + A.T
    res = block_lanczos(lambda X: X @ A, 20, 4, NumpyBackend())
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(A)[:4], atol=1e-8)


@pytest.mark.parametrize("block", [1, 4])
def test_eigenvalue_change_criterion(block):
    """KSHELL's test (Ritz values settle) stops earlier than the residual test, same levels."""
    H = _random_symmetric(3000, 0.004, 21)

    def mv(X):
        return np.ascontiguousarray((H @ X.T).T)

    opts = SolverOptions(block=block, ncv=40, n_keep=12, tol=1e-10)
    by_res = block_lanczos(mv, 3000, 6, NumpyBackend(), opts)
    by_eig = block_lanczos(mv, 3000, 6, NumpyBackend(), replace(opts, criterion="eigenvalue"))
    assert by_eig.converged
    np.testing.assert_allclose(by_eig.eigenvalues, by_res.eigenvalues, atol=1e-8)
    assert by_eig.n_matvec <= by_res.n_matvec
    with pytest.raises(ValueError, match="criterion"):
        block_lanczos(mv, 3000, 6, NumpyBackend(), SolverOptions(criterion="other"))


def _rand_sym(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    return (a + a.T) / 2


def _true_residuals(H, res):
    Y = np.asarray(res.eigenvectors)
    HY = (H @ Y.T).T
    return np.linalg.norm(HY - res.eigenvalues[:, None] * Y, axis=1)


@pytest.mark.parametrize("eps", [1e-8, 1e-7, 3e-7])
def test_near_eigenvector_start_reports_honest_residuals(eps):
    """A start row that is nearly an eigenvector gives a block with a tiny Gram eigenvalue;
    its small but real direction must be kept, or residuals are undercounted (review fix)."""
    H = _rand_sym(1500, 3)
    w, v = np.linalg.eigh(H)
    rng = np.random.default_rng(4)
    start = rng.standard_normal((4, 1500))
    start[0] = v[:, 0] + eps * rng.standard_normal(1500)

    def mv(X):
        return np.ascontiguousarray((H @ X.T).T)

    res = block_lanczos(mv, 1500, 4, NumpyBackend(), SolverOptions(tol=1e-10, ncv=24), start=start)
    assert res.converged
    tol = 1e-10 * np.maximum(1.0, np.abs(res.eigenvalues))
    assert np.all(_true_residuals(H, res) <= 10 * tol)
    np.testing.assert_allclose(res.eigenvalues, w[:4], atol=1e-8)


def test_repeated_start_vectors_still_converge():
    """Identical start rows (true rank loss) get random replacements and converge correctly."""
    H = _rand_sym(800, 5)
    start = np.tile(np.random.default_rng(6).standard_normal(800), (4, 1))

    def mv(X):
        return np.ascontiguousarray((H @ X.T).T)

    res = block_lanczos(mv, 800, 4, NumpyBackend(), SolverOptions(tol=1e-10, ncv=24), start=start)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(H)[:4], atol=1e-8)
    assert np.all(_true_residuals(H, res) <= 1e-8)


def test_resume_past_max_restarts_raises():
    from cosmo_gpu.lanczos import LanczosState

    H = _rand_sym(300, 7)
    saved: list[LanczosState] = []

    def mv(X):
        return np.ascontiguousarray((H @ X.T).T)

    def keep(st):
        if not saved:
            saved.append(
                LanczosState(st.basis.copy(), st.T.copy(), st.k, st.cur, st.n_matvec, st.restart)
            )

    block_lanczos(mv, 300, 4, NumpyBackend(), SolverOptions(tol=1e-12, ncv=16), checkpoint=keep)
    with pytest.raises(ValueError, match="max_restarts"):
        block_lanczos(
            mv,
            300,
            4,
            NumpyBackend(),
            SolverOptions(ncv=16, max_restarts=saved[0].restart),
            resume=saved[0],
        )


@pytest.mark.parametrize(
    ("levels", "copies", "nev", "opts"),
    [
        ((-2.0, 0.0, 1.0), (5, 300, 295), 8, SolverOptions(block=4, ncv=16)),
        ((-2.0, 0.0, 1.0), (5, 300, 295), 8, SolverOptions(block=2, ncv=12)),
        ((-1.0, 0.3, 1.2), (7, 7, 7), 8, SolverOptions(block=2, max_restarts=3)),
        ((-1.0, 0.3, 1.2), (12, 12, 13), 10, SolverOptions(block=8, ncv=28)),
        ((-0.4, 1.3, 1.9), (21, 21, 21), 3, SolverOptions(block=3, ncv=50, criterion="eigenvalue")),
    ],
    ids=["b4_ncv16", "b2_ncv12", "dim21", "b8_dim37", "eigenvalue"],
)
def test_breakdown_lets_missing_copies_in(levels, copies, nev, opts):
    """``H`` with three distinct levels: the Krylov space of ``b`` start vectors is invariant
    after three blocks, so the new block is pure rounding. Normalizing it kept the space
    closed and the run converged with only ``b`` copies of the lowest level (review of
    Nov 29, 2026); random replacements let the other copies in."""
    d = np.repeat(levels, copies)
    n = d.size
    Q = np.linalg.qr(np.random.default_rng(1).standard_normal((n, n)))[0]
    H = (Q * d) @ Q.T

    def mv(X):
        return np.ascontiguousarray(X @ H)

    res = block_lanczos(mv, n, nev, NumpyBackend(), opts)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, np.sort(d)[:nev], atol=1e-8)
    assert np.all(_true_residuals(H, res) <= 1e-8)


def _two_sectors(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``H`` with two decoupled, interleaved sectors (like two J) and a start block of
    exact eigenvectors of the upper sector, whose ground state lies above the other's."""
    rng = np.random.default_rng(seed)
    m = n // 2

    def sector(lo):
        a = rng.standard_normal((m, m)) * 0.3
        return (a + a.T) / 2 + np.diag(np.linspace(lo, 40, m))

    ha, hb = sector(0.0), sector(-0.5)
    perm = rng.permutation(n)
    H = np.zeros((n, n))
    H[np.ix_(perm[:m], perm[:m])] = ha
    H[np.ix_(perm[m:], perm[m:])] = hb
    start = np.zeros((4, n))
    start[:, perm[:m]] = np.linalg.eigh(ha)[1][:, :4].T
    return H, start


@pytest.mark.parametrize(
    "opts",
    [SolverOptions(criterion="eigenvalue"), SolverOptions(tol=1e-4)],
    ids=["eigenvalue", "residual_1e-4"],
)
def test_sector_pure_warm_start_finds_the_other_sector(opts):
    """A start block inside one conserved sector reaches the other only through the random
    admixture; with 1e-6 of it the run converged on the start sector's levels, every one
    wrong (review of Nov 29, 2026)."""
    H, start = _two_sectors(3000, 3)

    def mv(X):
        return np.ascontiguousarray(X @ H)

    res = block_lanczos(mv, 3000, 4, NumpyBackend(), opts, start=start)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(H)[:4], atol=1e-3)


@pytest.mark.parametrize("block", [2, 8])
def test_resume_with_another_block_size_raises(block):
    """A state saved with b = 4 resumed with another block size was accepted and the run
    went on with a mangled basis (review of Nov 29, 2026)."""
    from cosmo_gpu.lanczos import LanczosState

    H = _rand_sym(800, 3)
    saved: list[LanczosState] = []

    def mv(X):
        return np.ascontiguousarray(X @ H)

    def keep(st):
        saved.append(
            LanczosState(st.basis.copy(), st.T.copy(), st.k, st.cur, st.n_matvec, st.restart)
        )

    block_lanczos(mv, 800, 4, NumpyBackend(), SolverOptions(ncv=30), checkpoint=keep)
    with pytest.raises(ValueError, match="block size 4"):
        block_lanczos(
            mv, 800, 4, NumpyBackend(), SolverOptions(block=block, ncv=40), resume=saved[-1]
        )
