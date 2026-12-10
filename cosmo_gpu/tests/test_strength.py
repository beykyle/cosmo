from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.operators import e2, m1, tensor_operator
from cosmo_gpu.quadrature_estimates import CONVERGED
from cosmo_gpu.strength import estimate, lanczos_strength, lanczos_strengths

from .systems import build_system

TOL = 1e-10


def _ground_state_pivot(name: str, op_name: str):
    s = build_system(name)
    w, V = sla.eigh(s.H.toarray()) if s.basis.dim <= 2000 else (None, None)
    if V is None:
        from cosmo_gpu.lanczos import SolverOptions, block_lanczos

        res = block_lanczos(
            lambda X: np.ascontiguousarray((s.H @ X.T).T),
            s.basis.dim,
            1,
            NumpyBackend(),
            SolverOptions(tol=1e-12),
        )
        psi = res.eigenvectors[0]
    else:
        psi = V[:, 0]
    op = e2(s.space, 1.5, 0.5) if op_name == "E2" else m1(s.space, 1.0, 5.5857, 0.0, -3.82608)
    pivot = tensor_operator(op, 0, s.basis, s.basis) @ psi
    return s, np.ascontiguousarray(pivot[None, :])


def _matvec(H):
    return lambda X: np.ascontiguousarray((H @ X.T).T)


@pytest.mark.parametrize(("name", "op"), [("20Ne", "E2"), ("24Mg", "M1")])
@pytest.mark.parametrize("reorth", [False, True])
def test_total_strength_and_moments(name: str, op: str, reorth: bool):
    s, p = _ground_state_pivot(name, op)
    n = 12
    st = lanczos_strength(_matvec(s.H), p, n, NumpyBackend(), reorthogonalize=reorth)
    assert st.weights.sum() == pytest.approx(float((p @ p.T)[0, 0]), rel=TOL)
    # moments about the pivot's mean energy keep the powers well conditioned
    e0 = float(np.sum(st.weights * st.energies)) / st.norm2
    x = p[0].copy()
    hx = [x]
    for _ in range(2 * st.n_steps - 1):
        hx.append(s.H @ hx[-1] - e0 * hx[-1])
    for k in range(2 * st.n_steps):
        direct = float(hx[k // 2] @ hx[k - k // 2])
        lanczos = float(np.sum(st.weights * (st.energies - e0) ** k))
        assert lanczos == pytest.approx(direct, rel=1e-9, abs=1e-9 * st.norm2), k


def test_full_lanczos_reproduces_dense_distribution():
    s, p = _ground_state_pivot("20Ne", "E2")
    H = s.H.toarray()
    w, V = sla.eigh(H)
    amp2 = (V.T @ p[0]) ** 2
    st = lanczos_strength(_matvec(s.H), p, s.basis.dim, NumpyBackend(), reorthogonalize=True)
    keep = amp2 > 1e-12 * amp2.sum()
    dense_e, dense_w = w[keep], amp2[keep]
    lanc = st.weights > 1e-12 * st.weights.sum()
    np.testing.assert_allclose(st.energies[lanc], dense_e, atol=1e-8)
    np.testing.assert_allclose(st.weights[lanc], dense_w, rtol=1e-7, atol=1e-12)


def test_kept_basis_memory_is_checked_before_allocating(monkeypatch):
    """A reorthogonalized run whose kept basis cannot fit raises with the steps that would."""
    from cosmo_gpu.backend import host_free_bytes

    assert host_free_bytes() > 0
    p = np.random.default_rng(0).standard_normal((2, 1000))
    monkeypatch.setattr(NumpyBackend, "free_bytes", lambda self: 8 * 2 * 1000 * 10)
    with pytest.raises(MemoryError, match="at most 6 steps"):
        lanczos_strengths(lambda x: x, p, 50, NumpyBackend(), reorthogonalize=True)
    lanczos_strengths(lambda x: x, p, 50, NumpyBackend())  # plain recurrence: no basis kept


def test_estimate_lines_bounds_and_sum_rule_against_the_dense_distribution():
    """20Ne E2 from the ground state, 60 reorthogonalized steps.

    Every line is an eigenvalue to within its residual (with its exact strength where that is
    below 1e-6), the exact cumulative lies within the bounds, the cumulative reaches the total
    (the sum rule), and S >= 0 (PCHIP in L, the default).
    """
    s, p = _ground_state_pivot("20Ne", "E2")
    w, V = sla.eigh(s.H.toarray())
    amp2 = (V.T @ p[0]) ** 2
    st = lanczos_strength(_matvec(s.H), p, 60, NumpyBackend(), reorthogonalize=True)
    grid = np.linspace(w[0] - 1.0, w[-1] + 1.0, 3001)
    est = estimate(st, grid)
    assert len(est.lines.energy) >= 10
    lin = est.lines
    for e, x, r in zip(lin.energy, lin.weight, lin.residual, strict=True):
        assert np.min(np.abs(w - e)) <= r + 1e-10  # an eigenvalue within the residual
        if r < 1e-6:  # converged to rounding: the exact strength
            near = np.abs(w - e) < 1e-6
            assert x == pytest.approx(amp2[near].sum(), rel=1e-7, abs=1e-10 * st.norm2)
    exact = (w[None, :] <= grid[:, None]) @ amp2
    # the bounds take lines as exact steps; a line's weight is off by up to about CONVERGED^2
    # of it (1.1e-8 here, for lines with residuals of 1e-3 MeV)
    tol = 1e-9 * st.norm2 + CONVERGED**2 * float(est.lines.weight.sum())
    assert np.all(est.cumulative.lower <= exact + tol)
    assert np.all(exact <= est.cumulative.upper + tol)
    assert est.cumulative.mean[-1] == pytest.approx(st.norm2, rel=1e-12)
    assert np.all(est.density.mean >= 0.0)
    assert np.all(est.cumulative.error == 0.0)  # one run: no statistical error
    assert np.all(est.spread_cumulative >= 0.0)
    # shift and scale: Ex and reduced units
    moved = estimate(st, grid - w[0], scale=5.0, shift=w[0])
    np.testing.assert_allclose(moved.cumulative.mean, 5.0 * est.cumulative.mean, rtol=1e-12)
    np.testing.assert_allclose(moved.density.mean, 5.0 * est.density.mean, rtol=1e-9, atol=1e-12)
