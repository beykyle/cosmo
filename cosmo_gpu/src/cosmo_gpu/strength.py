"""Lanczos strength functions: ``S(E)`` of an operator acting on a state, from a pivot vector.

For a pivot ``p = O psi_0``, N plain Lanczos steps give a tridiagonal ``T`` with eigenvalues
``theta_k`` and eigenvectors ``y_k``. The weights ``|p|^2 y_(1k)^2`` reproduce the first 2N
moments ``<p|H^m|p>`` of the strength distribution exactly in exact arithmetic, and ``T`` gives
the resolvent ``<p|(z - H)^-1|p>`` as a continued fraction. Only three vectors are needed
without reorthogonalization; with it, all Lanczos vectors are kept and Ritz values do not repeat.

The pivot has good J only if ``psi_0`` has J = 0 or the pivot is projected; otherwise ``S(E)``
sums over final J and must be labelled as such.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, VectorBackend

BREAKDOWN = 1e-12


@dataclass(frozen=True)
class Strength:
    """Lanczos representation of a strength distribution."""

    alpha: NDArray[np.float64]
    beta: NDArray[np.float64]  # beta[k] couples step k and k + 1; len(beta) == len(alpha) - 1
    norm2: float  # |p|^2, the total strength
    energies: NDArray[np.float64]
    weights: NDArray[np.float64]
    residuals: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    """Ritz residual ``|H y_k - theta_k y_k| = beta_N |y_(N,k)|`` of each energy (MeV). With
    full reorthogonalization a small residual marks an eigenstate, whose weight is then its
    exact strength; without it, copies of converged states (ghosts) also appear."""

    def converged(self, tol: float) -> NDArray[np.bool_]:
        """Mask of the energies whose Ritz residual is below ``tol`` (MeV).

        Converged Ritz values with (numerically) zero weight also appear: eigenstates the
        pivot does not reach (another J), which rounding brings into the Krylov space.
        """
        return np.asarray(self.residuals < tol)

    def vector_errors(self, weight_floor: float = 1e-20) -> NDArray[np.float64]:
        """Bound on each Ritz vector's error, residual / gap to the nearest other Ritz value.

        The weight of a Ritz value with error e is off by about 2 e of itself, its energy by
        about residual^2 / gap. The gap counts only Ritz values carrying weight above
        ``weight_floor`` of ``norm2``: the others are states the pivot does not reach (another
        J), which do not couple; their own error is inf.
        """
        e = self.energies
        real = self.weights > weight_floor * max(self.norm2, 1e-300)
        out = np.full(len(e), np.inf)
        idx = np.flatnonzero(real)
        if len(idx) == 1:  # one weighted state: no gap to measure; its residual (MeV) stands in
            out[idx] = self.residuals[idx]
        elif len(idx) > 1:
            er = e[idx]
            d = np.abs(er[:, None] - er[None, :]) + np.diag(np.full(len(er), np.inf))
            out[idx] = self.residuals[idx] / d.min(axis=1)
        return out

    @property
    def n_steps(self) -> int:
        """Number of Lanczos steps taken (fewer than asked at an invariant subspace)."""
        return int(self.alpha.shape[0])

    def moment(self, m: int) -> float:
        """Return ``sum_k w_k theta_k^m``, which equals ``<p|H^m|p>`` for ``m <= 2N - 1``."""
        return float(np.sum(self.weights * self.energies**m))

    def continued_fraction(self, z: complex) -> complex:
        """``<p|(z - H)^-1|p>`` from the tridiagonal coefficients."""
        g: complex = 0.0
        for k in range(self.n_steps - 1, -1, -1):
            b2 = self.beta[k] ** 2 if k < self.n_steps - 1 else 0.0
            g = 1.0 / (z - self.alpha[k] - b2 * g)
        return self.norm2 * g

    def smoothed(
        self, grid: NDArray[np.float64], width: float, shape: str = "lorentzian"
    ) -> NDArray[np.float64]:
        """``S(E)`` broadened by a Lorentzian (half width) or Gaussian (sigma) of ``width``."""
        d = grid[:, None] - self.energies[None, :]
        if shape == "lorentzian":
            kern = width / np.pi / (d**2 + width**2)
        elif shape == "gaussian":
            kern = np.exp(-0.5 * (d / width) ** 2) / (width * np.sqrt(2 * np.pi))
        else:
            msg = f"unknown shape {shape!r}"
            raise ValueError(msg)
        return np.asarray(kern @ self.weights, dtype=np.float64)


def _strength(alpha: list[float], beta: list[float], norm2: float, last: float = 0.0) -> Strength:
    """Ritz energies and weights of one recurrence; ``last`` is its final beta (residual)."""
    al, be = np.array(alpha), np.array(beta)
    if len(al) == 0:
        return Strength(al, be, norm2, np.zeros(0), np.zeros(0))
    theta, y = sla.eigh_tridiagonal(al, be) if len(al) > 1 else (al.copy(), np.ones((1, 1)))
    return Strength(al, be, norm2, theta, norm2 * y[0, :] ** 2, abs(last) * np.abs(y[-1, :]))


def global_dim(backend: VectorBackend, rows: Array) -> int:
    """Dimension of the whole space: the layout's on ranks (``rows`` is a shard), else the rows'."""
    layout = getattr(backend, "layout", None)
    return int(layout.dim) if layout is not None else int(rows.shape[1])


WORK_BLOCKS = 4  # pivot-sized blocks the recurrence needs besides the kept basis


def _check_basis_memory(backend: VectorBackend, steps: int, k: int, width: int) -> None:
    """Raise before allocating a kept Lanczos basis that cannot fit (``width``: local columns).

    The basis takes ``steps`` blocks of ``k`` x ``width`` doubles; the recurrence needs about
    ``WORK_BLOCKS`` more. A basis that only just fits is allowed (24Mg -> 25Mg 1hw- on an 80 GB
    A100 keeps 79.8 GB).

    Raises
    ------
    MemoryError
        With the bytes needed and free, and the number of steps that would fit.
    """
    block = 8 * k * width
    need = block * steps
    free = backend.free_bytes()
    if need + WORK_BLOCKS * block > free:
        fit = max(free // max(block, 1) - WORK_BLOCKS, 0)
        msg = (
            f"the reorthogonalized strength run keeps {steps} steps x {k} pivots x {width} "
            f"amplitudes = {need / 1e9:.1f} GB, but only {free / 1e9:.1f} GB are free: "
            f"use at most {fit} steps, or the plain recurrence (reorthogonalize=False)"
        )
        raise MemoryError(msg)


def _krylov(
    matvec: Callable[[Array], Array],
    pivots: Array,
    n_steps: int,
    backend: VectorBackend,
    keep_basis: bool,
    breakdown: float,
    limits: NDArray[np.int64] | None = None,
) -> tuple[
    list[list[float]], list[list[float]], NDArray[np.float64], Array | None, NDArray[np.float64]
]:
    """Three-term Lanczos recurrences of every pivot row at once, one block matvec per step.

    Rows are independent: a row whose recurrence breaks down (``beta <= breakdown * max(1,
    |alpha|)``) is frozen at zero and stops recording. With ``keep_basis`` every row is fully
    reorthogonalized against its own earlier vectors (twice), and the basis (step-major:
    row ``r`` of step ``s`` at ``s * k + r``) is returned. ``limits`` caps the steps of each
    row. Returns per-row alphas and betas, the pivots' squared norms, the basis and each row's
    final beta (the norm of the residual it stopped with).
    """
    k = pivots.shape[0]
    dim = global_dim(backend, pivots)
    norm2 = np.diag(backend.inner(pivots, pivots)).copy()
    live = norm2 > 0.0
    scale = np.where(live, 1.0 / np.sqrt(np.where(live, norm2, 1.0)), 0.0)
    v = backend.combine(np.diag(scale), pivots)
    steps = min(n_steps, dim)
    if keep_basis:
        _check_basis_memory(backend, steps, k, int(pivots.shape[1]))
    basis = backend.zeros(steps * k, dim) if keep_basis else None
    mine = np.arange(steps * k) % k  # pivot row of each basis vector
    alpha: list[list[float]] = [[] for _ in range(k)]
    beta: list[list[float]] = [[] for _ in range(k)]
    v_prev, b_prev = None, np.zeros(k)
    last = np.zeros(k)
    for step in range(steps):
        if basis is not None:
            basis[step * k : (step + 1) * k] = v
        w = matvec(v)
        a = np.diag(backend.inner(v, w)).copy()
        backend.subtract_combine(w, np.diag(a), v)
        if v_prev is not None:
            backend.subtract_combine(w, np.diag(b_prev), v_prev)
        if basis is not None:
            past = basis[: (step + 1) * k]
            for _ in range(2):  # each row against its own vectors only
                c = backend.inner(w, past) * (mine[None, : (step + 1) * k] == np.arange(k)[:, None])
                backend.subtract_combine(w, c, past)
        b = np.sqrt(np.maximum(np.diag(backend.inner(w, w)), 0.0))
        for r in np.flatnonzero(live):
            alpha[r].append(float(a[r]))
        stop = b <= breakdown * np.maximum(1.0, np.abs(a))
        if limits is not None:
            stop |= limits <= step + 1
        ending = live & (stop | (step == steps - 1))
        last[ending] = b[ending]
        live &= ~stop if step < steps - 1 else np.zeros(k, dtype=bool)
        for r in np.flatnonzero(live):
            beta[r].append(float(b[r]))
        if not live.any():
            break
        v_prev, b_prev = v, np.where(live, b, 0.0)
        v = backend.combine(np.diag(np.where(live, 1.0 / np.where(live, b, 1.0), 0.0)), w)
    return alpha, beta, norm2, basis, last


def lanczos_strengths(
    matvec: Callable[[Array], Array],
    pivots: Array,
    n_steps: int,
    backend: VectorBackend,
    reorthogonalize: bool = False,
) -> list[Strength]:
    """Strength functions of every row of ``pivots`` (``(k, D)``) in one block of recurrences.

    Each step applies ``matvec`` once to all k rows (block throughput on the GPU kernel), but
    every row keeps its own tridiagonal, exactly as k separate runs of ``lanczos_strength``.
    """
    alpha, beta, norm2, _, last = _krylov(
        matvec, pivots, n_steps, backend, reorthogonalize, BREAKDOWN
    )
    return [_strength(alpha[r], beta[r], float(norm2[r]), last[r]) for r in range(len(alpha))]


def lanczos_strength(
    matvec: Callable[[Array], Array],
    pivot: Array,
    n_steps: int,
    backend: VectorBackend,
    reorthogonalize: bool = False,
) -> Strength:
    """Run up to ``n_steps`` plain Lanczos steps from ``pivot`` (shape ``(1, D)``).

    Stops early when the Krylov space becomes invariant
    (``beta <= BREAKDOWN * max(1, |alpha|)``).
    """
    return lanczos_strengths(matvec, pivot, n_steps, backend, reorthogonalize)[0]


J_SPLIT_BREAKDOWN = 1e-10  # J^2 Krylov spaces end at the number of J components present
J_SPLIT_DROP = 1e-20  # parts below this share of |p|^2 are rounding-level directions, not J parts
J_SPLIT_INTEGRAL = 1e-6  # tolerance on 2J of a part that carries weight


@dataclass(frozen=True)
class JSplit:
    """Pivots split into J sectors: row ``i`` is the J = ``spins[i]`` part of pivot ``owner[i]``."""

    vectors: Array
    owner: NDArray[np.int64]
    spins: NDArray[np.float64]


def split_by_j(
    pivots: Array,
    j2_matvec: Callable[[Array], Array],
    backend: VectorBackend,
    n_values: NDArray[np.int64],
    basis_j2: tuple[int, int],
) -> JSplit:
    """Split every pivot into its components of good J, which sum back to the pivot.

    The Krylov space of J^2 from a pivot is spanned by its J components, so a fully
    reorthogonalized Lanczos run on J^2 ends after as many steps as there are J values (at most
    2j + 1 for a nucleon of angular momentum j added to a state of good J). Its Ritz vectors
    are the normalized components, and ``|p| y_0`` their weights: orthogonal, so stable however
    many J values occur. ``n_values`` caps each pivot's run at the number of J values it can
    hold: past them the run would only normalize rounding (a part of tiny weight leaves a
    residual of 1e-9 instead of 1e-16) and return ghost copies of parts already found. Parts
    below ``J_SPLIT_DROP`` of ``|p|^2`` are rounding-level Krylov directions and are dropped.
    ``j2_matvec`` applies J^2 (``center_of_mass.j2_interaction``).

    The Krylov parts are accurate to about 1e-10 (22Ne: rounding in each J^2 application is
    amplified across its spectrum, up to J(J+1) = 156), so each is then filtered with
    ``prod_(J' != J) (J^2 - J'(J'+1)) / (J(J+1) - J'(J'+1))`` over every J' the basis holds
    (``basis_j2`` = (2J_min, 2J_max), with 2J_min = |2M|), lowest J' first: starting from a
    nearly pure part this removes the rest to 1e-13 (lowest first is 10 to 100 times more
    accurate than highest first; filtering over the pivot's own J values only, not all of
    the basis's, makes it worse: 1e-5).

    Raises
    ------
    ValueError
        If a part that carries weight has no integral 2J (a source state without good J), or
        the parts of a pivot do not add back to it (to ``SUM_TOL``).
    """
    limits = np.asarray(n_values, dtype=np.int64)
    alpha, beta, norm2, basis, _ = _krylov(
        j2_matvec, pivots, int(limits.max(initial=1)), backend, True, J_SPLIT_BREAKDOWN, limits
    )
    assert basis is not None
    k = len(alpha)
    rows: list[NDArray[np.float64]] = []  # coefficients over the basis, one per component
    owner: list[int] = []
    spins: list[float] = []
    for r in range(k):
        if not alpha[r]:
            continue
        al, be = np.array(alpha[r]), np.array(beta[r])
        theta, y = sla.eigh_tridiagonal(al, be) if len(al) > 1 else (al.copy(), np.ones((1, 1)))
        n = len(alpha[r])
        for c in range(n):
            if y[0, c] ** 2 < J_SPLIT_DROP:
                continue
            two_j = np.sqrt(1.0 + 4.0 * max(theta[c], 0.0)) - 1.0
            if abs(two_j - round(two_j)) > J_SPLIT_INTEGRAL:
                msg = (
                    f"pivot {r} has a part with 2J = {two_j:.8f}: is its source state J-pure, "
                    "and does n_values cover every J it holds?"
                )
                raise ValueError(msg)
            coef = np.zeros(basis.shape[0])
            coef[np.arange(n) * k + r] = np.sqrt(norm2[r]) * y[0, c] * y[:, c]
            rows.append(coef)
            owner.append(r)
            spins.append(0.5 * round(two_j))
    if not rows:
        empty = backend.zeros(0, global_dim(backend, pivots))
        return JSplit(empty, np.zeros(0, np.int64), np.zeros(0))
    vectors = backend.combine(np.array(rows), basis)
    spin = np.array(spins)
    two_j_all = range(basis_j2[0], basis_j2[1] + 1, 2)
    for two_j in sorted({round(2 * x) for x in spins}):
        sel = np.flatnonzero(np.rint(2 * spin) == two_j)
        v = vectors[sel]
        lam = _jj(two_j)
        for other in two_j_all:
            if other != two_j:
                w = j2_matvec(v)
                backend.subtract_combine(w, np.eye(len(sel)) * _jj(other), v)
                v = backend.combine(np.eye(len(sel)) / (lam - _jj(other)), w)
        vectors[sel] = v
    own = np.array(owner, dtype=np.int64)
    _check_sum(pivots, vectors, own, norm2, backend)
    return JSplit(vectors, own, spin)


SUM_TOL = 1e-6  # parts must add back to the pivot (relative): far above J impurity (~1e-8)


def _check_sum(
    pivots: Array,
    parts: Array,
    owner: NDArray[np.int64],
    norm2: NDArray[np.float64],
    backend: VectorBackend,
) -> None:
    """Raise if some pivot is not the sum of its parts (a J value missing from ``n_values``)."""
    k = pivots.shape[0]
    member = (owner[None, :] == np.arange(k)[:, None]).astype(np.float64)  # (k, parts)
    resid = backend.combine(np.eye(k), pivots)
    backend.subtract_combine(resid, member, parts)
    err = np.sqrt(np.maximum(np.diag(backend.inner(resid, resid)), 0.0))
    bad = np.flatnonzero(err > SUM_TOL * np.sqrt(np.maximum(norm2, 1e-300)))
    if len(bad):
        r = int(bad[0])
        msg = (
            f"the J parts of pivot {r} leave {err[r]:.2e} of it: a J value it holds is "
            "missing from n_values, or the basis J range (basis_j2) is too small"
        )
        raise ValueError(msg)


def _jj(two_j: int) -> float:
    """Return J(J+1) from 2J."""
    return (two_j / 2.0) * (two_j / 2.0 + 1.0)
