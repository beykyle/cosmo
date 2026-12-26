"""Lanczos strength functions: ``S(E)`` of an operator acting on a state, from a pivot vector.

For a pivot ``p = O psi_0``, N plain Lanczos steps give a tridiagonal ``T`` with eigenvalues
``theta_k`` and eigenvectors ``y_k``. The weights ``|p|^2 y_(1k)^2`` reproduce the first 2N
moments ``<p|H^m|p>`` of the strength distribution exactly in exact arithmetic. Only three
vectors are needed without reorthogonalization; with it, all Lanczos vectors are kept and Ritz
values do not repeat.

The pivot has good J only if ``psi_0`` has J = 0 or the pivot is projected; otherwise ``S(E)``
sums over final J and must be labelled as such.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
from numpy.typing import NDArray

from cosmo_gpu import quadrature_estimates as qe
from cosmo_gpu.angular import jj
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

    @property
    def n_steps(self) -> int:
        """Number of Lanczos steps taken (fewer than asked at an invariant subspace)."""
        return int(self.alpha.shape[0])


@dataclass(frozen=True)
class StrengthEstimate:
    """A strength function without folding on an energy grid (``estimate``).

    ``cumulative`` is the strength at or below each energy with its Chebyshev-Markov-Stieltjes
    bounds (``lower``, ``upper``; ``error`` is 0: one run), ``density`` S(E) per MeV without the
    converged peaks, which are ``lines`` (exact energies and strengths), and ``spread_*`` half
    the range of the interpolated values over the four interpolations (a systematic).
    """

    grid: NDArray[np.float64]
    cumulative: qe.Cumulative
    density: qe.Density
    lines: qe.Lines
    spread_cumulative: NDArray[np.float64]
    spread_density: NDArray[np.float64]


def estimate(
    st: Strength,
    grid: NDArray[np.float64],
    *,
    scale: float = 1.0,
    shift: float = 0.0,
    interpolant: qe.Interpolant = qe.INTERPOLANT,
    space: qe.Space = qe.SPACE,
    anchor: float = qe.ANCHOR,
) -> StrengthEstimate:
    """Return the lines, cumulative strength and S(E) of one strength run on ``grid``.

    Energies are ``st.energies - shift`` (``shift`` the final ground state for Ex), strengths
    ``st.weights * scale``. The run is one sample of ``quadrature_estimates`` (default: PCHIP in
    the cumulative itself, through the midpoints of the unconverged peaks' jumps; strength
    functions need not grow exponentially). The cumulative at and above the highest peak is the
    total, ``scale * norm2``: the sum rule.
    """
    peaks = qe.Peaks(st.energies - shift, st.weights * scale, st.residuals)
    sample = [[peaks]]
    g = np.asarray(grid, dtype=np.float64)
    cum = qe.cumulative(sample, g, interpolant=interpolant, space=space, anchor=anchor)
    dens = qe.density(sample, g, interpolant=interpolant, space=space, anchor=anchor)
    spread_c, spread_d = qe.interpolant_spread(sample, g, anchor=anchor)
    return StrengthEstimate(g, cum, dens, qe.lines(sample), spread_c, spread_d)


def _ritz(alpha: list[float], beta: list[float]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Eigenvalues and eigenvectors (columns) of the tridiagonal of one non-empty recurrence."""
    theta, y = sla.eigh_tridiagonal(np.array(alpha), np.array(beta))
    return theta, y


def _strength(alpha: list[float], beta: list[float], norm2: float, last: float = 0.0) -> Strength:
    """Ritz energies and weights of one recurrence; ``last`` is its final beta (residual)."""
    al, be = np.array(alpha), np.array(beta)
    if len(al) == 0:
        return Strength(al, be, norm2, np.zeros(0), np.zeros(0))
    theta, y = _ritz(alpha, beta)
    return Strength(al, be, norm2, theta, norm2 * y[0, :] ** 2, abs(last) * np.abs(y[-1, :]))


def _global_dim(backend: VectorBackend, rows: Array) -> int:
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
    dim = _global_dim(backend, pivots)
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
    breakdown: float = BREAKDOWN,
) -> list[Strength]:
    """Strength functions of every row of ``pivots`` (``(k, D)``) in one block of recurrences.

    Each step applies ``matvec`` once to all k rows (block throughput on the GPU kernel), but
    every row keeps its own tridiagonal, exactly as k separate runs of ``lanczos_strength``.
    A row stops at ``beta <= breakdown * max(1, |alpha|)`` (an invariant subspace).
    """
    alpha, beta, norm2, _, last = _krylov(
        matvec, pivots, n_steps, backend, reorthogonalize, breakdown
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
    """Pivots split into J sectors: row ``i`` is the 2J = ``j2[i]`` part of pivot ``owner[i]``."""

    vectors: Array
    owner: NDArray[np.int64]
    j2: NDArray[np.int64]


def leja_order(nodes: list[float], target: float) -> list[int]:
    """Return the indices of ``nodes`` in Leja order for a filter that keeps ``target``.

    The first node is the farthest from ``target``; each next one maximizes the product of
    its distances to ``target`` and to the nodes already taken. The partial products
    ``prod (x - x_i) / (target - x_i)`` then stay small at every node, so rounding in the
    early factors is not amplified by the later ones.
    """
    left = list(range(len(nodes)))
    seq: list[int] = []
    while left:

        def score(i: int) -> float:  # log of the product: no overflow for many nodes
            return math.log(abs(nodes[i] - target)) + sum(
                math.log(abs(nodes[i] - nodes[j])) for j in seq
            )

        best = max(left, key=score)
        seq.append(best)
        left.remove(best)
    return seq


def project_j(
    j2_matvec: Callable[[Array], Array],
    vectors: Array,
    two_j: int,
    basis_j2: tuple[int, int],
    backend: VectorBackend,
    leja: bool = False,
) -> Array:
    """Project every row of ``vectors`` on 2J = ``two_j`` (not normalized).

    Applies ``prod_(J' != J) (J^2 - J'(J'+1)) / (J(J+1) - J'(J'+1))`` over every J' the basis
    holds (``basis_j2`` = (2J_min, 2J_max)), lowest J' first: lowest first is 10 to 100 times
    more accurate than highest first. ``leja`` takes the factors in Leja order instead
    (``leja_order``), which for a wide 2J range is far more accurate still: the parts of a
    random vector of 46Ti (fp, 2J = 0..32) add back to it to 5e-10 instead of 3.5e-8.
    ``j2_matvec`` applies J^2.
    """
    n = int(vectors.shape[0])
    lam = jj(two_j)
    others = [o for o in range(basis_j2[0], basis_j2[1] + 1, 2) if o != two_j]
    if leja:
        others = [others[i] for i in leja_order([jj(o) for o in others], lam)]
    v = vectors
    for other in others:
        w = j2_matvec(v)
        backend.subtract_combine(w, np.eye(n) * jj(other), v)
        v = backend.combine(np.eye(n) / (lam - jj(other)), w)
    return v


def split_by_j(
    j2_matvec: Callable[[Array], Array],
    pivots: Array,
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
    ``project_j`` over every J' the basis holds (``basis_j2`` = (2J_min, 2J_max), with
    2J_min = |2M|), lowest J' first: starting from a nearly pure part this removes the rest to
    1e-13 (lowest first is 10 to 100 times more accurate than highest first; filtering over the
    pivot's own J values only, not all of the basis's, makes it worse: 1e-5).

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
    two_js: list[int] = []
    for r in range(k):
        if not alpha[r]:
            continue
        theta, y = _ritz(alpha[r], beta[r])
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
            two_js.append(round(two_j))
    if not rows:
        empty = backend.zeros(0, _global_dim(backend, pivots))
        return JSplit(empty, np.zeros(0, np.int64), np.zeros(0, np.int64))
    vectors = backend.combine(np.array(rows), basis)
    j2 = np.array(two_js, dtype=np.int64)
    for two_j in sorted(set(two_js)):
        sel = np.flatnonzero(j2 == two_j)
        vectors[sel] = project_j(j2_matvec, vectors[sel], two_j, basis_j2, backend)
    own = np.array(owner, dtype=np.int64)
    _check_sum(pivots, vectors, own, norm2, backend)
    return JSplit(vectors, own, j2)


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
