"""Level densities by stochastic Lanczos quadrature (``cosmo-gpu density``).

For a random vector ``r`` with independent entries of mean 0 and variance 1,
``E[<r|f(H)|r>] = tr f(H)``. Lanczos from ``r`` gives Ritz energies ``theta_k`` and weights
``w_k = |r|^2 y_(1k)^2`` that reproduce ``<r|H^m|r>`` for ``m < 2N`` after N steps, so the
average over R pivots of ``sum_k w_k delta(E - theta_k)`` estimates the level density
``rho(E) = sum_n delta(E - E_n)`` of the basis. Rademacher pivots (entries +-1) have
``|r|^2 = D`` exactly, so every pivot's weights sum to D; their spread, which sets the
statistical error, is smallest among such vectors.

Each pivot is drawn from one Philox stream at its position in the basis as built
(``distributed.global_random``), so the pivots, and therefore the quadrature, do not depend
on the rank count or the block size. With J resolution each pivot is first split by
``strength.project_j`` into its parts of every 2J the basis holds: the parts add up to the
pivot (the projectors are the Lagrange polynomials of J^2 at every J(J+1) present, which
sum to one), and each part's quadrature, whose weights sum to its share of ``|r|^2``,
estimates the density of levels of that J.

A basis at 2M holds each level of J >= |M| once: at the lowest M (0 or 1/2) every level.
The command writes the raw quadrature; ``cumulative`` and ``smooth`` fold it (tests, docs).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import special

from cosmo_gpu.backend import Array, VectorBackend
from cosmo_gpu.basis import MBasis
from cosmo_gpu.distributed import global_random
from cosmo_gpu.one_nucleon import _max_two_m
from cosmo_gpu.strength import WORK_BLOCKS, lanczos_strengths, project_j

#: A J part whose squared norm is below this share of ``|r|^2 = D`` is an empty J sector
#: (rounding left by the projection: a relative norm of 1e-9 or less, a share of 1e-18), not
#: a set of levels: it gets no quadrature. One level holds a share of about 1/D.
EMPTY_PART = 1e-14
#: The J parts of a pivot must add back to it to this relative RMS. Projected in Leja order
#: they do to 2e-12 (22Na, 2J = 0..22), 2e-11 (28Si, 0..28), 5e-10 (46Ti, 0..32) and 7e-10
#: (47V, 1..37); lowest J' first, to 3.5e-8 and 2.4e-7 in fp. A J left out of the range
#: leaves its share, about sqrt(levels / D) >= 1e-5 for D up to 1e10: far above this.
J_SUM_TOL = 1e-6
#: A J part's recurrence stops at ``beta <= J_PART_BREAKDOWN * max(1, |alpha|)``. A part is
#: J-pure only to rounding (``|J^2 p - J(J+1) p| / |p|`` about 1e-10 to 1e-8 in sd and up to
#: 6e-7 for the smallest parts in fp, in Leja order), so once its J's levels are exhausted the
#: next Lanczos vector is that rounding, and a run that went on would draw Ritz values of
#: other J from it (where it stops would then depend on rounding: CPU, GPU, rank count).
J_PART_BREAKDOWN = 1e-6


@dataclass(frozen=True)
class Quadrature:
    """Lanczos quadrature of one pivot (or of its 2J = ``two_j`` part; None: every J)."""

    pivot: int
    two_j: int | None
    energies: NDArray[np.float64]
    weights: NDArray[np.float64]
    residuals: NDArray[np.float64]


def _segments(dim: int, backend: VectorBackend) -> list[tuple[int, int]]:
    """Positions in the built basis of this rank's amplitudes (one device: all of them)."""
    segments = getattr(backend, "segments", None)
    return [(0, dim)] if segments is None else list(segments)


def basis_j2_range(basis: MBasis) -> tuple[int, int]:
    """2J of the levels a basis can hold: from |2M| to its largest 2M (``j_projection``)."""
    return abs(basis.m2), _max_two_m(basis)


def rademacher_pivots(first: int, n: int, dim: int, seed: int, backend: VectorBackend) -> Array:
    """Pivots ``first .. first + n - 1``: signs (+-1, zero taken as +1) of ``global_random``.

    Pivot ``p`` is row ``p`` of one ``(R, dim)`` Philox block, read at the built-basis
    positions of this rank's amplitudes (``DistributedBackend.segments``), so it is the same
    vector for any rank count, block size and device.
    """
    segs = _segments(dim, backend)
    rows = np.empty((n, sum(c for _, c in segs)))
    for i in range(n):
        p = first + i
        parts = [global_random(1, dim, p * dim + a, c, seed)[0] for a, c in segs]
        rows[i] = np.concatenate([np.empty(0), *parts])
    return backend.from_host(np.where(rows >= 0.0, 1.0, -1.0))


def stochastic_quadrature(
    matvec: Callable[[Array], Array],
    dim: int,
    *,
    n_pivots: int,
    n_steps: int,
    backend: VectorBackend,
    block: int = 8,
    seed: int = 0,
    reorthogonalize: bool = False,
    j_projection: tuple[Callable[[Array], Array], tuple[int, int]] | None = None,
) -> list[Quadrature]:
    """Lanczos quadratures of ``n_pivots`` Rademacher pivots, ``block`` of them per recurrence.

    ``n_steps`` is capped at ``dim``; a recurrence that reaches an invariant subspace stops
    early (``strength.lanczos_strengths``). Without ``reorthogonalize`` the three-term
    recurrence loses orthogonality and repeats converged Ritz values (ghosts), but the
    copies share the state's weight, so the quadrature keeps its moments.

    ``j_projection = (j2_matvec, (2J_min, 2J_max))`` splits each pivot into its parts of every
    2J from 2J_min to 2J_max (``strength.project_j`` in Leja order; 2J_min = |2M|, 2J_max at
    least the basis's largest 2M) and returns one quadrature per pivot and nonempty part,
    sorted by pivot then 2J.

    Raises
    ------
    ValueError
        If the J parts of a pivot do not add back to it (to ``J_SUM_TOL``): rounding in the
        projection (Leja-ordered, ``strength.project_j``), the 2J range misses a J the basis
        holds, or ``j2_matvec`` is not J^2.
    """
    out: list[Quadrature] = []
    for b0 in range(0, n_pivots, block):
        k = min(block, n_pivots - b0)
        pivots = rademacher_pivots(b0, k, dim, seed, backend)
        if j_projection is None:
            runs = lanczos_strengths(matvec, pivots, n_steps, backend, reorthogonalize)
            out += [
                Quadrature(b0 + i, None, s.energies, s.weights, s.residuals)
                for i, s in enumerate(runs)
            ]
            continue
        j2_matvec, (j2_min, j2_max) = j_projection
        total = backend.zeros(k, dim)
        for two_j in range(j2_min, j2_max + 1, 2):
            part = project_j(j2_matvec, pivots, two_j, (j2_min, j2_max), backend, leja=True)
            backend.subtract_combine(total, -np.eye(k), part)
            norm2 = np.diag(backend.inner(part, part))
            keep = np.flatnonzero(norm2 > EMPTY_PART * dim)
            if not len(keep):
                continue
            # every row runs (an empty one's result is dropped): selecting rows would copy
            # the block while ``part`` is alive, one block more than ``density_blocks``
            runs = lanczos_strengths(
                matvec, part, n_steps, backend, reorthogonalize, J_PART_BREAKDOWN
            )
            out += [
                Quadrature(b0 + int(i), two_j, runs[i].energies, runs[i].weights, runs[i].residuals)
                for i in keep
            ]
            del part
        backend.subtract_combine(total, np.eye(k), pivots)  # total - pivots
        err = np.sqrt(np.maximum(np.diag(backend.inner(total, total)), 0.0) / dim)
        if np.any(err > J_SUM_TOL):
            p = b0 + int(np.argmax(err))
            msg = (
                f"the J parts of pivot {p} miss it by {float(err.max()):.2e} (relative RMS, "
                f"tolerance {J_SUM_TOL:g}): rounding in the projection over the 2J range "
                f"{j2_min}..{j2_max}, or a J of the basis outside that range"
            )
            raise ValueError(msg)
    out.sort(key=lambda q: (q.pivot, -1 if q.two_j is None else q.two_j))
    return out


def density_blocks(by_j: bool) -> int:
    """Pivot-sized blocks a density run keeps besides a reorthogonalized basis.

    The recurrence's ``strength.WORK_BLOCKS``, the pivots, and with J resolution the sum of the
    parts and the part being run.
    """
    return WORK_BLOCKS + 1 + (2 if by_j else 0)


def _by_pivot(quads: Sequence[Quadrature], n_pivots: int) -> list[list[Quadrature]]:
    """Quadratures of pivots 0 .. ``n_pivots`` - 1 grouped by pivot.

    A pivot without any (a J part that is empty) counts with zero weight, so ``n_pivots``
    must be the run's R (``density_meta.json``: ``pivots``), not inferred from the rows.

    Raises
    ------
    ValueError
        If a quadrature's pivot is not below ``n_pivots``.
    """
    if any(not 0 <= q.pivot < n_pivots for q in quads):
        msg = f"a quadrature's pivot is outside 0..{n_pivots - 1}: is n_pivots the run's R?"
        raise ValueError(msg)
    groups: list[list[Quadrature]] = [[] for _ in range(n_pivots)]
    for q in quads:
        groups[q.pivot].append(q)
    return groups


def _mean_error(per_pivot: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean over pivots (rows) and its standard error (zero for one pivot)."""
    n = per_pivot.shape[0]
    mean = per_pivot.mean(axis=0)
    err = per_pivot.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, err


def cumulative(
    quads: Sequence[Quadrature],
    energies: NDArray[np.float64],
    width: float = 0.0,
    *,
    n_pivots: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimated number of levels below each energy, and its standard error.

    ``N(E) = (1/R) sum_r sum_k w_rk Phi((E - theta_rk) / width)`` with the normal CDF
    ``Phi`` (``width`` 0: a step, counting theta_rk <= E) over the run's ``n_pivots`` = R; the
    parts of one pivot are summed (pass the quadratures of one 2J for ``N_J``: a pivot with no
    part in that J counts as zero), and the error is the spread over pivots
    over sqrt(R). The step is exact only where the Ritz values are converged states: in the
    dense part of the spectrum one quadrature node stands for about D/N levels, and its
    position biases the step's count by up to that much for every pivot alike. A ``width``
    above the Ritz spacing (spectral width / N) removes that bias.
    """
    e = np.asarray(energies, dtype=np.float64)
    rows = []
    for qs in _by_pivot(quads, n_pivots):
        n = np.zeros(len(e))
        for q in qs:
            if width > 0.0:
                x = (e[:, None] - q.energies[None, :]) / (width * np.sqrt(2.0))
                n += 0.5 * (1.0 + special.erf(x)) @ q.weights
            else:
                order = np.argsort(q.energies)
                cum = np.concatenate([[0.0], np.cumsum(q.weights[order])])
                n += cum[np.searchsorted(q.energies[order], e, side="right")]
        rows.append(n)
    return _mean_error(np.array(rows))


def smooth(
    quads: Sequence[Quadrature], energies: NDArray[np.float64], width: float, *, n_pivots: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gaussian-folded density (levels per MeV) at each energy, and its standard error.

    ``rho(E) = (1/R) sum_r sum_k w_rk G(E - theta_rk)`` with a normalized Gaussian of standard
    deviation ``width`` (MeV), which should exceed the Ritz spacing (spectral width / N), over
    the run's ``n_pivots`` = R (as ``cumulative``).
    """
    e = np.asarray(energies, dtype=np.float64)
    norm = 1.0 / (width * np.sqrt(2.0 * np.pi))
    rows = []
    for qs in _by_pivot(quads, n_pivots):
        rho = np.zeros(len(e))
        for q in qs:
            x = (e[:, None] - q.energies[None, :]) / width
            rho += norm * np.exp(-0.5 * x**2) @ q.weights
        rows.append(rho)
    return _mean_error(np.array(rows))


#: Files ``cosmo-gpu density`` writes in ``--out``.
CSV_NAME = "density_quadrature.csv"
META_NAME = "density_meta.json"
CSV_COLUMNS = ("pivot", "two_j", "k", "energy", "weight", "residual")


def quadrature_rows(quads: Sequence[Quadrature]) -> str:
    """Return the CSV text: a header, one row per Ritz energy (``two_j`` -1: every J).

    Energies (MeV), weights and residuals are written to full double precision.
    """
    lines = [",".join(CSV_COLUMNS)]
    for q in quads:
        j2 = -1 if q.two_j is None else q.two_j
        for k, (e, w, r) in enumerate(zip(q.energies, q.weights, q.residuals, strict=True)):
            lines.append(f"{q.pivot},{j2},{k},{float(e)!r},{float(w)!r},{float(r)!r}")
    return "\n".join(lines) + "\n"
