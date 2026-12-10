"""Cumulative strength and its density from Gauss (Lanczos) quadratures, with no smoothing kernel.

A quadrature of a measure ``mu`` (``nodes`` theta_k, ``weights`` w_k, Ritz ``residuals``) matches
its moments to degree 2N - 1. A *sample* is one or more such quadratures whose measures add up
(a density pivot and its parts of every J; later one strength run per channel); the estimates
are means over samples, with the spread over samples over sqrt(R) as standard error.

Per quadrature, with ``C_k`` the weight at and below node k:

* **Bounds.** By the Chebyshev-Markov-Stieltjes inequalities ``C_(k-1) <= F(theta_k - 0)`` and
  ``F(theta_k) <= C_k``, so between nodes k and k + 1 the true cumulative ``F`` lies between
  ``C_(k-1)`` and ``C_(k+1)``: the step values just below and just above the nodes around E.
* **Lines.** A node whose residual (the standard deviation of its Ritz vector's energy) is
  small compared with the distance to its neighbours is a converged eigenvalue
  (``converged``): ``F`` jumps there by its weight.
* **Interpolated.** Elsewhere a node stands for strength spread around it; ``F`` passes through
  the midpoint of its jump (``C_k - w_k / 2``) and is interpolated linearly in log F between
  nodes (flat between two lines). It is zero below the lowest node and the full weight above
  the highest.
* **Density.** The analytic derivative of the interpolant, ``F ln(F_b / F_a) / (theta_b -
  theta_a)`` on each interval. The lines are reported apart (``lines``); the jumps from zero
  to half the lowest node's weight and from the highest node's midpoint to the full weight,
  where those nodes have not converged, are in neither.

A Gaussian fold of width sigma would estimate ``mu`` convolved with the Gaussian instead, too
high by ``exp(a^2 sigma^2 / 2)`` where the density grows as ``exp(a E)``; a finite-difference
density over a window of +-h, by ``sinh(a h) / (a h)``. The log-linear interpolant is exact
for ``F ~ exp(a E)``, so it has neither bias there.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

#: A node is converged (a line) when its residual is at most this fraction of the distance to
#: the nearest other node whose interval ``theta +- residual`` does not overlap its own. The
#: residual is the standard deviation of the Ritz vector's energy distribution, so by
#: Chebyshev's inequality at most ``(2 CONVERGED)^2 = 1%`` of the node's strength lies farther
#: than halfway to that neighbour. For 56Fe in fp (gx1a, D = 5e8, 32 pivots x 100 steps) the
#: ratio is below 2e-3 at the two lowest levels, 1e-3 to 0.7 at the levels of 2.09 and 2.54 MeV
#: of excitation (lines in 31 and 13 of the 32 pivots) and 0.19 or more at every node above
#: 2.8 MeV. Thresholds from 0.01 to 0.1 move the 56Fe counts by at most 1.4 standard errors
#: (at 2.5 MeV) and leave the largest deviation from the exact counts of 20Ne and 22Na as is.
CONVERGED = 0.05

#: Ritz values closer than this share of the largest ``|theta|`` are one level to rounding
#: (ghost copies of a converged level of 20Ne differ by 4e-16 of it).
ROUNDING = 1e-12

#: Nodes whose weight is below this share of their quadrature's are left out: Ritz values a J
#: part draws from the rounding of other J (shares 1e-34 to 1e-28 in 20Ne), which carry no
#: strength but would move with rounding and reshape the interpolation around them. One level
#: holds a share of about 1/D.
NEGLIGIBLE = 1e-20

Interpolant = Literal["log-linear"]
Array = NDArray[np.float64]


class Part(Protocol):
    """One quadrature: Ritz ``energies``, ``weights`` and ``residuals`` (``Quadrature``)."""

    @property
    def energies(self) -> Array:
        """Ritz values (nodes)."""

    @property
    def weights(self) -> Array:
        """Quadrature weights."""

    @property
    def residuals(self) -> Array:
        """Ritz residuals ``|(H - theta) u|``."""


Sample = Sequence[Part]


@dataclass(frozen=True)
class Cumulative:
    """Cumulative strength F(E): mean over samples, standard error, mean bounds.

    ``lower`` and ``upper`` are the means of the per-sample Chebyshev-Markov-Stieltjes bounds.
    """

    mean: Array
    error: Array
    lower: Array
    upper: Array


@dataclass(frozen=True)
class Density:
    """Mean over samples of dF/dE without the lines, and its standard error."""

    mean: Array
    error: Array


@dataclass(frozen=True)
class Lines:
    """The converged nodes of every sample: its index, energy, weight and residual."""

    sample: NDArray[np.int64]
    energy: Array
    weight: Array
    residual: Array


def converged(nodes: Array, residuals: Array) -> NDArray[np.bool_]:
    """Return which nodes are converged eigenvalues (lines), in the order given.

    A node is converged when its residual is at most ``CONVERGED`` times the distance to the
    nearest other node whose interval ``theta +- residual`` does not overlap its own (widened by
    ``ROUNDING`` of the largest ``|theta|``). Overlapping ones are left out of that distance:
    copies of one level that a plain Lanczos recurrence repeats (ghosts) lie within their
    residuals, or rounding, of each other, and each is a line. A node with no such neighbour (a
    lone one, or all overlapping) is not converged.
    """
    e, r = np.asarray(nodes, dtype=np.float64), np.abs(np.asarray(residuals, dtype=np.float64))
    if len(e) == 0:
        return np.zeros(0, dtype=bool)
    d = np.abs(e[:, None] - e[None, :])
    apart = d > r[:, None] + r[None, :] + ROUNDING * float(np.abs(e).max())
    dist = np.where(apart, d, np.inf).min(axis=1, initial=np.inf)
    return np.asarray((r <= CONVERGED * dist) & np.isfinite(dist))


@dataclass(frozen=True)
class _Anchors:
    """One quadrature as a right-continuous curve.

    Nodes ``x`` in increasing energy, the interpolated count just below (``left``) and just
    above (``right``) each, the step values ``below``/``above`` for the bounds, and which nodes
    are lines.
    """

    x: Array
    left: Array
    right: Array
    below: Array
    above: Array
    line: NDArray[np.bool_]


def _nodes(part: Part) -> tuple[Array, Array, Array]:
    """Return a part's nodes in increasing energy, weights, residuals (``NEGLIGIBLE`` ones out)."""
    w = np.asarray(part.weights, dtype=np.float64)
    keep = w > NEGLIGIBLE * w.sum()
    e, r = np.asarray(part.energies)[keep], np.asarray(part.residuals)[keep]
    o = np.argsort(e, kind="stable")
    return e[o], w[keep][o], r[o]


def _anchors(part: Part) -> _Anchors:
    x, w, r = _nodes(part)
    line = converged(x, r)
    above = np.cumsum(w)
    below = np.concatenate([[0.0], above[:-1]])  # equal to the step above the node before
    mid = below + 0.5 * w
    left = np.where(line, below, mid)
    right = np.where(line, above, mid)
    if len(x):
        left[0], right[-1] = below[0], above[-1]  # zero below the lowest node, all above
    return _Anchors(x, left, right, below, above, line)


def _log_linear(a: _Anchors, e: Array) -> tuple[Array, Array]:
    """F and dF/dE (lines excluded) at ``e``: linear in log F between neighbouring nodes."""
    f, df = np.zeros(len(e)), np.zeros(len(e))
    n = len(a.x)
    if n == 0:
        return f, df
    i = np.searchsorted(a.x, e, side="right") - 1  # last node at or below e
    f[i == n - 1] = a.right[-1]
    inner = (i >= 0) & (i < n - 1)
    k = i[inner]
    lo, hi, dx = a.right[k], a.left[k + 1], a.x[k + 1] - a.x[k]
    t = (e[inner] - a.x[k]) / dx
    pos = (lo > 0.0) & (hi > 0.0)
    ratio = np.log(np.where(pos, hi, 1.0) / np.where(pos, lo, 1.0))
    val = np.where(pos, np.where(pos, lo, 1.0) * np.exp(t * ratio), lo + t * (hi - lo))
    flat = hi == lo  # between two lines: exactly flat, no rounding from exp(0 * t)
    f[inner] = np.where(flat, lo, val)
    df[inner] = np.where(flat, 0.0, np.where(pos, val * ratio, hi - lo) / dx)
    return f, df


_INTERPOLANTS: dict[str, Callable[[_Anchors, Array], tuple[Array, Array]]] = {
    "log-linear": _log_linear
}


def _rows(
    samples: Sequence[Sample], energies: Array, interpolant: Interpolant
) -> tuple[Array, Array, Array, Array]:
    """Per sample (rows): F, dF/dE, lower and upper bound at ``energies``, parts summed."""
    if interpolant not in _INTERPOLANTS:
        msg = f"unknown interpolant {interpolant!r}: one of {sorted(_INTERPOLANTS)}"
        raise ValueError(msg)
    curve = _INTERPOLANTS[interpolant]
    e = np.asarray(energies, dtype=np.float64)
    out = np.zeros((4, len(samples), len(e)))
    for s, parts in enumerate(samples):
        for p in parts:
            a = _anchors(p)
            if len(a.x) == 0:
                continue
            f, df = curve(a, e)
            out[0, s] += f
            out[1, s] += df
            i = np.searchsorted(a.x, e, side="right") - 1
            out[2, s] += np.where(i >= 0, a.below[np.maximum(i, 0)], 0.0)
            out[3, s] += a.above[np.minimum(i + 1, len(a.x) - 1)]  # first node above e
    return out[0], out[1], out[2], out[3]


def _mean_error(rows: Array) -> tuple[Array, Array]:
    """Mean over samples (rows) and its standard error (zero for one sample)."""
    n = rows.shape[0]
    mean = rows.mean(axis=0)
    err = rows.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, err


def cumulative(
    samples: Sequence[Sample], energies: Array, interpolant: Interpolant = "log-linear"
) -> Cumulative:
    """Cumulative strength F(E) at each energy (module docstring), mean over ``samples``.

    ``lower`` and ``upper`` are the means of the per-sample bounds: the mean of the true
    per-sample cumulatives lies between them, whatever the convergence.
    """
    f, _, lower, upper = _rows(samples, energies, interpolant)
    mean, err = _mean_error(f)
    return Cumulative(mean, err, lower.mean(axis=0), upper.mean(axis=0))


def density(
    samples: Sequence[Sample], energies: Array, interpolant: Interpolant = "log-linear"
) -> Density:
    """Return dF/dE of the interpolant, mean over ``samples`` and its standard error.

    The lines (``lines``) are left out: between two of them the density is zero.
    """
    _, df, _, _ = _rows(samples, energies, interpolant)
    return Density(*_mean_error(df))


def lines(samples: Sequence[Sample]) -> Lines:
    """Every converged node of every sample (``converged``), sample by sample, in energy."""
    idx, e, w, r = [], [], [], []
    for s, parts in enumerate(samples):
        for p in parts:
            x, wx, rx = _nodes(p)
            ok = converged(x, rx)
            idx.append(np.full(int(ok.sum()), s, dtype=np.int64))
            e.append(x[ok])
            w.append(wx[ok])
            r.append(rx[ok])
    cat = np.concatenate
    empty = np.zeros(0)
    return Lines(
        cat([np.zeros(0, np.int64), *idx]), cat([empty, *e]), cat([empty, *w]), cat([empty, *r])
    )
