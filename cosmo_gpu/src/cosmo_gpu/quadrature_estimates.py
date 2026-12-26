"""Cumulative strength and its density from Gauss (Lanczos) quadratures, with no smoothing kernel.

A quadrature of a measure ``mu`` (``nodes`` theta_k, ``weights`` w_k, Ritz ``residuals``) matches
its moments to degree 2N - 1. A *sample* is one or more such quadratures whose measures add up
(a density pivot and its parts of every J, or one strength run of one channel); the estimates
are means over samples, with the spread over samples over sqrt(R) as standard error.

Per quadrature, with ``C_k`` the weight at and below node k:

* **Bounds.** By the Chebyshev-Markov-Stieltjes inequalities ``C_(k-1) <= F(theta_k - 0)`` and
  ``F(theta_k) <= C_k``, so between nodes k and k + 1 the true cumulative ``F`` lies between
  ``C_(k-1)`` and ``C_(k+1)``: the step values just below and just above the nodes around E.
  A line (below) is taken as an exact step, its weight at its energy, so it counts fully on
  its side: the lower bound includes node k's weight when it is a line, the upper bound
  leaves out node k + 1's when it is a line, and between two lines the bounds meet. This
  assumes the line's weight and energy exact, which they are only approximately: in the 20Ne
  tests a line's weight is off by up to 0.1% of it (2.4e-3 of 2.84 at a residual of 0.04 MeV),
  and the bounds by as much. Without lines they are the inequalities as stated.
* **Lines.** A node whose residual is small compared with the distance to its neighbours, or
  zero to rounding, is a converged eigenvalue (``converged``, ``CONVERGED``): ``F`` jumps
  there by its weight. Nodes equal to rounding (``ROUNDING``) are first merged into one.
* **Interpolated.** Elsewhere a node stands for strength spread around it. The curve passes
  through an anchor inside its jump, ``C_(k-1) + anchor * w_k`` (``anchor`` 0: the lower step
  value, 1: the upper, 0.5: the midpoint), and a spline joins the anchors of each run between
  lines: ``interpolant`` "linear" or "pchip" (``scipy.interpolate.make_interp_spline`` with
  k = 1, ``PchipInterpolator``) in ``space`` "L" (the cumulative) or "lnL" (its logarithm).
  Linear in L assumes a constant density between anchors, linear in ln L a locally
  exponential one, PCHIP a smooth curve of no assumed shape that stays monotone (so the
  density is never negative). The curve is flat between two lines, zero below the lowest node
  and the full weight from the highest node on. In ln L the lowest node's anchor is zero for
  ``anchor`` 0; the curve is then linear in L from it to the next anchor. It is right-
  continuous: a node within ``SNAP`` above an energy counts as at or below it.
* **Density.** The analytic derivative of the spline (in ln L, ``L d(ln L)/dE``), in units of
  L per MeV. The lines are reported apart (``lines``); the jumps from zero to the lowest
  node's anchor and from the highest node's anchor to the full weight, where those nodes have
  not converged (and ``anchor`` is not 0 or 1), are in neither.
* **Interpolant spread.** Half the range over the four interpolations (``interpolant_spread``),
  a systematic error to set beside the statistical one.

A Gaussian fold of width sigma would estimate ``mu`` convolved with the Gaussian instead, too
high by ``exp(a^2 sigma^2 / 2)`` where the density grows as ``exp(a E)``; a finite-difference
density over a window of +-h, by ``sinh(a h) / (a h)``. An interpolant in ln L is exact for
``F ~ exp(a E)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator, make_interp_spline

#: A node is converged (a line) when its residual r is at most this fraction of the distance
#: delta to the nearest other node whose interval ``theta +- residual`` does not overlap its
#: own. Some eigenvalue lies within r of theta (r is the norm of ``(H - theta) u``). If the rest
#: of the spectrum is at least delta away, the Ritz vector u is close to that eigenvector: the
#: sine of the angle between them is at most r / delta, and theta is within r^2 / delta of the
#: eigenvalue. At r <= 0.05 delta the node is taken as that level, its weight accurate to first
#: order in r / delta. The distance to the nearest node only approximates delta (an
#: unconverged neighbour can hide closer levels), so the threshold is set by measurement: for
#: 56Fe in fp (gx1a, D = 5e8, 32 pivots x 100 steps) r / delta is below 2e-3 at the two lowest
#: levels, 1e-3 to 0.7 at the levels of 2.09 and 2.54 MeV of excitation (lines in 31 and 13 of
#: the 32 pivots) and 0.19 or more at every node above 2.8 MeV. Thresholds from 0.01 to 0.1
#: move the 56Fe counts by at most 1.4 standard errors (at 2.5 MeV) and leave the largest
#: deviation from the exact counts of 20Ne and 22Na as is.
CONVERGED = 0.05

#: Ritz values closer than this share of ``max(1 MeV, largest |theta|)`` are one level to
#: rounding (ghost copies of a converged level of 20Ne differ by 4e-16 of it) and are merged
#: into one node; a residual below it is zero to rounding, and such a node is a line even
#: with no neighbour to compare with (a quadrature of one node: a one-step run).
ROUNDING = 1e-12

#: Energies are evaluated this much (MeV) above the value asked, so that a line or node within
#: rounding of a grid energy counts as at or below it whatever the sign of the rounding
#: (right-continuous to within this tolerance).
SNAP = 1e-9

#: Nodes whose weight is below this share of their quadrature's are left out: Ritz values a J
#: part draws from the rounding of other J (shares 1e-34 to 1e-28 in 20Ne), which carry no
#: strength but would move with rounding and reshape the interpolation around them. One level
#: holds a share of about 1/D.
NEGLIGIBLE = 1e-20

Interpolant = Literal["linear", "pchip"]
Space = Literal["L", "lnL"]
#: Defaults of ``cumulative`` and ``density``: PCHIP in the count itself, through the midpoints
#: of the jumps (no assumed shape; ``level_density`` interpolates ln N instead).
INTERPOLANT: Interpolant = "pchip"
SPACE: Space = "L"
ANCHOR = 0.5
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
class Peaks:
    """A quadrature as plain arrays (a ``Part``): Ritz energies, weights, residuals."""

    energies: Array
    weights: Array
    residuals: Array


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
    the rounding scale, ``ROUNDING``), or when its residual is zero to rounding. Overlapping
    ones are left out of that distance: copies of one level that a plain Lanczos recurrence
    repeats (ghosts) lie within their residuals of each other, and each is a line. A node with
    no such neighbour and a residual above rounding is not converged.
    """
    e, r = np.asarray(nodes, dtype=np.float64), np.abs(np.asarray(residuals, dtype=np.float64))
    if len(e) == 0:
        return np.zeros(0, dtype=bool)
    tol = _rounding(e)
    d = np.abs(e[:, None] - e[None, :])
    apart = d > r[:, None] + r[None, :] + tol
    dist = np.where(apart, d, np.inf).min(axis=1, initial=np.inf)
    return np.asarray(((r <= CONVERGED * dist) & np.isfinite(dist)) | (r <= tol))


def _rounding(e: Array) -> float:
    """Return the rounding scale of energies ``e`` (MeV): ``ROUNDING`` of max(1, max |e|)."""
    return ROUNDING * max(1.0, float(np.abs(e).max(initial=0.0)))


def _nodes(part: Part) -> tuple[Array, Array, Array]:
    """Return a part's nodes in increasing energy, weights and residuals.

    ``NEGLIGIBLE`` ones are left out, and nodes equal to rounding (``ROUNDING``) merged into one
    (weights summed, the weight-averaged energy, the largest residual), so that a line and an
    unconverged copy at one energy are one jump.
    """
    w = np.asarray(part.weights, dtype=np.float64)
    keep = w > NEGLIGIBLE * w.sum()
    e, r = np.asarray(part.energies, dtype=np.float64)[keep], np.abs(part.residuals)[keep]
    o = np.argsort(e, kind="stable")
    e, w, r = e[o], w[keep][o], r[o]
    if len(e) < 2:
        return e, w, r
    new = np.concatenate([[True], np.diff(e) > _rounding(e)])
    if new.all():
        return e, w, r
    group = np.cumsum(new) - 1
    n = int(group[-1]) + 1
    wg = np.bincount(group, w, n)
    eg = np.bincount(group, w * e, n) / wg
    rg = np.zeros(n)
    np.maximum.at(rg, group, r)
    return eg, wg, rg


@dataclass(frozen=True)
class _Curve:
    """One quadrature as a right-continuous curve.

    Nodes ``x`` in increasing energy with the step values ``below``/``above`` each (the
    bounds), and the anchor points ``(x, L)`` of each run between lines: a run starts at the
    lowest node or at a line (with the count above it), passes through the anchors of the
    unconverged nodes and ends at the next line (with the count below it) or at the highest
    node. Below the lowest node the count is zero, from the highest node on the full weight.
    """

    x: Array
    below: Array
    above: Array
    line: NDArray[np.bool_]
    runs: list[tuple[Array, Array]]


def _curve(part: Part, anchor: float) -> _Curve:
    x, w, r = _nodes(part)
    line = converged(x, r)
    above = np.cumsum(w)
    below = np.concatenate([[0.0], above[:-1]])  # equal to the step above the node before
    c = below + anchor * w
    runs: list[tuple[Array, Array]] = []
    xs: list[float] = []
    ys: list[float] = []
    for k in range(len(x)):
        xs.append(float(x[k]))
        if line[k]:
            ys.append(float(below[k]))
            runs.append((np.array(xs), np.array(ys)))
            xs, ys = [float(x[k])], [float(above[k])]
        else:
            ys.append(float(c[k]))
    runs.append((np.array(xs), np.array(ys)))
    return _Curve(x, below, above, line, [(rx, ry) for rx, ry in runs if len(rx) > 1])


def _evaluate(cur: _Curve, e: Array, interpolant: Interpolant, space: Space) -> tuple[Array, Array]:
    """F and dF/dE (lines excluded) at ``e`` for one quadrature."""
    f, df = np.zeros(len(e)), np.zeros(len(e))
    if len(cur.x) == 0:
        return f, df
    f[e >= cur.x[-1]] = cur.above[-1]
    for run_x, run_y in cur.runs:
        rx, ry = run_x, run_y
        if space == "lnL" and ry[0] <= 0.0:  # anchor 0 at the lowest node: linear in L to the next
            m = (e >= rx[0]) & (e < rx[1])
            slope = (ry[1] - ry[0]) / (rx[1] - rx[0])
            f[m], df[m] = ry[0] + slope * (e[m] - rx[0]), slope
            rx, ry = rx[1:], ry[1:]
        if len(rx) < 2:
            continue
        m = (e >= rx[0]) & (e < rx[-1])
        if not m.any():
            continue
        if np.all(ry == ry[0]):  # between two lines: exactly flat
            f[m] = ry[0]
            continue
        y = np.log(ry) if space == "lnL" else ry
        if interpolant == "linear":
            spline = make_interp_spline(rx, y, k=1)
        else:
            spline = PchipInterpolator(rx, y)
        v, dv = spline(e[m]), spline.derivative()(e[m])
        if space == "lnL":
            v = np.exp(v)
            dv = v * dv
        f[m], df[m] = v, dv
    return f, df


def _rows(
    samples: Sequence[Sample],
    energies: Array,
    interpolant: Interpolant,
    space: Space,
    anchor: float,
) -> tuple[Array, Array, Array, Array]:
    """Per sample (rows): F, dF/dE, lower and upper bound at ``energies``, parts summed."""
    if interpolant not in ("linear", "pchip") or space not in ("L", "lnL"):
        msg = (
            f"unknown interpolation {interpolant!r} in {space!r}: interpolant 'linear' or "
            "'pchip', space 'L' or 'lnL'"
        )
        raise ValueError(msg)
    if not 0.0 <= anchor <= 1.0:
        msg = f"anchor {anchor} is outside [0, 1]"
        raise ValueError(msg)
    e = np.asarray(energies, dtype=np.float64) + SNAP  # right-continuous within SNAP
    out = np.zeros((4, len(samples), len(e)))
    for s, parts in enumerate(samples):
        for p in parts:
            cur = _curve(p, anchor)
            if len(cur.x) == 0:
                continue
            f, df = _evaluate(cur, e, interpolant, space)
            out[0, s] += f
            out[1, s] += df
            lower, upper = _bounds(cur, e)
            out[2, s] += lower
            out[3, s] += upper
    return out[0], out[1], out[2], out[3]


def _bounds(cur: _Curve, e: Array) -> tuple[Array, Array]:
    """Lower and upper bound of one quadrature's cumulative at ``e`` (module docstring).

    With node i the last at or below e: the lower bound is the weight below node i, plus node
    i's own if it is a line; the upper bound is the weight through node i + 1, less node
    i + 1's own if it is a line. Lines are thus exact steps, and between two lines the bounds
    meet.
    """
    n = len(cur.x)
    i = np.searchsorted(cur.x, e, side="right") - 1  # last node at or below e
    ic, jc = np.maximum(i, 0), np.minimum(i + 1, n - 1)
    lower = np.where(i >= 0, np.where(cur.line[ic], cur.above[ic], cur.below[ic]), 0.0)
    nxt = i + 1 <= n - 1  # a node above e
    upper = np.where(nxt & cur.line[jc], cur.below[jc], cur.above[jc])
    return lower, upper


def _mean_error(rows: Array) -> tuple[Array, Array]:
    """Mean over samples (rows) and its standard error (zero for one sample)."""
    n = rows.shape[0]
    mean = rows.mean(axis=0)
    err = rows.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, err


def cumulative(
    samples: Sequence[Sample],
    energies: Array,
    *,
    interpolant: Interpolant = INTERPOLANT,
    space: Space = SPACE,
    anchor: float = ANCHOR,
) -> Cumulative:
    """Cumulative strength F(E) at each energy (module docstring), mean over ``samples``.

    ``interpolant`` ("linear" or "pchip") in ``space`` ("L": the count, "lnL": its logarithm)
    joins the anchors, which sit at ``anchor`` (0 to 1) of each unconverged node's jump.
    ``lower`` and ``upper`` are the means of the per-sample bounds: the mean of the true
    per-sample cumulatives lies between them, whatever the convergence.

    Raises
    ------
    ValueError
        If ``interpolant`` or ``space`` is unknown, or ``anchor`` is outside [0, 1].
    """
    f, _, lower, upper = _rows(samples, energies, interpolant, space, anchor)
    mean, err = _mean_error(f)
    return Cumulative(mean, err, lower.mean(axis=0), upper.mean(axis=0))


def density(
    samples: Sequence[Sample],
    energies: Array,
    *,
    interpolant: Interpolant = INTERPOLANT,
    space: Space = SPACE,
    anchor: float = ANCHOR,
) -> Density:
    """Return dF/dE of the interpolant, mean over ``samples`` and its standard error.

    The analytic derivative of the spline of ``cumulative`` (in lnL, ``F d(ln F)/dE``), in
    units of F per MeV. The lines (``lines``) are left out: between two of them it is zero.

    Raises
    ------
    ValueError
        As ``cumulative``.
    """
    _, df, _, _ = _rows(samples, energies, interpolant, space, anchor)
    return Density(*_mean_error(df))


def interpolant_spread(
    samples: Sequence[Sample], energies: Array, *, anchor: float = ANCHOR
) -> tuple[Array, Array]:
    """Half the range of the mean F and of the mean density over the four interpolations.

    A systematic error of the interpolation, to set beside the statistical one.
    """
    fs, ds = [], []
    for interpolant in ("linear", "pchip"):
        for space in ("L", "lnL"):
            f, df, _, _ = _rows(samples, energies, interpolant, space, anchor)
            fs.append(f.mean(axis=0))
            ds.append(df.mean(axis=0))
    return 0.5 * np.ptp(fs, axis=0), 0.5 * np.ptp(ds, axis=0)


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
