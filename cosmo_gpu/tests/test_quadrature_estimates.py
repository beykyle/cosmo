"""The kernel-free estimates of ``quadrature_estimates`` on small hand-made quadratures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from cosmo_gpu.quadrature_estimates import (
    Interpolant,
    Space,
    converged,
    cumulative,
    density,
    interpolant_spread,
    lines,
)

COMBOS: list[tuple[Interpolant, Space]] = [
    ("linear", "L"),
    ("linear", "lnL"),
    ("pchip", "L"),
    ("pchip", "lnL"),
]


@dataclass(frozen=True)
class _Part:
    energies: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray


def _part(e: list[float], w: list[float], r: list[float]) -> _Part:
    return _Part(np.array(e), np.array(w), np.array(r))


def test_converged_needs_a_small_residual_against_a_distinct_neighbour():
    # 0 and 1e-14 are ghost copies (within rounding): both lines; 3.0 has residual 0.2 against
    # a distance of 3 (0.067 > 0.05): not converged; 10.0 with 0.1 against 7: converged
    e = np.array([0.0, 1e-14, 3.0, 10.0])
    r = np.array([1e-9, 1e-9, 0.2, 0.1])
    assert converged(e, r).tolist() == [True, True, False, True]
    # a lone node is a line when its residual is zero to rounding (a one-step run), not else
    assert converged(np.array([1.0]), np.array([0.0])).tolist() == [True]
    assert converged(np.array([1.0]), np.array([1e-3])).tolist() == [False]
    assert converged(np.array([0.0, 1.0]), np.array([1.0, 1.0])).tolist() == [False, False]


def test_bounds_meet_across_lines():
    """Between two lines, and across a line, the bounds are the exact step; only unconverged
    nodes widen them (a removal channel with one converged level and unconverged strength far
    above: the band is closed below the far strength)."""
    p = _part([2.4, 30.0, 40.0], [0.75, 1.0, 2.0], [1e-9, 3.0, 3.0])
    c = cumulative([[p]], np.array([0.0, 2.0, 2.4, 7.5, 29.0, 35.0, 50.0]))
    np.testing.assert_allclose(c.lower, [0.0, 0.0, 0.75, 0.75, 0.75, 0.75, 1.75])
    np.testing.assert_allclose(c.upper, [0.0, 0.0, 1.75, 1.75, 1.75, 3.75, 3.75])
    q = _part([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0])  # all lines
    x = np.linspace(0.0, 4.0, 41)
    cq = cumulative([[q]], x)
    np.testing.assert_array_equal(cq.lower, cq.upper)
    np.testing.assert_array_equal(cq.lower, cq.mean)


def test_a_one_node_quadrature_is_a_line():
    """A channel that reaches one final state: one Lanczos step, residual 0. Its strength is a
    line, rho is 0, and the line plus the integral of rho gives the rise of the cumulative."""
    p = _part([2.0], [3.0], [0.0])
    lin = lines([[p]])
    assert lin.energy.tolist() == [2.0]
    assert lin.weight.tolist() == [3.0]
    for i, sp in COMBOS:
        c = cumulative([[p]], np.array([1.0, 2.0, 3.0]), interpolant=i, space=sp)
        np.testing.assert_array_equal(c.mean, [0.0, 3.0, 3.0])
        assert np.all(density([[p]], np.linspace(0, 4, 9), interpolant=i, space=sp).mean == 0.0)


def test_identical_nodes_are_one_jump():
    """Copies of one energy are merged: two exact copies are one line of their summed weight, and
    a line with an unconverged copy at its energy is one node, with the jump of the curve and
    the reported lines agreeing."""
    p = _part([1.0, 1.0, 4.0], [1.0, 2.0, 5.0], [0.0, 0.0, 0.0])
    lin = lines([[p]])
    np.testing.assert_allclose(lin.energy, [1.0, 4.0])
    np.testing.assert_allclose(lin.weight, [3.0, 5.0])
    c = cumulative([[p]], np.array([0.5, 1.0, 2.0, 4.0]))
    np.testing.assert_allclose(c.mean, [0.0, 3.0, 3.0, 8.0])
    q = _part([0.0, 1.0, 1.0, 3.0], [1.0, 1.0, 2.0, 1.0], [0.5, 0.0, 0.5, 0.5])  # line + copy
    lq = lines([[q]])
    x = np.linspace(-0.5, 3.5, 4001)
    f = cumulative([[q]], x).mean
    jump_at_1 = float(cumulative([[q]], np.array([1.0])).mean[0]) - float(
        cumulative([[q]], np.array([1.0 - 1e-6])).mean[0]
    )
    reported = float(lq.weight[np.abs(lq.energy - 1.0) < 1e-9].sum())
    assert jump_at_1 == pytest.approx(reported, abs=1e-5)  # 0 here: the merged node is not a line
    rho = density([[q]], x).mean
    inner = (x > 0.0) & (x < 3.0)  # between the end nodes' half jumps
    xi = x[inner]
    rise = f[inner][-1] - f[inner][0]
    integral = float(np.sum(0.5 * (rho[inner][1:] + rho[inner][:-1]) * np.diff(xi)))
    assert integral + reported == pytest.approx(rise, rel=1e-3)


def test_grid_energies_at_a_line_count_it_whatever_the_rounding():
    """A grid energy within rounding of a line counts the line (right-continuous within SNAP)."""
    for shift in (-1e-13, 0.0, 1e-13):
        p = _part([shift, 2.0], [1.0, 1.0], [0.0, 0.0])
        assert cumulative([[p]], np.array([0.0])).mean[0] == 1.0


def test_ln_l_with_anchor_0_starts_linearly_from_the_lowest_node():
    """In ln L the lowest anchor is 0 at anchor 0: the curve is linear in L from it to the next
    anchor (no jump lost), and rho integrates to the rise."""
    p = _part([0.0, 1.0, 3.0], [1.0, 2.0, 4.0], [1.0, 1.0, 1.0])
    for i in ("linear", "pchip"):
        x = np.linspace(0.0, 2.999, 3001)
        c = cumulative([[p]], x, interpolant=i, space="lnL", anchor=0.0).mean
        assert c[0] == pytest.approx(0.0, abs=1e-8)
        assert cumulative([[p]], np.array([0.5]), interpolant=i, space="lnL", anchor=0.0).mean[
            0
        ] == pytest.approx(0.5, rel=1e-6)  # halfway from 0 to the next anchor, 1
        rho = density([[p]], x, interpolant=i, space="lnL", anchor=0.0).mean
        integral = float(np.sum(0.5 * (rho[1:] + rho[:-1]) * np.diff(x)))
        assert integral == pytest.approx(c[-1] - c[0], rel=1e-3)


def test_lines_are_steps_and_the_rest_is_interpolated_in_log():
    """Linear in ln L through the midpoints (anchor 0.5)."""
    p = _part([0.0, 2.0, 4.0], [1.0, 2.0, 4.0], [0.0, 1.0, 1.0])  # a line, then two nodes
    grid = np.array([-1.0, 0.5, 2.0, 3.0, 5.0])
    c = cumulative([[p]], grid, interpolant="linear", space="lnL")
    # line at 0 (0 -> 1), midpoints 2 at 2.0 and 5 at 4.0, all 7 above the last node
    np.testing.assert_allclose(c.mean, [0.0, 1.0 * 2.0**0.25, 2.0, np.sqrt(10.0), 7.0])
    # bounds: the line at 0 is an exact step on its side; the others widen by their weight
    np.testing.assert_allclose(c.lower, [0.0, 1.0, 1.0, 1.0, 3.0])
    np.testing.assert_allclose(c.upper, [0.0, 3.0, 7.0, 7.0, 7.0])
    assert lines([[p]]).energy.tolist() == [0.0]


def test_density_is_the_derivative_of_the_count():
    rng = np.random.default_rng(0)
    samples = [
        [_part(sorted(rng.normal(size=6)), list(rng.random(6) + 0.1), list(rng.random(6)))]
        for _ in range(3)
    ]
    x = np.linspace(-1.5, 1.5, 7) + 1e-3
    h = 1e-6
    for i, sp in COMBOS:
        up = cumulative(samples, x + h, interpolant=i, space=sp)
        down = cumulative(samples, x - h, interpolant=i, space=sp)
        fd = (up.mean - down.mean) / (2 * h)
        rho = density(samples, x, interpolant=i, space=sp).mean
        np.testing.assert_allclose(rho, fd, rtol=1e-5, atol=1e-8)


def test_anchor_0_and_1_are_the_step_values_at_the_nodes():
    """At an unconverged node the curve passes through F(theta - 0) + anchor w: anchor 0 gives
    the step value just below the node, 1 just above it (the Chebyshev-Markov-Stieltjes
    bracket of the true cumulative there); between them it rises monotonically."""
    p = _part([0.0, 1.0, 2.5, 4.0, 5.0], [1.0, 3.0, 2.0, 5.0, 4.0], [0.5, 0.5, 0.5, 0.5, 0.5])
    nodes = p.energies[1:-1]  # inner nodes (the first starts from 0, the last ends at all)
    below, above = np.array([1.0, 4.0, 6.0]), np.array([4.0, 6.0, 11.0])
    for i, sp in COMBOS:
        for anchor, want in ((0.0, below), (1.0, above), (0.5, 0.5 * (below + above))):
            got = cumulative([[p]], nodes, anchor=anchor, interpolant=i, space=sp).mean
            np.testing.assert_allclose(got, want, rtol=1e-7)  # evaluated SNAP above


def test_pchip_in_l_is_monotone():
    """PCHIP keeps the monotonicity of the anchors: S >= 0 for wildly uneven nodes."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 12
        p = _part(sorted(rng.uniform(0, 10, n)), list(rng.exponential(size=n) ** 3), [1.0] * n)
        x = np.linspace(-1.0, 11.0, 2001)
        for space in ("L", "lnL"):
            assert np.all(density([[p]], x, interpolant="pchip", space=space).mean >= 0.0)
            f = cumulative([[p]], x, interpolant="pchip", space=space).mean
            assert np.all(np.diff(f) >= -1e-12)


def test_interpolant_spread_is_half_the_range():
    p = _part([0.0, 1.0, 3.0], [1.0, 2.0, 4.0], [1.0, 1.0, 1.0])
    x = np.array([0.5, 2.0])
    n, rho = interpolant_spread([[p]], x)
    vals = [cumulative([[p]], x, interpolant=i, space=sp).mean for i, sp in COMBOS]
    np.testing.assert_allclose(n, 0.5 * np.ptp(vals, axis=0))
    assert np.all(rho > 0.0)


def test_unknown_options_are_refused():
    q = [[_part([0.0], [1.0], [0.0])]]
    with pytest.raises(ValueError, match="unknown interpolation"):
        cumulative(q, np.zeros(1), interpolant="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="outside"):
        cumulative(q, np.zeros(1), anchor=1.5)
