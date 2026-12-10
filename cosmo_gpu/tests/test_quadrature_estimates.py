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
    assert converged(np.array([1.0]), np.array([0.0])).tolist() == [False]  # lone
    assert converged(np.array([0.0, 1.0]), np.array([1.0, 1.0])).tolist() == [False, False]


def test_lines_are_steps_and_the_rest_is_interpolated_in_log():
    """Linear in ln L through the midpoints (anchor 0.5)."""
    p = _part([0.0, 2.0, 4.0], [1.0, 2.0, 4.0], [0.0, 1.0, 1.0])  # a line, then two nodes
    grid = np.array([-1.0, 0.5, 2.0, 3.0, 5.0])
    c = cumulative([[p]], grid, interpolant="linear", space="lnL")
    # line at 0 (0 -> 1), midpoints 2 at 2.0 and 5 at 4.0, all 7 above the last node
    np.testing.assert_allclose(c.mean, [0.0, 1.0 * 2.0**0.25, 2.0, np.sqrt(10.0), 7.0])
    np.testing.assert_allclose(c.lower, [0.0, 0.0, 1.0, 1.0, 3.0])
    np.testing.assert_allclose(c.upper, [1.0, 3.0, 7.0, 7.0, 7.0])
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
            np.testing.assert_allclose(got, want, rtol=1e-12)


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
