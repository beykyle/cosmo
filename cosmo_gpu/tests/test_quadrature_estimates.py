"""The kernel-free estimates of ``quadrature_estimates`` on small hand-made quadratures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from cosmo_gpu.quadrature_estimates import converged, cumulative, density, lines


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
    p = _part([0.0, 2.0, 4.0], [1.0, 2.0, 4.0], [0.0, 1.0, 1.0])  # a line, then two nodes
    grid = np.array([-1.0, 0.5, 2.0, 3.0, 5.0])
    c = cumulative([[p]], grid)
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
    fd = (cumulative(samples, x + h).mean - cumulative(samples, x - h).mean) / (2 * h)
    np.testing.assert_allclose(density(samples, x).mean, fd, rtol=1e-5, atol=1e-8)


def test_unknown_interpolant_is_refused():
    with pytest.raises(ValueError, match="unknown interpolant"):
        cumulative([[_part([0.0], [1.0], [0.0])]], np.zeros(1), "pchip")  # type: ignore[arg-type]
