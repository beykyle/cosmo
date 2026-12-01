"""6j and 9j symbols and Talmi-Moshinsky brackets (``angular``)."""

from __future__ import annotations

from itertools import product
from math import gamma, pi, sqrt

import numpy as np
import pytest

from cosmo_gpu.angular import clebsch_gordan, moshinsky, ninej, sixj


def _triad(a: int, b: int, c: int) -> bool:
    return (a + b + c) % 2 == 0 and abs(a - b) <= c <= a + b


def test_sixj_matches_sympy():
    """All 6j symbols with doubled arguments 0..5 (zero when a triad fails)."""
    wigner = pytest.importorskip("sympy.physics.wigner")
    sympy = pytest.importorskip("sympy")
    half = sympy.Rational(1, 2)
    nonzero = 0
    for j1, j2, j3, j4, j5, j6 in product(range(6), repeat=6):
        triads = ((j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3))
        if not all(_triad(*t) for t in triads):
            assert sixj(j1, j2, j3, j4, j5, j6) == 0.0
            continue
        ref = float(wigner.wigner_6j(*(x * half for x in (j1, j2, j3, j4, j5, j6))))
        assert sixj(j1, j2, j3, j4, j5, j6) == pytest.approx(ref, abs=1e-14)
        nonzero += ref != 0.0
    assert nonzero > 500


def test_ninej_matches_sympy():
    """Random 9j symbols with doubled arguments 0..7 whose rows and columns are triads."""
    wigner = pytest.importorskip("sympy.physics.wigner")
    sympy = pytest.importorskip("sympy")
    half = sympy.Rational(1, 2)
    rng = np.random.default_rng(7)
    cases: list[tuple[int, ...]] = [(2, 1, 1, 2, 1, 1, 2, 0, 2), (4, 2, 2, 1, 1, 2, 5, 3, 4)]
    while len(cases) < 200:
        j = [int(x) for x in rng.integers(0, 8, size=9)]
        rows = all(_triad(*j[r : r + 3]) for r in (0, 3, 6))
        if rows and all(_triad(j[c], j[c + 3], j[c + 6]) for c in range(3)):
            cases.append(tuple(j))
    nonzero = 0
    for args in cases:
        ref = float(wigner.wigner_9j(*(a * half for a in args), prec=30))
        assert ninej(*args) == pytest.approx(ref, abs=1e-13)
        nonzero += abs(ref) > 1e-15
    assert nonzero > 100


def test_sixj_orthogonality():
    """sum_x (2x+1)(2c+1) {a b x; d e c} {a b x; d e c'} = delta_cc' (triads allowed)."""
    for a, b, d, e in product(range(1, 6), repeat=4):
        cs = range(12)
        xs = range(abs(a - b), a + b + 1, 2)
        for c, c2 in product(cs, repeat=2):
            if not all(_triad(*t) for t in ((a, e, c), (d, b, c), (a, e, c2), (d, b, c2))):
                continue
            s = sum(
                (x + 1) * (c + 1) * sixj(a, b, x, d, e, c) * sixj(a, b, x, d, e, c2) for x in xs
            )
            assert s == pytest.approx(float(c == c2), abs=1e-13)


def test_ninej_is_a_recoupling_coefficient():
    """The 9j relates (l1 l2) lam, (s1 s2) S to (l1 s1) j1, (l2 s2) j2: unitary in (lam, S)."""
    for l1, l2, J in product(range(4), range(4), range(6)):
        for j1, j2 in product((2 * l1 - 1, 2 * l1 + 1), (2 * l2 - 1, 2 * l2 + 1)):
            if j1 < 0 or j2 < 0:
                continue
            for k1, k2 in product((2 * l1 - 1, 2 * l1 + 1), (2 * l2 - 1, 2 * l2 + 1)):
                if k1 < 0 or k2 < 0:
                    continue
                s = 0.0
                for lam, S in product(range(abs(l1 - l2), l1 + l2 + 1), (0, 1)):
                    f = (2 * lam + 1) * (2 * S + 1)
                    s += (
                        f
                        * sqrt((j1 + 1) * (j2 + 1) * (k1 + 1) * (k2 + 1))
                        * ninej(2 * l1, 2 * l2, 2 * lam, 1, 1, 2 * S, j1, j2, 2 * J)
                        * ninej(2 * l1, 2 * l2, 2 * lam, 1, 1, 2 * S, k1, k2, 2 * J)
                    )
                triangle = abs(j1 - j2) <= 2 * J <= j1 + j2
                assert s == pytest.approx(float((j1, j2) == (k1, k2) and triangle), abs=1e-13)


def _states(energy: int, lam: int) -> list[tuple[int, int, int, int]]:
    """All (n, l, N, L) with 2n + l + 2N + L = energy and |l - L| <= lam <= l + L."""
    return [
        (n, l, N, energy - 2 * n - l - 2 * N)
        for n in range(energy // 2 + 1)
        for l in range(energy + 1)
        for N in range(energy // 2 + 1)
        if energy - 2 * n - l - 2 * N >= 0
        and abs(l - (energy - 2 * n - l - 2 * N)) <= lam <= energy - 2 * n - 2 * N
    ]


@pytest.mark.parametrize("energy", range(9))
def test_moshinsky_brackets_are_orthogonal(energy):
    """At fixed energy and lam the bracket matrix (rows nlNL, columns n1l1n2l2) is orthogonal."""
    for lam in range(energy + 1):
        s = _states(energy, lam)
        B = np.array([[moshinsky(*row, *col, lam) for col in s] for row in s])
        np.testing.assert_allclose(B @ B.T, np.eye(len(s)), atol=1e-12)


def test_moshinsky_simple_values():
    """Values from r1 = (R + r)/sqrt2, r2 = (R - r)/sqrt2 and radial functions positive at 0.

    0s0s is the relative and cm 0s. A 0p of particle 1 (2) is +(-)1/sqrt2 of relative 0p.
    1s0s: r1^2 = (r^2 + R^2)/2 + r.R splits 3/2 - r1^2 into halves of relative and cm 1s and
    -r.R = (4 pi/sqrt3) r R [Y1 Y1]^0, the relative-cm 0p0p pair: 1/2, 1/2, 1/sqrt2.
    """
    assert moshinsky(0, 0, 0, 0, 0, 0, 0, 0, 0) == pytest.approx(1.0, abs=1e-14)
    h = 1 / sqrt(2)
    assert moshinsky(0, 1, 0, 0, 0, 1, 0, 0, 1) == pytest.approx(h, abs=1e-14)
    assert moshinsky(0, 0, 0, 1, 0, 1, 0, 0, 1) == pytest.approx(h, abs=1e-14)
    assert moshinsky(0, 1, 0, 0, 0, 0, 0, 1, 1) == pytest.approx(-h, abs=1e-14)
    assert moshinsky(0, 0, 0, 1, 0, 0, 0, 1, 1) == pytest.approx(h, abs=1e-14)
    assert moshinsky(1, 0, 0, 0, 1, 0, 0, 0, 0) == pytest.approx(0.5, abs=1e-14)
    assert moshinsky(0, 0, 1, 0, 1, 0, 0, 0, 0) == pytest.approx(0.5, abs=1e-14)
    assert moshinsky(0, 1, 0, 1, 1, 0, 0, 0, 0) == pytest.approx(h, abs=1e-14)
    assert moshinsky(0, 1, 0, 1, 0, 0, 1, 0, 0) == pytest.approx(-h, abs=1e-14)


@pytest.mark.parametrize(("l1", "l2"), [(1, 1), (2, 1), (2, 2), (3, 2), (4, 3)])
def test_moshinsky_stretched(l1, l2):
    """<00, 0 lam; lam|0 l1, 0 l2; lam> for lam = l1 + l2: only the R^lam part of the solid
    harmonics r1^l1 Y_l1 r2^l2 Y_l2 has relative l = 0, which gives
    2^(-lam/2) sqrt((2l1+1)(2l2+1)/(2lam+1)) <l1 0 l2 0|lam 0> N_l1 N_l2 / (N_0 N_lam),
    with ``N_l^2 = 2 / Gamma(l + 3/2)`` the 0l radial normalization."""
    lam = l1 + l2

    def norm(l: int) -> float:
        return sqrt(2 / gamma(l + 1.5))

    expect = (
        2 ** (-lam / 2)
        * sqrt((2 * l1 + 1) * (2 * l2 + 1) / (4 * pi * (2 * lam + 1)))
        * clebsch_gordan(2 * l1, 0, 2 * l2, 0, 2 * lam, 0)
        * norm(l1)
        * norm(l2)
        * sqrt(4 * pi)
        / (norm(0) * norm(lam))
    )
    assert moshinsky(0, 0, 0, lam, 0, l1, 0, l2, lam) == pytest.approx(expect, abs=1e-13)
