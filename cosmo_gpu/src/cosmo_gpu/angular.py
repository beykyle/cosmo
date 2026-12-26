"""Angular-momentum algebra: Clebsch-Gordan and 3j symbols, Wigner-Eckart, Gaunt, J from <J^2>.

All angular momenta are doubled (``j2``, ``m2``, ``k2``, ``q2``) unless a docstring says
otherwise, so every argument is an integer. Wigner-Eckart follows Edmonds:
``<J_f M_f|T^k_q|J_i M_i> = (-1)^(J_f - M_f) (J_f k J_i; -M_f q M_i) <f||T^k||i>``.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from functools import cache
from math import exp, factorial, lgamma, log, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmo_gpu.modelspace import ModelSpace


def clebsch_gordan(j1: int, m1: int, j2: int, m2: int, j: int, m: int) -> float:
    """Clebsch-Gordan coefficient ``<j1 m1 j2 m2 | j m>`` with all arguments doubled."""
    if m1 + m2 != m or not abs(j1 - j2) <= j <= j1 + j2 or (j1 + j2 + j) % 2:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m) > j:
        return 0.0
    if (j1 + m1) % 2 or (j2 + m2) % 2 or (j + m) % 2:
        return 0.0
    a = (j1 + j2 - j) // 2
    b = (j1 - j2 + j) // 2
    c = (-j1 + j2 + j) // 2
    pref = (j + 1) * factorial(a) * factorial(b) * factorial(c) / factorial((j1 + j2 + j) // 2 + 1)
    pref *= (
        factorial((j1 + m1) // 2)
        * factorial((j1 - m1) // 2)
        * factorial((j2 + m2) // 2)
        * factorial((j2 - m2) // 2)
        * factorial((j + m) // 2)
        * factorial((j - m) // 2)
    )
    total = 0.0
    for k in range(0, a + 1):
        d = [
            k,
            a - k,
            (j1 - m1) // 2 - k,
            (j2 + m2) // 2 - k,
            (j - j2 + m1) // 2 + k,
            (j - j1 - m2) // 2 + k,
        ]
        if min(d) < 0:
            continue
        den = 1
        for x in d:
            den *= factorial(x)
        total += (-1) ** k / den
    return sqrt(pref) * total


def threej(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Wigner 3j symbol with doubled arguments."""
    if m1 + m2 + m3 != 0:
        return 0.0
    phase = -1.0 if ((j1 - j2 - m3) // 2) % 2 else 1.0
    return phase / sqrt(j3 + 1) * clebsch_gordan(j1, m1, j2, m2, j3, -m3)


def wigner_eckart(jf2: int, k2: int, ji2: int, mf2: int, q2: int, mi2: int) -> float:
    """``<J_f M_f|T^k_q|J_i M_i> / <f||T^k||i> = (-1)^(J_f - M_f) (J_f k J_i; -M_f q M_i)``."""
    phase = -1.0 if ((jf2 - mf2) // 2) % 2 else 1.0
    return phase * threej(jf2, k2, ji2, -mf2, q2, mi2)


def gaunt(l1: int, m1: int, k: int, q: int, l2: int, m2: int) -> float:
    """``<l1 m1|Y_kq|l2 m2>`` (integer arguments, not doubled)."""
    if (l1 + k + l2) % 2:
        return 0.0
    phase = -1.0 if m1 % 2 else 1.0
    pref = sqrt((2 * l1 + 1) * (2 * k + 1) * (2 * l2 + 1) / (4 * pi))
    return (
        phase
        * pref
        * threej(2 * l1, 2 * k, 2 * l2, 0, 0, 0)
        * threej(2 * l1, 2 * k, 2 * l2, -2 * m1, 2 * q, 2 * m2)
    )


def ang_component(j: float, m_bra: float, m_ket: float, q: int) -> float:
    """Spherical component ``q`` of an angular momentum operator: ``<j m_bra|J_q|j m_ket>``.

    ``j`` and the projections are not doubled (half-integers as floats).
    """
    if q == 0:
        return m_ket if m_bra == m_ket else 0.0
    if m_bra != m_ket + q:
        return 0.0
    ladder = sqrt(j * (j + 1) - m_ket * (m_ket + q))
    return -q * ladder / sqrt(2.0)  # J_{+1} = -J_+/sqrt2, J_{-1} = +J_-/sqrt2


def jplus_coefficient(j2: int, m2: int) -> float:
    """``<j m+1|J+|j m> = sqrt(j (j + 1) - m (m + 1))`` from doubled ``j2`` and ``m2``."""
    return sqrt((j2 * (j2 + 2) - m2 * (m2 + 2)) / 4.0)


def jplus_matrix(space: ModelSpace) -> NDArray[np.float64]:
    """Single-particle m-scheme matrix ``<c| j+ |a>`` (m-orbits of one orbit are consecutive)."""
    orbit, m2, j2 = space.morb_orbit, space.morb_m2, space.morb_j2
    jp = np.zeros((space.n_morbits, space.n_morbits))
    for a in range(space.n_morbits - 1):
        if orbit[a] == orbit[a + 1]:
            jp[a + 1, a] = jplus_coefficient(int(j2[a]), int(m2[a]))
    return jp


def same_spin(ms2_a: int, ms2_b: int) -> float:
    """Spin factor of a spin-independent operator in ``ls_matrix``: 1 if the projections agree."""
    return 1.0 if ms2_a == ms2_b else 0.0


def ls_matrix(
    space: ModelSpace,
    orbital: Callable[[int, int, int, int], float],
    spin: Callable[[int, int], float],
    radial: Callable[[int, int], float],
) -> NDArray[np.float64]:
    """m-scheme matrix ``<a m_a| R * O_l x O_s |b m_b>`` from the l and s parts.

    ``orbital(l_a, ml_a, l_b, ml_b)`` and ``spin(ms2_a, ms2_b)`` act in the uncoupled basis (``ml``
    integer, ``ms2`` doubled); ``radial(a, b)`` takes orbit positions. Orbits couple
    ``j = l + s`` (l first).
    """
    nm = space.n_morbits
    orb = space.orbits
    M = np.zeros((nm, nm))
    for x in range(nm):
        a = int(space.morb_orbit[x])
        ja, ma = orb[a].j2, int(space.morb_m2[x])
        for y in range(nm):
            b = int(space.morb_orbit[y])
            r = radial(a, b)
            if r == 0.0:
                continue
            jb, mb = orb[b].j2, int(space.morb_m2[y])
            la, lb = orb[a].l, orb[b].l
            tot = 0.0
            for msa in (-1, 1):
                mla2 = ma - msa
                if abs(mla2) > 2 * la:
                    continue
                cga = clebsch_gordan(2 * la, mla2, 1, msa, ja, ma)
                if cga == 0.0:
                    continue
                for msb in (-1, 1):
                    mlb2 = mb - msb
                    if abs(mlb2) > 2 * lb:
                        continue
                    s_me = spin(msa, msb)
                    if s_me == 0.0:
                        continue
                    o_me = orbital(la, mla2 // 2, lb, mlb2 // 2)
                    if o_me == 0.0:
                        continue
                    tot += cga * clebsch_gordan(2 * lb, mlb2, 1, msb, jb, mb) * o_me * s_me
            M[x, y] = r * tot
    return M


# ------------------------------------------------------------------ J from <J^2>


def jj(two_j: int) -> float:
    """Return J(J+1) from 2J."""
    return (two_j / 2.0) * (two_j / 2.0 + 1.0)


def j_from_jsq(jsq: NDArray[np.float64]) -> NDArray[np.float64]:
    """Invert ``<J^2> = J (J + 1)``."""
    return 0.5 * (np.sqrt(1.0 + 4.0 * np.maximum(jsq, 0.0)) - 1.0)


def j_from_squares(
    jp_sq: NDArray[np.float64], norm_sq: NDArray[np.float64], m2: int
) -> NDArray[np.float64]:
    """J from ``|J+ psi|^2`` and ``|psi|^2`` via ``<J^2> = |J+ psi|^2 / |psi|^2 + M (M + 1)``."""
    M = m2 / 2.0
    return j_from_jsq(np.asarray(jp_sq / norm_sq + M * (M + 1), dtype=np.float64))


def doubled_j(spins: ArrayLike) -> NDArray[np.int64]:
    """Doubled J of each spin, rounded to the nearest integer."""
    return np.rint(2 * np.asarray(spins, dtype=np.float64)).astype(np.int64)


# ------------------------------------------------------------------ recoupling: 6j, 9j, Moshinsky


def _triangle(a: int, b: int, c: int) -> Fraction | None:
    """Triangle coefficient ``Delta(abc)`` of doubled ``a, b, c``, or None if not a triad."""
    if (a + b + c) % 2 or not abs(a - b) <= c <= a + b:
        return None
    return Fraction(
        factorial((a + b - c) // 2) * factorial((a - b + c) // 2) * factorial((b + c - a) // 2),
        factorial((a + b + c) // 2 + 1),
    )


@cache
def sixj(j1: int, j2: int, j3: int, j4: int, j5: int, j6: int) -> float:
    """Wigner 6j symbol ``{j1 j2 j3; j4 j5 j6}`` with doubled arguments (Racah's formula).

    The sum is exact (integer factorials); only the final square root is rounded.
    """
    triads = ((j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3))
    pref = Fraction(1)
    for triad in triads:
        d = _triangle(*triad)
        if d is None:
            return 0.0
        pref *= d
    alpha = [sum(t) // 2 for t in triads]
    beta = [(j1 + j2 + j4 + j5) // 2, (j2 + j3 + j5 + j6) // 2, (j3 + j1 + j6 + j4) // 2]
    total = Fraction(0)
    for t in range(max(alpha), min(beta) + 1):
        den = 1
        for a in alpha:
            den *= factorial(t - a)
        for b in beta:
            den *= factorial(b - t)
        total += Fraction((-1) ** t * factorial(t + 1), den)
    if total == 0:
        return 0.0
    return (1.0 if total > 0 else -1.0) * sqrt(total * total * pref)


@cache
def ninej(j1: int, j2: int, j3: int, j4: int, j5: int, j6: int, j7: int, j8: int, j9: int) -> float:
    """Wigner 9j symbol ``{j1 j2 j3; j4 j5 j6; j7 j8 j9}`` with doubled arguments.

    ``sum_x (-1)^(2x) (2x+1) {j1 j4 j7; j8 j9 x} {j2 j5 j8; j4 x j6} {j3 j6 j9; x j1 j2}``.
    """
    lo = max(abs(j1 - j9), abs(j4 - j8), abs(j2 - j6))
    hi = min(j1 + j9, j4 + j8, j2 + j6)
    if (j1 + j9 - lo) % 2:
        lo += 1
    total = 0.0
    for x in range(lo, hi + 1, 2):
        s = sixj(j1, j4, j7, j8, j9, x) * sixj(j2, j5, j8, j4, x, j6) * sixj(j3, j6, j9, x, j1, j2)
        total += (-s if x % 2 else s) * (x + 1)
    return total


def _cg_int(l1: int, l2: int, l: int) -> float:
    """``<l1 0 l2 0 | l 0>`` for integer (not doubled) orbital momenta."""
    return clebsch_gordan(2 * l1, 0, 2 * l2, 0, 2 * l, 0)


@cache
def moshinsky(
    n: int, l: int, N: int, L: int, n1: int, l1: int, n2: int, l2: int, lam: int
) -> float:
    """Equal-mass Talmi-Moshinsky bracket ``<n l, N L; lam | n1 l1, n2 l2; lam>``.

    Arguments are integers, not doubled: ``n l`` the relative and ``N L`` the center-of-mass
    oscillator state, ``r = (r1 - r2)/sqrt2`` and ``R = (r1 + r2)/sqrt2`` (all with the same
    oscillator length), radial functions positive at the origin. Trlifaj's closed form
    (Phys. Rev. C 5, 1534 (1972)) as CoSMo implements it (``mav/moshinsky.cxx``, mass ratio
    ``d = 1``): an explicit sum for ``l = 0`` and a sum over ``l = 0`` brackets and 9j symbols
    otherwise. Accurate to about 1e-13 up to about 10 oscillator quanta.
    """
    if min(n, l, N, L, n1, l1, n2, l2) < 0:
        return 0.0
    if 2 * n + l + 2 * N + L != 2 * n1 + l1 + 2 * n2 + l2:
        return 0.0
    if not abs(L - l) <= lam <= L + l or not abs(l1 - l2) <= lam <= l1 + l2:
        return 0.0
    if l == 0:
        return _moshinsky_s(n, N, L, n1, l1, n2, l2)
    pref = -1.0 if (n1 + n2 + n + lam + N) % 2 else 1.0
    pref *= 2 * l + 1
    lgrt = -0.5 * l * log(2.0)
    lgrt += 0.5 * (lgamma(n1 + 1) + lgamma(n2 + 1) + log(2 * L + 1.0))
    lgrt += 0.5 * (lgamma(n + 1.5) + lgamma(n1 + l1 + 1.5) + lgamma(n2 + l2 + 1.5))
    lgrt -= 0.5 * lgamma(n + l + 1.5)
    total = 0.0
    for la1 in range(l + 1):
        la2 = l - la1
        for p1 in range(abs(la1 - l1), l1 + min(la1, 2 * n1 - la1) + 1, 2):
            for p2 in range(abs(la2 - l2), l2 + min(la2, 2 * n2 - la2) + 1, 2):
                if not abs(p1 - p2) <= L <= p1 + p2:
                    continue
                m1 = n1 - (la1 + p1 - l1) // 2
                m2 = n2 - (la2 + p2 - l2) // 2
                lprod = 0.5 * (
                    log((2 * p1 + 1) * (2 * p2 + 1))
                    + lgamma(2 * l + 1)
                    - lgamma(2 * la1 + 1)
                    - lgamma(2 * la2 + 1)
                )
                lprod -= 0.5 * (lgamma(m1 + 1) + lgamma(m2 + 1))
                lprod -= 0.5 * (
                    lgamma(n1 + (p1 + l1 - la1) // 2 + 1.5)
                    + lgamma(n2 + (p2 + l2 - la2) // 2 + 1.5)
                )
                term = _cg_int(p1, la1, l1) * _cg_int(p2, la2, l2)
                if term == 0.0:
                    continue
                term *= moshinsky(n, 0, N, L, m1, p1, m2, p2, L)
                if term == 0.0:
                    continue
                term *= ninej(
                    2 * p1, 2 * p2, 2 * L, 2 * la1, 2 * la2, 2 * l, 2 * l1, 2 * l2, 2 * lam
                )
                sign = -1.0 if (la1 + (p1 + p2 + L) // 2) % 2 else 1.0
                total += sign * exp(lprod + lgrt) * term
    return pref * total


def _moshinsky_s(n: int, N: int, L: int, n1: int, l1: int, n2: int, l2: int) -> float:
    """Bracket with ``l = 0`` (so ``lam = L``), Trlifaj's explicit sum."""
    pref = -0.5 if N % 2 else 0.5
    pref *= 2.0 ** (-(l1 + l2) / 2.0)
    pref *= sqrt((2 * l1 + 1) * (2 * l2 + 1) / (2 * L + 1.0))
    rx = lgamma(n + 1) + lgamma(n1 + 1) + log(pi) - lgamma(N + 1) + lgamma(n2 + 1)
    rx += lgamma(n1 + l1 + 1.5) - lgamma(N + L + 1.5) + lgamma(n2 + l2 + 1.5) - lgamma(n + 1.5)
    pref *= exp(-rx) * _cg_int(l1, l2, L)
    if pref == 0.0:
        return 0.0
    lo = (l1 + l2 - L) // 2  # l1 + l2 + L is even here (energy and l = 0)
    hi = (l1 + l2 + L) // 2
    total = 0.0
    for t1 in range(n1 + 1):
        for t2 in range(max(0, N - lo - t1), n2 + 1):
            rx1 = -log(2.0) * (t1 + t2)
            rx1 += lgamma(lo + t1 + t2 + 1) - lgamma(lo + t1 + t2 - N + 1)
            rx1 += lgamma(hi + t1 + t2 + 1.5)
            rx1 -= lgamma(t1 + 1) + lgamma(t2 + 1) + lgamma(n1 - t1 + 1) + lgamma(n2 - t2 + 1)
            rx1 -= lgamma(t1 + l1 + 1.5) + lgamma(t2 + l2 + 1.5)
            v = exp(rx1 + 1.5 * rx)
            total += -v if (t1 + t2) % 2 else v
    return pref * total
