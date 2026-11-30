"""Angular-momentum algebra: Clebsch-Gordan and 3j symbols, Wigner-Eckart, Gaunt, J from <J^2>.

All angular momenta are doubled (``j2``, ``m2``, ``k2``, ``q2``) unless a docstring says
otherwise, so every argument is an integer. Wigner-Eckart follows Edmonds:
``<J_f M_f|T^k_q|J_i M_i> = (-1)^(J_f - M_f) (J_f k J_i; -M_f q M_i) <f||T^k||i>``.
"""

from __future__ import annotations

from collections.abc import Callable
from math import factorial, pi, sqrt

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
