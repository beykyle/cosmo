"""One-body sums and single-particle matrix elements used only as references by the tests.

``total_strength`` is the non-energy-weighted sum rule ``sum_f B(op; i -> f)`` from the
operator applied to the state, ``sp_reduced`` the single-particle ``<a||t||b>`` of a tensor,
and ``basis_at`` the basis of a state's neighbour at another M, parity or particle numbers.
"""

from __future__ import annotations

from math import factorial, pi, sqrt

import numpy as np

from cosmo_gpu.angular import clebsch_gordan, threej
from cosmo_gpu.basis import MBasis, SpeciesBasis, build_mbasis
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.operators import THREEJ_MIN, State, Tensor, ho_radial, tensor_operator
from cosmo_gpu.truncation import make_truncation


def basis_at(
    template: MBasis,
    m2: int,
    parity: int,
    protons: SpeciesBasis | None = None,
    neutrons: SpeciesBasis | None = None,
) -> MBasis:
    """Basis like ``template`` at ``m2``/``parity``, optionally with other species bases.

    A truncation is rebuilt for the destination (Z, N): its minimum quanta depend on the
    particle numbers, so the source's cannot be reused across charge exchange or transfer.
    """
    P = protons or template.protons
    N = neutrons or template.neutrons
    trunc = template.truncation
    if trunc is not None:
        trunc = make_truncation(
            template.space, P.n_particles, N.n_particles, trunc.hw, trunc.occupation
        )
    return build_mbasis(template.space, P, N, m2, parity=parity, truncation=trunc)


def total_strength(
    op: Tensor, i: State, protons: SpeciesBasis | None = None, neutrons: SpeciesBasis | None = None
) -> float:
    """``sum_f B(op; i -> f) = sum_q ||T_q psi_i||^2`` over the destination space.

    For charge exchange pass the destination species bases (``protons``, ``neutrons``).
    """
    tot = 0.0
    parity = i.basis.parity * op.parity
    for q2 in range(-op.k2, op.k2 + 1, 2):
        dst = basis_at(i.basis, i.basis.m2 + q2, parity, protons, neutrons)
        if dst.dim == 0:
            continue
        v = tensor_operator(op, q2, dst, i.basis) @ i.vector
        tot += float(v @ v)
    return tot


def sp_reduced(space: ModelSpace, op: Tensor, a: int, b: int, proton: bool = True) -> float:
    """Single-particle ``<a||t||b>`` of a conserving tensor from its m-scheme matrices."""
    orb = space.orbits
    ja, jb = orb[a].j2, orb[b].j2
    for q2 in range(-op.k2, op.k2 + 1, 2):
        mp, mn = op.matrices(q2)
        M = mp if proton else mn
        for x in np.flatnonzero(space.morb_orbit == a):
            ma = int(space.morb_m2[x])
            for y in np.flatnonzero(space.morb_orbit == b):
                mb = int(space.morb_m2[y])
                w = threej(ja, op.k2, jb, -ma, q2, mb)
                if abs(w) > THREEJ_MIN:
                    phase = -1.0 if ((ja - ma) // 2) % 2 else 1.0
                    return float(M[x, y]) / (phase * w)
    return 0.0


def _sixj(j1: int, j2: int, j3: int, j4: int, j5: int, j6: int) -> float:
    """Wigner 6j symbol ``{j1 j2 j3; j4 j5 j6}`` (doubled arguments), Racah's formula."""

    def tri(a: int, b: int, c: int) -> float | None:
        if (a + b + c) % 2 or c < abs(a - b) or c > a + b:
            return None
        return float(
            factorial((a + b - c) // 2) * factorial((a - b + c) // 2) * factorial((-a + b + c) // 2)
        ) / factorial((a + b + c) // 2 + 1)

    triads = ((j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3))
    deltas = [tri(*t) for t in triads]
    if any(d is None for d in deltas):
        return 0.0
    pref = sqrt(float(np.prod([d for d in deltas if d is not None])))
    sums = [sum(t) // 2 for t in triads]
    bigs = ((j1 + j2 + j4 + j5) // 2, (j2 + j3 + j5 + j6) // 2, (j3 + j1 + j6 + j4) // 2)
    total = 0.0
    for t in range(max(sums), min(bigs) + 1):
        den = factorial(t - sums[0]) * factorial(t - sums[1]) * factorial(t - sums[2])
        den *= factorial(t - sums[3]) * factorial(bigs[0] - t) * factorial(bigs[1] - t)
        den *= factorial(bigs[2] - t)
        total += (-1) ** t * factorial(t + 1) / den
    return pref * total


def _parity(n: int) -> float:
    return -1.0 if n % 2 else 1.0


def electric_sp_reduced(space: ModelSpace, lam: int, a: int, b: int) -> float:
    """``<a||r^lam Y_lam||b>`` (unit charge) in closed form, Bohr-Mottelson 3C-33 as CoSMo
    codes it (``ElectricSPMultipole``: no ``i^(l_b - l_a)``; HO radial integrals of ours)."""
    f, i = space.orbits[a], space.orbits[b]
    if (i.l + lam + f.l) % 2:
        return 0.0
    val = _parity((i.j2 - f.j2) // 2 + lam) * sqrt((2 * lam + 1) * (i.j2 + 1) / (4 * pi))
    val *= clebsch_gordan(i.j2, 1, 2 * lam, 0, f.j2, 1)
    return val * ho_radial(f.n, f.l, i.n, i.l, lam)


def magnetic_sp_reduced(space: ModelSpace, lam: int, a: int, b: int, gl: float, gs: float) -> float:
    """``<a||M(M lam)||b>`` in closed form: Bohr-Mottelson 3C-37 as CoSMo codes it
    (``MagneticSPMultipole``: no ``i^(l_b - l_a)``; HO radial integrals of ours).

    With ``j1, l1`` of the initial orbit ``b`` and ``j2`` of the final ``a``::

        (-1)^(j1 - j2 + lam - 1) sqrt((2 lam + 1)(2 j1 + 1) / 4pi) <a|r^(lam-1)|b> (A + B)
        A = (g_s - 2 g_l / (lam + 1)) lam/2 <j1 1/2 lam 0|j2 1/2>
            [1 + (-1)^(l1 + 1/2 - j1) ((j1 + 1/2) + (-1)^(j1 + j2 - lam) (j2 + 1/2)) / lam]
        B = (-1)^(j1 + j2 + lam) 2 g_l / (lam + 1) sqrt(lam (4 lam^2 - 1) j1 (j1 + 1)(2 j1 + 1))
            <j1 1/2 lam-1 0|j2 1/2> {j1 1 j1; lam-1 j2 lam}
    """
    f, i = space.orbits[a], space.orbits[b]
    if (i.l + lam - 1 + f.l) % 2:
        return 0.0
    j1, j2 = i.j2 / 2, f.j2 / 2
    sum_j = (i.j2 + f.j2) // 2
    t1 = (j1 + 0.5) + _parity(sum_j - lam) * (j2 + 0.5)
    t1 *= _parity(i.l - (i.j2 - 1) // 2) / lam
    t1 = (t1 + 1.0) * clebsch_gordan(i.j2, 1, 2 * lam, 0, f.j2, 1) * lam / 2
    t1 *= gs - 2 * gl / (lam + 1)
    t2 = _sixj(i.j2, 2, i.j2, 2 * lam - 2, f.j2, 2 * lam)
    t2 *= clebsch_gordan(i.j2, 1, 2 * lam - 2, 0, f.j2, 1)
    t2 *= sqrt(lam * (4 * lam * lam - 1) * j1 * (j1 + 1) * (2 * j1 + 1)) * 2 * gl / (lam + 1)
    t2 *= _parity(sum_j + lam)
    val = (t1 + t2) * _parity((i.j2 - f.j2) // 2 + lam - 1)
    val *= sqrt((2 * lam + 1) * (i.j2 + 1) / (4 * pi))
    return val * ho_radial(f.n, f.l, i.n, i.l, lam - 1)
