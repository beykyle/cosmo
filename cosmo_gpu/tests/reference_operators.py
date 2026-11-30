"""One-body sums and single-particle matrix elements used only as references by the tests.

``total_strength`` is the non-energy-weighted sum rule ``sum_f B(op; i -> f)`` from the
operator applied to the state, ``sp_reduced`` the single-particle ``<a||t||b>`` of a tensor,
and ``basis_at`` the basis of a state's neighbour at another M, parity or particle numbers.
"""

from __future__ import annotations

import numpy as np

from cosmo_gpu.angular import threej
from cosmo_gpu.basis import MBasis, SpeciesBasis, build_mbasis
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.operators import THREEJ_MIN, State, Tensor, tensor_operator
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
