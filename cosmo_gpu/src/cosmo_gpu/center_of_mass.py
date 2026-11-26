"""Center-of-mass Hamiltonian and the Lawson term.

In oscillator units (lengths in b, momenta in hbar/b, energies in hbar omega)

    A H_cm = sum_i h_i + sum_{i<j} (rho_i . rho_j + pi_i . pi_j),    h_i = 2n + l + 3/2,

so ``O = A H_cm / (hbar omega) - 3A/2 = sum_i (2n_i + l_i) + sum_{i<j} (...)`` has the
eigenvalues ``A N_cm``: 0 for states with the center of mass in its ground state. This is the
operator KSHELL adds as ``beta_cm * O`` (``beta_cm = beta hbar omega / A`` in MeV, as in
OXBASH), so the two codes take the same parameter.

The momentum enters only through ``pi_q = i [h, rho_q]``: in the oscillator basis
``<x|pi_q|y> = i (e_x - e_y) <x|rho_q|y>`` with ``e = 2n + l``, so a two-body term
``rho_q(a, c) rho_{-q}(b, d)`` is multiplied by ``1 - (e_a - e_c)(e_b - e_d)``: only one
particle up and one down by one major shell survive (twice), and no complex arithmetic is
needed. The orbits' radial functions follow ``operators.ho_radial`` (positive at the origin),
which must be the convention of the interaction the term is added to.

Only spaces without an inert core are supported: with a core the center-of-mass motion of
the core nucleons enters as well, which this code does not model.
"""

from __future__ import annotations

import warnings
from math import pi, sqrt

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.interaction import ZERO_TOL, MSchemeInteraction
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.operators import _ls_matrix, gaunt


def radial_r1(n1: int, l1: int, n2: int, l2: int) -> float:
    """``<n1 l1| r |n2 l2>`` (b = 1, radial functions positive at the origin), closed form.

    Non-zero only for ``l1 = l2 +- 1``: ``<n l+1|r|n l> = sqrt(n + l + 3/2)`` and
    ``<n-1 l+1|r|n l> = -sqrt(n)``; the other cases follow from symmetry.
    """
    if l1 == l2 + 1:
        if n1 == n2:
            return sqrt(n2 + l2 + 1.5)
        return -sqrt(n2) if n1 == n2 - 1 else 0.0
    if l2 == l1 + 1:
        return radial_r1(n2, l2, n1, l1)
    return 0.0


def position_matrices(space: ModelSpace) -> list[NDArray[np.float64]]:
    """m-scheme matrices of ``rho_q = r C^1_q`` (``r`` in units of b) for ``q = -1, 0, 1``."""
    orb = space.orbits

    def radial(a: int, b: int) -> float:
        return radial_r1(orb[a].n, orb[a].l, orb[b].n, orb[b].l)

    def same_spin(sa: int, sb: int) -> float:
        return 1.0 if sa == sb else 0.0

    def component(q: int) -> NDArray[np.float64]:
        def orbital(la: int, ma: int, lb: int, mb: int) -> float:
            return gaunt(la, ma, 1, q, lb, mb)

        return sqrt(4.0 * pi / 3.0) * _ls_matrix(space, orbital, same_spin, radial)  # C^1_q

    return [component(q) for q in (-1, 0, 1)]


def _pair_operator(space: ModelSpace) -> NDArray[np.float64]:
    """``F[a, b, c, d] = <a b| rho.rho' + pi.pi' |c d>`` for distinguishable particles."""
    R = position_matrices(space)
    e = np.array([2 * o.n + o.l for o in space.orbits])[space.morb_orbit].astype(np.float64)
    de = e[:, None] - e[None, :]  # e_a - e_c
    F = np.zeros((space.n_morbits,) * 4)
    for iq, q in enumerate((-1, 0, 1)):
        sign = -1.0 if q % 2 else 1.0
        F += sign * np.einsum("ac,bd->abcd", R[iq], R[2 - iq])
    return F * (1.0 - de[:, None, :, None] * de[None, :, None, :])


def _missing_orbits(space: ModelSpace) -> list[str]:
    """Return the orbits of occupied oscillator shells (up to the highest) the space lacks."""
    have = {(o.n, o.l, o.j2) for o in space.orbits}
    top = max(2 * o.n + o.l for o in space.orbits)
    return [
        f"{(big_n - l) // 2}{'spdfghi'[l]}{j2}/2"
        for big_n in range(top + 1)
        for l in range(big_n % 2, big_n + 1, 2)
        for j2 in (2 * l - 1, 2 * l + 1)
        if j2 > 0 and ((big_n - l) // 2, l, j2) not in have
    ]


def cm_interaction(space: ModelSpace) -> MSchemeInteraction:
    """``O = A H_cm / hbar omega - 3A/2`` as a pn m-scheme operator (no core)."""
    if space.core_z or space.core_n:
        msg = (
            f"the center-of-mass term needs a space without an inert core ({space.name} has "
            f"Z={space.core_z}, N={space.core_n})"
        )
        raise NotImplementedError(msg)
    missing = _missing_orbits(space)
    if missing:
        warnings.warn(
            f"{space.name} lacks {', '.join(missing)} of its oscillator shells: the "
            "center-of-mass motion is not separable there, and N_cm is only approximate",
            stacklevel=2,
        )
    e = np.array([2 * o.n + o.l for o in space.orbits])[space.morb_orbit].astype(np.float64)
    return pair_interaction(space, e, _pair_operator(space))


def pair_interaction(
    space: ModelSpace, spe: NDArray[np.float64], F: NDArray[np.float64]
) -> MSchemeInteraction:
    """``sum_i spe + sum_{i<j} f(i, j)`` in pn m-scheme form, same for both species.

    ``spe`` is the one-body diagonal per m-orbit and ``F[a, b, c, d] = <a b|f|c d>`` the
    pair operator for distinguishable particles (a, c: particle 1).
    """
    nm = space.n_morbits
    e = spe
    W = F - F.transpose(0, 1, 3, 2)  # antisymmetrized like-particle <c1 c2|O|a1 a2>
    upper = np.triu(np.ones((nm, nm), dtype=bool), k=1)
    keep = (np.abs(W) > ZERO_TOL) & upper[:, :, None, None] & upper[None, None, :, :]
    like = np.ascontiguousarray(np.argwhere(keep), dtype=np.int32).reshape(-1, 4)
    like_v = W[keep].astype(np.float64)
    idx = np.argwhere(np.abs(F) > ZERO_TOL)  # (cp, cn, ap, an)
    pn = np.ascontiguousarray(idx[:, [0, 2, 1, 3]], dtype=np.int32)  # -> (cp, ap, cn, an)
    pn_v = F[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]].astype(np.float64)
    return MSchemeInteraction(e, e.copy(), like, like_v, like.copy(), like_v.copy(), pn, pn_v)


def _merge(
    a: NDArray[np.int32], av: NDArray[np.float64], b: NDArray[np.int32], bv: NDArray[np.float64]
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Sum two term lists over equal index rows."""
    rows = np.concatenate([a.reshape(-1, 4), b.reshape(-1, 4)])
    vals = np.concatenate([av, bv])
    if len(rows) == 0:
        return rows.astype(np.int32), vals
    uniq, inv = np.unique(rows, axis=0, return_inverse=True)
    summed = np.bincount(inv.ravel(), weights=vals, minlength=len(uniq))
    keep = np.abs(summed) > ZERO_TOL
    return np.ascontiguousarray(uniq[keep], dtype=np.int32), summed[keep]


def add_scaled(
    inter: MSchemeInteraction, extra: MSchemeInteraction, scale: float
) -> MSchemeInteraction:
    """Return ``inter + scale * extra`` (term lists merged)."""
    pp, pp_v = _merge(inter.pp, inter.pp_v, extra.pp, scale * extra.pp_v)
    nn, nn_v = _merge(inter.nn, inter.nn_v, extra.nn, scale * extra.nn_v)
    pn, pn_v = _merge(inter.pn, inter.pn_v, extra.pn, scale * extra.pn_v)
    return MSchemeInteraction(
        inter.spe_p + scale * extra.spe_p,
        inter.spe_n + scale * extra.spe_n,
        pp,
        pp_v,
        nn,
        nn_v,
        pn,
        pn_v,
    )


def with_lawson(inter: MSchemeInteraction, space: ModelSpace, beta_cm: float) -> MSchemeInteraction:
    """``H + beta_cm O`` (``beta_cm`` in MeV: ``beta hbar omega / A``, KSHELL's ``beta_cm``)."""
    if beta_cm == 0.0:
        return inter
    return add_scaled(inter, cm_interaction(space), beta_cm)
