"""Center-of-mass Hamiltonian, the Lawson term, and J^2 as an m-scheme interaction.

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

With an inert core (KSHELL's convention, and that of the Strasbourg ``com.int`` that CoSMo's
psdpf Hamiltonian carries): the core orbits are the lowest oscillator orbits outside the
valence space, filled with the core nucleons of each species (``core_orbits``). O is the
operator of all A nucleons with the core frozen: the valence pair terms as above, and the
core-valence pairs folded over the filled core into the one-body part,
``sum_c <c v|f|c v'> - <c v|f|v' c>`` (exchange for like nucleons only). The direct part
vanishes (rho and pi are odd), and the exchange part is a scalar that only reaches the shell
just above the core, so it is diagonal (4He: it lowers 0p from 1 to 0). The constant left out
(core 2n + l plus core-core pairs) is O of the core alone: 0 for a closed oscillator-shell core,
whose center of mass is in its ground state. Excitations out of the core are not in the space,
so the spurious states are not exactly at 0, A, 2A: the usual inert-core approximation.
"""

from __future__ import annotations

import warnings
from math import pi, sqrt

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.angular import gaunt, jplus_coefficient, ls_matrix
from cosmo_gpu.interaction import ZERO_TOL, MSchemeInteraction
from cosmo_gpu.modelspace import ModelSpace, Orbit, orbit_name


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

        return sqrt(4.0 * pi / 3.0) * ls_matrix(space, orbital, same_spin, radial)  # C^1_q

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
        f"{orbit_name((big_n - l) // 2, l, j2)}/2"
        for big_n in range(top + 1)
        for l in range(big_n % 2, big_n + 1, 2)
        for j2 in (2 * l - 1, 2 * l + 1)
        if j2 > 0 and ((big_n - l) // 2, l, j2) not in have
    ]


_HO_CLOSED = (0, 2, 8, 20, 40, 70, 112)  # nucleons of one species filling whole oscillator shells


def core_orbits(space: ModelSpace, proton: bool) -> list[Orbit]:
    """Return the core orbits of one species by KSHELL's rule (``set_core_orbit``).

    Oscillator shells N = 0, 1, ... in turn; within a shell n ascending (l descending) and
    j = l + 1/2 before l - 1/2; orbits of the valence space are skipped; filled until they
    hold the species' core nucleons.

    Raises
    ------
    ValueError
        If the orbits cannot hold exactly the core nucleons (a core with a hole).
    """
    want = space.core_z if proton else space.core_n
    have = {(o.n, o.l, o.j2) for o in space.orbits}
    out: list[Orbit] = []
    count = 0
    big_n = 0
    while count < want:
        for n in range(big_n // 2 + 1):
            l = big_n - 2 * n
            for j2 in (2 * l + 1, 2 * l - 1):
                if j2 < 1 or (n, l, j2) in have or count >= want:
                    continue
                out.append(Orbit(orbit_name(n, l, j2), n, l, j2, -1 - len(out)))
                count += j2 + 1
        big_n += 1
    if count != want:
        msg = f"{space.name}: no closed set of core orbits holds {want} nucleons"
        raise ValueError(msg)
    return out


def _core_fold(space: ModelSpace) -> NDArray[np.float64]:
    """One-body diagonal of O per valence m-orbit, core-valence pairs folded over the core.

    Raises
    ------
    ValueError
        If the fold has an off-diagonal part (a core shape this code does not expect).
    """
    e = np.array([2 * o.n + o.l for o in space.orbits])[space.morb_orbit].astype(np.float64)
    cores = {True: core_orbits(space, True), False: core_orbits(space, False)}
    union = {(o.n, o.l, o.j2): o for c in cores.values() for o in c}
    ext = ModelSpace(f"{space.name}+core", (*union.values(), *space.orbits), 0, 0)
    n_core = ext.n_morbits - space.n_morbits
    F = _pair_operator(ext)
    v = np.arange(n_core, ext.n_morbits)
    fold = np.zeros((2, space.n_morbits, space.n_morbits))  # species of the valence nucleon
    for s, proton in enumerate((True, False)):
        for other in (True, False):
            names = {(o.n, o.l, o.j2) for o in cores[other]}
            sel = [k for k in range(n_core) if _key(ext, k) in names]
            for c in sel:
                fold[s] += F[c, v][:, c, v]  # direct <c v|f|c v'>
                if other == proton:
                    fold[s] -= F[c, v][:, v, c]  # exchange
    off = np.abs(fold - np.einsum("sii->si", fold)[:, :, None] * np.eye(space.n_morbits)).max()
    if off > 1e-12:
        msg = f"{space.name}: the core fold of O is not diagonal (largest off-diagonal {off:.2e})"
        raise ValueError(msg)
    diag = np.einsum("sii->si", fold)
    if np.abs(diag[0] - diag[1]).max() > 1e-12:
        msg = f"{space.name}: proton and neutron cores differ; O would differ by species"
        raise NotImplementedError(msg)
    out: NDArray[np.float64] = e + diag[0]
    return out


def _key(space: ModelSpace, k: int) -> tuple[int, int, int]:
    o = space.orbits[space.morb_orbit[k]]
    return (o.n, o.l, o.j2)


def cm_interaction(space: ModelSpace) -> MSchemeInteraction:
    """``O = A H_cm / hbar omega - 3A/2`` as a pn m-scheme operator, inert core folded in."""
    for proton, n_core in ((True, space.core_z), (False, space.core_n)):
        if n_core not in _HO_CLOSED and n_core:
            warnings.warn(
                f"{space.name}: a core of {n_core} {'protons' if proton else 'neutrons'} does not "
                "fill whole oscillator shells: its center of mass is not in its ground state, "
                "and O is off by a constant",
                stacklevel=2,
            )
    missing = [m for m in _missing_orbits(space) if not _in_core(space, m)]
    if missing:
        warnings.warn(
            f"{space.name} lacks {', '.join(missing)} of its oscillator shells: the "
            "center-of-mass motion is not separable there, and N_cm is only approximate",
            stacklevel=2,
        )
    spe = _core_fold(space)
    return _pair_interaction(space, spe, _pair_operator(space))


def _in_core(space: ModelSpace, name: str) -> bool:
    """Whether an orbit named like ``_missing_orbits`` output ("0s1/2") is a core orbit."""
    if not (space.core_z or space.core_n):
        return False
    core = {f"{orbit_name(o.n, o.l, o.j2)}/2" for p in (True, False) for o in core_orbits(space, p)}
    return name in core


def _pair_interaction(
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


def _add_scaled(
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
    return _add_scaled(inter, cm_interaction(space), beta_cm)


def j2_interaction(space: ModelSpace) -> MSchemeInteraction:
    """``J^2 = sum_i j_i^2 + 2 sum_{i<j} j_i . j_j`` as a pn m-scheme operator.

    ``j_i . j_j = jz jz' + (j+ j-' + j- j+')/2``; applied on the fly (``hamiltonian_operator``)
    it acts on one basis in one parallel kernel.
    """
    nm = space.n_morbits
    orbit, m2, j2 = space.morb_orbit, space.morb_m2, space.morb_j2
    jz = np.diag(m2 / 2.0)
    jp = np.zeros((nm, nm))  # <c| j+ |a>
    for a in range(nm - 1):
        if orbit[a] == orbit[a + 1]:
            jp[a + 1, a] = jplus_coefficient(int(j2[a]), int(m2[a]))
    jm = jp.T
    F = 2.0 * (
        np.einsum("ca,db->cdab", jz, jz)
        + 0.5 * (np.einsum("ca,db->cdab", jp, jm) + np.einsum("ca,db->cdab", jm, jp))
    )
    spe = (j2 / 2.0) * (j2 / 2.0 + 1.0)
    return _pair_interaction(space, spe.astype(np.float64), F)
