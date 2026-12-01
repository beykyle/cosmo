"""Two-body interactions built from formulas: SDI, ``|r1 - r2|^k`` (Coulomb), pairing, Q.Q.

Conventions
-----------
* Coupled matrix elements follow ``interaction``: isospin-formalism, normalized and
  antisymmetrized ``V_JT(ab, cd) = <ab; JT|V|cd; JT>`` with canonical keys (``canonical``),
  orbits as positions in ``ModelSpace.orbits``, ``J`` not doubled. The dicts plug into
  ``CoupledInteraction(space, spe, tbme)``.
* Single-particle states couple ``j = l + s`` (l first). Oscillator radial functions have
  ``b = 1`` and are positive at the origin (``operators.ho_radial``), so lengths are in units
  of ``b``: ``rk_tbme(space, k)`` is in units of ``b^k``, and ``coulomb_pp`` is in MeV for
  ``e2_over_b = e^2 / b`` in MeV (``e^2 = 1.44 MeV fm``).
* Relative and center-of-mass coordinates are ``r = (r1 - r2)/sqrt2``, ``R = (r1 + r2)/sqrt2``
  (``angular.moshinsky``); both oscillators keep ``b``, so ``|r1 - r2|^k = 2^(k/2) r^k``.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from itertools import product
from math import exp, lgamma, log, sqrt

import numpy as np

from cosmo_gpu.angular import clebsch_gordan, moshinsky, ninej
from cosmo_gpu.center_of_mass import _pair_interaction
from cosmo_gpu.interaction import (
    JTKey,
    MSchemeInteraction,
    TBMEKey,
    _j_range,
    forbidden_reason,
)
from cosmo_gpu.modelspace import ModelSpace, Orbit
from cosmo_gpu.operators import e2

ONE_BODY_TOL = 1e-12


def canonical_keys(space: ModelSpace, isospins: tuple[int, ...] = (0, 1)) -> Iterator[JTKey]:
    """All canonical, parity-conserving and allowed ``(a, b, c, d, J, T)`` of a space."""
    orb = space.orbits
    norb = len(orb)
    pairs = [(a, b) for a in range(norb) for b in range(a, norb)]
    for (a, b), (c, d) in product(pairs, repeat=2):
        if (a, b) > (c, d) or orb[a].parity * orb[b].parity != orb[c].parity * orb[d].parity:
            continue
        for J in _j_range(orb, a, b, c, d):
            for T in isospins:
                if forbidden_reason(orb, a, b, c, d, J, T) is None:
                    yield (a, b, c, d, J, T)


# ------------------------------------------------------------------ surface delta interaction


def sdi_element(
    space: ModelSpace,
    a: int,
    b: int,
    c: int,
    d: int,
    J: int,
    T: int,
    strength: float = 1.0,
    *,
    orbit_norm: bool = False,
) -> float:
    """Surface delta interaction ``<ab; JT|V|cd; JT>`` (CoSMo's ``VDelta``, ``GenerateSDIINT``).

    ``V = -4 pi A delta(r1 - r2) delta(r1 - R0)`` with the radial integral replaced by
    ``(-1)^(n_a + n_b + n_c + n_d)`` (Lawson, *Theory of the Nuclear Shell Model*, p. 438):

        V = -A (-1)^(ja+jb+jc+jd) / (2J + 1) sqrt((2ja+1)(2jb+1)(2jc+1)(2jd+1)
            / ((1 + d_ab)(1 + d_cd))) [ (1 + (-1)^T)/2 <ja 1/2 jb 1/2|J 1><jc 1/2 jd 1/2|J 1>
            + (-1)^(lb + ld + jb - jd) (1 - (-1)^(J + T + lc + ld))/2
            <ja 1/2 jb -1/2|J 0><jc 1/2 jd -1/2|J 0> ]

    in units of ``strength`` ``A`` (MeV), the same for ``T = 0`` and ``T = 1`` as in CoSMo. CoSMo
    takes ``d_ab = 1`` for orbits of equal ``l`` and ``j`` (so also for 0s1/2 and 1s1/2); with
    ``orbit_norm`` only the same orbit counts, the normalization of the pair states.
    """
    orb = space.orbits
    oa, ob, oc, od = orb[a], orb[b], orb[c], orb[d]
    if (oa.l + ob.l + oc.l + od.l) % 2:
        return 0.0
    ja, jb, jc, jd = oa.j2, ob.j2, oc.j2, od.j2
    x = 0.0
    if T % 2 == 0:
        x = clebsch_gordan(ja, 1, jb, 1, 2 * J, 2) * clebsch_gordan(jc, 1, jd, 1, 2 * J, 2)
    y = 0.0
    if (T + J + oc.l + od.l) % 2:
        y = clebsch_gordan(ja, 1, jb, -1, 2 * J, 0) * clebsch_gordan(jc, 1, jd, -1, 2 * J, 0)
        if (ob.l + od.l + (jb - jd) // 2) % 2:
            y = -y
    v = float((ja + 1) * (jb + 1) * (jc + 1) * (jd + 1))
    same_ab = a == b if orbit_norm else (oa.l, ja) == (ob.l, jb)
    same_cd = c == d if orbit_norm else (oc.l, jc) == (od.l, jd)
    v /= (1 + same_ab) * (1 + same_cd)
    v = sqrt(v) * (x + y) / (2 * J + 1)
    if (ja + jb + jc + jd) // 2 % 2 == 0:
        v = -v
    if (oa.n + ob.n + oc.n + od.n) % 2:
        v = -v
    return strength * v


def sdi_tbme(
    space: ModelSpace, strength: float = 1.0, *, orbit_norm: bool = False
) -> dict[JTKey, float]:
    """Surface delta interaction TBMEs of all canonical keys (``sdi_element``)."""
    out: dict[JTKey, float] = {}
    for key in canonical_keys(space):
        v = sdi_element(space, *key, strength, orbit_norm=orbit_norm)
        if v != 0.0:
            out[key] = v
    return out


# ------------------------------------------------------------------ |r1 - r2|^k


@cache
def relative_rk(n1: int, n2: int, l: int, k: int) -> float:
    """``<n1 l| r^k |n2 l>`` for oscillator radial functions (b = 1, positive at the origin).

    Closed form from the Laguerre sums (CoSMo's ``r_to_the_k_HO_wavefunctions``): with
    ``R_nl = N_nl r^l L_n^(l+1/2)(r^2) exp(-r^2/2)`` and ``N_nl^2 = 2 n! / Gamma(n + l + 3/2)``,
    ``sum_pq (-1)^(p+q) c_p c_q Gamma(p + q + l + (k+3)/2) / 2``. Needs ``k > -(2l + 3)``.
    """
    if k <= -(2 * l + 3):
        msg = f"<r^{k}> diverges for l = {l}"
        raise ValueError(msg)
    lnorm = 0.5 * (log(2.0) + lgamma(n1 + 1) - lgamma(n1 + l + 1.5))
    lnorm += 0.5 * (log(2.0) + lgamma(n2 + 1) - lgamma(n2 + l + 1.5))

    def lcoef(n: int, q: int) -> float:
        return lgamma(n + l + 1.5) - lgamma(q + l + 1.5) - lgamma(q + 1) - lgamma(n - q + 1)

    total = 0.0
    for p in range(n2 + 1):
        for q in range(n1 + 1):
            t = exp(lnorm + lcoef(n2, p) + lcoef(n1, q) + lgamma(p + q + l + (k + 3) / 2))
            total += -t if (p + q) % 2 else t
    return 0.5 * total


Amplitudes = dict[tuple[int, int, int, int, int], list[tuple[int, float]]]


def _pair_amplitudes(oa: Orbit, ob: Orbit, J: int) -> Amplitudes:
    """``<(la lb) lam, S; J | ja jb; J> <n l, N L; lam | na la, nb lb; lam>`` by (lam, S, l, N, L).

    The LS-jj coefficient is ``sqrt((2ja+1)(2jb+1)(2lam+1)(2S+1)) {la lb lam; 1/2 1/2 S; ja jb J}``;
    each entry lists ``(n, amplitude)`` of the relative states.
    """
    out: Amplitudes = {}
    energy = 2 * oa.n + oa.l + 2 * ob.n + ob.l
    for lam in range(abs(oa.l - ob.l), oa.l + ob.l + 1):
        for S in (0, 1):
            ls = ninej(2 * oa.l, 2 * ob.l, 2 * lam, 1, 1, 2 * S, oa.j2, ob.j2, 2 * J)
            if ls == 0.0:
                continue
            ls *= sqrt((oa.j2 + 1) * (ob.j2 + 1) * (2 * lam + 1) * (2 * S + 1))
            for l in range(energy + 1):
                for L in range(abs(lam - l), min(lam + l, energy - l) + 1):
                    for N in range((energy - l - L) // 2 + 1):
                        if (energy - l - L - 2 * N) % 2:
                            continue
                        n = (energy - l - L - 2 * N) // 2
                        m = moshinsky(n, l, N, L, oa.n, oa.l, ob.n, ob.l, lam)
                        if m != 0.0:
                            out.setdefault((lam, S, l, N, L), []).append((n, ls * m))
    return out


def rk_element(
    space: ModelSpace,
    k: int,
    a: int,
    b: int,
    c: int,
    d: int,
    J: int,
    T: int,
    amplitudes: dict[tuple[int, int, int], Amplitudes] | None = None,
) -> float:
    """``<ab; JT| |r1 - r2|^k |cd; JT>`` in units of ``b^k`` (CoSMo's ``rToTheK_IT``).

    jj to LS by 9j symbols, then Talmi-Moshinsky brackets to relative and center-of-mass
    oscillator states; the operator is ``2^(k/2) r^k`` in the relative coordinate and the unit
    operator in the center of mass. Antisymmetry keeps relative states with ``l + S + T`` odd,
    each twice; pairs in one orbit bring ``1/sqrt2``. ``amplitudes`` caches
    ``_pair_amplitudes`` by ``(a, b, J)`` across calls.
    """
    orb = space.orbits
    cache_ = {} if amplitudes is None else amplitudes
    for key in ((a, b, J), (c, d, J)):
        if key not in cache_:
            cache_[key] = _pair_amplitudes(orb[key[0]], orb[key[1]], J)
    bra, ket = cache_[(a, b, J)], cache_[(c, d, J)]
    total = 0.0
    for (lam, S, l, N, L), amps in bra.items():
        if (l + S + T) % 2 == 0:
            continue
        other = ket.get((lam, S, l, N, L))
        if other is None:
            continue
        for n, x in amps:
            for n2, y in other:
                total += x * y * relative_rk(n, n2, l, k)
    norm = 2.0 * sqrt(2.0) ** k
    if a == b:
        norm /= sqrt(2.0)
    if c == d:
        norm /= sqrt(2.0)
    return norm * total


def _rk_dict(space: ModelSpace, k: int, isospins: tuple[int, ...]) -> dict[JTKey, float]:
    amplitudes: dict[tuple[int, int, int], Amplitudes] = {}
    out: dict[JTKey, float] = {}
    for key in canonical_keys(space, isospins):
        v = rk_element(space, k, *key, amplitudes=amplitudes)
        if v != 0.0:
            out[key] = v
    return out


def rk_tbme(space: ModelSpace, k: int) -> dict[JTKey, float]:
    """``|r1 - r2|^k`` TBMEs (units ``b^k``) of all canonical keys; ``k = -1`` is Coulomb.

    Needs ``k >= -2`` (the relative s-wave integral diverges below).
    """
    if k < -2:
        msg = f"|r1 - r2|^{k} has no finite s-wave matrix elements (need k >= -2)"
        raise ValueError(msg)
    return _rk_dict(space, k, (0, 1))


def coulomb_pp(space: ModelSpace, e2_over_b: float) -> dict[TBMEKey, float]:
    """Coulomb ``e^2 / |r1 - r2|`` between protons: ``pp`` TBMEs in ``PNCoupledInteraction`` form.

    Normalized antisymmetrized ``<ab; J|V|cd; J>`` (the ``T = 1`` ones of ``rk_tbme(space,
    -1)`` times ``e2_over_b``), keys ``(a, b, c, d, J)`` canonical as ``to_pn``'s ``pp``; in MeV
    for ``e2_over_b = e^2 / b`` in MeV. To be added to ``pp`` only.
    """
    return {
        (a, b, c, d, J): e2_over_b * v
        for (a, b, c, d, J, _), v in _rk_dict(space, -1, (1,)).items()
    }


# ------------------------------------------------------------------ monopole pairing


def pairing_tbme(space: ModelSpace, g: float) -> dict[JTKey, float]:
    """Monopole pairing ``H = -G P+ P`` (isospin-invariant: pp, nn and pn T = 1).

    ``P+ = sum_a sqrt(2ja + 1)/2 [a+ a+]^(J=0) = sum_a sum_(m>0) (-1)^(ja - m) a+_m a+_-m``, so
    ``V_(J=0, T=1)(aa, bb) = -(G/2) sqrt((2ja + 1)(2jb + 1))``. In one j shell of
    ``Omega = (2j + 1)/2`` the energies are ``-(G/4)(n - v)(2 Omega - n - v + 2)`` (seniority
    ``v``); degenerate orbits act as one shell of ``Omega = sum_a (2ja + 1)/2``.
    """
    orb = space.orbits
    return {
        (a, a, b, b, 0, 1): -0.5 * g * sqrt((orb[a].j2 + 1) * (orb[b].j2 + 1))
        for a in range(len(orb))
        for b in range(a, len(orb))
    }


# ------------------------------------------------------------------ quadrupole-quadrupole


def qq_interaction(space: ModelSpace, chi: float) -> MSchemeInteraction:
    """``H = -chi Q.Q`` with ``Q_mu = r^2 Y_2mu`` (b = 1) the model-space one-body operator.

    ``Q.Q = sum_mu (-1)^mu Q_mu Q_-mu = sum_i (Q.Q)_i + 2 sum_(i<j) Q_i . Q_j``, same for pp, nn
    and pn, with the one-body part summed over the model-space orbits only, so that
    ``<psi|Q.Q|psi> = sum_mu |Q_mu psi|^2``. In one oscillator shell ``Q`` is Elliott's SU(3)
    quadrupole ``sqrt(5/16pi) Q^E``, and ``Q.Q = 5/(16 pi) (4 C2 - 3 L^2)``.

    Raises
    ------
    ValueError
        If the one-body part ``(Q.Q)_i`` connects different orbits (orbits of equal l and j,
        e.g. 0s1/2 and 1s1/2 in spsdpf).
    """
    tensor = e2(space, 1.0, 1.0)
    q = {mu: tensor.matrices(2 * mu)[0] for mu in range(-2, 3)}
    one = sum(((-1.0) ** mu * q[mu] @ q[-mu] for mu in range(-2, 3)), np.zeros_like(q[0]))
    diag = np.diag(one).copy()
    off = float(np.abs(one - np.diag(diag)).max())
    if off > ONE_BODY_TOL:
        msg = (
            f"{space.name}: the one-body part of Q.Q connects different orbits (largest "
            f"off-diagonal {off:.2e}); spaces with two orbits of equal l and j are not supported"
        )
        raise ValueError(msg)
    F = 2.0 * sum(
        ((-1.0) ** mu * np.einsum("ac,bd->abcd", q[mu], q[-mu]) for mu in range(-2, 3)),
        np.zeros((space.n_morbits,) * 4),
    )
    return _pair_interaction(space, -chi * diag, -chi * F)
