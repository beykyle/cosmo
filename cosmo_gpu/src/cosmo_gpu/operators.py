"""One-body spherical tensor operators, reduced matrix elements and transition strengths.

Conventions
-----------
* Single-particle states couple ``j = l + s`` (l first) and harmonic-oscillator radial functions
  are positive at the origin, as in KSHELL (``sp_matrix_element.f90``, ``harmonic_oscillator.f90``).
  Single-particle m-scheme matrices are built directly from Clebsch-Gordan sums over
  ``|l m_l> |s m_s>``, so no reduced-matrix-element phase formula is involved.
* Wigner-Eckart (Edmonds): ``<J_f M_f|T^k_q|J_i M_i> = (-1)^(J_f - M_f) (J_f k J_i; -M_f q M_i)
  <f||T^k||i>``. ``B(k; i -> f) = |<f||T^k||i>|^2 / (2 J_i + 1)``.
* Spectroscopic factor for adding a nucleon in orbit ``j``:
  ``S = |<f||a+_j||i>|^2 / (2 J_f + 1)``.
* Lengths are in units of the oscillator length ``b`` (E2 in ``e^2 b^4``), magnetic moments in
  ``mu_N``. All angular momenta are doubled (``j2``, ``m2``, ``k2``, ``q2``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import pi, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy import integrate
from scipy.special import eval_genlaguerre, gammaln

from cosmo_gpu.angular import (
    ang_component,
    clebsch_gordan,
    gaunt,
    jplus_coefficient,
    ls_matrix,
    same_spin,
    wigner_eckart,
)
from cosmo_gpu.basis import MBasis
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.onthefly import OnTheFlyOperator, jplus_operator
from cosmo_gpu.operator_tables import (
    CX_NP,
    CX_PN,
    one_body_tables,
    transfer_tables,
)

THREEJ_MIN = 1e-8
ZERO = 1e-14


@cache
def ho_radial(n1: int, l1: int, n2: int, l2: int, power: int) -> float:
    """``<n1 l1| r^power |n2 l2>`` for HO radial functions with b = 1, positive at the origin."""

    def norm(n: int, l: int) -> float:
        return sqrt(2.0 * np.exp(gammaln(n + 1) - gammaln(n + l + 1.5)))

    def rad(r: float, n: int, l: int) -> float:
        lag = float(eval_genlaguerre(n, l + 0.5, r * r))
        return float(norm(n, l) * r**l * lag * np.exp(-r * r / 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", integrate.IntegrationWarning)
        val, _ = integrate.quad(
            lambda r: rad(r, n1, l1) * rad(r, n2, l2) * r ** (power + 2),
            0.0,
            np.inf,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=200,
        )
    # an integral that vanishes exactly (e.g. <0s|r|1p>) cannot meet the relative tolerance:
    # quad's round-off warning is then expected; any other warning is passed on
    for w in caught:
        if abs(val) > 1e-10 or not issubclass(w.category, integrate.IntegrationWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return float(val)


# ------------------------------------------------------------------ operator definitions


def _same_shell(space: ModelSpace) -> Callable[[int, int], float]:
    """Radial factor 1 between orbits of the same n and l, else 0 (l and s operators)."""
    orb = space.orbits
    return lambda a, b: 1.0 if (orb[a].n, orb[a].l) == (orb[b].n, orb[b].l) else 0.0


def _spin_matrix(space: ModelSpace, q: int) -> NDArray[np.float64]:
    """m-scheme matrix of the spherical component ``s_q`` of the nucleon spin."""
    return ls_matrix(
        space,
        lambda la, ma, lb, mb: 1.0 if (la == lb and ma == mb) else 0.0,
        lambda sa, sb: ang_component(0.5, sa / 2, sb / 2, q),
        _same_shell(space),
    )


@dataclass(frozen=True)
class Tensor:
    """A one-body spherical tensor of rank ``k2/2`` and parity ``parity``.

    ``matrices(q2)`` returns the single-particle m-scheme matrices of component ``q2`` as
    ``(proton part, neutron part)`` for particle-conserving operators, or the single matrix
    ``M[c, a]`` of ``a+_c a_a`` across species for charge exchange (``kind`` "cx_pn": proton
    created, neutron annihilated; "cx_np" the reverse).
    """

    name: str
    k2: int
    parity: int
    kind: str  # "conserving", "cx_pn" or "cx_np"
    matrices: Callable[[int], tuple[NDArray[np.float64], NDArray[np.float64]]]


def e2(space: ModelSpace, e_p: float, e_n: float) -> Tensor:
    """Electric quadrupole ``e r^2 Y_2`` with effective charges, lengths in units of b."""

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        q = q2 // 2
        orb = space.orbits

        def radial(a: int, b: int) -> float:
            if (orb[a].l + orb[b].l) % 2:
                return 0.0
            return ho_radial(orb[a].n, orb[a].l, orb[b].n, orb[b].l, 2)

        base = ls_matrix(
            space,
            lambda la, ma, lb, mb: gaunt(la, ma, 2, q, lb, mb),
            same_spin,
            radial,
        )
        return e_p * base, e_n * base

    return Tensor("E2", 4, 1, "conserving", mats)


def m1(space: ModelSpace, gl_p: float, gs_p: float, gl_n: float, gs_n: float) -> Tensor:
    """Magnetic dipole ``sqrt(3/4pi) (g_l l + g_s s)`` in mu_N."""

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        q = q2 // 2
        lmat = ls_matrix(
            space,
            lambda la, ma, lb, mb: ang_component(la, ma, mb, q) if la == lb else 0.0,
            same_spin,
            _same_shell(space),
        )
        smat = _spin_matrix(space, q)
        f = sqrt(3 / (4 * pi))
        return f * (gl_p * lmat + gs_p * smat), f * (gl_n * lmat + gs_n * smat)

    return Tensor("M1", 2, 1, "conserving", mats)


def _radial_power(space: ModelSpace, power: int) -> Callable[[int, int], float]:
    """``<a|r^power|b>`` (b = 1) beside ``Y_power``: 0 unless ``l_a + power + l_b`` is even.

    Power 0 gives exactly 1 or 0 (orthonormal radial functions).
    """
    orb = space.orbits
    if power == 0:
        return _same_shell(space)

    def radial(a: int, b: int) -> float:
        if (orb[a].l + orb[b].l + power) % 2:
            return 0.0
        return ho_radial(orb[a].n, orb[a].l, orb[b].n, orb[b].l, power)

    return radial


def electric(space: ModelSpace, lam: int, e_p: float, e_n: float) -> Tensor:
    """Electric multipole ``e r^lam Y_lam`` (Bohr-Mottelson 3C-33), lengths in units of b.

    Parity ``(-1)^lam``; ``electric(space, 2, ...)`` is ``e2``.
    """
    if lam < 1:
        msg = f"an electric multipole needs lambda >= 1, not {lam}"
        raise ValueError(msg)
    radial = _radial_power(space, lam)

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        q = q2 // 2
        base = ls_matrix(
            space,
            lambda la, ma, lb, mb: gaunt(la, ma, lam, q, lb, mb),
            same_spin,
            radial,
        )
        return e_p * base, e_n * base

    return Tensor(f"E{lam}", 2 * lam, -1 if lam % 2 else 1, "conserving", mats)


def magnetic(
    space: ModelSpace, lam: int, gl_p: float, gs_p: float, gl_n: float, gs_n: float
) -> Tensor:
    """Magnetic multipole of Bohr-Mottelson 3C-36 in mu_N (lengths in units of b).

    ``M(lam, mu) = (g_s s + 2 g_l l / (lam + 1)) . grad(r^lam Y_lam,mu)``. With
    ``grad(r^lam Y_lam,mu) = sqrt(lam (2 lam + 1)) r^(lam - 1) [Y_(lam-1) x e]^lam_mu`` (the
    vector spherical harmonic; ``l . grad f = grad f . l`` since ``sum_i [l_i, d_i f] = 0``)
    this is ``sqrt(lam (2 lam + 1)) r^(lam - 1) [Y_(lam-1) x V]^lam_mu`` with
    ``V = g_s s + 2 g_l l / (lam + 1)``, built from Clebsch-Gordan sums over the components.
    Parity ``(-1)^(lam + 1)``; ``magnetic(space, 1, ...)`` is ``m1`` to rounding.
    """
    if lam < 1:
        msg = f"a magnetic multipole needs lambda >= 1, not {lam}"
        raise ValueError(msg)
    radial = _radial_power(space, lam - 1)
    f = sqrt(lam * (2 * lam + 1))
    cl = 2.0 / (lam + 1)

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        mu = q2 // 2
        lsum = np.zeros((space.n_morbits, space.n_morbits))
        ssum = np.zeros_like(lsum)
        for q in (-1, 0, 1):
            m = mu - q
            cg = clebsch_gordan(2 * (lam - 1), 2 * m, 2, 2 * q, 2 * lam, 2 * mu)
            if abs(m) > lam - 1 or cg == 0.0:
                continue

            def y_l(la: int, ma: int, lb: int, mb: int, m: int = m, q: int = q) -> float:
                # <la ma| Y_(lam-1, m) l_q |lb mb>, l_q first raising mb to mb + q
                if abs(mb + q) > lb:
                    return 0.0
                return gaunt(la, ma, lam - 1, m, lb, mb + q) * ang_component(lb, mb + q, mb, q)

            def y_only(la: int, ma: int, lb: int, mb: int, m: int = m) -> float:
                return gaunt(la, ma, lam - 1, m, lb, mb)

            def s_q(sa: int, sb: int, q: int = q) -> float:
                return ang_component(0.5, sa / 2, sb / 2, q)

            lsum += cg * ls_matrix(space, y_l, same_spin, radial)
            ssum += cg * ls_matrix(space, y_only, s_q, radial)
        return f * (cl * gl_p * lsum + gs_p * ssum), f * (cl * gl_n * lsum + gs_n * ssum)

    return Tensor(f"M{lam}", 2 * lam, 1 if lam % 2 else -1, "conserving", mats)


def gamow_teller(space: ModelSpace, direction: str) -> Tensor:
    """``sigma tau``: "n->p" (beta-minus, ``a+_p a_n``) or "p->n" (beta-plus, ``a+_n a_p``)."""
    if direction not in ("n->p", "p->n"):
        msg = "direction must be 'n->p' or 'p->n'"
        raise ValueError(msg)

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        sigma = 2.0 * _spin_matrix(space, q2 // 2)
        return sigma, sigma

    return Tensor("GT", 2, 1, "cx_pn" if direction == "n->p" else "cx_np", mats)


def fermi(space: ModelSpace, direction: str) -> Tensor:
    """Fermi operator ``tau`` (rank 0): "n->p" (``a+_p a_n``) or "p->n" (``a+_n a_p``)."""
    if direction not in ("n->p", "p->n"):
        msg = "direction must be 'n->p' or 'p->n'"
        raise ValueError(msg)

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        one = np.eye(space.n_morbits)
        return one, one

    return Tensor("F", 0, 1, "cx_pn" if direction == "n->p" else "cx_np", mats)


def number(space: ModelSpace, orbit: int, proton: bool) -> Tensor:
    """Occupation of orbit ``orbit`` (position in ``space.orbits``) for one species."""

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        d = (space.morb_orbit == orbit).astype(np.float64)
        z = np.zeros(space.n_morbits)
        return (np.diag(d), np.diag(z)) if proton else (np.diag(z), np.diag(d))

    return Tensor(f"N{orbit}{'p' if proton else 'n'}", 0, 1, "conserving", mats)


def coupled_density(space: ModelSpace, a: int, b: int, k2: int, proton: bool) -> Tensor:
    """Return the unit tensor ``[a+_a ~a_b]^k`` with ``~a_(b m) = (-1)^(j_b + m) a_(b, -m)``."""
    orb = space.orbits
    ja, jb = orb[a].j2, orb[b].j2
    parity = orb[a].parity * orb[b].parity

    def mats(q2: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        M = np.zeros((space.n_morbits, space.n_morbits))
        for x in np.flatnonzero(space.morb_orbit == a):
            ma = int(space.morb_m2[x])
            for y in np.flatnonzero(space.morb_orbit == b):
                m_annih = int(space.morb_m2[y])  # a_(b, m') with m' = -mb
                mb = -m_annih
                phase = -1.0 if ((jb + mb) // 2) % 2 else 1.0
                M[x, y] = clebsch_gordan(ja, ma, jb, mb, k2, q2) * phase
        Z = np.zeros_like(M)
        return (M, Z) if proton else (Z, M)

    return Tensor(f"[{a}x{b}]^{k2 / 2:g}", k2, parity, "conserving", mats)


# ------------------------------------------------------------------ many-body matrices


@dataclass(frozen=True)
class State:
    """An eigenvector with its basis and doubled angular momentum."""

    vector: NDArray[np.float64]
    basis: MBasis
    j2: int


def tensor_operator(op: Tensor, q2: int, dst: MBasis, src: MBasis) -> OnTheFlyOperator:
    """Return component ``q2`` of ``op`` from ``src`` to ``dst``.

    Applied on the fly from operator tables (``one_body_tables``; ``transfer_tables`` for
    charge exchange): no stored matrix.
    """
    mp, mn = op.matrices(q2)
    if op.kind == "conserving":
        p_terms = [(int(c), int(a), float(mp[c, a])) for c, a in np.argwhere(np.abs(mp) > ZERO)]
        n_terms = [(int(c), int(a), float(mn[c, a])) for c, a in np.argwhere(np.abs(mn) > ZERO)]
        return OnTheFlyOperator(one_body_tables(dst, src, p_terms, n_terms))
    kind = CX_PN if op.kind == "cx_pn" else CX_NP
    idx = np.argwhere(np.abs(mp) > ZERO).astype(np.int32)
    return OnTheFlyOperator(
        transfer_tables(dst, src, kind, idx[:, 0], idx[:, 1], mp[idx[:, 0], idx[:, 1]])
    )


def _choose_components(k2: int, i: State, f: State) -> tuple[int, int, int, float]:
    """Pick ladder steps (i, f) and q2 with the largest 3j symbol; return (di, df, q2, WE).

    ``WE`` is the Wigner-Eckart factor ``<J_f M_f|T^k_q|J_i M_i> / <f||T^k||i>`` there.

    Only J+ ladders exist, so each state can be raised by up to (J - M) steps. The fewest
    total steps that reach a non-vanishing component win; among those, the largest 3j.
    """
    ni = (i.j2 - i.basis.m2) // 2  # J+ steps available to each state
    nf = (f.j2 - f.basis.m2) // 2
    best: tuple[int, int, int, float] | None = None
    for total in range(max(ni, 0) + max(nf, 0) + 1):
        for di in range(max(0, total - nf), min(total, ni) + 1):
            df = total - di
            mi, mf = i.basis.m2 + 2 * di, f.basis.m2 + 2 * df
            q2 = mf - mi
            if abs(q2) > k2 or abs(mi) > i.j2 or abs(mf) > f.j2 or (k2 - q2) % 2:
                continue
            w = wigner_eckart(f.j2, k2, i.j2, mf, q2, mi)
            if abs(w) > THREEJ_MIN and (best is None or abs(w) > abs(best[3])):
                best = (di, df, q2, w)
        if best is not None:
            return best
    msg = "no non-zero Wigner-Eckart component found (selection rule forbids it?)"
    raise ValueError(msg)


BasisKey = tuple[int, int, int, int, int, int]


def _basis_key(b: MBasis) -> BasisKey:
    return (b.m2, b.parity, id(b.protons), id(b.neutrons), id(b.truncation), b.dim)


class MatrixCache:
    """Operator components and J+ operators, reused across reduced matrix elements.

    Keys identify a basis by its M, parity, species bases, truncation and dimension (bases
    rebuilt from the same parts are identical). Each entry keeps its bases alive, so the
    ``id`` values in its key cannot be reused by other objects. Use one cache per operator.
    """

    def __init__(self) -> None:
        self._ops: dict[tuple[int, ...], tuple[MBasis, MBasis, OnTheFlyOperator]] = {}
        self._jp: dict[BasisKey, tuple[MBasis, OnTheFlyOperator, MBasis]] = {}
        # raised states and T|i>, by the id of the vector they came from (kept alive here)
        self._up: dict[tuple[int, int], tuple[State, State]] = {}
        self._applied: dict[tuple[int, int, BasisKey], tuple[State, NDArray[np.float64]]] = {}

    def raised(self, state: State, steps: int) -> State:
        """``state`` raised by ``steps`` J+ ladders, computed once.

        Each ladder is ``|J M+1> = J+ |J M> / sqrt(J(J+1) - M(M+1))``.
        """
        if steps == 0:
            return state
        key = (id(state.vector), steps)
        hit = self._up.get(key)
        if hit is None:
            below = self.raised(state, steps - 1)
            j2, m2 = below.j2, below.basis.m2
            norm = jplus_coefficient(j2, m2)
            if norm == 0.0:
                msg = f"cannot raise M = {m2 / 2:g} for J = {j2 / 2:g}"
                raise ValueError(msg)
            jp, up = self.jplus(below.basis)
            hit = (state, State(np.asarray(jp @ below.vector) / norm, up, j2))
            self._up[key] = hit
        return hit[1]

    def applied(
        self, q2: int, dst: MBasis, state: State, op: OnTheFlyOperator
    ) -> NDArray[np.float64]:
        """``T_q |state>`` into ``dst``, computed once per (state, q2, dst)."""
        key = (id(state.vector), q2, _basis_key(dst))
        hit = self._applied.get(key)
        if hit is None:
            hit = (state, np.asarray(op @ state.vector))
            self._applied[key] = hit
        return hit[1]

    def operator(
        self,
        q2: int,
        dst: MBasis,
        src: MBasis,
        build: Callable[[int, MBasis, MBasis], OnTheFlyOperator],
    ) -> OnTheFlyOperator:
        """Component ``q2`` from ``src`` to ``dst``, built once."""
        key = (q2, *_basis_key(dst), *_basis_key(src))
        hit = self._ops.get(key)
        if hit is None:
            hit = (dst, src, build(q2, dst, src))
            self._ops[key] = hit
        return hit[2]

    def jplus(self, basis: MBasis) -> tuple[OnTheFlyOperator, MBasis]:
        """J+ from ``basis`` and the 2M + 2 basis, built once per basis."""
        key = _basis_key(basis)
        hit = self._jp.get(key)
        if hit is None:
            jp = jplus_operator(basis)
            hit = (basis, jp, jp.tables.dst)
            self._jp[key] = hit
        return hit[1], hit[2]


def reduced_matrix_element(
    i: State,
    f: State,
    component: Callable[[int, MBasis, MBasis], OnTheFlyOperator],
    k2: int,
    cache: MatrixCache | None = None,
) -> float:
    """``<f||T^k||i>`` from one m-scheme matrix element, using ladders when needed.

    ``component(q2, dst, src)`` returns ``T^k_q`` between two bases as an operator;
    ``cache`` (one per operator, reused across calls if given) keeps those operators, the J+
    ladders and ``T|i>``.
    """
    cache = cache or MatrixCache()
    di, df, q2, we = _choose_components(k2, i, f)
    ii, ff = cache.raised(i, di), cache.raised(f, df)
    mat = cache.operator(q2, ff.basis, ii.basis, component)
    return float(ff.vector @ cache.applied(q2, ff.basis, ii, mat)) / we


def tensor_rme(op: Tensor, i: State, f: State, cache: MatrixCache | None = None) -> float:
    """``<f||op||i>`` for a one-body tensor (conserving or charge exchange)."""
    return reduced_matrix_element(
        i, f, lambda q2, d, s: tensor_operator(op, q2, d, s), op.k2, cache
    )


def transition_strength(op: Tensor, i: State, f: State, cache: MatrixCache | None = None) -> float:
    """``B(op; i -> f) = |<f||op||i>|^2 / (2 J_i + 1)``; 0 if a selection rule forbids it."""
    if abs(f.j2 - i.j2) > op.k2 or f.j2 + i.j2 < op.k2:
        return 0.0
    if f.basis.parity * i.basis.parity != op.parity:
        return 0.0
    return tensor_rme(op, i, f, cache) ** 2 / (i.j2 + 1)


def expectation(op: Tensor, s: State) -> float:
    """``<psi|T^0_0|psi>`` for a rank-0 conserving operator (e.g. an occupation number)."""
    if op.k2 != 0 or op.kind != "conserving":
        msg = "expectation needs a rank-0 particle-conserving operator"
        raise ValueError(msg)
    return float(s.vector @ (tensor_operator(op, 0, s.basis, s.basis) @ s.vector))


def static_moment(op: Tensor, s: State, cache: MatrixCache | None = None) -> float:
    """``<J M=J|T^k_0|J M=J>`` of a particle-conserving tensor in the state ``s``.

    Wigner-Eckart times ``<s||T^k||s>``; 0 if ``k > 2J`` or ``op`` changes parity. Physical
    moments add a prefactor: ``Q = sqrt(16 pi / 5) <E2_0>``, ``mu = sqrt(4 pi / 3) <M1_0>``.
    """
    if op.kind != "conserving":
        msg = "a static moment needs a particle-conserving operator"
        raise ValueError(msg)
    if op.parity != 1 or op.k2 > 2 * s.j2:
        return 0.0
    w = wigner_eckart(s.j2, op.k2, s.j2, s.j2, 0, s.j2)
    if abs(w) < THREEJ_MIN:
        return 0.0
    return w * tensor_rme(op, s, s, cache)
