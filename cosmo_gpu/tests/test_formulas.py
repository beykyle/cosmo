"""Formula-built interactions (``formulas``) against analytic and independent results."""

from __future__ import annotations

from itertools import permutations
from math import pi, sqrt

import numpy as np
import pytest
import scipy.linalg as sla
from scipy import integrate
from scipy.special import eval_genlaguerre, gammaln

from cosmo_gpu.angular import clebsch_gordan, gaunt, sixj, wigner_eckart
from cosmo_gpu.basis import build_basis
from cosmo_gpu.center_of_mass import _pair_interaction, j2_interaction, position_matrices
from cosmo_gpu.formulas import (
    canonical_keys,
    coulomb_pp,
    pairing_tbme,
    qq_interaction,
    relative_rk,
    rk_element,
    rk_tbme,
    sdi_element,
    sdi_tbme,
)
from cosmo_gpu.interaction import (
    CoupledInteraction,
    JTKey,
    MSchemeInteraction,
    canonical,
    to_mscheme,
)
from cosmo_gpu.modelspace import ModelSpace, Orbit, load_model_space
from cosmo_gpu.operator_tables import expand_to_csr, hamiltonian_tables
from cosmo_gpu.operators import e2, ho_radial, tensor_operator


@pytest.fixture(scope="module")
def sd() -> ModelSpace:
    return load_model_space("sd")


@pytest.fixture(scope="module")
def psd() -> ModelSpace:
    return load_model_space("psd")


def _pos(space: ModelSpace, name: str) -> int:
    return next(i for i, o in enumerate(space.orbits) if o.name == name)


def _dense(
    space: ModelSpace,
    inter: MSchemeInteraction,
    z: int,
    n: int,
    parity: int | None = None,
    m2: int | None = None,
) -> np.ndarray:
    b = build_basis(space, z, n, m2=m2, parity=parity)
    return np.asarray(expand_to_csr(hamiltonian_tables(b, inter)).toarray())


def _coupled(space: ModelSpace, tbme: dict[JTKey, float]) -> MSchemeInteraction:
    return to_mscheme(CoupledInteraction(space, np.zeros(space.n_orbits), tbme))


# ------------------------------------------------------------------ |r1 - r2|^k


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("k", [-2, -1, 1, 2, 3])
def test_relative_radial_integral_matches_quadrature(k):
    for l in range(4):
        for n1 in range(4):
            for n2 in range(4):
                ref = ho_radial(n1, l, n2, l, k)
                assert relative_rk(n1, n2, l, k) == pytest.approx(ref, abs=1e-11)


@pytest.mark.parametrize("name", ["sd", "psd"])
def test_r_squared_equals_one_body_pieces(name):
    """|r1 - r2|^2 = r1^2 + r2^2 - 2 r1.r2, the right side from one-body matrices (r^2 by
    quadrature, r_q = r C^1_q from ``position_matrices``): many-body matrices agree to 1e-12.
    The r1.r2 part changes the relative l by one unit, so this checks the bracket phases."""
    space = load_model_space(name)
    inter = _coupled(space, rk_tbme(space, 2))
    orb, mo, m2 = space.orbits, space.morb_orbit, space.morb_m2
    r2 = np.array(
        [
            [
                ho_radial(orb[a].n, orb[a].l, orb[c].n, orb[c].l, 2)
                if (orb[a].l, orb[a].j2) == (orb[c].l, orb[c].j2)
                else 0.0
                for c in mo
            ]
            for a in mo
        ]
    ) * np.equal.outer(m2, m2)
    eye = np.eye(space.n_morbits)
    F = np.einsum("ac,bd->abcd", r2, eye) + np.einsum("ac,bd->abcd", eye, r2)
    R = position_matrices(space)
    for iq, q in enumerate((-1, 0, 1)):
        F -= 2.0 * (-1) ** q * np.einsum("ac,bd->abcd", R[iq], R[2 - iq])
    ref = _pair_interaction(space, np.zeros(space.n_morbits), F)
    parities = (1,) if name == "sd" else (1, -1)
    for z, n in ((1, 1), (0, 2), (2, 1)):
        for p in parities:
            A = _dense(space, inter, z, n, parity=p)
            B = _dense(space, ref, z, n, parity=p)
            assert np.abs(B).max() > 1.0
            np.testing.assert_allclose(A, B, rtol=0, atol=1e-12)


def _radial(n: int, l: int):
    norm = sqrt(2.0 * np.exp(gammaln(n + 1) - gammaln(n + l + 1.5)))
    return lambda r: norm * r**l * float(eval_genlaguerre(n, l + 0.5, r * r)) * np.exp(-r * r / 2)


def _slater(oa: Orbit, ob: Orbit, oc: Orbit, od: Orbit, k: int) -> float:
    """Slater integral ``int int R_a R_c(r1) R_b R_d(r2) r_<^k / r_>^(k+1) r1^2 r2^2 dr1 dr2``."""
    ra, rb, rc, rd = (_radial(o.n, o.l) for o in (oa, ob, oc, od))
    opts = {"epsabs": 1e-14, "epsrel": 1e-12, "limit": 200}

    def g(r: float) -> float:
        return float(rb(r) * rd(r)) * r * r

    def potential(r1: float) -> float:
        inner = float(integrate.quad(lambda r: g(r) * r**k, 0.0, r1, **opts)[0])
        outer = float(integrate.quad(lambda r: g(r) / r ** (k + 1), r1, np.inf, **opts)[0])
        return inner / r1 ** (k + 1) + outer * r1**k

    f = integrate.quad(lambda r: ra(r) * rc(r) * r * r * potential(r), 0.0, np.inf, **opts)
    return float(f[0])


def _reduced_ck(oa: Orbit, oc: Orbit, k: int) -> float:
    """``<a||C^k||c>`` (Edmonds) from m-scheme matrix elements over ``|l m_l>|s m_s>``."""
    best, value = 0.0, 0.0
    for ma in range(-oa.j2, oa.j2 + 1, 2):
        for mc in range(-oc.j2, oc.j2 + 1, 2):
            q2 = ma - mc
            if abs(q2) > 2 * k:
                continue
            we = wigner_eckart(oa.j2, 2 * k, oc.j2, ma, q2, mc)
            if abs(we) <= abs(best):
                continue
            me = 0.0
            for ms in (-1, 1):
                mla, mlc = ma - ms, mc - ms
                if abs(mla) > 2 * oa.l or abs(mlc) > 2 * oc.l:
                    continue
                me += (
                    clebsch_gordan(2 * oa.l, mla, 1, ms, oa.j2, ma)
                    * clebsch_gordan(2 * oc.l, mlc, 1, ms, oc.j2, mc)
                    * sqrt(4 * pi / (2 * k + 1))
                    * gaunt(oa.l, mla // 2, k, q2 // 2, oc.l, mlc // 2)
                )
            best, value = we, me / we
    return value


def _direct_coulomb(oa: Orbit, ob: Orbit, oc: Orbit, od: Orbit, J: int) -> float:
    """``<ab; J| 1/|r1 - r2| |cd; J>`` for product states (particle 1 in a and c), Edmonds 7.1.6:
    ``sum_k (-1)^(jc + jb + J) {J jb ja; k jc jd} <a||C^k||c> <b||C^k||d> R^k``."""
    total = 0.0
    for k in range(0, 8):
        x = _reduced_ck(oa, oc, k) * _reduced_ck(ob, od, k)
        if x == 0.0:
            continue
        six = sixj(2 * J, ob.j2, oa.j2, 2 * k, oc.j2, od.j2)
        if six == 0.0:
            continue
        phase = -1.0 if ((oc.j2 + ob.j2) // 2 + J) % 2 else 1.0
        total += phase * six * x * _slater(oa, ob, oc, od, k)
    return total


@pytest.mark.parametrize(
    ("name", "a", "b", "c", "d", "J"),
    [
        ("sd", "0d5", "0d5", "0d5", "0d5", 0),
        ("sd", "0d5", "0d5", "0d5", "0d5", 4),
        ("sd", "0d5", "1s1", "0d5", "1s1", 3),
        ("sd", "0d3", "0d5", "1s1", "0d5", 2),
        ("sd", "1s1", "1s1", "0d3", "0d3", 0),
        ("psd", "0p1", "1s1", "0p3", "0d5", 1),
        ("psd", "0p3", "0p3", "0d5", "1s1", 2),
    ],
)
def test_coulomb_matches_slater_integrals(name, a, b, c, d, J):
    """k = -1 against the multipole expansion with radial Slater integrals by quadrature,
    antisymmetrized for T = 1: ``(D(ab, cd) - (-1)^(jc + jd - J) D(ab, dc)) / sqrt(norms)``."""
    space = load_model_space(name)
    ia, ib, ic, id_ = (_pos(space, x) for x in (a, b, c, d))
    oa, ob, oc, od = (space.orbits[i] for i in (ia, ib, ic, id_))
    exch = -1.0 if ((oc.j2 + od.j2) // 2 - J) % 2 else 1.0
    ref = _direct_coulomb(oa, ob, oc, od, J) - exch * _direct_coulomb(oa, ob, od, oc, J)
    ref /= sqrt((1 + (ia == ib)) * (1 + (ic == id_)))
    got = rk_element(space, -1, ia, ib, ic, id_, J, 1)
    assert abs(ref) > 1e-3
    assert got == pytest.approx(ref, abs=1e-8)


def test_coulomb_pp_is_the_t1_part(sd):
    pp = coulomb_pp(sd, 1.44 / 1.8)
    pn = CoupledInteraction(sd, np.zeros(sd.n_orbits), rk_tbme(sd, -1)).to_pn()
    assert set(pp) == set(pn.pp)
    for key, v in pn.pp.items():
        assert pp[key] == pytest.approx(v * 1.44 / 1.8, abs=1e-14)


def _check_symmetries(space: ModelSpace, element, keys) -> None:
    """Every orbit order and bra-ket swap equals the canonical value times the canonical phase."""
    for a, b, c, d, J, T in keys:
        v = element(a, b, c, d, J, T)
        for p in permutations((a, b)):
            for q in permutations((c, d)):
                for (w, x), (y, z) in ((p, q), (q, p)):
                    _, phase = canonical(space.orbits, w, x, y, z, J, T)
                    assert element(w, x, y, z, J, T) == pytest.approx(phase * v, abs=1e-12)


@pytest.mark.parametrize("name", ["sd", "psd"])
def test_rk_and_sdi_symmetries(name):
    space = load_model_space(name)
    keys = list(canonical_keys(space))
    _check_symmetries(space, lambda *x: rk_element(space, -1, *x), keys)
    _check_symmetries(space, lambda *x: sdi_element(space, *x), keys)


def test_rk_refuses_divergent_powers(sd):
    with pytest.raises(ValueError, match="k >= -2"):
        rk_tbme(sd, -3)


# ------------------------------------------------------------------ SDI


@pytest.mark.parametrize("name", ["sd", "fp"])
def test_sdi_single_j_t1(name):
    """``<j^2 J|V|j^2 J>_(T=1) = -A (2j+1)^2 <j 1/2 j -1/2|J 0>^2 / (2 (2J+1))`` for even J
    (Brussaard and Glaudemans, *Shell-Model Applications in Nuclear Spectroscopy*, ch. 6);
    ``-A (2j+1)/2`` for J = 0."""
    space = load_model_space(name)
    tb = sdi_tbme(space, strength=0.7)
    for a, o in enumerate(space.orbits):
        assert tb[(a, a, a, a, 0, 1)] == pytest.approx(-0.7 * (o.j2 + 1) / 2, abs=1e-14)
        for J in range(0, o.j2 + 1, 2):
            cg = clebsch_gordan(o.j2, 1, o.j2, -1, 2 * J, 0)
            expect = -0.7 * (o.j2 + 1) ** 2 * cg**2 / (2 * (2 * J + 1))
            assert tb[(a, a, a, a, J, 1)] == pytest.approx(expect, abs=1e-14)


def test_sdi_normalization_of_same_lj_orbits():
    """Pairs of two orbits of equal l and j (0s1/2 1s1/2) are not normalized like pairs in one
    orbit: their element is twice the 0s1/2^2 one (same angular factors, even sum of n), while
    CoSMo's ``VDelta`` gives the same value for both (a CoSMo defect, not reproduced)."""
    space = load_model_space("spsdpf")
    s0, s1 = _pos(space, "0s1"), _pos(space, "1s1")
    same = sdi_element(space, s0, s0, s0, s0, 0, 1)
    assert same != 0.0
    assert sdi_element(space, s0, s1, s0, s1, 0, 1) == pytest.approx(2 * same, abs=1e-14)


# ------------------------------------------------------------------ pairing


def _seniority_energy(g: float, omega: float, n: int, v: int) -> float:
    return -(g / 4) * (n - v) * (2 * omega - n - v + 2)


def test_pairing_single_j_spectrum():
    """0f7/2 neutrons: every eigenvalue is the seniority energy, with the multiplicity of
    seniority-v states (M-dimension of v particles minus that of v - 2)."""
    space = load_model_space("f7")
    g = 0.37
    inter = _coupled(space, pairing_tbme(space, g))
    omega = (space.orbits[0].j2 + 1) / 2
    for n in range(2, 9):
        m2 = n % 2
        ev = sla.eigvalsh(_dense(space, inter, 0, n, m2=m2))

        def dim(v: int, m2: int = m2) -> int:
            return build_basis(space, 0, v, m2=m2).dim if v >= 0 else 0

        expect: list[float] = []
        for v in range(n % 2, min(n, 8 - n) + 1, 2):
            expect += [_seniority_energy(g, omega, n, v)] * (dim(v) - dim(v - 2))
        np.testing.assert_allclose(ev, np.sort(expect), rtol=0, atol=1e-10)


def test_pairing_degenerate_sd_quasispin(sd):
    """Degenerate sd orbits act as one shell of Omega = 6: ground energies of n neutrons."""
    g = 0.5
    inter = _coupled(sd, pairing_tbme(sd, g))
    for n in (2, 4, 6, 8):
        e0 = sla.eigvalsh(_dense(sd, inter, 0, n))[0]
        assert e0 == pytest.approx(_seniority_energy(g, 6.0, n, 0), abs=1e-10)


# ------------------------------------------------------------------ Q.Q


def test_qq_expectation_is_sum_of_squares(sd):
    """<psi|Q.Q|psi> = sum_mu |Q_mu psi|^2 with Q_mu = r^2 Y_2mu applied as a one-body tensor."""
    H = qq_interaction(sd, chi=-1.0)  # +Q.Q
    src = build_basis(sd, 2, 1)
    QQ = expand_to_csr(hamiltonian_tables(src, H)).toarray()
    np.testing.assert_allclose(QQ, QQ.T, atol=1e-12)
    rng = np.random.default_rng(3)
    psi = rng.standard_normal(src.dim)
    psi /= np.linalg.norm(psi)
    op = e2(sd, 1.0, 1.0)
    total = 0.0
    for q2 in range(-4, 5, 2):
        dst = build_basis(sd, 2, 1, m2=src.m2 + q2)
        phi = np.asarray(tensor_operator(op, q2, dst, src) @ psi)
        total += float(phi @ phi)
    assert float(psi @ QQ @ psi) == pytest.approx(total, abs=1e-12)


def test_qq_elliott_su3_band(sd):
    """20Ne with H = -chi Q.Q: Q = sqrt(5/16pi) Q^E (Elliott), Q^E.Q^E = 4 C2 - 3 L^2, so the
    (8,0) band (C2 = 88) has E(L) = -chi 5/(16 pi) (352 - 3 L(L+1)), L = 0, 2, ..., 8; the
    ground state is its L = 0 member."""
    chi = 0.3
    H = _dense(sd, qq_interaction(sd, chi), 2, 2)
    J2 = _dense(sd, j2_interaction(sd), 2, 2)
    assert H.shape == (640, 640)
    ev, vec = sla.eigh(H)
    for L in range(0, 9, 2):
        e = -chi * 5 / (16 * pi) * (352 - 3 * L * (L + 1))
        hit = np.flatnonzero(np.abs(ev - e) < 1e-9)
        assert len(hit) == 1, (L, e)
        v = vec[:, hit[0]]
        assert float(v @ J2 @ v) == pytest.approx(L * (L + 1), abs=1e-8)
    assert ev[0] == pytest.approx(-chi * 5 / (16 * pi) * 352, abs=1e-9)


def test_qq_refuses_two_orbits_of_equal_lj():
    with pytest.raises(ValueError, match="equal l and j"):
        qq_interaction(load_model_space("spsdpf"), 1.0)
