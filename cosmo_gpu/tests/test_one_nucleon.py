"""Stage 6b: one-nucleon strength from pivots, against the dense all-states results (5b)."""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.basis import build_basis
from cosmo_gpu.center_of_mass import j2_interaction
from cosmo_gpu.one_nucleon import Channel, _max_two_m, one_nucleon_strength
from cosmo_gpu.onthefly import OnTheFlyOperator, hamiltonian_operator
from cosmo_gpu.operators import State, expectation, number

from .reference_spectroscopy import Spectrum, addition_amplitudes, all_states
from .systems import build_system

N_INITIAL = 3


@cache
def _spectrum(nucleus: str) -> Spectrum:
    s = build_system(nucleus, "sd", "usdb")
    return all_states(s.basis, s.inter)


def _two_j(spins: np.ndarray) -> np.ndarray:
    return np.rint(2 * spins).astype(np.int64)


def _strength(
    src: Spectrum,
    dst: Spectrum,
    final_nucleus: str,
    n_i: int,
    *,
    proton: bool = False,
    vectors: np.ndarray | None = None,
    initial_j2: np.ndarray | None = None,
    **kw,
) -> list[Channel]:
    """Strength from the ``n_i`` lowest states of ``src`` (or ``vectors`` with ``initial_j2``)
    into ``dst``'s basis, with the usdb Hamiltonian of ``final_nucleus`` there."""
    inter = build_system(final_nucleus, "sd", "usdb").inter
    return one_nucleon_strength(
        dst.basis,
        src.basis,
        proton,
        src.vectors[:n_i] if vectors is None else vectors,
        _two_j(src.spins[:n_i]) if initial_j2 is None else initial_j2,
        lambda t: OnTheFlyOperator(t).matvec,
        hamiltonian_operator(dst.basis, inter).matvec,
        hamiltonian_operator(dst.basis, j2_interaction(dst.basis.space)).matvec,
        NumpyBackend(),
        initial_j2_matvec=hamiltonian_operator(src.basis, j2_interaction(src.basis.space)).matvec,
        **kw,
    )


def _add_neutron(low: Spectrum, high: Spectrum, n_i: int, **kw) -> list[Channel]:
    """Neutron addition from the ``n_i`` lowest states of ``low`` (20Ne) into ``high``'s basis
    (21Ne)."""
    return _strength(low, high, "21Ne", n_i, **kw)


def _run(lo: str, hi: str, proton: bool, add: bool, n_steps: int = 0) -> list[Channel]:
    """Every final state of the dense spectrum resolved, from the N_INITIAL lowest states."""
    a, b = (_spectrum(lo), _spectrum(hi)) if add else (_spectrum(hi), _spectrum(lo))
    final = hi if add else lo
    return _strength(
        a,
        b,
        final,
        N_INITIAL,
        proton=proton,
        n_steps=n_steps,
        final=b.vectors,
        final_j2=_two_j(b.spins),
    )


CASES = [("20Ne", "21Ne", False), ("20Ne", "21Na", True), ("21Ne", "22Ne", False)]


@pytest.mark.parametrize(("lo", "hi", "proton"), CASES)
def test_addition_matches_dense_amplitudes_and_sum_rule(lo, hi, proton):
    chans = _run(lo, hi, proton, add=True)
    low, high = _spectrum(lo), _spectrum(hi)
    space = low.basis.space
    for orb in range(space.n_orbits):
        ref = addition_amplitudes(space, orb, proton, low, high)  # (D_f, D_i)
        mine = [c for c in chans if c.orbit == orb]
        for i in range(N_INITIAL):
            got = np.zeros(len(high.energies))
            total = 0.0
            for c in (c for c in mine if c.initial == i):
                assert np.isfinite(c.scale)
                got += c.resolved
                total += c.total
                assert abs(c.remainder) < 1e-10 * max(1.0, c.total)  # every final state given
            np.testing.assert_allclose(got, ref[:, i], rtol=0, atol=1e-10)
            st = State(low.vectors[i], low.basis, round(2 * low.spins[i]))
            n_j = expectation(number(space, orb, proton), st)
            j2 = space.orbits[orb].j2
            assert total / (st.j2 + 1) == pytest.approx(j2 + 1 - n_j, abs=1e-10)


@pytest.mark.parametrize(("lo", "hi", "proton"), CASES[:2])
def test_removal_is_addition_reversed_and_closes_the_sum_rule(lo, hi, proton):
    """|<f||a~_j||i>|^2 = |<i||a+_j||f>|^2, and sum_f |<f||a~||i>|^2 / (2J_i + 1) = n_j."""
    chans = _run(lo, hi, proton, add=False)  # from the heavier nucleus down
    low, high = _spectrum(lo), _spectrum(hi)
    space = low.basis.space
    for orb in range(space.n_orbits):
        ref = addition_amplitudes(space, orb, proton, low, high)  # <i_high||a+||f_low>
        for i in range(N_INITIAL):
            got = np.zeros(len(low.energies))
            total = 0.0
            for c in (c for c in chans if c.orbit == orb and c.initial == i):
                got += c.resolved**2
                total += c.total
            np.testing.assert_allclose(got, ref[i, :] ** 2, rtol=0, atol=1e-10)
            amp = sum(c.resolved for c in chans if c.orbit == orb and c.initial == i)
            j2, ji2 = space.orbits[orb].j2, round(2 * high.spins[i])
            jf2 = np.rint(2 * low.spins).astype(int)
            sign = -((-1.0) ** ((j2 + ji2 - jf2) // 2))  # <f||a~||i> = -(-1)^(j+Ji-Jf) <i||a+||f>
            np.testing.assert_allclose(amp, sign * ref[i, :], rtol=0, atol=1e-10)
            st = State(high.vectors[i], high.basis, round(2 * high.spins[i]))
            n_j = expectation(number(space, orb, proton), st)
            assert total / (st.j2 + 1) == pytest.approx(n_j, abs=1e-10)


def test_strength_function_moments_match_the_dense_distribution():
    """Each J_f part's Lanczos weights reproduce the exact moments 0 .. 2N - 1."""
    n = 8
    chans = _run("20Ne", "21Ne", False, add=True, n_steps=n)
    high = _spectrum("21Ne")
    e = high.energies
    for c in chans:
        assert c.strength is not None
        exact = c.resolved**2  # reduced strength of every final state
        e0 = float(exact @ e / exact.sum())
        red = c.strength.weights * c.scale
        for k in range(2 * c.strength.n_steps):
            want = float(exact @ (e - e0) ** k)
            got = float(red @ (c.strength.energies - e0) ** k)
            assert got == pytest.approx(want, rel=1e-9, abs=1e-10 * exact.sum() * 10.0**k), k


def test_j_parts_sum_to_the_pivot_and_are_j_pure():
    from cosmo_gpu.operator_tables import CREATE_N, transfer_tables
    from cosmo_gpu.strength import split_by_j

    low, high = _spectrum("21Ne"), _spectrum("22Ne")
    space = low.basis.space
    k = int(np.flatnonzero((space.morb_orbit == 1) & (space.morb_m2 == -1))[0])  # d5/2, m = -1/2
    t = transfer_tables(high.basis, low.basis, CREATE_N, [k], [0], [1.0])
    p = OnTheFlyOperator(t).matvec(low.vectors[:4])
    j2op = hamiltonian_operator(high.basis, j2_interaction(space))
    ji2 = _two_j(low.spins[:4])
    n_values = np.array([len(range(abs(x - 5), x + 6, 2)) for x in ji2])
    hb = high.basis
    split = split_by_j(j2op.matvec, p, NumpyBackend(), n_values, (abs(hb.m2), _max_two_m(hb)))
    for r in range(4):
        parts = split.vectors[split.owner == r]
        np.testing.assert_allclose(parts.sum(axis=0), p[r], rtol=0, atol=1e-12)
    jf2 = np.rint(2 * high.spins)  # each part against the exact one from the dense solve
    for r in range(4):
        c = high.vectors @ p[r]
        for v, j2 in zip(split.vectors[split.owner == r], split.j2[split.owner == r], strict=True):
            exact = (c * (jf2 == j2)) @ high.vectors
            assert np.linalg.norm(v - exact) < 1e-12 * max(1.0, np.linalg.norm(exact))


def test_impure_initial_states_near_band_termination():
    """19O (3 neutrons) to 20O: J_i x j reaches past 20O's largest J. Initial states from
    Lanczos carry J impurity (here 1e-8 added by hand); the parts must still close."""
    low, high = _spectrum("19O"), _spectrum("20O")
    rng = np.random.default_rng(4)
    vecs = low.vectors[:6] + 1e-8 * rng.standard_normal((6, low.basis.dim))
    vecs /= np.linalg.norm(vecs, axis=1)[:, None]
    ji2 = _two_j(low.spins[:6])
    assert ji2.max() >= 9  # a 9/2+ among them: 9/2 + 5/2 = 7 > J_max(20O)
    chans = _strength(low, high, "20O", 6, vectors=vecs, initial_j2=ji2)
    space = low.basis.space
    for i in range(6):
        st = State(vecs[i], low.basis, int(ji2[i]))
        for orb in range(space.n_orbits):
            total = sum(c.total for c in chans if c.orbit == orb and c.initial == i)
            want = space.orbits[orb].j2 + 1 - expectation(number(space, orb, False), st)
            assert total / (st.j2 + 1) == pytest.approx(want, abs=1e-7)


def test_missing_j_values_are_caught():
    from cosmo_gpu.operator_tables import CREATE_N, transfer_tables
    from cosmo_gpu.strength import split_by_j

    low, high = _spectrum("20Ne"), _spectrum("21Ne")
    space = low.basis.space
    k = int(np.flatnonzero((space.morb_orbit == 1) & (space.morb_m2 == 1))[0])
    p = OnTheFlyOperator(transfer_tables(high.basis, low.basis, CREATE_N, [k], [0], [1.0]))
    piv = p.matvec(low.vectors[1:2])  # a 2+ state times d5/2: five final J
    j2op = hamiltonian_operator(high.basis, j2_interaction(space))
    with pytest.raises(ValueError, match="n_values"):
        split_by_j(j2op.matvec, piv, NumpyBackend(), np.array([3]), (1, 21))


def test_remainder_equals_the_dense_strength_above_the_resolved_states():
    """With only the 10 lowest final states given, each J_f's remainder is the dense strength
    of all the other final states of that J_f (not just total minus resolved by construction)."""
    low, high = _spectrum("20Ne"), _spectrum("21Ne")
    jf2_all = _two_j(high.spins)
    chans = _add_neutron(low, high, 2, final=high.vectors[:10], final_j2=jf2_all[:10])
    space = low.basis.space
    for orb in range(space.n_orbits):
        ref = addition_amplitudes(space, orb, False, low, high)
        for c in (c for c in chans if c.orbit == orb):
            rest = (jf2_all == c.jf2) & (np.arange(len(jf2_all)) >= 10)
            want = float(np.sum(ref[rest, c.initial] ** 2))
            assert c.remainder == pytest.approx(want, abs=1e-10)


def test_a_wrong_initial_j_raises():
    low, high = _spectrum("20Ne"), _spectrum("21Ne")
    with pytest.raises(ValueError, match="initial_j2"):
        _add_neutron(low, high, 1, initial_j2=np.array([4]))  # the ground state is 0+, not 2+


def test_converged_peaks_are_eigenstates_with_their_exact_strength():
    """Reorthogonalized strength functions: every Ritz value with a small residual is a final
    state of that J, and its weight is that state's exact strength (20Ne -> 21Ne, dense)."""
    low, high = _spectrum("20Ne"), _spectrum("21Ne")
    jf2_all = _two_j(high.spins)
    chans = _add_neutron(
        low, high, 1, n_steps=60, reorthogonalize=True, final=high.vectors, final_j2=jf2_all
    )
    n_conv = 0
    for c in chans:
        assert c.strength is not None
        conv = c.strength.residuals < 1e-6
        exact = c.resolved**2  # every final state given: exact strength per state
        for e, w in zip(c.strength.energies[conv], c.strength.weights[conv], strict=True):
            f = int(np.argmin(np.abs(high.energies - e) + 1e9 * (jf2_all != c.jf2)))
            assert abs(high.energies[f] - e) < 1e-8
            assert w * c.scale == pytest.approx(exact[f], abs=1e-9)
            n_conv += 1
    assert n_conv >= 10  # the low states converge in 60 steps


@cache
def _spectrum_at(nucleus: str, m2: int) -> Spectrum:
    s = build_system(nucleus, "sd", "usdb")
    b = s.basis
    basis = build_basis(b.space, b.protons.n_particles, b.neutrons.n_particles, m2=m2, parity=1)
    return all_states(basis, s.inter)


def test_an_orbit_with_too_small_j_for_the_m_change_raises():
    """20Ne at 2M = 0 -> 21Ne at 2M = 5: s1/2 and d3/2 cannot carry m = 5/2."""
    low = _spectrum("20Ne")
    space = low.basis.space
    b = build_system("21Ne", "sd", "usdb").basis
    high = Spectrum(
        energies=np.zeros(0),
        spins=np.zeros(0),
        vectors=np.zeros((0, 0)),
        basis=build_basis(space, b.protons.n_particles, b.neutrons.n_particles, m2=5, parity=1),
    )
    first = next(o.name for o in space.orbits if o.j2 < 5)  # d3/2 in this space's order
    with pytest.raises(ValueError, match=f"orbit {first} "):
        _add_neutron(low, high, 1)
    s12 = next(k for k, o in enumerate(space.orbits) if o.j2 == 1)
    with pytest.raises(ValueError, match=space.orbits[s12].name):
        _add_neutron(low, high, 1, orbits=[s12])


@pytest.mark.parametrize("given", ["final", "final_j2"])
def test_final_without_its_spins_raises(given):
    low, high = _spectrum("20Ne"), _spectrum("21Ne")
    kw = {
        "final": high.vectors[:3],
        "final_j2": _two_j(high.spins[:3]),
    }
    with pytest.raises(ValueError, match="final_j2"):
        _add_neutron(low, high, 1, **{given: kw[given]})


def test_nan_channels_below_the_final_m_and_equal_totals_across_m():
    """20Ne at 2M = 4 -> 21Ne at 2M = 3 and 5: J_f < |M_f| are NaN channels; every J_f
    measured at both M has the same total reduced strength."""
    low = _spectrum_at("20Ne", 4)
    n_i = 2
    ji2 = _two_j(low.spins[:n_i])
    assert list(ji2) == [4, 8]  # 2+ and 4+
    space = low.basis.space
    by_m: dict[int, dict[tuple[int, int, int], float]] = {}
    for mf2 in (3, 5):
        chans = _add_neutron(low, _spectrum_at("21Ne", mf2), n_i)
        totals = {(c.orbit, c.initial, c.jf2): c.total for c in chans}
        assert len(totals) == len(chans)
        for orb in range(space.n_orbits):
            j2 = space.orbits[orb].j2
            for i in range(n_i):
                allowed = range(abs(int(ji2[i]) - j2), int(ji2[i]) + j2 + 1, 2)
                assert {jf2 for o, ii, jf2 in totals if (o, ii) == (orb, i)} == set(allowed)
        for (_, _, jf2), t in totals.items():
            if jf2 < mf2:
                assert np.isnan(t)
        by_m[mf2] = totals
    both = [k for k in by_m[3] if np.isfinite(by_m[3][k]) and np.isfinite(by_m[5].get(k, np.nan))]
    assert {k[2] for k in both} >= {5, 7, 9, 11, 13}
    for k in both:
        assert by_m[5][k] == pytest.approx(by_m[3][k], abs=1e-8), k
    assert any(np.isnan(by_m[5][k]) and np.isfinite(by_m[3][k]) for k in by_m[3])  # J_f = 3/2


def test_estimates_of_the_channels_are_exact_where_converged_and_close_the_sum_rules():
    """20Ne -> 21Ne, 60 reorthogonalized steps per channel: the lines of ``strength.estimate``
    are final states of that J within their residual (with their exact strength where it is
    below 1e-6), the cumulative reaches each channel's
    total (the sum rule), and S >= 0."""
    from cosmo_gpu.quadrature_estimates import CONVERGED
    from cosmo_gpu.strength import estimate

    low, high = _spectrum("20Ne"), _spectrum("21Ne")
    jf2_all = _two_j(high.spins)
    chans = _add_neutron(
        low, high, 1, n_steps=60, reorthogonalize=True, final=high.vectors, final_j2=jf2_all
    )
    top = np.array([high.energies[-1] + 10.0])
    n_lines = 0
    for c in chans:
        assert c.strength is not None
        est = estimate(c.strength, np.linspace(high.energies[0] - 1, top[0], 400), scale=c.scale)
        exact = c.resolved**2
        lin = est.lines
        for e, w, r in zip(lin.energy, lin.weight, lin.residual, strict=True):
            if w < 1e-9:
                continue  # a level the pivot does not reach
            f = int(np.argmin(np.abs(high.energies - e) + 1e9 * (jf2_all != c.jf2)))
            assert abs(high.energies[f] - e) <= r + 1e-10  # a level within the residual
            if r < 1e-6:  # converged to rounding: the exact strength
                assert w == pytest.approx(exact[f], abs=1e-9)
                n_lines += 1
        assert est.cumulative.mean[-1] == pytest.approx(c.total, rel=1e-10)
        # the bounds (lines as exact steps) bracket the exact cumulative strength of this J
        mine = jf2_all == c.jf2
        exact_cum = (high.energies[mine][None, :] <= est.grid[:, None] + 1e-9) @ exact[mine]
        tol = 1e-9 * c.total + CONVERGED**2 * float(est.lines.weight.sum())  # lines: see above
        assert np.all(est.cumulative.lower <= exact_cum + tol)
        assert np.all(exact_cum <= est.cumulative.upper + tol)
        assert np.all(est.density.mean >= 0.0)
    assert n_lines >= 10
