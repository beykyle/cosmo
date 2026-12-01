"""Stage-7 observables against CoSMo: EM units, multipoles, moments, beta, TT/JJ, SDI, Coulomb.

References: ``tests/data/cosmo_stage7_reference.json`` (CoSMo ``XSHLEMB`` runs on the systems in
``tests/data/cosmo_stage7/*.xml``; its ``notes`` give the columns and units) and
``tests/data/cosmo_stage7_levels.json`` (6-decimal energies of the TT/JJ, SDI and Coulomb
systems from the ``DEXHVJTcsb`` logs). Our states come from the same XML files
(``read_cosmo_xml``, inputs rounded to float32 as CoSMo reads them), are named like CoSMo's
(``J+(k)``: J, parity, order within J) and checked against CoSMo's energy; only states CoSMo
converged (eigenvector error below ``vector_tol``) and only pairs CoSMo printed are compared.
``XSHLEMB`` leaves out pairs whose ``C(J_D M_D; K dM|J_P M_P)`` vanishes at the run's M (at
M = 0, every odd ``J_i + K + J_f``), hence the 2M = 2 systems ``20F_M2`` and ``22Na_M2``.

B is ``|<f||O||i>|^2 / (2 J_i + 1)`` with ``i`` CoSMo's parent. CoSMo prints 6 significant
digits; the tolerances are 2e-5 (E, GT, F) and 5e-5 (M, as in ``test_cosmo_ops``), although
with CoSMo's own nucleon moments (``units.MU_PROTON``, ``MU_NEUTRON``) every B of these runs,
M1 and M3 included, agrees to 5e-6 (the printed precision).
The SDI (``Delta``) and Coulomb systems compare energies to 6 decimals, J and (without
Coulomb) T.
"""

from __future__ import annotations

import json
import math
from functools import cache
from math import pi, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmo_gpu.angular import doubled_j
from cosmo_gpu.beta import COSMO_K, GA_GV, cosmo_log_ft, log_ft
from cosmo_gpu.cosmo_xml import read_cosmo_xml
from cosmo_gpu.lanczos import SolverOptions
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.operators import (
    MatrixCache,
    State,
    Tensor,
    e2,
    electric,
    fermi,
    gamow_teller,
    m1,
    magnetic,
    static_moment,
    transition_strength,
)
from cosmo_gpu.solve import Levels, setup_system, solve_system
from cosmo_gpu.units import (
    MU_NEUTRON,
    MU_PROTON,
    b_power,
    hbar_omega,
    oscillator_length,
    recoil_charges,
    weisskopf,
)

HERE = Path(__file__).parent / "data"
DATA = HERE / "cosmo_stage7"
REF: dict[str, Any] = json.loads((HERE / "cosmo_stage7_reference.json").read_text())
LEVELS6: dict[str, Any] = json.loads((HERE / "cosmo_stage7_levels.json").read_text())
CONVERGED = float(REF["notes"]["vector_tol"])
E_TOL = 6e-7  # 6 decimals, float32 inputs (test_cosmo_usdb)

Run = dict[str, Any]


def _ulp6(x: float) -> float:
    """Half a unit in the 6th significant digit of a printed value (CoSMo's precision)."""
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(x))) - 5) if x else 0.0


@cache
def _levels(key: str) -> Levels:
    """Our levels of a CoSMo system, from its XML (TT/JJ terms, M, parity, window included)."""
    system = read_cosmo_xml(DATA / f"{key}.xml")
    su = setup_system("", None, None, system=system, cosmo_float32=True)
    lev = solve_system(su, REF["systems"][key]["n_davidson"] + 2, solver=SolverOptions(tol=1e-11))
    assert lev.converged
    assert lev.basis.dim == REF["systems"][key]["dim"]
    return lev


@cache
def _named(key: str) -> dict[str, State]:
    """Our states named like CoSMo's, checked against CoSMo's energies (6 digits)."""
    lev = _levels(key)
    sign = "+" if lev.basis.parity > 0 else "-"
    states = lev.states()
    out: dict[str, State] = {}
    energy: dict[str, float] = {}
    for k, st in enumerate(states):
        idx = sum(1 for s in states[: k + 1] if s.j2 == st.j2)
        js = str(st.j2 // 2) if st.j2 % 2 == 0 else f"{st.j2}/2"
        out[f"{js}{sign}({idx})"] = st
        energy[f"{js}{sign}({idx})"] = float(lev.energies[k])
    for name, e, _, _, err in REF["systems"][key]["states"]:
        if err < CONVERGED:
            assert energy[name] == pytest.approx(e, abs=_ulp6(e) + 1e-5), (key, name)
    return out


def _good(key: str) -> set[str]:
    return {s[0] for s in REF["systems"][key]["states"] if s[4] < CONVERGED}


def _zn(key: str) -> tuple[int, int]:
    s = REF["systems"][key]
    z = (s["A"] - s["Tz2"]) // 2
    return z, s["A"] - z


def _tensor(run: Run, space: ModelSpace) -> tuple[Tensor, float]:
    """The run's operator (CoSMo's charges, g factors, direction) and its B tolerance."""
    o = run["operator"]
    name = o["name"]
    if name in ("GT-", "GT+"):  # GT-: n -> p (beta-minus), GT+: p -> n
        return gamow_teller(space, "n->p" if name == "GT-" else "p->n"), 2e-5
    if name == "F":  # T+ + T-: one of them connects parent and daughter
        dz = _zn(run["daughter"])[0] - _zn(run["parent"])[0]
        return fermi(space, "n->p" if dz > 0 else "p->n"), 2e-5
    kind, lam = name[0], int(name[1:])
    if kind == "E":
        ep, en = o["ep"], o["en"]
        if lam == 1:  # recoil charges N/A, -Z/A (printed to 6 digits)
            ep, en = recoil_charges(*_zn(run["parent"]))
            assert (ep, en) == pytest.approx((o["ep"], o["en"]), abs=1e-6)
        return (e2(space, ep, en) if lam == 2 else electric(space, lam, ep, en)), 2e-5
    assert abs(MU_PROTON - o["mu_p"]) < 1e-5
    assert abs(MU_NEUTRON - o["mu_n"]) < 1e-5
    g = (o["gl_p"], 2 * MU_PROTON, o["gl_n"], 2 * MU_NEUTRON)
    return (m1(space, *g) if lam == 1 else magnetic(space, lam, *g)), 5e-5


def _compare_strengths(name: str, least: int) -> list[tuple[str, str, float, float]]:
    """Compare B for every pair CoSMo printed between converged states; return the pairs."""
    run = REF["runs"][name]
    parent = _named(run["parent"])
    daughter = _named(run["daughter"]) if run["daughter"] else parent
    good_p = _good(run["parent"])
    good_d = _good(run["daughter"]) if run["daughter"] else good_p
    op, rel = _tensor(run, next(iter(parent.values())).basis.space)
    cache_ = MatrixCache()
    done = []
    for ini, fin, b, *_ in run["transitions"]:
        if ini not in good_p or fin not in good_d:
            continue
        ours = transition_strength(op, parent[ini], daughter[fin], cache_)
        assert ours == pytest.approx(b, rel=rel, abs=1e-9), (name, ini, fin)
        done.append((ini, fin, ours, b))
    assert len(done) >= least, len(done)
    return done


EM_RUNS = [k for k, r in REF["runs"].items() if r["operator"]["name"][0] in "EM"]


@pytest.mark.parametrize("name", EM_RUNS)
def test_em_units_match_cosmo(name: str):
    """``Bu = B b^(2L)`` (E) or ``B b^(2L-2)`` (M) in fm, ``W = Bu / B_W``, with CoSMo's
    hbar omega(A) and Weisskopf units: exact up to CoSMo's 6 printed digits."""
    run = REF["runs"][name]
    kind, lam, a = run["operator"]["name"][0], int(run["operator"]["name"][1:]), run["A"]
    assert hbar_omega(a) == pytest.approx(run["hw"], rel=1e-12)
    b = oscillator_length(a)
    assert b == pytest.approx(run["b"], rel=1e-12)
    for mom in run.get("moments", []):
        assert b == pytest.approx(mom[3], abs=_ulp6(mom[3]))  # oscl, printed
    scale, unit_w = b ** b_power(kind, lam), weisskopf(kind, lam, a)
    n = 0
    for ini, fin, bosc, bu, w, _ in run["transitions"]:
        assert abs(bosc * scale - bu) <= scale * _ulp6(bosc) + _ulp6(bu) + 1e-300, (ini, fin)
        assert abs(bu / unit_w - w) <= _ulp6(bu) / unit_w + _ulp6(w) + 1e-300, (ini, fin)
        n += 1
    assert n >= 30


MULTIPOLE_RUNS = ["20Ne_E4u", "20Ne_M3u", "22Na_E4u", "22Na_M3u"]
MULTIPOLE_RUNS += ["20Ne_E2u", "20Ne_M1u", "22Na_M2_E2u", "22Na_M2_M1u"]


@pytest.mark.parametrize("name", MULTIPOLE_RUNS)
def test_multipoles_match_cosmo(name: str):
    """E4 and M3 (and E2, M1 with 2M = 2, where the odd J_i + K + J_f pairs appear)."""
    _compare_strengths(name, 30)


@pytest.mark.parametrize("name", ["33Al_E1u", "33Al_M2u", "33Al_E3u", "20Ne_fsu9_E1u"])
def test_parity_changing_multipoles_match_cosmo(name: str):
    """1hw- -> 0hw+ across shells (psdpf FSU9): E1 with recoil charges, M2, E3. The radial
    integrals between oscillator shells (signs, phases) must agree with CoSMo's."""
    _compare_strengths(name, 30)


MOMENT_RUNS = [k for k, r in REF["runs"].items() if r.get("moments")]


@pytest.mark.parametrize("name", MOMENT_RUNS)
def test_moments_match_cosmo(name: str):
    """Q = sqrt(16pi/5) <J J|E2_0|J J> (e b^2), mu = sqrt(4pi/3) <J J|M1_0|J J> (mu_N)."""
    run = REF["runs"][name]
    states, good = _named(run["parent"]), _good(run["parent"])
    op, rel = _tensor(run, next(iter(states.values())).basis.space)
    factor = sqrt(16 * pi / 5) if op.k2 == 4 else sqrt(4 * pi / 3)
    cache_ = MatrixCache()
    n = 0
    for st, kind, m, _ in run["moments"]:
        assert kind == run["operator"]["name"]
        if st not in good:
            continue
        ours = factor * static_moment(op, states[st], cache_)
        assert ours == pytest.approx(m, rel=rel, abs=1e-5), st
        n += 1
    assert n >= 10


BETA_RUNS = [k for k, r in REF["runs"].items() if r["operator"]["name"] in ("GT-", "GT+", "F")]


@pytest.mark.parametrize("name", BETA_RUNS)
def test_beta_strengths_match_cosmo(name: str):
    """GT- (n -> p) 20F -> 20Ne, GT+ (p -> n) 22Mg -> 22Na and 22Na -> 22Ne, F 22Mg -> 22Na:
    B and log ft. GT: CoSMo's log10(6145 / (1.27^2 B)). F: CoSMo writes the same formula, whose
    (gA/gV)^2 is wrong for Fermi; ours is log10(K / B), which is CoSMo's printed value plus
    log10(1.27^2) up to the constant (6145 against K = 6144.48 s). The opposite direction
    (CoSMo's zero runs) does not connect these nuclei at all."""
    run = REF["runs"][name]
    if not run["transitions"]:
        assert run["n_zero_transitions"] > 0
        dz = _zn(run["daughter"])[0] - _zn(run["parent"])[0]
        assert (run["operator"]["name"] == "GT-") != (dz > 0)  # the other direction
        return
    pairs = _compare_strengths(name, 30)
    logft = {(t[0], t[1]): t[5] for t in run["transitions"]}
    fermi_run = run["operator"]["name"] == "F"
    for ini, fin, ours, b in pairs:
        if b <= 1e-6:  # CoSMo's log ft of round-off B (isospin-forbidden F) is noise
            continue
        if fermi_run:
            correct = log_ft(ours, 0.0, k=COSMO_K)  # CoSMo's constant, without (gA/gV)^2
            assert correct == pytest.approx(logft[ini, fin] + 2 * math.log10(GA_GV), abs=1e-5)
        else:
            assert cosmo_log_ft(ours) == pytest.approx(logft[ini, fin], abs=1e-5), (ini, fin)


@pytest.mark.parametrize("key", ["22Na_TT", "22Na_JJ"])
def test_tt_jj_levels_match_cosmo(key: str):
    """CoSMo's ``<matrix TT=1>`` / ``<matrix JJ=0.2>``: the lowest states of H plus the term,
    reported at their energy under H; matched by (J, T, order) to CoSMo's 6-decimal energies."""
    lev = _levels(key)
    assert lev.isospins is not None
    ours: dict[tuple[int, int], list[float]] = {}
    for e, j, t in zip(lev.energies, lev.spins, lev.isospins, strict=True):
        ours.setdefault((int(doubled_j(j)), int(doubled_j(t))), []).append(float(e))
    theirs: dict[tuple[int, int], list[float]] = {}
    for j2, t2, e, err in sorted(LEVELS6[key], key=lambda r: r[2]):
        theirs.setdefault((j2, t2), []).append(e if err < CONVERGED else math.nan)
    n = 0
    for jt, es in theirs.items():
        for k, e in enumerate(es):
            if not math.isnan(e):
                assert ours[jt][k] == pytest.approx(e, abs=E_TOL), (jt, k)
                n += 1
    assert n >= 12
    # the XML (4 decimals, CoSMo's names) agrees with the log
    xml = {s[0]: s[1] for s in REF["systems"][key]["states"]}
    assert len(xml) == len(LEVELS6[key])
    assert sorted(xml.values()) == pytest.approx(sorted(r[2] for r in LEVELS6[key]), abs=5e-5)
    assert np.all(np.diff(lev.energies) >= 0)


SDI_COULOMB = [
    "18Ne_C",
    "20Ne_C",
    "20Ne_1hw-_C",
    "20Ne_SDI",
    "20Ne_SDIsp",
    "22Na_SDI",
    "22Na_SDIprec",
]


@pytest.mark.parametrize("key", SDI_COULOMB)
def test_sdi_and_coulomb_levels_match_cosmo(key: str):
    """CoSMo's ``Delta`` (SDI) and ``Coulomb`` (e^2/b times |r1 - r2|^-1, pp only)
    attributes: the 14 lowest energies to 6 decimals. The SDI systems are in sd, which has no
    two orbits of equal l and j, where CoSMo's SDI normalization is wrong and the comparison
    would not hold (``test_formulas.test_sdi_normalization_of_same_lj_orbits``); J and T
    matched by (J, T, order) where CoSMo's are good. ``20Ne_SDI`` (SDI alone, zero s.p.
    energies) has a 7-fold degenerate level whose states are arbitrary mixtures: only its
    energies are compared."""
    lev = _levels(key)
    theirs = LEVELS6[key]
    assert all(r[3] < CONVERGED for r in theirs)
    ours = np.sort(lev.energies)[: len(theirs)]
    assert ours == pytest.approx(sorted(r[2] for r in theirs), abs=E_TOL)
    if key == "20Ne_SDI":
        return
    assert lev.isospins is not None
    coulomb = read_cosmo_xml(DATA / f"{key}.xml").hamiltonian.coulomb > 0
    by_j: dict[int, list[tuple[float, float]]] = {}
    for e, j, t in zip(lev.energies, lev.spins, lev.isospins, strict=True):
        by_j.setdefault(int(doubled_j(j)), []).append((float(e), float(t)))
    n = 0
    for j2 in sorted({r[0] for r in theirs if r[0] >= 0}):
        rows = sorted((r for r in theirs if r[0] == j2), key=lambda r: r[2])
        for k, (_, t2, e, _) in enumerate(rows):
            if k >= len(by_j[j2]):
                continue
            mine, t = by_j[j2][k]
            assert mine == pytest.approx(e, abs=E_TOL), (j2, k)
            if t2 >= 0 and not coulomb:
                assert int(doubled_j(t)) == t2, (j2, k)
            n += 1
    assert n >= 12


def test_delta_on_matrix_takes_precedence():
    """``22Na_SDIprec``: ``<matrix Delta=0.3>`` over ``<hamiltonian Delta=1>``, as ``22Na_SDI``."""
    assert read_cosmo_xml(DATA / "22Na_SDIprec.xml").hamiltonian.delta == 0.3
    assert read_cosmo_xml(DATA / "22Na_SDI.xml").hamiltonian.delta == 0.3
    assert np.array_equal(_levels("22Na_SDIprec").energies, _levels("22Na_SDI").energies)
