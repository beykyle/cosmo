"""E2, M1, occupations and spectroscopic factors against CoSMo (XSHLEMB, XSHLAO, XSHLSF).

The references (``tests/data/cosmo_ops_reference.json``) come from fresh CoSMo runs in
``tests/data/cosmo_ops`` (extracted from CoSMo's run logs). States are matched by J and order,
and only states CoSMo converged (eigenvector error < 1e-6) are compared. Inputs are rounded to
float32 as CoSMo's parser does. CoSMo prints 6 significant digits.

CoSMo's M1 strengths are uniformly 2.5e-5 (relative) below ours, while ours match KSHELL to
1e-7 (``test_kshell.py``), so the M1 tolerance is 5e-5: a constant inside CoSMo's operator.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from functools import cache
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.operators import (
    MatrixCache,
    State,
    e2,
    expectation,
    m1,
    number,
    static_moment,
    transition_strength,
)

from .reference import j_expectation, jplus_csr
from .reference_sf import spectroscopic_factor
from .systems import build_system

DATA = Path(__file__).parent / "data" / "cosmo_ops"
REF = json.loads((Path(__file__).parent / "data" / "cosmo_ops_reference.json").read_text())
CONVERGED = 1e-6
HEAVY = {"24Mg", "25Mg"}  # Lanczos on 28k/44k states plus ~100 transitions: run with -m slow


def _param(nucleus: str):
    return pytest.param(nucleus, marks=pytest.mark.slow) if nucleus in HEAVY else nucleus


def _name(j2: int, index: int) -> str:
    js = str(j2 // 2) if j2 % 2 == 0 else f"{j2}/2"
    return f"{js}+({index})"


@cache
def _states(nucleus: str) -> dict[str, State]:
    """Our lowest states, named like CoSMo (J, parity, index within J)."""
    s = build_system(nucleus, cosmo_float32=True)
    nev = len(REF["nuclei"][nucleus]["states"]) + 2
    if s.basis.dim <= 2000:
        _, V = sla.eigh(s.H.toarray())
        vecs = np.ascontiguousarray(V[:, :nev].T)
    else:
        res = block_lanczos(
            lambda X: np.ascontiguousarray((s.H @ X.T).T),
            s.basis.dim,
            nev,
            NumpyBackend(),
            SolverOptions(tol=1e-11),
        )
        vecs = res.eigenvectors
    jp, _ = jplus_csr(s.basis)
    j2 = np.rint(2 * j_expectation(vecs, jp, s.basis.m2)).astype(int)
    out: dict[str, State] = {}
    for k in range(nev):
        idx = int(np.sum(j2[: k + 1] == j2[k]))
        out[_name(int(j2[k]), idx)] = State(vecs[k], s.basis, int(j2[k]))
    return out


def _good(nucleus: str) -> set[str]:
    return {
        st["name"]
        for st in REF["nuclei"][nucleus]["states"]
        if st.get("vector_error", 1.0) < CONVERGED
    }


@pytest.mark.parametrize("nucleus", [_param(n) for n in REF["nuclei"]])
@pytest.mark.parametrize("kind", ["E2", "M1"])
def test_transitions_match_cosmo(nucleus: str, kind: str):
    states = _states(nucleus)
    space = build_system(nucleus).space
    if kind == "E2":
        op = e2(space, *REF["e2_charges"])
        rel = 2e-5
    else:
        gl = REF["m1"]["gl"]
        mu = REF["m1"]["mu"]
        op = m1(space, gl[0], 2 * mu[0], gl[1], 2 * mu[1])
        rel = 5e-5
    good = _good(nucleus)
    cache_ = MatrixCache()
    n = 0
    for ini, fin, b in REF["nuclei"][nucleus][kind]:
        if ini not in good or fin not in good:
            continue
        ours = transition_strength(op, states[ini], states[fin], cache_)
        assert ours == pytest.approx(b, rel=rel, abs=1e-9), (ini, fin)
        n += 1
    assert n > 10


@pytest.mark.parametrize("nucleus", [_param(n) for n in ("22Na", "24Mg", "25Mg")])
def test_occupations_match_cosmo(nucleus: str):
    states = _states(nucleus)
    space = build_system(nucleus).space
    names = [o.name for o in space.orbits]
    for st_name, occ in REF["nuclei"][nucleus]["occupations"].items():
        if st_name not in _good(nucleus):
            continue
        for orb, (z_occ, n_occ) in occ.items():
            a = names.index(orb)
            assert expectation(number(space, a, True), states[st_name]) == pytest.approx(
                z_occ,
                abs=6e-6,  # 6 significant digits on values up to 10
            )
            assert expectation(number(space, a, False), states[st_name]) == pytest.approx(
                n_occ, abs=6e-6
            )


@pytest.mark.slow
def test_spectroscopic_factors_24mg_to_25mg_match_cosmo():
    """S = |<25Mg||a+_j||24Mg>|^2 / (2 J_25 + 1) equals CoSMo's C2S for 25Mg -> 24Mg removal."""
    i_states = _states("24Mg")
    f_states = _states("25Mg")
    space = build_system("24Mg").space
    lab = {(o.n, o.l, o.j2): a for a, o in enumerate(space.orbits)}
    good_i, good_f = _good("24Mg"), _good("25Mg")
    cache_: dict[int, MatrixCache] = {}
    n = 0
    for parent, daughter, nlj, c2s in REF["sf_25Mg_24Mg"]:
        if parent not in good_f or daughter not in good_i:
            continue
        a = lab[tuple(nlj)]
        ours = spectroscopic_factor(
            space,
            a,
            False,
            i_states[daughter],
            f_states[parent],
            cache_.setdefault(a, MatrixCache()),
        )
        assert ours == pytest.approx(c2s, rel=2e-5, abs=1e-9), (parent, daughter, nlj)
        n += 1
    assert n > 50


def _cosmo_moments(nucleus: str, kind: str) -> dict[str, float]:
    """CoSMo's ``<moment name=kind m=...>`` per state name, from ``{nucleus}_{kind}.xml``."""
    root = ET.parse(DATA / f"{nucleus}_{kind}.xml").getroot()
    out: dict[str, float] = {}
    for st in root.iter("state"):
        for mom in st.iter("moment"):
            if mom.get("name") == kind:
                out[str(st.get("name"))] = float(mom.get("m", "nan"))
    return out


def _moment_case(nucleus: str, kind: str):
    marks = [pytest.mark.slow] if nucleus in HEAVY else []
    return pytest.param(nucleus, kind, marks=marks, id=f"{nucleus}-{kind}")


@pytest.mark.parametrize(
    ("nucleus", "kind"),
    [_moment_case(n, "E2") for n in ("20Ne", "22Na", "24Mg", "25Mg")]
    + [_moment_case("25Mg", "M1")],
)
def test_static_moments_match_cosmo(nucleus: str, kind: str):
    """Q = sqrt(16pi/5) <J J|E2_0|J J> (e b^2) and mu = sqrt(4pi/3) <J J|M1_0|J J> (mu_N).

    CoSMo (``XSHLEMB``) writes ``m = (x / C) C(J J K 0|J J) sqrt(4pi/(2K+1)) K`` with ``x``
    the m-scheme element at the run's M and ``C = C(J M K 0|J M)``: ``x / C`` is
    M-independent, so ``m = sqrt(4pi/(2K+1)) K <J J|T_0|J J>``, i.e. Q for K = 2 and mu for
    K = 1, in CoSMo's oscillator units (b = 1). M1 has the same 5e-5 tolerance as its B.
    """
    states = _states(nucleus)
    space = build_system(nucleus).space
    if kind == "E2":
        op = e2(space, *REF["e2_charges"])
        factor, rel = sqrt(16 * pi / 5), 2e-5
    else:
        gl, mu = REF["m1"]["gl"], REF["m1"]["mu"]
        op = m1(space, gl[0], 2 * mu[0], gl[1], 2 * mu[1])
        factor, rel = sqrt(4 * pi / 3), 5e-5
    good = _good(nucleus)
    cache_ = MatrixCache()
    n = 0
    for name, m in _cosmo_moments(nucleus, kind).items():
        if name not in good:
            continue
        ours = factor * static_moment(op, states[name], cache_)
        assert ours == pytest.approx(m, rel=rel, abs=1e-5), name
        n += 1
    assert n >= 5
