"""Isospin: ``T-T+`` as an m-scheme operator, T per level, and agreement with CoSMo's T."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu.basis import build_basis
from cosmo_gpu.cosmo_xml import read_cosmo_xml
from cosmo_gpu.isospin import doubled_t, t_from_expectation, t_lowering_raising
from cosmo_gpu.lanczos import SolverOptions
from cosmo_gpu.operator_tables import CX_NP, expand_to_csr, transfer_tables
from cosmo_gpu.solve import _expectation, compute_levels
from cosmo_gpu.truncation import make_truncation

DATA = Path(__file__).parent / "data"
TIGHT = SolverOptions(tol=1e-10)


def test_t_from_expectation_inverts_t_t_plus_one():
    for t2 in range(9):
        for tz2 in range(-t2, t2 + 1, 2):
            x = (t2 / 2) * (t2 / 2 + 1) - (tz2 / 2) * (tz2 / 2 + 1)
            assert t_from_expectation([x], tz2)[0] == pytest.approx(t2 / 2, abs=1e-12)
    assert doubled_t([0.5, 1.0, 3.4999]).tolist() == [1, 2, 7]


@pytest.mark.parametrize(("nucleus", "x"), [("17F", 1.0), ("17O", 0.0)])
def test_one_nucleon(nucleus: str, x: float):
    """One proton: ``<T-T+> = 1`` (T+ makes it a neutron); one neutron: 0. Both T = 1/2."""
    lev = compute_levels(nucleus, "sd", "usdb", nev=3)
    assert lev.vectors is not None
    assert lev.isospins is not None
    got = _expectation(lev.basis, lev.vectors, t_lowering_raising(lev.basis.space), False)
    np.testing.assert_allclose(got, x, atol=1e-14)
    np.testing.assert_allclose(lev.isospins, 0.5, atol=1e-14)


CASES = [
    ("20Ne", "sd", "usdb", None, None),
    ("22Na", "sd", "usdb", None, None),
    ("25Mg", "sd", "usdb", None, None),
    ("20Ne", "spsdpf", "fsu9", -1, (1, 1)),
]


@pytest.mark.parametrize(
    ("nucleus", "space", "ham", "parity", "hw"), CASES, ids=[f"{c[0]}_{c[1]}" for c in CASES]
)
def test_expectation_is_the_norm_of_t_plus_psi(nucleus, space, ham, parity, hw):
    """``<T-T+>`` equals ``|T+ psi|^2``, with ``T+ = sum_k a+_(n,k) a_(p,k)`` built
    independently from the charge-exchange tables into the (Z - 1, N + 1) basis."""
    lev = compute_levels(nucleus, space, ham, nev=6, parity=parity, hw=hw, solver=TIGHT)
    assert lev.vectors is not None
    assert lev.isospins is not None
    basis = lev.basis
    sp, zv, nv = basis.space, basis.protons.n_particles, basis.neutrons.n_particles
    trunc = make_truncation(sp, zv - 1, nv + 1, hw) if hw else None
    dst = build_basis(sp, zv - 1, nv + 1, m2=basis.m2, parity=basis.parity, truncation=trunc)
    k = np.arange(sp.n_morbits)
    t_plus = expand_to_csr(transfer_tables(dst, basis, CX_NP, k, k, np.ones(len(k))))
    norm2 = np.sum((t_plus @ lev.vectors.T) ** 2, axis=0)
    got = _expectation(basis, lev.vectors, t_lowering_raising(sp), False)
    np.testing.assert_allclose(got, norm2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(lev.isospins, t_from_expectation(norm2, nv - zv), atol=1e-12)
    np.testing.assert_allclose(lev.isospins, np.rint(2 * lev.isospins) / 2, atol=1e-6)


XMLS = [
    p
    for p in sorted(
        [
            *DATA.glob("cosmo_ops/*_usdb+.xml"),
            *DATA.glob("cosmo_usdb/*.xml"),
            *DATA.glob("cosmo_fsu9/*.xml"),
        ]
    )
    if any(st.t2 is not None for st in read_cosmo_xml(p).cosmo_states)
]


@pytest.mark.parametrize("path", XMLS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_t_matches_cosmo(path: Path):
    """T (exact doubled integers) of every converged CoSMo state (``dE`` below 1e-6), the
    level matched by J and energy (CoSMo prints 3 to 4 decimals)."""
    s = read_cosmo_xml(path)
    states = [st for st in s.cosmo_states if st.t2 is not None]
    lev = compute_levels("", None, None, nev=len(s.cosmo_states) + 2, system=s, solver=TIGHT)
    assert lev.isospins is not None
    t2 = doubled_t(lev.isospins)
    np.testing.assert_allclose(2 * lev.isospins, t2, atol=1e-6)
    j2 = np.rint(2 * lev.spins).astype(int)
    compared = 0
    d_e = {x.get("name"): float(x.get("dE", "0")) for x in ET.parse(path).iter("state")}
    for st in states:
        if d_e[st.name] > 1e-6:
            continue
        hit = np.flatnonzero((np.abs(lev.energies - st.energy) < 2e-3) & (j2 == st.j2))
        assert len(hit) == 1, st.name
        assert int(t2[hit[0]]) == st.t2, st.name
        compared += 1
    assert compared >= len(states) - 1
