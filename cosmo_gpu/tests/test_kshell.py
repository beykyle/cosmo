"""KSHELL as a second oracle: same ``.snt`` input in both codes, double precision throughout.

The ``.snt`` files were converted from the repo's OXBASH files by KSHELL's own
``nushell2snt.py`` and the reference energies come from
``kshell.exe`` (read from the ``.wav`` header at full
precision).
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.basis import build_basis
from cosmo_gpu.interaction import PNCoupledInteraction, read_interaction
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space, parse_nucleus
from cosmo_gpu.operators import MatrixCache, State, e2, expectation, m1, number, transition_strength
from cosmo_gpu.snt import read_snt
from cosmo_gpu.solve import compute_levels, load_interaction
from cosmo_gpu.truncation import make_truncation

from .reference import hamiltonian_csr, j_expectation, jplus_csr
from .systems import KSHELL_REF as REFERENCE
from .systems import SNT, build_system

KSHELL_TOL = 1e-8  # MeV
TBME_TOL = 1e-7  # nushell2snt prints 8 decimals
FAST_DIM_LIMIT = 20_000  # larger energy comparisons run with -m slow
CPU_DIM_LIMIT = 10_000_000  # larger cases are multi-GPU checks (tests/test_multigpu.py)

RECORDS = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}


def _cases(slow_ok: bool = True, max_dim: int | None = None) -> list[Any]:
    out = []
    for name, rec in sorted(RECORDS.items()):
        if max_dim is not None and rec["dimension"] > max_dim:
            continue
        heavy = rec["slow"] or rec["dimension"] > FAST_DIM_LIMIT
        marks = [pytest.mark.slow] if heavy and slow_ok else []
        out.append(pytest.param(rec, id=name, marks=marks))
    return out or [pytest.param(None, id="no-reference", marks=pytest.mark.skip("no KSHELL data"))]


def _valence(rec: dict[str, Any]) -> tuple[int, int]:
    return rec["z_val"], rec["n_val"]


@pytest.mark.parametrize("rec", _cases(slow_ok=False))
def test_dimension_matches_kshell(rec):
    zv, nv = _valence(rec)
    space, _ = read_snt(SNT / rec["snt"], sum(parse_nucleus(rec["nucleus"])))
    hw = tuple(rec["hw"]) if rec["hw"] is not None else None
    trunc = make_truncation(space, zv, nv, hw) if hw is not None else None
    basis = build_basis(space, zv, nv, m2=rec["m2"], parity=rec["parity"], truncation=trunc)
    assert basis.dim == rec["dimension"]


@pytest.mark.parametrize("rec", _cases(max_dim=CPU_DIM_LIMIT))
def test_levels_match_kshell(rec):
    assert rec["converged"]
    Z, N = parse_nucleus(rec["nucleus"])
    zv, nv = _valence(rec)
    space, _ = read_snt(SNT / rec["snt"], Z + N)
    assert (Z - space.core_z, N - space.core_n) == (zv, nv)
    hw = tuple(rec["hw"]) if rec["hw"] is not None else None
    lev = compute_levels(
        rec["nucleus"],
        None,
        None,
        nev=len(rec["energies"]),
        parity=rec["parity"],
        m2=rec["m2"],
        solver=SolverOptions(tol=1e-10),
        hw=hw,
        snt=SNT / rec["snt"],
        beta_cm=rec.get("beta_cm", 0.0),  # both codes report <H> = E - beta_cm <O>
    )
    assert lev.basis.dim == rec["dimension"]
    np.testing.assert_allclose(lev.energies, rec["energies"], atol=KSHELL_TOL, rtol=0)
    np.testing.assert_array_equal(np.rint(2 * lev.spins).astype(int), rec["jj"])
    if rec.get("hcm"):  # KSHELL prints <H_cm> = <O> to 5 decimals: a constant error in O
        assert lev.n_cm is not None  # would cancel in E - beta <O>, but not here
        a_total = zv + nv + space.core_z + space.core_n  # n_cm = <O>/A with the core
        np.testing.assert_allclose(lev.n_cm * a_total, rec["hcm"], atol=6e-6, rtol=0)


def _assert_equivalent(ours: PNCoupledInteraction, theirs: PNCoupledInteraction):
    """Compare every coupled matrix element, matching orbits by (n, l, 2j)."""
    o1, o2 = ours.space.orbits, theirs.space.orbits
    lab2 = {(o.n, o.l, o.j2): i for i, o in enumerate(o2)}
    m = [lab2[(o.n, o.l, o.j2)] for o in o1]
    np.testing.assert_allclose(theirs.spe_p[m], ours.spe_p, atol=TBME_TOL)
    np.testing.assert_allclose(theirs.spe_n[m], ours.spe_n, atol=TBME_TOL)
    n = len(o1)
    worst = {"pp": 0.0, "nn": 0.0, "pn": 0.0}
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    jlo = max(abs(o1[a].j2 - o1[b].j2), abs(o1[c].j2 - o1[d].j2)) // 2
                    jhi = min(o1[a].j2 + o1[b].j2, o1[c].j2 + o1[d].j2) // 2
                    for J in range(jlo, jhi + 1):
                        for name, f1, f2 in (
                            ("pp", ours.get_like, theirs.get_like),
                            ("nn", ours.get_like, theirs.get_like),
                        ):
                            proton = name == "pp"
                            x = f1(proton, a, b, c, d, J)
                            y = f2(proton, m[a], m[b], m[c], m[d], J)
                            worst[name] = max(worst[name], abs(x - y))
                        x = ours.get_pn(a, b, c, d, J)
                        y = theirs.get_pn(m[a], m[b], m[c], m[d], J)
                        worst["pn"] = max(worst["pn"], abs(x - y))
    assert max(worst.values()) < TBME_TOL, worst


@pytest.mark.parametrize(
    ("nucleus", "space", "ham", "snt"),
    [
        ("24Mg", "sd", "usdb", "usdb_from_int.snt"),
        ("44Ti", "fp", "kb3g", "kb3g_from_int.snt"),
        ("33Al", "spsdpf", "fsu9", "fsu9_A33.snt"),
        ("20Ne", "spsdpf", "fsu9", "fsu9_A20.snt"),
        ("62Ni", "f5pg9", "jun45", "jun45_from_int.snt"),  # (58/A)^0.3 as the .snt's method 1
        ("62Ni", "f5pg9", "jj44b", "jj44b_from_int.snt"),
    ],
)
def test_isospin_to_pn_matches_kshell_conversion(nucleus, space, ham, snt):
    """Our OXBASH reader + to_pn against KSHELL's nushell2snt on the same files."""
    path = SNT / snt
    if not path.exists():
        pytest.skip(f"{snt} not generated yet")
    ours = build_system(
        nucleus,
        space,
        ham,
        parity=1 if space != "spsdpf" else -1,
        hw=(1, 1) if space == "spsdpf" else None,
    ).coupled.to_pn()
    _, theirs = read_snt(path, sum(parse_nucleus(nucleus)))
    _assert_equivalent(ours, theirs)


@pytest.mark.parametrize(
    ("nucleus", "space", "ham", "snt"),
    [
        ("24Mg", "sdpn", "usdbpn", "usdbpn_from_int.snt"),  # mass factor (18/24)^0.3
        ("18O", "sdpn", "usdbpn", "usdbpn_from_int.snt"),
        ("62Ni", "jj44pn", "jj44pna", "jj44pna_from_int.snt"),  # pp and nn only
        ("64Ge", "jj44pn", "jj44bpn", "jj44bpn_from_int.snt"),
        ("104Sn", "jj55pn", "sn100pn", "sn100pn_A104.snt"),  # four files, nn scaled by 0.9
        ("110Te", "jj55pn", "sn100pn", "sn100pn_A104.snt"),  # no mass dependence
    ],
)
def test_pn_reader_matches_kshell_conversion(nucleus, space, ham, snt):
    """Every m-scheme element of a pn OXBASH Hamiltonian equals the nushell2snt route (1e-12).

    The .snt files were converted by nushell2snt.py printing 17 digits (make_snt.py).
    """
    from cosmo_gpu.interaction import read_pn_interaction, to_mscheme
    from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space

    from .test_interaction_pn import mscheme_difference

    path = SNT / snt
    if not path.exists():
        pytest.skip(f"{snt} not generated yet")
    Z, N = parse_nucleus(nucleus)
    ours_space = load_model_space(space)
    n_valence = Z + N - ours_space.core_z - ours_space.core_n
    ours = read_pn_interaction(load_hamiltonian_spec(ham, space), ours_space, n_valence)
    theirs_space, theirs = read_snt(path, Z + N)
    assert [(o.n, o.l, o.j2) for o in theirs_space.orbits] == [
        (o.n, o.l, o.j2) for o in ours_space.orbits
    ]
    worst = mscheme_difference(to_mscheme(ours), to_mscheme(theirs))
    assert max(worst.values()) < 1e-12, worst


#: KSHELL cases on a .snt converted from a pn OXBASH Hamiltonian: (space, Hamiltonian)
PN_CASES = {"60Zn_jj44bpn": ("jj44pn", "jj44bpn"), "104Te_sn100pn": ("jj55pn", "sn100pn")}


@pytest.mark.parametrize("name", sorted(PN_CASES))
def test_pn_reader_levels_match_kshell(name):
    """The catalogue names (our pn reader) give KSHELL's energies on the converted .snt."""
    if name not in RECORDS:
        pytest.skip(f"no KSHELL record {name}")
    rec = RECORDS[name]
    space, ham = PN_CASES[name]
    lev = compute_levels(
        rec["nucleus"],
        space,
        ham,
        nev=len(rec["energies"]),
        parity=rec["parity"],
        m2=rec["m2"],
        solver=SolverOptions(tol=1e-10),
    )
    assert lev.basis.dim == rec["dimension"]
    np.testing.assert_allclose(lev.energies, rec["energies"], atol=KSHELL_TOL, rtol=0)
    np.testing.assert_array_equal(np.rint(2 * lev.spins).astype(int), rec["jj"])


TRANSIT = {k: r for k, r in RECORDS.items() if isinstance(r.get("transit"), dict)}


@cache
def _kshell_states(name: str) -> tuple[Any, tuple[State, ...]]:
    """Our lowest states for a KSHELL case (same .snt), in energy order, with J."""
    rec = RECORDS[name]
    zv, nv = _valence(rec)
    space, _, _, inter = load_interaction(rec["nucleus"], None, None, SNT / rec["snt"])
    hw = tuple(rec["hw"]) if rec["hw"] is not None else None
    trunc = make_truncation(space, zv, nv, hw) if hw is not None else None
    basis = build_basis(space, zv, nv, m2=rec["m2"], parity=rec["parity"], truncation=trunc)
    H = hamiltonian_csr(basis, inter)
    nev = len(rec["energies"])
    if basis.dim <= 2000:
        _, V = sla.eigh(H.toarray())
        vecs = np.ascontiguousarray(V[:, :nev].T)
    else:
        res = block_lanczos(
            lambda X: np.ascontiguousarray((H @ X.T).T),
            basis.dim,
            nev,
            NumpyBackend(),
            SolverOptions(tol=1e-11),
        )
        vecs = res.eigenvectors
    jp, _ = jplus_csr(basis)
    j2 = np.rint(2 * j_expectation(vecs, jp, basis.m2)).astype(int)
    assert list(j2) == rec["jj"]
    return space, tuple(State(vecs[k], basis, int(j2[k])) for k in range(nev))


@pytest.mark.parametrize("name", sorted(TRANSIT) or ["none"])
@pytest.mark.parametrize("kind", ["E2", "M1"])
def test_transitions_match_kshell_transit(name: str, kind: str):
    if name == "none":
        pytest.skip("no transit data")
    rec = RECORDS[name]
    tr = rec["transit"]
    space, states = _kshell_states(name)
    if kind == "E2":
        op = e2(space, *tr["eff_charge"])
        scale = tr["b_fm"] ** 4
    else:
        op = m1(space, tr["gl"][0], tr["gs"][0], tr["gl"][1], tr["gs"][1])
        scale = 1.0
    cache_ = MatrixCache()
    rows = tr[kind]
    assert rows
    for j2a, ia, j2b, ib, _mred, b_fwd in rows:
        first, second = states[ia - 1], states[ib - 1]
        assert (first.j2, second.j2) == (j2a, j2b)
        ours = transition_strength(op, first, second, cache_) * scale
        # KSHELL prints 8 decimals and b to 5 (3e-6 relative in b^4). Its eigenvectors are good
        # to about sqrt(tol) = 1e-5 (the Lanczos test is on eigenvalues), so weak transitions
        # agree to about 1e-4 relative.
        tol = 1e-7 + 1e-4 * abs(b_fwd)
        assert ours == pytest.approx(b_fwd, abs=tol), (j2a, ia, j2b, ib)


@pytest.mark.parametrize("name", sorted(TRANSIT) or ["none"])
def test_occupations_match_kshell(name: str):
    if name == "none":
        pytest.skip("no transit data")
    rec = RECORDS[name]
    space, states = _kshell_states(name)
    for s, occ in zip(states, rec["occupations"], strict=True):
        for proton, key in ((True, "p"), (False, "n")):
            ours = [expectation(number(space, a, proton), s) for a in range(space.n_orbits)]
            np.testing.assert_allclose(ours, occ[key], atol=6e-4)


@pytest.mark.parametrize("nucleus", ["58Ni", "62Ni", "76Ge"])
def test_jun45_catalogue_matches_kshell_jun45_snt(nucleus):
    """Catalogue ``f5pg9``/``jun45`` (OXBASH, (58/A)^0.3) against KSHELL's distributed jun45.snt.

    The .snt scales its two-body elements by (A/58)^-0.3 (method 1) and the catalogue by its
    header's (58/A)^0.3: the same factor. KSHELL's file prints its elements to 5 decimals, so at
    A = 58 (factor 1) every element of the .snt is ours rounded to 5 decimals (the pn elements
    differ from ours by up to 5e-6 MeV, the 60Zn energies by 5e-6 MeV); at any A both sides
    carry exactly that factor.
    """
    a = sum(parse_nucleus(nucleus))
    space = load_model_space("f5pg9")
    spec = load_hamiltonian_spec("jun45", "f5pg9")
    ours = read_interaction(spec, space, a - 56).to_pn()
    ours58 = read_interaction(spec, space, 2).to_pn()
    _, theirs = read_snt(SNT / "jun45.snt", a)
    _, theirs58 = read_snt(SNT / "jun45.snt", 58)
    factor = (58 / a) ** 0.3
    o1, o2 = ours.space.orbits, theirs.space.orbits
    assert [(o.n, o.l, o.j2) for o in o1] == [(o.n, o.l, o.j2) for o in o2]
    np.testing.assert_array_equal(theirs.spe_p, ours.spe_p)
    np.testing.assert_array_equal(theirs.spe_n, ours.spe_n)
    n = len(o1)
    checked = 0
    for a_, b, c, d in np.ndindex(n, n, n, n):
        jlo = max(abs(o1[a_].j2 - o1[b].j2), abs(o1[c].j2 - o1[d].j2)) // 2
        jhi = min(o1[a_].j2 + o1[b].j2, o1[c].j2 + o1[d].j2) // 2
        for J in range(jlo, jhi + 1):
            for get in (
                lambda x, *k: x.get_like(True, *k),
                lambda x, *k: x.get_like(False, *k),
                lambda x, *k: x.get_pn(*k),
            ):
                k = (a_, b, c, d, J)
                v58, t58 = get(ours58, *k), get(theirs58, *k)
                # the A = 58 tables: KSHELL's elements are ours rounded to 5 decimals
                assert abs(round(v58, 5) - t58) < 1e-12, (k, v58, t58)
                # mass scaling: both sides are their A = 58 tables times (58/A)^0.3
                assert get(ours, *k) == pytest.approx(factor * v58, abs=1e-13)
                assert get(theirs, *k) == pytest.approx(factor * t58, abs=1e-13)
                checked += 1
    assert checked > 1000


#: KSHELL cases run on a catalogue file converted by nushell2snt (8 decimals): the catalogue
#: route (OXBASH reader, mass scaling from the file header) must give KSHELL's energies too.
#: JJ44B is left out: its header's power 0.30000001 is printed as 0.300000 in the .snt, which
#: moves its energies by about 1e-8 MeV.
CATALOGUE = {name: "jun45" for name, rec in RECORDS.items() if rec["snt"] == "jun45_from_int.snt"}


@pytest.mark.parametrize("name", sorted(CATALOGUE) or ["none"])
def test_catalogue_levels_match_kshell(name: str):
    if name == "none":
        pytest.skip("no catalogue-route KSHELL data")
    rec = RECORDS[name]
    lev = compute_levels(
        rec["nucleus"],
        "f5pg9",
        CATALOGUE[name],
        nev=len(rec["energies"]),
        parity=rec["parity"],
        m2=rec["m2"],
        solver=SolverOptions(tol=1e-10),
    )
    assert lev.basis.dim == rec["dimension"]
    np.testing.assert_allclose(lev.energies, rec["energies"], atol=KSHELL_TOL, rtol=0)
    np.testing.assert_array_equal(np.rint(2 * lev.spins).astype(int), rec["jj"])
