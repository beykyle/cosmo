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


NA22 = DATA / "cosmo_usdb" / "22Na_usdb+.xml"
NA22_MATRIX = '<matrix name="22Na_usdb_M0T0+.HH" format="pp"/>'


def _na22(tmp_path: Path, attrs: str, nev: int):
    """22Na from its CoSMo system file, with ``attrs`` (TT, JJ) on its <matrix>."""
    text = NA22.read_text(encoding="utf-8-sig")
    assert NA22_MATRIX in text
    path = tmp_path / NA22.name
    new = NA22_MATRIX.replace("/>", f" {attrs}/>")
    path.write_text(text.replace(NA22_MATRIX, new, 1), encoding="utf-8")
    return compute_levels("", None, None, nev=nev, system=read_cosmo_xml(path), solver=TIGHT)


def _labels(lev) -> list[tuple[int, int, int]]:
    """(2J, 2T, n-th level of that J and T) of each level."""
    seen: dict[tuple[int, int], int] = {}
    out = []
    for j2, t2 in zip(doubled_t(lev.spins), doubled_t(lev.isospins), strict=True):
        seen[(j2, t2)] = seen.get((j2, t2), 0) + 1
        out.append((int(j2), int(t2), seen[(j2, t2)]))
    return out


@pytest.mark.parametrize(
    ("attrs", "pushed"),
    [('TT="1.0"', "T"), ('JJ="0.2"', "J"), ('TT="1.0" JJ="0.2"', "both")],
)
def test_tt_and_jj_terms_leave_the_energies(tmp_path: Path, attrs: str, pushed: str):
    """CoSMo's TT T-T+ and JJ J-J+ terms reorder the solve, but every reported energy is that
    of the same state (matched by J, T and order) without them; with good J and T the
    subtracted expectation values are CoSMo's rounded TT [T(T+1) - Tz(Tz+1)] and JJ J(J+1);
    with TT alone the T = Tz states are eigenvalues untouched (the term vanishes on them)."""
    ref = _na22(tmp_path, "", 30)
    lev = _na22(tmp_path, attrs, 10)
    assert ref.term_shift is None
    assert lev.term_shift is not None
    assert lev.isospins is not None
    by_label = dict(zip(_labels(ref), ref.energies, strict=True))
    for label, e in zip(_labels(lev), lev.energies, strict=True):
        assert e == pytest.approx(by_label[label], abs=1e-9), label
    np.testing.assert_array_equal(np.diff(lev.energies) >= 0, True)  # sorted, as CoSMo
    j2, t2 = doubled_t(lev.spins), doubled_t(lev.isospins)
    expect = np.zeros(len(j2))
    if pushed in ("T", "both"):
        expect += (t2 / 2) * (t2 / 2 + 1)  # Tz = 0
    if pushed in ("J", "both"):
        expect += 0.2 * (j2 / 2) * (j2 / 2 + 1)
    np.testing.assert_allclose(lev.term_shift, expect, atol=1e-12)
    assert lev.ground_of_h() == pytest.approx(float(np.min(lev.energies + expect)), abs=1e-12)
    if pushed == "T":  # T = Tz: no shift at all (<T-T+> = 0), the levels of H itself
        np.testing.assert_allclose(lev.term_shift[t2 == 0], 0.0, atol=1e-12)
    labels = _labels(lev)
    assert labels != _labels(ref)[: len(labels)]  # the terms did push states out


def test_tt_shift_in_the_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from cosmo_gpu.cli import main

    text = NA22.read_text(encoding="utf-8-sig")
    path = tmp_path / NA22.name
    path.write_text(text.replace(NA22_MATRIX, NA22_MATRIX.replace("/>", ' TT="1"/>')))
    assert main(["levels", str(path), "-n", "10"]) == 0
    out = capsys.readouterr().out
    assert "# H + 1 T-T+ + 0 J^2 solved (CoSMo's TT, JJ)" in out
    rows = [ln.split() for ln in out.splitlines() if ln.split() and ln.split()[0].isdigit()]
    assert [r[4] for r in rows[:4]] == ["0", "0", "1", "0"]  # 0+ T = 1: solved at 2.86 MeV,
    assert rows[2][1:4] == ["-57.578164", "0.8647", "0+"]  # listed at its energy under H


def test_tt_with_broken_isospin_reports_the_energy_under_h():
    """22Na with a (strong) Coulomb force: T is not good, and TT <T-T+> comes off each
    eigenvalue, so every reported energy is <H> of its eigenvector (H without TT), not the
    eigenvalue with the whole term kept (2 MeV on the T ~ 1 level) nor CoSMo's rounded
    TT [T(T+1) - Tz(Tz+1)]."""
    from cosmo_gpu.solve import FormulaTerms, setup_system, solve_system

    terms = FormulaTerms(coulomb=8.0)
    plain = setup_system("22Na", "sd", "usdb", terms=terms)
    su = setup_system("22Na", "sd", "usdb", terms=terms, tt=1.0)
    lev = solve_system(su, 10, solver=TIGHT)
    assert lev.vectors is not None
    assert lev.isospins is not None
    assert lev.term_shift is not None
    h = _expectation(plain.basis, lev.vectors, plain.inter, False)
    np.testing.assert_allclose(lev.energies, h, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(np.diff(lev.energies) >= 0, True)
    t2 = doubled_t(lev.isospins)
    off = np.abs(2 * lev.isospins - t2)
    assert np.all(off > 2e-4)  # isospin is broken on every level (not good to 1e-4)
    t1 = np.flatnonzero(t2 == 2)
    assert t1.size  # a T ~ 1 state among them: <T-T+> ~ 2, not 0 (nor the whole term kept)
    np.testing.assert_allclose(lev.term_shift[t1], 2.0, atol=1e-2)
    rounded = (t2 / 2) * (t2 / 2 + 1)  # Tz = 0: CoSMo's rounded form, close but not <H>
    assert 1e-6 < np.max(np.abs(lev.term_shift - rounded)) < 1e-2
    # The ground state of H + TT T-T+ is the lowest of E + shift, as for the strength functions
    assert lev.ground_of_h() == pytest.approx(float(np.min(lev.energies + lev.term_shift)))


def test_tt_and_jj_are_refused_on_the_multi_gpu_path(monkeypatch: pytest.MonkeyPatch):
    """Sharded eigenvectors cannot give <T-T+> or <J^2>: refused before any GPU work."""
    from cosmo_gpu import solve

    monkeypatch.setattr(solve, "slurm_world", lambda: (0, 2))
    for tt, jj in ((1.0, 0.0), (0.0, 0.2)):
        su = solve.setup_system("24Mg", "sd", "usdb", tt=tt, jj=jj)
        assert su.basis.dim > solve.DENSE_LIMIT
        with pytest.raises(ValueError, match="multi-GPU path"):
            solve.solve_system(su, 5, "gpu")


def test_lawson_with_jj_sorts_after_every_shift():
    """6Li (1hw, psdpf .snt) with --lawson 1 and JJ 0.3: beta_cm <O> reorders the levels too,
    so they are sorted once both shifts are off; every per-level array follows the order and
    each energy is still the solve's eigenvalue minus both shifts."""
    from cosmo_gpu.solve import setup_system, solve_system

    snt = DATA / "kshell" / "snt" / "psdpf_A17.snt"
    su = setup_system("6Li", None, None, snt=snt, parity=-1, hw=(1, 1), beta_cm=1.0, jj=0.3)
    lev = solve_system(su, 10, solver=TIGHT)
    assert lev.vectors is not None
    assert lev.cm_shift is not None
    assert lev.term_shift is not None
    assert lev.n_cm is not None
    assert lev.isospins is not None
    np.testing.assert_array_equal(np.diff(lev.energies) >= 0, True)
    np.testing.assert_allclose(lev.term_shift, 0.3 * lev.spins * (lev.spins + 1), atol=1e-12)
    eig = lev.energies + lev.cm_shift + lev.term_shift  # eigenvalues of the operator solved
    np.testing.assert_allclose(eig, _expectation(su.basis, lev.vectors, su.inter, False), atol=1e-9)
    np.testing.assert_allclose(lev.n_cm, lev.cm_shift / 6, atol=1e-12)
    assert lev.ground_of_h() == pytest.approx(float(np.min(eig)), abs=1e-12)
    assert not np.all(np.diff(eig) >= 0)  # the solve's order is not the reported one


def _no_t(*args: object, **kw: object) -> None:
    raise MemoryError("out of device memory")


def test_tt_kept_when_t_cannot_be_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Out of memory for <T-T+> after the solve: TT stays in the energies (``tt_kept``),
    ``term_shift`` holds JJ alone, ground_of_h is still the operator's lowest eigenvalue, and
    the header says TT was not subtracted (not that the terms were)."""
    from cosmo_gpu import solve
    from cosmo_gpu.cli import main

    text = NA22.read_text(encoding="utf-8-sig")
    path = tmp_path / NA22.name
    path.write_text(text.replace(NA22_MATRIX, NA22_MATRIX.replace("/>", ' TT="1" JJ="0.2"/>')))
    su = solve.setup_system("", None, None, system=read_cosmo_xml(path))
    ref = solve.solve_system(su, 6, solver=TIGHT)
    assert ref.term_shift is not None
    assert not ref.tt_kept
    monkeypatch.setattr(solve, "_expectation", _no_t)  # T is the only expectation here
    lev = solve.solve_system(su, 6, solver=TIGHT)
    assert lev.isospins is None
    assert lev.tt_kept
    assert lev.term_shift is not None
    np.testing.assert_allclose(lev.term_shift, 0.2 * lev.spins * (lev.spins + 1), atol=1e-12)
    eig = lev.energies + lev.term_shift
    np.testing.assert_allclose(np.sort(eig), np.sort(ref.energies + ref.term_shift), atol=1e-8)
    np.testing.assert_array_equal(np.diff(lev.energies) >= 0, True)
    assert lev.ground_of_h() == pytest.approx(float(np.min(eig)), abs=1e-12)
    assert main(["levels", str(path), "-n", "6"]) == 0
    out, err = capsys.readouterr()
    assert "T not computed (out of device memory)" in err
    assert "# H + 1 T-T+ + 0.2 J^2 solved (CoSMo's TT, JJ); JJ subtracted per level\n" in out
    assert "the terms are subtracted" not in out
    assert "# TT not subtracted: T could not be computed" in out
