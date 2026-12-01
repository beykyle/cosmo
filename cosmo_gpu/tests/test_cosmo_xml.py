from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu.basis import build_basis
from cosmo_gpu.cli import main
from cosmo_gpu.cosmo_xml import read_cosmo_xml
from cosmo_gpu.solve import compute_levels
from cosmo_gpu.truncation import make_truncation

DATA = Path(__file__).parent / "data"
XMLS = sorted([*DATA.glob("cosmo_usdb/*.xml"), *DATA.glob("cosmo_fsu9/*.xml")])
SIZED = [p for p in XMLS if read_cosmo_xml(p).cosmo_dimension is not None]


def test_sized_files():
    """Both the ``<?ManyBodyStates?>`` instruction and the element form carry CoSMo's size."""
    assert {p.stem for p in XMLS} - {p.stem for p in SIZED} == {"19O_usdb+", "20Ne_usdb+"}


@pytest.mark.parametrize("path", SIZED, ids=lambda p: p.stem)
def test_dimension_matches_cosmo_file(path: Path):
    s = read_cosmo_xml(path)
    trunc = (
        make_truncation(s.space, s.z_val, s.n_val, s.hw, s.occupation)
        if (s.hw or s.occupation)
        else None
    )
    basis = build_basis(s.space, s.z_val, s.n_val, m2=s.m2, parity=s.parity, truncation=trunc)
    assert basis.dim == s.cosmo_dimension


def test_reads_system_attributes():
    s = read_cosmo_xml(DATA / "cosmo_fsu9" / "33Al_1hw-.xml")
    assert (s.z_val, s.n_val, s.m2, s.parity, s.hw) == (13, 20, 1, -1, (1, 1))
    assert s.space.name == "spsdpf"
    assert s.hamiltonian.name == "fsu9"
    assert len(s.hamiltonian.files) == 6
    assert s.hamiltonian.files[-1].tbme_scale == 10.0
    assert s.cosmo_dimension == 23842
    assert s.cosmo_states[0].parity == -1


def test_reads_rejection():
    s = read_cosmo_xml(DATA / "cosmo_usdb" / "24Mg_rej+.xml")
    (rule,) = s.occupation
    names = [o.name for o in s.space.orbits]
    chosen = {names[i] for i, on in enumerate(rule.proton_orbits) if on}
    assert chosen == {"1s1", "0d3"}
    assert rule.neutron_orbits == rule.proton_orbits
    assert (rule.nmin, rule.nmax) == (0, 2)
    assert s.hw is None


@pytest.mark.parametrize("name", ["cosmo_usdb/18O_usdb+.xml", "cosmo_fsu9/33Al_0hw+.xml"])
def test_energies_match_states_in_file(name: str):
    s = read_cosmo_xml(DATA / name)
    lev = compute_levels("", None, None, nev=len(s.cosmo_states), system=s)
    cosmo = np.array([st.energy for st in s.cosmo_states])
    np.testing.assert_allclose(lev.energies, cosmo, atol=1.1e-3)
    np.testing.assert_array_equal(
        np.rint(2 * lev.spins).astype(int), [st.j2 for st in s.cosmo_states]
    )


def _write_variant(tmp_path: Path, src: Path, old: str, new: str) -> Path:
    out = tmp_path / src.name
    text = src.read_text(encoding="utf-8-sig")
    assert old in text
    out.write_text(text.replace(old, new, 1), encoding="utf-8")
    return out


def test_several_systems_need_a_name(tmp_path: Path):
    src = DATA / "cosmo_fsu9" / "33Al_0hw+.xml"
    text = src.read_text(encoding="utf-8-sig")
    start, end = text.index("<system "), text.index("</system>") + len("</system>")
    copy = text[start:end].replace('name="33Al_fsu9_M1T7+"', 'name="other"', 1)
    path = tmp_path / "two.xml"
    path.write_text(text[:end] + copy + text[end:], encoding="utf-8")
    found = r"choose one system \(found \['33Al_fsu9_M1T7\+', 'other'\]\)"
    with pytest.raises(ValueError, match=found):
        read_cosmo_xml(path)
    assert read_cosmo_xml(path, "other").name == "other"


def test_jj_shift_is_read_from_the_first_matrix(tmp_path: Path):
    src = DATA / "cosmo_usdb" / "24Mg_rej+.xml"
    path = _write_variant(tmp_path, src, "<rejection ", '<matrix JJ="0.5"/><rejection ')
    s = read_cosmo_xml(path)
    assert (s.tt, s.jj) == (0.0, 0.5)
    assert (read_cosmo_xml(src).tt, read_cosmo_xml(src).jj) == (0.0, 0.0)


def test_matrices_with_different_shifts_are_refused(tmp_path: Path):
    """CoSMo adds the first <matrix>'s JJ/TT to H and subtracts the last one's per state."""
    src = DATA / "cosmo_usdb" / "24Mg_rej+.xml"
    two = '<matrix JJ="0.5"/><matrix JJ="0.5" TT="1"/><rejection '
    path = _write_variant(tmp_path, src, "<rejection ", two)
    with pytest.raises(ValueError, match="different TT or JJ"):
        read_cosmo_xml(path)
    same = '<matrix JJ="0.5"/><matrix JJ="0.5" TT="0"/><rejection '
    path = _write_variant(tmp_path, src, "<rejection ", same)
    assert read_cosmo_xml(path).jj == 0.5


def test_system_excludes_other_sources():
    s = read_cosmo_xml(DATA / "cosmo_fsu9" / "33Al_0hw+.xml")
    with pytest.raises(ValueError, match="system file"):
        compute_levels("33Al", "spsdpf", "fsu9", system=s)


def test_cli_runs_on_xml(capsys: pytest.CaptureFixture[str]):
    assert main(["levels", str(DATA / "cosmo_fsu9" / "33Al_0hw+.xml"), "-n", "3"]) == 0
    out = capsys.readouterr().out
    assert "matches CoSMo 119" in out
    assert "CoSMo E" in out


def test_rejection_without_type_is_neutrons_only(tmp_path: Path):
    """As CoSMo's XsysmbsOMP: an orbital with no ``type`` restricts the neutron orbit only."""
    src = DATA / "cosmo_usdb" / "24Mg_rej+.xml"
    text = src.read_text(encoding="utf-8-sig")
    path = tmp_path / src.name
    path.write_text(
        text.replace(
            ' type="pn" index="3"/>\n\t\t\t<orbital name="0d3" n="0" l="2" j="3/2" type="pn"',
            ' index="3"/>\n\t\t\t<orbital name="0d3" n="0" l="2" j="3/2"',
            1,
        ),
        encoding="utf-8",
    )
    (rule,) = read_cosmo_xml(path).occupation
    assert not any(rule.proton_orbits)
    assert sum(rule.neutron_orbits) == 2


def test_missing_attributes_follow_cosmo(tmp_path: Path):
    """No Zv/Nv: Z and N from Av and Tz; no Jz: A mod 2; no HWMAX: an error."""
    src = DATA / "cosmo_fsu9" / "33Al_0hw+.xml"
    path = _write_variant(
        tmp_path, src, 'Nv="20" Zv="13" A="33" Tz="7/2" Jz="1/2"', 'A="33" Tz="7/2"'
    )
    s = read_cosmo_xml(path)
    assert (s.z_val, s.n_val, s.m2) == (13, 20, 1)
    hw = DATA / "cosmo_fsu9" / "33Al_1hw-.xml"
    text = hw.read_text(encoding="utf-8-sig")
    bad = tmp_path / "nohwmax.xml"
    bad.write_text(text.replace('HWMAX="1"', "", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="HWMAX"):
        read_cosmo_xml(bad)


def test_hamiltonian_without_file_or_terms_names_the_system_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """A system file's <hamiltonian> with no <file> and no Coulomb/Delta: the error says so,
    without the --add hint (a system file refuses --add)."""
    src = DATA / "cosmo_usdb" / "22Na_usdb+.xml"
    text = src.read_text(encoding="utf-8-sig")
    start, end = text.index("\t\t<file format"), text.index("</file>") + len("</file>")
    path = tmp_path / src.name
    path.write_text(text[:start] + text[end:], encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        main(["levels", str(path)])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "the system file's Hamiltonian usdb has no interaction <file> and no Coulomb" in err
    assert "--add" not in err
