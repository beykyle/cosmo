"""Malformed or unsupported input files are refused with a message naming file and line."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu.cosmo_xml import read_cosmo_xml
from cosmo_gpu.interaction import read_interaction
from cosmo_gpu.modelspace import (
    HamiltonianSpec,
    InteractionFile,
    ModelSpace,
    load_hamiltonian_spec,
    load_model_space,
    parse_hamiltonian,
)
from cosmo_gpu.snt import read_snt
from cosmo_gpu.solve import _spec_interaction
from cosmo_gpu.truncation import parse_hw

DATA = Path(__file__).parent / "data"

# sd space labels (int.xml): 1 = 0d3/2, 2 = 0d5/2, 3 = 1s1/2
SD_HEADER = "3  1.0  2.0  3.0"

# a minimal sd .snt: 3 proton orbits (1-3), 3 neutron orbits (4-6), same labels as above
SND_ORBITS = """3 3 8 8
1 0 2 3 -1
2 0 2 5 -1
3 1 0 1 -1
4 0 2 3 1
5 0 2 5 1
6 1 0 1 1
6 0
1 1 1.0
2 2 2.0
3 3 3.0
4 4 1.0
5 5 2.0
6 6 3.0
"""


def read_int(path: Path, sd_space: ModelSpace) -> None:
    read_interaction(HamiltonianSpec("x", "sd", (InteractionFile(path),)), sd_space, 2)


def write_snt(path: Path, tbmes: list[str], count: int | None = None) -> Path:
    n = len(tbmes) if count is None else count
    path.write_text(SND_ORBITS + f"{n} 0\n" + "\n".join(tbmes) + "\n")
    return path


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("2 2 2 2 1 1 5.0", "J\\+T odd"),  # two d5/2 nucleons, J=1 T=1: Pauli forbidden
        ("2 2 2 2 0 0 5.0", "J\\+T odd"),
        ("3 3 3 3 2 0 5.0", "not reachable"),  # two s1/2 cannot make J=2
        ("1 3 1 3 3 1 5.0", "not reachable"),
        ("1 2 1 2 2 2 5.0", "neither 0 nor 1"),
    ],
)
def test_int_impossible_tbme(tmp_path, sd_space, line, reason):
    f = tmp_path / "bad.int"
    f.write_text(f"! comment\n{SD_HEADER}\n2 2 2 2 0 1 -1.0\n{line}\n")
    with pytest.raises(ValueError, match=rf"bad\.int, line 4: .*{reason}"):
        read_int(f, sd_space)


def test_int_zero_valued_impossible_tbme_is_refused(tmp_path, sd_space):
    f = tmp_path / "bad.int"
    f.write_text(f"{SD_HEADER}\n2 2 2 2 1 1 0.0\n")
    with pytest.raises(ValueError, match="line 2"):
        read_int(f, sd_space)


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("2 2 2 2 1 5.0", "J\\+T odd"),  # pp d5/2 pair with odd J
        ("5 5 5 5 3 5.0", "J\\+T odd"),  # nn
        ("3 3 3 3 2 5.0", "not reachable"),  # pp s1/2 pair, J=2
        ("3 6 3 6 2 5.0", "not reachable"),  # pn s1/2 s1/2, J=2
    ],
)
def test_snt_impossible_tbme(tmp_path, line, reason):
    f = write_snt(tmp_path / "bad.snt", ["2 2 2 2 0 -1.0", line])
    with pytest.raises(ValueError, match=rf"bad\.snt, line 17: .*{reason}"):
        read_snt(f, 18)


def test_snt_pn_pair_in_one_orbit_with_odd_j_is_allowed(tmp_path):
    f = write_snt(tmp_path / "ok.snt", ["2 5 2 5 1 -1.0"])
    _, inter = read_snt(f, 18)
    assert inter.pn == {(1, 1, 1, 1, 1): -1.0}


# ------------------------------------------------------------------ silently ignored constructs


@pytest.mark.parametrize("name", ["jispeff18", "jispeff19", "nloeff18", "nloeff19"])
def test_tagfile_hamiltonian_is_not_implemented(name):
    with pytest.raises(NotImplementedError, match="tagfile"):
        load_hamiltonian_spec(name, "sdeff")


def test_jisp_hamiltonian_is_not_implemented():
    h = ET.fromstring(
        '<hamiltonian name="j" valencespace="sd"><file><name>usdb.int</name></file>'
        '<jispfile name="x.bin"/></hamiltonian>'
    )
    with pytest.raises(NotImplementedError, match="jispfile"):
        parse_hamiltonian(h)


def _xml_variant(tmp_path: Path, old: str, new: str) -> Path:
    src = DATA / "cosmo_usdb" / "18O_usdb+.xml"
    text = src.read_text(encoding="utf-8-sig")
    assert old in text
    out = tmp_path / src.name
    out.write_text(text.replace(old, new, 1), encoding="utf-8")
    return out


MATRIX = '<matrix name="18O_usdb_M0T2+.HH" format="pp"/>'


def test_tt_shift_is_read(tmp_path):
    path = _xml_variant(tmp_path, MATRIX, '<matrix name="m" format="pp" TT="0.5"/>')
    s = read_cosmo_xml(path)
    assert (s.tt, s.jj) == (0.5, 0.0)


@pytest.mark.parametrize(
    ("ham", "matrices", "beta"),
    [
        ("", '<matrix Lawson="5"/>', 5.0),
        ('Lawson="7"', '<matrix Lawson="0"/>', 0.0),  # Lawson="0" on <matrix> wins
        ('Lawson="7"', "<matrix/>", 7.0),
        ('Lawson="7"', '<matrix/><matrix Lawson="3"/>', 7.0),  # only the first <matrix> counts
        ("", '<matrix/><matrix Lawson="3"/>', 0.0),
    ],
)
def test_lawson_from_first_matrix_as_cosmo(tmp_path, ham, matrices, beta):
    path = _ham_variant(tmp_path, ham, matrices)
    assert read_cosmo_xml(path).hamiltonian.lawson == beta


def _ham_variant(tmp_path: Path, ham: str, matrices: str) -> Path:
    path = _xml_variant(tmp_path, MATRIX, matrices)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('<hamiltonian name="usdb"', f'<hamiltonian {ham} name="usdb"', 1))
    return path


@pytest.mark.parametrize("attr", ["Coulomb", "Delta"])
@pytest.mark.parametrize(
    ("ham", "matrices", "value"),
    [
        ('{a}="0.5"', "<matrix/>", 0.5),
        ("", '<matrix {a}="0.5"/>', 0.5),
        ('{a}="0.5"', '<matrix {a}="0"/>', 0.0),  # {a}="0" on <matrix> wins, as Lawson
        ('{a}="0.5"', '<matrix/><matrix {a}="0"/>', 0.5),  # only the first <matrix> counts
        ("", '<matrix/><matrix {a}="0.5"/>', 0.0),
        ('{a}="0"', '<matrix {a}=""/>', 0.0),
    ],
)
def test_coulomb_and_delta_as_cosmo(tmp_path, attr, ham, matrices, value):
    path = _ham_variant(tmp_path, ham.format(a=attr), matrices.format(a=attr))
    h = read_cosmo_xml(path).hamiltonian
    assert (h.coulomb, h.delta) == ((value, 0.0) if attr == "Coulomb" else (0.0, value))


def test_catalogue_coulomb_is_applied_to_protons(sd_space):
    """A ``Coulomb`` attribute adds e^2/b times |r1 - r2|^-1 to pp: nn and pn are unchanged."""
    xml = (
        '<hamiltonian name="c" valencespace="sd" Coulomb="{c}" Delta="0">'
        "<file><name>usdb.int</name></file></hamiltonian>"
    )
    with_c = parse_hamiltonian(ET.fromstring(xml.format(c="1.44")))
    without = parse_hamiltonian(ET.fromstring(xml.format(c="0")))
    assert (with_c.coulomb, with_c.delta) == (1.44, 0.0)
    a = _spec_interaction(with_c, sd_space, 2, None, False)
    b = _spec_interaction(without, sd_space, 2, None, False)
    assert np.array_equal(a.nn_v, b.nn_v)
    assert np.array_equal(a.pn_v, b.pn_v)
    assert np.abs(a.pp_v - b.pp_v).max() > 0.1


def test_hamiltonian_without_files_needs_a_term(sd_space):
    """No ``<file>`` is a Hamiltonian of formula terms only; with none, nothing to build."""
    empty = parse_hamiltonian(ET.fromstring('<hamiltonian name="e" valencespace="sd"/>'))
    assert empty.files == ()
    with pytest.raises(ValueError, match="hamiltonian e has no interaction file and no formula"):
        _spec_interaction(empty, sd_space, 2, None, False)
    sdi = parse_hamiltonian(ET.fromstring('<hamiltonian name="e" valencespace="sd" Delta="1"/>'))
    inter = _spec_interaction(sdi, sd_space, 2, None, False)
    assert not inter.spe_p.any()
    assert len(inter.pn_v) > 0


# ------------------------------------------------------------------ .snt counts and duplicates


def test_snt_repeated_one_body_line(tmp_path):
    f = tmp_path / "dup.snt"
    f.write_text(SND_ORBITS.replace("1 1 1.0\n", "1 1 1.0\n1 1 1.0\n").replace("6 0\n", "7 0\n"))
    f.write_text(f.read_text() + "1 0\n2 2 2 2 0 -1.0\n")
    with pytest.raises(ValueError, match=r"dup\.snt, line 10: repeated one-body term \(1, 1\)"):
        read_snt(f, 18)


def test_snt_rows_after_the_declared_two_body_count(tmp_path):
    f = write_snt(tmp_path / "short.snt", ["2 2 2 2 0 -1.0", "2 2 2 2 2 -0.5"], count=1)
    with pytest.raises(ValueError, match=r"short\.snt, line 17: .*1 two-body .*2 2 2 2 2 -0\.5"):
        read_snt(f, 18)


# ------------------------------------------------------------------ orbit labels


def test_int_bad_orbit_label(tmp_path, sd_space):
    f = tmp_path / "bad.int"
    f.write_text(f"{SD_HEADER}\n2 2 2 2 0 1 -1.0\n2 4 2 4 1 0 -1.0\n")
    with pytest.raises(ValueError, match=r"bad\.int, line 3: orbit label 4 is not in"):
        read_int(f, sd_space)


def test_int_trailing_zero_spes_are_ignored(tmp_path, sd_space):
    f = tmp_path / "extra.int"
    f.write_text("1  1.0 2.0 3.0 0. 0.0 0\n2 2 2 2 0 1 -1.0\n")
    read_int(f, sd_space)


def test_int_trailing_nonzero_spe_is_an_error(tmp_path, sd_space):
    f = tmp_path / "extra.int"
    f.write_text("1  1.0 2.0 3.0 0. 17.\n2 2 2 2 0 1 -1.0\n")
    with pytest.raises(
        ValueError, match=r"extra\.int, line 1: nonzero s\.p\. energy 17\.0 for orbit label 5"
    ):
        read_int(f, sd_space)


def test_fpd6n_loads_without_its_trailing_zero_spes():
    fp = load_model_space("fp")
    inter = read_interaction(load_hamiltonian_spec("fpd6n", "fp"), fp, 2)
    assert list(inter.spe) == [-9.073, -8.198, -2.348, -7.649]


def test_int_inconsistent_duplicate_names_file_labels(tmp_path, sd_space):
    f = tmp_path / "dup.int"
    f.write_text(f"{SD_HEADER}\n1 3 1 3 1 0 -1.0\n3 1 3 1 1 0 -2.0\n")
    with pytest.raises(ValueError, match=r"dup\.int, line 3: <3 1\|V\|3 1> J=1 T=0: incons"):
        read_int(f, sd_space)


@pytest.mark.parametrize(
    ("tbme", "match"),
    [
        ("2 7 2 7 1 -1.0", "line 17: orbit label 7 is not"),
        ("0 2 2 2 2 -1.0", "line 17: orbit label 0 is not"),
    ],
)
def test_snt_bad_orbit_label(tmp_path, tbme, match):
    f = write_snt(tmp_path / "bad.snt", ["2 2 2 2 0 -1.0", tbme])
    with pytest.raises(ValueError, match=rf"bad\.snt, {match}"):
        read_snt(f, 18)


def test_snt_bad_one_body_label(tmp_path):
    f = tmp_path / "bad.snt"
    f.write_text(SND_ORBITS.replace("6 6 3.0", "9 9 3.0") + "1 0\n2 2 2 2 0 -1.0\n")
    with pytest.raises(ValueError, match=r"bad\.snt, line 14: orbit label 9 is not"):
        read_snt(f, 18)


def test_snt_inconsistent_duplicate_names_file_labels(tmp_path):
    f = write_snt(tmp_path / "dup.snt", ["2 5 2 5 1 -1.0", "2 5 2 5 1 -2.0"])
    with pytest.raises(ValueError, match=r"dup\.snt, line 17: <2 5\|V\|2 5> J=1: incons"):
        read_snt(f, 18)


# ------------------------------------------------------------------ system XML attributes


def test_system_without_parity_in_a_mixed_space(tmp_path):
    src = DATA / "cosmo_fsu9" / "33Al_0hw+.xml"
    path = tmp_path / src.name
    text = src.read_text(encoding="utf-8-sig")
    path.write_text(text.replace(' P="+" name=', " name=", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="33Al_fsu9_M1T7\\+.*mixes parities.*P"):
        read_cosmo_xml(path)
    assert read_cosmo_xml(path, parity=-1).parity == -1  # --parity supplies it


def test_system_without_parity_in_a_one_parity_space(tmp_path):
    path = _xml_variant(tmp_path, ' P="+" name=', " name=")
    assert read_cosmo_xml(path).parity == 1
    # the same file with odd-l orbits and one valence nucleon: parity -
    text = path.read_text(encoding="utf-8").replace('l="2"', 'l="3"').replace('l="0"', 'l="1"')
    path.write_text(text.replace('Av="2" Nv="2"', 'Av="1" Nv="1"', 1), encoding="utf-8")
    assert read_cosmo_xml(path).parity == -1


def test_many_body_states_element_gives_the_dimension():
    assert read_cosmo_xml(DATA / "cosmo_usdb" / "18O_usdb+.xml").cosmo_dimension == 14


# ------------------------------------------------------------------ truncation windows


@pytest.mark.parametrize("text", ["-3", "2:1", "-1:2", "x", "1:y", ":2", "1:"])
def test_bad_hw_window(text):
    with pytest.raises(ValueError, match="bad Nhw window"):
        parse_hw(text)


@pytest.mark.parametrize(("text", "window"), [("3", (0, 3)), ("0", (0, 0)), ("1:2", (1, 2))])
def test_hw_window(text, window):
    assert parse_hw(text) == window
