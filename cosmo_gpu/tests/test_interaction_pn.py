"""Proton-neutron OXBASH files: merged orbit lists, the pn reader, refusals.

KSHELL's ``nushell2snt.py`` route is checked in ``test_kshell.py``; here the pn files that are
the pn form of an isospin catalogue file must give its m-scheme interaction, and synthetic files
check the conventions (pn normalization, neutron-first pairs) and the error messages.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu.cosmo_xml import _rejection
from cosmo_gpu.interaction import (
    MSchemeInteraction,
    read_any_interaction,
    read_interaction,
    read_pn_interaction,
    to_mscheme,
)
from cosmo_gpu.modelspace import (
    HamiltonianSpec,
    InteractionFile,
    _default_interactions_dir,
    load_hamiltonian_spec,
    load_model_space,
    parse_hamiltonian,
    parse_valence_space,
)
from cosmo_gpu.truncation import OccupationRule

#: catalogue spaces with different proton and neutron orbit sets (jj56pn is defined twice)
DIFFERENT_SETS = (
    "ho",
    "gl",
    "n50j",
    "glekpn",
    "sne",
    "n82",
    "jj45pn",
    "jj56pn",
    "pb206",
    "jj67pn",
    "pbpop",
)
SAME_SETS = (
    "ppn",
    "sdpn",
    "zbmpn",
    "psdpn",
    "d3f7pn",
    "sdpfpn",
    "f7pn",
    "fppn",
    "jj44pn",
    "glepn",
    "slg",
    "sn",
    "jj55pn",
)


def mscheme_terms(m: MSchemeInteraction) -> dict[str, dict[tuple[int, ...], float]]:
    """The m-scheme terms of each kind as {index tuple: value}."""
    out = {}
    for kind in ("pp", "nn", "pn"):
        rows, values = getattr(m, kind), getattr(m, f"{kind}_v")
        out[kind] = {tuple(r): float(v) for r, v in zip(rows.tolist(), values, strict=True)}
    return out


def mscheme_difference(a: MSchemeInteraction, b: MSchemeInteraction) -> dict[str, float]:
    """Largest difference of every m-scheme element (missing terms are zero) and s.p. energy."""
    ta, tb = mscheme_terms(a), mscheme_terms(b)
    worst = {
        kind: max(
            (abs(ta[kind].get(k, 0.0) - tb[kind].get(k, 0.0)) for k in ta[kind] | tb[kind]),
            default=0.0,
        )
        for kind in ta
    }
    worst["spe"] = float(max(np.abs(a.spe_p - b.spe_p).max(), np.abs(a.spe_n - b.spe_n).max()))
    return worst


def test_coinciding_orbits_merge_into_one_list():
    sdpn, sd = load_model_space("sdpn"), load_model_space("sd")
    assert [(o.name, o.n, o.l, o.j2, o.index) for o in sdpn.orbits] == [
        (o.name, o.n, o.l, o.j2, o.index) for o in sd.orbits
    ]
    assert sdpn.neutron_labels == (4, 5, 6)
    assert sdpn.proton_neutron
    assert not sd.proton_neutron
    assert sdpn.label_species(2) == (True, 1)
    assert sdpn.label_species(5) == (False, 1)
    assert sdpn.orbit_position(6) == 2
    with pytest.raises(ValueError, match=r"label 7 .*labels \[1, 2, 3, 4, 5, 6\]"):
        sdpn.label_species(7)


@pytest.mark.parametrize("name", SAME_SETS)
def test_same_orbit_catalogue_spaces_load(name):
    space = load_model_space(name)
    assert space.proton_neutron
    assert sorted(space.neutron_labels) == list(range(space.n_orbits + 1, 2 * space.n_orbits + 1))


@pytest.mark.parametrize("name", DIFFERENT_SETS)
def test_different_orbit_sets_are_refused(name):
    with pytest.raises(
        NotImplementedError, match="separate proton and neutron orbit sets are not supported yet"
    ):
        load_model_space(name)


def _space_xml(orbitals: str) -> ET.Element:
    return ET.fromstring(
        f'<valencespace name="x"><core name="16O" N="8" Z="8"/>{orbitals}</valencespace>'
    )


def test_merge_refusals():
    pn = '<orbital n="0" l="2" j="5/2" type="pn" index="1"/>'
    p = '<orbital n="0" l="2" j="5/2" type="p" index="2"/>'
    n = '<orbital n="0" l="2" j="5/2" type="n" index="3"/>'
    with pytest.raises(NotImplementedError, match="mixed"):
        parse_valence_space(_space_xml(pn + p + n))
    with pytest.raises(NotImplementedError, match="separate proton and neutron"):
        parse_valence_space(_space_xml(p))
    with pytest.raises(ValueError, match="type 'q'"):
        parse_valence_space(_space_xml(p.replace('"p"', '"q"')))
    with pytest.raises(ValueError, match="repeated orbital index"):
        parse_valence_space(_space_xml(p + n.replace('"3"', '"2"')))


def _catalogue_pn_hamiltonians() -> list[tuple[str, str]]:
    root = ET.parse(_default_interactions_dir() / "int.xml").getroot()
    pairs = {(h.get("name", ""), h.get("valencespace", "")) for h in root.iter("hamiltonian")}
    return sorted((h, s) for h, s in pairs if s in SAME_SETS)


@pytest.mark.parametrize(("ham", "space_name"), _catalogue_pn_hamiltonians())
def test_every_same_orbit_catalogue_hamiltonian_reads(ham, space_name):
    space = load_model_space(space_name)
    inter = read_pn_interaction(load_hamiltonian_spec(ham, space_name), space, 4)
    assert inter.pp
    assert inter.nn
    assert inter.spe_p.shape == inter.spe_n.shape == (space.n_orbits,)


@pytest.mark.parametrize(
    ("pn_ham", "pn_space", "iso_ham", "iso_space", "n_valence", "tol"),
    [
        ("usdbpn", "sdpn", "usdb", "sd", 2, 1e-12),  # mass factor 1
        ("usdbpn", "sdpn", "usdb", "sd", 8, 1e-12),  # (18/24)^0.3
        ("usdapn", "sdpn", "usda", "sd", 5, 1e-12),
        ("sdmpn", "sdpn", "sdm", "sd", 4, 1e-12),
        ("fpd6npn", "fppn", "fpd6n", "fp", 4, 1e-7),  # the pn file prints 8 decimals
    ],
)
def test_pn_file_equals_its_isospin_file(pn_ham, pn_space, iso_ham, iso_space, n_valence, tol):
    """Independent of nushell2snt: the pn form of an isospin file gives the same m-scheme H."""
    pn = to_mscheme(
        read_pn_interaction(
            load_hamiltonian_spec(pn_ham, pn_space), load_model_space(pn_space), n_valence
        )
    )
    iso_space_ = load_model_space(iso_space)
    iso = to_mscheme(
        read_interaction(load_hamiltonian_spec(iso_ham, iso_space), iso_space_, n_valence)
    )
    worst = mscheme_difference(pn, iso)
    assert max(worst.values()) < tol, worst


def test_reader_for_the_wrong_kind_of_space_refuses():
    sd, sdpn = load_model_space("sd"), load_model_space("sdpn")
    with pytest.raises(ValueError, match="read_pn_interaction"):
        read_interaction(load_hamiltonian_spec("usdbpn", "sdpn"), sdpn, 2)
    with pytest.raises(ValueError, match="isospin space"):
        read_pn_interaction(load_hamiltonian_spec("usdb", "sd"), sd, 2)
    assert read_any_interaction(load_hamiltonian_spec("usdb", "sd"), sd, 2).space is sd
    assert read_any_interaction(load_hamiltonian_spec("usdbpn", "sdpn"), sdpn, 2).space is sdpn


# sdpn labels: protons 1 = 0d3/2, 2 = 0d5/2, 3 = 1s1/2; neutrons 4, 5, 6 the same orbits
SDPN_HEADER = "{count} 1.0 2.0 3.0 4.0 5.0 6.0"


def _read_lines(tmp_path: Path, lines: list[str], scale: float = 1.0):
    path = tmp_path / "x.int"
    path.write_text(SDPN_HEADER.format(count=len(lines)) + "\n" + "\n".join(lines) + "\n")
    spec = HamiltonianSpec("x", "sdpn", (InteractionFile(path, tbme_scale=scale),))
    return read_pn_interaction(spec, load_model_space("sdpn"), 2)


def test_pn_conventions(tmp_path):
    """s.p. energies per species, the 1/sqrt(2) per pair of two orbits, the T sum and phases."""
    inter = _read_lines(
        tmp_path,
        [
            "2 5 2 5 1 0 1.0",  # d5p d5n, J=1 T=0: one orbit per pair, no factor
            "2 5 2 5 2 1 0.5",  # J=2 T=1: like J odd for two like nucleons, fine for pn
            "2 4 2 4 1 0 1.0",  # d5p d3n: 1/sqrt(2) per pair
            "2 4 2 4 1 1 3.0",  # the same pn element with T=1: summed
            "4 2 1 5 1 0 1.0",  # n d3, p d5 (neutron first) | p d3, n d5
            "2 2 2 2 0 1 -2.0",  # pp
            "5 5 5 5 0 1 -1.0",  # nn
        ],
        scale=2.0,
    )
    np.testing.assert_array_equal(inter.spe_p, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(inter.spe_n, [4.0, 5.0, 6.0])
    assert inter.pn[(1, 1, 1, 1, 1)] == 2.0
    assert inter.pn[(1, 1, 1, 1, 2)] == 1.0
    assert inter.pn[(1, 0, 1, 0, 1)] == pytest.approx(2.0 * (1.0 + 3.0) / 2)
    # <d5p d3n|: exchange of a neutron-first pair, phase (-1)^(5/2 + 3/2 - J - T) = -1 at J=1 T=0
    assert inter.pn[(0, 1, 1, 0, 1)] == pytest.approx(-2.0 * 1.0 / 2)
    assert inter.pp == {(1, 1, 1, 1, 0): -4.0}
    assert inter.nn == {(1, 1, 1, 1, 0): -2.0}
    assert inter.get_pn(1, 0, 1, 0, 1) == pytest.approx(4.0)
    assert len(inter.pn) == 4


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("2 2 2 2 1 1 1.0", "J\\+T odd"),  # two protons in one orbit, J odd
        ("2 2 2 2 0 0 1.0", "J\\+T odd"),
        ("1 2 1 2 1 0 1.0", "T=1"),  # two protons with T=0
        ("2 4 2 2 1 1 1.0", "does not conserve charge"),
        ("2 5 2 5 6 1 1.0", "J=6 is not reachable"),
        ("2 5 2 5 1 2 1.0", "T=2"),
        ("2 7 2 5 1 1 1.0", "orbit label 7"),
    ],
)
def test_impossible_pn_lines_are_refused(tmp_path, line, reason):
    with pytest.raises(ValueError, match=f"x.int, line 2.*{reason}"):
        _read_lines(tmp_path, [line])


def test_inconsistent_pn_duplicates_are_refused(tmp_path):
    # <d5p d3n|V|d5p d3n> J=1 T=0 written twice, once with the pairs exchanged (phase +1 at
    # J=1 T=0: (-1)^(4-1-0) = -1 per pair, two pairs)
    inter = _read_lines(tmp_path, ["2 4 2 4 1 0 1.0", "4 2 4 2 1 0 1.0"])
    assert inter.pn[(1, 0, 1, 0, 1)] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="inconsistent"):
        _read_lines(tmp_path, ["2 4 2 4 1 0 1.0", "4 2 4 2 1 0 -1.0"])


def test_missing_label_energy(tmp_path):
    path = tmp_path / "x.int"
    path.write_text("1 1 2 3 4 5 6 7.0\n2 2 2 2 0 1 1.0\n")
    spec = HamiltonianSpec("x", "sdpn", (InteractionFile(path),))
    with pytest.raises(ValueError, match="nonzero s.p. energy 7.0 for orbit label 7"):
        read_pn_interaction(spec, load_model_space("sdpn"), 2)


def test_parse_hamiltonian_of_a_pn_space():
    root = ET.parse(_default_interactions_dir() / "int.xml").getroot()
    h = next(h for h in root.iter("hamiltonian") if h.get("name") == "sn100pn")
    spec = parse_hamiltonian(h)
    assert [f.path.name for f in spec.files] == [
        "sn100pp.int",
        "sn100nn.int",
        "sn100pn.int",
        "sn100co.int",
    ]
    assert [f.tbme_scale for f in spec.files] == [1.0, 0.9, 1.0, 1.0]


def test_rejection_labels_must_match_their_type_in_a_pn_space():
    """CoSMo reads a label of the other species as that species' first level: refused here."""
    sdpn = load_model_space("sdpn")
    p_label, n_label = sdpn.orbits[0].index, sdpn.neutron_labels[0]

    def rule(label: int, kind: str) -> OccupationRule:
        xml = f'<rejection NMAX="2"><orbital index="{label}" type="{kind}"/></rejection>'
        return _rejection(ET.fromstring(xml), sdpn)

    proton, neutron = rule(p_label, "p"), rule(n_label, "n")
    assert proton.proton_orbits[0]
    assert not proton.neutron_orbits[0]
    assert neutron.neutron_orbits[0]
    assert not neutron.proton_orbits[0]
    for label, kind in ((n_label, "p"), (p_label, "n"), (p_label, "pn")):
        with pytest.raises(ValueError, match="label of sdpn"):
            rule(label, kind)
