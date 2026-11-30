"""Malformed or unsupported input files are refused with a message naming file and line."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosmo_gpu.interaction import read_interaction
from cosmo_gpu.modelspace import HamiltonianSpec, InteractionFile, ModelSpace
from cosmo_gpu.snt import read_snt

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
        read_snt(f, 2)


def test_snt_pn_pair_in_one_orbit_with_odd_j_is_allowed(tmp_path):
    f = write_snt(tmp_path / "ok.snt", ["2 5 2 5 1 -1.0"])
    _, inter = read_snt(f, 2)
    assert inter.pn == {(1, 1, 1, 1, 1): -1.0}
