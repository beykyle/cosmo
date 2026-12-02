"""Published JUN45 results reproduced (stage 8): Honma et al., Phys. Rev. C 80, 064323 (2009).

TABLE III of the paper lists, for each state, the calculated excitation energy and the magnetic
moments with free and with quenched (0.7 gs) spin g factors. The catalogue ``f5pg9``/``jun45`` is
the paper's TABLE I with its (A/58)^-0.3 mass dependence; the paper diagonalizes in the full
space. Both quantities are independent of the oscillator length, so they test the Hamiltonian,
the mass scaling and the eigenvectors without a convention for b. The values, with their source,
are in ``data/published_jun45.json`` as printed (3 decimals).

93 of the 102 printed values agree to every digit. Nine differ by about one unit in the last
digit (``DEVIATIONS``): both moments of the 60Ni 2+ (-0.2712 / -0.1899 against -0.270 / -0.189)
and seven excitation energies, by at most 0.93 keV (65Ni 9/2+, 62Cu 4+, 64Cu 1+ and 6-, 65Cu
5/2-, 64Zn 2+, 65Zn first 3/2-). Rounding the printed TBMEs (4 decimals) moves these values by
about 1e-4, so it does not explain them; the paper does not say more about how they were computed.
"""

from __future__ import annotations

import json
from functools import cache
from math import pi, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmo_gpu.modelspace import load_model_space
from cosmo_gpu.operators import MatrixCache, State, m1, static_moment
from cosmo_gpu.solve import compute_levels

DATA = json.loads((Path(__file__).parent / "data" / "published_jun45.json").read_text())
SPACE = "f5pg9"
#: nuclei with more than 20,000 M-scheme states in a parity: run with -m slow
HEAVY = {"62Cu", "63Cu", "64Cu", "65Cu", "62Zn", "63Zn", "64Zn", "65Zn"}
#: (nucleus, J pi, index, quantity): printed values off by up to 1.3 units in the last digit
DEVIATIONS = {
    ("60Ni", "2+", 1, "mu_free"),
    ("60Ni", "2+", 1, "mu_eff"),
    ("65Ni", "9/2+", 1, "ex_cal"),
    ("62Cu", "4+", 1, "ex_cal"),
    ("64Cu", "1+", 1, "ex_cal"),
    ("64Cu", "6-", 1, "ex_cal"),
    ("65Cu", "5/2-", 1, "ex_cal"),
    ("64Zn", "2+", 1, "ex_cal"),
    ("65Zn", "3/2-", 1, "ex_cal"),
}


def _j2_parity(jpi: str) -> tuple[int, int]:
    j, sign = jpi[:-1], jpi[-1]
    j2 = int(j[:-2]) if j.endswith("/2") else 2 * int(j)
    return j2, 1 if sign == "+" else -1


@cache
def _ground(nucleus: str) -> float:
    """Lowest energy of the nucleus over both parities."""
    return min(
        float(compute_levels(nucleus, SPACE, "jun45", 1, parity=p).energies[0]) for p in (1, -1)
    )


@cache
def _state(nucleus: str, jpi: str, index: int) -> tuple[float, State]:
    """Energy and state of the ``index``-th ``jpi`` level, solved at M = J."""
    j2, parity = _j2_parity(jpi)
    lev = compute_levels(nucleus, SPACE, "jun45", 4 + index, parity=parity, m2=j2)
    assert lev.vectors is not None
    spins = np.rint(2 * lev.spins).astype(int)
    k = [i for i, s in enumerate(spins) if s == j2][index - 1]
    return float(lev.energies[k]), State(lev.vectors[k], lev.basis, j2)


def _moment(state: State, quench: float) -> float:
    g = DATA["g_free"]
    op = m1(load_model_space(SPACE), g["gl_p"], quench * g["gs_p"], g["gl_n"], quench * g["gs_n"])
    return sqrt(4 * pi / 3) * static_moment(op, state, MatrixCache())


def _params() -> list[Any]:
    out = []
    for row in DATA["levels"]:
        marks = [pytest.mark.slow] if row["nucleus"] in HEAVY else []
        name = f"{row['nucleus']}-{row['jpi']}({row['index']})"
        out.append(pytest.param(row, id=name, marks=marks))
    return out


def _check(row: dict[str, Any], key: str, ours: float) -> None:
    printed = row[key]
    decimals = len(printed.split(".")[1])
    if (row["nucleus"], row["jpi"], row["index"], key) in DEVIATIONS:
        assert abs(ours - float(printed)) < 1.3 * 10.0**-decimals, (key, ours, printed)
        assert round(ours, decimals) != pytest.approx(float(printed), abs=1e-9)  # still differs
        return
    assert round(ours, decimals) == pytest.approx(float(printed), abs=1e-9), (key, ours, printed)


@pytest.mark.parametrize("row", _params())
def test_jun45_table3(row: dict[str, Any]) -> None:
    energy, state = _state(row["nucleus"], row["jpi"], row["index"])
    _check(row, "ex_cal", energy - _ground(row["nucleus"]))
    _check(row, "mu_free", _moment(state, 1.0))
    _check(row, "mu_eff", _moment(state, DATA["gs_quench"]))
