"""f5pg9 with JUN45 against CoSMo (DEXHVJTcsb, XSHLEMB): 60Zn and 62Ni, levels and B(E2).

References: ``data/cosmo_jj44_reference.json`` (extracted from CoSMo's logs and its ``XSHLEMB``
output; the system files are in ``data/cosmo_jj44/``). CoSMo scales the two-body elements by
its ``formulascale`` (58/A)^0.3 and reads the file in float32, so inputs are rounded the same
way here. Only states CoSMo converged (eigenvector error < 1e-6) are compared; CoSMo prints
energies to 6 decimals and B(E2) (e_p = 1.5, e_n = 0.5, in e^2 b^4) to 6 significant digits.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmo_gpu.lanczos import SolverOptions
from cosmo_gpu.modelspace import load_model_space
from cosmo_gpu.operators import MatrixCache, State, e2, transition_strength
from cosmo_gpu.solve import Levels, compute_levels

REF = json.loads((Path(__file__).parent / "data" / "cosmo_jj44_reference.json").read_text())
E_TOL = 6e-7
CONVERGED = 1e-6


@cache
def _levels(nucleus: str) -> Levels:
    nev = len(REF["nuclei"][nucleus]["states"]) + 2
    return compute_levels(
        nucleus,
        "f5pg9",
        "jun45",
        nev=nev,
        parity=1,
        solver=SolverOptions(tol=1e-10),
        cosmo_float32=True,
    )


def _name(j2: int, index: int) -> str:
    js = str(j2 // 2) if j2 % 2 == 0 else f"{j2}/2"
    return f"{js}+({index})"


@cache
def _states(nucleus: str) -> dict[str, tuple[float, State]]:
    """Our states named like CoSMo's (J, parity, index within J), with their energies."""
    lev = _levels(nucleus)
    assert lev.vectors is not None
    j2 = np.rint(2 * lev.spins).astype(int)
    out = {}
    for k in range(len(j2)):
        idx = int(np.sum(j2[: k + 1] == j2[k]))
        out[_name(int(j2[k]), idx)] = (
            float(lev.energies[k]),
            State(lev.vectors[k], lev.basis, int(j2[k])),
        )
    return out


@pytest.mark.parametrize("nucleus", sorted(REF["nuclei"]))
def test_levels_match_cosmo(nucleus: str) -> None:
    ref = REF["nuclei"][nucleus]
    lev = _levels(nucleus)
    assert lev.converged
    assert lev.basis.dim == ref["dim"]
    ours = list(zip(lev.energies, np.rint(2 * lev.spins).astype(int), strict=True))
    n = 0
    for st in ref["states"]:
        if st["vector_error"] >= CONVERGED:
            continue
        hits = [j2 for e, j2 in ours if abs(e - st["E"]) < E_TOL]
        assert st["j2"] in hits, st
        n += 1
    assert n >= 7


def _cosmo_energy(nucleus: str, name: str) -> float | None:
    """CoSMo's energy of a named state if it converged (its J-order name is then ours too)."""
    ref = REF["nuclei"][nucleus]["states"]
    counts: dict[int, int] = {}
    for st in ref:
        counts[st["j2"]] = counts.get(st["j2"], 0) + 1
        if _name(st["j2"], counts[st["j2"]]) == name:
            return float(st["E"]) if st["vector_error"] < CONVERGED else None
    return None


@pytest.mark.parametrize("nucleus", sorted(REF["nuclei"]))
def test_e2_match_cosmo(nucleus: str) -> None:
    states = _states(nucleus)
    op = e2(load_model_space("f5pg9"), *REF["e2_charges"])
    cache_ = MatrixCache()
    n = 0
    rows: list[Any] = REF["nuclei"][nucleus]["E2"]
    for ini, fin, b in rows:
        e_i, e_f = _cosmo_energy(nucleus, ini), _cosmo_energy(nucleus, fin)
        if e_i is None or e_f is None:
            continue
        (ours_i, s_i), (ours_f, s_f) = states[ini], states[fin]
        # the J-order names agree: same energies (an unconverged CoSMo state below would shift them)
        assert abs(ours_i - e_i) < E_TOL, ini
        assert abs(ours_f - e_f) < E_TOL, fin
        ours = transition_strength(op, s_i, s_f, cache_)
        assert ours == pytest.approx(b, rel=2e-5, abs=1e-6), (ini, fin)
        n += 1
    assert n > 10
