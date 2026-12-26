"""Proton-neutron catalogue Hamiltonians against CoSMo, from CoSMo's own system XMLs.

``tests/data/cosmo_pn/``: 22Na in ``sdpn`` with ``usdbcdpn`` (USDB plus Coulomb and the
isovector and isotensor terms: pp, nn and pn all differ, mass scaling on) and 60Zn in
``jj44pn`` with ``jj44bpn``; reference energies to 6 decimals from ``DEXHVJTcsb``
(``cosmo-runs/scripts/regen/cosmo/extract_pn.py``). The XML's ``<valencespace>`` is read by
``parse_valence_space`` (proton and neutron orbitals merged), numbers as float32 as CoSMo.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu.cosmo_xml import read_cosmo_xml
from cosmo_gpu.lanczos import SolverOptions
from cosmo_gpu.solve import setup_system, solve_system

DATA = Path(__file__).parent / "data" / "cosmo_pn"
REF = json.loads((DATA / "cosmo_pn_reference.json").read_text())
E_TOL = 6e-7  # 6 decimals, float32 inputs (test_cosmo_usdb)


@pytest.mark.parametrize("name", ["22Na_usdbcdpn+", "60Zn_jj44bpn+"])
def test_pn_hamiltonian_levels_match_cosmo(name):
    system = read_cosmo_xml(DATA / f"{name}.xml")
    assert system.space.proton_neutron
    states = REF[name]["states"]
    assert max(err for _, _, err in states) < 1e-7  # every CoSMo state converged
    su = setup_system("", None, None, system=system, cosmo_float32=True)
    lev = solve_system(su, len(states) + 2, solver=SolverOptions(tol=1e-11))
    assert lev.converged
    n = len(states)
    np.testing.assert_allclose(lev.energies[:n], [e for e, _, _ in states], atol=E_TOL, rtol=0)
    np.testing.assert_array_equal(
        np.rint(2 * lev.spins[:n]).astype(int), [j2 for _, j2, _ in states]
    )
