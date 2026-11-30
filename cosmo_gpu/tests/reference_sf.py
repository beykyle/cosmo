"""Spectroscopic factors one pair of states at a time: the CoSMo-validated reference.

``creation_matrix`` is ``a+_(j, m)`` between two bases, applied from its transfer tables.

``spectroscopic_factor`` computes ``S = |<f||a+_j||i>|^2 / (2 J_f + 1)`` from one m-scheme
matrix element and J+ ladders (``operators.reduced_matrix_element``). It is checked against
CoSMo's XSHLSF (``test_cosmo_ops.py``) and the ``transfer`` command's S against it
(``test_cli_ops.py``).
"""

from __future__ import annotations

import numpy as np

from cosmo_gpu.basis import MBasis
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import CREATE_N, CREATE_P, transfer_tables
from cosmo_gpu.operators import MatrixCache, State, reduced_matrix_element


def creation_matrix(
    space: ModelSpace, orbit: int, m2: int, proton: bool, dst: MBasis, src: MBasis
) -> OnTheFlyOperator:
    """``a+_(orbit, m2)`` for one species from ``src`` to ``dst``, applied from its tables."""
    k = int(np.flatnonzero((space.morb_orbit == orbit) & (space.morb_m2 == m2))[0])
    kind = CREATE_P if proton else CREATE_N
    return OnTheFlyOperator(transfer_tables(dst, src, kind, [k], [0], [1.0]))


def spectroscopic_factor(
    space: ModelSpace,
    orbit: int,
    proton: bool,
    i: State,
    f: State,
    cache: MatrixCache | None = None,
) -> float:
    """``S = |<f||a+_j||i>|^2 / (2 J_f + 1)`` for adding one nucleon in ``orbit``."""
    j2 = space.orbits[orbit].j2
    if abs(f.j2 - i.j2) > j2 or f.j2 + i.j2 < j2:
        return 0.0
    if f.basis.parity != i.basis.parity * space.orbits[orbit].parity:
        return 0.0

    def comp(q2: int, dst: MBasis, src: MBasis) -> OnTheFlyOperator:
        return creation_matrix(space, orbit, q2, proton, dst, src)

    rme = reduced_matrix_element(i, f, comp, j2, cache)
    return rme**2 / (f.j2 + 1)
