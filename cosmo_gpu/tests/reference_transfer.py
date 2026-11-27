"""Particle-number-changing operators as stored matrices: a+, a and charge exchange.

The oracle for the rectangular operator tables (``operator_tables.transfer_tables``), for
tests only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from cosmo_gpu.basis import MBasis
from cosmo_gpu.operator_tables import TRANSFER_DELTA as _DELTA

from .reference_transfer_kernels import build_csc_transfer


@dataclass(frozen=True)
class TransferTerms:
    """Terms that change particle numbers, all of one kind.

    * ``CREATE_P`` / ``CREATE_N``: ``v a+_c`` (``a`` unused).
    * ``ANNIHILATE_P`` / ``ANNIHILATE_N``: ``v a_a`` (``c`` unused).
    * ``CX_PN``: ``v a+_(p,c) a_(n,a)``; ``CX_NP``: ``v a+_(n,c) a_(p,a)``.
    """

    kind: int
    c: NDArray[np.int32]
    a: NDArray[np.int32]
    v: NDArray[np.float64]


def transfer_operator(dst: MBasis, src: MBasis, terms: TransferTerms) -> sp.csr_matrix:
    """Assemble the stored matrix of a particle-number-changing operator from ``src`` to ``dst``.

    States are ``a+_(protons) a+_(neutrons) |0>``, so a single neutron operator passes the
    proton string and picks up ``(-1)^Z`` with ``Z`` the proton number it meets.
    """
    dz, dn = _DELTA[terms.kind]
    if (
        dst.protons.n_particles - src.protons.n_particles,
        dst.neutrons.n_particles - src.neutrons.n_particles,
    ) != (dz, dn):
        msg = f"term kind {terms.kind} changes (Z, N) by {(dz, dn)}; the bases do not"
        raise ValueError(msg)
    P, N = src.protons, src.neutrons
    Pd, Nd = dst.protons, dst.neutrons
    src_t = (
        src.block_offset,
        src.block_psub,
        src.block_nsub,
        P.sub_start,
        N.sub_start,
        P.dets,
        N.dets,
    )
    dst_t = (dst.block_of, dst.block_offset)
    lookup = (
        Pd.sorted_dets,
        Pd.det_sub,
        Pd.det_local,
        Nd.sorted_dets,
        Nd.det_sub,
        Nd.det_local,
        Nd.sub_start,
    )
    n_chunks = max(1, min(src.dim, 64 * numba.get_num_threads()))
    indptr, indices, data = build_csc_transfer(
        src.dim,
        n_chunks,
        src_t,
        dst_t,
        lookup,
        terms.kind,
        np.ascontiguousarray(terms.c, dtype=np.int32),
        np.ascontiguousarray(terms.a, dtype=np.int32),
        np.ascontiguousarray(terms.v, dtype=np.float64),
    )
    mat = sp.csc_matrix((data, indices, indptr), shape=(dst.dim, src.dim))
    return sp.csr_matrix(mat)
