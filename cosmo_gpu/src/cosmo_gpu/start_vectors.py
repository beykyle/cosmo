"""Start vectors from a smaller truncation: solve it, embed its lowest states.

A random start spends the first thousand or more matvecs of a large solve just finding the
low-lying region (28Si spsdpf 1-3ħω: E0 from -183 to -289 MeV over ~5,000 matvecs). The
lowest eigenvectors of a smaller truncation of the same space are already close to it,
cheap to compute, and embed exactly (every determinant pair of the smaller basis is one of
the larger basis's: same space, M and parity). The smaller truncation is an Nħω window (1ħω
inside 1-3ħω) and/or occupation windows (pf: at most 4 nucleons outside 0f7/2).
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from numpy.typing import NDArray

from cosmo_gpu.backend import NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis, SpeciesBasis, build_basis
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.onthefly import hamiltonian_operator
from cosmo_gpu.operator_tables import expand_to_csr, hamiltonian_tables
from cosmo_gpu.truncation import make_truncation, parse_rejection

SMALL_DENSE = 2000  # windows up to this dimension are solved densely


def _species_map(small: SpeciesBasis, large: SpeciesBasis) -> tuple[NDArray[np.int32], ...]:
    """Large (sub-block, local index) of each determinant of ``small``, in ``small.dets`` order."""
    i = np.searchsorted(large.sorted_dets, small.dets)
    i = np.minimum(i, len(large.sorted_dets) - 1)
    if not np.array_equal(large.sorted_dets[i], small.dets):
        msg = "the smaller basis has determinants the larger one lacks"
        raise ValueError(msg)
    return large.det_sub[i], large.det_local[i]


def embed_positions(small: MBasis, large: MBasis) -> NDArray[np.int64]:
    """Position in ``large`` of each basis state of ``small`` (same space, M and parity)."""
    if small.m2 != large.m2 or small.parity != large.parity:
        msg = "the two bases differ in M or parity"
        raise ValueError(msg)
    p_sub, p_loc = _species_map(small.protons, large.protons)
    n_sub, n_loc = _species_map(small.neutrons, large.neutrons)
    out = np.empty(small.dim, dtype=np.int64)
    sp_start, sn_start = small.protons.sub_start, small.neutrons.sub_start
    l_ndim = large.neutrons.sub_dim
    for b in range(small.n_blocks):
        ps, ns = small.block_psub[b], small.block_nsub[b]
        pi = np.arange(sp_start[ps], sp_start[ps + 1])
        ni = np.arange(sn_start[ns], sn_start[ns + 1])
        lps, lns = np.unique(p_sub[pi]), np.unique(n_sub[ni])
        if len(lps) != 1 or len(lns) != 1:
            msg = "a sub-block of the smaller basis spans several sub-blocks of the larger"
            raise ValueError(msg)
        lb = large.block_id(int(lps[0]), int(lns[0]))
        if lb < 0:
            msg = "a block of the smaller basis is missing from the larger"
            raise ValueError(msg)
        pos = (
            large.block_offset[lb]
            + p_loc[pi].astype(np.int64)[:, None] * int(l_ndim[lns[0]])
            + n_loc[ni].astype(np.int64)[None, :]
        )
        out[small.block_offset[b] : small.block_offset[b + 1]] = pos.ravel()
    return out


def smaller_basis(
    large: MBasis, hw: tuple[int, int] | None = None, rejections: tuple[str, ...] = ()
) -> MBasis:
    """Return the basis of the same nucleus, space, M and parity in a smaller truncation.

    ``hw`` is an Nħω window and ``rejections`` are occupation windows (``ORBS:TYPE:NMIN:NMAX``).
    Both apply on top of ``large``'s own truncation (the windows intersect, the occupation
    rules add up), so the result is always a sub-basis of ``large``.
    """
    if hw is None and not rejections:
        msg = "a smaller truncation needs an Nħω window or occupation windows"
        raise ValueError(msg)
    space = large.space
    zv, nv = large.protons.n_particles, large.neutrons.n_particles
    own = large.truncation
    if own is not None and own.hw is not None:
        hw = own.hw if hw is None else (max(hw[0], own.hw[0]), min(hw[1], own.hw[1]))
        if hw[0] > hw[1]:
            msg = f"the start window and the run's window {own.hw} do not overlap"
            raise ValueError(msg)
    rules = (own.occupation if own is not None else ()) + tuple(
        parse_rejection(r, space) for r in rejections
    )
    trunc = make_truncation(space, zv, nv, hw, rules)
    return build_basis(space, zv, nv, m2=large.m2, parity=large.parity, truncation=trunc)


def embed_rows(
    vectors: NDArray[np.float64], positions: NDArray[np.int64], start: int, width: int
) -> NDArray[np.float64]:
    """Place the rows of ``vectors`` (small basis) in the larger basis's ``[start, start+width)``.

    Zeros elsewhere: one rank's shard of the embedded start block.
    """
    out = np.zeros((vectors.shape[0], width))
    mask = (positions >= start) & (positions < start + width)
    out[:, positions[mask] - start] = vectors[:, mask]
    return out


def window_start(
    large: MBasis,
    inter: MSchemeInteraction,
    hw: tuple[int, int] | None,
    nvec: int,
    gpu: bool = False,
    rejections: tuple[str, ...] = (),
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Lowest ``nvec`` eigenvectors of a smaller truncation and their positions in ``large``.

    Solved to a loose residual (1e-6: a start vector needs no more), on the GPU when ``gpu``,
    densely when the smaller basis is small. Fewer than ``nvec`` rows come back when the
    smaller basis has fewer states.
    """
    small = smaller_basis(large, hw, rejections)
    nvec = min(nvec, small.dim)
    if small.dim <= SMALL_DENSE:
        w, v = sla.eigh(expand_to_csr(hamiltonian_tables(small, inter)).toarray())
        vecs = np.ascontiguousarray(v[:, :nvec].T)
    else:
        backend: VectorBackend
        if gpu:
            from cosmo_gpu.backend_cupy import CupyBackend
            from cosmo_gpu.onthefly_cuda import hamiltonian_cuda

            matvec, backend = hamiltonian_cuda(small, inter).matvec, CupyBackend()
        else:
            matvec, backend = hamiltonian_operator(small, inter).matvec, NumpyBackend()
        res = block_lanczos(matvec, small.dim, nvec, backend, SolverOptions(tol=1e-6))
        vecs = backend.to_host(res.eigenvectors)
        del matvec, res  # the operator's tables and the basis
        if gpu:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
    return vecs, embed_positions(small, large)
