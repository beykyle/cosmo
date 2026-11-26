"""Every state of a small space: dense diagonalization of H + alpha J^2.

For M-scheme dimensions up to a few times 10^4 (two D x D float64 arrays: 31 GB at
D = 44,133) the whole spectrum is in reach of LAPACK (CPU) or cuSOLVER through CuPy (GPU).
H commutes with J^2, so ``H + alpha J^2`` has the same eigenvectors; states of different J
that are degenerate in H are split by ``alpha [J(J+1) - J'(J'+1)]`` and come out unmixed, so
every eigenvector has good J. The energies are ``E = lambda - alpha J(J+1)``, with J read from
``<J^2> = |J+ psi|^2 + M(M+1)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from numpy.typing import NDArray

from cosmo_gpu.basis import MBasis
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import expand_to_csr, hamiltonian_tables, jplus_tables
from cosmo_gpu.operators import (
    THREEJ_MIN,
    MatrixCache,
    State,
    creation_matrix,
    reduced_matrix_element,
    threej,
)

DENSE_MAX = 60_000  # above this the two dense arrays need more than about 57 GB


@dataclass
class Spectrum:
    """All eigenpairs of one basis: energies ascending, J, and eigenvectors as rows."""

    basis: MBasis
    energies: NDArray[np.float64]
    spins: NDArray[np.float64]
    vectors: NDArray[np.float64]


def _j_of(jsq: NDArray[np.float64]) -> NDArray[np.float64]:
    """J from J(J+1)."""
    return 0.5 * (np.sqrt(1.0 + 4.0 * np.maximum(jsq, 0.0)) - 1.0)


def j_squared(basis: MBasis, vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """``<J^2>`` of each row of ``vectors`` (``|J+ psi|^2 + M(M+1)``, J+ on the fly)."""
    tables, _ = jplus_tables(basis)
    jp = OnTheFlyOperator(tables).matvec(vectors)
    m = basis.m2 / 2.0
    norm = np.einsum("ij,ij->i", vectors, vectors)
    jsq: NDArray[np.float64] = np.einsum("ij,ij->i", jp, jp) / norm + m * (m + 1.0)
    return jsq


def j_squared_matrix(basis: MBasis) -> NDArray[np.float64]:
    """Dense ``J^2 = J- J+ + M(M+1) = J+^T J+ + M(M+1)`` on ``basis``."""
    tables, _ = jplus_tables(basis)
    jp = expand_to_csr(tables)
    m = basis.m2 / 2.0
    return np.asarray((jp.T @ jp).toarray()) + m * (m + 1.0) * np.eye(basis.dim)


def all_states(
    basis: MBasis, inter: MSchemeInteraction, alpha: float = 0.1, gpu: bool = False
) -> Spectrum:
    """Every eigenstate of ``inter`` on ``basis``, each with good J.

    ``alpha`` (MeV) shifts each J by ``alpha J(J+1)`` during the diagonalization only; any
    positive value splits degenerate states of different J. ``gpu`` diagonalizes with CuPy.

    Raises
    ------
    ValueError
        If the dimension exceeds ``DENSE_MAX``.
    """
    if basis.dim > DENSE_MAX:
        msg = f"dimension {basis.dim} is above DENSE_MAX={DENSE_MAX} for a dense solve"
        raise ValueError(msg)
    A = expand_to_csr(hamiltonian_tables(basis, inter)).toarray()
    A += alpha * j_squared_matrix(basis)
    if gpu:
        import cupy as cp

        lam_d, vec_d = cp.linalg.eigh(cp.asarray(A))
        lam, vec = cp.asnumpy(lam_d), cp.asnumpy(vec_d)
    else:
        lam, vec = sla.eigh(A, overwrite_a=True, check_finite=False, driver="evr")
    vectors = np.ascontiguousarray(vec.T)
    jsq = j_squared(basis, vectors)
    energies = lam - alpha * jsq
    order = np.argsort(energies, kind="stable")
    return Spectrum(basis, energies[order], _j_of(jsq[order]), vectors[order])


def addition_amplitudes(
    space: ModelSpace, orbit: int, proton: bool, low: Spectrum, high: Spectrum
) -> NDArray[np.float64]:
    """Reduced amplitudes ``<f||a+_j||i>`` from every state of ``low`` to every state of ``high``.

    ``high`` holds one more nucleon (of the given species) than ``low``. One sparse a+_(j,m)
    with ``m = M_f - M_i`` and one dense product give every m-scheme element at once, and the
    Wigner-Eckart factor ``(-1)^(J_f - M_f) (J_f j J_i; -M_f m M_i)`` turns them into reduced
    amplitudes (rows: ``high`` states, columns: ``low``). Pairs whose 3j vanishes at these M
    are computed one by one with J+ ladders (``operators.reduced_matrix_element``); pairs that
    angular momentum or parity forbids are 0. ``S = A^2 / (2 J_f + 1)`` is the spectroscopic
    factor for adding the nucleon.
    """
    j2 = space.orbits[orbit].j2
    m2 = high.basis.m2 - low.basis.m2
    if abs(m2) != 1:
        msg = f"the two bases differ by 2M = {m2}, not one nucleon's 2m = +-1"
        raise ValueError(msg)
    a = creation_matrix(space, orbit, m2, proton, high.basis, low.basis)
    C: NDArray[np.float64] = high.vectors @ (a @ low.vectors.T)  # <f M_f| a+_(j,m) |i M_i>
    jf2 = np.rint(2 * high.spins).astype(int)
    ji2 = np.rint(2 * low.spins).astype(int)
    out = np.zeros_like(C)
    if high.basis.parity != low.basis.parity * space.orbits[orbit].parity:
        return out
    mf2, mi2 = high.basis.m2, low.basis.m2
    uf, kf = np.unique(jf2, return_inverse=True)  # a few distinct J: a small table of 3j
    ui, ki = np.unique(ji2, return_inverse=True)
    w = np.array([[threej(int(a), j2, int(b), -mf2, m2, mi2) for b in ui] for a in uf])
    tri = np.array([[abs(a - b) <= j2 <= a + b for b in ui] for a in uf])
    phase = np.where(((uf - mf2) // 2) % 2 == 1, -1.0, 1.0)
    W = (phase[:, None] * w)[np.ix_(kf, ki)]
    ok = (tri & (np.abs(w) > THREEJ_MIN))[np.ix_(kf, ki)]
    out[ok] = C[ok] / W[ok]
    cache = MatrixCache()

    def comp(q2: int, dst: MBasis, src: MBasis) -> sp.csr_matrix:
        return creation_matrix(space, orbit, q2, proton, dst, src)

    ladder = tri[np.ix_(kf, ki)] & ~ok  # allowed, but the 3j vanishes at these M
    for f, i in np.argwhere(ladder):
        si = State(low.vectors[i], low.basis, int(ji2[i]))
        sf = State(high.vectors[f], high.basis, int(jf2[f]))
        out[f, i] = reduced_matrix_element(si, sf, comp, j2, cache)
    return out
