"""Every state of a small space: dense diagonalization of H + alpha J^2.

For M-scheme dimensions up to a few times 10^4 (two D x D float64 arrays: 31 GB at
D = 44,133) the whole spectrum is in reach of LAPACK (CPU) or cuSOLVER through CuPy (GPU).
H commutes with J^2, so ``H + alpha J^2`` has the same eigenvectors; states of different J
that are degenerate in H are split by ``alpha [J(J+1) - J'(J'+1)]`` and come out unmixed, so
every eigenvector has good J. The energies are ``E = lambda - alpha J(J+1)``, with J read from
``<J^2> = |J+ psi|^2 + M(M+1)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from numpy.typing import NDArray

from cosmo_gpu.basis import MBasis
from cosmo_gpu.center_of_mass import pair_interaction
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.onthefly import OnTheFlyOperator, hamiltonian_operator
from cosmo_gpu.operator_tables import expand_to_csr, hamiltonian_tables, jplus_tables
from cosmo_gpu.operators import (
    MatrixCache,
    State,
    creation_matrix,
    reduced_matrix_element,
    wigner_eckart,
)

#: Largest dense solve cuSOLVER takes here: syevd fails with CUSOLVER_STATUS_INVALID_VALUE at
#: D = 44,133 (25Mg sd, H200; 28,503 runs, in 233 s against 2,592 s on 32 CPU cores).
#: Larger ``gpu`` solves go to LAPACK with a warning.
DENSE_MAX_GPU = 40_000
DENSE_MAX = 60_000  # about 3 D^2 float64 at the peak: 86 GB plus LAPACK workspace
THREEJ_SAFE = 1e-3  # smaller 3j factors go through J+ ladders (division would amplify rounding)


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


def _jplus_csr(basis: MBasis) -> sp.csr_matrix:
    """J+ from ``basis`` to the basis with 2M + 2, as a sparse matrix."""
    tables, _ = jplus_tables(basis)
    return expand_to_csr(tables)


def j2_interaction(space: ModelSpace) -> MSchemeInteraction:
    """``J^2 = sum_i j_i^2 + 2 sum_{i<j} j_i . j_j`` as a pn m-scheme operator.

    ``j_i . j_j = jz jz' + (j+ j-' + j- j+')/2``; applied on the fly (``hamiltonian_operator``)
    it acts on one basis in one parallel kernel.
    """
    nm = space.n_morbits
    orbit, m2, j2 = space.morb_orbit, space.morb_m2, space.morb_j2
    jz = np.diag(m2 / 2.0)
    jp = np.zeros((nm, nm))  # <c| j+ |a>
    for a in range(nm - 1):
        if orbit[a] == orbit[a + 1]:
            jp[a + 1, a] = np.sqrt((j2[a] * (j2[a] + 2) - m2[a] * (m2[a] + 2)) / 4.0)
    jm = jp.T
    F = 2.0 * (
        np.einsum("ca,db->cdab", jz, jz)
        + 0.5 * (np.einsum("ca,db->cdab", jp, jm) + np.einsum("ca,db->cdab", jm, jp))
    )
    spe = (j2 / 2.0) * (j2 / 2.0 + 1.0)
    return pair_interaction(space, spe.astype(np.float64), F)


def _separate_j(
    lam: NDArray[np.float64],
    vectors: NDArray[np.float64],
    H: sp.csr_matrix,
    J2: OnTheFlyOperator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Make every eigenvector exactly J-pure; return ``(energies, J(J+1))`` (vectors in place).

    The shift alpha J^2 splits states of different J that are degenerate in H, but LAPACK
    still mixes eigenvectors whose eigenvalues are close (22Ne: a J=1 and a J=7 state 1.3e-7
    MeV apart in H + alpha J^2; at D = 3e4 the level spacing is only about 3e-3 MeV, so the
    mixing reaches 1e-9 to 1e-8). It is linear in amplitudes and sum rules but quadratic in
    <J^2>, so it hides from a good-J check. Each vector is labelled by its J, then the vectors
    of one J are filtered with the polynomial in J^2 that removes every other J present,
    re-orthonormalized, and H is diagonalized in that J sector: exact to rounding however close
    the levels are. ``J2`` applies J^2 on the fly (``j2_interaction``).
    """
    n = len(lam)
    jsq = np.empty(n)
    for a in range(0, n, 4096):  # <J^2> of every vector, in batches
        v = vectors[a : a + 4096]
        jsq[a : a + 4096] = np.einsum("ij,ij->i", v, J2.matvec(v))
    labels = np.rint(2 * _j_of(jsq)).astype(int)  # 2J
    present = np.unique(labels)
    energies = np.empty(n)

    def jj(two_j: int) -> float:
        return (two_j / 2.0) * (two_j / 2.0 + 1.0)

    for lab in present:
        g = np.flatnonzero(labels == lab)
        V = vectors[g]
        for other in present:  # filter: prod (J^2 - J'(J'+1)) / (J(J+1) - J'(J'+1))
            if other != lab:
                V = (J2.matvec(V) - jj(int(other)) * V) / (jj(int(lab)) - jj(int(other)))
        lam_g, U = sla.eigh(V @ V.T)  # re-orthonormalize (Loewdin)
        V = ((U / np.sqrt(lam_g)).T) @ V
        e, R = sla.eigh(V @ (H @ V.T))  # H in this J sector
        vectors[g] = R.T @ V
        energies[g] = e
        jsq[g] = jj(int(lab))
    return energies, jsq


def all_states(
    basis: MBasis, inter: MSchemeInteraction, alpha: float = 0.1, gpu: bool = False
) -> Spectrum:
    """Every eigenstate of ``inter`` on ``basis``, each with good J.

    A basis at 2M holds only the states with J >= |M|: at the default M (0 or 1/2) that is every
    state; at a larger M the states with J < |M|, and their share of any sum rule, are absent.

    ``alpha`` (MeV) shifts each J by ``alpha J(J+1)`` during the diagonalization only; any
    positive value splits degenerate states of different J. ``gpu`` diagonalizes with CuPy.
    Near-degenerate eigenvalues of the shifted matrix are then re-separated in J
    (``_separate_j``), so every vector is J-pure to rounding. Peak memory is about three
    D x D float64 arrays plus the eigensolver's workspace (63 GB at D = 44,133 measured
    before the in-place build; about 47 GB with it).

    Raises
    ------
    ValueError
        If the dimension exceeds ``DENSE_MAX``.
    """
    if basis.dim > DENSE_MAX:
        msg = f"dimension {basis.dim} is above DENSE_MAX={DENSE_MAX} for a dense solve"
        raise ValueError(msg)
    H = expand_to_csr(hamiltonian_tables(basis, inter))
    jp = _jplus_csr(basis)
    A = H.toarray()
    J2 = (jp.T @ jp).tocoo()
    A[J2.row, J2.col] += alpha * J2.data  # J- J+ added in place: no second dense array
    m = basis.m2 / 2.0
    A.flat[:: basis.dim + 1] += alpha * m * (m + 1.0)
    del J2
    if gpu and basis.dim > DENSE_MAX_GPU:
        warnings.warn(
            f"dimension {basis.dim} is above DENSE_MAX_GPU={DENSE_MAX_GPU} (cuSOLVER's limit "
            "here): diagonalizing on the CPU",
            stacklevel=2,
        )
        gpu = False
    if gpu:
        import cupy as cp

        lam_d, vec_d = cp.linalg.eigh(cp.asarray(A))
        del A
        lam, vectors = cp.asnumpy(lam_d), cp.asnumpy(vec_d.T.copy())
        del lam_d, vec_d
    else:
        lam, vec = sla.eigh(A, overwrite_a=True, check_finite=False, driver="evr")
        del A
        vectors = np.ascontiguousarray(vec.T)
        del vec
    energies, jsq = _separate_j(
        lam, vectors, H, hamiltonian_operator(basis, j2_interaction(basis.space))
    )
    order = np.argsort(energies, kind="stable")
    return Spectrum(basis, energies[order], _j_of(jsq[order]), vectors[order])


def j_purity(basis: MBasis, spectrum: Spectrum) -> NDArray[np.float64]:
    """Residuals ``|(J^2 - J(J+1)) psi|`` of every eigenvector (0 for a J-pure state)."""
    jp = _jplus_csr(basis)
    V = spectrum.vectors
    m = basis.m2 / 2.0
    jv = jp @ V.T
    j2v = (jp.T @ jv).T + m * (m + 1.0) * V
    jj = spectrum.spins * (spectrum.spins + 1.0)
    out: NDArray[np.float64] = np.linalg.norm(j2v - jj[:, None] * V, axis=1)
    return out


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
    factor for adding the nucleon. Final states with J_f < |M_f| are not in ``high`` (nor
    initial ones with J_i < |M_i| in ``low``), so sum rules over f are complete only at the
    smallest M.
    """
    j2 = space.orbits[orbit].j2
    m2 = high.basis.m2 - low.basis.m2
    if abs(m2) != 1:
        msg = f"the two bases differ by 2M = {m2}, not one nucleon's 2m = +-1"
        raise ValueError(msg)
    if high.basis.parity != low.basis.parity * space.orbits[orbit].parity:
        return np.zeros((len(high.energies), len(low.energies)))
    a = creation_matrix(space, orbit, m2, proton, high.basis, low.basis)
    out: NDArray[np.float64] = high.vectors @ a.matvec(low.vectors).T  # <f M_f|a+_(j,m)|i M_i>
    jf2 = np.rint(2 * high.spins).astype(int)
    ji2 = np.rint(2 * low.spins).astype(int)
    for spec, j2s in ((high, jf2), (low, ji2)):
        if np.abs(2 * spec.spins - j2s).max() > 1e-6:
            msg = "a state has no good J: the reduced amplitudes need J-pure states"
            raise ValueError(msg)
    mf2, mi2 = high.basis.m2, low.basis.m2
    uf, kf = np.unique(jf2, return_inverse=True)  # a few distinct J: a small table of 3j
    ui, ki = np.unique(ji2, return_inverse=True)
    rows = [np.flatnonzero(kf == x) for x in range(len(uf))]
    cols = [np.flatnonzero(ki == y) for y in range(len(ui))]
    ladder: list[tuple[int, int]] = []
    for x, jf in enumerate(uf):  # turn each (J_f, J_i) block into reduced amplitudes in place
        for y, ji in enumerate(ui):
            block = np.ix_(rows[x], cols[y])
            w = wigner_eckart(int(jf), j2, int(ji), mf2, m2, mi2)
            if not abs(int(jf) - int(ji)) <= j2 <= int(jf) + int(ji):
                out[block] = 0.0
            elif abs(w) > THREEJ_SAFE:
                out[block] /= w
            else:  # allowed, but the 3j (nearly) vanishes at these M: ladders, pair by pair
                out[block] = 0.0
                ladder += [(int(f), int(i)) for f in rows[x] for i in cols[y]]
    cache = MatrixCache()

    def comp(q2: int, dst: MBasis, src: MBasis) -> OnTheFlyOperator:
        return creation_matrix(space, orbit, q2, proton, dst, src)

    for f, i in ladder:
        si = State(low.vectors[i], low.basis, int(ji2[i]))
        sf = State(high.vectors[f], high.basis, int(jf2[f]))
        out[f, i] = reduced_matrix_element(si, sf, comp, j2, cache)
    return out
