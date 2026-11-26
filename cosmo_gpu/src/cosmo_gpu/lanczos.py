"""Block thick-restart Lanczos for the lowest eigenpairs of a real symmetric operator.

The operator is any callable mapping a block ``(b, D)`` to ``H`` applied to each row, so the
stored reference matrix and the on-the-fly kernels are interchangeable. Vectors stay in the
backend; only small projected matrices come to the host.

Each step projects ``H V_j`` on the whole basis (full reorthogonalization, applied twice). The
projections fill the projected matrix ``T`` directly, so after a thick restart (which keeps
Ritz vectors and appends the residual block) ``T`` needs no special arrowhead bookkeeping.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, VectorBackend
from cosmo_gpu.krylov_basis import Basis, DeviceBasis

MatVec = Callable[[Array], Array]

# relative eigenvalue of the Gram matrix below which a direction counts as lost and is replaced
# by a random one: Gram eigenvalues carry rounding errors near 1e-16 of the largest, so a
# smaller threshold would normalize noise (seen with a rank-deficient start block)
_RANK_TOL = 1e-12


@dataclass(frozen=True)
class SolverOptions:
    """Block-Lanczos settings shared by every matvec path (see ``block_lanczos``)."""

    block: int = 4
    tol: float = 1e-8
    ncv: int | None = None
    n_keep: int | None = None
    criterion: str = "residual"
    start_hw: tuple[int, int] | None = None  # start from the states of a smaller truncation:
    start_rejections: tuple[str, ...] = ()  # its Nħω window and/or occupation windows
    max_restarts: int = 1000

    @property
    def warm_start(self) -> bool:
        """Whether the start block comes from a smaller truncation."""
        return self.start_hw is not None or bool(self.start_rejections)

    def kwargs(self) -> dict[str, object]:
        """Keyword arguments for ``block_lanczos`` (``start_hw`` is handled by the caller)."""
        return {
            "block": self.block,
            "tol": self.tol,
            "ncv": self.ncv,
            "n_keep": self.n_keep,
            "criterion": self.criterion,
            "max_restarts": self.max_restarts,
        }


@dataclass
class LanczosState:
    """Solver state right after a thick restart: enough to continue the run.

    ``basis`` holds the first ``k`` basis vectors (in the backend, or on the host when read
    back from a checkpoint; a shard when distributed),
    ``T`` the projected matrix on them; the next block to multiply is ``basis[cur:cur+b]``.
    """

    basis: Array
    T: NDArray[np.float64]
    k: int
    cur: int
    n_matvec: int
    restart: int


@dataclass
class LanczosResult:
    """Eigenvalues, eigenvectors (rows, in the backend) and convergence data."""

    eigenvalues: NDArray[np.float64]
    eigenvectors: Array
    residuals: NDArray[np.float64]
    converged: bool
    n_matvec: int
    n_restart: int


def _orthonormalize(
    w: Array,
    basis: Basis | None,
    k: int,
    backend: VectorBackend,
    seed: int,
    dim: int,
    scratch: Array | None = None,
) -> tuple[Array, NDArray[np.float64]]:
    """Return ``(Q, R)`` with ``w = R @ Q``, ``Q`` orthonormal rows, orthogonal to ``basis[:k]``.

    Directions of ``w`` that are numerically zero are replaced by random vectors (with zero
    coefficient in ``R``), so the block size never shrinks. With ``scratch`` (a block shaped
    like ``w``) the two sweeps write into ``scratch`` and then back into ``w``, which is
    overwritten and returned as ``Q``: no new block is allocated.
    """
    b = w.shape[0]
    R_total = np.eye(b)
    q = w
    for sweep in range(2):
        G = backend.inner(q, q)
        lam, U = sla.eigh(G)
        lam_max = max(float(lam[-1]), 0.0)
        bad = lam <= _RANK_TOL * max(lam_max, 1e-300)
        if sweep == 0 and np.any(bad):
            # into ``scratch``: sweep 1 then writes back into ``w`` (no new block either way)
            q, R = _rebuild_block(q, U, lam, bad, basis, k, backend, seed, dim, scratch)
        else:
            coeffs = np.ascontiguousarray((U / np.sqrt(lam)).T)
            if scratch is None:
                q = backend.combine(coeffs, q)
            else:
                out = scratch if q is w else w
                backend.combine_into(out, coeffs, q)
                q = out
            R = U * np.sqrt(lam)
        R_total = R_total @ R
    return q, R_total


def _project_out(
    x: Array, basis: Basis | None, k: int, others: list[Array], backend: VectorBackend
) -> NDArray[np.float64]:
    """Remove from ``x`` (in place) its components on ``basis[:k]`` and the ``others`` blocks.

    Two passes; returns the coefficients on the ``others``, concatenated by column.
    """
    coeffs = [np.zeros((x.shape[0], o.shape[0])) for o in others]
    for _ in range(2):
        if k > 0 and basis is not None:
            basis.subtract(x, np.ascontiguousarray(basis.inner(k, x).T), k)
        for i, o in enumerate(others):
            proj = backend.inner(x, o)
            backend.subtract_combine(x, proj, o)
            coeffs[i] += proj
    return np.concatenate(coeffs, axis=1) if coeffs else np.zeros((x.shape[0], 0))


def _rebuild_block(
    q: Array,
    U: NDArray[np.float64],
    lam: NDArray[np.float64],
    small: NDArray[np.bool_],
    basis: Basis | None,
    k: int,
    backend: VectorBackend,
    seed: int,
    dim: int,
    out: Array | None = None,
) -> tuple[Array, NDArray[np.float64]]:
    """Orthonormalize a block whose Gram matrix has ``small`` (relative) eigenvalues.

    ``y = U^T q``: the large rows give ``qg`` directly. The small rows are formed explicitly,
    projected off the basis and ``qg`` twice, and kept as long as what remains is above the
    rounding level of the block (``(1e3 eps)^2 lam_max``); only directions at rounding level
    (true rank loss, such as repeated start vectors) are replaced by random vectors with zero
    coefficient. Eigenvalues of a Gram matrix are only resolved to about ``eps lam_max``, so a
    threshold on them alone would drop honest small directions (a start vector that is
    nearly an eigenvector) and make the residual estimate undercount.

    Returns ``(Q, R)`` with ``q = R @ Q`` up to rounding; ``Q`` is written into ``out`` when
    given (a block shaped like ``q``, not ``q`` itself).
    """
    b = q.shape[0]
    good = ~small
    ng = int(good.sum())
    lam_max = max(float(lam[-1]), 0.0)
    qg = backend.combine(np.ascontiguousarray((U[:, good] / np.sqrt(lam[good])).T), q)
    raw = backend.combine(np.ascontiguousarray(U[:, small].T), q)
    cg = _project_out(raw, basis, k, [qg] if ng else [], backend)
    lam_s, U_s = sla.eigh(backend.inner(raw, raw))
    keep = lam_s > (1e3 * np.finfo(np.float64).eps) ** 2 * lam_max
    nk = int(keep.sum())
    parts = [qg] if ng else []
    if nk:
        parts.append(
            backend.combine(np.ascontiguousarray((U_s[:, keep] / np.sqrt(lam_s[keep])).T), raw)
        )
    n_fresh = b - ng - nk
    if n_fresh:
        fresh = backend.random(n_fresh, dim, seed)
        _project_out(fresh, basis, k, parts, backend)
        lf, Uf = sla.eigh(backend.inner(fresh, fresh))
        parts.append(backend.combine(np.ascontiguousarray((Uf / np.sqrt(lf)).T), fresh))
    M = np.zeros((b, b))
    gi, si = np.flatnonzero(good), np.flatnonzero(small)
    M[gi, :ng] = np.diag(np.sqrt(lam[good]))
    M[si, :ng] = cg
    M[si, ng : ng + nk] = U_s[:, keep] * np.sqrt(lam_s[keep])
    if out is None:
        Q = backend.from_host(np.concatenate([backend.to_host(x) for x in parts]))
    else:
        Q, row = out, 0
        for x in parts:
            Q[row : row + x.shape[0]] = x
            row += x.shape[0]
    return Q, U @ M


def _thick_restart(
    V: Basis,
    T: NDArray[np.float64],
    S: NDArray[np.float64],
    theta: NDArray[np.float64],
    coupling: NDArray[np.float64],
    q: Array,
    k: int,
) -> None:
    """Keep the Ritz vectors ``S.T @ V[:k]`` and append the residual block ``q``, in place."""
    p, b = theta.shape[0], q.shape[0]
    V.mix(np.ascontiguousarray(S.T), k, b)
    V.put(p, q)
    T[:] = 0.0
    T[:p, :p] = np.diag(theta)
    T[p : p + b, :p] = coupling
    T[:p, p : p + b] = coupling.T


START_NOISE = 1e-6  # random share of each warm-start row, relative to its norm


def _seeded(start: Array, b: int, dim: int, backend: VectorBackend, seed: int) -> Array:
    """Return ``start`` plus a seeded random block of ``START_NOISE`` times each row's norm.

    Start vectors from a smaller truncation have good J (and T), and H conserves both, so a
    Krylov space built from them reaches other J only through rounding and can report
    convergence with levels missing. The random share puts every J in from the first step;
    rows that are zero become fully random.
    """
    if start.shape[0] != b:
        msg = f"the start block has {start.shape[0]} rows; the Lanczos block is {b}"
        raise ValueError(msg)
    noise = backend.random(b, dim, seed)
    s2 = np.diag(backend.inner(start, start))
    n2 = np.diag(backend.inner(noise, noise))
    scale = np.where(s2 > 0, START_NOISE * np.sqrt(s2 / n2), 1.0 / np.sqrt(n2))
    x0 = backend.combine(np.eye(b), start)  # a copy: the caller's block stays unchanged
    backend.subtract_combine(x0, -np.diag(scale), noise)
    return x0


def _initial_basis(
    V: Basis,
    T: NDArray[np.float64],
    b: int,
    dim: int,
    backend: VectorBackend,
    seed: int,
    start: Array | None,
    resume: LanczosState | None,
    max_restarts: int = 1000,
) -> tuple[int, int, int, int]:
    """Fill ``V`` and ``T`` from a start block or a saved state.

    Returns the basis size, the next block start, the matvec count and the first restart index.
    """
    if resume is None:
        x0 = (
            backend.random(b, dim, seed) if start is None else _seeded(start, b, dim, backend, seed)
        )
        q, _ = _orthonormalize(x0, None, 0, backend, seed + 1, dim)
        V.put(0, q)
        return b, 0, 0, 0
    k = resume.k
    if resume.restart >= max_restarts:
        msg = f"the saved state is at restart {resume.restart}; raise max_restarts above it"
        raise ValueError(msg)
    if k > T.shape[0] or resume.T.shape != (k, k):
        msg = f"resume state (k={k}) does not fit ncv={T.shape[0]}"
        raise ValueError(msg)
    for i in range(0, k, b):  # a block at a time: the saved basis may be a host memmap
        V.put(i, backend.from_host(resume.basis[i : min(k, i + b)]))
    T[:k, :k] = resume.T
    resume.basis = None  # drop the saved copy (tens of GB when read back from a checkpoint)
    return k, resume.cur, resume.n_matvec, resume.restart + 1


def _ritz_change(
    T: NDArray[np.float64], k: int, nev: int, last: NDArray[np.float64] | None, tol: float
) -> tuple[bool, NDArray[np.float64]]:
    """Apply KSHELL's test: the lowest ``nev`` Ritz values moved by less than ``tol``."""
    now = sla.eigvalsh(T[:k, :k])[:nev]
    return last is not None and float(np.max(np.abs(now - last))) < tol, now


def kept_at_restart(ncv: int, b: int, nev: int, k: int, n_keep: int | None) -> int:
    """Ritz vectors kept at a thick restart of a basis of ``k`` vectors."""
    if n_keep is None:
        return min(ncv - 2 * b, max(nev + b, (k + nev) // 2))
    return min(ncv - 2 * b, max(nev, n_keep))


def _check_criterion(criterion: str) -> None:
    if criterion not in ("residual", "eigenvalue"):
        msg = f"criterion must be 'residual' or 'eigenvalue', not {criterion!r}"
        raise ValueError(msg)


def _ritz(
    T: NDArray[np.float64], k: int, R: NDArray[np.float64], cur: int, b: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Ritz values and vectors of ``T[:k, :k]``, their coupling to the residual block, norms."""
    theta, S = sla.eigh(T[:k, :k])
    coupling = R.T @ S[cur : cur + b, :]
    return theta, S, coupling, np.linalg.norm(coupling, axis=0)


def kept_per_cycle(ncv: int, b: int, nev: int, n_keep: int | None) -> list[int]:
    """Ritz vectors kept at the first restarts.

    After a restart the basis grows from ``p + b`` in steps of ``b`` and stops below ``ncv``,
    so later restarts see ``k < ncv`` and keep a vector or two fewer, cycling.
    """
    k = b * (ncv // b)  # the first fill, from b in steps of b
    kept = []
    for _ in range(8):
        p = kept_at_restart(ncv, b, nev, k, n_keep)
        kept.append(p)
        k = p + b + b * ((ncv - p - b) // b)
    return kept


def steady_kept(ncv: int, b: int, nev: int, n_keep: int | None) -> int:
    """Return the fewest Ritz vectors kept at any restart (rows a restart always rewrites)."""
    return min(kept_per_cycle(ncv, b, nev, n_keep))


def new_blocks_per_cycle(ncv: int, b: int, nev: int, n_keep: int | None) -> int:
    """Return the fewest blocks added between two thick restarts."""
    return (ncv - max(kept_per_cycle(ncv, b, nev, n_keep)) - b) // b


def cliff_warning(nev: int, b: int, dim: int, ncv: int | None, n_keep: int | None) -> str | None:
    """Return a warning when each restart cycle adds fewer than two blocks, else None.

    Below that a thick restart throws away most of the Krylov polynomial it just built and
    convergence can stall: 28Si spsdpf 1-3ħω at ncv = 30 (one block per cycle) still had E0
    22 MeV above the ncv = 60 run (five blocks per cycle) after 7,000 matvecs.
    """
    n = _basis_size(nev, b, dim, ncv)
    blocks = new_blocks_per_cycle(n, b, nev, n_keep)
    if blocks >= 2:
        return None
    return (
        f"only {blocks} new block(s) per restart cycle (ncv={n}, keeping up to "
        f"{max(kept_per_cycle(n, b, nev, n_keep))} Ritz vectors for {nev} states): convergence "
        "may stall; raise --ncv (host memory: --host-basis) or lower --n-keep"
    )


def planned_basis(
    nev: int, b: int, dim: int, ncv: int | None, n_keep: int | None
) -> tuple[int, int]:
    """``(ncv, kept)``: the basis size ``block_lanczos`` uses and its settled restart size."""
    n = _basis_size(nev, b, dim, ncv)
    return n, steady_kept(n, b, nev, n_keep)


def _basis_size(nev: int, b: int, dim: int, ncv: int | None) -> int:
    """Return ``ncv`` (or its default) after checking it against ``nev``, ``b`` and ``dim``."""
    if ncv is None:
        ncv = max(nev + 2 * b, min(max(6 * nev, nev + 6 * b), dim - b - 1))
    if nev + 2 * b > ncv:
        msg = f"ncv={ncv} too small for nev={nev}, block={b}"
        raise ValueError(msg)
    if dim <= ncv + b:
        msg = f"dimension {dim} too small for Lanczos with ncv={ncv}; use a dense solver"
        raise ValueError(msg)
    return ncv


def block_lanczos(
    matvec: MatVec,
    dim: int,
    nev: int,
    backend: VectorBackend,
    block: int = 4,
    ncv: int | None = None,
    tol: float = 1e-8,
    max_restarts: int = 1000,
    seed: int = 12345,
    start: Array | None = None,
    n_keep: int | None = None,
    history: Callable[[int, NDArray[np.float64], NDArray[np.float64]], None] | None = None,
    checkpoint: Callable[[LanczosState], None] | None = None,
    resume: LanczosState | None = None,
    basis: Callable[[int], Basis] | None = None,
    criterion: str = "residual",
) -> LanczosResult:
    """Lowest ``nev`` eigenpairs of ``matvec`` by block thick-restart Lanczos.

    Parameters
    ----------
    matvec
        Maps a ``(b, dim)`` block to ``H`` applied to each row.
    dim
        Dimension of the space.
    nev
        Number of lowest eigenpairs wanted.
    backend
        Vector backend holding all ``dim``-sized arrays.
    block
        Block size ``b``.
    ncv
        Maximum basis size before a restart; default ``max(6 nev, nev + 6 b)``, capped below
        ``dim - b``. A larger subspace means fewer restarts: on 33Al FSU9 1ħω (10 states,
        b = 4) it cut matvecs from 3356 at ``max(2 nev + 2 b, nev + 6 b)`` to 1260.
    tol
        Convergence tolerance, read according to ``criterion``.
    criterion
        "residual" (default): every wanted pair has ``|H y - theta y| <= tol * max(1, |theta|)``,
        checked at each restart. "eigenvalue": the wanted Ritz values change by less than
        ``tol`` (absolute) between successive block steps, KSHELL's test
        (``max |teval - te_last| < tol``); use it, with KSHELL's block and basis sizes, for
        like-for-like comparisons. Residuals are reported either way.
    max_restarts
        Give up (``converged=False``) after this many restarts.
    seed
        Seed of the random start block and of replacement directions.
    start
        Optional ``(b, dim)`` start block.
    n_keep
        Ritz vectors kept at a thick restart (KSHELL's ``n_restart_vec``); default
        ``max(nev + b, (k + nev) // 2)`` for a basis of ``k`` vectors.
    history
        Optional callback ``history(n_matvec, ritz_values, residuals)`` for the wanted pairs,
        called before each restart and at the end.
    checkpoint
        Optional callback given the ``LanczosState`` after each thick restart (to save it).
    resume
        Continue from a saved ``LanczosState`` (same operator, ``block`` and ``ncv``) instead of
        a start block. The state is consumed: its basis is dropped once copied in. The state
        given to ``checkpoint`` holds a live view of the basis, valid during the callback.
    basis
        Optional factory ``basis(ncv)`` for the basis storage (``krylov_basis``); default one
        backend array (``DeviceBasis``). A ``SplitBasis`` keeps leading rows in host memory.

    Returns
    -------
    LanczosResult
        Ritz values ascending, Ritz vectors as rows, residual norms and counters.
    """
    b = block
    ncv = _basis_size(nev, b, dim, ncv)
    _check_criterion(criterion)
    last: NDArray[np.float64] | None = None  # Ritz values at the previous step ("eigenvalue")
    settled = False

    V = basis(ncv) if basis is not None else DeviceBasis(ncv, dim, backend)
    scratch = backend.zeros(b, dim)
    T = np.zeros((ncv, ncv))
    k, cur, n_matvec, first = _initial_basis(
        V, T, b, dim, backend, seed, start, resume, max_restarts
    )
    theta = np.zeros(0)
    resid = np.zeros(0)

    for restart in range(first, max_restarts + 1):
        while True:
            W = matvec(V.get(cur, b))
            n_matvec += b
            C = V.inner(k, W)
            T[:k, cur : cur + b] = C
            T[cur : cur + b, :k] = C.T
            V.subtract(W, np.ascontiguousarray(C.T), k)
            V.subtract(W, np.ascontiguousarray(V.inner(k, W).T), k)
            q, R = _orthonormalize(W, V, k, backend, seed + 2 + n_matvec, dim, scratch)
            if criterion == "eigenvalue" and k >= nev:
                settled, last = _ritz_change(T, k, nev, last, tol)
            if k + b > ncv or settled:
                break
            V.put(k, q)
            del q, W  # free the block before the next matvec allocates its output
            T[k : k + b, cur : cur + b] = R.T
            T[cur : cur + b, k : k + b] = R
            cur = k
            k += b

        theta, S, coupling, resid = _ritz(T, k, R, cur, b)
        if history is not None:
            history(n_matvec, theta[:nev].copy(), resid[:nev].copy())
        if criterion == "eigenvalue":
            wanted = np.full(nev, settled)
        else:
            wanted = resid[:nev] <= tol * np.maximum(1.0, np.abs(theta[:nev]))
        if bool(np.all(wanted)) or restart == max_restarts:
            V.mix(np.ascontiguousarray(S[:, :nev].T), k, b)
            vecs = V.view(nev)
            return LanczosResult(
                eigenvalues=theta[:nev].copy(),
                eigenvectors=vecs,
                residuals=resid[:nev].copy(),
                converged=bool(np.all(wanted)),
                n_matvec=n_matvec,
                n_restart=restart,
            )

        p = kept_at_restart(ncv, b, nev, k, n_keep)
        _thick_restart(V, T, S[:, :p], theta[:p], coupling[:, :p], q, k)
        del q, W  # copied into V; free before the next matvec
        k, cur = p + b, p
        if checkpoint is not None:
            checkpoint(LanczosState(V.view(k), T[:k, :k].copy(), k, cur, n_matvec, restart))

    msg = "unreachable"
    raise AssertionError(msg)
