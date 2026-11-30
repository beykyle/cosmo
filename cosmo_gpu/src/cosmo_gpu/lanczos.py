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

MatVec = Callable[[Array], Array]

# relative eigenvalue of the Gram matrix below which a direction counts as lost and is replaced
# by a random one: Gram eigenvalues carry rounding errors near 1e-16 of the largest, so a
# smaller threshold would normalize noise (seen with a rank-deficient start block)
_RANK_TOL = 1e-12
# a direction of a new Lanczos block shorter than this times the block's norm before
# projection is rounding left by the projection (a Krylov breakdown), whatever its size
# relative to the other directions
_BREAKDOWN_TOL = 1e3 * float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class SolverOptions:
    """Block-Lanczos settings shared by every matvec path (see ``block_lanczos``).

    ``criterion="eigenvalue"`` (KSHELL's test) stops when the wanted Ritz values settle; it
    does not check residuals and can miss copies of a level more degenerate than ``block``.
    """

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


@dataclass
class LanczosState:
    """Solver state right after a thick restart: enough to continue the run.

    ``basis`` holds the first ``k`` basis vectors (in the backend, or on the host when read
    back from a checkpoint; a shard when distributed),
    ``T`` the projected matrix on them; the next block to multiply is ``basis[cur:cur+b]``,
    the last ``b`` rows (``cur == k - b``; a resume checks it against its block size).
    """

    basis: Array
    T: NDArray[np.float64]
    k: int
    cur: int
    n_matvec: int
    restart: int


def _slices(dim: int, k: int, block: int) -> list[tuple[int, int]]:
    """Column ranges whose ``(k, width)`` temporaries hold about ``block / 2`` vectors."""
    if dim == 0:  # a rank that owns no blocks holds empty shards
        return []
    n_slices = max(1, -(-2 * k // block))
    width = -(-dim // n_slices)
    return [(a, min(dim, a + width)) for a in range(0, dim, width)]


class _Basis:
    """The Lanczos basis: ``nrows`` rows of the (local) dimension in one backend array.

    It must fit on the device with the working blocks: there is no host-memory variant (a run
    that does not fit needs more GPUs).
    """

    def __init__(self, nrows: int, dim: int, backend: VectorBackend) -> None:
        self.backend = backend
        self.V = backend.zeros(nrows, dim)

    def inner(self, k: int, w: Array) -> NDArray[np.float64]:
        """Return ``rows[:k] @ w.T`` (summed over ranks by a distributed backend)."""
        return self.backend.inner(self.V[:k], w)

    def subtract(self, w: Array, coeffs: NDArray[np.float64], k: int) -> None:
        """In place ``w -= coeffs @ rows[:k]``."""
        self.backend.subtract_combine(w, coeffs, self.V[:k])

    def mix(self, coeffs: NDArray[np.float64], k: int, block: int) -> None:
        """``rows[:p] = coeffs @ rows[:k]`` in column slices (temporaries of a few vectors)."""
        p = coeffs.shape[0]
        for a, e in _slices(self.V.shape[1], k, block):
            self.V[:p, a:e] = self.backend.combine(coeffs, self.V[:k, a:e])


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
    basis: _Basis | None,
    k: int,
    backend: VectorBackend,
    seed: int,
    dim: int,
    scratch: Array,
    w_norm2: float = 0.0,
) -> tuple[Array, NDArray[np.float64], int]:
    """Return ``(Q, R, n_fresh)``: ``w = R @ Q``, ``Q`` orthonormal rows, orthogonal to the basis.

    Directions of ``w`` that are numerically zero are replaced by random vectors (with zero
    coefficient in ``R``), so the block size never shrinks. "Zero" is relative to the largest
    direction of ``w`` and, when ``w_norm2`` (the squared norm of ``w`` before it was projected
    off the basis) is given, also absolute: a direction below ``1e3 eps`` of that norm is
    rounding left by the projection. That catches a Krylov breakdown, where the whole block
    is rounding (``H`` with few distinct levels): normalizing it would keep the space
    invariant and the run would converge with copies of a degenerate level missing. The
    first sweep writes into ``scratch`` (a block shaped like ``w``) and the second back into
    ``w``, which is overwritten and returned as ``Q``: no new block is allocated. ``n_fresh``
    counts the random directions.
    """
    R_total = np.eye(w.shape[0])
    n_fresh = 0
    floor = _BREAKDOWN_TOL**2 * w_norm2
    for src, out in ((w, scratch), (scratch, w)):
        lam, U = sla.eigh(backend.inner(src, src))
        bad = lam <= max(_RANK_TOL * max(float(lam[-1]), 1e-300), floor)
        if src is w and np.any(bad):
            R, n_fresh = _rebuild_block(src, U, lam, bad, basis, k, backend, seed, dim, out, floor)
        else:
            backend.combine_into(out, np.ascontiguousarray((U / np.sqrt(lam)).T), src)
            R = U * np.sqrt(lam)
        R_total = R_total @ R
    return w, R_total, n_fresh


def _next_block(
    W: Array,
    C: NDArray[np.float64],
    V: _Basis,
    k: int,
    backend: VectorBackend,
    seed: int,
    dim: int,
    scratch: Array,
) -> tuple[Array, NDArray[np.float64], int]:
    """Project ``W = H V_j`` (with ``C = V[:k] W^T``) off the basis, twice, and orthonormalize.

    Returns ``_orthonormalize``'s ``(Q, R, n_fresh)``; ``W`` is overwritten.
    """
    V.subtract(W, np.ascontiguousarray(C.T), k)
    V.subtract(W, np.ascontiguousarray(V.inner(k, W).T), k)
    # |W|^2 before projection: its part on the basis plus what is left
    w_norm2 = float(np.sum(C * C) + np.trace(backend.inner(W, W)))
    return _orthonormalize(W, V, k, backend, seed, dim, scratch, w_norm2)


def _project_out(
    x: Array, basis: _Basis | None, k: int, others: list[Array], backend: VectorBackend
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
    basis: _Basis | None,
    k: int,
    backend: VectorBackend,
    seed: int,
    dim: int,
    out: Array,
    floor: float = 0.0,
) -> tuple[NDArray[np.float64], int]:
    """Orthonormalize a block whose Gram matrix has ``small`` eigenvalues.

    ``y = U^T q``: the large rows give ``qg`` directly. The small rows are formed explicitly,
    projected off the basis and ``qg`` twice, and kept as long as what remains is above the
    rounding level of the block (``(1e3 eps)^2 lam_max``) and above the absolute ``floor``
    (see ``_orthonormalize``); only directions at rounding level
    (true rank loss, such as repeated start vectors) are replaced by random vectors with zero
    coefficient. Eigenvalues of a Gram matrix are only resolved to about ``eps lam_max``, so a
    threshold on them alone would drop honest small directions (a start vector that is
    nearly an eigenvector) and make the residual estimate undercount.

    Writes ``Q`` into ``out`` (a block shaped like ``q``, not ``q`` itself) and returns ``R``
    with ``q = R @ Q`` up to rounding, and the number of random directions put in.
    """
    b = q.shape[0]
    good = ~small
    ng = int(good.sum())
    lam_max = max(float(lam[-1]), 0.0)
    qg = backend.combine(np.ascontiguousarray((U[:, good] / np.sqrt(lam[good])).T), q)
    raw = backend.combine(np.ascontiguousarray(U[:, small].T), q)
    cg = _project_out(raw, basis, k, [qg] if ng else [], backend)
    lam_s, U_s = sla.eigh(backend.inner(raw, raw))
    keep = lam_s > max(_BREAKDOWN_TOL**2 * lam_max, floor)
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
    row = 0
    for x in parts:
        out[row : row + x.shape[0]] = x
        row += x.shape[0]
    return U @ M, n_fresh


def _thick_restart(
    V: _Basis,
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
    V.V[p : p + b] = q
    T[:] = 0.0
    T[:p, :p] = np.diag(theta)
    T[p : p + b, :p] = coupling
    T[:p, p : p + b] = coupling.T


# random share of each warm-start row, relative to its norm. At 1e-6 other J entered so slowly
# that runs stopped on the start's J alone; on 18O psdpf 0-2hw and 20Ne spsdpf 0-2hw from 0hw
# (10 states) 1e-1 needed the fewest matvecs of 1e-6 ... 1e-1, with identical levels
START_NOISE = 1e-1


def _seeded(start: Array, b: int, dim: int, backend: VectorBackend, seed: int) -> Array:
    """Return ``start`` plus a seeded random block of ``START_NOISE`` times each row's norm.

    Start vectors from a smaller truncation have good J (and T), and H conserves both, so a
    Krylov space built from them reaches other J only through the random share, which must
    be large enough for those J to grow before the start's own levels converge. Rows that
    are zero become fully random. ``block_lanczos`` also refuses the eigenvalue criterion's
    "settled" before the first thick restart of a warm start.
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
    V: _Basis,
    T: NDArray[np.float64],
    b: int,
    dim: int,
    backend: VectorBackend,
    seed: int,
    start: Array | None,
    resume: LanczosState | None,
    max_restarts: int,
    scratch: Array,
) -> tuple[int, int, int, int]:
    """Fill ``V`` and ``T`` from a start block or a saved state.

    Returns the basis size, the next block start, the matvec count and the first restart index.
    """
    if resume is None:
        x0 = (
            backend.random(b, dim, seed) if start is None else _seeded(start, b, dim, backend, seed)
        )
        q, _, _ = _orthonormalize(x0, None, 0, backend, seed + 1, dim, scratch)
        V.V[:b] = q
        return b, 0, 0, 0
    k = resume.k
    if k - resume.cur != b:  # a state right after a restart has its residual block last
        msg = f"this state was saved with block size {k - resume.cur}; the run uses block {b}"
        raise ValueError(msg)
    if resume.restart >= max_restarts:
        msg = f"the saved state is at restart {resume.restart}; raise max_restarts above it"
        raise ValueError(msg)
    if k > T.shape[0] or resume.T.shape != (k, k):
        msg = f"resume state (k={k}) does not fit ncv={T.shape[0]}"
        raise ValueError(msg)
    for i in range(0, k, b):  # a block at a time: the saved basis may be a host memmap
        V.V[i : min(k, i + b)] = backend.from_host(resume.basis[i : min(k, i + b)])
    T[:k, :k] = resume.T
    resume.basis = None  # drop the saved copy (tens of GB when read back from a checkpoint)
    return k, resume.cur, resume.n_matvec, resume.restart + 1


def _ritz_change(
    T: NDArray[np.float64], k: int, nev: int, last: NDArray[np.float64] | None, tol: float
) -> tuple[bool, NDArray[np.float64]]:
    """Apply KSHELL's test: the lowest ``nev`` Ritz values moved by less than ``tol``."""
    now = sla.eigvalsh(T[:k, :k])[:nev]
    return last is not None and float(np.max(np.abs(now - last))) < tol, now


def _converged(
    settled: bool | None,
    theta: NDArray[np.float64],
    resid: NDArray[np.float64],
    tol: float,
    fresh: bool,
    confirm: NDArray[np.float64] | None,
) -> tuple[bool, NDArray[np.float64] | None]:
    """Whether the wanted pairs are done, and the values to confirm at the next restart.

    ``settled`` is the eigenvalue test's verdict (None: the residual test). After a cycle with
    a breakdown (``fresh``) the space was invariant: further copies of a degenerate level enter
    only through the random directions, so convergence is accepted once a cycle with them
    leaves the wanted values unchanged.
    """
    if settled is None:
        done = bool(np.all(resid <= tol * np.maximum(1.0, np.abs(theta))))
    else:
        done = settled
    if not (done and fresh):
        return done, confirm
    same = confirm is not None and bool(
        np.all(np.abs(theta - confirm) <= tol * np.maximum(1.0, np.abs(confirm)))
    )
    return same, theta.copy()


def kept_at_restart(ncv: int, b: int, nev: int, n_keep: int | None) -> int:
    """Ritz vectors kept at every thick restart: ``n_keep``, by default ``(ncv + nev) // 2``.

    Never fewer than ``nev`` (``nev + b`` by default) and always leaving room for two blocks.
    """
    want = max(nev + b, (ncv + nev) // 2) if n_keep is None else max(nev, n_keep)
    return min(ncv - 2 * b, want)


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


def new_blocks_per_cycle(ncv: int, b: int, nev: int, n_keep: int | None) -> int:
    """Return the blocks added between two thick restarts."""
    return (ncv - kept_at_restart(ncv, b, nev, n_keep) - b) // b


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
        f"only {blocks} new block(s) per restart cycle (ncv={n}, keeping "
        f"{kept_at_restart(n, b, nev, n_keep)} Ritz vectors for {nev} states): convergence "
        "may stall; raise --ncv (with more GPUs if it does not fit) or lower --n-keep"
    )


def planned_basis(
    nev: int, b: int, dim: int, ncv: int | None, n_keep: int | None
) -> tuple[int, int]:
    """``(ncv, kept)``: the basis size ``block_lanczos`` uses and the Ritz vectors it keeps."""
    n = _basis_size(nev, b, dim, ncv)
    return n, kept_at_restart(n, b, nev, n_keep)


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
    opts: SolverOptions | None = None,
    *,
    seed: int = 12345,
    start: Array | None = None,
    history: Callable[[int, NDArray[np.float64], NDArray[np.float64]], None] | None = None,
    checkpoint: Callable[[LanczosState], None] | None = None,
    resume: LanczosState | None = None,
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
    opts
        ``SolverOptions``: block size ``b``, basis size ``ncv``, ``tol`` read according to
        ``criterion``, ``n_keep`` and ``max_restarts`` (fields documented below). Its warm-start
        fields (``start_hw``, ``start_rejections``) are the caller's: pass the block as ``start``.
    ncv
        Maximum basis size before a restart; default ``max(6 nev, nev + 6 b)``, capped below
        ``dim - b``. A larger subspace means fewer restarts: on 33Al FSU9 1ħω (10 states,
        b = 4) it cut matvecs from 3356 at ``max(2 nev + 2 b, nev + 6 b)`` to 1260.
    opts.tol
        Convergence tolerance, read according to ``criterion``.
    opts.criterion
        "residual" (default): every wanted pair has ``|H y - theta y| <= tol * max(1, |theta|)``,
        checked at each restart. "eigenvalue": the wanted Ritz values change by less than
        ``tol`` (absolute) between successive block steps, KSHELL's test
        (``max |teval - te_last| < tol``); use it, with KSHELL's block and basis sizes, for
        like-for-like comparisons. Residuals are reported either way, but the eigenvalue
        test does not check them: a pair can stop far from converged when its Ritz value
        stalls, and copies of a level more degenerate than the block can be missing (the
        values of a block step agree before the other copies have entered). KSHELL's test
        behaves the same. Prefer "residual" when correctness matters more than matching
        KSHELL's stopping point.
    opts.max_restarts
        Give up (``converged=False``) after this many restarts.
    seed
        Seed of the random start block and of replacement directions.
    start
        Optional ``(b, dim)`` start block.
    opts.n_keep
        Ritz vectors kept at a thick restart (KSHELL's ``n_restart_vec``); default
        ``max(nev + b, (ncv + nev) // 2)``.
    history
        Optional callback ``history(n_matvec, ritz_values, residuals)`` for the wanted pairs,
        called before each restart and at the end.
    checkpoint
        Optional callback given the ``LanczosState`` after each thick restart (to save it).
    resume
        Continue from a saved ``LanczosState`` (same operator, ``block`` and ``ncv``) instead of
        a start block. The state is consumed: its basis is dropped once copied in. The state
        given to ``checkpoint`` holds a live view of the basis, valid during the callback.

    Returns
    -------
    LanczosResult
        Ritz values ascending, Ritz vectors as rows, residual norms and counters.
    """
    o = opts or SolverOptions()
    b, tol, criterion, n_keep, max_restarts = o.block, o.tol, o.criterion, o.n_keep, o.max_restarts
    ncv = _basis_size(nev, b, dim, o.ncv)
    _check_criterion(criterion)
    last: NDArray[np.float64] | None = None  # Ritz values at the previous step ("eigenvalue")
    settled = False
    warm = start is not None and resume is None

    V = _Basis(ncv, dim, backend)
    scratch = backend.zeros(b, dim)
    T = np.zeros((ncv, ncv))
    k, cur, n_matvec, first = _initial_basis(
        V, T, b, dim, backend, seed, start, resume, max_restarts, scratch
    )
    theta = np.zeros(0)
    resid = np.zeros(0)

    confirm: NDArray[np.float64] | None = None  # wanted values when a breakdown last stopped us

    for restart in range(first, max_restarts + 1):
        fresh_in_cycle = False  # a Krylov breakdown brought in random directions
        while True:
            W = matvec(V.V[cur : cur + b])
            n_matvec += b
            C = V.inner(k, W)
            T[:k, cur : cur + b] = C
            T[cur : cur + b, :k] = C.T
            q, R, n_fresh = _next_block(W, C, V, k, backend, seed + 2 + n_matvec, dim, scratch)
            fresh_in_cycle |= n_fresh > 0
            if criterion == "eigenvalue" and k >= nev:
                settled, last = _ritz_change(T, k, nev, last, tol)
                # a warm start reaches other J only through its random share: Ritz values of
                # the start's sector can settle before the others have entered
                settled = settled and not (warm and restart == 0)
            if k + b > ncv or settled:
                break
            V.V[k : k + b] = q
            del q, W  # free the block before the next matvec allocates its output
            T[k : k + b, cur : cur + b] = R.T
            T[cur : cur + b, k : k + b] = R
            cur = k
            k += b

        theta, S, coupling, resid = _ritz(T, k, R, cur, b)
        if history is not None:
            history(n_matvec, theta[:nev].copy(), resid[:nev].copy())
        done, confirm = _converged(
            settled if criterion == "eigenvalue" else None,
            theta[:nev],
            resid[:nev],
            tol,
            fresh_in_cycle,
            confirm,
        )
        if done or restart == max_restarts:
            V.mix(np.ascontiguousarray(S[:, :nev].T), k, b)
            return LanczosResult(
                eigenvalues=theta[:nev].copy(),
                eigenvectors=V.V[:nev],
                residuals=resid[:nev].copy(),
                converged=done,
                n_matvec=n_matvec,
                n_restart=restart,
            )

        # all k when a breakdown stopped the cycle early (eigenvalue criterion)
        p = min(kept_at_restart(ncv, b, nev, n_keep), k)
        _thick_restart(V, T, S[:, :p], theta[:p], coupling[:, :p], q, k)
        del q, W  # copied into V; free before the next matvec
        k, cur = p + b, p
        if checkpoint is not None:
            checkpoint(LanczosState(V.V[:k], T[:k, :k].copy(), k, cur, n_matvec, restart))

    msg = "unreachable"
    raise AssertionError(msg)
