"""Block thick-restart Lanczos for the lowest eigenpairs of a real symmetric operator.

The operator is any callable mapping a block ``(b, D)`` to ``H`` applied to each row, so the
stored reference matrix and the on-the-fly kernels are interchangeable. Vectors stay in the
backend; only small projected matrices come to the host.

Each step projects ``H V_j`` on the whole basis (full reorthogonalization, applied twice). The
projections fill the projected matrix ``T`` directly, so after a thick restart (which keeps
Ritz vectors and appends the residual block) ``T`` needs no special arrowhead bookkeeping.

``ProgressLog`` prints progress lines for long solves, with a warning when convergence stalls.
"""

from __future__ import annotations

import time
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
    """Block-Lanczos settings shared by every matvec path.

    Parameters
    ----------
    block
        Block size ``b``: vectors per matvec.
    tol
        Convergence tolerance, read according to ``criterion``.
    ncv
        Basis size at which a thick restart happens; default
        ``max(nev + 2b, min(max(6 nev, nev + 6b), dim - b - 1))``.
    n_keep
        Ritz vectors kept at a thick restart (KSHELL's ``n_restart_vec``); default and bounds
        in ``_kept_at_restart``.
    criterion
        ``"residual"``: every wanted pair has ``|H y - θ y| <= tol max(1, |θ|)``, checked at each
        restart. ``"eigenvalue"`` (KSHELL's test, for like-for-like comparisons): the wanted Ritz
        values move by less than ``tol`` (absolute) between successive block steps. It does not
        check residuals, so a pair whose Ritz value stalls stops unconverged and copies of a
        level more degenerate than ``block`` can be missing.
    max_restarts
        Give up (``converged=False``) after this many restarts.
    """

    block: int = 4
    tol: float = 1e-8
    ncv: int | None = None
    n_keep: int | None = None
    criterion: str = "residual"
    max_restarts: int = 1000

    def __post_init__(self) -> None:
        if self.criterion not in ("residual", "eigenvalue"):
            msg = f"criterion must be 'residual' or 'eigenvalue', not {self.criterion!r}"
            raise ValueError(msg)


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


def _mix(V: Array, coeffs: NDArray[np.float64], k: int, block: int, backend: VectorBackend) -> None:
    """``V[:p] = coeffs @ V[:k]`` in column slices (temporaries of a few vectors)."""
    p = coeffs.shape[0]
    for a, e in _slices(V.shape[1], k, block):
        V[:p, a:e] = backend.combine(coeffs, V[:k, a:e])


@dataclass
class LanczosResult:
    """Eigenvalues, eigenvectors (rows, in the backend) and convergence data."""

    eigenvalues: NDArray[np.float64]
    eigenvectors: Array
    residuals: NDArray[np.float64]
    converged: bool
    n_matvec: int


def _orthonormalize(
    w: Array,
    V: Array,
    k: int,
    backend: VectorBackend,
    seed: int,
    dim: int,
    scratch: Array,
    w_norm2: float = 0.0,
) -> tuple[Array, NDArray[np.float64], int]:
    """Return ``(Q, R, n_fresh)``: ``w = R @ Q``, ``Q`` orthonormal rows, orthogonal to ``V[:k]``.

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
            R, n_fresh = _rebuild_block(src, U, lam, bad, V, k, backend, seed, dim, out, floor)
        else:
            backend.combine_into(out, np.ascontiguousarray((U / np.sqrt(lam)).T), src)
            R = U * np.sqrt(lam)
        R_total = R_total @ R
    return w, R_total, n_fresh


def _next_block(
    W: Array,
    C: NDArray[np.float64],
    V: Array,
    k: int,
    backend: VectorBackend,
    seed: int,
    dim: int,
    scratch: Array,
) -> tuple[Array, NDArray[np.float64], int]:
    """Project ``W = H V_j`` (with ``C = V[:k] W^T``) off the basis, twice, and orthonormalize.

    Returns ``_orthonormalize``'s ``(Q, R, n_fresh)``; ``W`` is overwritten.
    """
    backend.subtract_combine(W, np.ascontiguousarray(C.T), V[:k])
    backend.subtract_combine(W, np.ascontiguousarray(backend.inner(V[:k], W).T), V[:k])
    # |W|^2 before projection: its part on the basis plus what is left
    w_norm2 = float(np.sum(C * C) + np.trace(backend.inner(W, W)))
    return _orthonormalize(W, V, k, backend, seed, dim, scratch, w_norm2)


def _project_out(
    x: Array, V: Array, k: int, others: list[Array], backend: VectorBackend
) -> NDArray[np.float64]:
    """Remove from ``x`` (in place) its components on ``V[:k]`` and the ``others`` blocks.

    Two passes; returns the coefficients on the ``others``, concatenated by column.
    """
    coeffs = [np.zeros((x.shape[0], o.shape[0])) for o in others]
    for _ in range(2):
        if k > 0:
            backend.subtract_combine(x, np.ascontiguousarray(backend.inner(V[:k], x).T), V[:k])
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
    V: Array,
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
    cg = _project_out(raw, V, k, [qg] if ng else [], backend)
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
        _project_out(fresh, V, k, parts, backend)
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
    V: Array,
    T: NDArray[np.float64],
    S: NDArray[np.float64],
    theta: NDArray[np.float64],
    coupling: NDArray[np.float64],
    q: Array,
    k: int,
    backend: VectorBackend,
) -> None:
    """Keep the Ritz vectors ``S.T @ V[:k]`` and append the residual block ``q``, in place."""
    p, b = theta.shape[0], q.shape[0]
    _mix(V, np.ascontiguousarray(S.T), k, b, backend)
    V[p : p + b] = q
    T[:] = 0.0
    T[:p, :p] = np.diag(theta)
    T[p : p + b, :p] = coupling
    T[:p, p : p + b] = coupling.T


def _initial_basis(
    V: Array,
    T: NDArray[np.float64],
    b: int,
    dim: int,
    backend: VectorBackend,
    seed: int,
    start: Array | None,
    resume: LanczosState | None,
    max_restarts: int,
    scratch: Array,
) -> tuple[int, int, int]:
    """Fill ``V`` and ``T`` from a start block or a saved state.

    Returns the basis size, the matvec count and the first restart index.
    """
    if resume is None:
        if start is not None and start.shape[0] != b:
            msg = f"the start block has {start.shape[0]} rows; the Lanczos block is {b}"
            raise ValueError(msg)
        # a copy of ``start``: the caller's block stays unchanged
        x0 = backend.random(b, dim, seed) if start is None else backend.combine(np.eye(b), start)
        V[:b], _, _ = _orthonormalize(x0, V, 0, backend, seed + 1, dim, scratch)
        return b, 0, 0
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
        V[i : min(k, i + b)] = backend.from_host(resume.basis[i : min(k, i + b)])
    T[:k, :k] = resume.T
    resume.basis = None  # drop the saved copy (tens of GB when read back from a checkpoint)
    return k, resume.n_matvec, resume.restart + 1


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
        settled = bool(np.all(resid <= tol * np.maximum(1.0, np.abs(theta))))
    if not (settled and fresh):
        return settled, confirm
    same = confirm is not None and bool(
        np.all(np.abs(theta - confirm) <= tol * np.maximum(1.0, np.abs(confirm)))
    )
    return same, theta.copy()


def _kept_at_restart(ncv: int, b: int, nev: int, n_keep: int | None) -> int:
    """Ritz vectors kept at every thick restart.

    ``min(ncv - 2b, max(nev, n_keep))``, by default ``min(ncv - 2b, max(nev + b, (ncv + nev)//2))``.
    """
    want = max(nev + b, (ncv + nev) // 2) if n_keep is None else max(nev, n_keep)
    return min(ncv - 2 * b, want)


def new_blocks_per_cycle(ncv: int, b: int, nev: int, n_keep: int | None) -> int:
    """Return the blocks added between two thick restarts."""
    return (ncv - _kept_at_restart(ncv, b, nev, n_keep) - b) // b


def cliff_warning(nev: int, b: int, dim: int, ncv: int | None, n_keep: int | None) -> str | None:
    """Return a warning when each restart cycle adds fewer than two blocks, else None.

    Below that a thick restart throws away most of the Krylov space it just built and
    convergence can stall.
    """
    n = _basis_size(nev, b, dim, ncv)
    blocks = new_blocks_per_cycle(n, b, nev, n_keep)
    if blocks >= 2:
        return None
    return (
        f"only {blocks} new block(s) per restart cycle (ncv={n}, keeping "
        f"{_kept_at_restart(n, b, nev, n_keep)} Ritz vectors for {nev} states): convergence "
        "may stall; raise --ncv (with more GPUs if it does not fit) or lower --n-keep"
    )


def planned_basis(
    nev: int, b: int, dim: int, ncv: int | None, n_keep: int | None
) -> tuple[int, int]:
    """``(ncv, kept)``: the basis size ``block_lanczos`` uses and the Ritz vectors it keeps."""
    n = _basis_size(nev, b, dim, ncv)
    return n, _kept_at_restart(n, b, nev, n_keep)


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
        ``SolverOptions`` (default ``SolverOptions()``).
    seed
        Seed of the random start block and of replacement directions.
    start
        Optional ``(b, dim)`` start block, used as given (rows it loses to rank deficiency are
        replaced by random directions); default a seeded random block.
    history
        Optional callback ``history(n_matvec, ritz_values, residuals)`` for the wanted pairs,
        called before each restart and at the end.
    checkpoint
        Optional callback given the ``LanczosState`` after each thick restart (to save it). It
        holds a live view of the basis, valid during the callback.
    resume
        Continue from a saved ``LanczosState`` (same operator, ``block`` and ``ncv``) instead of
        a start block. The state is consumed: its basis is dropped once copied in.

    Returns
    -------
    LanczosResult
        Ritz values ascending, Ritz vectors as rows, residual norms and counters.
    """
    o = opts or SolverOptions()
    b, tol, n_keep, max_restarts = o.block, o.tol, o.n_keep, o.max_restarts
    by_eigenvalue = o.criterion == "eigenvalue"
    ncv = _basis_size(nev, b, dim, o.ncv)

    V = backend.zeros(ncv, dim)  # no host-memory variant: a basis too large needs more GPUs
    scratch = backend.zeros(b, dim)
    T = np.zeros((ncv, ncv))
    k, n_matvec, first = _initial_basis(
        V, T, b, dim, backend, seed, start, resume, max_restarts, scratch
    )
    last: NDArray[np.float64] | None = None  # Ritz values at the previous step ("eigenvalue")
    settled = False
    confirm: NDArray[np.float64] | None = None  # wanted values when a breakdown last stopped us

    for restart in range(first, max_restarts + 1):
        fresh_in_cycle = False  # a Krylov breakdown brought in random directions
        while True:  # one block step: the current block is V[k - b : k]
            W = matvec(V[k - b : k])
            n_matvec += b
            C = backend.inner(V[:k], W)
            T[:k, k - b : k] = C
            T[k - b : k, :k] = C.T
            q, R, n_fresh = _next_block(W, C, V, k, backend, seed + 2 + n_matvec, dim, scratch)
            fresh_in_cycle |= n_fresh > 0
            if by_eigenvalue and k >= nev:
                now = sla.eigvalsh(T[:k, :k])[:nev]
                settled = last is not None and float(np.max(np.abs(now - last))) < tol
                last = now
            if k + b > ncv or settled:
                break
            V[k : k + b] = q
            del q, W  # free the block before the next matvec allocates its output
            T[k : k + b, k - b : k] = R.T
            T[k - b : k, k : k + b] = R
            k += b

        theta, S = sla.eigh(T[:k, :k])
        coupling = R.T @ S[k - b : k]
        resid = np.linalg.norm(coupling, axis=0)
        if history is not None:
            history(n_matvec, theta[:nev].copy(), resid[:nev].copy())
        done, confirm = _converged(
            settled if by_eigenvalue else None,
            theta[:nev],
            resid[:nev],
            tol,
            fresh_in_cycle,
            confirm,
        )
        if done or restart == max_restarts:
            _mix(V, np.ascontiguousarray(S[:, :nev].T), k, b, backend)
            return LanczosResult(
                eigenvalues=theta[:nev].copy(),
                eigenvectors=V[:nev],
                residuals=resid[:nev].copy(),
                converged=done,
                n_matvec=n_matvec,
            )

        # all k when a breakdown stopped the cycle early (eigenvalue criterion)
        p = min(_kept_at_restart(ncv, b, nev, n_keep), k)
        _thick_restart(V, T, S[:, :p], theta[:p], coupling[:, :p], q, k, backend)
        del q, W  # copied into V; free before the next matvec
        k = p + b
        if checkpoint is not None:
            checkpoint(LanczosState(V[:k], T[:k, :k].copy(), k, k - b, n_matvec, restart))

    msg = "unreachable"
    raise AssertionError(msg)


# ------------------------------------------------------------------ progress lines

STALL_MATVECS = 3000  # ground-state residual not 10x smaller in this many matvecs: warn


class ProgressLog:
    """Solver progress, at most once a minute, with a warning when convergence stalls.

    Each line: time, matvecs, E0 and its change since the last line, how many wanted states
    have ``|Hy - θy| <= tol max(1, |θ|)`` (whatever the stopping criterion), and the smallest
    and largest residual. A ground
    state whose residual has not fallen 10x in ``STALL_MATVECS`` matvecs usually means the
    Lanczos basis is too small for this problem (raise ``--ncv``; on several GPUs, use more
    GPUs if the larger basis does not fit).
    """

    def __init__(self, tol: float, active: bool, every: float = 60.0) -> None:
        self.tol, self.active, self.every = tol, active, every
        self.t0 = time.monotonic()
        self.last_print = -every
        self.last_e0: float | None = None
        self.best_r0, self.best_at, self.warned = float("inf"), 0, False

    def __call__(
        self, n_matvec: int, ritz: NDArray[np.float64], resid: NDArray[np.float64]
    ) -> None:
        """Record one restart's Ritz values and residuals; print when due."""
        r0 = float(resid[0])
        if r0 < self.best_r0 / 10:
            self.best_r0, self.best_at = r0, n_matvec
        stalled = n_matvec - self.best_at > STALL_MATVECS
        if self.active and stalled and not self.warned:
            self.warned = True
            print(
                f"# WARNING: ground-state residual {r0:.2e} has not fallen 10x in "
                f"{n_matvec - self.best_at} matvecs; the Lanczos basis may be too small "
                "(raise --ncv, with more GPUs if it does not fit)",
                flush=True,
            )
        now = time.monotonic()
        if not self.active or now - self.last_print < self.every:
            return
        self.last_print = now
        e0 = float(ritz[0])
        de = "" if self.last_e0 is None else f" ({e0 - self.last_e0:+.2e})"
        self.last_e0 = e0
        n_ok = int(np.sum(resid <= self.tol * np.maximum(1.0, np.abs(ritz))))
        print(
            f"# {time.strftime('%H:%M:%S')} {now - self.t0:8.0f} s  {n_matvec} matvecs  "
            f"E0 {e0:.8f}{de}  residual<=tol {n_ok}/{len(ritz)}  "
            f"residual {float(np.min(resid)):.1e}..{float(np.max(resid)):.1e}",
            flush=True,
        )
