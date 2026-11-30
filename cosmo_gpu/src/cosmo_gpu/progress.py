"""Progress lines for long eigenvalue solves, with a warning when convergence stalls."""

from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray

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
