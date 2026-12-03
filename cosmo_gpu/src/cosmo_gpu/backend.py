"""Vector backends: the only place the solver touches an array library.

A block of vectors is a C-contiguous 2D array of shape ``(nvec, D)``. Small dense matrices
(projections, Ritz coefficients) always live on the host as NumPy arrays. ``NumpyBackend`` is
here; ``CupyBackend`` (one GPU) and ``DistributedBackend`` (row shards over ranks) implement the
same protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

#: A backend array (``numpy.ndarray`` here, ``cupy.ndarray`` on GPU).
Array = Any


def as_host(x: Array) -> NDArray[np.float64]:
    """Return ``x`` as a host float64 array (CuPy arrays have ``.get()``)."""
    get = getattr(x, "get", None)
    return np.asarray(get() if callable(get) else x, dtype=np.float64)


class VectorBackend(Protocol):
    """Operations the solver needs on blocks of vectors."""

    def zeros(self, nvec: int, dim: int) -> Array:
        """Allocate a zero block."""
        ...

    def random(self, nvec: int, dim: int, seed: int) -> Array:
        """Allocate a block of standard-normal entries from a seeded generator."""
        ...

    def inner(self, a: Array, b: Array) -> NDArray[np.float64]:
        """Return ``a @ b.T`` on the host."""
        ...

    def combine(self, coeffs: NDArray[np.float64], a: Array) -> Array:
        """Return the new block ``coeffs @ a``."""
        ...

    def subtract_combine(self, w: Array, coeffs: NDArray[np.float64], a: Array) -> None:
        """In place ``w -= coeffs @ a``."""
        ...

    def combine_into(self, out: Array, coeffs: NDArray[np.float64], a: Array) -> None:
        """``out[...] = coeffs @ a`` without a temporary (``out`` must not overlap ``a``)."""
        ...

    def to_host(self, a: Array) -> NDArray[np.float64]:
        """Copy to a host NumPy array."""
        ...

    def from_host(self, a: NDArray[np.float64]) -> Array:
        """Copy a host array to the backend."""
        ...

    def free_bytes(self) -> int:
        """Bytes the backend can still allocate (for checks before large allocations)."""
        ...


class NumpyBackend:
    """Host backend on NumPy."""

    def zeros(self, nvec: int, dim: int) -> NDArray[np.float64]:
        """Allocate a zero block."""
        return np.zeros((nvec, dim), dtype=np.float64)

    def random(self, nvec: int, dim: int, seed: int) -> NDArray[np.float64]:
        """Allocate a block of standard-normal entries from a seeded generator."""
        return np.random.default_rng(seed).standard_normal((nvec, dim))

    def inner(self, a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``a @ b.T``."""
        return np.asarray(a @ b.T, dtype=np.float64)

    def combine(self, coeffs: NDArray[np.float64], a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the new block ``coeffs @ a``."""
        return np.ascontiguousarray(coeffs @ a)

    def subtract_combine(
        self, w: NDArray[np.float64], coeffs: NDArray[np.float64], a: NDArray[np.float64]
    ) -> None:
        """In place ``w -= coeffs @ a``."""
        w -= coeffs @ a

    def combine_into(
        self, out: NDArray[np.float64], coeffs: NDArray[np.float64], a: NDArray[np.float64]
    ) -> None:
        """``out[...] = coeffs @ a``."""
        np.matmul(coeffs, a, out=out)

    def to_host(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``a`` itself (already on the host)."""
        return a

    def from_host(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a contiguous float64 copy of ``a``."""
        return np.ascontiguousarray(a, dtype=np.float64)

    def free_bytes(self) -> int:
        """Available host memory (``host_free_bytes``)."""
        return host_free_bytes()


_PROC_CGROUP = Path("/proc/self/cgroup")
_CGROUP_ROOT = Path("/sys/fs/cgroup")


def _cgroup_free_bytes() -> int | None:
    """Smallest ``memory.max - memory.current`` from this process's cgroup v2 up to the root.

    Slurm caps the job or step cgroup, not always the leaf the process sits in (whose
    ``memory.max`` is then "max"), so every level counts. None without cgroup v2 or limits.
    """
    try:
        lines = _PROC_CGROUP.read_text().splitlines()
    except OSError:
        return None
    rel = next((ln.split("::", 1)[1] for ln in lines if ln.startswith("0::")), None)
    if rel is None:  # cgroup v1
        return None
    group = _CGROUP_ROOT / rel.strip().lstrip("/")
    free: int | None = None
    while True:
        try:
            limit = (group / "memory.max").read_text().strip()
            if limit != "max":
                left = int(limit) - int((group / "memory.current").read_text())
                free = left if free is None else min(free, left)
        except (OSError, ValueError):
            pass
        if group in (_CGROUP_ROOT, group.parent):
            return free
        group = group.parent


def host_free_bytes() -> int:
    """Host memory this process can still use: MemAvailable, capped by its cgroup v2 limits.

    MemAvailable counts reclaimable page cache (free pages alone undercount by far); inside a
    Slurm job the cgroup limit is the binding one, checked at every level from the process's
    cgroup up (see ``_cgroup_free_bytes``). Unknown limits count as unlimited.
    """
    avail = 1 << 62
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    cgroup = _cgroup_free_bytes()
    return avail if cgroup is None else min(avail, cgroup)
