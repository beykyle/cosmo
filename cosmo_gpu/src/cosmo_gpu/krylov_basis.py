"""Storage of the Lanczos basis: all on the device, or the leading rows in host memory.

``block_lanczos`` touches its basis only through the operations of ``Basis``: read a block of
rows for the matvec, store a block, inner products and subtraction against the first ``k``
rows (reorthogonalization), and a thick-restart mix ``rows[:p] = C @ rows[:k]``.

``DeviceBasis`` keeps every row in the backend (one array, as before). ``SplitBasis`` keeps
rows ``[0, n_host)`` in host memory and the rest in the backend, so the basis can be larger
than the device allows: on 4 H200 at D = 10^9 the device fits about 30 rows next to the
tables and buffers, while a 10-state solve wants 60. The host rows enter each step only
through the 4-vector block: the block goes to the host once per inner product, the CPU does
``rows @ block.T`` and ``coeffs @ rows``, and a block-sized correction comes back. After a
thick restart the Ritz vectors fill rows ``[0, p)``; with ``n_host <= p`` every block that
is multiplied or stored lies on the device.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, VectorBackend

Reduce = Callable[[NDArray[np.float64]], NDArray[np.float64]]


class Basis(Protocol):
    """The Lanczos basis: ``nrows`` vectors of the (local) dimension ``dim``."""

    nrows: int
    dim: int

    def get(self, i: int, n: int) -> Array:
        """Rows ``[i, i+n)`` as a backend block (a view when possible)."""
        ...

    def put(self, i: int, x: Array) -> None:
        """Store the backend block ``x`` as rows ``[i, i+len(x))``."""
        ...

    def inner(self, k: int, w: Array) -> NDArray[np.float64]:
        """``rows[:k] @ w.T`` over the full dimension, ``(k, b)`` on the host."""
        ...

    def subtract(self, w: Array, coeffs: NDArray[np.float64], k: int) -> None:
        """In place ``w -= coeffs @ rows[:k]`` (``coeffs`` is ``(b, k)``)."""
        ...

    def mix(self, coeffs: NDArray[np.float64], k: int, block: int) -> None:
        """``rows[:p] = coeffs @ rows[:k]`` in place (``p = len(coeffs)``)."""
        ...

    def view(self, k: int) -> Array:
        """Return the first ``k`` rows: an int index gives a row, a slice a backend block."""
        ...


def _slices(dim: int, k: int, block: int) -> list[tuple[int, int]]:
    """Column ranges whose ``(k, width)`` temporaries hold about ``block / 2`` vectors."""
    n_slices = max(1, -(-2 * k // block))
    width = -(-dim // n_slices)
    return [(a, min(dim, a + width)) for a in range(0, dim, width)]


class DeviceBasis:
    """Every row in one backend array."""

    def __init__(self, nrows: int, dim: int, backend: VectorBackend) -> None:
        self.nrows, self.dim, self.backend = nrows, dim, backend
        self.V = backend.zeros(nrows, dim)

    def get(self, i: int, n: int) -> Array:
        """Rows ``[i, i+n)`` (a view)."""
        return self.V[i : i + n]

    def put(self, i: int, x: Array) -> None:
        """Store ``x`` as rows ``[i, i+len(x))``."""
        self.V[i : i + x.shape[0]] = x

    def inner(self, k: int, w: Array) -> NDArray[np.float64]:
        """``rows[:k] @ w.T`` (summed over ranks by a distributed backend)."""
        return self.backend.inner(self.V[:k], w)

    def subtract(self, w: Array, coeffs: NDArray[np.float64], k: int) -> None:
        """``w -= coeffs @ rows[:k]``."""
        self.backend.subtract_combine(w, coeffs, self.V[:k])

    def mix(self, coeffs: NDArray[np.float64], k: int, block: int) -> None:
        """``rows[:p] = coeffs @ rows[:k]`` in column slices (temporaries of a few vectors)."""
        p = coeffs.shape[0]
        for a, e in _slices(self.V.shape[1], k, block):
            self.V[:p, a:e] = self.backend.combine(coeffs, self.V[:k, a:e])

    def view(self, k: int) -> Array:
        """Return the first ``k`` rows (a view)."""
        return self.V[:k]


class SplitBasis:
    """Rows ``[0, n_host)`` in host memory, the rest in the backend.

    ``backend`` is the local (per-rank) backend; ``reduce`` sums the small inner-product
    matrices over ranks (identity on one process).
    """

    def __init__(
        self,
        nrows: int,
        dim: int,
        n_host: int,
        backend: VectorBackend,
        reduce: Reduce | None = None,
    ) -> None:
        if not 0 <= n_host < nrows:
            msg = f"n_host={n_host} must be in [0, {nrows})"
            raise ValueError(msg)
        self.nrows, self.dim, self.nh, self.backend = nrows, dim, n_host, backend
        self.reduce: Reduce = reduce if reduce is not None else (lambda a: a)
        self.h = np.zeros((n_host, dim))
        self.d = backend.zeros(nrows - n_host, dim)

    def get(self, i: int, n: int) -> Array:
        """Rows ``[i, i+n)``: a device view, or a copy when any row is on the host."""
        nh = self.nh
        if i >= nh:
            return self.d[i - nh : i - nh + n]
        host = self.h[i : min(i + n, nh)]
        if i + n > nh:
            host = np.concatenate([host, self.backend.to_host(self.d[: i + n - nh])])
        return self.backend.from_host(host)

    def put(self, i: int, x: Array) -> None:
        """Store ``x`` as rows ``[i, i+len(x))``, split between host and device."""
        nh, n = self.nh, x.shape[0]
        if i >= nh:
            self.d[i - nh : i - nh + n] = x
            return
        xh = self.backend.to_host(x)
        m = min(n, nh - i)
        self.h[i : i + m] = xh[:m]
        if m < n:
            self.d[: n - m] = self.backend.from_host(xh[m:])

    def inner(self, k: int, w: Array) -> NDArray[np.float64]:
        """``rows[:k] @ w.T``: host rows on the CPU, device rows on the device, then reduced."""
        kh = min(k, self.nh)
        parts = []
        if kh:
            parts.append(self.h[:kh] @ self.backend.to_host(w).T)
        if k > self.nh:
            parts.append(self.backend.inner(self.d[: k - self.nh], w))
        return self.reduce(np.ascontiguousarray(np.concatenate(parts)))

    def subtract(self, w: Array, coeffs: NDArray[np.float64], k: int) -> None:
        """``w -= coeffs @ rows[:k]``: one device GEMM and one host GEMM plus a block copy."""
        kh = min(k, self.nh)
        if k > self.nh:
            dev = np.ascontiguousarray(coeffs[:, self.nh : k])
            self.backend.subtract_combine(w, dev, self.d[: k - self.nh])
        if kh:
            corr = self.backend.from_host(np.ascontiguousarray(coeffs[:, :kh]) @ self.h[:kh])
            self.backend.subtract_combine(w, np.eye(w.shape[0]), corr)

    def mix(self, coeffs: NDArray[np.float64], k: int, block: int) -> None:
        """``rows[:p] = coeffs @ rows[:k]`` in column slices across host and device rows."""
        nh, p = self.nh, coeffs.shape[0]
        kh, ph = min(k, nh), min(p, nh)
        c_host = np.ascontiguousarray(coeffs[:, :kh])
        c_dev = np.ascontiguousarray(coeffs[:, nh:k]) if k > nh else None
        for a, e in _slices(self.dim, k, block):
            part = c_host @ self.h[:kh, a:e] if kh else None
            if c_dev is not None:
                r = self.backend.combine(c_dev, self.d[: k - nh, a:e])
                if part is not None:  # r += part, as a GEMM with -I
                    self.backend.subtract_combine(
                        r, -np.eye(p), self.backend.from_host(np.ascontiguousarray(part))
                    )
                rh = self.backend.to_host(r[:ph]) if ph else None
                if p > nh:
                    self.d[: p - nh, a:e] = r[ph:]
            else:
                rh = part
            if ph and rh is not None:
                self.h[:ph, a:e] = rh[:ph]

    def view(self, k: int) -> _RowsView:
        """Return the first ``k`` rows, without copying them."""
        return _RowsView(self, k)


class _RowsView:
    """Array-like view of the first ``k`` rows of a ``SplitBasis``."""

    def __init__(self, basis: SplitBasis, k: int) -> None:
        self.basis, self.k = basis, k
        self.shape = (k, basis.dim)

    def __len__(self) -> int:
        return self.k

    def __getitem__(self, idx: int | slice) -> Array:
        """Return a row (host or backend array) for an int, a backend block for a slice."""
        b = self.basis
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.k)
            if step != 1:
                msg = "only unit-step slices"
                raise IndexError(msg)
            return b.get(start, stop - start)
        i = idx + self.k if idx < 0 else idx
        if not 0 <= i < self.k:
            raise IndexError(idx)
        return b.h[i] if i < b.nh else b.d[i - b.nh]
