"""CuPy vector backend: the same operations as ``NumpyBackend`` on device arrays.

Imported only when a GPU is used, so the package works without CuPy installed. Small dense
matrices (coefficients, projections) stay on the host as NumPy arrays and are copied to the
device per call; they are at most ``ncv x ncv``.
"""

from __future__ import annotations

from typing import Any

import cupy as cp
import numpy as np
from cupy_backends.cuda.libs import cublas
from numpy.typing import NDArray

#: A device array (``cupy.ndarray``).
DeviceArray = Any

#: Columns per cuBLAS call, and the largest element offset (row index x row stride) a single
#: call may span. cuBLAS DGEMM on 2.7e8-double rows (4 H200 at D = 1.09e9) fails with an
#: illegal address once it spans 20 rows (19 x 2.7e8 > 2^32 elements; 16 rows pass), so every
#: product runs over row groups whose span stays below 2^31, with the group's base address
#: computed here in 64 bits, and over column chunks of 2^26.
COL_CHUNK = 1 << 26
# a strided fallback would allocate block-sized temporaries (out of memory at D = 10^9)
_LAYOUT = "blocks must be float64 with unit column stride (rows may be strided)"
MAX_SPAN = (1 << 31) - 1


def _row_layout(a: DeviceArray) -> int:
    """Row stride (in elements) of a 2-D float64 block with unit column stride, else -1."""
    if a.ndim != 2 or a.dtype != cp.float64 or (a.shape[1] > 1 and a.strides[1] != 8):
        return -1
    rows, cols = int(a.shape[0]), int(a.shape[1])
    if rows == 1:
        return max(cols, 1)
    stride = int(a.strides[0])
    return stride // 8 if stride % 8 == 0 and stride // 8 >= cols else -1


def _groups(n: int, ld: int) -> list[tuple[int, int]]:
    """Row ranges ``[r0, r1)`` whose largest offset ``(r1 - r0 - 1) * ld`` fits ``MAX_SPAN``."""
    size = max(1, MAX_SPAN // max(ld, 1) + 1)
    return [(r, min(n, r + size)) for r in range(0, n, size)]


def _handle() -> int:
    """Return the cuBLAS handle on the current stream, in host pointer mode."""
    handle = cp.cuda.device.get_cublas_handle()
    cublas.setStream(handle, cp.cuda.get_current_stream().ptr)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    return int(handle)


def _gemm(out: DeviceArray, c: DeviceArray, a: DeviceArray, alpha: float, beta: float) -> bool:
    """``out = alpha * c @ a + beta * out`` in pieces; False if a layout is unsupported.

    ``c`` is a small C-contiguous ``(b, k)`` device matrix, ``a`` is ``(k, n)`` and ``out``
    ``(b, n)``, both with unit column stride (rows may be strided, as in a column slice).
    In cuBLAS's column-major view this is ``out^T = a^T c^T``; each call covers a group of
    rows of ``out``, a group of rows of ``a`` and a chunk of columns.
    """
    lda, ldo = _row_layout(a), _row_layout(out)
    if lda < 0 or ldo < 0 or not c.flags.c_contiguous:
        return False
    k = c.shape[1]
    n = a.shape[1]
    handle = _handle()
    scal = np.array([alpha, beta, 1.0])
    for o0, o1 in _groups(out.shape[0], ldo):
        for gi, (a0, a1) in enumerate(_groups(k, lda)):
            beta_ptr = scal.ctypes.data + 8 * (1 if gi == 0 else 2)
            for j in range(0, n, COL_CHUNK):
                m = min(COL_CHUNK, n - j)
                cublas.dgemm(
                    handle,
                    cublas.CUBLAS_OP_N,
                    cublas.CUBLAS_OP_N,
                    m,
                    o1 - o0,
                    a1 - a0,
                    scal.ctypes.data,
                    a.data.ptr + 8 * (a0 * lda + j),
                    lda,
                    c.data.ptr + 8 * (o0 * k + a0),
                    k,
                    beta_ptr,
                    out.data.ptr + 8 * (o0 * ldo + j),
                    ldo,
                )
    return True


def _inner(a: DeviceArray, b: DeviceArray) -> DeviceArray | None:
    """Return ``a @ b.T`` (``(ka, kb)``, on the device) summed over pieces, or None."""
    lda, ldb = _row_layout(a), _row_layout(b)
    if lda < 0 or ldb < 0:
        return None
    ka, kb = a.shape[0], b.shape[0]
    n = a.shape[1]
    out = cp.zeros((ka, kb))  # row-major (ka, kb) = column-major (kb, ka): out^T = b a^T
    handle = _handle()
    one = np.array([1.0])
    for a0, a1 in _groups(ka, lda):
        for b0, b1 in _groups(kb, ldb):
            for j in range(0, n, COL_CHUNK):
                m = min(COL_CHUNK, n - j)
                cublas.dgemm(
                    handle,
                    cublas.CUBLAS_OP_T,
                    cublas.CUBLAS_OP_N,
                    b1 - b0,
                    a1 - a0,
                    m,
                    one.ctypes.data,
                    b.data.ptr + 8 * (b0 * ldb + j),
                    ldb,
                    a.data.ptr + 8 * (a0 * lda + j),
                    lda,
                    one.ctypes.data,
                    out.data.ptr + 8 * (a0 * kb + b0),
                    kb,
                )
    return out


class CupyBackend:
    """Device backend on CuPy, FP64."""

    def zeros(self, nvec: int, dim: int) -> DeviceArray:
        """Allocate a zero block on the device."""
        return cp.zeros((nvec, dim), dtype=cp.float64)

    def random(self, nvec: int, dim: int, seed: int) -> DeviceArray:
        """Standard-normal block from the same seeded host generator as ``NumpyBackend``."""
        return cp.asarray(np.random.default_rng(seed).standard_normal((nvec, dim)))

    def inner(self, a: DeviceArray, b: DeviceArray) -> NDArray[np.float64]:
        """Return ``a @ b.T`` on the host."""
        if a.shape[0] == 0 or b.shape[0] == 0 or a.shape[1] == 0:
            return np.zeros((a.shape[0], b.shape[0]))
        out = _inner(a, b)
        if out is None:
            raise ValueError(_LAYOUT)
        return np.asarray(cp.asnumpy(out), dtype=np.float64)

    def combine(self, coeffs: NDArray[np.float64], a: DeviceArray) -> DeviceArray:
        """Return the new block ``coeffs @ a``."""
        out = cp.empty((coeffs.shape[0], a.shape[1]))
        self.combine_into(out, coeffs, a)
        return out

    def subtract_combine(self, w: DeviceArray, coeffs: NDArray[np.float64], a: DeviceArray) -> None:
        """In place ``w -= coeffs @ a`` (one GEMM into ``w``, no block-sized temporary)."""
        if a.shape[0] == 0 or w.size == 0:  # nothing to subtract (cuBLAS rejects k = 0)
            return
        c = cp.asarray(np.ascontiguousarray(coeffs, dtype=np.float64))
        if not _gemm(w, c, a, -1.0, 1.0):
            raise ValueError(_LAYOUT)

    def combine_into(self, out: DeviceArray, coeffs: NDArray[np.float64], a: DeviceArray) -> None:
        """``out[...] = coeffs @ a`` (one GEMM into ``out``)."""
        if a.shape[0] == 0 or out.size == 0:
            out.fill(0.0)
            return
        c = cp.asarray(np.ascontiguousarray(coeffs, dtype=np.float64))
        if not _gemm(out, c, a, 1.0, 0.0):
            raise ValueError(_LAYOUT)

    def to_host(self, a: DeviceArray) -> NDArray[np.float64]:
        """Copy to a host NumPy array."""
        return np.asarray(cp.asnumpy(a), dtype=np.float64)

    def from_host(self, a: NDArray[np.float64]) -> DeviceArray:
        """Copy a host array to the device."""
        return cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))

    def free_bytes(self) -> int:
        """Free device memory after returning the CuPy pool's unused blocks to the device.

        Cached blocks are released rather than counted: a large allocation needs one contiguous
        block, which a pool split by later small allocations may no longer offer.
        """
        cp.get_default_memory_pool().free_all_blocks()
        free, _ = cp.cuda.runtime.memGetInfo()
        return int(free)
