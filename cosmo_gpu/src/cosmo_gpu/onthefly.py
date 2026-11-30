"""On-the-fly operators: ``y = O x`` from operator tables, with H never stored.

``OnTheFlyOperator`` wraps an ``OperatorTables`` and the Numba kernel
``onthefly_kernels.apply_tables``. Destination blocks are split into contiguous work chunks of
about equal exact cost (``operator_tables.block_costs``), several per thread, because Numba
schedules ``prange`` statically.
"""

from __future__ import annotations

import numba
import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array
from cosmo_gpu.basis import MBasis
from cosmo_gpu.distributed import partition_blocks
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.onthefly_kernels import apply_tables
from cosmo_gpu.operator_tables import (
    OperatorTables,
    block_costs,
    hamiltonian_tables,
    jplus_tables,
)

CHUNKS_PER_THREAD = 8


def j_from_jsq(jsq: NDArray[np.float64]) -> NDArray[np.float64]:
    """Invert ``<J^2> = J (J + 1)``."""
    return 0.5 * (np.sqrt(1.0 + 4.0 * np.maximum(jsq, 0.0)) - 1.0)


def j_from_squares(
    jp_sq: NDArray[np.float64], norm_sq: NDArray[np.float64], m2: int
) -> NDArray[np.float64]:
    """J from ``|J+ psi|^2`` and ``|psi|^2`` via ``<J^2> = |J+ psi|^2 / |psi|^2 + M (M + 1)``."""
    M = m2 / 2.0
    return j_from_jsq(np.asarray(jp_sq / norm_sq + M * (M + 1), dtype=np.float64))


def _host(x: Array) -> NDArray[np.float64]:
    return np.asarray(x.get() if hasattr(x, "get") else x, dtype=np.float64)


def j_expectation(vectors: Array, jplus: Array, m2: int) -> NDArray[np.float64]:
    """``J`` of each row of ``vectors`` (host or device) from ``<J^2> = |J+ psi|^2 + M (M + 1)``.

    ``jplus`` is an operator with ``matvec`` (on the fly, CPU or GPU) or a sparse matrix.
    """
    jp = jplus.matvec(vectors) if hasattr(jplus, "matvec") else (jplus @ vectors.T).T
    sq = _host(np.einsum("ij,ij->i", jp, jp))  # dispatches to CuPy for device arrays
    return j_from_squares(sq, _host(np.einsum("ij,ij->i", vectors, vectors)), m2)


class TablesOperator:
    """What the CPU and GPU operators share: ``tables``, the shape and ``apply``'s range rule."""

    tables: OperatorTables

    @property
    def shape(self) -> tuple[int, int]:
        """``(D_dst, D_src)``."""
        return self.tables.dst.dim, self.tables.src.dim

    @property
    def dim(self) -> int:
        """Destination dimension (equal to the source one for H)."""
        return self.tables.dst.dim

    def _ranges(
        self,
        x_shape: tuple[int, ...],
        y_shape: tuple[int, ...],
        dst_range: tuple[int, int],
        src_range: tuple[int, int] | None,
    ) -> tuple[int, int, int, int, int, int]:
        """Check ``apply``'s shapes; return ``(d0, d1, s0, s1, width, y0)``.

        ``x`` holds the source blocks ``[s0, s1)`` (``width`` amplitudes); ``y`` holds the full
        destination dimension (``y0 = 0``) or exactly the blocks ``[d0, d1)``, a shard whose
        first amplitude is ``y0``.
        """
        dst, src = self.tables.dst, self.tables.src
        d0, d1 = dst_range
        s0, s1 = src_range if src_range is not None else (0, src.n_blocks)
        width = int(src.block_offset[s1] - src.block_offset[s0])
        shard = int(dst.block_offset[d1] - dst.block_offset[d0])
        y_len = y_shape[1] if len(y_shape) == 2 else -1
        if (
            len(x_shape) != 2
            or x_shape[1] != width
            or y_shape[0] != x_shape[0]
            or y_len not in (dst.dim, shard)
        ):
            msg = (
                f"x must be (nvec, {width}) and y (nvec, {dst.dim}) or (nvec, {shard}); "
                f"got {x_shape}, {y_shape}"
            )
            raise ValueError(msg)
        y0 = int(dst.block_offset[d0]) if y_len == shard and y_len != dst.dim else 0
        return d0, d1, s0, s1, width, y0


class OnTheFlyOperator(TablesOperator):
    """A linear operator from ``tables.src`` to ``tables.dst`` applied from its tables."""

    def __init__(self, tables: OperatorTables) -> None:
        self.tables = tables
        n_chunks = max(1, min(CHUNKS_PER_THREAD * numba.get_num_threads(), tables.dst.n_blocks))
        self.chunk_bounds = partition_blocks(block_costs(tables), n_chunks)

    def apply(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        dst_range: tuple[int, int] | None = None,
        src_range: tuple[int, int] | None = None,
        accumulate: bool = False,
    ) -> None:
        """Raw ABI call: ``x`` holds the source blocks of ``src_range`` only (see the kernel).

        ``y`` holds either the full destination dimension or exactly the blocks of
        ``dst_range`` (a shard); the kernel then sees destination offsets shifted by the
        shard start.
        """
        t = self.tables
        dst, src = t.dst, t.src
        dst_range = dst_range if dst_range is not None else (0, dst.n_blocks)
        d0, d1, s0, s1, _, y0 = self._ranges(x.shape, y.shape, dst_range, src_range)
        dst_offset = dst.block_offset - y0 if y0 else dst.block_offset
        apply_tables(
            self.chunk_bounds,
            dst_offset,
            dst.block_psub,
            dst.block_nsub,
            src.block_offset,
            src.block_nsub,
            dst.protons.sub_dim,
            dst.neutrons.sub_dim,
            src.neutrons.sub_dim,
            t.task_ptr,
            t.task_src_block,
            t.task_pjump,
            t.task_njump,
            t.task_coupling,
            t.task_kind,
            t.jump_table_start,
            t.jump_row_ptr,
            t.jump_src,
            t.jump_op,
            t.coup_start,
            t.coup_ncol,
            t.coup_data,
            t.ss_start,
            t.ss_row_ptr,
            t.ss_col,
            t.ss_val,
            np.ascontiguousarray(x, dtype=np.float64),
            y,
            d0,
            d1,
            s0,
            s1,
            accumulate,
        )

    def matvec(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """``X O^T`` for a block of row vectors (one kernel call over all blocks)."""
        X2 = np.atleast_2d(np.ascontiguousarray(X, dtype=np.float64))
        Y = np.empty((X2.shape[0], self.tables.dst.dim))
        self.apply(X2, Y)
        return Y

    def __matmul__(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """``O @ x`` for one vector, as for a stored matrix."""
        if np.ndim(x) != 1:
            msg = "O @ x takes one vector; use matvec for a block of rows"
            raise ValueError(msg)
        out: NDArray[np.float64] = self.matvec(x)[0]
        return out


def hamiltonian_operator(basis: MBasis, inter: MSchemeInteraction) -> OnTheFlyOperator:
    """H on ``basis`` from its tables."""
    return OnTheFlyOperator(hamiltonian_tables(basis, inter))


def jplus_operator(basis: MBasis) -> OnTheFlyOperator:
    """J+ from ``basis`` (2M) to the basis with 2M + 2."""
    tables, _ = jplus_tables(basis)
    return OnTheFlyOperator(tables)
