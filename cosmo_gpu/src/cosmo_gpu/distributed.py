"""Distributed operator and vector backend: one rank per GPU, vectors split by block.

Rank ``r`` owns a contiguous range of destination blocks (``distribution.partition_blocks`` by
exact task cost) and the matching slice of every vector, a *shard* of shape ``(nvec, D_r)``.
The operator tables are replicated except the task list, which each rank keeps only for its
own destination blocks (``restrict_tables``).

A matvec is a ring pass: every rank applies its tables to the shard it holds, forwards that
shard to rank ``r + 1`` and receives the next from ``r - 1``, so after ``n`` steps each rank has
seen all of ``x`` once and holds one received chunk at a time. The forward of chunk ``s + 1``
is issued before the kernel on chunk ``s``, so a communicator with its own stream (NCCL)
overlaps the exchange with the kernel. The order of the ring is fixed, so runs are bitwise
reproducible for a given rank count.

Everything here works on NumPy or CuPy arrays through the communicator and the local operator;
``distributed_cuda`` provides the NCCL communicator, and ``ThreadComm`` runs ranks as threads
of one process for tests.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, VectorBackend
from cosmo_gpu.distribution import block_costs, partition_blocks
from cosmo_gpu.operator_tables import OperatorTables


class Comm(Protocol):
    """Collective operations among ``size`` ranks; this process is ``rank``."""

    rank: int
    size: int

    def allreduce(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum of the host array ``a`` over ranks, identical on every rank."""
        ...

    def mark(self) -> object:
        """Mark the work queued so far on this rank (an event; None if synchronous)."""
        ...

    def shift_start(self, send: Array, recv: Array, after: object = None) -> object:
        """Start sending ``send`` to rank ``rank + 1`` and receiving ``recv`` from ``rank - 1``.

        The transfer starts once the work marked by ``after`` (from ``mark``) is done, so
        ``recv`` is not overwritten while a kernel still reads it. ``recv`` must not be read
        before ``shift_wait`` on the returned handle; ``send`` may be read (not written)
        meanwhile.
        """
        ...

    def shift_wait(self, handle: object) -> None:
        """Make the received data visible to later work on this rank."""
        ...


class LocalOperator(Protocol):
    """The kernel interface of ``OnTheFlyOperator`` and ``CudaOperator``."""

    def apply(
        self,
        x: Array,
        y: Array,
        dst_range: tuple[int, int] | None = None,
        src_range: tuple[int, int] | None = None,
        accumulate: bool = False,
    ) -> None:
        """``y (+)= O x`` on blocks ``dst_range`` from the source blocks ``src_range``."""
        ...


def slurm_world() -> tuple[int, int]:
    """``(rank, size)`` of this process within an ``srun`` step; ``(0, 1)`` otherwise.

    The size comes from ``SLURM_STEP_NUM_TASKS``, which only an ``srun`` step sets: a batch
    script's own process sees ``SLURM_NTASKS`` of the whole allocation but is a single task,
    and must not wait for ranks that were never started.
    """
    size = int(os.environ.get("SLURM_STEP_NUM_TASKS", "1"))
    rank = int(os.environ.get("SLURM_PROCID", "0")) if size > 1 else 0
    return rank, size


def restrict_tables(t: OperatorTables, d0: int, d1: int) -> OperatorTables:
    """``t`` with the task list kept only for destination blocks ``[d0, d1)``.

    ``task_ptr`` keeps one entry per block (blocks outside the range get no tasks), so block
    numbering and every other table are unchanged and the kernels need no remapping.
    """
    lo, hi = int(t.task_ptr[d0]), int(t.task_ptr[d1])
    ptr = np.clip(t.task_ptr - lo, 0, hi - lo).astype(np.int64)
    ptr[d1:] = hi - lo
    return replace(
        t,
        task_ptr=ptr,
        task_src_block=t.task_src_block[lo:hi].copy(),
        task_pjump=t.task_pjump[lo:hi].copy(),
        task_njump=t.task_njump[lo:hi].copy(),
        task_coupling=t.task_coupling[lo:hi].copy(),
        task_kind=t.task_kind[lo:hi].copy(),
    )


@dataclass(frozen=True)
class RunOptions:
    """How a multi-GPU solve runs (``SolverOptions`` says what it solves).

    ``host_basis``: Lanczos basis rows kept in host memory, an int or "auto" (sized from free
    device memory after the tables are uploaded); None reads ``$COSMO_GPU_HOST_BASIS`` (0).
    ``ring_buffers``: receive buffers of the exchange (2 or 3); None reads
    ``$COSMO_GPU_RING_BUFFERS`` (3). ``vectors``: directory for the eigenvector shards.
    """

    checkpoint: Path | None = None
    resume: bool = False
    checkpoint_every: float = 3600.0
    host_basis: int | str | None = None
    ring_buffers: int | None = None
    vectors: Path | None = None


@dataclass(frozen=True)
class Layout:
    """How one basis is split: rank ``r`` owns blocks ``bounds[r]:bounds[r+1]``."""

    bounds: NDArray[np.int64]
    block_offset: NDArray[np.int64]

    @property
    def size(self) -> int:
        """Number of ranks."""
        return len(self.bounds) - 1

    @property
    def dim(self) -> int:
        """Global dimension."""
        return int(self.block_offset[-1])

    def blocks(self, r: int) -> tuple[int, int]:
        """Block range of rank ``r``."""
        return int(self.bounds[r]), int(self.bounds[r + 1])

    def start(self, r: int) -> int:
        """First basis state of rank ``r``."""
        return int(self.block_offset[self.bounds[r]])

    def width(self, r: int) -> int:
        """Basis states owned by rank ``r``."""
        return int(self.block_offset[self.bounds[r + 1]] - self.block_offset[self.bounds[r]])


def cost_layout(t: OperatorTables, n_ranks: int) -> Layout:
    """Split ``t``'s destination blocks into ``n_ranks`` contiguous ranges of equal cost."""
    return Layout(partition_blocks(block_costs(t), n_ranks), t.dst.block_offset)


class DistributedOperator:
    """``Y_r = (O X)_r`` on shards, by a ring pass of source chunks.

    ``op`` holds the tables of this rank's destination blocks (``restrict_tables``) and accepts
    a destination shard as ``y``. ``src`` and ``dst`` are the layouts of the two bases (the same
    object for H).
    """

    def __init__(
        self,
        op: LocalOperator,
        comm: Comm,
        src: Layout,
        dst: Layout,
        xp: ModuleType = np,
        n_buffers: int = 3,
    ) -> None:
        if src.size != comm.size or dst.size != comm.size:
            msg = f"layouts have {src.size}/{dst.size} ranks, communicator {comm.size}"
            raise ValueError(msg)
        if n_buffers < 2:
            msg = "the ring needs at least two receive buffers"
            raise ValueError(msg)
        self.op, self.comm, self.src, self.dst, self.xp = op, comm, src, dst, xp
        self.n_buffers = n_buffers
        self._bufs: list[Array] = []
        self.max_width = max(src.width(r) for r in range(src.size))

    @property
    def local_dim(self) -> int:
        """Destination states owned by this rank."""
        return self.dst.width(self.comm.rank)

    def _buffer(self, i: int, nvec: int, width: int) -> Array:
        """Receive buffer ``i`` (``n_buffers`` of them, reused) viewed as ``(nvec, width)``."""
        need = nvec * self.max_width
        while len(self._bufs) <= i:
            self._bufs.append(self.xp.empty(0))
        if self._bufs[i].size < need:
            self._bufs[i] = self.xp.empty(need)
        return self._bufs[i][: nvec * width].reshape(nvec, width)

    def matvec(self, X: Array) -> Array:
        """Apply to the source shard ``X`` (``(nvec, D_src_r)``); returns the destination shard.

        The chunk used at step ``t >= 1`` sits in buffer ``(t - 1) % k`` (``k = n_buffers``).
        The receive of step ``s`` overwrites buffer ``s % k``, last read by the kernel of step
        ``s + 1 - k``, so it waits only for that kernel: with ``k = 3`` a rank may run one
        step ahead of a slower neighbour instead of waiting at every step.
        """
        r, n, k = self.comm.rank, self.comm.size, self.n_buffers
        nvec = X.shape[0]
        Y = self.xp.empty((nvec, self.local_dim))
        cur, owner = X, r
        start = self.comm.mark()  # kernels of earlier calls read these buffers too
        done: list[object] = []  # done[t]: marks the kernel of step t (appended right after it)
        for s in range(n):
            last = s == n - 1
            if not last:
                nxt = (r - s - 1) % n
                buf = self._buffer(s % k, nvec, self.src.width(nxt))
                reader = s + 1 - k  # last kernel (this call) to read buffer s % k
                handle = self.comm.shift_start(cur, buf, done[reader] if reader >= 1 else start)
            self.op.apply(
                cur,
                Y,
                dst_range=self.dst.blocks(r),
                src_range=self.src.blocks(owner),
                accumulate=s > 0,
            )
            done.append(self.comm.mark())
            if not last:
                self.comm.shift_wait(handle)
                cur, owner = buf, nxt
        return Y

    __call__ = matvec


def global_random(nvec: int, dim: int, start: int, count: int, seed: int) -> NDArray[np.float64]:
    """Rows ``[:, start:start+count]`` of a ``(nvec, dim)`` block uniform on [-1, 1).

    The block is one Philox stream read row by row, and each rank draws only its slice, so the
    start vectors are the same for every rank count.
    """
    out = np.empty((nvec, count))
    for v in range(nvec):
        pos = v * dim + start
        bg = np.random.Philox(seed)
        bg.advance(pos // 4)  # one Philox step is four doubles
        skip = pos % 4
        out[v] = np.random.Generator(bg).random(skip + count)[skip:] * 2.0 - 1.0
    return out


class DistributedBackend:
    """``VectorBackend`` on shards: inner products are summed over ranks, the rest is local."""

    def __init__(self, local: VectorBackend, comm: Comm, layout: Layout) -> None:
        self.local, self.comm, self.layout = local, comm, layout
        self.start = layout.start(comm.rank)
        self.width = layout.width(comm.rank)

    def _check(self, dim: int) -> None:
        if dim != self.layout.dim:
            msg = f"distributed backend expects the global dimension {self.layout.dim}, got {dim}"
            raise ValueError(msg)

    def zeros(self, nvec: int, dim: int) -> Array:
        """Zero shard of a ``(nvec, dim)`` block."""
        self._check(dim)
        return self.local.zeros(nvec, self.width)

    def random(self, nvec: int, dim: int, seed: int) -> Array:
        """Return this rank's slice of a seeded random block (see ``global_random``)."""
        self._check(dim)
        return self.local.from_host(global_random(nvec, dim, self.start, self.width, seed))

    def inner(self, a: Array, b: Array) -> NDArray[np.float64]:
        """Return ``a @ b.T`` summed over the full dimension."""
        return self.comm.allreduce(self.local.inner(a, b))

    def combine(self, coeffs: NDArray[np.float64], a: Array) -> Array:
        """Local ``coeffs @ a``."""
        return self.local.combine(coeffs, a)

    def subtract_combine(self, w: Array, coeffs: NDArray[np.float64], a: Array) -> None:
        """Local ``w -= coeffs @ a``."""
        self.local.subtract_combine(w, coeffs, a)

    def combine_into(self, out: Array, coeffs: NDArray[np.float64], a: Array) -> None:
        """Local ``out[...] = coeffs @ a``."""
        self.local.combine_into(out, coeffs, a)

    def to_host(self, a: Array) -> NDArray[np.float64]:
        """Copy this rank's shard to the host."""
        return self.local.to_host(a)

    def from_host(self, a: NDArray[np.float64]) -> Array:
        """Host shard to the local backend."""
        return self.local.from_host(a)


class ThreadGroup:
    """Shared state of ``n`` ranks run as threads of one process (tests, CPU)."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.barrier = threading.Barrier(n)
        self.slots: list[Any] = [None] * n
        self.lock = threading.Lock()  # serializes kernels: Numba's parallel layer is per process

    def comm(self, rank: int) -> ThreadComm:
        """Return the communicator of ``rank``."""
        return ThreadComm(self, rank)


class ThreadComm:
    """Communicator among threads of one ``ThreadGroup``; every call is a collective."""

    def __init__(self, group: ThreadGroup, rank: int) -> None:
        self.group, self.rank, self.size = group, rank, group.n

    def allreduce(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum over ranks in rank order (deterministic)."""
        g = self.group
        g.slots[self.rank] = np.array(a, dtype=np.float64, copy=True)
        g.barrier.wait()
        total = g.slots[0].copy()
        for s in g.slots[1:]:
            total += s
        g.barrier.wait()
        return np.asarray(total)

    def mark(self) -> object:
        """Nothing to mark (every call is synchronous)."""
        return None

    def shift_start(self, send: Array, recv: Array, after: object = None) -> object:
        """Shift synchronously: ``recv`` holds rank ``rank - 1``'s ``send`` on return."""
        g = self.group
        g.slots[self.rank] = send
        g.barrier.wait()
        recv[...] = g.slots[(self.rank - 1) % self.size]
        g.barrier.wait()
        return None

    def shift_wait(self, handle: object) -> None:
        """Nothing to wait for (the shift completed in ``shift_start``)."""


class LockedOperator:
    """A local operator whose ``apply`` holds ``lock`` (ranks as threads share one kernel pool)."""

    def __init__(self, op: LocalOperator, lock: threading.Lock) -> None:
        self.op, self.lock = op, lock

    def apply(
        self,
        x: Array,
        y: Array,
        dst_range: tuple[int, int] | None = None,
        src_range: tuple[int, int] | None = None,
        accumulate: bool = False,
    ) -> None:
        """``op.apply`` under the lock."""
        with self.lock:
            self.op.apply(x, y, dst_range, src_range, accumulate)
