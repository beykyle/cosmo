"""Ranks as threads in one process: the ``Comm`` used to test the distributed code without GPUs."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array
from cosmo_gpu.distributed import LocalOperator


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
