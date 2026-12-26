"""Distributed operator and vector backend: one rank per GPU, vectors split by block.

Rank ``r`` owns a range of destination blocks and the matching slice of every vector, a
*shard* of shape ``(nvec, D_r)``. A multi-GPU run deals the blocks to ranks by cost and renumbers
them rank by rank (``dealt_order``, ``permute_tables``), so every rank's range is contiguous in
the renumbered basis; ``cost_layout`` (contiguous ranges of the built order) is the simple case.
The operator tables are replicated except the task list, which each rank keeps only for its
own destination blocks (``restrict_tables``).

A matvec is a ring pass: every rank applies its tables to the shard it holds, forwards that
shard to rank ``r + 1`` and receives the next from ``r - 1``, so after ``n`` steps each rank has
seen all of ``x`` once and holds one received chunk at a time. The forward of chunk ``s + 1``
is issued before the kernel on chunk ``s``, so a communicator with its own stream (NCCL)
overlaps the exchange with the kernel. The order of the ring is fixed, so runs are bitwise
reproducible for a given rank count.

Everything here works on NumPy or CuPy arrays through the communicator and the local operator;
``distributed_cuda`` provides the NCCL communicator; the tests run ranks as threads of one
process (``tests/threadcomm.py``).
"""

from __future__ import annotations

import heapq
import json
import os
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, VectorBackend
from cosmo_gpu.operator_tables import OperatorTables, block_costs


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

    def shift_start(self, send: Array, recv: Array, after: object) -> object:
        """Start sending ``send`` to rank ``rank + 1`` and receiving ``recv`` from ``rank - 1``.

        Both must be C-contiguous. The transfer starts once the work marked by ``after`` (from
        ``mark``) is done, so ``recv`` is not overwritten while a kernel still reads it.
        ``recv`` must not be read before ``shift_wait`` on the returned handle; ``send`` may be
        read (not written) meanwhile.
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


T = TypeVar("T")

RING_BUFFERS = 3  # a rank can run one ring step ahead of a slower neighbour (~7% on 4 H200)


def gather_rows(comm: Comm, row: NDArray[np.float64]) -> NDArray[np.float64]:
    """Every rank's ``row`` (the same length on all ranks) as rows of a table, on every rank.

    One allreduce of a zero table in which each rank fills its own row.
    """
    row = np.asarray(row, dtype=np.float64).ravel()
    table = np.zeros((comm.size, len(row)))
    table[comm.rank] = row
    return comm.allreduce(table)


def failed_ranks(comm: Comm, error: BaseException | None) -> list[int]:
    """Return the ranks whose ``error`` is not None (a collective: every rank must call it)."""
    flags = gather_rows(comm, np.array([0.0 if error is None else 1.0]))
    return [r for r in range(comm.size) if flags[r, 0]]


ERROR_BYTES = 1000  # of the first failed rank's message, sent to every rank


def _first_error(comm: Comm, first: int, error: BaseException | None) -> str:
    """Rank ``first``'s ``error`` as text on every rank (one collective; at most ERROR_BYTES)."""
    row = np.zeros(ERROR_BYTES)
    if comm.rank == first and error is not None:
        data = f"{type(error).__name__}: {error}".encode()[:ERROR_BYTES]
        row[: len(data)] = np.frombuffer(data, np.uint8)
    text = gather_rows(comm, row)[first]
    return bytes(text[text > 0].astype(np.uint8)).decode(errors="replace")


def all_ok(comm: Comm, error: BaseException | None, what: str) -> None:
    """Raise on every rank if any rank failed (no rank is left waiting in a collective).

    ``error`` is this rank's failure (None if it succeeded). Every rank raises the same
    message: the failed ranks and the first one's error.
    """
    bad = failed_ranks(comm, error)
    if bad:
        msg = f"{what} failed on rank(s) {bad}: rank {bad[0]}: {_first_error(comm, bad[0], error)}"
        raise RuntimeError(msg) from error


def guarded(comm: Comm, what: str, step: Callable[[], T]) -> T:
    """Run ``step`` on this rank; if it raises on any rank, raise on every rank (``all_ok``).

    For work that can fail on one rank only (a host build out of memory, a device upload, a
    file operation) before the next collective: without it, the failed rank leaves and the
    others wait in that collective forever. It covers only failures before any collective in
    ``step``: once ``step`` itself runs collectives (a Lanczos run), a rank that raises midway
    leaves the others waiting in one of them, so decisions inside such a step must be taken
    from collective data (``DistributedBackend.free_bytes``, allreduced norms) to fail on
    every rank at once.
    """
    try:
        out = step()
    except Exception as e:
        all_ok(comm, e, what)
        raise  # not reached: all_ok raised
    all_ok(comm, None, what)
    return out


def slurm_world() -> tuple[int, int]:
    """``(rank, size)`` of this process within an ``srun`` step; ``(0, 1)`` otherwise.

    The size comes from ``SLURM_STEP_NUM_TASKS``, which only an ``srun`` step sets: a batch
    script's own process sees ``SLURM_NTASKS`` of the whole allocation but is a single task,
    and must not wait for ranks that were never started.
    """
    size = int(os.environ.get("SLURM_STEP_NUM_TASKS", "1"))
    rank = int(os.environ.get("SLURM_PROCID", "0")) if size > 1 else 0
    return rank, size


def tasks_per_node(env: Mapping[str, str] | None = None) -> int:
    """Tasks of this job step on this node, from Slurm's environment (1 outside Slurm).

    ``SLURM_NTASKS_PER_NODE`` is set only with ``--ntasks-per-node``; otherwise the count comes
    from ``SLURM_STEP_TASKS_PER_NODE`` or ``SLURM_TASKS_PER_NODE``, which Slurm always sets, in
    its compressed form (``"4"``, ``"2(x3)"``, ``"4(x2),3"``), at this node's index
    ``SLURM_NODEID``.
    """
    env = os.environ if env is None else env
    if "SLURM_NTASKS_PER_NODE" in env:
        return int(env["SLURM_NTASKS_PER_NODE"].split("(")[0])
    spec = env.get("SLURM_STEP_TASKS_PER_NODE") or env.get("SLURM_TASKS_PER_NODE")
    if not spec:
        return 1
    counts: list[int] = []
    for part in spec.split(","):
        n, _, rep = part.partition("(x")
        counts += [int(n)] * (int(rep.rstrip(")")) if rep else 1)
    node = int(env.get("SLURM_NODEID", "0"))
    return counts[node] if node < len(counts) else max(counts)


def select_device(n_dev: int, env: Mapping[str, str] | None = None) -> int:
    """Return the GPU of this task among the ``n_dev`` it sees, or raise if it has none.

    One visible GPU is the task's own (``--gpus-per-task=1``); with all of a node's GPUs
    visible, local task ``SLURM_LOCALID`` takes GPU ``SLURM_LOCALID``. More tasks on a node
    than GPUs raise on every task of that node (they all see the same counts), before any of
    them waits for the others in NCCL's setup.
    """
    env = os.environ if env is None else env
    local = int(env.get("SLURM_LOCALID", "0"))
    per_node = tasks_per_node(env)
    if n_dev == 1:
        return 0
    if local >= n_dev or per_node > n_dev:
        msg = (
            f"rank {env.get('SLURM_PROCID', '0')}: {max(per_node, local + 1)} tasks on this "
            f"node (this is local task {local}) but {n_dev} visible GPUs "
            f"(CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}): run one task per GPU, "
            f"e.g. srun --ntasks-per-node={n_dev}"
        )
        raise RuntimeError(msg)
    return local


def restrict_tables(t: OperatorTables, d0: int, d1: int) -> OperatorTables:
    """``t`` with the task list kept only for destination blocks ``[d0, d1)``.

    ``task_ptr`` keeps one entry per block (blocks outside the range get no tasks), so block
    numbering and every other table are unchanged and the kernels need no remapping.
    """
    lo, hi = int(t.task_ptr[d0]), int(t.task_ptr[d1])
    ptr = np.clip(t.task_ptr - lo, 0, hi - lo).astype(np.int64)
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

    ``checkpoint``: directory of the solver checkpoints, saved at the first restart after every
    ``checkpoint_every`` seconds; ``resume``: continue from the newest one. ``vectors``:
    directory for the eigenvector shards.
    """

    checkpoint: Path | None = None
    resume: bool = False
    checkpoint_every: float = 3600.0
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

    @property
    def max_width(self) -> int:
        """Basis states of the widest rank."""
        return max(self.width(r) for r in range(self.size))


def partition_blocks(cost: NDArray[np.float64], n_ranks: int) -> NDArray[np.int64]:
    """Split blocks into contiguous ranges of about equal cost.

    Rank ``r`` owns blocks ``[bounds[r], bounds[r+1])``.
    """
    cum = np.concatenate([[0.0], np.cumsum(cost)])
    targets = cum[-1] * np.arange(1, n_ranks) / n_ranks
    cuts = np.searchsorted(cum, targets, side="left")
    return np.concatenate([[0], cuts, [len(cost)]]).astype(np.int64)


def cost_layout(t: OperatorTables, n_ranks: int) -> Layout:
    """Split ``t``'s destination blocks into ``n_ranks`` contiguous ranges of equal cost."""
    return Layout(partition_blocks(block_costs(t), n_ranks), t.dst.block_offset)


def deal_blocks(cost: NDArray[np.float64], n_ranks: int) -> NDArray[np.int64]:
    """Owner rank of each block: heaviest first to the least loaded rank (LPT; see dealt_order)."""
    owner = np.empty(len(cost), np.int64)
    heap = [(0.0, r) for r in range(n_ranks)]  # (load, rank): ties go to the lower rank
    for b in np.argsort(-cost, kind="stable"):
        load, r = heapq.heappop(heap)
        owner[b] = r
        heapq.heappush(heap, (load + float(cost[b]), r))
    return owner


def idle_ranks(cost: NDArray[np.float64], n_ranks: int) -> int:
    """Ranks left without work when ``n_ranks`` share blocks of ``cost`` (one block per rank).

    A block is the smallest unit dealt to a rank, so ranks beyond the number of blocks with
    work would hold no work (or no blocks at all).
    """
    return max(0, n_ranks - int(np.count_nonzero(cost)))


def check_rank_count(cost: NDArray[np.float64], n_ranks: int) -> None:
    """Raise if ``n_ranks`` exceeds the number of blocks with work (see ``idle_ranks``).

    Every rank computes the same ``cost``, so every rank raises the same error.
    """
    if idle_ranks(cost, n_ranks):
        n_work = int(np.count_nonzero(cost))
        msg = (
            f"{n_ranks} GPUs for {n_work} blocks with work: {n_ranks - n_work} GPU(s) would "
            f"sit idle; use at most {n_work} GPUs (see `cosmo-gpu plan`)"
        )
        raise ValueError(msg)


def dealt_order(t: OperatorTables, n_ranks: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Deal blocks to ranks by cost; return the block order (rank by rank) and the bounds.

    Contiguous ranges of equal cost leave each ring step unbalanced: a rank's own chunk is
    40-77% of its work, and the edge ranks are much more local than the middle ones, so every
    step waits for the slowest rank (8 ranks: the matvec 23-30% over its kernels). Dealing
    the blocks heaviest first to the least loaded rank (LPT) mixes every rank's blocks, so
    each rank's cost on every source chunk is about equal too. Renumbering the blocks rank by
    rank (``MBasis.permuted``, ``permute_tables``) keeps every rank's share contiguous; within
    a rank the original order is kept.
    """
    return deal_order(block_costs(t), n_ranks)


def deal_order(
    cost: NDArray[np.float64], n_ranks: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """``dealt_order`` from the block costs (``TableCounts.block_cost``): no tables needed."""
    owner = deal_blocks(cost, n_ranks)
    order = np.argsort(owner, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=n_ranks))])
    return order.astype(np.int64), bounds.astype(np.int64)


def own_blocks(order: NDArray[np.int64], bounds: NDArray[np.int64], rank: int) -> NDArray[np.int64]:
    """Return the blocks (numbered as built) ``rank`` owns after ``order`` (``own=``)."""
    return np.sort(order[bounds[rank] : bounds[rank + 1]])


def permute_tables(t: OperatorTables, order: NDArray[np.int64]) -> OperatorTables:
    """Tables of a square operator on ``t.dst.permuted(order)``: tasks follow their blocks."""
    if t.dst is not t.src:
        msg = "permute_tables needs an operator from a basis to itself"
        raise ValueError(msg)
    basis = t.dst.permuted(order)
    counts = np.diff(t.task_ptr)[order]
    ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    take = np.repeat(t.task_ptr[order] - ptr[:-1], counts) + np.arange(int(ptr[-1]))
    new_id = np.empty_like(order)
    new_id[order] = np.arange(len(order))
    return replace(
        t,
        dst=basis,
        src=basis,
        task_ptr=ptr,
        task_src_block=new_id[t.task_src_block[take]].astype(np.int32),
        task_pjump=t.task_pjump[take],
        task_njump=t.task_njump[take],
        task_coupling=t.task_coupling[take],
        task_kind=t.task_kind[take],
    )


def vector_paths(directory: Path, rank: int) -> tuple[Path, Path]:
    """Return the eigenvector shard of ``rank`` in ``directory`` and its metadata file."""
    return directory / f"vectors_rank{rank}.npy", directory / f"vectors_rank{rank}.json"


def _built_block_offset(layout: Mapping[str, NDArray[Any]]) -> NDArray[np.int64]:
    """Return the ``block_offset`` of the basis as built, from a run's ``layout.npz``."""
    offset = np.asarray(layout["block_offset"], dtype=np.int64)
    sizes = np.empty(len(offset) - 1, np.int64)
    sizes[layout["block_order"]] = np.diff(offset)
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)


def read_vectors(
    directory: Path, block_offset: NDArray[np.int64] | None = None
) -> NDArray[np.float64]:
    """Read the eigenvectors that a multi-GPU ``levels --vectors DIR`` run wrote.

    Each rank of the run wrote its columns of every eigenvector to ``vectors_rank<r>.npy``,
    with ``vectors_rank<r>.json`` holding the run id and the shard's shape; once every rank
    had succeeded, rank 0 wrote ``layout.npz``: the shard layout and block order, the run id,
    and the run's ``energies``, ``spins`` and ``converged``. Every shard is checked against
    ``layout.npz`` before it is used, so shards left over from another run into the same
    directory (say, a rerun in which a rank failed to write) are refused, not mixed in.

    Parameters
    ----------
    directory : Path
        The ``--vectors`` directory of the run.
    block_offset : numpy.ndarray, optional
        ``block_offset`` of the basis as built (``basis.build_basis``), checked against the
        run's. By default it is taken from ``layout.npz``.

    Returns
    -------
    numpy.ndarray
        The eigenvectors as rows, shape ``(nev, D)``, lowest energy first, in the basis order
        of ``build_basis`` (the run's renumbering of the blocks undone).

    Raises
    ------
    ValueError
        If a shard's run id or shape does not match ``layout.npz``, a shard has no metadata,
        or ``block_offset`` is not that of the run's basis.
    FileNotFoundError
        If ``layout.npz`` or a shard is missing (``layout.npz`` is written last, so a run
        that failed to write its vectors leaves no new one).
    """
    with np.load(directory / "layout.npz") as npz:
        lay = dict(npz)
    bounds, offset, order = lay["bounds"], lay["block_offset"], lay["block_order"]
    built = _built_block_offset(lay)
    if block_offset is not None and not np.array_equal(block_offset, built):
        msg = f"block_offset is not that of the basis the vectors in {directory} belong to"
        raise ValueError(msg)
    run_id = str(lay["run_id"]) if "run_id" in lay else None
    if run_id is None:
        warnings.warn(
            f"{directory}/layout.npz has no run id (written by an older version): the shards "
            "cannot be checked to belong to one run",
            stacklevel=2,
        )
    layout = Layout(bounds, offset)
    nvec = len(lay["energies"])
    shards = []
    for r in range(layout.size):
        path, meta_path = vector_paths(directory, r)
        if run_id is not None:
            if not meta_path.exists():
                msg = f"{meta_path.name} is missing: rank {r}'s shard cannot be checked"
                raise ValueError(msg)
            meta = json.loads(meta_path.read_text())
            if meta.get("run_id") != run_id:
                msg = (
                    f"{path.name} belongs to run {meta.get('run_id')}, layout.npz to run "
                    f"{run_id}: the shards in {directory} come from different runs"
                )
                raise ValueError(msg)
        shard = np.load(path, mmap_mode="r")
        want = (nvec, layout.width(r))
        if shard.shape != want or (run_id is not None and list(shard.shape) != meta["shape"]):
            msg = f"{path.name} has shape {shard.shape}, layout.npz expects {want}"
            raise ValueError(msg)
        shards.append(np.asarray(shard))
    permuted = np.concatenate(shards, axis=1)
    sizes = np.diff(built)[order]
    idx = np.repeat(built[order] - offset[:-1], sizes) + np.arange(int(offset[-1]))
    out = np.empty_like(permuted)
    out[:, idx] = permuted
    return out


class DistributedOperator:
    """``Y_r = (O X)_r`` on shards, by a ring pass of source chunks.

    ``op`` holds the tables of this rank's destination blocks (``restrict_tables``) and accepts
    a destination shard as ``y``. ``dst`` and ``src`` are the layouts of the two bases (the same
    object for H).
    """

    def __init__(
        self,
        op: LocalOperator,
        comm: Comm,
        dst: Layout,
        src: Layout,
        xp: ModuleType = np,
        n_buffers: int = RING_BUFFERS,
    ) -> None:
        if src.size != comm.size or dst.size != comm.size:
            msg = f"layouts have {src.size}/{dst.size} ranks, communicator {comm.size}"
            raise ValueError(msg)
        if n_buffers < 2:
            msg = "the ring needs at least two receive buffers"
            raise ValueError(msg)
        self.op, self.comm, self.src, self.dst, self.xp = op, comm, src, dst, xp
        self.n_buffers = n_buffers
        self._bufs: list[Array] = [xp.empty(0) for _ in range(n_buffers)]

    @property
    def local_dim(self) -> int:
        """Destination states owned by this rank."""
        return self.dst.width(self.comm.rank)

    def _buffer(self, i: int, nvec: int, width: int) -> Array:
        """Receive buffer ``i`` (``n_buffers`` of them, reused) viewed as ``(nvec, width)``."""
        need = nvec * self.src.max_width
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

    def __init__(
        self,
        local: VectorBackend,
        comm: Comm,
        layout: Layout,
        built_offset: NDArray[np.int64] | None = None,
        order: NDArray[np.int64] | None = None,
    ) -> None:
        """Shards of ``layout`` on this rank.

        With ``built_offset`` and ``order`` (blocks renumbered by ``dealt_order``) random
        blocks are the same vectors of the basis as built, for any rank count.
        """
        self.local, self.comm, self.layout = local, comm, layout
        self.start = layout.start(comm.rank)
        self.width = layout.width(comm.rank)
        if order is None or built_offset is None:
            self.segments = [(self.start, self.width)]
        else:  # this rank's blocks, at their positions in the built basis
            b0, b1 = layout.blocks(comm.rank)
            blocks = order[b0:b1]
            self.segments = [
                (int(built_offset[o]), int(built_offset[o + 1] - built_offset[o])) for o in blocks
            ]

    def _check(self, dim: int) -> None:
        if dim != self.layout.dim:
            msg = f"distributed backend expects the global dimension {self.layout.dim}, got {dim}"
            raise ValueError(msg)

    def zeros(self, nvec: int, dim: int) -> Array:
        """Zero shard of a ``(nvec, dim)`` block."""
        self._check(dim)
        return self.local.zeros(nvec, self.width)

    def random(self, nvec: int, dim: int, seed: int) -> Array:
        """Return this rank's slice of a seeded random block (see ``global_random``).

        Drawn at the built-basis positions of this rank's blocks, so the start vectors do not
        depend on the rank count even when the blocks are renumbered.
        """
        self._check(dim)
        parts = [global_random(nvec, dim, a, n, seed) for a, n in self.segments]
        if len(parts) == 1:
            shard = parts[0]
        else:  # a rank that owns no blocks has no segments: an empty (nvec, 0) shard
            shard = np.concatenate([np.empty((nvec, 0)), *parts], axis=1)
        return self.local.from_host(shard)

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

    def free_bytes(self) -> int:
        """Free memory of the fullest rank's local backend: the minimum over ranks.

        A collective (every rank must call it): a decision taken from it (the memory check
        of a reorthogonalized strength or density run) is then the same on every rank, so
        no rank raises while the others wait in the next collective.
        """
        return int(gather_rows(self.comm, np.array([float(self.local.free_bytes())])).min())
