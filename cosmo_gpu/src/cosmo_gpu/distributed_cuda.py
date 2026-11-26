"""Multi-GPU solve: one process per GPU, NCCL for the ring exchange and the reductions.

Launch one task per GPU under Slurm (``srun --ntasks-per-node=<GPUs> --gpus-per-task=1``, or
with all GPUs visible to each task, which then picks ``SLURM_LOCALID``). Rank and size come
from ``SLURM_PROCID`` and ``SLURM_STEP_NUM_TASKS``. Rank 0 writes the NCCL id to a file in the
submission directory and the others read it, so no MPI library is needed; NCCL itself uses
NVLink within a node and InfiniBand across nodes.

Each rank builds the operator tables on the host, keeps the task list of its own destination
blocks (``distributed.restrict_tables``), uploads them and runs the same block Lanczos as the
single-GPU path on its vector shards (``DistributedBackend``).
"""

from __future__ import annotations

import faulthandler
import os
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cupy as cp
import numpy as np
from cupy.cuda import nccl
from numpy.typing import NDArray

from cosmo_gpu.backend_cupy import CupyBackend, DeviceArray
from cosmo_gpu.basis import MBasis
from cosmo_gpu.checkpoint import checkpointing, common_generations, run_fingerprint, write_rows
from cosmo_gpu.distributed import (
    DistributedBackend,
    DistributedOperator,
    Layout,
    RunOptions,
    cost_layout,
    restrict_tables,
    slurm_world,
)
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.krylov_basis import SplitBasis
from cosmo_gpu.lanczos import (
    SolverOptions,
    block_lanczos,
    cliff_warning,
    planned_basis,
)
from cosmo_gpu.onthefly_cuda import CudaOperator
from cosmo_gpu.operator_tables import OperatorTables, hamiltonian_tables, jplus_tables
from cosmo_gpu.progress import ProgressLog
from cosmo_gpu.reference_csr import j_from_jsq
from cosmo_gpu.start_vectors import embed_rows, window_start

HANG_SECONDS = 900  # no solver progress for this long: dump every thread's stack


def world() -> tuple[int, int]:
    """``(rank, size)`` of this process within an ``srun`` step (see ``slurm_world``)."""
    return slurm_world()


class NcclComm:
    """Ring shift and all-reduce over NCCL; the shift runs on its own stream."""

    def __init__(self, rank: int, size: int, uid: bytes) -> None:
        self.rank, self.size = rank, size
        self.comm = nccl.NcclCommunicator(size, uid, rank)
        # highest priority: NCCL moves data with its own kernels, which otherwise wait for the
        # matvec kernel to leave the SMs, serializing the exchange (seen over InfiniBand)
        # (CUDA clamps an out-of-range priority to the highest one the device supports)
        self.stream = cp.cuda.Stream(non_blocking=True, priority=-1000)
        self.shift_seconds = 0.0

    def allreduce(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum of a small host array over ranks (through the device)."""
        d = cp.asarray(np.ascontiguousarray(a, dtype=np.float64))
        out = cp.empty_like(d)
        stream = cp.cuda.get_current_stream()
        self.comm.allReduce(
            d.data.ptr, out.data.ptr, d.size, nccl.NCCL_FLOAT64, nccl.NCCL_SUM, stream.ptr
        )
        return np.asarray(cp.asnumpy(out), dtype=np.float64)

    def mark(self) -> object:
        """Record an event after the work queued so far on the compute stream."""
        ev = cp.cuda.Event(disable_timing=True)
        ev.record()
        return ev

    def shift_start(self, send: DeviceArray, recv: DeviceArray, after: object = None) -> object:
        """Send to ``rank + 1`` and receive from ``rank - 1`` on the communication stream.

        The stream first waits for ``after`` (default: all work queued so far on the compute
        stream), so ``recv`` is not overwritten while an earlier kernel still reads it.
        """
        ready = after if after is not None else self.mark()
        assert isinstance(ready, cp.cuda.Event)
        self.stream.wait_event(ready)
        nxt, prv = (self.rank + 1) % self.size, (self.rank - 1) % self.size
        nccl.groupStart()
        self.comm.send(send.data.ptr, send.size, nccl.NCCL_FLOAT64, nxt, self.stream.ptr)
        self.comm.recv(recv.data.ptr, recv.size, nccl.NCCL_FLOAT64, prv, self.stream.ptr)
        nccl.groupEnd()
        done = cp.cuda.Event(disable_timing=True)
        done.record(self.stream)
        return done

    def shift_wait(self, handle: object) -> None:
        """Make the compute stream wait for the received chunk."""
        assert isinstance(handle, cp.cuda.Event)
        cp.cuda.get_current_stream().wait_event(handle)

    def barrier(self) -> None:
        """Synchronize all ranks."""
        self.allreduce(np.zeros(1))


def init_nccl(id_dir: Path | None = None) -> NcclComm:
    """Select this rank's GPU and create the communicator (NCCL id shared through a file)."""
    rank, size = world()
    n_dev = cp.cuda.runtime.getDeviceCount()
    local = int(os.environ.get("SLURM_LOCALID", "0"))
    per_node = int(os.environ.get("SLURM_NTASKS_PER_NODE", "1").split("(")[0])
    if n_dev == 1:
        dev = 0  # one GPU bound to this task
    elif n_dev >= per_node:
        dev = local  # all of the node's GPUs visible: one per local task
    else:
        msg = (
            f"rank {rank}: {n_dev} visible GPUs for {per_node} tasks per node "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})"
        )
        raise RuntimeError(msg)
    cp.cuda.Device(dev).use()
    bus = cp.cuda.runtime.deviceGetPCIBusId(dev)
    print(
        f"rank {rank}/{size} local {local} device {dev} of {n_dev} bus {bus} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )
    job = os.environ.get("SLURM_JOB_ID", "local")
    step = os.environ.get("SLURM_STEP_ID", "0")
    attempt = os.environ.get("SLURM_RESTART_COUNT", "0")  # a requeued job reuses its id
    base = id_dir or Path(os.environ.get("SLURM_SUBMIT_DIR", "."))
    path = base / f".nccl-id-{job}.{step}.{attempt}"
    if rank == 0:
        tmp = path.with_name(path.name + ".tmp")  # per step: concurrent steps do not collide
        tmp.write_text(bytes(nccl.get_unique_id()).hex())
        tmp.rename(path)
    else:
        t0 = time.monotonic()
        while not path.exists():
            if time.monotonic() - t0 > 300:
                msg = f"rank {rank}: no NCCL id at {path} after 300 s"
                raise TimeoutError(msg)
            time.sleep(0.05)
    uid = bytes.fromhex(path.read_text())
    comm = NcclComm(rank, size, uid)
    comm.barrier()
    if rank == 0:
        path.unlink(missing_ok=True)
    return comm


@dataclass
class DistributedResult:
    """Energies, J and diagnostics of a multi-GPU solve (identical on every rank)."""

    energies: NDArray[np.float64]
    spins: NDArray[np.float64]
    residuals: NDArray[np.float64]
    converged: bool
    n_matvec: int
    timings: dict[str, float]
    info: dict[str, float] = field(default_factory=dict)


def distributed_cuda_operator(
    tables_full: OperatorTables,
    comm: NcclComm,
    src: Layout,
    dst: Layout,
    n_buffers: int | None = None,
) -> tuple[DistributedOperator, CudaOperator]:
    """Upload this rank's share of ``tables_full`` and wrap it in the ring operator.

    ``n_buffers`` receive buffers of ``nvec`` vector shards each (default
    ``$COSMO_GPU_RING_BUFFERS`` or 3): 3 lets a rank run a step ahead of a slow neighbour
    (about 7% faster on 4 H200), 2 saves one block of device memory for the Lanczos basis.
    """
    d0, d1 = dst.blocks(comm.rank)
    op = CudaOperator(
        restrict_tables(tables_full, d0, d1), dst_blocks=(d0, d1), src_bounds=src.bounds
    )
    if n_buffers is None:
        n_buffers = int(os.environ.get("COSMO_GPU_RING_BUFFERS", "3"))
    return DistributedOperator(op, comm, src, dst, xp=cp, n_buffers=n_buffers), op


def _spins(
    basis: MBasis, vecs: DeviceArray, comm: NcclComm, layout: Layout, block: int, n_buffers: int = 3
) -> tuple[NDArray[np.float64], int]:
    """J of sharded eigenvectors from ``<J^2> = |J+ psi|^2 + M(M+1)``; also J+ table bytes.

    Called after H's tables are freed; J+ is applied a block at a time, so this step needs no
    device memory beyond the solve.
    """
    tj, _ = jplus_tables(basis)
    J, jop = distributed_cuda_operator(tj, comm, layout, cost_layout(tj, comm.size), n_buffers)
    del tj
    sq = np.zeros((2, vecs.shape[0]))
    for a in range(0, vecs.shape[0], block):
        v = cp.ascontiguousarray(vecs[a : a + block])
        jp = J.matvec(v)
        sq[0, a : a + block] = cp.asnumpy(cp.einsum("ij,ij->i", jp, jp))
        sq[1, a : a + block] = cp.asnumpy(cp.einsum("ij,ij->i", v, v))
    sums = comm.allreduce(sq)
    M = basis.m2 / 2.0
    return j_from_jsq(sums[0] / sums[1] + M * (M + 1)), jop.device_bytes


def _host_rows(
    spec: int | str | None,
    ncv: int,
    kept: int,
    block: int,
    layout: Layout,
    n_buffers: int,
    comm: NcclComm,
) -> int:
    """Lanczos basis rows to keep in host memory (the same on every rank).

    "auto" counts the device memory left after the tables: the basis rows that fit next to
    the working blocks (the matvec output, scratch, the device copy of a host block, the
    host-row correction, two blocks of orthonormalization temporaries, the ring buffers) and
    a margin of 4 GB plus 4% stay on the device, the rest go to the host. Host
    rows are capped at the Ritz vectors kept at a planned restart, so after a restart the
    block being multiplied normally sits on the device (``SplitBasis.get`` copies it over
    when it does not, as in the first cycle).
    """
    if spec is None:
        spec = os.environ.get("COSMO_GPU_HOST_BASIS", "0")
    if spec != "auto":
        n = int(spec)
    else:
        pool = cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()
        avail = free + pool.total_bytes() - pool.used_bytes()
        row = 8 * layout.width(comm.rank)
        max_row = 8 * max(layout.width(r) for r in range(layout.size))
        work = 6 * block * row + n_buffers * block * max_row
        spare = avail - work - 4e9 - 0.04 * total
        fit = ncv if row == 0 else int(spare // row)  # a rank without blocks holds no rows
        need = np.zeros(comm.size)
        need[comm.rank] = max(0, ncv - fit)
        n = int(comm.allreduce(need).max())
    if n > kept:
        msg = (
            f"the Lanczos basis needs {n} host rows but at most {kept} (the Ritz vectors kept "
            "at a restart) can live on the host: use more GPUs or a smaller --ncv"
        )
        raise RuntimeError(msg)
    return max(0, n)


def _basis_factory(
    n_host: int, backend: DistributedBackend, comm: NcclComm, layout: Layout
) -> Callable[[int], SplitBasis] | None:
    """Return a ``SplitBasis`` factory with ``n_host`` rows on the host, or None (all device)."""
    if n_host <= 0:
        return None
    width = layout.width(comm.rank)

    def make(nrows: int) -> SplitBasis:
        return SplitBasis(nrows, width, n_host, backend.local, comm.allreduce)

    return make


def _start_shard(
    window: tuple[NDArray[np.float64], NDArray[np.int64]] | None,
    layout: Layout,
    rank: int,
    block: int,
) -> DeviceArray | None:
    """Return this rank's shard of the start block embedded from a smaller truncation."""
    if window is None:
        return None
    vecs, pos = window
    shard = np.zeros((block, layout.width(rank)))
    shard[: vecs.shape[0]] = embed_rows(vecs, pos, layout.start(rank), layout.width(rank))
    return cp.asarray(shard)


def _write_vectors(
    directory: Path,
    vectors: DeviceArray,
    layout: Layout,
    comm: NcclComm,
    energies: NDArray[np.float64],
    spins: NDArray[np.float64],
    converged: bool,
) -> None:
    """Write each rank's eigenvector shard and (rank 0) the layout and levels to reassemble them.

    Each file is written under a temporary name and renamed, so a reader never sees a partial
    shard. A failure on any rank (quota, full disk) is reported by rank 0 as a warning on
    every rank's behalf and does not raise: the solve's levels are still returned and printed.
    """
    error: BaseException | None = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        shard = directory / f"vectors_rank{comm.rank}.npy"
        write_rows(shard.with_name(shard.name + ".tmp"), vectors)
        shard.with_name(shard.name + ".tmp").rename(shard)
        if comm.rank == 0:
            tmp = directory / "layout.npz.tmp"
            with tmp.open("wb") as fh:
                np.savez(
                    fh,
                    bounds=layout.bounds,
                    block_offset=layout.block_offset,
                    energies=energies,
                    spins=spins,
                    converged=converged,
                )
            tmp.rename(directory / "layout.npz")
    except Exception as e:  # reported below, never fatal
        error = e
    failed = comm.allreduce(np.array([0.0 if error is None else 1.0]))[0]
    if failed and comm.rank == 0:
        print(
            f"# WARNING: writing the eigenvectors to {directory} failed on {int(failed)} rank(s)"
            + (f": {error}" if error is not None else ""),
            flush=True,
        )


def _plan_basis(
    nev: int,
    dim: int,
    opts: SolverOptions,
    run: RunOptions,
    backend: DistributedBackend,
    layout: Layout,
    n_buffers: int,
) -> tuple[int, int, Callable[[int], SplitBasis] | None]:
    """Return the basis size, its host rows and storage factory; rank 0 reports and warns."""
    comm = backend.comm
    assert isinstance(comm, NcclComm)
    ncv, kept = planned_basis(nev, opts.block, dim, opts.ncv, opts.n_keep)
    n_host = _host_rows(run.host_basis, ncv, kept, opts.block, layout, n_buffers, comm)
    warn = cliff_warning(nev, opts.block, dim, ncv, opts.n_keep)
    if comm.rank == 0:
        print(f"# Lanczos basis {ncv} vectors ({n_host} in host memory), {kept} kept at restart")
        if warn:
            print(f"# WARNING: {warn}", flush=True)
    return ncv, n_host, _basis_factory(n_host, backend, comm, layout)


def _resume_point(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    opts: SolverOptions,
    run: RunOptions,
    comm: NcclComm,
) -> tuple[str, list[int]]:
    """Return this run's checkpoint fingerprint and the generations to resume from, newest first.

    Empty when not resuming, or when no generation of this run is complete on every rank
    (rank 0 then says so: a ``--resume`` that finds nothing starts cold).
    """
    ncv = planned_basis(nev, opts.block, basis.dim, opts.ncv, opts.n_keep)[0]
    fp = run_fingerprint(basis, inter, comm.size, opts.block, nev, ncv)
    if not (run.resume and run.checkpoint):
        return fp, []
    gens = common_generations(run.checkpoint, comm, fp)
    if not gens and comm.rank == 0:
        print(f"# no checkpoint of this run ({fp}) in {run.checkpoint}: cold start", flush=True)
    return fp, gens


def solve_distributed(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    opts: SolverOptions | None = None,
    run: RunOptions | None = None,
    comm: NcclComm | None = None,
) -> DistributedResult:
    """Lowest ``nev`` levels on all ranks of the job, one GPU each.

    ``opts`` sets the solver (``SolverOptions``), ``run`` the checkpoints, host basis, ring
    buffers and eigenvector output (``RunOptions``). With a checkpoint the solver state is
    saved at the first thick restart after every ``run.checkpoint_every`` seconds (rank 0
    decides, so all ranks save the same restart).
    """
    opts = opts or SolverOptions()
    run = run or RunOptions()
    comm = comm or init_nccl()
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `scancel --signal=USR1` dumps stacks
    nev = min(nev, basis.dim)
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    fp, gens = _resume_point(basis, inter, nev, opts, run, comm)
    window = (  # a resumed run starts from its saved basis instead
        window_start(basis, inter, opts.start_hw, opts.block, True, opts.start_rejections)
        if opts.warm_start and not gens
        else None
    )
    th = hamiltonian_tables(basis, inter)
    layout = cost_layout(th, comm.size)
    n_buffers = run.ring_buffers or int(os.environ.get("COSMO_GPU_RING_BUFFERS", "3"))
    H, hop = distributed_cuda_operator(th, comm, layout, layout, n_buffers)
    del th
    h_table_bytes = hop.device_bytes
    cp.cuda.Device().synchronize()
    comm.barrier()
    t["build_tables"] = time.perf_counter() - t0

    backend = DistributedBackend(CupyBackend(), comm, layout)
    ncv, n_host, storage = _plan_basis(nev, basis.dim, opts, run, backend, layout, n_buffers)
    meta: dict[str, object] = {
        "dim": basis.dim,
        "ranks": comm.size,
        "block": opts.block,
        "nev": nev,
        "ncv": ncv,
        "fingerprint": fp,
        "bounds": [int(x) for x in layout.bounds],  # the shard layout of the saved vectors
    }
    saver, state = checkpointing(run, comm, fp, meta, gens, layout.width(comm.rank))
    log = ProgressLog(opts.tol, comm.rank == 0)

    def progress(n_matvec: int, ritz: NDArray[np.float64], resid: NDArray[np.float64]) -> None:
        faulthandler.dump_traceback_later(HANG_SECONDS, repeat=True)  # progress: re-arm
        log(n_matvec, ritz, resid)

    n_calls = [0]
    ops = {"H": H}  # dropped after the solve to free the device tables
    del H, hop

    def matvec(X: DeviceArray) -> DeviceArray:
        n_calls[0] += 1
        return ops["H"].matvec(X)

    t0 = time.perf_counter()
    faulthandler.dump_traceback_later(HANG_SECONDS, repeat=True)  # stacks if no progress
    kw = opts.kwargs() | {"ncv": ncv}
    res = block_lanczos(
        matvec,
        basis.dim,
        nev,
        backend,
        checkpoint=saver,
        resume=state,
        history=progress,
        basis=storage,
        start=_start_shard(window, layout, comm.rank, opts.block),
        **kw,  # type: ignore[arg-type]
    )
    faulthandler.cancel_dump_traceback_later()
    cp.cuda.Device().synchronize()
    t["solve"] = time.perf_counter() - t0
    peak_solve = cp.get_default_memory_pool().total_bytes()

    t0 = time.perf_counter()
    ops.clear()
    cp.get_default_memory_pool().free_all_blocks()
    spins, jplus_bytes = _spins(basis, res.eigenvectors, comm, layout, opts.block, n_buffers)
    t["spins"] = time.perf_counter() - t0
    if run.vectors is not None:
        _write_vectors(
            run.vectors, res.eigenvectors, layout, comm, res.eigenvalues, spins, res.converged
        )
    pool = cp.get_default_memory_pool()
    info = {
        "ranks": float(comm.size),
        "local_dim": float(layout.width(comm.rank)),
        "device_table_mb": h_table_bytes / 1e6,
        "jplus_table_mb": jplus_bytes / 1e6,
        "peak_device_gb": max(peak_solve, pool.total_bytes()) / 1e9,
        "matvec_calls": float(n_calls[0]),
        "ncv": float(ncv),
        "host_rows": float(n_host),
    }
    return DistributedResult(
        res.eigenvalues, spins, res.residuals, res.converged, res.n_matvec, t, info
    )
