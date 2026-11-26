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
import hashlib
import os
import signal
import time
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
    dealt_order,
    permute_tables,
    restrict_tables,
    slurm_world,
)
from cosmo_gpu.interaction import MSchemeInteraction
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


class NcclComm:
    """Ring shift and all-reduce over NCCL; the shift runs on its own stream."""

    def __init__(self, rank: int, size: int, uid: bytes) -> None:
        self.rank, self.size = rank, size
        self.comm = nccl.NcclCommunicator(size, uid, rank)
        # highest priority: NCCL moves data with its own kernels, which otherwise wait for the
        # matvec kernel to leave the SMs, serializing the exchange (seen over InfiniBand)
        # (CUDA clamps an out-of-range priority to the highest one the device supports)
        self.stream = cp.cuda.Stream(non_blocking=True, priority=-1000)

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
    rank, size = slurm_world()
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
) -> tuple[DistributedOperator, CudaOperator]:
    """Upload this rank's share of ``tables_full`` and wrap it in the ring operator."""
    d0, d1 = dst.blocks(comm.rank)
    op = CudaOperator(
        restrict_tables(tables_full, d0, d1), dst_blocks=(d0, d1), src_bounds=src.bounds
    )
    return DistributedOperator(op, comm, src, dst, xp=cp, n_buffers=RING_BUFFERS), op


def _spins(
    basis: MBasis, vecs: DeviceArray, comm: NcclComm, layout: Layout, block: int
) -> tuple[NDArray[np.float64], int]:
    """J of sharded eigenvectors from ``<J^2> = |J+ psi|^2 + M(M+1)``; also J+ table bytes.

    Called after H's tables are freed; J+ is applied a block at a time, so this step needs no
    device memory beyond the solve.
    """
    tj, _ = jplus_tables(basis)
    J, jop = distributed_cuda_operator(tj, comm, layout, cost_layout(tj, comm.size))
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


RING_BUFFERS = 3  # a rank can run one ring step ahead of a slower neighbour (~7% on 4 H200)
WORK_BLOCKS = 6  # matvec output, scratch, the warm-start block, orthonormalization temporaries


def _check_memory(ncv: int, block: int, layout: Layout, comm: NcclComm) -> None:
    """Raise on every rank if the Lanczos basis and working blocks do not fit on the GPUs.

    Counts, after the tables are uploaded, the basis shard (``ncv`` rows), the working blocks
    and the ring's receive buffers, plus a margin of 4 GB and 4% of the device; there is no
    host-memory fallback. The message gives the GPU count that would fit.
    """
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.runtime.memGetInfo()
    avail = free + pool.total_bytes() - pool.used_bytes()
    row = 8.0 * layout.width(comm.rank)
    max_row = 8.0 * max(layout.width(r) for r in range(layout.size))
    vectors = (ncv + WORK_BLOCKS * block) * row + RING_BUFFERS * block * max_row
    room = avail - 4e9 - 0.04 * total
    table = np.zeros((comm.size, 2))
    table[comm.rank] = (vectors, room)
    table = comm.allreduce(table)
    short = table[:, 0] > table[:, 1]
    if np.any(short):
        worst = int(np.argmax(table[:, 0] / np.maximum(table[:, 1], 1.0)))
        need = int(np.ceil(comm.size * table[worst, 0] / max(table[worst, 1], 1.0)))
        msg = (
            f"the Lanczos basis ({ncv} vectors) and working blocks need "
            f"{table[worst, 0] / 1e9:.0f} GB on rank {worst}, which has "
            f"{table[worst, 1] / 1e9:.0f} GB to spare: use at least {need} GPUs, or a "
            "smaller --ncv"
        )
        raise RuntimeError(msg)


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
    order: NDArray[np.int64],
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
                    block_order=order,  # distributed.read_vectors restores the built order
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


def _plan_basis(nev: int, dim: int, opts: SolverOptions, layout: Layout, comm: NcclComm) -> int:
    """Return the basis size after checking that it fits; rank 0 reports and warns."""
    ncv, kept = planned_basis(nev, opts.block, dim, opts.ncv, opts.n_keep)
    _check_memory(ncv, opts.block, layout, comm)
    warn = cliff_warning(nev, opts.block, dim, ncv, opts.n_keep)
    if comm.rank == 0:
        print(f"# Lanczos basis {ncv} vectors, {kept} kept at restart")
        if warn:
            print(f"# WARNING: {warn}", flush=True)
    return ncv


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

    ``opts`` sets the solver (``SolverOptions``), ``run`` the checkpoints and eigenvector
    output (``RunOptions``). With a checkpoint the solver state is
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
    th = hamiltonian_tables(basis, inter)
    built_offset = basis.block_offset
    order, bounds = dealt_order(th, comm.size)  # every ring step balanced (see dealt_order)
    th = permute_tables(th, order)
    basis = th.dst  # the blocks renumbered rank by rank: vectors live in this order
    layout = Layout(bounds, basis.block_offset)
    window = (  # a resumed run starts from its saved basis instead
        window_start(basis, inter, opts.start_hw, opts.block, True, opts.start_rejections)
        if opts.warm_start and not gens
        else None
    )
    H, hop = distributed_cuda_operator(th, comm, layout, layout)
    del th
    h_table_bytes = hop.device_bytes
    cp.cuda.Device().synchronize()
    comm.barrier()
    t["build_tables"] = time.perf_counter() - t0

    backend = DistributedBackend(CupyBackend(), comm, layout, built_offset, order)
    ncv = _plan_basis(nev, basis.dim, opts, layout, comm)
    meta: dict[str, object] = {
        "dim": basis.dim,
        "ranks": comm.size,
        "block": opts.block,
        "nev": nev,
        "ncv": ncv,
        "fingerprint": fp,
        "bounds": [int(x) for x in layout.bounds],  # the shard layout of the saved vectors
        "order": hashlib.sha1(order.tobytes()).hexdigest()[:12],  # and their block order
    }
    saver, state = checkpointing(run, comm, fp, meta, gens, layout.width(comm.rank))
    del hop
    t0 = time.perf_counter()
    res = block_lanczos(
        H.matvec,
        basis.dim,
        nev,
        backend,
        block=opts.block,
        ncv=ncv,
        tol=opts.tol,
        max_restarts=opts.max_restarts,
        n_keep=opts.n_keep,
        criterion=opts.criterion,
        checkpoint=saver,
        resume=state,
        history=ProgressLog(opts.tol, comm.rank == 0),
        start=_start_shard(window, layout, comm.rank, opts.block),
    )
    cp.cuda.Device().synchronize()
    t["solve"] = time.perf_counter() - t0
    peak_solve = cp.get_default_memory_pool().total_bytes()

    t0 = time.perf_counter()
    del H  # free the device tables before J+ is uploaded
    cp.get_default_memory_pool().free_all_blocks()
    spins, jplus_bytes = _spins(basis, res.eigenvectors, comm, layout, opts.block)
    t["spins"] = time.perf_counter() - t0
    if run.vectors is not None:
        _write_vectors(
            run.vectors,
            res.eigenvectors,
            layout,
            comm,
            res.eigenvalues,
            spins,
            res.converged,
            order,
        )
    pool = cp.get_default_memory_pool()
    info = {
        "ranks": float(comm.size),
        "local_dim": float(layout.width(comm.rank)),
        "device_table_mb": h_table_bytes / 1e6,
        "jplus_table_mb": jplus_bytes / 1e6,
        "peak_device_gb": max(peak_solve, pool.total_bytes()) / 1e9,
        "matvec_calls": float(res.n_matvec // opts.block),
        "ncv": float(ncv),
    }
    return DistributedResult(
        res.eigenvalues, spins, res.residuals, res.converged, res.n_matvec, t, info
    )
