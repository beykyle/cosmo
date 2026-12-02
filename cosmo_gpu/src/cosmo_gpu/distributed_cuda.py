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
from dataclasses import replace
from pathlib import Path

import cupy as cp
import numpy as np
from cupy.cuda import nccl
from numpy.typing import NDArray

from cosmo_gpu.angular import j_from_squares
from cosmo_gpu.backend_cuda import CupyBackend, DeviceArray
from cosmo_gpu.basis import MBasis
from cosmo_gpu.center_of_mass import j2_interaction
from cosmo_gpu.checkpoint import (
    checkpointing,
    common_generations,
    run_fingerprint,
    write_vectors,
)
from cosmo_gpu.distributed import (
    DistributedBackend,
    DistributedOperator,
    Layout,
    RunOptions,
    check_rank_count,
    cost_layout,
    dealt_order,
    gather_rows,
    guarded,
    permute_tables,
    restrict_tables,
    select_device,
    slurm_world,
)
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.lanczos import (
    ProgressLog,
    SolverOptions,
    block_lanczos,
    cliff_warning,
    planned_basis,
)
from cosmo_gpu.level_density import Quadrature, basis_j2_range, stochastic_quadrature
from cosmo_gpu.onthefly_cuda import CudaOperator
from cosmo_gpu.operator_tables import (
    OperatorTables,
    block_costs,
    hamiltonian_tables,
    jplus_tables,
)
from cosmo_gpu.plan import (
    MARGIN_BYTES,
    MARGIN_SHARE,
    density_vector_bytes,
    memory_shortfall,
    solve_vector_bytes,
)
from cosmo_gpu.solve import Levels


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

    def shift_start(self, send: DeviceArray, recv: DeviceArray, after: object) -> object:
        """Send to ``rank + 1`` and receive from ``rank - 1`` on the communication stream.

        The stream first waits for ``after`` (from ``mark``), so ``recv`` is not overwritten
        while an earlier kernel still reads it.
        """
        assert isinstance(after, cp.cuda.Event)
        self.stream.wait_event(after)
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
    dev = select_device(n_dev)  # raises if this node has more tasks than GPUs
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


def distributed_cuda_operator(
    tables_full: OperatorTables,
    comm: NcclComm,
    dst: Layout,
    src: Layout,
) -> tuple[DistributedOperator, int]:
    """Upload this rank's share of ``tables_full`` and wrap it in the ring operator.

    Also returns the bytes of the uploaded tables.
    """
    d0, d1 = dst.blocks(comm.rank)
    op = guarded(  # out of device memory on one rank: every rank raises
        comm,
        "uploading the operator tables",
        lambda: CudaOperator(
            restrict_tables(tables_full, d0, d1), dst_blocks=(d0, d1), src_bounds=src.bounds
        ),
    )
    return DistributedOperator(op, comm, dst, src, xp=cp), op.device_bytes


def _spins(
    basis: MBasis, vecs: DeviceArray, comm: NcclComm, layout: Layout, block: int
) -> tuple[NDArray[np.float64], int]:
    """J of sharded eigenvectors from ``<J^2> = |J+ psi|^2 + M(M+1)``; also J+ table bytes.

    Called after H's tables are freed; J+ is applied a block at a time, so this step needs no
    device memory beyond the solve.
    """
    tj = guarded(comm, "building the J+ tables", lambda: jplus_tables(basis))
    J, jplus_bytes = distributed_cuda_operator(tj, comm, dst=cost_layout(tj, comm.size), src=layout)
    del tj
    sq = np.zeros((2, vecs.shape[0]))
    for a in range(0, vecs.shape[0], block):
        v = cp.ascontiguousarray(vecs[a : a + block])
        jp = J.matvec(v)
        sq[0, a : a + block] = cp.asnumpy(cp.einsum("ij,ij->i", jp, jp))
        sq[1, a : a + block] = cp.asnumpy(cp.einsum("ij,ij->i", v, v))
    sums = comm.allreduce(sq)
    return j_from_squares(sums[0], sums[1], basis.m2), jplus_bytes


def _check_memory(ncv: int, block: int, layout: Layout, comm: NcclComm) -> None:
    """Raise on every rank if the Lanczos basis and working blocks do not fit on the GPUs.

    Counts, after the tables are uploaded, the basis shard (``ncv`` rows), the working blocks
    and the ring's receive buffers, plus a margin of 4 GB and 4% of the device; there is no
    host-memory fallback. The message gives the GPU count that would fit
    (``plan.memory_shortfall``).
    """
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.runtime.memGetInfo()
    avail = free + pool.total_bytes() - pool.used_bytes()
    vectors = solve_vector_bytes(layout.width(comm.rank), layout.max_width, ncv, block, True)
    room = avail - MARGIN_BYTES - MARGIN_SHARE * total  # cosmo_gpu.plan fits with the same
    table = gather_rows(comm, np.array([vectors, room]))
    msg = memory_shortfall(table, ncv)  # the same table, so every rank raises
    if msg is not None:
        raise RuntimeError(msg)


def _dealt_tables(
    basis: MBasis, inter: MSchemeInteraction, comm: NcclComm
) -> tuple[OperatorTables, Layout, NDArray[np.int64]]:
    """H's tables with the blocks dealt to the ranks and renumbered; the layout and block order.

    A build that fails on one rank (host memory) and more ranks than blocks with work raise
    on every rank.
    """

    def build() -> tuple[OperatorTables, NDArray[np.int64], NDArray[np.int64]]:
        th = hamiltonian_tables(basis, inter)
        order, bounds = dealt_order(th, comm.size)  # every ring step balanced (see dealt_order)
        return permute_tables(th, order), order, bounds

    th, order, bounds = guarded(comm, "building the H tables", build)
    guarded(comm, "checking the GPU count", lambda: check_rank_count(block_costs(th), comm.size))
    return th, Layout(bounds, th.dst.block_offset), order


def _resume_point(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    ncv: int,
    opts: SolverOptions,
    run: RunOptions,
    comm: NcclComm,
) -> tuple[str, list[int]]:
    """Return this run's checkpoint fingerprint and the generations to resume from, newest first.

    Empty when not resuming, or when no generation of this run is complete on every rank
    (rank 0 then says so: a ``--resume`` that finds nothing starts cold).
    """
    fp = run_fingerprint(basis, inter, comm.size, opts.block, nev, ncv, opts)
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
) -> Levels:
    """Lowest ``nev`` levels on all ranks of the job, one GPU each.

    The levels are identical on every rank; the eigenvectors stay sharded (``vectors`` is
    None), and ``info`` holds this rank's diagnostics.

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
    ncv, kept = planned_basis(nev, opts.block, basis.dim, opts.ncv, opts.n_keep)
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    fp, gens = _resume_point(basis, inter, nev, ncv, opts, run, comm)
    built, built_offset = basis, basis.block_offset
    th, layout, order = _dealt_tables(basis, inter, comm)
    basis = th.dst  # the blocks renumbered rank by rank: vectors live in this order
    t["build_tables"] = time.perf_counter() - t0

    t0 = time.perf_counter()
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
    t["start"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    H, h_table_bytes = distributed_cuda_operator(th, comm, layout, layout)
    del th
    cp.cuda.Device().synchronize()
    comm.barrier()
    t["upload_tables"] = time.perf_counter() - t0

    backend = DistributedBackend(CupyBackend(), comm, layout, built_offset, order)
    _check_memory(ncv, opts.block, layout, comm)
    if comm.rank == 0:
        print(f"# Lanczos basis {ncv} vectors, {kept} kept at restart")
        warn = cliff_warning(nev, opts.block, basis.dim, ncv, opts.n_keep)
        if warn:
            print(f"# WARNING: {warn}", flush=True)
    t0 = time.perf_counter()
    res = block_lanczos(
        H.matvec,
        basis.dim,
        nev,
        backend,
        replace(opts, ncv=ncv),
        checkpoint=saver,
        resume=state,
        history=ProgressLog(opts.tol, comm.rank == 0),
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
        write_vectors(
            run.vectors,
            res.eigenvectors,
            layout,
            comm,
            res.eigenvalues,
            spins,
            res.converged,
            order,
        )
    info = {
        "ranks": float(comm.size),
        "local_dim": float(layout.width(comm.rank)),
        "device_table_mb": h_table_bytes / 1e6,
        "jplus_table_mb": jplus_bytes / 1e6,
        "peak_device_gb": max(peak_solve, cp.get_default_memory_pool().total_bytes()) / 1e9,
        "matvec_calls": float(res.n_matvec // opts.block),
        "ncv": float(ncv),
    }
    return Levels(
        built, res.eigenvalues, spins, res.residuals, res.converged, res.n_matvec, t, info=info
    )


def _check_density_memory(
    layout: Layout, comm: NcclComm, block: int, steps: int, reorthogonalize: bool, by_j: bool
) -> None:
    """Raise on every rank if a density run's vectors do not fit (``plan.density_vector_bytes``)."""
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.runtime.memGetInfo()
    avail = free + pool.total_bytes() - pool.used_bytes()
    need = density_vector_bytes(
        layout.width(comm.rank), layout.max_width, block, steps, reorthogonalize, by_j, True
    )
    room = avail - MARGIN_BYTES - MARGIN_SHARE * total
    table = gather_rows(comm, np.array([need, room]))  # the same table: every rank raises
    short = np.flatnonzero(table[:, 0] > table[:, 1])
    if len(short):
        r = int(short[0])
        msg = (
            f"the density run's vectors need {table[r, 0] / 1e9:.1f} GB on rank {r}, which has "
            f"{table[r, 1] / 1e9:.1f} GB to spare: use more GPUs or a smaller --block"
            + (", or fewer --steps (--reorthogonalize keeps them all)" if reorthogonalize else "")
        )
        raise RuntimeError(msg)


def density_distributed(
    basis: MBasis,
    inter: MSchemeInteraction,
    *,
    n_pivots: int,
    n_steps: int,
    block: int,
    seed: int,
    reorthogonalize: bool = False,
    by_j: bool = False,
    comm: NcclComm | None = None,
) -> tuple[list[Quadrature], dict[str, float]]:
    """``level_density.stochastic_quadrature`` on all ranks of the job, one GPU each.

    The blocks are dealt as for a solve (``_dealt_tables``); the backend draws the pivots at
    the built-basis positions of each rank's blocks, so they are the vectors of a one-GPU run
    for any rank count. With ``by_j`` the J^2 tables share H's layout. Returns the
    quadratures (identical on every rank) and the timings.

    Every decision inside the run comes from collective data (allreduced norms and Lanczos
    coefficients; the memory check of ``--reorthogonalize`` from the minimum free memory over
    ranks, ``DistributedBackend.free_bytes``), so a refusal raises on every rank together.
    ``guarded`` around the run only reports a failure that happens before its collectives;
    a rank failing midway (a device error) can leave the others waiting until Slurm ends the
    step (``srun --kill-on-bad-exit=1``).
    """
    comm = comm or init_nccl()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    built_offset = basis.block_offset
    th, layout, order = _dealt_tables(basis, inter, comm)
    H, _ = distributed_cuda_operator(th, comm, layout, layout)
    del th
    j_projection = None
    if by_j:
        tj = guarded(
            comm,
            "building the J^2 tables",
            lambda: permute_tables(hamiltonian_tables(basis, j2_interaction(basis.space)), order),
        )
        J2, _ = distributed_cuda_operator(tj, comm, layout, layout)
        del tj
        j_projection = (J2.matvec, basis_j2_range(basis))
    cp.cuda.Device().synchronize()
    comm.barrier()
    t["build_tables"] = time.perf_counter() - t0
    backend = DistributedBackend(CupyBackend(), comm, layout, built_offset, order)
    steps = min(n_steps, basis.dim)
    _check_density_memory(layout, comm, min(block, n_pivots), steps, reorthogonalize, by_j)
    t0 = time.perf_counter()
    quads = guarded(
        comm,
        "the density run",
        lambda: stochastic_quadrature(
            H.matvec,
            basis.dim,
            n_pivots=n_pivots,
            n_steps=n_steps,
            backend=backend,
            block=block,
            seed=seed,
            reorthogonalize=reorthogonalize,
            j_projection=j_projection,
        ),
    )
    cp.cuda.Device().synchronize()
    t["quadrature"] = time.perf_counter() - t0
    return quads, t
