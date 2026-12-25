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

import contextlib
import faulthandler
import hashlib
import itertools
import os
import signal
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cupy as cp
import numpy as np
import scipy.linalg as sla
from cupy.cuda import nccl
from numpy.typing import NDArray

from cosmo_gpu.angular import j_from_squares
from cosmo_gpu.backend import Array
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
    deal_order,
    gather_rows,
    guarded,
    own_blocks,
    permute_tables,
    restrict_tables,
    select_device,
    slurm_world,
)
from cosmo_gpu.distributed_observables import reduced_elements
from cosmo_gpu.distributed_transfer import (
    FinalRun,
    MakeOperator,
    Side,
    TransferRun,
    built_shard,
    check_transfer_memory,
    occupations,
    sharded_one_nucleon,
)
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.lanczos import (
    ProgressLog,
    SolverOptions,
    block_lanczos,
    cliff_warning,
    planned_basis,
)
from cosmo_gpu.level_density import Quadrature, basis_j2_range, j_values, stochastic_quadrature
from cosmo_gpu.one_nucleon import Channel, pivot_counts
from cosmo_gpu.onthefly import j_expectation, jplus_operator
from cosmo_gpu.onthefly_cuda import CudaOperator
from cosmo_gpu.operator_tables import (
    OperatorTables,
    block_costs,
    expand_to_csr,
    hamiltonian_counts,
    hamiltonian_tables,
    jplus_tables,
)
from cosmo_gpu.operators import Tensor
from cosmo_gpu.plan import (
    MARGIN_BYTES,
    MARGIN_SHARE,
    TransferRows,
    density_shortfall,
    density_vector_bytes,
    memory_shortfall,
    solve_vector_bytes,
    transfer_vector_bytes,
)
from cosmo_gpu.solve import DENSE_LIMIT, Levels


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


def _stack_dumps() -> None:
    """Dump every thread's stack to stderr on ``scancel --signal=USR1`` (a hung rank).

    Skipped when stderr has no file descriptor (captured, as under pytest's ``capsys``):
    ``faulthandler`` needs one, and the run itself must not fail for it.
    """
    with contextlib.suppress(ValueError, OSError):  # io.UnsupportedOperation: no fileno
        faulthandler.register(signal.SIGUSR1, all_threads=True)


_COMMUNICATORS = itertools.count()  # communicators created by this process (init_nccl)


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
    # one file per communicator: every rank creates its communicators in the same order, so
    # the count agrees; a reused name let a rank read the file of an earlier communicator (a
    # stale or vanishing entry) and fail alone while the others waited for it
    path = base / f".nccl-id-{job}.{step}.{attempt}.{next(_COMMUNICATORS)}"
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
    basis: MBasis, inter: MSchemeInteraction, comm: NcclComm, idle_ok: bool = False
) -> tuple[OperatorTables, Layout, NDArray[np.int64]]:
    """H's tables with the blocks dealt to the ranks and renumbered; the layout and block order.

    The blocks are dealt by their counted costs (``hamiltonian_counts``: no table built), and
    each rank then builds the same-species tables of its own blocks' sub-blocks only
    (``hamiltonian_tables(own=)``): those of the other ranks' blocks never exist on it. A
    build that fails on one rank (host memory) and, unless ``idle_ok``, more ranks than
    blocks with work raise on every rank.
    """

    def build() -> tuple[OperatorTables, NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        if comm.size == 1:  # one rank owns everything: the full tables, no counting first
            th = hamiltonian_tables(basis, inter)
            cost = block_costs(th)
            order, bounds = deal_order(cost, 1)
            return permute_tables(th, order), order, bounds, cost
        cost = hamiltonian_counts(basis, inter).block_cost
        order, bounds = deal_order(cost, comm.size)  # every ring step balanced (see dealt_order)
        own = own_blocks(order, bounds, comm.rank)
        th = hamiltonian_tables(basis, inter, own=own)
        return permute_tables(th, order), order, bounds, cost

    th, order, bounds, cost = guarded(comm, "building the H tables", build)
    if not idle_ok:
        guarded(comm, "checking the GPU count", lambda: check_rank_count(cost, comm.size))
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


@dataclass
class Solved:
    """A multi-GPU solve with its eigenvectors kept: this rank's shards and their layout.

    ``vectors`` holds this rank's columns of every eigenvector (rows), in the basis
    ``basis`` (the built one with its blocks renumbered rank by rank: ``order[i]`` is the
    built block now at ``i``, as ``MBasis.permuted``); ``layout`` splits it over the ranks.
    ``H`` is the Hamiltonian on these shards when it was kept (``keep_h``).
    """

    levels: Levels
    vectors: DeviceArray
    layout: Layout
    order: NDArray[np.int64]
    basis: MBasis
    H: DistributedOperator | None = None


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
    decides, so all ranks save the same restart). ``solve_sharded`` also returns the
    eigenvector shards.
    """
    return solve_sharded(basis, inter, nev, opts, run, comm, compact=False).levels


def solve_sharded(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    opts: SolverOptions | None = None,
    run: RunOptions | None = None,
    comm: NcclComm | None = None,
    *,
    keep_h: bool = False,
    idle_ok: bool = False,
    compact: bool = True,
) -> Solved:
    """``solve_distributed`` that keeps this rank's eigenvector shards (``Solved``).

    ``keep_h`` keeps H's device tables (else they are freed before J is measured);
    ``idle_ok`` allows ranks without blocks (a basis with fewer blocks than GPUs).
    ``compact`` copies the eigenvector rows out of the Lanczos basis and frees the basis, for
    callers that keep the vectors through later work (``transfer``); the copy is made on the
    device when ``nev`` more vectors fit there, else through the host (``_detached``: host
    memory for the ``nev`` rows of this rank meanwhile). ``solve_distributed`` (levels)
    returns the levels only and skips it: the shards are then a view of the basis.
    """
    opts = opts or SolverOptions()
    run = run or RunOptions()
    comm = comm or init_nccl()
    _stack_dumps()
    nev = min(nev, basis.dim)
    ncv, kept = planned_basis(nev, opts.block, basis.dim, opts.ncv, opts.n_keep)
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    fp, gens = _resume_point(basis, inter, nev, ncv, opts, run, comm)
    built, built_offset = basis, basis.block_offset
    th, layout, order = _dealt_tables(basis, inter, comm, idle_ok)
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
    h_kept = H if keep_h else None
    del H  # free the device tables before J+ is uploaded (unless kept)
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
    lev = Levels(
        built, res.eigenvalues, spins, res.residuals, res.converged, res.n_matvec, t, info=info
    )
    if not compact:
        return Solved(lev, res.eigenvectors, layout, order, basis, h_kept)
    rows = _detached(res.eigenvectors)  # then the basis goes: the last reference is ``res``
    del res
    cp.get_default_memory_pool().free_all_blocks()
    return Solved(lev, cp.asarray(rows), layout, order, basis, h_kept)


def _detached(rows: DeviceArray) -> DeviceArray | NDArray[np.float64]:
    """Copy ``rows`` (a slice of the Lanczos basis) so that the basis can go.

    On the device when it fits beside the basis; else on the host, to come back once the basis
    is freed (56Fe, 100 of 220 rows: 50 GB beside 110 GB on an H200).
    """
    if _copy_fits(rows.nbytes):
        return rows.copy()
    return np.asarray(cp.asnumpy(rows))


def _copy_fits(nbytes: int) -> bool:
    """Whether ``nbytes`` more fit on this rank's device now, the solver's margin kept."""
    return nbytes <= _room()


def solve_with_observables(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    ops: Sequence[Tensor],
    opts: SolverOptions | None = None,
    run: RunOptions | None = None,
    comm: NcclComm | None = None,
) -> Levels:
    """``solve_distributed`` with ``<f||T||i>`` of each tensor in ``ops`` (``Levels.reduced``).

    The eigenvectors stay on the GPUs as shards (``solve_sharded``); the reduced matrix
    elements come from them in the same job (``distributed_observables.reduced_elements``),
    identical on every rank. When the levels have no good J (not converged, or <J> not a
    half-integer), or the observables fail on the GPUs (memory), the levels are returned
    without them and ``Levels.reduced_note`` says why: a long solve is never lost to them.
    """
    opts = opts or SolverOptions()
    comm = comm or init_nccl()
    sol = solve_sharded(basis, inter, nev, opts, run, comm, compact=True)
    lev = sol.levels
    try:
        j2 = lev.good_j2()  # the levels are identical on every rank: every rank agrees
    except ValueError as err:
        lev.reduced_note = str(err)
        return lev
    side = Side(basis, sol.order, sol.basis, sol.layout)
    t0 = time.perf_counter()
    try:  # every failure here is raised on every rank alike (guarded, the room check)
        lev.reduced = reduced_elements(
            comm, side, sol.vectors, j2, ops, _maker(comm), CupyBackend(), opts.block, room=_room
        )
    except RuntimeError as err:
        lev.reduced_note = str(err)
        return lev
    cp.cuda.Device().synchronize()
    lev.timings["observables"] = time.perf_counter() - t0
    return lev


def _check_density_memory(
    layout: Layout,
    comm: NcclComm,
    block: int,
    steps: int,
    reorthogonalize: bool,
    by_j: bool,
    n_j: int = 0,
) -> None:
    """Raise on every rank if a density run's vectors do not fit (``plan.density_vector_bytes``)."""
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.runtime.memGetInfo()
    avail = free + pool.total_bytes() - pool.used_bytes()
    need = density_vector_bytes(
        layout.width(comm.rank), layout.max_width, block, steps, reorthogonalize, by_j, True, n_j
    )
    room = avail - MARGIN_BYTES - MARGIN_SHARE * total
    table = gather_rows(comm, np.array([need, room]))  # the same table: every rank raises
    short = np.flatnonzero(table[:, 0] > table[:, 1])
    if len(short):
        r = int(short[0])
        msg = density_shortfall(table[r, 0], table[r, 1], reorthogonalize, f" on rank {r}")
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
    _stack_dumps()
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
            lambda: permute_tables(
                hamiltonian_tables(
                    basis,
                    j2_interaction(basis.space),
                    own=own_blocks(order, layout.bounds, comm.rank),
                ),
                order,
            ),
        )
        J2, _ = distributed_cuda_operator(tj, comm, layout, layout)
        del tj
        j_projection = (J2.matvec, basis_j2_range(basis))
    cp.cuda.Device().synchronize()
    comm.barrier()
    t["build_tables"] = time.perf_counter() - t0
    backend = DistributedBackend(CupyBackend(), comm, layout, built_offset, order)
    steps = min(n_steps, basis.dim)
    n_j = j_values(*basis_j2_range(basis)) if by_j else 0
    _check_density_memory(layout, comm, min(block, n_pivots), steps, reorthogonalize, by_j, n_j)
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


def _dense_sharded(
    basis: MBasis, inter: MSchemeInteraction, nev: int, comm: NcclComm, keep_h: bool
) -> Solved:
    """Solve a basis of at most ``DENSE_LIMIT`` states densely, as one GPU does, and shard it.

    Rank 0 diagonalizes H in the built order (the single-device path of ``solve``) and sends
    the levels and vectors to every rank, which keeps its shard of the dealt layout; ranks
    may own no block (``idle_ok``). ``keep_h`` uploads H's tables on that layout.
    """
    t0 = time.perf_counter()
    th, layout, order = _dealt_tables(basis, inter, comm, idle_ok=True)
    nev = min(nev, basis.dim)

    def solve() -> NDArray[np.float64]:
        out = np.zeros(nev * (2 + basis.dim))
        if comm.rank == 0:  # one solve, so every rank gets the same eigenvector signs
            w, v = sla.eigh(expand_to_csr(hamiltonian_tables(basis, inter)).toarray())
            vecs = np.ascontiguousarray(v[:, :nev].T)
            spins = j_expectation(vecs, jplus_operator(basis), basis.m2)
            out[:] = np.concatenate([w[:nev], spins, vecs.ravel()])
        return out

    data = comm.allreduce(guarded(comm, "the dense solve", solve))
    energies, spins = data[:nev], data[nev : 2 * nev]
    vecs = data[2 * nev :].reshape(nev, basis.dim)
    shard = cp.asarray(built_shard(vecs, basis.block_offset, order, layout, comm.rank))
    H = distributed_cuda_operator(th, comm, layout, layout)[0] if keep_h else None
    perm = th.dst
    del th
    t = {"solve": time.perf_counter() - t0}
    lev = Levels(basis, energies, spins, np.zeros(nev), True, 0, t)
    return Solved(lev, shard, layout, order, perm, H)


def _solve_side(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    opts: SolverOptions,
    comm: NcclComm,
    keep_h: bool,
) -> Solved:
    """One basis of a transfer run, solved as on one GPU: densely when small, else Lanczos."""
    if basis.dim <= DENSE_LIMIT:
        return _dense_sharded(basis, inter, nev, comm, keep_h)
    return solve_sharded(basis, inter, nev, opts, comm=comm, keep_h=keep_h, idle_ok=True)


def _room() -> float:
    """Device bytes this rank can still give to vectors (the solver's margin kept free)."""
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    free, total = cp.cuda.runtime.memGetInfo()
    avail = free + pool.total_bytes() - pool.used_bytes()
    return float(avail - MARGIN_BYTES - MARGIN_SHARE * total)


def transfer_distributed(
    src: MBasis,
    src_inter: MSchemeInteraction,
    finals: list[tuple[int, MBasis, MSchemeInteraction]],
    *,
    proton: bool,
    n_initial: int,
    n_resolved: int,
    n_steps: int,
    opts: SolverOptions | None = None,
    comm: NcclComm | None = None,
) -> TransferRun:
    """``cosmo-gpu transfer`` on all ranks of the job, one GPU each (``distributed_transfer``).

    Solves the lowest ``n_initial`` states of ``src`` (A) with their shards kept, takes their
    occupations of the transferred species, then for each ``(parity, basis, interaction)`` of
    ``finals`` (A +- 1) solves its lowest ``n_resolved`` states (none for 0: its blocks are
    then dealt by H's cost alone) with H kept when ``n_steps`` > 0, and runs
    ``one_nucleon.one_nucleon_strength`` on the shards. Each side keeps the block order of its
    own solve (``Side``); a basis of at most ``DENSE_LIMIT`` states is solved densely and
    sharded, and ranks without blocks of a small basis are allowed.

    Before each J split a collective check (``check_transfer_memory``) refuses, on every
    rank, vectors that would not fit beside the resident tables. Energies are eigenvalues of
    the Hamiltonian as given: a Lawson term is not taken off (as in multi-GPU ``levels``).
    Returns the same ``TransferRun`` on every rank; one with ``error`` set stops at states
    without convergence or good J, as one GPU does.
    """
    comm = comm or init_nccl()
    _stack_dumps()
    opts = opts or SolverOptions()
    a = _solve_side(src, src_inter, n_initial, opts, comm, keep_h=False)
    try:
        ji2 = a.levels.good_j2()
    except ValueError as err:
        return TransferRun(a.levels, np.zeros(0, np.int64), np.zeros((0, 0)), error=str(err))
    side_a = Side(src, a.order, a.basis, a.layout)
    occ = occupations(comm, side_a, a.vectors, proton, _maker(comm), CupyBackend())
    cp.get_default_memory_pool().free_all_blocks()
    out = TransferRun(a.levels, ji2, occ)
    for parity, basis, inter in finals:
        try:
            out.finals.append(
                _transfer_final(
                    comm,
                    side_a,
                    a.vectors,
                    ji2,
                    parity,
                    basis,
                    inter,
                    proton,
                    n_resolved,
                    n_steps,
                    opts,
                )
            )
        except _StatesError as err:
            out.error = str(err)
            return out
        cp.get_default_memory_pool().free_all_blocks()
    return out


class _StatesError(ValueError):
    """Final states that cannot be used (not converged, no good J): the run stops there."""


def _maker(comm: NcclComm) -> MakeOperator:
    """Return the operator factory of ``distributed_transfer`` on NCCL and the CUDA kernel."""

    def make(t: OperatorTables, dst: Layout, src: Layout) -> Callable[[Array], Array]:
        return distributed_cuda_operator(t, comm, dst, src)[0].matvec

    return make


def _transfer_final(
    comm: NcclComm,
    side_a: Side,
    initial: DeviceArray,
    ji2: NDArray[np.int64],
    parity: int,
    basis: MBasis,
    inter: MSchemeInteraction,
    proton: bool,
    n_resolved: int,
    n_steps: int,
    opts: SolverOptions,
) -> FinalRun:
    """One final parity of ``transfer_distributed``; its device tables are freed on return."""
    lev_f: Levels | None = None
    jf2: NDArray[np.int64] | None = None
    final: DeviceArray | None = None
    if n_resolved:
        f = _solve_side(basis, inter, n_resolved, opts, comm, keep_h=n_steps > 0)
        try:
            jf2 = f.levels.good_j2()
        except ValueError as err:
            raise _StatesError(str(err)) from err
        lev_f, final, H = f.levels, f.vectors, f.H
        side_f = Side(basis, f.order, f.basis, f.layout)
    else:
        th, layout, order = _dealt_tables(basis, inter, comm, idle_ok=True)
        H = distributed_cuda_operator(th, comm, layout, layout)[0] if n_steps else None
        side_f = Side(basis, order, th.dst, layout)
        del th

    chans = transfer_on_shards(
        comm, side_a, initial, ji2, side_f, final, jf2, H, proton=proton, n_steps=n_steps
    )
    return FinalRun(parity, lev_f, jf2, chans)


def transfer_on_shards(
    comm: NcclComm,
    side_a: Side,
    initial: DeviceArray,
    ji2: NDArray[np.int64],
    side_f: Side,
    final: DeviceArray | None,
    jf2: NDArray[np.int64] | None,
    H: DistributedOperator | None,
    *,
    proton: bool,
    n_steps: int,
) -> list[Channel]:
    """Run the strength part of ``transfer_distributed`` on given shards (after both solves).

    ``initial`` are this rank's shards of the initial states on ``side_a`` (in its block
    order), ``final`` those of the final states on ``side_f`` (or None), ``H`` the
    Hamiltonian on ``side_f``'s shards (needed for ``n_steps`` > 0). Checks the memory on
    every rank first (``check_transfer_memory``); the channels are identical on every rank.
    """

    def check() -> None:
        k, j_steps, parts = pivot_counts(side_f.basis, side_a.basis, ji2)
        n_final = 0 if jf2 is None else len(jf2)
        rows = TransferRows(len(ji2), n_final, k, j_steps, parts, n_steps > 0)
        # every rank counts the widest shares: then each memory check inside the run
        # (strength._check_basis_memory: this rank's width against the least free memory of
        # all ranks) passes on every rank, and none raises alone
        wide, wide_a = side_f.layout.max_width, side_a.layout.max_width
        need = transfer_vector_bytes(rows, wide, wide, wide_a, wide_a, True)
        check_transfer_memory(comm, need, _room())

    # input errors (an orbit that cannot change 2M as needed) come before any collective, on
    # every rank alike, so they stay ValueErrors (a usage error), as on one GPU
    pivot_counts(side_f.basis, side_a.basis, ji2)
    return guarded(
        comm,
        "the transfer run",
        lambda: sharded_one_nucleon(
            comm,
            side_a,
            side_f,
            proton,
            initial,
            ji2,
            _maker(comm),
            CupyBackend(),
            None if H is None else H.matvec,
            n_steps=n_steps,
            final=final,
            final_j2=jf2,
            before_split=check,
        ),
    )
