"""Distributed operator and Lanczos with ranks run as threads (CPU kernel, no GPU, no MPI).

The ring exchange, ownership, sharded backend and checkpoint/resume are the same code that runs
one rank per GPU; only the communicator differs (``ThreadComm`` against NCCL).
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.distributed import (
    DistributedBackend,
    DistributedOperator,
    cost_layout,
    global_random,
    restrict_tables,
)
from cosmo_gpu.lanczos import LanczosState, SolverOptions, block_lanczos
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import hamiltonian_tables, jplus_tables

from .systems import build_system, dist_h, run_ranks
from .threadcomm import LockedOperator, ThreadComm


def test_restrict_tables_keeps_only_owned_tasks(al33):
    _, t = al33
    nb = t.dst.n_blocks
    d0, d1 = nb // 3, 2 * nb // 3
    r = restrict_tables(t, d0, d1)
    assert r.n_tasks == int(t.task_ptr[d1] - t.task_ptr[d0])
    assert len(r.task_ptr) == nb + 1
    assert np.all(np.diff(r.task_ptr)[:d0] == 0)
    assert np.all(np.diff(r.task_ptr)[d1:] == 0)
    np.testing.assert_array_equal(np.diff(r.task_ptr)[d0:d1], np.diff(t.task_ptr)[d0:d1])


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_distributed_matvec_matches_single(al33, n: int):
    s, t = al33
    X = np.random.default_rng(3).standard_normal((4, s.basis.dim))
    Yref = OnTheFlyOperator(t).matvec(X)
    lock = threading.Lock()

    def rank(comm: ThreadComm):
        op = dist_h(t, comm, lock)
        a, w = op.src.start(comm.rank), op.src.width(comm.rank)
        return a, op.matvec(np.ascontiguousarray(X[:, a : a + w]))

    Y = np.zeros_like(Yref)
    for a, y in run_ranks(n, rank):
        Y[:, a : a + y.shape[1]] = y
    assert float(np.max(np.abs(Y - Yref)) / np.max(np.abs(Yref))) < 1e-13


def test_distributed_jplus_matches_single(al33):
    s, _ = al33
    tj = jplus_tables(s.basis)
    X = np.random.default_rng(4).standard_normal((2, s.basis.dim))
    Yref = OnTheFlyOperator(tj).matvec(X)
    lock = threading.Lock()
    th = hamiltonian_tables(s.basis, s.inter)

    def rank(comm: ThreadComm):
        src, dst = cost_layout(th, comm.size), cost_layout(tj, comm.size)
        d0, d1 = dst.blocks(comm.rank)
        op = LockedOperator(OnTheFlyOperator(restrict_tables(tj, d0, d1)), lock)
        dop = DistributedOperator(op, comm, dst=dst, src=src)
        a, w = src.start(comm.rank), src.width(comm.rank)
        return dst.start(comm.rank), dop.matvec(np.ascontiguousarray(X[:, a : a + w]))

    Y = np.zeros_like(Yref)
    for a, y in run_ranks(3, rank):
        Y[:, a : a + y.shape[1]] = y
    assert float(np.max(np.abs(Y - Yref)) / np.max(np.abs(Yref))) < 1e-13


def test_global_random_slices_agree():
    full = global_random(3, 101, 0, 101, seed=9)
    parts = [global_random(3, 101, a, b - a, seed=9) for a, b in [(0, 17), (17, 50), (50, 101)]]
    np.testing.assert_array_equal(np.concatenate(parts, axis=1), full)
    assert full.min() >= -1.0
    assert full.max() < 1.0


def _solve(t, comm: ThreadComm, lock: threading.Lock, nev: int = 6, **kw: Any):
    op = dist_h(t, comm, lock)
    backend = DistributedBackend(NumpyBackend(), comm, op.src)
    opts = SolverOptions(block=4, tol=kw.pop("tol", 1e-9), ncv=kw.pop("ncv", None))
    return block_lanczos(op, t.dst.dim, nev, backend, opts, **kw)


def test_distributed_lanczos_matches_single_and_is_independent_of_ranks(al33):
    s, t = al33
    single = block_lanczos(
        OnTheFlyOperator(t).matvec, s.basis.dim, 6, NumpyBackend(), SolverOptions(tol=1e-9)
    )
    lock = threading.Lock()
    by_n = {n: run_ranks(n, lambda c: _solve(t, c, lock)) for n in (2, 3)}
    for res in by_n.values():
        assert all(r.converged for r in res)
        # every rank holds identical small matrices, so identical eigenvalues
        for r in res[1:]:
            np.testing.assert_array_equal(r.eigenvalues, res[0].eigenvalues)
        np.testing.assert_allclose(res[0].eigenvalues, single.eigenvalues, atol=1e-9)
    np.testing.assert_allclose(by_n[2][0].eigenvalues, by_n[3][0].eigenvalues, atol=1e-10)


def test_distributed_lanczos_is_deterministic(al33):
    _, t = al33
    lock = threading.Lock()
    a = run_ranks(2, lambda c: _solve(t, c, lock))
    b = run_ranks(2, lambda c: _solve(t, c, lock))
    np.testing.assert_array_equal(a[0].eigenvalues, b[0].eigenvalues)
    np.testing.assert_array_equal(a[1].eigenvectors, b[1].eigenvectors)


def test_checkpoint_resume_matches_uninterrupted(al33):
    _, t = al33
    lock = threading.Lock()
    saved: dict[int, LanczosState] = {}
    restarts = [0, 0]  # thick restarts per rank: the checkpoint callback follows each

    def first_restart(comm: ThreadComm):
        def keep(st: LanczosState) -> None:
            restarts[comm.rank] += 1
            if comm.rank not in saved:
                saved[comm.rank] = LanczosState(
                    st.basis.copy(), st.T.copy(), st.k, st.cur, st.n_matvec, st.restart
                )

        return _solve(t, comm, lock, nev=2, ncv=24, tol=1e-8, checkpoint=keep)

    full = run_ranks(2, first_restart)
    assert restarts == [restarts[0], restarts[0]]
    assert restarts[0] >= 2
    assert set(saved) == {0, 1}
    resumed = run_ranks(
        2, lambda c: _solve(t, c, lock, nev=2, ncv=24, tol=1e-8, resume=saved[c.rank])
    )
    np.testing.assert_array_equal(resumed[0].eigenvalues, full[0].eigenvalues)
    assert resumed[0].n_matvec == full[0].n_matvec


class _AsyncRecorder:
    """Single-rank stand-in for an asynchronous communicator, for checking stream ordering.

    ``mark()`` returns the number of kernels enqueued so far; a receive started with
    ``after = m`` may only run once the first ``m`` kernels have finished. The test checks that
    no receive overwrites a buffer that a kernel not covered by its ``after`` still reads.
    """

    def __init__(self, n: int) -> None:
        self.rank, self.size = 0, n
        self.kernels: list[int] = []  # buffer id read by each kernel (-1: the input X)
        self.violations: list[str] = []

    def allreduce(self, a):
        return a

    def mark(self) -> object:
        return len(self.kernels)

    def shift_start(self, send, recv, after=None):
        assert isinstance(after, int)
        target = id(recv.base if recv.base is not None else recv)
        for i, buf in enumerate(self.kernels):
            if buf == target and i >= after:
                self.violations.append(f"receive into a buffer kernel {i} still reads")
        recv[...] = 0.0

    def shift_wait(self, handle) -> None:
        pass


class _SpyOperator:
    def __init__(self, comm: _AsyncRecorder) -> None:
        self.comm = comm

    def apply(self, x, y, dst_range=None, src_range=None, accumulate=False):
        base = x.base if x.base is not None else x
        self.comm.kernels.append(id(base))


@pytest.mark.parametrize(("n", "k"), [(2, 2), (4, 2), (4, 3), (5, 3), (8, 2), (8, 3)])
def test_ring_receive_waits_for_last_reader(n: int, k: int):
    """A receive into buffer s % k waits for the kernel of step s + 1 - k (regression)."""
    from cosmo_gpu.distributed import Layout

    bounds = np.arange(n + 1, dtype=np.int64)
    layout = Layout(bounds, np.arange(n + 1, dtype=np.int64) * 7)
    comm = _AsyncRecorder(n)
    op = DistributedOperator(_SpyOperator(comm), comm, layout, layout, n_buffers=k)
    for _ in range(2):  # a second call reuses the buffers of the first
        op.matvec(np.ones((2, 7)))
    assert comm.violations == []


def test_dealt_block_order_gives_the_same_operator_and_levels(al33, tmp_path):
    """Blocks dealt by cost and renumbered rank by rank: same H (up to the permutation), same
    levels on 3 ranks, and eigenvector shards read back in the original order."""
    from cosmo_gpu.checkpoint import write_vectors
    from cosmo_gpu.distributed import Layout, dealt_order, permute_tables, read_vectors

    s, t = al33
    order, bounds = dealt_order(t, 3)
    tp = permute_tables(t, order)
    assert sorted(order.tolist()) == list(range(s.basis.n_blocks))
    sizes = np.diff(s.basis.block_offset)[order]
    idx = np.repeat(s.basis.block_offset[order] - tp.dst.block_offset[:-1], sizes) + np.arange(
        s.basis.dim
    )  # new position -> old position
    x = np.random.default_rng(4).standard_normal((2, s.basis.dim))
    y = OnTheFlyOperator(t).matvec(x)
    yp = OnTheFlyOperator(tp).matvec(x[:, idx])
    np.testing.assert_allclose(yp, y[:, idx], rtol=1e-13, atol=1e-12)

    layout = Layout(bounds, tp.dst.block_offset)
    lock = threading.Lock()

    def solve(comm: ThreadComm):
        op = dist_h(tp, comm, lock, layout)
        backend = DistributedBackend(NumpyBackend(), comm, layout)
        return block_lanczos(op, s.basis.dim, 6, backend, SolverOptions(block=4, tol=1e-9))

    res = run_ranks(3, solve)
    single = block_lanczos(
        OnTheFlyOperator(t).matvec, s.basis.dim, 6, NumpyBackend(), SolverOptions(tol=1e-9)
    )
    np.testing.assert_allclose(res[0].eigenvalues, single.eigenvalues, atol=1e-9)

    def write(comm: ThreadComm) -> bool:  # write the shards as a run does, then read them back
        e = res[0].eigenvalues
        return write_vectors(
            tmp_path, res[comm.rank].eigenvectors, layout, comm, e, 0 * e, True, order
        )

    assert run_ranks(3, write) == [True] * 3
    vecs = read_vectors(tmp_path, s.basis.block_offset)
    np.testing.assert_array_equal(read_vectors(tmp_path), vecs)  # offsets from layout.npz
    hv = OnTheFlyOperator(t).matvec(vecs)
    resid = np.linalg.norm(hv - res[0].eigenvalues[:, None] * vecs, axis=1)
    assert float(resid.max()) < 1e-6
    with pytest.raises(ValueError, match="block_offset"):
        read_vectors(tmp_path, s.basis.block_offset[::-1].copy())


def test_read_vectors_refuses_shards_of_another_run(tmp_path, monkeypatch, capsys):
    """A rerun into an old --vectors directory in which one rank fails to write leaves the old
    layout.npz and a mix of old and new shards: read_vectors must refuse it, not mix them."""
    from cosmo_gpu import checkpoint
    from cosmo_gpu.distributed import Layout, read_vectors, vector_paths

    layout = Layout(np.array([0, 2, 4]), np.array([0, 3, 5, 9, 10]))
    energies, order = np.array([-1.0, 0.5]), np.arange(4)

    def run(value: float):
        def rank(comm: ThreadComm) -> bool:
            v = np.full((2, layout.width(comm.rank)), value + comm.rank)
            return checkpoint.write_vectors(
                tmp_path, v, layout, comm, energies, 0 * energies, True, order
            )

        return run_ranks(2, rank)

    assert run(1.0) == [True, True]
    np.testing.assert_array_equal(read_vectors(tmp_path)[0], [1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    real = checkpoint.write_rows

    def failing(path, rows):
        if path.name.startswith("vectors_rank1"):
            raise OSError("disk quota exceeded")
        real(path, rows)

    monkeypatch.setattr(checkpoint, "write_rows", failing)
    assert run(5.0) == [False, False]
    assert "failed on rank(s) [1]" in capsys.readouterr().out
    with pytest.raises(ValueError, match="different runs"):
        read_vectors(tmp_path)  # rank 0's shard is new, layout.npz and rank 1's are old
    monkeypatch.setattr(checkpoint, "write_rows", real)

    assert run(7.0) == [True, True]  # a complete rerun repairs the directory
    np.testing.assert_array_equal(read_vectors(tmp_path)[0, :3], [7, 7, 7])
    shard, meta = vector_paths(tmp_path, 1)
    np.save(shard, np.zeros((2, 4)))  # a shard of the wrong width
    with pytest.raises(ValueError, match="shape"):
        read_vectors(tmp_path)
    meta.unlink()
    with pytest.raises(ValueError, match="missing"):
        read_vectors(tmp_path)


def test_random_start_is_the_same_vector_for_any_rank_count(al33):
    """With dealt (renumbered) blocks, each rank draws its shard at the built positions of its
    blocks: reassembled, the start block equals the one-rank draw for 2 and 3 ranks."""
    from cosmo_gpu.distributed import Layout, dealt_order, permute_tables

    s, t = al33
    full = global_random(4, s.basis.dim, 0, s.basis.dim, seed=5)
    for n in (2, 3):
        order, bounds = dealt_order(t, n)
        tp = permute_tables(t, order)
        layout = Layout(bounds, tp.dst.block_offset)
        sizes = np.diff(s.basis.block_offset)[order]
        idx = np.repeat(s.basis.block_offset[order] - tp.dst.block_offset[:-1], sizes) + np.arange(
            s.basis.dim
        )

        def draw(comm: ThreadComm, layout=layout, order=order):
            be = DistributedBackend(NumpyBackend(), comm, layout, s.basis.block_offset, order)
            return be.random(4, s.basis.dim, 5)

        permuted = np.concatenate(run_ranks(n, draw), axis=1)
        np.testing.assert_array_equal(permuted, full[:, idx])


def test_random_start_on_a_rank_without_blocks():
    """A rank that owns no blocks draws an empty shard (no crash that would leave the others
    waiting); the other ranks' shards are unchanged."""
    from cosmo_gpu.distributed import Layout

    offset = np.array([0, 5, 9], np.int64)
    layout = Layout(np.array([0, 1, 2, 2], np.int64), offset)  # rank 2 owns nothing
    order = np.array([0, 1], np.int64)

    def draw(comm: ThreadComm):
        return DistributedBackend(NumpyBackend(), comm, layout, offset, order).random(2, 9, 1)

    shards = run_ranks(3, draw)
    assert shards[2].shape == (2, 0)
    np.testing.assert_array_equal(np.concatenate(shards, axis=1), global_random(2, 9, 0, 9, 1))


def test_ranks_beyond_the_blocks_with_work_are_refused():
    """More ranks than blocks with work leaves ranks idle: refused with a clear message."""
    from cosmo_gpu.distributed import check_rank_count, idle_ranks

    cost = np.array([3.0, 0.0, 2.0, 1.0])
    assert idle_ranks(cost, 3) == 0
    assert idle_ranks(cost, 5) == 2
    check_rank_count(cost, 3)
    with pytest.raises(ValueError, match="5 GPUs for 3 blocks with work"):
        check_rank_count(cost, 5)


@pytest.mark.parametrize("n", [2, 3])
def test_distributed_transfer_on_dealt_layouts_matches_single(n):
    """a+_n from 20Ne to 21Ne (sd) on thread ranks, both bases dealt by cost and renumbered,
    as a strength-function pivot is formed on several GPUs."""
    from cosmo_gpu.distributed import Layout, dealt_order
    from cosmo_gpu.operator_tables import CREATE_N, transfer_tables

    lo, hi = build_system("20Ne"), build_system("21Ne")
    o_lo, b_lo = dealt_order(hamiltonian_tables(lo.basis, lo.inter), n)
    o_hi, b_hi = dealt_order(hamiltonian_tables(hi.basis, hi.inter), n)
    src, dst = lo.basis.permuted(o_lo), hi.basis.permuted(o_hi)
    nm = src.space.n_morbits
    terms = (np.arange(nm, dtype=np.int32), np.zeros(nm, np.int32), np.linspace(-1, 1, nm))
    t = transfer_tables(dst, src, CREATE_N, *terms)
    X = np.random.default_rng(6).standard_normal((3, src.dim))
    Yref = OnTheFlyOperator(t).matvec(X)
    s_lay, d_lay = Layout(b_lo, src.block_offset), Layout(b_hi, dst.block_offset)
    lock = threading.Lock()

    def rank(comm: ThreadComm):
        d0, d1 = d_lay.blocks(comm.rank)
        op = LockedOperator(OnTheFlyOperator(restrict_tables(t, d0, d1)), lock)
        dop = DistributedOperator(op, comm, dst=d_lay, src=s_lay)
        a, w = s_lay.start(comm.rank), s_lay.width(comm.rank)
        return d_lay.start(comm.rank), dop.matvec(np.ascontiguousarray(X[:, a : a + w]))

    Y = np.zeros_like(Yref)
    for a, y in run_ranks(n, rank):
        Y[:, a : a + y.shape[1]] = y
    assert float(np.max(np.abs(Y - Yref)) / np.max(np.abs(Yref))) < 1e-13


@pytest.mark.parametrize("n_steps", [15, 400])
def test_distributed_block_strength_functions_match_single(n_steps):
    """Several pivots as one block of recurrences, on thread ranks; 400 steps is more than
    any rank's share of 20Ne (640 states on 3 ranks): every rank must stop together."""
    from cosmo_gpu.strength import lanczos_strengths

    s = build_system("20Ne")
    t = hamiltonian_tables(s.basis, s.inter)
    P = np.random.default_rng(7).standard_normal((3, s.basis.dim))
    single = lanczos_strengths(OnTheFlyOperator(t).matvec, P, n_steps, NumpyBackend())
    lock = threading.Lock()

    def rank(comm: ThreadComm):
        op = dist_h(t, comm, lock)
        backend = DistributedBackend(NumpyBackend(), comm, op.src)
        a, w = op.src.start(comm.rank), op.src.width(comm.rank)
        return lanczos_strengths(op, np.ascontiguousarray(P[:, a : a + w]), n_steps, backend)

    for res in run_ranks(3, rank):
        for got, want in zip(res, single, strict=True):
            assert got.n_steps == want.n_steps
            if (
                n_steps < 100
            ):  # long plain runs lose orthogonality: compare moments, not Ritz values
                np.testing.assert_allclose(got.energies, want.energies, rtol=0, atol=1e-9)
                np.testing.assert_allclose(got.weights, want.weights, rtol=1e-9, atol=1e-12)
            else:
                m2 = [float(np.sum(s.weights * s.energies**2)) for s in (got, want)]
                assert m2[0] == pytest.approx(m2[1], rel=1e-9)


def test_distributed_one_nucleon_matches_single():
    """Pivots, J split (with its reorthogonalized J^2 runs), strength functions and resolved
    amplitudes on thread ranks: 20Ne -> 21Ne (sd), both bases split by cost."""
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.one_nucleon import one_nucleon_strength

    from .reference_spectroscopy import all_states

    lo, hi = build_system("20Ne"), build_system("21Ne")
    a, b = all_states(lo.basis, lo.inter), all_states(hi.basis, hi.inter)
    ji2 = np.rint(2 * a.spins[:2]).astype(np.int64)
    jf2 = np.rint(2 * b.spins[:5]).astype(np.int64)
    th_lo, th_hi = hamiltonian_tables(lo.basis, lo.inter), hamiltonian_tables(hi.basis, hi.inter)
    tj = hamiltonian_tables(hi.basis, j2_interaction(hi.basis.space))
    tj_lo = hamiltonian_tables(lo.basis, j2_interaction(lo.basis.space))
    single = one_nucleon_strength(
        hi.basis,
        lo.basis,
        False,
        a.vectors[:2],
        ji2,
        lambda t: OnTheFlyOperator(t).matvec,
        OnTheFlyOperator(th_hi).matvec,
        OnTheFlyOperator(tj).matvec,
        NumpyBackend(),
        initial_j2_matvec=OnTheFlyOperator(tj_lo).matvec,
        n_steps=8,
        final=b.vectors[:5],
        final_j2=jf2,
    )
    lock = threading.Lock()

    def rank(comm: ThreadComm):
        s_lay, d_lay = cost_layout(th_lo, comm.size), cost_layout(th_hi, comm.size)
        h = dist_h(th_hi, comm, lock, d_lay)
        j2 = dist_h(tj, comm, lock, d_lay)
        j2_lo = dist_h(tj_lo, comm, lock, s_lay)

        def apply(t):
            d0, d1 = d_lay.blocks(comm.rank)
            op = LockedOperator(OnTheFlyOperator(restrict_tables(t, d0, d1)), lock)
            return DistributedOperator(op, comm, dst=d_lay, src=s_lay).matvec

        sa, sw = s_lay.start(comm.rank), s_lay.width(comm.rank)
        da, dw = d_lay.start(comm.rank), d_lay.width(comm.rank)
        return one_nucleon_strength(
            hi.basis,
            lo.basis,
            False,
            np.ascontiguousarray(a.vectors[:2, sa : sa + sw]),
            ji2,
            apply,
            h.matvec,
            j2.matvec,
            DistributedBackend(NumpyBackend(), comm, d_lay),
            initial_j2_matvec=j2_lo.matvec,
            n_steps=8,
            final=np.ascontiguousarray(b.vectors[:5, da : da + dw]),
            final_j2=jf2,
        )

    for res in run_ranks(3, rank):
        assert len(res) == len(single)
        for got, want in zip(res, single, strict=True):
            assert (got.orbit, got.initial, got.jf2) == (want.orbit, want.initial, want.jf2)
            assert got.total == pytest.approx(want.total, rel=1e-11)
            np.testing.assert_allclose(got.resolved, want.resolved, rtol=0, atol=1e-11)
            assert got.strength is not None
            assert want.strength is not None
            np.testing.assert_allclose(
                got.strength.energies, want.strength.energies, rtol=0, atol=1e-9
            )


def _run_ranks_no_abort(n: int, fn: Any, timeout: float = 60.0) -> list[Any]:
    """Run ``fn(comm)`` on ``n`` thread ranks like separate processes: a rank that raises just
    leaves (no one breaks the others' barrier, as with NCCL); return each rank's result or
    exception. A rank still waiting after ``timeout`` seconds fails the test as a hang."""
    from .threadcomm import ThreadGroup

    group = ThreadGroup(n)
    out: list[Any] = [None] * n

    def target(r: int) -> None:
        try:
            out[r] = fn(group.comm(r))
        except BaseException as e:
            out[r] = e

    threads = [threading.Thread(target=target, args=(r,), daemon=True) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    hung = [r for r, t in enumerate(threads) if t.is_alive()]
    if hung:
        group.barrier.abort()  # release the waiting threads
        pytest.fail(f"rank(s) {hung} hang after a failure on another rank")
    return out


def _fails_on_rank1(comm: ThreadComm) -> int:
    if comm.rank == 1:
        raise MemoryError("out of host memory")
    return comm.rank


def test_failure_before_a_collective_raises_on_every_rank():
    """A step that fails on one rank only raises on every rank under ``guarded``; unguarded,
    the failed rank leaves and the others wait in the next collective (the hang)."""
    from cosmo_gpu.distributed import guarded

    def unguarded(comm: ThreadComm):
        _fails_on_rank1(comm)
        comm.allreduce(np.zeros(1))

    with pytest.raises(pytest.fail.Exception, match="hang"):
        _run_ranks_no_abort(3, unguarded, timeout=2.0)

    def rank(comm: ThreadComm):
        mine = guarded(comm, "building the H tables", lambda: _fails_on_rank1(comm))
        comm.allreduce(np.zeros(1))
        return mine

    out = _run_ranks_no_abort(3, rank)
    assert all(isinstance(e, RuntimeError) for e in out)
    assert all("building the H tables failed on rank(s) [1]" in str(e) for e in out)
    assert len({str(e) for e in out}) == 1  # the same message on every rank
    assert "MemoryError: out of host memory" in str(out[0])
    ok = _run_ranks_no_abort(3, lambda c: guarded(c, "nothing", lambda: c.rank))
    assert ok == [0, 1, 2]


def test_checkpoint_steps_failing_on_one_rank_raise_everywhere(tmp_path, monkeypatch):
    """The checkpoint directory's creation and the prune after a save can fail on one rank
    (a path that is a file there, a permission error): every rank raises, none waits."""
    from cosmo_gpu import checkpoint as ck
    from cosmo_gpu.distributed import RunOptions

    blocker = tmp_path / "file"
    blocker.write_text("")

    def mkdir_fails(comm: ThreadComm):
        where = blocker / "ck" if comm.rank == 1 else tmp_path / "ck"
        ck.checkpointing(RunOptions(where, checkpoint_every=0.0), comm, "A", {}, [])
        comm.allreduce(np.zeros(1))

    out = _run_ranks_no_abort(2, mkdir_fails)
    assert all("creating the checkpoint directory" in str(e) for e in out), out
    assert all("rank(s) [1]" in str(e) for e in out)

    real = ck._prune

    def prune(directory, rank, fp, below=None):
        if rank == 1 and below is not None:
            raise PermissionError("read-only file system")
        real(directory, rank, fp, below)

    monkeypatch.setattr(ck, "_prune", prune)

    def prune_fails(comm: ThreadComm):
        saver, _ = ck.checkpointing(
            RunOptions(tmp_path / "ck2", checkpoint_every=0.0), comm, "A", {}, []
        )
        assert saver is not None
        basis = np.ones((2, 3))
        for restart in (1, 2):  # the prune follows the second confirmed save
            saver(LanczosState(basis, np.eye(2), 2, 0, restart, restart))
        comm.allreduce(np.zeros(1))

    out = _run_ranks_no_abort(2, prune_fails)
    assert all("removing old checkpoints" in str(e) for e in out), out
    assert all("rank(s) [1]" in str(e) for e in out)


def test_tasks_per_node_from_slurm_environment():
    """``SLURM_NTASKS_PER_NODE`` first; else this node's entry of the compressed per-node list."""
    from cosmo_gpu.distributed import tasks_per_node

    assert tasks_per_node({}) == 1
    assert tasks_per_node({"SLURM_NTASKS_PER_NODE": "4", "SLURM_TASKS_PER_NODE": "8"}) == 4
    assert tasks_per_node({"SLURM_TASKS_PER_NODE": "8"}) == 8
    assert tasks_per_node({"SLURM_TASKS_PER_NODE": "2(x3)", "SLURM_NODEID": "2"}) == 2
    mixed = {"SLURM_TASKS_PER_NODE": "4(x2),3"}
    assert [tasks_per_node({**mixed, "SLURM_NODEID": str(i)}) for i in range(3)] == [4, 4, 3]
    step = {"SLURM_STEP_TASKS_PER_NODE": "2", "SLURM_TASKS_PER_NODE": "8"}
    assert tasks_per_node(step) == 2


def test_device_selection_refuses_more_tasks_than_gpus(monkeypatch):
    """``srun -N1 -n8`` on a 4-GPU node sets no SLURM_NTASKS_PER_NODE: every task (also local
    tasks 0-3, which would otherwise wait in NCCL's setup for 4-7) raises a clear error."""
    from cosmo_gpu.distributed import select_device

    for var in ("SLURM_NTASKS_PER_NODE", "SLURM_STEP_TASKS_PER_NODE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "8")
    for local in range(8):
        monkeypatch.setenv("SLURM_LOCALID", str(local))
        monkeypatch.setenv("SLURM_PROCID", str(local))
        with pytest.raises(RuntimeError, match="8 tasks on this node .* but 4 visible GPUs"):
            select_device(4)
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "4")
    for local in range(4):
        monkeypatch.setenv("SLURM_LOCALID", str(local))
        assert select_device(4) == local
        assert select_device(1) == 0  # one GPU bound to each task
    monkeypatch.setenv("SLURM_LOCALID", "5")  # a local id beyond the GPUs, whatever the count
    with pytest.raises(RuntimeError, match="local task 5"):
        select_device(4)


def test_layout_exists_on_every_rank_when_write_vectors_returns(tmp_path, monkeypatch, capsys):
    """Rank 0 writes layout.npz after the shards; no rank may return before it exists (a
    caller reads it at once), and a failed layout write is reported on every rank."""
    import time

    from cosmo_gpu import checkpoint
    from cosmo_gpu.distributed import Layout, read_vectors

    layout = Layout(np.array([0, 1, 2, 4]), np.array([0, 3, 5, 9, 10]))
    energies, order = np.array([-1.0, 0.5]), np.arange(4)
    real = checkpoint._tmp

    def slow(path):
        if path.name == "layout.npz":
            time.sleep(0.5)  # rank 0's layout write lags behind the other ranks
        return real(path)

    monkeypatch.setattr(checkpoint, "_tmp", slow)

    def rank(comm: ThreadComm):
        v = np.full((2, layout.width(comm.rank)), 1.0 + comm.rank)
        ok = checkpoint.write_vectors(
            tmp_path, v, layout, comm, energies, 0 * energies, True, order
        )
        return ok, read_vectors(tmp_path).shape

    assert run_ranks(3, rank) == [(True, (2, 10))] * 3

    def broken(path):
        if path.name == "layout.npz":
            raise OSError("disk quota exceeded")
        return real(path)

    monkeypatch.setattr(checkpoint, "_tmp", broken)

    def rank2(comm: ThreadComm):
        v = np.zeros((2, layout.width(comm.rank)))
        return checkpoint.write_vectors(tmp_path, v, layout, comm, energies, energies, True, order)

    assert run_ranks(3, rank2) == [False] * 3
    assert "layout.npz failed" in capsys.readouterr().out
