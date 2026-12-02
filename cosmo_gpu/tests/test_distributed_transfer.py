"""Multi-GPU transfer on thread ranks (CPU kernel): both bases sharded in their own block order.

The driver ``distributed_cuda.transfer_distributed`` needs NCCL (``test_multigpu.py``); the
pieces it runs (``distributed_transfer``) take any communicator, so here they run on ranks as
threads against the single-device ``one_nucleon_strength`` on the same states.
"""

from __future__ import annotations

import sys
import threading
import types
from typing import Any

import numpy as np
import pytest

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.center_of_mass import j2_interaction
from cosmo_gpu.cli import main
from cosmo_gpu.distributed import (
    DistributedOperator,
    Layout,
    dealt_order,
    permute_tables,
    restrict_tables,
)
from cosmo_gpu.distributed_transfer import (
    FinalRun,
    Side,
    TransferRun,
    check_transfer_memory,
    occupations,
    sharded_one_nucleon,
)
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.one_nucleon import one_nucleon_strength, pivot_bound, pivot_counts
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import hamiltonian_tables
from cosmo_gpu.operators import State, expectation, number

from .systems import build_system, run_ranks
from .threadcomm import LockedOperator, ThreadComm, ThreadGroup


def _maker(comm: ThreadComm, lock: threading.Lock) -> Any:
    """``distributed_transfer.MakeOperator`` on thread ranks with the CPU kernel."""

    def make(t, dst: Layout, src: Layout):
        d0, d1 = dst.blocks(comm.rank)
        op = LockedOperator(OnTheFlyOperator(restrict_tables(t, d0, d1)), lock)
        return DistributedOperator(op, comm, dst=dst, src=src).matvec

    return make


def _unshard(side_parts: list[tuple[Side, int, np.ndarray]]) -> np.ndarray:
    """Full vectors in the built order from every rank's shard: block by block, by hand."""
    side = side_parts[0][0]
    off, order = side.built.block_offset, side.order
    full = np.zeros((side_parts[0][2].shape[0], side.built.dim))
    for s, r, shard in side_parts:
        b0, b1 = s.layout.blocks(r)
        col = 0
        for b in range(b0, b1):
            o = int(order[b])
            n = int(off[o + 1] - off[o])
            full[:, off[o] : off[o + 1]] = shard[:, col : col + n]
            col += n
        assert col == shard.shape[1]
    return full


def _single(lo, hi, proton, ini, ji2, fin=None, jf2=None, n_steps=0):
    """``one_nucleon_strength`` on one device with full vectors in the built order."""
    tj = j2_interaction(lo.basis.space)
    return one_nucleon_strength(
        hi.basis,
        lo.basis,
        proton,
        ini,
        ji2,
        lambda t: OnTheFlyOperator(t).matvec,
        OnTheFlyOperator(hamiltonian_tables(hi.basis, hi.inter)).matvec,
        OnTheFlyOperator(hamiltonian_tables(hi.basis, tj)).matvec,
        NumpyBackend(),
        initial_j2_matvec=OnTheFlyOperator(hamiltonian_tables(lo.basis, tj)).matvec,
        n_steps=n_steps,
        final=fin,
        final_j2=jf2,
    )


def _compare(got, want) -> None:
    assert len(got) == len(want) > 0
    for g, w in zip(got, want, strict=True):
        assert (g.orbit, g.initial, g.jf2) == (w.orbit, w.initial, w.jf2)
        assert g.total == pytest.approx(w.total, rel=1e-11)
        np.testing.assert_allclose(g.resolved, w.resolved, rtol=0, atol=1e-11)
        if w.strength is not None:
            assert g.strength is not None
            np.testing.assert_allclose(g.strength.energies, w.strength.energies, atol=1e-9)
            np.testing.assert_allclose(g.strength.weights, w.strength.weights, atol=1e-11)


def _solve_shards(comm, side: Side, permuted, nev: int, lock) -> np.ndarray:
    """Lowest ``nev`` states as this rank's shards, solved on ``side``'s dealt layout
    (``permuted``: H's tables renumbered to it)."""
    make = _maker(comm, lock)
    h = make(permuted, side.layout, side.layout)
    res = block_lanczos(h, side.built.dim, nev, side.backend(NumpyBackend(), comm), SolverOptions())
    assert res.converged
    return np.ascontiguousarray(res.eigenvectors)


@pytest.mark.parametrize("n", [2, 3])
def test_solved_shards_in_dealt_orders_match_single(n: int):
    """20Ne -> 21Ne (sd): both nuclei solved on n thread ranks, each basis dealt by its own
    H's cost and renumbered (different orders on the two sides), the transfer run on those
    shards with resolved final states and strength functions; the same numbers as one
    device on the same states (gathered by hand), to 1e-11; n_j as ``expectation``."""
    lo, hi = build_system("20Ne"), build_system("21Ne")
    th_lo, th_hi = hamiltonian_tables(lo.basis, lo.inter), hamiltonian_tables(hi.basis, hi.inter)
    o_lo, b_lo = dealt_order(th_lo, n)
    o_hi, b_hi = dealt_order(th_hi, n)
    # the case the test is for: neither side in its built order, and the two orders differ
    assert not np.array_equal(o_lo, np.arange(len(o_lo)))
    assert not np.array_equal(o_hi, np.arange(len(o_hi)))
    ji2 = np.array([0, 4])
    lock = threading.Lock()
    # built once, in the main thread: renumbering moves a basis's cached block table
    src, dst = Side.of(lo.basis, o_lo, b_lo), Side.of(hi.basis, o_hi, b_hi)
    p_lo, p_hi = permute_tables(th_lo, o_lo), permute_tables(th_hi, o_hi)

    def solve(comm: ThreadComm) -> Any:
        return _solve_shards(comm, src, p_lo, 2, lock), _solve_shards(comm, dst, p_hi, 5, lock)

    solved = run_ranks(n, solve)
    full_lo = _unshard([(src, r, x[0]) for r, x in enumerate(solved)])
    full_hi = _unshard([(dst, r, x[1]) for r, x in enumerate(solved)])
    assert [2 * _j(lo, v) for v in full_lo] == pytest.approx(list(ji2), abs=1e-6)
    jf2 = np.rint([2 * _j(hi, v) for v in full_hi]).astype(np.int64)
    want = _single(lo, hi, False, full_lo, ji2, full_hi, jf2, n_steps=8)

    def run(comm: ThreadComm) -> Any:
        ini, fin = solved[comm.rank]
        make = _maker(comm, lock)
        h = make(p_hi, dst.layout, dst.layout)
        occ = occupations(comm, src, ini, False, make, NumpyBackend())
        chans = sharded_one_nucleon(
            comm, src, dst, False, ini, ji2, make, NumpyBackend(), h,
            n_steps=8, final=fin, final_j2=jf2,
        )  # fmt: skip
        return occ, chans

    results = run_ranks(n, run)
    n_j = [
        [expectation(number(lo.space, o, False), State(v, lo.basis, 0)) for o in range(3)]
        for v in full_lo
    ]
    for occ, chans in results:
        np.testing.assert_allclose(occ, n_j, rtol=0, atol=1e-11)
        _compare(chans, want)


def _j(s, v: np.ndarray) -> float:
    """J of a full vector, from <J^2>."""
    j2v = OnTheFlyOperator(hamiltonian_tables(s.basis, j2_interaction(s.space))).matvec(v[None])
    jj = float(v @ j2v[0])
    return float((np.sqrt(1 + 4 * jj) - 1) / 2)


def test_wrong_block_order_is_detected():
    """The control of the test above: initial shards dealt in one order but declared in
    another (the source side of the wrong solve) give wrong numbers or a refusal."""
    lo, hi = build_system("20Ne"), build_system("21Ne")
    th_lo, th_hi = hamiltonian_tables(lo.basis, lo.inter), hamiltonian_tables(hi.basis, hi.inter)
    o_lo, b_lo = dealt_order(th_lo, 2)
    o_hi, b_hi = dealt_order(th_hi, 2)
    vals, vecs = np.linalg.eigh(OnTheFlyOperator(th_lo).matvec(np.eye(lo.basis.dim)))
    ini = np.ascontiguousarray(vecs[:, :1].T)
    want = _single(lo, hi, False, ini, np.array([0]))
    wrong = o_lo[::-1].copy()  # a valid order, not the one the shards are in
    lock = threading.Lock()
    good, bad = Side.of(lo.basis, o_lo, b_lo), Side.of(lo.basis, wrong, b_lo)
    dst = Side.of(hi.basis, o_hi, b_hi)

    def rank(comm: ThreadComm):
        shard = good.shard(ini, comm.rank)
        make = _maker(comm, lock)
        j0 = np.array([0])
        ok = sharded_one_nucleon(comm, good, dst, False, shard, j0, make, NumpyBackend(), None)
        try:
            off = sharded_one_nucleon(
                comm, bad, dst, False, shard, np.array([0]), make, NumpyBackend(), None
            )
        except ValueError:
            off = None
        return ok, off

    for ok, off in run_ranks(2, rank):
        _compare(ok, want)
        assert (
            off is None
            or any(
                abs(a.total - b.total) > 1e-3 * abs(b.total)
                for a, b in zip(off, want, strict=False)
            )
            or len(off) != len(want)
        )


def test_idle_source_ranks():
    """16O -> 17O (sd): the initial basis is one state in one block, so two of three ranks own
    none of it; the final one is dealt over all three. The state sharded as the dense path
    shards it."""
    lo, hi = build_system("16O"), build_system("17O")
    th_lo, th_hi = hamiltonian_tables(lo.basis, lo.inter), hamiltonian_tables(hi.basis, hi.inter)
    o_lo, b_lo = dealt_order(th_lo, 3)
    o_hi, b_hi = dealt_order(th_hi, 3)
    assert list(b_lo) == [0, 1, 1, 1]
    assert np.all(np.diff(b_hi) > 0)
    ini, ji2 = np.ones((1, 1)), np.array([0])
    want = _single(lo, hi, False, ini, ji2, n_steps=2)
    lock = threading.Lock()
    src, dst = Side.of(lo.basis, o_lo, b_lo), Side.of(hi.basis, o_hi, b_hi)
    p_hi = permute_tables(th_hi, o_hi)

    def rank(comm: ThreadComm):
        make = _maker(comm, lock)
        h = make(p_hi, dst.layout, dst.layout)
        shard = src.shard(ini, comm.rank)
        assert shard.shape == (1, 1 if comm.rank == 0 else 0)
        occ = occupations(comm, src, shard, False, make, NumpyBackend())
        return occ, sharded_one_nucleon(
            comm, src, dst, False, shard, ji2, make, NumpyBackend(), h, n_steps=2
        )

    for occ, chans in run_ranks(3, rank):
        np.testing.assert_array_equal(occ, 0.0)  # no valence neutrons in 16O
        _compare(chans, want)
        assert sorted(round(c.total) for c in chans) == [2, 4, 6]  # 2j + 1 for each orbit


def test_pivot_counts_and_bound():
    """Pivots, J steps and parts of a run, as one_nucleon_strength forms them; the bound
    (2j + 1 J per pivot) holds them."""
    lo, hi = build_system("20Ne"), build_system("21Ne")
    k, steps, parts = pivot_counts(hi.basis, lo.basis, np.array([0, 4]))
    assert (k, steps) == (6, 5)  # d5/2, s1/2, d3/2 for each of two states; 4 x 5/2 has 5 J
    assert parts == 1 + 1 + 1 + 5 + 2 + 4  # J=0: one J_f each; J=2: min(2j+1, 5)
    bk, bsteps, bparts = pivot_bound(hi.basis, lo.basis, 2)
    assert bk == k
    assert bsteps >= steps
    assert bparts >= parts


def test_memory_refusal_raises_on_every_rank():
    """One rank short of memory: every rank raises the same refusal, naming that rank."""

    def rank(comm: ThreadComm):
        room = 1e9 if comm.rank == 1 else 1e12
        try:
            check_transfer_memory(comm, 2e9, room)
        except RuntimeError as e:
            return str(e)
        return None

    msgs = run_ranks(3, rank)
    assert msgs[0] is not None
    assert len(set(msgs)) == 1
    assert "on rank 1" in msgs[0]
    assert "2.0 GB" in msgs[0]
    assert run_ranks(2, lambda c: check_transfer_memory(c, 1e9, 2e9)) == [None, None]


def _fake_transfer_distributed(src, src_inter, finals, *, proton, n_initial, n_resolved,
                               n_steps, opts=None, comm=None):  # fmt: skip
    """``transfer_distributed`` on one thread rank with the CPU kernel (the CLI test)."""
    from cosmo_gpu.distributed import RunOptions
    from cosmo_gpu.solve import _solve_levels

    group = ThreadGroup(1)
    comm = group.comm(0)
    lock = threading.Lock()
    make = _maker(comm, lock)

    def side_and_levels(basis, inter, nev):
        th = hamiltonian_tables(basis, inter)
        order, bounds = dealt_order(th, 1)
        lev = _solve_levels(basis, inter, nev, "auto", SolverOptions(), RunOptions(), {})
        side = Side.of(basis, order, bounds)
        h = make(permute_tables(th, order), side.layout, side.layout)
        vecs, lev.vectors, lev.H = lev.vectors, None, None  # sharded: no vectors on Levels
        assert vecs is not None
        return side, lev, side.shard(vecs, 0), h

    src_side, li, ini, _ = side_and_levels(src, src_inter, n_initial)
    ji2 = li.good_j2()
    run = TransferRun(li, ji2, occupations(comm, src_side, ini, proton, make, NumpyBackend()))
    for par, basis, inter in finals:
        side, lf, fin, h = side_and_levels(basis, inter, max(n_resolved, 1))
        jf2 = lf.good_j2() if n_resolved else None
        chans = sharded_one_nucleon(
            comm, src_side, side, proton, ini, ji2, make, NumpyBackend(), h,
            n_steps=n_steps, final=fin if n_resolved else None, final_j2=jf2,
        )  # fmt: skip
        run.finals.append(FinalRun(par, lf if n_resolved else None, jf2, chans))
    return run


def _numbers(text: str) -> list[list[str]]:
    return [line.split() for line in text.splitlines() if not line.startswith("# Lanczos")]


@pytest.mark.parametrize(
    "argv",
    [
        ["transfer", "20Ne", "21Ne", "sd", "usdb", "--initial", "2", "--resolved", "4"],
        ["transfer", "21Ne", "20Ne", "sd", "usdb", "--resolved", "3", "--steps", "5"],
        ["transfer", "21Ne", "22Ne", "sd", "usdb", "--m2", "1", "--resolved", "0", "--steps", "4"],
    ],
)
def test_cli_transfer_on_ranks_reports_from_rank_0(monkeypatch, capsys, argv):
    """Several tasks: ``transfer`` takes the distributed driver (here faked on one thread
    rank), rank 0 prints the one-task report (numbers to 1e-9), the other ranks nothing."""
    assert main(argv) == 0
    single = capsys.readouterr().out
    monkeypatch.setitem(
        sys.modules,
        "cosmo_gpu.distributed_cuda",
        types.SimpleNamespace(transfer_distributed=_fake_transfer_distributed),
    )
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    monkeypatch.setenv("SLURM_PROCID", "0")
    with pytest.raises(SystemExit) as e:  # several tasks need the GPU path
        main(argv)
    assert e.value.code == 2
    capsys.readouterr()
    assert main([*argv, "--matvec", "gpu"]) == 0
    multi = capsys.readouterr().out
    a, b = _numbers(single), _numbers(multi)
    assert len(a) == len(b) > 5
    for x, y in zip(a, b, strict=True):
        assert len(x) == len(y)
        for u, v in zip(x, y, strict=True):
            try:
                assert float(u) == pytest.approx(float(v), abs=1e-9), (x, y)
            except ValueError:
                assert u == v
    monkeypatch.setenv("SLURM_PROCID", "1")
    assert main([*argv, "--matvec", "gpu"]) == 0
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == ""


def test_cli_transfer_input_error_reported_by_rank_0_only(monkeypatch, capsys):
    """An input error meets every rank: rank 0 exits 2 with it, the others exit 0 silently
    (an early nonzero exit would make srun kill rank 0 before it reports)."""
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    argv = ["transfer", "20Ne", "22Ne", "sd", "usdb", "--matvec", "gpu"]
    monkeypatch.setenv("SLURM_PROCID", "1")
    assert main(argv) == 0
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == ""
    monkeypatch.setenv("SLURM_PROCID", "0")
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    assert "must differ from 20Ne by one nucleon" in capsys.readouterr().err


def test_plan_transfer_prints_the_documented_table(capsys):
    """``plan --transfer`` as on the GPU-runs page: every row printed there, digit for digit."""
    from pathlib import Path

    page = (Path(__file__).parents[1] / "docs/user-guide/gpu-runs.md").read_text()
    shown = page.split("--initial 2 --resolved 6 --gpus 1,4 --device a100-80")[1]
    rows = shown.split("```text\n")[1].split("```")[0].splitlines()
    argv = ["plan", "24Mg", "spsdpf", "fsu9", "--parity", "1", "--hw", "0:0", "--transfer"]
    argv += ["25Mg", "--final-hw", "1:1", "--initial", "2", "--resolved", "6", "--gpus", "1,4"]
    assert main([*argv, "--device", "a100-80"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [r.split(" (")[0] for r in rows] == [r.split(" (")[0] for r in out]


def test_plan_transfer_phases_grow_with_the_run():
    """The strength phase grows with the pivots and the final states, and shrinks per GPU."""
    from cosmo_gpu.operator_tables import hamiltonian_counts, jplus_counts
    from cosmo_gpu.plan import TransferRows, transfer_phases

    lo, hi = build_system("20Ne"), build_system("21Ne")
    j2 = j2_interaction(lo.space)

    def counts(s):
        b = s.basis
        return hamiltonian_counts(b, s.inter), jplus_counts(b), hamiltonian_counts(b, j2)

    src, dst = counts(lo), counts(hi)
    small = TransferRows(1, 2, 3, 3, 6, True)
    big = TransferRows(4, 20, 12, 6, 40, True)
    total = 80e9

    def peak(rows, n):
        return transfer_phases(src, dst, rows, n, total, (4, None, None), 10).strength

    assert peak(big, 1) > peak(small, 1)
    assert peak(big, 1) > peak(big, 2)
    assert transfer_phases(src, dst, small, 1, total, (4, None, None), 10**6).initial_solve == 0
