"""Multi-GPU checks, one rank per GPU; skipped unless run under ``srun`` with several tasks.

Every rank runs the same tests in the same order (the tests are collectives). Run with
``slurm/dist_tests.sb``, e.g. ``sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/dist_tests.sb``
from cosmo_gpu/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    HAS_DEVICE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # no driver or no device
    HAS_DEVICE = False
N_RANKS = int(os.environ.get("SLURM_STEP_NUM_TASKS", "1"))  # tasks of this srun step

pytestmark = pytest.mark.skipif(
    not HAS_DEVICE or N_RANKS < 2, reason="needs srun with several GPU tasks"
)

from cosmo_gpu.distributed import RunOptions  # noqa: E402
from cosmo_gpu.lanczos import SolverOptions  # noqa: E402

from .systems import (  # noqa: E402
    KSHELL_REF,
    REF_CASES,
    SNT,
    Spec,
    ref_case,
    ref_scale,
    rel_error,
    spec_system,
)
from .systems import REF_TOL as TOL  # noqa: E402


def _system(spec: Spec):
    """Basis and m-scheme interaction (no stored H)."""
    s = spec_system(spec)
    return s.basis, s.inter


@pytest.fixture(scope="module")
def comm():
    from cosmo_gpu.distributed_cuda import init_nccl

    return init_nccl()


def _gather(comm, layout, y_local) -> np.ndarray:
    """Full ``(nvec, D)`` host array from the shards (allreduce of zero-padded copies)."""
    full = np.zeros((y_local.shape[0], layout.dim))
    a = layout.start(comm.rank)
    full[:, a : a + y_local.shape[1]] = cp.asnumpy(y_local)
    return np.asarray(comm.allreduce(full))


def _dist_h(comm, basis, inter):
    from cosmo_gpu.distributed import cost_layout
    from cosmo_gpu.distributed_cuda import distributed_cuda_operator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    t = hamiltonian_tables(basis, inter)
    layout = cost_layout(t, comm.size)
    op, _ = distributed_cuda_operator(t, comm, layout, layout)
    return op, layout


@pytest.mark.parametrize("name", REF_CASES)
def test_distributed_matches_frozen_references(comm, name: str):
    basis, inter, ref = ref_case(name)
    op, layout = _dist_h(comm, basis, inter)
    a, w = layout.start(comm.rank), layout.width(comm.rank)
    y = op.matvec(cp.ascontiguousarray(cp.asarray(ref["X"][:, a : a + w])))
    assert rel_error(_gather(comm, layout, y), ref["Y"], ref_scale(name)) < TOL


MG24 = ("24Mg", "spsdpf", "fsu9", -1, (1, 1))


@pytest.mark.parametrize(
    "spec",
    [("48Cr", "fp", "kb3g", None, None), ("28Si", "spsdpf", "fsu9", -1, (1, 1))],
    ids=["48Cr", "28Si_1hw-"],
)
@pytest.mark.parametrize("nvec", [1, 4, 8])
def test_distributed_matches_single_gpu(comm, spec, nvec: int):
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    basis, inter = _system(spec)
    X = np.random.default_rng(11).standard_normal((nvec, basis.dim))
    ref = cp.asnumpy(CudaOperator(hamiltonian_tables(basis, inter)).matvec(cp.asarray(X)))
    op, layout = _dist_h(comm, basis, inter)
    a, w = layout.start(comm.rank), layout.width(comm.rank)
    y = op.matvec(cp.ascontiguousarray(cp.asarray(X[:, a : a + w])))
    Y = _gather(comm, layout, y)
    assert float(np.max(np.abs(Y - ref)) / np.max(np.abs(ref))) < 1e-13
    y2 = op.matvec(cp.ascontiguousarray(cp.asarray(X[:, a : a + w])))
    assert bool(cp.all(y2 == y))  # deterministic


def test_distributed_solve_matches_single_gpu_and_is_deterministic(comm):
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.distributed_cuda import solve_distributed
    from cosmo_gpu.lanczos import block_lanczos
    from cosmo_gpu.onthefly import j_expectation
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables, jplus_tables

    basis, inter = _system(MG24)
    res = block_lanczos(
        CudaOperator(hamiltonian_tables(basis, inter)).matvec, basis.dim, 10, CupyBackend()
    )
    single_spins = j_expectation(res.eigenvectors, CudaOperator(jplus_tables(basis)), basis.m2)
    a = solve_distributed(basis, inter, 10, comm=comm)
    b = solve_distributed(basis, inter, 10, comm=comm)
    assert a.converged
    np.testing.assert_allclose(a.energies, res.eigenvalues, atol=1e-9)
    np.testing.assert_allclose(a.spins, single_spins, atol=1e-6)
    np.testing.assert_array_equal(a.energies, b.energies)
    # identical on every rank: gather each rank's row (exact, one nonzero term per entry)
    rows = np.zeros((comm.size, len(a.energies)))
    rows[comm.rank] = a.energies
    rows = comm.allreduce(rows)
    for r in range(comm.size):
        np.testing.assert_array_equal(rows[r], a.energies)


def test_checkpoint_resume(comm, tmp_path_factory):
    from cosmo_gpu.distributed_cuda import solve_distributed

    shared = _shared_dir(comm, tmp_path_factory, "ckpt")
    basis, inter = _system(MG24)
    full = solve_distributed(
        basis, inter, 10, SolverOptions(ncv=40), RunOptions(shared, checkpoint_every=0), comm
    )
    gens = sorted(shared.glob(f"rank{comm.rank}.*.g*.npz"))  # this run's generations
    assert 1 <= len(gens) <= 2  # the newest two are kept
    again = solve_distributed(
        basis, inter, 10, SolverOptions(ncv=40), RunOptions(shared, True, 0), comm
    )
    # resumed from the newest generation: the same converged levels
    np.testing.assert_allclose(again.energies, full.energies, atol=1e-10)
    assert again.converged
    assert again.n_matvec <= full.n_matvec + 40  # it did not start over


# too large for the CPU tests; the Sn cases (nn only, 41 and 120 GB of same-species tables)
# run on per-rank tables: H200s with about 100 GB of host memory per rank (`plan`)
KSHELL_LARGE = ["24Mg_1-3hw-", "52Fe_kb3g", "54Fe_kb3g", "112Sn_sn100pn", "116Sn_sn100pn"]


@pytest.mark.slow
@pytest.mark.parametrize("name", KSHELL_LARGE)
def test_large_case_matches_kshell(comm, name: str):
    """Multi-GPU energies against KSHELL on the same .snt, to 1e-8 MeV (lowest 8 of 10)."""
    import json

    from cosmo_gpu.basis import build_basis
    from cosmo_gpu.distributed_cuda import solve_distributed
    from cosmo_gpu.solve import load_interaction
    from cosmo_gpu.truncation import make_truncation

    rec = json.loads(KSHELL_REF.read_text()).get(name)
    if rec is None:
        pytest.skip(f"no KSHELL record for {name} (regenerate kshell_reference.json)")
    sp, zv, nv, inter = load_interaction(rec["nucleus"], None, None, SNT / rec["snt"])
    hw = tuple(rec["hw"]) if rec["hw"] is not None else None
    trunc = make_truncation(sp, zv, nv, hw) if hw else None
    basis = build_basis(sp, zv, nv, parity=rec["parity"], truncation=trunc)
    assert basis.dim == rec["dimension"]
    res = solve_distributed(basis, inter, 10, SolverOptions(tol=1e-9), comm=comm)
    assert res.converged
    np.testing.assert_allclose(res.energies[:8], rec["energies"][:8], atol=1e-8)
    j2 = np.rint(2 * res.spins[:8]).astype(int)
    assert j2.tolist() == rec["jj"][:8]


def _shared_dir(comm, tmp_path_factory, name: str) -> Path:
    """One directory for all ranks: rank 0's tmp path, broadcast by an allreduce of its bytes."""
    path = str(tmp_path_factory.mktemp(name)) if comm.rank == 0 else ""
    raw = np.zeros(512)
    if comm.rank == 0:
        raw[: len(path)] = np.frombuffer(path.encode(), dtype=np.uint8)
    return Path(bytes(comm.allreduce(raw).astype(np.uint8)).rstrip(b"\0").decode())


CR48 = ("48Cr", "fp", "kb3g", None, None)


def test_solve_and_vectors(comm, tmp_path_factory):
    from cosmo_gpu.distributed_cuda import solve_distributed
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    basis, inter = _system(CR48)
    out = _shared_dir(comm, tmp_path_factory, "vectors")
    res = solve_distributed(basis, inter, 6, SolverOptions(tol=1e-9), RunOptions(vectors=out), comm)
    assert res.converged
    # reassemble the shards and check them as eigenvectors of the single-GPU H
    from cosmo_gpu.distributed import read_vectors

    lay = np.load(out / "layout.npz")
    full = read_vectors(out, basis.block_offset)  # back in the built block order
    hy = cp.asnumpy(CudaOperator(hamiltonian_tables(basis, inter)).matvec(cp.asarray(full)))
    resid = np.linalg.norm(hy - lay["energies"][:, None] * full, axis=1)
    assert float(resid.max()) < 1e-6
    np.testing.assert_allclose(np.linalg.norm(full, axis=1), 1.0, atol=1e-10)


def test_basis_that_does_not_fit_fails_early_on_every_rank(comm):
    """A Lanczos basis larger than the GPUs hold is refused before the solve, with a GPU count."""
    from cosmo_gpu.distributed_cuda import solve_distributed

    basis, inter = _system(MG24)
    ncv = int(2e11 // (8 * basis.dim / comm.size))  # about 200 GB per rank
    if ncv + 8 >= basis.dim:
        pytest.skip("the case is too small to overfill a GPU")
    with pytest.raises(RuntimeError, match="use at least"):
        solve_distributed(basis, inter, 10, SolverOptions(ncv=ncv), RunOptions(), comm)


def test_more_ranks_than_blocks_with_work_is_refused_on_every_rank(comm, monkeypatch):
    """A run whose GPUs outnumber the blocks with work stops on every rank with one message
    (here the cost model is patched to leave one block too few with work)."""
    from dataclasses import replace

    from cosmo_gpu import distributed_cuda as dc
    from cosmo_gpu.operator_tables import hamiltonian_counts as real

    def few(basis, inter):  # the blocks are dealt by the counted costs
        c = real(basis, inter)
        cost = np.zeros(c.dst.n_blocks)
        cost[: comm.size - 1] = 1.0
        return replace(c, block_cost=cost)

    monkeypatch.setattr(dc, "hamiltonian_counts", few)
    basis, inter = _system(MG24)
    with pytest.raises(
        RuntimeError, match=f"{comm.size} GPUs for {comm.size - 1} blocks with work"
    ):
        dc.solve_distributed(basis, inter, 4, SolverOptions(), RunOptions(), comm)


def test_failure_on_one_rank_raises_on_every_rank(comm, monkeypatch):
    """The table build failing on rank 1 only: every rank raises the same error (no hang)."""
    from cosmo_gpu import distributed_cuda as dc
    from cosmo_gpu.operator_tables import hamiltonian_tables as real

    def flaky(*args, **kw):
        if comm.rank == 1:
            raise MemoryError("injected on rank 1")
        return real(*args, **kw)

    monkeypatch.setattr(dc, "hamiltonian_tables", flaky)
    basis, inter = _system(CR48)
    with pytest.raises(RuntimeError, match=r"building the H tables failed on rank\(s\) \[1\]"):
        dc.solve_distributed(basis, inter, 6, SolverOptions(), comm=comm)


def test_distributed_transfer_matches_single_gpu(comm):
    """a+_n from 24Mg 0hw+ to 25Mg 1hw- (spsdpf) with both bases dealt by cost, as a pivot."""
    from cosmo_gpu.basis import build_basis
    from cosmo_gpu.distributed import Layout, dealt_order
    from cosmo_gpu.distributed_cuda import distributed_cuda_operator
    from cosmo_gpu.modelspace import load_model_space
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import CREATE_N, hamiltonian_tables, transfer_tables
    from cosmo_gpu.truncation import make_truncation

    space = load_model_space("spsdpf")
    lo = build_basis(
        space, 12, 12, m2=0, parity=1, truncation=make_truncation(space, 12, 12, (0, 0))
    )
    hi = build_basis(
        space, 12, 13, m2=1, parity=-1, truncation=make_truncation(space, 12, 13, (1, 1))
    )
    _, inter = _system(MG24)  # any interaction gives the costs used to deal the blocks
    o_lo, b_lo = dealt_order(hamiltonian_tables(lo, inter), comm.size)
    o_hi, b_hi = dealt_order(hamiltonian_tables(hi, inter), comm.size)
    src, dst = lo.permuted(o_lo), hi.permuted(o_hi)
    nm = space.n_morbits
    c = np.arange(nm, dtype=np.int32)
    t = transfer_tables(dst, src, CREATE_N, c, np.zeros(nm, np.int32), np.linspace(-1, 1, nm))
    X = np.random.default_rng(13).standard_normal((4, src.dim))
    want = cp.asnumpy(CudaOperator(t).matvec(cp.asarray(X)))
    s_lay, d_lay = Layout(b_lo, src.block_offset), Layout(b_hi, dst.block_offset)
    op, _ = distributed_cuda_operator(t, comm, dst=d_lay, src=s_lay)
    a, w = s_lay.start(comm.rank), s_lay.width(comm.rank)
    y = op.matvec(cp.ascontiguousarray(cp.asarray(X[:, a : a + w])))
    got = _gather(comm, d_lay, y)
    assert float(np.max(np.abs(got - want)) / np.max(np.abs(want))) < 1e-13


def test_distributed_one_nucleon_matches_single_gpu(comm):
    """24Mg 0hw+ -> 25Mg 1hw- (spsdpf) neutron addition from the 24Mg ground state on all
    ranks: pivots, J split, strength functions; totals and Lanczos energies as on one GPU."""
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.basis import build_basis
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.distributed import DistributedBackend, cost_layout
    from cosmo_gpu.distributed_cuda import distributed_cuda_operator
    from cosmo_gpu.lanczos import block_lanczos
    from cosmo_gpu.modelspace import load_model_space
    from cosmo_gpu.one_nucleon import one_nucleon_strength
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables
    from cosmo_gpu.truncation import make_truncation

    space = load_model_space("spsdpf")
    lo = build_basis(
        space, 12, 12, m2=0, parity=1, truncation=make_truncation(space, 12, 12, (0, 0))
    )
    hi = build_basis(
        space, 12, 13, m2=1, parity=-1, truncation=make_truncation(space, 12, 13, (1, 1))
    )
    _, inter = _system(MG24)
    gs = block_lanczos(CudaOperator(hamiltonian_tables(lo, inter)).matvec, lo.dim, 1, CupyBackend())
    psi = cp.asnumpy(gs.eigenvectors)
    tj = j2_interaction(space)
    single = one_nucleon_strength(
        hi,
        lo,
        False,
        cp.asarray(psi),
        np.array([0]),
        lambda t: CudaOperator(t).matvec,
        CudaOperator(hamiltonian_tables(hi, inter)).matvec,
        CudaOperator(hamiltonian_tables(hi, tj)).matvec,
        CupyBackend(),
        initial_j2_matvec=CudaOperator(hamiltonian_tables(lo, tj)).matvec,
        n_steps=20,
    )
    th_lo, th_hi = hamiltonian_tables(lo, inter), hamiltonian_tables(hi, inter)
    s_lay, d_lay = cost_layout(th_lo, comm.size), cost_layout(th_hi, comm.size)
    h, _ = distributed_cuda_operator(th_hi, comm, d_lay, d_lay)
    j2, _ = distributed_cuda_operator(hamiltonian_tables(hi, tj), comm, d_lay, d_lay)
    j2_lo, _ = distributed_cuda_operator(hamiltonian_tables(lo, tj), comm, s_lay, s_lay)
    a, w = s_lay.start(comm.rank), s_lay.width(comm.rank)
    dist = one_nucleon_strength(
        hi,
        lo,
        False,
        cp.ascontiguousarray(cp.asarray(psi[:, a : a + w])),
        np.array([0]),
        lambda t: distributed_cuda_operator(t, comm, dst=d_lay, src=s_lay)[0].matvec,
        h.matvec,
        j2.matvec,
        DistributedBackend(CupyBackend(), comm, d_lay),
        initial_j2_matvec=j2_lo.matvec,
        n_steps=20,
    )
    assert len(dist) == len(single) > 0
    for got, want in zip(dist, single, strict=True):
        assert (got.orbit, got.jf2) == (want.orbit, want.jf2)
        assert got.total == pytest.approx(want.total, rel=1e-11)
        assert got.strength is not None
        assert want.strength is not None
        np.testing.assert_allclose(got.strength.energies, want.strength.energies, atol=1e-8)


def test_plan_predicts_tables_and_peak(comm):
    """cosmo-gpu plan's layout: each rank's table bytes exactly as uploaded; its peak device
    memory an upper bound of the solve's, at most 20% above (4-17% measured, 1e6 to 1e8)."""
    import cupy as cp

    from cosmo_gpu.distributed_cuda import solve_distributed
    from cosmo_gpu.operator_tables import hamiltonian_counts, jplus_counts
    from cosmo_gpu.plan import CONTEXT_BYTES, option, rank_shares

    basis, inter = _system(MG24)
    lay = rank_shares(hamiltonian_counts(basis, inter), jplus_counts(basis), comm.size)
    cp.get_default_memory_pool().free_all_blocks()  # earlier tests' cached blocks
    res = solve_distributed(basis, inter, 10, comm=comm)
    assert round(res.info["device_table_mb"] * 1e6) == round(lay.table_bytes[comm.rank])
    predicted = option(lay, 1e12, 10, basis.dim, 4).peak_bytes - CONTEXT_BYTES
    peaks = np.zeros(comm.size)
    peaks[comm.rank] = res.info["peak_device_gb"] * 1e9
    worst = float(comm.allreduce(peaks).max())  # the worst rank, as the prediction
    assert worst <= predicted <= 1.2 * worst, (predicted, worst)


def _single_gpu_density(basis, inter, by_j: bool, **kw):
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.level_density import basis_j2_range, stochastic_quadrature
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    h = CudaOperator(hamiltonian_tables(basis, inter)).matvec
    jp = None
    if by_j:
        j2 = CudaOperator(hamiltonian_tables(basis, j2_interaction(basis.space))).matvec
        jp = (j2, basis_j2_range(basis))
    return stochastic_quadrature(h, basis.dim, backend=CupyBackend(), j_projection=jp, **kw)


def _same_moments(got, want, dim: int) -> None:
    for g, w in zip(got, want, strict=True):
        for m in range(10):
            mom = [float(np.sum(q.weights * (q.energies / 300.0) ** m)) for q in (g, w)]
            assert mom[0] == pytest.approx(mom[1], rel=1e-10, abs=1e-12 * dim)


@pytest.mark.parametrize("by_j", [False, True])
def test_distributed_density_matches_single_gpu(comm, by_j: bool):
    """24Mg 1hw- (spsdpf): the pivots are the one-GPU vectors (dealt blocks drawn at their
    built positions), so a short run has the one-GPU Ritz values; longer runs (and J parts)
    keep the moments."""
    from cosmo_gpu.distributed_cuda import density_distributed

    basis, inter = _system(MG24)
    for steps in (12, 60):
        kw: dict[str, Any] = {"n_pivots": 4, "n_steps": steps, "block": 2, "seed": 5}
        dist, _ = density_distributed(basis, inter, by_j=by_j, comm=comm, **kw)
        single = _single_gpu_density(basis, inter, by_j, **kw)
        assert [(q.pivot, q.two_j, len(q.energies)) for q in dist] == [
            (q.pivot, q.two_j, len(q.energies)) for q in single
        ]
        for d, s in zip(dist, single, strict=True):
            assert d.weights.sum() == pytest.approx(s.weights.sum(), rel=1e-11)
            if steps == 12 and not by_j:
                np.testing.assert_allclose(d.energies, s.energies, rtol=0, atol=1e-11)
        _same_moments(dist, single, basis.dim)


def test_density_command_on_several_gpus(comm, tmp_path_factory):
    """``cosmo-gpu density --matvec gpu`` under srun: rank 0 writes the one-GPU quadrature."""
    from cosmo_gpu.cli import main

    out = _shared_dir(comm, tmp_path_factory, "density") / "run"
    argv = ["density", "24Mg", "spsdpf", "fsu9", "--parity", "-1", "--hw", "1:1"]
    opts = ["--pivots", "4", "--steps", "12", "--block", "2", "--seed", "5"]
    assert main([*argv, *opts, "--matvec", "gpu", "--out", str(out)]) == 0
    comm.barrier()
    if comm.rank == 0:
        basis, inter = _system(MG24)
        single = _single_gpu_density(basis, inter, False, n_pivots=4, n_steps=12, block=2, seed=5)
        rows = np.loadtxt(out / "density_quadrature.csv", delimiter=",", skiprows=1)
        want = np.concatenate([q.energies for q in single])
        np.testing.assert_allclose(rows[:, 3], want, rtol=0, atol=1e-11)
        meta = (out / "density_meta.json").read_text()
        assert f'"ranks": {comm.size}' in meta
    comm.barrier()


def test_density_that_does_not_fit_fails_on_every_rank(comm):
    from cosmo_gpu.distributed_cuda import density_distributed

    basis, inter = _system(MG24)
    steps = int(4e11 // (8 * 8 * basis.dim / comm.size))  # about 400 GB of kept vectors
    if steps >= basis.dim:
        pytest.skip("the case is too small to overfill a GPU")
    with pytest.raises(RuntimeError, match="density run's vectors need"):
        density_distributed(
            basis,
            inter,
            n_pivots=8,
            n_steps=steps,
            block=8,
            seed=0,
            reorthogonalize=True,
            comm=comm,
        )


# both runs solve their states separately: a tight tolerance keeps the strength functions
# interior Ritz values (sensitive to the pivots: 5e-4 MeV apart at the default 1e-8) together
TIGHT = 1e-11


def _transfer_systems():
    """24Mg 0hw+ -> 25Mg 1hw- (spsdpf, FSU), the bases as ``cosmo-gpu transfer`` sets them up."""
    from cosmo_gpu.solve import setup_system

    lo = setup_system("24Mg", "spsdpf", "fsu9", parity=1, hw=(0, 0))
    hi = setup_system("25Mg", "spsdpf", "fsu9", m2=1, parity=-1, hw=(1, 1))
    return lo, hi


def _one_gpu_states(basis, inter, nev: int):
    """Lowest ``nev`` states on this rank's GPU alone: vectors (host) and doubled J."""
    from cosmo_gpu.angular import doubled_j
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.lanczos import block_lanczos
    from cosmo_gpu.onthefly import j_expectation
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables, jplus_tables

    res = block_lanczos(
        CudaOperator(hamiltonian_tables(basis, inter)).matvec,
        basis.dim,
        nev,
        CupyBackend(),
        SolverOptions(tol=TIGHT),
    )
    assert res.converged
    spins = j_expectation(res.eigenvectors, CudaOperator(jplus_tables(basis)), basis.m2)
    return res.eigenvalues, cp.asnumpy(res.eigenvectors), doubled_j(spins)


def test_transfer_distributed_matches_one_gpu(comm):
    """``transfer_distributed`` (both nuclei solved on all ranks, each basis in its own dealt
    order, H kept for the strength functions) against one GPU on its own solves: level
    energies, n_j, totals, S of the resolved states and the strength-function peaks."""
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.distributed_cuda import transfer_distributed
    from cosmo_gpu.one_nucleon import one_nucleon_strength
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables
    from cosmo_gpu.operators import State, expectation, number

    lo, hi = _transfer_systems()
    run = transfer_distributed(
        lo.basis, lo.inter, [(-1, hi.basis, hi.inter)],
        proton=False, n_initial=2, n_resolved=6, n_steps=20, comm=comm,
        opts=SolverOptions(tol=TIGHT),
    )  # fmt: skip
    assert run.error is None
    # rank 0's one-GPU solve on every rank: the same reference, so every rank takes the
    # same verdict (a rank failing alone would leave the others in the next collective)
    v_i, ji2 = _states_from_rank_0(comm, lo, 2)
    v_f, jf2 = _states_from_rank_0(comm, hi, 6)
    e_i, e_f = (np.einsum("ij,ij->i", v, _host_h(su, v)) for su, v in ((lo, v_i), (hi, v_f)))
    np.testing.assert_allclose(run.initial.energies, e_i, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(run.initial_j2, ji2)
    (fr,) = run.finals
    assert fr.levels is not None
    np.testing.assert_allclose(fr.levels.energies, e_f, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(fr.final_j2, jf2)
    space = lo.basis.space
    n_j = [
        [expectation(number(space, o, False), State(v, lo.basis, 0)) for o in range(space.n_orbits)]
        for v in v_i
    ]
    # the two runs solve separately: their states differ at the solver's tolerance, and so
    # do n_j, totals and S (2.6e-8 seen in n_j); the exact match on the same states is the
    # thread-rank test (test_distributed_transfer.py)
    np.testing.assert_allclose(run.occupations, n_j, rtol=0, atol=1e-6)
    tj = j2_interaction(space)
    single = one_nucleon_strength(
        hi.basis, lo.basis, False, cp.asarray(v_i), ji2,
        lambda t: CudaOperator(t).matvec,
        CudaOperator(hamiltonian_tables(hi.basis, hi.inter)).matvec,
        CudaOperator(hamiltonian_tables(hi.basis, tj)).matvec,
        CupyBackend(),
        initial_j2_matvec=CudaOperator(hamiltonian_tables(lo.basis, tj)).matvec,
        n_steps=20, final=cp.asarray(v_f), final_j2=jf2,
    )  # fmt: skip
    assert len(fr.channels) == len(single) > 0
    worst = {"n_j": float(np.max(np.abs(run.occupations - np.array(n_j)))), "total": 0.0}
    worst |= {"S": 0.0, "peak": 0.0}
    for got, want in zip(fr.channels, single, strict=True):
        assert (got.orbit, got.initial, got.jf2) == (want.orbit, want.initial, want.jf2)
        if np.isnan(want.total):
            assert np.isnan(got.total)
            continue
        worst["total"] = max(worst["total"], abs(got.total - want.total))
        assert got.total == pytest.approx(want.total, rel=1e-6, abs=1e-8)
        worst["S"] = max(worst["S"], float(np.max(np.abs(got.resolved**2 - want.resolved**2))))
        np.testing.assert_allclose(got.resolved**2, want.resolved**2, rtol=0, atol=1e-6)
        assert got.strength is not None
        assert want.strength is not None
        big = want.strength.weights * want.scale > 1e-4
        d = np.abs(got.strength.energies - want.strength.energies)[big]
        worst["peak"] = max(worst["peak"], float(d.max(initial=0.0)))
        np.testing.assert_allclose(
            got.strength.energies[big], want.strength.energies[big], rtol=0, atol=1e-5
        )
    if comm.rank == 0:  # the agreement, for the record (logs/ of the submission directory)
        job = os.environ.get("SLURM_JOB_ID", "local")
        Path("logs").mkdir(exist_ok=True)
        Path(f"logs/transfer-agreement-{job}.txt").write_text(
            f"24Mg -> 25Mg 1hw- on {comm.size} GPUs vs one: largest differences {worst}\n"
        )


def _tokens_agree(single: str, multi: str) -> None:
    """The report lines (not the comments) agree: words equal, numbers to their last digit."""

    def lines(text: str) -> list[list[str]]:
        keep = [x for x in text.splitlines() if not x.startswith("#") or "final parity" in x]
        return [x.split() for x in keep if not x.startswith("rank ")]  # init_nccl's line

    a, b = lines(single), lines(multi)
    assert len(a) == len(b) > 5
    for x, y in zip(a, b, strict=True):
        assert len(x) == len(y), (x, y)
        for u, v in zip(x, y, strict=True):
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                assert u == v, (x, y)
                continue
            digits = len(u.split(".")[1]) if "." in u else 0
            assert abs(fu - fv) <= 1.01 * 10.0**-digits + 1e-7, (x, y)


def test_transfer_with_idle_ranks_and_dense_bases(comm):
    """16O -> 17O (sd): one initial state in one block and three final blocks, both solved
    densely and dealt over more ranks than blocks; every orbit's total is 2j + 1 and each
    single-particle state has S = 1."""
    from cosmo_gpu.distributed_cuda import transfer_distributed
    from cosmo_gpu.solve import setup_system

    lo = setup_system("16O", "sd", "usdb")
    hi = setup_system("17O", "sd", "usdb", m2=1)
    run = transfer_distributed(
        lo.basis, lo.inter, [(1, hi.basis, hi.inter)],
        proton=False, n_initial=1, n_resolved=3, n_steps=2, comm=comm,
    )  # fmt: skip
    (fr,) = run.finals
    assert sorted(round(c.total, 10) for c in fr.channels) == [2.0, 4.0, 6.0]
    for c in fr.channels:
        s = c.resolved[np.abs(c.resolved) > 1e-8] ** 2 / (c.jf2 + 1)
        np.testing.assert_allclose(s, [1.0], atol=1e-12)


def test_transfer_that_does_not_fit_fails_on_every_rank(comm, monkeypatch):
    """One rank short of device memory: the transfer run refuses on every rank."""
    import cosmo_gpu.distributed_cuda as dc

    real = dc._room
    monkeypatch.setattr(dc, "_room", lambda: 1e3 if comm.rank == 1 else real())
    lo, hi = _transfer_systems()
    with pytest.raises(RuntimeError, match="transfer run's vectors need .* on rank 1"):
        dc.transfer_distributed(
            lo.basis, lo.inter, [(-1, hi.basis, hi.inter)],
            proton=False, n_initial=1, n_resolved=0, n_steps=0, comm=comm,
        )  # fmt: skip


def _from_rank_0(comm, a: np.ndarray) -> np.ndarray:
    """Rank 0's array on every rank, bit for bit (an allreduce of zeros from the others)."""
    return np.asarray(comm.allreduce(a if comm.rank == 0 else np.zeros_like(a)))


def test_transfer_on_the_same_states_matches_one_gpu_exactly(comm):
    """The multi-GPU strength part on bitwise the one-GPU states: 24Mg -> 25Mg 1hw- solved
    once (rank 0's GPU), the vectors scattered into shards dealt and renumbered by each
    basis's own H (different orders on the two sides), H kept on the final side. Totals,
    S, every Ritz value and weight of the strength functions and n_j agree with the one-GPU
    path on the same vectors to rounding: this isolates the driver and its block orders
    from solver noise."""
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.distributed_cuda import (
        _dealt_tables,
        _maker,
        distributed_cuda_operator,
        transfer_on_shards,
    )
    from cosmo_gpu.distributed_transfer import Side, built_shard, occupations
    from cosmo_gpu.one_nucleon import one_nucleon_strength
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables
    from cosmo_gpu.operators import State, expectation, number

    lo, hi = _transfer_systems()
    v_i, ji2 = _states_from_rank_0(comm, lo, 2)
    v_f, jf2 = _states_from_rank_0(comm, hi, 6)
    th_a, lay_a, o_a = _dealt_tables(lo.basis, lo.inter, comm, idle_ok=True)
    th_f, lay_f, o_f = _dealt_tables(hi.basis, hi.inter, comm, idle_ok=True)
    assert not np.array_equal(o_a, np.arange(len(o_a)))
    assert not np.array_equal(o_f, np.arange(len(o_f)))
    side_a, side_f = Side(lo.basis, o_a, th_a.dst, lay_a), Side(hi.basis, o_f, th_f.dst, lay_f)
    del th_a
    H, _ = distributed_cuda_operator(th_f, comm, lay_f, lay_f)
    del th_f
    r = comm.rank
    ini = cp.asarray(built_shard(v_i, lo.basis.block_offset, o_a, lay_a, r))
    fin = cp.asarray(built_shard(v_f, hi.basis.block_offset, o_f, lay_f, r))
    occ = occupations(comm, side_a, ini, False, _maker(comm), CupyBackend())
    got = transfer_on_shards(comm, side_a, ini, ji2, side_f, fin, jf2, H, proton=False, n_steps=20)
    tj = j2_interaction(lo.basis.space)
    want = one_nucleon_strength(
        hi.basis, lo.basis, False, cp.asarray(v_i), ji2,
        lambda t: CudaOperator(t).matvec,
        CudaOperator(hamiltonian_tables(hi.basis, hi.inter)).matvec,
        CudaOperator(hamiltonian_tables(hi.basis, tj)).matvec,
        CupyBackend(),
        initial_j2_matvec=CudaOperator(hamiltonian_tables(lo.basis, tj)).matvec,
        n_steps=20, final=cp.asarray(v_f), final_j2=jf2,
    )  # fmt: skip
    space = lo.basis.space
    n_j = [
        [expectation(number(space, o, False), State(v, lo.basis, 0)) for o in range(space.n_orbits)]
        for v in v_i
    ]
    worst = {"n_j": float(np.max(np.abs(occ - np.array(n_j))))} | _channel_differences(got, want)
    # the worst over ranks, so that every rank takes the same verdict (no rank leaves alone)
    names = list(worst)
    worst = dict(
        zip(
            names,
            comm.allreduce(np.eye(comm.size)[r][:, None] * [worst[k] for k in names])
            .max(axis=0)
            .tolist(),
            strict=True,
        )
    )
    if r == 0:
        job = os.environ.get("SLURM_JOB_ID", "local")
        Path("logs").mkdir(exist_ok=True)
        Path(f"logs/transfer-same-states-{job}.txt").write_text(
            f"24Mg -> 25Mg 1hw-, the same states on {comm.size} GPUs and one: {worst}\n"
        )
    assert worst["n_j"] < 1e-11
    assert worst["total_rel"] < 1e-11
    assert worst["S"] < 1e-11  # the reduced amplitudes, signs included
    # every Ritz value to rounding: up to 6.7e-10 MeV, 8.5e-12 relative, seen on 4 A100
    # (1.1e-12 on 4 H200): the inner products sum in another order on 4 ranks, and 20 plain
    # Lanczos steps amplify it; totals, S and weights stay at 1e-13 and below
    assert worst["ritz_rel"] < 5e-11
    assert worst["weight"] < 1e-11


def _states_from_rank_0(comm, su, nev: int) -> tuple[np.ndarray, np.ndarray]:
    """The lowest states of rank 0's one-GPU solve, bit for bit on every rank."""
    if comm.rank == 0:
        _, v, j2 = _one_gpu_states(su.basis, su.inter, nev)
    else:
        v, j2 = np.zeros((nev, su.basis.dim)), np.zeros(nev, np.int64)
    return _from_rank_0(comm, v), _from_rank_0(comm, j2.astype(float)).astype(np.int64)


def _channel_differences(got, want) -> dict[str, float]:
    """Largest differences of two channel lists of the same run (inf on any mismatch)."""
    out = {"total_rel": 0.0, "S": 0.0, "ritz": 0.0, "ritz_rel": 0.0, "weight": 0.0}
    if len(got) != len(want) or not want:
        return dict.fromkeys(out, np.inf)
    for g, w in zip(got, want, strict=True):
        if (g.orbit, g.initial, g.jf2) != (w.orbit, w.initial, w.jf2):
            return dict.fromkeys(out, np.inf)
        if np.isnan(w.total):
            if not np.isnan(g.total):
                return dict.fromkeys(out, np.inf)
            continue
        out["total_rel"] = max(out["total_rel"], abs(g.total / w.total - 1))
        out["S"] = max(out["S"], float(np.max(np.abs(g.resolved - w.resolved), initial=0)))
        if g.strength is None or w.strength is None:
            return dict.fromkeys(out, np.inf)
        if len(g.strength.energies) != len(w.strength.energies):
            return dict.fromkeys(out, np.inf)
        d_e = np.abs(g.strength.energies - w.strength.energies)
        d_w = np.abs(g.strength.weights - w.strength.weights) * w.scale
        out["ritz"] = max(out["ritz"], float(d_e.max(initial=0)))
        rel = d_e / np.maximum(1.0, np.abs(w.strength.energies))
        out["ritz_rel"] = max(out["ritz_rel"], float(rel.max(initial=0)))
        out["weight"] = max(out["weight"], float(d_w.max(initial=0)))
    return out


def _host_h(su, v: np.ndarray) -> np.ndarray:
    """H on the rows of ``v`` (this rank's GPU), back on the host."""
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    op = CudaOperator(hamiltonian_tables(su.basis, su.inter))
    return np.asarray(cp.asnumpy(op.matvec(cp.asarray(v))))


# last: it starts a second NCCL communicator (main), as the density command test does
def test_transfer_command_on_several_gpus(comm, monkeypatch, capsys):
    """``srun -n N cosmo-gpu transfer ... --matvec gpu`` prints the one-GPU report on rank 0
    (to the printed digits) and nothing on the other ranks."""
    from cosmo_gpu.cli import main

    argv = ["transfer", "24Mg", "25Mg", "spsdpf", "fsu9", "--parity", "1", "--hw", "0:0"]
    argv += ["--final-hw", "1:1", "--final-parity", "-1", "--initial", "2", "--resolved", "6"]
    argv += ["--steps", "10", "--tol", str(TIGHT), "--matvec", "gpu"]
    tasks = os.environ["SLURM_STEP_NUM_TASKS"]
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS")  # one task: every rank runs on its own GPU
    assert main(argv) == 0
    single = capsys.readouterr().out
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", tasks)
    comm.barrier()
    try:  # an input error exits rank 0 with 2 and the others with 0: no rank may leave alone
        code: int | str | None = main(argv)
    except SystemExit as e:
        code = e.code
    multi = capsys.readouterr()
    if code != 0:
        print(f"rank {comm.rank}: exit {code}: {multi.err[-2000:]}", file=sys.stderr, flush=True)
    # every rank asserts the same collective verdict: a rank that failed alone would leave
    # the next test's collectives while the others wait in a barrier (a deadlock)
    error = ""
    try:
        assert code == 0, multi.err[-2000:]
        if comm.rank == 0:
            _tokens_agree(single, multi.out)
        else:  # only the device line of init_nccl, which every rank prints
            extra = [x for x in multi.out.splitlines() if not x.startswith(f"rank {comm.rank}/")]
            assert extra == [], extra
    except AssertionError as e:
        error = f"rank {comm.rank}: {e}"
    flags = comm.allreduce(np.eye(comm.size)[comm.rank] * float(bool(error)))
    assert not flags.any(), error or f"failed on rank(s) {np.flatnonzero(flags).tolist()}"


def _host_rme(op, su, v: np.ndarray, j2: np.ndarray) -> np.ndarray:
    """``<f||op||i>`` of one device (CPU, the operators module), ``[f, i]``; NaN unreachable."""
    from cosmo_gpu.operators import MatrixCache, State, tensor_rme

    n, cache = len(j2), MatrixCache()
    out = np.zeros((n, n))
    for i in range(n):
        for f in range(n):
            si, sf = State(v[i], su.basis, int(j2[i])), State(v[f], su.basis, int(j2[f]))
            if abs(sf.j2 - si.j2) > op.k2 or sf.j2 + si.j2 < op.k2:
                continue
            try:
                out[f, i] = tensor_rme(op, si, sf, cache)
            except ValueError:
                out[f, i] = np.nan
    return out


@pytest.mark.parametrize(("name", "m2"), [("24Mg", 0), ("25Mg", 1)])
def test_observables_on_the_same_states_match_one_gpu_exactly(comm, name: str, m2: int):
    """``levels --transitions`` on several GPUs, its core on bitwise the one-GPU states:
    the lowest 10 sd-shell states (USDB) of rank 0's GPU scattered into the shards of the
    dealt and renumbered basis; E2, M1, E4 and M3 reduced matrix elements equal the
    one-device ``tensor_rme`` on the same vectors to 1e-11 of the largest, NaN (no
    reachable component) in the same places. Isolates the ladders, the bases at other M
    and the ring from solver noise."""
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.distributed_cuda import _dealt_tables, _maker, _room
    from cosmo_gpu.distributed_observables import reduced_elements
    from cosmo_gpu.distributed_transfer import Side, built_shard
    from cosmo_gpu.operators import e2, electric, m1, magnetic
    from cosmo_gpu.solve import setup_system

    su = setup_system(name, "sd", "usdb", m2=m2)
    v, j2 = _states_from_rank_0(comm, su, 10)
    th, lay, order = _dealt_tables(su.basis, su.inter, comm, idle_ok=True)
    assert not np.array_equal(order, np.arange(len(order)))
    side = Side(su.basis, order, th.dst, lay)
    del th
    sp = su.space
    ops = [
        e2(sp, 1.5, 0.5),
        m1(sp, 1.0, 5.586, 0.0, -3.826),
        electric(sp, 4, 1.5, 0.5),
        magnetic(sp, 3, 1.0, 5.586, 0.0, -3.826),
    ]
    shard = cp.asarray(built_shard(v, su.basis.block_offset, order, lay, comm.rank))
    got = reduced_elements(comm, side, shard, j2, ops, _maker(comm), CupyBackend(), room=_room)
    worst = 0.0
    for g, op in zip(got, ops, strict=True):
        w = _host_rme(op, su, v, j2)
        same_nan = np.array_equal(np.isnan(g), np.isnan(w))
        d = np.nanmax(np.abs(g - w)) / np.nanmax(np.abs(w)) if same_nan else np.inf
        worst = max(worst, float(d))
    worst = float(comm.allreduce(np.eye(comm.size)[comm.rank] * worst).max())
    if comm.rank == 0:
        job = os.environ.get("SLURM_JOB_ID", "local")
        Path("logs").mkdir(exist_ok=True)
        with Path(f"logs/observables-same-states-{job}.txt").open("a") as fh:
            fh.write(f"{name} sd usdb, 10 states on {comm.size} GPUs and one: {worst:.3e}\n")
    assert worst < 1e-11


def test_observables_that_do_not_fit_fail_on_every_rank(comm):
    """One rank short of device memory: the transitions refuse on every rank, before any
    ladder (no rank left waiting in a collective)."""
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.distributed_cuda import _dealt_tables, _maker
    from cosmo_gpu.distributed_observables import reduced_elements
    from cosmo_gpu.distributed_transfer import Side
    from cosmo_gpu.operators import e2
    from cosmo_gpu.solve import setup_system

    su = setup_system("24Mg", "sd", "usdb")
    th, lay, order = _dealt_tables(su.basis, su.inter, comm, idle_ok=True)
    side = Side(su.basis, order, th.dst, lay)
    b0, b1 = lay.blocks(comm.rank)
    width = int(lay.block_offset[b1] - lay.block_offset[b0])
    shard = cp.zeros((2, width))
    with pytest.raises(RuntimeError, match="transition run's vectors need .* on rank 1"):
        reduced_elements(
            comm, side, shard, [4, 4], [e2(su.space, 1.5, 0.5)], _maker(comm), CupyBackend(),
            room=lambda: 1e3 if comm.rank == 1 else 1e15,
        )  # fmt: skip


def test_shards_compacted_through_the_host_when_the_copy_does_not_fit(comm, monkeypatch):
    """The eigenvector rows leave the Lanczos basis through the host when a device copy does
    not fit beside it (a 56Fe production run ran out of memory there): the same transitions
    as the device copy, bit for bit."""
    import cosmo_gpu.distributed_cuda as dc
    from cosmo_gpu.operators import e2, m1
    from cosmo_gpu.solve import setup_system

    su = setup_system("24Mg", "sd", "usdb")
    ops = [e2(su.space, 1.5, 0.5), m1(su.space, 1.0, 5.586, 0.0, -3.826)]
    opts = SolverOptions(tol=TIGHT)
    dev = dc.solve_with_observables(su.basis, su.inter, 6, ops, opts, comm=comm)
    asked: list[int] = []

    def no_room(nbytes: int) -> bool:
        asked.append(nbytes)
        return False

    monkeypatch.setattr(dc, "_copy_fits", no_room)
    host = dc.solve_with_observables(su.basis, su.inter, 6, ops, opts, comm=comm)
    assert asked  # the host route was taken
    sol = dc.solve_sharded(su.basis, su.inter, 6, opts, comm=comm)
    width = sol.layout.width(comm.rank)
    assert sol.vectors.shape == (6, width)
    assert sol.vectors.dtype == np.float64
    assert sol.vectors.flags.c_contiguous
    assert sol.vectors.base is None  # its own memory, not a view of the Lanczos basis
    assert dev.reduced is not None
    assert host.reduced is not None
    for a, b in zip(dev.reduced, host.reduced, strict=True):
        np.testing.assert_array_equal(a, b)


def test_observables_failure_keeps_the_solve(comm, monkeypatch):
    """A rank short of memory for the transitions: the levels come back on every rank, with
    the refusal in ``reduced_note`` (``levels`` prints both and exits 1)."""
    import cosmo_gpu.distributed_cuda as dc
    from cosmo_gpu.operators import e2
    from cosmo_gpu.solve import setup_system

    su = setup_system("24Mg", "sd", "usdb")
    real = dc._room
    monkeypatch.setattr(dc, "_room", lambda: 1e3 if comm.rank == 1 else real())
    lev = dc.solve_with_observables(
        su.basis, su.inter, 4, [e2(su.space, 1.5, 0.5)], SolverOptions(tol=TIGHT), comm=comm
    )
    assert lev.converged
    assert lev.reduced is None
    assert lev.reduced_note is not None
    assert "need" in lev.reduced_note
    assert "on rank 1" in lev.reduced_note


def test_levels_transitions_on_several_gpus(comm, monkeypatch, capsys):
    """``srun -n N cosmo-gpu levels ... --transitions E2 M1 --moments`` prints the one-GPU
    transition blocks on rank 0 (to the printed digits) and nothing on the other ranks."""
    from cosmo_gpu.cli import main

    argv = ["levels", "24Mg", "sd", "usdb", "-n", "8", "--transitions", "E2", "M1"]
    argv += ["--moments", "--b", "A", "--wu", "--tol", str(TIGHT), "--matvec", "gpu"]
    tasks = os.environ["SLURM_STEP_NUM_TASKS"]
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS")
    assert main(argv) == 0
    single = capsys.readouterr().out
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", tasks)
    comm.barrier()
    try:
        code: int | str | None = main(argv)
    except SystemExit as e:
        code = e.code
    multi = capsys.readouterr()
    if code != 0:
        print(f"rank {comm.rank}: exit {code}: {multi.err[-2000:]}", file=sys.stderr, flush=True)
    error = ""
    try:
        assert code == 0, multi.err[-2000:]
        if comm.rank == 0:
            # the transition blocks (the level table's T column needs the vectors on one GPU)
            def blocks(text: str) -> str:
                return "# 24Mg B(E2)" + text.partition("# 24Mg B(E2)")[2]

            assert "mu" in blocks(multi.out)
            _tokens_agree(blocks(single), blocks(multi.out))
        else:
            extra = [x for x in multi.out.splitlines() if not x.startswith(f"rank {comm.rank}/")]
            assert extra == [], extra
    except AssertionError as e:
        error = f"rank {comm.rank}: {e}"
    flags = comm.allreduce(np.eye(comm.size)[comm.rank] * float(bool(error)))
    assert not flags.any(), error or f"failed on rank(s) {np.flatnonzero(flags).tolist()}"
