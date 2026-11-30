"""Multi-GPU checks, one rank per GPU; skipped unless run under ``srun`` with several tasks.

Every rank runs the same tests in the same order (the tests are collectives). Run with
``slurm/dist_tests.sb``, e.g. ``sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/dist_tests.sb``
from cosmo_gpu/.
"""

from __future__ import annotations

import os
from pathlib import Path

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
    from cosmo_gpu.onthefly_cuda import hamiltonian_cuda

    basis, inter = _system(spec)
    X = np.random.default_rng(11).standard_normal((nvec, basis.dim))
    ref = cp.asnumpy(hamiltonian_cuda(basis, inter).matvec(cp.asarray(X)))
    op, layout = _dist_h(comm, basis, inter)
    a, w = layout.start(comm.rank), layout.width(comm.rank)
    y = op.matvec(cp.ascontiguousarray(cp.asarray(X[:, a : a + w])))
    Y = _gather(comm, layout, y)
    assert float(np.max(np.abs(Y - ref)) / np.max(np.abs(ref))) < 1e-13
    y2 = op.matvec(cp.ascontiguousarray(cp.asarray(X[:, a : a + w])))
    assert bool(cp.all(y2 == y))  # deterministic


def test_distributed_solve_matches_single_gpu_and_is_deterministic(comm):
    from cosmo_gpu.backend_cupy import CupyBackend
    from cosmo_gpu.distributed_cuda import solve_distributed
    from cosmo_gpu.lanczos import block_lanczos
    from cosmo_gpu.onthefly import j_expectation
    from cosmo_gpu.onthefly_cuda import hamiltonian_cuda, jplus_cuda

    basis, inter = _system(MG24)
    res = block_lanczos(hamiltonian_cuda(basis, inter).matvec, basis.dim, 10, CupyBackend())
    single_spins = j_expectation(res.eigenvectors, jplus_cuda(basis), basis.m2)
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


KSHELL_LARGE = ["24Mg_1-3hw-", "52Fe_kb3g", "54Fe_kb3g"]  # too large for the CPU tests


@pytest.mark.slow
@pytest.mark.parametrize("name", KSHELL_LARGE)
def test_large_case_matches_kshell(comm, name: str):
    """Multi-GPU energies against KSHELL on the same .snt, to 1e-8 MeV (lowest 8 of 10)."""
    import json

    from cosmo_gpu.basis import build_basis
    from cosmo_gpu.cli import load_interaction
    from cosmo_gpu.distributed_cuda import solve_distributed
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
F72 = "0f5,1p3,1p1:pn:0:2"  # at most two nucleons outside 0f7/2


def test_warm_start_from_truncation_and_vectors(comm, tmp_path_factory):
    from cosmo_gpu.distributed_cuda import solve_distributed
    from cosmo_gpu.onthefly_cuda import hamiltonian_cuda

    basis, inter = _system(CR48)
    out = _shared_dir(comm, tmp_path_factory, "vectors")
    cold = solve_distributed(basis, inter, 6, SolverOptions(tol=1e-9), comm=comm)
    warm = solve_distributed(
        basis,
        inter,
        6,
        SolverOptions(tol=1e-9, start_rejections=(F72,)),
        RunOptions(vectors=out),
        comm,
    )
    assert warm.converged
    np.testing.assert_allclose(warm.energies, cold.energies, atol=1e-9)
    # reassemble the shards and check them as eigenvectors of the single-GPU H
    from cosmo_gpu.distributed import read_vectors

    lay = np.load(out / "layout.npz")
    full = read_vectors(out, basis.block_offset)  # back in the built block order
    hy = cp.asnumpy(hamiltonian_cuda(basis, inter).matvec(cp.asarray(full)))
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
    from cosmo_gpu import distributed_cuda as dc

    def few(t):
        cost = np.zeros(t.dst.n_blocks)
        cost[: comm.size - 1] = 1.0
        return cost

    monkeypatch.setattr(dc, "block_costs", few)
    basis, inter = _system(MG24)
    with pytest.raises(
        RuntimeError, match=f"{comm.size} GPUs for {comm.size - 1} blocks with work"
    ):
        dc.solve_distributed(basis, inter, 4, SolverOptions(), RunOptions(), comm)


def test_failure_on_one_rank_raises_on_every_rank(comm, monkeypatch):
    """The warm start failing on rank 1 only: every rank raises the same error (no hang)."""
    from cosmo_gpu import distributed_cuda as dc
    from cosmo_gpu.start_vectors import window_start as real

    def flaky(*args, **kw):
        if comm.rank == 1:
            raise MemoryError("injected on rank 1")
        return real(*args, **kw)

    monkeypatch.setattr(dc, "window_start", flaky)
    basis, inter = _system(CR48)
    with pytest.raises(RuntimeError, match=r"the warm start failed on rank\(s\) \[1\]"):
        dc.solve_distributed(basis, inter, 6, SolverOptions(start_rejections=(F72,)), comm=comm)


def test_resume_with_nothing_to_resume_keeps_the_warm_start(comm, tmp_path_factory, monkeypatch):
    """--resume on a directory without a usable generation starts from the warm-start window."""
    from cosmo_gpu import distributed_cuda as dc

    calls: list[int] = []
    from cosmo_gpu.start_vectors import window_start as real

    def counted(*args, **kw):
        calls.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(dc, "window_start", counted)
    shared = _shared_dir(comm, tmp_path_factory, "resume-warm")
    basis, inter = _system(CR48)
    res = dc.solve_distributed(
        basis,
        inter,
        6,
        SolverOptions(tol=1e-9, start_rejections=(F72,)),
        RunOptions(shared, True, 3600.0),
        comm,
    )
    assert res.converged
    assert calls == [1]
    assert not list(shared.glob("*.lock"))  # released when the solve ended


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
    lo = build_basis(space, 12, 12, 0, 1, make_truncation(space, 12, 12, (0, 0)))
    hi = build_basis(space, 12, 13, 1, -1, make_truncation(space, 12, 13, (1, 1)))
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
    op, _ = distributed_cuda_operator(t, comm, s_lay, d_lay)
    a, w = s_lay.start(comm.rank), s_lay.width(comm.rank)
    y = op.matvec(cp.ascontiguousarray(cp.asarray(X[:, a : a + w])))
    got = _gather(comm, d_lay, y)
    assert float(np.max(np.abs(got - want)) / np.max(np.abs(want))) < 1e-13


def test_distributed_one_nucleon_matches_single_gpu(comm):
    """24Mg 0hw+ -> 25Mg 1hw- (spsdpf) neutron addition from the 24Mg ground state on all
    ranks: pivots, J split, strength functions; totals and Lanczos energies as on one GPU."""
    from cosmo_gpu.backend_cupy import CupyBackend
    from cosmo_gpu.basis import build_basis
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.distributed import DistributedBackend, cost_layout
    from cosmo_gpu.distributed_cuda import distributed_cuda_operator
    from cosmo_gpu.lanczos import block_lanczos
    from cosmo_gpu.modelspace import load_model_space
    from cosmo_gpu.one_nucleon import one_nucleon_strength
    from cosmo_gpu.onthefly_cuda import CudaOperator, hamiltonian_cuda
    from cosmo_gpu.operator_tables import hamiltonian_tables
    from cosmo_gpu.truncation import make_truncation

    space = load_model_space("spsdpf")
    lo = build_basis(space, 12, 12, 0, 1, make_truncation(space, 12, 12, (0, 0)))
    hi = build_basis(space, 12, 13, 1, -1, make_truncation(space, 12, 13, (1, 1)))
    _, inter = _system(MG24)
    gs = block_lanczos(hamiltonian_cuda(lo, inter).matvec, lo.dim, 1, CupyBackend())
    psi = cp.asnumpy(gs.eigenvectors)
    tj = j2_interaction(space)
    single = one_nucleon_strength(
        lo,
        hi,
        False,
        cp.asarray(psi),
        np.array([0]),
        lambda t: CudaOperator(t).matvec,
        hamiltonian_cuda(hi, inter).matvec,
        hamiltonian_cuda(hi, tj).matvec,
        CupyBackend(),
        initial_j2_matvec=hamiltonian_cuda(lo, tj).matvec,
        n_steps=20,
    )
    th_lo, th_hi = hamiltonian_tables(lo, inter), hamiltonian_tables(hi, inter)
    s_lay, d_lay = cost_layout(th_lo, comm.size), cost_layout(th_hi, comm.size)
    h, _ = distributed_cuda_operator(th_hi, comm, d_lay, d_lay)
    j2, _ = distributed_cuda_operator(hamiltonian_tables(hi, tj), comm, d_lay, d_lay)
    j2_lo, _ = distributed_cuda_operator(hamiltonian_tables(lo, tj), comm, s_lay, s_lay)
    a, w = s_lay.start(comm.rank), s_lay.width(comm.rank)
    dist = one_nucleon_strength(
        lo,
        hi,
        False,
        cp.ascontiguousarray(cp.asarray(psi[:, a : a + w])),
        np.array([0]),
        lambda t: distributed_cuda_operator(t, comm, s_lay, d_lay)[0].matvec,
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
    from cosmo_gpu.plan import CONTEXT_BYTES, layout, option

    basis, inter = _system(MG24)
    lay = layout(hamiltonian_counts(basis, inter), jplus_counts(basis), comm.size)
    cp.get_default_memory_pool().free_all_blocks()  # earlier tests' cached blocks
    res = solve_distributed(basis, inter, 10, comm=comm)
    assert round(res.info["device_table_mb"] * 1e6) == round(lay.table_bytes[comm.rank])
    predicted = option(lay, 1e12, 10, basis.dim, 4).peak_bytes - CONTEXT_BYTES
    peaks = np.zeros(comm.size)
    peaks[comm.rank] = res.info["peak_device_gb"] * 1e9
    worst = float(comm.allreduce(peaks).max())  # the worst rank, as the prediction
    assert worst <= predicted <= 1.2 * worst, (predicted, worst)
