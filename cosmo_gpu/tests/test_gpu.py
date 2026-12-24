"""GPU checks; skipped unless CuPy is installed and sees a device (``uv sync --extra gpu``).

Run on GPU nodes with ``slurm/gpu_tests.sb``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    HAS_DEVICE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # no driver or no device
    HAS_DEVICE = False

pytestmark = pytest.mark.skipif(not HAS_DEVICE, reason="no CUDA device")

from cosmo_gpu.lanczos import SolverOptions  # noqa: E402

from .systems import (  # noqa: E402
    KSHELL_REF,
    REF_CASES,
    SNT,
    build_system,
    ref_case,
    ref_scale,
    rel_error,
    spec_system,
    system,
)
from .systems import REF_TOL as TOL  # noqa: E402


def _cuda_op(name: str):
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    basis, inter, _ = ref_case(name)
    return CudaOperator(hamiltonian_tables(basis, inter))


@pytest.mark.parametrize("name", REF_CASES)
def test_cuda_matches_frozen_references(name: str):
    _, _, ref = ref_case(name)
    Y = cp.asnumpy(_cuda_op(name).matvec(cp.asarray(ref["X"])))
    assert rel_error(Y, ref["Y"], ref_scale(name)) < TOL


@pytest.mark.parametrize("name", REF_CASES)
def test_cuda_source_chunks_and_destination_range(name: str):
    basis, _, ref = ref_case(name)
    op = _cuda_op(name)
    X = cp.asarray(ref["X"])
    Y = cp.full(ref["Y"].shape, np.nan)
    cuts = np.linspace(0, basis.n_blocks, 4).astype(int)
    for k in range(3):
        s0, s1 = int(cuts[k]), int(cuts[k + 1])
        lo, hi = basis.block_offset[s0], basis.block_offset[s1]
        op.apply(cp.ascontiguousarray(X[:, lo:hi]), Y, src_range=(s0, s1), accumulate=k > 0)
    assert rel_error(cp.asnumpy(Y), ref["Y"], ref_scale(name)) < TOL
    d0, d1 = basis.n_blocks // 3, 2 * basis.n_blocks // 3
    Y2 = cp.full(ref["Y"].shape, 7.0)
    op.apply(X, Y2, dst_range=(d0, d1))
    Y2h = cp.asnumpy(Y2)
    lo, hi = basis.block_offset[d0], basis.block_offset[d1]
    assert rel_error(Y2h[:, lo:hi], ref["Y"][:, lo:hi], ref_scale(name)[:, lo:hi]) < TOL
    assert np.all(Y2h[:, :lo] == 7.0)
    assert np.all(Y2h[:, hi:] == 7.0)


@pytest.mark.parametrize("name", ["25Mg", "20Ne_1hw-"])
def test_cuda_matches_cpu_kernel_and_is_deterministic(name: str):
    from cosmo_gpu.onthefly import hamiltonian_operator
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    s = system(name)
    X = np.random.default_rng(11).standard_normal((4, s.basis.dim))
    cpu = hamiltonian_operator(s.basis, s.inter).matvec(X)
    op = CudaOperator(hamiltonian_tables(s.basis, s.inter))
    g1 = op.matvec(cp.asarray(X))
    g2 = op.matvec(cp.asarray(X))
    assert bool(cp.all(g1 == g2))
    assert float(np.max(np.abs(cp.asnumpy(g1) - cpu)) / np.max(np.abs(cpu))) < 1e-13


def test_cuda_jplus_matches_stored():
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import jplus_tables

    from .reference import jplus_csr

    s = build_system("25Mg")
    X = np.random.default_rng(12).standard_normal((2, s.basis.dim))
    ref, _ = jplus_csr(s.basis)
    got = cp.asnumpy(CudaOperator(jplus_tables(s.basis)).matvec(cp.asarray(X)))
    want = np.asarray((ref @ X.T).T)
    assert float(np.max(np.abs(got - want)) / np.max(np.abs(want))) < 1e-13


@pytest.mark.parametrize("kind_name", ["CREATE_N", "ANNIHILATE_P", "CX_PN"])
def test_cuda_transfer_matches_cpu(kind_name: str):
    """Rectangular tables (A to A +- 1, parity-changing, truncated) in the CUDA kernel."""
    from cosmo_gpu import operator_tables as ot
    from cosmo_gpu.basis import build_basis
    from cosmo_gpu.modelspace import load_model_space
    from cosmo_gpu.onthefly import OnTheFlyOperator
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.truncation import make_truncation

    kind = getattr(ot, kind_name)
    space = load_model_space("spsdpf")
    z, n = 10, 10  # 20Ne in a coreless space, 0hw+ to 1hw-: the terms must change parity
    src = build_basis(space, z, n, m2=0, parity=1, truncation=make_truncation(space, z, n, (0, 0)))
    dz, dn = ot.TRANSFER_DELTA[kind]
    z2, n2 = z + dz, n + dn
    trunc = make_truncation(space, z2, n2, (1, 1))
    dst = build_basis(space, z2, n2, m2=1 if dz + dn else 0, parity=-1, truncation=trunc)
    rng = np.random.default_rng(3)
    par = space.orbit_parity[space.morb_orbit]
    odd, even = np.flatnonzero(par < 0), np.flatnonzero(par > 0)
    c, a = rng.choice(odd, 40), rng.choice(even if kind == ot.CX_PN else odd, 40)
    t = ot.transfer_tables(dst, src, kind, c, a, rng.standard_normal(40))
    X = rng.standard_normal((4, src.dim))
    want = OnTheFlyOperator(t).matvec(X)
    assert float(np.abs(want).max()) > 0.1  # a nonzero operator
    got = cp.asnumpy(CudaOperator(t).matvec(cp.asarray(X)))
    assert float(np.max(np.abs(got - want)) / np.max(np.abs(want))) < 1e-13


def test_one_nucleon_on_the_gpu_equals_cpu():
    """Pivots, J split, strength functions and resolved amplitudes on the device."""
    from cosmo_gpu.backend import NumpyBackend
    from cosmo_gpu.backend_cuda import CupyBackend
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.one_nucleon import one_nucleon_strength
    from cosmo_gpu.onthefly import OnTheFlyOperator, hamiltonian_operator
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    from .reference_spectroscopy import all_states

    lo, hi = build_system("20Ne"), build_system("21Ne")
    a, b = all_states(lo.basis, lo.inter), all_states(hi.basis, hi.inter)
    ji2, jf2 = np.rint(2 * a.spins[:2]).astype(np.int64), np.rint(2 * b.spins[:6]).astype(np.int64)
    j2i = j2_interaction(hi.basis.space)
    cpu = one_nucleon_strength(
        hi.basis,
        lo.basis,
        False,
        a.vectors[:2],
        ji2,
        lambda t: OnTheFlyOperator(t).matvec,
        hamiltonian_operator(hi.basis, hi.inter).matvec,
        hamiltonian_operator(hi.basis, j2i).matvec,
        NumpyBackend(),
        initial_j2_matvec=hamiltonian_operator(lo.basis, j2i).matvec,
        n_steps=10,
        final=b.vectors[:6],
        final_j2=jf2,
    )
    gpu = one_nucleon_strength(
        hi.basis,
        lo.basis,
        False,
        cp.asarray(a.vectors[:2]),
        ji2,
        lambda t: CudaOperator(t).matvec,
        CudaOperator(hamiltonian_tables(hi.basis, hi.inter)).matvec,
        CudaOperator(hamiltonian_tables(hi.basis, j2i)).matvec,
        CupyBackend(),
        initial_j2_matvec=CudaOperator(hamiltonian_tables(lo.basis, j2i)).matvec,
        n_steps=10,
        final=cp.asarray(b.vectors[:6]),
        final_j2=jf2,
    )
    assert len(cpu) == len(gpu)
    for c, g in zip(cpu, gpu, strict=True):
        assert (c.orbit, c.initial, c.jf2) == (g.orbit, g.initial, g.jf2)
        assert g.total == pytest.approx(c.total, rel=1e-12)
        np.testing.assert_allclose(g.resolved, c.resolved, rtol=0, atol=1e-11)
        assert g.strength is not None
        assert c.strength is not None
        np.testing.assert_allclose(g.strength.energies, c.strength.energies, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("nucleus", "space", "ham", "parity", "hw"),
    [("24Mg", "sd", "usdb", 1, None), ("20Ne", "spsdpf", "fsu9", -1, (1, 1))],
)
def test_compute_levels_gpu_equals_cpu(nucleus, space, ham, parity, hw):
    from cosmo_gpu.solve import compute_levels

    kw = {"nev": 6, "parity": parity, "hw": hw, "solver": SolverOptions(tol=1e-10)}
    a = compute_levels(nucleus, space, ham, matvec="auto", **kw)
    b = compute_levels(nucleus, space, ham, matvec="gpu", **kw)
    np.testing.assert_allclose(b.energies, a.energies, atol=1e-10)
    np.testing.assert_allclose(b.spins, a.spins, atol=1e-8)
    assert a.isospins is not None
    assert b.isospins is not None
    np.testing.assert_allclose(b.isospins, a.isospins, atol=1e-8)
    assert isinstance(b.vectors, np.ndarray)
    X = np.random.default_rng(13).standard_normal((2, a.basis.dim))
    assert float(np.max(np.abs(b.matvec(X) - a.matvec(X)))) < 1e-10


@pytest.mark.slow
def test_48cr_on_gpu_matches_kshell():
    import json

    from cosmo_gpu.solve import compute_levels

    rec = json.loads(KSHELL_REF.read_text())["48Cr"]
    snt = SNT / rec["snt"]
    lev = compute_levels(
        "48Cr", None, None, nev=10, matvec="gpu", solver=SolverOptions(tol=1e-10), snt=snt
    )
    assert lev.basis.dim == rec["dimension"]
    np.testing.assert_allclose(lev.energies, rec["energies"], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(np.rint(2 * lev.spins).astype(int), rec["jj"])


LAUNCHES: dict[str, dict[str, Any]] = {
    "default": {},
    "t128_mb6": {"threads": 128, "min_blocks": 6},
}


@pytest.mark.parametrize("launch", list(LAUNCHES))
@pytest.mark.parametrize("name", REF_CASES)
def test_launch_configurations_match_references(name: str, launch: str):
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    basis, inter, ref = ref_case(name)
    op = CudaOperator(hamiltonian_tables(basis, inter), **LAUNCHES[launch])
    X = cp.asarray(ref["X"])
    Y1 = op.matvec(X)
    Y2 = op.matvec(X)
    assert bool(cp.all(Y1 == Y2))
    assert rel_error(cp.asnumpy(Y1), ref["Y"], ref_scale(name)) < TOL
    # split sources
    Y = cp.full(ref["Y"].shape, np.nan)
    cuts = np.linspace(0, basis.n_blocks, 3).astype(int)
    for k in range(2):
        s0, s1 = int(cuts[k]), int(cuts[k + 1])
        lo, hi = basis.block_offset[s0], basis.block_offset[s1]
        op.apply(cp.ascontiguousarray(X[:, lo:hi]), Y, src_range=(s0, s1), accumulate=k > 0)
    assert rel_error(cp.asnumpy(Y), ref["Y"], ref_scale(name)) < TOL


def test_pn_task_with_two_identity_jumps_is_refused():
    """The kernel has no branch for it; build_tasks never emits one, so construction refuses."""
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    s = build_system("25Mg")
    t = hamiltonian_tables(s.basis, s.inter)
    k = int(np.flatnonzero(t.task_kind == 0)[0])
    pj, nj = t.task_pjump.copy(), t.task_njump.copy()
    pj[k] = nj[k] = -1
    with pytest.raises(ValueError, match="identity proton and neutron"):
        CudaOperator(dataclasses.replace(t, task_pjump=pj, task_njump=nj))


@pytest.mark.parametrize("nvec", [1, 8])
def test_default_kernel_other_block_sizes(nvec: int):
    """Wider blocks fall back to the uncapped launch; results are unchanged."""
    from cosmo_gpu.onthefly import hamiltonian_operator
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    s = system("20Ne_1hw-")
    X = np.random.default_rng(21).standard_normal((nvec, s.basis.dim))
    cpu = hamiltonian_operator(s.basis, s.inter).matvec(X)
    gpu = cp.asnumpy(CudaOperator(hamiltonian_tables(s.basis, s.inter)).matvec(cp.asarray(X)))
    assert float(np.max(np.abs(gpu - cpu)) / np.max(np.abs(cpu))) < 1e-13


@pytest.mark.parametrize(("chunk", "span"), [(7, 120), (1 << 26, (1 << 31) - 1)])
def test_backend_gemms_in_pieces(monkeypatch, chunk: int, span: int):
    """Products split by rows and columns equal NumPy's, on whole blocks and column slices."""
    from cosmo_gpu import backend_cuda
    from cosmo_gpu.backend import NumpyBackend

    monkeypatch.setattr(backend_cuda, "COL_CHUNK", chunk)
    monkeypatch.setattr(backend_cuda, "MAX_SPAN", span)  # 120: groups of 3 rows of 50
    be, ref = backend_cuda.CupyBackend(), NumpyBackend()
    rng = np.random.default_rng(3)
    V = rng.standard_normal((9, 50))
    w = rng.standard_normal((4, 50))
    C = rng.standard_normal((4, 9))
    Vd, wd = cp.asarray(V), cp.asarray(w)
    np.testing.assert_allclose(be.inner(Vd, wd), ref.inner(V, w), rtol=1e-13)
    np.testing.assert_allclose(be.inner(Vd[:3, 5:41], wd[:, 5:41]), V[:3, 5:41] @ w[:, 5:41].T)
    np.testing.assert_allclose(cp.asnumpy(be.combine(C, Vd)), C @ V, rtol=1e-13)
    np.testing.assert_allclose(
        cp.asnumpy(be.combine(C[:, :5], Vd[:5, 3:30])), C[:, :5] @ V[:5, 3:30]
    )
    out = wd.copy()
    be.subtract_combine(out, C, Vd)
    np.testing.assert_allclose(cp.asnumpy(out), w - C @ V, rtol=1e-12)
    part = Vd.copy()
    be.subtract_combine(part[:4, 10:40], C[:, :4], Vd[4:8, 10:40])  # strided rows in place
    want = V.copy()
    want[:4, 10:40] -= C[:, :4] @ V[4:8, 10:40]
    np.testing.assert_allclose(cp.asnumpy(part), want, rtol=1e-12)
    into = cp.empty((4, 50))
    be.combine_into(into, C, Vd)
    np.testing.assert_allclose(cp.asnumpy(into), C @ V, rtol=1e-13)


def test_planned_device_bytes_equal_the_upload():
    """TableCounts.device_bytes is exactly what CudaOperator uploads: the whole operator, and
    one rank's destination blocks with the task list split by source owner."""
    from cosmo_gpu.distributed import deal_blocks, dealt_order, permute_tables, restrict_tables
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import (
        hamiltonian_counts,
        hamiltonian_tables,
        jplus_counts,
        jplus_tables,
    )

    s = spec_system(("24Mg", "spsdpf", "fsu9", -1, (1, 1)))
    basis, inter = s.basis, s.inter
    t, c = hamiltonian_tables(basis, inter), hamiltonian_counts(basis, inter)
    assert CudaOperator(t).device_bytes == c.device_bytes()
    assert CudaOperator(jplus_tables(basis)).device_bytes == jplus_counts(basis).device_bytes()
    n = 4
    order, bounds = dealt_order(t, n)
    owner = deal_blocks(c.block_cost, n)
    tp = permute_tables(t, order)
    for r in range(n):
        op = CudaOperator(
            restrict_tables(tp, int(bounds[r]), int(bounds[r + 1])),
            dst_blocks=(int(bounds[r]), int(bounds[r + 1])),
            src_bounds=bounds,
        )
        assert op.device_bytes == c.device_bytes(np.flatnonzero(owner == r), n_source_chunks=n)
    # each rank's own tables (same-species rows of its blocks only), as the multi-GPU solve
    # builds them: the upload equals the per-rank count, Sn (nn only) and a pn space alike
    from cosmo_gpu.distributed import own_blocks
    from cosmo_gpu.solve import setup_system

    for su in (setup_system("108Sn", "jj55pn", "sn100pn", parity=1), s):
        b_, i_ = su.basis, su.inter
        c = hamiltonian_counts(b_, i_)
        order, bounds = dealt_order(hamiltonian_tables(b_, i_), n)
        for r in range(n):
            mine = own_blocks(order, bounds, r)
            tp = permute_tables(hamiltonian_tables(b_, i_, own=mine), order)
            op = CudaOperator(
                restrict_tables(tp, int(bounds[r]), int(bounds[r + 1])),
                dst_blocks=(int(bounds[r]), int(bounds[r + 1])),
                src_bounds=bounds,
            )
            assert op.device_bytes == c.device_bytes(mine, n_source_chunks=n, own=True)


def test_apply_refuses_bad_output_and_skips_empty_blocks():
    """``y`` is written in place by the kernel: a float32 or strided ``y`` was written as raw
    float64 memory; zero vectors launched a kernel compiled for NVEC = 0 (review of Nov 29,
    2026)."""
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    s = build_system("25Mg")
    op = CudaOperator(hamiltonian_tables(s.basis, s.inter))
    D = s.basis.dim
    x = cp.ones((2, D))
    with pytest.raises(ValueError, match="float64"):
        op.apply(x, cp.zeros((2, D), dtype=cp.float32))
    with pytest.raises(ValueError, match="C-contiguous"):
        op.apply(x, cp.zeros((D, 2)).T)
    with pytest.raises(ValueError, match="2-D"):
        op.apply(x[0], cp.zeros(D))
    y = cp.zeros((0, D))
    op.apply(cp.zeros((0, D)), y)  # no launch, no error
    assert op.matvec(cp.zeros((0, D))).shape == (0, D)
    with pytest.raises(ValueError, match="multiple of 32"):
        CudaOperator(hamiltonian_tables(s.basis, s.inter), threads=100)


def test_restricted_matvec_zeroes_rows_it_does_not_own():
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    s = build_system("25Mg")
    t = hamiltonian_tables(s.basis, s.inter)
    d0, d1 = s.basis.n_blocks // 3, 2 * s.basis.n_blocks // 3
    full = cp.asnumpy(CudaOperator(t).matvec(cp.ones((1, s.basis.dim))))
    part = cp.asnumpy(CudaOperator(t, dst_blocks=(d0, d1)).matvec(cp.ones((1, s.basis.dim))))
    lo, hi = s.basis.block_offset[d0], s.basis.block_offset[d1]
    np.testing.assert_array_equal(part[:, lo:hi], full[:, lo:hi])
    assert np.all(part[:, :lo] == 0.0)
    assert np.all(part[:, hi:] == 0.0)


def test_isospin_on_gpu_equals_cpu():
    """``<T-T+>`` on the device (the GPU solve path) equals the CPU kernel's; T per level too."""
    from cosmo_gpu.isospin import t_lowering_raising
    from cosmo_gpu.solve import _expectation, compute_levels

    lev = compute_levels("22Na", "sd", "usdb", nev=6, matvec="gpu", solver=SolverOptions(tol=1e-10))
    assert lev.vectors is not None
    assert lev.isospins is not None
    np.testing.assert_allclose(2 * lev.isospins, [0, 0, 2, 0, 0, 0], atol=1e-6)
    X = np.random.default_rng(17).standard_normal((3, lev.basis.dim))
    t_op = t_lowering_raising(lev.basis.space)
    gpu = _expectation(lev.basis, X, t_op, True)
    cpu = _expectation(lev.basis, X, t_op, False)
    np.testing.assert_allclose(gpu, cpu, rtol=1e-12)


def test_formula_terms_on_gpu_equal_cpu():
    """Coulomb (pp only: pp and nn tables differ) and Q.Q added to usdb: GPU solve = CPU."""
    from cosmo_gpu.solve import FormulaTerms, compute_levels

    terms = FormulaTerms(coulomb=0.8, qq=0.05)
    kw: dict[str, Any] = {"nev": 6, "terms": terms, "solver": SolverOptions(tol=1e-10)}
    a = compute_levels("24Mg", "sd", "usdb", matvec="auto", **kw)
    b = compute_levels("24Mg", "sd", "usdb", matvec="gpu", **kw)
    plain = compute_levels("24Mg", "sd", "usdb", matvec="auto", nev=6)
    np.testing.assert_allclose(b.energies, a.energies, atol=1e-10)
    np.testing.assert_allclose(b.spins, a.spins, atol=1e-8)
    X = np.random.default_rng(19).standard_normal((2, a.basis.dim))
    assert float(np.max(np.abs(b.matvec(X) - a.matvec(X)))) < 1e-10
    assert float(np.max(np.abs(a.matvec(X) - plain.matvec(X)))) > 1.0  # the terms are in


def _density(nucleus: str, gpu: bool, by_j: bool, **kw: Any):
    """Density quadrature of an sd nucleus (USDB) on the GPU or the CPU kernel."""
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.level_density import basis_j2_range, stochastic_quadrature
    from cosmo_gpu.operator_tables import hamiltonian_tables
    from cosmo_gpu.solve import device

    s = build_system(nucleus)
    make, backend, _ = device(gpu)
    h = make(hamiltonian_tables(s.basis, s.inter)).matvec
    jp = None
    if by_j:
        jp = (
            make(hamiltonian_tables(s.basis, j2_interaction(s.space))).matvec,
            basis_j2_range(s.basis),
        )
    return s, stochastic_quadrature(h, s.basis.dim, backend=backend, j_projection=jp, **kw)


@pytest.mark.parametrize("nucleus", ["20Ne", "22Na"])
@pytest.mark.parametrize("by_j", [False, True])
def test_density_on_gpu_equals_cpu(nucleus: str, by_j: bool):
    """The device-native quadrature (pivots drawn on the host, H and J^2 on the GPU) equals the
    CPU kernel's: Ritz values for short runs, moments for longer ones (rounding moves the
    unconverged Ritz values of long plain runs and of J parts, not the moments)."""
    for steps in (15, 120):
        kw: dict[str, Any] = {"n_pivots": 6, "n_steps": steps, "block": 4, "seed": 2}
        s, gpu = _density(nucleus, True, by_j, **kw)
        _, cpu = _density(nucleus, False, by_j, **kw)
        assert [(q.pivot, q.two_j, len(q.energies)) for q in gpu] == [
            (q.pivot, q.two_j, len(q.energies)) for q in cpu
        ]
        for g, c in zip(gpu, cpu, strict=True):
            assert g.weights.sum() == pytest.approx(c.weights.sum(), rel=1e-11)
            if steps == 15 and not by_j:
                np.testing.assert_allclose(g.energies, c.energies, rtol=0, atol=1e-10)
            for m in range(10):
                mom = [float(np.sum(q.weights * (q.energies / 40.0) ** m)) for q in (g, c)]
                assert mom[0] == pytest.approx(mom[1], rel=1e-10, abs=1e-12 * s.basis.dim)


def test_density_command_on_gpu(tmp_path):
    """``density --matvec gpu`` writes the CPU run's quadrature; the device peak stays within
    the planned vectors and tables (``plan.density_vector_bytes``)."""
    from cosmo_gpu.cli import main
    from cosmo_gpu.plan import density_vector_bytes

    argv = ["density", "22Na", "sd", "usdb", "--pivots", "8", "--steps", "15", "--block", "4"]
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    assert main([*argv, "--out", str(tmp_path / "cpu")]) == 0
    assert main([*argv, "--out", str(tmp_path / "gpu"), "--matvec", "gpu"]) == 0
    peak = pool.total_bytes()  # the pool keeps what the run held at most (freed, cached)
    a = np.loadtxt(tmp_path / "cpu" / "density_quadrature.csv", delimiter=",", skiprows=1)
    b = np.loadtxt(tmp_path / "gpu" / "density_quadrature.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(a[:, :3], b[:, :3])
    np.testing.assert_allclose(b[:, 3], a[:, 3], rtol=0, atol=1e-10)
    np.testing.assert_allclose(b[:, 4], a[:, 4], rtol=1e-8, atol=1e-10)
    dim = 6116
    from cosmo_gpu.onthefly_cuda import CudaOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    s = build_system("22Na")
    tables = CudaOperator(hamiltonian_tables(s.basis, s.inter)).device_bytes
    planned = tables + density_vector_bytes(dim, dim, 4, 15, False, False, False)
    assert peak <= 1.5 * planned + 2**21  # pool rounding of small arrays
