"""GPU checks; skipped unless CuPy is installed and sees a device (``uv sync --extra gpu``).

Run on GPU nodes with ``tools/gpu/gpu_tests.sb``.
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

from .systems import build_system  # noqa: E402
from .test_matvec_refs import CASES as REF_CASES  # noqa: E402
from .test_matvec_refs import TOL, _case, _scale, rel_error  # noqa: E402


def _cuda_op(name: str):
    from cosmo_gpu.onthefly_cuda import hamiltonian_cuda

    basis, inter, _ = _case(name)
    return hamiltonian_cuda(basis, inter)


@pytest.mark.parametrize("name", REF_CASES)
def test_cuda_matches_frozen_references(name: str):
    _, _, ref = _case(name)
    Y = cp.asnumpy(_cuda_op(name).matvec(cp.asarray(ref["X"])))
    assert rel_error(Y, ref["Y"], _scale(name)) < TOL


@pytest.mark.parametrize("name", REF_CASES)
def test_cuda_source_chunks_and_destination_range(name: str):
    basis, _, ref = _case(name)
    op = _cuda_op(name)
    X = cp.asarray(ref["X"])
    Y = cp.full(ref["Y"].shape, np.nan)
    cuts = np.linspace(0, basis.n_blocks, 4).astype(int)
    for k in range(3):
        s0, s1 = int(cuts[k]), int(cuts[k + 1])
        lo, hi = basis.block_offset[s0], basis.block_offset[s1]
        op.apply(cp.ascontiguousarray(X[:, lo:hi]), Y, src_range=(s0, s1), accumulate=k > 0)
    assert rel_error(cp.asnumpy(Y), ref["Y"], _scale(name)) < TOL
    d0, d1 = basis.n_blocks // 3, 2 * basis.n_blocks // 3
    Y2 = cp.full(ref["Y"].shape, 7.0)
    op.apply(X, Y2, dst_range=(d0, d1))
    Y2h = cp.asnumpy(Y2)
    lo, hi = basis.block_offset[d0], basis.block_offset[d1]
    assert rel_error(Y2h[:, lo:hi], ref["Y"][:, lo:hi], _scale(name)[:, lo:hi]) < TOL
    assert np.all(Y2h[:, :lo] == 7.0)
    assert np.all(Y2h[:, hi:] == 7.0)


@pytest.mark.parametrize(
    "spec",
    [("25Mg", "sd", "usdb", None, None), ("20Ne", "spsdpf", "fsu9", -1, (1, 1))],
    ids=["25Mg", "20Ne_1hw-"],
)
def test_cuda_matches_cpu_kernel_and_is_deterministic(spec):
    from cosmo_gpu.onthefly import hamiltonian_operator
    from cosmo_gpu.onthefly_cuda import hamiltonian_cuda

    nucleus, space, ham, parity, hw = spec
    s = build_system(nucleus, space, ham, parity=parity, hw=hw)
    X = np.random.default_rng(11).standard_normal((4, s.basis.dim))
    cpu = hamiltonian_operator(s.basis, s.inter).matvec(X)
    op = hamiltonian_cuda(s.basis, s.inter)
    g1 = op.matvec(cp.asarray(X))
    g2 = op.matvec(cp.asarray(X))
    assert bool(cp.all(g1 == g2))
    assert float(np.max(np.abs(cp.asnumpy(g1) - cpu)) / np.max(np.abs(cpu))) < 1e-13


def test_cuda_jplus_matches_stored():
    from cosmo_gpu.onthefly_cuda import jplus_cuda
    from cosmo_gpu.reference_csr import jplus_csr

    s = build_system("25Mg")
    X = np.random.default_rng(12).standard_normal((2, s.basis.dim))
    ref, _ = jplus_csr(s.basis)
    got = cp.asnumpy(jplus_cuda(s.basis).matvec(cp.asarray(X)))
    want = np.asarray((ref @ X.T).T)
    assert float(np.max(np.abs(got - want)) / np.max(np.abs(want))) < 1e-13


@pytest.mark.parametrize(
    ("nucleus", "space", "ham", "parity", "hw"),
    [("24Mg", "sd", "usdb", 1, None), ("20Ne", "spsdpf", "fsu9", -1, (1, 1))],
)
def test_compute_levels_gpu_equals_cpu(nucleus, space, ham, parity, hw):
    from cosmo_gpu.cli import compute_levels

    kw = {"nev": 6, "parity": parity, "hw": hw, "solver": SolverOptions(tol=1e-10)}
    a = compute_levels(nucleus, space, ham, matvec="otf", **kw)
    b = compute_levels(nucleus, space, ham, matvec="gpu", **kw)
    np.testing.assert_allclose(b.energies, a.energies, atol=1e-10)
    np.testing.assert_allclose(b.spins, a.spins, atol=1e-8)
    assert isinstance(b.vectors, np.ndarray)
    X = np.random.default_rng(13).standard_normal((2, a.basis.dim))
    assert float(np.max(np.abs(b.matvec(X) - a.matvec(X)))) < 1e-10


@pytest.mark.slow
def test_48cr_on_gpu_matches_kshell():
    import json
    from pathlib import Path

    from cosmo_gpu.cli import compute_levels

    rec = json.loads(
        (Path(__file__).parent / "data" / "kshell" / "kshell_reference.json").read_text()
    )["48Cr"]
    snt = Path(__file__).parent / "data" / "kshell" / "snt" / rec["snt"]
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

    basis, inter, ref = _case(name)
    op = CudaOperator(hamiltonian_tables(basis, inter), **LAUNCHES[launch])
    X = cp.asarray(ref["X"])
    Y1 = op.matvec(X)
    Y2 = op.matvec(X)
    assert bool(cp.all(Y1 == Y2))
    assert rel_error(cp.asnumpy(Y1), ref["Y"], _scale(name)) < TOL
    # split sources
    Y = cp.full(ref["Y"].shape, np.nan)
    cuts = np.linspace(0, basis.n_blocks, 3).astype(int)
    for k in range(2):
        s0, s1 = int(cuts[k]), int(cuts[k + 1])
        lo, hi = basis.block_offset[s0], basis.block_offset[s1]
        op.apply(cp.ascontiguousarray(X[:, lo:hi]), Y, src_range=(s0, s1), accumulate=k > 0)
    assert rel_error(cp.asnumpy(Y), ref["Y"], _scale(name)) < TOL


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
    from cosmo_gpu.onthefly_cuda import hamiltonian_cuda

    s = build_system("20Ne", "spsdpf", "fsu9", parity=-1, hw=(1, 1))
    X = np.random.default_rng(21).standard_normal((nvec, s.basis.dim))
    cpu = hamiltonian_operator(s.basis, s.inter).matvec(X)
    gpu = cp.asnumpy(hamiltonian_cuda(s.basis, s.inter).matvec(cp.asarray(X)))
    assert float(np.max(np.abs(gpu - cpu)) / np.max(np.abs(cpu))) < 1e-13


@pytest.mark.parametrize(("chunk", "span"), [(7, 120), (1 << 26, (1 << 31) - 1)])
def test_backend_gemms_in_pieces(monkeypatch, chunk: int, span: int):
    """Products split by rows and columns equal NumPy's, on whole blocks and column slices."""
    from cosmo_gpu import backend_cupy
    from cosmo_gpu.backend import NumpyBackend

    monkeypatch.setattr(backend_cupy, "COL_CHUNK", chunk)
    monkeypatch.setattr(backend_cupy, "MAX_SPAN", span)  # 120: groups of 3 rows of 50
    be, ref = backend_cupy.CupyBackend(), NumpyBackend()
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
