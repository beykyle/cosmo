"""Stage 5b: every state of small spaces by dense diagonalization of H + alpha J^2."""

from __future__ import annotations

import numpy as np
import pytest

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.onthefly import hamiltonian_operator
from cosmo_gpu.operator_tables import expand_to_csr, hamiltonian_tables
from cosmo_gpu.spectroscopy import all_states

from .systems import build_system


@pytest.mark.parametrize("nucleus", ["20Ne", "21Ne", "22Na"])
def test_all_states_have_good_j_and_match_lanczos(nucleus: str):
    s = build_system(nucleus, "sd", "usdb")
    sp = all_states(s.basis, s.inter)
    assert sp.energies.shape == (s.basis.dim,)
    np.testing.assert_allclose(2 * sp.spins, np.rint(2 * sp.spins), atol=1e-8)  # good J
    H = expand_to_csr(hamiltonian_tables(s.basis, s.inter))
    np.testing.assert_allclose(sp.energies.sum(), H.diagonal().sum(), atol=1e-8)  # the trace
    resid = H @ sp.vectors.T - sp.vectors.T * sp.energies
    assert float(np.abs(resid).max()) < 1e-9 * float(np.abs(H).max()) * s.basis.dim**0.5
    if s.basis.dim > 60:  # Lanczos for the lowest 10
        op = hamiltonian_operator(s.basis, s.inter)
        low = block_lanczos(op.matvec, s.basis.dim, 10, NumpyBackend(), SolverOptions(tol=1e-11))
        np.testing.assert_allclose(sp.energies[:10], low.eigenvalues, atol=1e-10)


def test_every_vector_is_j_pure():
    """alpha J^2 can bring states of different J close (22Ne: J=1 and J=7 within 1.3e-7 MeV)
    and LAPACK then mixes them; the residual |(J^2 - J(J+1)) psi| catches what <J^2> cannot."""
    from cosmo_gpu.spectroscopy import j_purity

    for nucleus in ("21Ne", "22Ne"):
        s = build_system(nucleus, "sd", "usdb")
        sp = all_states(s.basis, s.inter)
        assert float(j_purity(s.basis, sp).max()) < 1e-9


def test_dimension_limit(monkeypatch):
    from cosmo_gpu import spectroscopy

    s = build_system("20Ne", "sd", "usdb")
    monkeypatch.setattr(spectroscopy, "DENSE_MAX", 100)
    with pytest.raises(ValueError, match="DENSE_MAX"):
        spectroscopy.all_states(s.basis, s.inter)


@pytest.mark.parametrize(
    ("low", "mid", "high", "proton"),
    [("17O", "18O", "19O", False), ("19F", "20Ne", "21Na", True), ("20Ne", "21Ne", "22Ne", False)],
    ids=["neutrons-even", "protons", "neutrons-odd-A"],
)
def test_batched_amplitudes_satisfy_both_sum_rules_for_every_state(low, mid, high, proton):
    """low -> mid -> high, every state and orbit: sum_f |<f||a+_j||i>|^2 / (2 J_i + 1) =
    (2j + 1) - <n_j>_i over ``high`` (addition) and = <n_j>_i over ``low`` (removal), for every
    ``mid`` state i (21Ne: odd A, J != 0); and the batched amplitudes equal the per-pair ones."""
    from cosmo_gpu.operators import State, number, tensor_matrix
    from cosmo_gpu.spectroscopy import addition_amplitudes

    from .reference_sf import spectroscopic_factor

    sp = {k: all_states(*_sys(k)) for k in (low, mid, high)}
    m = sp[mid]
    space = m.basis.space
    ji = 2 * m.spins + 1  # 2 J_i + 1
    for orbit, o in enumerate(space.orbits):
        nop = tensor_matrix(number(space, orbit, proton), 0, m.basis, m.basis)
        n_j = np.einsum("ij,ij->i", m.vectors, nop.matvec(m.vectors))
        up = addition_amplitudes(space, orbit, proton, m, sp[high])  # (high, mid)
        down = addition_amplitudes(space, orbit, proton, sp[low], m)  # (mid, low)
        np.testing.assert_allclose((up**2).sum(axis=0) / ji, (o.j2 + 1) - n_j, atol=1e-10)
        np.testing.assert_allclose((down**2).sum(axis=1) / ji, n_j, atol=1e-10)
        si = State(m.vectors[0], m.basis, round(2 * m.spins[0]))
        for f in (0, 3):  # spot check against the per-pair route
            h = sp[high]
            sf = State(h.vectors[f], h.basis, round(2 * h.spins[f]))
            s_pair = spectroscopic_factor(space, orbit, proton, si, sf)
            np.testing.assert_allclose(up[f, 0] ** 2 / (sf.j2 + 1), s_pair, atol=1e-10)


def _sys(nucleus: str):
    s = build_system(nucleus, "sd", "usdb")
    return s.basis, s.inter


def test_gpu_dense_above_the_cusolver_limit_falls_back_to_lapack(monkeypatch):
    """Above DENSE_MAX_GPU the solve runs on the CPU (no CuPy needed) and warns."""
    from cosmo_gpu import spectroscopy

    s = build_system("20Ne", "sd", "usdb")
    monkeypatch.setattr(spectroscopy, "DENSE_MAX_GPU", 100)
    with pytest.warns(UserWarning, match="DENSE_MAX_GPU"):
        sp = all_states(s.basis, s.inter, gpu=True)
    assert sp.energies.shape == (s.basis.dim,)
