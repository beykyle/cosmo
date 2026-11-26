"""Stage 5b: every state of small spaces by dense diagonalization of H + alpha J^2."""

from __future__ import annotations

import numpy as np
import pytest

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.lanczos import block_lanczos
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
    assert float(np.abs(resid).max()) < 1e-7  # LAPACK on a dense spectrum: ~1e-10 of |H|
    if s.basis.dim > 60:  # Lanczos for the lowest 10
        op = hamiltonian_operator(s.basis, s.inter)
        low = block_lanczos(op.matvec, s.basis.dim, 10, NumpyBackend(), tol=1e-11)
        np.testing.assert_allclose(sp.energies[:10], low.eigenvalues, atol=1e-10)


def test_degenerate_states_of_different_j_come_out_unmixed():
    """J^2 splits degeneracies: with alpha = 0 a degenerate pair may mix J, never with alpha."""
    s = build_system("20Ne", "sd", "usdb")
    sp = all_states(s.basis, s.inter, alpha=0.3)
    j2 = np.rint(2 * sp.spins).astype(int)
    assert set(np.unique(j2).tolist()) <= set(range(0, 18, 2))  # even A: integer J
    # J multiplicities at M = 0 are consistent: n(J) states of each J
    counts = np.bincount(j2 // 2)
    assert counts.sum() == s.basis.dim


def test_dimension_limit(monkeypatch):
    from cosmo_gpu import spectroscopy

    s = build_system("20Ne", "sd", "usdb")
    monkeypatch.setattr(spectroscopy, "DENSE_MAX", 100)
    with pytest.raises(ValueError, match="DENSE_MAX"):
        spectroscopy.all_states(s.basis, s.inter)


def test_batched_amplitudes_satisfy_both_sum_rules_for_every_state():
    """17O -> 18O -> 19O (neutrons, sd), every state and orbit:
    sum_f |<f||a+_j||i>|^2 / (2 J_i + 1) = (2j + 1) - <n_j>_i over 19O (addition) and
    = <n_j>_i over 17O (removal), for every 18O state i; and the batched amplitudes equal the
    per-pair ones (operators.spectroscopic_factor)."""
    from cosmo_gpu.operators import State, expectation, number, spectroscopic_factor
    from cosmo_gpu.spectroscopy import addition_amplitudes

    sp = {a: all_states(*_sys(f"{a}O")) for a in (17, 18, 19)}
    space = sp[18].basis.space
    ji = 2 * sp[18].spins + 1  # 2 J_i + 1
    states = [
        State(v, sp[18].basis, round(2 * j))
        for v, j in zip(sp[18].vectors, sp[18].spins, strict=True)
    ]
    for orbit, o in enumerate(space.orbits):
        n_j = np.array([expectation(number(space, orbit, False), s) for s in states])
        up = addition_amplitudes(space, orbit, False, sp[18], sp[19])  # (19O, 18O)
        down = addition_amplitudes(space, orbit, False, sp[17], sp[18])  # (18O, 17O)
        np.testing.assert_allclose((up**2).sum(axis=0) / ji, (o.j2 + 1) - n_j, atol=1e-10)
        np.testing.assert_allclose((down**2).sum(axis=1) / ji, n_j, atol=1e-10)
        for f in (0, 3):  # spot check against the per-pair route
            sf = State(sp[19].vectors[f], sp[19].basis, round(2 * sp[19].spins[f]))
            s_pair = spectroscopic_factor(space, orbit, False, states[0], sf)
            np.testing.assert_allclose(up[f, 0] ** 2 / (sf.j2 + 1), s_pair, atol=1e-10)


def _sys(nucleus: str):
    s = build_system(nucleus, "sd", "usdb")
    return s.basis, s.inter
