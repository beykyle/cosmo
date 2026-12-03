"""Beta decay: Fermi and Gamow-Teller strengths between nuclei, sum rules and log ft.

``B = |<f||O||i>|^2 / (2 J_i + 1)`` with ``O = tau`` (Fermi) or ``sigma tau`` (Gamow-Teller),
unit isospin matrix elements; "n->p" is beta-minus (``a+_p a_n``), "p->n" beta-plus.
Summed over the final states and their M, ``sum_f B(i -> f) = sum_q |O_q |i>|^2`` for any
M of ``i``: the sum rules below need no diagonalization of the final nucleus.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest
import scipy.linalg as sla

from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.beta import COSMO_K, GA_GV, LOGFT_K, cosmo_log_ft, log_ft
from cosmo_gpu.operators import (
    MatrixCache,
    State,
    Tensor,
    fermi,
    gamow_teller,
    tensor_operator,
    transition_strength,
)
from cosmo_gpu.solve import compute_levels

from .reference import j_expectation, jplus_csr
from .systems import build_system


@cache
def _states(nucleus: str, nev: int) -> tuple[State, ...]:
    return tuple(compute_levels(nucleus, "sd", "usdb", nev).states())


def _other(basis: MBasis, dz: int, dm2: int = 0) -> MBasis:
    """The basis with dz protons more (and dz neutrons fewer) and 2M shifted by dm2."""
    return build_basis(
        basis.space,
        basis.protons.n_particles + dz,
        basis.neutrons.n_particles - dz,
        m2=basis.m2 + dm2,
        parity=basis.parity,
    )


def _total(op: Tensor, s: State) -> float:
    """``sum_f B(s -> f) = sum_q |O_q |s>|^2`` over the complete final space."""
    dz = 1 if op.kind == "cx_pn" else -1
    total = 0.0
    for q2 in range(-op.k2, op.k2 + 1, 2):
        dst = _other(s.basis, dz, q2)
        if dst.dim:
            v = np.asarray(tensor_operator(op, q2, dst, s.basis) @ s.vector)
            total += float(v @ v)
    return total


def _np_counts(s: State) -> tuple[int, int]:
    """Valence (Z, N) of a state's basis (the sd core is N = Z)."""
    return s.basis.protons.n_particles, s.basis.neutrons.n_particles


@pytest.mark.parametrize("nucleus", ["22Ne", "20F", "21Ne", "24Mg"])
def test_fermi_sum_rule(nucleus: str):
    """``|T- psi|^2 - |T+ psi|^2 = N - Z`` for every state (T- = n -> p)."""
    for s in _states(nucleus, 3):
        z, n = _np_counts(s)
        minus = _total(fermi(s.basis.space, "n->p"), s)
        plus = _total(fermi(s.basis.space, "p->n"), s)
        assert minus - plus == pytest.approx(n - z, abs=1e-10)


@pytest.mark.parametrize("nucleus", ["22Ne", "20F", "21Ne", "24Mg"])
def test_ikeda_sum_rule(nucleus: str):
    """``S(GT-) - S(GT+) = 3 (N - Z)`` for every state."""
    for s in _states(nucleus, 3):
        z, n = _np_counts(s)
        minus = _total(gamow_teller(s.basis.space, "n->p"), s)
        plus = _total(gamow_teller(s.basis.space, "p->n"), s)
        assert minus - plus == pytest.approx(3 * (n - z), abs=1e-10)


def _all_states(nucleus: str) -> list[State]:
    """Every state of a small sd nucleus at M = 0 or 1/2 (dense), with its J."""
    s = build_system(nucleus)
    w, v = sla.eigh(s.H.toarray())
    vecs = np.ascontiguousarray(v.T)
    jp, _ = jplus_csr(s.basis)
    j = j_expectation(vecs, jp, s.basis.m2)
    j2 = np.rint(2 * j).astype(int)
    assert np.allclose(2 * j, j2, atol=1e-8), "a J-mixed (degenerate) eigenvector"
    return [State(vecs[k], s.basis, int(j2[k])) for k in range(len(w))]


@pytest.mark.parametrize(
    ("op_name", "daughter", "direction"),
    [("GT", "20O", "p->n"), ("GT", "20Ne", "n->p"), ("F", "20Ne", "n->p")],
)
def test_resolved_strengths_sum_to_the_total(op_name: str, daughter: str, direction: str):
    """20F 2+(1) to every state of the daughter: the reduced matrix elements (J+ ladders
    between the two nuclei's M = 0 bases) add up to ``sum_q |O_q|i>|^2``."""
    i = _states("20F", 1)[0]
    final = _all_states(daughter)
    space = i.basis.space
    op = gamow_teller(space, direction) if op_name == "GT" else fermi(space, direction)
    c = MatrixCache()
    resolved = sum(transition_strength(op, i, f, c) for f in final)
    assert resolved == pytest.approx(_total(op, i), abs=1e-10)
    assert resolved > 0.1
    if op_name == "F":  # T = 1, Tz = 1 -> 0: T(T+1) - Tz(Tz-1)
        assert resolved == pytest.approx(2.0, abs=1e-10)


def test_free_neutron_gt_and_fermi():
    """One sd neutron (17O) to 17F: sum over the final states B(GT) = 3, B(F) = 1 to the
    analog (the same orbit), for each of the three single-particle states."""
    initial, final = _states("17O", 3), _states("17F", 3)
    space = initial[0].basis.space
    gt, f = gamow_teller(space, "n->p"), fermi(space, "n->p")
    cg, cf = MatrixCache(), MatrixCache()
    for i in initial:
        assert sum(transition_strength(gt, i, x, cg) for x in final) == pytest.approx(3, abs=1e-10)
        bf = [transition_strength(f, i, x, cf) for x in final]
        assert sorted(bf) == pytest.approx([0, 0, 1], abs=1e-10)
        assert _total(gt, i) == pytest.approx(3, abs=1e-10)


def test_fermi_analog_strength_is_two():
    """22Mg -> 22Na: B(F) = T(T+1) - Tz(Tz-1) = 2 to the T = 1 analog (the 22Na level at the
    parent's energy: USDB conserves isospin), 0 to every other level."""
    mg = compute_levels("22Mg", "sd", "usdb", 2)
    na = compute_levels("22Na", "sd", "usdb", 12)
    assert na.isospins is not None
    na_states = na.states()
    op = fermi(na_states[0].basis.space, "p->n")
    c = MatrixCache()
    for e, parent in zip(mg.energies, mg.states(), strict=True):
        bf = np.array([transition_strength(op, parent, s, c) for s in na_states])
        (analog,) = np.flatnonzero(np.abs(na.energies - e) < 1e-6)
        assert na_states[analog].j2 == parent.j2
        assert round(2 * na.isospins[analog]) == 2
        assert bf[analog] == pytest.approx(2.0, abs=1e-10)
        assert np.max(np.delete(bf, analog)) < 1e-10


def test_gamow_teller_mirror_symmetry():
    """B(GT; 20Ne -> 20Na) = B(GT; 20Ne -> 20F): USDB conserves isospin."""
    ne = _states("20Ne", 2)
    na, f = _states("20Na", 8), _states("20F", 8)
    space = ne[0].basis.space
    plus, minus = gamow_teller(space, "n->p"), gamow_teller(space, "p->n")
    cp, cm = MatrixCache(), MatrixCache()
    n = 0
    for i in ne:
        for a, b in zip(na, f, strict=True):
            assert a.j2 == b.j2
            bp = transition_strength(plus, i, a, cp)
            bm = transition_strength(minus, i, b, cm)
            assert bp == pytest.approx(bm, abs=1e-10)
            n += bp > 1e-3
    assert n >= 4


def test_log_ft():
    """``ft = K / (B(F) + (g_A/g_V)^2 q^2 B(GT))``, ``K = 2 Ft``; CoSMo's form for any B."""
    assert abs(LOGFT_K - 6144.48) < 1e-9
    assert log_ft(2.0, 0.0) == pytest.approx(math.log10(3072.24), abs=1e-12)
    assert log_ft(0.0, 1.0) == pytest.approx(math.log10(LOGFT_K / GA_GV**2), abs=1e-12)
    assert log_ft(1.0, 3.0, ga=1.0, quench=0.5) == pytest.approx(
        math.log10(LOGFT_K / 1.75), abs=1e-12
    )
    assert log_ft(0.0, 0.0) == math.inf
    assert cosmo_log_ft(2.0) == pytest.approx(3.27988, abs=1e-5)  # CoSMo's B(F) = 2 line
    assert cosmo_log_ft(1.0) == pytest.approx(math.log10(COSMO_K / 1.27**2), abs=1e-12)
    assert cosmo_log_ft(0.0) == math.inf
    with pytest.raises(ValueError, match="non-negative"):
        log_ft(-1.0, 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        cosmo_log_ft(-1e-3)
