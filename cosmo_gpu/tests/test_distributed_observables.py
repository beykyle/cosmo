"""Reduced matrix elements of sharded states (multi-GPU ``levels --transitions``) on thread ranks.

The states are solved once on one device and scattered into shards of the basis dealt and
renumbered as a multi-GPU solve deals it (``distributed_transfer.Side``), so the comparison
with one-device ``operators.tensor_rme`` isolates the sharded route (J+ ladders, the operator
component, J- ladders back to the solve's layout) from solver noise.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest

from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.center_of_mass import j2_interaction
from cosmo_gpu.distributed import dealt_order
from cosmo_gpu.distributed_observables import ladder_norm, reduced_elements
from cosmo_gpu.distributed_transfer import Side
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import hamiltonian_tables
from cosmo_gpu.operators import (
    MatrixCache,
    State,
    Tensor,
    e2,
    electric,
    m1,
    magnetic,
    static_moment,
    tensor_rme,
    transition_strength,
)

from .systems import build_system, run_ranks
from .test_distributed_transfer import _maker


def _states(name: str, nev: int) -> tuple[Any, np.ndarray, np.ndarray]:
    """The lowest ``nev`` states on one device (rows, built order) and their doubled J."""
    s = build_system(name)
    h = OnTheFlyOperator(hamiltonian_tables(s.basis, s.inter)).matvec
    res = block_lanczos(h, s.basis.dim, nev, NumpyBackend(), SolverOptions(tol=1e-12))
    assert res.converged
    v = np.ascontiguousarray(res.eigenvectors)
    jop = OnTheFlyOperator(hamiltonian_tables(s.basis, j2_interaction(s.space))).matvec
    jj = np.einsum("ij,ij->i", v, jop(v))
    j2 = np.rint(np.sqrt(1 + 4 * jj) - 1).astype(np.int64)
    assert np.allclose(np.sqrt(1 + 4 * jj) - 1, j2, atol=1e-8)  # good J
    return s, v, j2


def _operators(space: Any) -> list[Tensor]:
    return [
        e2(space, 1.5, 0.5),
        m1(space, 1.0, 5.586, 0.0, -3.826),
        electric(space, 4, 1.5, 0.5),
        magnetic(space, 3, 1.0, 5.586, 0.0, -3.826),
    ]


def _single(op: Tensor, s: Any, v: np.ndarray, j2: np.ndarray) -> np.ndarray:
    """``<f||op||i>`` on one device, ``[f, i]``: 0 where forbidden, NaN where unreachable."""
    n, cache = len(j2), MatrixCache()
    out = np.zeros((n, n))
    for i in range(n):
        for f in range(n):
            si, sf = State(v[i], s.basis, int(j2[i])), State(v[f], s.basis, int(j2[f]))
            if abs(sf.j2 - si.j2) > op.k2 or sf.j2 + si.j2 < op.k2:
                continue
            try:
                out[f, i] = tensor_rme(op, si, sf, cache)
            except ValueError:
                out[f, i] = np.nan
    return out


@pytest.mark.parametrize(("name", "n_ranks"), [("20Ne", 2), ("20Ne", 3), ("21Ne", 2)])
def test_sharded_reduced_elements_equal_one_device(name: str, n_ranks: int):
    """E2, M1, E4 and M3 between the lowest 10 states, sharded in the dealt block order:
    every reduced matrix element as one device's ``tensor_rme`` to 1e-11 (relative to the
    largest), including J -> J M1 at even A, which needs the Delta M != 0 route."""
    s, v, j2 = _states(name, 10)
    th = hamiltonian_tables(s.basis, s.inter)
    order, bounds = dealt_order(th, n_ranks)
    assert not np.array_equal(order, np.arange(len(order)))  # not the built order
    side = Side.of(s.basis, order, bounds)  # built once, in the main thread
    ops = _operators(s.space)
    want = [_single(op, s, v, j2) for op in ops]
    lock = threading.Lock()

    def run(comm: Any) -> Any:
        shard = side.shard(v, comm.rank)
        return reduced_elements(
            comm, side, shard, j2, ops, _maker(comm, lock), NumpyBackend(), block=3
        )

    results = run_ranks(n_ranks, run)
    for got_all in results:
        for got, w, op in zip(got_all, want, ops, strict=True):
            assert np.array_equal(np.isnan(got), np.isnan(w)), op.name
            scale = np.nanmax(np.abs(w))
            np.testing.assert_allclose(got, w, rtol=0, atol=1e-11 * scale, err_msg=op.name)
    if name == "20Ne":  # the case the ladders are for: J -> J M1 vanishes at M = 0
        m1_got = results[0][1]
        jj = [(f, i) for i in range(len(j2)) for f in range(len(j2)) if j2[i] == j2[f] > 0]
        assert jj
        assert max(abs(m1_got[f, i]) for f, i in jj) > 1e-3


def test_strengths_and_moments_from_reduced_elements():
    """B and the static moments built from the sharded reduced elements equal
    ``transition_strength`` and ``static_moment`` (one thread rank: the identity route)."""
    s, v, j2 = _states("20Ne", 6)
    th = hamiltonian_tables(s.basis, s.inter)
    order, bounds = dealt_order(th, 1)
    side = Side.of(s.basis, order, bounds)
    op = m1(s.space, 1.0, 5.586, 0.0, -3.826)
    lock = threading.Lock()
    (rme,) = run_ranks(
        1,
        lambda comm: reduced_elements(
            comm, side, side.shard(v, 0), j2, [op], _maker(comm, lock), NumpyBackend()
        ),
    )[0]
    from cosmo_gpu.angular import wigner_eckart

    for i in range(len(j2)):
        si = State(v[i], s.basis, int(j2[i]))
        for f in range(len(j2)):
            sf = State(v[f], s.basis, int(j2[f]))
            b = transition_strength(op, si, sf)
            assert rme[f, i] ** 2 / (j2[i] + 1) == pytest.approx(b, abs=1e-12)
        if j2[i] >= 2:
            w = wigner_eckart(int(j2[i]), 2, int(j2[i]), int(j2[i]), 0, int(j2[i]))
            assert w * rme[i, i] == pytest.approx(static_moment(op, si), abs=1e-12)


def test_ladder_norm_is_the_raised_states_norm():
    """``ladder_norm`` is the product of J+ coefficients from M up (|J+ |J M>| = c)."""
    assert ladder_norm(4, 0, 0) == 1.0
    assert ladder_norm(4, 0, 2) == pytest.approx(np.sqrt(6.0) * 2.0)  # J=2: M 0->1->2
