"""Same-species tables counted without building them, and built for one rank's blocks only.

``hamiltonian_counts`` counts the same-species entries (``species_pair_counts``) instead of
building the tables, so ``plan`` and the dealing of the blocks need no table; a multi-GPU rank
builds the same-species tables of the sub-blocks its own blocks use
(``hamiltonian_tables(own=)``), the rows the other ranks' blocks need never exist on it.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from cosmo_gpu.distributed import dealt_order, restrict_tables
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import (
    _hamiltonian_parts,
    count_assembled,
    hamiltonian_counts,
    hamiltonian_tables,
)
from cosmo_gpu.solve import setup_system

CASES = [
    ("24Mg", "sd", "usdb", None, None),
    ("25Mg", "sd", "usdb", None, None),  # odd A
    ("46Ti", "fp", "kb3g", None, None),
    ("20Ne", "spsdpf", "fsu9", -1, (1, 1)),  # truncated, cross shell
    ("106Sn", "jj55pn", "sn100pn", 1, None),  # no valence protons: nn tables only
]


@cache
def _system(case):
    nucleus, space, ham, parity, hw = case
    return setup_system(nucleus, space, ham, parity=parity, hw=hw)


@pytest.mark.parametrize("case", CASES, ids=[c[0] + "-" + c[1] for c in CASES])
def test_counts_without_building_equal_the_built_tables(case):
    """Every size, cost and per-table count of ``hamiltonian_counts`` (same-species entries
    counted) equals that of the tables built (``count_assembled`` on the built parts)."""
    s = _system(case)
    got = hamiltonian_counts(s.basis, s.inter)
    want = count_assembled(*_hamiltonian_parts(s.basis, s.inter))
    t = hamiltonian_tables(s.basis, s.inter)
    for name in ("n_ss_tables", "n_ss_rows", "n_ss_entries", "n_jump_entries", "n_couplings"):
        assert getattr(got, name) == getattr(want, name), name
    for name in ("block_tasks", "block_cost", "ss_species", "ss_dst_sub", "ss_rows", "ss_nnz"):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)
    assert got.nbytes() == t.nbytes()
    assert got.n_ss_entries == len(t.ss_col) > 0


@pytest.mark.parametrize("case", CASES, ids=[c[0] + "-" + c[1] for c in CASES])
@pytest.mark.parametrize("n_ranks", [3, 8])
def test_own_tables_give_the_same_matvec_on_own_blocks(case, n_ranks: int):
    """Each rank's tables (same-species rows of its own blocks' sub-blocks only) give its
    destination blocks bitwise the matvec of the full tables, are a share of them as
    ``TableCounts.ss_bytes`` predicts, and together hold every same-species entry at least
    once (a sub-block two ranks' blocks share is built on both)."""
    s = _system(case)
    full = hamiltonian_tables(s.basis, s.inter)
    counts = hamiltonian_counts(s.basis, s.inter)
    order, bounds = dealt_order(full, n_ranks)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, s.basis.dim))
    off = s.basis.block_offset
    shares = []
    for r in range(n_ranks):
        own = np.sort(order[bounds[r] : bounds[r + 1]])
        if len(own) == 0:
            continue
        mine = hamiltonian_tables(s.basis, s.inter, own=own)
        rows = np.concatenate([np.arange(off[b], off[b + 1]) for b in own])
        y_full = np.zeros_like(x)
        y_mine = np.zeros_like(x)
        for b in own:  # restrict_tables takes a range: one block at a time
            y_full += OnTheFlyOperator(restrict_tables(full, int(b), int(b) + 1)).matvec(x)
            y_mine += OnTheFlyOperator(restrict_tables(mine, int(b), int(b) + 1)).matvec(x)
        np.testing.assert_array_equal(y_mine[:, rows], y_full[:, rows])
        assert mine.nbytes()["same_species"] == counts.ss_bytes(own)
        shares.append(len(mine.ss_col))
    assert sum(shares) >= len(full.ss_col)
    if n_ranks == 8 and case[0] == "106Sn":  # the case it is for: the share shrinks
        assert max(shares) < 0.5 * len(full.ss_col)


@pytest.mark.parametrize("case", CASES, ids=[c[0] + "-" + c[1] for c in CASES])
def test_dealing_from_counts_is_the_dealing_of_the_tables(case):
    """``deal_order`` on the counted block costs gives the very order and bounds
    ``dealt_order`` gave on the built tables: layouts (and checkpoints) are unchanged."""
    from cosmo_gpu.distributed import deal_order

    s = _system(case)
    full = hamiltonian_tables(s.basis, s.inter)
    counts = hamiltonian_counts(s.basis, s.inter)
    for n in (2, 5, 12):
        o1, b1 = dealt_order(full, n)
        o2, b2 = deal_order(counts.block_cost, n)
        np.testing.assert_array_equal(o1, o2)
        np.testing.assert_array_equal(b1, b2)


def test_plan_sizes_each_ranks_own_build():
    """``plan``'s host and device table memory per rank follow each rank's own same-species
    tables: for an nn-only nucleus they fall about as 1/GPUs; the one-GPU numbers are the
    full tables'."""
    from cosmo_gpu.operator_tables import jplus_counts
    from cosmo_gpu.plan import host_build_bytes, rank_shares

    s = _system(("108Sn", "jj55pn", "sn100pn", 1, None))
    h, j = hamiltonian_counts(s.basis, s.inter), jplus_counts(s.basis)
    one, eight = rank_shares(h, j, 1), rank_shares(h, j, 8)
    assert one.host_bytes == host_build_bytes(h)
    assert eight.host_bytes < one.host_bytes / 5
    assert eight.table_bytes.max() < one.table_bytes[0] / 5


@pytest.mark.parametrize("case", CASES[2:], ids=[c[0] + "-" + c[1] for c in CASES[2:]])
def test_counts_in_small_batches_equal_one_batch(case, monkeypatch):
    """Counting a few chunks at a time (bounded memory: only the nonzero pairs are kept
    between batches) gives the very counts of one batch."""
    import cosmo_gpu.operator_tables as ot

    s = _system(case)
    one = hamiltonian_counts(s.basis, s.inter)
    monkeypatch.setattr(ot, "COUNT_BATCH_BYTES", 1)  # one chunk per batch
    many = hamiltonian_counts(s.basis, s.inter)
    for name in ("ss_species", "ss_dst_sub", "ss_rows", "ss_nnz", "block_cost", "block_tasks"):
        np.testing.assert_array_equal(getattr(many, name), getattr(one, name), err_msg=name)
