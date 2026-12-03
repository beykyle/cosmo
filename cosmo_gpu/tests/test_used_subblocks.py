"""Species bases and operator tables restricted to the sub-blocks the blocks use.

``build_basis`` keeps only the sub-blocks some block uses, numbered as in the complete
species. Everything built on such a basis must equal, bit for bit, what the complete species
give: the block layout, the matrices and the matvecs; only the tables shrink.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from cosmo_gpu.basis import (
    MBasis,
    _catalogue,
    build_basis,
    build_mbasis,
    build_species_basis,
    full_species,
    species_partitions,
)
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import (
    CREATE_N,
    CX_PN,
    OperatorTables,
    _species_tables,
    expand_to_csr,
    hamiltonian_counts,
    hamiltonian_tables,
    jplus_tables,
    jump_tables,
    make_moves,
    one_body_tables,
    transfer_tables,
)
from cosmo_gpu.truncation import make_truncation

from .systems import build_system, spec_system, system


def _complete(b: MBasis) -> MBasis:
    """``b`` rebuilt on complete species bases (every sub-block of every 2M and parity)."""
    return build_mbasis(
        b.space,
        full_species(b.space, b.protons),
        full_species(b.space, b.neutrons),
        b.m2,
        parity=b.parity,
        truncation=b.truncation,
    )


def _assert_same_layout(a: MBasis, b: MBasis) -> None:
    for f in ("block_psub", "block_nsub", "block_offset"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    for x, y, used in (
        (a.protons, b.protons, a.block_psub),
        (a.neutrons, b.neutrons, a.block_nsub),
    ):
        np.testing.assert_array_equal(x.sub_m2, y.sub_m2)
        np.testing.assert_array_equal(x.sub_partition, y.sub_partition)
        for s in np.unique(used):
            np.testing.assert_array_equal(
                x.dets[x.sub_start[s] : x.sub_start[s + 1]],
                y.dets[y.sub_start[s] : y.sub_start[s + 1]],
            )


def _assert_same_operator(t: OperatorTables, ref: OperatorTables) -> None:
    """The same tables, matrix and matvec (bit for bit) on pruned and complete species."""
    for f in fields(OperatorTables):
        if f.name not in ("dst", "src"):
            np.testing.assert_array_equal(getattr(t, f.name), getattr(ref, f.name), f.name)
    a, b = expand_to_csr(t), expand_to_csr(ref)
    for f2 in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(a, f2), getattr(b, f2))
    x = np.random.default_rng(5).standard_normal((2, t.src.dim))
    np.testing.assert_array_equal(OnTheFlyOperator(t).matvec(x), OnTheFlyOperator(ref).matvec(x))


@pytest.mark.parametrize("name", ["20Ne", "25Mg", "33Al_1hw-", "20Ne_1hw-"])
def test_species_hold_the_used_sub_blocks(name: str):
    b = system(name).basis
    _assert_same_layout(b, _complete(b))
    for sb, used in ((b.protons, b.block_psub), (b.neutrons, b.block_nsub)):
        held = np.flatnonzero(sb.sub_dim > 0)
        np.testing.assert_array_equal(held, np.unique(used))
    assert b.used_species[0] is b.protons
    assert b.used_species[1] is b.neutrons


def test_catalogue_counts_match_the_determinants(sd_space):
    for n in range(13):
        parts = np.array(species_partitions(sd_space, n), dtype=np.int16).reshape(-1, 3)
        _, m2, dim = _catalogue(sd_space, parts)
        sb = build_species_basis(sd_space, n)
        assert sb.complete
        np.testing.assert_array_equal(m2, sb.sub_m2)
        np.testing.assert_array_equal(dim, sb.sub_dim)


def test_tables_skip_unused_sub_blocks():
    """Species tables over the complete species carry pairs no block uses; ours do not."""
    s = system("33Al_1hw-")
    b, space, inter = s.basis, s.space, s.inter
    full = full_species(space, b.protons)
    used = _species_tables(b.protons, space, inter.spe_p, inter.pp, inter.pp_v)
    every = _species_tables(full, space, inter.spe_p, inter.pp, inter.pp_v)
    assert len(used.col) < len(every.col)
    assert set(used.table_dst_sub) <= set(b.block_psub.tolist())
    moves = make_moves(space, inter.pn.reshape(-1, 4)[:, [0, 1]])
    assert len(jump_tables(b.protons, b.protons, space, moves).src) < len(
        jump_tables(full, full, space, moves).src
    )


def test_truncated_tables_act_the_same():
    s = system("33Al_1hw-")
    b, ref = s.basis, _complete(s.basis)
    assert not b.protons.complete
    _assert_same_operator(hamiltonian_tables(b, s.inter), hamiltonian_tables(ref, s.inter))
    _assert_same_operator(jplus_tables(b), jplus_tables(ref))
    up, up_ref = jplus_tables(b).dst, jplus_tables(ref).dst
    _assert_same_layout(up, up_ref)  # J+ adds the 2M + 2 sub-blocks the species lacked
    _assert_same_operator(jplus_tables(up), jplus_tables(up_ref))
    # counts follow the tables
    c, t = hamiltonian_counts(b, s.inter), hamiltonian_tables(b, s.inter)
    assert c.nbytes() == t.nbytes()
    np.testing.assert_array_equal(c.block_tasks, np.diff(t.task_ptr))


def test_one_body_and_transfer_between_pruned_bases_act_the_same():
    s = system("33Al_1hw-")
    space, b = s.space, s.basis
    zv, nv = b.protons.n_particles, b.neutrons.n_particles
    other = build_basis(
        space, zv, nv, m2=b.m2, parity=1, truncation=make_truncation(space, zv, nv, (0, 2))
    )
    rng = np.random.default_rng(3)
    nm = space.n_morbits
    ca, v = rng.integers(0, nm, (2, 30)), rng.standard_normal(30)
    terms = [(int(c), int(a), float(x)) for c, a, x in zip(ca[0], ca[1], v, strict=True)]
    for p_terms, n_terms in ((terms[:15], terms[15:]), (terms, [])):
        _assert_same_operator(
            one_body_tables(other, b, p_terms, n_terms),
            one_body_tables(_complete(other), _complete(b), p_terms, n_terms),
        )
    c, a, v = rng.integers(0, nm, 12), rng.integers(0, nm, 12), rng.standard_normal(12)
    for kind, (dz, dn) in ((CREATE_N, (0, 1)), (CX_PN, (1, -1))):
        trunc = make_truncation(space, zv + dz, nv + dn, (1, 1))
        dst = build_basis(space, zv + dz, nv + dn, m2=b.m2 + dz + dn, parity=-1, truncation=trunc)
        _assert_same_operator(
            transfer_tables(dst, b, kind, c, a, v),
            transfer_tables(_complete(dst), _complete(b), kind, c, a, v),
        )


def test_empty_species_builds_no_jump_tables():
    s = build_system("22O")  # no valence protons: H is nn only
    b = s.basis
    t = hamiltonian_tables(b, s.inter)
    assert len(t.jump_src) == 0
    assert len(t.coup_data) == 0
    _assert_same_operator(t, hamiltonian_tables(_complete(b), s.inter))


def test_other_2m_from_pruned_species():
    b = system("25Mg").basis  # odd A: the species reach different 2M ranges
    for m2 in (-5, 3, 7):
        a = build_mbasis(b.space, b.protons, b.neutrons, m2, parity=1)
        ref = build_mbasis(
            b.space, full_species(b.space, b.protons), full_species(b.space, b.neutrons), m2
        )
        _assert_same_layout(a, ref)


@pytest.mark.parametrize(
    "spec",
    [
        ("20Ne", "sd", "usdb", None, None),
        ("25Mg", "sd", "usdb", None, None),
        ("33Al", "spsdpf", "fsu9", -1, (1, 1)),
        ("46Ti", "fp", "kb3g", None, None),
    ],
)
def test_checkpoint_species_equal_the_complete_build(spec):
    """Fingerprints hash ``full_species``: it must equal the complete species basis that runs
    before the pruning built (``build_species_basis(complete=True)``), field by field, so
    existing checkpoints keep their fingerprints."""
    b = spec_system(spec).basis
    for sb, proton in ((b.protons, True), (b.neutrons, False)):
        cap = b.truncation.species_quanta_cap(proton=proton) if b.truncation else None
        old = build_species_basis(b.space, sb.n_particles, cap, complete=True)
        new = full_species(b.space, sb)
        for f in fields(old):
            a, c = getattr(old, f.name), getattr(new, f.name)
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(a, c, err_msg=f.name)
            else:
                assert a == c, f.name
