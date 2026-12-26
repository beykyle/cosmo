"""Rectangular operator tables (a+, a, charge exchange) against the stored oracle."""

from __future__ import annotations

import numpy as np
import pytest

from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.modelspace import load_model_space
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import (
    ANNIHILATE_N,
    ANNIHILATE_P,
    CREATE_N,
    CREATE_P,
    CX_NP,
    CX_PN,
    TRANSFER_DELTA,
    expand_to_csr,
    make_moves,
    transfer_tables,
)
from cosmo_gpu.truncation import make_truncation

from .reference import TransferTerms, transfer_operator

KINDS = [CREATE_P, ANNIHILATE_P, CREATE_N, ANNIHILATE_N, CX_PN, CX_NP]


def _terms(kind: int, nm: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    c = rng.integers(0, nm, 8).astype(np.int32)
    a = rng.integers(0, nm, 8).astype(np.int32)
    if kind in (CREATE_P, CREATE_N):
        a[:] = 0
    if kind in (ANNIHILATE_P, ANNIHILATE_N):
        c[:] = 0
    return c, a, rng.standard_normal(8)


def _assert_equal(dst: MBasis, src: MBasis, kind: int, seed: int = 0) -> None:
    c, a, v = _terms(kind, src.space.n_morbits, seed)
    ref = transfer_operator(dst, src, TransferTerms(kind, c, a, v))
    got = expand_to_csr(transfer_tables(dst, src, kind, c, a, v))
    assert got.shape == ref.shape
    if ref.nnz:
        assert abs(ref - got).max() == 0.0
    else:
        assert got.nnz == 0


def _sd(z: int, n: int, m2: int) -> MBasis:
    return build_basis(load_model_space("sd"), z, n, m2=m2)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dm2", [-1, 1])
def test_sd_equals_stored(kind, dm2):
    """Even to odd A and back, both species, both signs of m; each 0.0 off the oracle."""
    dz, dn = TRANSFER_DELTA[kind]
    for z, n in ((3, 2), (2, 4), (1, 1)):
        src = _sd(z, n, (z + n) % 2)
        if dz + dn:  # one more or one fewer nucleon: M changes by m
            dst = _sd(z + dz, n + dn, src.m2 + dm2)
        else:  # charge exchange: same A, M changes by m_c - m_a (any)
            dst = _sd(z + dz, n + dn, src.m2 + 1 + dm2)
        _assert_equal(dst, src, kind, seed=z + 3 * n)


@pytest.mark.parametrize("kind", KINDS)
def test_truncated_parity_changing_bases(kind):
    """20Ne 0hw+ to 1hw- in spsdpf: the species bases are pruned differently on the two sides
    and the operator changes parity; every kind gives a nonzero operator here."""
    space = load_model_space("spsdpf")
    z, n = 10, 10
    src = build_basis(space, z, n, parity=1, truncation=make_truncation(space, z, n, (0, 0)))
    dz, dn = TRANSFER_DELTA[kind]
    z2, n2 = z + dz, n + dn
    par = space.orbit_parity[space.morb_orbit]
    odd, even = np.flatnonzero(par < 0), np.flatnonzero(par > 0)
    rng = np.random.default_rng(kind)
    c = np.concatenate([odd, rng.choice(odd, 30)]).astype(np.int32)  # every odd m-orbit
    pool = even if kind in (CX_PN, CX_NP) else odd
    a = np.concatenate([odd if pool is odd else rng.choice(even, len(odd)), rng.choice(pool, 30)])
    a = a.astype(np.int32)
    v = rng.standard_normal(len(c))
    for m2 in (src.m2 - 1, src.m2 + 1) if dz + dn else (src.m2,):
        dst = build_basis(
            space, z2, n2, m2=m2, parity=-1, truncation=make_truncation(space, z2, n2, (1, 1))
        )
        assert dst.dim > 0
        ref = transfer_operator(dst, src, TransferTerms(kind, c, a, v))
        got = expand_to_csr(transfer_tables(dst, src, kind, c, a, v))
        assert ref.nnz > 0
        assert abs(ref - got).max() == 0.0


def test_no_protons_and_empty_or_bad_terms():
    """The 17O-18O-19O chain (Z = 0); no terms is the zero operator; bad indices raise."""
    for n in (1, 2):
        for kind in (CREATE_N, ANNIHILATE_N):
            dn = TRANSFER_DELTA[kind][1]
            if n + dn < 0:
                continue
            src = _sd(0, n, n % 2)
            _assert_equal(_sd(0, n + dn, (n + dn) % 2), src, kind, seed=n)
    src, dst = _sd(2, 2, 0), _sd(2, 3, 1)
    assert expand_to_csr(transfer_tables(dst, src, CREATE_N, [], [], [])).nnz == 0
    with pytest.raises(ValueError, match="m-orbit"):
        transfer_tables(dst, src, CREATE_N, [src.space.n_morbits], [0], [1.0])
    with pytest.raises(ValueError, match="one entry per term"):
        transfer_tables(dst, src, CREATE_N, [0, 1], [0], [1.0])
    with pytest.raises(ValueError, match="permutation"):
        src.permuted(np.arange(src.n_blocks - 1))
    from cosmo_gpu.operator_tables import jump_tables

    none = jump_tables(
        src.protons, src.protons, src.space, make_moves(src.space, np.zeros((0, 2), np.int32))
    )
    assert len(none.src) == 0  # a Hamiltonian without pn terms has empty jump tables


def test_applied_on_the_fly_equals_stored():
    src = _sd(2, 3, 1)
    dst = _sd(2, 4, 0)
    c, a, v = _terms(CREATE_N, src.space.n_morbits, 5)
    ref = transfer_operator(dst, src, TransferTerms(CREATE_N, c, a, v))
    x = np.random.default_rng(2).standard_normal((3, src.dim))
    got = OnTheFlyOperator(transfer_tables(dst, src, CREATE_N, c, a, v)).matvec(x)
    np.testing.assert_allclose(got, (ref @ x.T).T, rtol=0, atol=1e-13)


def test_wrong_particle_numbers_and_mixed_moves_raise():
    src = _sd(2, 2, 0)
    with pytest.raises(ValueError, match="changes"):
        transfer_tables(_sd(2, 2, 1), src, CREATE_N, [0], [0], [1.0])
    from cosmo_gpu.operator_tables import jump_tables

    moves = make_moves(src.space, np.array([[0, 1], [2, -1]]))
    with pytest.raises(ValueError, match="one kind"):
        jump_tables(src.protons, src.protons, src.space, moves)


def _positions(basis: MBasis, order: np.ndarray) -> np.ndarray:
    """Index in ``basis.permuted(order)`` of every state of ``basis``."""
    off = basis.block_offset
    sizes = np.diff(off)[order]
    new_off = np.concatenate([[0], np.cumsum(sizes)])
    pos = np.empty(basis.dim, dtype=np.int64)
    for i, b in enumerate(order):
        pos[off[b] : off[b + 1]] = np.arange(new_off[i], new_off[i + 1])
    return pos


def test_tables_on_permuted_bases_are_the_permuted_operator():
    """Multi-GPU runs deal blocks to ranks and renumber them (5.2b): pivots then go from one
    permuted basis to another, so the tables must follow both permutations."""
    src, dst = _sd(2, 2, 0), _sd(2, 3, 1)
    rng = np.random.default_rng(8)
    o_src, o_dst = rng.permutation(src.n_blocks), rng.permutation(dst.n_blocks)
    c, a, v = _terms(CREATE_N, src.space.n_morbits, 9)
    ref = expand_to_csr(transfer_tables(dst, src, CREATE_N, c, a, v)).toarray()
    got = expand_to_csr(
        transfer_tables(dst.permuted(o_dst), src.permuted(o_src), CREATE_N, c, a, v)
    ).toarray()
    p_src, p_dst = _positions(src, o_src), _positions(dst, o_dst)
    np.testing.assert_array_equal(got[np.ix_(p_dst, p_src)], ref)
