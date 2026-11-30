"""One-body operator tables between bases whose species bases differ (truncations).

The untouched species then needs an explicit identity table: reusing the destination
sub-block index as the source one gave a wrong (here empty) operator (review of Nov 29,
2026). ``tests.reference.build_operator`` is the oracle.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.modelspace import load_model_space
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import expand_to_csr, one_body_tables
from cosmo_gpu.truncation import make_truncation

from .reference import OperatorTerms, build_operator


@pytest.fixture(scope="module")
def bases() -> tuple[MBasis, MBasis]:
    """spsdpf Z = N = 2: 0-2ħω positive parity and 1ħω negative parity."""
    space = load_model_space("spsdpf")
    plus = build_basis(
        space, 2, 2, m2=0, parity=1, truncation=make_truncation(space, 2, 2, (0, 2), ())
    )
    minus = build_basis(
        space, 2, 2, m2=0, parity=-1, truncation=make_truncation(space, 2, 2, (1, 1), ())
    )
    assert plus.protons.dets.shape != minus.protons.dets.shape  # the species bases differ
    return plus, minus


def _terms(space, rng: np.random.Generator) -> list[tuple[int, int, float]]:
    """Every parity-changing ``a+_c a_a`` with ``m_c = m_a``, random strengths."""
    par = space.orbit_parity[space.morb_orbit]
    m2 = space.morb_m2
    pairs = [
        (c, a)
        for c in range(space.n_morbits)
        for a in range(space.n_morbits)
        if par[c] != par[a] and m2[c] == m2[a]
    ]
    return [(int(c), int(a), float(rng.standard_normal())) for c, a in pairs]


def _reference(dst, src, p_terms, n_terms):
    def arr(t):
        return (
            np.array([(c, a) for c, a, _ in t], np.int32).reshape(-1, 2),
            np.array([v for *_, v in t], np.float64),
        )

    (op, opv), (on, onv) = arr(p_terms), arr(n_terms)
    return build_operator(dst, src, OperatorTerms(ob_p=op, ob_p_v=opv, ob_n=on, ob_n_v=onv))


@pytest.mark.parametrize("species", ["p", "n", "pn"])
@pytest.mark.parametrize("direction", ["minus_to_plus", "plus_to_minus"])
def test_one_body_between_different_species_bases(bases, species, direction):
    plus, minus = bases
    dst, src = (plus, minus) if direction == "minus_to_plus" else (minus, plus)
    rng = np.random.default_rng(7)
    p_terms = _terms(src.space, rng) if "p" in species else []
    n_terms = _terms(src.space, rng) if "n" in species else []
    tables = one_body_tables(dst, src, p_terms, n_terms)
    ref = _reference(dst, src, p_terms, n_terms)
    got = expand_to_csr(tables)
    assert ref.nnz > 30
    assert got.shape == ref.shape
    assert abs(got - ref).max() < 1e-12
    x = rng.standard_normal((2, src.dim))
    np.testing.assert_allclose(OnTheFlyOperator(tables).matvec(x), (ref @ x.T).T, atol=1e-12)
