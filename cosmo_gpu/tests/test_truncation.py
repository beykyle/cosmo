from math import comb

import numpy as np
import pytest
from numba import njit
from numpy.typing import NDArray

from cosmo_gpu.basis import (
    SpeciesBasis,
    _assemble,
    build_basis,
    build_species_basis,
    species_partitions,
)
from cosmo_gpu.modelspace import ModelSpace, load_model_space, parse_nucleus
from cosmo_gpu.truncation import (
    Truncation,
    make_truncation,
    min_quanta,
    orbit_quanta,
    parse_hw,
    parse_rejection,
)

ONE = np.uint64(1)


@njit(cache=True)
def enumerate_determinants(n_bits: int, n_particles: int, count: int) -> NDArray[np.uint64]:
    """All ``count`` = C(n_bits, n_particles) bit patterns with ``n_particles`` bits set, ascending.

    Uses Gosper's hack.
    """
    out = np.empty(count, dtype=np.uint64)
    if n_particles == 0:
        out[0] = np.uint64(0)
        return out
    v = (ONE << np.uint64(n_particles)) - ONE
    for i in range(count):
        out[i] = v
        if i + 1 < count:
            c = v & (~v + ONE)
            r = v + c
            v = (((r ^ v) >> np.uint64(2)) // c) | r
    return out


@njit(cache=True)
def occupation_stats(
    dets: NDArray[np.uint64],
    morb_orbit: NDArray[np.int32],
    morb_m2: NDArray[np.int32],
    n_orbits: int,
) -> tuple[NDArray[np.int32], NDArray[np.int16]]:
    """Per determinant: total 2M and occupation of each orbit."""
    n = dets.shape[0]
    nm = morb_orbit.shape[0]
    m2 = np.zeros(n, dtype=np.int32)
    occ = np.zeros((n, n_orbits), dtype=np.int16)
    for i in range(n):
        s = dets[i]
        for k in range(nm):
            if (s >> np.uint64(k)) & ONE:
                m2[i] += morb_m2[k]
                occ[i, morb_orbit[k]] += 1
    return m2, occ


def build_species_basis_full(space: ModelSpace, n_particles: int) -> SpeciesBasis:
    """Enumerate all C(n_morbits, n) determinants: the reference for the partition builder."""
    nm = space.n_morbits
    dets = enumerate_determinants(nm, n_particles, comb(nm, n_particles))
    m2, occ = occupation_stats(dets, space.morb_orbit, space.morb_m2, space.n_orbits)
    partitions, part_id = np.unique(occ, axis=0, return_inverse=True)
    return _assemble(space, n_particles, dets, m2, part_id.reshape(-1), partitions)


def keeps(tr: Truncation, part_p: NDArray[np.int16], part_n: NDArray[np.int16]) -> bool:
    """Scalar reference of the block predicate: is (proton, neutron partition) kept."""
    if tr.hw is not None:
        q = orbit_quanta(tr.space)
        excess = int(part_p @ q) + int(part_n @ q) - tr.min_quanta_p - tr.min_quanta_n
        if not tr.hw[0] <= excess <= tr.hw[1]:
            return False
    for rule in tr.occupation:
        occ = int(part_p[list(rule.proton_orbits)].sum()) + int(
            part_n[list(rule.neutron_orbits)].sum()
        )
        if not rule.nmin <= occ <= rule.nmax:
            return False
    return True


@pytest.fixture(scope="module")
def psdpf():
    return load_model_space("spsdpf")


def test_quanta(psdpf):
    np.testing.assert_array_equal(orbit_quanta(psdpf), [0, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    assert min_quanta(psdpf, 2) == 0
    assert min_quanta(psdpf, 8) == 6  # 0s^2 0p^6
    assert min_quanta(psdpf, 10) == 10  # + 2 in sd


def test_parse():
    assert parse_hw("1:1") == (1, 1)
    assert parse_hw("2") == (0, 2)
    sd = load_model_space("sd")
    r = parse_rejection("1s1,0d3:pn:0:2", sd)
    assert r.proton_orbits == (True, False, True)
    assert r.neutron_orbits == (True, False, True)
    assert parse_rejection("0d5:p:1:3", sd).neutron_orbits == (False, False, False)
    with pytest.raises(ValueError, match="not in sd"):
        parse_rejection("0f7:pn:0:1", sd)


@pytest.mark.parametrize("n", range(13))
def test_partition_first_equals_full_enumeration(sd_space, n):
    a = build_species_basis(sd_space, n)
    b = build_species_basis_full(sd_space, n)
    for f in (
        "dets",
        "sub_start",
        "sub_m2",
        "sub_partition",
        "sorted_dets",
        "det_sub",
        "det_local",
    ):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)


def test_partition_quanta_cap(psdpf):
    parts = species_partitions(psdpf, 10, max_quanta=11)
    q = orbit_quanta(psdpf)
    assert all(int(np.dot(p, q)) <= 11 for p in parts)
    assert all(sum(p) == 10 for p in parts)


# Dimensions from CoSMo's XsysmbsOMP (bench-psdpf/*_1hw-.xml and tests/data/cosmo_fsu9)
@pytest.mark.parametrize(
    ("nucleus", "parity", "hw", "dim"),
    [
        ("20Ne", -1, (1, 1), 26_600),
        ("22Na", -1, (1, 1), 218_924),
        ("24Mg", -1, (1, 1), 978_948),
        ("28Si", -1, (1, 1), 3_834_452),
        ("33Al", 1, (0, 0), 119),
        ("33Al", -1, (1, 1), 23_842),
    ],
)
def test_psdpf_dimensions_match_cosmo(psdpf, nucleus, parity, hw, dim):
    Z, N = parse_nucleus(nucleus)
    b = build_basis(psdpf, Z, N, parity=parity, truncation=make_truncation(psdpf, Z, N, hw))
    assert b.dim == dim


def test_block_predicate_matches_vectorized(psdpf):
    Z, N = parse_nucleus("20Ne")
    tr = make_truncation(psdpf, Z, N, (1, 1), (parse_rejection("0f7,0f5,1p3,1p1:pn:0:1", psdpf),))
    b = build_basis(psdpf, Z, N, parity=-1, truncation=tr)
    for B in range(b.n_blocks):
        assert keeps(
            tr, b.protons.sub_partition[b.block_psub[B]], b.neutrons.sub_partition[b.block_nsub[B]]
        )


def test_wrong_parity_is_empty(psdpf):
    Z, N = parse_nucleus("20Ne")
    b = build_basis(psdpf, Z, N, parity=-1, truncation=make_truncation(psdpf, Z, N, (0, 0)))
    assert b.dim == 0


def test_occupation_rejection_matches_cosmo(sd_space):
    """24Mg USDB with at most 2 nucleons in 1s1 + 0d3: CoSMo XsysmbsOMP gives 2829 states."""
    Z, N = parse_nucleus("24Mg")
    zv, nv = Z - 8, N - 8
    rule = parse_rejection("1s1,0d3:pn:0:2", sd_space)
    b = build_basis(sd_space, zv, nv, truncation=make_truncation(sd_space, zv, nv, None, (rule,)))
    assert b.dim == 2829
