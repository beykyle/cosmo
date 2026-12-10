"""Level densities by stochastic Lanczos quadrature, against counts of discrete states.

``all_states`` gives every level of 20Ne (D = 640) and 22Na (D = 6,116) with its J; the lowest-M
basis holds each level once, so its eigenvalues are the levels. Counts are compared after the
Gaussian folding of ``cumulative`` (width 1 MeV, above the Ritz spacing): a bare step is
biased in the dense part of the spectrum by the position of the quadrature nodes, the same
for every pivot (``level_density.cumulative``).
"""

from __future__ import annotations

import threading
from functools import cache

import numpy as np
import pytest
from scipy import special

from cosmo_gpu.angular import jj
from cosmo_gpu.backend import NumpyBackend
from cosmo_gpu.basis import build_basis
from cosmo_gpu.center_of_mass import j2_interaction
from cosmo_gpu.distributed import DistributedBackend, Layout, dealt_order, permute_tables
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.level_density import (
    Quadrature,
    basis_j2_range,
    cumulative,
    rademacher_pivots,
    smooth,
    stochastic_quadrature,
)
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import hamiltonian_tables
from cosmo_gpu.strength import project_j

from .reference_spectroscopy import Spectrum, all_states
from .systems import build_system, dist_h, run_ranks
from .threadcomm import ThreadComm

WIDTH = 1.0  # MeV: the Gaussian folding of the comparisons


@cache
def _ops(nucleus: str):
    """Basis, H and J^2 (CPU kernel) of an sd-shell nucleus with USDB."""
    s = build_system(nucleus)
    h = OnTheFlyOperator(hamiltonian_tables(s.basis, s.inter)).matvec
    j2 = OnTheFlyOperator(hamiltonian_tables(s.basis, j2_interaction(s.space))).matvec
    return s, h, j2


@cache
def _exact(nucleus: str) -> Spectrum:
    s = build_system(nucleus)
    return all_states(s.basis, s.inter)


def _run(nucleus: str, by_j: bool = False, **kw) -> list[Quadrature]:
    s, h, j2 = _ops(nucleus)
    jp = (j2, basis_j2_range(s.basis)) if by_j else None
    opts = {"n_pivots": 16, "n_steps": 100, "seed": 3} | kw
    return stochastic_quadrature(h, s.basis.dim, backend=NumpyBackend(), j_projection=jp, **opts)


def _folded_count(levels: np.ndarray, grid: np.ndarray, width: float = WIDTH) -> np.ndarray:
    """Exact N(E) folded as ``cumulative`` folds the quadrature."""
    x = (grid[:, None] - levels[None, :]) / (width * np.sqrt(2.0))
    return np.asarray((0.5 * (1.0 + special.erf(x))).sum(axis=1))


def _grid(ex: Spectrum, n: int = 12, span: float = 30.0) -> np.ndarray:
    return np.linspace(ex.energies[0] + 1.0, ex.energies[0] + span, n)


# ---- pivots ------------------------------------------------------------------------------------


def test_rademacher_pivots_are_signs_of_one_stream():
    dim = 1000
    P = rademacher_pivots(0, 5, dim, 11, NumpyBackend())
    assert set(np.unique(P)) == {-1.0, 1.0}
    np.testing.assert_array_equal(np.einsum("ij,ij->i", P, P), dim)
    # pivot 3 alone is row 3 of the block: independent of the block size
    np.testing.assert_array_equal(rademacher_pivots(3, 1, dim, 11, NumpyBackend())[0], P[3])
    assert not np.array_equal(rademacher_pivots(0, 1, dim, 12, NumpyBackend())[0], P[0])
    # E|<n|r>|^2 = 1: over many pivots each component's square is 1, cross terms average out
    Q = rademacher_pivots(0, 4000, 50, 1, NumpyBackend())
    cov = Q.T @ Q / len(Q)
    assert np.max(np.abs(cov - np.eye(50))) < 0.08


# ---- exactness ---------------------------------------------------------------------------------


def test_weights_sum_to_the_dimension():
    s, _, _ = _ops("20Ne")
    for q in _run("20Ne", n_pivots=5, n_steps=30, block=2):
        assert q.weights.sum() == pytest.approx(s.basis.dim, rel=1e-12)
        assert q.two_j is None


def test_quadrature_reproduces_the_moments():
    """sum_k w theta^m = r^T H^m r for m < 2N (H shifted and scaled to [-1, 1])."""
    s, h, _ = _ops("20Ne")
    n = 8
    quads = _run("20Ne", n_pivots=3, n_steps=n)
    ex = _exact("20Ne").energies
    c, a = 0.5 * (ex[0] + ex[-1]), 0.5 * (ex[-1] - ex[0])
    P = rademacher_pivots(0, 3, s.basis.dim, 3, NumpyBackend())
    for q, r in zip(quads, P, strict=True):
        v = r.copy()
        for m in range(2 * n):
            want = float(r @ v)
            got = float(np.sum(q.weights * ((q.energies - c) / a) ** m))
            assert got == pytest.approx(want, rel=1e-9, abs=1e-9 * s.basis.dim)
            v = (h(v[None, :])[0] - c * v) / a


def test_reorthogonalized_full_run_is_the_exact_spectrum():
    """N = D with reorthogonalization: the Ritz values are every level of 20Ne, the weights
    |<n|r>|^2."""
    s, _, _ = _ops("20Ne")
    ex = _exact("20Ne")
    d = s.basis.dim
    quads = _run("20Ne", n_pivots=2, n_steps=d, reorthogonalize=True)
    P = rademacher_pivots(0, 2, d, 3, NumpyBackend())
    for q, r in zip(quads, P, strict=True):
        assert len(q.energies) == d
        np.testing.assert_allclose(q.energies, ex.energies, rtol=0, atol=1e-9)
        np.testing.assert_allclose(q.weights, (ex.vectors @ r) ** 2, rtol=0, atol=1e-7)


# ---- statistics against the full spectrum --------------------------------------------------------


@pytest.mark.parametrize(("nucleus", "steps"), [("20Ne", 100), ("22Na", 150)])
def test_counts_agree_with_the_exact_levels(nucleus: str, steps: int):
    ex = _exact(nucleus)
    grid = _grid(ex)
    quads = _run(nucleus, n_pivots=32, n_steps=steps)
    n, err = cumulative(quads, grid, WIDTH, n_pivots=32)
    want = _folded_count(ex.energies, grid)
    assert np.all(np.abs(n - want) <= 4.0 * err + 1e-6 * want), (n, want, err)
    rho, rho_err = smooth(quads, grid, WIDTH, n_pivots=32)
    x = (grid[:, None] - ex.energies[None, :]) / WIDTH
    rho_want = np.exp(-0.5 * x**2).sum(axis=1) / (WIDTH * np.sqrt(2.0 * np.pi))
    assert np.all(np.abs(rho - rho_want) <= 4.0 * rho_err + 1e-6 * rho_want)


def test_error_shrinks_as_one_over_sqrt_r():
    """22Na, 128 pivots: the spread of the means of 16 groups of 8 is 4 times the standard
    error of the mean of all 128, and that mean agrees with the exact count."""
    ex = _exact("22Na")
    grid = _grid(ex, 8)
    quads = _run("22Na", n_pivots=128, n_steps=100, block=16)
    groups = [[q for q in quads if q.pivot // 8 == g] for g in range(16)]
    means = np.array([_group_mean(g, grid) for g in groups])
    spread8 = means.std(axis=0, ddof=1)
    n128, err128 = cumulative(quads, grid, WIDTH, n_pivots=128)
    ratio = float(np.mean(spread8) / np.mean(err128))
    assert 2.8 < ratio < 5.5, ratio
    want = _folded_count(ex.energies, grid)
    assert np.all(np.abs(n128 - want) <= 4.0 * err128), (n128, want, err128)


def _group_mean(group: list[Quadrature], grid: np.ndarray) -> np.ndarray:
    """N(E) of one group of pivots (renumbered from 0)."""
    first = min(q.pivot for q in group)
    renum = [
        Quadrature(q.pivot - first, q.two_j, q.energies, q.weights, q.residuals) for q in group
    ]
    return cumulative(renum, grid, WIDTH, n_pivots=8)[0]


def test_same_seed_is_bitwise_reproducible():
    a = _run("20Ne", n_pivots=4, n_steps=20, block=3)
    b = _run("20Ne", n_pivots=4, n_steps=20, block=4)
    c = _run("20Ne", n_pivots=4, n_steps=20, block=4, seed=4)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x.energies, y.energies, rtol=0, atol=1e-11)
    for x, y in zip(b, _run("20Ne", n_pivots=4, n_steps=20, block=4), strict=True):
        np.testing.assert_array_equal(x.energies, y.energies)
        np.testing.assert_array_equal(x.weights, y.weights)
    assert not np.array_equal(b[0].energies, c[0].energies)


# ---- J resolution ------------------------------------------------------------------------------


def test_j_parts_sum_to_the_pivot():
    """Per pivot, the J parts' weights sum to D, and their moments to the total's."""
    s, _, _ = _ops("20Ne")
    total = _run("20Ne", n_pivots=4, n_steps=30)
    parts = _run("20Ne", by_j=True, n_pivots=4, n_steps=30)
    j2s = {q.two_j for q in parts}
    assert j2s <= set(range(0, 17, 2))
    assert len(j2s) >= 8
    for t in total:
        mine = [q for q in parts if q.pivot == t.pivot]
        w = sum(q.weights.sum() for q in mine)
        assert w == pytest.approx(s.basis.dim, rel=1e-10)
        for m in (1, 2, 3):
            got = sum(float(np.sum(q.weights * q.energies**m)) for q in mine)
            want = float(np.sum(t.weights * t.energies**m))
            assert got == pytest.approx(want, rel=1e-10)


@pytest.mark.parametrize("nucleus", ["20Ne", "22Na"])
def test_density_per_j_agrees_with_the_exact_counts(nucleus: str):
    ex = _exact(nucleus)
    grid = _grid(ex, 8)
    quads = _run(nucleus, by_j=True, n_pivots=32, n_steps=100)
    j2_exact = np.rint(2 * ex.spins).astype(int)
    for j2 in sorted({q.two_j for q in quads if q.two_j is not None}):
        mine = [q for q in quads if q.two_j == j2]
        levels = ex.energies[j2_exact == j2]
        # the J share of |r|^2 counts the levels of that J
        share = np.array([0.0] * 32)
        for q in mine:
            share[q.pivot] += q.weights.sum()
        assert abs(share.mean() - len(levels)) <= 4.0 * share.std(ddof=1) / np.sqrt(32) + 1e-6
        n, err = cumulative(mine, grid, WIDTH, n_pivots=32)
        want = _folded_count(levels, grid)
        assert np.all(np.abs(n - want) <= 4.0 * err + 1e-6 * (1 + want)), (j2, n, want, err)


# ---- larger spaces -----------------------------------------------------------------------------


@pytest.mark.slow
def test_24mg_low_energy_count_agrees_with_block_lanczos():
    """24Mg sd (D = 28,503): the lowest 200 levels from block Lanczos give N(E) at low energy."""
    from cosmo_gpu.solve import compute_levels

    lev = compute_levels("24Mg", "sd", "usdb", 200)
    assert lev.converged
    e = np.sort(lev.energies)
    top = e[-1] - 4.0 * WIDTH  # the folded count is complete below here
    grid = np.linspace(e[0] + 1.0, top, 8)
    s = build_system("24Mg")
    h = OnTheFlyOperator(hamiltonian_tables(s.basis, s.inter)).matvec
    quads = stochastic_quadrature(
        h, s.basis.dim, n_pivots=32, n_steps=200, backend=NumpyBackend(), seed=5
    )
    n, err = cumulative(quads, grid, WIDTH, n_pivots=32)
    want = _folded_count(e, grid)
    assert np.all(np.abs(n - want) <= 4.0 * err + 1e-6 * (1 + want)), (n, want, err)


# ---- distributed -------------------------------------------------------------------------------


@pytest.mark.parametrize("n_ranks", [2, 3])
@pytest.mark.parametrize("by_j", [False, True])
def test_thread_ranks_equal_one_device(n_ranks: int, by_j: bool):
    """Blocks dealt and renumbered as on several GPUs: the pivots are the same vectors of the
    built basis (bitwise), and the quadrature equals the single-device one."""
    s, _, _ = _ops("20Ne")
    kw = {"n_pivots": 5, "n_steps": 25, "block": 3, "seed": 9}
    single = _run("20Ne", by_j=by_j, **kw)
    th = hamiltonian_tables(s.basis, s.inter)
    order, bounds = dealt_order(th, n_ranks)
    tp = permute_tables(th, order)
    tj = permute_tables(hamiltonian_tables(s.basis, j2_interaction(s.space)), order)
    layout = Layout(bounds, tp.dst.block_offset)
    lock = threading.Lock()
    built = rademacher_pivots(0, 5, s.basis.dim, 9, NumpyBackend())

    def rank(comm: ThreadComm):
        h = dist_h(tp, comm, lock, layout)
        backend = DistributedBackend(NumpyBackend(), comm, layout, s.basis.block_offset, order)
        shard = rademacher_pivots(0, 5, s.basis.dim, 9, backend)
        jp = (dist_h(tj, comm, lock, layout), basis_j2_range(s.basis)) if by_j else None
        quads = stochastic_quadrature(
            h,
            s.basis.dim,
            backend=backend,
            j_projection=jp,
            n_pivots=5,
            n_steps=25,
            block=3,
            seed=9,
        )
        return backend.segments, shard, quads

    for segments, shard, quads in run_ranks(n_ranks, rank):
        want = np.concatenate([np.empty((5, 0))] + [built[:, a : a + n] for a, n in segments], 1)
        np.testing.assert_array_equal(shard, want)
        assert [(q.pivot, q.two_j) for q in quads] == [(q.pivot, q.two_j) for q in single]
        # a J part whose levels run out ends its plain recurrence with a small beta (4e-4 for
        # the 2J = 14 part of pivot 3), not zero: whether it falls below J_PART_BREAKDOWN
        # depends on the summation order, so the number of Ritz values of such a part may
        # differ with the rank count; the moments below, which set any folded density, do not
        if not by_j:
            assert [len(q.energies) for q in quads] == [len(q.energies) for q in single]
        for got, ref in zip(quads, single, strict=True):
            if not by_j:
                np.testing.assert_allclose(got.energies, ref.energies, rtol=0, atol=1e-11)
                np.testing.assert_allclose(got.weights, ref.weights, rtol=1e-9, atol=1e-9)
            # a J part keeps rounding of the other J (1e-12), which the recurrence amplifies
            # where those lie outside its J's spectrum: Ritz values beyond the converged ones
            # move with the rounding, but the moments, which set any folded density, do not
            for m in range(10):
                mom = [float(np.sum(q.weights * (q.energies / 40.0) ** m)) for q in (got, ref)]
                assert mom[0] == pytest.approx(mom[1], rel=1e-11, abs=1e-12 * s.basis.dim)
        grid = np.linspace(-40.0, 0.0, 9)
        for j2 in {q.two_j for q in single}:
            got_n = cumulative([q for q in quads if q.two_j == j2], grid, WIDTH, n_pivots=5)[0]
            ref_n = cumulative([q for q in single if q.two_j == j2], grid, WIDTH, n_pivots=5)[0]
            np.testing.assert_allclose(got_n, ref_n, rtol=0, atol=1e-2)


# ---- review fixes ------------------------------------------------------------------------------


def test_leja_order_starts_farthest_and_is_a_permutation():
    from cosmo_gpu.strength import leja_order

    nodes = [jj(o) for o in range(0, 33, 2) if o != 8]
    seq = leja_order(nodes, jj(8))
    assert sorted(seq) == list(range(len(nodes)))
    assert nodes[seq[0]] == max(nodes)  # the farthest from J(J+1) = 20


@cache
def _fp_ops(nucleus: str):
    s = build_system(nucleus, "fp", "gx1a")
    j2 = OnTheFlyOperator(hamiltonian_tables(s.basis, j2_interaction(s.space))).matvec
    return s, j2


def test_j_parts_sum_to_the_pivot_over_a_wide_j_range():
    """46Ti fp (2J = 0..32): lowest-J'-first projection leaves 3.5e-8 of the pivot, which the
    run refused; in Leja order the parts add back to it to 1e-9, and parts above the basis's
    largest J (a range widened by 2 J values) are rounding only and are dropped."""
    s, j2 = _fp_ops("46Ti")
    lo, hi = basis_j2_range(s.basis)
    assert (lo, hi) == (0, 32)
    P = rademacher_pivots(0, 2, s.basis.dim, 0, NumpyBackend())
    for leja, worst in ((True, 1e-9), (False, None)):
        total = sum(
            project_j(j2, P, tj, (lo, hi), NumpyBackend(), leja=leja) for tj in range(lo, hi + 1, 2)
        )
        err = float(np.max(np.sqrt(((total - P) ** 2).sum(axis=1) / s.basis.dim)))
        if worst is not None:
            assert err < worst
        else:
            assert err > 1e-8  # the old order, for the record
    h = OnTheFlyOperator(hamiltonian_tables(s.basis, s.inter)).matvec
    quads = stochastic_quadrature(
        h,
        s.basis.dim,
        n_pivots=2,
        n_steps=5,
        backend=NumpyBackend(),
        j_projection=(j2, (lo, hi + 4)),
    )
    assert {q.two_j for q in quads} == set(range(lo, hi + 1, 2))
    for p in range(2):
        w = sum(q.weights.sum() for q in quads if q.pivot == p)
        assert w == pytest.approx(s.basis.dim, rel=1e-9)


def test_density_by_j_runs_in_the_fp_shell(tmp_path):
    """The reviewer's refused command: ``density 46Ti fp gx1a --by-j``."""
    from cosmo_gpu.cli import main

    out = tmp_path / "o46"
    argv = ["density", "46Ti", "fp", "gx1a", "--out", str(out), "--pivots", "2", "--steps", "10"]
    assert main([*argv, "--by-j"]) == 0
    assert (out / "density_quadrature.csv").exists()


def test_helpers_take_the_pivot_count():
    """A J with no part in the last pivot: R comes from the caller, not the largest index."""
    one = Quadrature(0, 4, np.array([0.0]), np.array([2.0]), np.zeros(1))
    n, _ = cumulative([one], np.array([1.0]), n_pivots=2)
    assert n[0] == pytest.approx(1.0)  # (2 + 0) / 2
    rho, _ = smooth([one], np.array([0.0]), 1.0, n_pivots=4)
    assert rho[0] == pytest.approx(2.0 / np.sqrt(2.0 * np.pi) / 4)
    with pytest.raises(ValueError, match="outside 0..0"):
        cumulative(
            [Quadrature(1, 4, one.energies, one.weights, one.residuals)], np.zeros(1), n_pivots=1
        )


class _Tight(NumpyBackend):
    """A host backend that reports little free memory (one rank's GPU nearly full)."""

    def free_bytes(self) -> int:
        return 10**6


def test_memory_refusal_is_collective():
    """--reorthogonalize with one rank short of memory: every rank raises MemoryError (each
    rank's own free memory would make that rank alone raise and the others wait forever)."""
    from .threadcomm import ThreadGroup

    s, _, _ = _ops("20Ne")
    th = hamiltonian_tables(s.basis, s.inter)
    order, bounds = dealt_order(th, 2)
    tp = permute_tables(th, order)
    layout = Layout(bounds, tp.dst.block_offset)
    lock = threading.Lock()
    group = ThreadGroup(2)
    group.barrier = threading.Barrier(2, timeout=60)  # a hang fails instead of blocking
    seen: list[object] = [None, None]

    def rank(r: int) -> None:
        comm = group.comm(r)
        local = _Tight() if r == 1 else NumpyBackend()
        backend = DistributedBackend(local, comm, layout, s.basis.block_offset, order)
        try:
            stochastic_quadrature(
                dist_h(tp, comm, lock, layout),
                s.basis.dim,
                n_pivots=2,
                n_steps=300,
                backend=backend,
                reorthogonalize=True,
            )
        except BaseException as e:
            seen[r] = e

    threads = [threading.Thread(target=rank, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(isinstance(e, MemoryError) for e in seen), seen


def _holds_m2(space, zv, nv, parity, trunc, m2) -> bool:
    """Whether the basis of this truncation and parity has a state at 2M = ``m2``."""
    try:
        return build_basis(space, zv, nv, m2=m2, parity=parity, truncation=trunc).dim > 0
    except ValueError:  # no partition, or no block, at this 2M
        return False


def test_by_j_truncated_j_range_and_parts():
    """56Fe in fp with at most 3 nucleons outside 0f7/2 (D = 8,738) holds 2J = 0..30 only.

    The species' largest 2M (28 + 28 = 56) ignores the truncation; ``basis_j2_range`` must not.
    Truth comes from the bases of the same truncation at 2M = 30 (nonempty) and 32 (empty).
    On that range the J^2 run ends at the J count (16 steps), not on a rounding-level beta, and
    its parts add back to each pivot to 1e-13 and are J-pure. (This basis is too small to show
    the 5.5e-5 miss of the old polynomial filter on full 56Fe, D = 5e8; it does not try to.)
    """
    from cosmo_gpu.level_density import _j_parts, j_values
    from cosmo_gpu.strength import J_SPLIT_BREAKDOWN, _krylov
    from cosmo_gpu.truncation import OccupationRule, make_truncation

    space = load_model_space("fp")
    upper = tuple(o.name != "0f7" for o in space.orbits)
    trunc = make_truncation(space, 6, 10, None, (OccupationRule(upper, upper, 0, 3),))
    basis = build_basis(space, 6, 10, truncation=trunc)
    assert basis.dim == 8738
    assert _holds_m2(space, 6, 10, basis.parity, trunc, 30)
    assert not _holds_m2(space, 6, 10, basis.parity, trunc, 32)
    lo, hi = basis_j2_range(basis)
    assert (lo, hi) == (0, 30)

    be = NumpyBackend()
    j2 = OnTheFlyOperator(hamiltonian_tables(basis, j2_interaction(space))).matvec
    k, n_j = 4, j_values(lo, hi)
    assert n_j == 16
    P = rademacher_pivots(0, k, basis.dim, 1, be)
    alpha, beta, norm2, kb, _ = _krylov(j2, P, n_j, be, True, J_SPLIT_BREAKDOWN, np.full(k, n_j))
    assert kb is not None
    assert [len(a) for a in alpha] == [n_j] * k  # every J holds levels: the run ends at the cap
    total = np.zeros_like(P)
    for tj, (owner, coef) in _j_parts(
        alpha, beta, norm2, k, kb.shape[0], (lo, hi), basis.dim, 0
    ).items():
        part = coef @ kb
        total[owner] += part
        impurity = np.linalg.norm(j2(part) - jj(tj) * part, axis=1) / np.linalg.norm(part, axis=1)
        assert impurity.max() < 1e-8, (tj, impurity.max())  # 5e-10 measured
    rel = np.sqrt(((total - P) ** 2).sum(axis=1) / basis.dim)
    assert rel.max() <= 1e-13, rel

    inter = read_interaction(load_hamiltonian_spec("gx1a", "fp"), space, 16)
    h = OnTheFlyOperator(hamiltonian_tables(basis, to_mscheme(inter))).matvec
    quads = stochastic_quadrature(
        h,
        basis.dim,
        backend=be,
        j_projection=(j2, (lo, hi)),
        n_pivots=k,
        n_steps=10,
        block=k,
        seed=1,
    )
    assert {q.two_j for q in quads} == set(range(lo, hi + 1, 2))


@pytest.mark.parametrize(
    ("nucleus", "space_name", "ham", "j2_max"),
    [
        ("20Ne", "sd", "usdb", 16),
        ("22Na", "sd", "usdb", 22),
        ("46Ti", "fp", "gx1a", 32),
    ],
)
def test_untruncated_j_range_is_the_species_sum(nucleus, space_name, ham, j2_max):
    """Without a truncation the range is the largest proton plus neutron 2M, as before."""
    s = build_system(nucleus, space_name, ham)
    b = s.basis
    species = int(b.protons.sub_m2.max() + b.neutrons.sub_m2.max())
    assert basis_j2_range(b) == (abs(b.m2), species) == (abs(b.m2), j2_max)


def test_parity_cut_j_range():
    """20Ne in spsdpf at 1hbar-omega, negative parity: the pairs the truncation and parity keep
    reach 2M = 22 (the species alone would say 28)."""
    from cosmo_gpu.truncation import make_truncation

    s = build_system("20Ne", "spsdpf", "fsu9", parity=-1, hw=(1, 1))
    zv, nv = s.basis.protons.n_particles, s.basis.neutrons.n_particles
    trunc = make_truncation(s.space, zv, nv, (1, 1))
    assert basis_j2_range(s.basis) == (0, 22)
    assert _holds_m2(s.space, zv, nv, -1, trunc, 22)
    assert not _holds_m2(s.space, zv, nv, -1, trunc, 24)


@pytest.mark.parametrize(("n_val", "two_js"), [(2, {0, 4, 8, 12}), (3, {3, 5, 7, 9, 11, 15})])
def test_by_j_range_wider_than_the_j_values_present(n_val, two_js):
    """Neutrons confined to 0f7/2: (7/2)^2 holds J = 0, 2, 4, 6 and (7/2)^3 holds J = 3/2, 5/2,
    7/2, 9/2, 11/2, 15/2, so the basis's 2J range (all values from |2M| to the largest 2M) has
    gaps (and 2J = 1, 13 missing for three neutrons). Each pivot's J^2 run then ends before n_J
    steps; the parts must still be exactly the J values present and add back to the pivot."""
    from cosmo_gpu.strength import J_SPLIT_BREAKDOWN, _krylov
    from cosmo_gpu.truncation import OccupationRule, make_truncation

    space = load_model_space("fp")
    upper = tuple(o.name != "0f7" for o in space.orbits)
    none = tuple(False for _ in space.orbits)
    trunc = make_truncation(space, 0, n_val, None, (OccupationRule(none, upper, 0, 0),))
    basis = build_basis(space, 0, n_val, truncation=trunc)
    lo, hi = basis_j2_range(basis)
    assert (lo, hi) == (min(two_js) % 2, max(two_js))
    inter = read_interaction(load_hamiltonian_spec("kb3g", "fp"), space, n_val)
    h = OnTheFlyOperator(hamiltonian_tables(basis, to_mscheme(inter))).matvec
    j2 = OnTheFlyOperator(hamiltonian_tables(basis, j2_interaction(space))).matvec
    pivots = rademacher_pivots(0, 3, basis.dim, 4, NumpyBackend())
    n_j = (hi - lo) // 2 + 1
    alpha, _, _, _, _ = _krylov(
        j2, pivots, n_j, NumpyBackend(), True, J_SPLIT_BREAKDOWN, np.full(3, n_j)
    )
    assert all(len(a) <= len(two_js) for a in alpha)  # exhausted before the n_J cap
    quads = stochastic_quadrature(
        h,
        basis.dim,
        backend=NumpyBackend(),
        j_projection=(j2, (lo, hi)),
        n_pivots=3,
        n_steps=10,
        block=3,
        seed=4,
    )  # raises if the parts do not add back to a pivot (J_SUM_TOL)
    assert {q.two_j for q in quads} == two_js
    for r in range(3):
        w = sum(float(q.weights.sum()) for q in quads if q.pivot == r)
        assert w == pytest.approx(basis.dim, rel=1e-12)
