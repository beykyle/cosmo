"""cosmo-gpu plan: table counts without task lists, rank shares, and fitting a solve to GPUs."""

from __future__ import annotations

import numpy as np
import pytest

from cosmo_gpu.cli import main
from cosmo_gpu.distributed import Layout, dealt_order, permute_tables
from cosmo_gpu.operator_tables import (
    block_costs,
    hamiltonian_counts,
    hamiltonian_tables,
    jplus_counts,
    jplus_tables,
)
from cosmo_gpu.plan import (
    DEVICES_MIB,
    HOST_BUILD_FACTOR,
    SS_BUILD_FACTOR,
    host_build_bytes,
    min_gpus,
    option,
    rank_shares,
    recommend,
    usable_bytes,
)
from cosmo_gpu.solve import setup_system

CASES = [
    ("20Ne", "sd", "usdb", None, None),
    ("33Al", "spsdpf", "fsu9", -1, (1, 1)),
    ("44Ti", "fp", "kb3g", None, None),
]


def _setup(case):
    nuc, space, ham, parity, hw = case
    return setup_system(nuc, space, ham, parity=parity, hw=hw)


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_counts_equal_the_built_tables(case):
    """Tasks and costs per block and bytes per family, for H and J+, exactly as built."""
    su = _setup(case)
    t, c = hamiltonian_tables(su.basis, su.inter), hamiltonian_counts(su.basis, su.inter)
    np.testing.assert_array_equal(c.block_tasks, np.diff(t.task_ptr))
    np.testing.assert_array_equal(c.block_cost, block_costs(t))
    assert c.nbytes() == t.nbytes()
    tj, cj = jplus_tables(su.basis), jplus_counts(su.basis)
    np.testing.assert_array_equal(cj.block_tasks, np.diff(tj.task_ptr))
    assert cj.nbytes() == tj.nbytes()


@pytest.mark.parametrize("n_gpus", [2, 4])
def test_rank_shares_are_the_solvers_deal(n_gpus: int):
    """Per-rank basis shares equal those of dealt_order on the real tables."""
    su = _setup(CASES[1])
    t = hamiltonian_tables(su.basis, su.inter)
    order, bounds = dealt_order(t, n_gpus)
    real = Layout(bounds, permute_tables(t, order).dst.block_offset)
    lay = rank_shares(hamiltonian_counts(su.basis, su.inter), jplus_counts(su.basis), n_gpus)
    np.testing.assert_array_equal(lay.width, [real.width(r) for r in range(n_gpus)])
    assert lay.width.sum() == su.basis.dim


def test_fit_recommendation_and_minimum_gpus():
    """On a device too small for the defaults, the recommendation fits and the GPU count is
    the fewest on which the requested setting fits."""
    su = _setup(CASES[1])
    h, j = hamiltonian_counts(su.basis, su.inter), jplus_counts(su.basis)
    dim = su.basis.dim
    one = rank_shares(h, j, 1)
    full = option(one, 1e12, 10, dim, 4)
    assert full.fits
    assert not full.stall
    assert full.ncv == 60
    # a device just short of the default setting on one GPU
    total = (full.peak_bytes + 4e9) / (1 - 0.04) - 1e3  # peak_bytes includes the context
    assert not option(one, total, 10, dim, 4).fits
    rec = recommend(one, total, 10, dim, 4)
    assert rec is not None
    assert rec.fits
    assert not rec.stall
    assert rec.ncv < 60
    assert rec.peak_bytes - 0.6e9 <= usable_bytes(total)
    n = min_gpus(h, j, total, 10, 4, None, None)
    assert n is not None
    assert n > 1
    assert option(rank_shares(h, j, n), total, 10, dim, 4).fits
    assert not option(rank_shares(h, j, n - 1), total, 10, dim, 4).fits


def test_plan_command(capsys: pytest.CaptureFixture[str]):
    assert main(["plan", "20Ne", "sd", "usdb"]) == 0
    assert "solved densely" in capsys.readouterr().out
    argv = ["plan", "33Al", "spsdpf", "fsu9", "--parity", "-1", "--hw", "1:1", "--gpus", "1,2"]
    assert main([*argv, "--device", "a100-40"]) == 0
    out = capsys.readouterr().out
    assert "D = 23,842" in out
    assert out.count("as requested") == 2
    assert main([*argv, "--gpu-mem", "4.7"]) == 0  # under 0.1 GB usable: nothing fits
    assert "more GPUs" in capsys.readouterr().out


def test_plan_knows_the_four_devices():
    assert sorted(DEVICES_MIB) == ["a100-40", "a100-80", "h100", "h200"]
    with pytest.raises(SystemExit) as e:
        main(["plan", "20Ne", "sd", "usdb", "--device", "v100"])
    assert e.value.code == 2


def test_more_gpus_than_blocks_with_work_do_not_fit(capsys):
    """GPUs beyond the blocks with work would sit idle: the layout says so and never fits
    (the solver refuses such a run); the plan table names the largest usable count."""
    su = _setup(CASES[2])
    h, j = hamiltonian_counts(su.basis, su.inter), jplus_counts(su.basis)
    n_work = int(np.count_nonzero(h.block_cost))
    assert rank_shares(h, j, n_work).idle == 0
    lay = rank_shares(h, j, n_work + 2)
    assert lay.idle == 2
    assert not option(lay, 1e12, 4, su.basis.dim, 2).fits
    assert option(rank_shares(h, j, n_work), 1e12, 4, su.basis.dim, 2).fits
    main(["plan", "44Ti", "fp", "kb3g", "-n", "4", "--block", "2", "--gpus", f"{n_work + 2}"])
    assert f"2 GPU(s) would own no work: use at most {n_work}" in capsys.readouterr().out


def test_memory_shortfall_message():
    """The multi-GPU solver's message: nothing when the vectors fit, the GPU count when they
    are short of room, and no count (it would be absurd) when the tables leave no room."""
    from cosmo_gpu.plan import memory_shortfall

    assert memory_shortfall(np.array([[10e9, 20e9], [10e9, 30e9]]), 60) is None
    msg = memory_shortfall(np.array([[30e9, 20e9], [10e9, 30e9]]), 60)
    assert msg is not None
    assert "need 30 GB on rank 0, which has 20 GB to spare: use at least 3 GPUs" in msg
    msg = memory_shortfall(np.array([[10e9, 30e9], [30e9, -5e9]]), 60)
    assert msg is not None
    assert "the operator tables leave no room for the Lanczos vectors" in msg
    assert "on rank 1" in msg
    assert "cosmo-gpu plan" in msg
    assert "at least" not in msg


def test_one_gpu_peak_counts_the_expectation_tables():
    """One GPU takes <T-T+> (and <O> with a Lawson term) after the solve with H's tables
    still resident: the peak is the larger of the solve's and that step's; several GPUs
    compute neither, so their peak is unchanged."""
    from cosmo_gpu.center_of_mass import cm_interaction
    from cosmo_gpu.isospin import t_lowering_raising
    from cosmo_gpu.plan import CONTEXT_BYTES, EXPECT_BLOCKS

    su = _setup(CASES[2])
    h, j = hamiltonian_counts(su.basis, su.inter), jplus_counts(su.basis)
    t = hamiltonian_counts(su.basis, t_lowering_raising(su.space))
    cm = hamiltonian_counts(su.basis, cm_interaction(su.space))
    dim = su.basis.dim
    solve = option(rank_shares(h, j, 1), 1e12, 10, dim, 4).peak_bytes
    after = h.device_bytes() + t.device_bytes() + EXPECT_BLOCKS * 10 * 8.0 * dim + CONTEXT_BYTES
    assert after > solve  # 44Ti fp: T's tables outweigh the Lanczos vectors
    got = option(rank_shares(h, j, 1, (t,)), 1e12, 10, dim, 4).peak_bytes
    assert got == pytest.approx(after, rel=1e-12)
    both = option(rank_shares(h, j, 1, (t, cm)), 1e12, 10, dim, 4).peak_bytes
    assert both == pytest.approx(after + max(0, cm.device_bytes() - t.device_bytes()))
    two = option(rank_shares(h, j, 2, (t,)), 1e12, 10, dim, 4)
    assert two.peak_bytes == option(rank_shares(h, j, 2), 1e12, 10, dim, 4).peak_bytes
    # a device that holds the solve but not the expectation step after it
    total = (solve + 4e9) / (1 - 0.04)
    assert option(rank_shares(h, j, 1), total, 10, dim, 4).fits
    assert not option(rank_shares(h, j, 1, (t,)), total, 10, dim, 4).fits


def test_plan_says_multi_gpu_refuses_tt_jj(capsys: pytest.CaptureFixture[str]):
    """TT/JJ terms (--add or a CoSMo file): the multi-GPU rows are marked refused and a note
    follows the table; without them the rows are as before."""
    argv = ["plan", "33Al", "spsdpf", "fsu9", "--parity", "-1", "--hw", "1:1", "--gpus", "1,2"]
    assert main([*argv, "--add", "tt=1"]) == 0
    out = capsys.readouterr().out
    rows = [x for x in out.splitlines() if x.startswith("      ")]
    assert rows[0].endswith("as requested")
    assert rows[1].endswith("refused: the TT/JJ terms need one GPU")
    assert "# CoSMo's TT/JJ terms (TT = 1, JJ = 0): multi-GPU runs refuse them" in out
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "refuse" not in out
    assert out.count("as requested") == 2


def test_density_plan_counts_h_and_j2_tables():
    """Density: H (and with J resolution J^2) tables resident together, vectors by formula."""
    from cosmo_gpu.center_of_mass import j2_interaction
    from cosmo_gpu.level_density import density_blocks
    from cosmo_gpu.plan import density_peak, density_shares, density_vector_bytes

    su = setup_system("33Al", "spsdpf", "fsu9", parity=-1, hw=(1, 1))
    h = hamiltonian_counts(su.basis, su.inter)
    j2 = hamiltonian_counts(su.basis, j2_interaction(su.space))
    one = density_shares(h, None, 1)
    assert one.table_bytes[0] == h.device_bytes()
    both = density_shares(h, j2, 1)
    assert both.table_bytes[0] == h.device_bytes() + j2.device_bytes()
    four = density_shares(h, j2, 4)
    assert four.width.sum() == su.basis.dim
    assert four.table_bytes.max() < both.table_bytes[0]
    d = su.basis.dim
    assert (
        density_vector_bytes(d, d, 8, 100, False, False, False) == 8 * density_blocks(False) * 8 * d
    )
    kept = density_vector_bytes(d, d, 8, 100, True, True, False)
    assert kept == (density_blocks(True) + 100) * 8 * 8 * d
    peak, fits = density_peak(one, 80e9, 8, 100, False, False)
    assert fits
    assert peak > one.table_bytes[0]
    assert not density_peak(one, 80e9, 8, 10**6, True, False)[1]


def test_plan_density_command(capsys: pytest.CaptureFixture[str]):
    argv = ["plan", "33Al", "spsdpf", "fsu9", "--parity", "-1", "--hw", "1:1", "--gpus", "1,2"]
    assert main([*argv, "--density", "--by-j"]) == 0
    out = capsys.readouterr().out
    assert "# H and J^2 tables" in out
    assert "# requested: density, 8 pivots per block, split by J" in out
    assert "as requested" in out
    assert main([*argv, "--density", "--reorthogonalize", "--steps", "300", "--block", "2"]) == 0
    out = capsys.readouterr().out
    assert "# requested: density, 2 pivots per block, 300 steps kept (--reorthogonalize)" in out
    assert (
        main([*argv, "--density", "--gpu-mem", "5", "--reorthogonalize", "--steps", "20000"]) == 0
    )
    assert "does not fit" in capsys.readouterr().out


def test_host_build_estimate_follows_the_same_species_tables():
    """pn tables: HOST_BUILD_FACTOR of all tables; nn only (Sn): SS_BUILD_FACTOR of nn's."""
    su = _setup(CASES[0])
    h = hamiltonian_counts(su.basis, su.inter)
    total = sum(h.nbytes().values())
    assert host_build_bytes(h) == max(
        HOST_BUILD_FACTOR * total, SS_BUILD_FACTOR * h.nbytes()["same_species"]
    )
    assert host_build_bytes(h, None) == host_build_bytes(h)
    sn = setup_system("22O", "sd", "usdb")  # no valence protons: no jump tables
    c = hamiltonian_counts(sn.basis, sn.inter)
    assert c.n_jump_entries == 0
    assert host_build_bytes(c) == SS_BUILD_FACTOR * c.nbytes()["same_species"]


def test_density_shortfall_message():
    """The density runs' memory message (one GPU and several): None when the vectors fit."""
    from cosmo_gpu.plan import density_shortfall

    assert density_shortfall(10e9, 20e9, False) is None
    msg = density_shortfall(30e9, 20e9, False, " on rank 1")
    assert msg == (
        "the density run's vectors need 30.0 GB on rank 1, which has 20.0 GB to spare: "
        "use more GPUs or a smaller --block"
    )
    msg = density_shortfall(30e9, -5e9, True)
    assert msg is not None
    assert "need 30.0 GB, which has 0.0 GB to spare" in msg
    assert msg.endswith("or fewer --steps (--reorthogonalize keeps them all)")
