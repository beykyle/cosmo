from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu.cli import main
from cosmo_gpu.solve import compute_levels

from .reference_sf import spectroscopic_factor


def test_transitions_command(capsys: pytest.CaptureFixture[str]):
    assert main(["transitions", "20Ne", "sd", "usdb", "-n", "3"]) == 0
    out = capsys.readouterr().out
    assert "0+(1) -> 2+(1)" in out
    assert "30.3598" in out


def _s_values(out: str) -> list[float]:
    """The S column of ``transfer``'s resolved-state lines."""
    return [float(x.split("S")[-1]) for x in out.splitlines() if " Ex " in x]


def _reference_s(initial: str, final: str, space: str, ham: str, n: int) -> list[float]:
    """S from every one of the lowest ``n`` initial states to the final ground state."""
    lo = compute_levels(initial, space, ham, n).states()
    hi = compute_levels(final, space, ham, 1).states()[0]
    sp_ = lo[0].basis.space
    proton = hi.basis.protons.n_particles > lo[0].basis.protons.n_particles
    vals = (spectroscopic_factor(sp_, o, proton, i, hi) for i in lo for o in range(sp_.n_orbits))
    return sorted(v for v in vals if v > 1e-12)


def test_transfer_prints_s_of_the_resolved_states(capsys: pytest.CaptureFixture[str]):
    """18O -> 19O: S to 5/2+(1) in 0d5, as the CoSMo-validated reference gives it."""
    assert main(["transfer", "18O", "19O", "sd", "usdb", "--resolved", "2"]) == 0
    out = capsys.readouterr().out
    assert "neutron added" in out
    i = compute_levels("18O", "sd", "usdb", 1).states()[0]
    f = compute_levels("19O", "sd", "usdb", 1).states()[0]
    want = spectroscopic_factor(i.basis.space, 1, False, i, f)  # orbit 1: 0d5
    line = next(x for x in out.splitlines() if "5/2+(1)" in x and " Ex " in x)
    assert float(line.split("S")[-1]) == pytest.approx(want, abs=2e-6)


def test_transfer_in_an_odd_parity_shell(capsys: pytest.CaptureFixture[str]):
    """A p-shell nucleon flips the parity: 6Li (1+) -> 7Li (3/2-), found without a flag."""
    assert main(["transfer", "6Li", "7Li", "p", "ckpot", "--resolved", "2"]) == 0
    out = capsys.readouterr().out
    assert "# final parity -1" in out
    assert "# final parity +1" not in out
    assert any("3/2-(1)" in x and " Ex " in x for x in out.splitlines())


def test_strength_command(capsys: pytest.CaptureFixture[str]):
    assert main(["strength", "20Ne", "sd", "usdb", "--steps", "40"]) == 0
    out = capsys.readouterr().out
    assert "B(E2) to J = 2" in out
    assert "30.35986" in out  # converged first peak equals B(E2; 0+ -> 2+_1)


def _grid_rows(out: str) -> list[list[float]]:
    """The rows of the ``--grid`` tables (Ex, cumulative, lower, upper, spread, S, spread)."""
    rows = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 7 and not line.lstrip().startswith("#"):
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    return rows


def test_strength_grid_table(capsys: pytest.CaptureFixture[str]):
    """--grid adds the lines and a table after the unchanged peaks; the cumulative reaches the
    total (the sum rule) above the highest peak and lies within its bounds."""
    argv = ["strength", "20Ne", "sd", "usdb", "--steps", "40"]
    assert main(argv) == 0
    plain = capsys.readouterr().out
    assert main([*argv, "--grid", "0:60:5"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(plain)  # the peaks are printed as before
    assert "# no folding: pchip in L, anchor 0.5" in out
    assert "line Ex      1.7467  B  30.35986403" in out
    rows = np.array(_grid_rows(out[len(plain) :]))
    assert rows.shape == (13, 7)
    total = float(plain.split("# total ")[1].split()[0])
    assert rows[-1, 1] == pytest.approx(total, abs=1e-6)
    assert np.all(rows[:, 2] <= rows[:, 1] + 1e-8)
    assert np.all(rows[:, 1] <= rows[:, 3] + 1e-8)
    assert np.all(rows[:, 5] >= 0.0)
    other = ["--interpolant", "linear", "--interpolate-in", "lnL"]
    assert main([*argv, "--grid", "0:60:5", *other]) == 0
    assert "# no folding: linear in lnL, anchor 0.5" in capsys.readouterr().out


def _channels(out: str) -> list[dict[str, list[list[float]]]]:
    """Per transfer channel: its total G, peaks (Ex, G), lines (Ex, G) and grid rows."""
    chans: list[dict[str, list[list[float]]]] = []
    for line in out.splitlines():
        t = line.split()
        if "total G" in line:
            chans.append({"total": [[float(line.split("total G")[1].split()[0])]]})
            chans[-1].update(peaks=[], lines=[], rows=[])
        elif not chans:
            continue
        elif t[:1] == ["line"]:
            chans[-1]["lines"].append([float(t[2]), float(t[4])])
        elif t[:1] == ["Ex"] and len(t) == 4:
            chans[-1]["peaks"].append([float(t[1]), float(t[3])])
        elif "sum G" in line:  # the orbit's summary line before its channels
            continue
        elif len(t) == 7 and not line.lstrip().startswith("#"):
            chans[-1]["rows"].append([float(x) for x in t])
    return chans


def test_transfer_grid_table(capsys: pytest.CaptureFixture[str]):
    """--grid in transfer, per channel: the lines are peaks (same Ex and G), the bounds bracket
    the cumulative, S >= 0, the integral of S plus the lines gives the rise of the cumulative,
    and the cumulative reaches the channel's total G above the highest peak."""
    argv = ["transfer", "20Ne", "21Ne", "sd", "usdb", "--steps", "30", "--resolved", "1"]
    assert main([*argv, "--grid=-1:20:0.01"]) == 0
    chans = _channels(capsys.readouterr().out)
    assert len(chans) >= 3
    n_lines = checked = 0
    for ch in chans:
        peaks, rows = np.array(ch["peaks"]), np.array(ch["rows"])
        assert rows.shape == (2101, 7)
        assert rows[0, 0] == pytest.approx(-1.0)
        for ex, g in ch["lines"]:
            assert np.any((np.abs(peaks[:, 0] - ex) < 2e-4) & (np.abs(peaks[:, 1] - g) < 2e-8))
            n_lines += 1
        x, cum, lo, hi, s = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 5]
        assert np.all(lo <= cum + 1e-8)
        assert np.all(cum <= hi + 1e-8)
        assert np.all(s >= 0.0)
        lowest = float(np.min(peaks[:, 0]))
        lowest_is_line = any(abs(ex - lowest) < 2e-4 for ex, _ in ch["lines"])
        if (x[0] < lowest <= x[-1] and not lowest_is_line) or np.max(peaks[:, 0]) <= x[-1]:
            continue  # an end node's half jump (in neither S nor the lines) inside the grid
        inside = sum(g for ex, g in ch["lines"] if x[0] < ex <= x[-1])
        integral = float(np.sum(0.5 * (s[1:] + s[:-1]) * np.diff(x)))
        assert integral + inside == pytest.approx(cum[-1] - cum[0], rel=2e-3, abs=1e-6)
        checked += 1
    assert n_lines >= 3
    assert checked >= 3
    assert main([*argv, "--grid", "60:60:1"]) == 0
    for ch in _channels(capsys.readouterr().out):
        assert ch["rows"][0][1] == pytest.approx(ch["total"][0][0], abs=1e-7)


def test_transfer_grid_needs_steps(capsys: pytest.CaptureFixture[str]):
    """--grid without strength functions (--steps 0) is refused, not ignored."""
    with pytest.raises(SystemExit) as e:
        main(["transfer", "20Ne", "21Ne", "sd", "usdb", "--grid", "0:5:1"])
    assert e.value.code == 2
    assert "--grid needs strength functions" in capsys.readouterr().err


def test_strength_grid_with_a_negative_minimum(capsys: pytest.CaptureFixture[str]):
    """--grid=MIN:MAX:STEP takes a negative MIN; a line at a grid energy counts there."""
    assert main(["strength", "20Ne", "sd", "usdb", "--steps", "40", "--grid=-2:2:1"]) == 0
    rows = _grid_rows(capsys.readouterr().out)
    assert [r[0] for r in rows] == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert rows[-1][1] == pytest.approx(30.35986403, abs=1e-6)  # the 2+ line at 1.7467


@pytest.mark.parametrize("bad", ["5:0:1", "0:1:0", "a:b:c", "0:1", "0:1:inf", "0:1:nan", "0:inf:1"])
def test_bad_grid_is_a_usage_error(bad: str):
    with pytest.raises(SystemExit) as e:
        main(["strength", "20Ne", "sd", "usdb", f"--grid={bad}"])
    assert e.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["levels", "24Mg", "sd"],  # no Hamiltonian
        ["levels", "24Mg", "spsdpf", "fsu9"],  # mixed parity without --parity
        ["levels", "24Mg", "sd", "usdb", "--resume"],  # --resume without --checkpoint
    ],
)
def test_usage_errors_exit_2(argv: list[str]):
    """Bad input is a usage error (exit 2), not the exit 1 of an unconverged solve."""
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2


def test_bare_checkpoint_is_the_current_directory(monkeypatch, tmp_path):
    """``--checkpoint`` without a value checkpoints into the current directory."""
    from cosmo_gpu import cli

    monkeypatch.chdir(tmp_path)
    seen = []

    def fake(*args, **kw):
        seen.append(kw["run"])
        raise SystemExit(0)

    monkeypatch.setattr(cli, "solve_system", fake)
    with pytest.raises(SystemExit):
        main(["levels", "24Mg", "sd", "usdb", "--checkpoint", "--resume"])
    with pytest.raises(SystemExit):
        main(["levels", "24Mg", "sd", "usdb", "--checkpoint", "ck"])
    with pytest.raises(SystemExit):
        main(["levels", "24Mg", "sd", "usdb"])
    assert seen[0].checkpoint == tmp_path.resolve()
    assert seen[0].resume
    assert seen[1].checkpoint == Path("ck")
    assert seen[2].checkpoint is None


def test_several_tasks_need_the_gpu_path(monkeypatch):
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    with pytest.raises(SystemExit) as e:
        main(["levels", "20Ne", "sd", "usdb", "--matvec", "auto"])
    assert e.value.code == 2


def test_only_levels_runs_on_several_tasks(monkeypatch):
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    with pytest.raises(SystemExit) as e:
        main(["transitions", "20Ne", "sd", "usdb", "--matvec", "gpu"])
    assert e.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["transfer", "20Ne", "21Ne", "sd", "usdb", "--initial", "2", "--resolved", "4"],
        ["transfer", "21Ne", "20Ne", "sd", "usdb", "--resolved", "3", "--steps", "5"],
        ["transfer", "21Ne", "22Ne", "sd", "usdb", "--m2", "1", "--resolved", "0"],
        ["transfer", "44Ti", "45Ti", "fp", "kb3g", "--initial", "5", "--resolved", "0"],
        [
            "transfer",
            "16O",
            "17O",
            "spsdpf",
            "fsu9",
            "--parity",
            "1",
            "--hw",
            "0:0",
            "--final-hw",
            "1:1",
            "--resolved",
            "2",
            "--steps",
            "3",
        ],
    ],
)
def test_transfer_command_closes_the_sum_rules(capsys: pytest.CaptureFixture[str], argv):
    assert main(argv) == 0
    out = capsys.readouterr().out
    rules = [line for line in out.splitlines() if "sum G" in line]
    assert rules
    for line in rules:  # "... sum G <got>  (rule <want>)"
        got = float(line.split("sum G")[1].split()[0])
        want = float(line.split("(rule")[1].rstrip(")"))
        assert got == pytest.approx(want, abs=1e-9)


def test_transfer_removal_s_equals_sf_of_the_reverse(capsys: pytest.CaptureFixture[str]):
    """Removal from 20Ne to 19F prints the same S as adding a proton to 19F (reference)."""
    assert main(["transfer", "20Ne", "19F", "sd", "usdb", "--resolved", "3"]) == 0
    removal = sorted(_s_values(capsys.readouterr().out))
    assert removal == pytest.approx(_reference_s("19F", "20Ne", "sd", "usdb", 3), abs=2e-6)


def test_transfer_flags_vanishing_3j_at_nonzero_m(capsys: pytest.CaptureFixture[str]):
    """At --m2 2 some allowed J_f have a zero 3j factor: their strength is flagged, not lost."""
    assert main(["transfer", "20Ne", "21Ne", "sd", "usdb", "--m2", "2", "--resolved", "0"]) == 0
    out = capsys.readouterr().out
    assert "not measurable at this M" in out
    assert "incomplete at this M" in out


def test_transfer_flags_final_j_below_m(capsys: pytest.CaptureFixture[str]):
    """At --m2 4 the final basis has M = 5/2: J_f = 1/2 and 3/2 are absent and flagged."""
    argv = ["transfer", "20Ne", "21Ne", "sd", "usdb", "--m2", "4", "--resolved", "0"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "J_f = 1/2   not measurable" in out
    assert "incomplete at this M" in out


def test_transfer_builds_the_final_h_once(monkeypatch, capsys: pytest.CaptureFixture[str]):
    """The final solve's H is reused for the strength runs (on the dst basis: H, T-T+ for the
    levels' T, and J^2 only);
    --resolved 0 skips the final solve and gives the same sums."""
    from cosmo_gpu.operator_tables import hamiltonian_tables as real

    built: list[int] = []

    def counting(basis, inter):
        built.append(basis.dim)
        return real(basis, inter)

    monkeypatch.setattr("cosmo_gpu.cli.hamiltonian_tables", counting)
    monkeypatch.setattr("cosmo_gpu.solve.hamiltonian_tables", counting)
    argv = ["transfer", "21Ne", "22Ne", "sd", "usdb", "--resolved", "2", "--steps", "4"]
    assert main(argv) == 0
    out_resolved = capsys.readouterr().out
    dst_dim = max(built)  # 22Ne (4206) > 21Ne (1935)
    assert built.count(dst_dim) == 3  # H by the solve (reused), T-T+ for T, J^2 for the split
    built.clear()
    assert main([*argv[:5], "--resolved", "0"]) == 0
    out_basis_only = capsys.readouterr().out
    assert built.count(dst_dim) == 2  # H for the strength runs, J^2; no solve

    def sums(text: str) -> list[str]:
        return [line for line in text.splitlines() if "sum G" in line]

    assert sums(out_resolved) == sums(out_basis_only)


def test_transfer_checks_the_final_nucleus_before_solving(
    monkeypatch, capsys: pytest.CaptureFixture[str]
):
    """A final nucleus not one nucleon away is a usage error, found before any solve."""

    def no_solve(*args, **kw):
        raise AssertionError("solved before checking the final nucleus")

    monkeypatch.setattr("cosmo_gpu.cli.solve_system", no_solve)
    for final in ("22Ne", "20Ne", "22Na"):
        with pytest.raises(SystemExit) as e:
            main(["transfer", "20Ne", final, "sd", "usdb"])
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert "cosmo-gpu: error: the final nucleus" in err
        assert "one nucleon" in err


def test_transfer_rejects_nev(capsys: pytest.CaptureFixture[str]):
    """transfer counts its states with --initial and --resolved; -n would be ignored."""
    for flag in ("-n", "--nev"):
        with pytest.raises(SystemExit) as e:
            main(["transfer", "20Ne", "21Ne", "sd", "usdb", flag, "3"])
        assert e.value.code == 2
        assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["levels", "20Ne", "sd", "usdb", "-n", "0"],
        ["levels", "20Ne", "sd", "usdb", "-n", "-2"],
        ["levels", "20Ne", "sd", "usdb", "--block", "0"],
        ["levels", "20Ne", "sd", "usdb", "--ncv", "0"],
        ["levels", "20Ne", "sd", "usdb", "--n-keep", "0"],
        ["levels", "20Ne", "sd", "usdb", "--max-restarts", "-1"],
        ["levels", "20Ne", "sd", "usdb", "-n", "two"],
        ["transfer", "20Ne", "21Ne", "sd", "usdb", "--resolved", "-1"],
        ["transfer", "20Ne", "21Ne", "sd", "usdb", "--initial", "0"],
        ["transfer", "20Ne", "21Ne", "sd", "usdb", "--steps", "-1"],
        ["strength", "20Ne", "sd", "usdb", "--steps", "-1"],
        ["plan", "20Ne", "sd", "usdb", "--block", "0"],
        ["plan", "20Ne", "sd", "usdb", "--gpus", "0,2"],
        ["plan", "20Ne", "sd", "usdb", "--gpus", "2,x"],
    ],
)
def test_counts_out_of_range_are_usage_errors(argv: list[str], capsys: pytest.CaptureFixture[str]):
    """Counts are checked when parsed, with argparse's message and exit 2."""
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "error: argument" in err
    assert "integer" in err


LAWSON_7LI = [
    "--snt",
    str(Path(__file__).parent / "data/kshell/snt/psdpf_A17.snt"),
    "--parity",
    "-1",
    "--hw",
    "1:1",
    "--lawson",
    "10",
    "--steps",
    "60",
]


def _peaks(out: str) -> list[float]:
    """Ex of ``transfer``'s strength-function lines."""
    return [float(x.split()[1]) for x in out.splitlines() if x.startswith("             Ex ")]


def test_lawson_strength_ex_counts_from_the_ground_state(capsys: pytest.CaptureFixture[str]):
    """With --lawson the peaks are eigenvalues of H + beta_cm O: Ex counts from that
    operator's ground state, so the ground-state peak sits at Ex = 0 (not beta_cm <O>_0)."""
    assert main(["strength", "6Li", *LAWSON_7LI, "-n", "1"]) == 0
    rows = [x.split() for x in capsys.readouterr().out.splitlines() if not x.startswith("#")]
    assert float(rows[0][1]) == pytest.approx(0.0, abs=1e-6)


def test_lawson_transfer_peak_of_the_final_ground_state_is_at_ex_0(
    capsys: pytest.CaptureFixture[str],
):
    """6Li -> 7Li (1hw, 1/2+ ground state reached in 0p3): the lowest 1/2+ peak, the final
    ground state, is at the resolved state's Ex = 0."""
    argv = ["transfer", "6Li", "7Li", *LAWSON_7LI, "--resolved", "2", "--final-parity", "1"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    block = out.split(" 0p3 ")[1].split("J_f = 1/2")[1].split("J_f =")[0]
    assert "1/2+(1)  Ex    0.0000" in block
    assert _peaks(block)[0] == pytest.approx(0.0, abs=1e-6)


def test_lawson_levels_survive_a_failed_n_cm(monkeypatch, capsys: pytest.CaptureFixture[str]):
    """Out of memory for N_cm after the solve: the levels are still printed, unshifted
    (eigenvalues of H + beta_cm O) and without the N_cm column, with a warning."""

    def oom(*args, **kw):
        raise MemoryError("out of device memory")

    monkeypatch.setattr("cosmo_gpu.solve.cm_interaction", oom)
    assert main(["levels", "20Ne", "sd", "usdb", "--lawson", "1", "-n", "3"]) == 0
    out, err = capsys.readouterr()
    assert "N_cm not computed (out of device memory)" in err
    assert "H + beta_cm O" in out
    header = next(x for x in out.splitlines() if "residual" in x)
    assert "N_cm" not in header
    assert len([x for x in out.splitlines() if not x.startswith("#")]) == 3


def test_levels_survive_a_failed_t(monkeypatch, capsys: pytest.CaptureFixture[str]):
    """Out of memory for T after the solve: the levels are printed without the T column."""

    def oom(*args, **kw):
        raise MemoryError("out of device memory")

    monkeypatch.setattr("cosmo_gpu.solve.t_lowering_raising", oom)
    assert main(["levels", "20Ne", "sd", "usdb", "-n", "3"]) == 0
    out, err = capsys.readouterr()
    assert "T not computed (out of device memory)" in err
    header = next(x for x in out.splitlines() if "residual" in x)
    assert header.split()[5:7] == ["J", "residual"]  # "#", "k", "E", "(MeV)", "Ex", "J"
    assert len([x for x in out.splitlines() if not x.startswith("#")]) == 3


@pytest.mark.parametrize(("nucleus", "m2"), [("21Ne", "0"), ("20Ne", "1"), ("20Ne", "-3")])
def test_m2_of_the_wrong_parity_is_named(nucleus: str, m2: str, capsys):
    """2M must have the parity of the valence nucleon number; said so, not "basis is empty"."""
    with pytest.raises(SystemExit) as e:
        main(["levels", nucleus, "sd", "usdb", "--m2", m2])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert f"cosmo-gpu: error: 2M = {m2} is" in err
    assert "empty" not in err


def test_levels_report_from_rank_0_of_slurm_world(monkeypatch, capsys):
    """Outside a multi-task srun step every process is rank 0 (slurm_world), whatever
    SLURM_PROCID says, and prints its levels."""
    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS", raising=False)
    assert main(["levels", "20Ne", "sd", "usdb", "-n", "2"]) == 0
    assert len([x for x in capsys.readouterr().out.splitlines() if not x.startswith("#")]) == 2


def _b_values(out: str) -> dict[str, list[float]]:
    """``transitions`` lines as {"i -> f": [B, (W.u.)]}."""
    rows = {}
    for x in out.splitlines():
        if " -> " in x and not x.startswith("#"):
            left, right = x.split(" -> ")
            parts = right.split()
            rows[f"{left.strip()} -> {parts[0]}"] = [float(v) for v in parts[1:]]
    return rows


@pytest.mark.parametrize(("op", "unit"), [("E4", "e^2 b^8"), ("M3", "mu_N^2 b^4")])
def test_transitions_take_any_multipole(op: str, unit: str, capsys: pytest.CaptureFixture[str]):
    from cosmo_gpu.operators import MatrixCache, electric, magnetic, transition_strength

    assert main(["transitions", "20Ne", "sd", "usdb", "--op", op, "-n", "3"]) == 0
    out = capsys.readouterr().out
    assert f"B({op}) in {unit}" in out
    states = compute_levels("20Ne", "sd", "usdb", 3).states()
    space = states[0].basis.space
    if op == "E4":
        t = electric(space, 4, 1.5, 0.5)
    else:
        t = magnetic(space, 3, 1.0, 5.5857, 0.0, -3.82608)
    want = transition_strength(t, states[1], states[2], MatrixCache())  # 2+(1) -> 4+(1)
    assert _b_values(out)["2+(1) -> 4+(1)"][0] == pytest.approx(want, abs=2e-6)


def test_transitions_b_a_and_weisskopf_units(capsys: pytest.CaptureFixture[str]):
    """--b A: B in e^2 fm^4 with CoSMo's b(A); --wu: B / B_W in the last column."""
    from cosmo_gpu.units import oscillator_length, weisskopf

    assert main(["transitions", "20Ne", "sd", "usdb", "-n", "3"]) == 0
    osc = _b_values(capsys.readouterr().out)
    assert main(["transitions", "20Ne", "sd", "usdb", "-n", "3", "--b", "A", "--wu"]) == 0
    out = capsys.readouterr().out
    assert "B(E2) in e^2 fm^4" in out
    fm = _b_values(out)
    b4 = oscillator_length(20) ** 4
    for key, (b,) in osc.items():
        assert fm[key][0] == pytest.approx(b * b4, rel=1e-6, abs=1e-6)
        assert fm[key][1] == pytest.approx(fm[key][0] / weisskopf("E", 2, 20), abs=1e-4)


def test_transitions_moments(capsys: pytest.CaptureFixture[str]):
    """--moments: Q of 20Ne 2+(1) as CoSMo's -5.01882 e b^2 (tests/data/cosmo_ops/20Ne_E2.xml)."""
    assert main(["transitions", "20Ne", "sd", "usdb", "-n", "2", "--moments"]) == 0
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if " Q " in x and not x.startswith("#"))
    assert line.split()[0] == "2+(1)"
    assert float(line.split()[-1]) == pytest.approx(-5.01882, abs=3e-4)  # float32 vs 64 input


def test_transitions_e1_across_parity(capsys: pytest.CaptureFixture[str]):
    """E1 reaches the other parity of the same nucleus; its default charges are the recoil
    charges N/A, -Z/A; i -> f and f -> i differ by (2J_f + 1) / (2J_i + 1)."""
    argv = ["transitions", "16O", "spsdpf", "fsu9", "--parity", "1", "--hw", "0:0"]
    argv += ["--final-hw", "1:1", "--op", "E1", "-n", "8"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "lowest 8 levels of each parity" in out
    rows = _b_values(out)
    up, down = rows["0+(1) -> 1-(2)"][0], rows["1-(2) -> 0+(1)"][0]  # 1-(2): T = 1
    assert up > 1e-2
    assert up == pytest.approx(3 * down, abs=2e-6)
    assert main([*argv, "--charges", "0.5,-0.5"]) == 0
    assert _b_values(capsys.readouterr().out) == rows


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--op", "E0"], "E<lambda> or M<lambda>"),
        (["--op", "X2"], "E<lambda> or M<lambda>"),
        (["--op", "M"], "E<lambda> or M<lambda>"),
        (["--b", "-1"], "positive length"),
        (["--b", "B"], "positive length"),
        (["--wu"], "--wu needs fm units"),
        (["--op", "E1"], "E1 changes parity: no states of parity -"),
        (["--op", "M3", "--moments"], "--moments: Q (E2) or mu (M1)"),
    ],
)
def test_transitions_usage_errors(argv: list[str], message: str, capsys):
    with pytest.raises(SystemExit) as e:
        main(["transitions", "20Ne", "sd", "usdb", "-n", "2", *argv])
    assert e.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "sign"),
    [
        (["20Ne", "sd", "usdb", "--op", "E1"], "-"),
        (["20Ne", "sd", "usdb", "--op", "M2"], "-"),
        (["16O", "spsdpf", "fsu9", "--parity", "1", "--hw", "0:0", "--op", "E3"], "-"),
    ],
)
def test_parity_changing_op_without_the_other_parity_fails_before_solving(
    argv: list[str], sign: str, monkeypatch: pytest.MonkeyPatch, capsys
):
    """No states of the other parity (sd; or a window, 16O at 0hw with --final-hw 0:0 by
    default as --hw): a usage error before the initial nucleus is solved."""
    from cosmo_gpu import cli

    def no_solve(*a: object, **kw: object) -> None:
        raise AssertionError("solve_system called")

    monkeypatch.setattr(cli, "solve_system", no_solve)
    with pytest.raises(SystemExit) as e:
        main(["transitions", *argv, "-n", "2"])
    assert e.value.code == 2
    assert f"changes parity: no states of parity {sign}" in capsys.readouterr().err


def test_strength_refuses_a_parity_changing_operator(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as e:
        main(["strength", "20Ne", "sd", "usdb", "--op", "E3"])
    assert e.value.code == 2
    assert "parity-conserving" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [["strength", "20Ne", "sd", "usdb"], ["transfer", "20Ne", "21Ne", "sd", "usdb"]],
)
def test_strength_and_transfer_refuse_tt_jj_terms(argv: list[str], monkeypatch, capsys):
    """Their energies are those of H: CoSMo's TT/JJ terms would shift every peak."""
    from cosmo_gpu import cli
    from cosmo_gpu.solve import setup_system

    def with_tt(*args, **kw):
        return setup_system(*args, **(kw | {"tt": 1.0}))

    monkeypatch.setattr(cli, "setup_system", with_tt)
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    assert "TT/JJ terms" in capsys.readouterr().err


def test_transitions_beta_to_the_daughter(capsys: pytest.CaptureFixture[str]):
    """22Mg -> 22Na (beta-plus): both level tables, B(F) = 2 to the analog 0+, B(GT) as the
    library's, log ft = log10(K / (B(F) + 1.27^2 B(GT)))."""
    from cosmo_gpu.beta import log_ft
    from cosmo_gpu.operators import MatrixCache, gamow_teller, transition_strength

    assert main(["transitions", "22Mg", "sd", "usdb", "--op", "beta", "--final", "22Na"]) == 0
    out = capsys.readouterr().out
    assert "# 22Mg sd usdb  2M=0" in out
    assert "# 22Na sd usdb  2M=0" in out
    assert "beta-plus, p -> n" in out
    rows = _b_values(out)
    bf, bgt, lft = rows["0+(1) -> 0+(1)"]
    assert bf == pytest.approx(2.0, abs=1e-6)
    assert bgt == 0.0
    assert lft == pytest.approx(log_ft(2.0, 0.0), abs=1e-4)
    mg = compute_levels("22Mg", "sd", "usdb", 1).states()[0]
    na = compute_levels("22Na", "sd", "usdb", 2).states()[1]  # 1+(1)
    want = transition_strength(gamow_teller(mg.basis.space, "p->n"), mg, na, MatrixCache())
    bf, bgt, lft = rows["0+(1) -> 1+(1)"]
    assert bf == 0.0
    assert bgt == pytest.approx(want, abs=2e-6)
    assert lft == pytest.approx(log_ft(0.0, want), abs=1e-4)
    # --ga and --quench enter log ft only
    argv = ["transitions", "22Mg", "sd", "usdb", "--op", "GT", "--final", "22Na", "-n", "2"]
    assert main([*argv, "--ga", "1.0", "--quench", "0.75"]) == 0
    b, lft = _b_values(capsys.readouterr().out)["0+(1) -> 1+(1)"]
    assert b == pytest.approx(want, abs=2e-6)
    assert lft == pytest.approx(log_ft(0.0, want, 1.0, 0.75), abs=1e-4)


def test_transitions_gt_with_cosmo_log_ft(capsys: pytest.CaptureFixture[str]):
    """20F -> 20Ne (beta-minus) 3+(1) -> 2+(1): CoSMo's B = 0.0546352, log ft = 4.84344
    (tests/data/cosmo_stage7_reference.json; float64 inputs here, float32 in CoSMo)."""
    argv = ["transitions", "20F", "sd", "usdb", "--op", "GT", "--final", "20Ne", "-n", "3"]
    assert main([*argv, "--cosmo-logft"]) == 0
    out = capsys.readouterr().out
    assert "beta-minus, n -> p" in out
    b, lft = _b_values(out)["3+(1) -> 2+(1)"]
    assert b == pytest.approx(0.0546352, rel=1e-4)
    assert lft == pytest.approx(4.84344, abs=1e-4)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--op", "GT"], "give --final 22Al (beta-minus, n -> p) or --final 22Na (beta-plus"),
        (["--op", "F", "--final", "22Ne"], "goes to 22Al (beta-minus) or 22Na (beta-plus)"),
        (["--op", "beta", "--final", "23Na"], "goes to 22Al (beta-minus) or 22Na (beta-plus)"),
        (["--op", "E2", "--final", "22Na"], "E2 keeps the nucleus"),
        (["--op", "M1", "--quench", "0.7"], "--quench is for beta decay"),
        (["--op", "beta", "--final", "22Na", "--cosmo-logft"], "--cosmo-logft"),
        (["--op", "F", "--final", "22Na", "--cosmo-logft"], "CoSMo's Fermi log ft wrongly"),
        (["--op", "GT", "--final", "22Na", "--moments"], "--moments is for electromagnetic"),
        (["--op", "GT", "--final", "22Na", "--ga", "-1"], "non-negative number"),
        (["--op", "GT", "--final", "22Na", "--cosmo-logft", "--ga", "1.0"], "drop --ga, --quench"),
        (["--op", "GT", "--final", "22Na", "--cosmo-logft", "--quench", "0.7"], "drop --ga"),
        (["--op", "GT", "--final", "22Na", "--charges", "1,0"], "--charges is for electromagnetic"),
        (["--op", "beta", "--final", "22Na", "--g", "1,5,0,-3"], "--g is for electromagnetic"),
        (["--op", "F", "--final", "22Na", "--g", "1,5.5857,0,-3.82608"], "--g is for"),
        (["--op", "E2", "--final-hw", "0:0"], "--final-hw is the window of the other parity"),
        (["--op", "M1", "--final-hw", "0:0"], "M1 keeps the parity"),
    ],
)
def test_transitions_beta_usage_errors(argv: list[str], message: str, capsys):
    with pytest.raises(SystemExit) as e:
        main(["transitions", "22Mg", "sd", "usdb", "-n", "2", *argv])
    assert e.value.code == 2
    assert message in capsys.readouterr().err


def test_strength_refuses_beta_operators(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as e:
        main(["strength", "20Ne", "sd", "usdb", "--op", "GT"])
    assert e.value.code == 2
    assert "electromagnetic operator" in capsys.readouterr().err


# ------------------------------------------------------------------ --add and Hamiltonian none

STAGE7 = Path(__file__).parent / "data" / "cosmo_stage7"


def _levels_table(out: str) -> list[tuple[float, str, str]]:
    """(E, J, T) of each row of the levels table."""
    rows = [x.split() for x in out.splitlines() if x[:1] == " " and len(x.split()) >= 6]
    return [(float(r[1]), r[3], r[4]) for r in rows]


def test_add_terms_header_and_values(capsys: pytest.CaptureFixture[str]):
    """``--add coulomb`` is 1.44 MeV fm / b(A); ``coulomb=0.8 --add tt=1`` is CoSMo's 18Ne_C."""
    from cosmo_gpu.units import coulomb_strength

    assert main(["levels", "18Ne", "sd", "usdb", "-n", "3", "--add", "coulomb"]) == 0
    out = capsys.readouterr().out
    assert f"# --add: H + coulomb e^2/b = {coulomb_strength(18):.6g} MeV\n" in out
    argv = ["levels", "18Ne", "sd", "usdb", "-n", "3", "--add", "coulomb=0.8", "--add", "tt=1"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "# --add: H + coulomb e^2/b = 0.8, tt = 1 MeV; tt subtracted per level" in out
    e = [r[0] for r in _levels_table(out)]
    assert e == pytest.approx([-11.406038, -9.489786, -8.018833], abs=1e-5)  # CoSMo's 18Ne_C


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--add", "foo=1"], "unknown term 'foo'"),
        (["--add", "qq"], "--add qq=VALUE needs a finite number (MeV)"),
        (["--add", "delta=x"], "needs a finite number"),
        (["--add", "pairing=nan"], "needs a finite number"),
        (["--add", "qq=1", "--add", "qq=2"], "--add qq given more than once"),
    ],
)
def test_add_usage_errors(argv: list[str], message: str, capsys):
    with pytest.raises(SystemExit) as e:
        main(["levels", "20Ne", "sd", "usdb", *argv])
    assert e.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            [
                "levels",
                str(Path(__file__).parent / "data/cosmo_stage7/18Ne_C.xml"),
                "--add",
                "qq=1",
            ],
            "a CoSMo system file sets its own terms",
        ),
        (["levels", "20Ne", "sd", "none"], "Hamiltonian none: give its terms with --add"),
        (["levels", "20Ne", "sd", "none", "--add", "jj=1"], "give its terms with --add"),
        (["strength", "20Ne", "sd", "usdb", "--add", "tt=1"], "strength prints energies of H"),
        (["transfer", "20Ne", "21Ne", "sd", "usdb", "--add", "jj=1"], "transfer prints"),
    ],
)
def test_add_refusals(argv: list[str], message: str, capsys):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    assert message in capsys.readouterr().err


def test_xml_system_prints_its_formula_terms(capsys: pytest.CaptureFixture[str]):
    assert main(["levels", str(STAGE7 / "18Ne_C.xml"), "-n", "1"]) == 0
    assert "# H + coulomb e^2/b = 0.8 MeV (the file's Coulomb and Delta)" in capsys.readouterr().out


def test_elliott_su3_band_with_hamiltonian_none(capsys: pytest.CaptureFixture[str]):
    """20Ne in sd with -chi Q.Q alone (degenerate s.p. energies): the lowest level of each
    L = 0..8 is Elliott's (8,0) band, E(L) = -chi (5/16pi) (4 C2 - 3 L(L+1)), 4 C2 = 352."""
    chi = 0.5
    assert main(["levels", "20Ne", "sd", "none", "--add", f"qq={chi}", "-n", "200"]) == 0
    out = capsys.readouterr().out
    assert "# 20Ne sd none" in out
    lowest: dict[str, float] = {}
    for e, j, t in _levels_table(out):
        lowest.setdefault(j, e)
        if j in ("0+", "2+", "4+", "6+", "8+") and lowest[j] == e:
            assert t == "0"
    for L in range(0, 10, 2):
        want = -chi * 5 / (16 * math.pi) * (352 - 3 * L * (L + 1))
        assert lowest[f"{L}+"] == pytest.approx(want, abs=1e-6), L  # printed to 6 decimals


@pytest.mark.parametrize(("nucleus", "pairs"), [("18O", 1), ("20O", 2)])
def test_pairing_seniority_zero_with_hamiltonian_none(nucleus, pairs, capsys):
    """Neutrons in sd (degenerate: one shell of Omega = 6) with -G P+P alone: the ground state
    is seniority 0, E = -(G/4) n (2 Omega - n + 2) with n = 2 * pairs."""
    g = 0.3
    assert main(["levels", nucleus, "sd", "none", "--add", f"pairing={g}", "-n", "2"]) == 0
    rows = _levels_table(capsys.readouterr().out)
    n = 2 * pairs
    assert rows[0][0] == pytest.approx(-(g / 4) * n * (12 - n + 2), abs=1e-10)
    assert rows[0][1] == "0+"


# ---- density ----------------------------------------------------------------------------------


def _density_csv(out: Path) -> np.ndarray:
    lines = (out / "density_quadrature.csv").read_text().splitlines()
    assert lines[0] == "pivot,two_j,k,energy,weight,residual"
    return np.loadtxt(lines[1:], delimiter=",").reshape(-1, 6)


def test_density_writes_the_quadrature(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "d"
    argv = ["density", "20Ne", "sd", "usdb", "--out", str(out), "--pivots", "3", "--steps", "12"]
    assert main([*argv, "--block", "2"]) == 0
    text = capsys.readouterr().out
    assert "# dimension 640: every level once; density total" in text
    rows = _density_csv(out)
    assert sorted(set(rows[:, 0])) == [0, 1, 2]
    assert set(rows[:, 1]) == {-1}
    assert len(rows) == 3 * 12
    for p in range(3):
        mine = rows[rows[:, 0] == p]
        assert list(mine[:, 2]) == list(range(12))
        assert mine[:, 4].sum() == pytest.approx(640, rel=1e-12)
    meta = json.loads((out / "density_meta.json").read_text())
    assert meta["dimension"] == 640
    assert meta["pivots"] == 3
    assert meta["steps"] == 12
    assert meta["by_j"] is False
    assert meta["columns"] == ["pivot", "two_j", "k", "energy", "weight", "residual"]
    assert "sum to |r|^2 = D" in meta["normalization"]
    # the same seed gives the same file, whatever the block size
    again = tmp_path / "e"
    assert main([*argv[:4], "--out", str(again), *argv[6:], "--block", "3"]) == 0
    np.testing.assert_allclose(_density_csv(again), rows, rtol=0, atol=1e-11)


def test_density_by_j(tmp_path: Path):
    out = tmp_path / "d"
    argv = ["density", "20Ne", "sd", "usdb", "--out", str(out), "--pivots", "2", "--steps", "8"]
    assert main([*argv, "--by-j"]) == 0
    rows = _density_csv(out)
    assert set(rows[:, 1]) <= set(range(0, 17, 2))
    assert len(set(rows[:, 1])) >= 8
    for p in range(2):
        assert rows[rows[:, 0] == p, 4].sum() == pytest.approx(640, rel=1e-10)
    meta = json.loads((out / "density_meta.json").read_text())
    assert meta["two_j_range"] == [0, 16]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--add", "tt=1"], "density prints energies of H"),
        (["--add", "jj=0.5"], "density prints energies of H"),
    ],
)
def test_density_refuses_penalty_terms(tmp_path, extra, message, capsys):
    with pytest.raises(SystemExit) as e:
        main(["density", "20Ne", "sd", "usdb", "--out", str(tmp_path / "d"), *extra])
    assert e.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "d").exists()


def test_density_refuses_to_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    (tmp_path / "density_meta.json").write_text("{}")
    with pytest.raises(SystemExit) as e:
        main(["density", "20Ne", "sd", "usdb", "--out", str(tmp_path), "--pivots", "1"])
    assert e.value.code == 2
    assert "already holds density_meta.json" in capsys.readouterr().err
    assert (tmp_path / "density_meta.json").read_text() == "{}"


def test_density_needs_out(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as e:
        main(["density", "20Ne", "sd", "usdb"])
    assert e.value.code == 2
    assert "--out" in capsys.readouterr().err


def test_density_runs_on_several_tasks(monkeypatch, tmp_path: Path):
    """The multi-task gate admits density (with --matvec gpu); rank 0 writes the files. The
    multi-GPU run itself (``distributed_cuda.density_distributed``) is stood in for here by
    the single-device one; tests/test_multigpu.py runs the real one."""
    import sys
    import types

    from cosmo_gpu.backend import NumpyBackend
    from cosmo_gpu.level_density import stochastic_quadrature
    from cosmo_gpu.onthefly import OnTheFlyOperator
    from cosmo_gpu.operator_tables import hamiltonian_tables

    seen: dict[str, object] = {}

    def fake(basis, inter, *, n_pivots, n_steps, block, seed, reorthogonalize, by_j):
        seen.update(n_pivots=n_pivots, block=block, by_j=by_j)
        h = OnTheFlyOperator(hamiltonian_tables(basis, inter)).matvec
        quads = stochastic_quadrature(
            h,
            basis.dim,
            n_pivots=n_pivots,
            n_steps=n_steps,
            backend=NumpyBackend(),
            block=block,
            seed=seed,
        )
        return quads, {"quadrature": 0.0}

    monkeypatch.setitem(
        sys.modules, "cosmo_gpu.distributed_cuda", types.SimpleNamespace(density_distributed=fake)
    )
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    monkeypatch.setenv("SLURM_PROCID", "0")
    argv = ["density", "20Ne", "sd", "usdb", "--pivots", "2", "--steps", "5", "--block", "1"]
    with pytest.raises(SystemExit) as e:
        main([*argv, "--out", str(tmp_path / "a")])  # several tasks need the GPU path
    assert e.value.code == 2
    assert main([*argv, "--out", str(tmp_path / "b"), "--matvec", "gpu"]) == 0
    assert seen == {"n_pivots": 2, "block": 1, "by_j": False}
    assert len(_density_csv(tmp_path / "b")) == 10
    monkeypatch.setenv("SLURM_PROCID", "1")  # another rank writes nothing
    assert main([*argv, "--out", str(tmp_path / "c"), "--matvec", "gpu"]) == 0
    assert list((tmp_path / "c").iterdir()) == []  # checked writable, nothing written


def test_density_out_must_be_a_writable_directory(tmp_path: Path, capsys):
    """--out naming an existing file fails before any table is built (exit 2)."""
    target = tmp_path / "file"
    target.write_text("x")
    with pytest.raises(SystemExit) as e:
        main(["density", "20Ne", "sd", "usdb", "--out", str(target), "--pivots", "1"])
    assert e.value.code == 2
    assert "is not a writable directory" in capsys.readouterr().err
    assert target.read_text() == "x"


def test_density_one_gpu_checks_memory_first(monkeypatch, tmp_path: Path):
    """--matvec gpu on one device: a by-J run whose vectors (with the n_J J^2 Krylov blocks)
    do not fit is refused before the run, naming the memory, not left to a CuPy OOM. The CPU
    path has no such check. The device is stood in for by the CPU kernel and a fake CuPy."""
    import sys
    import types

    from cosmo_gpu import cli
    from cosmo_gpu.level_density import density_blocks
    from cosmo_gpu.plan import MARGIN_BYTES, MARGIN_SHARE
    from cosmo_gpu.solve import device

    free = {"bytes": 0.0}
    total = 16e9
    fake_cp = types.SimpleNamespace(
        get_default_memory_pool=lambda: types.SimpleNamespace(free_all_blocks=lambda: None),
        cuda=types.SimpleNamespace(
            runtime=types.SimpleNamespace(memGetInfo=lambda: (free["bytes"], total))
        ),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setattr(cli, "device", lambda gpu: device(False))
    margin = MARGIN_BYTES + MARGIN_SHARE * total
    argv = ["density", "20Ne", "sd", "usdb", "--pivots", "2", "--steps", "8", "--block", "2"]
    gpu = [*argv, "--matvec", "gpu", "--by-j"]
    need = density_blocks(True, 9) * 2 * 8.0 * 640  # 20Ne: D = 640, 2J = 0..16 (9 J values)
    free["bytes"] = margin + need - 1.0
    with pytest.raises(RuntimeError, match=r"need 0\.0 GB, which has .* use more GPUs"):
        main([*gpu, "--out", str(tmp_path / "a")])
    assert not (tmp_path / "a" / "density_quadrature.csv").exists()
    free["bytes"] = margin + need
    assert main([*gpu, "--out", str(tmp_path / "b")]) == 0
    free["bytes"] = 0.0
    assert main([*argv, "--by-j", "--out", str(tmp_path / "c")]) == 0  # CPU: no check


def test_levels_transitions_print_the_transitions_blocks(capsys: pytest.CaptureFixture[str]):
    """``levels --transitions E2 M1`` prints the level table, then for each operator the block
    ``transitions --op`` prints for the same levels, line for line (one process: the
    eigenvectors are at hand; several GPUs: ``tests/test_multigpu.py``)."""
    common = ["20Ne", "sd", "usdb", "-n", "6", "--moments", "--b", "A", "--wu"]
    assert main(["levels", *common, "--transitions", "E2", "M1"]) == 0
    out = capsys.readouterr().out
    blocks = []
    for op in ("E2", "M1"):
        assert main(["transitions", *common, "--op", op]) == 0
        blocks.append(capsys.readouterr().out)
    head, _, rest = out.partition("# 20Ne B(E2)")
    assert "0+" in head  # the level table first
    assert "# 20Ne B(E2)" + rest == "".join(blocks)
    assert "mu" in blocks[1]  # M1 moments at even A


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--transitions", "E1"], "E1 changes parity: levels --transitions keeps the parity"),
        (["--transitions", "M2"], "M2 changes parity"),
        (["--transitions", "GT"], "GT changes the nucleus: use `cosmo-gpu transitions"),
        (["--transitions", "E0"], "E<lambda> or M<lambda>"),
        (["--transitions", "M3", "--moments"], "--moments: Q (E2) or mu (M1)"),
        (["--transitions", "E2", "--wu"], "--wu needs fm units"),
        (["--moments"], "--moments goes with --transitions"),
        (["--charges", "1,0"], "--charges goes with --transitions"),
    ],
)
def test_levels_transitions_usage_errors(argv: list[str], message: str, capsys):
    """Refused before the solve, with the command that does it where there is one."""
    with pytest.raises(SystemExit) as e:
        main(["levels", "20Ne", "sd", "usdb", "-n", "2", *argv])
    assert e.value.code == 2
    assert message in capsys.readouterr().err


def test_levels_transitions_need_the_nucleus_by_name(capsys: pytest.CaptureFixture[str]):
    """A CoSMo system file has no mass number (charges, --b A, Weisskopf units): refused."""
    xml = str(STAGE7 / "18Ne_C.xml")
    with pytest.raises(SystemExit) as e:
        main(["levels", xml, "-n", "1", "--transitions", "E2"])
    assert e.value.code == 2
    assert "nucleus by name" in capsys.readouterr().err
