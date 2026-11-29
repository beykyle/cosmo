from __future__ import annotations

import pytest

from cosmo_gpu.cli import main


def test_transitions_command(capsys: pytest.CaptureFixture[str]):
    assert main(["transitions", "20Ne", "sd", "usdb", "-n", "3"]) == 0
    out = capsys.readouterr().out
    assert "0+(1) -> 2+(1)" in out
    assert "30.3598" in out


def test_sf_command(capsys: pytest.CaptureFixture[str]):
    assert main(["sf", "18O", "19O", "sd", "usdb", "-n", "2"]) == 0
    out = capsys.readouterr().out
    assert "neutron added" in out
    assert "0+(1) -> 5/2+(1)   0d5" in out


def test_sf_in_an_odd_parity_shell(capsys: pytest.CaptureFixture[str]):
    """A p-shell nucleon flips the parity: 6Li (1+) -> 7Li (3/2-), found without a flag."""
    assert main(["sf", "6Li", "7Li", "p", "ckpot", "-n", "2"]) == 0
    out = capsys.readouterr().out
    assert "1+(1) -> 3/2-(1)   0p3" in out


def test_strength_command(capsys: pytest.CaptureFixture[str]):
    assert main(["strength", "20Ne", "sd", "usdb", "--steps", "40"]) == 0
    out = capsys.readouterr().out
    assert "B(E2) to J = 2" in out
    assert "30.35986" in out  # converged first peak equals B(E2; 0+ -> 2+_1)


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


def test_several_tasks_need_the_gpu_path(monkeypatch):
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    with pytest.raises(SystemExit) as e:
        main(["levels", "20Ne", "sd", "usdb", "--matvec", "otf"])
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
    """Removal from 20Ne to 19F prints the same S as adding a proton to 19F (sf)."""
    assert main(["transfer", "20Ne", "19F", "sd", "usdb", "--resolved", "3"]) == 0
    out = capsys.readouterr().out
    removal = sorted(float(x.split("S")[-1]) for x in out.splitlines() if " Ex " in x)
    assert main(["sf", "19F", "20Ne", "sd", "usdb", "-n", "3"]) == 0
    sf = capsys.readouterr().out
    to_gs = sorted(float(x.split()[-1]) for x in sf.splitlines() if "-> 0+(1)" in x)
    assert removal == pytest.approx(to_gs, abs=2e-6)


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
    """The final solve's H is reused for the strength runs (on the dst basis: H and J^2 only);
    --resolved 0 skips the final solve and gives the same sums."""
    from cosmo_gpu.onthefly import hamiltonian_operator as real

    built: list[int] = []

    def counting(basis, inter):
        built.append(basis.dim)
        return real(basis, inter)

    monkeypatch.setattr("cosmo_gpu.cli.hamiltonian_operator", counting)
    argv = ["transfer", "21Ne", "22Ne", "sd", "usdb", "--resolved", "2", "--steps", "4"]
    assert main(argv) == 0
    out_resolved = capsys.readouterr().out
    dst_dim = max(built)  # 22Ne (4206) > 21Ne (1935)
    assert built.count(dst_dim) == 2  # H by the solve (reused), J^2 for the split
    built.clear()
    assert main([*argv[:5], "--resolved", "0"]) == 0
    out_basis_only = capsys.readouterr().out
    assert built.count(dst_dim) == 2  # H for the strength runs, J^2; no solve

    def sums(text: str) -> list[str]:
        return [line for line in text.splitlines() if "sum G" in line]

    assert sums(out_resolved) == sums(out_basis_only)
