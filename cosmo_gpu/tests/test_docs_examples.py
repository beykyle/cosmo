"""The CPU examples printed on the documentation site, rerun so that the pages cannot rot.

Each test runs a command shown in ``docs/getting-started.md`` or a tutorial through
``cosmo_gpu.cli.main`` and checks the numbers the page shows, to the digits it shows.
Residuals, timings and matvec counts are printed on the pages but not checked here (they move
with rounding and thread counts).
"""

from __future__ import annotations

import pytest

from cosmo_gpu.cli import main

# k, E (MeV), Ex, J^pi: the level lines of the pages, residual column left out
MG24_LEVELS = [
    ("1", "-87.104449", "0.0000", "0+"),
    ("2", "-85.602148", "1.5023", "2+"),
    ("3", "-82.988299", "4.1161", "2+"),
    ("4", "-82.732013", "4.3724", "4+"),
    ("5", "-82.034079", "5.0704", "3+"),
    ("6", "-81.221869", "5.8826", "4+"),
    ("7", "-79.766174", "7.3383", "0+"),
    ("8", "-79.622748", "7.4817", "2+"),
    ("9", "-79.307556", "7.7969", "5+"),
    ("10", "-79.286267", "7.8182", "1+"),
]
CA40_NEG = [
    ("1", "-348.518327", "0.0000", "3-"),
    ("2", "-347.597207", "0.9211", "5-"),
    ("3", "-346.766413", "1.7519", "0-"),
    ("4", "-346.428561", "2.0898", "4-"),
    ("5", "-346.232675", "2.2857", "1-"),
    ("6", "-346.091676", "2.4267", "2-"),
]
AL33_POS = [
    ("1", "-303.078627", "0.0000", "5/2+"),
    ("2", "-299.350467", "3.7282", "1/2+"),
    ("3", "-298.547831", "4.5308", "3/2+"),
    ("4", "-298.057791", "5.0208", "7/2+"),
    ("5", "-297.514600", "5.5640", "5/2+"),
    ("6", "-296.745522", "6.3331", "3/2+"),
]
AL33_NEG = [
    ("1", "-301.131922", "0.0000", "1/2-"),
    ("2", "-299.927764", "1.2042", "7/2-"),
    ("3", "-299.874292", "1.2576", "5/2-"),
    ("4", "-299.817116", "1.3148", "3/2-"),
    ("5", "-299.723777", "1.4081", "1/2-"),
    ("6", "-299.668970", "1.4630", "9/2-"),
]
NE20_NEG = [
    ("1", "-179.396476", "0.0000", "2-"),
    ("2", "-179.059259", "0.3372", "3-"),
    ("3", "-178.152098", "1.2444", "1-"),
    ("4", "-177.589390", "1.8071", "4-"),
    ("5", "-177.216355", "2.1801", "1-"),
    ("6", "-176.878840", "2.5176", "3-"),
]
# tutorial 1, B(E2) in e^2 fm^4 with b = 1.708 fm
MG24_BE2 = {
    "0+(1) -> 2+(1)": "374.475431",
    "0+(1) -> 2+(2)": "34.809010",
    "2+(1) -> 0+(1)": "74.895086",
    "2+(1) -> 4+(1)": "176.599069",
    "2+(2) -> 3+(1)": "184.848112",
    "4+(1) -> 2+(1)": "98.110594",
}


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    assert main(argv) == 0
    return capsys.readouterr().out


def _levels(out: str) -> list[tuple[str, str, str, str]]:
    rows = []
    for line in out.splitlines():
        tok = line.split()
        if tok and tok[0].isdigit():
            rows.append((tok[0], tok[1], tok[2], tok[3]))
    return rows


def test_getting_started_24mg(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run(capsys, ["levels", "24Mg", "sd", "usdb", "-n", "5"])
    assert "# 24Mg sd usdb  2M=0 parity=+" in out
    assert "# dimension 28503  blocks 1020" in out
    assert _levels(out) == MG24_LEVELS[:5]


def test_tutorial1_levels(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run(capsys, ["levels", "24Mg", "sd", "usdb", "-n", "10"])
    assert _levels(out) == MG24_LEVELS


def test_tutorial1_be2(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["transitions", "24Mg", "sd", "usdb", "--op", "E2", "--charges", "1.5,0.5"]
    out = _run(capsys, [*argv, "--b", "1.708", "-n", "6"])
    assert "B(E2) in e^2 fm^4" in out
    lines = {ln.rsplit(None, 1)[0].strip(): ln.split()[-1] for ln in out.splitlines() if "->" in ln}
    for pair, value in MG24_BE2.items():
        assert lines[pair] == value, pair


def test_tutorial1_strength(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["strength", "24Mg", "sd", "usdb", "--op", "E2", "--b", "1.708", "--steps", "100"]
    out = _run(capsys, argv)
    assert "B(E2) to J = 2, e^2 fm^4" in out
    assert "# total 435.483910 over 100 Lanczos steps" in out
    peaks = {(ln.split()[0], ln.split()[2]) for ln in out.splitlines() if ln.startswith("  ")}
    for peak in (("-85.6021", "374.475431"), ("-82.9883", "34.809010"), ("-79.6227", "2.200439")):
        assert peak in peaks


@pytest.mark.parametrize(
    ("nucleus", "parity", "hw", "nev", "dim", "levels"),
    [
        ("33Al", "1", "0:0", "10", "119  blocks 14", AL33_POS),
        ("33Al", "-1", "1:1", "10", "23842  blocks 1220", AL33_NEG),
        ("20Ne", "1", "0:0", "1", "640  blocks 162", [("1", "-185.134299", "0.0000", "0+")]),
        ("20Ne", "-1", "1:1", "10", "26600  blocks 1984", NE20_NEG),
    ],
)
def test_tutorial2_fsu(
    capsys: pytest.CaptureFixture[str],
    nucleus: str,
    parity: str,
    hw: str,
    nev: str,
    dim: str,
    levels: list[tuple[str, str, str, str]],
) -> None:
    argv = ["levels", nucleus, "spsdpf", "fsu9", "--parity", parity, "--hw", hw, "-n", nev]
    out = _run(capsys, argv)
    assert f"# dimension {dim}" in out
    assert _levels(out)[: len(levels)] == levels
    assert all(ln.split()[-1] in ("0.0000", "0.0001") for ln in out.splitlines()[-len(levels) :])


def test_tutorial3_16o(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["levels", "16O", "psdpf", "psdpf", "--parity", "1", "--hw", "0:0", "-n", "1"]
    out = _run(capsys, argv)
    assert _levels(out) == [("1", "-118.703142", "0.0000", "0+")]
    assert out.splitlines()[-1].split()[-1] == "0.0000"  # N_cm


def test_tutorial3_40ca(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["levels", "40Ca", "psdpf", "psdpf", "--parity", "-1", "--hw", "1:1", "-n", "10"]
    out = _run(capsys, argv)
    assert "# dimension 80  blocks 24" in out
    assert _levels(out)[:6] == CA40_NEG
