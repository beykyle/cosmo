"""The CPU examples printed on the documentation site, rerun so that the pages cannot rot.

Each test runs a command shown in ``docs/getting-started.md`` or a tutorial through
``cosmo_gpu.cli.main`` and checks the numbers the page shows, to the digits it shows.
Residuals, timings and matvec counts are printed on the pages but not checked here (they move
with rounding and thread counts).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmo_gpu.cli import main

# k, E (MeV), Ex, J^pi, T: the level lines of the pages, residual column left out
MG24_LEVELS = [
    ("1", "-87.104449", "0.0000", "0+", "0"),
    ("2", "-85.602148", "1.5023", "2+", "0"),
    ("3", "-82.988299", "4.1161", "2+", "0"),
    ("4", "-82.732013", "4.3724", "4+", "0"),
]
CA40_NEG = [
    ("1", "-348.518327", "0.0000", "3-", "0"),
    ("2", "-347.597207", "0.9211", "5-", "0"),
    ("3", "-346.766413", "1.7519", "0-", "0"),
    ("4", "-346.428561", "2.0898", "4-", "0"),
]
AL33_POS = [
    ("1", "-303.078627", "0.0000", "5/2+", "7/2"),
    ("2", "-299.350467", "3.7282", "1/2+", "7/2"),
    ("3", "-298.547831", "4.5308", "3/2+", "7/2"),
]
AL33_NEG = [
    ("1", "-301.131922", "0.0000", "1/2-", "7/2"),
    ("2", "-299.927764", "1.2042", "7/2-", "7/2"),
    ("3", "-299.874292", "1.2576", "5/2-", "7/2"),
]
NE20_NEG = [
    ("1", "-179.396476", "0.0000", "2-", "0"),
    ("2", "-179.059259", "0.3372", "3-", "0"),
    ("3", "-178.152098", "1.2444", "1-", "0"),
]
# tutorial 1, B(E2) in e^2 fm^4 with b = 1.708 fm
MG24_BE2 = {
    "0+(1) -> 2+(1)": "374.475431",
    "0+(1) -> 2+(2)": "34.809010",
    "2+(1) -> 0+(1)": "74.895086",
    "2+(1) -> 2+(1)": "102.294765",
}


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    assert main(argv) == 0
    return capsys.readouterr().out


def _levels(out: str) -> list[tuple[str, str, str, str, str]]:
    rows = []
    for line in out.splitlines():
        tok = line.split()
        if tok and tok[0].isdigit():
            rows.append((tok[0], tok[1], tok[2], tok[3], tok[4]))
    return rows


def test_getting_started_24mg(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run(capsys, ["levels", "24Mg", "sd", "usdb", "-n", "5"])
    assert "# 24Mg sd usdb  2M=0 parity=+" in out
    assert "# dimension 28503  blocks 1020" in out
    assert _levels(out)[:4] == MG24_LEVELS


def test_tutorial1_levels(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run(capsys, ["levels", "24Mg", "sd", "usdb", "-n", "10"])
    assert _levels(out)[:4] == MG24_LEVELS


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
    for peak in (("-85.6021", "374.475431"), ("-82.9883", "34.809010")):
        assert peak in peaks


@pytest.mark.parametrize(
    ("nucleus", "parity", "hw", "nev", "dim", "levels"),
    [
        ("33Al", "1", "0:0", "10", "119  blocks 14", AL33_POS),
        ("33Al", "-1", "1:1", "10", "23842  blocks 1220", AL33_NEG),
        ("20Ne", "1", "0:0", "1", "640  blocks 162", [("1", "-185.134299", "0.0000", "0+", "0")]),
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
    levels: list[tuple[str, str, str, str, str]],
) -> None:
    argv = ["levels", nucleus, "spsdpf", "fsu9", "--parity", parity, "--hw", hw, "-n", nev]
    out = _run(capsys, argv)
    assert f"# dimension {dim}" in out
    assert _levels(out)[: len(levels)] == levels
    rows = [ln.split() for ln in out.splitlines() if ln.split() and ln.split()[0].isdigit()]
    assert all(r[-1] in ("0.0000", "0.0001") for r in rows[: len(levels)])  # N_cm


def test_tutorial3_16o(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["levels", "16O", "psdpf", "psdpf", "--parity", "1", "--hw", "0:0", "-n", "1"]
    out = _run(capsys, argv)
    assert _levels(out) == [("1", "-118.703142", "0.0000", "0+", "0")]
    assert out.splitlines()[-1].split()[-1] == "0.0000"  # N_cm


def test_tutorial3_40ca(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["levels", "40Ca", "psdpf", "psdpf", "--parity", "-1", "--hw", "1:1", "-n", "10"]
    out = _run(capsys, argv)
    assert "# dimension 80  blocks 24" in out
    assert _levels(out)[:4] == CA40_NEG


def test_tutorial4_transfer(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["transfer", "24Mg", "25Mg", "psdpf", "psdpf", "--parity", "1", "--hw", "0:0"]
    out = _run(capsys, [*argv, "--final-parity", "1", "--resolved", "5", "--steps", "0"])
    assert "0+(1)  0d5  sum G 2.9688583679  (rule 2.9688583679)" in out
    assert "J_f = 5/2   total G   2.96885837  not in the resolved states   0.42332563" in out
    assert "5/2+(1)  Ex    0.0000  S   0.341132" in out
    assert "5/2+(2)  Ex    2.0329  S   0.083123" in out


DOCS = Path(__file__).resolve().parents[1] / "docs"


def _fold_snippet() -> Callable[..., Any]:
    """The ``fold`` function printed in observables.md ("Reconstructing S(E) and rho(E)")."""
    text = (DOCS / "how-it-works" / "observables.md").read_text()
    section = text.split("(peaks-to-densities)=", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    scope: dict[str, Any] = {}
    exec(compile(code, "observables.md", "exec"), scope)  # our own page
    return scope["fold"]  # type: ignore[no-any-return]


def test_cli_density_examples_and_the_fold_snippet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two ``density`` examples of cli.md, folded with the page's snippet: N(E) and rho(E)
    as the library folds them, and N(E) within 4 standard errors of the exact 22Na count."""
    from scipy.special import erf

    from cosmo_gpu.level_density import Quadrature, cumulative, smooth
    from cosmo_gpu.solve import setup_system

    from .reference_spectroscopy import all_states

    a, b = tmp_path / "22Na-density", tmp_path / "20Ne-by-j"
    out = _run(
        capsys,
        ["density", "22Na", "sd", "usdb", "--out", str(a), "--pivots", "32", "--steps", "150"],
    )
    assert "# dimension 6116: every level once; density total" in out
    out = _run(capsys, ["density", "20Ne", "sd", "usdb", "--out", str(b), "--by-j"])
    assert "density per J, 2J = 0..16" in out
    fold = _fold_snippet()
    su = setup_system("22Na", "sd", "usdb")
    levels = all_states(su.basis, su.inter).energies
    grid = np.linspace(levels[0] + 1.0, levels[0] + 25.0, 7)
    (rho, rho_err), (n, n_err) = fold(a / "density_quadrature.csv", grid, 1.0)
    d = np.loadtxt(a / "density_quadrature.csv", delimiter=",", skiprows=1)
    quads = [
        Quadrature(int(p), None, d[d[:, 0] == p, 3], d[d[:, 0] == p, 4], d[d[:, 0] == p, 5])
        for p in range(32)
    ]
    np.testing.assert_allclose(n, cumulative(quads, grid, 1.0)[0], rtol=1e-12)
    np.testing.assert_allclose(rho, smooth(quads, grid, 1.0)[0], rtol=1e-12)
    exact = (0.5 * (1 + erf((grid[:, None] - levels[None, :]) / np.sqrt(2.0)))).sum(axis=1)
    assert np.all(np.abs(n - exact) <= 4.0 * n_err), (n, exact, n_err)
    # per J: the folded N_J of 20Ne sum to the total
    total = sum(
        fold(b / "density_quadrature.csv", grid, 1.0, two_j=j)[1][0] for j in range(0, 17, 2)
    )
    whole = fold(b / "density_quadrature.csv", grid, 1.0)[1][0]
    np.testing.assert_allclose(total, whole, rtol=1e-12)
    assert rho_err.shape == grid.shape
