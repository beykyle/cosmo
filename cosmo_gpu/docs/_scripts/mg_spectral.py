"""Spectral-strength figure of tutorial 4: neutron addition and removal around 24Mg.

Two steps, so that the documentation build needs neither the run records nor this script:

``extract``
    Read the records that ``tools/mg_transfer.py psdpf`` and ``tools/mg_transfer.py fsu9``
    wrote (``mg_transfer_psdpf.json``, ``mg_transfer_fsu9.json`` in ``--records DIR``, default
    the current directory) and write the poles to ``docs/_data/mg_spectral.json``.
``render``
    Read ``docs/_data/mg_spectral.json`` and write ``docs/_static/diagrams/mg-spectral.svg``.

Usage (from ``cosmo_gpu/``)::

    python docs/_scripts/mg_spectral.py extract --records DIR
    python docs/_scripts/mg_spectral.py render

Method: ``S(w) = sum_k A_k^2 L(w - w_k)`` with a Lorentzian
of half width 0.1 MeV, particle poles at ``w = E(25Mg f) - E(24Mg gs)`` and hole poles at
``w = E(24Mg gs) - E(23Mg f)``, each interaction with its own energies. Peaks 60 MeV or more
above their final ground state (the Lawson-shifted spurious strength) are left out. The dashed
lines are each interaction's Fermi energy, midway between its two thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # cosmo_gpu/
DATA = ROOT / "docs" / "_data" / "mg_spectral.json"
SVG = ROOT / "docs" / "_static" / "diagrams" / "mg-spectral.svg"

ETA = 0.1  # MeV, Lorentzian half width
W0, W1 = -32.0, 14.0  # MeV
Y0, Y1 = 1e-3, 3.0
NPT = 461  # 0.1 MeV steps
SPURIOUS_EX = 60.0  # MeV
MIN_A2 = 1e-4  # a pole peaks at A^2 / (pi eta): below this it stays under the plotted range
ORBITS = [  # (title, orbit name in the records)
    ("0d5/2", "0d5"),
    ("1s1/2", "1s1"),
    ("0d3/2", "0d3"),
    ("0f7/2", "0f7"),
    ("1p3/2", "1p3"),
    ("0f5/2", "0f5"),
    ("1p1/2", "1p1"),
    ("0p3/2", "0p3"),
    ("0p1/2", "0p1"),
]
# panel geometry (SVG user units): 3 x 3 panels
PW, PH = 300.0, 150.0
ML, MR, MT, MB = 34.0, 8.0, 22.0, 22.0
LEGEND_H = 28.0

Poles = dict[str, list[list[float]]]


def _ours(records: Path, name: str) -> tuple[Poles, dict[str, float]]:
    rec = json.loads((records / f"mg_transfer_{name}.json").read_text())
    e24 = rec["ground_E"]["24Mg"]
    out: Poles = {}
    for ch in rec["channels"]:
        for p in ch["peaks"]:
            if p["Ex"] >= SPURIOUS_EX or p["A2"] < MIN_A2:
                continue
            w = p["E"] - e24 if ch["sector"] == "particle" else e24 - p["E"]
            out.setdefault(ch["orbit"], []).append([round(w, 3), float(f"{p['A2']:.4g}")])
    ground = {k: round(v, 6) for k, v in rec["ground_E"].items()}
    return out, ground


def extract(records: Path) -> None:
    """Write the poles of both interactions to ``docs/_data/mg_spectral.json``."""
    psdpf, g_psdpf = _ours(records, "psdpf")
    fsu, g_fsu = _ours(records, "fsu9")
    data: dict[str, Any] = {
        "provenance": (
            "docs/_scripts/mg_spectral.py extract, from the records of tools/mg_transfer.py "
            "psdpf and fsu9 (one H200 each)"
        ),
        "definitions": (
            "poles [w (MeV), A^2]: particle w = E(25Mg f) - E(24Mg gs), hole "
            "w = E(24Mg gs) - E(23Mg f); A^2 = |<f||T||0>|^2/(2j+1); peaks with Ex >= "
            f"{SPURIOUS_EX:g} MeV (spurious) and A^2 < {MIN_A2:g} left out"
        ),
        "ground_E": {"psdpf": g_psdpf, "fsu9": g_fsu},
        "poles": {"psdpf": psdpf, "fsu9": fsu},
    }
    DATA.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {DATA} ({DATA.stat().st_size / 1e3:.0f} kB)")


def _curve(poles: list[list[float]]) -> list[float]:
    ws = [W0 + (W1 - W0) * i / (NPT - 1) for i in range(NPT)]
    return [sum(a2 * ETA / math.pi / ((w - wk) ** 2 + ETA**2) for wk, a2 in poles) for w in ws]


def _x(w: float) -> float:
    return ML + (PW - ML - MR) * (w - W0) / (W1 - W0)


def _y(v: float) -> float:
    v = min(max(v, Y0), Y1)
    frac = (math.log10(v) - math.log10(Y0)) / (math.log10(Y1) - math.log10(Y0))
    return MT + (PH - MT - MB) * (1 - frac)


def _path(vals: list[float]) -> str:
    """Polyline through the curve, without the interior points of runs on the floor."""
    pts = []
    for i, v in enumerate(vals):
        on_floor = all(vals[k] <= Y0 for k in (max(i - 1, 0), i, min(i + 1, len(vals) - 1)))
        if on_floor and 0 < i < len(vals) - 1:
            continue
        pts.append(f"{_x(W0 + (W1 - W0) * i / (NPT - 1)):.1f},{_y(v):.1f}")
    return "M" + " L".join(pts)


def _panel(
    title: str, curves: list[tuple[str, list[float]]], fermi: list[tuple[str, float]]
) -> str:
    parts = [f'<text x="{ML}" y="14" class="sf-title">{title}</text>']
    ticks = {1e-3: "10⁻³", 1e-2: "10⁻²", 1e-1: "10⁻¹", 1.0: "1"}
    for v, lab in ticks.items():
        y = _y(v)
        parts.append(f'<line x1="{ML}" x2="{PW - MR}" y1="{y:.1f}" y2="{y:.1f}" class="sf-grid"/>')
        parts.append(
            f'<text x="{ML - 3}" y="{y + 3:.1f}" text-anchor="end" class="sf-tick">{lab}</text>'
        )
    for tick in (-30, -20, -10, 0, 10):
        x = _x(tick)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{MT}" y2="{PH - MB}" class="sf-grid"/>')
        y = PH - MB + 12
        parts.append(
            f'<text x="{x:.1f}" y="{y}" text-anchor="middle" class="sf-tick">{tick}</text>'
        )
    for cls, wf in fermi:
        x = _x(wf)
        parts.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{MT}" y2="{PH - MB}" class="sf-fermi {cls}"/>'
        )
    parts.extend(f'<path d="{_path(vals)}" class="sf-line {cls}"/>' for cls, vals in curves)
    return "".join(parts)


def _legend(width: float) -> str:
    items = [
        ("sf-psdpf", "PSDPF (psdpf, 4He core)"),
        ("sf-fsu", "FSU (spsdpf, no core)"),
    ]
    parts, x = [], 40.0
    for cls, text in items:
        parts.append(f'<line x1="{x}" x2="{x + 24}" y1="14" y2="14" class="sf-line {cls}"/>')
        parts.append(f'<text x="{x + 30}" y="18" class="sf-legend">{text}</text>')
        x += 40 + 7.0 * len(text)
    parts.append(
        f'<text x="{width - 8}" y="18" text-anchor="end" class="sf-legend">'
        "ω (MeV) · A² per MeV, η = 0.1 MeV</text>"
    )
    return "".join(parts)


def render() -> None:
    """Write the 3 x 3 panel SVG from ``docs/_data/mg_spectral.json``."""
    data = json.loads(DATA.read_text())
    poles = data["poles"]

    def fermi(g: dict[str, float]) -> float:
        return 0.5 * ((g["25Mg"] - g["24Mg"]) + (g["24Mg"] - g["23Mg"]))

    th = [
        ("sf-psdpf", fermi(data["ground_E"]["psdpf"])),
        ("sf-fsu", fermi(data["ground_E"]["fsu9"])),
    ]
    width, height = 3 * PW, LEGEND_H + 3 * PH
    label = "Neutron spectral strength around 24Mg per orbit, PSDPF and FSU"
    out = [
        f'<svg class="cg-diagram cg-spectral" role="img" aria-label="{label}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" xmlns="http://www.w3.org/2000/svg">',
        _legend(width),
    ]
    for i, (title, name) in enumerate(ORBITS):
        curves = [("sf-psdpf", _curve(poles["psdpf"].get(name, [])))]
        curves.append(("sf-fsu", _curve(poles["fsu9"].get(name, []))))
        x0, y0 = (i % 3) * PW, LEGEND_H + (i // 3) * PH
        out.append(f'<g transform="translate({x0:.0f},{y0:.0f})">{_panel(title, curves, th)}</g>')
    out.append("</svg>")
    SVG.write_text("\n".join(out) + "\n")
    print(f"wrote {SVG} ({SVG.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    ex = sub.add_parser("extract", help="records -> docs/_data/mg_spectral.json")
    ex.add_argument(
        "--records",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory holding mg_transfer_psdpf.json and mg_transfer_fsu9.json (default: .)",
    )
    sub.add_parser("render", help="docs/_data/mg_spectral.json -> the SVG")
    args = parser.parse_args()
    if args.step == "extract":
        extract(args.records)
    else:
        render()
