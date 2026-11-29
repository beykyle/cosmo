"""Like-for-like solves against KSHELL: same input, criterion, tolerance, block and basis sizes.

The stage-3 KSHELL runs (``stage3_bench_{t16,fullnode}.json``, read from ``--records``) used
thick-restart block Lanczos with block 4, ``max_lanc_vec`` 60, ``n_restart_vec`` 15 and
KSHELL's stopping rule: the wanted eigenvalues change by less than 1e-8 MeV between
iterations. This tool runs our solver with exactly those settings (``--criterion eigenvalue``)
on the same ``.snt`` files and records end-to-end time, matvecs and energies next to KSHELL's,
so the speedup compares the codes and not their stopping rules. Writes (updates)
``matched_bench_<tag>.json`` in ``--out``.

usage (from cosmo_gpu/; one GPU for --matvec gpu, e.g. ``sbatch slurm/bench.sb
tools/matched_bench.py gpu``, a CPU node for otf):
    uv run --no-sync python tools/matched_bench.py gpu|otf [case ...] [--out DIR] [--records DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cosmo_gpu.cli import compute_levels
from cosmo_gpu.lanczos import SolverOptions

ROOT = Path(__file__).resolve().parents[1]
SNT = ROOT / "tests" / "data" / "kshell" / "snt"
# KSHELL's stage-3 timing records (tools/stage3_bench.py), by thread setting
KSHELL = {"t16": "stage3_bench_t16.json", "fullnode": "stage3_bench_fullnode.json"}
KSHELL_28SI_T16 = "stage3_bench_t16_28si.json"
# KSHELL's stage-3 settings, matched
MATCHED = SolverOptions(block=4, ncv=60, n_keep=15, criterion="eigenvalue", tol=1e-8)
CASES = {  # name: nucleus, snt, parity, hw
    "48Cr_kb3g": ("48Cr", "kb3g_from_int.snt", 1, None),
    "24Mg_1hw-": ("24Mg", "fsu9_A24.snt", -1, (1, 1)),
    "28Si_1hw-": ("28Si", "fsu9_A28.snt", -1, (1, 1)),
}


def kshell_records(name: str, records: Path) -> dict[str, object]:
    """KSHELL's stage-3 seconds and matvecs for ``name`` (16 threads, full node)."""
    out: dict[str, object] = {}
    sources = dict(KSHELL)
    if name == "28Si_1hw-":
        sources["t16"] = KSHELL_28SI_T16
    for tag, file_name in sources.items():
        path = records / file_name
        if not path.exists():
            print(
                f"# {file_name} not found in the records directory given by --records "
                f"({records}): no KSHELL {tag} times"
            )
            continue
        rec = json.loads(path.read_text()).get(name, {}).get("kshell")
        if rec:
            out[tag] = {
                "seconds": rec["seconds"],
                "matvecs": rec["matvecs"],
                "settings": rec["settings"],
                "energies": rec["energies"],
            }
    return out


def run(name: str, matvec: str, records: Path) -> dict[str, object]:
    """One matched solve of ``name`` on the ``matvec`` path."""
    nucleus, snt, parity, hw = CASES[name]
    t0 = time.perf_counter()
    lev = compute_levels(
        nucleus, None, None, 10, parity, hw=hw, snt=SNT / snt, matvec=matvec, solver=MATCHED
    )
    total = time.perf_counter() - t0
    return {
        "ours": {
            "matvec": matvec,
            "settings": {
                "block": MATCHED.block,
                "ncv": MATCHED.ncv,
                "n_keep": MATCHED.n_keep,
                "criterion": MATCHED.criterion,
                "tol": MATCHED.tol,
            },
            "total_s": round(total, 2),
            "timings": {k: round(v, 3) for k, v in lev.timings.items()},
            "matvecs": lev.n_matvec,
            "converged": lev.converged,
            "energies": lev.energies.tolist(),
        },
        "kshell": kshell_records(name, records),
    }


def main(matvec: str, names: list[str], out_dir: Path, records: Path) -> int:
    """Run the cases (all by default) on the ``matvec`` path (gpu or otf)."""
    names = names or list(CASES)
    tag = matvec
    if matvec == "gpu":
        import cupy as cp

        tag = cp.cuda.runtime.getDeviceProperties(0)["name"].decode().split()[-1].split("-")[0]
        tag = tag.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"matched_bench_{tag}.json"
    out: dict[str, object] = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        rec = run(name, matvec, records)
        out[name] = rec
        ours = rec["ours"]
        assert isinstance(ours, dict)
        print(name, json.dumps({k: ours[k] for k in ("total_s", "matvecs", "converged")}))
        path.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("matvec", choices=("gpu", "otf"), help="one GPU or the CPU on-the-fly path")
    parser.add_argument(
        "cases", nargs="*", metavar="CASE", help=f"from {', '.join(CASES)} (default: all)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory of the record (created if missing, else updated; default: current dir)",
    )
    parser.add_argument(
        "--records",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory holding the stage-3 KSHELL records (default: current directory)",
    )
    args = parser.parse_args()
    raise SystemExit(main(args.matvec, args.cases, args.out, args.records))
