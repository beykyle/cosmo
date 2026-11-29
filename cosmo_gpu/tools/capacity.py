"""Stage-5 capacity report: operator-table sizes and build cost at scale.

Cases: spsdpf FSU9 1-3hw negative parity (20Ne to 28Si) and the full pf shell with KB3G
(52Fe, 54Fe); together the "Measured table sizes" rows of the design plan. For each case:
basis size, host table build time and peak RSS, bytes per table family, the task count and the
remote fraction at 4 and 8 ranks. Cases run smallest first and the report
(``capacity_1-3hw.json`` in ``--out``, merged into an existing one) is written after each, so a
case that runs out of memory still leaves the smaller ones.

usage (from cosmo_gpu/, in a large-memory job, e.g. ``sbatch slurm/cpu_job.sb python ...``):
    uv run --locked python tools/capacity.py [20Ne 22Na 24Mg 26Al 28Si 52Fe 54Fe] [--out DIR]
(default: the five spsdpf cases, written to the current directory)
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from remote_fraction import remote_fraction  # tools/remote_fraction.py, next to this script

from cosmo_gpu.basis import build_basis
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space, parse_nucleus
from cosmo_gpu.operator_tables import hamiltonian_tables
from cosmo_gpu.truncation import make_truncation

OUT_NAME = "capacity_1-3hw.json"
NUCLEI = ("20Ne", "22Na", "24Mg", "26Al", "28Si")
# nucleus -> (record key, model space, Hamiltonian, parity, hw window)
CASES: dict[str, tuple[str, str, str, int | None, tuple[int, int] | None]] = {
    **{nuc: (f"{nuc}_1-3hw-", "spsdpf", "fsu9", -1, (1, 3)) for nuc in NUCLEI},
    "52Fe": ("52Fe_kb3g", "fp", "kb3g", None, None),
    "54Fe": ("54Fe_kb3g", "fp", "kb3g", None, None),
}


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far (GB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def report(nucleus: str) -> dict[str, object]:
    """Build the H tables of case ``nucleus`` (see ``CASES``)."""
    _, space_name, ham, parity, hw = CASES[nucleus]
    space = load_model_space(space_name)
    z, n = parse_nucleus(nucleus)
    zv, nv = z - space.core_z, n - space.core_n
    inter = to_mscheme(read_interaction(load_hamiltonian_spec(ham, space_name), space, zv + nv))
    trunc = make_truncation(space, zv, nv, hw) if hw else None
    t0 = time.perf_counter()
    basis = build_basis(space, zv, nv, parity=parity, truncation=trunc)
    t1 = time.perf_counter()
    tables = hamiltonian_tables(basis, inter)
    t2 = time.perf_counter()
    sizes = {k: v / 1e9 for k, v in tables.nbytes().items()}
    rec: dict[str, object] = {
        "dimension": basis.dim,
        "blocks": basis.n_blocks,
        "dets_per_species": [len(basis.protons.dets), len(basis.neutrons.dets)],
        "basis_s": round(t1 - t0, 1),
        "tables_s": round(t2 - t1, 1),
        "peak_rss_gb": round(peak_rss_gb(), 1),
        "table_gb": {k: round(v, 3) for k, v in sizes.items()},
        "table_total_gb": round(sum(sizes.values()), 3),
        "tasks": tables.n_tasks,
        "jump_entries": int(tables.jump_src.shape[0]),
        "ss_entries": int(tables.ss_val.shape[0]),
        "vector_gb": round(basis.dim * 8 / 1e9, 2),
    }
    for n_ranks in (4, 8):
        rf = remote_fraction(tables, n_ranks)
        rec[f"remote_fraction_max_{n_ranks}"] = round(float(rf.remote_fraction.max()), 3)
        rec[f"cost_share_max_{n_ranks}"] = round(float(rf.cost_share.max()), 3)
        own = np.diff(rf.bounds)
        tasks_per_rank = [
            int(tables.task_ptr[rf.bounds[r + 1]] - tables.task_ptr[rf.bounds[r]])
            for r in range(n_ranks)
        ]
        rec[f"max_tasks_per_rank_{n_ranks}"] = max(tasks_per_rank)
        rec[f"max_blocks_per_rank_{n_ranks}"] = int(own.max())
    return rec


def main(names: list[str], out_dir: Path) -> None:
    """Run the cases in order and merge each into the JSON (re-read, so parallel jobs coexist)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / OUT_NAME
    for nucleus in names or NUCLEI:
        rec = report(nucleus)
        print(nucleus, json.dumps(rec), flush=True)
        out: dict[str, object] = json.loads(path.read_text()) if path.exists() else {}
        out[CASES[nucleus][0]] = rec
        path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "nuclei",
        nargs="*",
        metavar="NUCLEUS",
        help=f"cases, run smallest first, from {', '.join(CASES)} (default: {' '.join(NUCLEI)})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(),
        metavar="DIR",
        help=f"directory of {OUT_NAME} (created if missing; an existing record is updated)",
    )
    args = parser.parse_args()
    main(args.nuclei, args.out)
