"""Stage-5 capacity report: operator-table sizes and build cost for spsdpf FSU9 1-3hw cases.

For each case: basis size, host table build time and peak RSS, bytes per table family, the
task count and the remote fraction at 4 and 8 ranks. Cases run smallest first and the report is
written after each, so a case that runs out of memory still leaves the smaller ones.

usage (from cosmo_gpu/, in a large-memory Slurm job; see capacity.sb):
    uv run --locked python tools/capacity.py [20Ne 22Na 24Mg 26Al 28Si]
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from remote_fraction import remote_fraction  # tools/remote_fraction.py, next to this script

from cosmo_gpu.basis import build_basis
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space, parse_nucleus
from cosmo_gpu.operator_tables import hamiltonian_tables
from cosmo_gpu.truncation import make_truncation

OUT = Path(__file__).resolve().parent / "capacity_1-3hw.json"
NUCLEI = ("20Ne", "22Na", "24Mg", "26Al", "28Si")


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far (GB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def report(nucleus: str) -> dict[str, object]:
    """Build the H tables of ``nucleus`` in spsdpf FSU9 at 1-3hw, negative parity."""
    space = load_model_space("spsdpf")
    z, n = parse_nucleus(nucleus)
    inter = to_mscheme(read_interaction(load_hamiltonian_spec("fsu9", "spsdpf"), space, z + n))
    trunc = make_truncation(space, z, n, (1, 3))
    t0 = time.perf_counter()
    basis = build_basis(space, z, n, parity=-1, truncation=trunc)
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


def main(names: list[str]) -> None:
    """Run the cases in order and merge each into the JSON (re-read, so parallel jobs coexist)."""
    for nucleus in names or NUCLEI:
        rec = report(nucleus)
        print(nucleus, json.dumps(rec), flush=True)
        out: dict[str, object] = json.loads(OUT.read_text()) if OUT.exists() else {}
        out[f"{nucleus}_1-3hw-"] = rec
        OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
