"""Stage-5 benchmark, one rank per GPU (run under srun; see slurm/bench.sb).

For each case: host table build and upload per rank, then the 4-vector matvec timed three
ways after a barrier: the full ring (kernel and exchange overlapped), the same kernel calls
without the exchange, and the exchange alone. Optionally a 10-state solve. Per-rank values are
gathered with an all-reduce; rank 0 merges the record into ``stage5_bench_<gpu>.json`` in
``--out`` (an existing record there is updated) under ``<case>/<ranks>x<nodes>``.

usage:
    srun ... uv run --no-sync python tools/stage5_bench.py CASE[:solve[:ncv]] ... [--out DIR]
e.g. ``sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/bench.sb tools/stage5_bench.py
28Si_1hw-:solve``. CASE is one of the names in CASES.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cupy as cp
import numpy as np

from cosmo_gpu.basis import build_basis
from cosmo_gpu.distributed import Layout, cost_layout, dealt_order, permute_tables
from cosmo_gpu.distributed_cuda import (
    NcclComm,
    distributed_cuda_operator,
    init_nccl,
    solve_distributed,
)
from cosmo_gpu.distribution import block_costs
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.lanczos import SolverOptions
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space, parse_nucleus
from cosmo_gpu.operator_tables import OperatorTables, hamiltonian_tables
from cosmo_gpu.truncation import make_truncation

CASES = {  # name: nucleus, space, Hamiltonian (CoSMo catalogue), parity, hw window
    "28Si_1hw-": ("28Si", "spsdpf", "fsu9", -1, (1, 1)),
    "22Na_1-3hw-": ("22Na", "spsdpf", "fsu9", -1, (1, 3)),
    "24Mg_1-3hw-": ("24Mg", "spsdpf", "fsu9", -1, (1, 3)),
    "26Al_1-3hw-": ("26Al", "spsdpf", "fsu9", -1, (1, 3)),
    "28Si_1-3hw-": ("28Si", "spsdpf", "fsu9", -1, (1, 3)),
    "28Si_0-2hw+": ("28Si", "spsdpf", "fsu9", 1, (0, 2)),
    # full pf shell (no truncation): the stage-5 10^9 gate and its ladder
    "52Fe_kb3g": ("52Fe", "fp", "kb3g", None, None),
    "54Fe_kb3g": ("54Fe", "fp", "kb3g", None, None),
    "56Ni_kb3g": ("56Ni", "fp", "kb3g", None, None),
    "56Ni_gx1a": ("56Ni", "fp", "gx1a", None, None),
}
REPS = 5
NVEC = 4


def per_rank(comm: NcclComm, value: float) -> list[float]:
    """``value`` of every rank, on every rank."""
    v = np.zeros(comm.size)
    v[comm.rank] = value
    return [float(x) for x in comm.allreduce(v)]


def timed(comm: NcclComm, fn: object, reps: int = REPS) -> float:
    """Median wall time (ms) of ``fn()`` across ranks: barrier, call, device sync, barrier."""
    assert callable(fn)
    fn()  # warm-up
    times = []
    for _ in range(reps):
        comm.barrier()
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        fn()
        cp.cuda.Device().synchronize()
        comm.barrier()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def matvec_timings(comm: NcclComm, tables: OperatorTables, layout: Layout) -> dict[str, object]:
    """Upload this rank's tables and time the ring matvec, the kernels alone, the exchange alone."""
    t0 = time.perf_counter()
    H, op = distributed_cuda_operator(tables, comm, layout, layout)
    cp.cuda.Device().synchronize()
    t_upload = time.perf_counter() - t0
    r, n = comm.rank, comm.size
    w = layout.width(r)
    x = cp.asarray(np.random.default_rng(1 + r).standard_normal((NVEC, w)))
    y = cp.empty((NVEC, w))
    rng = np.random.default_rng(9)
    bufs = [cp.asarray(rng.standard_normal((NVEC, layout.width(o)))) for o in range(n)]

    def kernel_only() -> None:
        for s in range(n):
            o = (r - s) % n
            op.apply(bufs[o] if s else x, y, layout.blocks(r), layout.blocks(o), accumulate=s > 0)

    def exchange_only() -> None:
        cur = x
        for s in range(n - 1):
            recv = cp.empty((NVEC, layout.width((r - s - 1) % n)))
            comm.shift_wait(comm.shift_start(cur, recv))
            cur = recv

    return {
        "upload_s": per_rank(comm, round(t_upload, 2)),
        "device_table_gb": per_rank(comm, round(op.device_bytes / 1e9, 2)),
        "local_dim": per_rank(comm, float(w)),
        "matvec_ms": round(timed(comm, lambda: H.matvec(x)), 2),
        "kernel_only_ms": round(timed(comm, kernel_only), 2),
        "exchange_only_ms": round(timed(comm, exchange_only), 2),
    }


def bench(comm: NcclComm, name: str, solve: bool, ncv: int | None) -> dict[str, object]:
    """All measurements of one case on this communicator."""
    nucleus, space_name, ham, parity, hw = CASES[name]
    space = load_model_space(space_name)
    z, n = parse_nucleus(nucleus)
    zv, nv = z - space.core_z, n - space.core_n
    inter = to_mscheme(read_interaction(load_hamiltonian_spec(ham, space_name), space, zv + nv))
    trunc = make_truncation(space, zv, nv, hw) if hw else None
    basis = build_basis(space, zv, nv, parity=parity, truncation=trunc)
    t0 = time.perf_counter()
    tables = hamiltonian_tables(basis, inter)
    t_tables = time.perf_counter() - t0
    madds = float(block_costs(tables).sum())
    layout = cost_layout(tables, comm.size)
    rec: dict[str, object] = {
        "dimension": basis.dim,
        "blocks": basis.n_blocks,
        "ranks": comm.size,
        "nodes": int(os.environ.get("SLURM_JOB_NUM_NODES", "1")),
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "tables_s": per_rank(comm, round(t_tables, 2)),
        "madds_per_vector": madds,
        "x_gb_per_vector": round(basis.dim * 8 / 1e9, 3),
    }
    rec |= {f"contiguous_{k}": v for k, v in matvec_timings(comm, tables, layout).items()}
    cp.get_default_memory_pool().free_all_blocks()
    order, bounds = dealt_order(tables, comm.size)  # the layout solve_distributed uses
    dealt = permute_tables(tables, order)
    del tables
    rec |= matvec_timings(comm, dealt, Layout(bounds, dealt.dst.block_offset))
    del dealt
    cp.get_default_memory_pool().free_all_blocks()
    rec["gmadds_per_s"] = round(NVEC * madds / (float(rec["matvec_ms"]) * 1e-3) / 1e9, 1)  # type: ignore[arg-type]
    if solve:
        t0 = time.perf_counter()
        res = solve_distributed(basis, inter, 10, SolverOptions(ncv=ncv), comm=comm)
        rec |= {
            "solve_total_s": round(time.perf_counter() - t0, 1),
            "solve_timings": {k: round(v, 2) for k, v in res.timings.items()},
            "ncv": ncv,
            "matvecs": res.n_matvec,
            "converged": res.converged,
            "energies": res.energies.tolist(),
            "spins": res.spins.tolist(),
            "peak_device_gb": per_rank(comm, round(res.info["peak_device_gb"], 1)),
        }
    return rec


def main(args: list[str], out_dir: Path) -> int:
    """Run the cases given as ``name[:solve[:ncv]]``; rank 0 writes into ``out_dir``."""
    comm = init_nccl()
    tag = cp.cuda.runtime.getDeviceProperties(0)["name"].decode().split()[-1].split("-")[0].lower()
    out_path = out_dir / f"stage5_bench_{tag}.json"
    for arg in args:
        name, *rest = arg.split(":")
        solve = bool(rest) and rest[0] == "solve"
        ncv = int(rest[1]) if len(rest) > 1 else None
        rec = bench(comm, name, solve, ncv)
        if comm.rank == 0:
            print(name, json.dumps(rec), flush=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = json.loads(out_path.read_text()) if out_path.exists() else {}
            out.setdefault(name, {})[f"{rec['ranks']}x{rec['nodes']}"] = rec
            out_path.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "cases",
        nargs="+",
        metavar="CASE[:solve[:ncv]]",
        help=f"case from {', '.join(CASES)}; ':solve' adds a 10-state solve with Krylov size ncv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory of the record (created if missing, else updated; default: current dir)",
    )
    args = parser.parse_args()
    raise SystemExit(main(args.cases, args.out))
