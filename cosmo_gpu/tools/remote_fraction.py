"""Table sizes and remote fractions of H for psdpf FSU9 1hw cases (stage-2 report).

Prints a Markdown report to stdout (no files are written).

usage (from cosmo_gpu/, in a Slurm job for 28Si, e.g. ``sbatch slurm/cpu_job.sb python ...``):
    uv run python tools/remote_fraction.py [24Mg 28Si ...] > remote_fraction.txt
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.basis import build_basis
from cosmo_gpu.distribution import block_costs, partition_blocks
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space, parse_nucleus
from cosmo_gpu.operator_tables import OperatorTables, hamiltonian_tables
from cosmo_gpu.truncation import make_truncation

RANKS = (2, 4, 8)


@dataclass(frozen=True)
class RemoteReport:
    """Source data each rank receives in one matvec (per vector, FP64)."""

    n_ranks: int
    bounds: NDArray[np.int64]
    owned_states: NDArray[np.int64]
    remote_states: NDArray[np.int64]
    cost_share: NDArray[np.float64]

    @property
    def remote_fraction(self) -> NDArray[np.float64]:
        """Received states over the full dimension, per rank."""
        return self.remote_states / max(1, int(self.owned_states.sum()))

    @property
    def remote_bytes(self) -> NDArray[np.int64]:
        """Received bytes per rank per vector."""
        return self.remote_states * 8


def remote_fraction(t: OperatorTables, n_ranks: int) -> RemoteReport:
    """Partition ``t``'s destination blocks over ``n_ranks`` and count remote source states."""
    if t.dst is not t.src:
        msg = "remote fraction is defined for square operators (x and y split alike)"
        raise ValueError(msg)
    cost = block_costs(t)
    bounds = partition_blocks(cost, n_ranks)
    owner = np.searchsorted(bounds, np.arange(t.dst.n_blocks), side="right") - 1
    sizes = np.diff(t.dst.block_offset)
    owned = np.array([sizes[bounds[r] : bounds[r + 1]].sum() for r in range(n_ranks)], np.int64)
    remote = np.zeros(n_ranks, np.int64)
    share = np.zeros(n_ranks)
    total = max(float(cost.sum()), 1.0)
    for r in range(n_ranks):
        lo, hi = t.task_ptr[bounds[r]], t.task_ptr[bounds[r + 1]]
        need = np.unique(t.task_src_block[lo:hi])
        foreign = need[owner[need] != r]
        remote[r] = int(sizes[foreign].sum())
        share[r] = float(cost[bounds[r] : bounds[r + 1]].sum()) / total
    return RemoteReport(n_ranks, bounds, owned, remote, share)


def report(nucleus: str) -> None:
    """Print table sizes and remote fractions for ``nucleus`` in spsdpf FSU9 at 1hw-."""
    space = load_model_space("spsdpf")
    z, n = parse_nucleus(nucleus)
    inter = to_mscheme(read_interaction(load_hamiltonian_spec("fsu9", "spsdpf"), space, z + n))
    trunc = make_truncation(space, z, n, (1, 1))
    t0 = time.perf_counter()
    basis = build_basis(space, z, n, parity=-1, truncation=trunc)
    t1 = time.perf_counter()
    tables = hamiltonian_tables(basis, inter)
    t2 = time.perf_counter()
    sizes = tables.nbytes()
    cost = block_costs(tables).sum()
    print(f"## {nucleus} spsdpf fsu9 1hw-: D = {basis.dim:,}, blocks = {basis.n_blocks:,}")
    print(f"species dims p = {len(basis.protons.dets):,}, n = {len(basis.neutrons.dets):,}")
    print(f"basis {t1 - t0:.1f} s, tables {t2 - t1:.1f} s, tasks = {tables.n_tasks:,}")
    print("table bytes: " + ", ".join(f"{k} {v / 1e6:.1f} MB" for k, v in sizes.items()))
    print(
        f"total tables {sum(sizes.values()) / 1e6:.1f} MB; gather multiply-adds per vector "
        f"{cost:.3e} (stored H at 12 B per nonzero would be about {12 * cost / 1e9:.1f} GB)"
    )
    print(
        "| ranks | max received states | max remote fraction | mean remote fraction | "
        "max cost share |"
    )
    print("| --- | --- | --- | --- | --- |")
    for n_ranks in RANKS:
        r = remote_fraction(tables, n_ranks)
        print(
            f"| {n_ranks} | {int(r.remote_states.max()):,} | {r.remote_fraction.max():.3f} | "
            f"{r.remote_fraction.mean():.3f} | {r.cost_share.max():.3f} |"
        )
    print(flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "nuclei",
        nargs="*",
        default=["24Mg", "28Si"],
        metavar="NUCLEUS",
        help="nuclei, spsdpf FSU9 at 1hw- (default: 24Mg 28Si); the report goes to stdout",
    )
    for nuc in parser.parse_args().nuclei:
        report(nuc)
