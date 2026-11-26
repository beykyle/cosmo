"""Time the phases of ``hamiltonian_tables`` (jump, same-species, assemble) and their sizes.

usage (from cosmo_gpu/, in a CPU Slurm job): uv run python tools/table_phases.py 54Fe fp kb3g
"""

from __future__ import annotations

import resource
import sys
import time
from collections.abc import Callable

from cosmo_gpu import operator_tables as ot
from cosmo_gpu.basis import build_basis
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space, parse_nucleus

phases: dict[str, float] = {}


def timed(name: str, fn: Callable[..., object]) -> Callable[..., object]:
    """Wrap ``fn`` to add its wall time to ``phases[name]``."""

    def wrap(*a: object, **k: object) -> object:
        t0 = time.perf_counter()
        out = fn(*a, **k)
        phases[name] = phases.get(name, 0.0) + time.perf_counter() - t0
        return out

    return wrap


def main(nucleus: str, space_name: str, ham: str) -> None:
    """Build the tables of ``nucleus`` once and print the phase times and sizes."""
    space = load_model_space(space_name)
    z, n = parse_nucleus(nucleus)
    zv, nv = z - space.core_z, n - space.core_n
    inter = to_mscheme(read_interaction(load_hamiltonian_spec(ham, space_name), space, zv + nv))
    basis = build_basis(space, zv, nv)
    for name in ("jump_tables", "species_tables", "assemble"):
        setattr(ot, name, timed(name, getattr(ot, name)))
    t0 = time.perf_counter()
    t = ot.hamiltonian_tables(basis, inter)
    total = time.perf_counter() - t0
    print(f"{nucleus} D={basis.dim:,} blocks={basis.n_blocks:,} tasks={t.n_tasks:,}")
    print(f"total {total:.1f} s  " + "  ".join(f"{k} {v:.1f} s" for k, v in phases.items()))
    print("GB " + "  ".join(f"{k} {v / 1e9:.2f}" for k, v in t.nbytes().items()))
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")


if __name__ == "__main__":
    main(*sys.argv[1:4])
