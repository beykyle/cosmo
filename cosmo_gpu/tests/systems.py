"""Test helpers shared across modules: systems built once per session, frozen matvec references,
thread-rank runs and the reference-data paths."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import numba
import numpy as np
import scipy.sparse as sp

from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.cli import load_interaction
from cosmo_gpu.distributed import DistributedOperator, Layout, cost_layout, restrict_tables
from cosmo_gpu.interaction import (
    CoupledInteraction,
    MSchemeInteraction,
    read_interaction,
    to_mscheme,
)
from cosmo_gpu.modelspace import ModelSpace, load_hamiltonian_spec, load_model_space, parse_nucleus
from cosmo_gpu.onthefly import OnTheFlyOperator
from cosmo_gpu.operator_tables import OperatorTables
from cosmo_gpu.reference_csr import hamiltonian_csr
from cosmo_gpu.truncation import make_truncation

from .threadcomm import LockedOperator, ThreadComm, ThreadGroup

DATA = Path(__file__).resolve().parent / "data"
KSHELL_DATA = DATA / "kshell"
SNT = KSHELL_DATA / "snt"
KSHELL_REF = KSHELL_DATA / "kshell_reference.json"
REFS = DATA / "matvec_refs"

# ---- systems ---------------------------------------------------------------------------------

# (nucleus, space, hamiltonian, parity, hw window)
Spec = tuple[str, str, str, int | None, tuple[int, int] | None]
NAMED: dict[str, Spec] = {
    "20Ne": ("20Ne", "sd", "usdb", None, None),
    "25Mg": ("25Mg", "sd", "usdb", None, None),
    "20Ne_1hw-": ("20Ne", "spsdpf", "fsu9", -1, (1, 1)),
    "33Al_1hw-": ("33Al", "spsdpf", "fsu9", -1, (1, 1)),
}


@dataclass(frozen=True)
class System:
    space: ModelSpace
    coupled: CoupledInteraction
    inter: MSchemeInteraction
    basis: MBasis

    @cached_property
    def H(self) -> sp.csr_matrix:  # noqa: N802 (the physics name)
        """Stored H (``reference_csr``), built on first use."""
        return hamiltonian_csr(self.basis, self.inter)


@cache
def build_system(
    nucleus: str,
    space_name: str = "sd",
    ham: str = "usdb",
    cosmo_float32: bool = False,
    parity: int | None = None,
    hw: tuple[int, int] | None = None,
) -> System:
    space = load_model_space(space_name)
    Z, N = parse_nucleus(nucleus)
    zv, nv = Z - space.core_z, N - space.core_n
    spec = load_hamiltonian_spec(ham, space_name)
    coupled = read_interaction(spec, space, zv + nv, cosmo_float32)
    inter = to_mscheme(coupled)
    trunc = make_truncation(space, zv, nv, hw) if hw is not None else None
    basis = build_basis(space, zv, nv, parity=parity, truncation=trunc)
    return System(space, coupled, inter, basis)


def system(name: str) -> System:
    """The system named in ``NAMED``."""
    return spec_system(NAMED[name])


def spec_system(spec: Spec) -> System:
    """The system of a ``(nucleus, space, hamiltonian, parity, hw)`` tuple."""
    nucleus, space, ham, parity, hw = spec
    return build_system(nucleus, space, ham, parity=parity, hw=hw)


# ---- frozen matvec references (written by tools/freeze_matvec.py) ------------------------------

REF_TOL = 1e-13
# name: (nucleus, space, hamiltonian, snt, parity, hw, seed)
REF_SPECS: dict[
    str, tuple[str, str | None, str | None, str | None, int, tuple[int, int] | None, int]
] = {
    "20Ne_sd": ("20Ne", "sd", "usdb", None, 1, None, 101),
    "33Al_1hw-": ("33Al", "spsdpf", "fsu9", None, -1, (1, 1), 102),
    "44Ti_kb3g": ("44Ti", None, None, "kb3g_from_int.snt", 1, None, 103),
}
REF_CASES = list(REF_SPECS)


def layout_hash(basis: MBasis) -> str:
    """SHA-256 of the block layout; changes if the basis order changes."""
    h = hashlib.sha256()
    for a in (basis.block_offset, basis.block_psub, basis.block_nsub):
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()


def build_case(name: str) -> tuple[MBasis, MSchemeInteraction]:
    """Basis and m-scheme interaction of a reference case."""
    nucleus, space_name, ham, snt, parity, hw, _ = REF_SPECS[name]
    space, zv, nv, inter = load_interaction(nucleus, space_name, ham, SNT / snt if snt else None)
    trunc = make_truncation(space, zv, nv, hw) if hw else None
    return build_basis(space, zv, nv, parity=parity, truncation=trunc), inter


@cache
def ref_case(name: str) -> tuple[MBasis, MSchemeInteraction, dict[str, Any]]:
    """Basis, interaction and the frozen ``X``, ``Y`` (and metadata) of a reference case."""
    basis, inter = build_case(name)
    with np.load(REFS / f"{name}.npz") as f:
        ref = {k: f[k] for k in f.files}
    return basis, inter, ref


@cache
def ref_scale(name: str) -> np.ndarray:
    """``|H| |X|`` of a reference case: the per-element scale for ``rel_error``."""
    basis, inter, ref = ref_case(name)
    H = hamiltonian_csr(basis, inter)
    return np.asarray((abs(H) @ np.abs(ref["X"]).T).T)


def rel_error(Y: np.ndarray, Yref: np.ndarray, scale: np.ndarray) -> float:
    """Max elementwise error over a per-row scale (|H| |X|, so cancellations are allowed)."""
    return float(np.max(np.abs(Y - Yref) / np.maximum(scale, 1e-300)))


# ---- ranks run as threads ----------------------------------------------------------------------


def run_ranks(n: int, fn: Callable[[ThreadComm], Any]) -> list[Any]:
    """Run ``fn(comm)`` on ``n`` thread ranks; re-raise the first failure."""
    group = ThreadGroup(n)
    out: list[Any] = [None] * n
    errors: list[BaseException] = []

    per_rank = max(1, numba.get_num_threads() // n)

    def target(r: int) -> None:
        numba.set_num_threads(per_rank)  # thread-local: one kernel pool per rank thread
        try:
            out[r] = fn(group.comm(r))
        except BaseException as e:  # re-raised in the main thread
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=target, args=(r,)) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out


def dist_h(
    tables: OperatorTables,
    comm: ThreadComm,
    group_lock: threading.Lock,
    layout: Layout | None = None,
) -> DistributedOperator:
    """This thread rank's share of the H tables as a distributed operator (CPU kernel).

    ``layout`` defaults to contiguous ranges of equal cost (``cost_layout``).
    """
    layout = layout or cost_layout(tables, comm.size)
    d0, d1 = layout.blocks(comm.rank)
    op = LockedOperator(OnTheFlyOperator(restrict_tables(tables, d0, d1)), group_lock)
    return DistributedOperator(op, comm, layout, layout)
