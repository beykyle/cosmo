"""One-nucleon transfer on several ranks, each basis sharded in its own block order.

A multi-GPU ``transfer`` (``distributed_cuda.transfer_distributed``) keeps the initial states
as shards of the A basis and the final states as shards of the A +- 1 basis. Each basis has
its blocks dealt to the ranks and renumbered by its own solve (``distributed.dealt_order``),
so every object must be built in the order of the basis it acts on (``Side``):

* A's order: the initial shards, the J^2 that purifies them, the number operators of the
  sum rule and the source side of the transfer tables;
* A +- 1's order: the final shards, H, J^2, the pivots (a ``DistributedBackend`` at that
  side's layout and order) and the destination side of the transfer tables.

Square operators are built on the basis as built and renumbered (``permute_tables``); the
transfer tables are built on the two renumbered bases directly. Everything here needs only
a communicator and an operator factory (``MakeOperator``), so the tests run it on thread
ranks with the CPU kernel, and the multi-GPU driver with NCCL and the CUDA kernel.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, VectorBackend
from cosmo_gpu.basis import MBasis
from cosmo_gpu.center_of_mass import j2_interaction
from cosmo_gpu.distributed import (
    Comm,
    DistributedBackend,
    Layout,
    gather_rows,
    guarded,
    own_blocks,
    permute_tables,
)
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.one_nucleon import Channel, one_nucleon_strength
from cosmo_gpu.operator_tables import OperatorTables, hamiltonian_tables, one_body_tables
from cosmo_gpu.plan import transfer_shortfall
from cosmo_gpu.solve import Levels

#: ``make(tables, dst, src)``: the matvec of ``tables`` on shards of the layouts ``dst``, ``src``.
MakeOperator = Callable[[OperatorTables, Layout, Layout], Callable[[Array], Array]]


@dataclass(frozen=True)
class Side:
    """One basis of a distributed transfer: as built, and renumbered rank by rank.

    ``order[i]`` is the built block that is block ``i`` of ``basis`` (``MBasis.permuted``);
    rank ``r`` owns blocks ``layout.blocks(r)`` of ``basis``.
    """

    built: MBasis
    order: NDArray[np.int64]
    basis: MBasis
    layout: Layout

    @classmethod
    def of(cls, built: MBasis, order: NDArray[np.int64], bounds: NDArray[np.int64]) -> Side:
        """Return the side of ``built`` with its blocks in ``order``, split at ``bounds``."""
        basis = built.permuted(order)
        return cls(built, order, basis, Layout(bounds, basis.block_offset))

    def backend(self, local: VectorBackend, comm: Comm) -> DistributedBackend:
        """Sharded vectors of this side (random blocks at their built-basis positions)."""
        return DistributedBackend(local, comm, self.layout, self.built.block_offset, self.order)

    def shard(self, rows: NDArray[np.float64], rank: int) -> NDArray[np.float64]:
        """Rank ``rank``'s shard of full vectors given in the built order (rows)."""
        return built_shard(rows, self.built.block_offset, self.order, self.layout, rank)


def built_shard(
    rows: NDArray[np.float64],
    built_offset: NDArray[np.int64],
    order: NDArray[np.int64],
    layout: Layout,
    rank: int,
) -> NDArray[np.float64]:
    """Rank ``rank``'s shard of full vectors ``rows`` in the built order.

    ``order`` renumbers the built blocks (``MBasis.permuted``); ``layout`` splits the
    renumbered basis over the ranks.
    """
    b0, b1 = layout.blocks(rank)
    parts = [rows[:, built_offset[o] : built_offset[o + 1]] for o in order[b0:b1]]
    return np.ascontiguousarray(np.concatenate([rows[:, :0], *parts], axis=1))


def _private(basis: MBasis) -> MBasis:
    """Return a copy of ``basis`` without its cached tables, to build and renumber tables on.

    ``permute_tables`` moves the built basis's ``block_of`` table into the renumbered one,
    renumbering it in place; on a private copy, ranks run as threads of one process (the
    tests) never see another rank's renumbering.
    """
    return replace(basis)


def square_operator(
    comm: Comm, side: Side, inter: MSchemeInteraction, make: MakeOperator, what: str
) -> Callable[[Array], Array]:
    """``inter`` on ``side``'s shards: built on the basis as built, renumbered to its order.

    Each rank builds the same-species tables of its own blocks only (``hamiltonian_tables``'s
    ``own``). A build that fails on one rank (host memory) raises on every rank.
    """
    own = own_blocks(side.order, side.layout.bounds, comm.rank)
    t = guarded(
        comm,
        f"building the {what} tables",
        lambda: permute_tables(
            hamiltonian_tables(_private(side.built), inter, own=own), side.order
        ),
    )
    return make(t, side.layout, side.layout)


def occupations(
    comm: Comm,
    side: Side,
    vectors: Array,
    proton: bool,
    make: MakeOperator,
    local: VectorBackend,
) -> NDArray[np.float64]:
    """``<n_j>`` of the proton (``proton``) or neutron orbits in each sharded state.

    Returns an ``(n_states, n_orbits)`` array, identical on every rank: the sum rule's n_j.
    """
    space = side.built.space
    backend = side.backend(local, comm)
    out = np.zeros((int(vectors.shape[0]), space.n_orbits))
    for orb in range(space.n_orbits):
        terms = [(int(k), int(k), 1.0) for k in np.flatnonzero(space.morb_orbit == orb)]
        p, n = (terms, []) if proton else ([], terms)

        def build(
            p: list[tuple[int, int, float]] = p, n: list[tuple[int, int, float]] = n
        ) -> OperatorTables:
            b = _private(side.built)
            return permute_tables(one_body_tables(b, b, p, n), side.order)

        t = guarded(comm, "building the number-operator tables", build)
        nv = make(t, side.layout, side.layout)(vectors)
        out[:, orb] = np.diag(backend.inner(vectors, nv))
    return out


def sharded_one_nucleon(
    comm: Comm,
    src: Side,
    dst: Side,
    proton: bool,
    initial: Array,
    initial_j2: NDArray[np.int64],
    make: MakeOperator,
    local: VectorBackend,
    h_matvec: Callable[[Array], Array] | None,
    *,
    n_steps: int = 0,
    final: Array | None = None,
    final_j2: NDArray[np.int64] | None = None,
    orbits: list[int] | None = None,
    before_split: Callable[[], None] | None = None,
) -> list[Channel]:
    """``one_nucleon_strength`` with ``initial`` and ``final`` as shards of the two sides.

    J^2 is built on each side in its order, the transfer tables on the two renumbered bases,
    and the pivots live in ``dst``'s layout. ``h_matvec`` is H on ``dst``'s shards (needed
    only for ``n_steps`` > 0). ``before_split`` runs once every table of the run is resident
    (the memory check of the multi-GPU driver). The channels are identical on every rank.
    """
    space = src.built.space
    j2i = j2_interaction(space)
    j2_src = square_operator(comm, src, j2i, make, "J^2")
    j2_dst = square_operator(comm, dst, j2i, make, "J^2")
    if n_steps and h_matvec is None:
        msg = "strength functions (n_steps > 0) need H on the final basis"
        raise ValueError(msg)

    def no_h(x: Array) -> Array:
        msg = "H is not applied without strength functions"
        raise AssertionError(msg)

    if before_split is not None:
        before_split()
    return one_nucleon_strength(
        dst.basis,
        src.basis,
        proton,
        initial,
        initial_j2,
        lambda t: make(t, dst.layout, src.layout),
        h_matvec if h_matvec is not None else no_h,
        j2_dst,
        dst.backend(local, comm),
        initial_j2_matvec=j2_src,
        orbits=orbits,
        n_steps=n_steps,
        final=final,
        final_j2=final_j2,
    )


def check_transfer_memory(comm: Comm, need: float, room: float) -> None:
    """Raise on every rank if any rank's transfer vectors (``need`` bytes) exceed its ``room``.

    One collective: every rank sees the same table, so every rank raises the same message
    (``plan.transfer_shortfall``), before the J split's collectives begin.
    """
    msg = transfer_shortfall(gather_rows(comm, np.array([need, room])))
    if msg is not None:
        raise RuntimeError(msg)


@dataclass
class FinalRun:
    """One final parity of a distributed transfer: its solve (None: not solved) and channels."""

    parity: int
    levels: Levels | None
    final_j2: NDArray[np.int64] | None
    channels: list[Channel]


@dataclass
class TransferRun:
    """A distributed transfer, identical on every rank.

    ``occupations[i, orb]`` is ``<n_orb>`` of the transferred species in initial state ``i``.
    ``error`` is set (and the run stopped there) when the initial states, or the final states
    of the last entry of ``finals`` attempted, cannot be used: not converged or no good J, as
    ``Levels.states`` refuses them on one GPU.
    """

    initial: Levels
    initial_j2: NDArray[np.int64]
    occupations: NDArray[np.float64]
    finals: list[FinalRun] = field(default_factory=list)
    error: str | None = None
