"""Fit an eigenvalue solve to GPUs before running it (``cosmo-gpu plan``).

The device memory of a solve is its operator tables plus the Lanczos vectors: ``ncv`` basis
vectors, ``WORK_BLOCKS`` working blocks and, on several GPUs, ``RING_BUFFERS`` receive buffers
of ring-exchange shards, each a ``block``-row slab of the rank's (or the largest rank's)
share of the basis. ``solve_vector_bytes`` is that formula, the one the multi-GPU solver checks
after its upload (``distributed_cuda._check_memory``), and ``fits`` applies the same margin.

The tables are sized without building their task lists: ``operator_tables.hamiltonian_counts``
runs the per-block task pass and keeps only counts and costs, and
``TableCounts.device_bytes`` mirrors ``CudaOperator``'s upload. The blocks are dealt to ranks
as the solver deals them (``distributed.deal_blocks``), so each rank's share of the tables and
of the basis is the one the run will have.

On one GPU the eigenvectors stay at hand, and after the solve each level's ``<T-T+>`` (and,
with a Lawson term, ``<O>``) is taken with its own operator tables, built on the same device
while H's are still resident (``solve._expectation``); the peak is then the larger of the
solve's and that step's (``RankShares.after_bytes``). Several GPUs compute neither.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.distributed import RING_BUFFERS, deal_blocks, idle_ranks
from cosmo_gpu.lanczos import cliff_warning, planned_basis
from cosmo_gpu.level_density import density_blocks
from cosmo_gpu.operator_tables import TableCounts
from cosmo_gpu.strength import WORK_BLOCKS as STRENGTH_WORK_BLOCKS

# matvec output, scratch, orthonormalization temporaries; 6 kept from when a warm-start block
# was counted too, so plans and the memory check stay as they were
WORK_BLOCKS = 6
MARGIN_BYTES = 4e9  # kept free on every device, plus MARGIN_SHARE of it (cuBLAS, CuPy pool)
MARGIN_SHARE = 0.04
EXPECT_BLOCKS = 3  # an expectation value: the vectors, the operator on them, their product
CONTEXT_BYTES = 0.6e9  # CUDA context and kernels, not visible to the solver's own check
HOST_BUILD_FACTOR = 2.7  # peak host memory of a table build / table bytes (28Si 1-3hw: 90/33.5 GB)
# same-species tables alone: their build's sort temporaries (110Sn sn100, nn only: 62.3/10.3 GB)
SS_BUILD_FACTOR = 6.1

#: Memory each device reports (``nvidia-smi --query-gpu=memory.total``, MiB); approximate
#: across board versions, so pass ``--gpu-mem`` for an exact value.
DEVICES_MIB = {
    "a100-40": 40960,
    "a100-80": 81920,
    "h100": 81559,
    "h200": 143771,
}


def device_total_bytes(name: str) -> float:
    """Memory of a known device, in bytes."""
    try:
        return DEVICES_MIB[name] * 2.0**20
    except KeyError:
        known = ", ".join(DEVICES_MIB)
        msg = f"unknown device {name!r} (known: {known}); give --gpu-mem in GB instead"
        raise ValueError(msg) from None


def host_build_bytes(*counts: TableCounts | None, blocks: NDArray[np.int64] | None = None) -> float:
    """Peak host memory of building these tables, as one rank does before its upload.

    ``HOST_BUILD_FACTOR`` times their bytes, or ``SS_BUILD_FACTOR`` times the same-species
    tables' bytes where those dominate (no valence particles of one species: H is all pp or
    nn, and that build's temporaries set the peak). ``blocks``: a multi-GPU rank's own
    blocks, of whose sub-blocks alone it builds the same-species tables.
    """
    total = ss = 0.0
    for c in counts:
        if c is None:
            continue
        f = c.nbytes()
        own_ss = c.ss_bytes(blocks)
        total += sum(f.values()) - f["same_species"] + own_ss
        ss += own_ss
    return max(HOST_BUILD_FACTOR * total, SS_BUILD_FACTOR * ss)


def solve_vector_bytes(
    width: int, max_width: int, ncv: int, block: int, distributed: bool
) -> float:
    """Device bytes of the Lanczos vectors on a rank owning ``width`` amplitudes.

    ``ncv`` basis vectors and ``WORK_BLOCKS`` working blocks of ``block`` rows, all of this
    rank's width; on several GPUs also ``RING_BUFFERS`` receive buffers of ``block`` rows of
    the widest rank's share.
    """
    v = (ncv + WORK_BLOCKS * block) * 8.0 * width
    if distributed:
        v += RING_BUFFERS * block * 8.0 * max_width
    return v


def density_vector_bytes(
    width: int,
    max_width: int,
    block: int,
    steps: int,
    reorthogonalize: bool,
    by_j: bool,
    distributed: bool,
    n_j: int = 0,
) -> float:
    """Device bytes of a density run's vectors on a rank owning ``width`` amplitudes.

    ``level_density.density_blocks`` blocks of ``block`` pivots (with ``by_j`` the J^2 Krylov
    basis of ``n_j`` blocks, ``level_density.j_values``), with ``reorthogonalize`` the
    kept basis of ``steps`` blocks too, and on several GPUs ``RING_BUFFERS`` receive buffers
    of the widest rank's share (``steps`` capped at the dimension by the caller).
    """
    rows = density_blocks(by_j, n_j) * block + (steps * block if reorthogonalize else 0)
    v = rows * 8.0 * width
    if distributed:
        v += RING_BUFFERS * block * 8.0 * max_width
    return v


def density_shortfall(
    need: float, room: float, reorthogonalize: bool, where: str = ""
) -> str | None:
    """Return the message of a density run whose vectors do not fit (None if they fit).

    ``need`` is ``density_vector_bytes``; ``room`` the device bytes to spare after the tables
    and the margin; ``where`` names the device (``" on rank 3"``) on several GPUs.
    """
    if need <= room:
        return None
    return (
        f"the density run's vectors need {need / 1e9:.1f} GB{where}, which has "
        f"{max(room, 0.0) / 1e9:.1f} GB to spare: use more GPUs or a smaller --block"
        + (", or fewer --steps (--reorthogonalize keeps them all)" if reorthogonalize else "")
    )


def memory_shortfall(table: NDArray[np.float64], ncv: int) -> str | None:
    """Return the multi-GPU solver's message when the vectors do not fit (None if they fit).

    ``table`` has one row per rank: the bytes of its Lanczos vectors and the bytes it has
    to spare after the upload and the margin (``distributed_cuda._check_memory``). When the
    tables alone leave no room, no GPU count follows from the ratio, and the message says so.
    """
    need, room = table[:, 0], table[:, 1]
    if not np.any(need > room):
        return None
    if np.any(room <= 0):
        r = int(np.argmax(room <= 0))
        return (
            f"the operator tables leave no room for the Lanczos vectors ({ncv} in the basis) "
            f"on rank {r}: use more GPUs; `cosmo-gpu plan` gives the count"
        )
    worst = int(np.argmax(need / room))
    gpus = int(np.ceil(len(table) * need[worst] / room[worst]))
    return (
        f"the Lanczos basis ({ncv} vectors) and working blocks need "
        f"{need[worst] / 1e9:.0f} GB on rank {worst}, which has "
        f"{room[worst] / 1e9:.0f} GB to spare: use at least {gpus} GPUs, or a "
        "smaller --ncv"
    )


def usable_bytes(total: float) -> float:
    """Device bytes a solve may take: the total less the context and the solver's margin."""
    return total - CONTEXT_BYTES - MARGIN_BYTES - MARGIN_SHARE * total


@dataclass(frozen=True)
class RankShares:
    """How a problem splits over ``n_gpus``: per rank, table bytes and basis width."""

    n_gpus: int
    table_bytes: NDArray[np.float64]
    width: NDArray[np.int64]
    idle: int = 0  # GPUs beyond the blocks with work: the solver refuses such a run
    after_bytes: float = 0.0  # one GPU: H's tables and the largest expectation tables after it
    host_bytes: float = 0.0  # peak host memory of the table build on the largest rank

    @property
    def max_width(self) -> int:
        """The widest rank's share of the basis."""
        return int(self.width.max())


def rank_shares(
    h: TableCounts, j: TableCounts, n_gpus: int, after: tuple[TableCounts, ...] = ()
) -> RankShares:
    """Per-rank device table bytes and basis share on ``n_gpus``, as the solver deals them.

    One GPU holds H and J+ together during the solve (``solve._solve_levels``). Several GPUs deal
    H's blocks by cost (``deal_blocks``), each rank uploading its blocks' tasks split by
    source owner; J+ comes after H is freed and is far smaller, so it does not set the peak.
    ``idle`` counts the GPUs beyond the blocks with work (``distributed.idle_ranks``); the
    solver refuses such a run, and ``option`` marks it as not fitting. ``after`` are the
    tables of the expectation values one GPU takes after the solve, one at a time, with H's
    tables still resident (``<T-T+>``, ``<O>``): ``after_bytes`` is H's and the largest.
    """
    b = h.dst
    sizes = np.diff(b.block_offset)
    if n_gpus == 1:
        tables = np.array([float(h.device_bytes() + j.device_bytes())])
        late = float(h.device_bytes() + max(t.device_bytes() for t in after)) if after else 0.0
        return RankShares(
            1,
            tables,
            np.array([int(sizes.sum())]),
            after_bytes=late,
            host_bytes=host_build_bytes(h),
        )
    owner = deal_blocks(h.block_cost, n_gpus)
    tables = np.zeros(n_gpus)
    width = np.zeros(n_gpus, np.int64)
    host = 0.0
    for r in range(n_gpus):
        mine = np.flatnonzero(owner == r)
        tables[r] = h.device_bytes(mine, n_source_chunks=n_gpus, own=True)
        width[r] = int(sizes[mine].sum())
        host = max(host, host_build_bytes(h, blocks=mine))
    return RankShares(n_gpus, tables, width, idle_ranks(h.block_cost, n_gpus), host_bytes=host)


@dataclass(frozen=True)
class Option:
    """One solver setting on one split over GPUs: its peak device memory and whether it fits."""

    block: int
    ncv: int
    kept: int
    peak_bytes: float  # the worst rank: tables, vectors and the CUDA context
    fits: bool
    stall: str  # cliff_warning's message, empty if the restarts make progress


def option(
    lay: RankShares,
    total: float,
    nev: int,
    dim: int,
    block: int,
    ncv: int | None = None,
    n_keep: int | None = None,
) -> Option:
    """Peak memory and fit of one setting (``ncv``/``n_keep`` None: the solver's defaults).

    A split with idle GPUs (``RankShares.idle``) never fits: the solver refuses it. On one GPU
    the peak is the larger of the solve's and that of the expectation values after it
    (``RankShares.after_bytes`` and ``EXPECT_BLOCKS`` blocks of ``nev`` vectors).

    Raises
    ------
    ValueError
        If the setting is invalid for this ``nev`` and ``dim`` (``lanczos.planned_basis``).
    """
    ncv_eff, kept = planned_basis(nev, block, dim, ncv, n_keep)
    vec = np.array(
        [
            solve_vector_bytes(int(w), lay.max_width, ncv_eff, block, lay.n_gpus > 1)
            for w in lay.width
        ]
    )
    need = lay.table_bytes + vec
    if lay.after_bytes:
        need = np.maximum(need, lay.after_bytes + EXPECT_BLOCKS * nev * 8.0 * lay.width)
    worst = int(np.argmax(need))
    fits = bool(np.all(need <= usable_bytes(total))) and lay.idle == 0
    stall = cliff_warning(nev, block, dim, ncv_eff, n_keep) or ""
    return Option(block, ncv_eff, kept, float(need[worst]) + CONTEXT_BYTES, fits, stall)


def recommend(lay: RankShares, total: float, nev: int, dim: int, block: int = 4) -> Option | None:
    """Return the best setting that fits without stalling, or None.

    The solver's defaults at ``block`` if they fit; otherwise the largest basis that fits at
    ``block``, then at smaller blocks (2, then 1), among settings whose restarts still add
    blocks (no ``cliff_warning``). Larger bases restart less often, larger blocks give the
    kernel more work per launch.
    """
    for b in dict.fromkeys((block, 2, 1)):
        try:
            default_ncv = planned_basis(nev, b, dim, None, None)[0]
        except ValueError:
            continue
        for ncv in range(default_ncv, nev + 2 * b - 1, -1):
            try:
                o = option(lay, total, nev, dim, b, ncv)
            except ValueError:
                continue
            if o.fits and not o.stall:
                return o
    return None


def min_gpus(
    h: TableCounts,
    j: TableCounts,
    total: float,
    nev: int,
    block: int,
    ncv: int | None,
    n_keep: int | None,
    limit: int = 64,
    after: tuple[TableCounts, ...] = (),
) -> int | None:
    """Fewest GPUs on which this exact setting fits (None if more than ``limit``).

    ``after``: the expectation values' tables on one GPU (``rank_shares``).
    """
    for n in range(1, limit + 1):
        try:
            if option(rank_shares(h, j, n, after), total, nev, h.dst.dim, block, ncv, n_keep).fits:
                return n
        except ValueError:
            return None
    return None


def density_shares(h: TableCounts, j2: TableCounts | None, n_gpus: int) -> RankShares:
    """Per-rank table bytes and basis share of a density run (``cosmo-gpu density``).

    H's blocks are dealt as for a solve; with J resolution the J^2 tables (``j2``) stay
    resident beside H's on the same blocks, and no J+ or expectation tables follow.
    """
    sizes = np.diff(h.dst.block_offset)
    if n_gpus == 1:
        tables = float(h.device_bytes() + (j2.device_bytes() if j2 is not None else 0))
        return RankShares(
            1, np.array([tables]), np.array([int(sizes.sum())]), host_bytes=host_build_bytes(h, j2)
        )
    owner = deal_blocks(h.block_cost, n_gpus)
    tables_r = np.zeros(n_gpus)
    width = np.zeros(n_gpus, np.int64)
    host = 0.0
    for r in range(n_gpus):
        mine = np.flatnonzero(owner == r)
        tables_r[r] = h.device_bytes(mine, n_source_chunks=n_gpus, own=True)
        if j2 is not None:
            tables_r[r] += j2.device_bytes(mine, n_source_chunks=n_gpus, own=True)
        width[r] = int(sizes[mine].sum())
        host = max(host, host_build_bytes(h, j2, blocks=mine))
    return RankShares(n_gpus, tables_r, width, idle_ranks(h.block_cost, n_gpus), host_bytes=host)


def density_peak(
    lay: RankShares,
    total: float,
    block: int,
    steps: int,
    reorthogonalize: bool,
    by_j: bool,
    n_j: int = 0,
) -> tuple[float, bool]:
    """Peak device bytes of a density run on the worst rank (with the context), and its fit.

    The run's vectors are ``density_vector_bytes``; a split with idle GPUs never fits.
    """
    vec = np.array(
        [
            density_vector_bytes(
                int(w), lay.max_width, block, steps, reorthogonalize, by_j, lay.n_gpus > 1, n_j
            )
            for w in lay.width
        ]
    )
    need = lay.table_bytes + vec
    fits = bool(np.all(need <= usable_bytes(total))) and lay.idle == 0
    return float(need.max()) + CONTEXT_BYTES, fits


@dataclass(frozen=True)
class TransferRows:
    """Vector counts of a ``transfer`` run on one final basis (``one_nucleon.pivot_counts``).

    ``strength``: Lanczos strength functions are run (``--steps`` > 0), so H stays resident.
    """

    n_initial: int
    n_final: int
    n_pivots: int
    j_steps: int
    n_parts: int
    strength: bool


def transfer_vector_bytes(
    rows: TransferRows,
    width: int,
    max_width: int,
    src_width: int,
    src_max_width: int,
    distributed: bool,
) -> float:
    """Device bytes of a transfer run's vectors on a rank, besides its resident tables.

    On the final basis (``width`` amplitudes of this rank): the final states, the pivots and
    their per-orbit blocks, then the larger of the J split (its kept J^2 Krylov basis of
    ``j_steps`` blocks of pivots, ``strength.WORK_BLOCKS`` pivot blocks, the parts and two
    temporaries of their projection) and the strength run (the parts and
    ``strength.WORK_BLOCKS`` blocks of them). On the initial basis (``src_width``): the
    initial states and four copies of them (their purification). On several GPUs also
    ``RING_BUFFERS`` receive buffers per operator, of the widest rank's share: J^2 on the
    final basis (the larger of pivots and parts), H (parts, with strength functions), and the
    transfer and J^2 operators from the initial basis (initial states).
    """
    k, p = rows.n_pivots, rows.n_parts
    split = rows.j_steps * k + STRENGTH_WORK_BLOCKS * k + 3 * p
    run = (1 + STRENGTH_WORK_BLOCKS) * p if rows.strength else 0
    n_dst = rows.n_final + 2 * k + max(split, run)
    v = 8.0 * (n_dst * width + 5 * rows.n_initial * src_width)
    if distributed:
        ring = max(k, p) * max_width + (p * max_width if rows.strength else 0)
        ring += 2 * rows.n_initial * src_max_width
        v += RING_BUFFERS * 8.0 * ring
    return v


def transfer_shortfall(table: NDArray[np.float64]) -> str | None:
    """Return the multi-GPU transfer's refusal when its vectors do not fit (None if they do).

    ``table`` has one row per rank: the bytes of its vectors (``transfer_vector_bytes``) and
    the bytes it has to spare with its tables resident and the margin kept.
    """
    short = np.flatnonzero(table[:, 0] > table[:, 1])
    if not len(short):
        return None
    r = int(short[0])
    return (
        f"the transfer run's vectors need {table[r, 0] / 1e9:.1f} GB on rank {r}, which has "
        f"{max(table[r, 1], 0.0) / 1e9:.1f} GB to spare: use more GPUs, fewer --initial "
        "states or a final basis of fewer states (--final-hw, --final-parity); "
        "`cosmo-gpu plan --transfer` gives the count"
    )


@dataclass(frozen=True)
class TransferPhases:
    """Peak device bytes per GPU (with the context) of the phases of a transfer run."""

    initial_solve: float
    final_solve: float
    strength: float
    fits: bool

    @property
    def peak(self) -> float:
        """The largest phase."""
        return max(self.initial_solve, self.final_solve, self.strength)


def _owner_tables(
    counts: TableCounts, owner_counts: TableCounts, n_gpus: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Per rank: bytes of ``counts``'s tables on the blocks ``owner_counts``'s cost deals it."""
    sizes = np.diff(owner_counts.dst.block_offset)
    if n_gpus == 1:
        return np.array([float(counts.device_bytes())]), np.array([int(sizes.sum())])
    owner = deal_blocks(owner_counts.block_cost, n_gpus)
    tables = np.zeros(n_gpus)
    width = np.zeros(n_gpus, np.int64)
    for r in range(n_gpus):
        mine = np.flatnonzero(owner == r)
        tables[r] = counts.device_bytes(mine, n_source_chunks=n_gpus, own=True)
        width[r] = int(sizes[mine].sum())
    return tables, width


def transfer_phases(
    src: tuple[TableCounts, TableCounts, TableCounts],
    dst: tuple[TableCounts, TableCounts, TableCounts],
    rows: TransferRows,
    n_gpus: int,
    total: float,
    solve: tuple[int, int | None, int | None],
    dense_limit: int,
) -> TransferPhases:
    """Peak device memory of each phase of a transfer run on ``n_gpus`` GPUs (worst rank).

    ``src`` and ``dst`` are the counts of H, J+ and J^2 on the initial and final bases;
    ``solve`` the ``(block, ncv, n_keep)`` of both solves. A basis of at most
    ``dense_limit`` states is solved on the host (no device phase). The phases: the initial
    solve (as ``levels``), the final solve (``rows.n_final`` states; none for 0), and the
    strength run: J^2 on both bases and, with strength functions, the final H, each on its
    basis's dealt blocks, plus ``transfer_vector_bytes`` at the widest shares (as the run
    checks it). A transfer run allows idle GPUs (a basis with fewer blocks than GPUs), so
    they do not make a phase fail to fit.
    """
    block, ncv, n_keep = solve
    usable = usable_bytes(total)

    def solve_peak(counts: tuple[TableCounts, TableCounts, TableCounts], nev: int) -> float:
        h, j, _ = counts
        dim = h.dst.dim
        if nev == 0 or dim <= dense_limit:
            return 0.0
        lay = replace(rank_shares(h, j, n_gpus), idle=0)
        return option(lay, total, min(nev, dim), dim, block, ncv, n_keep).peak_bytes

    t_dst, width = _owner_tables(dst[2], dst[0], n_gpus)
    if rows.strength:
        t_dst = t_dst + _owner_tables(dst[0], dst[0], n_gpus)[0]
    t_src, src_width = _owner_tables(src[2], src[0], n_gpus)
    wide, wide_src = int(width.max()), int(src_width.max())  # as the run checks it
    vec = transfer_vector_bytes(rows, wide, wide, wide_src, wide_src, n_gpus > 1)
    run = float((t_dst + t_src).max() + vec) + CONTEXT_BYTES
    first, final = solve_peak(src, rows.n_initial), solve_peak(dst, rows.n_final)
    fits = all(p - CONTEXT_BYTES <= usable for p in (first, final, run) if p)
    return TransferPhases(first, final, run, fits)
