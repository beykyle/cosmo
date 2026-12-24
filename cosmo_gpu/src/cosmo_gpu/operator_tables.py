"""Operator tables: the factorized form of H, J+ and other operators that the kernels apply.

Layout:

* **Moves.** A one-body move ``a+_c a_a`` of one species has a class ``(d2m, dparity)``. Within
  a class, moves are numbered by a label ``q``.
* **Jump tables.** For each (destination sub-block, source sub-block) pair of one species that a
  single move connects: CSR over the destination local index; each entry holds the source local
  index (``int32``) and the label with the fermion sign in the top bit (``int16``). A sub-block
  pair fixes ``d2m`` and parity, so a table belongs to one class. All tables (both species) share
  one row-pointer array: table ``t`` has its row ``r`` at ``jump_row_ptr[jump_table_start[t] + r]``.
* **Coupling tables.** Dense ``V[q, r]`` per (proton class, neutron class) pair. A one-body
  operator acting on one species uses the identity on the other, with a single label.
* **Same-species tables.** pp (or nn) part of H plus single-particle energies, as CSR per
  (destination sub-block, source sub-block) pair of one species; table ``u`` has its row ``r``
  at ``ss_row_ptr[ss_start[u] + r]``.
* **Used sub-blocks only.** Jump and same-species tables are built on the species bases of
  ``MBasis.used_species``: only between sub-blocks some block of the destination (source)
  basis uses, numbered as in the full species. Other tables could serve no task.
* **Task list.** CSR over destination blocks; each task names its source block, proton and
  neutron jump tables (-1 = identity), coupling or same-species table, and kind
  (0 = pn product, 1 = pp with neutron spectators, 2 = nn with proton spectators).

``expand_to_csr`` turns the tables back into a stored matrix: for solves small enough to
diagonalize directly, and to test the tables against the oracle (``tests/reference.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

from cosmo_gpu.angular import jplus_coefficient
from cosmo_gpu.basis import MBasis, SpeciesBasis, build_mbasis
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.operator_tables_kernels import (
    MODE_ANNIHILATE,
    MODE_CREATE,
    MODE_IDENTITY,
    MODE_PAIR,
    build_tasks,
    count_tasks,
    expand_tasks,
    jump_entries,
    order_ties,
    species_entries,
    species_pair_counts,
)

IndexedTerms = tuple[NDArray[np.int64], NDArray[np.int32], NDArray[np.float64]]


def _index_terms(
    keys: NDArray[np.int64], created: NDArray[np.int32], vals: NDArray[np.float64], n_keys: int
) -> IndexedTerms:
    """Group terms into CSR over their annihilator key: ``(ptr, created, values)``."""
    order = np.argsort(keys, kind="stable")
    return (
        np.concatenate([[0], np.cumsum(np.bincount(keys, minlength=n_keys))]),
        np.ascontiguousarray(created[order], dtype=np.int32),
        np.ascontiguousarray(vals[order], dtype=np.float64),
    )


def _two_body(rows: NDArray[np.int32], vals: NDArray[np.float64], nm: int) -> IndexedTerms:
    """Like-particle rows ``(c1, c2, a1, a2)`` or pn rows ``(cp, ap, cn, an)`` -> indexed."""
    rows = rows.reshape(-1, 4)
    return _index_terms(
        rows[:, 2].astype(np.int64) * nm + rows[:, 3], rows[:, [0, 1]], vals, nm * nm
    )


#: Most moves per class: labels 0 .. MAX_MOVES - 1 stay below the sign bit of the int16 op.
MAX_MOVES = 0x7FFF
SIGN_BIT = 0x8000


@dataclass(frozen=True)
class _MoveSet:
    """One-body moves of one species, grouped into classes ``(d2m, dparity)``."""

    c: NDArray[np.int32]
    a: NDArray[np.int32]
    cls: NDArray[np.int32]
    label: NDArray[np.int32]
    class_keys: tuple[tuple[int, int], ...]

    @property
    def n_class(self) -> int:
        """Number of classes."""
        return len(self.class_keys)

    def class_size(self, k: int) -> int:
        """Return the number of moves (labels) in class ``k``."""
        return int(np.count_nonzero(self.cls == k))


NONE = -1  # no m-orbit: (c, NONE) is a+_c, (NONE, a) is a_a and (NONE, NONE) the identity


def make_moves(space: ModelSpace, pairs: NDArray[np.int32]) -> _MoveSet:
    """Group distinct moves ``(c, a)`` into classes; labels follow sorted ``(c, a)`` order.

    Either side may be ``NONE`` (creation, annihilation or identity moves), but all moves of
    one set must be of the same kind (``jump_tables``).
    """
    pairs = np.unique(np.asarray(pairs, dtype=np.int32).reshape(-1, 2), axis=0)
    m2 = np.append(space.morb_m2, 0)  # index NONE = -1 picks the appended neutral entry
    par = np.append(space.orbit_parity[space.morb_orbit], 1)
    d2m = m2[pairs[:, 0]] - m2[pairs[:, 1]]
    dpar = par[pairs[:, 0]] * par[pairs[:, 1]]
    keys, inverse, counts = np.unique(
        np.stack([d2m, dpar], axis=1), axis=0, return_inverse=True, return_counts=True
    )
    for k in np.flatnonzero(counts > MAX_MOVES)[:1]:
        msg = f"class {tuple(keys[k].tolist())} has {counts[k]} moves, more than {MAX_MOVES} labels"
        raise ValueError(msg)
    cls = inverse.astype(np.int32)
    label = np.empty(len(pairs), dtype=np.int32)  # rank within the class, in (c, a) order
    label[np.argsort(cls, kind="stable")] = np.arange(len(pairs)) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    class_keys = tuple((int(x), int(y)) for x, y in keys)
    return _MoveSet(pairs[:, 0].copy(), pairs[:, 1].copy(), cls, label, class_keys)


@dataclass(frozen=True)
class _JumpTables:
    """Jump tables of one species between two species bases."""

    table_dst_sub: NDArray[np.int32]
    table_src_sub: NDArray[np.int32]
    table_class: NDArray[np.int32]
    row_start: NDArray[np.int64]  # first row of each table in row_ptr
    row_ptr: NDArray[np.int64]
    src: NDArray[np.int32]
    op: NDArray[np.int16]


def _pair_order(
    dst_sub: NDArray[np.int32],
    dst_local: NDArray[np.int32],
    src_sub: NDArray[np.int32],
    src_local: NDArray[np.int32],
    extra: NDArray[np.int32] | None,
    dst_dims: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Order entries by (dst_sub, src_sub, dst_local, src_local, extra) in one stable sort.

    Entries come in source-determinant order (``jump_entries``, ``species_entries`` and
    ``jump_tables`` all generate them so), so a stable sort on (dst_sub, src_sub, dst_local)
    keeps ``src_local`` ascending; entries that also share the source determinant come from
    one source's moves in generation order, which is then made ``extra``-ascending by a short
    second pass over those ties only. ``extra`` is None where such ties cannot occur.
    """
    if len(dst_sub) == 0:
        return np.zeros(0, np.int64)
    n_src = int(src_sub.max()) + 1
    width = int(dst_dims.max())
    # key < n_sub(dst) * n_sub(src) * largest sub-block: far below 2**63 for any basis
    key = (dst_sub.astype(np.int64) * n_src + src_sub) * width + dst_local
    order = np.argsort(key, kind="stable")
    if extra is not None:
        order_ties(order, key, src_local, extra)
    return order


def _group_by_pair(
    dst_sub: NDArray[np.int32],
    dst_local: NDArray[np.int32],
    src_sub: NDArray[np.int32],
    src_local: NDArray[np.int32],
    extra: NDArray[np.int32] | None,
    dst_dims: NDArray[np.int64],
) -> tuple[
    NDArray[np.int64], NDArray[np.int32], NDArray[np.int32], NDArray[np.int64], NDArray[np.int64]
]:
    """Sort entries into per-(dst_sub, src_sub) CSR tables.

    Returns the sort order, each table's (dst_sub, src_sub), each table's first row and the
    shared row pointer.
    """
    order = _pair_order(dst_sub, dst_local, src_sub, src_local, extra, dst_dims)
    ds, ss = dst_sub[order], src_sub[order]
    new = np.ones(len(order), dtype=bool)
    new[1:] = (ds[1:] != ds[:-1]) | (ss[1:] != ss[:-1])
    first = np.flatnonzero(new)
    t_dst = ds[first].astype(np.int32)
    t_src = ss[first].astype(np.int32)
    row_start = np.concatenate([[0], np.cumsum(dst_dims[t_dst])])
    g = row_start[np.cumsum(new) - 1] + dst_local[order]
    row_ptr = np.concatenate([[0], np.cumsum(np.bincount(g, minlength=int(row_start[-1])))])
    return order, t_dst, t_src, row_start[:-1], row_ptr


def _jump_entries(
    dst: SpeciesBasis,
    src: SpeciesBasis,
    nm: int,
    mode: int,
    moves: _MoveSet,
    sel: NDArray[np.bool_],
) -> tuple[NDArray[Any], ...]:
    """``jump_entries`` for the moves ``sel`` of ``moves`` (all of kind ``mode``)."""
    a, c, cls, label = moves.a[sel], moves.c[sel], moves.cls[sel], moves.label[sel]
    order_a = np.argsort(a, kind="stable")
    move_ptr = np.concatenate([[0], np.cumsum(np.bincount(np.maximum(a, 0), minlength=nm))])
    return tuple(
        jump_entries(
            src.dets,
            nm,
            mode,
            move_ptr,
            c[order_a],
            cls[order_a],
            label[order_a],
            dst.sorted_dets,
            dst.det_sub,
            dst.det_local,
        )
    )


def jump_tables(
    dst: SpeciesBasis, src: SpeciesBasis, space: ModelSpace, moves: _MoveSet
) -> _JumpTables:
    """All single-move connections from ``src`` to ``dst`` determinants of one species.

    The moves are all pair moves ``a+_c a_a``, all ``a_a``, all ``a+_c`` or the identity; the
    last three connect species bases of different particle number or truncation. Pair moves
    may come with the identity (a one-body operator on both species between bases whose
    species bases differ: the other species' terms need the identity on this one).
    """
    nm = space.n_morbits
    no_c, no_a = moves.c == NONE, moves.a == NONE
    kinds = {
        MODE_PAIR: ~no_c & ~no_a,
        MODE_ANNIHILATE: no_c & ~no_a,
        MODE_CREATE: ~no_c & no_a,
        MODE_IDENTITY: no_c & no_a,
    }
    modes = [m for m, sel in kinds.items() if sel.any()] or [MODE_PAIR]  # no moves: empty tables
    if len(modes) != 1 and modes != [MODE_PAIR, MODE_IDENTITY]:
        msg = "a move set must hold moves of one kind (pair, a, a+ or identity) or pair + identity"
        raise ValueError(msg)
    parts = [_jump_entries(dst, src, nm, m, moves, kinds[m]) for m in modes]
    if len(parts) == 1:
        e_src, e_dsub, e_dloc, e_cls, e_lab, e_sgn = parts[0]
    else:  # back to source-determinant order (``_pair_order``), as one generation would give
        cat = [np.concatenate(x) for x in zip(*parts, strict=True)]
        by_src = np.argsort(cat[0], kind="stable")
        e_src, e_dsub, e_dloc, e_cls, e_lab, e_sgn = (x[by_src] for x in cat)
    s_sub = (np.searchsorted(src.sub_start, e_src, side="right") - 1).astype(np.int32)
    s_loc = (e_src - src.sub_start[s_sub]).astype(np.int32)
    order, t_dst, t_src, row_start, row_ptr = _group_by_pair(
        e_dsub, e_dloc, s_sub, s_loc, e_lab, dst.sub_dim
    )
    op = e_lab[order] | np.where(e_sgn[order] < 0, SIGN_BIT, 0)
    return _JumpTables(
        table_dst_sub=t_dst,
        table_src_sub=t_src,
        table_class=e_cls[order[row_ptr[row_start]]],
        row_start=row_start,
        row_ptr=row_ptr,
        src=s_loc[order],
        op=op.astype(np.uint16).view(np.int16),
    )


@dataclass(frozen=True)
class _SpeciesTables:
    """Same-species operator of one species as CSR tables per sub-block pair."""

    table_dst_sub: NDArray[np.int32]
    table_src_sub: NDArray[np.int32]
    row_start: NDArray[np.int64]
    row_ptr: NDArray[np.int64]
    col: NDArray[np.int32]
    val: NDArray[np.float64]


@dataclass(frozen=True)
class _SpeciesCounts:
    """Sizes of ``_species_tables`` without its entries: per table, entries and rows."""

    table_dst_sub: NDArray[np.int32]
    table_src_sub: NDArray[np.int32]
    nnz: NDArray[np.int64]
    rows: NDArray[np.int64]


#: dets, m-orbits, column buffer, diagonal, two-body CSR (ptr, creations, values), lookup
_SpeciesArgs = tuple[
    NDArray[np.uint64],
    int,
    int,
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.uint64],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int64],
]


def _species_args(
    sb: SpeciesBasis,
    space: ModelSpace,
    diag: NDArray[np.float64],
    tb: NDArray[np.int32],
    tb_v: NDArray[np.float64],
) -> _SpeciesArgs:
    """Return the arguments of ``species_entries`` and ``species_pair_counts`` to the lookup."""
    nm = space.n_morbits
    ptr, cc, vv = _two_body(tb, tb_v, nm)
    z = sb.n_particles
    buf = 1 + z * (z - 1) // 2 * int(np.diff(ptr).max(initial=0))
    return (
        sb.dets,
        nm,
        buf,
        np.ascontiguousarray(diag, dtype=np.float64),
        ptr,
        cc,
        vv,
        sb.sorted_dets,
        sb.det_sub,
        sb.det_local,
        sb.sub_start,
    )


#: Columns per chunk of ``species_pair_counts`` (a chunk's counts are one row of n_sub).
COUNT_CHUNK = 4096
#: Bound on one batch's dense chunk counts (``_species_counts``).
COUNT_BATCH_BYTES = 256 * 2**20


def _species_counts(
    sb: SpeciesBasis,
    space: ModelSpace,
    diag: NDArray[np.float64],
    tb: NDArray[np.int32],
    tb_v: NDArray[np.float64],
) -> _SpeciesCounts:
    """Count the tables of ``_species_tables`` without building them: no entry is stored.

    The columns go in batches whose dense counts (chunks x kept sub-blocks) stay under
    ``COUNT_BATCH_BYTES``; only the nonzero (source, destination) pairs are kept between
    batches, so memory follows the tables' number, not the square of the sub-blocks'.
    """
    dims = sb.sub_dim
    kept = np.flatnonzero(dims > 0)
    n_kept = len(kept)
    sub_index = np.full(sb.n_sub, -1, dtype=np.int64)
    sub_index[kept] = np.arange(n_kept)
    lo: list[int] = []
    hi: list[int] = []
    src: list[int] = []
    for k in kept:
        a, b = int(sb.sub_start[k]), int(sb.sub_start[k + 1])
        starts = list(range(a, b, COUNT_CHUNK))
        lo += starts
        hi += [*starts[1:], b]
        src += [int(sub_index[k])] * len(starts)
    args = _species_args(sb, space, diag, tb, tb_v)
    per_batch = max(1, COUNT_BATCH_BYTES // (8 * max(n_kept, 1)))
    keys: list[NDArray[np.int64]] = []
    vals: list[NDArray[np.int64]] = []
    for c0 in range(0, len(lo), per_batch):
        c1 = min(c0 + per_batch, len(lo))
        counts = species_pair_counts(
            *args,
            np.array(lo[c0:c1], np.int64),
            np.array(hi[c0:c1], np.int64),
            sub_index,
            n_kept,
        )
        ch, d = np.nonzero(counts)
        keys.append(d.astype(np.int64) * n_kept + np.array(src[c0:c1], np.int64)[ch])
        vals.append(counts[ch, d])
    key = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    val = np.concatenate(vals) if vals else np.zeros(0, np.int64)
    pair, inv = np.unique(key, return_inverse=True)  # (dst, src) ascending, as _group_by_pair
    nnz = np.bincount(inv.ravel(), weights=val, minlength=len(pair)).astype(np.int64)
    t_dst, t_src = kept[pair // max(n_kept, 1)], kept[pair % max(n_kept, 1)]
    return _SpeciesCounts(t_dst.astype(np.int32), t_src.astype(np.int32), nnz, dims[t_dst])


def _species_tables(
    sb: SpeciesBasis,
    space: ModelSpace,
    diag: NDArray[np.float64],
    tb: NDArray[np.int32],
    tb_v: NDArray[np.float64],
    keep: NDArray[np.bool_] | None = None,
) -> _SpeciesTables:
    """Single-particle energies ``diag`` plus like-particle two-body terms on one species.

    ``keep`` (per sub-block; None: all) keeps only the tables of those destination
    sub-blocks: a rank builds the rows its own blocks need, the others' never exist.
    """
    keep = np.ones(sb.n_sub, dtype=np.bool_) if keep is None else keep
    col_ptr, rows, vals = species_entries(*_species_args(sb, space, diag, tb, tb_v), keep)
    cols = np.repeat(np.arange(len(sb.dets), dtype=np.int64), np.diff(col_ptr))
    d_sub = (np.searchsorted(sb.sub_start, rows, side="right") - 1).astype(np.int32)
    s_sub = (np.searchsorted(sb.sub_start, cols, side="right") - 1).astype(np.int32)
    d_loc = (rows - sb.sub_start[d_sub]).astype(np.int32)
    s_loc = (cols - sb.sub_start[s_sub]).astype(np.int32)
    # species_entries merges each column, so no two entries share (row, column): no ties
    order, t_dst, t_src, row_start, row_ptr = _group_by_pair(
        d_sub, d_loc, s_sub, s_loc, None, sb.sub_dim
    )
    return _SpeciesTables(t_dst, t_src, row_start, row_ptr, s_loc[order], vals[order])


@dataclass(frozen=True)
class OperatorTables:
    """All tables of one operator from basis ``src`` to basis ``dst``, flattened for kernels."""

    dst: MBasis
    src: MBasis
    # tasks, CSR over destination blocks
    task_ptr: NDArray[np.int64]
    task_src_block: NDArray[np.int32]
    task_pjump: NDArray[np.int32]
    task_njump: NDArray[np.int32]
    task_coupling: NDArray[np.int32]
    task_kind: NDArray[np.int8]
    # jump tables of both species, proton tables first
    jump_table_start: NDArray[np.int64]
    jump_row_ptr: NDArray[np.int64]
    jump_src: NDArray[np.int32]
    jump_op: NDArray[np.int16]
    # coupling tables, dense row-major
    coup_start: NDArray[np.int64]
    coup_ncol: NDArray[np.int32]
    coup_data: NDArray[np.float64]
    # same-species tables, proton tables first
    ss_start: NDArray[np.int64]
    ss_row_ptr: NDArray[np.int64]
    ss_col: NDArray[np.int32]
    ss_val: NDArray[np.float64]

    @property
    def n_tasks(self) -> int:
        """Number of tasks."""
        return int(self.task_ptr[-1])

    def nbytes(self) -> dict[str, int]:
        """Bytes per table family."""
        fam = {
            "tasks": (
                "task_ptr",
                "task_src_block",
                "task_pjump",
                "task_njump",
                "task_coupling",
                "task_kind",
            ),
            "jumps": ("jump_table_start", "jump_row_ptr", "jump_src", "jump_op"),
            "couplings": ("coup_start", "coup_ncol", "coup_data"),
            "same_species": ("ss_start", "ss_row_ptr", "ss_col", "ss_val"),
        }
        return {k: sum(int(getattr(self, a).nbytes) for a in v) for k, v in fam.items()}


#: Arguments of ``assemble`` and ``count_assembled``: dst, src, proton and neutron jump tables,
#: class counts, couplings, proton and neutron same-species tables (or their counts).
_Parts = tuple[
    MBasis,
    MBasis,
    _JumpTables | None,
    _JumpTables | None,
    int,
    int,
    dict[tuple[int, int], NDArray[np.float64]],
    Any,
    Any,
]


def _by_dst(
    table_dst_sub: NDArray[np.int32], n_sub: int, offset: int = 0
) -> tuple[NDArray[np.int64], NDArray[np.int32]]:
    """CSR from destination sub-block to table ids (``offset`` added to the ids)."""
    order = np.argsort(table_dst_sub, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(table_dst_sub, minlength=n_sub))])
    return ptr, (order + offset).astype(np.int32)


_EMPTY_J = _JumpTables(
    np.zeros(0, np.int32),
    np.zeros(0, np.int32),
    np.zeros(0, np.int32),
    np.zeros(0, np.int64),
    np.zeros(1, np.int64),
    np.zeros(0, np.int32),
    np.zeros(0, np.int16),
)
_EMPTY_SS = _SpeciesTables(
    np.zeros(0, np.int32),
    np.zeros(0, np.int32),
    np.zeros(0, np.int64),
    np.zeros(1, np.int64),
    np.zeros(0, np.int32),
    np.zeros(0, np.float64),
)


def _flatten(
    dst: MBasis,
    src: MBasis,
    jp: _JumpTables | None,
    jn: _JumpTables | None,
    n_pclass: int,
    n_nclass: int,
    couplings: dict[tuple[int, int], NDArray[np.float64]],
    ssp: _SpeciesTables | _SpeciesCounts | None = None,
    ssn: _SpeciesTables | _SpeciesCounts | None = None,
) -> tuple[dict[str, NDArray[Any]], tuple[Any, ...]]:
    """Concatenate both species' tables and prepare the task kernels' arguments.

    Returns the ``OperatorTables`` species-table fields by name and the arguments of
    ``build_tasks`` (and the first ones of ``count_tasks``). Same-species counts
    (``_SpeciesCounts``) give the task arguments but no same-species fields.
    """
    if (-1, -1) in couplings:  # build_tasks makes no task for it: it would vanish silently
        msg = "a coupling cannot be the identity on both species; use same-species tables"
        raise ValueError(msg)
    jp = jp or _EMPTY_J
    jn = jn or _EMPTY_J
    ssp = ssp or _EMPTY_SS
    ssn = ssn or _EMPTY_SS
    counted = isinstance(ssp, _SpeciesCounts) or isinstance(ssn, _SpeciesCounts)
    n_jp = len(jp.table_dst_sub)
    n_ssp = len(ssp.table_dst_sub)
    # couplings
    lookup = np.full((n_pclass + 1, n_nclass + 1), -1, dtype=np.int32)
    coup_start = [0]
    coup_ncol: list[int] = []
    data: list[NDArray[np.float64]] = []
    for cid, ((pc, nc), V0) in enumerate(sorted(couplings.items())):
        lookup[pc if pc >= 0 else n_pclass, nc if nc >= 0 else n_nclass] = cid
        V = np.ascontiguousarray(V0, dtype=np.float64)
        coup_ncol.append(V.shape[1])
        data.append(V.ravel())
        coup_start.append(coup_start[-1] + V.size)
    # concatenated families: neutron row pointers and table starts shifted past the protons'
    arrays = {
        "jump_table_start": np.concatenate([jp.row_start, jn.row_start + len(jp.row_ptr) - 1]),
        "jump_row_ptr": np.concatenate([jp.row_ptr[:-1], jn.row_ptr + jp.row_ptr[-1]]),
        "jump_src": np.concatenate([jp.src, jn.src]),
        "jump_op": np.concatenate([jp.op, jn.op]),
        "coup_start": np.array(coup_start, np.int64),
        "coup_ncol": np.array(coup_ncol, np.int32),
        "coup_data": np.concatenate(data) if data else np.zeros(0),
    }
    if not counted:
        assert isinstance(ssp, _SpeciesTables)
        assert isinstance(ssn, _SpeciesTables)
        arrays |= {
            "ss_start": np.concatenate([ssp.row_start, ssn.row_start + len(ssp.row_ptr) - 1]),
            "ss_row_ptr": np.concatenate([ssp.row_ptr[:-1], ssn.row_ptr + ssp.row_ptr[-1]]),
            "ss_col": np.concatenate([ssp.col, ssn.col]),
            "ss_val": np.concatenate([ssp.val, ssn.val]),
        }
    P, N = dst.protons, dst.neutrons
    pj_ptr, pj_ids = _by_dst(jp.table_dst_sub, P.n_sub)
    nj_ptr, nj_ids = _by_dst(jn.table_dst_sub, N.n_sub, offset=n_jp)
    pss_ptr, pss_ids = _by_dst(ssp.table_dst_sub, P.n_sub)
    nss_ptr, nss_ids = _by_dst(ssn.table_dst_sub, N.n_sub, offset=n_ssp)
    nj_src = np.concatenate([np.zeros(n_jp, np.int32), jn.table_src_sub])  # indexed by global id
    nj_cls = np.concatenate([np.zeros(n_jp, np.int32), jn.table_class])
    nss_src = np.concatenate([np.zeros(n_ssp, np.int32), ssn.table_src_sub])
    max_opts = 1 + max(int(np.diff(pj_ptr).max(initial=0)), int(np.diff(nj_ptr).max(initial=0)))
    args = (
        dst.block_psub,
        dst.block_nsub,
        src.block_of,
        pj_ptr,
        pj_ids,
        jp.table_src_sub,
        jp.table_class,
        nj_ptr,
        nj_ids,
        nj_src,
        nj_cls,
        lookup,
        pss_ptr,
        pss_ids,
        ssp.table_src_sub,
        nss_ptr,
        nss_ids,
        nss_src,
        max_opts,
    )
    return arrays, args


def assemble(
    dst: MBasis,
    src: MBasis,
    jp: _JumpTables | None,
    jn: _JumpTables | None,
    n_pclass: int,
    n_nclass: int,
    couplings: dict[tuple[int, int], NDArray[np.float64]],
    ssp: _SpeciesTables | None = None,
    ssn: _SpeciesTables | None = None,
) -> OperatorTables:
    """Flatten species tables and build the task list.

    ``couplings`` maps (proton class, neutron class) to a dense ``V[q, r]``; class ``-1`` on
    either side means the identity on that species (a single label 0).
    """
    arrays, args = _flatten(dst, src, jp, jn, n_pclass, n_nclass, couplings, ssp, ssn)
    t_ptr, t_src, t_pj, t_nj, t_coup, t_kind = build_tasks(*args)
    return OperatorTables(
        dst=dst,
        src=src,
        task_ptr=t_ptr,
        task_src_block=t_src,
        task_pjump=t_pj,
        task_njump=t_nj,
        task_coupling=t_coup,
        task_kind=t_kind,
        **arrays,
    )


def _table_nnz(start: NDArray[np.int64], row_ptr: NDArray[np.int64]) -> NDArray[np.float64]:
    """Entries of each table of a flattened family (tables are contiguous row ranges)."""
    if len(start) == 0:
        return np.zeros(0)
    ends = np.append(start[1:], len(row_ptr) - 1)
    return np.asarray(row_ptr[ends] - row_ptr[start], dtype=np.float64)


def task_costs(t: OperatorTables) -> NDArray[np.float64]:
    """Multiply-adds of each task (per vector).

    A pn task costs ``nnz(proton jumps) * nnz(neutron jumps)`` (rows factorize), with a
    spectator dimension in place of an identity; a pp (nn) task costs ``nnz(table) * dn``
    (``* dp``). The vector is split by destination block, of about equal cost per worker or
    rank, by these costs (``distributed``, ``onthefly``).
    """
    dst = t.dst
    nb = dst.n_blocks
    task_block = np.repeat(np.arange(nb), np.diff(t.task_ptr))
    dp = dst.protons.sub_dim[dst.block_psub[task_block]].astype(np.float64)
    dn = dst.neutrons.sub_dim[dst.block_nsub[task_block]].astype(np.float64)
    n_jump = len(t.jump_table_start)
    jnnz = _table_nnz(t.jump_table_start, t.jump_row_ptr)
    n_ss = len(t.ss_start)
    snnz = _table_nnz(t.ss_start, t.ss_row_ptr)
    cost = np.zeros(t.n_tasks)
    kind = t.task_kind
    pn = kind == 0
    pj, nj = t.task_pjump, t.task_njump
    p_part = np.where(pj >= 0, jnnz[np.clip(pj, 0, max(n_jump - 1, 0))] if n_jump else 0.0, dp)
    n_part = np.where(nj >= 0, jnnz[np.clip(nj, 0, max(n_jump - 1, 0))] if n_jump else 0.0, dn)
    cost[pn] = (p_part * n_part)[pn]
    if n_ss:
        ss = snnz[np.clip(t.task_coupling, 0, n_ss - 1)]
        cost[kind == 1] = (ss * dn)[kind == 1]
        cost[kind == 2] = (ss * dp)[kind == 2]
    return cost


def block_costs(t: OperatorTables) -> NDArray[np.float64]:
    """Multiply-adds per destination block."""
    task_block = np.repeat(np.arange(t.dst.n_blocks), np.diff(t.task_ptr))
    return np.bincount(task_block, weights=task_costs(t), minlength=t.dst.n_blocks)


@dataclass(frozen=True)
class TableCounts:
    """Sizes of an operator's tables, without the task list (``count_assembled``).

    ``block_tasks`` and ``block_cost`` (multiply-adds, as ``block_costs``) are
    per destination block; the species tables are counted entry by entry.
    """

    dst: MBasis
    src: MBasis
    block_tasks: NDArray[np.int64]
    block_cost: NDArray[np.float64]
    n_jump_tables: int
    n_jump_rows: int  # length of the flattened row pointer
    n_jump_entries: int
    n_couplings: int
    n_coupling_values: int
    n_ss_tables: int
    n_ss_rows: int
    n_ss_entries: int
    # per same-species table (proton tables first): species (0 p, 1 n), destination
    # sub-block, rows and entries, for the share of the rows one rank builds (``own``)
    ss_species: NDArray[np.int8]
    ss_dst_sub: NDArray[np.int32]
    ss_rows: NDArray[np.int64]
    ss_nnz: NDArray[np.int64]

    @property
    def n_tasks(self) -> int:
        """Number of tasks."""
        return int(self.block_tasks.sum())

    @property
    def _coupling_bytes(self) -> int:
        """Bytes of the coupling tables (host and device alike)."""
        return 8 * (self.n_couplings + 1) + 4 * self.n_couplings + 8 * self.n_coupling_values

    @property
    def _ss_bytes(self) -> int:
        """Bytes of the same-species tables (host and device alike)."""
        return 8 * (self.n_ss_tables + self.n_ss_rows) + 12 * self.n_ss_entries

    def own_tables(self, blocks: NDArray[np.int64]) -> NDArray[np.bool_]:
        """Mark the same-species tables destination ``blocks`` read (``hamiltonian_tables``)."""
        dst = self.dst
        keep_p = np.zeros(dst.protons.n_sub, dtype=bool)
        keep_n = np.zeros(dst.neutrons.n_sub, dtype=bool)
        keep_p[dst.block_psub[blocks]] = True
        keep_n[dst.block_nsub[blocks]] = True
        p = self.ss_species == 0  # index each species' tables by its own sub-blocks only
        out = np.empty(len(self.ss_species), dtype=bool)
        out[p] = keep_p[self.ss_dst_sub[p]]
        out[~p] = keep_n[self.ss_dst_sub[~p]]
        return out

    def ss_bytes(self, blocks: NDArray[np.int64] | None = None) -> int:
        """Bytes of the same-species tables built for destination ``blocks`` (None: all)."""
        if blocks is None:
            return self._ss_bytes
        k = self.own_tables(np.asarray(blocks, dtype=np.int64))
        rows, nnz = int(self.ss_rows[k].sum()), int(self.ss_nnz[k].sum())
        return 8 * (int(k.sum()) + rows + 1) + 12 * nnz

    def nbytes(self) -> dict[str, int]:
        """Host bytes per table family, as ``OperatorTables.nbytes``."""
        nb = self.dst.n_blocks
        return {
            "tasks": 8 * (nb + 1) + 17 * self.n_tasks,
            "jumps": 8 * self.n_jump_tables + 8 * self.n_jump_rows + 6 * self.n_jump_entries,
            "couplings": self._coupling_bytes,
            "same_species": self._ss_bytes,
        }

    def device_bytes(
        self,
        blocks: NDArray[np.int64] | None = None,
        n_source_chunks: int = 0,
        own: bool = False,
    ) -> int:
        """Bytes ``CudaOperator`` uploads for destination ``blocks`` (default: all).

        ``n_source_chunks`` > 0 is a distributed operator whose task list is split by source
        owner (one task pointer per chunk). Mirrors ``CudaOperator.__init__``: per-block arrays
        of both bases, the owned tasks, jump entries packed into one u64, couplings,
        same-species tables and one work item (two int32) per 32 owned amplitudes. ``own``:
        the same-species tables are only those ``blocks`` read (a multi-GPU rank's build).
        """
        dst, src = self.dst, self.src
        nb, nbs = dst.n_blocks, src.n_blocks
        sel = np.arange(nb) if blocks is None else np.asarray(blocks, dtype=np.int64)
        sizes = np.diff(dst.block_offset)[sel]
        items = int(((sizes + 31) // 32).sum())
        tasks = int(self.block_tasks[sel].sum())
        task_bytes = 8 * (nb + 1) * max(n_source_chunks, 1) + 17 * tasks
        per_block = 8 * (nb + 1) + 8 * nb + 8 * (nbs + 1) + 4 * nbs
        sub = 8 * (dst.protons.n_sub + dst.neutrons.n_sub + src.neutrons.n_sub)
        jumps = 8 * (self.n_jump_tables + self.n_jump_rows + self.n_jump_entries)
        return (
            per_block
            + sub
            + task_bytes
            + jumps
            + self._coupling_bytes
            + self.ss_bytes(sel if own else None)
            + 8 * items
        )


def count_assembled(
    dst: MBasis,
    src: MBasis,
    jp: _JumpTables | None,
    jn: _JumpTables | None,
    n_pclass: int,
    n_nclass: int,
    couplings: dict[tuple[int, int], NDArray[np.float64]],
    ssp: _SpeciesTables | _SpeciesCounts | None = None,
    ssn: _SpeciesTables | _SpeciesCounts | None = None,
) -> TableCounts:
    """``assemble`` without the task list: task counts and costs per block, table sizes.

    The same-species parts may be counts (``_SpeciesCounts``): the sizes are the same.
    """
    a, args = _flatten(dst, src, jp, jn, n_pclass, n_nclass, couplings, ssp, ssn)
    sp, sn = _ss_sizes(ssp), _ss_sizes(ssn)
    ss_nnz = np.concatenate([sp[1], sn[1]])
    cost_args = (  # table sizes and sub-block dimensions, for the task costs
        _table_nnz(a["jump_table_start"], a["jump_row_ptr"]),
        ss_nnz.astype(np.float64),
        dst.protons.sub_dim,
        dst.neutrons.sub_dim,
    )
    kernel_args = (*args, *cost_args)
    counts, cost = count_tasks(*kernel_args)
    return TableCounts(
        dst=dst,
        src=src,
        block_tasks=counts,
        block_cost=cost,
        n_jump_tables=len(a["jump_table_start"]),
        n_jump_rows=len(a["jump_row_ptr"]),
        n_jump_entries=len(a["jump_src"]),
        n_couplings=len(a["coup_ncol"]),
        n_coupling_values=len(a["coup_data"]),
        n_ss_tables=len(ss_nnz),
        n_ss_rows=int(sp[2].sum() + sn[2].sum()) + 1,
        n_ss_entries=int(ss_nnz.sum()),
        ss_species=np.repeat(np.array([0, 1], np.int8), [len(sp[0]), len(sn[0])]),
        ss_dst_sub=np.concatenate([sp[0], sn[0]]).astype(np.int32),
        ss_rows=np.concatenate([sp[2], sn[2]]).astype(np.int64),
        ss_nnz=ss_nnz.astype(np.int64),
    )


def _ss_sizes(
    ss: _SpeciesTables | _SpeciesCounts | None,
) -> tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.int64]]:
    """Destination sub-block, entries and rows of each table of one species' part."""
    if ss is None:
        return np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0, np.int64)
    if isinstance(ss, _SpeciesCounts):
        return ss.table_dst_sub, ss.nnz, ss.rows
    rows = np.diff(np.append(ss.row_start, len(ss.row_ptr) - 1))
    return ss.table_dst_sub, _table_nnz(ss.row_start, ss.row_ptr).astype(np.int64), rows


def _move_index(m: _MoveSet | None) -> dict[tuple[int, int], tuple[int, int]]:
    """Map each move ``(c, a)`` of ``m`` to its (class, label); empty for no move set."""
    if m is None:
        return {}
    return {
        (int(c), int(a)): (int(k), int(q))
        for c, a, k, q in zip(m.c, m.a, m.cls, m.label, strict=True)
    }


def _class_size(m: _MoveSet | None, k: int) -> int:
    """Labels of class ``k`` of ``m``; the implicit identity (class -1) has one."""
    return 1 if m is None or k < 0 else m.class_size(k)


def _pn_couplings(
    mp: _MoveSet | None,
    mn: _MoveSet | None,
    p_pairs: NDArray[np.int32],
    n_pairs: NDArray[np.int32],
    values: NDArray[np.float64],
) -> dict[tuple[int, int], NDArray[np.float64]]:
    """Dense ``V[q, r]`` per (proton class, neutron class) of the terms ``v a+a(p) a+a(n)``.

    A move absent from its move set (or with no move set) is the implicit identity: class -1,
    label 0.
    """
    p_index, n_index = _move_index(mp), _move_index(mn)
    couplings: dict[tuple[int, int], NDArray[np.float64]] = {}
    for pm, nm, v in zip(p_pairs, n_pairs, values, strict=True):
        pk, q = p_index.get((int(pm[0]), int(pm[1])), (-1, 0))
        nk, r = n_index.get((int(nm[0]), int(nm[1])), (-1, 0))
        V = couplings.get((pk, nk))
        if V is None:
            V = couplings[(pk, nk)] = np.zeros((_class_size(mp, pk), _class_size(mn, nk)))
        V[q, r] += v
    return couplings


def hamiltonian_tables(
    basis: MBasis, inter: MSchemeInteraction, own: NDArray[np.int64] | None = None
) -> OperatorTables:
    """Tables of H on ``basis``: pn coupling tables, pp and nn same-species tables.

    ``own`` (destination blocks; None: all) builds the same-species tables only for the
    sub-blocks those blocks use: a multi-GPU rank's share, whose tasks read no other (the
    task list of the other blocks then misses their same-species tasks, so only ``own``'s
    tasks may be used, as ``distributed.restrict_tables`` keeps them).
    """
    return assemble(*_hamiltonian_parts(basis, inter, own=own))


def hamiltonian_counts(basis: MBasis, inter: MSchemeInteraction) -> TableCounts:
    """Sizes of ``hamiltonian_tables`` without building its task list or same-species tables.

    The same-species entries are counted, not stored (``_species_counts``): memory stays far
    below the tables' (the pn jump tables, a small part, are built).
    """
    return count_assembled(*_hamiltonian_parts(basis, inter, count=True))


def _hamiltonian_parts(
    basis: MBasis,
    inter: MSchemeInteraction,
    *,
    count: bool = False,
    own: NDArray[np.int64] | None = None,
) -> _Parts:
    """Species tables and couplings of H, the arguments of ``assemble``.

    With no valence particles of one species the pn part vanishes (each term annihilates a
    particle of both): no jump tables or couplings are built for it. ``count``: same-species
    counts in place of tables (``count_assembled`` only); ``own``: see ``hamiltonian_tables``.
    """
    space = basis.space
    P, N = basis.used_species
    ssp: _SpeciesTables | _SpeciesCounts
    ssn: _SpeciesTables | _SpeciesCounts
    if count:
        ssp = _species_counts(P, space, inter.spe_p, inter.pp, inter.pp_v)
        ssn = _species_counts(N, space, inter.spe_n, inter.nn, inter.nn_v)
    else:
        keep_p = keep_n = None
        if own is not None:
            keep_p = np.zeros(P.n_sub, dtype=np.bool_)
            keep_n = np.zeros(N.n_sub, dtype=np.bool_)
            keep_p[basis.block_psub[own]] = True
            keep_n[basis.block_nsub[own]] = True
        ssp = _species_tables(P, space, inter.spe_p, inter.pp, inter.pp_v, keep_p)
        ssn = _species_tables(N, space, inter.spe_n, inter.nn, inter.nn_v, keep_n)
    if P.n_particles == 0 or N.n_particles == 0:
        return (basis, basis, None, None, 0, 0, {}, ssp, ssn)
    pn = inter.pn.reshape(-1, 4)  # (cp, ap, cn, an)
    mp = make_moves(space, pn[:, [0, 1]])
    mn = make_moves(space, pn[:, [2, 3]])
    jp = jump_tables(P, P, space, mp)
    jn = jump_tables(N, N, space, mn)
    couplings = _pn_couplings(mp, mn, pn[:, [0, 1]], pn[:, [2, 3]], inter.pn_v)
    return (basis, basis, jp, jn, mp.n_class, mn.n_class, couplings, ssp, ssn)


def one_body_tables(
    dst: MBasis,
    src: MBasis,
    p_terms: list[tuple[int, int, float]],
    n_terms: list[tuple[int, int, float]],
) -> OperatorTables:
    """Tables of a particle-number-conserving one-body operator ``sum v a+_c a_a``.

    ``dst`` and ``src`` may differ in total M (as for J+), parity and truncation; where their
    species bases differ the untouched species gets an explicit identity table. Every
    m-orbit index must lie in ``[0, n_morbits)``.
    """
    nm = src.space.n_morbits
    if any(not (0 <= x < nm) for c, a, _ in (*p_terms, *n_terms) for x in (c, a)):
        msg = f"m-orbit indices must lie in [0, {nm})"
        raise ValueError(msg)
    return assemble(*_one_body_parts(dst, src, p_terms, n_terms))


def _same_species(a: SpeciesBasis, b: SpeciesBasis) -> bool:
    """Whether two species bases number the same sub-blocks (the same catalogue).

    A sub-block both hold then holds the same determinants in the same order in both, so the
    identity on that species maps each sub-block and local index to itself, whichever
    sub-blocks each basis keeps.
    """
    return a is b or (
        a.n_particles == b.n_particles
        and np.array_equal(a.sub_m2, b.sub_m2)
        and np.array_equal(a.sub_partition, b.sub_partition)
    )


def _one_body_parts(
    dst: MBasis,
    src: MBasis,
    p_terms: list[tuple[int, int, float]],
    n_terms: list[tuple[int, int, float]],
) -> _Parts:
    """Species tables and couplings of a one-body operator, the arguments of ``assemble``.

    A species the terms of the other one do not touch is the identity: implicit (class -1)
    when its destination and source species bases are the same, else an explicit identity
    move ``(NONE, NONE)`` in its move set, whose jump tables map each determinant to itself
    across the two bases (truncations of different parity prune species bases differently).
    """
    space = src.space
    ident = (NONE, NONE)
    p_moves = [(c, a) for c, a, _ in p_terms]
    n_moves = [(c, a) for c, a, _ in n_terms]
    # every term as a (proton move, neutron move) product, the other species' identity
    p_pairs = np.array(p_moves + [ident] * len(n_terms), dtype=np.int32).reshape(-1, 2)
    n_pairs = np.array([ident] * len(p_terms) + n_moves, dtype=np.int32).reshape(-1, 2)
    values = np.array([v for *_, v in (*p_terms, *n_terms)], dtype=np.float64)
    if n_terms and not _same_species(dst.protons, src.protons):
        p_moves.append(ident)
    if p_terms and not _same_species(dst.neutrons, src.neutrons):
        n_moves.append(ident)
    mp = make_moves(space, np.array(p_moves)) if p_moves else None
    mn = make_moves(space, np.array(n_moves)) if n_moves else None
    (dP, dN), (sP, sN) = dst.used_species, src.used_species
    jp = jump_tables(dP, sP, space, mp) if mp else None
    jn = jump_tables(dN, sN, space, mn) if mn else None
    couplings = _pn_couplings(mp, mn, p_pairs, n_pairs, values)
    return (
        dst,
        src,
        jp,
        jn,
        mp.n_class if mp else 0,
        mn.n_class if mn else 0,
        couplings,
        None,
        None,
    )


def jplus_tables(basis: MBasis) -> OperatorTables:
    """Tables of J+ from ``basis`` (2M) to the basis with 2M + 2 (``tables.dst``)."""
    return assemble(*_jplus_parts(basis))


def jplus_counts(basis: MBasis) -> TableCounts:
    """Sizes of ``jplus_tables`` without building its task list."""
    return count_assembled(*_jplus_parts(basis))


def _jplus_parts(basis: MBasis) -> _Parts:
    """J+ from ``basis`` (2M) to the basis with 2M + 2: the arguments of ``assemble``."""
    space = basis.space
    up = build_mbasis(
        space,
        basis.protons,
        basis.neutrons,
        basis.m2 + 2,
        parity=basis.parity,
        truncation=basis.truncation,
    )
    terms = [
        (k + 1, k, jplus_coefficient(int(space.morb_j2[k]), int(space.morb_m2[k])))
        for k in range(space.n_morbits - 1)
        if space.morb_orbit[k] == space.morb_orbit[k + 1]
    ]
    return _one_body_parts(up, basis, terms, terms)


#: Kinds of particle-number-changing operator (``transfer_tables``).
CREATE_P, ANNIHILATE_P, CREATE_N, ANNIHILATE_N, CX_PN, CX_NP = range(6)
#: Change of (Z, N) of each kind.
TRANSFER_DELTA = {
    CREATE_P: (1, 0),
    ANNIHILATE_P: (-1, 0),
    CREATE_N: (0, 1),
    ANNIHILATE_N: (0, -1),
    CX_PN: (1, -1),
    CX_NP: (-1, 1),
}


def transfer_tables(
    dst: MBasis,
    src: MBasis,
    kind: int,
    c: ArrayLike,
    a: ArrayLike,
    v: ArrayLike,
) -> OperatorTables:
    """Tables of ``sum_t v_t O_t`` for operators that change particle numbers.

    * ``CREATE_P`` / ``CREATE_N``: ``O = a+_c`` (``a`` unused); ``ANNIHILATE_*``: ``O = a_a``.
    * ``CX_PN``: ``O = a+_(p,c) a_(n,a)``; ``CX_NP``: ``O = a+_(n,c) a_(p,a)``.

    States are ``a+_(protons) a+_(neutrons) |0>``, so a neutron operator passes the proton
    string: ``(-1)^Z`` with Z the proton number it meets. The species an operator does not
    touch gets an identity table, since A and A +- 1 bases with truncations prune their
    species bases differently. Every task couples a proton and a neutron jump table.
    """
    dz, dn = TRANSFER_DELTA[kind]
    got = (
        dst.protons.n_particles - src.protons.n_particles,
        dst.neutrons.n_particles - src.neutrons.n_particles,
    )
    if got != (dz, dn):
        msg = f"operator kind {kind} changes (Z, N) by {(dz, dn)}; the bases differ by {got}"
        raise ValueError(msg)
    c_ = np.asarray(c, dtype=np.int32).ravel()
    a_ = np.asarray(a, dtype=np.int32).ravel()
    v_ = np.asarray(v, dtype=np.float64).ravel()
    if not len(c_) == len(a_) == len(v_):
        msg = f"c, a and v must have one entry per term (got {len(c_)}, {len(a_)}, {len(v_)})"
        raise ValueError(msg)
    if len(v_) == 0:  # the zero operator: no tasks
        return assemble(dst, src, None, None, 0, 0, {})
    nm = src.space.n_morbits
    used = {
        CREATE_P: (c_,),
        CREATE_N: (c_,),
        ANNIHILATE_P: (a_,),
        ANNIHILATE_N: (a_,),
        CX_PN: (c_, a_),
        CX_NP: (c_, a_),
    }[kind]
    if any(int(x.min()) < 0 or int(x.max()) >= nm for x in used):
        msg = f"m-orbit indices must lie in [0, {nm})"
        raise ValueError(msg)
    none = np.full(len(v_), NONE, dtype=np.int32)
    z = src.protons.n_particles
    # per term: (proton move, neutron move) and the sign from passing the proton string
    p_moves, n_moves, sign = {
        CREATE_P: ((c_, none), (none, none), 1),
        ANNIHILATE_P: ((none, a_), (none, none), 1),
        CREATE_N: ((none, none), (c_, none), (-1) ** z),
        ANNIHILATE_N: ((none, none), (none, a_), (-1) ** z),
        CX_PN: ((c_, none), (none, a_), (-1) ** z),  # a_n passes Z protons, then a+_p
        CX_NP: ((none, a_), (c_, none), (-1) ** (z - 1)),  # a_p first, then a+_n passes Z - 1
    }[kind]
    space = src.space
    p_pairs = np.stack(p_moves, axis=1)
    n_pairs = np.stack(n_moves, axis=1)
    mp, mn = make_moves(space, p_pairs), make_moves(space, n_pairs)
    (dP, dN), (sP, sN) = dst.used_species, src.used_species
    jp = jump_tables(dP, sP, space, mp)
    jn = jump_tables(dN, sN, space, mn)
    couplings = _pn_couplings(mp, mn, p_pairs, n_pairs, sign * v_)
    return assemble(dst, src, jp, jn, mp.n_class, mn.n_class, couplings)


def expand_to_csr(t: OperatorTables) -> sp.csr_matrix:
    """Return the stored matrix of the tables (small solves, and tests against the oracle)."""
    dst, src = t.dst, t.src
    args = (
        dst.n_blocks,
        dst.block_offset,
        dst.block_psub,
        dst.block_nsub,
        src.block_offset,
        src.block_nsub,
        dst.protons.sub_dim,
        dst.neutrons.sub_dim,
        src.neutrons.sub_dim,
        t.task_ptr,
        t.task_src_block,
        t.task_pjump,
        t.task_njump,
        t.task_coupling,
        t.task_kind,
        t.jump_table_start,
        t.jump_row_ptr,
        t.jump_src,
        t.jump_op,
        t.coup_start,
        t.coup_ncol,
        t.coup_data,
        t.ss_start,
        t.ss_row_ptr,
        t.ss_col,
        t.ss_val,
    )
    e64 = np.zeros(0, np.int64)
    n = expand_tasks(*args, True, e64, e64, np.zeros(0))
    rows = np.empty(n, np.int64)
    cols = np.empty(n, np.int64)
    vals = np.empty(n, np.float64)
    expand_tasks(*args, False, rows, cols, vals)
    mat = sp.coo_matrix((vals, (rows, cols)), shape=(dst.dim, src.dim)).tocsr()
    mat.sum_duplicates()
    mat.eliminate_zeros()
    return mat
