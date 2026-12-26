"""Numba kernels that build operator tables from bitstrings, and expand them back into entries.

Entries are produced in a deterministic order (source sub-block, source determinant, then the
order of the move or term lists), and sorted into tables on the Python side.

The bit primitives on uint64 Slater determinants keep all arithmetic in ``np.uint64``: mixing
signed and unsigned integers in Numba promotes to float64, which would silently corrupt
determinants.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

MERGE_TOL = 1e-14

ONE = np.uint64(1)
M1 = np.uint64(0x5555555555555555)
M2 = np.uint64(0x3333333333333333)
M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
H01 = np.uint64(0x0101010101010101)


@njit(cache=True, inline="always")
def popcount(x: np.uint64) -> np.int64:
    """Count the set bits of a uint64."""
    x = x - ((x >> ONE) & M1)
    x = (x & M2) + ((x >> np.uint64(2)) & M2)
    x = (x + (x >> np.uint64(4))) & M4
    return np.int64((x * H01) >> np.uint64(56))


@njit(cache=True, inline="always")
def annihilate(s: np.uint64, k: int) -> tuple[np.uint64, int]:
    """Apply a_k to determinant ``s``; return (new determinant, sign), sign 0 if it vanishes."""
    b = ONE << np.uint64(k)
    if (s & b) == np.uint64(0):
        return s, 0
    sign = -1 if popcount(s & (b - ONE)) & 1 else 1
    return s ^ b, sign


@njit(cache=True, inline="always")
def create(s: np.uint64, k: int) -> tuple[np.uint64, int]:
    """Apply a+_k to determinant ``s``; return (new determinant, sign), sign 0 if it vanishes."""
    b = ONE << np.uint64(k)
    if (s & b) != np.uint64(0):
        return s, 0
    sign = -1 if popcount(s & (b - ONE)) & 1 else 1
    return s | b, sign


@njit(cache=True, inline="always")
def find_det(
    s: np.uint64,
    sorted_dets: NDArray[np.uint64],
    det_sub: NDArray[np.int32],
    det_local: NDArray[np.int32],
) -> tuple[int, int]:
    """Locate determinant ``s``; return (sub-block id, local index) or (-1, -1)."""
    i = np.searchsorted(sorted_dets, s)
    if i < sorted_dets.shape[0] and sorted_dets[i] == s:
        return det_sub[i], det_local[i]
    return -1, -1


@njit(cache=True)
def _occupied(s: np.uint64, nm: int, occ: NDArray[np.int64]) -> int:
    z = 0
    for b in range(nm):
        if (s >> np.uint64(b)) & ONE:
            occ[z] = b
            z += 1
    return z


#: What one move of a jump table does to a determinant (``jump_entries``).
MODE_PAIR, MODE_ANNIHILATE, MODE_CREATE, MODE_IDENTITY = 0, 1, 2, 3


@njit(cache=True, inline="always")
def _det_moves(
    i: int,
    s: np.uint64,
    nm: int,
    mode: int,
    move_ptr: NDArray[np.int64],
    move_c: NDArray[np.int32],
    move_class: NDArray[np.int32],
    move_label: NDArray[np.int32],
    dst_sorted: NDArray[np.uint64],
    dst_sub: NDArray[np.int32],
    dst_local: NDArray[np.int32],
    occ: NDArray[np.int64],
    fill: bool,
    w: int,
    e_src: NDArray[np.int64],
    e_dsub: NDArray[np.int32],
    e_dloc: NDArray[np.int32],
    e_cls: NDArray[np.int32],
    e_lab: NDArray[np.int32],
    e_sgn: NDArray[np.int8],
) -> int:
    """Count the entries of source determinant ``i`` and, with ``fill``, write them from ``w``.

    Pair and annihilation moves are grouped by annihilated m-orbit (``move_ptr``); creation and
    identity moves annihilate nothing and run over the whole move list.
    """
    count = 0
    n_first = 1 if mode >= MODE_CREATE else _occupied(s, nm, occ)
    for k in range(n_first):
        if mode >= MODE_CREATE:
            s1, g1, t0, t1 = s, 1, 0, move_c.shape[0]
        else:
            a = occ[k]
            s1, g1 = annihilate(s, a)
            t0, t1 = move_ptr[a], move_ptr[a + 1]
        for t in range(t0, t1):
            if mode == MODE_PAIR or mode == MODE_CREATE:  # noqa: PLR1714, SIM109 (Numba)
                s2, g2 = create(s1, move_c[t])
            else:
                s2, g2 = s1, 1
            if g2 != 0:
                sub, loc = find_det(s2, dst_sorted, dst_sub, dst_local)
                if sub >= 0:
                    if fill:
                        e_src[w + count] = i
                        e_dsub[w + count] = sub
                        e_dloc[w + count] = loc
                        e_cls[w + count] = move_class[t]
                        e_lab[w + count] = move_label[t]
                        e_sgn[w + count] = g1 * g2
                    count += 1
    return count


@njit(cache=True, parallel=True)
def jump_entries(
    src_dets: NDArray[np.uint64],
    nm: int,
    mode: int,
    move_ptr: NDArray[np.int64],
    move_c: NDArray[np.int32],
    move_class: NDArray[np.int32],
    move_label: NDArray[np.int32],
    dst_sorted: NDArray[np.uint64],
    dst_sub: NDArray[np.int32],
    dst_local: NDArray[np.int32],
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int8],
]:
    """All single moves applied to every source determinant.

    ``mode``: ``a+_c a_a`` (``MODE_PAIR``), ``a_a``, ``a+_c`` or the identity; the last three
    connect species bases of different particle number or truncation. Returns, per entry,
    the source determinant index, destination sub-block and local index, class, label and sign.
    """
    n = src_dets.shape[0]
    counts = np.zeros(n + 1, dtype=np.int64)
    # first pass counts only: the outputs are empty placeholders, never written
    e_src = np.empty(0, dtype=np.int64)
    e_dsub = np.empty(0, dtype=np.int32)
    e_dloc = np.empty(0, dtype=np.int32)
    e_cls = np.empty(0, dtype=np.int32)
    e_lab = np.empty(0, dtype=np.int32)
    e_sgn = np.empty(0, dtype=np.int8)
    for i in prange(n):
        occ = np.empty(nm, dtype=np.int64)
        counts[i + 1] = _det_moves(
            i, src_dets[i], nm, mode, move_ptr, move_c, move_class, move_label, dst_sorted,
            dst_sub, dst_local, occ, False, 0, e_src, e_dsub, e_dloc, e_cls, e_lab, e_sgn,
        )  # fmt: skip
    ptr = np.cumsum(counts)
    total = ptr[-1]
    e_src = np.empty(total, dtype=np.int64)
    e_dsub = np.empty(total, dtype=np.int32)
    e_dloc = np.empty(total, dtype=np.int32)
    e_cls = np.empty(total, dtype=np.int32)
    e_lab = np.empty(total, dtype=np.int32)
    e_sgn = np.empty(total, dtype=np.int8)
    for i in prange(n):
        occ = np.empty(nm, dtype=np.int64)
        _det_moves(
            i, src_dets[i], nm, mode, move_ptr, move_c, move_class, move_label, dst_sorted,
            dst_sub, dst_local, occ, True, ptr[i], e_src, e_dsub, e_dloc, e_cls, e_lab, e_sgn,
        )  # fmt: skip
    return e_src, e_dsub, e_dloc, e_cls, e_lab, e_sgn


@njit(cache=True)
def _merge_column(k: int, idx: NDArray[np.int64], val: NDArray[np.float64]) -> int:
    """Sort entries by index, sum duplicates and drop zeros; return the new count."""
    if k == 0:
        return 0
    order = np.argsort(idx[:k], kind="mergesort")
    ti = idx[:k][order]
    tv = val[:k][order]
    m = 0
    cur = ti[0]
    acc = 0.0
    for q in range(k):
        if ti[q] != cur:
            if abs(acc) > MERGE_TOL:
                idx[m] = cur
                val[m] = acc
                m += 1
            cur = ti[q]
            acc = 0.0
        acc += tv[q]
    if abs(acc) > MERGE_TOL:
        idx[m] = cur
        val[m] = acc
        m += 1
    return m


@njit(cache=True)
def _species_column(
    c: int,
    s: np.uint64,
    nm: int,
    diag: NDArray[np.float64],
    tb_ptr: NDArray[np.int64],
    tb_c: NDArray[np.int32],
    tb_v: NDArray[np.float64],
    dst_sorted: NDArray[np.uint64],
    dst_sub: NDArray[np.int32],
    dst_local: NDArray[np.int32],
    sub_start: NDArray[np.int64],
    occ: NDArray[np.int64],
    out_idx: NDArray[np.int64],
    out_val: NDArray[np.float64],
) -> int:
    """Column ``c`` (determinant ``s``) of the single-species operator: diagonal, then two-body."""
    z = _occupied(s, nm, occ)
    e = 0.0
    for i in range(z):
        e += diag[occ[i]]
    out_idx[0] = c
    out_val[0] = e
    k = 1
    for i in range(z):
        a1 = occ[i]
        s1, g1 = annihilate(s, a1)
        for j in range(i + 1, z):
            a2 = occ[j]
            key = a1 * nm + a2
            if tb_ptr[key] == tb_ptr[key + 1]:
                continue
            s2, g2 = annihilate(s1, a2)
            for t in range(tb_ptr[key], tb_ptr[key + 1]):
                s3, g3 = create(s2, tb_c[t, 1])
                if g3 == 0:
                    continue
                s4, g4 = create(s3, tb_c[t, 0])
                if g4 == 0:
                    continue
                sub, loc = find_det(s4, dst_sorted, dst_sub, dst_local)
                if sub >= 0:
                    out_idx[k] = sub_start[sub] + loc
                    out_val[k] = g1 * g2 * g3 * g4 * tb_v[t]
                    k += 1
    return _merge_column(k, out_idx, out_val)


@njit(cache=True, inline="always")
def _keep_rows(
    m: int,
    out_idx: NDArray[np.int64],
    out_val: NDArray[np.float64],
    sub_start: NDArray[np.int64],
    keep: NDArray[np.bool_],
) -> int:
    """Compact a column's ``m`` entries to the rows whose sub-block ``keep`` marks."""
    k = 0
    for e in range(m):
        if keep[np.searchsorted(sub_start, out_idx[e], side="right") - 1]:
            out_idx[k] = out_idx[e]
            out_val[k] = out_val[e]
            k += 1
    return k


@njit(cache=True, parallel=True)
def species_entries(
    dets: NDArray[np.uint64],
    nm: int,
    buf: int,
    diag: NDArray[np.float64],
    tb_ptr: NDArray[np.int64],
    tb_c: NDArray[np.int32],
    tb_v: NDArray[np.float64],
    sorted_dets: NDArray[np.uint64],
    det_sub: NDArray[np.int32],
    det_local: NDArray[np.int32],
    sub_start: NDArray[np.int64],
    keep: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Single-species operator on one species basis, as CSC ``(col_ptr, row, value)``.

    Rows and columns are global determinant indices of the species (sub-block order). Only
    rows in the sub-blocks ``keep`` marks are kept (every column is), so a rank that needs
    the rows of a few destination sub-blocks stores and sorts only those.
    """
    n = dets.shape[0]
    counts = np.zeros(n + 1, dtype=np.int64)
    for c in prange(n):
        occ = np.empty(nm, dtype=np.int64)
        bi = np.empty(buf, dtype=np.int64)
        bv = np.empty(buf, dtype=np.float64)
        m = _species_column(
            c,
            dets[c],
            nm,
            diag,
            tb_ptr,
            tb_c,
            tb_v,
            sorted_dets,
            det_sub,
            det_local,
            sub_start,
            occ,
            bi,
            bv,
        )
        counts[c + 1] = _keep_rows(m, bi, bv, sub_start, keep)
    ptr = np.cumsum(counts)
    rows = np.empty(ptr[-1], dtype=np.int64)
    vals = np.empty(ptr[-1], dtype=np.float64)
    for c in prange(n):
        occ = np.empty(nm, dtype=np.int64)
        bi = np.empty(buf, dtype=np.int64)
        bv = np.empty(buf, dtype=np.float64)
        m = _species_column(
            c,
            dets[c],
            nm,
            diag,
            tb_ptr,
            tb_c,
            tb_v,
            sorted_dets,
            det_sub,
            det_local,
            sub_start,
            occ,
            bi,
            bv,
        )
        m = _keep_rows(m, bi, bv, sub_start, keep)
        rows[ptr[c] : ptr[c] + m] = bi[:m]
        vals[ptr[c] : ptr[c] + m] = bv[:m]
    return ptr, rows, vals


@njit(cache=True, parallel=True)
def species_pair_counts(
    dets: NDArray[np.uint64],
    nm: int,
    buf: int,
    diag: NDArray[np.float64],
    tb_ptr: NDArray[np.int64],
    tb_c: NDArray[np.int32],
    tb_v: NDArray[np.float64],
    sorted_dets: NDArray[np.uint64],
    det_sub: NDArray[np.int32],
    det_local: NDArray[np.int32],
    sub_start: NDArray[np.int64],
    chunk_lo: NDArray[np.int64],
    chunk_hi: NDArray[np.int64],
    sub_index: NDArray[np.int64],
    n_kept: int,
) -> NDArray[np.int64]:
    """Entries of ``species_entries`` by destination sub-block, per chunk of columns.

    ``counts[k, sub_index[d]]``: entries in rows of sub-block ``d`` of the columns
    ``chunk_lo[k]:chunk_hi[k]`` (each chunk inside one source sub-block); ``sub_index``
    numbers the ``n_kept`` sub-blocks that hold determinants. Nothing is stored but the
    counts, so the sizes of the same-species tables cost no memory to find.
    """
    n_chunks = chunk_lo.shape[0]
    counts = np.zeros((n_chunks, n_kept), dtype=np.int64)
    for k in prange(n_chunks):
        occ = np.empty(nm, dtype=np.int64)
        bi = np.empty(buf, dtype=np.int64)
        bv = np.empty(buf, dtype=np.float64)
        for c in range(chunk_lo[k], chunk_hi[k]):
            m = _species_column(
                c,
                dets[c],
                nm,
                diag,
                tb_ptr,
                tb_c,
                tb_v,
                sorted_dets,
                det_sub,
                det_local,
                sub_start,
                occ,
                bi,
                bv,
            )
            for e in range(m):
                d = np.searchsorted(sub_start, bi[e], side="right") - 1
                counts[k, sub_index[d]] += 1
    return counts


@njit(cache=True)
def expand_tasks(
    n_dst_blocks: int,
    dst_block_offset: NDArray[np.int64],
    dst_block_psub: NDArray[np.int32],
    dst_block_nsub: NDArray[np.int32],
    src_block_offset: NDArray[np.int64],
    src_block_nsub: NDArray[np.int32],
    dst_p_dim: NDArray[np.int64],
    dst_n_dim: NDArray[np.int64],
    src_n_dim: NDArray[np.int64],
    task_ptr: NDArray[np.int64],
    task_src_block: NDArray[np.int32],
    task_pjump: NDArray[np.int32],
    task_njump: NDArray[np.int32],
    task_coupling: NDArray[np.int32],
    task_kind: NDArray[np.int8],
    jump_table_start: NDArray[np.int64],
    jump_row_ptr: NDArray[np.int64],
    jump_src: NDArray[np.int32],
    jump_op: NDArray[np.int16],
    coup_start: NDArray[np.int64],
    coup_ncol: NDArray[np.int32],
    coup_data: NDArray[np.float64],
    ss_start: NDArray[np.int64],
    ss_row_ptr: NDArray[np.int64],
    ss_col: NDArray[np.int32],
    ss_val: NDArray[np.float64],
    count_only: bool,
    out_row: NDArray[np.int64],
    out_col: NDArray[np.int64],
    out_val: NDArray[np.float64],
) -> int:
    """Expand every task into COO entries (row, col, value); deliberately simple loops.

    Jump table ``t`` has its destination rows at ``jump_row_ptr[jump_table_start[t] + r]``
    (``r`` = destination local index), and its entries index ``jump_src``/``jump_op``.
    Same-species table ``u`` has rows at ``ss_row_ptr[ss_start[u] + r]``.
    """
    k = 0
    for B in range(n_dst_blocks):
        off_d = dst_block_offset[B]
        dpd = dst_p_dim[dst_block_psub[B]]
        dnd = dst_n_dim[dst_block_nsub[B]]
        for t in range(task_ptr[B], task_ptr[B + 1]):
            S = task_src_block[t]
            off_s = src_block_offset[S]
            dns = src_n_dim[src_block_nsub[S]]
            kind = task_kind[t]
            if kind != 0:  # 1 = pp, 2 = nn
                u = task_coupling[t]
                rows = dpd if kind == 1 else dnd
                for r in range(rows):
                    base = ss_start[u] + r
                    for e in range(ss_row_ptr[base], ss_row_ptr[base + 1]):
                        c = ss_col[e]
                        v = ss_val[e]
                        if kind == 1:  # pp: rows are proton indices, neutrons spectators
                            for j in range(dnd):
                                if not count_only:
                                    out_row[k] = off_d + r * dnd + j
                                    out_col[k] = off_s + c * dns + j
                                    out_val[k] = v
                                k += 1
                        else:  # nn
                            for i in range(dpd):
                                if not count_only:
                                    out_row[k] = off_d + i * dnd + r
                                    out_col[k] = off_s + i * dns + c
                                    out_val[k] = v
                                k += 1
                continue
            # kind 0: proton jump x neutron jump x coupling (either jump may be identity)
            pj = task_pjump[t]
            nj = task_njump[t]
            cs = coup_start[task_coupling[t]]
            ncol = coup_ncol[task_coupling[t]]
            for ip in range(dpd):
                if pj >= 0:
                    pbase = jump_table_start[pj] + ip
                    p_lo, p_hi = jump_row_ptr[pbase], jump_row_ptr[pbase + 1]
                else:
                    p_lo, p_hi = 0, 1
                for pe in range(p_lo, p_hi):
                    if pj >= 0:
                        i_src = jump_src[pe]
                        q = int(jump_op[pe]) & 0x7FFF
                        sp = -1.0 if (int(jump_op[pe]) & 0x8000) else 1.0
                    else:
                        i_src = ip
                        q = 0
                        sp = 1.0
                    for jn in range(dnd):
                        if nj >= 0:
                            nbase = jump_table_start[nj] + jn
                            n_lo, n_hi = jump_row_ptr[nbase], jump_row_ptr[nbase + 1]
                        else:
                            n_lo, n_hi = 0, 1
                        for ne in range(n_lo, n_hi):
                            if nj >= 0:
                                j_src = jump_src[ne]
                                r_ = int(jump_op[ne]) & 0x7FFF
                                sn = -1.0 if (int(jump_op[ne]) & 0x8000) else 1.0
                            else:
                                j_src = jn
                                r_ = 0
                                sn = 1.0
                            v = sp * sn * coup_data[cs + q * ncol + r_]
                            if v == 0.0:  # dense couplings hold many zeros: no entry for them
                                continue
                            if not count_only:
                                out_row[k] = off_d + ip * dnd + jn
                                out_col[k] = off_s + i_src * dns + j_src
                                out_val[k] = v
                            k += 1
    return k


@njit(cache=True)
def order_ties(
    order: NDArray[np.int64],
    key: NDArray[np.int64],
    src_local: NDArray[np.int32],
    extra: NDArray[np.int32],
) -> None:
    """Sort, in place, each run of ``order`` with equal ``key`` and ``src_local`` by ``extra``.

    The runs are a source determinant's moves to one destination determinant: a few at most.
    """
    n = order.shape[0]
    i = 0
    while i < n:
        j = i + 1
        while (
            j < n and key[order[j]] == key[order[i]] and src_local[order[j]] == src_local[order[i]]
        ):
            j += 1
        for a in range(i + 1, j):  # insertion sort of the run by extra
            v = order[a]
            b = a - 1
            while b >= i and extra[order[b]] > extra[v]:
                order[b + 1] = order[b]
                b -= 1
            order[b + 1] = v
        i = j


@njit(cache=True)
def _options(
    sub: int,
    ptr: NDArray[np.int64],
    ids: NDArray[np.int32],
    table_src_sub: NDArray[np.int32],
    table_class: NDArray[np.int32],
    identity_class: int,
    use_identity: bool,
    out_table: NDArray[np.int32],
    out_src: NDArray[np.int32],
    out_class: NDArray[np.int32],
) -> int:
    """Jump options of one species for destination sub-block ``sub`` (identity last)."""
    k = 0
    for e in range(ptr[sub], ptr[sub + 1]):
        t = ids[e]
        out_table[k] = t
        out_src[k] = table_src_sub[t]
        out_class[k] = table_class[t]
        k += 1
    if use_identity:
        out_table[k] = -1
        out_src[k] = sub
        out_class[k] = identity_class
        k += 1
    return k


@njit(cache=True)
def _block_tasks(
    B: int,
    dst_block_psub: NDArray[np.int32],
    dst_block_nsub: NDArray[np.int32],
    src_block_of: NDArray[np.int32],
    pj_ptr: NDArray[np.int64],
    pj_ids: NDArray[np.int32],
    pj_src: NDArray[np.int32],
    pj_class: NDArray[np.int32],
    nj_ptr: NDArray[np.int64],
    nj_ids: NDArray[np.int32],
    nj_src: NDArray[np.int32],
    nj_class: NDArray[np.int32],
    coup_lookup: NDArray[np.int32],
    pss_ptr: NDArray[np.int64],
    pss_ids: NDArray[np.int32],
    pss_src: NDArray[np.int32],
    nss_ptr: NDArray[np.int64],
    nss_ids: NDArray[np.int32],
    nss_src: NDArray[np.int32],
    use_id_p: bool,
    use_id_n: bool,
    max_opts: int,
    write: bool,
    k: int,
    t_src: NDArray[np.int32],
    t_pj: NDArray[np.int32],
    t_nj: NDArray[np.int32],
    t_coup: NDArray[np.int32],
    t_kind: NDArray[np.int8],
) -> int:
    """Tasks of destination block ``B``: pp, then nn, then pn, written from ``k`` if ``write``.

    Returns the number of tasks.
    """
    n_pc = coup_lookup.shape[0] - 1
    n_nc = coup_lookup.shape[1] - 1
    p_tab = np.empty(max_opts, dtype=np.int32)
    p_src = np.empty(max_opts, dtype=np.int32)
    p_cls = np.empty(max_opts, dtype=np.int32)
    n_tab = np.empty(max_opts, dtype=np.int32)
    n_src = np.empty(max_opts, dtype=np.int32)
    n_cls = np.empty(max_opts, dtype=np.int32)
    k0 = k
    ps = dst_block_psub[B]
    ns = dst_block_nsub[B]
    for e in range(pss_ptr[ps], pss_ptr[ps + 1]):
        S = src_block_of[pss_src[pss_ids[e]], ns]
        if S >= 0:
            if write:
                t_src[k] = S
                t_pj[k] = -1
                t_nj[k] = -1
                t_coup[k] = pss_ids[e]
                t_kind[k] = 1
            k += 1
    for e in range(nss_ptr[ns], nss_ptr[ns + 1]):
        S = src_block_of[ps, nss_src[nss_ids[e]]]
        if S >= 0:
            if write:
                t_src[k] = S
                t_pj[k] = -1
                t_nj[k] = -1
                t_coup[k] = nss_ids[e]
                t_kind[k] = 2
            k += 1
    npo = _options(ps, pj_ptr, pj_ids, pj_src, pj_class, n_pc, use_id_p, p_tab, p_src, p_cls)
    nno = _options(ns, nj_ptr, nj_ids, nj_src, nj_class, n_nc, use_id_n, n_tab, n_src, n_cls)
    for a in range(npo):
        for b in range(nno):
            if p_tab[a] < 0 and n_tab[b] < 0:
                continue
            cid = coup_lookup[p_cls[a], n_cls[b]]
            if cid < 0:
                continue
            S = src_block_of[p_src[a], n_src[b]]
            if S < 0:
                continue
            if write:
                t_src[k] = S
                t_pj[k] = p_tab[a]
                t_nj[k] = n_tab[b]
                t_coup[k] = cid
                t_kind[k] = 0
            k += 1
    return k - k0


@njit(cache=True)
def _identity_used(coup_lookup: NDArray[np.int32]) -> tuple[bool, bool]:
    """Whether some coupling takes the identity on the protons, on the neutrons."""
    n_pc = coup_lookup.shape[0] - 1
    n_nc = coup_lookup.shape[1] - 1
    use_id_p = False
    use_id_n = False
    for c in range(n_nc):
        if coup_lookup[n_pc, c] >= 0:
            use_id_p = True
    for c in range(n_pc):
        if coup_lookup[c, n_nc] >= 0:
            use_id_n = True
    return use_id_p, use_id_n


@njit(cache=True, parallel=True)
def build_tasks(
    dst_block_psub: NDArray[np.int32],
    dst_block_nsub: NDArray[np.int32],
    src_block_of: NDArray[np.int32],
    pj_ptr: NDArray[np.int64],
    pj_ids: NDArray[np.int32],
    pj_src: NDArray[np.int32],
    pj_class: NDArray[np.int32],
    nj_ptr: NDArray[np.int64],
    nj_ids: NDArray[np.int32],
    nj_src: NDArray[np.int32],
    nj_class: NDArray[np.int32],
    coup_lookup: NDArray[np.int32],
    pss_ptr: NDArray[np.int64],
    pss_ids: NDArray[np.int32],
    pss_src: NDArray[np.int32],
    nss_ptr: NDArray[np.int64],
    nss_ids: NDArray[np.int32],
    nss_src: NDArray[np.int32],
    max_opts: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int8],
]:
    """Task list over destination blocks: pp, then nn, then pn tasks, in table order.

    ``coup_lookup[pc, nc]`` is the coupling-table id of proton class ``pc`` with neutron class
    ``nc`` (-1 if none); the last row and column stand for the identity on that species.
    Blocks are counted in parallel, then filled in parallel at their prefix-sum offsets, so
    the result is the same as a serial build. Returns ``task_ptr`` and the task arrays.
    """
    use_id_p, use_id_n = _identity_used(coup_lookup)
    nb = dst_block_psub.shape[0]
    d32 = np.zeros(0, np.int32)  # the counting pass writes nothing
    d8 = np.zeros(0, np.int8)
    counts = np.zeros(nb + 1, np.int64)
    for B in prange(nb):
        counts[B + 1] = _block_tasks(
            B, dst_block_psub, dst_block_nsub, src_block_of, pj_ptr, pj_ids, pj_src, pj_class,
            nj_ptr, nj_ids, nj_src, nj_class, coup_lookup, pss_ptr, pss_ids, pss_src, nss_ptr,
            nss_ids, nss_src, use_id_p, use_id_n, max_opts, False, 0, d32, d32, d32, d32, d8,
        )  # fmt: skip
    t_ptr = np.cumsum(counts)
    n = t_ptr[nb]
    t_src = np.empty(n, np.int32)
    t_pj = np.empty(n, np.int32)
    t_nj = np.empty(n, np.int32)
    t_coup = np.empty(n, np.int32)
    t_kind = np.empty(n, np.int8)
    for B in prange(nb):
        _block_tasks(
            B, dst_block_psub, dst_block_nsub, src_block_of, pj_ptr, pj_ids, pj_src, pj_class,
            nj_ptr, nj_ids, nj_src, nj_class, coup_lookup, pss_ptr, pss_ids, pss_src, nss_ptr,
            nss_ids, nss_src, use_id_p, use_id_n, max_opts, True, t_ptr[B], t_src, t_pj, t_nj,
            t_coup, t_kind,
        )  # fmt: skip
    return t_ptr, t_src, t_pj, t_nj, t_coup, t_kind


@njit(cache=True, parallel=True)
def count_tasks(
    dst_block_psub: NDArray[np.int32],
    dst_block_nsub: NDArray[np.int32],
    src_block_of: NDArray[np.int32],
    pj_ptr: NDArray[np.int64],
    pj_ids: NDArray[np.int32],
    pj_src: NDArray[np.int32],
    pj_class: NDArray[np.int32],
    nj_ptr: NDArray[np.int64],
    nj_ids: NDArray[np.int32],
    nj_src: NDArray[np.int32],
    nj_class: NDArray[np.int32],
    coup_lookup: NDArray[np.int32],
    pss_ptr: NDArray[np.int64],
    pss_ids: NDArray[np.int32],
    pss_src: NDArray[np.int32],
    nss_ptr: NDArray[np.int64],
    nss_ids: NDArray[np.int32],
    nss_src: NDArray[np.int32],
    max_opts: int,
    jump_nnz: NDArray[np.float64],
    ss_nnz: NDArray[np.float64],
    p_sub_dim: NDArray[np.int64],
    n_sub_dim: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Tasks and multiply-adds per destination block, without the global task arrays.

    The same per-block pass as ``build_tasks`` (each block's tasks go to a scratch buffer
    sized by a bound and dropped), with the cost of ``operator_tables.task_costs``: a pn task costs
    ``nnz(proton jumps) * nnz(neutron jumps)``, a spectator dimension standing in for an
    identity; a pp (nn) task ``nnz(table) * dn`` (``* dp``).
    """
    use_id_p, use_id_n = _identity_used(coup_lookup)
    nb = dst_block_psub.shape[0]
    counts = np.zeros(nb, np.int64)
    cost = np.zeros(nb, np.float64)
    for B in prange(nb):
        ps = dst_block_psub[B]
        ns = dst_block_nsub[B]
        # at most one task per pp and nn table, and per pair of proton and neutron options
        n_ss = pss_ptr[ps + 1] - pss_ptr[ps] + nss_ptr[ns + 1] - nss_ptr[ns]
        n_popt = pj_ptr[ps + 1] - pj_ptr[ps] + (1 if use_id_p else 0)
        n_nopt = nj_ptr[ns + 1] - nj_ptr[ns] + (1 if use_id_n else 0)
        bound = n_ss + n_popt * n_nopt
        t_src = np.empty(bound, np.int32)
        t_pj = np.empty(bound, np.int32)
        t_nj = np.empty(bound, np.int32)
        t_coup = np.empty(bound, np.int32)
        t_kind = np.empty(bound, np.int8)
        n = _block_tasks(
            B, dst_block_psub, dst_block_nsub, src_block_of, pj_ptr, pj_ids, pj_src, pj_class,
            nj_ptr, nj_ids, nj_src, nj_class, coup_lookup, pss_ptr, pss_ids, pss_src, nss_ptr,
            nss_ids, nss_src, use_id_p, use_id_n, max_opts, True, 0, t_src, t_pj, t_nj,
            t_coup, t_kind,
        )  # fmt: skip
        counts[B] = n
        dp = float(p_sub_dim[ps])
        dn = float(n_sub_dim[ns])
        acc = 0.0
        for i in range(n):
            if t_kind[i] == 0:
                pp = jump_nnz[t_pj[i]] if t_pj[i] >= 0 else dp
                nn = jump_nnz[t_nj[i]] if t_nj[i] >= 0 else dn
                acc += pp * nn
            elif t_kind[i] == 1:
                acc += ss_nnz[t_coup[i]] * dn
            else:
                acc += ss_nnz[t_coup[i]] * dp
        cost[B] = acc
    return counts, cost
