"""Numba kernels that build a stored sparse operator column by column from bitstrings.

This is the stage-1 oracle: each source basis state is acted on by every operator term whose
annihilators it contains, with no factorization. It must stay obviously correct.

Terms arrive indexed by their annihilated m-orbits (CSR over the annihilator key):

* one-body ``v a+_c a_a``: key ``a``; entries ``c``.
* like-particle two-body ``v a+_c1 a+_c2 a_a2 a_a1`` (``a1 < a2``): key ``a1 * nm + a2``;
  entries ``(c1, c2)``.
* proton-neutron ``v a+_cp a_ap a+_cn a_an``: key ``ap * nm + an``; entries ``(cp, cn)``.

So per state only occupied annihilators are visited. Neutron operators always come in pairs, so
moving them past the proton creation string gives no sign.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from cosmo_gpu.operator_tables_kernels import ONE, annihilate, create

from .reference_transfer_kernels import _emit, _index, _merge, _state


@njit(cache=True)
def _column(
    col: int,
    nm: int,
    src: tuple,  # type: ignore[type-arg]
    dst: tuple,  # type: ignore[type-arg]
    lookup: tuple,  # type: ignore[type-arg]
    diag_p: NDArray[np.float64],
    diag_n: NDArray[np.float64],
    ob_p: tuple,  # type: ignore[type-arg]
    ob_n: tuple,  # type: ignore[type-arg]
    tb_p: tuple,  # type: ignore[type-arg]
    tb_n: tuple,  # type: ignore[type-arg]
    tb_pn: tuple,  # type: ignore[type-arg]
    out_idx: NDArray[np.int64],
    out_val: NDArray[np.float64],
) -> int:
    offset, psub, nsub, p_start, n_start, p_dets, n_dets = src
    p, n = _state(col, offset, psub, nsub, p_start, n_start, p_dets, n_dets)
    k = 0

    occ_p = np.empty(nm, dtype=np.int64)
    occ_n = np.empty(nm, dtype=np.int64)
    zp = 0
    zn = 0
    for b in range(nm):
        if (p >> np.uint64(b)) & ONE:
            occ_p[zp] = b
            zp += 1
        if (n >> np.uint64(b)) & ONE:
            occ_n[zn] = b
            zn += 1

    if diag_p.shape[0] > 0:
        e = 0.0
        for i in range(zp):
            e += diag_p[occ_p[i]]
        for i in range(zn):
            e += diag_n[occ_n[i]]
        k = _emit(_index(p, n, lookup, dst), e, k, out_idx, out_val)

    # one-body, protons then neutrons
    ptr, cc, vv = ob_p
    for i in range(zp):
        a = occ_p[i]
        s1, g1 = annihilate(p, a)
        for t in range(ptr[a], ptr[a + 1]):
            s2, g2 = create(s1, cc[t])
            if g2 != 0:
                k = _emit(_index(s2, n, lookup, dst), g1 * g2 * vv[t], k, out_idx, out_val)
    ptr, cc, vv = ob_n
    for i in range(zn):
        a = occ_n[i]
        s1, g1 = annihilate(n, a)
        for t in range(ptr[a], ptr[a + 1]):
            s2, g2 = create(s1, cc[t])
            if g2 != 0:
                k = _emit(_index(p, s2, lookup, dst), g1 * g2 * vv[t], k, out_idx, out_val)

    # two-body, protons
    ptr, cc, vv = tb_p
    for i in range(zp):
        a1 = occ_p[i]
        s1, g1 = annihilate(p, a1)
        for j in range(i + 1, zp):
            a2 = occ_p[j]
            key = a1 * nm + a2
            if ptr[key] == ptr[key + 1]:
                continue
            s2, g2 = annihilate(s1, a2)
            for t in range(ptr[key], ptr[key + 1]):
                s3, g3 = create(s2, cc[t, 1])
                if g3 == 0:
                    continue
                s4, g4 = create(s3, cc[t, 0])
                if g4 == 0:
                    continue
                val = g1 * g2 * g3 * g4 * vv[t]
                k = _emit(_index(s4, n, lookup, dst), val, k, out_idx, out_val)

    # two-body, neutrons
    ptr, cc, vv = tb_n
    for i in range(zn):
        a1 = occ_n[i]
        s1, g1 = annihilate(n, a1)
        for j in range(i + 1, zn):
            a2 = occ_n[j]
            key = a1 * nm + a2
            if ptr[key] == ptr[key + 1]:
                continue
            s2, g2 = annihilate(s1, a2)
            for t in range(ptr[key], ptr[key + 1]):
                s3, g3 = create(s2, cc[t, 1])
                if g3 == 0:
                    continue
                s4, g4 = create(s3, cc[t, 0])
                if g4 == 0:
                    continue
                val = g1 * g2 * g3 * g4 * vv[t]
                k = _emit(_index(p, s4, lookup, dst), val, k, out_idx, out_val)

    # two-body, proton-neutron
    ptr, cc, vv = tb_pn
    for i in range(zp):
        ap = occ_p[i]
        sp1, g1 = annihilate(p, ap)
        for j in range(zn):
            an = occ_n[j]
            key = ap * nm + an
            if ptr[key] == ptr[key + 1]:
                continue
            sn1, g3 = annihilate(n, an)
            for t in range(ptr[key], ptr[key + 1]):
                sp2, g2 = create(sp1, cc[t, 0])
                if g2 == 0:
                    continue
                sn2, g4 = create(sn1, cc[t, 1])
                if g4 == 0:
                    continue
                val = g1 * g2 * g3 * g4 * vv[t]
                k = _emit(_index(sp2, sn2, lookup, dst), val, k, out_idx, out_val)

    return _merge(k, out_idx, out_val)


@njit(cache=True, parallel=True)
def build_csc(
    n_cols: int,
    nm: int,
    buf: int,
    n_chunks: int,
    src: tuple,  # type: ignore[type-arg]
    dst: tuple,  # type: ignore[type-arg]
    lookup: tuple,  # type: ignore[type-arg]
    diag_p: NDArray[np.float64],
    diag_n: NDArray[np.float64],
    ob_p: tuple,  # type: ignore[type-arg]
    ob_n: tuple,  # type: ignore[type-arg]
    tb_p: tuple,  # type: ignore[type-arg]
    tb_n: tuple,  # type: ignore[type-arg]
    tb_pn: tuple,  # type: ignore[type-arg]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Return CSC arrays ``(indptr, indices, data)``, one column per source state.

    Columns are processed in ``n_chunks`` parallel chunks with one scratch buffer of ``buf``
    entries per chunk (an upper bound on the entries of one column before merging).
    """
    counts = np.zeros(n_cols + 1, dtype=np.int64)
    step = (n_cols + n_chunks - 1) // n_chunks
    for ch in prange(n_chunks):
        bi = np.empty(buf, dtype=np.int64)
        bv = np.empty(buf, dtype=np.float64)
        for c in range(ch * step, min(n_cols, (ch + 1) * step)):
            counts[c + 1] = _column(
                c, nm, src, dst, lookup, diag_p, diag_n, ob_p, ob_n, tb_p, tb_n, tb_pn, bi, bv
            )
    indptr = np.cumsum(counts)
    indices = np.empty(indptr[-1], dtype=np.int64)
    data = np.empty(indptr[-1], dtype=np.float64)
    for ch in prange(n_chunks):
        bi = np.empty(buf, dtype=np.int64)
        bv = np.empty(buf, dtype=np.float64)
        for c in range(ch * step, min(n_cols, (ch + 1) * step)):
            m = _column(
                c, nm, src, dst, lookup, diag_p, diag_n, ob_p, ob_n, tb_p, tb_n, tb_pn, bi, bv
            )
            indices[indptr[c] : indptr[c] + m] = bi[:m]
            data[indptr[c] : indptr[c] + m] = bv[:m]
    return indptr, indices, data
