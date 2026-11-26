"""Numba bit-manipulation primitives on uint64 Slater determinants.

All arithmetic stays in ``np.uint64``: mixing signed and unsigned integers in Numba promotes to
float64, which would silently corrupt determinants.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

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
