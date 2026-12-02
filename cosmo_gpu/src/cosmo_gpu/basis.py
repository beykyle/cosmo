"""M-scheme basis: per-species sub-blocks and proton x neutron blocks.

A *sub-block* of one species is the set of its Slater determinants with a given partition
(occupation of each spherical orbit) and total 2M. Its determinants are stored contiguously and
sorted, so a determinant is addressed as (sub-block id, local index).

A *block* pairs a proton sub-block with a neutron sub-block whose 2M values add to the target and
whose parity product equals the target parity. Its amplitudes form a dense row-major
``(d_p, d_n)`` matrix, and the global index of amplitude ``(ip, in)`` of block ``B`` is
``block_offset[B] + ip * d_n + in``. Truncation removes whole blocks only.

A species basis numbers every sub-block of its species (its *catalogue*: each partition with
each 2M it reaches) but may hold the determinants of only some of them: ``build_basis`` keeps
those its blocks use, and a sub-block left out has ``sub_dim`` 0 and keeps its number, so
block lists and tables index sub-blocks the same way whatever was kept. ``build_mbasis`` adds
the sub-blocks a block list needs and a species basis lacks (as J+ does at 2M + 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache, cached_property
from itertools import accumulate, combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.truncation import Truncation, orbit_quanta


@dataclass(frozen=True)
class SpeciesBasis:
    """Determinants of one species, grouped into (partition, 2M) sub-blocks.

    The sub-block arrays (``sub_m2``, ``sub_parity``, ``sub_partition``) cover every sub-block
    of the species; ``dets`` and the lookup hold only the sub-blocks kept (``sub_dim`` > 0).
    """

    n_particles: int
    dets: NDArray[np.uint64]
    sub_start: NDArray[np.int64]
    sub_m2: NDArray[np.int32]
    sub_parity: NDArray[np.int8]
    sub_partition: NDArray[np.int16]
    sorted_dets: NDArray[np.uint64]
    det_sub: NDArray[np.int32]
    det_local: NDArray[np.int32]

    @property
    def n_sub(self) -> int:
        """Number of sub-blocks."""
        return int(self.sub_m2.shape[0])

    @property
    def sub_dim(self) -> NDArray[np.int64]:
        """Dimension of each sub-block (0 for a sub-block not kept)."""
        return np.diff(self.sub_start)

    @property
    def complete(self) -> bool:
        """Whether every sub-block of the species is kept."""
        return bool(np.all(self.sub_start[1:] > self.sub_start[:-1]))

    def restricted(self, used: NDArray[np.bool_]) -> SpeciesBasis:
        """Return the basis holding only the sub-blocks ``used`` marks (itself if none drops).

        Sub-block numbers, and the determinants and local indices within each sub-block kept,
        are unchanged; nothing is enumerated again.
        """
        dims = self.sub_dim
        if not np.any(~used & (dims > 0)):
            return self
        keep_dims = np.where(used, dims, 0)
        look = used[self.det_sub]
        return replace(
            self,
            dets=self.dets[np.repeat(used, dims)],
            sub_start=np.concatenate([[0], np.cumsum(keep_dims)]).astype(np.int64),
            sorted_dets=self.sorted_dets[look],
            det_sub=self.det_sub[look],
            det_local=self.det_local[look],
        )


def _assemble(
    space: ModelSpace,
    n_particles: int,
    dets: NDArray[np.uint64],
    m2: NDArray[np.int32],
    part_id: NDArray[np.int64],
    partitions: NDArray[np.int16],
) -> SpeciesBasis:
    """Sort determinants into (2M, partition) sub-blocks and build the lookup arrays."""
    order = np.lexsort((dets, part_id, m2))
    dets_o, m2_o, pid_o = dets[order], m2[order], part_id[order]
    change = np.ones(len(order), dtype=bool)
    change[1:] = (m2_o[1:] != m2_o[:-1]) | (pid_o[1:] != pid_o[:-1])
    starts = np.flatnonzero(change)
    sub_start = np.append(starts, len(order)).astype(np.int64)
    sub_partition = partitions[pid_o[starts]]
    odd = sub_partition[:, space.orbit_parity < 0].sum(axis=1) % 2
    det_sub = np.repeat(np.arange(len(starts), dtype=np.int32), np.diff(sub_start))
    det_local = (np.arange(len(order)) - sub_start[det_sub]).astype(np.int32)
    lookup = np.argsort(dets_o)
    return SpeciesBasis(
        n_particles=n_particles,
        dets=dets_o,
        sub_start=sub_start,
        sub_m2=m2_o[starts].astype(np.int32),
        sub_parity=np.where(odd == 1, -1, 1).astype(np.int8),
        sub_partition=sub_partition,
        sorted_dets=dets_o[lookup],
        det_sub=det_sub[lookup],
        det_local=det_local[lookup],
    )


def species_partitions(
    space: ModelSpace, n_particles: int, max_quanta: int | None = None
) -> list[tuple[int, ...]]:
    """All occupations of the orbits with ``n_particles`` in total and quanta <= ``max_quanta``."""
    q = [int(x) for x in orbit_quanta(space)]
    deg = [o.degeneracy for o in space.orbits]
    norb = space.n_orbits
    # room[i]: particles that orbits i.. can still hold; least[i][k]: least quanta for k there
    room = [sum(deg[i:]) for i in range(norb + 1)]
    out: list[tuple[int, ...]] = []
    cap: float = math.inf if max_quanta is None else max_quanta
    least = []
    for i in range(norb + 1):
        levels = sorted(q[j] for j in range(i, norb) for _ in range(deg[j]))
        least.append(list(accumulate(levels[:n_particles], initial=0)))

    def rec(i: int, left: int, used_q: int, occ: list[int]) -> None:
        if i == norb:
            if left == 0:
                out.append(tuple(occ))
            return
        for k in range(max(0, left - room[i + 1]), min(deg[i], left) + 1):
            qk = used_q + k * q[i]
            if qk + least[i + 1][left - k] > cap:
                continue
            occ.append(k)
            rec(i + 1, left - k, qk, occ)
            occ.pop()

    rec(0, n_particles, 0, [])  # k ascending at every orbit: lexicographic, the sub-block order
    return out


@cache
def _orbit_patterns(
    offset: int, degeneracy: int, j2: int, k: int
) -> tuple[NDArray[np.uint64], NDArray[np.int32]]:
    """Bit patterns and 2M of all ways to put ``k`` particles in one orbit's m-substates."""
    m2 = list(range(-j2, j2 + 1, 2))
    bits, ms = [], []
    for c in combinations(range(degeneracy), k):
        bits.append(sum(1 << (offset + i) for i in c))
        ms.append(sum(m2[i] for i in c))
    return np.array(bits, dtype=np.uint64), np.array(ms, dtype=np.int32)


@cache
def _orbit_m2_counts(degeneracy: int, j2: int, k: int) -> tuple[int, NDArray[np.int64]]:
    """2M distribution of ``k`` particles in one orbit: (lowest 2M, counts at 2M = lowest + i)."""
    _, m = _orbit_patterns(0, degeneracy, j2, k)
    lo = int(m.min())
    return lo, np.bincount(m - lo).astype(np.int64)


def _catalogue(
    space: ModelSpace, parts: NDArray[np.int16]
) -> tuple[NDArray[np.int64], NDArray[np.int32], NDArray[np.int64]]:
    """Every sub-block of the partitions ``parts``: (partition id, 2M, dimension).

    Sub-blocks come in the species basis's order, by 2M and then partition. Dimensions are
    counted from each orbit's 2M distribution, without enumerating determinants.
    """
    pid_c, m2_c, dim_c = [], [], []
    for pid, occ in enumerate(parts.tolist()):
        lo, dist = 0, np.ones(1, dtype=np.int64)
        for i, k in enumerate(occ):
            if k:
                o = space.orbits[i]
                lo_k, d_k = _orbit_m2_counts(o.degeneracy, o.j2, k)
                lo, dist = lo + lo_k, np.convolve(dist, d_k)
        at = np.flatnonzero(dist)
        pid_c.append(np.full(at.size, pid, dtype=np.int64))
        m2_c.append((at + lo).astype(np.int32))
        dim_c.append(dist[at])
    pids = np.concatenate(pid_c)
    m2s = np.concatenate(m2_c)
    order = np.lexsort((pids, m2s))
    return pids[order], m2s[order], np.concatenate(dim_c)[order]


def _generate(
    space: ModelSpace,
    n_particles: int,
    parts: NDArray[np.int16],
    sub_pid: NDArray[np.int64],
    sub_m2: NDArray[np.int32],
    keep: NDArray[np.bool_],
) -> SpeciesBasis:
    """Species basis over the catalogue ``(sub_pid, sub_m2)`` holding the sub-blocks ``keep``.

    Only partitions with a kept sub-block are enumerated, one at a time, and only the
    determinants of kept sub-blocks are stored. Within a sub-block determinants are sorted, so
    a sub-block holds the same determinants in the same order whatever else is kept.
    """
    n_sub = len(sub_pid)
    offsets = np.concatenate([[0], np.cumsum([o.degeneracy for o in space.orbits])])
    span = int(np.abs(sub_m2).max(initial=0))
    by_pid = np.argsort(sub_pid, kind="stable")
    pid_ptr = np.concatenate([[0], np.cumsum(np.bincount(sub_pid, minlength=len(parts)))])
    det_chunks: list[NDArray[np.uint64]] = [np.zeros(0, dtype=np.uint64)]
    sub_chunks: list[NDArray[np.int32]] = [np.zeros(0, dtype=np.int32)]
    for pid in np.unique(sub_pid[keep]).tolist():
        subs = by_pid[pid_ptr[pid] : pid_ptr[pid + 1]]
        subs = subs[keep[subs]]
        sub_of = np.full(2 * span + 1, -1, dtype=np.int32)  # 2M + span -> kept sub-block
        sub_of[sub_m2[subs] + span] = subs
        bits = np.zeros(1, dtype=np.uint64)
        m2 = np.zeros(1, dtype=np.int32)
        for i, k in enumerate(parts[pid].tolist()):
            if k == 0:
                continue
            o = space.orbits[i]
            b, m = _orbit_patterns(int(offsets[i]), o.degeneracy, o.j2, k)
            bits = (bits[:, None] | b[None, :]).ravel()
            m2 = (m2[:, None] + m[None, :]).ravel()
        sid = sub_of[m2 + span]
        hit = sid >= 0
        det_chunks.append(bits[hit])
        sub_chunks.append(sid[hit])
    dets = np.concatenate(det_chunks)
    sid = np.concatenate(sub_chunks)
    del det_chunks, sub_chunks
    order = np.lexsort((dets, sid))
    dets_o, det_sub = dets[order], sid[order]
    del dets, sid, order
    sub_start = np.concatenate([[0], np.cumsum(np.bincount(det_sub, minlength=n_sub))])
    det_local = (np.arange(len(dets_o)) - sub_start[det_sub]).astype(np.int32)
    lookup = np.argsort(dets_o)
    sub_partition = parts[sub_pid]
    odd = sub_partition[:, space.orbit_parity < 0].sum(axis=1) % 2
    return SpeciesBasis(
        n_particles=n_particles,
        dets=dets_o,
        sub_start=sub_start.astype(np.int64),
        sub_m2=sub_m2.astype(np.int32),
        sub_parity=np.where(odd == 1, -1, 1).astype(np.int8),
        sub_partition=sub_partition,
        sorted_dets=dets_o[lookup],
        det_sub=det_sub[lookup],
        det_local=det_local[lookup],
    )


def build_species_basis(
    space: ModelSpace,
    n_particles: int,
    max_quanta: int | None = None,
    *,
    complete: bool = True,
) -> SpeciesBasis:
    """Build one species' basis partition by partition, never enumerating the full space.

    Only partitions with total quanta <= ``max_quanta`` are generated, so an Nħω-truncated
    psdpf basis costs time proportional to what is kept. With ``complete=False`` the basis
    lists every sub-block but holds no determinant: ``build_mbasis`` adds those its blocks
    use (``build_basis``).
    """
    nm = space.n_morbits
    if not 0 <= n_particles <= nm:
        msg = f"{n_particles} particles do not fit in {nm} m-orbits"
        raise ValueError(msg)
    parts = species_partitions(space, n_particles, max_quanta)
    if not parts:
        msg = f"no partition of {n_particles} particles within {max_quanta} quanta"
        raise ValueError(msg)
    partitions = np.array(parts, dtype=np.int16).reshape(len(parts), space.n_orbits)
    sub_pid, sub_m2, _ = _catalogue(space, partitions)
    keep = np.full(len(sub_pid), complete, dtype=bool)
    return _generate(space, n_particles, partitions, sub_pid, sub_m2, keep)


def with_sub_blocks(space: ModelSpace, sb: SpeciesBasis, need: NDArray[np.bool_]) -> SpeciesBasis:
    """``sb`` if it holds every sub-block ``need`` marks, else a species basis holding those.

    The new basis holds exactly the sub-blocks ``need`` marks, numbered as in ``sb`` (the
    catalogue is the same), each with the same determinants in the same order.
    """
    if not np.any(need & (sb.sub_dim == 0)):
        return sb
    parts, inverse = np.unique(sb.sub_partition, axis=0, return_inverse=True)
    return _generate(
        space, sb.n_particles, parts, inverse.reshape(-1).astype(np.int64), sb.sub_m2, need
    )


def full_species(space: ModelSpace, sb: SpeciesBasis) -> SpeciesBasis:
    """``sb`` with every sub-block of its species (``sb`` itself if it has them all)."""
    return with_sub_blocks(space, sb, np.ones(sb.n_sub, dtype=bool))


@dataclass(frozen=True)
class MBasis:
    """The many-body M-scheme basis: a list of (proton sub-block, neutron sub-block) blocks."""

    space: ModelSpace
    protons: SpeciesBasis
    neutrons: SpeciesBasis
    m2: int
    parity: int
    block_psub: NDArray[np.int32]  # built sorted by (psub, nsub); a multi-GPU run permutes them
    block_nsub: NDArray[np.int32]
    block_offset: NDArray[np.int64]
    truncation: Truncation | None = None

    @property
    def dim(self) -> int:
        """Total dimension D."""
        return int(self.block_offset[-1])

    @property
    def n_blocks(self) -> int:
        """Number of blocks."""
        return int(self.block_psub.shape[0])

    @cached_property
    def _block_keys(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Keys ``psub * n_sub_n + nsub`` of the blocks, sorted, and the block of each."""
        keys = self.block_psub.astype(np.int64) * self.neutrons.n_sub + self.block_nsub
        order = np.argsort(keys, kind="stable")
        return keys[order], order

    def block_id(self, psub: int, nsub: int) -> int:
        """Return the block of (proton sub-block, neutron sub-block), or -1 if absent."""
        keys, order = self._block_keys
        key = int(psub) * self.neutrons.n_sub + int(nsub)
        i = int(np.searchsorted(keys, key))
        return int(order[i]) if i < self.n_blocks and keys[i] == key else -1

    def permuted(self, order: NDArray[np.int64]) -> MBasis:
        """Return this basis with its blocks in ``order`` (new block ``i`` is old ``order[i]``).

        A ``block_of`` table already built moves to the new basis, renumbered in place, rather
        than being rebuilt beside the old one (1.3 GB per rank for 28Si spsdpf 1-3hw); this
        basis rebuilds its own on next use.
        """
        order = np.asarray(order)
        if order.dtype.kind not in "iu" or not np.array_equal(
            np.sort(order), np.arange(self.n_blocks)
        ):
            msg = f"order must be a permutation of the {self.n_blocks} blocks"
            raise ValueError(msg)
        sizes = np.diff(self.block_offset)[order]
        new = replace(
            self,
            block_psub=self.block_psub[order],
            block_nsub=self.block_nsub[order],
            block_offset=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        )
        table = self.__dict__.pop("block_of", None)
        if table is not None:
            inv = np.empty(len(order), dtype=np.int32)
            inv[order] = np.arange(len(order), dtype=np.int32)
            hit = table >= 0
            table[hit] = inv[table[hit]]
            new.__dict__["block_of"] = table
        if "used_species" in self.__dict__:  # the same sub-blocks in any block order
            new.__dict__["used_species"] = self.__dict__["used_species"]
        return new

    @cached_property
    def used_species(self) -> tuple[SpeciesBasis, SpeciesBasis]:
        """Both species bases holding only the sub-blocks some block uses.

        ``build_basis`` keeps no other, so these are then ``protons`` and ``neutrons``
        themselves; operator tables are built on them (``operator_tables``).
        """
        return (
            self.protons.restricted(_marked(self.protons.n_sub, self.block_psub)),
            self.neutrons.restricted(_marked(self.neutrons.n_sub, self.block_nsub)),
        )

    @cached_property
    def block_of(self) -> NDArray[np.int32]:
        """Dense ``(n_sub_p, n_sub_n)`` block id table, -1 where absent; built on first use.

        It costs O(n_sub_p * n_sub_n) memory: prefer ``block_id`` for a few lookups.
        """
        table = np.full((self.protons.n_sub, self.neutrons.n_sub), -1, dtype=np.int32)
        table[self.block_psub, self.block_nsub] = np.arange(self.n_blocks, dtype=np.int32)
        return table


def _possible_parities(protons: SpeciesBasis, neutrons: SpeciesBasis) -> set[int]:
    """Parities reachable by some proton x neutron sub-block pair."""
    return {int(a) * int(b) for a in set(protons.sub_parity) for b in set(neutrons.sub_parity)}


def build_mbasis(
    space: ModelSpace,
    protons: SpeciesBasis,
    neutrons: SpeciesBasis,
    m2: int,
    *,
    parity: int | None = None,
    truncation: Truncation | None = None,
) -> MBasis:
    """Pair sub-blocks into blocks with total 2M ``m2``, the requested parity and truncation.

    Sub-blocks are paired over the whole catalogue; a species basis lacking some the blocks
    use is replaced by one holding exactly those (``with_sub_blocks``), and one holding them
    all is kept as it is.
    """
    if parity is None:
        options = _possible_parities(protons, neutrons)
        if len(options) != 1:
            msg = "this model space mixes parities: pass parity=+1 or -1"
            raise ValueError(msg)
        parity = options.pop()
    keep_p = _truncation_features(protons, truncation, proton=True)
    keep_n = _truncation_features(neutrons, truncation, proton=False)
    psub_chunks: list[NDArray[np.int64]] = []
    nsub_chunks: list[NDArray[np.int64]] = []
    by_m2 = {int(m): np.flatnonzero(neutrons.sub_m2 == m) for m in np.unique(neutrons.sub_m2)}
    for i in range(protons.n_sub):
        cand = by_m2.get(m2 - int(protons.sub_m2[i]))
        if cand is None:
            continue
        ok = neutrons.sub_parity[cand] * int(protons.sub_parity[i]) == parity
        if truncation is not None:
            ok &= _pair_mask(truncation, keep_p[i], keep_n[cand])
        js = cand[ok]
        if js.size:
            psub_chunks.append(np.full(js.size, i, dtype=np.int64))
            nsub_chunks.append(js)
    psub = np.concatenate(psub_chunks) if psub_chunks else np.zeros(0, dtype=np.int64)
    nsub = np.concatenate(nsub_chunks) if nsub_chunks else np.zeros(0, dtype=np.int64)
    protons = with_sub_blocks(space, protons, _marked(protons.n_sub, psub))
    neutrons = with_sub_blocks(space, neutrons, _marked(neutrons.n_sub, nsub))
    sizes = protons.sub_dim[psub] * neutrons.sub_dim[nsub]
    return MBasis(
        space=space,
        protons=protons,
        neutrons=neutrons,
        m2=m2,
        parity=parity,
        block_psub=psub.astype(np.int32),
        block_nsub=nsub.astype(np.int32),
        block_offset=np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)]),
        truncation=truncation,
    )


def _marked(n: int, idx: NDArray[np.integer[Any]]) -> NDArray[np.bool_]:
    """Boolean mask of length ``n``, True at ``idx``."""
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def _truncation_features(
    sb: SpeciesBasis, trunc: Truncation | None, proton: bool
) -> NDArray[np.int64]:
    """Per sub-block: total quanta, then the occupation counted by each rule (columns)."""
    if trunc is None:
        return np.zeros((sb.n_sub, 0), dtype=np.int64)
    part = sb.sub_partition.astype(np.int64)
    cols = [part @ orbit_quanta(trunc.space)]
    for rule in trunc.occupation:
        mask = np.array(rule.proton_orbits if proton else rule.neutron_orbits, dtype=np.int64)
        cols.append(part @ mask)
    return np.stack(cols, axis=1)


def _pair_mask(
    trunc: Truncation, fp: NDArray[np.int64], fn: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Keep mask of the truncation for one proton sub-block against many neutron ones."""
    mask = np.ones(fn.shape[0], dtype=bool)
    if trunc.hw is not None:
        excess = fp[0] + fn[:, 0] - trunc.min_quanta_p - trunc.min_quanta_n
        mask &= (excess >= trunc.hw[0]) & (excess <= trunc.hw[1])
    for r, rule in enumerate(trunc.occupation):
        occ = fp[1 + r] + fn[:, 1 + r]
        mask &= (occ >= rule.nmin) & (occ <= rule.nmax)
    return mask


def build_basis(
    space: ModelSpace,
    z_val: int,
    n_val: int,
    *,
    m2: int | None = None,
    parity: int | None = None,
    truncation: Truncation | None = None,
) -> MBasis:
    """Build the block list and both species, holding only the sub-blocks the blocks use.

    The species' catalogues are pruned by the truncation's quanta cap; their determinants are
    then enumerated for the sub-blocks some block uses only (``build_mbasis``), so neither the
    species bases nor the operator tables built on them carry sub-blocks of other 2M, parity
    or truncation. ``m2`` defaults to ``(z_val + n_val) % 2`` (M = 0 or 1/2), which contains
    every J.
    """
    cap_p = truncation.species_quanta_cap(proton=True) if truncation else None
    cap_n = truncation.species_quanta_cap(proton=False) if truncation else None
    protons = build_species_basis(space, z_val, cap_p, complete=False)
    neutrons = build_species_basis(space, n_val, cap_n, complete=False)
    m2 = (z_val + n_val) % 2 if m2 is None else m2
    return build_mbasis(space, protons, neutrons, m2, parity=parity, truncation=truncation)
