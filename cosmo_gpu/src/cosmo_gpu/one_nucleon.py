"""One-nucleon addition and removal strength where the full spectrum is out of reach.

For initial states ``|i>`` of good J and each orbit j, a pivot ``p = a+_(j m)|i>`` (addition)
or ``p = a_(j m)|i>`` (removal) is formed in the A +- 1 basis with the rectangular operator
tables (``transfer_tables``), at the one m that takes M_i to the final basis's M. Each pivot
is split into its parts of good final J (``strength.split_by_j``); by the Wigner-Eckart
theorem the part with final J carries ``WE^2 |<f||T||i>|^2`` for every final state f of that J,
with ``WE`` the phase times the 3j factor at these M. So one final basis gives the reduced
strengths of every J_f, and:

* the norm of each part is the total reduced strength into that J_f (both sum rules hold by
  construction, however many final states converge);
* a Lanczos run from each part (``strength.lanczos_strengths``, all parts in one block)
  gives the strength function in that J_f;
* overlaps with the lowest final states give their reduced amplitudes; the rest of the norm is
  the strength not in those states.

Removal uses ``a~_(j mu) = (-1)^(j + mu) a_(j, -mu)``, a tensor of rank j:
``<f||a~_j||i> = -(-1)^(j + J_i - J_f) <i||a+_j||f>`` (checked against the addition
amplitudes); the removal spectroscopic factor is ``|<f||a~_j||i>|^2 / (2 J_i + 1)``, the same
number as adding the nucleon to f. A basis at M lacks the states with J < |M|: the final basis
should have the smallest |M| (the CLI picks it), or that strength is missing. The sum rules
are ``sum_f |<f||a+_j||i>|^2 / (2 J_i + 1) = (2j + 1) - n_j`` and
``sum_f |<f||a~_j||i>|^2 / (2 J_i + 1) = n_j``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.angular import wigner_eckart
from cosmo_gpu.backend import Array, VectorBackend
from cosmo_gpu.basis import MBasis, SpeciesBasis
from cosmo_gpu.operator_tables import (
    ANNIHILATE_N,
    ANNIHILATE_P,
    CREATE_N,
    CREATE_P,
    OperatorTables,
    transfer_tables,
)
from cosmo_gpu.strength import Strength, lanczos_strengths, project_j, split_by_j

PURE_SHARE = 0.99  # an initial state of good J keeps all but its impurity under the J filter
THREEJ_SAFE = 1e-3  # below this the J_f part cannot be turned into a reduced strength at this M


@dataclass(frozen=True)
class Channel:
    """Strength from initial state ``initial`` in ``orbit`` into the final states of 2J = jf2.

    ``strength`` holds m-scheme weights; multiply by ``scale`` (``1 / WE^2``) for reduced
    strengths ``|<f||T||i>|^2``. ``total`` is the reduced strength summed over every final
    state of this J; ``resolved`` the reduced amplitudes ``<f||T||i>`` of the final states
    given (0 for those of other J) and ``remainder`` the reduced strength not in them.
    ``scale`` is NaN when the 3j factor (nearly) vanishes at these M: the part exists, but its
    reduced strength needs another M.
    """

    orbit: int
    initial: int
    jf2: int
    scale: float
    total: float
    strength: Strength | None
    resolved: NDArray[np.float64]
    remainder: float


def _partition_max_m2(sb: SpeciesBasis) -> NDArray[np.int64]:
    """Per sub-block: the largest 2M of any sub-block of the same partition (catalogue-wide)."""
    _, pid = np.unique(sb.sub_partition, axis=0, return_inverse=True)
    pid = pid.reshape(-1)
    best = np.full(int(pid.max(initial=-1)) + 1, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(best, pid, sb.sub_m2.astype(np.int64))
    return best[pid]


def _max_two_m(basis: MBasis) -> int:
    """Largest 2M of any state the basis's J space holds (the largest 2J of its levels).

    Truncations (quanta and occupation) and parity act on (proton, neutron) partition pairs,
    and J+- keeps each orbit's occupation, so the basis holds, at any M, the states of the
    partition pairs its blocks use. A pair's largest 2M adds the largest 2M of its proton
    partition and of its neutron partition (each over the species' whole catalogue of
    sub-blocks); the basis's is the largest over the pairs it uses. Without a truncation, in
    a model space of one parity, that is the largest proton plus the largest neutron 2M.
    """
    if basis.n_blocks == 0:
        return 0
    pmax = _partition_max_m2(basis.protons)[basis.block_psub]
    nmax = _partition_max_m2(basis.neutrons)[basis.block_nsub]
    return int((pmax + nmax).max())


def _n_final_j(ji2: int, j2: int, mf2: int, jmax2: int) -> int:
    """Count the final J in J_i x j that a basis at 2M = ``mf2`` holds (|M_f| <= J_f <= J_max).

    Capping at the basis's largest J matters: past it the J^2 run would only pick up the
    initial state's J impurity (1e-8 at Lanczos tol 1e-8) as spurious parts.
    """
    return sum(1 for jf2 in range(abs(ji2 - j2), ji2 + j2 + 1, 2) if abs(mf2) <= jf2 <= jmax2)


def _factor(add: bool, jf2: int, j2: int, ji2: int, mf2: int, m2: int, mi2: int) -> float:
    """``<J_f M_f|T|J_i M_i> / <f||T||i>`` for T = a+_(j m) or a_(j m)."""
    if add:
        return wigner_eckart(jf2, j2, ji2, mf2, m2, mi2)
    phase = -1.0 if ((j2 - m2) // 2) % 2 else 1.0  # a_(j m) = (-1)^(j - m) a~_(j, -m)
    return phase * wigner_eckart(jf2, j2, ji2, mf2, -m2, mi2)


def one_nucleon_strength(
    dst: MBasis,
    src: MBasis,
    proton: bool,
    initial: Array,
    initial_j2: NDArray[np.int64],
    apply: Callable[[OperatorTables], Callable[[Array], Array]],
    h_matvec: Callable[[Array], Array],
    j2_matvec: Callable[[Array], Array],
    backend: VectorBackend,
    *,
    initial_j2_matvec: Callable[[Array], Array],
    orbits: list[int] | None = None,
    n_steps: int = 0,
    reorthogonalize: bool = False,
    final: Array | None = None,
    final_j2: NDArray[np.int64] | None = None,
) -> list[Channel]:
    """Addition (``dst`` has one more nucleon) or removal strength from each initial state.

    ``initial`` holds the initial states as rows (host, device or rank shards: whatever
    ``backend`` and the matvecs use) with doubled spins ``initial_j2``. ``apply(tables)``
    returns the matvec of an operator from ``src`` to ``dst`` on that backend; ``h_matvec``
    and ``j2_matvec`` apply H and J^2 on ``dst``, ``initial_j2_matvec`` J^2 on ``src``.
    ``n_steps`` > 0 adds Lanczos strength functions (``reorthogonalize`` keeps every Lanczos
    vector, so converged Ritz states, marked by ``Strength.residuals``, have exact strengths);
    ``final`` (rows, with ``final_j2``; one without the other raises) adds resolved
    amplitudes. ``orbits`` defaults to every orbit of the space; orbits that parity forbids
    give no channels, and an allowed orbit with j < |M_f - M_i| raises (it has no such m).

    The initial states are first projected onto their J (``_purify``, which raises if a state
    keeps less than ``PURE_SHARE`` of its norm: a wrong ``initial_j2``). Lanczos states carry
    higher-J impurity (4e-10 in 44Ti at tol 1e-8), which the J^2 Krylov run of the split
    amplifies into parts of non-integral J. A final J that the triangle allows but whose 3j
    factor vanishes at these M, or that lies below |M_f| and so is absent from the final basis,
    comes back as a channel with NaN ``scale`` and ``total``.
    """
    space = src.space
    if (final is None) != (final_j2 is None):
        msg = "final and final_j2 must be given together"
        raise ValueError(msg)
    add, m2, todo = _channels(dst, src, orbits)
    n_i = int(initial.shape[0])
    initial = _purify(initial, initial_j2, initial_j2_matvec, backend, src)
    rows: list[Array] = []
    meta: list[tuple[int, int]] = []  # (orbit, initial state) per pivot
    kind = (CREATE_P if proton else CREATE_N) if add else (ANNIHILATE_P if proton else ANNIHILATE_N)
    for orb in todo:
        k = int(np.flatnonzero((space.morb_orbit == orb) & (space.morb_m2 == m2))[0])
        c, a = ([k], [0]) if add else ([0], [k])  # a+_k or a_k
        rows.append(apply(transfer_tables(dst, src, kind, c, a, [1.0]))(initial))
        meta += [(orb, i) for i in range(n_i)]
    if not rows:
        return []
    pivots = backend.zeros(len(meta), dst.dim)
    for r, block in enumerate(rows):
        pivots[r * n_i : (r + 1) * n_i] = block
    jmax2 = _max_two_m(dst)
    n_values = np.array(
        [_n_final_j(int(initial_j2[i]), space.orbits[o].j2, dst.m2, jmax2) for o, i in meta]
    )
    split = split_by_j(j2_matvec, pivots, backend, n_values, (abs(dst.m2), jmax2))
    jf2s = split.j2
    norm2 = np.diag(backend.inner(split.vectors, split.vectors))
    strengths = (
        lanczos_strengths(h_matvec, split.vectors, n_steps, backend, reorthogonalize)
        if n_steps
        else None
    )
    amps = None if final is None else backend.inner(final, split.vectors)  # (K, parts)
    n_final = 0 if final is None else int(final.shape[0])
    out = _vanishing(meta, m2, split.owner, jf2s, initial_j2, add, dst, src, jmax2, n_final)
    for c_, (owner, jf2) in enumerate(zip(split.owner, jf2s, strict=True)):
        orb, i = meta[int(owner)]
        w = _factor(add, int(jf2), space.orbits[orb].j2, int(initial_j2[i]), dst.m2, m2, src.m2)
        if abs(w) <= THREEJ_SAFE:
            w = float("nan")  # scale, resolved and remainder become NaN with it
        scale = 1.0 / w**2
        resolved = np.zeros(0)
        remainder = float(norm2[c_]) * scale
        if amps is not None and final_j2 is not None:
            col = np.where(np.asarray(final_j2) == jf2, amps[:, c_], 0.0)
            resolved = col / w
            remainder = (float(norm2[c_]) - float(col @ col)) * scale
        out.append(
            Channel(
                orbit=orb,
                initial=i,
                jf2=int(jf2),
                scale=scale,
                total=float(norm2[c_]) * scale,
                strength=None if strengths is None else strengths[c_],
                resolved=resolved,
                remainder=remainder,
            )
        )
    return sorted(out, key=lambda c: (c.orbit, c.initial, c.jf2))


def _channels(dst: MBasis, src: MBasis, orbits: list[int] | None) -> tuple[bool, int, list[int]]:
    """Return whether ``dst`` adds a nucleon, the doubled m of the operator and the orbits.

    The orbits are those of ``orbits`` (default all) that parity allows; an allowed orbit with
    j < |M_f - M_i| raises (it has no such m).
    """
    space = src.space
    add = dst.protons.n_particles + dst.neutrons.n_particles > (
        src.protons.n_particles + src.neutrons.n_particles
    )
    m2 = dst.m2 - src.m2 if add else src.m2 - dst.m2  # doubled m of a+ (addition) or a (removal)
    todo = [
        orb
        for orb in (range(space.n_orbits) if orbits is None else orbits)
        if dst.parity == src.parity * space.orbits[orb].parity
    ]
    for orb in todo:
        if space.orbits[orb].j2 < abs(m2):
            msg = (
                f"orbit {space.orbits[orb].name} (2j = {space.orbits[orb].j2}) cannot change"
                f" 2M by {abs(m2)}: choose final and initial bases with closer M"
            )
            raise ValueError(msg)
    return add, m2, todo


def pivot_counts(
    dst: MBasis, src: MBasis, initial_j2: NDArray[np.int64], orbits: list[int] | None = None
) -> tuple[int, int, int]:
    """Sizes of a ``one_nucleon_strength`` run, for a memory check before it.

    Returns the number of pivots (allowed orbits times initial states), the longest J^2
    Krylov run of the split (the most final J a pivot can hold) and the number of J parts at
    most (the sum of those over the pivots).
    """
    _, _, todo = _channels(dst, src, orbits)
    jmax2 = _max_two_m(dst)
    js = src.space.orbits
    n_values = [_n_final_j(int(ji2), js[o].j2, dst.m2, jmax2) for o in todo for ji2 in initial_j2]
    return len(n_values), max(n_values, default=0), sum(n_values)


def pivot_bound(dst: MBasis, src: MBasis, n_initial: int) -> tuple[int, int, int]:
    """``pivot_counts`` before the initial J are known: a pivot of orbit j holds 2j + 1 J."""
    _, _, todo = _channels(dst, src, None)
    n_values = [src.space.orbits[o].j2 + 1 for o in todo]
    return n_initial * len(todo), max(n_values, default=0), n_initial * sum(n_values)


def _purify(
    initial: Array,
    initial_j2: NDArray[np.int64],
    j2_matvec: Callable[[Array], Array],
    backend: VectorBackend,
    src: MBasis,
) -> Array:
    """Project each initial state on its J and renormalize.

    The filter (``strength.project_j``) runs over every other J the basis holds.
    """
    out = backend.combine(np.eye(int(initial.shape[0])), initial)
    for ji2 in sorted({int(x) for x in initial_j2}):
        sel = np.flatnonzero(np.asarray(initial_j2) == ji2)
        v = project_j(j2_matvec, out[sel], ji2, (abs(src.m2), _max_two_m(src)), backend)
        norm = np.sqrt(np.maximum(np.diag(backend.inner(v, v)), 1e-300))
        before = np.sqrt(np.maximum(np.diag(backend.inner(out[sel], out[sel])), 1e-300))
        if np.any(norm < PURE_SHARE * before):
            msg = f"an initial state keeps less than {PURE_SHARE:.0%} of its norm at 2J = {ji2}"
            raise ValueError(msg + ": its J (initial_j2) is wrong, or it has no good J")
        out[sel] = backend.combine(np.diag(1.0 / norm), v)
    return out


def _vanishing(
    meta: list[tuple[int, int]],
    m2: int,
    owner: NDArray[np.int64],
    jf2s: NDArray[np.int64],
    initial_j2: NDArray[np.int64],
    add: bool,
    dst: MBasis,
    src: MBasis,
    jmax2: int,
    n_final: int,
) -> list[Channel]:
    """NaN channels for the allowed final J that this M cannot measure.

    Either J_f < |M_f| (no such state in the final basis) or its 3j factor (nearly) vanishes.

    Their part of the pivot is (nearly) zero, so the split drops it; without this channel
    that J's strength would be missing without notice (nonzero ``--m2``).
    """
    found = {(int(o), int(j)) for o, j in zip(owner, jf2s, strict=True)}
    out: list[Channel] = []
    nan = float("nan")
    for r, (orb, i) in enumerate(meta):
        j2, ji2 = src.space.orbits[orb].j2, int(initial_j2[i])
        for jf2 in range(abs(ji2 - j2), ji2 + j2 + 1, 2):
            if jf2 > jmax2 or (r, jf2) in found:
                continue
            absent = jf2 < abs(dst.m2)  # not in a basis at this M at all
            if absent or abs(_factor(add, jf2, j2, ji2, dst.m2, m2, src.m2)) <= THREEJ_SAFE:
                out.append(Channel(orb, i, jf2, nan, nan, None, np.full(n_final, nan), nan))
    return out
