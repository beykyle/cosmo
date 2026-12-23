"""Reduced matrix elements of one-body tensors between sharded eigenvectors.

A multi-GPU ``levels`` keeps its eigenvectors as shards of the solve's basis (its blocks dealt
to the ranks and renumbered, ``distributed_transfer.Side``). One-GPU ``transitions``
(``operators.reduced_matrix_element``) raises the states with J+ to the M where the
Wigner-Eckart factor of the chosen component is largest (``operators._choose_components``)
and takes ``<f'| T_q |i'>`` there. Here the final state stays at the solve's M: since
``(J+)^dagger = J-``::

    <f, M0 + 2 df| T_q |i, M0 + 2 di> = <f, M0| (J-)^df T_q (J+)^di |i, M0> / (c_f c_i),

with ``c`` the products of the ladder coefficients that normalize the raised states. The chain
``(J-)^df T_q (J+)^di`` maps each initial state through bases at other M (built here, split
over the ranks by size) back to the solve's basis and layout, and one inner product with the
final shards gives every pair that shares the ladder steps. The identity is exact, so the
reduced matrix elements equal one-GPU ``transitions`` up to rounding, and the component choice
is the same, so is the coverage.

Everything here needs only a communicator and an operator factory (``MakeOperator``): the
tests run it on thread ranks with the CPU kernel, the multi-GPU driver
(``distributed_cuda.levels_with_observables``) with NCCL and the CUDA kernel.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.angular import jplus_coefficient
from cosmo_gpu.backend import Array, VectorBackend
from cosmo_gpu.basis import MBasis, build_mbasis
from cosmo_gpu.distributed import RING_BUFFERS, Comm, Layout, gather_rows, guarded, partition_blocks
from cosmo_gpu.distributed_transfer import MakeOperator, Side, _private
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.operator_tables import OperatorTables, one_body_tables
from cosmo_gpu.operators import ZERO, State, Tensor, _choose_components

Terms = list[tuple[int, int, float]]
_NO_VECTOR = np.zeros(0)


def _terms(mat: NDArray[np.float64]) -> Terms:
    """``(c, a, v)`` of the non-negligible entries of a single-particle matrix."""
    return [(int(c), int(a), float(mat[c, a])) for c, a in np.argwhere(np.abs(mat) > ZERO)]


def ladder_terms(space: ModelSpace, lower: bool) -> Terms:
    """One-body terms of J+ (``lower`` False) or J- on one species' m-orbits.

    J+ moves m-orbit k to k + 1 (the next m of the same orbit) with
    ``sqrt(j(j+1) - m(m+1))``; J- is its transpose.
    """
    out: Terms = []
    for k in range(space.n_morbits - 1):
        if space.morb_orbit[k] == space.morb_orbit[k + 1]:
            c = jplus_coefficient(int(space.morb_j2[k]), int(space.morb_m2[k]))
            out.append((k, k + 1, c) if lower else (k + 1, k, c))
    return out


def ladder_norm(j2: int, m2: int, steps: int) -> float:
    """Norm of ``(J+)^steps |J M>``: the product of the ladder coefficients from ``m2`` up."""
    return float(np.prod([jplus_coefficient(j2, m2 + 2 * s) for s in range(steps)]))


Step = tuple[tuple[object, ...], int, int, Terms, Terms, str]  # key, dst 2M, src 2M, p, n, name


class _Ladders:
    """The bases at other M (built once per run) and the operators of the current chain.

    The solve's basis (2M = ``side.basis.m2``) keeps its renumbered blocks and layout; every
    other M gets the basis as built, split over the ranks into ranges of equal size. Only the
    operators of one chain are kept: each holds its device tables and its own ring receive
    buffers, so those of the previous chain that this one does not reuse are dropped first.
    """

    def __init__(self, comm: Comm, side: Side, make: MakeOperator) -> None:
        self.comm, self.side, self.make = comm, side, make
        self.bases: dict[int, tuple[MBasis, Layout]] = {side.basis.m2: (side.basis, side.layout)}
        self.ops: dict[tuple[object, ...], Callable[[Array], Array]] = {}

    def basis(self, m2: int) -> tuple[MBasis, Layout]:
        if m2 not in self.bases:
            b0 = self.side.built

            def build() -> MBasis:
                return build_mbasis(
                    b0.space,
                    b0.protons,
                    b0.neutrons,
                    m2,
                    parity=b0.parity,
                    truncation=b0.truncation,
                )

            b = guarded(self.comm, f"building the basis at 2M = {m2}", build)
            sizes = np.diff(b.block_offset).astype(np.float64)
            self.bases[m2] = (b, Layout(partition_blocks(sizes, self.comm.size), b.block_offset))
        return self.bases[m2]

    def steps(self, op: Tensor, di: int, q2: int, df: int) -> list[Step]:
        """Return the hops of ``(J-)^df T_q (J+)^di``, from the solve's basis back to it."""
        space, m = self.side.built.space, self.side.basis.m2
        up, down = ladder_terms(space, lower=False), ladder_terms(space, lower=True)
        out: list[Step] = [
            (("J+", m + 2 * s), m + 2 * s + 2, m + 2 * s, up, up, "J+") for s in range(di)
        ]
        m_i, m_f = m + 2 * di, m + 2 * df
        mp, mn = op.matrices(q2)
        out.append((("T", op.name, q2, m_i), m_f, m_i, _terms(mp), _terms(mn), op.name))
        out += [
            (("J-", m + 2 * s), m + 2 * s - 2, m + 2 * s, down, down, "J-")
            for s in range(df, 0, -1)
        ]
        return out

    def chain(self, steps: list[Step]) -> list[Callable[[Array], Array]]:
        """Return the operators of ``steps``, kept from the last chain where shared, else built."""
        keys = {st[0] for st in steps}
        self.ops = {k: v for k, v in self.ops.items() if k in keys}  # frees the rest
        out = []
        for key, dst_m2, src_m2, p, n, what in steps:
            if key not in self.ops:
                (d, dl), (s, sl) = self.basis(dst_m2), self.basis(src_m2)

                def build(
                    d: MBasis = d, s: MBasis = s, p: Terms = p, n: Terms = n
                ) -> OperatorTables:
                    return one_body_tables(_private(d), _private(s), p, n)

                t = guarded(self.comm, f"building the {what} tables", build)
                self.ops[key] = self.make(t, dl, sl)
                del t
            out.append(self.ops[key])
        return out

    def width(self, steps: list[Step]) -> int:
        """Return the widest share of the chain's bases on any rank."""
        ms = {st[1] for st in steps} | {st[2] for st in steps}
        return max(
            int(np.diff(lay.block_offset[lay.bounds]).max())
            for lay in (self.basis(m)[1] for m in ms)
        )


def reduced_elements(
    comm: Comm,
    side: Side,
    vectors: Array,
    j2s: Sequence[int] | NDArray[np.int64],
    ops: Sequence[Tensor],
    make: MakeOperator,
    local: VectorBackend,
    block: int = 4,
    room: Callable[[], float] | None = None,
) -> list[NDArray[np.float64]]:
    """``<f||T||i>`` for every pair of sharded states and every operator in ``ops``.

    ``vectors`` holds this rank's shards (rows) of the states with doubled J ``j2s``, in
    ``side``'s basis and layout. Returns one ``(n, n)`` array per operator, indexed
    ``[f, i]`` and identical on every rank: 0 where a selection rule (angular momentum,
    parity) forbids the pair, NaN where no Wigner-Eckart component can be reached by J+
    ladders (as ``operators._choose_components`` raises on one GPU). Only particle-
    conserving operators: charge exchange (beta decay) changes the nucleus.

    ``room`` (the device bytes this rank can spare; None: no check): once each chain's
    tables are on the GPUs, and before it is applied, every rank checks at once that its
    vectors and the receive buffers of its operators fit (``observables_vector_bytes``).
    """
    n = len(j2s)
    backend = side.backend(local, comm)
    ladders = _Ladders(comm, side, make)
    m0 = side.basis.m2
    plans = []
    for op in ops:
        if op.kind != "conserving":
            msg = f"{op.name}: only particle-conserving operators on sharded states"
            raise ValueError(msg)
        plans.append(_plan(op, j2s, side))
    nb = min(block, n)
    out = []
    for op, (rme, groups) in zip(ops, plans, strict=True):
        for (di, q2, df), pairs in sorted(groups.items()):
            steps = ladders.steps(op, di, q2, df)
            chain = ladders.chain(steps)
            if room is not None:
                need = observables_vector_bytes(ladders.width(steps), nb, len(chain))
                _check_room(comm, need, room())
            ini = sorted({p[0] for p in pairs})
            fin = sorted({p[1] for p in pairs})
            g = np.zeros((len(fin), len(ini)))
            for a in range(0, len(ini), block):
                chunk = ini[a : a + block]
                w = vectors[chunk]
                for apply in chain:
                    w = apply(w)
                g[:, a : a + len(chunk)] = backend.inner(vectors, w)[fin]  # no copy of the states
            col = {i: k for k, i in enumerate(ini)}
            row = {f: k for k, f in enumerate(fin)}
            for i, f, we in pairs:
                norm = ladder_norm(int(j2s[f]), m0, df) * ladder_norm(int(j2s[i]), m0, di)
                rme[f, i] = g[row[f], col[i]] / (norm * we)
        out.append(rme)
    return out


def _check_room(comm: Comm, need: float, room: float) -> None:
    """Raise on every rank if any rank's ``need`` bytes exceed its ``room`` (one collective)."""
    table = gather_rows(comm, np.array([need, room]))
    short = np.flatnonzero(table[:, 0] > table[:, 1])
    if len(short):
        r = int(short[0])
        msg = (
            f"the transition run's vectors need {table[r, 0] / 1e9:.1f} GB on rank {r}, "
            f"which has {max(table[r, 1], 0.0) / 1e9:.1f} GB to spare: use more GPUs or "
            "a smaller --block"
        )
        raise RuntimeError(msg)


def _plan(
    op: Tensor, j2s: Sequence[int] | NDArray[np.int64], side: Side
) -> tuple[NDArray[np.float64], dict[tuple[int, int, int], list[tuple[int, int, float]]]]:
    """Return the reduced elements to fill and the pairs grouped by their ladder steps.

    The array is 0 where a selection rule forbids the pair and NaN where no component can be
    reached; the groups are keyed by the ladder steps and component ``(di, q2, df)``.
    """
    n = len(j2s)
    rme = np.zeros((n, n))
    groups: dict[tuple[int, int, int], list[tuple[int, int, float]]] = defaultdict(list)
    for i in range(n):
        for f in range(n):
            ji, jf = int(j2s[i]), int(j2s[f])
            if abs(jf - ji) > op.k2 or jf + ji < op.k2 or op.parity != 1:
                continue  # forbidden: B = 0 (transition_strength)
            try:
                di, df, q2, we = _choose_components(
                    op.k2, State(_NO_VECTOR, side.basis, ji), State(_NO_VECTOR, side.basis, jf)
                )
            except ValueError:
                rme[f, i] = np.nan
                continue
            groups[(di, q2, df)].append((i, f, we))
    return rme, groups


def observables_vector_bytes(width: int, block: int, n_operators: int = 1) -> float:
    """Device bytes of one ladder chain on a rank whose widest basis share is ``width``.

    The block being moved, an operator's output and the ``RING_BUFFERS`` receive buffers of
    each of the chain's ``n_operators`` (each operator keeps its own), all ``block`` vectors
    of ``width`` amplitudes. The kept eigenvectors and the chain's tables are already
    resident when the check runs.
    """
    return float((2 + RING_BUFFERS * n_operators) * block * 8 * width)
