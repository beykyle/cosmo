"""Set up a system (interaction, Lawson terms, truncation, basis) and solve for its lowest levels.

``compute_levels`` does both; ``setup_system`` and ``solve_system`` split it for callers that
need the basis first (``cosmo-gpu plan``, transfer). The solve is dense up to ``DENSE_LIMIT``
states, else block Lanczos on the CPU kernel, one GPU, or one GPU per Slurm task
(``distributed_cuda``).
"""

from __future__ import annotations

import dataclasses
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from numpy.typing import NDArray

from cosmo_gpu.angular import doubled_j
from cosmo_gpu.backend import Array, NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.center_of_mass import _add_scaled, cm_interaction, j2_interaction, with_lawson
from cosmo_gpu.cosmo_xml import CosmoSystem
from cosmo_gpu.distributed import RunOptions, slurm_world
from cosmo_gpu.formulas import coulomb_pp, pairing_tbme, qq_interaction, sdi_tbme
from cosmo_gpu.interaction import (
    CoupledInteraction,
    JTKey,
    MSchemeInteraction,
    PNCoupledInteraction,
    TBMEKey,
    read_any_interaction,
    to_mscheme,
)
from cosmo_gpu.isospin import t_from_expectation, t_lowering_raising
from cosmo_gpu.lanczos import SolverOptions, block_lanczos, cliff_warning
from cosmo_gpu.modelspace import (
    HamiltonianSpec,
    ModelSpace,
    load_hamiltonian_spec,
    load_model_space,
    parse_nucleus,
)
from cosmo_gpu.onthefly import OnTheFlyOperator, j_expectation, jplus_operator
from cosmo_gpu.operator_tables import (
    OperatorTables,
    expand_to_csr,
    hamiltonian_tables,
    jplus_tables,
)
from cosmo_gpu.operators import State, Tensor
from cosmo_gpu.snt import read_snt
from cosmo_gpu.truncation import OccupationRule, make_truncation, parse_rejection

DENSE_LIMIT = 2000
BAD_SPIN_TOL = 1e-4
MatVecFn = Callable[[Any], Any]


@dataclass
class Levels:
    """Lowest eigenvalues of one system with their J and residuals."""

    basis: MBasis
    energies: NDArray[np.float64]
    spins: NDArray[np.float64]
    residuals: NDArray[np.float64]
    converged: bool
    n_matvec: int
    timings: dict[str, float]
    vectors: NDArray[np.float64] | None = None
    H: sp.csr_matrix | OnTheFlyOperator | Any | None = None  # Any: CudaOperator (needs CuPy)
    info: dict[str, float] = field(default_factory=dict)
    n_cm: NDArray[np.float64] | None = None  # <O>/A per level with the Lawson term (N_cm)
    cm_shift: NDArray[np.float64] | None = None  # beta_cm <O> taken off each energy (--lawson)
    isospins: NDArray[np.float64] | None = None  # T per level from <T-T+> (None: not computed)
    term_shift: NDArray[np.float64] | None = None  # TT and JJ terms taken off each energy
    tt_kept: bool = False  # TT T-T+ stays in the energies (T not computed; not in term_shift)
    # <f||T||i> of each operator asked for on the sharded multi-GPU path, [f, i] (None: none)
    reduced: list[NDArray[np.float64]] | None = None
    reduced_note: str | None = None  # why ``reduced`` was not computed (no good J)

    def matvec(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """``X H^T`` for a block of row vectors, with whichever H was used."""
        if self.H is None:
            msg = "no Hamiltonian stored"
            raise ValueError(msg)
        if isinstance(self.H, OnTheFlyOperator):
            return self.H.matvec(X)
        if not isinstance(self.H, sp.csr_matrix):  # CudaOperator: device round trip
            import cupy as cp

            return np.asarray(cp.asnumpy(self.H.matvec(cp.asarray(np.atleast_2d(X)))))
        return np.ascontiguousarray((self.H @ np.atleast_2d(X).T).T)

    def ground_of_h(self) -> float:
        """Lowest eigenvalue of the operator diagonalized (``energies + cm_shift + term_shift``).

        Strength functions are eigenvalues of that operator (with ``--lawson``, of ``H +
        beta_cm O``; with CoSMo's TT and JJ terms, of ``H + TT T-T+ + JJ J^2``), so their Ex
        count from here. Where T could not be computed (``tt_kept``) the TT term is still in
        ``energies`` and not in ``term_shift``, so the sum is the eigenvalue all the same.
        Without TT/JJ terms the levels are in the solve's order and this is
        level 0's; with them they are sorted by the shifted energy, so it is the minimum over
        the levels, not necessarily level 0's.
        """
        if self.term_shift is not None:  # the levels are sorted by energy under H
            cm = 0.0 if self.cm_shift is None else self.cm_shift
            return float(np.min(self.energies + cm + self.term_shift))
        shift = 0.0 if self.cm_shift is None else float(self.cm_shift[0])
        return float(self.energies[0]) + shift

    def states(self) -> list[State]:
        """Return the eigenvectors as ``operators.State`` objects.

        Raises
        ------
        ValueError
            If the solver did not converge or a level's <J> is not a half-integer (within
            ``BAD_SPIN_TOL``): reduced matrix elements need good J.
        """
        if self.vectors is None:
            msg = "no eigenvectors stored"
            raise ValueError(msg)
        j2 = self.good_j2()
        return [State(self.vectors[k], self.basis, int(j2[k])) for k in range(len(j2))]

    def good_j2(self) -> NDArray[np.int64]:
        """Return each level's doubled J, checked as ``states`` checks it.

        Needs no eigenvectors: the multi-GPU transfer checks its sharded states with it.

        Raises
        ------
        ValueError
            If the solver did not converge or a level's <J> is not a half-integer (within
            ``BAD_SPIN_TOL``).
        """
        if not self.converged:
            msg = "not all requested states converged; raise --nev or check the residuals"
            raise ValueError(msg)
        j2 = doubled_j(self.spins)
        bad = np.flatnonzero(np.abs(2 * self.spins - j2) > 2 * BAD_SPIN_TOL)
        if bad.size:
            js = ", ".join(f"level {k + 1}: <J> = {self.spins[k]:.4f}" for k in bad)
            msg = f"levels without good J ({js}); near-degenerate states of different J?"
            raise ValueError(msg)
        return np.asarray(j2, dtype=np.int64)


@dataclass(frozen=True)
class FormulaTerms:
    """Two-body terms from formulas (``formulas``) added to a Hamiltonian; strengths in MeV.

    * ``delta``: surface delta interaction of strength ``A`` (``formulas.sdi_tbme``; CoSMo's
      ``Delta``, except in spaces with two orbits of equal ``l`` and ``j``, where CoSMo
      halves some elements).
    * ``coulomb``: ``e^2/b`` of the Coulomb force between protons (``formulas.coulomb_pp``).
    * ``pairing``: ``G`` of the monopole pairing ``-G P+ P`` (``formulas.pairing_tbme``).
    * ``qq``: ``chi`` of ``-chi Q.Q``, ``Q = r^2 Y2`` with ``b = 1`` (``formulas.qq_interaction``).
    """

    delta: float = 0.0
    coulomb: float = 0.0
    pairing: float = 0.0
    qq: float = 0.0

    def __bool__(self) -> bool:
        return any((self.delta, self.coulomb, self.pairing, self.qq))

    def describe(self) -> list[str]:
        """Return the nonzero terms as printed, e.g. ``delta A = 0.3``, ``coulomb e^2/b = 0.45``."""
        named = (
            ("delta A", self.delta),
            ("coulomb e^2/b", self.coulomb),
            ("pairing G", self.pairing),
            ("qq chi", self.qq),
        )
        return [f"{name} = {v:.6g}" for name, v in named if v]


def _sum_into[K](table: dict[K, float], extra: dict[K, float]) -> dict[K, float]:
    out = dict(table)
    for k, v in extra.items():
        out[k] = out.get(k, 0.0) + v
    return out


def build_interaction(
    base: CoupledInteraction | PNCoupledInteraction,
    terms: FormulaTerms | None = None,
    lawson: float = 0.0,
) -> MSchemeInteraction:
    """Return the m-scheme H of interaction files plus formula terms and a Lawson term.

    SDI and pairing are added to the isospin TBMEs (or, for a pn ``base`` such as a ``.snt``,
    in pn form), then the interaction goes to pn form, Coulomb is added to pp only, and it is
    expanded to the m-scheme, where Q.Q and the Lawson term (CoSMo's ``Lawson`` attribute,
    ``beta_cm`` MeV) are added. Without terms this is ``to_mscheme(base)`` plus the Lawson term.
    """
    space = base.space
    if terms:
        iso: dict[JTKey, float] = {}
        if terms.delta:
            iso = _sum_into(iso, sdi_tbme(space, terms.delta))
        if terms.pairing:
            iso = _sum_into(iso, pairing_tbme(space, terms.pairing))
        if isinstance(base, CoupledInteraction):
            pn = CoupledInteraction(space, base.spe, _sum_into(base.tbme, iso)).to_pn()
        else:
            add = CoupledInteraction(space, np.zeros(space.n_orbits), iso).to_pn()
            pn = dataclasses.replace(
                base,
                pp=_sum_into(base.pp, add.pp),
                nn=_sum_into(base.nn, add.nn),
                pn=_sum_into(base.pn, add.pn),
            )
        if terms.coulomb:
            pp: dict[TBMEKey, float] = coulomb_pp(space, terms.coulomb)
            pn = dataclasses.replace(pn, pp=_sum_into(pn.pp, pp))
        inter = to_mscheme(pn)
        if terms.qq:
            inter = _add_scaled(inter, qq_interaction(space, terms.qq), 1.0)
    else:
        inter = to_mscheme(base)
    return _attribute_lawson(inter, space, lawson)


def _spec_terms(spec: HamiltonianSpec, terms: FormulaTerms | None) -> FormulaTerms | None:
    """Add a Hamiltonian's ``Coulomb`` and ``Delta`` attributes (CoSMo's) to ``terms``."""
    if not (spec.coulomb or spec.delta):
        return terms
    given = terms or FormulaTerms()
    return dataclasses.replace(
        given, delta=spec.delta + given.delta, coulomb=spec.coulomb + given.coulomb
    )


def _spec_interaction(
    spec: HamiltonianSpec,
    space: ModelSpace,
    n_valence: int,
    terms: FormulaTerms | None,
    cosmo_float32: bool,
    system_file: bool = False,
) -> MSchemeInteraction:
    """``build_interaction`` of a Hamiltonian's files, its attributes and ``terms``.

    ``system_file``: the Hamiltonian is a CoSMo system file's (which refuses ``--add``), for
    the error when it has nothing to build.
    """
    terms = _spec_terms(spec, terms)
    if not spec.files and not terms:
        if system_file:
            msg = (
                f"the system file's Hamiltonian {spec.name} has no interaction <file> and no "
                "Coulomb or Delta term"
            )
        else:
            msg = f"hamiltonian {spec.name} has no interaction file and no formula term (--add)"
        raise ValueError(msg)
    coupled = read_any_interaction(spec, space, n_valence, cosmo_float32)
    return build_interaction(coupled, terms, spec.lawson)


NO_INTERACTION = "none"
"""Hamiltonian name of formula terms only (zero s.p. energies): ``levels 20Ne sd none``."""


def load_interaction(
    nucleus: str,
    space_name: str | None,
    hamiltonian: str | None,
    snt: Path | None = None,
    cosmo_float32: bool = False,
    terms: FormulaTerms | None = None,
) -> tuple[ModelSpace, int, int, MSchemeInteraction]:
    """Return the space, valence (Z, N) and m-scheme interaction, from CoSMo names or a .snt.

    ``terms`` are added (``build_interaction``); the Hamiltonian ``none`` (``NO_INTERACTION``)
    is made of them alone.
    """
    Z, N = parse_nucleus(nucleus)
    if snt is not None:
        if space_name is not None or hamiltonian is not None:
            msg = "give either a CoSMo space and Hamiltonian or a .snt file, not both"
            raise ValueError(msg)
        space, from_core = read_snt(snt, Z + N)
        zv, nv = Z - space.core_z, N - space.core_n
        return space, zv, nv, build_interaction(from_core, terms)
    if space_name is None or hamiltonian is None:
        msg = "give a CoSMo space and Hamiltonian, or a .snt file"
        raise ValueError(msg)
    space = load_model_space(space_name)
    if hamiltonian == NO_INTERACTION:
        spec = HamiltonianSpec(NO_INTERACTION, space_name, ())
    else:
        spec = load_hamiltonian_spec(hamiltonian, space_name)
    zv, nv = Z - space.core_z, N - space.core_n
    return space, zv, nv, _spec_interaction(spec, space, zv + nv, terms, cosmo_float32)


def _attribute_lawson(
    inter: MSchemeInteraction, space: ModelSpace, beta: float
) -> MSchemeInteraction:
    """Apply CoSMo's ``Lawson`` attribute (``beta_cm`` MeV) as CoSMo does on reading.

    CoSMo's operator (``GenerateCMINT``) has no core fold, this code's does (KSHELL's
    convention): they agree in spaces without a core, which is where the catalogue uses it.
    """
    if beta and (space.core_z or space.core_n):
        warnings.warn(
            f"{space.name} has a core: CoSMo applies its Lawson attribute without folding the "
            "core, this code folds it, so the levels will differ from CoSMo's",
            stacklevel=5,  # the caller of load_interaction or setup_system (via
        )  # _spec_interaction and build_interaction)
    return with_lawson(inter, space, beta)


@dataclass
class SystemSetup:
    """A system ready to solve: basis, interaction (Lawson terms in), valence numbers, timings."""

    space: ModelSpace
    z_val: int
    n_val: int
    inter: MSchemeInteraction
    basis: MBasis
    builtin_lawson: float
    beta_cm: float
    timings: dict[str, float]
    tt: float = 0.0  # CoSMo's TT: TT T-T+ added to H (subtracted again per level)
    jj: float = 0.0  # CoSMo's JJ: JJ J^2 added to H (subtracted again per level)


def setup_system(
    nucleus: str,
    space_name: str | None,
    hamiltonian: str | None,
    *,
    m2: int | None = None,
    parity: int | None = None,
    cosmo_float32: bool = False,
    hw: tuple[int, int] | None = None,
    rejections: tuple[str, ...] = (),
    snt: Path | None = None,
    system: CosmoSystem | None = None,
    beta_cm: float = 0.0,
    tt: float | None = None,
    jj: float | None = None,
    terms: FormulaTerms | None = None,
) -> SystemSetup:
    """Interaction, Lawson terms, truncation and basis of one system (``compute_levels``).

    ``tt`` and ``jj`` (MeV) add CoSMo's ``TT T-T+`` and ``JJ J^2`` terms, which push states
    of higher T or J up while the solve looks for the lowest ones; ``solve_system`` subtracts
    them again per level. None takes them from ``system`` (its first ``<matrix>``), else 0.
    ``terms`` adds formula forces (``build_interaction``); a CoSMo system sets its own
    (``Coulomb`` and ``Delta`` attributes) and refuses them.

    Raises
    ------
    ValueError
        For conflicting inputs, a 2M of the wrong parity for A, a second Lawson term, a
        mixed-parity space without a parity, or an empty basis.
    """
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    rules: tuple[OccupationRule, ...]
    if system is not None:
        if space_name or hamiltonian or snt or hw or rejections or terms:
            msg = (
                "a CoSMo system file sets the space, Hamiltonian (with its formula terms) "
                "and truncations itself"
            )
            raise ValueError(msg)
        space, zv, nv = system.space, system.z_val, system.n_val
        inter = _spec_interaction(
            system.hamiltonian, space, zv + nv, None, cosmo_float32, system_file=True
        )
        builtin = system.hamiltonian.builtin_lawson
        parity = system.parity if parity is None else parity
        m2 = system.m2 if m2 is None else m2
        hw, rules = system.hw, system.occupation
    else:
        space, zv, nv, inter = load_interaction(
            nucleus, space_name, hamiltonian, snt, cosmo_float32, terms
        )
        rules = tuple(parse_rejection(r, space) for r in rejections)
        builtin = 0.0
        if snt is None and hamiltonian and hamiltonian != NO_INTERACTION and space_name:
            builtin = load_hamiltonian_spec(hamiltonian, space_name).builtin_lawson
    if m2 is not None and m2 % 2 != (zv + nv) % 2:
        kind = "odd" if (zv + nv) % 2 else "even"
        msg = f"2M = {m2} is not {kind}, as {zv + nv} valence nucleons need"
        raise ValueError(msg)
    if beta_cm and builtin:
        msg = (
            f"the Hamiltonian already carries a Lawson term (beta_cm = {builtin:g} MeV); "
            "--lawson would add a second one"
        )
        raise ValueError(msg)
    if beta_cm:
        inter = with_lawson(inter, space, beta_cm)
    tt = (system.tt if system is not None else 0.0) if tt is None else tt
    jj = (system.jj if system is not None else 0.0) if jj is None else jj
    if tt:
        inter = _add_scaled(inter, t_lowering_raising(space), tt)
    if jj:
        inter = _add_scaled(inter, j2_interaction(space), jj)
    t["interaction"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    trunc = make_truncation(space, zv, nv, hw, rules) if (hw or rules) else None
    if parity is None and len(set(space.orbit_parity.tolist())) > 1:
        msg = f"valence space {space.name} mixes parities: give parity +1 or -1 (--parity)"
        raise ValueError(msg)
    basis = build_basis(space, zv, nv, m2=m2, parity=parity, truncation=trunc)
    if basis.dim == 0:
        msg = "the basis is empty: this parity/truncation admits no configuration"
        raise ValueError(msg)
    t["basis"] = time.perf_counter() - t0

    return SystemSetup(space, zv, nv, inter, basis, builtin, beta_cm, t, tt, jj)


def compute_levels(
    nucleus: str,
    space_name: str | None,
    hamiltonian: str | None,
    nev: int = 10,
    *,
    m2: int | None = None,
    parity: int | None = None,
    cosmo_float32: bool = False,
    hw: tuple[int, int] | None = None,
    rejections: tuple[str, ...] = (),
    snt: Path | None = None,
    system: CosmoSystem | None = None,
    matvec: str = "auto",
    solver: SolverOptions | None = None,
    run: RunOptions | None = None,
    beta_cm: float = 0.0,
    terms: FormulaTerms | None = None,
) -> Levels:
    """Build the basis and H, then diagonalize (dense below ``DENSE_LIMIT``).

    ``matvec`` is "auto" (operator tables and the on-the-fly CPU kernel; H is never stored) or
    "gpu" (the same tables on the GPU, Lanczos on the device; needs the ``gpu`` extra). Up to
    ``DENSE_LIMIT`` states H is built as a matrix and diagonalized densely on every path.

    ``hw`` is the Nħω window above the lowest configuration and ``rejections`` are occupation
    windows in CoSMo's ``ORBS:TYPE:NMIN:NMAX`` form. ``parity`` is required in spaces that mix
    parities. With ``snt`` the space and interaction come from a KSHELL file instead of the CoSMo
    catalogue (``space_name`` and ``hamiltonian`` must then be None). With ``system`` (from
    ``read_cosmo_xml``) the space, Hamiltonian, valence numbers, truncations and, unless given,
    parity and M come from a CoSMo system file; ``nucleus`` is then ignored.

    With "gpu" inside an ``srun`` step of several tasks, the solve is distributed over one
    GPU per task (``distributed_cuda``); eigenvectors then stay sharded on the ranks
    (``Levels.vectors`` is None; ``run.vectors`` writes the shards). ``solver`` sets the
    Lanczos options (``SolverOptions``); ``run`` sets checkpoints and resume, which only the
    distributed path uses, and the eigenvector output.

    ``beta_cm`` (MeV) adds the Lawson term ``beta_cm O`` with ``O = A H_cm / hbar omega -
    3A/2`` (``center_of_mass``; KSHELL's ``beta_cm``, ``beta hbar omega / A``). The energies are
    then ``<H> = E - beta_cm <O>`` and ``Levels.n_cm = <O>/A``, as KSHELL reports them, where
    the eigenvectors are at hand and ``<O>`` fits in memory (otherwise the raw ``E``). A
    Hamiltonian that already carries a Lawson term (CoSMo's psdpf with ``com.int``, or a
    ``Lawson`` attribute) refuses ``beta_cm``; its levels get ``n_cm`` with ``E`` unshifted,
    as CoSMo reports them. ``terms`` adds formula forces (``FormulaTerms``).
    """
    if matvec not in ("auto", "gpu"):
        msg = f"matvec must be 'auto' or 'gpu', not {matvec!r}"
        raise ValueError(msg)
    su = setup_system(
        nucleus,
        space_name,
        hamiltonian,
        m2=m2,
        parity=parity,
        cosmo_float32=cosmo_float32,
        hw=hw,
        rejections=rejections,
        snt=snt,
        system=system,
        beta_cm=beta_cm,
        terms=terms,
    )
    return solve_system(su, nev, matvec, solver, run)


def solve_system(
    su: SystemSetup,
    nev: int,
    matvec: str = "auto",
    solver: SolverOptions | None = None,
    run: RunOptions | None = None,
    observables: Sequence[Tensor] = (),
) -> Levels:
    """Diagonalize a ``setup_system`` result; T, Lawson-shifted energies and N_cm as KSHELL.

    ``observables`` (one-body tensors) are taken on the sharded multi-GPU path only, before
    the shards are freed: ``Levels.reduced`` holds their reduced matrix elements. Elsewhere
    the eigenvectors are returned and the caller computes them (``operators``).

    Where the eigenvectors are at hand (not on the sharded multi-GPU path), every level gets
    its isospin ``Levels.isospins`` from ``<T-T+>`` (``isospin``). CoSMo's TT and JJ terms
    (``SystemSetup.tt``, ``jj``) come off each energy again as their expectation values
    (``Levels.term_shift``), so a level is reported at ``<H>`` in its eigenvector, and the
    levels are sorted by it once every shift (with ``--lawson``, ``beta_cm <O>`` too) is off
    (``_subtract_terms``, ``_sort_levels``). The multi-GPU path, whose eigenvectors stay
    sharded, refuses the terms (``ValueError``).
    """
    basis, t = su.basis, dict(su.timings)
    if (su.tt or su.jj) and _multi_gpu(matvec, basis.dim):
        msg = (
            f"CoSMo's TT/JJ terms (TT = {su.tt:g}, JJ = {su.jj:g}) need the eigenvectors to "
            "take the terms off each energy; the multi-GPU path keeps them sharded: run on one "
            "GPU or without the terms"
        )
        raise ValueError(msg)
    lev = _solve_levels(
        basis, su.inter, nev, matvec, solver or SolverOptions(), run or RunOptions(), t, observables
    )
    beta_cm, zv, nv, space = su.beta_cm, su.z_val, su.n_val, su.space
    on_gpu = matvec == "gpu" and basis.dim > DENSE_LIMIT
    t_minus_t_plus: NDArray[np.float64] | None = None
    if lev.vectors is not None:  # not on the sharded multi-GPU path
        try:
            t_t = _expectation(basis, lev.vectors, t_lowering_raising(space), on_gpu)
            lev.isospins = t_from_expectation(t_t, nv - zv)
            t_minus_t_plus = t_t
        except MemoryError as err:  # cupy's OutOfMemoryError is one: keep the solve
            print(f"# WARNING: T not computed ({err})", file=sys.stderr)
    if su.tt or su.jj:
        _subtract_terms(lev, su, t_minus_t_plus)
    if (beta_cm or su.builtin_lawson) and lev.vectors is not None:
        try:
            expect = _expectation(basis, lev.vectors, cm_interaction(space), on_gpu)
        except MemoryError as err:  # cupy's OutOfMemoryError is one: keep the solve
            unshifted = "; the energies are of H + beta_cm O, unshifted" if beta_cm else ""
            print(f"# WARNING: N_cm not computed ({err}){unshifted}", file=sys.stderr)
        else:
            lev.cm_shift = beta_cm * expect  # a built-in term stays in E, as CoSMo
            lev.energies = lev.energies - lev.cm_shift
            lev.n_cm = expect / (zv + nv + space.core_z + space.core_n)  # <O>/A, A with the core
    if su.tt or su.jj:  # every shift is off: sort once, as CoSMo lists the levels
        _sort_levels(lev)
    return lev


def _subtract_terms(
    lev: Levels, su: SystemSetup, t_minus_t_plus: NDArray[np.float64] | None
) -> None:
    """Take CoSMo's TT and JJ terms off each level's energy as their expectation values.

    The solve's operator holds ``TT T-T+ + JJ J^2`` (CoSMo adds ``JJ J-J+ = JJ (J^2 -
    M(M+1))``, a constant apart), so ``TT <T-T+> + JJ <J^2>`` comes off each eigenvalue: the
    reported energy is ``<H>`` in the eigenvector, as the Lawson term's ``beta_cm <O>``.
    ``<J^2> = J (J + 1)`` with the measured (unrounded) J. For a good J and T this is CoSMo's
    ``XSHLJT``, which subtracts ``JJ J(J+1)`` and ``TT [T(T+1) - Tz(Tz+1)]`` with J and T
    rounded; where they are not good (Coulomb breaks isospin), the rounded form would leave
    an error of the order of TT, ``<H>`` none. ``Levels.term_shift`` holds what came off;
    ``solve_system`` then sorts the levels by energy (``_sort_levels``, after the Lawson
    term's shift too), as CoSMo lists them. Without ``<T-T+>`` (T not
    computed for lack of memory) the energies keep the TT term, with a warning:
    ``Levels.tt_kept`` is set and ``term_shift`` holds the JJ term alone.
    """
    if lev.vectors is None:
        msg = "TT/JJ terms need the eigenvectors (refused on the multi-GPU path)"
        raise ValueError(msg)
    shift = np.zeros(len(lev.energies))
    if su.jj:
        shift += su.jj * lev.spins * (lev.spins + 1.0)
    if su.tt:
        if t_minus_t_plus is None:
            print(
                f"# WARNING: T not computed: the energies are of H + {su.tt:g} T-T+",
                file=sys.stderr,
            )
            lev.tt_kept = True
        else:
            shift += su.tt * t_minus_t_plus
    lev.energies = lev.energies - shift
    lev.term_shift = shift


def _sort_levels(lev: Levels) -> None:
    """Sort the levels by energy (after every shift), permuting each per-level array."""
    order = np.argsort(lev.energies, kind="stable")
    lev.energies, lev.spins, lev.residuals = (
        lev.energies[order],
        lev.spins[order],
        lev.residuals[order],
    )
    if lev.vectors is not None:
        lev.vectors = np.ascontiguousarray(lev.vectors[order])
    for name in ("isospins", "n_cm", "cm_shift", "term_shift"):
        values = getattr(lev, name)
        if values is not None:
            setattr(lev, name, values[order])


def device(
    gpu: bool,
) -> tuple[Callable[[OperatorTables], Any], VectorBackend, Callable[[NDArray[np.float64]], Array]]:
    """Return the operator of a set of tables, the vector backend and a host-to-backend copy.

    On the GPU (``gpu``, needs the ``gpu`` extra): ``CudaOperator``, ``CupyBackend`` and
    ``cupy.asarray``; else the CPU kernel's ``OnTheFlyOperator``, ``NumpyBackend`` and
    ``numpy.asarray``. The operator's type is ``Any`` because ``CudaOperator`` needs CuPy.
    """
    if gpu:
        import cupy as cp

        from cosmo_gpu.backend_cuda import CupyBackend
        from cosmo_gpu.onthefly_cuda import CudaOperator

        return CudaOperator, CupyBackend(), cp.asarray
    return OnTheFlyOperator, NumpyBackend(), np.asarray


def _expectation(
    basis: MBasis, vectors: NDArray[np.float64], inter: MSchemeInteraction, gpu: bool
) -> NDArray[np.float64]:
    """``<O>`` of every row of ``vectors`` for an m-scheme operator (on the device if ``gpu``)."""
    make, backend, to_device = device(gpu)
    v = to_device(vectors)
    ov = make(hamiltonian_tables(basis, inter)).matvec(v)
    return backend.to_host(np.einsum("ij,ij->i", v, ov))  # CuPy's einsum for device arrays


def _multi_gpu(matvec: str, dim: int) -> bool:
    """Whether ``_solve_levels`` takes the multi-GPU path (GPU, inside an srun of several tasks)."""
    return matvec == "gpu" and dim > DENSE_LIMIT and slurm_world()[1] > 1


def _solve_levels(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    matvec: str,
    opts: SolverOptions,
    run: RunOptions,
    t: dict[str, float],
    observables: Sequence[Tensor] = (),
) -> Levels:
    """Diagonalize on the chosen path: dense (small), multi-GPU, one GPU or on the fly (CPU).

    On the multi-GPU path ``observables`` are computed from the shards (``Levels.reduced``).
    """
    nev = min(nev, basis.dim)
    gpu = matvec == "gpu"
    multi = _multi_gpu(matvec, basis.dim)
    if not multi and (run.checkpoint is not None or run.resume):
        print(
            "# WARNING: --checkpoint and --resume apply to "
            "multi-GPU runs only (inside an srun step of several tasks); ignored here",
            file=sys.stderr,
        )
    t0 = time.perf_counter()
    if basis.dim <= DENSE_LIMIT:  # every path: H from the tables, diagonalized densely
        Hs = expand_to_csr(hamiltonian_tables(basis, inter))
        t["build_H"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        w, v = sla.eigh(Hs.toarray())
        vecs = np.ascontiguousarray(v[:, :nev].T)
        spins = j_expectation(vecs, jplus_operator(basis), basis.m2)
        t["solve"] = time.perf_counter() - t0
        return Levels(basis, w[:nev], spins, np.zeros(nev), True, 0, t, vecs, Hs)
    if multi:  # eigenvectors stay sharded on the ranks; run.vectors writes the shards
        from cosmo_gpu.distributed_cuda import solve_distributed, solve_with_observables

        if observables:
            lev = solve_with_observables(basis, inter, nev, observables, opts, run)
        else:
            lev = solve_distributed(basis, inter, nev, opts, run)
        lev.timings = t | lev.timings
        return lev
    warn = cliff_warning(nev, opts.block, basis.dim, opts.ncv, opts.n_keep)
    if warn:
        print(f"# WARNING: {warn}", file=sys.stderr)
    t0 = time.perf_counter()
    make, backend, _ = device(gpu)
    H, jop = make(hamiltonian_tables(basis, inter)), make(jplus_tables(basis))
    if gpu:
        import cupy as cp

        cp.cuda.Device().synchronize()
    t["build_tables"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = block_lanczos(H.matvec, basis.dim, nev, backend, opts)
    spins = j_expectation(res.eigenvectors, jop, basis.m2)
    vectors = backend.to_host(res.eigenvectors)
    t["solve"] = time.perf_counter() - t0
    return Levels(
        basis, res.eigenvalues, spins, res.residuals, res.converged, res.n_matvec, t, vectors, H
    )
