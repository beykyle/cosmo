"""Command line: ``cosmo-gpu levels 24Mg sd usdb -n 10``, a ``.snt`` file or a CoSMo XML."""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.center_of_mass import cm_interaction, with_lawson
from cosmo_gpu.cosmo_xml import CosmoSystem, read_cosmo_xml
from cosmo_gpu.distributed import RunOptions, slurm_world
from cosmo_gpu.interaction import MSchemeInteraction, read_interaction, to_mscheme
from cosmo_gpu.lanczos import SolverOptions, block_lanczos, cliff_warning, planned_basis
from cosmo_gpu.modelspace import (
    ModelSpace,
    load_hamiltonian_spec,
    load_model_space,
    parse_nucleus,
)
from cosmo_gpu.one_nucleon import Channel, one_nucleon_strength
from cosmo_gpu.onthefly import (
    OnTheFlyOperator,
    hamiltonian_operator,
    j_expectation,
    jplus_operator,
)
from cosmo_gpu.operator_tables import (
    OperatorTables,
    expand_to_csr,
    hamiltonian_counts,
    hamiltonian_tables,
    jplus_counts,
)
from cosmo_gpu.operators import (
    MatrixCache,
    State,
    Tensor,
    e2,
    expectation,
    m1,
    number,
    spectroscopic_factor,
    tensor_matrix,
    transition_strength,
)
from cosmo_gpu.plan import (
    DEVICES_MIB,
    HOST_BUILD_FACTOR,
    device_total_bytes,
    layout,
    min_gpus,
    option,
    recommend,
    usable_bytes,
)
from cosmo_gpu.snt import read_snt, read_snt_space
from cosmo_gpu.spectroscopy import j2_interaction
from cosmo_gpu.strength import lanczos_strength
from cosmo_gpu.truncation import OccupationRule, make_truncation, parse_hw, parse_rejection

DENSE_LIMIT = 2000
BAD_SPIN_TOL = 1e-4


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
    inter: MSchemeInteraction | None = None  # the m-scheme interaction H was built from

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
        if not self.converged:
            msg = "not all requested states converged; raise --nev or check the residuals"
            raise ValueError(msg)
        j2 = np.rint(2 * self.spins).astype(int)
        bad = np.flatnonzero(np.abs(2 * self.spins - j2) > 2 * BAD_SPIN_TOL)
        if bad.size:
            js = ", ".join(f"level {k + 1}: <J> = {self.spins[k]:.4f}" for k in bad)
            msg = f"levels without good J ({js}); near-degenerate states of different J?"
            raise ValueError(msg)
        return [State(self.vectors[k], self.basis, int(j2[k])) for k in range(len(j2))]


def load_interaction(
    nucleus: str,
    space_name: str | None,
    hamiltonian: str | None,
    snt: Path | None = None,
    cosmo_float32: bool = False,
) -> tuple[ModelSpace, int, int, MSchemeInteraction]:
    """Return the space, valence (Z, N) and m-scheme interaction, from CoSMo names or a .snt."""
    Z, N = parse_nucleus(nucleus)
    if snt is not None:
        if space_name is not None or hamiltonian is not None:
            msg = "give either a CoSMo space and Hamiltonian or a .snt file, not both"
            raise ValueError(msg)
        space = read_snt_space(snt)
        zv, nv = Z - space.core_z, N - space.core_n
        space, from_core = read_snt(snt, zv + nv)
        return space, zv, nv, to_mscheme(from_core)
    if space_name is None or hamiltonian is None:
        msg = "give a CoSMo space and Hamiltonian, or a .snt file"
        raise ValueError(msg)
    space = load_model_space(space_name)
    spec = load_hamiltonian_spec(hamiltonian, space_name)
    zv, nv = Z - space.core_z, N - space.core_n
    inter = to_mscheme(read_interaction(spec, space, zv + nv, cosmo_float32))
    return space, zv, nv, _attribute_lawson(inter, space, spec.lawson)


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
            stacklevel=3,
        )
    return with_lawson(inter, space, beta)


def _levels_multi_gpu(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    opts: SolverOptions,
    t: dict[str, float],
    run: RunOptions,
) -> Levels:
    """One GPU per Slurm task; eigenvectors stay sharded on the ranks (``vectors`` is None).

    With ``run.vectors`` each rank writes its shard there (``distributed_cuda``).
    """
    from cosmo_gpu.distributed_cuda import solve_distributed

    r = solve_distributed(basis, inter, nev, opts, run)
    t |= r.timings
    return Levels(basis, r.energies, r.spins, r.residuals, r.converged, r.n_matvec, t, info=r.info)


def _window_start(
    basis: MBasis, inter: MSchemeInteraction, opts: SolverOptions, gpu: bool
) -> NDArray[np.float64] | None:
    """Return the start block embedded from ``opts.start_hw`` (None without one)."""
    if not opts.warm_start or basis.dim <= DENSE_LIMIT:  # dense solves need no start
        return None
    from cosmo_gpu.start_vectors import window_start

    vecs, pos = window_start(basis, inter, opts.start_hw, opts.block, gpu, opts.start_rejections)
    start = np.zeros((opts.block, basis.dim))
    start[: vecs.shape[0], pos] = vecs
    return start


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


def setup_system(
    nucleus: str,
    space_name: str | None,
    hamiltonian: str | None,
    parity: int | None = None,
    m2: int | None = None,
    *,
    cosmo_float32: bool = False,
    hw: tuple[int, int] | None = None,
    rejections: tuple[str, ...] = (),
    snt: Path | None = None,
    system: CosmoSystem | None = None,
    beta_cm: float = 0.0,
) -> SystemSetup:
    """Interaction, Lawson terms, truncation and basis of one system (``compute_levels``).

    Raises
    ------
    ValueError
        For conflicting inputs, a second Lawson term, a mixed-parity space without a parity,
        or an empty basis.
    """
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    rules: tuple[OccupationRule, ...]
    if system is not None:
        if space_name or hamiltonian or snt or hw or rejections:
            msg = "a CoSMo system file sets the space, Hamiltonian and truncations itself"
            raise ValueError(msg)
        space, zv, nv = system.space, system.z_val, system.n_val
        coupled = read_interaction(system.hamiltonian, space, zv + nv, cosmo_float32)
        inter = _attribute_lawson(to_mscheme(coupled), space, system.hamiltonian.lawson)
        builtin = system.hamiltonian.builtin_lawson
        parity = system.parity if parity is None else parity
        m2 = system.m2 if m2 is None else m2
        hw, rules = system.hw, system.occupation
    else:
        space, zv, nv, inter = load_interaction(
            nucleus, space_name, hamiltonian, snt, cosmo_float32
        )
        rules = tuple(parse_rejection(r, space) for r in rejections)
        builtin = 0.0
        if snt is None and hamiltonian is not None and space_name is not None:
            builtin = load_hamiltonian_spec(hamiltonian, space_name).builtin_lawson
    if beta_cm and builtin:
        msg = (
            f"the Hamiltonian already carries a Lawson term (beta_cm = {builtin:g} MeV); "
            "--lawson would add a second one"
        )
        raise ValueError(msg)
    if beta_cm:
        inter = with_lawson(inter, space, beta_cm)
    t["interaction"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    trunc = make_truncation(space, zv, nv, hw, rules) if (hw or rules) else None
    if parity is None and len(set(space.orbit_parity.tolist())) > 1:
        msg = f"valence space {space.name} mixes parities: give parity +1 or -1 (--parity)"
        raise ValueError(msg)
    basis = build_basis(space, zv, nv, m2, parity, trunc)
    if basis.dim == 0:
        msg = "the basis is empty: this parity/truncation admits no configuration"
        raise ValueError(msg)
    t["basis"] = time.perf_counter() - t0

    return SystemSetup(space, zv, nv, inter, basis, builtin, beta_cm, t)


def compute_levels(
    nucleus: str,
    space_name: str | None,
    hamiltonian: str | None,
    nev: int = 10,
    parity: int | None = None,
    m2: int | None = None,
    *,
    cosmo_float32: bool = False,
    hw: tuple[int, int] | None = None,
    rejections: tuple[str, ...] = (),
    snt: Path | None = None,
    system: CosmoSystem | None = None,
    matvec: str = "auto",
    solver: SolverOptions | None = None,
    run: RunOptions | None = None,
    beta_cm: float = 0.0,
) -> Levels:
    """Build the basis and H, then diagonalize (dense below ``DENSE_LIMIT``).

    ``matvec`` is "otf" (operator tables and the on-the-fly CPU kernel; H is never stored),
    "gpu" (the same tables on the GPU, Lanczos on the device; needs the ``gpu`` extra) or
    "auto" (the CPU kernel). Up to ``DENSE_LIMIT`` states H is built as a matrix and
    diagonalized densely on every path.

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
    the eigenvectors are at hand (not on several GPUs, where the raw ``E`` is returned). A
    Hamiltonian that already carries a Lawson term (CoSMo's psdpf with ``com.int``, or a
    ``Lawson`` attribute) refuses ``beta_cm``; its levels get ``n_cm`` with ``E`` unshifted,
    as CoSMo reports them.
    """
    if matvec not in ("auto", "otf", "gpu"):
        msg = f"matvec must be 'auto', 'otf' or 'gpu', not {matvec!r}"
        raise ValueError(msg)
    su = setup_system(
        nucleus,
        space_name,
        hamiltonian,
        parity,
        m2,
        cosmo_float32=cosmo_float32,
        hw=hw,
        rejections=rejections,
        snt=snt,
        system=system,
        beta_cm=beta_cm,
    )
    return solve_system(su, nev, matvec, solver, run)


def solve_system(
    su: SystemSetup,
    nev: int,
    matvec: str = "auto",
    solver: SolverOptions | None = None,
    run: RunOptions | None = None,
) -> Levels:
    """Diagonalize a ``setup_system`` result; Lawson-shifted energies and N_cm as KSHELL."""
    basis, t = su.basis, dict(su.timings)
    lev = _solve_levels(
        basis, su.inter, nev, matvec, solver or SolverOptions(), run or RunOptions(), t
    )
    beta_cm, zv, nv, space = su.beta_cm, su.z_val, su.n_val, su.space
    lev.inter = su.inter
    if (beta_cm or su.builtin_lawson) and lev.vectors is not None:
        try:
            expect = _cm_expectation(
                basis, lev.vectors, matvec == "gpu" and basis.dim > DENSE_LIMIT
            )
        except MemoryError as err:  # cupy's OutOfMemoryError is one: keep the solve
            if beta_cm:
                raise
            print(f"# WARNING: N_cm not computed ({err})", file=sys.stderr)
            return lev
        lev.energies = lev.energies - beta_cm * expect  # a built-in term stays in E, as CoSMo
        lev.n_cm = expect / (zv + nv + space.core_z + space.core_n)  # <O>/A, A with the core
    return lev


def _cm_expectation(basis: MBasis, vectors: NDArray[np.float64], gpu: bool) -> NDArray[np.float64]:
    """``<O>`` of every row of ``vectors`` (on the device when the solve was)."""
    if gpu:
        import cupy as cp

        from cosmo_gpu.onthefly_cuda import hamiltonian_cuda

        v = cp.asarray(vectors)
        ov = hamiltonian_cuda(basis, cm_interaction(basis.space)).matvec(v)
        return np.asarray(cp.asnumpy(cp.einsum("ij,ij->i", v, ov)), dtype=np.float64)
    o = hamiltonian_operator(basis, cm_interaction(basis.space))
    return np.asarray(np.einsum("ij,ij->i", vectors, o.matvec(vectors)), dtype=np.float64)


def _solve_levels(
    basis: MBasis,
    inter: MSchemeInteraction,
    nev: int,
    matvec: str,
    opts: SolverOptions,
    run: RunOptions,
    t: dict[str, float],
) -> Levels:
    """Diagonalize on the chosen path: dense (small), multi-GPU, one GPU or on the fly (CPU)."""
    nev = min(nev, basis.dim)
    gpu = matvec == "gpu"
    multi = gpu and basis.dim > DENSE_LIMIT and slurm_world()[1] > 1  # srun, several tasks
    if not multi and run != RunOptions(vectors=run.vectors, checkpoint_every=run.checkpoint_every):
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
    if multi:
        return _levels_multi_gpu(basis, inter, nev, opts, t, run)
    warn = cliff_warning(nev, opts.block, basis.dim, opts.ncv, opts.n_keep)
    if warn:
        print(f"# WARNING: {warn}", file=sys.stderr)
    t0 = time.perf_counter()
    start = _window_start(basis, inter, opts, gpu)  # before H's tables take device memory
    if start is not None:
        t["start"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    H: Any
    jop: Any
    backend: VectorBackend
    if gpu:
        import cupy as cp

        from cosmo_gpu.backend_cupy import CupyBackend
        from cosmo_gpu.onthefly_cuda import hamiltonian_cuda, jplus_cuda

        H, jop, backend = hamiltonian_cuda(basis, inter), jplus_cuda(basis), CupyBackend()
        cp.cuda.Device().synchronize()
    else:
        H, jop, backend = hamiltonian_operator(basis, inter), jplus_operator(basis), NumpyBackend()
    t["build_tables"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = block_lanczos(
        H.matvec,
        basis.dim,
        nev,
        backend,
        opts,
        start=None if start is None else backend.from_host(start),
    )
    spins = j_expectation(res.eigenvectors, jop, basis.m2)
    vectors = backend.to_host(res.eigenvectors)
    t["solve"] = time.perf_counter() - t0
    return Levels(
        basis, res.eigenvalues, spins, res.residuals, res.converged, res.n_matvec, t, vectors, H
    )


def _format_j(j: float) -> str:
    j2 = round(2 * j)
    if abs(2 * j - j2) > 2 * BAD_SPIN_TOL:
        return f"{j:.3f}?"
    return str(j2 // 2) if j2 % 2 == 0 else f"{j2}/2"


def _system_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("space", nargs="?", help="CoSMo valence space, e.g. sd")
    p.add_argument("hamiltonian", nargs="?", help="CoSMo Hamiltonian name, e.g. usdb")
    p.add_argument("--snt", type=Path, default=None, help="KSHELL .snt file instead")
    p.add_argument("-n", "--nev", type=int, default=10)
    p.add_argument("--parity", type=int, choices=(-1, 1), default=None)
    p.add_argument(
        "--hw",
        type=parse_hw,
        default=None,
        metavar="MIN:MAX",
        help="oscillator quanta above the lowest configuration, e.g. 1:1",
    )
    p.add_argument(
        "--rejection",
        action="append",
        default=[],
        metavar="ORBS:TYPE:NMIN:NMAX",
        help="occupation window, e.g. 0f5,1p3,1p1:pn:0:4 (repeatable)",
    )
    p.add_argument(
        "--lawson",
        type=float,
        default=0.0,
        metavar="BETA_CM",
        help="add the Lawson term BETA_CM * (A H_cm / hw - 3A/2), BETA_CM in MeV as KSHELL's "
        "beta_cm (= beta hw / A; Gloeckner-Lawson beta = 10 with hw = 41 A^-1/3 is "
        "410 A^-4/3); an inert core is folded in as KSHELL does",
    )
    p.add_argument(
        "--cosmo-float32",
        action="store_true",
        help="round interaction-file numbers to single precision, as CoSMo does",
    )


def _solver_args(p: argparse.ArgumentParser) -> None:
    """Options of the eigensolver, shared by every subcommand."""
    p.add_argument(
        "--m2",
        type=int,
        default=None,
        help="doubled total M (default 0 or 1: every J; J < |M| is absent at larger M)",
    )
    p.add_argument(
        "--matvec",
        choices=("auto", "otf", "gpu"),
        default="auto",
        help="H on the fly from tables on the CPU (auto, otf) or the GPU (gpu)",
    )
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--ncv", type=int, default=None, help="Lanczos basis size before a restart")
    p.add_argument("--n-keep", type=int, default=None, help="Ritz vectors kept at a restart")
    p.add_argument(
        "--criterion",
        choices=("residual", "eigenvalue"),
        default="residual",
        help="residual: |Hy - θy| <= tol max(1,|θ|); eigenvalue: Ritz values change < tol "
        "between steps (KSHELL's test, for like-for-like comparisons)",
    )
    p.add_argument(
        "--start-hw",
        type=parse_hw,
        default=None,
        metavar="MIN:MAX",
        help="start Lanczos from the lowest states of this smaller ħω window (e.g. 1:1)",
    )
    p.add_argument(
        "--start-rejection",
        action="append",
        default=[],
        metavar="ORBS:TYPE:NMIN:NMAX",
        help="start from the lowest states of this smaller occupation truncation (repeatable; "
        "with or without --start-hw)",
    )
    p.add_argument(
        "--max-restarts",
        type=int,
        default=1000,
        help="give up (unconverged) after this many thick restarts; counted across resumes",
    )


def _solver_options(args: argparse.Namespace) -> SolverOptions:
    return SolverOptions(
        block=args.block,
        tol=args.tol,
        ncv=args.ncv,
        n_keep=args.n_keep,
        criterion=args.criterion,
        start_hw=args.start_hw,
        start_rejections=tuple(args.start_rejection),
        max_restarts=args.max_restarts,
    )


def _operator_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--op", choices=("E2", "M1"), default="E2")
    p.add_argument(
        "--charges", default="1.5,0.5", help="E2 effective charges e_p,e_n (default 1.5,0.5)"
    )
    p.add_argument(
        "--g",
        default="1,5.5857,0,-3.82608",
        help="M1 g factors gl_p,gs_p,gl_n,gs_n (default free nucleons)",
    )
    p.add_argument("--b", type=float, default=1.0, help="oscillator length in fm (E2 units)")


def _system_for(
    args: argparse.Namespace, nucleus: str, parity: int | None = None, final: bool = False
) -> SystemSetup:
    """Set up ``nucleus`` with the command's options (interaction, Lawson, basis).

    ``final`` marks the A +- 1 nucleus of sf and transfer, whose window is ``--final-hw`` when
    given and whose 2M is whichever of ``--m2`` +- 1 has the smaller |M| (one nucleon connects
    the two bases either way; the smaller |M| keeps the most final J, since a basis at M lacks
    every J < |M|).
    """
    m2 = args.m2
    hw = args.hw
    if final:
        m2 = None if args.m2 is None else min(args.m2 + 1, args.m2 - 1, key=lambda x: (abs(x), -x))
        hw = getattr(args, "final_hw", None) or args.hw
    return setup_system(
        nucleus,
        args.space,
        args.hamiltonian,
        args.parity if parity is None else parity,
        m2,
        hw=hw,
        rejections=tuple(args.rejection),
        snt=args.snt,
        cosmo_float32=args.cosmo_float32,
        beta_cm=args.lawson,
    )


def _levels_for(
    args: argparse.Namespace,
    nucleus: str,
    parity: int | None = None,
    final: bool = False,
    nev: int | None = None,
) -> Levels:
    """Return the levels of ``nucleus`` with the command's options (see ``_system_for``)."""
    su = _system_for(args, nucleus, parity, final)
    return solve_system(su, args.nev if nev is None else nev, args.matvec, _solver_options(args))


def _operator(args: argparse.Namespace, lev: Levels) -> tuple[Tensor, float, str]:
    space = lev.basis.space
    if args.op == "E2":
        ep, en = (float(x) for x in args.charges.split(","))
        unit = "e^2 b^4" if args.b == 1.0 else "e^2 fm^4"
        return e2(space, ep, en), args.b**4, unit
    glp, gsp, gln, gsn = (float(x) for x in args.g.split(","))
    return m1(space, glp, gsp, gln, gsn), 1.0, "mu_N^2"


def _label(s: State, k: int, states: list[State], parity: int) -> str:
    idx = sum(1 for q in states[: k + 1] if q.j2 == s.j2)
    js = str(s.j2 // 2) if s.j2 % 2 == 0 else f"{s.j2}/2"
    return f"{js}{'+' if parity > 0 else '-'}({idx})"


def _states_or_report(lev: Levels) -> list[State] | None:
    """Return the levels as states, or None after printing why they cannot be used."""
    try:
        return lev.states()
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return None


def _cmd_transitions(args: argparse.Namespace) -> int:
    lev = _levels_for(args, args.nucleus)
    op, scale, unit = _operator(args, lev)
    states = _states_or_report(lev)
    if states is None:
        return 1
    cache = MatrixCache()
    print(f"# {args.nucleus} B({args.op}) in {unit}, i -> f among the lowest {len(states)} levels")
    for a, si in enumerate(states):
        for b, sf_ in enumerate(states):
            bval = transition_strength(op, si, sf_, cache) * scale
            if bval > 0.0:
                li = _label(si, a, states, lev.basis.parity)
                lf = _label(sf_, b, states, lev.basis.parity)
                print(f"{li:>8} -> {lf:<8} {bval:14.6f}")
    return 0


def _final_parities(args: argparse.Namespace, li: Levels) -> list[int]:
    """Return the final parities: ``--final-parity``, else those one added nucleon can reach.

    Adding a nucleon in an orbit of parity p multiplies the parity by p: both in a mixed-parity
    space, the initial parity in an even-parity shell (sd), the opposite one in an odd-parity
    shell (p, fp).
    """
    if args.final_parity is not None:
        return [args.final_parity]
    return sorted({li.basis.parity * int(p) for p in li.basis.space.orbit_parity.tolist()})


def _cmd_sf(args: argparse.Namespace) -> int:
    li = _levels_for(args, args.nucleus)
    si = _states_or_report(li)
    if si is None:
        return 1
    space = li.basis.space
    finals: list[tuple[Levels, list[State]]] = []
    for par in _final_parities(args, li):
        try:
            lf = _levels_for(args, args.final, par, final=True)
        except ValueError as err:  # empty basis for this parity
            print(f"# final parity {par:+d}: {err}")
            continue
        sfs = _states_or_report(lf)
        if sfs is None:
            return 1
        finals.append((lf, sfs))
    if not finals:
        print("error: no final states", file=sys.stderr)
        return 1
    lf0 = finals[0][0]
    dz = lf0.basis.protons.n_particles - li.basis.protons.n_particles
    dn = lf0.basis.neutrons.n_particles - li.basis.neutrons.n_particles
    if (dz, dn) not in ((1, 0), (0, 1)):
        print("final nucleus must have one proton or one neutron more", file=sys.stderr)
        return 2
    proton = dz == 1
    print(f"# S = |<f||a+_j||i>|^2/(2J_f+1), {'proton' if proton else 'neutron'} added")
    caches = [MatrixCache() for _ in range(space.n_orbits)]
    for a, i in enumerate(si):
        for lf, sfs in finals:
            for b, f in enumerate(sfs):
                for orb in range(space.n_orbits):
                    val = spectroscopic_factor(space, orb, proton, i, f, caches[orb])
                    if val > 1e-12:
                        print(
                            f"{_label(i, a, si, li.basis.parity):>8} -> "
                            f"{_label(f, b, sfs, lf.basis.parity):<8} "
                            f"{space.orbits[orb].name:>4} {val:10.6f}"
                        )
    return 0


def _cmd_strength(args: argparse.Namespace) -> int:
    lev = _levels_for(args, args.nucleus)
    op, scale, unit = _operator(args, lev)
    states = _states_or_report(lev)
    if states is None:
        return 1
    g = states[0]
    pivot = tensor_matrix(op, 0, lev.basis, lev.basis) @ g.vector
    st = lanczos_strength(
        lev.matvec,
        np.ascontiguousarray(pivot[None, :]),
        args.steps,
        NumpyBackend(),
    )
    if g.j2 == 0:
        # one final J (= k); by rotational invariance B = (2k + 1) |<f 0|T_0|i 0>|^2
        scale *= op.k2 + 1
        note = f"B({args.op}) to J = {op.k2 // 2}"
    else:
        note = "|<f M|T_0|i M>|^2 at the run's M, summed over final J"
    print(f"# {args.nucleus} {args.op} strength from the ground state: {note}, {unit}")
    print(f"# total {st.norm2 * scale:.6f} over {st.n_steps} Lanczos steps")
    print(f"# {'E (MeV)':>12} {'Ex':>10} {'weight':>14}")
    for e, w in zip(st.energies, st.weights, strict=True):
        print(f"  {e:12.4f} {e - lev.energies[0]:10.4f} {w * scale:14.6f}")
    return 0


MatVecFn = Callable[[Any], Any]


def _device_ops(
    gpu: bool,
    src: MBasis,
    dst: MBasis,
    inter: MSchemeInteraction,
    h_op: OnTheFlyOperator | Array | None = None,
) -> tuple[
    VectorBackend, Callable[[OperatorTables], MatVecFn], MatVecFn, MatVecFn, MatVecFn, MatVecFn
]:
    """Return the backend, an operator factory, H and J^2 on dst, J^2 on src, a copier.

    ``h_op`` is H on ``dst`` already built (the final solve's operator, same device): reused
    instead of building its tables a second time.
    """
    if gpu:
        import cupy as cp

        from cosmo_gpu.backend_cupy import CupyBackend
        from cosmo_gpu.onthefly_cuda import CudaOperator, hamiltonian_cuda

        def op(b: MBasis, i: MSchemeInteraction) -> MatVecFn:
            return hamiltonian_cuda(b, i).matvec

        factory: Callable[[OperatorTables], MatVecFn] = lambda t: CudaOperator(t).matvec  # noqa: E731
        backend: VectorBackend = CupyBackend()
        copy: MatVecFn = cp.asarray
    else:

        def op(b: MBasis, i: MSchemeInteraction) -> MatVecFn:
            return hamiltonian_operator(b, i).matvec

        factory = lambda t: OnTheFlyOperator(t).matvec  # noqa: E731
        backend = NumpyBackend()
        copy = np.asarray
    j2i = j2_interaction(dst.space)
    h = h_op.matvec if h_op is not None else op(dst, inter)
    return backend, factory, h, op(dst, j2i), op(src, j2i), copy


def _cmd_transfer(args: argparse.Namespace) -> int:
    """One-nucleon addition or removal strength from the lowest states (``one_nucleon``).

    Every final parity one nucleon can reach is done in turn (``--final-parity`` picks one).
    """
    li = _levels_for(args, args.nucleus, nev=max(args.initial, 1))
    si = _states_or_report(li)
    if si is None:
        return 1
    si = si[: args.initial]
    src = li.basis
    z, n = parse_nucleus(args.final)
    dz = z - src.space.core_z - src.protons.n_particles
    dn = n - src.space.core_n - src.neutrons.n_particles
    if abs(dz) + abs(dn) != 1:
        print("the final nucleus must differ by one nucleon", file=sys.stderr)
        return 2
    proton, add = dz != 0, dz + dn > 0
    parities = (
        [args.final_parity]
        if args.final_parity is not None
        else sorted({src.parity * int(p) for p in src.space.orbit_parity.tolist()})
    )
    done = 0
    for par in parities:
        try:
            su = _system_for(args, args.final, par, final=True)
        except ValueError as err:  # no basis at this parity and window
            if "basis is empty" not in str(err):
                raise
            print(f"# final parity {par:+d}: {err}")
            continue
        # the final nucleus is solved only for resolved states; its H is then reused
        lf = (
            solve_system(su, args.resolved, args.matvec, _solver_options(args))
            if args.resolved
            else None
        )
        sfin = _states_or_report(lf) if lf is not None else []
        if sfin is None:
            return 1
        dst = su.basis
        reuse = lf.H if lf is not None and not isinstance(lf.H, sp.csr_matrix) else None
        backend, apply, h, j2, j2_src, to_dev = _device_ops(
            args.matvec == "gpu", src, dst, su.inter, reuse
        )
        chans = one_nucleon_strength(
            src,
            dst,
            proton,
            to_dev(np.array([st.vector for st in si])),
            np.array([st.j2 for st in si]),
            apply,
            h,
            j2,
            backend,
            initial_j2_matvec=j2_src,
            n_steps=args.steps,
            final=to_dev(np.array([st.vector for st in sfin])) if sfin else None,
            final_j2=np.array([st.j2 for st in sfin]) if sfin else None,
        )
        print(f"# final parity {par:+d}")
        _print_transfer(args, chans, si, li, sfin, lf, dst.parity, proton, add)
        done += 1
    if not done:
        print("error: no final states", file=sys.stderr)
        return 1
    return 0


def _print_transfer(
    args: argparse.Namespace,
    chans: list[Channel],
    si: list[State],
    li: Levels,
    sfin: list[State],
    lf: Levels | None,
    parity_f: int,
    proton: bool,
    add: bool,
) -> None:
    space = li.basis.space
    if lf is None:
        print("# --resolved 0: the final nucleus is not solved; E are absolute energies")
    what = f"{'proton' if proton else 'neutron'} {'added' if add else 'removed'}"
    rule = "(2j+1) - n_j" if add else "n_j"
    print(f"# {args.nucleus} -> {args.final}, one {what}")
    heavy = "J_f" if add else "J_i"  # S is normalized by the heavier nucleus's 2J + 1
    print(f"# G = |<f||T||i>|^2 / (2J_i+1), summed over f: {rule}; S = |<f||T||i>|^2/(2{heavy}+1)")
    if not add:
        print("# removal: <f||a~_j||i> = -(-1)^(j + J_i - J_f) <i||a+_j||f>, S as for adding to f")
    for a, st in enumerate(si):
        lab_i = _label(st, a, si, li.basis.parity)
        for orb in sorted({c.orbit for c in chans}):
            cs = [c for c in chans if c.initial == a and c.orbit == orb]
            if not cs:
                continue
            n_j = expectation(number(space, orb, proton), st)
            want = space.orbits[orb].j2 + 1 - n_j if add else n_j
            got = sum(c.total for c in cs) / (st.j2 + 1)
            shown = "incomplete at this M" if np.isnan(got) else f"{got:.10f}"
            print(f"{lab_i:>8} {space.orbits[orb].name:>4}  sum G {shown}  (rule {want:.10f})")
            for c in cs:
                _print_channel(c, st, sfin, lf, parity_f, add)


def _print_channel(
    c: Channel, st: State, sfin: list[State], lf: Levels | None, parity_f: int, add: bool
) -> None:
    e0 = float(lf.energies[0]) if lf is not None else 0.0  # Ex from the final ground state
    j = f"{c.jf2 // 2}" if c.jf2 % 2 == 0 else f"{c.jf2}/2"
    if np.isnan(c.scale):
        print(
            f"           J_f = {j:<5} not measurable at this M (J_f < |M_f| or a vanishing 3j "
            "factor): rerun with another --m2 for this J_f"
        )
        return
    print(
        f"           J_f = {j:<5} total G {c.total / (st.j2 + 1):12.8f}"
        f"  not in the resolved states {c.remainder / (st.j2 + 1):12.8f}"
    )
    for b, f in enumerate(sfin):
        if lf is not None and f.j2 == c.jf2 and abs(c.resolved[b]) > 1e-8:
            print(
                f"             {_label(f, b, sfin, parity_f):<8} "
                f"Ex {lf.energies[b] - e0:9.4f}  "
                f"S {c.resolved[b] ** 2 / ((f.j2 if add else st.j2) + 1):10.6f}"
            )
    if c.strength is not None:
        for e, w in zip(c.strength.energies, c.strength.weights, strict=True):
            if w * c.scale > 1e-8:
                ex = e - e0  # with --lawson: of H + beta_cm O
                tag = "Ex" if lf is not None else "E "
                print(f"             {tag} {ex:11.4f}  G {w * c.scale / (st.j2 + 1):12.8f}")


def _transfer_parser(sub: Any) -> None:  # noqa: ANN401 (argparse's private subparsers type)
    tr = sub.add_parser(
        "transfer",
        allow_abbrev=False,
        help="one-nucleon addition or removal strength, resolved and as strength functions",
    )
    tr.add_argument("nucleus", help="initial nucleus (A)")
    tr.add_argument("final", help="final nucleus (A + 1 or A - 1)")
    _system_args(tr)
    _solver_args(tr)
    tr.add_argument("--final-parity", type=int, choices=(-1, 1), default=None)
    tr.add_argument(
        "--final-hw", type=parse_hw, default=None, metavar="MIN:MAX", help="default: --hw"
    )
    tr.add_argument("--initial", type=int, default=1, help="initial states (lowest)")
    tr.add_argument("--resolved", type=int, default=10, help="lowest final states resolved")
    tr.add_argument("--steps", type=int, default=0, help="Lanczos steps per strength function")
    tr.set_defaults(func=_cmd_transfer)


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``cosmo-gpu`` command."""
    parser = argparse.ArgumentParser(prog="cosmo-gpu", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    lv = sub.add_parser("levels", allow_abbrev=False, help="lowest levels of a nucleus")
    lv.add_argument("nucleus", help="e.g. 24Mg, or a CoSMo system file ending in .xml")
    lv.set_defaults(func=lambda a: _cmd_levels(a, parser))
    _system_args(lv)
    lv.add_argument("--system", default=None, help="system name in a multi-system CoSMo XML")
    _solver_args(lv)
    lv.add_argument(
        "--vectors",
        type=Path,
        default=None,
        metavar="DIR",
        help="write the eigenvectors here (multi-GPU: one shard per rank plus layout.npz)",
    )
    lv.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        metavar="DIR",
        help="multi-GPU: save the solver state at a restart every --checkpoint-every seconds",
    )
    lv.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    lv.add_argument(
        "--checkpoint-every",
        type=float,
        default=3600.0,
        metavar="SECONDS",
        help="multi-GPU: save at the first restart after this many seconds (default 3600)",
    )

    tr = sub.add_parser(
        "transitions", allow_abbrev=False, help="B(E2) or B(M1) among the lowest levels"
    )
    tr.add_argument("nucleus")
    _system_args(tr)
    _solver_args(tr)
    _operator_args(tr)
    tr.set_defaults(func=_cmd_transitions)

    sf = sub.add_parser(
        "sf", allow_abbrev=False, help="spectroscopic factors for adding one nucleon"
    )
    sf.add_argument("nucleus", help="initial nucleus (A)")
    sf.add_argument("final", help="final nucleus (A + 1)")
    _system_args(sf)
    _solver_args(sf)
    sf.set_defaults(func=_cmd_sf)
    sf.add_argument(
        "--final-parity",
        type=int,
        choices=(-1, 1),
        default=None,
        help="parity of the A+1 states (default: both in mixed-parity spaces, else --parity)",
    )

    _transfer_parser(sub)
    _plan_parser(sub, parser)

    stp = sub.add_parser(
        "strength", allow_abbrev=False, help="Lanczos strength function from the ground state"
    )
    stp.add_argument("nucleus")
    _system_args(stp)
    _solver_args(stp)
    _operator_args(stp)
    stp.set_defaults(func=_cmd_strength)
    stp.add_argument("--steps", type=int, default=100)
    args = parser.parse_args(argv)
    if slurm_world()[1] > 1:  # every rank would run the whole command otherwise
        if args.command != "levels":
            parser.error(f"{args.command} runs as one task; only levels runs on several GPUs")
        if args.matvec != "gpu":
            parser.error("several tasks in this srun step: use --matvec gpu (one per GPU)")
    try:  # bad input (space, Hamiltonian, parity, truncation, file) is a usage error: exit 2
        return int(args.func(args))
    except (ValueError, FileNotFoundError, NotImplementedError) as e:
        parser.error(str(e))


def _plan_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], parser: argparse.ArgumentParser
) -> None:
    pl = sub.add_parser(
        "plan",
        allow_abbrev=False,
        help="predict device memory and fit a levels run to GPUs (no tables are built)",
    )
    pl.add_argument("nucleus", help="e.g. 56Ni, or a CoSMo system file ending in .xml")
    _system_args(pl)
    pl.add_argument("--system", default=None, help="system name in a multi-system CoSMo XML")
    pl.add_argument("--m2", type=int, default=None, help="twice the total M (default lowest)")
    pl.add_argument("--block", type=int, default=4, help="Lanczos block size (default 4)")
    pl.add_argument("--ncv", type=int, default=None, help="Lanczos basis size (default: solver's)")
    pl.add_argument("--n-keep", type=int, default=None, help="Ritz vectors kept at a restart")
    pl.add_argument(
        "--gpus",
        default="1,2,4,8",
        metavar="N[,N...]",
        help="GPU counts to plan for (default 1,2,4,8)",
    )
    dev = pl.add_mutually_exclusive_group()
    dev.add_argument(
        "--device",
        default="h200",
        choices=sorted(DEVICES_MIB),
        help="GPU model, for its memory (default h200)",
    )
    dev.add_argument(
        "--gpu-mem",
        type=float,
        default=None,
        metavar="GB",
        help="memory per GPU in GB (10^9 bytes; nvidia-smi --query-gpu=memory.total)",
    )
    pl.set_defaults(func=lambda a: _cmd_plan(a, parser))


def _cmd_plan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Print, per GPU count, the device memory of the requested setting and a recommendation."""
    try:
        gpus = sorted({int(x) for x in args.gpus.split(",") if x.strip()})
    except ValueError:
        parser.error(f"--gpus takes comma-separated counts, not {args.gpus!r}")
    if not gpus or min(gpus) < 1:
        parser.error("--gpus needs positive counts")
    total = args.gpu_mem * 1e9 if args.gpu_mem is not None else device_total_bytes(args.device)
    t0 = time.perf_counter()
    su = setup_system(
        args.nucleus,
        args.space,
        args.hamiltonian,
        args.parity,
        args.m2,
        cosmo_float32=args.cosmo_float32,
        hw=args.hw,
        rejections=tuple(args.rejection),
        snt=args.snt,
        system=_levels_system(args, parser),
        beta_cm=args.lawson,
    )
    dim, nev = su.basis.dim, min(args.nev, su.basis.dim)
    secs = time.perf_counter() - t0
    print(f"# {args.nucleus}: D = {dim:,} in {su.basis.n_blocks:,} blocks ({secs:.1f} s)")
    if dim <= DENSE_LIMIT:
        print(f"# D <= {DENSE_LIMIT}: solved densely on the host; nothing to fit")
        return 0
    t0 = time.perf_counter()
    h = hamiltonian_counts(su.basis, su.inter)
    j = jplus_counts(su.basis)
    host = sum(h.nbytes().values())
    print(
        f"# H tables {host / 1e9:.2f} GB ({h.n_tasks:,} tasks), counted in "
        f"{time.perf_counter() - t0:.1f} s; every rank builds them on the host: about "
        f"{HOST_BUILD_FACTOR * host / 1e9:.1f} GB of host memory per rank at the build"
    )
    label = f"{args.gpu_mem:g} GB" if args.gpu_mem is not None else f"{args.device}"
    print(
        f"# per GPU: {label}, {total / 1e9:.1f} GB, of which {usable_bytes(total) / 1e9:.1f} GB "
        f"usable (CUDA context and the solver's margin of 4 GB + 4% kept free)"
    )
    try:
        ncv0, kept0 = planned_basis(nev, args.block, dim, args.ncv, args.n_keep)
    except ValueError as err:
        parser.error(str(err))
    print(f"# requested: {nev} states, block {args.block}, ncv {ncv0}, {kept0} kept at restart")
    print("#  GPUs  tables/GPU  vector/GPU  peak/GPU  fits  recommendation")
    for n in gpus:
        lay = layout(h, j, n)
        req = option(lay, total, nev, dim, args.block, args.ncv, args.n_keep)
        rec = recommend(lay, total, nev, dim, args.block)
        if req.fits and not req.stall:
            advice = "as requested"
        elif rec is None:
            advice = "does not fit: more GPUs"
        else:
            advice = (
                f"--block {rec.block} --ncv {rec.ncv} ({rec.kept} kept): "
                f"{rec.peak_bytes / 1e9:.1f} GB"
            )
        print(
            f"   {n:4d}  {lay.table_bytes.max() / 1e9:7.2f} GB  {8 * lay.max_width / 1e9:7.2f} GB"
            f"  {req.peak_bytes / 1e9:6.1f} GB  {'yes' if req.fits else 'no ':>4}  {advice}"
        )
        if req.fits and req.stall:
            print(f"#        requested setting fits but stalls: {req.stall}")
    need = min_gpus(h, j, total, nev, args.block, args.ncv, args.n_keep)
    print(
        f"# the requested setting needs at least {need} GPU(s)"
        if need is not None
        else "# the requested setting does not fit on up to 64 GPUs"
    )
    return 0


def _levels_system(args: argparse.Namespace, parser: argparse.ArgumentParser) -> CosmoSystem | None:
    """Check the option combinations of ``levels``; return the CoSMo system file's contents."""
    if getattr(args, "resume", False) and args.checkpoint is None:
        parser.error("--resume needs --checkpoint DIR")
    if args.nucleus.endswith(".xml"):
        return read_cosmo_xml(Path(args.nucleus), args.system)
    if args.system is not None:
        parser.error("--system needs a CoSMo XML file")
    return None


def _cmd_levels(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    system = _levels_system(args, parser)
    lev = compute_levels(
        args.nucleus,
        args.space,
        args.hamiltonian,
        args.nev,
        args.parity,
        args.m2,
        cosmo_float32=args.cosmo_float32,
        hw=args.hw,
        rejections=tuple(args.rejection),
        snt=args.snt,
        system=system,
        matvec=args.matvec,
        solver=_solver_options(args),
        beta_cm=args.lawson,
        run=RunOptions(
            checkpoint=args.checkpoint,
            resume=args.resume,
            checkpoint_every=args.checkpoint_every,
            vectors=args.vectors,
        ),
    )
    rank0 = int(os.environ.get("SLURM_PROCID", "0")) == 0
    if args.vectors is not None and lev.vectors is not None and rank0:  # not sharded: rank 0
        args.vectors.mkdir(parents=True, exist_ok=True)
        np.save(args.vectors / "vectors.npy", lev.vectors)
        np.savez(args.vectors / "levels.npz", energies=lev.energies, spins=lev.spins)
    if not rank0:
        # multi-GPU: rank 0 reports and sets the exit status; another rank exiting nonzero
        # would make srun (--kill-on-bad-exit) kill rank 0 before it prints the levels
        return 0
    b = lev.basis
    sign = "+" if b.parity > 0 else "-"
    trunc = b.truncation.describe() if b.truncation else "none"
    if system is not None:
        source = f"{system.name} ({system.space.name} {system.hamiltonian.name})"
    elif args.snt:
        source = f"{args.nucleus} {args.snt}"
    else:
        source = f"{args.nucleus} {args.space} {args.hamiltonian}"
    print(f"# {source}  2M={b.m2} parity={sign}")
    print(f"# truncation {trunc}")
    dim_note = ""
    if system is not None and system.cosmo_dimension is not None:
        same = "matches" if system.cosmo_dimension == b.dim else "DIFFERS FROM"
        dim_note = f"  ({same} CoSMo {system.cosmo_dimension})"
    print(f"# dimension {b.dim}{dim_note}  blocks {b.n_blocks}  matvecs {lev.n_matvec}")
    print("# timings " + "  ".join(f"{k}={v:.2f}s" for k, v in lev.timings.items()))
    if lev.info:
        print("# rank 0 " + "  ".join(f"{k}={v:.6g}" for k, v in lev.info.items()))
    cosmo_e = [st.energy for st in system.cosmo_states] if system is not None else []
    extra = f" {'CoSMo E':>11}" if cosmo_e else ""
    extra += f" {'N_cm':>8}" if lev.n_cm is not None else ""
    if args.lawson and lev.n_cm is None:
        print("# energies include the Lawson term (eigenvectors not on this process)")
    print(f"# {'k':>3} {'E (MeV)':>14} {'Ex':>10} {'J':>6} {'residual':>10}{extra}")
    for i, (e, j, r) in enumerate(zip(lev.energies, lev.spins, lev.residuals, strict=True)):
        ex = e - lev.energies[0]
        col = f" {cosmo_e[i]:11.3f}" if i < len(cosmo_e) else ""
        col += f" {lev.n_cm[i]:8.4f}" if lev.n_cm is not None else ""
        print(f"  {i + 1:>3} {e:14.6f} {ex:10.4f} {_format_j(j) + sign:>6} {r:10.2e}{col}")
    if not lev.converged:
        print("# WARNING: not all requested states converged", file=sys.stderr)
        return 1
    return 0
