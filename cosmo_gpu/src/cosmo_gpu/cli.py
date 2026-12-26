"""Command line: ``cosmo-gpu levels 24Mg sd usdb -n 10``, a ``.snt`` file or a CoSMo XML."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from cosmo_gpu import __version__
from cosmo_gpu.angular import doubled_j, wigner_eckart
from cosmo_gpu.backend import Array, NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis
from cosmo_gpu.beta import GA_GV, LOGFT_K, cosmo_log_ft, log_ft
from cosmo_gpu.center_of_mass import cm_interaction, j2_interaction
from cosmo_gpu.cosmo_xml import CosmoSystem, read_cosmo_xml
from cosmo_gpu.distributed import RunOptions, slurm_world
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.isospin import t_lowering_raising
from cosmo_gpu.lanczos import SolverOptions, planned_basis
from cosmo_gpu.level_density import (
    CSV_COLUMNS,
    CSV_NAME,
    META_NAME,
    Quadrature,
    basis_j2_range,
    j_values,
    quadrature_rows,
    stochastic_quadrature,
)
from cosmo_gpu.modelspace import ELEMENTS, ModelSpace, parse_nucleus
from cosmo_gpu.one_nucleon import Channel, one_nucleon_strength, pivot_bound
from cosmo_gpu.operator_tables import (
    OperatorTables,
    TableCounts,
    hamiltonian_counts,
    hamiltonian_tables,
    jplus_counts,
)
from cosmo_gpu.operators import (
    THREEJ_MIN,
    MatrixCache,
    State,
    Tensor,
    e2,
    electric,
    expectation,
    fermi,
    gamow_teller,
    m1,
    magnetic,
    number,
    static_moment,
    tensor_operator,
    transition_strength,
)
from cosmo_gpu.plan import (
    DEVICES_MIB,
    MARGIN_BYTES,
    MARGIN_SHARE,
    TransferRows,
    density_peak,
    density_shares,
    density_shortfall,
    density_vector_bytes,
    device_total_bytes,
    min_gpus,
    option,
    rank_shares,
    recommend,
    transfer_phases,
    usable_bytes,
)
from cosmo_gpu.solve import (
    BAD_SPIN_TOL,
    DENSE_LIMIT,
    NO_INTERACTION,
    FormulaTerms,
    Levels,
    MatVecFn,
    SystemSetup,
    _spec_terms,
    device,
    setup_system,
    solve_system,
)
from cosmo_gpu.strength import Strength, StrengthEstimate, estimate, lanczos_strength
from cosmo_gpu.truncation import parse_hw
from cosmo_gpu.units import (
    b_power,
    coulomb_strength,
    oscillator_length,
    recoil_charges,
    weisskopf,
)


def _j_label(j2: int) -> str:
    """Return J from 2J as printed: "2" or "3/2"."""
    return str(j2 // 2) if j2 % 2 == 0 else f"{j2}/2"


def _format_j(j: float) -> str:
    """Return a level's J (from <J^2>) as printed, with "?" when it is not a half-integer."""
    j2 = int(doubled_j(j))
    if abs(2 * j - j2) > 2 * BAD_SPIN_TOL:
        return f"{j:.3f}?"
    return _j_label(j2)


def _solver_options(args: argparse.Namespace) -> SolverOptions:
    return SolverOptions(
        block=args.block,
        tol=args.tol,
        ncv=args.ncv,
        n_keep=args.n_keep,
        criterion=args.criterion,
        max_restarts=args.max_restarts,
    )


def _system_for(
    args: argparse.Namespace,
    nucleus: str,
    parity: int | None = None,
    final: bool = False,
    system: CosmoSystem | None = None,
    hw: tuple[int, int] | None = None,
    default_m: bool = False,
) -> SystemSetup:
    """Set up ``nucleus`` (or a CoSMo ``system``) with the command's options.

    ``final`` marks the A +- 1 nucleus of transfer, whose window is ``--final-hw`` when
    given and whose 2M is whichever of ``--m2`` +- 1 has the smaller |M| (one nucleon connects
    the two bases either way; the smaller |M| keeps the most final J, since a basis at M lacks
    every J < |M|). ``hw`` (else ``--hw``) is the window of a same-nucleus system of the other
    parity (``transitions`` with a parity-changing operator). ``default_m`` ignores ``--m2``
    (the daughter of a beta decay, at its default M: ladders connect any two M).
    """
    m2 = None if default_m else args.m2
    hw = hw or args.hw
    if final:
        m2 = None if args.m2 is None else min(args.m2 + 1, args.m2 - 1, key=lambda x: (abs(x), -x))
        hw = args.final_hw or args.hw
    return setup_system(
        nucleus,
        args.space,
        args.hamiltonian,
        m2=m2,
        parity=args.parity if parity is None else parity,
        hw=hw,
        rejections=tuple(args.rejection),
        snt=args.snt,
        system=system,
        cosmo_float32=args.cosmo_float32,
        beta_cm=args.lawson,
        tt=args.added.tt,
        jj=args.added.jj,
        terms=args.added.terms,
    )


#: ``--g`` by default: the free-nucleon g factors gl_p, gs_p, gl_n, gs_n.
FREE_G = "1,5.5857,0,-3.82608"

#: ``--add`` terms: the formula forces (``solve.FormulaTerms``) and CoSMo's TT and JJ.
ADD_TERMS = ("delta", "coulomb", "pairing", "qq", "tt", "jj")


@dataclass(frozen=True)
class _Added:
    """The ``--add`` terms: formula forces, and TT, JJ (None: none given)."""

    terms: FormulaTerms | None = None
    tt: float | None = None
    jj: float | None = None

    def describe(self) -> str:
        """Return the header line's terms, "" for none."""
        parts = self.terms.describe() if self.terms else []
        parts += [f"{n} = {v:.6g}" for n, v in (("tt", self.tt), ("jj", self.jj)) if v]
        return ", ".join(parts)


def _added_terms(args: argparse.Namespace) -> _Added:
    """Collect ``--add``: refuse a repeated term or a CoSMo system file (it sets its own).

    ``coulomb`` without a value is ``e^2/b`` with ``b`` of the nucleus's A (``units``).
    """
    given: list[tuple[str, float | None]] = getattr(args, "add", None) or []
    formula = [n for n, _ in given if n not in ("tt", "jj")]
    if getattr(args, "hamiltonian", None) == NO_INTERACTION and not formula:
        msg = (
            f"Hamiltonian {NO_INTERACTION}: give its terms with --add delta, coulomb, pairing or qq"
        )
        raise ValueError(msg)
    if not given:
        return _Added()
    if args.nucleus.endswith(".xml"):
        msg = "--add: a CoSMo system file sets its own terms (Coulomb, Delta, TT, JJ)"
        raise ValueError(msg)
    names = [n for n, _ in given]
    for n in names:
        if names.count(n) > 1:
            msg = f"--add {n} given more than once"
            raise ValueError(msg)
    values = dict(given)
    if "coulomb" in values and values["coulomb"] is None:
        values["coulomb"] = coulomb_strength(sum(parse_nucleus(args.nucleus)))

    def get(name: str) -> float:
        return values.get(name) or 0.0

    terms = FormulaTerms(
        delta=get("delta"), coulomb=get("coulomb"), pairing=get("pairing"), qq=get("qq")
    )
    return _Added(terms or None, values.get("tt"), values.get("jj"))


def _add_term(text: str) -> tuple[str, float | None]:
    """Return ``--add TERM=VALUE`` as (term, value); ``coulomb`` may omit it (an argparse type)."""
    name, eq, value = text.partition("=")
    name = name.strip()
    if name not in ADD_TERMS:
        msg = f"unknown term {name!r} in {text!r}: expected one of {', '.join(ADD_TERMS)}"
        raise argparse.ArgumentTypeError(msg)
    if not eq and name == "coulomb":
        return name, None
    try:
        x = float(value)
    except ValueError:
        x = math.nan
    if not math.isfinite(x):
        need = "e^2/b in MeV, or no value for 1.44 MeV fm / b(A)" if name == "coulomb" else "MeV"
        msg = f"--add {name}=VALUE needs a finite number ({need}), not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return name, x


def _cosmo_system(args: argparse.Namespace) -> CosmoSystem | None:
    """Return the CoSMo system file named as the nucleus (``levels``, ``plan``), if any."""
    if args.nucleus.endswith(".xml"):
        return read_cosmo_xml(Path(args.nucleus), args.system, parity=args.parity)
    if args.system is not None:
        msg = "--system needs a CoSMo XML file"
        raise ValueError(msg)
    return None


def _cmd_levels(args: argparse.Namespace) -> int:
    if args.resume and args.checkpoint is None:
        msg = "--resume needs --checkpoint [DIR]"
        raise ValueError(msg)
    system = _cosmo_system(args)
    run = RunOptions(
        checkpoint=args.checkpoint,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        vectors=args.vectors,
    )
    su = _system_for(args, args.nucleus, system=system)
    ops = _level_operators(args, su)
    lev = solve_system(
        su,
        args.nev,
        args.matvec,
        _solver_options(args),
        run=run,
        observables=[o.tensor for _, o in ops],
    )
    rank0 = slurm_world()[0] == 0
    if args.vectors is not None and lev.vectors is not None and rank0:  # not sharded: rank 0
        args.vectors.mkdir(parents=True, exist_ok=True)
        np.save(args.vectors / "vectors.npy", lev.vectors)
        np.savez(args.vectors / "levels.npz", energies=lev.energies, spins=lev.spins)
    if not rank0:
        # multi-GPU: rank 0 reports and sets the exit status; another rank exiting nonzero
        # would make srun (--kill-on-bad-exit) kill rank 0 before it prints the levels
        return 0
    _print_levels(args, system, lev)
    if not lev.converged:
        print("# WARNING: not all requested states converged", file=sys.stderr)
        return 1
    return _print_level_operators(args, lev, ops) if ops else 0


def _level_operators(args: argparse.Namespace, su: SystemSetup) -> list[tuple[str, _Op]]:
    """Return the operators of ``levels --transitions`` with their charges, g factors, units.

    Only operators that keep the nucleus and the parity: the transitions among the levels
    just solved. Parity-changing ones need the other parity solved, beta decay the daughter:
    ``transitions`` does those.
    """
    names = list(dict.fromkeys(args.transitions or []))
    if not names:
        for flag, given in (
            ("--moments", args.moments),
            ("--wu", args.wu),
            ("--charges", args.charges is not None),
            ("--g", args.g is not None),
            ("--b", args.b is not None),
        ):
            if given:
                msg = f"{flag} goes with --transitions"
                raise ValueError(msg)
        return []
    if args.nucleus.endswith(".xml"):  # the mass number (charges, --b A, Weisskopf units)
        msg = "--transitions needs the nucleus by name (e.g. 56Fe), not a CoSMo system file"
        raise ValueError(msg)
    out = []
    for name in names:
        if name in BETA_OPS:
            msg = f"{name} changes the nucleus: use `cosmo-gpu transitions --op {name} --final ...`"
            raise ValueError(msg)
        ns = argparse.Namespace(**vars(args))
        ns.op = name
        op = _operator(ns, su.space)
        if op.tensor.parity < 0:
            msg = (
                f"{name} changes parity: levels --transitions keeps the parity of the levels "
                f"just solved; use `cosmo-gpu transitions --op {name}`"
            )
            raise ValueError(msg)
        out.append((name, op))
    if args.moments and not set(names) & {"E2", "M1"}:
        msg = "--moments: Q (E2) or mu (M1); give E2 or M1 in --transitions"
        raise ValueError(msg)
    if args.wu and args.b is None and any(b_power(n[0], int(n[1:])) > 0 for n in names):
        msg = "--wu needs fm units: give --b (in fm, or A for CoSMo's hbar omega)"
        raise ValueError(msg)
    return out


def _print_level_operators(
    args: argparse.Namespace, lev: Levels, ops: list[tuple[str, _Op]]
) -> int:
    """Print each operator's block as ``transitions`` prints it: B, then the moments.

    On several GPUs the reduced matrix elements come from the shards (``Levels.reduced``);
    otherwise the eigenvectors are at hand and the one-GPU routines compute them.
    """
    if lev.reduced is not None:
        j2 = lev.good_j2()
        spins: Sequence[_HasJ2] = [_Spin(int(j)) for j in j2]
        for (name, op), rme in zip(ops, lev.reduced, strict=True):

            def strength(a: int, b: int, rme: NDArray[np.float64] = rme) -> float:
                return float(rme[b, a] ** 2 / (j2[a] + 1))

            def moment(a: int, op: _Op = op, rme: NDArray[np.float64] = rme) -> float:
                k2, s = op.tensor.k2, int(j2[a])
                if op.tensor.parity != 1 or k2 > 2 * s:
                    return 0.0
                w = wigner_eckart(s, k2, s, s, 0, s)
                return 0.0 if abs(w) < THREEJ_MIN else float(w * rme[a, a])

            _print_operator_block(args, name, op, lev, spins, strength, moment)
        return 0
    if lev.reduced_note is not None:
        print(f"error: transitions not computed: {lev.reduced_note}", file=sys.stderr)
        return 1
    states = _states_or_report(lev)
    if states is None:
        return 1
    for name, op in ops:
        cache = MatrixCache()

        def strength_1(a: int, b: int, op: _Op = op, cache: MatrixCache = cache) -> float:
            return transition_strength(op.tensor, states[a], states[b], cache)

        def moment_1(a: int, op: _Op = op, cache: MatrixCache = cache) -> float:
            return static_moment(op.tensor, states[a], cache)

        _print_operator_block(args, name, op, lev, states, strength_1, moment_1)
    return 0


def _print_operator_block(
    args: argparse.Namespace,
    name: str,
    op: _Op,
    lev: Levels,
    states: Sequence[_HasJ2],
    strength: Callable[[int, int], float],
    moment: Callable[[int], float],
) -> None:
    """One operator's block of ``levels --transitions``, line for line as ``transitions``."""
    print(f"# {args.nucleus} B({name}) in {op.unit}, i -> f among the lowest {len(states)} levels")
    if args.wu:
        unit_w = weisskopf(op.kind, op.lam, op.a)
        print(f"# last column: B in Weisskopf units, B_W = {unit_w:.6g} {op.unit} (A = {op.a})")
    _print_pair_rows(op, (lev, states), (lev, states), strength, args.wu)
    if args.moments and name in ("E2", "M1"):
        _print_moment_rows(op, lev, states, moment)


def _print_levels(
    args: argparse.Namespace, system: CosmoSystem | None, lev: Levels, nucleus: str | None = None
) -> None:
    """Print the level table of ``levels`` (``nucleus``: another than ``args.nucleus``)."""
    nucleus = nucleus or args.nucleus
    b = lev.basis
    sign = "+" if b.parity > 0 else "-"
    trunc = b.truncation.describe() if b.truncation else "none"
    if system is not None:
        source = f"{system.name} ({system.space.name} {system.hamiltonian.name})"
    elif args.snt:
        source = f"{nucleus} {args.snt}"
    else:
        source = f"{nucleus} {args.space} {args.hamiltonian}"
    print(f"# {source}  2M={b.m2} parity={sign}")
    print(f"# truncation {trunc}")
    for line in _term_lines(system, lev):
        print(line)
    dim_note = ""
    if system is not None and system.cosmo_dimension is not None:
        same = "matches" if system.cosmo_dimension == b.dim else "DIFFERS FROM"
        dim_note = f"  ({same} CoSMo {system.cosmo_dimension})"
    print(f"# dimension {b.dim}{dim_note}  blocks {b.n_blocks}  matvecs {lev.n_matvec}")
    print("# timings " + "  ".join(f"{k}={v:.2f}s" for k, v in lev.timings.items()))
    if lev.info:
        print("# rank 0 " + "  ".join(f"{k}={v:.6g}" for k, v in lev.info.items()))
    cosmo = system.cosmo_states if system is not None else ()
    extra = f" {'CoSMo E':>11} {'CoSMo T':>7}" if cosmo else ""
    extra += f" {'N_cm':>8}" if lev.n_cm is not None else ""
    t_head = f" {'T':>6}" if lev.isospins is not None else ""
    if args.lawson and lev.n_cm is None:
        print("# energies are eigenvalues of H + beta_cm O (N_cm not computed)")
    print(f"# {'k':>3} {'E (MeV)':>14} {'Ex':>10} {'J':>6}{t_head} {'residual':>10}{extra}")
    for i, (e, j, r) in enumerate(zip(lev.energies, lev.spins, lev.residuals, strict=True)):
        ex = e - lev.energies[0]
        t_col = f" {_format_j(lev.isospins[i]):>6}" if lev.isospins is not None else ""
        col = ""
        if i < len(cosmo):
            t2 = cosmo[i].t2
            col = f" {cosmo[i].energy:11.3f} {'?' if t2 is None else _j_label(t2):>7}"
        col += f" {lev.n_cm[i]:8.4f}" if lev.n_cm is not None else ""
        print(f"  {i + 1:>3} {e:14.6f} {ex:10.4f} {_format_j(j) + sign:>6}{t_col} {r:10.2e}{col}")


def _term_lines(system: CosmoSystem | None, lev: Levels) -> list[str]:
    """Header lines of a system file's terms and of CoSMo's TT and JJ (subtracted or not)."""
    out = []
    if system is not None:
        terms = _spec_terms(system.hamiltonian, None)
        if terms:
            out.append(f"# H + {', '.join(terms.describe())} MeV (the file's Coulomb and Delta)")
        if lev.term_shift is not None:
            if lev.tt_kept:
                sub = "; JJ subtracted per level" if system.jj else ""
            else:
                sub = "; the terms are subtracted per level"
            out.append(f"# H + {system.tt:g} T-T+ + {system.jj:g} J^2 solved (CoSMo's TT, JJ){sub}")
    if lev.tt_kept:
        out.append("# TT not subtracted: T could not be computed; the energies keep TT <T-T+>")
    return out


@dataclass(frozen=True)
class _Op:
    """``--op`` with its units: B in oscillator units times ``scale`` is in ``unit``."""

    tensor: Tensor
    kind: str  # "E" or "M"
    lam: int
    scale: float
    unit: str
    b: float | None  # oscillator length in fm, None for oscillator units
    a: int  # mass number of the nucleus (Weisskopf units)


def _operator(args: argparse.Namespace, space: ModelSpace) -> _Op:
    """Return ``--op`` with its charges or g factors, the scale of its B and the B unit."""
    kind, lam = args.op[0], int(args.op[1:])
    z, n = parse_nucleus(args.nucleus)
    b = oscillator_length(z + n) if args.b == "A" else args.b
    power = b_power(kind, lam)
    if kind == "E":
        if args.charges is None:
            ep, en = recoil_charges(z, n) if lam == 1 else (1.5, 0.5)
        else:
            ep, en = (float(x) for x in args.charges.split(","))
        op = e2(space, ep, en) if lam == 2 else electric(space, lam, ep, en)
        base = "e^2"
    else:
        glp, gsp, gln, gsn = (float(x) for x in (args.g or FREE_G).split(","))
        op = m1(space, glp, gsp, gln, gsn) if lam == 1 else magnetic(space, lam, glp, gsp, gln, gsn)
        base = "mu_N^2"
    unit = base if power == 0 else f"{base} {'b' if b is None else 'fm'}^{power}"
    scale = 1.0 if b is None else b**power
    return _Op(op, kind, lam, scale, unit, b, z + n)


class _HasJ2(Protocol):
    """A state as labelled in the output: its doubled J (``State``, ``_Spin``)."""

    @property
    def j2(self) -> int:
        """Doubled J."""
        ...


@dataclass(frozen=True)
class _Spin:
    """A level known by its doubled J only (a sharded multi-GPU state)."""

    j2: int


def _label(s: _HasJ2, k: int, states: Sequence[_HasJ2], parity: int) -> str:
    idx = sum(1 for q in states[: k + 1] if q.j2 == s.j2)
    return f"{_j_label(s.j2)}{'+' if parity > 0 else '-'}({idx})"


def _states_or_report(lev: Levels) -> list[State] | None:
    """Return the levels as states, or None after printing why they cannot be used."""
    try:
        return lev.states()
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return None


def _no_penalty_terms(su: SystemSetup, command: str) -> None:
    """Refuse CoSMo's TT/JJ terms where energies come from H with them (strength, transfer)."""
    if su.tt or su.jj:
        msg = (
            f"{command} prints energies of H itself: a system with CoSMo's TT/JJ terms "
            f"(TT = {su.tt:g}, JJ = {su.jj:g}) would shift its peaks; remove them"
        )
        raise ValueError(msg)


def _levels_and_operator(
    args: argparse.Namespace, command: str
) -> tuple[Levels, list[State], _Op, SystemSetup | None] | None:
    """Solve the nucleus and build ``--op`` (transitions, strength); None after a report.

    For a parity-changing operator (transitions) the system of the other parity is set up
    first (``_other_parity_setup``), so a space or window without it fails before any solve;
    it is returned last (else None).
    """
    su = _system_for(args, args.nucleus)
    if command == "strength":
        _no_penalty_terms(su, command)
    op = _operator(args, su.space)
    if command == "strength" and op.tensor.parity < 0:
        msg = f"strength from the ground state needs a parity-conserving operator, not {args.op}"
        raise ValueError(msg)
    other = _other_parity_setup(args, -su.basis.parity) if op.tensor.parity < 0 else None
    lev = solve_system(su, args.nev, args.matvec, _solver_options(args))
    states = _states_or_report(lev)
    return None if states is None else (lev, states, op, other)


def _other_parity_setup(args: argparse.Namespace, parity: int) -> SystemSetup:
    """Set up the nucleus at the other ``parity`` (a parity-changing operator).

    ``--final-hw`` (else ``--hw``) is its window. An empty basis there is a usage error naming
    the operator.
    """
    try:
        return _system_for(args, args.nucleus, parity, hw=args.final_hw)
    except ValueError as err:
        if "basis is empty" not in str(err):
            raise
        sign = "+" if parity > 0 else "-"
        msg = f"{args.op} changes parity: no states of parity {sign} in this space and window"
        raise ValueError(msg) from err


def _other_parity(args: argparse.Namespace, su: SystemSetup) -> tuple[Levels, list[State]] | None:
    """Solve the nucleus at the other parity (``_other_parity_setup``); None after a report.

    Transitions to another nucleus can pass that nucleus's levels to ``_print_pairs`` the same
    way.
    """
    lf = solve_system(su, args.nev, args.matvec, _solver_options(args))
    states = _states_or_report(lf)
    return None if states is None else (lf, states)


def _print_pairs(
    op: _Op,
    initial: tuple[Levels, list[State]],
    final: tuple[Levels, list[State]],
    cache: MatrixCache,
    wu: bool = False,
    logft: Callable[[float], float] | None = None,
    min_b: float = 0.0,
) -> None:
    """Print B for every initial and final state the operator connects (in that order).

    Same-nucleus transitions pass the same levels twice; a parity-changing operator passes
    the other parity as the final levels (and again with the roles swapped); a beta decay
    passes the daughter's levels, with ``logft`` adding a log ft column. Pairs with B at or
    below ``min_b`` are left out.
    """
    (li, si), (lf, sf) = initial, final

    def strength(a: int, b: int) -> float:
        return transition_strength(op.tensor, si[a], sf[b], cache)

    _print_pair_rows(op, (li, si), (lf, sf), strength, wu, logft, min_b)


def _print_pair_rows(
    op: _Op,
    initial: tuple[Levels, Sequence[_HasJ2]],
    final: tuple[Levels, Sequence[_HasJ2]],
    strength: Callable[[int, int], float],
    wu: bool = False,
    logft: Callable[[float], float] | None = None,
    min_b: float = 0.0,
) -> None:
    """Print ``strength(a, b)`` (B in oscillator units, i = a, f = b) as ``_print_pairs`` does."""
    (li, si), (lf, sf) = initial, final
    unit_w = weisskopf(op.kind, op.lam, op.a) if wu else 1.0
    for a, st_i in enumerate(si):
        for b, st_f in enumerate(sf):
            bval = strength(a, b) * op.scale
            if bval > min_b or math.isnan(bval):  # nan: no component reachable, not dropped
                lab_i = _label(st_i, a, si, li.basis.parity)
                lab_f = _label(st_f, b, sf, lf.basis.parity)
                line = f"{lab_i:>8} -> {lab_f:<8} {bval:14.6f}"
                if wu:
                    line += f" {bval / unit_w:12.4f}"
                if logft is not None:
                    line += f" {logft(bval):10.4f}"
                print(line)


def _print_moments(op: _Op, lev: Levels, states: list[State]) -> None:
    """Print static moments: Q (E2) in e b^2 or e fm^2, mu (M1) in mu_N (as CoSMo's).

    ``Q = sqrt(16 pi / 5) <J J|E2_0|J J>``, ``mu = sqrt(4 pi / 3) <J J|M1_0|J J>``
    (Bohr-Mottelson 3-30, 3-40); states with 2J < k, whose moment vanishes, are skipped.
    """
    cache = MatrixCache()
    _print_moment_rows(op, lev, states, lambda a: static_moment(op.tensor, states[a], cache))


def _print_moment_rows(
    op: _Op, lev: Levels, states: Sequence[_HasJ2], moment: Callable[[int], float]
) -> None:
    """Print ``moment(a)`` (``<J J|T_0|J J>``) of each state as ``_print_moments`` does."""
    if op.kind == "E":
        name, factor = "Q", math.sqrt(16 * math.pi / 5)
        unit = f"e {'b' if op.b is None else 'fm'}^2"
        factor *= 1.0 if op.b is None else op.b**2
    else:
        name, factor, unit = "mu", math.sqrt(4 * math.pi / 3), "mu_N"
    print(f"# static moments {name} = <J M=J|{op.kind}{op.lam}_0|J M=J> x {factor:.6f}, {unit}")
    for a, st in enumerate(states):
        if st.j2 >= op.tensor.k2 // 2:  # zero below J = k/2
            val = moment(a) * factor
            print(f"{_label(st, a, states, lev.basis.parity):>8} {name:>3} {val:14.6f}")


BETA_OPS = ("GT", "F", "beta")
BETA_MIN_B = 1e-10  # beta pairs at or below this B (isospin-forbidden, round-off) are not printed


def _nucleus_name(z: int, a: int) -> str:
    """Return a label such as ``20Ne`` (``?`` outside the element table)."""
    return f"{a}{ELEMENTS[z] if 0 <= z < len(ELEMENTS) else '?'}"


def _beta_daughter(args: argparse.Namespace) -> tuple[str, str]:
    """Return ``--final`` and the direction ("n->p": beta-minus, "p->n": beta-plus).

    The daughter has the same A and Z one higher (beta-minus) or lower (beta-plus).
    """
    zi, ni = parse_nucleus(args.nucleus)
    a = zi + ni
    minus, plus = _nucleus_name(zi + 1, a), _nucleus_name(zi - 1, a)
    if args.final is None:
        msg = (
            f"--op {args.op} goes to another nucleus: give --final {minus} (beta-minus, n -> p) "
            f"or --final {plus} (beta-plus, p -> n)"
        )
        raise ValueError(msg)
    zf, nf = parse_nucleus(args.final)
    if zf + nf != a or abs(zf - zi) != 1:
        msg = (
            f"--final {args.final}: a beta decay of {args.nucleus} goes to {minus} (beta-minus) "
            f"or {plus} (beta-plus)"
        )
        raise ValueError(msg)
    return args.final, "n->p" if zf == zi + 1 else "p->n"


def _beta_only(args: argparse.Namespace) -> None:
    """Refuse the electromagnetic options, and --ga/--quench with CoSMo's log ft."""
    for flag, given in (
        ("--wu", args.wu),
        ("--moments", args.moments),
        ("--b", args.b),
        ("--charges", args.charges is not None),
        ("--g", args.g is not None),
    ):
        if given:
            msg = f"{flag} is for electromagnetic operators, not --op {args.op}"
            raise ValueError(msg)
    if args.cosmo_logft and args.op != "GT":
        msg = (
            f"--cosmo-logft: CoSMo's Gamow-Teller log ft (--op GT) only, not --op {args.op} "
            "(CoSMo's Fermi log ft wrongly carries (gA/gV)^2)"
        )
        raise ValueError(msg)
    if args.cosmo_logft and (args.ga is not None or args.quench is not None):
        msg = (
            "--cosmo-logft prints CoSMo's fixed gA/gV = 1.27 without quenching: drop --ga, --quench"
        )
        raise ValueError(msg)


def _beta_transitions(args: argparse.Namespace) -> int:
    """``transitions --op GT|F|beta --final DAUGHTER``: B(F), B(GT) and log ft (``beta``)."""
    _beta_only(args)
    final, direction = _beta_daughter(args)
    ga = GA_GV if args.ga is None else args.ga
    q = 1.0 if args.quench is None else args.quench
    su_i = _system_for(args, args.nucleus)
    # the daughter is set up first: a space or window without it fails before any solve
    su_f = _system_for(args, final, su_i.basis.parity, hw=args.final_hw, default_m=True)
    li = solve_system(su_i, args.nev, args.matvec, _solver_options(args))
    si = _states_or_report(li)
    if si is None:
        return 1
    lf = solve_system(su_f, args.nev, args.matvec, _solver_options(args))
    sf = _states_or_report(lf)
    if sf is None:
        return 1
    _print_levels(args, None, li)
    _print_levels(args, None, lf, final)
    space, a = su_f.space, sum(parse_nucleus(final))
    kind = "beta-minus, n -> p" if direction == "n->p" else "beta-plus, p -> n"
    print(f"# {args.nucleus} -> {final} ({kind}), B = |<f||O||i>|^2 / (2 J_i + 1)")
    consts = f"K = {LOGFT_K:g} s, gA/gV = {ga:g}, q = {q:g}"
    if args.op == "beta":
        print(f"# log ft = log10(K / (B(F) + (gA/gV)^2 q^2 B(GT))), {consts}")
        print(f"# {'i':>6} -> {'f':<8} {'B(F)':>14} {'B(GT)':>14} {'log ft':>10}")
        f_op, gt_op = fermi(space, direction), gamow_teller(space, direction)
        f_cache, gt_cache = MatrixCache(), MatrixCache()
        for x, st_i in enumerate(si):
            for y, st_f in enumerate(sf):
                bf = transition_strength(f_op, st_i, st_f, f_cache)
                bgt = transition_strength(gt_op, st_i, st_f, gt_cache)
                if bf > BETA_MIN_B or bgt > BETA_MIN_B:
                    lab_i = _label(st_i, x, si, li.basis.parity)
                    lab_f = _label(st_f, y, sf, lf.basis.parity)
                    lft = log_ft(bf, bgt, ga, q)
                    print(f"{lab_i:>8} -> {lab_f:<8} {bf:14.6f} {bgt:14.6f} {lft:10.4f}")
        return 0
    gt = args.op == "GT"
    tensor = gamow_teller(space, direction) if gt else fermi(space, direction)
    formula = "log10(K / ((gA/gV)^2 q^2 B))" if gt else "log10(K / B)"

    def fn(b: float) -> float:
        return log_ft(0.0, b, ga, q) if gt else log_ft(b, 0.0, ga, q)

    if not gt:
        consts = f"K = {LOGFT_K:g} s"
    if args.cosmo_logft:
        fn, formula = cosmo_log_ft, "CoSMo's log10(6145 / (1.27^2 B))"
        consts = "as CoSMo's -ft"
    print(f"# B({args.op}) and log ft = {formula}, {consts}")
    print(f"# {'i':>6} -> {'f':<8} {'B(' + args.op + ')':>14} {'log ft':>10}")
    op = _Op(tensor, args.op, tensor.k2 // 2, 1.0, "", None, a)
    _print_pairs(op, (li, si), (lf, sf), MatrixCache(), logft=fn, min_b=BETA_MIN_B)
    return 0


def _electromagnetic_only(args: argparse.Namespace) -> None:
    """Refuse the beta-decay options and another ``--final`` nucleus with an E/M operator."""
    for flag, given in (
        ("--ga", args.ga is not None),
        ("--quench", args.quench is not None),
        ("--cosmo-logft", args.cosmo_logft),
    ):
        if given:
            msg = f"{flag} is for beta decay (--op GT, F or beta), not --op {args.op}"
            raise ValueError(msg)
    if args.final is not None and parse_nucleus(args.final) != parse_nucleus(args.nucleus):
        msg = (
            f"--final {args.final}: {args.op} keeps the nucleus; another final nucleus is for "
            "beta decay (--op GT, F or beta)"
        )
        raise ValueError(msg)


def _cmd_transitions(args: argparse.Namespace) -> int:
    if args.op in BETA_OPS:
        return _beta_transitions(args)
    _electromagnetic_only(args)
    kind, lam = args.op[0], int(args.op[1:])
    if args.final_hw is not None and (-1) ** (lam + (kind == "M")) > 0:
        msg = (
            f"--final-hw is the window of the other parity (a parity-changing operator) or of a "
            f"beta-decay daughter; {args.op} keeps the parity and the nucleus: use --hw"
        )
        raise ValueError(msg)
    if args.moments and args.op not in ("E2", "M1"):
        msg = f"--moments: Q (E2) or mu (M1), not {args.op}"
        raise ValueError(msg)
    if args.wu and args.b is None and b_power(args.op[0], int(args.op[1:])) > 0:
        msg = "--wu needs fm units: give --b (in fm, or A for CoSMo's hbar omega)"
        raise ValueError(msg)
    got = _levels_and_operator(args, "transitions")
    if got is None:
        return 1
    lev, states, op, other_su = got
    cache = MatrixCache()
    if op.tensor.parity > 0:
        n = len(states)
        print(f"# {args.nucleus} B({args.op}) in {op.unit}, i -> f among the lowest {n} levels")
        pairs = [((lev, states), (lev, states))]
    else:
        assert other_su is not None  # set up with the operator
        other = _other_parity(args, other_su)
        if other is None:
            return 1
        print(
            f"# {args.nucleus} B({args.op}) in {op.unit}, i -> f among the lowest {args.nev} "
            "levels of each parity"
        )
        pairs = [((lev, states), other), (other, (lev, states))]
    if args.wu:
        unit_w = weisskopf(op.kind, op.lam, op.a)
        print(f"# last column: B in Weisskopf units, B_W = {unit_w:.6g} {op.unit} (A = {op.a})")
    for ini, fin in pairs:
        _print_pairs(op, ini, fin, cache, args.wu)
    if args.moments:
        _print_moments(op, lev, states)
    return 0


def _cmd_strength(args: argparse.Namespace) -> int:
    if args.op in BETA_OPS:
        msg = f"strength: an electromagnetic operator (E<lambda> or M<lambda>), not {args.op}"
        raise ValueError(msg)
    got = _levels_and_operator(args, "strength")
    if got is None:
        return 1
    lev, states, spec, _ = got
    op, scale, unit = spec.tensor, spec.scale, spec.unit
    g = states[0]
    pivot = tensor_operator(op, 0, lev.basis, lev.basis) @ g.vector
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
    e0 = lev.ground_of_h()  # with --lawson the peaks are eigenvalues of H + beta_cm O
    for e, w in zip(st.energies, st.weights, strict=True):
        print(f"  {e:12.4f} {e - e0:10.4f} {w * scale:14.6f}")
    if args.grid is not None:
        _print_estimate(args, st, scale, e0, "Ex", "B" if g.j2 == 0 else "weight", "")
    return 0


def _device_ops(
    gpu: bool, dst: MBasis, src: MBasis, inter: MSchemeInteraction, h: MatVecFn | None
) -> tuple[
    VectorBackend,
    Callable[[OperatorTables], MatVecFn],
    MatVecFn,
    MatVecFn,
    MatVecFn,
    Callable[[NDArray[np.float64]], Array],
]:
    """Return the backend, an operator factory, H and J^2 on dst, J^2 on src, a copier.

    ``h`` is H on ``dst`` from the final solve (same device), reused when given.
    """
    make, backend, to_device = device(gpu)

    def apply(t: OperatorTables) -> MatVecFn:
        return make(t).matvec  # type: ignore[no-any-return]

    j2i = j2_interaction(dst.space)
    if h is None:
        h = apply(hamiltonian_tables(dst, inter))
    j2_dst, j2_src = apply(hamiltonian_tables(dst, j2i)), apply(hamiltonian_tables(src, j2i))
    return backend, apply, h, j2_dst, j2_src, to_device


def _cmd_transfer(args: argparse.Namespace) -> int:
    """One-nucleon addition or removal strength from the lowest states (``one_nucleon``).

    Every final parity one nucleon can reach is done in turn (``--final-parity`` picks one).
    """
    (zi, ni), (zf, nf) = parse_nucleus(args.nucleus), parse_nucleus(args.final)
    dz, dn = zf - zi, nf - ni
    if abs(dz) + abs(dn) != 1:
        msg = f"the final nucleus {args.final} must differ from {args.nucleus} by one nucleon"
        raise ValueError(msg)
    proton, add = dz != 0, dz + dn > 0
    if args.grid is not None and args.steps == 0:
        msg = "--grid needs strength functions: give --steps N (N > 0)"
        raise ValueError(msg)
    su_i = _system_for(args, args.nucleus)
    _no_penalty_terms(su_i, "transfer")
    if slurm_world()[1] > 1:  # main admits several tasks only with --matvec gpu
        return _transfer_ranks(args, su_i, proton, add)
    li = solve_system(su_i, args.initial, args.matvec, _solver_options(args))
    si = _states_or_report(li)
    if si is None:
        return 1
    si = si[: args.initial]
    src = li.basis
    done = 0
    for par in _final_parities(args, src):
        try:
            su = _system_for(args, args.final, par, final=True)
        except ValueError as err:  # no basis at this parity and window
            if "basis is empty" not in str(err):
                raise
            print(f"# final parity {par:+d}: {err}")
            continue
        _no_penalty_terms(su, "transfer")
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
        h_final = lf.H if lf is not None else None
        reuse = None if h_final is None or isinstance(h_final, sp.csr_matrix) else h_final.matvec
        backend, apply, h, j2, j2_src, to_dev = _device_ops(
            args.matvec == "gpu", dst, src, su.inter, reuse
        )
        chans = one_nucleon_strength(
            dst,
            src,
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

        def occupation(a: int, orb: int) -> float:
            return expectation(number(src.space, orb, proton), si[a])

        _print_transfer(args, chans, si, li, sfin, lf, dst.parity, proton, add, occupation)
        done += 1
    if not done:
        print("error: no final states", file=sys.stderr)
        return 1
    return 0


def _final_parities(args: argparse.Namespace, src: MBasis) -> list[int]:
    """Return the final parities: ``--final-parity``, else every one a nucleon reaches."""
    if args.final_parity is not None:
        return [args.final_parity]
    return sorted({src.parity * int(p) for p in src.space.orbit_parity.tolist()})


def _transfer_ranks(args: argparse.Namespace, su_i: SystemSetup, proton: bool, add: bool) -> int:
    """``transfer`` on several GPUs (``distributed_cuda.transfer_distributed``); rank 0 reports.

    The output is that of one GPU, except that a Lawson term (``--lawson``) stays in the
    energies, as in multi-GPU ``levels``; the other ranks print nothing.
    """
    from cosmo_gpu.distributed_cuda import transfer_distributed

    entries: list[str | tuple[int, SystemSetup]] = []  # in order: a note, or a final system
    for par in _final_parities(args, su_i.basis):
        try:
            su = _system_for(args, args.final, par, final=True)
        except ValueError as err:  # no basis at this parity and window
            if "basis is empty" not in str(err):
                raise
            entries.append(f"# final parity {par:+d}: {err}")
            continue
        _no_penalty_terms(su, "transfer")
        entries.append((par, su))
    finals = [(e[0], e[1].basis, e[1].inter) for e in entries if not isinstance(e, str)]
    run = transfer_distributed(
        su_i.basis,
        su_i.inter,
        finals,
        proton=proton,
        n_initial=args.initial,
        n_resolved=args.resolved,
        n_steps=args.steps,
        opts=_solver_options(args),
    )
    if slurm_world()[0] != 0:
        return 0  # rank 0 reports and sets the exit status (see _cmd_levels)
    if run.error is not None and not len(run.initial_j2):
        print(f"error: {run.error}", file=sys.stderr)
        return 1
    if su_i.beta_cm:
        print("# several GPUs: energies are eigenvalues of H + beta_cm O (not shifted)")
    si = [_Spin(int(j)) for j in run.initial_j2]

    def occupation(a: int, orb: int) -> float:
        return float(run.occupations[a, orb])

    done = 0
    for e in entries:
        if isinstance(e, str):
            print(e)
            continue
        if done == len(run.finals):  # this parity's final states could not be used
            print(f"error: {run.error}", file=sys.stderr)
            return 1
        fr = run.finals[done]
        sfin = [] if fr.final_j2 is None else [_Spin(int(j)) for j in fr.final_j2]
        print(f"# final parity {fr.parity:+d}")
        parity_f = e[1].basis.parity
        _print_transfer(
            args, fr.channels, si, run.initial, sfin, fr.levels, parity_f, proton, add, occupation
        )
        done += 1
    if not done:
        print("error: no final states", file=sys.stderr)
        return 1
    return 0


def _print_transfer(
    args: argparse.Namespace,
    chans: list[Channel],
    si: Sequence[_HasJ2],
    li: Levels,
    sfin: Sequence[_HasJ2],
    lf: Levels | None,
    parity_f: int,
    proton: bool,
    add: bool,
    occupation: Callable[[int, int], float],
) -> None:
    """Print the channels of one final parity; ``occupation(i, orb)`` is n_j of initial i."""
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
            n_j = occupation(a, orb)
            want = space.orbits[orb].j2 + 1 - n_j if add else n_j
            got = sum(c.total for c in cs) / (st.j2 + 1)
            shown = "incomplete at this M" if np.isnan(got) else f"{got:.10f}"
            print(f"{lab_i:>8} {space.orbits[orb].name:>4}  sum G {shown}  (rule {want:.10f})")
            for c in cs:
                table = args if args.grid is not None else None
                _print_channel(c, st, sfin, lf, parity_f, add, table)


def _print_channel(
    c: Channel,
    st: _HasJ2,
    sfin: Sequence[_HasJ2],
    lf: Levels | None,
    parity_f: int,
    add: bool,
    grid: argparse.Namespace | None = None,
) -> None:
    """Print one channel: totals, resolved states and peaks.

    With ``grid`` (the arguments of a run with ``--grid``) also its lines and grid table.
    """
    e0 = float(lf.energies[0]) if lf is not None else 0.0  # Ex from the final ground state
    e0_h = lf.ground_of_h() if lf is not None else 0.0  # the same, for the peaks (of H + beta O)
    j = _j_label(c.jf2)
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
                ex = e - e0_h
                tag = "Ex" if lf is not None else "E "
                print(f"             {tag} {ex:11.4f}  G {w * c.scale / (st.j2 + 1):12.8f}")
        if grid is not None:
            tag = "Ex" if lf is not None else "E"
            _print_estimate(grid, c.strength, c.scale / (st.j2 + 1), e0_h, tag, "G", " " * 13)


DENSITY_NOTE = (
    "rho(E) ~ (1/R) sum_r sum_k weight_rk delta(E - energy_rk) over the R pivots: the weights of "
    "a pivot (two_j -1) sum to |r|^2 = D, the levels of this basis (each level of J >= |M| "
    "once); with --by-j the rows of one two_j estimate the levels of that J, and their "
    "weights sum to the pivot's share in that J. N(E) and rho(E) come without smoothing "
    "(cosmo_gpu.level_density.cumulative, density): converged Ritz values are steps, the count "
    "is interpolated across the others; the error is the spread over pivots / sqrt(R)."
)


def _cmd_density(args: argparse.Namespace) -> int:
    """Stochastic Lanczos quadrature of the level density (``level_density``): raw rows to --out."""
    rank, size = slurm_world()
    out: Path = args.out
    existing = [n for n in (CSV_NAME, META_NAME) if (out / n).exists()]
    if existing:
        msg = f"--out {out} already holds {' and '.join(existing)}: remove them or use another DIR"
        raise ValueError(msg)
    su = _system_for(args, args.nucleus)
    _no_penalty_terms(su, "density")
    _check_writable(out, rank)  # before any table is built
    b = su.basis
    j_range = basis_j2_range(b) if args.by_j else None
    t: dict[str, float] = {}
    if size > 1:  # main admits several tasks only with --matvec gpu
        from cosmo_gpu.distributed_cuda import density_distributed

        quads, t = density_distributed(
            b,
            su.inter,
            n_pivots=args.pivots,
            n_steps=args.steps,
            block=args.block,
            seed=args.seed,
            reorthogonalize=args.reorthogonalize,
            by_j=args.by_j,
        )
    else:
        t0 = time.perf_counter()
        make, backend, _ = device(args.matvec == "gpu")
        h = make(hamiltonian_tables(b, su.inter)).matvec
        jp = None
        if j_range is not None:
            jp = (make(hamiltonian_tables(b, j2_interaction(b.space))).matvec, j_range)
        t["build_tables"] = time.perf_counter() - t0
        if args.matvec == "gpu":
            n_j = j_values(*j_range) if j_range is not None else 0
            _check_one_gpu_density(b.dim, args, n_j)
        t0 = time.perf_counter()
        quads = stochastic_quadrature(
            h,
            b.dim,
            n_pivots=args.pivots,
            n_steps=args.steps,
            backend=backend,
            block=args.block,
            seed=args.seed,
            reorthogonalize=args.reorthogonalize,
            j_projection=jp,
        )
        t["quadrature"] = time.perf_counter() - t0
    if rank != 0:
        return 0
    _write_density(args, su, quads, j_range, size)
    sign = "+" if b.parity > 0 else "-"
    trunc = b.truncation.describe() if b.truncation else "none"
    source = (
        f"{args.nucleus} {args.snt}"
        if args.snt
        else f"{args.nucleus} {args.space} {args.hamiltonian}"
    )
    print(f"# {source}  2M={b.m2} parity={sign}")
    print(f"# truncation {trunc}")
    levels = "every level" if abs(b.m2) <= 1 else f"levels of J >= {_j_label(abs(b.m2))}"
    what = f"per J, 2J = {j_range[0]}..{j_range[1]}" if j_range else "total"
    print(f"# dimension {b.dim}: {levels} once; density {what}")
    print(
        f"# pivots {args.pivots}  steps {min(args.steps, b.dim)}  block {args.block}  "
        f"seed {args.seed}" + ("  reorthogonalized" if args.reorthogonalize else "")
    )
    print("# timings " + "  ".join(f"{k}={v:.2f}s" for k, v in t.items()))
    rows = sum(len(q.energies) for q in quads)
    print(f"# wrote {out / CSV_NAME} ({rows} rows) and {out / META_NAME}")
    return 0


def _check_one_gpu_density(dim: int, args: argparse.Namespace, n_j: int) -> None:
    """Refuse a one-GPU density run whose vectors do not fit, before it starts.

    The same check as the multi-GPU run's (``plan.density_vector_bytes`` against the device's
    free memory less the margin), made after the tables are uploaded; without it a by-J run
    (``n_j`` J^2 Krylov blocks) that does not fit ends in an out-of-memory error from CuPy.
    """
    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()
    free, total = cp.cuda.runtime.memGetInfo()
    block = min(args.block, args.pivots)
    steps = min(args.steps, dim)
    need = density_vector_bytes(dim, dim, block, steps, args.reorthogonalize, args.by_j, False, n_j)
    room = free - MARGIN_BYTES - MARGIN_SHARE * total
    msg = density_shortfall(need, room, args.reorthogonalize)
    if msg is not None:
        raise RuntimeError(msg)


def _check_writable(out: Path, rank: int) -> None:
    """Create ``out`` and write and remove a probe file there, before any computation.

    Every rank checks (its own probe), so a directory that cannot be written fails at once on
    all of them, not after a long run when rank 0 writes.

    Raises
    ------
    ValueError
        If ``out`` cannot be created (an existing file, say) or written.
    """
    probe = out / f".density-probe-{os.getpid()}-{rank}"
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe.write_text("")
        probe.unlink()
    except OSError as err:
        msg = f"--out {out} is not a writable directory: {err}"
        raise ValueError(msg) from err


def _write_density(
    args: argparse.Namespace,
    su: SystemSetup,
    quads: list[Quadrature],
    j_range: tuple[int, int] | None,
    ranks: int,
) -> None:
    """Write the quadrature CSV and its metadata JSON to ``--out`` (created if needed)."""
    b = su.basis
    meta = {
        "nucleus": args.nucleus,
        "space": args.space,
        "hamiltonian": args.hamiltonian,
        "snt": None if args.snt is None else str(args.snt),
        "terms": args.added.describe(),
        "lawson_beta_cm": su.beta_cm or su.builtin_lawson,
        "two_m": b.m2,
        "parity": b.parity,
        "truncation": b.truncation.describe() if b.truncation else None,
        "dimension": b.dim,
        "pivots": args.pivots,
        "steps": min(args.steps, b.dim),
        "block": args.block,
        "seed": args.seed,
        "by_j": args.by_j,
        "two_j_range": None if j_range is None else list(j_range),
        "reorthogonalize": args.reorthogonalize,
        "ranks": ranks,
        "version": __version__,
        "columns": list(CSV_COLUMNS),
        "normalization": DENSITY_NOTE,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / CSV_NAME).write_text(quadrature_rows(quads))
    (args.out / META_NAME).write_text(json.dumps(meta, indent=2) + "\n")


def _cmd_plan(args: argparse.Namespace) -> int:
    """Print, per GPU count, the device memory of the requested setting and a recommendation."""
    gpus: list[int] = args.gpus
    if args.block is None:
        args.block = 8 if args.density else 4
    total = args.gpu_mem * 1e9 if args.gpu_mem is not None else device_total_bytes(args.device)
    t0 = time.perf_counter()
    su = _system_for(args, args.nucleus, system=_cosmo_system(args))
    dim, nev = su.basis.dim, min(args.nev, su.basis.dim)
    secs = time.perf_counter() - t0
    print(f"# {args.nucleus}: D = {dim:,} in {su.basis.n_blocks:,} blocks ({secs:.1f} s)")
    if args.transfer is not None or args.density:
        return (_plan_transfer if args.transfer is not None else _plan_density)(args, su, total)
    if dim <= DENSE_LIMIT:
        print(f"# D <= {DENSE_LIMIT}: solved densely on the host; nothing to fit")
        return 0
    t0 = time.perf_counter()
    h = hamiltonian_counts(su.basis, su.inter)
    j = jplus_counts(su.basis)
    host = sum(h.nbytes().values())
    print(
        f"# H tables {host / 1e9:.2f} GB ({h.n_tasks:,} tasks), counted in "
        f"{time.perf_counter() - t0:.1f} s; each rank builds them on the host, the "
        "same-species part for its own blocks only (host/rank: the largest rank's peak)"
    )
    # one GPU then takes <T-T+> (and <O> with a Lawson term) with H's tables still resident
    after = [hamiltonian_counts(su.basis, t_lowering_raising(su.space))]
    if su.beta_cm or su.builtin_lawson:
        after.append(hamiltonian_counts(su.basis, cm_interaction(su.space)))
    label = f"{args.gpu_mem:g} GB" if args.gpu_mem is not None else f"{args.device}"
    print(
        f"# per GPU: {label}, {total / 1e9:.1f} GB, of which {usable_bytes(total) / 1e9:.1f} GB "
        f"usable (CUDA context and the solver's margin of 4 GB + 4% kept free)"
    )
    ncv0, kept0 = planned_basis(nev, args.block, dim, args.ncv, args.n_keep)
    print(f"# requested: {nev} states, block {args.block}, ncv {ncv0}, {kept0} kept at restart")
    print("#  GPUs  tables/GPU  vector/GPU  peak/GPU  host/rank  fits  recommendation")
    terms = f"CoSMo's TT/JJ terms (TT = {su.tt:g}, JJ = {su.jj:g})" if su.tt or su.jj else ""
    for n in gpus:
        lay = rank_shares(h, j, n, tuple(after))
        req = option(lay, total, nev, dim, args.block, args.ncv, args.n_keep)
        rec = recommend(lay, total, nev, dim, args.block)
        if terms and n > 1:
            advice = "refused: the TT/JJ terms need one GPU"
        elif lay.idle:
            advice = f"{lay.idle} GPU(s) would own no work: use at most {n - lay.idle}"
        elif req.fits and not req.stall:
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
            f"  {req.peak_bytes / 1e9:6.1f} GB  {lay.host_bytes / 1e9:6.1f} GB"
            f"  {'yes' if req.fits else 'no ':>4}  {advice}"
        )
        if req.fits and req.stall:
            print(f"#        requested setting fits but stalls: {req.stall}")
    need = min_gpus(h, j, total, nev, args.block, args.ncv, args.n_keep, after=tuple(after))
    print(
        f"# the requested setting needs at least {need} GPU(s)"
        if need is not None
        else "# the requested setting does not fit on up to 64 GPUs"
    )
    if terms:
        print(
            f"# {terms}: multi-GPU runs refuse them (the eigenvectors stay sharded); "
            "run on one GPU or without the terms"
        )
    return 0


def _plan_transfer(args: argparse.Namespace, su: SystemSetup, total: float) -> int:
    """``plan --transfer FINAL``: the device memory of each phase of a transfer run.

    The phases (``plan.transfer_phases``): the initial solve, the final solve and the
    strength run, per final parity and GPU count. The J parts are bounded before the initial
    J are known (2j + 1 per orbit and initial state: ``one_nucleon.pivot_bound``).
    """
    (zi, ni), (zf, nf) = parse_nucleus(args.nucleus), parse_nucleus(args.transfer)
    if abs(zf - zi) + abs(nf - ni) != 1:
        msg = f"the final nucleus {args.transfer} must differ from {args.nucleus} by one nucleon"
        raise ValueError(msg)
    _no_penalty_terms(su, "transfer")
    j2i = j2_interaction(su.space)

    def counts(s: SystemSetup) -> tuple[TableCounts, TableCounts, TableCounts]:
        return (
            hamiltonian_counts(s.basis, s.inter),
            jplus_counts(s.basis),
            hamiltonian_counts(s.basis, j2i),
        )

    label = f"{args.gpu_mem:g} GB" if args.gpu_mem is not None else f"{args.device}"
    print(
        f"# per GPU: {label}, {total / 1e9:.1f} GB, of which {usable_bytes(total) / 1e9:.1f} GB "
        f"usable (CUDA context and a margin of 4 GB + 4% kept free)"
    )
    strength = True  # with --steps of the run: H stays resident (an upper bound without)
    print(
        f"# requested: transfer to {args.transfer}, {args.initial} initial and {args.resolved} "
        f"resolved states, block {args.block}, strength functions (H kept)"
    )
    src = counts(su)
    planned = 0
    for par in _final_parities(args, su.basis):
        try:
            sf = _system_for(args, args.transfer, par, final=True)
        except ValueError as err:  # no basis at this parity and window
            if "basis is empty" not in str(err):
                raise
            print(f"# final parity {par:+d}: {err}")
            continue
        k, j_steps, parts = pivot_bound(sf.basis, su.basis, args.initial)
        n_final = min(args.resolved, sf.basis.dim)
        rows = TransferRows(min(args.initial, su.basis.dim), n_final, k, j_steps, parts, strength)
        print(
            f"# final parity {par:+d}: D = {sf.basis.dim:,} in {sf.basis.n_blocks:,} blocks; "
            f"at most {k} pivots and {parts} J parts"
        )
        print("#  GPUs  initial solve  final solve  strength run  fits")
        dst = counts(sf)
        need: int | None = None
        for n in args.gpus:
            ph = transfer_phases(
                src, dst, rows, n, total, (args.block, args.ncv, args.n_keep), DENSE_LIMIT
            )

            def gb(b: float) -> str:
                return "host" if b == 0 else f"{b / 1e9:.1f} GB"

            print(
                f"   {n:4d}  {gb(ph.initial_solve):>13}  {gb(ph.final_solve):>11}  "
                f"{gb(ph.strength):>12}  {'yes' if ph.fits else 'no':>4}"
            )
            if ph.fits and need is None:
                need = n
        print(
            f"# fits on {need} GPU(s) of those planned"
            if need is not None
            else "# fits on none of the GPU counts planned: try more (--gpus)"
        )
        planned += 1
    if not planned:
        print("error: no final states", file=sys.stderr)
        return 1
    return 0


def _plan_density(args: argparse.Namespace, su: SystemSetup, total: float) -> int:
    """``plan --density``: the device memory of a density run per GPU count."""
    dim = su.basis.dim
    t0 = time.perf_counter()
    h = hamiltonian_counts(su.basis, su.inter)
    j2 = hamiltonian_counts(su.basis, j2_interaction(su.space)) if args.by_j else None
    host = sum(h.nbytes().values()) + (sum(j2.nbytes().values()) if j2 is not None else 0)
    what = "H and J^2 tables" if j2 is not None else "H tables"
    print(
        f"# {what} {host / 1e9:.2f} GB, counted in {time.perf_counter() - t0:.1f} s; each "
        "rank builds them on the host, the same-species part for its own blocks only "
        "(host/rank: the largest rank's peak)"
    )
    label = f"{args.gpu_mem:g} GB" if args.gpu_mem is not None else f"{args.device}"
    print(
        f"# per GPU: {label}, {total / 1e9:.1f} GB, of which {usable_bytes(total) / 1e9:.1f} GB "
        f"usable (CUDA context and a margin of 4 GB + 4% kept free)"
    )
    steps = min(args.steps, dim)
    kept = f", {steps} steps kept (--reorthogonalize)" if args.reorthogonalize else ""
    n_j = j_values(*basis_j2_range(su.basis)) if args.by_j else 0
    by_j = f", split by J ({n_j} J values)" if args.by_j else ""
    print(f"# requested: density, {args.block} pivots per block{kept}{by_j}")
    print("#  GPUs  tables/GPU  vector/GPU  peak/GPU  host/rank  fits  advice")
    penalty = bool(su.tt or su.jj)
    need: int | None = None
    for n in args.gpus:
        lay = density_shares(h, j2, n)
        peak, fits = density_peak(
            lay, total, args.block, steps, args.reorthogonalize, args.by_j, n_j
        )
        if penalty:
            advice = "refused: density refuses CoSMo's TT/JJ terms"
        elif lay.idle:
            advice = f"{lay.idle} GPU(s) would own no work: use at most {n - lay.idle}"
        elif fits:
            advice = "as requested"
        else:
            advice = "does not fit: more GPUs or a smaller --block"
        if fits and need is None:
            need = n
        print(
            f"   {n:4d}  {lay.table_bytes.max() / 1e9:7.2f} GB  {8 * lay.max_width / 1e9:7.2f} GB"
            f"  {peak / 1e9:6.1f} GB  {lay.host_bytes / 1e9:6.1f} GB  {'yes' if fits else 'no ':>4}"
            f"  {advice}"
        )
    if need is not None:
        print(f"# fits on {need} GPU(s) of those planned")
    else:
        print("# fits on none of the GPU counts planned: try more (--gpus)")
    return 0


def _count(text: str, least: int, what: str) -> int:
    try:
        n = int(text)
    except ValueError:
        n = least - 1
    if n < least:
        msg = f"expected a {what} integer, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return n


def _positive(text: str) -> int:
    """Return ``text`` as an integer >= 1 (an argparse type)."""
    return _count(text, 1, "positive")


def _nonnegative(text: str) -> int:
    """Return ``text`` as an integer >= 0 (an argparse type)."""
    return _count(text, 0, "non-negative")


def _multipole(text: str) -> str:
    """Return ``--op`` as E<lambda> or M<lambda> with lambda >= 1, GT, F or beta (argparse)."""
    t = text.strip()
    if len(t) >= 2 and t[0] in "EM" and t[1:].isdigit() and int(t[1:]) >= 1:
        return f"{t[0]}{int(t[1:])}"
    if t in BETA_OPS:
        return t
    msg = (
        "expected E<lambda> or M<lambda> with lambda >= 1 (e.g. E2, M1, E1, M3), "
        f"or GT, F, beta, not {text!r}"
    )
    raise argparse.ArgumentTypeError(msg)


def _energy_grid(text: str) -> NDArray[np.float64]:
    """Return ``MIN:MAX:STEP`` (MeV) as the energies MIN, MIN + STEP, ... up to MAX (argparse)."""
    try:
        lo, hi, step = (float(x) for x in text.split(":"))
    except ValueError:
        lo, hi, step = 0.0, -1.0, 0.0
    if not (all(map(math.isfinite, (lo, hi, step))) and step > 0.0 and hi >= lo):
        msg = f"expected MIN:MAX:STEP in MeV with MAX >= MIN and STEP > 0, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    n = math.floor((hi - lo) / step + 1e-9) + 1
    if n > 100_000:
        msg = f"{text!r} gives {n} energies (at most 100000)"
        raise argparse.ArgumentTypeError(msg)
    return np.asarray(lo + step * np.arange(n), dtype=np.float64)


def _fraction(text: str) -> float:
    """Return a number in [0, 1] (an argparse type: --anchor)."""
    try:
        x = float(text)
    except ValueError:
        x = -1.0
    if not 0.0 <= x <= 1.0:
        msg = f"expected a number from 0 to 1, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return x


def _estimate_args(p: argparse.ArgumentParser) -> None:
    """strength, transfer: the strength function without folding on an energy grid."""
    g = p.add_argument_group(
        "strength function on a grid",
        "converged peaks as lines, the cumulative strength with its bounds and S(E), no folding",
    )
    g.add_argument(
        "--grid",
        type=_energy_grid,
        default=None,
        metavar="MIN:MAX:STEP",
        help=(
            "energies (MeV, as the peaks' Ex, or E without a final ground state) for the table; "
            "write --grid=MIN:MAX:STEP when MIN is negative"
        ),
    )
    g.add_argument(
        "--interpolant",
        choices=("linear", "pchip"),
        default="pchip",
        help="spline through the anchors (default pchip)",
    )
    g.add_argument(
        "--interpolate-in",
        choices=("L", "lnL"),
        default="L",
        help="interpolate the cumulative L or ln L (default L)",
    )
    g.add_argument(
        "--anchor",
        type=_fraction,
        default=0.5,
        help="where in each unconverged peak's jump the curve passes, 0 to 1 (default 0.5)",
    )


def _print_estimate(
    args: argparse.Namespace,
    st: Strength,
    scale: float,
    shift: float,
    tag: str,
    what: str,
    indent: str,
) -> None:
    """Print the lines and the grid table of one strength run (``strength.estimate``)."""
    est: StrengthEstimate = estimate(
        st,
        args.grid,
        scale=scale,
        shift=shift,
        interpolant=args.interpolant,
        space=args.interpolate_in,
        anchor=args.anchor,
    )
    how = f"{args.interpolant} in {args.interpolate_in}, anchor {args.anchor:g}"
    print(f"{indent}# no folding: {how}; converged peaks are lines (exact {what})")
    for e, w in zip(est.lines.energy, est.lines.weight, strict=True):
        if abs(w) > 1e-8:
            shown = 0.0 if abs(e) < 5e-5 else e  # no "-0.0000" from rounding
            print(f"{indent}line {tag} {shown:11.4f}  {what} {w:12.8f}")
    c, d = est.cumulative, est.density
    print(
        f"{indent}# {tag:>9} {'cumulative':>12} {'lower':>12} {'upper':>12} {'spread':>10}"
        f" {'S /MeV':>12} {'spread':>10}"
    )
    for row in zip(
        est.grid,
        c.mean,
        c.lower,
        c.upper,
        est.spread_cumulative,
        d.mean,
        est.spread_density,
        strict=True,
    ):
        e, cm, lo, hi, sc, s, sd = (float(x) for x in row)
        print(
            f"{indent}  {e:9.4f} {cm:12.8f} {lo:12.8f} {hi:12.8f} {sc:10.2e} {s:12.8f} {sd:10.2e}"
        )


def _nonnegative_float(text: str) -> float:
    """Return a finite number >= 0 (an argparse type: --ga, --quench)."""
    try:
        x = float(text)
    except ValueError:
        x = -1.0
    if not (x >= 0.0 and math.isfinite(x)):
        msg = f"expected a non-negative number, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return x


def _length(text: str) -> float | str:
    """Return ``--b``: a positive length in fm, or "A" (an argparse type)."""
    if text.strip() == "A":
        return "A"
    try:
        b = float(text)
    except ValueError:
        b = 0.0
    if not b > 0.0 or not math.isfinite(b):
        msg = f"expected a positive length in fm or A, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return b


def _gpu_counts(text: str) -> list[int]:
    """Return ``plan --gpus``'s comma-separated positive counts, sorted, without repeats."""
    try:
        gpus = sorted({_positive(x) for x in text.split(",") if x.strip()})
    except argparse.ArgumentTypeError:
        gpus = []
    if not gpus:
        msg = f"expected comma-separated positive integers, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return gpus


Group = argparse._ArgumentGroup


def _system_args(p: argparse.ArgumentParser, adv: Group) -> None:
    """Add the system: CoSMo space and Hamiltonian (or ``--snt``), parity, truncations."""
    p.add_argument("space", nargs="?", help="CoSMo valence space, e.g. sd")
    p.add_argument("hamiltonian", nargs="?", help="CoSMo Hamiltonian name, e.g. usdb")
    p.add_argument("--snt", type=Path, default=None, help="KSHELL .snt file instead")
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
        "--add",
        type=_add_term,
        action="append",
        default=[],
        metavar="TERM=VALUE",
        help="add a term to H (repeatable; MeV): delta=A (surface delta), coulomb=E2B (e^2/b "
        "between protons; bare coulomb: 1.44 MeV fm / b(A)), pairing=G (-G P+P), qq=CHI "
        "(-chi Q.Q, Q = r^2 Y2, b = 1), tt=TT, jj=JJ (TT T-T+ and JJ J^2, subtracted per "
        "level); HAMILTONIAN none: these terms alone",
    )
    adv.add_argument(
        "--cosmo-float32",
        action="store_true",
        help="read interaction files in single precision, as CoSMo does",
    )


def _nev_arg(p: argparse.ArgumentParser) -> None:
    """``-n``: every subcommand but transfer (which counts with --initial and --resolved)."""
    p.add_argument("-n", "--nev", type=_positive, default=10, help="lowest states (default 10)")


def _cosmo_system_arg(p: argparse.ArgumentParser) -> None:
    """``--system``: levels and plan, which read CoSMo system files."""
    p.add_argument("--system", default=None, help="system name in a multi-system CoSMo XML")


def _solver_args(p: argparse.ArgumentParser, adv: Group, sizing_only: bool = False) -> None:
    """Options of the eigensolver; ``sizing_only``: those that set its memory (plan)."""
    p.add_argument(
        "--m2",
        type=int,
        default=None,
        help="doubled total M (default 0 or 1: every J; J < |M| is absent at larger M)",
    )
    if not sizing_only:
        p.add_argument(
            "--matvec",
            choices=("auto", "gpu"),
            default="auto",
            help="H on the fly from tables on the CPU (auto) or the GPU (gpu)",
        )
    if sizing_only:  # plan: 4 for levels, 8 for --density (as each command's default)
        p.add_argument(
            "--block",
            type=_positive,
            default=None,
            help="Lanczos block size (default 4; with --density, pivots per block, default 8)",
        )
    else:
        p.add_argument("--block", type=_positive, default=4, help="Lanczos block size (default 4)")
    if not sizing_only:
        p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument(
        "--ncv", type=_positive, default=None, help="Lanczos basis size before a restart"
    )
    adv.add_argument(
        "--n-keep", type=_positive, default=None, help="Ritz vectors kept at a restart"
    )
    if sizing_only:
        return
    adv.add_argument(
        "--criterion",
        choices=("residual", "eigenvalue"),
        default="residual",
        help="residual (default): |Hy - θy| <= tol max(1,|θ|); eigenvalue: stop when the "
        "Ritz values settle, as KSHELL does",
    )
    adv.add_argument(
        "--max-restarts",
        type=_nonnegative,
        default=1000,
        help="give up (unconverged) after this many restarts; counted across resumes",
    )


def _operator_command_args(p: argparse.ArgumentParser, adv: Group) -> None:
    """Transitions and strength: the system, ``-n``, the solver and ``--op``."""
    _system_args(p, adv)
    _nev_arg(p)
    _solver_args(p, adv)
    p.add_argument(
        "--op",
        type=_multipole,
        default="E2",
        metavar="{E,M}LAMBDA",
        help="electric or magnetic multipole, e.g. E2 (default), M1, E1, M3; transitions also "
        "take GT, F and beta (with --final)",
    )
    _em_operator_args(p)


def _level_operator_args(p: argparse.ArgumentParser) -> None:
    """levels: transitions among the levels solved (``--transitions``) and their options."""
    p.add_argument(
        "--transitions",
        type=_multipole,
        nargs="+",
        default=None,
        metavar="{E,M}LAMBDA",
        help="also print B among the levels for these multipoles, as `transitions` prints them "
        "(e.g. --transitions E2 M1; same parity only); on several GPUs from the sharded states",
    )
    p.add_argument("--moments", action="store_true", help="with --transitions: Q (E2), mu (M1)")
    p.add_argument("--wu", action="store_true", help="with --transitions: Weisskopf units")
    _em_operator_args(p)


def _em_operator_args(p: argparse.ArgumentParser) -> None:
    """Effective charges, g factors and the oscillator length (transitions, strength, levels)."""
    p.add_argument(
        "--charges",
        default=None,
        metavar="EP,EN",
        help="E effective charges e_p,e_n (default 1.5,0.5; E1: recoil N/A,-Z/A)",
    )
    p.add_argument(
        "--g",
        default=None,
        metavar="GLP,GSP,GLN,GSN",
        help=f"M g factors gl_p,gs_p,gl_n,gs_n (default free nucleons, {FREE_G})",
    )
    p.add_argument(
        "--b",
        type=_length,
        default=None,
        metavar="FM|A",
        help="oscillator length in fm, or A for CoSMo's hbar omega = 45 A^-1/3 - 25 A^-2/3 "
        "(default: B in units of b)",
    )


def _output_args(p: argparse.ArgumentParser) -> None:
    """levels: eigenvectors and (multi-GPU) checkpoints."""
    p.add_argument(
        "--vectors",
        type=Path,
        default=None,
        metavar="DIR",
        help="write the eigenvectors here: vectors.npy and levels.npz (several GPUs: one shard "
        "per rank and layout.npz, read with cosmo_gpu.distributed.read_vectors)",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        nargs="?",
        const=Path.cwd(),
        default=None,
        metavar="DIR",
        help="multi-GPU: save the solver state at a restart every --checkpoint-every seconds, "
        "in DIR (created if needed; default: the current directory)",
    )
    p.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    p.add_argument(
        "--checkpoint-every",
        type=float,
        default=3600.0,
        metavar="SECONDS",
        help="multi-GPU: save at the first restart after this many seconds (default 3600)",
    )


def _transfer_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--final-parity", type=int, choices=(-1, 1), default=None)
    p.add_argument(
        "--final-hw", type=parse_hw, default=None, metavar="MIN:MAX", help="default: --hw"
    )
    p.add_argument("--initial", type=_positive, default=1, help="initial states (lowest)")
    p.add_argument("--resolved", type=_nonnegative, default=10, help="lowest final states resolved")
    p.add_argument(
        "--steps", type=_nonnegative, default=0, help="Lanczos steps per strength function"
    )
    _estimate_args(p)


def _density_args(p: argparse.ArgumentParser) -> None:
    """density: the basis's M, the device, the output and the quadrature."""
    p.add_argument(
        "--m2",
        type=int,
        default=None,
        help="doubled total M (default 0 or 1: every level once; at larger M, J >= |M| only)",
    )
    p.add_argument(
        "--matvec",
        choices=("auto", "gpu"),
        default="auto",
        help="H on the fly from tables on the CPU (auto) or the GPU (gpu)",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="DIR",
        help=f"write {CSV_NAME} and {META_NAME} here (created; existing files are refused)",
    )
    p.add_argument("--pivots", type=_positive, default=32, help="random pivots R (default 32)")
    p.add_argument(
        "--steps", type=_positive, default=100, help="Lanczos steps N per pivot (default 100)"
    )
    p.add_argument(
        "--block", type=_positive, default=8, help="pivots per block recurrence (default 8)"
    )
    p.add_argument("--seed", type=_nonnegative, default=0, help="seed of the pivots (default 0)")
    p.add_argument(
        "--by-j",
        action="store_true",
        help="split each pivot by J (projection with J^2): one quadrature per J",
    )
    p.add_argument(
        "--reorthogonalize",
        action="store_true",
        help="keep every Lanczos vector (memory: steps x block vectors); no ghost Ritz values",
    )


def _gpu_args(p: argparse.ArgumentParser) -> None:
    """plan: GPU counts and the memory per GPU."""
    p.add_argument(
        "--gpus",
        type=_gpu_counts,
        default=[1, 2, 4, 8],
        metavar="N[,N...]",
        help="GPU counts to plan for (default 1,2,4,8)",
    )
    dev = p.add_mutually_exclusive_group()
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


def _plan_mode_args(pl: argparse.ArgumentParser) -> None:
    """plan: the density and transfer modes."""
    dens = pl.add_argument_group("density", "plan a density run instead of a levels run")
    dens.add_argument("--density", action="store_true", help="plan `cosmo-gpu density`")
    dens.add_argument(
        "--steps", type=_positive, default=100, help="Lanczos steps (kept with --reorthogonalize)"
    )
    dens.add_argument("--by-j", action="store_true", help="the J^2 tables stay resident too")
    dens.add_argument("--reorthogonalize", action="store_true", help="every Lanczos vector is kept")
    tra = pl.add_argument_group("transfer", "plan a transfer run instead (with strength functions)")
    tra.add_argument("--transfer", metavar="FINAL", default=None, help="final nucleus (A +- 1)")
    tra.add_argument("--initial", type=_positive, default=1, help="initial states (default 1)")
    tra.add_argument(
        "--resolved", type=_nonnegative, default=10, help="final states solved (default 10)"
    )
    tra.add_argument("--final-parity", type=int, choices=(-1, 1), default=None)
    tra.add_argument(
        "--final-hw", type=parse_hw, default=None, metavar="MIN:MAX", help="default: --hw"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cosmo-gpu", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(
        name: str, func: Callable[[argparse.Namespace], int], about: str, nucleus: str | None
    ) -> tuple[argparse.ArgumentParser, Group]:
        p = sub.add_parser(name, allow_abbrev=False, help=about)
        p.set_defaults(func=func)
        p.add_argument("nucleus", help=nucleus)
        return p, p.add_argument_group("advanced", "comparisons with KSHELL or CoSMo, long runs")

    xml = "or a CoSMo system file ending in .xml"
    lv, adv = command("levels", _cmd_levels, "lowest levels of a nucleus", f"e.g. 24Mg, {xml}")
    _system_args(lv, adv)
    _nev_arg(lv)
    _cosmo_system_arg(lv)
    _solver_args(lv, adv)
    _output_args(lv)
    _level_operator_args(lv)

    about = "B(E lambda) or B(M lambda) among the lowest levels"
    tn, adv = command("transitions", _cmd_transitions, about, None)
    _operator_command_args(tn, adv)
    tn.add_argument("--wu", action="store_true", help="add B in Weisskopf units (needs --b)")
    tn.add_argument("--moments", action="store_true", help="add static moments: Q (E2) or mu (M1)")
    tn.add_argument(
        "--final-hw",
        type=parse_hw,
        default=None,
        metavar="MIN:MAX",
        help="window of the other parity for a parity-changing operator, or of the --final "
        "nucleus (default: --hw)",
    )
    tn.add_argument(
        "--final",
        default=None,
        metavar="NUCLEUS",
        help="daughter of a beta decay (--op GT, F, beta): same A, Z +- 1",
    )
    beta = tn.add_argument_group("beta decay", "--op GT, F or beta with --final")
    beta.add_argument(
        "--ga",
        type=_nonnegative_float,
        default=None,
        help=f"g_A/g_V in log ft (default {GA_GV:g})",
    )
    beta.add_argument(
        "--quench",
        type=_nonnegative_float,
        default=None,
        metavar="Q",
        help="quenching of the GT operator in log ft: (g_A/g_V)^2 Q^2 B(GT) (default 1)",
    )
    beta.add_argument(
        "--cosmo-logft",
        action="store_true",
        help="--op GT: print CoSMo's log10(6145 / (1.27^2 B)) instead (for comparisons)",
    )

    about = "one-nucleon addition or removal strength, resolved and as strength functions"
    tr, adv = command("transfer", _cmd_transfer, about, "initial nucleus (A)")
    tr.add_argument("final", help="final nucleus (A + 1 or A - 1)")
    _system_args(tr, adv)
    _solver_args(tr, adv)
    _transfer_args(tr)

    about = "predict device memory and fit a levels run to GPUs (no tables are built)"
    pl, adv = command("plan", _cmd_plan, about, f"e.g. 56Ni, {xml}")
    _system_args(pl, adv)
    _nev_arg(pl)
    _cosmo_system_arg(pl)
    _solver_args(pl, adv, sizing_only=True)
    _gpu_args(pl)
    _plan_mode_args(pl)

    about = "Lanczos strength function from the ground state"
    st, adv = command("strength", _cmd_strength, about, None)
    _operator_command_args(st, adv)
    st.add_argument("--steps", type=_nonnegative, default=100)
    _estimate_args(st)

    about = "level density by stochastic Lanczos quadrature (raw quadrature to --out)"
    dn, adv = command("density", _cmd_density, about, None)
    _system_args(dn, adv)
    _density_args(dn)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``cosmo-gpu`` command."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if slurm_world()[1] > 1:  # every rank would run the whole command otherwise
        if args.command not in ("levels", "density", "transfer"):
            parser.error(
                f"{args.command} runs as one task; only levels, density and transfer run on "
                "several GPUs"
            )
        if args.matvec != "gpu":
            parser.error("several tasks in this srun step: use --matvec gpu (one per GPU)")
    try:  # bad input (space, Hamiltonian, parity, truncation, file) is a usage error: exit 2
        args.added = _added_terms(args)
        added = args.added.describe()
        if added and slurm_world()[0] == 0:
            sub = " and ".join(n for n in ("tt", "jj") if getattr(args.added, n))
            print(f"# --add: H + {added} MeV" + (f"; {sub} subtracted per level" if sub else ""))
        return int(args.func(args))
    except (ValueError, FileNotFoundError, NotImplementedError) as e:
        parser.error(str(e))
