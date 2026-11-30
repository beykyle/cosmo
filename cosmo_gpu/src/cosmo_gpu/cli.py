"""Command line: ``cosmo-gpu levels 24Mg sd usdb -n 10``, a ``.snt`` file or a CoSMo XML."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from cosmo_gpu.backend import Array, NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis
from cosmo_gpu.center_of_mass import j2_interaction
from cosmo_gpu.cosmo_xml import CosmoSystem, read_cosmo_xml
from cosmo_gpu.distributed import RunOptions, slurm_world
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.lanczos import SolverOptions, planned_basis
from cosmo_gpu.modelspace import parse_nucleus
from cosmo_gpu.one_nucleon import Channel, one_nucleon_strength
from cosmo_gpu.onthefly import OnTheFlyOperator, hamiltonian_operator
from cosmo_gpu.operator_tables import OperatorTables, hamiltonian_counts, jplus_counts
from cosmo_gpu.operators import (
    MatrixCache,
    State,
    Tensor,
    e2,
    expectation,
    m1,
    number,
    tensor_matrix,
    transition_strength,
)
from cosmo_gpu.plan import (
    DEVICES_MIB,
    HOST_BUILD_FACTOR,
    device_total_bytes,
    min_gpus,
    option,
    rank_shares,
    recommend,
    usable_bytes,
)
from cosmo_gpu.solve import (
    BAD_SPIN_TOL,
    DENSE_LIMIT,
    Levels,
    MatVecFn,
    SystemSetup,
    compute_levels,
    setup_system,
    solve_system,
)
from cosmo_gpu.strength import lanczos_strength
from cosmo_gpu.truncation import parse_hw


def _format_j(j: float) -> str:
    j2 = round(2 * j)
    if abs(2 * j - j2) > 2 * BAD_SPIN_TOL:
        return f"{j:.3f}?"
    return str(j2 // 2) if j2 % 2 == 0 else f"{j2}/2"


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


def _system_args(p: argparse.ArgumentParser) -> None:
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
    _advanced(p).add_argument(
        "--cosmo-float32",
        action="store_true",
        help="read interaction files in single precision, as CoSMo does",
    )


def _nev_arg(p: argparse.ArgumentParser) -> None:
    """``-n``: every subcommand but transfer (which counts with --initial and --resolved)."""
    p.add_argument("-n", "--nev", type=_positive, default=10, help="lowest states (default 10)")


def _advanced(p: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """Return the parser's "advanced" group: rarely needed options (comparisons, restart cap)."""
    for g in p._action_groups:
        if g.title == "advanced":
            return g
    return p.add_argument_group("advanced", "comparisons with KSHELL or CoSMo, long runs")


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
        choices=("auto", "gpu"),
        default="auto",
        help="H on the fly from tables on the CPU (auto) or the GPU (gpu)",
    )
    p.add_argument("--block", type=_positive, default=4)
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument(
        "--ncv", type=_positive, default=None, help="Lanczos basis size before a restart"
    )
    adv = _advanced(p)
    adv.add_argument(
        "--n-keep", type=_positive, default=None, help="Ritz vectors kept at a restart"
    )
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


def _solver_options(args: argparse.Namespace) -> SolverOptions:
    return SolverOptions(
        block=args.block,
        tol=args.tol,
        ncv=args.ncv,
        n_keep=args.n_keep,
        criterion=args.criterion,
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

    ``final`` marks the A +- 1 nucleus of transfer, whose window is ``--final-hw`` when
    given and whose 2M is whichever of ``--m2`` +- 1 has the smaller |M| (one nucleon connects
    the two bases either way; the smaller |M| keeps the most final J, since a basis at M lacks
    every J < |M|).
    """
    m2 = args.m2
    hw = args.hw
    if final:
        m2 = None if args.m2 is None else min(args.m2 + 1, args.m2 - 1, key=lambda x: (abs(x), -x))
        hw = args.final_hw or args.hw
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
    e0 = lev.ground_of_h()  # with --lawson the peaks are eigenvalues of H + beta_cm O
    for e, w in zip(st.energies, st.weights, strict=True):
        print(f"  {e:12.4f} {e - e0:10.4f} {w * scale:14.6f}")
    return 0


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

        from cosmo_gpu.backend_cuda import CupyBackend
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
    (zi, ni), (zf, nf) = parse_nucleus(args.nucleus), parse_nucleus(args.final)
    dz, dn = zf - zi, nf - ni
    if abs(dz) + abs(dn) != 1:
        msg = f"the final nucleus {args.final} must differ from {args.nucleus} by one nucleon"
        raise ValueError(msg)
    proton, add = dz != 0, dz + dn > 0
    li = _levels_for(args, args.nucleus, nev=args.initial)
    si = _states_or_report(li)
    if si is None:
        return 1
    si = si[: args.initial]
    src = li.basis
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
    e0_h = lf.ground_of_h() if lf is not None else 0.0  # the same, for the peaks (of H + beta O)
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
                ex = e - e0_h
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
    tr.add_argument("--initial", type=_positive, default=1, help="initial states (lowest)")
    tr.add_argument(
        "--resolved", type=_nonnegative, default=10, help="lowest final states resolved"
    )
    tr.add_argument(
        "--steps", type=_nonnegative, default=0, help="Lanczos steps per strength function"
    )
    tr.set_defaults(func=_cmd_transfer)


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``cosmo-gpu`` command."""
    parser = argparse.ArgumentParser(prog="cosmo-gpu", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    lv = sub.add_parser("levels", allow_abbrev=False, help="lowest levels of a nucleus")
    lv.add_argument("nucleus", help="e.g. 24Mg, or a CoSMo system file ending in .xml")
    lv.set_defaults(func=lambda a: _cmd_levels(a, parser))
    _system_args(lv)
    _nev_arg(lv)
    lv.add_argument("--system", default=None, help="system name in a multi-system CoSMo XML")
    _solver_args(lv)
    lv.add_argument(
        "--vectors",
        type=Path,
        default=None,
        metavar="DIR",
        help="write the eigenvectors here: vectors.npy and levels.npz (several GPUs: one shard "
        "per rank and layout.npz, read with cosmo_gpu.distributed.read_vectors)",
    )
    lv.add_argument(
        "--checkpoint",
        type=Path,
        nargs="?",
        const=Path.cwd(),
        default=None,
        metavar="DIR",
        help="multi-GPU: save the solver state at a restart every --checkpoint-every seconds, "
        "in DIR (created if needed; default: the current directory)",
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
    _nev_arg(tr)
    _solver_args(tr)
    _operator_args(tr)
    tr.set_defaults(func=_cmd_transitions)

    _transfer_parser(sub)
    _plan_parser(sub, parser)

    stp = sub.add_parser(
        "strength", allow_abbrev=False, help="Lanczos strength function from the ground state"
    )
    stp.add_argument("nucleus")
    _system_args(stp)
    _nev_arg(stp)
    _solver_args(stp)
    _operator_args(stp)
    stp.set_defaults(func=_cmd_strength)
    stp.add_argument("--steps", type=_nonnegative, default=100)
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
    _nev_arg(pl)
    pl.add_argument("--system", default=None, help="system name in a multi-system CoSMo XML")
    pl.add_argument("--m2", type=int, default=None, help="twice the total M (default lowest)")
    pl.add_argument("--block", type=_positive, default=4, help="Lanczos block size (default 4)")
    pl.add_argument(
        "--ncv", type=_positive, default=None, help="Lanczos basis size (default: solver's)"
    )
    _advanced(pl).add_argument(
        "--n-keep", type=_positive, default=None, help="Ritz vectors kept at a restart"
    )
    pl.add_argument(
        "--gpus",
        type=_gpu_counts,
        default=[1, 2, 4, 8],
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
    gpus: list[int] = args.gpus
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
        lay = rank_shares(h, j, n)
        req = option(lay, total, nev, dim, args.block, args.ncv, args.n_keep)
        rec = recommend(lay, total, nev, dim, args.block)
        if lay.idle:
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
        parser.error("--resume needs --checkpoint [DIR]")
    if args.nucleus.endswith(".xml"):
        return read_cosmo_xml(Path(args.nucleus), args.system, parity=args.parity)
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
    rank0 = slurm_world()[0] == 0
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
        print("# energies are eigenvalues of H + beta_cm O (N_cm not computed)")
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
