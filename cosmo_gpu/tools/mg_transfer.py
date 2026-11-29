"""6b step 6: one-nucleon addition and removal on 24Mg with PSDPF (psdpf) or FSU (spsdpf).

From the 24Mg 0hw+ ground state: neutron addition into 25Mg 0hw+ (sd) and 1hw- (fp), removal
into 23Mg 0hw+ (sd) and 1hw- (p). Both catalogue Hamiltonians carry their Lawson term (beta_cm =
10 MeV); energies are left unshifted, as CoSMo prints them. Also:

- the same channels from the 2+(1) and 4+(1) (``excited_channels``; sum rules per orbit over
  every J_f, with each state's own n_j);
- proton addition and removal (25Al, 23Na) from the ground state as a mirror check: the
  Hamiltonians are isospin symmetric without Coulomb and 24Mg is N = Z, so they must equal the
  neutron channels;
- psdpf only: the ground-state channels with exact O instead of com.int (beta_cm = 10 MeV) and
  with the thesis's Gloeckner-Lawson beta = 10 (beta_cm = 410 A^-4/3 MeV): shifts of the low
  states and the strength centroids (``lawson``).

For every channel (orbit j, final J): the total strength against the sum rule from n_j, a
fully reorthogonalized strength function whose converged Ritz states (residual/gap < PEAK_ERR)
are final states with their exact strength, and the overlaps with the lowest N_FINAL states of
each final space (cross-check). A^2 = |<f||T||0>|^2 / (2j + 1): summed over every final state
it is the vacancy (addition) or occupancy (removal) fraction of the orbit.

Writes mg_transfer_<interaction>.json and .csv to --out (the columns of the CoSMo overlap file:
sector,l,j,n_radial,label,Ex,eps,A with A = +sqrt(A^2), eigenvector signs being arbitrary, after
initial and final columns) and,
given a CoSMo overlap CSV, mg_transfer_vs_cosmo_<interaction>.json. Exits 1 if a gate
fails.

usage (from cosmo_gpu/): python tools/mg_transfer.py psdpf|fsu9 [cpu|gpu] [cosmo.csv] [--out DIR]
       python tools/mg_transfer.py compare psdpf cosmo.csv [--records DIR] [--out DIR]
           (from the saved record mg_transfer_psdpf.json in --records)
       python tools/mg_transfer.py window   (CoSMo's 25Mg- window against our 1hw- basis)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.center_of_mass import cm_interaction, with_lawson
from cosmo_gpu.cli import load_interaction
from cosmo_gpu.interaction import MSchemeInteraction, read_interaction, to_mscheme
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.modelspace import (
    CM_FILES,
    ModelSpace,
    load_hamiltonian_spec,
    load_model_space,
    parse_nucleus,
)
from cosmo_gpu.one_nucleon import one_nucleon_strength, transfer_terms
from cosmo_gpu.onthefly import OnTheFlyOperator, hamiltonian_operator, j_expectation
from cosmo_gpu.operator_tables import jplus_tables, transfer_tables
from cosmo_gpu.operators import State, expectation, number
from cosmo_gpu.spectroscopy import j2_interaction
from cosmo_gpu.truncation import make_truncation, parse_rejection

INTERACTIONS = {"psdpf": ("psdpf", "psdpf"), "fsu9": ("spsdpf", "fsu9")}
N_STEPS = 400  # reorthogonalized Lanczos steps per J part
N_FINAL = 40  # lowest final states per space, resolved by block Lanczos (cross-check)
N_INITIAL = 8  # lowest 24Mg states: the 2+(1) and 4+(1) are picked by J among them
PEAK_ERR = 1e-6  # converged Ritz state: residual / gap below this (A^2 good to ~2e-6 relative)
PEAK_MATCH = 0.01  # MeV: a CoSMo row beyond our resolved states matches a peak this close, 1:1
SPURIOUS_EX = 60.0  # MeV: the Lawson term puts spurious strength near 10 A MeV (~250 MeV) up
BETA_CM = 10.0  # MeV, the catalogue's Lawson strength (KSHELL's beta_cm)
GATE = {
    "sum_rule": 1e-10,
    "peak_vs_resolved": 1e-8,
    "n_cm_low": 1e-2,
    "excited_sum_rule": 1e-10,
    "mirror": 1e-8,  # 25Al, 23Na against 25Mg, 23Mg: isospin-symmetric H, N = Z, no Coulomb
    "lawson_exact": 2e-3,  # exact O against com.int's 6-digit O (psdpf): low-state energies
}
MIN_COUNT = {
    "sum_rule": 12,
    "peak_vs_resolved": 20,
    "n_cm_low": 10,
    "excited_sum_rule": 16,
    "mirror": 12,
    "lawson_exact": 5,
}
OPTS = SolverOptions(tol=1e-10)
# (final nucleus for neutrons, for protons, parity, hw window, addition?)
CHANNELS = [
    ("25Mg", "25Al", 1, (0, 0), True),
    ("25Mg", "25Al", -1, (1, 1), True),
    ("23Mg", "23Na", 1, (0, 0), False),
    ("23Mg", "23Na", -1, (1, 1), False),
]
Loader = Callable[[str], tuple[ModelSpace, int, int, MSchemeInteraction]]


class Ops:
    """H, J^2 and O on one basis, the transfer-operator factory and the backend."""

    def __init__(self, gpu: bool, basis: MBasis, inter: MSchemeInteraction) -> None:
        self.gpu = gpu
        j2i, cmi = j2_interaction(basis.space), cm_interaction(basis.space)
        if gpu:
            import cupy as cp

            from cosmo_gpu.backend_cupy import CupyBackend
            from cosmo_gpu.onthefly_cuda import CudaOperator, hamiltonian_cuda

            self.backend: VectorBackend = CupyBackend()
            self.h, self.j2 = hamiltonian_cuda(basis, inter), hamiltonian_cuda(basis, j2i)
            self.o = hamiltonian_cuda(basis, cmi)
            self.jp = CudaOperator(jplus_tables(basis)[0])
            self.factory = lambda t: CudaOperator(t).matvec
            self.dev = cp.asarray
        else:
            self.backend = NumpyBackend()
            self.h, self.j2 = hamiltonian_operator(basis, inter), hamiltonian_operator(basis, j2i)
            self.o = hamiltonian_operator(basis, cmi)
            self.jp = OnTheFlyOperator(jplus_tables(basis)[0])
            self.factory = lambda t: OnTheFlyOperator(t).matvec
            self.dev = np.asarray


def _basis(space: ModelSpace, z: int, n: int, parity: int, hw: tuple[int, int]) -> MBasis:
    return build_basis(space, z, n, None, parity, make_truncation(space, z, n, hw))


def _lowest(
    ops: Ops, basis: MBasis, nev: int
) -> tuple[NDArray[np.float64], Any, NDArray[np.int64], NDArray[np.float64]]:
    """Lowest states: energies, vectors (backend), 2J, residuals."""
    res = block_lanczos(ops.h.matvec, basis.dim, min(nev, basis.dim), ops.backend, OPTS)
    j2 = np.rint(2 * j_expectation(res.eigenvectors, ops.jp, basis.m2)).astype(np.int64)
    return res.eigenvalues, res.eigenvectors, j2, res.residuals


def _n_cm(ops: Ops, vecs: Array, a: int) -> NDArray[np.float64]:
    ov = ops.o.matvec(vecs)
    num = np.diag(ops.backend.inner(vecs, ov))
    return np.asarray(num / np.diag(ops.backend.inner(vecs, vecs)) / a, dtype=np.float64)


def _label(two_j: int, parity: int, k: int) -> str:
    j = f"{two_j // 2}" if two_j % 2 == 0 else f"{two_j}/2"
    return f"{j}{'+' if parity > 0 else '-'}({k})"


def _labels(j2: NDArray[np.int64], parity: int) -> list[str]:
    """Labels of a space's lowest states: index among the states of the same 2J."""
    count: dict[int, int] = {}
    out = []
    for two_j in j2.tolist():
        count[two_j] = count.get(two_j, 0) + 1
        out.append(_label(two_j, parity, count[two_j]))
    return out


def catalogue(space_name: str, ham: str) -> Loader:
    """Load the catalogue Hamiltonian (its own Lawson term included)."""
    return lambda nucleus: load_interaction(nucleus, space_name, ham)


def exact_lawson(space_name: str, ham: str, beta_cm: Callable[[int], float]) -> Loader:
    """Load the catalogue Hamiltonian without its CM file, plus exact beta_cm(A) O."""
    space = load_model_space(space_name)
    spec = load_hamiltonian_spec(ham, space_name)
    bare = replace(spec, files=tuple(f for f in spec.files if f.path.stem.lower() not in CM_FILES))

    def load(nucleus: str) -> tuple[ModelSpace, int, int, MSchemeInteraction]:
        z, n = parse_nucleus(nucleus)
        zv, nv = z - space.core_z, n - space.core_n
        inter = to_mscheme(read_interaction(bare, space, zv + nv))
        return space, zv, nv, with_lawson(inter, space, beta_cm(z + n))

    return load


@dataclass
class Final:
    """One final space solved: basis, operators and its lowest states."""

    nucleus: str
    parity: int
    hw: tuple[int, int]
    add: bool
    basis: MBasis
    ops: Ops
    e: NDArray[np.float64]
    v: Any
    j2: NDArray[np.int64]
    residuals: NDArray[np.float64]
    n_cm: NDArray[np.float64]
    labels: list[str]
    seconds: float

    def record(self) -> dict[str, Any]:
        """Summary of the space for the JSON record."""
        return {
            "dim": self.basis.dim,
            "lowest_E": self.e[:10].tolist(),
            "lowest_2J": self.j2[:10].tolist(),
            "n_cm_lowest5": self.n_cm.tolist(),
            "max_residual": float(np.max(self.residuals)),
            "seconds": self.seconds,
        }


def solve_final(
    load: Loader, gpu: bool, nucleus: str, parity: int, hw: tuple[int, int], add: bool, nev: int
) -> Final:
    """Build and solve one final space."""
    t0 = time.perf_counter()
    space, zf, nf, inter = load(nucleus)
    dst = _basis(space, zf, nf, parity, hw)
    ops = Ops(gpu, dst, inter)
    e, v, j2, res = _lowest(ops, dst, nev)
    ncm = _n_cm(ops, v[: min(5, len(e))], sum(parse_nucleus(nucleus)))
    sec = round(time.perf_counter() - t0, 1)
    return Final(nucleus, parity, hw, add, dst, ops, e, v, j2, res, ncm, _labels(j2, parity), sec)


@dataclass
class Initial:
    """24Mg and its states: basis, operators, energies, vectors (backend), 2J."""

    space: ModelSpace
    basis: MBasis
    ops: Ops
    e: NDArray[np.float64]
    v: Any
    j2: NDArray[np.int64]
    residuals: NDArray[np.float64]
    labels: list[str]

    def n_j(self, k: int, proton: bool) -> NDArray[np.float64]:
        """Occupation of every orbit (one species) in state ``k``."""
        st = State(self.ops.backend.to_host(self.v[k : k + 1])[0], self.basis, int(self.j2[k]))
        return np.array(
            [expectation(number(self.space, o, proton), st) for o in range(self.space.n_orbits)]
        )


def solve_initial(load: Loader, gpu: bool, nev: int) -> Initial:
    """24Mg 0hw+: its lowest ``nev`` states."""
    space, zv, nv, inter = load("24Mg")
    src = _basis(space, zv, nv, 1, (0, 0))
    ops = Ops(gpu, src, inter)
    e, v, j2, res = _lowest(ops, src, nev)
    return Initial(space, src, ops, e, v, j2, res, _labels(j2, 1))


class Gates:
    """Worst deviation and number of comparisons per gate."""

    def __init__(self) -> None:
        self.worst = dict.fromkeys(GATE, 0.0)
        self.count = dict.fromkeys(GATE, 0)

    def add(self, name: str, dev: float) -> None:
        """One comparison (NaN counts as a failure)."""
        self.worst[name] = max(self.worst[name], dev if np.isfinite(dev) else np.inf)
        self.count[name] += 1

    def passed(self, names: list[str]) -> bool:
        """Every gate in ``names`` within its limit, with enough comparisons."""
        return all(self.worst[k] <= GATE[k] and self.count[k] >= MIN_COUNT[k] for k in names)


def channels(
    ini: Initial, k: int, fin: Final, proton: bool, gates: Gates | None
) -> list[dict[str, Any]]:
    """Strength from 24Mg state ``k`` into ``fin``: one record per (orbit, J_f).

    ``A2`` = |<f||T||i>|^2 / ((2J_i+1)(2j+1)): summed over every final state and J_f it is the
    vacancy (addition) or occupancy (removal) fraction of the orbit, as CoSMo's A^2 from 0+.
    ``S`` of a resolved state is |<f||T||i>|^2 / (2J_heavy+1), J_heavy that of the A+1 nucleus.
    """
    space, ops, add = ini.space, fin.ops, fin.add
    vec, ji2 = ini.v[k : k + 1], int(ini.j2[k])
    chans = one_nucleon_strength(
        ini.basis,
        fin.basis,
        proton,
        vec,
        ini.j2[k : k + 1],
        ops.factory,
        ops.h.matvec,
        ops.j2.matvec,
        ops.backend,
        initial_j2_matvec=ini.ops.j2.matvec,
        n_steps=N_STEPS,
        reorthogonalize=True,
        final=fin.v,
        final_j2=fin.j2,
    )
    out = []
    for c in chans:
        o = space.orbits[c.orbit]
        norm = (ji2 + 1) * (o.j2 + 1)
        resolved = (c.resolved**2 / norm).tolist()
        peaks = []
        if c.strength is not None and np.isfinite(c.scale):
            err = c.strength.vector_errors()
            for e, w, r, ve in zip(
                c.strength.energies, c.strength.weights, c.strength.residuals, err, strict=True
            ):
                ok = bool(ve < PEAK_ERR)
                a2 = float(w * c.scale / norm)
                if a2 < 1e-10:
                    continue
                peaks.append(
                    {
                        "E": float(e),
                        "A2": a2,
                        "residual": float(r),
                        "vector_error": float(ve),
                        "converged": ok,
                    }
                )
                same = np.flatnonzero((fin.j2 == c.jf2) & (np.abs(fin.e - e) < 1e-7))
                if ok and len(same) and gates is not None:  # against the resolved state
                    gates.add("peak_vs_resolved", abs(a2 - resolved[int(same[0])]))
        # spurious share of this channel's pivot: <p|O|p> / (A <p|p>)
        kind, cc, aa, _ = transfer_terms(ini.basis, fin.basis, c.orbit, proton)
        piv = ops.factory(transfer_tables(fin.basis, ini.basis, kind, cc, aa, [1.0]))(vec)
        a_f = sum(parse_nucleus(fin.nucleus))
        nonzero = float(np.diag(ops.backend.inner(piv, piv))[0]) > 0
        out.append(
            {
                "initial": ini.labels[k],
                "initial_E": float(ini.e[k]),
                "sector": "particle" if add else "hole",
                "final": fin.nucleus,
                "parity": fin.parity,
                "hw": list(fin.hw),
                "dim": fin.basis.dim,
                "orbit": o.name,
                "n": o.n,
                "l": o.l,
                "two_j": o.j2,
                "two_jf": c.jf2,
                "measurable": bool(np.isfinite(c.scale)),
                "sum_A2": c.total / norm,
                "remainder_A2": c.remainder / norm,
                "pivot_n_cm": float(_n_cm(ops, piv, a_f)[0]) if nonzero else 0.0,
                "peaks": peaks,
                "resolved": [
                    {
                        "label": fin.labels[b],
                        "E": float(fin.e[b]),
                        "A2": resolved[b],
                        "S": float(c.resolved[b] ** 2 / ((fin.j2[b] if add else ji2) + 1)),
                    }
                    for b in range(len(fin.e))
                    if fin.j2[b] == c.jf2
                ],
            }
        )
    return out


def sum_rules(
    chs: list[dict[str, Any]], ini: Initial, k: int, proton: bool, gates: Gates, gate: str
) -> list[dict[str, Any]]:
    """Per orbit: the A2 summed over J_f against 1 - n_j/(2j+1) (addition) or n_j/(2j+1)."""
    n_j = ini.n_j(k, proton)
    out = []
    keys = sorted({(c["final"], c["parity"], c["orbit"]) for c in chs})
    for nucleus, parity, orbit in keys:
        cs = [c for c in chs if (c["final"], c["parity"], c["orbit"]) == (nucleus, parity, orbit)]
        oi = [x.name for x in ini.space.orbits].index(orbit)
        frac = n_j[oi] / (ini.space.orbits[oi].j2 + 1)
        rule = (1.0 - frac) if cs[0]["sector"] == "particle" else frac
        complete = all(c["measurable"] for c in cs)
        total = sum(c["sum_A2"] for c in cs) if complete else None
        if total is not None:
            gates.add(gate, abs(total - rule))
        for c in cs:
            c["rule"] = rule
        out.append(
            {
                "initial": ini.labels[k],
                "final": nucleus,
                "parity": parity,
                "orbit": orbit,
                "sum_A2": total,
                "rule": rule,
                "n_jf": len(cs),
                "complete": complete,
            }
        )
    return out


def finish(chs: list[dict[str, Any]], ground: dict[str, float]) -> None:
    """Excitation energies, physical (below SPURIOUS_EX) and converged strength per channel."""
    for ch in chs:
        egs = ground[ch["final"]]
        for r in ch["resolved"]:
            r["Ex"] = r["E"] - egs
        for p in ch["peaks"]:
            p["Ex"] = p["E"] - egs
        phys = [p for p in ch["peaks"] if p["Ex"] < SPURIOUS_EX]
        ch["physical_A2"] = sum(p["A2"] for p in phys)
        ch["spurious_A2"] = ch["sum_A2"] - ch["physical_A2"]  # Lawson-shifted, ~ pivot N_cm
        ch["physical_centroid_Ex"] = (
            sum(p["A2"] * p["Ex"] for p in phys) / ch["physical_A2"] if ch["physical_A2"] else None
        )
        conv = [p for p in phys if p["converged"]]
        ch["converged_A2"] = sum(p["A2"] for p in conv)
        ch["n_converged"] = len(conv)


def csv_rows(chs: list[dict[str, Any]], e_initial: float) -> list[dict[str, Any]]:
    """Rows in the CoSMo overlap file's columns (plus initial and final): resolved states."""
    rows = []
    for ch in chs:
        for r in ch["resolved"]:
            if r["A2"] < 1e-10:
                continue
            eps = (r["E"] - e_initial) if ch["sector"] == "particle" else (e_initial - r["E"])
            rows.append(
                {
                    "initial": ch["initial"],
                    "final": ch["final"],
                    "sector": ch["sector"],
                    "l": ch["l"],
                    "j": ch["two_j"] / 2,
                    "n_radial": ch["n"],
                    "label": r["label"],
                    "Ex": round(r["Ex"], 3),
                    "eps": round(eps, 3),
                    "A": float(np.sqrt(r["A2"])),
                }
            )
    return rows


def _pick(ini: Initial, two_j: int) -> int:
    """Index of the lowest 24Mg state of this 2J."""
    hits = np.flatnonzero(ini.j2 == two_j)
    if not len(hits):
        msg = f"no 24Mg state with 2J = {two_j} among the lowest {len(ini.e)}"
        raise RuntimeError(msg)
    return int(hits[0])


def mirror(neutron: list[dict[str, Any]], proton: list[dict[str, Any]], gates: Gates) -> float:
    """Worst |difference| of A2 sums, resolved E and A2 between mirror channels."""
    key = ("sector", "orbit", "two_jf", "parity")
    by = {tuple(c[k] for k in key): c for c in neutron}
    worst = 0.0
    for c in proton:
        n = by[tuple(c[k] for k in key)]
        dev = abs(c["sum_A2"] - n["sum_A2"])
        for rp, rn in zip(c["resolved"], n["resolved"], strict=True):
            dev = max(dev, abs(rp["E"] - rn["E"]), abs(rp["A2"] - rn["A2"]))
        gates.add("mirror", dev)
        worst = max(worst, dev)
    return worst


def run(name: str, device: str, out_dir: Path) -> dict[str, Any]:
    """Every part for one interaction; returns the record (and writes the CSV to ``out_dir``)."""
    space_name, ham = INTERACTIONS[name]
    gpu = device == "gpu"
    load = catalogue(space_name, ham)
    rec: dict[str, Any] = {"interaction": name, "space": space_name, "device": device}
    gates = Gates()
    t0 = time.perf_counter()
    ini = solve_initial(load, gpu, N_INITIAL)
    excited = [_pick(ini, 4), _pick(ini, 8)]  # 2+(1), 4+(1)
    rec["24Mg"] = {
        "dim": ini.basis.dim,
        "E": ini.e.tolist(),
        "two_j": ini.j2.tolist(),
        "labels": ini.labels,
        "residuals": ini.residuals.tolist(),
        "n_cm": _n_cm(ini.ops, ini.v, 24).tolist(),
        "seconds": round(time.perf_counter() - t0, 1),
        "n_j": {o.name: float(x) for o, x in zip(ini.space.orbits, ini.n_j(0, False), strict=True)},
    }
    base: list[dict[str, Any]] = []
    exc: list[dict[str, Any]] = []
    mir: list[dict[str, Any]] = []
    ground: dict[str, float] = {}
    for nuc_n, nuc_p, parity, hw, add in CHANNELS:
        fin = solve_final(load, gpu, nuc_n, parity, hw, add, N_FINAL)
        for x in fin.n_cm:
            gates.add("n_cm_low", abs(float(x)))
        ground[nuc_n] = min(ground.get(nuc_n, np.inf), float(fin.e[0]))
        rec[f"{nuc_n}_{'+' if parity > 0 else '-'}"] = fin.record()
        print(nuc_n, parity, fin.record(), flush=True)
        base += channels(ini, 0, fin, False, gates)
        for k in excited:
            exc += channels(ini, k, fin, False, gates)
        del fin
        pfin = solve_final(load, gpu, nuc_p, parity, hw, add, N_FINAL)
        ground[nuc_p] = min(ground.get(nuc_p, np.inf), float(pfin.e[0]))
        mir += channels(ini, 0, pfin, True, None)
        del pfin
    rec["sum_rules"] = sum_rules(base, ini, 0, False, gates, "sum_rule")
    rec["excited_sum_rules"] = [
        s
        for k in excited
        for s in sum_rules(
            [c for c in exc if c["initial"] == ini.labels[k]],
            ini,
            k,
            False,
            gates,
            "excited_sum_rule",
        )
    ]
    for chs in (base, exc, mir):
        finish(chs, ground)
    rec["mirror_max_dev"] = mirror(base, mir, gates)
    rec["channels"] = base
    rec["excited_channels"] = exc
    rec["ground_E"] = {k: v for k, v in ground.items() if k.endswith("Mg")} | {
        "24Mg": float(ini.e[0])
    }
    rec["mirror_ground_E"] = {k: v for k, v in ground.items() if not k.endswith("Mg")}
    names = ["sum_rule", "peak_vs_resolved", "n_cm_low", "excited_sum_rule", "mirror"]
    if name == "psdpf":
        rec["lawson"] = lawson(space_name, ham, gpu, rec, gates)
        names.append("lawson_exact")
    rec["gates"] = {k: gates.worst[k] for k in names}
    rec["gate_counts"] = {k: gates.count[k] for k in names}
    rec["gate_limits"] = {k: GATE[k] for k in names}
    rec["gate_min_counts"] = {k: MIN_COUNT[k] for k in names}
    rec["passed"] = gates.passed(names)
    rows = csv_rows(base, float(ini.e[0]))
    for k in excited:
        rows += csv_rows([c for c in exc if c["initial"] == ini.labels[k]], float(ini.e[k]))
    out = out_dir / f"mg_transfer_{name}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rec


def lawson(
    space_name: str, ham: str, gpu: bool, rec: dict[str, Any], gates: Gates
) -> dict[str, Any]:
    """Ground-state neutron channels with exact O: beta_cm = 10 MeV and the thesis beta = 10.

    Gloeckner-Lawson beta = 10 with hbar omega = 41 A^-1/3 MeV is beta_cm = beta hbar omega / A
    = 410 A^-4/3 MeV per nucleus (5.6-6.3 MeV here). The low states hardly move (their N_cm is
    small); the channel centroids move with the spurious admixture of the pivots.
    """
    variants = {
        "exact_10": lambda a: BETA_CM,
        "thesis_beta10": lambda a: 410.0 * a ** (-4.0 / 3.0),
    }
    out: dict[str, Any] = {}
    for vname, beta in variants.items():
        load = exact_lawson(space_name, ham, beta)
        ini = solve_initial(load, gpu, 3)
        chs: list[dict[str, Any]] = []
        ground: dict[str, float] = {}
        lows: dict[str, list[float]] = {"24Mg": ini.e.tolist()}
        for nuc, _, parity, hw, add in CHANNELS:
            fin = solve_final(load, gpu, nuc, parity, hw, add, 10)
            ground[nuc] = min(ground.get(nuc, np.inf), float(fin.e[0]))
            lows[f"{nuc}_{'+' if parity > 0 else '-'}"] = fin.e[:5].tolist()
            chs += channels(ini, 0, fin, False, None)
            del fin
        finish(chs, ground)
        if vname == "exact_10":  # against com.int's rounded O (the catalogue run)
            gates.add("lawson_exact", abs(lows["24Mg"][0] - rec["24Mg"]["E"][0]))
            for key, es in lows.items():
                if key != "24Mg":
                    for a, b in zip(es, rec[key]["lowest_E"], strict=False):
                        gates.add("lawson_exact", abs(a - b))
        out[vname] = {
            "beta_cm": {n: beta(a) for n, a in (("24Mg", 24), ("25Mg", 25), ("23Mg", 23))},
            "lowest_E": lows,
            "channels": [
                {
                    k: ch[k]
                    for k in (
                        "sector",
                        "final",
                        "parity",
                        "orbit",
                        "two_jf",
                        "sum_A2",
                        "physical_A2",
                        "spurious_A2",
                        "physical_centroid_Ex",
                        "pivot_n_cm",
                    )
                }
                for ch in chs
            ],
        }
    a, b = out["exact_10"], out["thesis_beta10"]
    out["shift_low_E"] = {  # thesis minus beta_cm = 10, MeV
        k: [y - x for x, y in zip(a["lowest_E"][k], b["lowest_E"][k], strict=True)]
        for k in a["lowest_E"]
    }
    out["shift_centroid_Ex"] = [
        {
            "final": ca["final"],
            "parity": ca["parity"],
            "orbit": ca["orbit"],
            "shift": (cb["physical_centroid_Ex"] - ca["physical_centroid_Ex"])
            if ca["physical_centroid_Ex"] is not None and cb["physical_centroid_Ex"] is not None
            else None,
            "physical_A2": [ca["physical_A2"], cb["physical_A2"]],
        }
        for ca, cb in zip(a["channels"], b["channels"], strict=True)
    ]
    return out


def compare(rec: dict[str, Any], cosmo_csv: Path) -> dict[str, Any]:
    """Match the CoSMo overlap rows to our resolved states (label) or converged peaks (energy)."""
    ours: dict[tuple[str, int, float, str], tuple[float, float]] = {}
    peaks: dict[tuple[str, int, float, int, int], list[tuple[float, float]]] = {}
    for ch in rec["channels"]:
        par = ch["parity"]
        for r in ch["resolved"]:
            ours[(ch["sector"], ch["l"], ch["two_j"] / 2, r["label"])] = (r["Ex"], r["A2"])
        peaks[(ch["sector"], ch["l"], ch["two_j"] / 2, ch["two_jf"], par)] = [
            (p["Ex"], p["A2"]) for p in ch["peaks"] if p["converged"]
        ]
    rows = list(csv.DictReader(cosmo_csv.open()))
    out: list[dict[str, Any]] = []
    sums: dict[str, dict[str, float]] = {}
    for r in rows:
        key = (r["sector"], int(r["l"]), float(r["j"]), r["label"])
        a2 = float(r["A"]) ** 2
        ch_key = f"{r['sector']} l={r['l']} j={r['j']}"
        sums.setdefault(ch_key, {"cosmo": 0.0})["cosmo"] += a2
        hit = ours.get(key)
        how = "label"
        if hit is None:  # beyond our resolved states: nearest converged peak of that J pi
            two_jf, par = _parse_label(r["label"])
            cand = peaks.get((r["sector"], int(r["l"]), float(r["j"]), two_jf, par), [])
            near = [c for c in cand if abs(c[0] - float(r["Ex"])) < PEAK_MATCH]
            if len(near) == 1:  # one converged peak of that J pi within PEAK_MATCH: unambiguous
                hit, how = near[0], "peak"
        out.append(
            {
                "sector": r["sector"],
                "l": int(r["l"]),
                "j": float(r["j"]),
                "label": r["label"],
                "cosmo_Ex": float(r["Ex"]),
                "cosmo_A2": a2,
                "match": how if hit else None,
                "ours_Ex": hit[0] if hit else None,
                "ours_A2": hit[1] if hit else None,
            }
        )
    for ch in rec["channels"]:
        k = f"{ch['sector']} l={ch['l']} j={ch['two_j'] / 2}"
        s = sums.setdefault(k, {"cosmo": 0.0})
        s["ours_total"] = s.get("ours_total", 0.0) + ch["sum_A2"]
        s["rule"] = ch["rule"]
    claims: dict[tuple[str, int, float, float], list[int]] = {}
    for i, x in enumerate(out):  # one peak, one CoSMo row: rows sharing a peak are unmatched
        if x["match"] == "peak":
            claims.setdefault((x["sector"], x["l"], x["j"], x["ours_Ex"]), []).append(i)
    for rows_i in claims.values():
        if len(rows_i) > 1:
            for i in rows_i:
                out[i].update(match=None, ours_Ex=None, ours_A2=None, shared_peak=True)
    for x in out:  # CoSMo's 23Mg negative-parity rows: another space (p closed), see the report
        x["comparable"] = not (x["sector"] == "hole" and _parse_label(x["label"])[1] < 0)
    matched = [x for x in out if x["match"] and x["comparable"]]
    low = [x for x in matched if x["match"] == "label"]
    peak = [x for x in matched if x["match"] == "peak"]
    return {
        "n_cosmo": len(rows),
        "n_not_comparable": sum(not x["comparable"] for x in out),
        "n_matched_by_peak": len(peak),
        "max_dA2_peak": max((abs(x["ours_A2"] - x["cosmo_A2"]) for x in peak), default=None),
        "n_matched": len(matched),
        "n_matched_by_label": len(low),
        "max_dA2_label": max((abs(x["ours_A2"] - x["cosmo_A2"]) for x in low), default=None),
        "max_dEx_label": max((abs(x["ours_Ex"] - x["cosmo_Ex"]) for x in low), default=None),
        "channel_sums": sums,
        "rows": out,
    }


def _parse_label(label: str) -> tuple[int, int]:
    """("5/2+(3)") -> (5, +1): doubled J and parity of a CoSMo level label."""
    head = label.split("(")[0]
    j, par = head[:-1], 1 if head[-1] == "+" else -1
    two_j = int(j.split("/")[0]) if "/" in j else 2 * int(j)
    return two_j, par


def main(name: str, device: str, cosmo_csv: Path | None, out_dir: Path) -> int:
    """Run one interaction and write the records to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = run(name, device, out_dir)
    (out_dir / f"mg_transfer_{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    if cosmo_csv is not None and name == "psdpf":  # CoSMo's overlap file is PSDPF: like with like
        cmp = compare(rec, cosmo_csv)
        (out_dir / f"mg_transfer_vs_cosmo_{name}.json").write_text(json.dumps(cmp, indent=1) + "\n")
        print({k: v for k, v in cmp.items() if k not in ("rows", "channel_sums")})
    print(json.dumps({"gates": rec["gates"], "passed": rec["passed"]}))
    return 0 if rec["passed"] else 1


def compare_saved(name: str, cosmo_csv: Path, records: Path, out_dir: Path) -> int:
    """Redo the CoSMo comparison from the saved ``mg_transfer_<name>.json`` in ``records``."""
    saved = records / f"mg_transfer_{name}.json"
    if not saved.exists() or not cosmo_csv.exists():
        missing = saved if not saved.exists() else cosmo_csv
        print(
            f"{missing} not found: give the records directory holding it with --records, or "
            f"run python tools/mg_transfer.py {name} gpu first",
            file=sys.stderr,
        )
        return 2
    cmp = compare(json.loads(saved.read_text()), cosmo_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"mg_transfer_vs_cosmo_{name}.json").write_text(json.dumps(cmp, indent=1) + "\n")
    print({k: v for k, v in cmp.items() if k not in ("rows", "channel_sums")})
    return 0


def _window_gate() -> dict[str, int]:
    """CoSMo's 25Mg- window (p 11-12, sd 8-10, pf 0-1) against our 1hw- basis (psdpf)."""
    sp = load_model_space("psdpf")
    rules = tuple(
        parse_rejection(r, sp)
        for r in ("0p3,0p1:pn:11:12", "0d5,0d3,1s1:pn:8:10", "0f7,0f5,1p3,1p1:pn:0:1")
    )
    # the window holds at most 2hw (p11 sd9 pf1), so a 0-2hw cap does not cut it; without a cap
    # the species bases would enumerate every determinant (C(38, 11) neutrons) and run out of memory
    a = build_basis(sp, 10, 11, None, -1, make_truncation(sp, 10, 11, (0, 2), rules)).dim
    b = _basis(sp, 10, 11, -1, (1, 1)).dim
    return {"cosmo_window": a, "one_hw": b}


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--out",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory of the records written (created if missing; default: current directory)",
    )
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="NAME|compare|window")
    for name in INTERACTIONS:
        run_p = sub.add_parser(name, parents=[common], help=f"run every part with {name}")
        run_p.add_argument("device", nargs="?", default="cpu", choices=("cpu", "gpu"))
        run_p.add_argument(
            "cosmo_csv",
            nargs="?",
            type=Path,
            metavar="cosmo.csv",
            help="CoSMo overlap CSV to compare with (psdpf only)",
        )
    cmp_p = sub.add_parser(
        "compare", parents=[common], help="redo the CoSMo comparison from a saved record"
    )
    cmp_p.add_argument("name", choices=list(INTERACTIONS))
    cmp_p.add_argument("cosmo_csv", type=Path, metavar="cosmo.csv")
    cmp_p.add_argument(
        "--records",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory holding mg_transfer_<name>.json (default: current directory)",
    )
    sub.add_parser("window", help="CoSMo's 25Mg- window against our 1hw- basis (psdpf)")
    return parser


if __name__ == "__main__":
    args = _parser().parse_args()
    if args.command == "compare":
        sys.exit(compare_saved(args.name, args.cosmo_csv, args.records, args.out))
    if args.command == "window":
        print(_window_gate())
        sys.exit(0)
    sys.exit(main(args.command, args.device, args.cosmo_csv, args.out))
