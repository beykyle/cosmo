"""6b step 6: neutron addition and removal on 24Mg with PSDPF (psdpf) or FSU (spsdpf).

From the 24Mg 0hw+ ground state: addition into 25Mg 0hw+ (sd) and 1hw- (fp), removal into
23Mg 0hw+ (sd) and 1hw- (p). Both catalogue Hamiltonians carry their Lawson term (beta_cm =
10 MeV); energies are left unshifted, as CoSMo prints them.

For every channel (orbit j, final J): the total strength against the sum rule from n_j, a
fully reorthogonalized strength function whose converged Ritz states (residual/gap < PEAK_ERR)
are final states with their exact strength, and the overlaps with the lowest N_FINAL states of
each final space (cross-check). A^2 = |<f||T||0>|^2 / (2j + 1): summed over every final state
it is the vacancy (addition) or occupancy (removal) fraction of the orbit.

Writes tools/mg_transfer_<interaction>.json and .csv (the columns of the CoSMo overlap file:
sector,l,j,n_radial,label,Ex,eps,A with A = +sqrt(A^2), eigenvector signs being arbitrary) and,
given a CoSMo overlap CSV, tools/mg_transfer_vs_cosmo_<interaction>.json. Exits 1 if a gate
fails.

usage (from cosmo_gpu/): python tools/mg_transfer.py psdpf|fsu9 cpu|gpu [cosmo.csv]
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array, NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.center_of_mass import cm_interaction
from cosmo_gpu.cli import load_interaction
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.modelspace import ModelSpace
from cosmo_gpu.one_nucleon import one_nucleon_strength, transfer_terms
from cosmo_gpu.onthefly import OnTheFlyOperator, hamiltonian_operator, j_expectation
from cosmo_gpu.operator_tables import jplus_tables, transfer_tables
from cosmo_gpu.operators import State, expectation, number
from cosmo_gpu.spectroscopy import j2_interaction
from cosmo_gpu.truncation import make_truncation, parse_rejection

ROOT = Path(__file__).resolve().parents[1]
INTERACTIONS = {"psdpf": ("psdpf", "psdpf"), "fsu9": ("spsdpf", "fsu9")}
N_STEPS = 400  # reorthogonalized Lanczos steps per J part
N_FINAL = 40  # lowest final states per space, resolved by block Lanczos (cross-check)
PEAK_ERR = 1e-6  # converged Ritz state: residual / gap below this (A^2 good to ~2e-6 relative)
PEAK_MATCH = 0.01  # MeV: a CoSMo row beyond our resolved states matches a peak this close, 1:1
SPURIOUS_EX = 60.0  # MeV: the Lawson term puts spurious strength near 10 A MeV (~250 MeV) up
MIN_COUNT = {"sum_rule": 12, "peak_vs_resolved": 20, "n_cm_low": 10}  # comparisons per gate
OPTS = SolverOptions(tol=1e-10)
# (final nucleus, parity, hw window, addition?)
CHANNELS = [
    (25, 1, (0, 0), True),
    (25, -1, (1, 1), True),
    (23, 1, (0, 0), False),
    (23, -1, (1, 1), False),
]
GATE = {"sum_rule": 1e-10, "peak_vs_resolved": 1e-8, "n_cm_low": 1e-2}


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


def run(name: str, device: str) -> dict[str, Any]:  # noqa: PLR0912, PLR0915 (one gate script)
    """Every channel of one interaction; returns the record."""
    space_name, ham = INTERACTIONS[name]
    gpu = device == "gpu"
    rec: dict[str, Any] = {"interaction": name, "space": space_name, "device": device}
    space, zv, nv, inter24 = load_interaction("24Mg", space_name, ham)
    src = _basis(space, zv, nv, 1, (0, 0))
    ops24 = Ops(gpu, src, inter24)
    t0 = time.perf_counter()
    e24, v24, j24, r24 = _lowest(ops24, src, 3)
    gs = v24[:1]
    rec["24Mg"] = {
        "dim": src.dim,
        "E": e24.tolist(),
        "two_j": j24.tolist(),
        "residuals": r24.tolist(),
        "n_cm": _n_cm(ops24, v24, 24).tolist(),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    host_gs = ops24.backend.to_host(gs)[0]
    st = State(host_gs, src, int(j24[0]))
    n_j = {o: expectation(number(space, o, False), st) for o in range(space.n_orbits)}
    rec["24Mg"]["n_j"] = {space.orbits[o].name: v for o, v in n_j.items()}
    gates: dict[str, float] = {"sum_rule": 0.0, "peak_vs_resolved": 0.0, "n_cm_low": 0.0}
    counts = dict.fromkeys(gates, 0)
    rows: list[dict[str, Any]] = []
    ground: dict[int, float] = {}
    channels: list[dict[str, Any]] = []
    for a_f, parity, hw, add in CHANNELS:
        t0 = time.perf_counter()
        _, zf, nf, inter_f = load_interaction(f"{a_f}Mg", space_name, ham)
        dst = _basis(space, zf, nf, parity, hw)
        ops = Ops(gpu, dst, inter_f)
        ef, vf, jf, rf = _lowest(ops, dst, N_FINAL)
        ncm_f = _n_cm(ops, vf[: min(5, len(ef))], a_f)
        gates["n_cm_low"] = max(gates["n_cm_low"], float(np.abs(ncm_f).max()))
        counts["n_cm_low"] += len(ncm_f)
        ground[a_f] = min(ground.get(a_f, np.inf), float(ef[0]))
        chans = one_nucleon_strength(
            src,
            dst,
            False,
            gs,
            j24[:1],
            ops.factory,
            ops.h.matvec,
            ops.j2.matvec,
            ops.backend,
            initial_j2_matvec=ops24.j2.matvec,
            n_steps=N_STEPS,
            reorthogonalize=True,
            final=vf,
            final_j2=jf,
        )
        sector = "particle" if add else "hole"
        for c in chans:
            o = space.orbits[c.orbit]
            rule = (1.0 - n_j[c.orbit] / (o.j2 + 1)) if add else n_j[c.orbit] / (o.j2 + 1)
            total = c.total / (o.j2 + 1)  # sum of A^2 over this J_f (the only one from 0+)
            gates["sum_rule"] = max(
                gates["sum_rule"], abs(total - rule) if np.isfinite(total) else np.inf
            )
            counts["sum_rule"] += 1
            resolved = (c.resolved**2 / (o.j2 + 1)).tolist()
            peaks = []
            if c.strength is not None:
                err = c.strength.vector_errors()
                for e, w, r, ve in zip(
                    c.strength.energies, c.strength.weights, c.strength.residuals, err, strict=True
                ):
                    ok = bool(ve < PEAK_ERR)
                    a2 = float(w * c.scale / (o.j2 + 1))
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
                    if ok:  # against the resolved state at this energy, if it is among them
                        same = np.flatnonzero((jf == c.jf2) & (np.abs(ef - e) < 1e-7))
                        if len(same):
                            gates["peak_vs_resolved"] = max(
                                gates["peak_vs_resolved"], abs(a2 - resolved[int(same[0])])
                            )
                            counts["peak_vs_resolved"] += 1
            # spurious share of this channel's pivot: <p|O|p> / (A <p|p>)
            kind, cc, aa, _ = transfer_terms(src, dst, c.orbit, False)
            piv = ops.factory(transfer_tables(dst, src, kind, cc, aa, [1.0]))(gs)
            share = (
                float(_n_cm(ops, piv, a_f)[0])
                if float(np.diag(ops.backend.inner(piv, piv))[0]) > 0
                else 0.0
            )
            channels.append(
                {
                    "sector": sector,
                    "final": f"{a_f}Mg",
                    "parity": parity,
                    "hw": list(hw),
                    "dim": dst.dim,
                    "orbit": o.name,
                    "n": o.n,
                    "l": o.l,
                    "two_j": o.j2,
                    "two_jf": c.jf2,
                    "sum_A2": total,
                    "rule": rule,
                    "remainder_A2": c.remainder / (o.j2 + 1),
                    "pivot_n_cm": share,
                    "peaks": peaks,
                    "resolved": [
                        {"label": "", "E": float(ef[k]), "A2": resolved[k]}
                        for k in range(len(ef))
                        if jf[k] == c.jf2
                    ],
                }
            )
        # labels of the resolved states: index among this space's states of the same 2J
        count: dict[int, int] = {}
        labels = []
        for k in range(len(ef)):
            count[int(jf[k])] = count.get(int(jf[k]), 0) + 1
            labels.append(_label(int(jf[k]), parity, count[int(jf[k])]))
        for ch in channels:
            if ch["final"] == f"{a_f}Mg" and ch["parity"] == parity:
                for r in ch["resolved"]:
                    k = int(np.argmin(np.abs(ef - r["E"])))
                    r["label"] = labels[k]
        rec[f"{a_f}Mg_{'+' if parity > 0 else '-'}"] = {
            "dim": dst.dim,
            "lowest_E": ef[:10].tolist(),
            "lowest_2J": jf[:10].tolist(),
            "n_cm_lowest5": ncm_f.tolist(),
            "max_residual": float(np.max(rf)),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(a_f, parity, rec[f"{a_f}Mg_{'+' if parity > 0 else '-'}"], flush=True)
    e24gs = float(e24[0])
    for ch in channels:
        a_f = int(ch["final"][:2])
        egs = ground[a_f]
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
        for r in ch["resolved"]:  # CSV rows: the resolved states with strength
            if r["A2"] < 1e-10:
                continue
            eps = (r["E"] - e24gs) if ch["sector"] == "particle" else (e24gs - r["E"])
            rows.append(
                {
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
    rec["channels"] = channels
    rec["ground_E"] = {f"{a}Mg": e for a, e in ground.items()} | {"24Mg": e24gs}
    rec["gates"] = gates
    rec["gate_counts"] = counts
    rec["gate_limits"] = GATE
    rec["gate_min_counts"] = MIN_COUNT
    rec["passed"] = all(gates[k] <= GATE[k] and counts[k] >= MIN_COUNT[k] for k in GATE)
    out = ROOT / "tools" / f"mg_transfer_{name}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["sector", "l", "j", "n_radial", "label", "Ex", "eps", "A"]
        )
        w.writeheader()
        w.writerows(rows)
    return rec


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


def main(argv: list[str]) -> int:
    """Run one interaction and write the records."""
    name, device = argv[0], argv[1] if len(argv) > 1 else "cpu"
    rec = run(name, device)
    (ROOT / "tools" / f"mg_transfer_{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    if len(argv) > 2 and name == "psdpf":  # CoSMo's overlap file is PSDPF: compare like with like
        cmp = compare(rec, Path(argv[2]))
        (ROOT / "tools" / f"mg_transfer_vs_cosmo_{name}.json").write_text(
            json.dumps(cmp, indent=1) + "\n"
        )
        print({k: v for k, v in cmp.items() if k not in ("rows", "channel_sums")})
    print(json.dumps({"gates": rec["gates"], "passed": rec["passed"]}))
    return 0 if rec["passed"] else 1


def _window_gate() -> dict[str, int]:
    """CoSMo's 25Mg- window (p 11-12, sd 8-10, pf 0-1) against our 1hw- basis (psdpf)."""
    from cosmo_gpu.modelspace import load_model_space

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


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:  # redo the CoSMo comparison from a saved record
        nm, path = sys.argv[2], Path(sys.argv[3])
        rec_ = json.loads((ROOT / "tools" / f"mg_transfer_{nm}.json").read_text())
        cmp_ = compare(rec_, path)
        out_ = ROOT / "tools" / f"mg_transfer_vs_cosmo_{nm}.json"
        out_.write_text(json.dumps(cmp_, indent=1) + "\n")
        print({k: v for k, v in cmp_.items() if k not in ("rows", "channel_sums")})
        sys.exit(0)
    if sys.argv[1:2] == ["window"]:
        print(_window_gate())
        sys.exit(0)
    sys.exit(main(sys.argv[1:]))
