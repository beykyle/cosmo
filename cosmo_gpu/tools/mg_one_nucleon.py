"""Stage-6b gate: one-nucleon strength from Lanczos states, against the dense 5b results.

24Mg -> 25Mg neutron addition and 24Mg -> 23Mg neutron removal (sd, USDB), from the lowest
three 24Mg states. Every final state of 23Mg and 25Mg comes from the dense all-states solve
(5b); the one-nucleon path (``one_nucleon``) instead uses the lowest 50 final states from
block Lanczos, strength functions for the rest, and pivot norms for the sum rules. Checks:

* resolved |<f||T||i>|^2 of the 50 lowest final states against the dense ones (limited by
  the Lanczos residual over the level gap: 2.7e-10 at tol 1e-12);
* both sum rules from the pivots (no final states needed);
* strength-function moments 0 .. 2N - 1 against the dense distribution.

Writes timings and the largest deviations to mg_one_nucleon_<device>.json in --out.

usage (from cosmo_gpu/): uv run python tools/mg_one_nucleon.py [cpu|gpu] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cosmo_gpu.backend import NumpyBackend, VectorBackend
from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.interaction import MSchemeInteraction, read_interaction, to_mscheme
from cosmo_gpu.lanczos import SolverOptions, block_lanczos
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space
from cosmo_gpu.one_nucleon import one_nucleon_strength
from cosmo_gpu.onthefly import OnTheFlyOperator, hamiltonian_operator, j_expectation
from cosmo_gpu.operators import State, expectation, number
from cosmo_gpu.spectroscopy import addition_amplitudes, all_states, j2_interaction

N_INITIAL, N_FINAL, N_STEPS = 3, 50, 40
GATE = {"resolved_amp2": 1e-10, "sum_rule": 1e-10, "moment": 1e-10}
OPTS = SolverOptions(tol=1e-13, ncv=160)  # resolved |amp|^2 error ~ residual / level gap


def _system(a: int) -> tuple[MBasis, MSchemeInteraction]:
    space = load_model_space("sd")
    z, n = 4, a - 20
    inter = to_mscheme(read_interaction(load_hamiltonian_spec("usdb", "sd"), space, z + n))
    return build_basis(space, z, n), inter


def _ops(
    gpu: bool, basis: MBasis, inter: MSchemeInteraction
) -> tuple[VectorBackend, Any, Any, Any, Any]:
    if gpu:
        import cupy as cp

        from cosmo_gpu.backend_cupy import CupyBackend
        from cosmo_gpu.onthefly_cuda import CudaOperator, hamiltonian_cuda, jplus_cuda

        h, j2 = hamiltonian_cuda(basis, inter), hamiltonian_cuda(basis, j2_interaction(basis.space))
        return CupyBackend(), h, j2, (lambda t: CudaOperator(t).matvec), (cp, jplus_cuda(basis))
    from cosmo_gpu.onthefly import jplus_operator

    h, j2 = (
        hamiltonian_operator(basis, inter),
        hamiltonian_operator(basis, j2_interaction(basis.space)),
    )
    return (
        NumpyBackend(),
        h,
        j2,
        (lambda t: OnTheFlyOperator(t).matvec),
        (np, jplus_operator(basis)),
    )


def _worse(worst: dict[str, float], key: str, value: float) -> None:
    """Keep the largest deviation; a NaN counts as infinitely bad."""
    worst[key] = max(worst[key], float("inf") if np.isnan(value) else value)


def main(device: str, out_dir: Path) -> int:  # noqa: PLR0915 (one linear gate script)
    """Run the gate on the CPU or one GPU."""
    gpu = device == "gpu"
    rec: dict[str, Any] = {"device": device, "n_initial": N_INITIAL, "n_final": N_FINAL}
    dense = {}
    t0 = time.perf_counter()
    for a in (23, 24, 25):
        basis, inter = _system(a)
        dense[a] = all_states(basis, inter, gpu=gpu)
    rec["dense_seconds"] = round(time.perf_counter() - t0, 1)
    mid_b, mid_i = _system(24)
    be, h, j2_mid, _, (xp, jop) = _ops(gpu, mid_b, mid_i)
    t0 = time.perf_counter()
    ini = block_lanczos(h.matvec, mid_b.dim, N_INITIAL, be, OPTS)
    ji2 = np.rint(2 * j_expectation(ini.eigenvectors, jop, mid_b.m2)).astype(np.int64)
    rec["initial_seconds"] = round(time.perf_counter() - t0, 1)
    space = mid_b.space
    worst: dict[str, float] = {"resolved_amp2": 0.0, "sum_rule": 0.0, "moment": 0.0}
    for a, add in ((25, True), (23, False)):
        fb, fi = _system(a)
        be, h, j2, apply, (xp, jop) = _ops(gpu, fb, fi)
        t0 = time.perf_counter()
        fin = block_lanczos(h.matvec, fb.dim, N_FINAL, be, OPTS)
        fj2 = np.rint(2 * j_expectation(fin.eigenvectors, jop, fb.m2)).astype(np.int64)
        t_fin = time.perf_counter() - t0
        t0 = time.perf_counter()
        chans = one_nucleon_strength(
            mid_b,
            fb,
            False,
            ini.eigenvectors,
            ji2,
            apply,
            h.matvec,
            j2.matvec,
            be,
            n_steps=N_STEPS,
            final=fin.eigenvectors,
            final_j2=fj2,
            initial_j2_matvec=j2_mid.matvec,
        )
        rec[f"{a}Mg"] = {
            "dim": fb.dim,
            "final_states_seconds": round(t_fin, 1),
            "strength_seconds": round(time.perf_counter() - t0, 1),
            "channels": len(chans),
        }
        lo, hi = (dense[24], dense[25]) if add else (dense[23], dense[24])
        host_ini = be.to_host(ini.eigenvectors)
        for orb in range(space.n_orbits):
            ref = addition_amplitudes(space, orb, False, lo, hi)  # (D_hi, D_lo)
            for i in range(N_INITIAL):
                cs = [c for c in chans if c.orbit == orb and c.initial == i]
                # dense reference for initial state i: its index in the dense 24Mg spectrum
                k = int(np.argmax(np.abs(dense[24].vectors @ host_ini[i])))
                exact = (ref[:, k] if add else ref[k, :]) ** 2  # |<f||T||i>|^2 per dense f
                f_e = (hi if add else lo).energies
                got = np.zeros(N_FINAL)
                for c in cs:
                    got += c.resolved**2
                    sel = np.rint(2 * (hi if add else lo).spins) == c.jf2
                    e0 = float(np.sum(exact[sel] * f_e[sel]) / max(exact[sel].sum(), 1e-300))
                    if c.strength is not None:
                        red = c.strength.weights * c.scale
                        spread = float(np.abs(f_e[sel] - e0).max(initial=1.0))
                        for m in range(2 * c.strength.n_steps):
                            want = float(np.sum(exact[sel] * (f_e[sel] - e0) ** m))
                            have = float(np.sum(red * (c.strength.energies - e0) ** m))
                            scale = max(float(exact[sel].sum()), 1e-300) * spread**m
                            _worse(worst, "moment", abs(have - want) / scale)
                # |<f||T||i>|^2 of the 50 lowest final states (squares: eigenvector signs differ)
                dev = np.abs(got - exact[:N_FINAL])
                if dev.max() >= worst["resolved_amp2"]:  # where, and how close its J neighbours
                    f = int(np.argmax(dev))
                    fin_sp = hi if add else lo
                    fj = np.rint(2 * fin_sp.spins)
                    same = np.flatnonzero((fj == fj[f]) & (np.arange(len(fj)) != f))
                    gap = float(np.abs(fin_sp.energies[same] - fin_sp.energies[f]).min())
                    rec[f"{a}Mg_worst_state"] = {
                        "orbit": orb,
                        "initial": i,
                        "final": f,
                        "two_j": int(fj[f]),
                        "amp2": float(exact[f]),
                        "dev": float(dev[f]),
                        "same_j_gap_mev": gap,
                        "lanczos_residual": float(be.to_host(np.asarray(fin.residuals))[f])
                        if hasattr(fin, "residuals")
                        else None,
                    }
                _worse(worst, "resolved_amp2", float(dev.max()))
                st = State(dense[24].vectors[k], dense[24].basis, int(ji2[i]))
                n_j = expectation(number(space, orb, False), st)
                rule = (space.orbits[orb].j2 + 1 - n_j) if add else n_j
                total = sum(c.total for c in cs) / (ji2[i] + 1)
                _worse(worst, "sum_rule", abs(total - rule))
        print(a, rec[f"{a}Mg"], worst, flush=True)
    rec["worst"] = worst
    rec["gate"] = GATE
    rec["passed"] = all(worst[k] <= GATE[k] for k in GATE)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"mg_one_nucleon_{device}.json"
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    del xp
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "device", nargs="?", default="cpu", choices=("cpu", "gpu"), help="default: cpu"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory of the record (created if missing; default: current directory)",
    )
    args = parser.parse_args()
    raise SystemExit(main(args.device, args.out))
