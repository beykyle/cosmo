"""Stage-5b gate: every state of 23Mg, 24Mg, 25Mg (sd, USDB) and all neutron amplitudes.

For each orbit j: <24Mg f||a+_j||23Mg i> and <25Mg f||a+_j||24Mg i> for every pair, then for
every 24Mg state i both sum rules: removal sum_f |<i||a+_j||f(23)>|^2 / (2J_i+1) = <n_j>_i and
addition sum_f |<f(25)||a+_j||i>|^2 / (2J_i+1) = (2j+1) - <n_j>_i. Writes timings and the
largest violations to mg_spectroscopy_<device>.json in --out.

usage (from cosmo_gpu/): uv run python tools/mg_spectroscopy.py cpu|gpu [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cosmo_gpu.basis import build_basis
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space
from cosmo_gpu.operators import number, tensor_matrix
from cosmo_gpu.spectroscopy import addition_amplitudes, all_states, j_purity


def main(device: str, out_dir: Path) -> int:
    """Run the gate on the CPU (LAPACK) or one GPU (cuSOLVER)."""
    gpu = device == "gpu"
    space = load_model_space("sd")
    rec: dict[str, object] = {"device": device}
    spectra = {}
    for a in (23, 24, 25):
        z, n = 12 - 8, a - 12 - 8
        inter = to_mscheme(read_interaction(load_hamiltonian_spec("usdb", "sd"), space, z + n))
        basis = build_basis(space, z, n)
        t0 = time.perf_counter()
        spectra[a] = all_states(basis, inter, gpu=gpu)
        dt = time.perf_counter() - t0
        sp = spectra[a]
        bad_j = float(np.abs(2 * sp.spins - np.rint(2 * sp.spins)).max())
        purity = float(j_purity(basis, sp).max())  # |(J^2 - J(J+1)) psi|: linear in mixing
        rec[f"{a}Mg"] = {
            "dim": basis.dim,
            "seconds": round(dt, 1),
            "worst_2J_off": bad_j,
            "worst_j_purity": purity,
            "E0": float(sp.energies[0]),
        }
        print(a, rec[f"{a}Mg"], flush=True)
    mid = spectra[24]
    ji = 2 * mid.spins + 1
    worst = {"removal": 0.0, "addition": 0.0}
    t0 = time.perf_counter()
    for orbit, o in enumerate(space.orbits):
        nop = tensor_matrix(number(space, orbit, False), 0, mid.basis, mid.basis)  # built once
        n_j = np.einsum("ij,ij->i", mid.vectors, nop.matvec(mid.vectors))  # every state
        down = addition_amplitudes(space, orbit, False, spectra[23], mid)  # (24, 23)
        worst["removal"] = max(
            worst["removal"], float(np.abs((down**2).sum(axis=1) / ji - n_j).max())
        )
        del down
        up = addition_amplitudes(space, orbit, False, mid, spectra[25])  # (25, 24)
        worst["addition"] = max(
            worst["addition"], float(np.abs((up**2).sum(axis=0) / ji - (o.j2 + 1 - n_j)).max())
        )
        del up
        print(o.name, worst, flush=True)
    rec["amplitudes_seconds"] = round(time.perf_counter() - t0, 1)
    rec["worst_sum_rule"] = worst
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"mg_spectroscopy_{device}.json"
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("device", choices=("cpu", "gpu"), help="LAPACK or cuSOLVER (one GPU)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory of the record (created if missing; default: current directory)",
    )
    args = parser.parse_args()
    raise SystemExit(main(args.device, args.out))
