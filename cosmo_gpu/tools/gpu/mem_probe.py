"""Where device memory goes in a block-Lanczos solve (one GPU, 28Si spsdpf 1hw-).

Wraps every backend call and the matvec, sampling the CuPy pool's live bytes (``used``) and
held bytes (``total``, including cached free blocks) after each, and reports the peaks in units
of one vector (8 D bytes) next to the table size. With ``async`` the stream-ordered CUDA
allocator replaces CuPy's pool (fragmentation check).

usage (on a GPU node): uv run --no-sync python tools/gpu/mem_probe.py [pool|async] [ncv]
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from cosmo_gpu.backend_cupy import CupyBackend
from cosmo_gpu.basis import build_basis
from cosmo_gpu.cli import load_interaction
from cosmo_gpu.lanczos import block_lanczos
from cosmo_gpu.onthefly_cuda import hamiltonian_cuda
from cosmo_gpu.truncation import make_truncation

SNT = Path(__file__).resolve().parents[2] / "tests" / "data" / "kshell" / "snt" / "fsu9_A28.snt"


def main(mode: str, ncv: int) -> None:
    """Run the probe and print the peaks."""
    if mode == "async":
        cp.cuda.set_allocator(cp.cuda.MemoryAsyncPool().malloc)
    pool = cp.get_default_memory_pool()
    space, zv, nv, inter = load_interaction("28Si", None, None, SNT)
    basis = build_basis(space, zv, nv, parity=-1, truncation=make_truncation(space, zv, nv, (1, 1)))
    H = hamiltonian_cuda(basis, inter)
    vec = basis.dim * 8
    peaks: dict[str, float] = {}

    def sample(tag: str) -> None:
        cp.cuda.Device().synchronize()
        if mode == "async":
            free, total = cp.cuda.runtime.memGetInfo()
            used = held = total - free
        else:
            used, held = pool.used_bytes(), pool.total_bytes()
        for key, val in ((f"used:{tag}", used), (f"held:{tag}", held)):
            peaks[key] = max(peaks.get(key, 0), val)

    backend = CupyBackend()

    def wrap(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def inner(*a: object, **k: object) -> object:
            out = fn(*a, **k)
            sample(name)
            return out

        return inner

    for name in ("zeros", "random", "inner", "combine", "subtract_combine", "from_host"):
        setattr(backend, name, wrap(name, getattr(backend, name)))
    sample("start")
    base = pool.used_bytes() if mode != "async" else peaks["used:start"]
    res = block_lanczos(wrap("matvec", H.matvec), basis.dim, 10, backend, block=4, ncv=ncv)
    sample("end")
    print(
        f"mode {mode}  ncv {ncv}  D {basis.dim}  matvecs {res.n_matvec}  converged {res.converged}"
    )
    tab = H.device_bytes
    print(f"tables {tab / vec:.1f} vectors ({tab / 1e9:.2f} GB); base {base / vec:.1f}")
    for key in sorted(peaks, key=lambda k: -peaks[k]):
        print(f"  {key:24s} {(peaks[key] - base) / vec:7.1f} vectors above base")
    print("E0..2", np.round(res.eigenvalues[:3], 8))


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "pool", int(sys.argv[2]) if len(sys.argv) > 2 else 40
    )
