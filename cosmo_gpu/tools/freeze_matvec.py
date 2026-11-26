"""Freeze random-vector matvec references from the stage-1 stored H (stage-3 fixtures).

For each case of ``tests/systems.py`` (``REF_SPECS``) it saves ``X`` (3 random vectors),
``Y = X H^T`` from ``hamiltonian_csr``, the dimension, the seed and a hash of the block layout
to ``tests/data/matvec_refs/<case>.npz``. ``X`` is stored, not regenerated, so a change in
NumPy's generator cannot break the fixtures.

usage (from cosmo_gpu/): uv run python tools/freeze_matvec.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from cosmo_gpu.reference_csr import hamiltonian_csr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # for the tests package

from tests.systems import REF_SPECS, REFS, build_case, layout_hash  # noqa: E402

NVEC = 3


def main() -> None:
    """Write one ``.npz`` per case."""
    REFS.mkdir(parents=True, exist_ok=True)
    for name, spec in REF_SPECS.items():
        basis, inter = build_case(name)
        H = hamiltonian_csr(basis, inter)
        X = np.random.default_rng(spec[-1]).standard_normal((NVEC, basis.dim))
        Y = np.asarray((H @ X.T).T)
        np.savez_compressed(
            REFS / f"{name}.npz",
            X=X,
            Y=Y,
            dim=basis.dim,
            seed=spec[-1],
            layout=layout_hash(basis),
        )
        print(f"{name}: D = {basis.dim}, nnz(H) = {H.nnz}")


if __name__ == "__main__":
    main()
