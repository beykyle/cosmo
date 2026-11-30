"""Published PSDPF results reproduced (stage 6 gate).

Bouhelal et al., Nucl. Phys. A 864 (2011) 113, section 5: binding energies of 15,16,17O and
39,40,41Ca (BE = -E, no Coulomb, no core energy), the p1/2-d5/2 and d3/2-f7/2 gaps they give
(G = 2 BE(A) - BE(A+1) - BE(A-1)), and the predicted first 0- of 40Ca at 5.37 MeV. The
catalogue Hamiltonian ``psdpf`` is the paper's interaction (plus a Lawson term, which leaves
these states unchanged).
"""

from __future__ import annotations

import pytest

from cosmo_gpu.solve import compute_levels

# nucleus, parity of its 0hw ground state, published BE (MeV), printed decimals
BINDING = [
    ("15O", -1, 104.3, 1),
    ("16O", 1, 118.7, 1),
    ("17O", 1, 121.84, 2),
    ("39Ca", 1, 338.85, 2),
    ("40Ca", 1, 352.14, 2),
    ("41Ca", -1, 358.19, 2),
]


def _be(nucleus: str, parity: int) -> float:
    lev = compute_levels(nucleus, "psdpf", "psdpf", 1, parity=parity, hw=(0, 0))
    return -float(lev.energies[0])


@pytest.fixture(scope="module")
def binding() -> dict[str, float]:
    return {nuc: _be(nuc, par) for nuc, par, _, _ in BINDING}


@pytest.mark.parametrize(("nucleus", "parity", "published", "decimals"), BINDING)
def test_binding_energies(binding, nucleus, parity, published, decimals):
    assert round(binding[nucleus], decimals) == pytest.approx(published, abs=1e-9)


def test_shell_gaps(binding):
    """The paper computes the gaps from its rounded BEs: 11.26 and 7.24 MeV."""
    rounded = {n: round(binding[n], d) for n, _, _, d in BINDING}
    for (lo, mid, hi), published in (
        (("15O", "16O", "17O"), 11.26),
        (("39Ca", "40Ca", "41Ca"), 7.24),
    ):
        g_rounded = 2 * rounded[mid] - rounded[hi] - rounded[lo]
        assert g_rounded == pytest.approx(published, abs=1e-9)
        g = 2 * binding[mid] - binding[hi] - binding[lo]
        assert g == pytest.approx(published, abs=0.015)


def test_40ca_first_negative_parity_0():
    """The predicted 0- of 40Ca (p and sd full, sd->fp 1p1h): 5.37 MeV above the 0+ g.s."""
    gs = compute_levels("40Ca", "psdpf", "psdpf", 1, parity=1, hw=(0, 0))
    neg = compute_levels("40Ca", "psdpf", "psdpf", 10, parity=-1, hw=(1, 1))
    zero = [e for e, j in zip(neg.energies, neg.spins, strict=True) if abs(j) < 1e-6]
    assert zero
    assert zero[0] - gs.energies[0] == pytest.approx(5.37, abs=0.005)
