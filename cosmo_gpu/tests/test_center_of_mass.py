"""Center-of-mass operator and the Lawson term (spsdpf, no core)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from cosmo_gpu.basis import build_basis
from cosmo_gpu.center_of_mass import cm_interaction, position_matrices, with_lawson
from cosmo_gpu.cli import compute_levels
from cosmo_gpu.interaction import read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space
from cosmo_gpu.operator_tables import expand_to_csr, hamiltonian_tables
from cosmo_gpu.truncation import make_truncation


@pytest.fixture(scope="module")
def spsdpf():
    return load_model_space("spsdpf")


def _dense(space, op, hw, parity, m2=0):
    b = build_basis(space, 6, 6, m2, parity, make_truncation(space, 6, 6, hw, ()))
    return b, expand_to_csr(hamiltonian_tables(b, op)).toarray()


def test_position_is_a_hermitian_vector(spsdpf):
    """rho_q^dagger = (-1)^q rho_{-q}."""
    R = position_matrices(spsdpf)
    np.testing.assert_allclose(R[0].T, -R[2], atol=1e-12)
    np.testing.assert_allclose(R[1].T, R[1], atol=1e-12)


def test_cm_spectrum_in_a_complete_1hw_space(spsdpf):
    """O = A H_cm/hw - 3A/2 has eigenvalues A N_cm: 0 or 12 in 12C 1hw-, with one spurious
    state for every 0hw state and CM quantum (D_0(M=0) + 2 D_0(M=1) of them at M = 0)."""
    O = cm_interaction(spsdpf)
    b, M = _dense(spsdpf, O, (1, 1), -1)
    np.testing.assert_allclose(M, M.T, atol=1e-12)
    ev = sla.eigvalsh(M)
    np.testing.assert_allclose(ev, np.round(ev), atol=1e-9)
    assert set(np.round(ev).astype(int).tolist()) == {0, 12}
    d0 = [
        build_basis(spsdpf, 6, 6, m2, 1, make_truncation(spsdpf, 6, 6, (0, 0), ())).dim
        for m2 in (0, 2)
    ]
    assert int(np.sum(np.round(ev) == 12)) == d0[0] + 2 * d0[1]
    _, M0 = _dense(spsdpf, O, (0, 0), 1)
    np.testing.assert_allclose(M0, 0.0, atol=1e-12)  # 0hw: the CM is in its ground state


def test_lawson_lifts_spurious_states_by_beta_a(spsdpf):
    """With H = beta O alone, spurious states sit at beta A; adding to a real H keeps them high."""
    inter = to_mscheme(read_interaction(load_hamiltonian_spec("fsu9", "spsdpf"), spsdpf, 12))
    H = with_lawson(inter, spsdpf, 5.0)
    _, M = _dense(spsdpf, H, (1, 1), -1)
    _, M_h = _dense(spsdpf, inter, (1, 1), -1)
    _, M_o = _dense(spsdpf, cm_interaction(spsdpf), (1, 1), -1)
    np.testing.assert_allclose(M, M_h + 5.0 * M_o, atol=1e-10)


def test_levels_report_h_and_n_cm(spsdpf):
    lev = compute_levels("12C", "spsdpf", "fsu9", 4, -1, hw=(1, 1), beta_cm=10.0)
    assert lev.n_cm is not None
    assert float(np.max(np.abs(lev.n_cm))) < 1e-3  # low states have the CM at rest
    plain = compute_levels("12C", "spsdpf", "fsu9", 4, -1, hw=(1, 1))
    np.testing.assert_allclose(lev.energies, plain.energies, atol=0.02)


def test_spaces_with_a_core_are_refused():
    with pytest.raises(NotImplementedError, match="core"):
        cm_interaction(load_model_space("sd"))


def test_cm_spectrum_in_complete_0_to_2hw_spaces():
    """In a complete 0-2hw window, O has exactly the eigenvalues 0, A and 2A (4He and 16O)."""
    space = load_model_space("spsdpf")
    O = cm_interaction(space)
    for z, n, a in ((2, 2, 4), (8, 8, 16)):
        b = build_basis(space, z, n, 0, 1, make_truncation(space, z, n, (0, 2), ()))
        ev = sla.eigvalsh(expand_to_csr(hamiltonian_tables(b, O)).toarray())
        np.testing.assert_allclose(ev, np.round(ev), atol=1e-9)
        assert set(np.round(ev).astype(int).tolist()) <= {0, a, 2 * a}
        assert 2 * a in np.round(ev)


def test_incomplete_shells_warn():
    with pytest.warns(UserWarning, match="lacks"):
        cm_interaction(load_model_space("spsdpfg9"))


def test_closed_form_radials_match_quadrature():
    from cosmo_gpu.center_of_mass import radial_r1
    from cosmo_gpu.operators import ho_radial

    for n1 in range(3):
        for l1 in range(4):
            for n2 in range(3):
                for l2 in range(4):
                    want = ho_radial(n1, l1, n2, l2, 1) if abs(l1 - l2) == 1 else 0.0  # Y1
                    assert abs(radial_r1(n1, l1, n2, l2) - want) < 1e-12
