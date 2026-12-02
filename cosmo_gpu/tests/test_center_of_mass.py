"""Center-of-mass operator and the Lawson term, without and with an inert core."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from cosmo_gpu.basis import build_basis
from cosmo_gpu.center_of_mass import cm_interaction, position_matrices, with_lawson
from cosmo_gpu.interaction import read_any_interaction, read_interaction, to_mscheme
from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space
from cosmo_gpu.operator_tables import expand_to_csr, hamiltonian_tables
from cosmo_gpu.solve import compute_levels
from cosmo_gpu.truncation import make_truncation


@pytest.fixture(scope="module")
def spsdpf():
    return load_model_space("spsdpf")


def _dense(space, op, hw, parity, m2=0):
    b = build_basis(
        space, 6, 6, m2=m2, parity=parity, truncation=make_truncation(space, 6, 6, hw, ())
    )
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
        build_basis(
            spsdpf, 6, 6, m2=m2, parity=1, truncation=make_truncation(spsdpf, 6, 6, (0, 0), ())
        ).dim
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
    """FSU9 carries its Lawson term (spsdpfcm.int): N_cm is reported, a second one refused.
    (The --lawson path on a Hamiltonian without one is covered by the KSHELL .snt cases.)"""
    with pytest.raises(ValueError, match="already carries"):
        compute_levels("12C", "spsdpf", "fsu9", 4, parity=-1, hw=(1, 1), beta_cm=10.0)
    lev = compute_levels("12C", "spsdpf", "fsu9", 4, parity=-1, hw=(1, 1))
    assert lev.n_cm is not None
    assert float(np.max(np.abs(lev.n_cm))) < 1e-3  # low states have the CM at rest


def test_spsdpf_cm_file_equals_the_coreless_operator(spsdpf):
    """FSU9 and the other spsdpf Hamiltonians add 10 x spsdpfcm.int: it is O, to its digits."""
    import dataclasses

    from cosmo_gpu.onthefly import hamiltonian_operator

    spec = load_hamiltonian_spec("fsu9", "spsdpf")
    assert spec.builtin_lawson == 10.0
    cm = next(f for f in spec.files if f.path.stem == "spsdpfcm")
    one = dataclasses.replace(spec, files=(dataclasses.replace(cm, spe_scale=1, tbme_scale=1),))
    mine = cm_interaction(spsdpf)
    for z, n in ((2, 2), (8, 9)):  # 4He, 17O 1hw-
        b = build_basis(spsdpf, z, n, parity=-1, truncation=make_truncation(spsdpf, z, n, (1, 1)))
        x = np.random.default_rng(2).standard_normal((3, b.dim))
        got = hamiltonian_operator(b, mine).matvec(x)
        want = hamiltonian_operator(b, to_mscheme(read_interaction(one, spsdpf, z + n))).matvec(x)
        assert float(np.abs(got - want).max() / np.abs(want).max()) < 1e-6


def _o_dense(space, z, n, parity, hw, rules=()):
    b = build_basis(space, z, n, parity=parity, truncation=make_truncation(space, z, n, hw, rules))
    return b, expand_to_csr(hamiltonian_tables(b, cm_interaction(space))).toarray()


def test_core_fold_equals_the_strasbourg_com_int():
    """CoSMo's psdpf Hamiltonian adds 10 x com.int ("CDM.HE4.JANV-2008"): the same operator
    as the core-folded O, to the file's six printed digits."""
    import dataclasses

    from cosmo_gpu.onthefly import hamiltonian_operator

    space = load_model_space("psdpf")
    spec = load_hamiltonian_spec("psdpf", "psdpf")
    com = next(f for f in spec.files if f.path.stem == "com")
    one = dataclasses.replace(spec, files=(dataclasses.replace(com, spe_scale=1, tbme_scale=1),))
    mine = cm_interaction(space)
    for z, n in ((2, 2), (6, 7)):  # 8Be, 17O 1hw-
        b = build_basis(space, z, n, parity=-1, truncation=make_truncation(space, z, n, (1, 1)))
        theirs = to_mscheme(read_interaction(one, space, z + n))
        x = np.random.default_rng(1).standard_normal((3, b.dim))
        got = hamiltonian_operator(b, mine).matvec(x)
        want = hamiltonian_operator(b, theirs).matvec(x)
        assert float(np.abs(got - want).max() / np.abs(want).max()) < 1e-5


def test_inert_4he_core_equals_coreless_with_0s_held_full():
    """psdpf (4He core, folded) and spsdpf with 0s held full are the same P O P: same spectra."""
    from cosmo_gpu.truncation import parse_rejection

    psdpf, spsdpf = load_model_space("psdpf"), load_model_space("spsdpf")
    full_0s = (parse_rejection("0s1:pn:4:4", spsdpf),)
    for zv, nv, par, hw in ((4, 4, -1, (1, 1)), (6, 6, 1, (0, 0)), (4, 5, -1, (1, 1))):
        bc, oc = _o_dense(psdpf, zv, nv, par, hw)
        bf, of = _o_dense(spsdpf, zv + 2, nv + 2, par, hw, full_0s)
        assert bc.dim == bf.dim
        np.testing.assert_allclose(sla.eigvalsh(oc), sla.eigvalsh(of), rtol=0, atol=1e-10)


def test_one_major_shell_above_a_closed_core_has_o_zero():
    """sd (16O core) and psdpf at 0hw (sd only above full p): no CM excitation is possible."""
    _, o = _o_dense(load_model_space("sd"), 1, 2, 1, None)
    assert float(np.abs(o).max()) < 1e-12
    _, o = _o_dense(load_model_space("psdpf"), 6, 6, 1, (0, 0))
    assert float(np.abs(sla.eigvalsh(o)).max()) < 1e-10


def test_core_orbits_and_non_closed_cores():
    from cosmo_gpu.center_of_mass import core_orbits

    assert [o.name for o in core_orbits(load_model_space("psdpf"), True)] == ["0s1"]
    assert [o.name for o in core_orbits(load_model_space("sd"), False)] == ["0s1", "0p3", "0p1"]
    with pytest.warns(UserWarning, match="oscillator shells"):  # zbm: 12C core, 0p3/2 closed
        cm_interaction(load_model_space("zbm"))


def test_builtin_lawson_terms():
    """psdpf carries 10 x com.int and fsux a Lawson attribute: --lawson is refused, and the
    levels report N_cm with E unshifted, as CoSMo prints them."""
    assert load_hamiltonian_spec("psdpf", "psdpf").builtin_lawson == 10.0
    assert load_hamiltonian_spec("fsux", "spsdpfg9").lawson == 10.0
    assert load_hamiltonian_spec("usdb", "sd").builtin_lawson == 0.0
    with pytest.raises(ValueError, match="already carries a Lawson term"):
        compute_levels("17O", "psdpf", "psdpf", 2, parity=-1, hw=(1, 1), beta_cm=5.0)
    lev = compute_levels("17O", "psdpf", "psdpf", 6, parity=-1, hw=(1, 1))
    assert lev.n_cm is not None
    assert float(np.abs(lev.n_cm[:3]).max()) < 1e-2  # the lowest states are not spurious


def test_cm_spectrum_in_complete_0_to_2hw_spaces():
    """In a complete 0-2hw window, O has exactly the eigenvalues 0, A and 2A (4He and 16O)."""
    space = load_model_space("spsdpf")
    O = cm_interaction(space)
    for z, n, a in ((2, 2, 4), (8, 8, 16)):
        b = build_basis(
            space, z, n, m2=0, parity=1, truncation=make_truncation(space, z, n, (0, 2), ())
        )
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


@pytest.mark.parametrize(
    ("ham", "space_name", "nucleus", "parity", "hw", "tol"),
    [
        ("psdmk", "psd", (2, 3), 1, (1, 1), 1e-6),  # psdcm.int, 4He core: 9Be 1hw is +
        ("sdpf-mu", "sdpf", (2, 3), -1, (1, 1), 1e-6),  # sdpfcm.int, 16O core
        # proton-neutron files: psdcmpn.int (4He core) prints 5 decimals, sdpfcmpn.int (16O)
        ("psdu", "psdpn", (2, 3), 1, (1, 1), 1e-5),
        ("spdfpn-nr", "sdpfpn", (2, 3), -1, (1, 1), 1e-5),
    ],
)
def test_other_catalogue_cm_files_equal_the_folded_operator(
    ham, space_name, nucleus, parity, hw, tol
):
    """Every CM file the catalogue adds is recognized and equals O (folded) to its digits."""
    import dataclasses

    from cosmo_gpu.modelspace import CM_FILES
    from cosmo_gpu.onthefly import hamiltonian_operator

    space = load_model_space(space_name)
    spec = load_hamiltonian_spec(ham, space_name)
    cm = [f for f in spec.files if f.path.stem.lower() in CM_FILES]
    assert len(cm) == 1
    assert spec.builtin_lawson == cm[0].tbme_scale > 0
    one = dataclasses.replace(spec, files=(dataclasses.replace(cm[0], spe_scale=1, tbme_scale=1),))
    z, n = nucleus
    b = build_basis(space, z, n, parity=parity, truncation=make_truncation(space, z, n, hw))
    x = np.random.default_rng(3).standard_normal((3, b.dim))
    got = hamiltonian_operator(b, cm_interaction(space)).matvec(x)
    inter = to_mscheme(read_any_interaction(one, space, z + n))
    want = hamiltonian_operator(b, inter).matvec(x)
    assert float(np.abs(got - want).max() / np.abs(want).max()) < tol


def test_lawson_attribute_with_a_core_warns_at_the_caller(monkeypatch: pytest.MonkeyPatch):
    """A Lawson attribute in a space with a core warns (CoSMo does not fold the core), and the
    warning points at the caller of load_interaction or setup_system, here this file."""
    import dataclasses
    from pathlib import Path

    from cosmo_gpu import solve
    from cosmo_gpu.cosmo_xml import read_cosmo_xml

    usdb = dataclasses.replace(load_hamiltonian_spec("usdb", "sd"), lawson=1.0)
    monkeypatch.setattr(solve, "load_hamiltonian_spec", lambda name, space: usdb)
    with pytest.warns(UserWarning, match="sd has a core") as rec:
        solve.load_interaction("20Ne", "sd", "usdb")
    assert [w.filename for w in rec if "has a core" in str(w.message)] == [__file__]
    xml = Path(__file__).parent / "data" / "cosmo_usdb" / "22Na_usdb+.xml"
    system = read_cosmo_xml(xml)
    system = dataclasses.replace(system, hamiltonian=usdb)
    with pytest.warns(UserWarning, match="sd has a core") as rec:
        solve.setup_system("", None, None, system=system)
    assert [w.filename for w in rec if "has a core" in str(w.message)] == [__file__]
