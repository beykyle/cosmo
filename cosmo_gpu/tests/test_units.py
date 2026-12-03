"""Oscillator length, Weisskopf units and E1 recoil charges (CoSMo's formulas) for A = 20."""

from __future__ import annotations

import pytest

from cosmo_gpu.units import (
    b_power,
    hbar_omega,
    oscillator_length,
    recoil_charges,
    weisskopf,
)


def test_hbar_omega_and_b_for_a20():
    # 20^(1/3) = 2.7144176, 20^(2/3) = 7.3680630: 45 / 2.7144176 - 25 / 7.3680630
    assert hbar_omega(20) == pytest.approx(16.578131 - 3.393011, rel=1e-6)
    # b^2 = 197.327053^2 / (13.185120 * 938.9186945) = 38937.97 / 12379.75 fm^2
    assert oscillator_length(20) ** 2 == pytest.approx(3.1452936, rel=1e-6)
    assert oscillator_length(20) == pytest.approx(1.7734976, rel=1e-6)


@pytest.mark.parametrize(
    ("kind", "lam", "want"),
    [
        ("E", 1, 0.4749288),  # 1.2^2 (3/4)^2 20^(2/3) / 4pi
        ("E", 2, 3.2249596),  # 1.2^4 (3/5)^2 20^(4/3) / 4pi
        ("M", 1, 1.7904931),  # 10 (3/4)^2 / pi
        ("M", 3, 89.582212),  # 10 1.2^4 (1/2)^2 20^(4/3) / pi
    ],
)
def test_weisskopf_units_for_a20(kind: str, lam: int, want: float):
    assert weisskopf(kind, lam, 20) == pytest.approx(want, rel=1e-6)


def test_b_powers_and_bad_multipoles():
    assert [b_power("E", k) for k in (1, 2, 3)] == [2, 4, 6]
    assert [b_power("M", k) for k in (1, 2, 3)] == [0, 2, 4]
    with pytest.raises(ValueError, match="lambda >= 1"):
        b_power("E", 0)
    with pytest.raises(ValueError, match="E or M"):
        weisskopf("G", 1, 20)


def test_recoil_charges():
    assert recoil_charges(8, 12) == pytest.approx((12 / 20, -8 / 20))
