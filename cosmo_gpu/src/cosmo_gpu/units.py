"""Physical units of electromagnetic multipoles: oscillator length, Weisskopf units, charges.

The operators (``operators.electric``, ``operators.magnetic``) work with lengths in units of
the oscillator length ``b``. ``B(E lambda)`` in ``e^2 b^(2 lambda)`` times ``b^(2 lambda)``
is in ``e^2 fm^(2 lambda)``; ``B(M lambda)`` in ``mu_N^2 b^(2 lambda - 2)`` times
``b^(2 lambda - 2)`` is in ``mu_N^2 fm^(2 lambda - 2)`` (``b_power``).

The constants and formulas are CoSMo's (``include/constants.cxx``,
``xmlshell/XSHLEMB.cpp``: ``OscillatorLength``, ``BLUnitConversion``, ``WeisskopfEstimate``;
``include/xsm/xmlemb.cxx`` for the E1 charges), so that values in fm agree with CoSMo's
``Bu`` and ``weisskopf`` attributes exactly:

* ``hbar omega = 45 A^(-1/3) - 25 A^(-2/3)`` MeV (Blomqvist and Molinari);
* ``b^2 = (hbar c)^2 / (hbar omega m)`` with ``hbar c = 197.327053`` MeV fm and the nucleon
  mass ``m = 938.9186945`` MeV (the mean of the proton and neutron masses);
* Weisskopf units (Ring and Schuck, appendix B): ``B_W(E lambda) = 1.2^(2 lambda)
  (3 / (lambda + 3))^2 A^(2 lambda / 3) / (4 pi)`` e^2 fm^(2 lambda) and ``B_W(M lambda) =
  (10 / pi) 1.2^(2 lambda - 2) (3 / (lambda + 3))^2 A^((2 lambda - 2) / 3)`` mu_N^2
  fm^(2 lambda - 2);
* E1 recoil charges ``e_p = N / A``, ``e_n = -Z / A`` (the centre-of-mass correction).
"""

from __future__ import annotations

from math import pi, sqrt

HBARC = 197.327053
"""hbar c in MeV fm (CoSMo's ``phy::HBARC``)."""

NUCLEON_MASS = 938.9186945
"""Nucleon mass in MeV for the oscillator length (CoSMo's ``XSHLEMB``)."""

E_SQUARED = 1.44
"""``e^2 = alpha hbar c`` in MeV fm, as usually rounded: the Coulomb force's strength."""

MU_PROTON = 2.792847351
"""Proton magnetic moment in mu_N (CoSMo's ``phy::muproton``); ``g_s = 2 mu``."""

MU_NEUTRON = -1.91304273
"""Neutron magnetic moment in mu_N (CoSMo's ``phy::muneutron``); ``g_s = 2 mu``."""


def _kind(kind: str, lam: int) -> None:
    if kind not in ("E", "M") or lam < 1:
        msg = f"expected an E or M multipole with lambda >= 1, not {kind}{lam}"
        raise ValueError(msg)


def hbar_omega(a: int) -> float:
    """Oscillator energy ``45 A^(-1/3) - 25 A^(-2/3)`` in MeV (CoSMo's)."""
    return float(45.0 * a ** (-1.0 / 3.0) - 25.0 * a ** (-2.0 / 3.0))


def oscillator_length(a: int) -> float:
    """Oscillator length ``b = hbar c / sqrt(hbar omega m)`` in fm (CoSMo's)."""
    return sqrt(HBARC * HBARC / (hbar_omega(a) * NUCLEON_MASS))


def coulomb_strength(a: int) -> float:
    """``e^2 / b`` in MeV (``E_SQUARED`` over ``oscillator_length(a)``): Coulomb's ``e2_over_b``."""
    return E_SQUARED / oscillator_length(a)


def b_power(kind: str, lam: int) -> int:
    """Power of ``b`` taking ``B`` from oscillator units to fm: 2 lambda (E), 2 lambda - 2 (M)."""
    _kind(kind, lam)
    return 2 * lam if kind == "E" else 2 * lam - 2


def weisskopf(kind: str, lam: int, a: int) -> float:
    """Weisskopf unit of ``B(kind lam)`` for mass number ``a``, in e^2 or mu_N^2 fm^b_power."""
    _kind(kind, lam)
    shape = (3.0 / (lam + 3.0)) ** 2
    if kind == "E":
        return float(1.2 ** (2 * lam) * shape * a ** (2 * lam / 3.0) / (4 * pi))
    return float(10.0 * 1.2 ** (2 * lam - 2) * shape * a ** ((2 * lam - 2) / 3.0) / pi)


def recoil_charges(z: int, n: int) -> tuple[float, float]:
    """E1 effective charges ``(N / A, -Z / A)`` of a nucleus with ``z`` protons, ``n`` neutrons."""
    a = z + n
    return n / a, -z / a
