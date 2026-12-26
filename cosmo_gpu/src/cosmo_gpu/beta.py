"""Allowed beta decay: Fermi and Gamow-Teller strengths and log ft.

``B(F)`` and ``B(GT)`` are the strengths of ``operators.fermi`` (``tau``) and
``operators.gamow_teller`` (``sigma tau``) with unit isospin matrix elements, ``B =
|<f||O||i>|^2 / (2 J_i + 1)``, so a free neutron has ``B(F) = 1`` and ``B(GT) = 3`` and the
superallowed ``0+ -> 0+`` analog transition of a T = 1 nucleus has ``B(F) = 2``. Then

``ft = K / (B(F) + (g_A / g_V)^2 q^2 B(GT))``

with ``K = 2 Ft``: the corrected ``Ft`` value of the superallowed Fermi decays,
``Ft = 3072.24 s`` (Hardy and Towner, Phys. Rev. C 102, 045501 (2020)), divides
``B(F) = 2``. ``q`` quenches the Gamow-Teller operator (``g_A`` is the free nucleon's
``g_A / g_V``). No phase space is computed: ``f`` would need the decay energy and the
Coulomb corrections of each transition.

CoSMo writes ``log10(6145 / (1.27^2 B))`` for every transition of any operator (``-ft``).
For Gamow-Teller that is this formula with CoSMo's older constant; ``cosmo_log_ft`` reproduces
it for comparisons. For Fermi it is wrong (``(g_A/g_V)^2`` belongs to GT only) and is not
reproduced: CoSMo's Fermi log ft is lower by ``log10(1.27^2) = 0.2076``.
"""

from __future__ import annotations

import math

FT_SUPERALLOWED = 3072.24
"""Corrected ``Ft`` of the superallowed 0+ -> 0+ Fermi decays in s (Hardy and Towner 2020)."""

LOGFT_K = 2 * FT_SUPERALLOWED
"""``K = 2 Ft`` = 6144.48 s: ``ft = K / (B(F) + (g_A/g_V)^2 q^2 B(GT))``."""

GA_GV = 1.27
"""Free-nucleon axial coupling ``g_A / g_V`` (the default; CoSMo's 1.27)."""

COSMO_K = 6145.0
"""CoSMo's constant in ``log ft = log10(6145 / (1.27^2 B))`` (``XSHLEMB -ft``)."""


def log_ft(
    b_f: float, b_gt: float, ga: float = GA_GV, quench: float = 1.0, k: float = LOGFT_K
) -> float:
    """``log10(K / (B(F) + ga^2 quench^2 B(GT)))``; ``inf`` when both strengths vanish.

    Raises
    ------
    ValueError
        For a negative strength.
    """
    if b_f < 0.0 or b_gt < 0.0:
        msg = f"strengths must be non-negative, not B(F) = {b_f}, B(GT) = {b_gt}"
        raise ValueError(msg)
    total = b_f + ga * ga * quench * quench * b_gt
    return math.inf if total == 0.0 else math.log10(k / total)


def cosmo_log_ft(b: float) -> float:
    """CoSMo's Gamow-Teller ``log10(6145 / (1.27^2 B(GT)))``; ``inf`` at 0 (not for Fermi)."""
    if b < 0.0:
        msg = f"strength must be non-negative, not {b}"
        raise ValueError(msg)
    return math.inf if b == 0.0 else math.log10(COSMO_K / (GA_GV * GA_GV * b))
