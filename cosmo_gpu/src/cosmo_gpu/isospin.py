"""Isospin: ``T-T+`` as an m-scheme operator, and T of a level from its expectation.

Convention (CoSMo's, ``sm/spherical2sp.cxx``): neutrons have ``t_z = +1/2`` and protons
``-1/2``, so ``Tz = (N - Z)/2`` and ``T+ = sum_k a+_(n,k) a_(p,k)`` turns a proton into a
neutron in the same m-orbit k (protons and neutrons share the orbits of a ``ModelSpace``).
Then

    T-T+ = sum_(k,l) a+_(p,l) a_(n,l) a+_(n,k) a_(p,k)
         = N_p - sum_(k,l) a+_(p,l) a_(p,k) a+_(n,k) a_(n,l)

(``a_(n,l) a+_(n,k) = delta_kl - a+_(n,k) a_(n,l)``, and operators of different species
anticommute), a one-body term ``N_p`` and a pn term in ``MSchemeInteraction``'s form
``v a+_cp a_ap a+_cn a_an`` with ``(cp, ap, cn, an) = (l, k, k, l)`` and ``v = -1``. Its
expectation is ``|T+ psi|^2 = T(T+1) - Tz(Tz+1)``, which gives T as CoSMo does (``XSHLJT``,
``JJSpin``): ``2T = sqrt(4 <T-T+> + M(M+2) + 1) - 1`` with ``M = 2Tz = N - Z``.

T is a good quantum number only when H conserves isospin and the basis is closed under ``T+``
and ``T-``: an isospin-format interaction without Coulomb, and no truncation that treats
protons and neutrons differently (an Nħω window or a ``pn`` occupation window keeps it).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmo_gpu.angular import doubled_j
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.modelspace import ModelSpace


def t_lowering_raising(space: ModelSpace) -> MSchemeInteraction:
    """``T-T+ = N_p - sum_(k,l) a+_(p,l) a_(p,k) a+_(n,k) a_(n,l)`` as a pn m-scheme operator.

    ``k`` and ``l`` run over the m-orbits, which protons and neutrons share in a
    ``ModelSpace`` (CoSMo's ``type="pn"`` spaces), so ``T+`` maps every proton m-orbit onto the
    neutron m-orbit of the same index.
    """
    nm = space.n_morbits
    k, l = (x.ravel() for x in np.meshgrid(np.arange(nm), np.arange(nm), indexing="ij"))
    pn = np.ascontiguousarray(np.stack([l, k, k, l], axis=1), dtype=np.int32)  # (cp, ap, cn, an)
    none = np.zeros((0, 4), dtype=np.int32)
    return MSchemeInteraction(
        np.ones(nm),  # N_p
        np.zeros(nm),
        none,
        np.zeros(0),
        none.copy(),
        np.zeros(0),
        pn,
        -np.ones(len(pn)),
    )


def t_from_expectation(x: ArrayLike, tz2: int) -> NDArray[np.float64]:
    """T of each level from ``x = <T-T+>`` and ``2Tz = N - Z`` (CoSMo's ``JJSpin``).

    ``2T = sqrt(4x + M(M+2) + 1) - 1`` with ``M = 2Tz``; rounding noise below zero is clipped.
    """
    arg = 4.0 * np.asarray(x, dtype=np.float64) + tz2 * (tz2 + 2) + 1.0
    return np.asarray((np.sqrt(np.maximum(arg, 0.0)) - 1.0) / 2.0, dtype=np.float64)


def doubled_t(isospins: ArrayLike) -> NDArray[np.int64]:
    """Doubled T of each isospin, rounded to the nearest integer (as ``angular.doubled_j``)."""
    return doubled_j(isospins)
