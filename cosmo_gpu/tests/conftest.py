"""Shared pytest fixtures."""

from __future__ import annotations

from typing import Any

import pytest

from cosmo_gpu.basis import MBasis, build_basis
from cosmo_gpu.interaction import MSchemeInteraction, read_interaction, to_mscheme
from cosmo_gpu.modelspace import ModelSpace, load_hamiltonian_spec, load_model_space
from cosmo_gpu.operator_tables import hamiltonian_tables

from .systems import System, system


@pytest.fixture(scope="session")
def sd_space() -> ModelSpace:
    return load_model_space("sd")


@pytest.fixture(scope="session")
def al33() -> tuple[System, Any]:
    """33Al spsdpf 1hw- negative parity and its H tables."""
    s = system("33Al_1hw-")
    return s, hamiltonian_tables(s.basis, s.inter)


@pytest.fixture(scope="session")
def ti46() -> tuple[MSchemeInteraction, MBasis]:
    """46Ti in the full fp shell with KB3G: interaction and M = 0 basis."""
    fp = load_model_space("fp")
    inter = to_mscheme(read_interaction(load_hamiltonian_spec("kb3g", "fp"), fp, 6))
    return inter, build_basis(fp, 2, 4)
