"""Model spaces: spherical orbits, m-orbits and the CoSMo interaction catalogue.

Angular momenta are stored doubled (``j2 = 2j``, ``m2 = 2m``) so that every quantity is an
integer. Orbits keep CoSMo's 1-based ``index``, which is the label used in OXBASH ``.int``
files. Both species share the same orbit list: in ``type="pn"`` valence spaces the label is
the same for both; in proton-neutron spaces (``type="p"`` and ``type="n"`` orbitals, labelled
protons first and then neutrons) whose two orbit sets coincide, the proton label is the orbit's
``index`` and ``ModelSpace.neutron_labels`` holds the neutron label of each orbit.

M-orbit ``k`` of a species is bit ``k`` of a determinant. M-orbits are ordered by orbit (in
file order) and, within an orbit, by ascending ``m``.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

MAX_MORBITS = 64
L_NAMES = "spdfghiklmno"  # spectroscopic letters: no "j"

# fmt: off
ELEMENTS = (  # noqa: SIM905 (index = Z; "n" is the neutron)
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
    "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd "
    "Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U"
).split()
# fmt: on


def orbit_name(n: int, l: int, j2: int) -> str:
    """Return the KSHELL-style name of an orbit, e.g. "0d3" for 0d3/2."""
    return f"{n}{L_NAMES[l]}{j2}"


@dataclass(frozen=True)
class Orbit:
    """A spherical single-particle orbit (n, l, j)."""

    name: str
    n: int
    l: int
    j2: int
    index: int

    @property
    def parity(self) -> int:
        """Parity of the orbit, +1 or -1."""
        return 1 if self.l % 2 == 0 else -1

    @property
    def degeneracy(self) -> int:
        """Number of m-substates, 2j + 1."""
        return self.j2 + 1


@dataclass(frozen=True)
class ModelSpace:
    """A valence space: orbits shared by protons and neutrons, plus the inert core."""

    name: str
    orbits: tuple[Orbit, ...]
    core_z: int
    core_n: int
    #: Neutron label of each orbit (in ``orbits`` order) in a proton-neutron space, whose
    #: OXBASH files label protons and neutrons separately; empty for an isospin space.
    neutron_labels: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.n_morbits > MAX_MORBITS:
            msg = f"{self.name}: {self.n_morbits} m-orbits per species exceeds {MAX_MORBITS}"
            raise ValueError(msg)
        if self.neutron_labels and len(self.neutron_labels) != self.n_orbits:
            msg = (
                f"{self.name}: {len(self.neutron_labels)} neutron labels for {self.n_orbits} orbits"
            )
            raise ValueError(msg)

    @property
    def proton_neutron(self) -> bool:
        """True for a proton-neutron space (separate proton and neutron labels)."""
        return bool(self.neutron_labels)

    @property
    def n_orbits(self) -> int:
        """Number of spherical orbits."""
        return len(self.orbits)

    @property
    def n_morbits(self) -> int:
        """Number of m-orbits per species (bits per determinant)."""
        return sum(o.degeneracy for o in self.orbits)

    @cached_property
    def morb_orbit(self) -> NDArray[np.int32]:
        """Orbit position (0-based, in ``orbits`` order) of each m-orbit."""
        return np.array(
            [i for i, o in enumerate(self.orbits) for _ in range(o.degeneracy)], dtype=np.int32
        )

    @cached_property
    def morb_m2(self) -> NDArray[np.int32]:
        """Doubled projection 2m of each m-orbit."""
        return np.array(
            [m2 for o in self.orbits for m2 in range(-o.j2, o.j2 + 1, 2)], dtype=np.int32
        )

    @cached_property
    def morb_j2(self) -> NDArray[np.int32]:
        """Doubled angular momentum 2j of each m-orbit."""
        return np.array([self.orbits[i].j2 for i in self.morb_orbit], dtype=np.int32)

    @cached_property
    def orbit_parity(self) -> NDArray[np.int8]:
        """Parity (+1 or -1) of each orbit."""
        return np.array([o.parity for o in self.orbits], dtype=np.int8)

    def orbit_position(self, cosmo_index: int) -> int:
        """Map a CoSMo / OXBASH 1-based orbit label to its position in ``orbits``.

        In a proton-neutron space both the proton and the neutron label of an orbit map to it.
        Raises ``ValueError`` for a label the space does not have.
        """
        return self.label_species(cosmo_index)[1]

    def label_species(self, cosmo_index: int) -> tuple[bool, int]:
        """Map an orbit label to (proton label, position in ``orbits``).

        The first item is True for a proton label of a proton-neutron space and for every label
        of an isospin space. Raises ``ValueError`` for a label the space does not have.
        """
        for i, o in enumerate(self.orbits):
            if o.index == cosmo_index:
                return True, i
        for i, label in enumerate(self.neutron_labels):
            if label == cosmo_index:
                return False, i
        labels = sorted([o.index for o in self.orbits] + list(self.neutron_labels))
        msg = f"orbit label {cosmo_index} is not in model space {self.name} (labels {labels})"
        raise ValueError(msg)


@dataclass(frozen=True)
class InteractionFile:
    """One OXBASH file of a Hamiltonian, with CoSMo's optional rank scalings."""

    path: Path
    spe_scale: float = 1.0
    tbme_scale: float = 1.0


#: Interaction files that are the center-of-mass operator O (``center_of_mass``), by stem.
CM_FILES = ("com", "spsdpfcm", "psdcm", "sdpfcm", "sdf7p3cm", "psdcmpn", "sdpfcmpn")


@dataclass(frozen=True)
class HamiltonianSpec:
    """A named Hamiltonian from the CoSMo catalogue: its valence space and files."""

    name: str
    valence_space: str
    files: tuple[InteractionFile, ...]
    lawson: float = 0.0  # CoSMo's ``Lawson="beta"`` attribute: beta_cm O added on reading
    coulomb: float = 0.0  # CoSMo's ``Coulomb="e^2/b"`` attribute (MeV): pp Coulomb force
    delta: float = 0.0  # CoSMo's ``Delta="A"`` attribute (MeV): surface delta force

    @property
    def builtin_lawson(self) -> float:
        """beta_cm (MeV, KSHELL's units) of the Lawson term this Hamiltonian already carries.

        Either the ``Lawson`` attribute or a center-of-mass file added with a scale (``CM_FILES``:
        psdpf's ``com.int``, the Strasbourg 4He-core operator, and the catalogue's
        ``spsdpfcm``, ``psdcm``, ``sdpfcm``, ``sdf7p3cm`` and the proton-neutron ``psdcmpn``
        and ``sdpfcmpn``; each equals
        ``center_of_mass.cm_interaction`` to its printed digits, tested).
        """
        files = sum(f.tbme_scale for f in self.files if f.path.stem.lower() in CM_FILES)
        return self.lawson + files


def _default_interactions_dir() -> Path:
    """Return the CoSMo ``interactions`` directory.

    Uses ``$COSMO/interactions`` if set, otherwise the ``interactions`` directory of the repository
    this package lives in.
    """
    cosmo = os.environ.get("COSMO")
    if cosmo and (Path(cosmo) / "interactions").is_dir():
        return Path(cosmo) / "interactions"
    # <repo>/cosmo_gpu/src/cosmo_gpu/modelspace.py: holds only in a source checkout, not in an
    # installed wheel, which has no catalogue; there set $COSMO
    return Path(__file__).resolve().parents[3] / "interactions"


def find_interaction_file(name: str, interactions_dir: Path | None = None) -> Path:
    """Locate an interaction file the way CoSMo does.

    Searches ``$SMINTPATH`` (colon-separated) first, then ``interactions_dir`` and each of its
    subdirectories.
    """
    candidates: list[Path] = [Path(p) for p in os.environ.get("SMINTPATH", "").split(":") if p]
    base = interactions_dir or _default_interactions_dir()
    candidates.append(base)
    if base.is_dir():
        candidates.extend(sorted(p for p in base.iterdir() if p.is_dir()))
    for d in candidates:
        f = d / name
        if f.is_file():
            return f
    msg = f"interaction file {name!r} not found in SMINTPATH or {base}"
    raise FileNotFoundError(msg)


def _catalogue(interactions_dir: Path | None) -> ET.Element:
    base = interactions_dir or _default_interactions_dir()
    return ET.parse(base / "int.xml").getroot()


def spin2(text: str) -> int:
    """Doubled angular momentum of a spin string such as ``7/2`` or ``0``."""
    return int(2 * Fraction(text))


def parse_valence_space(vs: ET.Element) -> ModelSpace:
    """Build a ``ModelSpace`` from a ``<valencespace>`` element (``int.xml`` or a system XML).

    Orbitals are ``type="pn"`` (one label for both species), or ``type="p"`` and ``type="n"``
    (a proton-neutron space). The proton and neutron orbits of a proton-neutron space must have
    the same (n, l, j) set: they are merged into the shared orbit list, in proton order, with
    the proton labels as ``index`` and the neutron labels in ``neutron_labels``.

    Raises ``NotImplementedError`` for different proton and neutron orbit sets or a mix of
    ``pn`` with ``p``/``n`` orbitals.
    """
    name = vs.get("name", "")
    core = vs.find("core")
    if core is None:
        msg = f"valence space {name} has no core"
        raise ValueError(msg)
    by_type: dict[str, list[Orbit]] = {"pn": [], "p": [], "n": []}
    for o in vs.findall("orbital"):
        kind = o.get("type", "pn")
        if kind not in by_type:
            msg = f"valence space {name}: orbital type {kind!r} is not one of pn, p, n"
            raise ValueError(msg)
        by_type[kind].append(
            Orbit(
                name=o.get("name", ""),
                n=int(o.get("n", "0")),
                l=int(o.get("l", "0")),
                j2=spin2(o.get("j", "0")),
                index=int(o.get("index", "0")),
            )
        )
    core_z, core_n = int(core.get("Z", "0")), int(core.get("N", "0"))
    protons, neutrons = by_type["p"], by_type["n"]
    if not (protons or neutrons):
        return ModelSpace(name=name, orbits=tuple(by_type["pn"]), core_z=core_z, core_n=core_n)
    if by_type["pn"]:
        msg = f"valence space {name}: type='pn' orbitals mixed with type='p'/'n' ones"
        raise NotImplementedError(msg)
    return _merge_proton_neutron(name, protons, neutrons, core_z, core_n)


def _merge_proton_neutron(
    name: str, protons: list[Orbit], neutrons: list[Orbit], core_z: int, core_n: int
) -> ModelSpace:
    """One shared orbit list from coinciding proton and neutron orbits (see above)."""

    def nlj(o: Orbit) -> tuple[int, int, int]:
        return o.n, o.l, o.j2

    def names(orbits: list[Orbit]) -> str:
        return " ".join(orbit_name(*nlj(o)) for o in orbits)

    p_set, n_set = [nlj(o) for o in protons], [nlj(o) for o in neutrons]
    if sorted(p_set) != sorted(n_set) or len(set(p_set)) != len(p_set):
        msg = (
            f"valence space {name}: separate proton and neutron orbit sets are not supported "
            f"yet (protons: {names(protons)}; neutrons: {names(neutrons)})"
        )
        raise NotImplementedError(msg)
    labels = [o.index for o in protons + neutrons]
    if len(set(labels)) != len(labels):
        msg = f"valence space {name}: repeated orbital index in {sorted(labels)}"
        raise ValueError(msg)
    neutron_label = {nlj(o): o.index for o in neutrons}
    orbits = tuple(
        Orbit(name=orbit_name(*nlj(o)), n=o.n, l=o.l, j2=o.j2, index=o.index) for o in protons
    )
    return ModelSpace(
        name=name,
        orbits=orbits,
        core_z=core_z,
        core_n=core_n,
        neutron_labels=tuple(neutron_label[nlj(o)] for o in protons),
    )


def load_model_space(name: str, interactions_dir: Path | None = None) -> ModelSpace:
    """Read valence space ``name`` from the CoSMo catalogue ``int.xml``."""
    root = _catalogue(interactions_dir)
    for vs in root.iter("valencespace"):
        if vs.get("name") == name:
            return parse_valence_space(vs)
    msg = f"valence space {name!r} not found in int.xml"
    raise ValueError(msg)


#: ``<hamiltonian>`` children CoSMo reads besides ``<file>`` (``xsm/xReadSPInt.cxx``).
UNSUPPORTED_HAMILTONIAN_CHILDREN = ("tagfile", "jispfile", "JISP")


def parse_hamiltonian(h: ET.Element, interactions_dir: Path | None = None) -> HamiltonianSpec:
    """Build a ``HamiltonianSpec`` from a ``<hamiltonian>`` element.

    ``<scale rank="1|2">`` factors are kept; ``<formulascale>`` is ignored, as CoSMo does.
    CoSMo's ``<tagfile>`` (extra s.p. energies and particle-hole terms added to the files) and
    ``<jispfile>`` (JISP-format) inputs raise ``NotImplementedError``. The ``Lawson``,
    ``Coulomb`` and ``Delta`` attributes are kept (``solve.build_interaction`` applies them).
    A Hamiltonian without ``<file>`` is one of formula terms only (zero s.p. energies).
    """
    name = h.get("name", "")
    for tag in UNSUPPORTED_HAMILTONIAN_CHILDREN:
        if h.find(tag) is not None:
            msg = f"hamiltonian {name}: CoSMo's <{tag}> input is not supported"
            raise NotImplementedError(msg)
    files = []
    for f in h.findall("file"):
        fname = (f.findtext("name") or "").strip()
        scales = {1: 1.0, 2: 1.0}
        for s in f.findall("scale"):
            rank = s.get("rank")
            if rank not in ("1", "2"):
                msg = f"hamiltonian {name}, file {fname}: <scale> needs rank 1 or 2, got {rank!r}"
                raise ValueError(msg)
            scales[int(rank)] *= float((s.text or "1").strip())
        files.append(
            InteractionFile(
                path=find_interaction_file(fname, interactions_dir),
                spe_scale=scales[1],
                tbme_scale=scales[2],
            )
        )
    return HamiltonianSpec(
        name=name,
        valence_space=h.get("valencespace", ""),
        files=tuple(files),
        lawson=float(h.get("Lawson", "0") or 0.0),
        coulomb=float(h.get("Coulomb", "0") or 0.0),
        delta=float(h.get("Delta", "0") or 0.0),
    )


def load_hamiltonian_spec(
    name: str, valence_space: str | None = None, interactions_dir: Path | None = None
) -> HamiltonianSpec:
    """Read Hamiltonian ``name`` (and its file list and scalings) from ``int.xml``."""
    root = _catalogue(interactions_dir)
    for h in root.iter("hamiltonian"):
        if h.get("name") != name:
            continue
        if valence_space is not None and h.get("valencespace", "") != valence_space:
            continue
        return parse_hamiltonian(h, interactions_dir)
    msg = f"hamiltonian {name!r} (valence space {valence_space}) not found in int.xml"
    raise ValueError(msg)


def parse_nucleus(label: str) -> tuple[int, int]:
    """Parse a label such as ``24Mg`` into (Z, N)."""
    digits = "".join(c for c in label if c.isdigit())
    symbol = "".join(c for c in label if c.isalpha())
    if not digits or symbol not in ELEMENTS:
        msg = f"cannot parse nucleus {label!r}"
        raise ValueError(msg)
    a = int(digits)
    z = ELEMENTS.index(symbol)
    return z, a - z
