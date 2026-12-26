"""CoSMo system XML files: the nucleus, space, Hamiltonian and truncations of one CoSMo job.

A system file (as written by ``cosmoxml`` or the cosmo skill's ``make_system.py``) holds an
embedded ``<valencespace>`` and ``<hamiltonian>`` plus one or more ``<system>`` elements::

    <system Zv="10" Nv="10" Jz="0" P="-" name="20Ne_fsu9_M0T0-">
        <hwrejection HWMAX="1" HWMIN="1"/>
        <rejection NMIN="0" NMAX="2"> <orbital index="3" type="pn"/> ... </rejection>
        <?ManyBodyStates name="....mbs" size="26600" creator="sysmbsOMP"?>
        <state J="2" P="-" E="-179.396" name="2-(1)"> ... </state>
    </system>

Rejection orbitals are matched by their CoSMo ``index``, and ``type`` selects protons (``p``),
neutrons (``n``, also when ``type`` is absent) or both (``pn``), as in ``XsysmbsOMP``. Missing
attributes follow CoSMo: ``Zv``/``Nv`` fall back to ``Av`` and ``Tz``, ``Jz`` to A mod 2, and a
missing ``NMAX`` or ``HWMAX`` is an error. A missing ``P`` is an error when the space mixes
parities; otherwise the parity follows from the space and the valence number. CoSMo's
``<matrix JJ=...>`` and ``<matrix TT=...>`` terms (``JJ J-J+`` and ``TT T-T+`` added to H and
subtracted per state) are applied as CoSMo does (``solve.setup_system``), and so are the
``Coulomb`` (pp Coulomb force, ``e^2/b`` in MeV) and ``Delta`` (surface delta force of
strength ``A`` MeV) attributes (``solve.build_interaction``; CoSMo's SDI differs in spaces with
two orbits of equal l and j, ``formulas.sdi_element``). The ``<system hwmax>`` form is not
supported.
"""

from __future__ import annotations

import dataclasses
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from cosmo_gpu.modelspace import (
    HamiltonianSpec,
    ModelSpace,
    parse_hamiltonian,
    parse_valence_space,
    spin2,
)
from cosmo_gpu.truncation import OccupationRule


@dataclass(frozen=True)
class CosmoState:
    """A level stored by CoSMo in the system file (energies to 3 decimals)."""

    name: str
    j2: int
    parity: int
    energy: float
    t2: int | None = None  # 2T; None without T or for CoSMo's bad spin ("-1/2")


@dataclass(frozen=True)
class CosmoSystem:
    """One CoSMo system: everything needed to rebuild its basis and Hamiltonian."""

    name: str
    space: ModelSpace
    hamiltonian: HamiltonianSpec
    z_val: int
    n_val: int
    m2: int
    parity: int
    hw: tuple[int, int] | None
    occupation: tuple[OccupationRule, ...]
    cosmo_dimension: int | None
    cosmo_states: tuple[CosmoState, ...]
    tt: float = 0.0  # CoSMo's <matrix TT=...>: TT T-T+ added to H, subtracted per state
    jj: float = 0.0  # CoSMo's <matrix JJ=...>: JJ J-J+ added to H, subtracted per state


def _parse(path: Path) -> ET.Element:
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_pis=True))
    return ET.parse(path, parser).getroot()


def _parity(text: str) -> int:
    if text not in ("+", "-"):
        msg = f"bad parity {text!r}"
        raise ValueError(msg)
    return 1 if text == "+" else -1


def _required(node: ET.Element, attr: str) -> str:
    """Return a required attribute (CoSMo stops on its absence; so do we)."""
    value = node.get(attr)
    if value is None:
        msg = f"<{node.tag}> needs the attribute {attr}"
        raise ValueError(msg)
    return value


def _valence(sysnode: ET.Element) -> tuple[int, int]:
    """Return valence Z and N: ``Zv``/``Nv``, else from ``Av`` and ``Tz`` as CoSMo does."""
    zv, nv = sysnode.get("Zv"), sysnode.get("Nv")
    if zv is not None and nv is not None:
        return int(zv), int(nv)
    av, tz = sysnode.get("Av"), sysnode.get("Tz")
    if av is None or tz is None:
        msg = "<system> needs Zv and Nv (or Av and Tz)"
        raise ValueError(msg)
    a, tz2 = int(av), spin2(tz)  # Tz = (N - Z)/2
    if (a - tz2) % 2:
        msg = f"<system> Av={a} and Tz={tz2}/2 do not give integer Z and N"
        raise ValueError(msg)
    return (a - tz2) // 2, (a + tz2) // 2


def _rejection(rej: ET.Element, space: ModelSpace) -> OccupationRule:
    proton = [False] * space.n_orbits
    neutron = [False] * space.n_orbits
    for o in rej.findall("orbital"):
        label = int(_required(o, "index"))
        is_proton, pos = space.label_species(label)
        kind = o.get("type", "n")  # CoSMo (XsysmbsOMP): no type marks the neutron orbit only
        if kind not in ("p", "n", "pn"):
            msg = f"bad rejection orbital type {kind!r}"
            raise ValueError(msg)
        if space.proton_neutron and kind != ("p" if is_proton else "n"):
            # CoSMo reads a label of the other species as that species' first level: refuse
            species = "proton" if is_proton else "neutron"
            msg = (
                f"rejection orbital {label} is a {species} label of {space.name}: give "
                f'type="{species[0]}" (each species\' orbits by their own labels)'
            )
            raise ValueError(msg)
        if "p" in kind:
            proton[pos] = True
        if "n" in kind:
            neutron[pos] = True
    return OccupationRule(
        proton_orbits=tuple(proton),
        neutron_orbits=tuple(neutron),
        nmin=int(rej.get("NMIN", "0")),
        nmax=int(_required(rej, "NMAX")),
    )


def _state_t2(text: str | None) -> int | None:
    """2T of a ``<state>``: None without ``T`` or for CoSMo's bad spin (negative, "-1/2")."""
    if text is None:
        return None
    t2 = spin2(text)
    return t2 if t2 >= 0 else None


def _dimension(sysnode: ET.Element) -> int | None:
    """CoSMo's basis size: ``<ManyBodyStates size=...>`` as an element or processing instruction."""
    for child in sysnode:
        tag: object = child.tag  # processing instructions carry the factory as their tag
        if tag == "ManyBodyStates" and child.get("size") is not None:
            return int(child.get("size", ""))
        if tag is ET.ProcessingInstruction and (child.text or "").startswith("ManyBodyStates"):
            m = re.search(r'size="(\d+)"', child.text or "")
            if m:
                return int(m.group(1))
    return None


def _system_parity(
    sysnode: ET.Element, space: ModelSpace, n_valence: int, fallback: int | None
) -> int:
    """``P`` of the system; without it, ``fallback`` or the parity a one-parity space gives."""
    text = sysnode.get("P")
    if text is not None:
        return _parity(text)
    if fallback is not None:
        return fallback
    parities = {int(p) for p in space.orbit_parity}
    if len(parities) != 1:
        name = sysnode.get("name", "")
        msg = f"<system name={name!r}>: {space.name} mixes parities; give P (or --parity)"
        raise ValueError(msg)
    return -1 if parities.pop() < 0 and n_valence % 2 else 1


def _system_hamiltonian(
    ham: ET.Element, sysnode: ET.Element, interactions_dir: Path | None
) -> HamiltonianSpec:
    """Return the ``<hamiltonian>`` with the attributes the first ``<matrix>`` overrides.

    CoSMo (``xReadSPInt``) takes ``Lawson``, ``Coulomb`` and ``Delta`` from the first
    ``<matrix>`` whenever it has the attribute, even "0", and from ``<hamiltonian>`` otherwise
    (``JJ`` and ``TT``: ``_matrix_shifts``).
    """
    matrices = sysnode.findall("matrix")
    first = matrices[0] if matrices else None
    hamiltonian = parse_hamiltonian(ham, interactions_dir)

    def attribute(attr: str, fallback: float) -> float:
        value = first.get(attr) if first is not None else None
        return fallback if value is None else float(value or 0.0)

    hamiltonian = dataclasses.replace(
        hamiltonian,
        lawson=attribute("Lawson", hamiltonian.lawson),
        coulomb=attribute("Coulomb", hamiltonian.coulomb),
        delta=attribute("Delta", hamiltonian.delta),
    )
    return hamiltonian


def _matrix_shifts(path: Path, sysnode: ET.Element) -> tuple[float, float]:
    """Return CoSMo's ``TT`` and ``JJ`` of the system: from its first ``<matrix>``, else 0.

    CoSMo adds them to H from the first ``<matrix>`` (``xReadSPInt``) and subtracts them per
    state with the last one's (``XSHLJT``), so a later ``<matrix>`` with other values is
    refused.
    """

    def shifts(m: ET.Element) -> tuple[float, float]:
        return float(m.get("TT", "0") or 0.0), float(m.get("JJ", "0") or 0.0)

    matrices = sysnode.findall("matrix")
    if not matrices:
        return 0.0, 0.0
    first = shifts(matrices[0])
    for m in matrices[1:]:
        if shifts(m) != first:
            msg = (
                f"{path.name}: <matrix> elements with different TT or JJ (CoSMo adds the first "
                "one's and subtracts the last one's)"
            )
            raise ValueError(msg)
    return first


def read_cosmo_xml(
    path: Path,
    system: str | None = None,
    interactions_dir: Path | None = None,
    parity: int | None = None,
) -> CosmoSystem:
    """Read one system from a CoSMo XML file.

    Parameters
    ----------
    path
        The system file.
    system
        Name of the ``<system>`` to read; may be omitted when the file holds only one.
    interactions_dir
        Where interaction files are searched (default: as ``find_interaction_file``).
    parity
        Parity for a system without ``P`` in a space that mixes parities.

    Raises
    ------
    ValueError
        If the file lacks a valence space, Hamiltonian or the requested system, or its
        ``<matrix>`` elements disagree on ``TT`` or ``JJ``.
    """
    root = _parse(path)
    vs = root.find("valencespace")
    ham = root.find("hamiltonian")
    if vs is None or ham is None:
        msg = f"{path.name}: needs an embedded <valencespace> and <hamiltonian>"
        raise ValueError(msg)
    systems = root.findall("system")
    if system is not None:
        systems = [s for s in systems if s.get("name") == system]
    if len(systems) != 1:
        names = [s.get("name") for s in root.findall("system")]
        msg = f"{path.name}: choose one system (found {names})"
        raise ValueError(msg)
    sysnode = systems[0]
    hamiltonian = _system_hamiltonian(ham, sysnode, interactions_dir)
    tt, jj = _matrix_shifts(path, sysnode)
    if sysnode.get("hwmax") is not None or sysnode.find("hwmax") is not None:
        msg = f"{path.name}: the <system hwmax> form is not supported; use <hwrejection>"
        raise NotImplementedError(msg)
    space = parse_valence_space(vs)
    hw_node = sysnode.find("hwrejection")
    hw = (
        (int(hw_node.get("HWMIN", "0")), int(_required(hw_node, "HWMAX")))
        if hw_node is not None
        else None
    )
    z_val, n_val = _valence(sysnode)
    jz = sysnode.get("Jz")
    states = tuple(
        CosmoState(
            name=st.get("name", ""),
            j2=spin2(st.get("J", "0")),
            parity=_parity(st.get("P", "+")),
            energy=float(st.get("E", "nan")),
            t2=_state_t2(st.get("T")),
        )
        for st in sysnode.findall("state")
    )
    return CosmoSystem(
        name=sysnode.get("name", ""),
        space=space,
        hamiltonian=hamiltonian,
        z_val=z_val,
        n_val=n_val,
        m2=spin2(jz) if jz is not None else (z_val + n_val) % 2,  # CoSMo: Jz = spin(A % 2)
        parity=_system_parity(sysnode, space, z_val + n_val, parity),
        hw=hw,
        occupation=tuple(_rejection(r, space) for r in sysnode.findall("rejection")),
        cosmo_dimension=_dimension(sysnode),
        cosmo_states=states,
        tt=tt,
        jj=jj,
    )
