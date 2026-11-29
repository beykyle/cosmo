# Inputs: catalogue names, system XML and `.snt`

A calculation needs a valence space, a Hamiltonian, a nucleus and, in cross-shell spaces, a
truncation. cosmo_gpu takes them in three forms.

## CoSMo catalogue names

```console
$ cosmo-gpu levels 24Mg sd usdb
$ cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1
```

The two names after the nucleus are a **valence space** and a **Hamiltonian** from CoSMo's
catalogue, `interactions/int.xml` {cite:p}`cosmo`. A valence space lists its core ($Z$, $N$)
and its orbits (name, $n$, $l$, $j$, and the 1-based `index` that labels the orbit in the
OXBASH `.int` files). A Hamiltonian lists one or more OXBASH isospin-format `.int` files, each
with optional `<scale rank="1|2">` factors on its single-particle energies (rank 1) and
two-body matrix elements (rank 2), and optionally a `Lawson="beta"` attribute.

Spaces and Hamiltonians used throughout this site:

| Space | Core | Orbits | Hamiltonians (examples) |
| --- | --- | --- | --- |
| `sd` | 16O | 0d3/2, 0d5/2, 1s1/2 (CoSMo names `0d3`, `0d5`, `1s1`) | `usdb` {cite:p}`usdb` |
| `fp` | 40Ca | 0f7/2, 1p3/2, 0f5/2, 1p1/2 (`0f7`, `1p3`, `0f5`, `1p1`) | `kb3g` {cite:p}`kb3g`, `gx1a` {cite:p}`gxpf1a` |
| `spsdpf` | none | 0s, 0p, 1s0d, 0f1p shells | `fsu9` {cite:p}`fsu2019,fsu2020`, `wbp`, `wbt` {cite:p}`wbp` |
| `psdpf` | 4He | 0p, 1s0d, 0f1p shells | `psdpf` {cite:p}`psdpf` |

How files are read, following CoSMo:

- Files are found in `$SMINTPATH` (colon-separated), then in `$COSMO/interactions` and its
  subfolders, then in the repository's `interactions/` folder.
- A negative line count in an OXBASH header means the last three header numbers are
  `Acore A0 p`, and every two-body matrix element of that file is multiplied by
  $(A_0/(n_\mathrm{valence} + A_\mathrm{core}))^p$ (CoSMo's `sm/sphericalint.cxx`).
  `<formulascale>` elements are ignored, as CoSMo ignores them.
- Isospin-format files carry no Coulomb term, so pp and nn matrix elements are equal.
- CoSMo parses numbers with `std::stof` (single precision). cosmo_gpu reads them in double
  precision unless `--cosmo-float32` is given; the difference moves levels by about
  $10^{-6}$ MeV.
- Only `type="pn"` orbitals (protons and neutrons share one orbit list) are supported.

The coupled matrix elements are converted to proton-neutron M-scheme form once
(`interaction.to_mscheme`); every coupled element of that conversion matches KSHELL's
`nushell2snt.py` for USDB, KB3G and FSU9 (`tests/test_kshell.py`).

## CoSMo system XML

```console
$ cosmo-gpu levels tests/data/cosmo_fsu9/33Al_1hw-.xml
$ cosmo-gpu levels runs.xml --system 20Ne_fsu9_M0T0-
```

A CoSMo system file (as written by `cosmoxml`) holds an embedded `<valencespace>` and
`<hamiltonian>` plus one or more `<system>` elements, so it fixes the nucleus, space,
Hamiltonian and truncations of a CoSMo job:

```xml
<system Zv="10" Nv="10" Jz="0" P="-" name="20Ne_fsu9_M0T0-">
    <hwrejection HWMAX="1" HWMIN="1"/>
    <rejection NMIN="0" NMAX="2"> <orbital index="3" type="pn"/> ... </rejection>
    <?ManyBodyStates name="....mbs" size="26600" creator="sysmbsOMP"?>
    <state J="2" P="-" E="-179.396" name="2-(1)"> ... </state>
</system>
```

- `--system NAME` picks one system when the file holds several.
- Rejection orbitals are matched by their CoSMo `index`; `type` selects protons (`p`),
  neutrons (`n`, and also when `type` is absent) or both (`pn`), as in CoSMo's `XsysmbsOMP`.
- Missing attributes follow CoSMo: `Zv`/`Nv` fall back to `Av` and `Tz`, `Jz` to $A \bmod 2$;
  a missing `NMAX` or `HWMAX` is an error.
- If the file records CoSMo's basis size (`ManyBodyStates size`), the output says whether the
  dimension matches; states CoSMo stored are printed next to the new energies.
- A system file sets the space, Hamiltonian and truncations itself, so it cannot be combined
  with `SPACE HAMILTONIAN`, `--snt`, `--hw` or `--rejection`. `--parity` and `--m2` override
  the file's.
- Not supported: CoSMo's `<matrix JJ=...>` $J^2$ shift and the `<system hwmax>` form.

```{note}
CoSMo names a system by nucleus, interaction, $M$, $T$ and parity only, so two runs of the same
nucleus with different truncations in one directory share and overwrite one `.mbs` file. Keep
each truncation in its own directory when generating references with CoSMo.
```

## KSHELL `.snt` files

```console
$ cosmo-gpu levels 24Mg --snt tests/data/kshell/snt/usdb_from_int.snt
$ cosmo-gpu levels 48Cr --snt ~/kshell/snt/kb3g.snt --matvec gpu
```

`.snt` is KSHELL's proton-neutron format {cite:p}`kshell` (comments start with `!` or `#`):

```text
n_p_orbits n_n_orbits core_Z core_N
k  n  l  2j  tz            (one line per orbit: protons, tz = -1, first; then neutrons, tz = +1)
n_1b method1 [hw]
i  j  <i|H|j>              (one-body terms)
n_2b method2 [A0 p]
i  j  k  l  J  V           (two-body matrix elements)
```

- Two-body elements are $\langle ij;J|V|kl;J\rangle$: normalized and antisymmetrized for two
  protons or two neutrons, product-state elements for a proton and a neutron.
- `method2 = 1` scales every two-body element by $(A/A_0)^p$ with $A$ the mass number (core
  plus valence), as KSHELL's `operator_jscheme.f90` does. One-body methods 0 and 1 carry no
  mass dependence.
- Protons and neutrons must share one set of orbits, with the proton orbits first (a file with
  neutron orbits first is refused, as KSHELL refuses it). Off-diagonal one-body terms are not
  supported.
- The valence particle numbers are the nucleus minus the file's core.

`tests/data/kshell/make_snt.py` converts the repository's OXBASH files to `.snt` with KSHELL's
own `nushell2snt.py`. FSU9 sums files with different mass scaling while a `.snt` file has one
mass factor, so it gets one file per mass number (`fsu9_A24.snt`, ...).
