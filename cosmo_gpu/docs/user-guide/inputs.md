# Inputs

A calculation needs a valence space, a Hamiltonian, a nucleus and, in cross-shell spaces, a
truncation. cosmo_gpu takes them in three forms.

## CoSMo catalogue names

```console
$ cosmo-gpu levels 24Mg sd usdb
$ cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1
```

The two names after the nucleus are a **valence space** and a **Hamiltonian** from CoSMo's
catalogue, `interactions/int.xml` {cite:p}`cosmo`. A Hamiltonian is one or more CoSMo/OXBASH
interaction files (`.int`), possibly scaled.

| Space | Core | Orbits | Hamiltonians (examples) |
| --- | --- | --- | --- |
| `sd` | 16O | `0d3`, `0d5`, `1s1` | `usdb` {cite:p}`usdb` |
| `fp` | 40Ca | `0f7`, `1p3`, `0f5`, `1p1` | `kb3g` {cite:p}`kb3g`, `gx1a` {cite:p}`gxpf1a` |
| `spsdpf` | none | 0s, 0p, 1s0d and 0f1p shells | `fsu9` {cite:p}`fsu2019,fsu2020`, `wbp`, `wbt` {cite:p}`wbp` |
| `psdpf` | 4He | 0p, 1s0d and 0f1p shells | `psdpf` {cite:p}`psdpf` |

Files are found in `$SMINTPATH`, then in `$COSMO/interactions`, then in the repository's
`interactions/` folder. Use `--cosmo-float32` to read numbers in single precision, as CoSMo
does.

## CoSMo system XML

```console
$ cosmo-gpu levels tests/data/cosmo_fsu9/33Al_1hw-.xml
$ cosmo-gpu levels runs.xml --system 20Ne_fsu9_M0T0-
```

A CoSMo system file (as written by `cosmoxml`) holds the space, the Hamiltonian and one or more
`<system>` elements with the nucleus and truncations of a CoSMo job:

```xml
<system Zv="10" Nv="10" Jz="0" P="-" name="20Ne_fsu9_M0T0-">
    <hwrejection HWMAX="1" HWMIN="1"/>
    <rejection NMIN="0" NMAX="2"> <orbital index="3" type="pn"/> ... </rejection>
</system>
```

- `--system NAME` picks one system when the file holds several.
- The file sets the space, Hamiltonian and truncations, so it cannot be combined with
  `SPACE HAMILTONIAN`, `--snt`, `--hw` or `--rejection`; `--parity` and `--m2` override the
  file's.
- If the file records CoSMo's basis size or energies, they are printed alongside for comparison.
- CoSMo's `<matrix JJ=...>` $J^2$ shift is not supported.

## KSHELL interaction files

```console
$ cosmo-gpu levels 24Mg --snt tests/data/kshell/snt/usdb_from_int.snt
```

`--snt` reads a KSHELL interaction file {cite:p}`kshell` in KSHELL's proton-neutron format,
including its mass scaling. Proton orbits must come first, and off-diagonal one-body terms are
not supported. The valence particle numbers are the nucleus minus the file's core.
