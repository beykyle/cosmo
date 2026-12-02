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
| `f5pg9` | 56Ni | `1p3`, `0f5`, `1p1`, `0g9` | `jun45` {cite:p}`jun45`, `jj44b` |

Files are found in `$SMINTPATH`, then in `$COSMO/interactions`, then in the repository's
`interactions/` folder. Use `--cosmo-float32` to read numbers in single precision, as CoSMo
does.

Every number is checked as it is read: a two-body matrix element whose pair state
cannot exist (two nucleons in one orbit with $J+T$ even, $J$ outside a pair's triangle, or $T$
other than 0 and 1), an orbit label the space lacks, or a nonzero single-particle energy for
such a label stops the run with the file and line; exactly zero energies for missing labels are
skipped, as CoSMo skips them. These checks refuse five catalogue Hamiltonians whose files do not fit their space,
`fsux`, `sdpf-m`, `psdsu3`, `psdvh` and `hbumsd`. The JISP and NLO Hamiltonians (`jispeff18`,
`nloeff18` and their variants) are refused as well, because they are built from CoSMo's
`<tagfile>` input. Two catalogue entries name files the catalogue does not ship and fail with
"not found": `fsu11` (`fsu11/fsu11.int`) and `sdpft` (`sdpfgx1a.int`, `sdpfusdb.int`).

### Proton-neutron spaces

```console
$ cosmo-gpu levels 60Zn jj44pn jj44bpn --parity 1
$ cosmo-gpu levels 104Te jj55pn sn100pn --parity 1
```

Most catalogue spaces list each orbit once, for both species (`type="pn"`). Proton-neutron
spaces list the proton orbits (`type="p"`, labels 1 to k) and then the neutron orbits
(`type="n"`, labels k+1 to 2k), and their OXBASH files use these labels, which lets pp, nn and
pn matrix elements differ (Coulomb and other charge-dependent terms, or separate pp, nn and pn
files such as `sn100pn`'s). When the proton and neutron orbits are the same set, cosmo_gpu
reads the space as one orbit list in proton order: either label of an orbit names it, in a
system XML's `<rejection>` too, and `--rej` takes the usual orbit names (`0f5`, `1p3`). These
spaces are `ppn`, `sdpn`, `zbmpn`, `psdpn`, `d3f7pn`, `sdpfpn`, `f7pn`, `fppn`, `jj44pn`,
`glepn`, `slg`, `sn` and `jj55pn`, and all of their Hamiltonians load.

The file convention is NuShellX's, as KSHELL's converter `nushell2snt.py` reads it
{cite:p}`kshell`:

- the header gives the single-particle energies of all 2k labels, and mass scaling and
  `<scale>` apply as for isospin files;
- a pp or nn line is the normalized antisymmetrized matrix element; its T must be 1 and, for two
  nucleons in one orbit, J even;
- a pn line $\langle a_p b_n|V|c_p d_n\rangle$ with its T is the isospin-form $V_{JT}(ab, cd)$:
  the product-state matrix element is the sum of a pair's T lines, divided by $\sqrt{2}$ for
  each of its two pairs whose orbits differ. Files that write T = 1 on every line (`jj44pna`,
  the `sn100` files) carry the whole pn element on that line. A pn pair has no Pauli
  restriction, and a pair written neutron first takes the phase $(-1)^{j_a+j_b-J-T}$.

Every m-scheme matrix element of `usdbpn`, `jj44pna`, `jj44bpn` and `sn100pn` equals KSHELL's
conversion of the same files to 1e-12 MeV, and `usdbpn`, `usdapn` and `sdmpn` equal their
isospin files `usdb`, `usda` and `sdm`. The levels of 60Zn (`jj44bpn`) and 104Te (`sn100pn`)
match KSHELL's to 1e-8 MeV, and those of 22Na (`usdbcdpn`, charge dependent) and 60Zn match
CoSMo's to its printed 6 decimals. Spaces whose proton and neutron orbits differ (`ho`,
`gl`, `n50j`, `glekpn`, `sne`, `n82`, `jj45pn`, `jj56pn`, `pb206`, `jj67pn`, `pbpop`) are
refused: separate proton and neutron orbit sets are not supported yet.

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
- In a space with orbits of both parities the `<system>` must give `P`, unless `--parity` does.
- A `Lawson`, `Coulomb` or `Delta` attribute on the system's first `<matrix>` replaces the
  Hamiltonian's, as in CoSMo (`Lawson="0"` there switches the term off).
- CoSMo's formula forces ({doc}`../how-it-works/interactions`) are applied: `Coulomb="x"`
  adds the Coulomb force between protons with $e^2/b = x$ MeV, and `Delta="A"` the surface delta
  interaction of strength $A$ MeV. In spaces with two orbits of equal $l$ and $j$ (0s1/2 and
  1s1/2 in spsdpf) CoSMo halves some SDI elements; this code does not, so there the levels
  differ from CoSMo's. A `<hamiltonian>` without `<file>` is one of these terms alone (zero
  single-particle energies).
- If the file records CoSMo's basis size or energies, they are printed alongside for comparison.
- CoSMo's `<matrix JJ=...>` and `<matrix TT=...>` terms are applied as CoSMo applies them:
  taken from the system's first `<matrix>` only (not from `<hamiltonian>`), $JJ\,J_-J_+$ and
  $TT\,T_-T_+$ are added to H, which pushes states of higher $J$ or $T$ out of the lowest
  levels. Each level's energy then has the terms' expectation values $JJ\,\langle J^2\rangle$ and
  $TT\,\langle T_-T_+\rangle$ in its eigenvector subtracted again (a constant $JJ\,M(M+1)$
  apart from CoSMo's $J_-J_+$), so it is $\langle H\rangle$ of that state, as with the Lawson
  term. CoSMo subtracts $JJ\,[J(J+1) - M(M+1)]$ and $TT\,[T(T+1) - T_z(T_z+1)]$ with $J$ and
  $T$ rounded: the same when $J$ and $T$ are good, but wrong by up to the size of the term when
  isospin is broken (a Coulomb force), where this code still gives $\langle H\rangle$. The
  levels are then listed by energy, as CoSMo lists them. The terms need the eigenvectors, so the
  multi-GPU path refuses them.
  Several `<matrix>` elements with different values are refused.
- Hamiltonians with `<tagfile>` or `<jispfile>` inputs are not supported and are refused.

## KSHELL interaction files

```console
$ cosmo-gpu levels 24Mg --snt tests/data/kshell/snt/usdb_from_int.snt
```

`--snt` reads a KSHELL interaction file {cite:p}`kshell` in KSHELL's proton-neutron format,
including its mass scaling. Proton orbits must come first, and off-diagonal one-body terms are
not supported. The valence particle numbers are the nucleus minus the file's core. The same
checks as for CoSMo files apply, and a repeated one-body line or more two-body lines than the
file declares are errors too.
