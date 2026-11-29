# Truncations

Cross-shell spaces such as `spsdpf` and `psdpf` are far too large in full, and the
Hamiltonians fitted in them (FSU, PSDPF, WBP) are meant for a given number of oscillator
quanta. cosmo_gpu has the two truncations of CoSMo's `XsysmbsOMP`, with the same semantics:
an **Nħω window** and **orbit-occupation windows**. Both can be combined, and both remove
whole blocks of the basis (a proton partition paired with a neutron partition), never part of
one, which keeps the proton × neutron product structure exact (see
{doc}`../physics/mscheme`).

## Nħω windows: `--hw MIN:MAX`

Each orbit carries $2n + l$ oscillator quanta. For $n$ particles of one species,
$Q_\mathrm{min}$ is the smallest total of quanta they can have. A block with proton quanta
$Q_p$ and neutron quanta $Q_n$ is kept when

$$
\mathrm{MIN} \;\le\; Q_p + Q_n - Q^p_\mathrm{min} - Q^n_\mathrm{min} \;\le\; \mathrm{MAX}.
$$

`--hw N` alone means `0:N`. Since a unit of quanta flips the parity, a window and `--parity`
go together: in an sd-shell nucleus in `spsdpf`, 0ħω and 2ħω are positive parity and 1ħω
negative.

```console
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity 1  --hw 0:0 -n 10   # 0ħω+ (D = 119)
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10   # 1ħω- (D = 23,842)
$ cosmo-gpu levels 24Mg spsdpf fsu9 --parity -1 --hw 1:3 -n 10   # 1-3ħω- (D = 2.1e8, GPUs)
```

Dimensions grow quickly with the window. In `spsdpf` with FSU9, negative parity:

| Nucleus | 1ħω⁻ | 1–3ħω⁻ |
| --- | --- | --- |
| 20Ne | 26,600 | $7.0\times10^6$ |
| 22Na | 218,924 | $4.8\times10^7$ |
| 24Mg | 978,948 | $2.1\times10^8$ |
| 26Al | | $5.7\times10^8$ |
| 28Si | 3,834,452 | $1.03\times10^9$ |

```{note}
CoSMo's `CoreQuanta` (`include/sm/SingleParticleStates.cxx`) sorts an empty range, so CoSMo's
reference configuration is the first $n$ m-orbits in file order rather than the lowest ones.
The two agree whenever the valence space lists its orbits in ascending quanta, as `spsdpf` and
`psdpf` do; cosmo_gpu always uses the true minimum. KSHELL counts relative to the lowest
configuration as well, and its own partitions give the same truncated dimensions.
```

FSU is fitted for 0ħω and 1ħω, so 3ħω spaces with it are a stress test of the solver rather
than physics; they also contain spurious center-of-mass states (see {doc}`lawson`).

## Occupation windows: `--rejection ORBS:TYPE:NMIN:NMAX`

An occupation rule sums the occupations of the chosen orbits (of protons, neutrons or both)
and keeps a block when the sum lies in `[NMIN, NMAX]`:

`ORBS`
: Comma-separated CoSMo orbit names of the space, e.g. `0f5,1p3,1p1`.

`TYPE`
: `p` (protons), `n` (neutrons) or `pn` (both, summed).

`NMIN:NMAX`
: The allowed range of the summed occupation.

```console
# 24Mg (USDB) with at most 2 nucleons in 1s1/2 + 0d3/2: 2,829 states, as CoSMo
$ cosmo-gpu levels 24Mg sd usdb --rejection 1s1,0d3:pn:0:2
# pf shell with at most 4 nucleons outside 0f7/2
$ cosmo-gpu levels 46Ti fp kb3g --rejection 0f5,1p3,1p1:pn:0:4
```

`--rejection` may be given several times; a block must satisfy every rule. In a CoSMo system
file the same rules are `<rejection NMIN= NMAX=>` elements (see {doc}`inputs`).

## Truncations as start vectors

The same two kinds of window select a smaller space whose lowest states start a large solve:
`--start-hw MIN:MAX` and `--start-rejection ORBS:TYPE:NMIN:NMAX`, applied on top of the
run's own truncation. Every determinant pair of the smaller basis is one of the larger
basis's, so the start vectors embed exactly. See {ref}`warm starts <warm-starts>`.
