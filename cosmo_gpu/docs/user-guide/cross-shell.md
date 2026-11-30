# Cross-shell spaces

Spaces that span several major shells, such as `spsdpf` and `psdpf`, are far too large to use
in full, and their Hamiltonians (FSU, PSDPF, WBP) are fitted for a given number of oscillator
quanta. Working in them takes two things: a truncation that keeps the relevant configurations,
and the Lawson term, which separates the spurious center-of-mass states.

## Truncations

cosmo_gpu offers CoSMo's two truncations, which can be combined: a window in oscillator quanta
and limits on the occupation of chosen orbits.

### Nħω windows: `--hw MIN:MAX`

Each orbit carries $2n + l$ oscillator quanta (ħω). `--hw MIN:MAX` keeps the configurations
with MIN to MAX quanta above the lowest configuration, and `--hw N` means `0:N`. Since each
quantum flips the parity, a window goes together with `--parity`: for an sd-shell nucleus in
`spsdpf`, 0ħω and 2ħω states have positive parity and 1ħω states negative parity (written
1ħω⁻).

```console
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity 1  --hw 0:0 -n 10
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10
```

The basis grows quickly with the window: 24Mg in `spsdpf` has about $10^6$ states at 1ħω⁻ and
$2\times10^8$ at 1–3ħω⁻.

### Occupation windows: `--rejection ORBS:TYPE:NMIN:NMAX`

An occupation window keeps the configurations in which the chosen orbits hold between NMIN and
NMAX nucleons in total.

`ORBS`
: Comma-separated CoSMo orbit names, e.g. `0f5,1p3,1p1`.

`TYPE`
: `p` (protons), `n` (neutrons) or `pn` (both, summed).

```console
# 24Mg (USDB) with at most 2 nucleons in 1s1/2 + 0d3/2
$ cosmo-gpu levels 24Mg sd usdb --rejection 1s1,0d3:pn:0:2
# pf shell with at most 4 nucleons outside 0f7/2
$ cosmo-gpu levels 46Ti fp kb3g --rejection 0f5,1p3,1p1:pn:0:4
```

`--rejection` may be repeated, in which case every rule must hold.

## The Lawson term

In spaces spanning several major shells, some states are excitations of the nucleus's center of
mass rather than of its internal structure. These spurious states are copies of lower physical
states, and the Lawson term {cite:p}`gloeckner1974` pushes them up in energy, out of the
low-lying spectrum.

### Usage

```console
$ cosmo-gpu levels 20Ne --snt tests/data/kshell/snt/psdpf_A20.snt --parity -1 --hw 1:1 --lawson 10
```

`--lawson BETA_CM` adds $\beta_\mathrm{cm}\,O$ to $H$, with

$$
O = \frac{A\,H_\mathrm{cm}}{\hbar\omega} - \frac{3A}{2},
$$

whose eigenvalues are $A\,N_\mathrm{cm}$, where $N_\mathrm{cm}$ counts the oscillator quanta of
the center-of-mass motion and is zero when the center of mass is in its ground state.
`BETA_CM` is in MeV and has the same meaning as KSHELL's `beta_cm` {cite:p}`kshell`; a common
choice is 10 MeV. The printed energies have the term subtracted, and an `N_cm` column shows
each level's $N_\mathrm{cm}$. If memory runs out while computing $N_\mathrm{cm}$ after the
solve, the levels are printed without the column, as eigenvalues of $H + \beta_\mathrm{cm}O$.
The peaks of `strength` and `transfer` are eigenvalues of $H + \beta_\mathrm{cm}O$ too, so their
$E_x$ count from the lowest eigenvalue of that operator.

### Hamiltonians that already include it

Several catalogue Hamiltonians already include a Lawson term with $\beta_\mathrm{cm} = 10$ MeV:
`psdpf psdpf` {cite:p}`psdpf` and the `spsdpf` Hamiltonians `fsu9`, `fsu11`, `wbp` and `wbt`.
For these the energies include the term, as CoSMo prints them, the `N_cm` column is shown, and
adding `--lawson` is an error:

```console
$ cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1 --lawson 10
usage: cosmo-gpu [-h] {levels,transitions,transfer,plan,strength} ...
cosmo-gpu: error: the Hamiltonian already carries a Lawson term (beta_cm = 10 MeV); --lawson would add a second one
```

A KSHELL file carries no such marker, so `--lawson` is never refused with `--snt`: add it only
if the file does not already include the term.

### Reading N_cm

Low-lying levels with $N_\mathrm{cm} \approx 0$ are physical, and levels with $N_\mathrm{cm}$
near 1 are spurious. The separation is clean only in a complete Nħω space, one that contains
every orbit of the shells involved and a full window, such as 1ħω above a closed configuration.
In spaces with an inert core (`psdpf` has a 4He core), the core is folded into the operator as
KSHELL does; the code warns when the core or the space is incomplete, in which case
$N_\mathrm{cm}$ is only approximate. See {doc}`../how-it-works/observables` for the physics.
