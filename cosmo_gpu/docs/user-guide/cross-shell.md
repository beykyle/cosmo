# Cross-shell spaces

Spaces that span several major shells (`spsdpf`, `psdpf`) are far too large in full, and their
Hamiltonians (FSU, PSDPF, WBP) are fitted for a given number of oscillator quanta. Two things
are needed there: a **truncation**, and control of **spurious center-of-mass states** with the
Lawson term.

## Truncations

cosmo_gpu has CoSMo's two truncations, which can be combined. Both drop whole groups of basis
states at once.

### Nħω windows: `--hw MIN:MAX`

Each orbit carries $2n + l$ oscillator quanta (ħω). `--hw MIN:MAX` keeps the configurations
with MIN to MAX quanta above the lowest configuration; `--hw N` means `0:N`. Each quantum flips
the parity, so a window goes with `--parity`: for an sd-shell nucleus in `spsdpf`, 0ħω and 2ħω
are positive parity and 1ħω negative (written 1ħω⁻).

```console
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity 1  --hw 0:0 -n 10   # D = 119
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10   # D = 23,842
```

The basis dimension $D$ grows quickly with the window: 24Mg in `spsdpf` has 978,948 states at
1ħω⁻ and $2.1\times10^8$ at 1–3ħω⁻.

### Occupation windows: `--rejection ORBS:TYPE:NMIN:NMAX`

Keeps the configurations in which the chosen orbits hold NMIN to NMAX nucleons in total.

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

`--rejection` may be repeated; every rule must hold. The same windows can define a smaller
space whose states start a large solve (`--start-hw`, `--start-rejection`; see
{doc}`gpu-runs`).

## The Lawson term

In spaces spanning several major shells, some states are excitations of the nucleus's center of
mass, not of its internal structure. These spurious states are copies of lower physical states.
The Lawson term {cite:p}`gloeckner1974` pushes them up in energy.

### Usage

```console
$ cosmo-gpu levels 20Ne --snt tests/data/kshell/snt/psdpf_A20.snt --parity -1 --hw 1:1 --lawson 10
```

`--lawson BETA_CM` adds $\beta_\mathrm{cm}\,O$ to $H$, with

$$
O = \frac{A\,H_\mathrm{cm}}{\hbar\omega} - \frac{3A}{2},
$$

whose eigenvalues are $A\,N_\mathrm{cm}$ ($N_\mathrm{cm}$: center-of-mass oscillator quanta;
zero when the center of mass is in its ground state). `BETA_CM` is in MeV, as KSHELL's
`beta_cm` {cite:p}`kshell`. The common choice $\beta = 10$ with $\hbar\omega = 41A^{-1/3}$ MeV is
$\beta_\mathrm{cm} = 410\,A^{-4/3}$ MeV.

With `--lawson`, the printed energies have the term subtracted ($\langle H\rangle$), and an
`N_cm` column is added, as KSHELL prints them. On several GPUs the raw eigenvalues of
$H + \beta_\mathrm{cm} O$ are printed instead.

### Hamiltonians that already include it

Several catalogue Hamiltonians include a Lawson term with $\beta_\mathrm{cm} = 10$ MeV:
`psdpf psdpf` {cite:p}`psdpf`, and the `spsdpf` Hamiltonians `fsu9`, `fsu11`, `wbp`, `wbt`. For
these the term is applied as CoSMo applies it, the energies include it (as CoSMo prints them),
the `N_cm` column is printed, and `--lawson` exits with a usage error:

```console
$ cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1 --lawson 10
usage: cosmo-gpu [-h] {levels,transitions,sf,transfer,plan,strength} ...
cosmo-gpu: error: the Hamiltonian already carries a Lawson term (beta_cm = 10 MeV); --lawson would add a second one
```

A KSHELL file carries no such marker, so `--lawson` is never refused with `--snt`: add it only
if the file does not already include the term.

### Inert cores

With an inert core (`psdpf` has a 4He core), the core is folded into $O$ as KSHELL does. Two
warnings can appear:

- *a core does not fill whole oscillator shells*: $O$ is then off by a constant;
- *the space lacks some orbits of its oscillator shells*: the center-of-mass motion does not
  separate, and $N_\mathrm{cm}$ is only approximate.

### Reading N_cm

Low-lying levels with $N_\mathrm{cm} \approx 0$ are physical; $N_\mathrm{cm}$ near 1 is
spurious. In the 20Ne 1ħω⁻ example with FSU9 the low levels have $N_\mathrm{cm}$ of a few
$10^{-5}$. The separation is clean only in a complete Nħω space (every orbit of the shells
involved, a full window such as 1ħω above a closed configuration). See
{doc}`../how-it-works/observables` for the physics.
