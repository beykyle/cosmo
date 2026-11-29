# Tutorial 4: one-nucleon strength around 24Mg

**Goal:** neutron addition into 25Mg and neutron removal into 23Mg from the 24Mg ground state,
with two cross-shell interactions, PSDPF {cite:p}`psdpf` (`psdpf`, 4He core) and FSU
{cite:p}`fsu2019,fsu2020` (`spsdpf`, no core), including the cross-shell channels: fp addition
into 1ħω⁻ 25Mg and 0p removal into 1ħω⁻ 23Mg.

## Channels

From the 24Mg 0ħω⁺ ground state:

| Channel | Final space | Orbits |
| --- | --- | --- |
| addition, positive parity | 25Mg 0ħω⁺ | 0d5/2, 1s1/2, 0d3/2 |
| addition, negative parity | 25Mg 1ħω⁻ | 0f7/2, 1p3/2, 0f5/2, 1p1/2 |
| removal, positive parity | 23Mg 0ħω⁺ | 0d5/2, 1s1/2, 0d3/2 |
| removal, negative parity | 23Mg 1ħω⁻ | 0p3/2, 0p1/2 |

The sd orbits carry both sectors; fp is addition only and 0p removal only.

## Commands

With PSDPF:

```console
$ uv run cosmo-gpu transfer 24Mg 25Mg psdpf psdpf --parity 1 --hw 0:0 \
    --final-parity 1 --resolved 40 --steps 400
$ uv run cosmo-gpu transfer 24Mg 25Mg psdpf psdpf --parity 1 --hw 0:0 \
    --final-parity -1 --final-hw 1:1 --resolved 40 --steps 400
$ uv run cosmo-gpu transfer 24Mg 23Mg psdpf psdpf --parity 1 --hw 0:0 \
    --final-parity 1 --resolved 40 --steps 400
$ uv run cosmo-gpu transfer 24Mg 23Mg psdpf psdpf --parity 1 --hw 0:0 \
    --final-parity -1 --final-hw 1:1 --resolved 40 --steps 400
```

With FSU, replace `psdpf psdpf` by `spsdpf fsu9`. Add `--matvec gpu` on a GPU node: the 1ħω⁻
final spaces are the large ones. Both catalogue Hamiltonians carry their Lawson term
($\beta_\mathrm{cm} = 10$ MeV), so the energies are left unshifted, as CoSMo prints them.

For each orbit the output prints the summed strength against its sum rule
($(2j+1) - n_j$ for addition, $n_j$ for removal), then per final $J$ the resolved states with
their spectroscopic factors and the strength function (see {doc}`../user-guide/cli` and
{doc}`../physics/strength`).

The results below come from one script that runs every channel, from the ground state and from
the 2⁺₁ and 4⁺₁ states, with fully reorthogonalized strength functions (400 steps per $J$ part),
the 40 lowest final states of each space, and the checks listed under *Gates*:

```console
$ uv run python tools/mg_transfer.py psdpf gpu [cosmo_overlaps.csv]
$ uv run python tools/mg_transfer.py fsu9 gpu
```

On one H200 the whole PSDPF run takes 3.6 minutes and the FSU run 2.8 minutes. The final
spaces: 25Mg 0ħω⁺ $D = 44{,}133$ and 1ħω⁻ $1{,}558{,}790$; 23Mg 0ħω⁺ $13{,}029$ and 1ħω⁻
$458{,}188$. The script writes $A^2 = |\langle f\Vert T\Vert i\rangle|^2/((2J_i+1)(2j+1))$
per final state as CSV, in the column layout of CoSMo's overlap files; summed over every final
state it is the vacancy (addition) or occupancy (removal) fraction of the orbit.

## One energy axis

The two sectors go on one axis: particle strength at
$\omega = E(^{25}\mathrm{Mg}_f) - E(^{24}\mathrm{Mg})$, hole strength at
$\omega = E(^{24}\mathrm{Mg}) - E(^{23}\mathrm{Mg}_f)$, each interaction with its own energies.
The Fermi energy of each interaction is midway between its two thresholds:

| | PSDPF | FSU | Experiment |
| --- | --- | --- | --- |
| Addition threshold $E(^{25}\mathrm{Mg}) - E(^{24}\mathrm{Mg})$ | −5.421 MeV | −7.299 MeV | −7.33 MeV |
| Removal threshold $E(^{24}\mathrm{Mg}) - E(^{23}\mathrm{Mg})$ | −14.538 MeV | −16.356 MeV | −16.53 MeV |
| Fermi energy | −9.979 MeV | −11.828 MeV | |

```{raw} html
<div class="cg-figure">
```

```{raw} html
:file: ../_static/diagrams/mg-spectral.svg
```

```{raw} html
<div class="cg-figure-caption">Neutron spectral strength around 24Mg, one panel per orbit: PSDPF (teal) and FSU (pink), Lorentzian half width 0.1 MeV, log scale; dashed verticals are each interaction's Fermi energy. Spurious center-of-mass strength (about 250 MeV up) is left out. Data: docs/_data/mg_spectral.json, built by docs/_scripts/mg_spectral.py.</div></div>
```

## Strength fractions

Physical strength (spurious center-of-mass part left out) summed over all final states, per
orbit and initial state. For the sd orbits addition and removal add up to 1; for fp and 0p the
remainder to 1 is the spurious share.

| Sector | Orbit | PSDPF 0⁺₁ | PSDPF 2⁺₁ | PSDPF 4⁺₁ | FSU 0⁺₁ | FSU 2⁺₁ | FSU 4⁺₁ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| addition | 0d5/2 | 0.495 | 0.497 | 0.507 | 0.493 | 0.496 | 0.505 |
| addition | 1s1/2 | 0.774 | 0.756 | 0.709 | 0.783 | 0.763 | 0.722 |
| addition | 0d3/2 | 0.871 | 0.876 | 0.884 | 0.869 | 0.875 | 0.881 |
| addition | 0f7/2 | 0.941 | 0.941 | 0.939 | 0.942 | 0.942 | 0.940 |
| addition | 1p3/2 | 0.920 | 0.921 | 0.923 | 0.920 | 0.921 | 0.923 |
| addition | 0f5/2 | 0.901 | 0.900 | 0.899 | 0.902 | 0.901 | 0.900 |
| addition | 1p1/2 | 0.903 | 0.904 | 0.906 | 0.903 | 0.904 | 0.906 |
| removal | 0d5/2 | 0.505 | 0.503 | 0.493 | 0.507 | 0.504 | 0.495 |
| removal | 1s1/2 | 0.226 | 0.244 | 0.291 | 0.217 | 0.237 | 0.278 |
| removal | 0d3/2 | 0.129 | 0.124 | 0.116 | 0.131 | 0.125 | 0.119 |
| removal | 0p3/2 | 0.929 | 0.928 | 0.928 | 0.927 | 0.927 | 0.927 |
| removal | 0p1/2 | 0.976 | 0.976 | 0.976 | 0.977 | 0.977 | 0.976 |

The spurious share is 2–10% in the fp and 0p channels (largest for 0f5/2 and 1p1/2 addition);
the Lawson term moves it about 250 MeV up.

## PSDPF against FSU

FSU binds the last neutron more: both thresholds lie about 1.9 MeV deeper than PSDPF's, closer to
experiment. Strength centroids of the physical strength, as excitation energy in the final
nucleus and on the common $\omega$ axis (ground-state channels):

| Sector | Orbit | Centroid $E_x$, PSDPF | FSU | Centroid $\omega$, PSDPF | FSU | $\Delta\omega$ (FSU − PSDPF) |
| --- | --- | --- | --- | --- | --- | --- |
| addition | 0d5/2 | 1.47 | 1.44 | −3.95 | −5.86 | −1.91 |
| addition | 1s1/2 | 2.22 | 2.22 | −3.20 | −5.07 | −1.88 |
| addition | 0d3/2 | 4.29 | 4.43 | −1.13 | −2.87 | −1.74 |
| addition | 0f7/2 | 8.64 | 7.65 | 3.22 | 0.35 | −2.87 |
| addition | 1p3/2 | 8.53 | 7.73 | 3.11 | 0.43 | −2.68 |
| addition | 0f5/2 | 13.52 | 13.26 | 8.10 | 5.96 | −2.13 |
| addition | 1p1/2 | 9.22 | 9.18 | 3.80 | 1.88 | −1.92 |
| removal | 0d5/2 | 1.46 | 1.45 | −15.99 | −17.81 | −1.81 |
| removal | 1s1/2 | 3.49 | 3.46 | −18.03 | −19.81 | −1.78 |
| removal | 0d3/2 | 2.25 | 2.17 | −16.79 | −18.52 | −1.74 |
| removal | 0p3/2 | 9.65 | 14.32 | −24.19 | −30.68 | −6.49 |
| removal | 0p1/2 | 5.12 | 5.28 | −19.66 | −21.63 | −1.98 |

(MeV; $E_x$ relative to the final nucleus's ground state.)

- In the sd channels the difference is the threshold alone: the centroids in $E_x$ agree to
  0.15 MeV.
- The 0f7/2 and 1p3/2 strength sits 2.7–2.9 MeV deeper in FSU (its largest single states
  2.2–2.5 MeV deeper), mostly through the threshold: relative to the 25Mg ground state FSU's
  main 7/2⁻ and 3/2⁻ states are only 0.3–0.6 MeV lower.
- FSU spreads the 0p3/2 hole strength much more and much higher: its centroid lies 4.7 MeV
  higher in $E_x$, and its largest single 0p3/2 state carries $A^2 = 0.067$ against PSDPF's
  0.186.

## Against CoSMo

CoSMo (PSDPF) computes spectroscopic factors between the final states it has computed. Its
overlap file has 776 rows; 5 are from another space and not comparable. Of the rest:

- 76 states matched by label agree with this code to $\Delta A^2 \le 2.9\times10^{-4}$ and
  $\Delta E_x \le 5.8$ keV (CoSMo prints three decimals of $E_x$);
- 48 more, beyond the 40 resolved states per space, match a converged strength-function peak to
  $\Delta A^2 \le 7.9\times10^{-6}$.

CoSMo's sums over its states reach 0.54–0.84 of the physical 0.90–0.94 in the fp channels.
CoSMo's states at these energies are known not to be fully
converged: it runs a Lanczos solve per state, taking days, so its strength is incomplete. The
pivot method here gets the whole sum rule from one vector per channel, however many final states
converge.

## Gates

Every run checks these and fails if one is not met (`tools/mg_transfer.py`, both interactions):

| Check | Count | Worst |
| --- | --- | --- |
| Sum rules from the ground state (orbit × channel) | 12 each | $4.9\times10^{-15}$ (PSDPF), $5.6\times10^{-15}$ (FSU) |
| Sum rules from the 2⁺₁ and 4⁺₁ states, each with its own $n_j$ | 24 each | $3.4\times10^{-15}$, $5.7\times10^{-15}$ |
| Converged peaks against the resolved lowest states | 666 (PSDPF), 681 (FSU) | $6.7\times10^{-13}$, $3.6\times10^{-12}$ |
| $N_\mathrm{cm}$ of the low final states | 20 each | $1.7\times10^{-5}$, $4.0\times10^{-5}$ |
| Proton mirror: 25Al and 23Na against 25Mg and 23Mg (isospin-symmetric $H$, $N = Z$, no Coulomb) | 12 each | $3.4\times10^{-12}$, $2.7\times10^{-12}$ |
| PSDPF with the exact operator $O$ instead of `com.int` ($\beta_\mathrm{cm} = 10$ MeV), low-state energies | 21 | $8.2\times10^{-5}$ MeV |

The Lawson strength itself hardly matters: with the Gloeckner-Lawson $\beta = 10$ of the PSDPF
thesis ($\beta_\mathrm{cm} = 410A^{-4/3}$ MeV, 5.6–6.3 MeV here) instead of 10 MeV, the 0ħω
states do not move, the five lowest 1ħω⁻ states of 25Mg and 23Mg move by at most 3.3 keV, and the
strength centroids by at most 7.7 keV.

## In the sd shell alone

For a pure sd calculation (USDB), every final state is in reach of a dense solve, which makes it
a strict test of the pivot method:

```console
$ uv run cosmo-gpu transfer 24Mg 25Mg sd usdb --initial 3 --resolved 50 --steps 400
$ uv run cosmo-gpu transfer 24Mg 23Mg sd usdb --initial 3 --resolved 50 --steps 400
```

From the three lowest 24Mg states, the sum rules close to $3\times10^{-13}$ and the resolved
$A^2$ agree with the dense all-states results to $3\times10^{-10}$ (`tools/mg_one_nucleon.py`,
`tools/mg_one_nucleon_cpu.json`; see {doc}`../physics/strength`).
