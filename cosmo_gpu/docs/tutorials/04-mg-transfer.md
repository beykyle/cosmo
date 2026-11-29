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
{doc}`../physics/strength`). `tools/mg_transfer.py psdpf|fsu9 cpu|gpu` runs all four channels,
writes the $A^2 = |\langle f\Vert T\Vert 0\rangle|^2/(2j+1)$ table as CSV in the column layout
of CoSMo's overlap files, and checks every channel's sum rule.

## One energy axis

The two sectors go on one axis: particle strength at
$\omega = E(^{25}\mathrm{Mg}_f) - E(^{24}\mathrm{Mg})$, hole strength at
$\omega = E(^{24}\mathrm{Mg}) - E(^{23}\mathrm{Mg}_f)$, each interaction with its own energies.
The Fermi energy of each interaction is midway between its two thresholds.

## Results

From the recorded runs (`tools/mg_transfer_psdpf.json`, `tools/mg_transfer_fsu9.json`,
`tools/mg_transfer_vs_cosmo_psdpf.json`):

- Each curve is the whole sum rule from the pivot $a^\dagger|^{24}\mathrm{Mg}\rangle$ or
  $a|^{24}\mathrm{Mg}\rangle$, about a minute per interaction on one A100.
- The spurious center-of-mass share is 2–10% of the strength in the fp and 0p channels; the
  Lawson term moves it about 250 MeV up, out of the plotted range.
- **Against CoSMo (PSDPF):** CoSMo gives spectroscopic factors between converged states only.
  Placed with PSDPF's thresholds, its states fall on the PSDPF curve wherever they converged:
  124 states agree in strength to $3\times10^{-4}$. CoSMo's fp sums reach only 0.54–0.84 of
  the physical 0.90–0.94: it can only sum the states it converged.
- **PSDPF against FSU:** FSU binds the last neutron more: thresholds of −7.30 and −16.36 MeV
  against PSDPF's −5.42 and −14.54 MeV (experiment −7.33 and −16.53 MeV). On this axis its
  0f7/2 and 1p3/2 strength therefore sits 2.2–2.5 MeV deeper, mostly through that threshold:
  relative to the 25Mg ground state its main 7/2⁻ and 3/2⁻ states are only 0.3–0.6 MeV lower.
  FSU spreads the 0p3/2 hole strength much more (largest single state 0.066, against PSDPF's
  0.13–0.19).

:::{admonition} TODO: figure to be added
:class: warning

One panel per orbit (0d5/2, 1s1/2, 0d3/2, 0f7/2, 1p3/2, 0f5/2, 1p1/2, 0p3/2, 0p1/2): PSDPF and
FSU strength with a Lorentzian broadening of $\eta = 0.1$ MeV, each interaction's Fermi energy
as a dashed vertical line, and CoSMo's converged PSDPF states overlaid.
:::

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
