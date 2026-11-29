# Tutorial 4: one-nucleon strength around 24Mg

**Goal:** neutron addition into 25Mg and removal into 23Mg from the 24Mg ground state, with two
cross-shell interactions: PSDPF {cite:p}`psdpf` (`psdpf`, 4He core) and FSU
{cite:p}`fsu2019,fsu2020` (`spsdpf`, no core). This includes the cross-shell channels: adding a
neutron in the fp shell and removing one from the p shell.

## Channels

From the 24Mg 0ħω⁺ ground state:

| Channel | Final space | Orbits |
| --- | --- | --- |
| addition, positive parity | 25Mg 0ħω⁺ | 0d5/2, 1s1/2, 0d3/2 |
| addition, negative parity | 25Mg 1ħω⁻ | 0f7/2, 1p3/2, 0f5/2, 1p1/2 |
| removal, positive parity | 23Mg 0ħω⁺ | 0d5/2, 1s1/2, 0d3/2 |
| removal, negative parity | 23Mg 1ħω⁻ | 0p3/2, 0p1/2 |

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
final spaces have up to $1.6\times10^6$ states. Both Hamiltonians include a Lawson term, so
spurious center-of-mass strength lies far above the physical strength.
`tools/mg_transfer.py psdpf gpu` runs every channel at once, a few minutes on one GPU (see
{doc}`../tools`).

## Reading the output

For each orbit, `transfer` prints the summed strength next to its sum rule: the number of holes
in the orbit for addition, the number of nucleons in it for removal. The two agree however many
final states converge, because the total comes from the starting vector $a^\dagger|i\rangle$ or
$a|i\rangle$ itself. Then, per final $J$, it lists the lowest final states with their
spectroscopic factor $S$, and the strength function: energies and weights covering the rest of
the strength (see {doc}`../how-it-works/observables`).

## One energy axis

Addition and removal go on one axis: addition strength at
$\omega = E(^{25}\mathrm{Mg}_f) - E(^{24}\mathrm{Mg})$, removal strength at
$\omega = E(^{24}\mathrm{Mg}) - E(^{23}\mathrm{Mg}_f)$, each interaction with its own energies.
The Fermi energy is midway between the two thresholds:

| | PSDPF | FSU |
| --- | --- | --- |
| Addition threshold $E(^{25}\mathrm{Mg}) - E(^{24}\mathrm{Mg})$ | −5.421 MeV | −7.299 MeV |
| Removal threshold $E(^{24}\mathrm{Mg}) - E(^{23}\mathrm{Mg})$ | −14.538 MeV | −16.356 MeV |
| Fermi energy | −9.979 MeV | −11.828 MeV |

```{raw} html
<div class="cg-figure">
```

```{raw} html
:file: ../_static/diagrams/mg-spectral.svg
```

```{raw} html
<div class="cg-figure-caption">Neutron spectral strength around 24Mg, one panel per orbit: PSDPF (teal) and FSU (pink), Lorentzian half width 0.1 MeV, log scale; dashed verticals are each interaction's Fermi energy. Spurious center-of-mass strength (about 250 MeV up) is left out. Data: docs/_data/mg_spectral.json, built by docs/_scripts/mg_spectral.py.</div></div>
```

FSU binds the last neutron about 1.9 MeV more than PSDPF, so its strength sits lower on this
axis; in the sd channels that shift is nearly the whole difference. FSU spreads the 0p3/2
removal strength over many more states.
