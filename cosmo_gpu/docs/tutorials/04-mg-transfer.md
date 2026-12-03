# Tutorial 4: one-nucleon strength around 24Mg

Adding a neutron to 24Mg or removing one probes how its single-particle orbits are filled: the
strength into each orbit tells how empty (for addition) or how full (for removal) that orbit
is, and its spread over final states shows how fragmented it is. In this tutorial you compute
this strength from the 24Mg ground state into 25Mg and 23Mg with two cross-shell interactions,
PSDPF {cite:p}`psdpf` and FSU {cite:p}`fsu2019,fsu2020`, including the cross-shell channels
where the neutron goes into the fp shell or comes out of the p shell.

## Channels

Each final parity is a separate space:

| Channel | Final space | Orbits |
| --- | --- | --- |
| addition, positive parity | 25Mg 0ħω⁺ | 0d5/2, 1s1/2, 0d3/2 |
| addition, negative parity | 25Mg 1ħω⁻ | 0f7/2, 1p3/2, 0f5/2, 1p1/2 |
| removal, positive parity | 23Mg 0ħω⁺ | 0d5/2, 1s1/2, 0d3/2 |
| removal, negative parity | 23Mg 1ħω⁻ | 0p3/2, 0p1/2 |

## Running it

One `transfer` command per channel computes the strength into every orbit. With PSDPF:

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

For FSU, replace `psdpf psdpf` by `spsdpf fsu9`. The negative-parity final spaces have more than
a million states, so add `--matvec gpu` on a GPU node. Both interactions include a Lawson term,
which keeps spurious center-of-mass strength far above the physical strength.

```{note}
These runs fit on one GPU. Larger final spaces (more ħω, heavier nuclei) can run the same
command on several GPUs under `srun`, one task per GPU, with the same output; check the memory
first with `cosmo-gpu plan 24Mg spsdpf fsu9 --parity 1 --hw 0:0 --transfer 25Mg
--final-hw 1:1 --resolved 40`. See {doc}`../user-guide/gpu-runs`.
```

## Reading the output

A quick look at the first channel, listing only the lowest few final states:

```console
$ uv run cosmo-gpu transfer 24Mg 25Mg psdpf psdpf --parity 1 --hw 0:0 --final-parity 1 \
    --resolved 5 --steps 0
```

```text
# 24Mg -> 25Mg, one neutron added
   0+(1)  0d5  sum G 2.9688583679  (rule 2.9688583679)
           J_f = 5/2   total G   2.96885837  not in the resolved states   0.42332563
             5/2+(1)  Ex    0.0000  S   0.341132
             5/2+(2)  Ex    2.0329  S   0.083123
```

For each orbit, the summed strength `sum G` matches its sum rule, here the number of holes in
0d5/2, because the total is computed directly from the starting vector $a^\dagger|i\rangle$
however many final states converge. Below it, each final state in the list has its excitation
energy and spectroscopic factor $S$, and the rest of the strength (`not in the resolved states`)
is described by the strength function that `--steps` adds (see
{doc}`../how-it-works/observables`).

## On one energy axis

To compare the two interactions, put addition and removal on one axis: addition strength at
$\omega = E(^{25}\mathrm{Mg}_f) - E(^{24}\mathrm{Mg})$ and removal strength at
$\omega = E(^{24}\mathrm{Mg}) - E(^{23}\mathrm{Mg}_f)$, each interaction with its own
energies. The Fermi energy lies midway between the two thresholds.

```{raw} html
<div class="cg-figure">
```

```{raw} html
:file: ../_static/diagrams/mg-spectral.svg
```

```{raw} html
<div class="cg-figure-caption">Neutron spectral strength around 24Mg, one panel per orbit: PSDPF (teal) and FSU (pink), Lorentzian half width 0.1 MeV, log scale; dashed verticals are each interaction's Fermi energy. Spurious center-of-mass strength is left out.</div></div>
```

FSU binds the last neutron about 1.9 MeV more than PSDPF, so all its strength sits lower on this
axis, and it spreads the 0p3/2 removal strength over many more states.
