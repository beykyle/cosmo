# Tutorial 1: 24Mg with USDB

24Mg is a well-deformed nucleus in the middle of the sd shell, and its low-lying states are a
standard test of shell-model interactions. In this tutorial you compute its lowest levels with
the USDB interaction {cite:p}`usdb`, then the E2 transitions between them, and finally an E2
strength function that shows how the transition strength is spread over all states. Each step
runs in seconds on a laptop.

## Levels

```console
$ uv run cosmo-gpu levels 24Mg sd usdb -n 10
```

The sd space has a 16O core, so 24Mg has four valence protons and four valence neutrons in the
0d5/2, 1s1/2 and 0d3/2 orbits.

```text
# 24Mg sd usdb  2M=0 parity=+
# dimension 28503  blocks 1020  matvecs 324
#   k        E (MeV)         Ex      J      T   residual
    1     -87.104449     0.0000     0+      0   0.00e+00
    2     -85.602148     1.5023     2+      0   9.77e-15
    3     -82.988299     4.1161     2+      0   1.08e-14
    4     -82.732013     4.3724     4+      0   5.98e-14
```

The ground state is 0⁺ and the first excited state a 2⁺ at 1.50 MeV, the start of the
ground-state rotational band.

## E2 transitions

```console
$ uv run cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 --b 1.708 -n 6
```

The effective charges 1.5 (proton) and 0.5 (neutron) are the usual choice in the sd shell, and
`--b` sets the oscillator length in fm, here 1.708 fm for $A = 24$. Without `--b` the results
are in units of $e^2 b^4$.

```text
# 24Mg B(E2) in e^2 fm^4, i -> f among the lowest 6 levels
   0+(1) -> 2+(1)        374.475431
   0+(1) -> 2+(2)         34.809010
   2+(1) -> 0+(1)         74.895086
   2+(1) -> 2+(1)        102.294765
```

The command lists every pair among the six levels in both directions, so the decay of the first
2⁺ state appears as $B(E2;\,2^+_1\to0^+_1) = 74.9\ e^2\mathrm{fm}^4$.

## An E2 strength function

A strength function gives the distribution of $B(E2)$ over all final states at once, from a
short Lanczos run instead of a full diagonalization (see {doc}`../how-it-works/observables`).

```console
$ uv run cosmo-gpu strength 24Mg sd usdb --op E2 --b 1.708 --steps 100
```

```text
# 24Mg E2 strength from the ground state: B(E2) to J = 2, e^2 fm^4
# total 435.483910 over 100 Lanczos steps
#      E (MeV)         Ex         weight
      -87.1044     0.0000       0.000000
      -85.6021     1.5023     374.475431
      -85.6021     1.5023       0.000000
      -82.9883     4.1161      34.809010
```

The first peaks reproduce the transitions to the two lowest 2⁺ states from the previous step,
and the total, 435.48 $e^2\mathrm{fm}^4$, is the summed strength to all 2⁺ states. Lines with
zero weight are numerical artifacts and can be ignored.
