# Tutorial 1: 24Mg with USDB

**Goal:** the low-lying levels of 24Mg in the sd shell with the USDB interaction
{cite:p}`usdb`, their B(E2) values, and an E2 strength function. Each step runs in seconds on a
laptop.

## 1. Levels

```console
$ uv run cosmo-gpu levels 24Mg sd usdb -n 10
```

The sd space has a 16O core, so 24Mg has 4 valence protons and 4 valence neutrons.

```text
# 24Mg sd usdb  2M=0 parity=+
# truncation none
# dimension 28503  blocks 1020  matvecs 324
# timings interaction=0.02s  basis=0.00s  build_tables=0.50s  solve=1.14s
#   k        E (MeV)         Ex      J   residual
    1     -87.104449     0.0000     0+   0.00e+00
    2     -85.602148     1.5023     2+   9.77e-15
    3     -82.988299     4.1161     2+   1.08e-14
    4     -82.732013     4.3724     4+   5.98e-14
    5     -82.034079     5.0704     3+   1.91e-13
    6     -81.221869     5.8826     4+   2.60e-11
    7     -79.766174     7.3383     0+   1.84e-08
    8     -79.622748     7.4817     2+   9.37e-09
    9     -79.307556     7.7969     5+   2.37e-07
   10     -79.286267     7.8182     1+   2.45e-07
```

`Ex` is the excitation energy above the lowest state. CoSMo gives the same levels; see
{doc}`../validation`. If a state does not converge, the command says so and exits with
status 1.

## 2. B(E2) values

```console
$ uv run cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 --b 1.708 -n 6
```

- `--charges 1.5,0.5` are the usual sd-shell effective charges (proton, neutron).
- `--b` is the oscillator length in fm; 1.708 fm is $\hbar\omega = 41A^{-1/3}$ MeV for $A = 24$.
  Without `--b` the results are in units of $e^2 b^4$.
- $B(E2;\,i\to f) = |\langle f\Vert E2\Vert i\rangle|^2/(2J_i+1)$.

```text
# 24Mg B(E2) in e^2 fm^4, i -> f among the lowest 6 levels
   0+(1) -> 2+(1)        374.475431
   0+(1) -> 2+(2)         34.809010
   2+(1) -> 0+(1)         74.895086
   2+(1) -> 2+(1)        102.294765
   2+(1) -> 2+(2)         14.564245
   2+(1) -> 4+(1)        176.599069
   2+(1) -> 3+(1)         15.863862
   2+(1) -> 4+(2)          8.024904
   ...
   2+(2) -> 3+(1)        184.848112
   ...
   4+(1) -> 2+(1)         98.110594
   ...
```

So $B(E2;\,2^+_1\to0^+_1) = 74.9\ e^2\mathrm{fm}^4$. The table lists every pair among the six
levels in both directions, and $i = f$ (related to the quadrupole moment).

## 3. An E2 strength function

```console
$ uv run cosmo-gpu strength 24Mg sd usdb --op E2 --b 1.708 --steps 100
```

A strength function gives the distribution of $B(E2)$ over all final states at once, from 100
Lanczos steps instead of a full diagonalization (see {doc}`../how-it-works/observables`).

```text
# 24Mg E2 strength from the ground state: B(E2) to J = 2, e^2 fm^4
# total 435.483910 over 100 Lanczos steps
#      E (MeV)         Ex         weight
      -87.1044     0.0000       0.000000
      -85.6021     1.5023     374.475431
      -85.6021     1.5023       0.000000
      -82.9883     4.1161      34.809010
      -82.9880     4.1165       0.000000
      -82.7319     4.3726       0.000000
      -81.4444     5.6601       0.000000
      -79.6227     7.4817       2.200439
      -78.1371     8.9673       0.217282
      -77.5328     9.5716       0.097135
      -77.0763    10.0281       0.857656
      -76.6570    10.4475       1.215308
      -76.5985    10.5059       5.783955
...
```

- The first peaks are the 2⁺₁ and 2⁺₂ with the same B(E2) as in step 2, then the 2⁺₃ at
  7.4817 MeV.
- Zero-weight lines are numerical artifacts; ignore them.
- The total, 435.48 $e^2\mathrm{fm}^4$, sums $B(E2;\,0^+\to2^+_f)$ over every $2^+$ state;
  86% of it goes to the 2⁺₁.
