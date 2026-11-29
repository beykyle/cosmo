# Tutorial 1: 24Mg levels and E2 strengths with USDB

**Goal:** the low-lying spectrum of 24Mg in the sd shell with the USDB interaction
{cite:p}`usdb`, its B(E2) values, and an E2 strength function. Everything runs on a laptop in
seconds ($D = 28{,}503$).

## 1. Levels

```console
$ uv run cosmo-gpu levels 24Mg sd usdb -n 10
```

The sd space has a 16O core, so 24Mg has 4 valence protons and 4 valence neutrons. The run is
at $M = 0$ and finds states of every $J$ together; each level's $J$ is read from
$\langle J^2\rangle$.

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

Timings, matvec counts and residuals depend on the machine; `tests/test_docs_examples.py` reruns
the command and checks the energies and $J$ shown.

CoSMo's `DEXHVJTcsb` gives the same spectrum for this Hamiltonian
(`tests/data/cosmo_usdb_reference.json`): −87.104448, −85.602147, −82.988298, −82.732013,
−81.221868, −79.766173, −79.622747, −79.307555 and −79.286266 MeV for the levels other than the
3⁺, within $3\times10^{-6}$ MeV of the energies above ($6\times10^{-7}$ MeV with
`--cosmo-float32`, `tests/test_cosmo_usdb.py`). CoSMo's Davidson stopped its 3⁺ state
unconverged at −82.032216 MeV (eigenvector error 0.21), 1.9 keV above the converged
−82.034079 MeV; the tests do not compare that one. The Lanczos solve here holds every requested
state to the residual tolerance, prints each residual, and exits with status 1 if one is not
met.

Things to try:

- `--matvec otf` forces the on-the-fly CPU kernel (the default for this size).
- `--criterion eigenvalue` stops on KSHELL's rule (see {doc}`../physics/lanczos`).
- `--cosmo-float32` reproduces CoSMo's single-precision reading of the interaction file.

## 2. B(E2) values

```console
$ uv run cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 --b 1.708 -n 6
```

- `--charges 1.5,0.5` are the usual sd-shell effective charges.
- `--b` is the oscillator length in fm. With KSHELL's convention ($\hbar\omega = 41A^{-1/3}$ MeV,
  `hw_type = 1`) it is $b = \hbar c/\sqrt{m c^2\,\hbar\omega} \approx 1.708$ fm for $A = 24$.
  Without `--b` the results are in units of $e^2 b^4$.
- $B(E2;\,i\to f) = |\langle f\Vert E2\Vert i\rangle|^2/(2J_i+1)$, Edmonds' convention.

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

So $B(E2;\,2^+_1\to0^+_1) = 74.9$ and $B(E2;\,4^+_1\to2^+_1) = 98.1$
$e^2\mathrm{fm}^4$ with these charges and this $b$. The table lists every pair among the lowest
six levels, including $i = f$ (diagonal elements, related to the quadrupole moments) and both
directions ($B$ differs between them by $(2J_f+1)/(2J_i+1)$).

:::{admonition} TODO: comparison with experiment
:class: warning

Compare $B(E2;\,2^+_1\to0^+_1)$ with the measured value and with the USDB paper's (values and
citations to be added).
:::

The same operators are validated against CoSMo's `XSHLEMB` to its six printed digits and against
KSHELL's `transit.exe` (see {doc}`../validation`).

## 3. An E2 strength function

```console
$ uv run cosmo-gpu strength 24Mg sd usdb --op E2 --b 1.708 --steps 100
```

From the $0^+$ ground state the pivot $E2\,|0^+\rangle$ has good $J = 2$, so the printed weights
are $B(E2)$ values to $2^+$ states; the total is the non-energy-weighted sum rule. With 100
Lanczos steps the lowest peaks are converged individual states and the rest is a moment-correct
representation of the distribution (see {doc}`../physics/strength`).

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

- The first two peaks are the 2⁺₁ and 2⁺₂ states with exactly the $B(E2)$ of step 2 (374.475431
  and 34.809010), and the third is the 2⁺₃ at 7.4817 MeV.
- Ritz values with zero weight are rounding-level directions, or ghost copies of converged
  states: this strength function runs without reorthogonalization. Their weights vanish to the
  printed digits, and the summed weight stays correct (see {doc}`../physics/strength`).
- The total, 435.48 $e^2\mathrm{fm}^4$, is $\sum_f B(E2;\,0^+\to2^+_f)$ over every $2^+$
  state of the space: 86% of it goes to the 2⁺₁.
