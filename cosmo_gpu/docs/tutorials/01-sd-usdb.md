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

:::{admonition} TODO: output pending
:class: warning

Paste the full output of this command (header, residuals, timings). The energies are fixed by
the CoSMo reference below, which this code matches to $6\times10^{-7}$ MeV with
`--cosmo-float32` (`tests/test_cosmo_usdb.py`).
:::

CoSMo `DEXHVJTcsb`, same Hamiltonian (`tests/data/cosmo_usdb_reference.json`):

| k | E (MeV) | $E_x$ (MeV) | $J^\pi$ |
| --- | --- | --- | --- |
| 1 | −87.104448 | 0.000 | 0⁺ |
| 2 | −85.602147 | 1.502 | 2⁺ |
| 3 | −82.988298 | 4.116 | 2⁺ |
| 4 | −82.732013 | 4.372 | 4⁺ |
| 5 | −82.032216 | 5.072 | 3⁺ |
| 6 | −81.221868 | 5.883 | 4⁺ |
| 7 | −79.766173 | 7.338 | 0⁺ |
| 8 | −79.622747 | 7.482 | 2⁺ |
| 9 | −79.307555 | 7.797 | 5⁺ |
| 10 | −79.286266 | 7.818 | 1⁺ |

CoSMo's Davidson stopped the 3⁺ state unconverged (eigenvector error 0.21), so the tests do
not compare that one. The Lanczos solve here holds every requested state to the residual
tolerance, prints each residual, and exits with status 1 if one is not met.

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

:::{admonition} TODO: output pending
:class: warning

Paste the B(E2) table, in particular $B(E2;\,2^+_1\to0^+_1)$, and compare it with the USDB
paper and with experiment (citation and value to be added).
:::

The same operators are validated against CoSMo's `XSHLEMB` to its six printed digits and against
KSHELL's `transit.exe` (see {doc}`../validation`).

## 3. An E2 strength function

```console
$ uv run cosmo-gpu strength 24Mg sd usdb --op E2 --steps 100
```

From the $0^+$ ground state the pivot $E2\,|0^+\rangle$ has good $J = 2$, so the printed weights
are $B(E2)$ values to $2^+$ states; the total is the non-energy-weighted sum rule. With 100
Lanczos steps the lowest peaks are converged individual states and the rest is a moment-correct
representation of the distribution (see {doc}`../physics/strength`).

:::{admonition} TODO: output and figure pending
:class: warning

Paste the strength-function output and add a plot of the smoothed $S(E)$ with the resolved
B(E2) values of step 2 overlaid.
:::
