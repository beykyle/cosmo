# Tutorial 3: reproducing published PSDPF results

The PSDPF interaction {cite:p}`psdpf` was fitted in the p-sd-pf space above a 4He core to
describe intruder states of sd-shell nuclei. Its paper quotes binding energies and shell gaps of
the doubly magic nuclei 16O and 40Ca, and predicts a 0⁻ state of 40Ca at 5.37 MeV. In this
tutorial you reproduce those numbers.

## The space and the Hamiltonian

`psdpf psdpf` is CoSMo's catalogue entry for this interaction: the 0p, 1s0d and 0f1p orbits
above a 4He core. It already includes a Lawson term, so do not add `--lawson` (see
{doc}`../user-guide/cross-shell`).

## Binding energies and shell gaps

The paper takes binding energies as $BE = -E$, with no core energy or Coulomb term added. Each
nucleus is a ground state in the lowest (0ħω) configuration:

```console
$ uv run cosmo-gpu levels 16O psdpf psdpf --parity 1 --hw 0:0 -n 1
```

```text
#   k        E (MeV)         Ex      J      T   residual     N_cm
    1    -118.703142     0.0000     0+      0   0.00e+00   0.0000
```

Repeating this for the neighbours (15O and 41Ca need `--parity -1`) gives:

| Nucleus | $J^\pi$ | $-E$ (MeV) | Published BE (MeV) |
| --- | --- | --- | --- |
| 15O | 1/2⁻ | 104.297 | 104.3 |
| 16O | 0⁺ | 118.703 | 118.7 |
| 17O | 5/2⁺ | 121.840 | 121.84 |
| 39Ca | 3/2⁺ | 338.849 | 338.85 |
| 40Ca | 0⁺ | 352.139 | 352.14 |
| 41Ca | 7/2⁻ | 358.194 | 358.19 |

Every value agrees to the printed digits. The shell gaps follow as
$G = 2\,BE(A) - BE(A+1) - BE(A-1)$. From the rounded binding energies, as the paper computes
them, they are 11.26 MeV at 16O and 7.24 MeV at 40Ca, exactly the published values.

## The negative-parity states of 40Ca

In 40Ca the p and sd shells are full, so a negative-parity state at 1ħω has one nucleon moved
from the sd shell into the fp shell:

```console
$ uv run cosmo-gpu levels 40Ca psdpf psdpf --parity -1 --hw 1:1 -n 10
```

```text
# dimension 80  blocks 24  matvecs 0
#   k        E (MeV)         Ex      J      T   residual     N_cm
    1    -348.518327     0.0000     3-      0   0.00e+00  -0.0000
    2    -347.597207     0.9211     5-      0   0.00e+00  -0.0000
    3    -346.766413     1.7519     0-      0   0.00e+00  -0.0000
    4    -346.428561     2.0898     4-      0   0.00e+00  -0.0000
```

Measured from the 0⁺ ground state at −352.139471 MeV, the first 3⁻ lies at 3.621 MeV and the
first 0⁻ at 5.373 MeV, the paper's predicted 5.37 MeV.
