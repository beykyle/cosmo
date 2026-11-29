# Tutorial 2: intruder states with FSU

**Goal:** negative-parity states of sd-shell nuclei in the cross-shell `spsdpf` space with the
FSU interaction {cite:p}`fsu2019,fsu2020`. Such states (intruder states) lie at low energy but
need a nucleon lifted into the next major shell, so the sd shell alone cannot describe them.
Examples: 33Al and 20Ne.

## The space and the Hamiltonian

`spsdpf` is the full 0s, 0p, 1s0d and 0f1p space with no core, and `fsu9` is CoSMo's FSU
Hamiltonian in it. FSU is fitted for 0ħω and 1ħω configurations, so every run takes an
Nħω window (`--hw`: oscillator quanta above the lowest configuration) and a parity (see
{doc}`../user-guide/cross-shell`):

- 0ħω: the lowest configuration, positive parity for these nuclei;
- 1ħω: one quantum above it, negative parity (a nucleon moved from 0p to sd, or from sd to fp).

`fsu9` already includes a Lawson term; do not add `--lawson`. The `N_cm` column flags spurious
states (excitations of the center of mass): physical states have $N_\mathrm{cm} \approx 0$.

## 33Al: both parities

```console
$ uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity 1  --hw 0:0 -n 10    # D = 119
$ uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10    # D = 23,842
```

```text
# 33Al spsdpf fsu9  2M=1 parity=+
# truncation hw=0:0
# dimension 119  blocks 14  matvecs 0
#   k        E (MeV)         Ex      J   residual     N_cm
    1    -303.078627     0.0000   5/2+   0.00e+00   0.0000
    2    -299.350467     3.7282   1/2+   0.00e+00   0.0000
    3    -298.547831     4.5308   3/2+   0.00e+00   0.0000
    4    -298.057791     5.0208   7/2+   0.00e+00   0.0000
    5    -297.514600     5.5640   5/2+   0.00e+00   0.0000
    6    -296.745522     6.3331   3/2+   0.00e+00   0.0000
...
# 33Al spsdpf fsu9  2M=1 parity=-
# truncation hw=1:1
# dimension 23842  blocks 1220  matvecs 1260
#   k        E (MeV)         Ex      J   residual     N_cm
    1    -301.131922     0.0000   1/2-   0.00e+00   0.0000
    2    -299.927764     1.2042   7/2-   3.29e-12   0.0000
    3    -299.874292     1.2576   5/2-   1.22e-11   0.0000
    4    -299.817116     1.3148   3/2-   1.00e-10   0.0000
    5    -299.723777     1.4081   1/2-   2.70e-10   0.0000
    6    -299.668970     1.4630   9/2-   4.52e-10   0.0000
...
```

(Timing lines left out. The 119-state space is diagonalized directly, so no matvecs are counted.)
Both runs share one energy scale, while `Ex` is relative to each run's lowest state. So the
lowest negative-parity state, 1/2⁻, lies $-301.131922 + 303.078627 = 1.947$ MeV above the 5/2⁺
ground state.

## 20Ne at 1ħω

```console
$ uv run cosmo-gpu levels 20Ne spsdpf fsu9 --parity 1  --hw 0:0 -n 1     # D = 640
$ uv run cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1 -n 10    # D = 26,600
```

```text
# 20Ne spsdpf fsu9  2M=0 parity=+
# truncation hw=0:0
# dimension 640  blocks 162  matvecs 0
#   k        E (MeV)         Ex      J   residual     N_cm
    1    -185.134299     0.0000     0+   0.00e+00   0.0000
# 20Ne spsdpf fsu9  2M=0 parity=-
# truncation hw=1:1
# dimension 26600  blocks 1984  matvecs 588
#   k        E (MeV)         Ex      J   residual     N_cm
    1    -179.396476     0.0000     2-   4.11e-14   0.0000
    2    -179.059259     0.3372     3-   1.43e-13   0.0000
    3    -178.152098     1.2444     1-   1.22e-11   0.0001
    4    -177.589390     1.8071     4-   2.61e-10   0.0000
    5    -177.216355     2.1801     1-   2.16e-09   0.0000
    6    -176.878840     2.5176     3-   1.14e-08   0.0001
...
```

The lowest negative-parity states of 20Ne are the 2⁻ at 5.738 MeV, the 3⁻ at 6.075 MeV and the
1⁻ at 6.982 MeV above the 0⁺ ground state.

## Larger windows

1–3ħω spaces are much larger (20Ne $7.0\times10^6$ states, 28Si $1.03\times10^9$) and need GPUs
(see {doc}`../user-guide/gpu-runs`). FSU is not fitted for them.
