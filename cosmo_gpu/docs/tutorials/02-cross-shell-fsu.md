# Tutorial 2: 1ħω intruder states with FSU

**Goal:** negative-parity (1ħω) states of sd-shell nuclei in the cross-shell `spsdpf` space with
the FSU interaction {cite:p}`fsu2019,fsu2020`, with spurious center-of-mass states controlled
by the Lawson term. Examples: 33Al (positive-parity 0ħω ground state and 1ħω intruders) and
20Ne at 1ħω.

## The space and the Hamiltonian

`spsdpf` is the full 0s, 0p, 1s0d and 0f1p space with no core, and `fsu9` is CoSMo's FSU
Hamiltonian in it. FSU is fitted for 0ħω and 1ħω configurations, so every run takes an Nħω
window and a parity (see {doc}`../user-guide/truncations`):

- 0ħω: the lowest configuration, positive parity for these nuclei;
- 1ħω: one oscillator quantum above it, negative parity (one nucleon from 0p to sd, or from sd
  to fp).

The catalogue's `fsu9` already carries the Lawson term: `spsdpfcm.int` scaled by 10, that is
$\beta_\mathrm{cm} = 10$ MeV in KSHELL's units. So **do not add `--lawson`** (it is refused);
the energies are printed with the term included, as CoSMo prints them, and an `N_cm` column
reports $\langle N_\mathrm{cm}\rangle$ per level (see {doc}`../user-guide/lawson`). A 1ħω window
above a closed configuration is a complete Nħω space for the center of mass, so the spurious
states are pushed up by about $10A$ MeV and the low-lying levels have $N_\mathrm{cm}\approx0$.

## 33Al: both parities

```console
$ uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity 1  --hw 0:0 -n 10    # D = 119
$ uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10    # D = 23,842
```

The two runs share one energy scale, so the merged spectrum is read off directly:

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

(The timing lines are left out; at 119 states the 0ħω space is diagonalized densely, so no
matvecs are counted.) The lowest negative-parity state, 1/2⁻, lies 1.947 MeV above the 5/2⁺
ground state; `Ex` in each run is relative to that run's lowest state. $N_\mathrm{cm}$ is zero
to the printed digits: no low-lying state is spurious.

CoSMo's `DEXHVJTcsb` gives the same levels to within $10^{-6}$ MeV
(`tests/data/cosmo_fsu9_reference.json`: −303.078628 and −301.131923 MeV for the two lowest);
with `--cosmo-float32` this code matches it to $6\times10^{-7}$ MeV (`tests/test_cosmo_fsu9.py`).

:::{admonition} TODO: comparison with experiment
:class: warning

Compare the merged 33Al spectrum with the measured levels and with the FSU publications (values
and citations to be added).
:::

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

The 1ħω excitation energies are $E(1\hbar\omega) - E_\mathrm{gs}(0\hbar\omega)$: the lowest
negative-parity states are the 2⁻ at 5.738 MeV, the 3⁻ at 6.075 MeV and the 1⁻ at 6.982 MeV.
CoSMo's energies for the same runs (`tests/data/cosmo_fsu9_reference.json`) agree to within
$10^{-6}$ MeV.

## Cross-checks with KSHELL

KSHELL reads `.snt` files, and `tests/data/kshell/make_snt.py` converts FSU9 to one file per
mass number. The conversion keeps `spsdpfcm.int`, so these files already contain
$10\,O$; a `.snt` file carries no marker for that, so cosmo_gpu does not refuse `--lawson`
with it, and the term would come on top (exactly as KSHELL's `beta_cm` would):

```console
$ uv run cosmo-gpu levels 20Ne --snt tests/data/kshell/snt/fsu9_A20.snt --parity -1 --hw 1:1 -n 10
```

On the same `.snt` input this matches KSHELL to $10^{-8}$ MeV (`tests/test_kshell.py`). The
tests also run this case with `beta_cm = 10` added on both sides (case `20Ne_1hw-_cm20`: the
file's $10\,O$ plus $10\,O$) and compare the per-level $\langle O\rangle$ to KSHELL's printed
digits. For 0–2ħω, where a clean Lawson comparison needs exactly one term, FSU9 is converted
without `spsdpfcm.int` (`fsu9nocm_A12.snt`, `fsu9nocm_A16.snt`) and the term is added on both
sides; 12C and 16O 0–2ħω⁺ then agree to $10^{-8}$ MeV (see {doc}`../validation`).

## Larger windows

1–3ħω spaces are much larger (20Ne $7.0\times10^6$, 24Mg $2.1\times10^8$, 28Si
$1.03\times10^9$) and need GPUs (see {doc}`05-multi-gpu`). FSU is not fitted for them: treat
them as solver tests, not physics.
