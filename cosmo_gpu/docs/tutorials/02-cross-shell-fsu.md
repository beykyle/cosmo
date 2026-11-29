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

The two runs share one energy scale, so the merged spectrum is read off directly. CoSMo
references (`tests/data/cosmo_fsu9_reference.json`, which this code matches to
$6\times10^{-7}$ MeV with `--cosmo-float32`):

| 33Al 0ħω⁺ | E (MeV) | | 33Al 1ħω⁻ | E (MeV) |
| --- | --- | --- | --- | --- |
| 5/2⁺ | −303.078628 | | 1/2⁻ | −301.131923 |
| 1/2⁺ | −299.350469 | | 7/2⁻ | −299.927765 |
| 3/2⁺ | −298.547834 | | 5/2⁻ | −299.874293 |
| 7/2⁺ | −298.057793 | | 3/2⁻ | −299.817118 |
| 5/2⁺ | −297.514603 | | 1/2⁻ | −299.723778 |
| 3/2⁺ | −296.745524 | | 9/2⁻ | −299.668971 |

The lowest negative-parity state, 1/2⁻, lies 1.947 MeV above the 5/2⁺ ground state.

:::{admonition} TODO: output and comparison with experiment pending
:class: warning

Paste the full outputs (with the `N_cm` column) and compare the merged spectrum with the
measured levels of 33Al and with the FSU publications (values and citations to be added).
:::

## 20Ne at 1ħω

```console
$ uv run cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1 -n 10    # D = 26,600
```

| 20Ne 1ħω⁻, CoSMo | E (MeV) |
| --- | --- |
| 2⁻ | −179.396476 |
| 3⁻ | −179.059260 |
| 1⁻ | −178.152099 |
| 4⁻ | −177.589391 |
| 1⁻ | −177.216355 |
| 3⁻ | −176.878841 |

For the positive-parity ground state, run `--parity 1 --hw 0:0`; the 1ħω excitation energies
are then $E(1\hbar\omega) - E_\mathrm{gs}(0\hbar\omega)$.

:::{admonition} TODO: output pending
:class: warning

Paste the outputs of both parities and the resulting negative-parity excitation energies.
:::

## Cross-checks with KSHELL

KSHELL reads `.snt` files, and `tests/data/kshell/make_snt.py` converts FSU9 to one file per
mass number. The conversion keeps `spsdpfcm.int`, so these files already contain
$10\,O$; a `.snt` file carries no marker for that, so cosmo_gpu does not refuse `--lawson`
with it, and the term would come on top (exactly as KSHELL's `beta_cm` would):

```console
$ uv run cosmo-gpu levels 20Ne --snt tests/data/kshell/snt/fsu9_A20.snt --parity -1 --hw 1:1 -n 10
```

On the same `.snt` input this matches KSHELL to $10^{-8}$ MeV (`tests/test_kshell.py`, which
also runs the case with `beta_cm = 10` on both sides and compares the per-level
$\langle O\rangle$ to KSHELL's printed digits).

## Larger windows

1–3ħω spaces are much larger (20Ne $7.0\times10^6$, 24Mg $2.1\times10^8$, 28Si
$1.03\times10^9$) and need GPUs (see {doc}`05-multi-gpu`). FSU is not fitted for them: treat
them as solver tests, not physics.
