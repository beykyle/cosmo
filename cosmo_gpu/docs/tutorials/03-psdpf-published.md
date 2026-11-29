# Tutorial 3: reproducing published PSDPF results

**Goal:** reproduce results of the PSDPF paper {cite:p}`psdpf`, which fitted an interaction in
the $p$-$sd$-$pf$ space (4He core) to describe 1ħω intruder states of sd-shell nuclei: the
binding energies and the gaps between the 0ħω ground states and the lowest 1ħω states of the
doubly magic 16O and 40Ca, and the negative-parity states of 40Ca, among them the $0^-$ state
at 5.37 MeV quoted in the paper.

Every number below is checked by `tests/test_published.py` (CPU, about 30 s).

## The space and the Hamiltonian

`psdpf psdpf` is CoSMo's catalogue entry for this interaction: the 0p, 1s0d and 0f1p orbits
above a 4He core, with the PSDPF matrix elements and the Strasbourg center-of-mass operator
`com.int` scaled by 10, i.e. a built-in Lawson term with $\beta_\mathrm{cm} = 10$ MeV. Do not
add `--lawson`; the `N_cm` column is printed (see {doc}`../user-guide/lawson`). The 4He core is
folded into $O$ exactly as in `com.int` (see {doc}`../physics/center-of-mass`). The Lawson term
does not move any state below: their $N_\mathrm{cm}$ is zero.

## Binding energies and shell gaps

The paper (section 5) gives the binding energies of 15,16,17O and 39,40,41Ca and from them the
gaps $G = 2\,BE(A) - BE(A+1) - BE(A-1)$ at the two doubly magic nuclei. Its binding energies are
simply $BE = -E$: no core energy and no Coulomb term are added. Each is a 0ħω ground state:

```console
$ uv run cosmo-gpu levels 16O psdpf psdpf --parity 1 --hw 0:0 -n 1
#   k        E (MeV)         Ex      J   residual     N_cm
    1    -118.703142     0.0000     0+   0.00e+00   0.0000
```

(15O and 41Ca need `--parity -1`: a hole in 0p1/2, a particle in 0f7/2.)

| Nucleus | $J^\pi$ | $-E$ (MeV) | Published BE (MeV) |
| --- | --- | --- | --- |
| 15O | 1/2⁻ | 104.297 | 104.3 |
| 16O | 0⁺ | 118.703 | 118.7 |
| 17O | 5/2⁺ | 121.840 | 121.84 |
| 39Ca | 3/2⁺ | 338.849 | 338.85 |
| 40Ca | 0⁺ | 352.139 | 352.14 |
| 41Ca | 7/2⁻ | 358.194 | 358.19 |

Every value agrees to the printed digits. The gaps:

| Gap | From the full-precision energies | From the rounded BEs | Published |
| --- | --- | --- | --- |
| 0p1/2–0d5/2 at 16O | 11.270 MeV | 11.26 MeV | 11.26 MeV |
| 0d3/2–0f7/2 at 40Ca | 7.236 MeV | 7.24 MeV | 7.24 MeV |

The paper evidently took its 16O gap from the rounded binding energies (2 × 118.7 − 121.84 −
104.3 = 11.26); at full precision it is 11.27 MeV.

## The negative-parity states of 40Ca

At 1ħω a nucleon is lifted from 1s0d to 0f1p (the p shell cannot be emptied into a full sd shell
at 1ħω): 80 states at $M = 0$.

```console
$ uv run cosmo-gpu levels 40Ca psdpf psdpf --parity -1 --hw 1:1 -n 10
# truncation hw=1:1
# dimension 80  blocks 24  matvecs 0
#   k        E (MeV)         Ex      J   residual     N_cm
    1    -348.518327     0.0000     3-   0.00e+00  -0.0000
    2    -347.597207     0.9211     5-   0.00e+00  -0.0000
    3    -346.766413     1.7519     0-   0.00e+00  -0.0000
    4    -346.428561     2.0898     4-   0.00e+00  -0.0000
    5    -346.232675     2.2857     1-   0.00e+00   0.0000
    6    -346.091676     2.4267     2-   0.00e+00  -0.0000
...
```

`Ex` here is relative to the lowest state of this run. Against the 0⁺ ground state ($E =
-352.139471$ MeV) the first $3^-$ lies at 3.621 MeV and the first $0^-$ at **5.373 MeV**, the
paper's predicted 5.37 MeV. Each parity is its own run, so excitation energies across
parities are differences of the printed absolute energies.

## Cross-check with KSHELL

The repository's converted `psdpf_A*.snt` files leave `com.int` out, so the Lawson term is added
with `--lawson 10`; KSHELL then adds the same operator with `beta_cm = 10` and the 4He core
folded in. For 17O and 20Ne at 1ħω⁻ the two codes agree to $10^{-8}$ MeV
(`tests/test_kshell.py`):

```console
$ uv run cosmo-gpu levels 20Ne --snt tests/data/kshell/snt/psdpf_A20.snt \
    --parity -1 --hw 1:1 --lawson 10 -n 10
```

At 2ħω the KSHELL comparison runs in spsdpf with FSU, for 12C and 16O 0–2ħω⁺ (energies to
$10^{-8}$ MeV and $\langle H_\mathrm{cm}\rangle$ per state; see {doc}`../validation`).
