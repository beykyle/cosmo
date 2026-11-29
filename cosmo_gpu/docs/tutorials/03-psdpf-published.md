# Tutorial 3: reproducing published PSDPF results

**Goal:** reproduce results of the PSDPF paper {cite:p}`psdpf`, which fitted an interaction in
the $p$-$sd$-$pf$ space (4He core) to describe 1ħω intruder states of sd-shell nuclei: the
binding energies and the gaps between the 0ħω ground states and the lowest 1ħω states of the
doubly magic 16O and 40Ca, and the negative-parity states of 40Ca, among them the $0^-$ state
at 5.37 MeV quoted in the paper.

This tutorial is a skeleton: the commands are final, the results are pending.

## The space and the Hamiltonian

`psdpf psdpf` is CoSMo's catalogue entry for this interaction: the 0p, 1s0d and 0f1p orbits
above a 4He core, with the PSDPF matrix elements and the Strasbourg center-of-mass operator
`com.int` scaled by 10, i.e. a built-in Lawson term with $\beta_\mathrm{cm} = 10$ MeV. Do not
add `--lawson`; the `N_cm` column is printed (see {doc}`../user-guide/lawson`). The 4He core is
folded into $O$ exactly as in `com.int` (see {doc}`../physics/center-of-mass`).

## 16O

```console
$ uv run cosmo-gpu levels 16O psdpf psdpf --parity 1  --hw 0:0 -n 1     # closed p shell
$ uv run cosmo-gpu levels 16O psdpf psdpf --parity -1 --hw 1:1 -n 10    # 1p-1h, p to sd
```

At 0ħω the p shell is full and sd and fp are empty: one state. At 1ħω one nucleon is lifted from
0p to 1s0d, giving the negative-parity particle-hole states.

:::{admonition} TODO: results pending
:class: warning

- Paste both outputs (energies, $J^\pi$, `N_cm`).
- The gap: lowest 1ħω⁻ state minus the 0ħω ground state, against the paper's value (to be
  added from {cite:t}`psdpf`).
- The binding energy: the printed energies are relative to the 4He core and contain no Coulomb
  energy; state the core energy and Coulomb convention of the paper before comparing (to be
  added).
:::

## 40Ca

```console
$ uv run cosmo-gpu levels 40Ca psdpf psdpf --parity 1  --hw 0:0 -n 1    # closed sd shell
$ uv run cosmo-gpu levels 40Ca psdpf psdpf --parity -1 --hw 1:1 -n 20   # 1p-1h, sd to fp
```

With 36 valence nucleons the p and sd shells are full at 0ħω. At 1ħω a nucleon can only be
lifted from 1s0d to 0f1p (the sd shell has no room for a p-shell nucleon), so the 1ħω⁻ space is
small. Look for the $0^-$ level among the lowest negative-parity states; the paper quotes it at
5.37 MeV.

:::{admonition} TODO: results pending
:class: warning

- Paste both outputs.
- Table: computed $E_x$ of the lowest $3^-$, $5^-$, $4^-$, $2^-$ and $0^-$ states against the
  paper and against experiment (values to be added).
- Binding energy and gap as for 16O.
:::

## Cross-check with KSHELL

The repository's converted `psdpf_A*.snt` files leave `com.int` out, so the Lawson term is added
with `--lawson 10`; KSHELL then adds the same operator with `beta_cm = 10` and the 4He core
folded in. For 17O and 20Ne at 1ħω⁻ the two codes agree to $10^{-8}$ MeV
(`tests/test_kshell.py`):

```console
$ uv run cosmo-gpu levels 20Ne --snt tests/data/kshell/snt/psdpf_A20.snt \
    --parity -1 --hw 1:1 --lawson 10 -n 10
```

For 16O and 40Ca, make the per-A files with `tests/data/kshell/make_snt.py` (add the mass
numbers to its `TARGETS`).
