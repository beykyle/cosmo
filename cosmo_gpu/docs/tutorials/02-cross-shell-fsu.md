# Tutorial 2: intruder states with FSU

Some low-lying states of sd-shell nuclei have negative parity, which the sd shell alone cannot
produce: they need a nucleon lifted across a shell gap, from the p shell into sd or from sd into
the fp shell. These are called intruder states. In this tutorial you compute them for 33Al and
20Ne in the cross-shell `spsdpf` space with the FSU interaction {cite:p}`fsu2019,fsu2020`.

## The space and the Hamiltonian

`spsdpf` contains the full 0s, 0p, 1s0d and 0f1p shells with no core, which is far too large to
use whole. FSU is fitted for the lowest configurations (0ħω) and for those with one extra
oscillator quantum (1ħω), so each run selects one of these windows with `--hw` and the matching
parity with `--parity`. For sd-shell nuclei, 0ħω states have positive parity and 1ħω states
negative parity. See {doc}`../user-guide/cross-shell` for both options.

`fsu9` already includes a Lawson term, which pushes spurious center-of-mass states out of the
low spectrum, so do not add `--lawson`. The extra `N_cm` column in the output flags such states:
physical states have $N_\mathrm{cm} \approx 0$.

## 33Al

Run each parity separately:

```console
$ uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity 1  --hw 0:0 -n 10
$ uv run cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10
```

```text
# 33Al spsdpf fsu9  2M=1 parity=+
# dimension 119  blocks 14  matvecs 0
#   k        E (MeV)         Ex      J      T   residual     N_cm
    1    -303.078627     0.0000   5/2+    7/2   0.00e+00   0.0000
    2    -299.350467     3.7282   1/2+    7/2   0.00e+00   0.0000
    3    -298.547831     4.5308   3/2+    7/2   0.00e+00   0.0000

# 33Al spsdpf fsu9  2M=1 parity=-
# dimension 23842  blocks 1220  matvecs 1260
#   k        E (MeV)         Ex      J      T   residual     N_cm
    1    -301.131922     0.0000   1/2-    7/2   0.00e+00   0.0000
    2    -299.927764     1.2042   7/2-    7/2   3.29e-12   0.0000
    3    -299.874292     1.2576   5/2-    7/2   1.22e-11   0.0000
```

The two runs share one energy scale, while `Ex` is measured from each run's own lowest state.
The lowest negative-parity state, a 1/2⁻, therefore lies 1.947 MeV above the 5/2⁺ ground state.

## 20Ne

The same procedure for 20Ne:

```console
$ uv run cosmo-gpu levels 20Ne spsdpf fsu9 --parity 1  --hw 0:0 -n 1
$ uv run cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1 -n 10
```

```text
# 20Ne spsdpf fsu9  2M=0 parity=+
# dimension 640  blocks 162  matvecs 0
#   k        E (MeV)         Ex      J      T   residual     N_cm
    1    -185.134299     0.0000     0+      0   0.00e+00   0.0000

# 20Ne spsdpf fsu9  2M=0 parity=-
# dimension 26600  blocks 1984  matvecs 588
#   k        E (MeV)         Ex      J      T   residual     N_cm
    1    -179.396476     0.0000     2-      0   4.11e-14   0.0000
    2    -179.059259     0.3372     3-      0   1.43e-13   0.0000
    3    -178.152098     1.2444     1-      0   1.22e-11   0.0001
```

Measured from the 0⁺ ground state, the lowest negative-parity states of 20Ne are a 2⁻ at
5.74 MeV, a 3⁻ at 6.08 MeV and a 1⁻ at 6.98 MeV.

Larger windows such as 1–3ħω grow quickly (to $10^9$ states for 28Si) and need GPUs; see
{doc}`../user-guide/gpu-runs`.
