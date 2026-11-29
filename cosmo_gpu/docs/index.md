# cosmo_gpu

**cosmo_gpu** is an M-scheme nuclear shell-model (configuration-interaction) code that never
stores the Hamiltonian. It keeps small proton and neutron tables and recomputes the action of
$H$ on every multiply, on the CPU (Numba) or on one or many NVIDIA GPUs (CuPy and one CUDA C
kernel, NCCL between GPUs). It is written in Python and lives inside a fork of
[CoSMo](https://github.com/alvolya/cosmo) {cite:p}`cosmo`, whose inputs it reads directly:

- CoSMo's **interaction catalogue** (`int.xml`: valence spaces and named Hamiltonians such as
  `sd usdb`, `spsdpf fsu9`, `psdpf psdpf`, `fp kb3g`, `fp gx1a`);
- CoSMo **system XML** files (the nucleus, space, Hamiltonian and truncations of a CoSMo job);
- KSHELL **`.snt`** proton-neutron interaction files {cite:p}`kshell`.

CoSMo and KSHELL are its numerical oracles: energies agree with KSHELL to $10^{-8}$ MeV on the
same `.snt` input and with CoSMo to its printed precision (see {doc}`validation`).

:::{admonition} Highlights
:class: tip

- **One GPU against CoSMo on 16 cores: about 250× end to end** for 24Mg spsdpf 1ħω⁻, 10 states
  (3.4 s on one H200 against 857 s). CoSMo stops on its own Davidson rule, so the
  rule-independent numbers are the firm ones: one multiply is 45× faster (28Si 1ħω⁻), and
  building the tables takes seconds where CoSMo's stored H takes 50 minutes.
- **8–14× faster on one H200 than KSHELL on a whole 192-core node** (26–56× against 16 cores),
  with both codes on KSHELL's stopping rule and solver sizes.
- **13–17× faster on 4 H200 than KSHELL on a 192-core node** at $10^8$ states (24Mg spsdpf
  1–3ħω⁻, 52Fe, 54Fe in the pf shell).
- **$10^9$ states in 11 minutes:** 56Ni in the full pf shell (GXPF1A, $D = 1.09\times10^9$),
  10 states on one 8× H200 node.
- **Every state, with spectroscopic factors:** all 85,665 states of 23, 24 and 25Mg (sd) in
  2.1 h on one CPU node, both sum rules closed to $10^{-11}$.
- **One-nucleon strength without converging every final state:** J-resolved Lanczos strength
  functions from $a^\dagger|i\rangle$ and $a|i\rangle$; the sum rules close however many final
  states converge.
:::

Details and settings for every number are on the {doc}`performance` page.
What comes next (CoSMo feature parity, then jj spaces and multi-GPU `transfer`) is on the
{ref}`roadmap <roadmap>`.

```{toctree}
:caption: Getting started
:maxdepth: 2

getting-started
```

```{toctree}
:caption: User guide
:maxdepth: 2

user-guide/cli
user-guide/inputs
user-guide/truncations
user-guide/lawson
user-guide/gpu-runs
user-guide/plan
tools
```

```{toctree}
:caption: Physics and algorithms
:maxdepth: 2

physics/mscheme
physics/operator-tables
physics/lanczos
physics/strength
physics/center-of-mass
```

```{toctree}
:caption: GPU implementation
:maxdepth: 2

gpu/kernel
gpu/memory
gpu/multigpu
gpu/dense
```

```{toctree}
:caption: Tutorials
:maxdepth: 1

tutorials/01-sd-usdb
tutorials/02-cross-shell-fsu
tutorials/03-psdpf-published
tutorials/04-mg-transfer
tutorials/05-multi-gpu
```

```{toctree}
:caption: Reference
:maxdepth: 2

validation
performance
references
development
development/references
api/cosmo_gpu/index
```
