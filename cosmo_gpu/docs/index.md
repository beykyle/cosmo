# cosmo_gpu

cosmo_gpu computes nuclear shell-model spectra and transitions. It works in the M-scheme (a
basis of Slater determinants with fixed total angular-momentum projection $M$). It applies the
Hamiltonian on the fly from small tables instead of storing it, on a CPU or on one or many
NVIDIA GPUs.

It reads:

- the interaction catalogue of [CoSMo](https://github.com/alvolya/cosmo) {cite:p}`cosmo`
  (named spaces and Hamiltonians such as `sd usdb`, `spsdpf fsu9`, `psdpf psdpf`, `fp gx1a`);
- CoSMo system XML files (nucleus, space, Hamiltonian and truncation of a CoSMo job);
- KSHELL interaction files (`.snt`) {cite:p}`kshell`.

It is validated against CoSMo and KSHELL: energies agree with KSHELL to $10^{-8}$ MeV for the
tested cases (see {doc}`validation`).

:::{admonition} Highlights
:class: tip

- **8–14× faster on one H200 than KSHELL on a full 192-core node**, both codes on the same
  stopping rule.
- **13–17× faster on 4 H200 than a KSHELL node** at $10^8$ states.
- **$10^9$ states** (56Ni, GXPF1A) in 11 minutes on 8 H200.
- Against CoSMo: one multiplication by $H$ is 45× faster, and the tables are built about
  1,000× faster than CoSMo builds and stores $H$.
:::

Details are on {doc}`performance`.

```{toctree}
:caption: Getting started
:maxdepth: 1

installation
getting-started
tutorials/01-sd-usdb
tutorials/02-cross-shell-fsu
tutorials/03-psdpf-published
```

```{toctree}
:caption: User guide
:maxdepth: 2

user-guide/cli
user-guide/inputs
user-guide/cross-shell
user-guide/gpu-runs
tutorials/04-mg-transfer
tutorials/05-multi-gpu
```

```{toctree}
:caption: How it works
:maxdepth: 2

how-it-works/method
how-it-works/observables
how-it-works/gpus
```

```{toctree}
:caption: Reference
:maxdepth: 2

validation
performance
tools
development
development/references
references
api/cosmo_gpu/index
```
