# cosmo_gpu

cosmo_gpu computes nuclear shell-model spectra and transitions. It works in the M-scheme, a
basis of Slater determinants with fixed total angular-momentum projection $M$. Instead of
storing the Hamiltonian, it applies it on the fly from small tables, which lets it reach
billions of basis states on a CPU or on one or many NVIDIA GPUs.

It reads its input in three forms:

- the interaction catalogue of [CoSMo](https://github.com/alvolya/cosmo) {cite:p}`cosmo`
  (named spaces and Hamiltonians such as `sd usdb`, `spsdpf fsu9`, `psdpf psdpf`, `fp gx1a`);
- CoSMo system XML files (nucleus, space, Hamiltonian and truncation of a CoSMo job);
- KSHELL interaction files (`.snt`) {cite:p}`kshell`.

Its results are validated against CoSMo and KSHELL; for the tested cases, energies agree with
KSHELL to $10^{-8}$ MeV (see {doc}`validation`).

:::{admonition} Highlights
:class: tip

- **8–14× faster on one H200 than KSHELL on a full 192-core node.**
- **13–17× faster on 4 H200 than a KSHELL node** at $10^8$ states.
- **$10^9$ states** (56Ni with GXPF1A) solved in 18 minutes on 4 H200.
- **248× faster than CoSMo** end to end on one H200 for 24Mg in a cross-shell space, with
  3.4× less memory.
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
how-it-works/interactions
how-it-works/gpus
```

```{toctree}
:caption: Reference
:maxdepth: 2

validation
performance
development
references
api/cosmo_gpu/index
```
