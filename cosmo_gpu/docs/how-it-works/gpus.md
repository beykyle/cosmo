# GPUs and memory

This page describes how the Hamiltonian is applied on one or several GPUs, and what limits the
size of a run.

## The GPU kernel

On a GPU, $H\times v$ for a block of vectors is one CUDA kernel. Each group of 32 GPU threads
handles 32 consecutive output amplitudes of one block and sums every contribution to them:

- **Gather only:** each output is computed and written by exactly one thread.
- **No atomics:** threads never add into the same memory location.
- **Deterministic:** the order of the sums is fixed, so reruns give bitwise identical results.

The tables are uploaded once; the Lanczos basis and every vector operation stay on the GPU, and
only small matrices come back to the CPU.

## Several GPUs

Each GPU owns a share of the blocks and the matching share (shard) of every vector. The
operator tables are small and copied to every GPU, except the task list, which each GPU keeps
for its own blocks only. Blocks are dealt to GPUs by their exact cost, so each ring step is
balanced.

A GPU's output needs most of the input vector, so every multiplication passes the vector around
a ring: at each step a GPU applies its tables to the chunk it holds while sending that chunk to
the next GPU and receiving the following one, through NCCL (NVIDIA's GPU-to-GPU communication
library). The transfer overlaps the computation:

```{raw} html
<div class="cg-figure">
```

```{raw} html
:file: ../_static/diagrams/ring.svg
```

```{raw} html
<div class="cg-figure-caption">One multiplication on 4 GPUs. Teal: the kernel, where at step s GPU r works on the chunk owned by GPU r − s. Violet: sending the chunk to GPU r + 1 and receiving the next from r − 1, under every kernel except the last.</div></div>
```

## Memory per GPU

The vectors set the limit: one double-precision vector costs 8 GB per $10^9$ basis states. Per
GPU, an eigenvalue solve holds

$$
\text{peak} = \text{tables} + 8\,\text{B}\times\Big[(n_\mathrm{cv} + 6b)\,w
+ 3b\,w_\mathrm{max}\Big] + \text{about 0.6 GB of CUDA context},
$$

with $w$ the GPU's share of the basis (amplitudes), $w_\mathrm{max}$ the largest share, $b$
the block size: $n_\mathrm{cv}$ Lanczos basis vectors, 6 working blocks and, on several GPUs
only, 3 receive buffers for the ring ($3b\,w_\mathrm{max}$). The solver keeps a margin of 4 GB + 4% of
the device memory free. On one GPU the eigenvectors stay at hand, and after the solve each
level's $\langle T_-T_+\rangle$ (and, with a Lawson term, $\langle O\rangle$) is taken with
that operator's own tables, built while the Hamiltonian's are still resident: the peak is the
larger of the solve's and $\text{H tables} + \text{largest expectation tables} + 8\,\text{B}
\times 3\,n_\mathrm{ev}\,D$. Multi-GPU runs check this after uploading the tables and stop if it
does not fit; `cosmo-gpu plan` evaluates the same formula beforehand (see
{doc}`../user-guide/gpu-runs`).

The prediction is an upper bound: in our tests it lies 1–17% above the measured peak, for
example 119.0 GB predicted (without the context) against 104.7 GB measured for 56Ni on 4 H200.

## Capacity

The largest basis with three vectors on the device (a strength function), using 75% of device
memory:

| GPUs | Device memory | Largest $D$ |
| --- | --- | --- |
| 1× A100 80 GB | 80 GB | $2.5\times10^9$ |
| 1× H200 | 141 GB | $4.4\times10^9$ |
| 8× H200 | 1128 GB | $3.5\times10^{10}$ |

An eigenvalue solve also holds the Lanczos basis, which limits one 8× H200 node to about 1 to
$2\times10^9$ states (56Ni, $1.09\times10^9$ states and 10 levels, already peaks at 104.7 GB per
GPU on 4 H200 with `--block 2 --ncv 36`).

## Host memory

Each GPU's process builds the operator tables on the CPU before uploading its share, at
about 2.7× the table size. The proton–neutron tables are built in full on every rank; the
same-species (pp, nn) tables only for the sub-blocks of the rank's own blocks, so their part
falls about as 1/GPUs where a nucleus has many sub-blocks. The blocks are dealt from the
tables' counted sizes before anything is built (`hamiltonian_counts` counts the same-species
entries without storing them). Tables grow much more slowly than $D$: for 28Si `spsdpf` 1–3ħω⁻
($1.03\times10^9$ states) the build gives 33.5 GB of tables at about 90 GB peak host memory
(maximum resident set). Single-shell spaces such as pf need far less (56Ni: 2.36 GB of tables).
Tables cover only the sub-blocks the basis uses. With no valence nucleons of one species, $H$
is all same-species tables, whose build peaks at about 6× their size: 110Sn in `sn100.snt`
($1.85\times10^6$ states) has 10.3 GB of tables at 62 GB peak host memory on one GPU. On
several GPUs each rank builds and holds its own share (on 8 ranks about 1/8 for mid-shell
Sn). `cosmo-gpu plan` prints the largest rank's build peak in its `host/rank` column.
