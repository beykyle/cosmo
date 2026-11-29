# GPUs and memory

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
the device memory free. Multi-GPU runs check this after uploading the tables and stop if it
does not fit; `cosmo-gpu plan` evaluates the same formula beforehand (see
{doc}`../user-guide/gpu-runs`).

Predicted (excluding the CUDA context) against measured peak per GPU, GB:

| Case | GPUs | Predicted | Measured |
| --- | --- | --- | --- |
| 24Mg spsdpf 1ħω⁻ | 1 A100 | 0.79 | 0.75 |
| 28Si spsdpf 1ħω⁻ | 1 A100 | 2.88 | 2.86 |
| 24Mg spsdpf 1ħω⁻ | 4 A100 | 0.26 | 0.25 |
| 28Si spsdpf 1ħω⁻ | 4 A100 | 0.91 | 0.83 |
| 52Fe KB3G | 4 A100 | 21.5 | 18.4 |
| 56Ni GXPF1A, block 2, ncv 36 | 4 H200 | 119.0 | 104.7 |

The prediction is an upper bound.

## Capacity

The largest basis with three vectors on the device (a strength function), using 75% of device
memory:

| GPUs | Device memory | Largest $D$ |
| --- | --- | --- |
| 1× A100 80 GB | 80 GB | $2.5\times10^9$ |
| 1× H200 | 141 GB | $4.4\times10^9$ |
| 8× H200 | 1128 GB | $3.5\times10^{10}$ |

An eigenvalue solve also holds the Lanczos basis, which limits one 8× H200 node to about 1 to
$2\times10^9$ states (56Ni, $1.09\times10^9$ states and 10 levels, peaks at 98 GB per GPU on
8 H200).

## Host memory

Each GPU's process builds the full operator tables on the CPU before keeping its share, at
about 2.7× the table size. Tables grow much more slowly than $D$: for 28Si `spsdpf` 1–3ħω⁻
($1.03\times10^9$ states) the build gives 33.5 GB of tables at about 90 GB peak host memory
(maximum resident set). Single-shell spaces such as pf need far less (56Ni: 2.36 GB of tables).
