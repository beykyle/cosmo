# Several GPUs

A multi-GPU run is one process per GPU inside an `srun` step (see
{doc}`../user-guide/gpu-runs`). The ranks talk through NCCL (via CuPy), bootstrapped by a file
in the submission directory, so no MPI library is needed and the same code runs over NVLink
within a node and InfiniBand across nodes.

## Who owns what

- Each rank owns a range of destination blocks and the matching **shard** of every vector, of
  shape $(n_\mathrm{vec}, D_r)$. It stores only its share of $x$, $y$ and the Lanczos basis.
- Its operator keeps the **task list of its own blocks only**, split by source owner once at
  setup; the jump, coupling and same-species tables are small and replicated.
- The Lanczos solver is the same code as on one GPU, on shards: dot products are reduced over
  NCCL, and random start vectors are drawn so that they are the same vector for any number of
  ranks.

## Which terms leave a rank

| Term | Proton sub-block | Neutron sub-block | Source local? |
| --- | --- | --- | --- |
| Diagonal and single-particle energies | same | same | yes |
| nn two-body | same | changes | yes |
| pp two-body | changes | same | often not |
| pn | changes | changes | often not |

Counted from the task lists (`tools/remote_fraction.py`), the remote fraction is close to its
worst case: about $(n-1)/n$ of $x$ for every rank. So every multiply passes the whole vector
around.

## The ring

At each of the $n$ steps a rank applies its tables to the chunk of $x$ it holds and,
on a separate high-priority stream, sends that chunk to rank $r+1$ and receives the next from
rank $r-1$. The transfer of the next chunk overlaps the kernel on the current one. After $n$
steps every rank has seen all of $x$ once while holding one received chunk at a time; the first
kernel call overwrites its output shard and the rest accumulate (the `accumulate` flag of the
{doc}`kernel interface <kernel>`).

```{raw} html
<div class="cg-figure">
```

```{raw} html
:file: ../_static/diagrams/ring.svg
```

```{raw} html
<div class="cg-figure-caption">One multiply on 4 GPUs. Teal: the kernel on the compute stream, where at step s rank r works on the chunk owned by rank r − s. Violet: sending the held chunk to GPU r + 1 and receiving the next from r − 1 on the exchange stream, under every kernel except the last.</div></div>
```

- With three receive buffers a rank can run one step ahead of a slower neighbour; a receive
  waits only for the kernel that last read its buffer.
- The ring order is fixed and every rank accumulates into its own shard in a fixed order, so
  reruns on the same layout are bitwise identical.
- Within one node the exchange alone takes 3 to 85 ms per multiply and hides behind kernels of
  0.1 to 5 s.

What made the exchange disappear behind the kernel, on 22Na spsdpf 1–3ħω⁻
($D = 4.8\times10^7$, H200, 4-vector matvec; one GPU 650 ms):

| Change | 2 GPUs | 4 GPUs (one node) | 8 GPUs (two nodes) |
| --- | --- | --- | --- |
| Ring with every task scanned per chunk | | 229 ms | |
| Task list split by source chunk | 314 ms (2.07×) | 207 ms (3.14×) | 146 ms |
| Third receive buffer | | 192 ms (3.38×) | |
| Exchange on a high-priority stream | | 180 ms (3.61×) | 109 ms (5.97×) |

Without the split by source chunk, $n$ calls per multiply scanned the full task list $n$ times,
and 2 GPUs ran at half the single-GPU rate per GPU. Without the high-priority stream, NCCL's
kernels were starved by the matvec kernel.

## Cost-dealt block layouts

Blocks differ enormously in cost, so ranks get blocks by **cost**, not by count. The cost of a
task is its exact number of multiply-adds: a pn task costs
$\mathrm{nnz}(\text{proton jumps})\times\mathrm{nnz}(\text{neutron jumps})$, a pp task
$\mathrm{nnz}\times d_n$, an nn task $\mathrm{nnz}\times d_p$.

The first layout gave each rank a contiguous range of blocks of equal total cost. On 8 GPUs the
matvec then took 23 to 30% longer than its kernels: each ring step waits for the slowest rank,
and equal totals do not mean equal cost per source chunk. The current layout **deals blocks to
ranks by their cost per source chunk** and then renumbers them rank by rank, so each rank's
blocks stay contiguous. The permutation is carried by eigenvector output (`layout.npz`), start
vectors and checkpoints, and a random start is the same vector for any rank count. A model of
the per-step imbalance from the real tables drops from 1.39 to 1.01 (52Fe) and from 1.34 to
1.10 (22Na) on 8 ranks; measured on 4× A100, the 52Fe matvec went from 844 to 729 ms (1.16×),
22Na unchanged.

:::{admonition} TODO: 8× H200 timing of the dealt layout
:class: warning

The 8× H200 measurement of the cost-dealt layout is queued; the scaling table below was taken
with the contiguous layout.
:::

## Scaling

One node of H200s, matvec on a block of 4 vectors (`tools/stage5_bench_h200.json`, contiguous
layout); in brackets the kernels alone, without the exchange:

| Case | $D$ | 4 GPUs | 8 GPUs | 8 against 4 GPUs | 8 GPUs, multiply-adds/s |
| --- | --- | --- | --- | --- | --- |
| 22Na spsdpf 1–3ħω⁻ | $4.8\times10^7$ | 164 ms (155) | 99.6 ms (80.8) | 1.65× | 1.97 T |
| 24Mg spsdpf 1–3ħω⁻ | $2.1\times10^8$ | 827 ms (786) | 506 ms (397) | 1.63× | 2.03 T |
| 52Fe KB3G | $1.1\times10^8$ | 383 ms (361) | 227 ms (176) | 1.69× | 2.42 T |
| 54Fe KB3G | $3.5\times10^8$ | 1.42 s (1.35) | 0.87 s (0.67) | 1.64× | 2.32 T |
| 56Ni GXPF1A | $1.09\times10^9$ | 5.48 s (5.24) | 3.17 s (2.44) | 1.73× | 2.30 T |

22Na runs 3.96× faster on 4 GPUs and 6.5× faster on 8 than on one. The kernels alone scale by
1.9 to 2.15× from 4 to 8 GPUs; the remaining gap at 8 GPUs is the per-step imbalance that the
cost-dealt layout addresses.

:::{admonition} TODO: 1- and 2-GPU scaling on the final code
:class: warning

1- and 2-GPU matvec timings on the final code are pending.
:::

## Prior art

KSHELL's MPI version moves the input vector around a ring of ranks as well, the closest
published precedent {cite:p}`kshell`. BIGSTICK splits the vector into fragments and needs at
least $n_\mathrm{fragments}^2$ ranks {cite:p}`bigstick`, a cost the ring avoids. A block
reordering that localizes the pn connectivity (a graph partition of the task list) remains the
lever if exchange across many nodes ever dominates; with the overlap above it has not been
needed.
