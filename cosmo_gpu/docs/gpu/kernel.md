# The GPU kernel

The matvec $y = Hx$ on a block of vectors is one CUDA C kernel, compiled at run time by NVRTC
through CuPy (`onthefly_cuda.py`). It applies the operator tables of
{doc}`../physics/operator-tables` and is the same computation as the Numba CPU kernel
(`onthefly_kernels.py`), behind the same interface.

## One kernel, gather only

- **A warp owns 32 outputs.** A work item is 32 consecutive output amplitudes of one destination
  block, one per lane (amplitude $k = i_p d_n + j_n$ of the block).
- **Every lane walks the same task list,** so branches on the task kind (pn, pp, nn) are uniform
  across the warp, and each lane sums its own output in registers over all tasks and writes it
  once.
- **No atomics.** Each output amplitude is written by exactly one thread: a gather, never a
  scatter.
- **Deterministic.** The summation order per amplitude is fixed (task, proton entry, neutron
  entry, and the order of source chunks when a matvec is split), so reruns are bitwise
  identical on one backend, and CPU and GPU agree to rounding.
- **The vector block is inside the kernel.** $x$ and $y$ are $(n_\mathrm{vec}, D)$ arrays, and
  the index arithmetic and table reads are paid once per output amplitude and amortized over
  the block (4 vectors by default).

## The kernel interface

A kernel computes $y = Ox$ for a block of vectors from read-only flat arrays, and does nothing
else. Its arguments are the destination and source block offsets and sub-block ids, the task
list (CSR over destination blocks), the concatenated jump, coupling and same-species tables,
and:

`x`, `y`
: `float64[nvec, D]`, C-contiguous. `x` holds the source amplitudes of blocks
  `src_first .. src_last - 1`; `y` holds either the full destination dimension or exactly the
  owned range (a shard).

`dst_first, dst_last`
: The destination block range this call owns. `y` outside it is untouched.

`src_first, src_last`
: The source block range present in `x`; tasks whose source is outside are skipped.

`accumulate`
: `False` overwrites `y` on the owned range, `True` adds to it.

The last three are the only hooks for distribution: a single-device matvec is one call with the
full source range and `accumulate=False`; a distributed matvec is one call per source chunk, the
first overwriting and the rest accumulating (see {doc}`multigpu`). There is no allocation inside
the kernel and no Python object crosses the boundary. Index widths are fixed: `int64` for
anything that scales with $D$ or with the total number of jumps, `int32` for local indices and
ids, `int16` for operator labels.

## Optimization

Nsight Compute on 28Si spsdpf 1ħω⁻ (H200) showed the first version of the kernel limited by
instruction issue and latency, not memory bandwidth: DRAM throughput at 6% of peak, L1 and L2
hit rates of 76% and 80%, about 110 warp instructions per pn entry step (of which 4 were the
useful multiply-adds), and 41% occupancy capped by 70 registers per thread. Variants were
compiled side by side and confirmed by an interleaved A/B run (alternating kernels after a 10 s
warm-up, 10 rounds, spread under 0.5%):

| Change | H200 (48Cr, 24Mg 1ħω, 28Si 1ħω) | A100 | Kept |
| --- | --- | --- | --- |
| Load each neutron jump entry once per task (loops swapped) | 1.06–1.09× | 1.09–1.12× | no (superseded) |
| Pack index and label into one 64-bit load | 1.08× | 1.07–1.09× | yes |
| Heaviest work items first | 0.96–1.03× | 0.92–0.96× | no |
| Lean inner loop: 32-bit offsets in a block, per-vector base pointers, identity cases hoisted, branch-free signs, FMA | 1.17–1.19× | 1.28–1.33× | yes |
| Lean + packed + register cap (256 threads, at least 3 blocks per SM on Hopper, 4 on Ampere) | **1.56–1.59×** | **1.57–1.63×** | yes (default) |

- The register cap spills for blocks wider than 4 vectors (3 to 6× slower at 8 or 16), so it
  applies up to 4 vectors; wider blocks use an uncapped 128-thread launch.
- Throughput is 440 G multiply-adds/s on the H200 and 234 G on the A100 for 28Si 1ħω⁻. The
  kernel is still issue- and latency-bound at about 6% of DRAM bandwidth, so remaining gains are
  in instruction count and occupancy, not in bytes.
- An interleaved $(D, n_\mathrm{vec})$ vector layout was within 6% (slower on the H200), so the
  $(n_\mathrm{vec}, D)$ layout stays.

**Skipping empty pn tasks: measured, not adopted.** 19 to 31% of the warp visits to pn tasks
find no lane with work (24Mg 1ħω⁻, 48Cr, 22Na 1–3ħω⁻). A warp vote (`__ballot_sync` of the
live lanes, then `__any_sync` to skip the task), placed either after the proton row bounds or
after both row bounds, gives bitwise identical outputs but is 3 to 6% slower on both the A100
and the H200, in every case and at 1 and 8 vectors (measured with a variant kernel
behind a compile-time switch, not kept). The vote serializes the bound loads that the warp
otherwise overlaps, and an empty task costs only those loads. The kernel is unchanged.

In a whole solve (28Si 1ħω⁻ on the H200, Nsight Systems, before the optimization) the GPU is
busy 11.7 of 12.3 s: the matvec kernel is 91% of that, the Lanczos dense algebra (cuBLAS) about
1 s, host-device transfers under 0.1 s.

## The CPU kernel

The Numba kernel implements the same interface for CPU runs and as the reference for the GPU.
It splits destination blocks into contiguous chunks of equal exact cost (several per thread,
because Numba schedules `prange` statically). On 16 cores of an AMD EPYC 9654 it matches
CoSMo's stored multiply per vector (0.97–1.04×) without storing $H$, and runs 1.2–2.6× faster
than KSHELL on the same block of 4 vectors, at about 10 G multiply-adds/s. It scales only 3.7×
from 16 to 192 threads (KSHELL scales 9.5×), because the memory layout is chosen for the GPU;
the CPU path is a reference, not a performance target.
