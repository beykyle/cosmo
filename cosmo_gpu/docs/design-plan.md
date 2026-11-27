# GPU shell-model CI code: design and plan

Nov 19, 2026 · @Kyle · revised Nov 20, 2026 after a review of the CoSMo source and measured CoSMo baselines

A Python-orchestrated M-scheme CI code with a factorized on-the-fly matvec, one CUDA C kernel through CuPy and one Numba CPU kernel. The first production target is psdpf with Nħω truncation; the jj model spaces follow once psdpf runs in production. Strength functions are aimed at dimensions of a few times 10^9 on a single multi-GPU node, and eigenstates at about 1 to 2 x 10^9.

## Decisions and scope

The stack is fixed: Python orchestration, CuPy with a CUDA C `RawKernel` on GPU, Numba on CPU, mpi4py for more than one GPU. JAX is dropped.

| Topic | Decision |
| --- | --- |
| Basis | M-scheme, proton and neutron Slater determinants as 64-bit strings, partition-based truncation |
| Model spaces | sd for validation; psdpf with Nħω truncation as the first production target (CoSMo's `spsdpf` with FSU or WBP); jj spaces (jj44, jj45, jj55, jj56) after psdpf |
| Hamiltonian | Never stored at scale; factorized on-the-fly matvec. Stored CSR only in the reference path |
| Eigensolver | Block thick-restart Lanczos, FP64 |
| Observables | Eigenstates, one-body densities, spectroscopic factors, Lanczos strength functions |
| GPU targets | NVIDIA only: V100/V100S, A100, L40S, H200 on MSU ICER |
| CPU targets | AMD EPYC and Intel Xeon nodes, laptops |
| Interop | Read KSHELL `.snt`, OXBASH/NuShell `.sps` + `.int` (CoSMo's interaction library and BIGSTICK both use these), and CoSMo XML systems |

Deferred: Intel GPUs, AMD GPUs, non-Hermitian (continuum) solver, time propagation, J-scheme.

Not a goal: translating CoSMo source. The code is written from the published algorithms; CoSMo and KSHELL are used as numerical oracles.

## Layers

Only flat typed arrays cross the kernel boundary, so a backend is one function plus six vector operations.

| Layer | Owns | Runs in |
| --- | --- | --- |
| Model space | Orbits, interaction files, truncation rules | Python |
| Basis | Partitions, sub-blocks, block offsets | Numba |
| Operator | Jump tables and coupling tables for H, J², transition operators, a† and a | Numba |
| Kernel | `y = O x` for a block of vectors | Numba (CPU) or CUDA C (GPU) |
| Vector backend | `dot`, `axpy`, `scal`, `copy`, `norm`, allocation | NumPy or CuPy |
| Solver | Lanczos, restart, J filtering, strength functions | Python, backend-agnostic |
| Distribution | Block ownership per rank, source-block exchange | mpi4py |
| I/O | `.snt`, CoSMo XML, HDF5 checkpoints and results | Python |

The solver never imports CuPy or NumPy directly. It receives a backend object, which is what keeps a later Intel or Kokkos kernel a drop-in.

The operator layer is the one abstraction to get right. H, J², Eλ and Mλ operators, Gamow-Teller, and single-nucleon addition or removal are all instances of the same table format, differing only in which basis they map from and to.

## Data layouts

The many-body vector is a list of dense 2D blocks indexed by (proton state, neutron state), stored end to end in one flat array.

**Single-species level**

- An m-scheme orbit is (n, l, j, m). Each species has at most 64 of them, so a Slater determinant is one `uint64`. psdpf needs 38 bits per species, or 40 with the 0s shell included as in CoSMo's `spsdpf`.
- A partition is the occupation tuple over j-orbits. It fixes parity and the ħω count.
- A sub-block is (partition, M). Its determinants are stored contiguously and sorted, so a state is addressed as (sub-block id, local index), with the local index an `int32`.

**Many-body level**

- A block is a pair (proton sub-block, neutron sub-block) with Mp + Mn = M, the right total parity, and a partition pair the truncation allows.
- Amplitudes of a block are row-major with shape (dp, dn). The global index is `block_offset[B] + ip * dn + in`, an `int64`.
- Truncation only removes blocks. Inside a block the product structure is exact, which is what the factorization needs.

**Operator tables**

The proton-neutron part of H is a sum of products of one-body jumps:

```latex
H_{pn} = \sum_{q,r} V_{qr}\, P_q \otimes N_r, \qquad P_q = a^\dagger_{k'} a_k \ (\text{protons}), \quad N_r = a^\dagger_{l'} a_l \ (\text{neutrons})
```

- One-body jump table, per species and per pair (destination sub-block, source sub-block): CSR over the destination index. Each entry is (source index `int32`, operator label `int16` with the sign in the top bit).
- Coupling table `V[q, r]`: dense FP64, one per transfer class (Δm, Δparity). Proton class and neutron class must be conjugate.
- Same-species part (pp, nn, single-particle energies): CSR sparse matrix per pair of sub-blocks, values FP64, already contracted with the interaction. It acts on one index with the other as spectator.
- Task list, CSR over destination block: each task names a source block, a proton jump table, a neutron jump table and a coupling table.

**The pn gather, per output amplitude**

```latex
w_{B'}[i',j'] \mathrel{+}= \sum_{(q,i,s)\,\in\,J_p(i')} \ \sum_{(r,j,t)\,\in\,J_n(j')} s\,t\,V_{qr}\; v_B[i,j]
```

Each output amplitude is written by exactly one thread, so there are no races and no atomics. The cost is the number of nonzeros of the row, which is the floor for any on-the-fly scheme.

Table sizes scale with the single-species dimensions, not with D. That is why they fit on the device when H itself would need terabytes.

A rectangular operator (a†, charge exchange) uses the same tables with different source and destination bases. For a† the jump table of one species holds one-body creation entries and the other species is the identity.

## Kernel ABI

A kernel computes `y = O x` for a block of vectors from read-only flat arrays, and does nothing else.

```python
def apply(
    # destination and source bases (the same object for H and J^2)
    dst_block_offset,   # int64[nb_dst + 1]
    dst_block_psub,     # int32[nb_dst]   proton sub-block id
    dst_block_nsub,     # int32[nb_dst]   neutron sub-block id
    src_block_offset,   # int64[nb_src + 1]
    src_block_nsub_dim, # int32[nb_src]   dn of each source block
    # task list, CSR over destination block
    task_ptr,           # int64[nb_dst + 1]
    task_src_block,     # int32[nt]
    task_pjump,         # int32[nt]   proton jump-table id, -1 = identity
    task_njump,         # int32[nt]   neutron jump-table id, -1 = identity
    task_coupling,      # int32[nt]   coupling-table id, or same-species CSR id
    task_kind,          # int8[nt]    0 = pn, 1 = pp spectator n, 2 = nn spectator p
    # jump tables, all concatenated
    jump_row_ptr,       # int64[...]  per table, CSR over destination local index
    jump_table_start,   # int64[n_tables + 1]
    jump_src,           # int32[n_jumps]
    jump_op,            # int16[n_jumps]  label, sign in the top bit
    # coupling tables, concatenated dense
    coup_start,         # int64[n_coup + 1]
    coup_ncol,          # int32[n_coup]
    coup_data,          # float64[...]
    # same-species CSR matrices, concatenated
    ss_start, ss_row_ptr, ss_col, ss_val,
    # vectors
    x,                  # float64[nvec, D_chunk], C-contiguous: source amplitudes of blocks src_first..src_last
    y,                  # float64[nvec, D_dst],   C-contiguous
    dst_first, dst_last,# destination block range this call owns
    src_first, src_last,# source block range present in x; tasks whose source is outside are skipped
    accumulate,         # bool: False overwrites y on the owned range, True adds to it
): ...
```

**Contract**

1. With `accumulate=False`, `y` is overwritten on the owned block range; with `accumulate=True` the contributions are added. `y` is untouched outside the owned range, and every other array is read-only.
2. Gather only: within one call, each output amplitude is written by exactly one thread, for all `nvec` vectors. No atomics, no scatter.
3. No allocation inside the kernel and no Python objects across the boundary.
4. Deterministic: the summation order per output amplitude is fixed by the task and jump order, and by the order of the source chunks when a matvec is split into several calls. The chunk order is fixed by the distribution layer, so CPU and GPU agree to roundoff and reruns agree bitwise on one backend.
5. Index widths are fixed: `int64` for anything that scales with D or with the total jump count, `int32` for local indices and ids, `int16` for operator labels.
6. The destination range, the source range and `accumulate` are the only distribution hooks. A single-device matvec is one call with the full source range and `accumulate=False`. A distributed matvec is one call per source chunk: the first overwrites and the rest accumulate.
7. `y` holds either the full destination dimension or exactly the owned range, a shard of `block_offset[dst_last] − block_offset[dst_first]` states (added in stage 5, so a rank stores only its share of y; the GPU kernel offsets the output index, the CPU wrapper shifts the destination offsets).

The source range and accumulate flag are in the ABI from stage 3, even though only stage 5 needs them, because retrofitting them changes every kernel and every test.

**Consequences worth knowing**

- Symmetry of H is not exploited. Computing each row in full costs up to 2x the flops of a symmetric scatter and buys race-freedom. On a GPU that trade is clearly right; on CPU it can be revisited behind the same ABI.
- The multi-vector axis is inside the kernel, so the index arithmetic and table reads are paid once per output amplitude and amortized over the block of vectors.
- A kernel may reorganize the pn sum internally, for example into gather, dense multiply by `V`, gather. That is an optimization experiment for stage 4, invisible to the solver.
- GPU baseline thread mapping: one warp per destination row i' of a block, with lanes across j'. The proton jump list Jp(i') is then read once per warp, and reads of `v_B[i, :]` are coalesced. A plain one-thread-per-amplitude mapping re-reads proton jumps for every j' and is load-imbalanced.
- Task kinds (pn, pp, nn) are launched as separate kernels, or the task list is sorted by kind, so warps do not diverge on `task_kind`.
- For a distributed rank the GPU operator splits its task list by source owner once at setup (`CudaOperator(src_bounds=...)`), so a call with one source chunk reads only that chunk's tasks instead of skipping the others; without this, n calls per matvec scanned the full task list n times and 2 GPUs ran at half the single-GPU rate per GPU (stage 5).

**Vector backend**

`zeros(nvec, D)`, `dot`, `axpy`, `scal`, `copy`, `norm`, plus `to_host` and `from_host` for checkpointing. NumPy and CuPy both satisfy this without wrappers beyond dispatch.

## Solvers

One Lanczos implementation serves both eigenstates and strength functions; they differ in the pivot, the restart policy and the reorthogonalization policy.

**Eigenstates: block thick-restart Lanczos**

- Block size b (4 by default; block 4 is fastest end to end on the GPU, stage 4), a basis of at most `ncv` vectors (default max(6 nev, nev + 6b)), thick restart keeping (ncv + nev)/2 Ritz vectors at every restart (at least nev + b; `--n-keep` overrides) plus the residual block.
- Full reorthogonalization (two passes) against the retained basis. Blocks with near-dependent directions are rebuilt explicitly: small directions are projected off the basis and kept unless they are at rounding level, and only true rank loss (such as repeated start vectors) is replaced by random vectors. A threshold on Gram eigenvalues alone either normalizes noise (1e-24) or drops real directions and undercounts residuals (1e-12); both happened in stage 5.
- Two stopping rules (`--criterion`): the residual ‖Hy − θy‖ ≤ tol·max(1, |θ|) for every wanted pair (default), or KSHELL's rule, the wanted Ritz values changing by less than tol (absolute) between steps. The second stops much earlier for the same energies, because the energy error is about residual²/gap. Comparisons with KSHELL or CoSMo use the same rule, tolerance and solver sizes on both sides.
- The basis lives on the device. A run must have enough GPUs to hold its shards with the working blocks; it checks this right after the tables are uploaded (counting the basis, the working blocks and the ring buffers) and reports how many GPUs the dimension and basis size need. A host-resident variant (leading rows in host RAM, CPU-side inner products, `SplitBasis`) was built in stage 5 and removed in stage 5.1 (decision of Nov 25, 2026): its only use was D = 10^9 on one 4x H200 node, at an estimated 20 to 40% slower solve, while one 8x H200 node holds the whole basis; it cost about 300 lines and a memory heuristic that caused two of stage 5's failures. NVMe is not implemented.
- **The convergence cliff.** Each restart cycle adds (ncv − kept − b)/b new blocks; with fewer than about two, a restart discards most of the Krylov polynomial it just built and convergence can stall. 33Al FSU9 1ħω, 10 states, block 4: 1260, 1272, 1504 and 7256 matvecs at ncv = 60, 40, 30 and 26. The solver warns before a run that would add fewer than two blocks per cycle, and the progress log warns when the ground-state residual has not fallen 10× in 3000 matvecs.
- Start vectors: random (seeded, identical for any rank count), or the lowest states of a smaller truncation of the same space embedded exactly (`--start-hw`, `--start-rejection`: an Nħω window and/or occupation windows applied on top of the run's own truncation), which skips the early descent of a large solve. Such start vectors have good J (and T), and H conserves both, so the Krylov space reaches other J only through rounding: the review of Nov 25, 2026 found a 12C case that reports convergence with a J=4 level missing. Every warm start gets a seeded random admixture (1e-6 of the norm) before stage 5 is committed.
- Checkpoints (multi-GPU, `--checkpoint DIR`): numbered generations per rank, named by a fingerprint of the basis, Hamiltonian, rank count and Lanczos sizes, written row by row from the device, confirmed by all ranks, the newest two kept; resume takes the newest generation every rank holds and checks that all ranks agree. `--max-restarts` counts across resumes.
- FP64 throughout. FP32 storage of the retained basis is a later memory option, to be tested against the residual criterion before it is trusted.

**Angular momentum**

- Run at M equal to the lowest J wanted. States of higher J appear in the same run.
- J² is an operator in the same table format, so the expectation value per Ritz vector costs one matvec.
- To target one J, filter the pivot block with a polynomial in J² that vanishes on the unwanted J values up to the maximum J of the space.
- Failure mode: roundoff reintroduces other J components over many iterations. The check is the J² expectation value at each restart, with re-filtering when it drifts.

**Strength functions**

For an operator O and initial state ψ0, take the pivot Oψ0 normalized, and run N plain Lanczos steps with no restart:

```latex
S(E) = \langle \psi_0 | O^\dagger O | \psi_0 \rangle \sum_{k=1}^{N} |y_{1k}|^2\, \delta(E - \theta_k)
```

- θ and y are the eigenvalues and eigenvectors of the N by N tridiagonal matrix. The first 2N moments of the true distribution are reproduced exactly in exact arithmetic.
- The same tridiagonal matrix gives the resolvent matrix element as a continued fraction, which is the form a self-energy calculation wants.
- Only three vectors are needed, so strength functions reach larger D than eigenstates on the same hardware.
- Loss of orthogonality produces duplicate Ritz values. Their summed weight stays correct, so a smoothed S(E) and low moments are unaffected; individual peak strengths at high N are not to be read off without reorthogonalization.
- The pivot has good J only if ψ0 has J = 0 or the pivot is projected. Otherwise the strength is a sum over final J and must be labelled as such.
- For addition and removal operators the pivot lives in the A+1 or A-1 basis, which is why operators are rectangular.

**Center of mass**

In psdpf, add the Lawson term to H. It separates spurious states cleanly only for a complete Nħω truncation. With any other truncation, report the center-of-mass expectation value per state instead of assuming separation. E1 strength is the case where this matters most.

## Memory budget and multi-GPU distribution

Vectors set the ceiling: one FP64 vector costs 8 GB per 10^9 basis states, and the tables are small by comparison.

The table gives the largest D with three working vectors on the device, using 75% of device memory and leaving the rest for tables. Hardware is from the [ICER cluster resources page](https://docs.icer.msu.edu/Cluster_Resources/).

| Node type | Device memory | Largest D, 3 vectors on device | Host RAM |
| --- | --- | --- | --- |
| 1x V100 or V100S | 32 GB | 1.0 x 10^9 | 178 to 367 GB |
| 1x A100 PCIe | 40 GB | 1.2 x 10^9 | 256 GB |
| 1x L40S | 48 GB | 1.5 x 10^9 | 768 GB |
| 1x A100 SXM | 80 GB | 2.5 x 10^9 | 512 GB |
| 1x H200 | 141 GB | 4.4 x 10^9 | 768 GB |
| 4x H200 | 564 GB | 1.8 x 10^10 | 768 GB |
| 8x H200 | 1128 GB | 3.5 x 10^10 | 768 GB |
| CPU only, EPYC 9654 | none | 2.3 TB holds 28 vectors at 10^10 | 768 GB to 2.3 TB |

Three vectors is the strength-function case. The multi-GPU rows assume the chunked exchange below, so that each GPU holds only its own share of x and y plus one receive buffer. Without chunking, each GPU would need most of x and the per-GPU limit would not grow with the GPU count.

Eigenstates need the retained Krylov basis as well. With block size 8 and about 100 retained vectors, D = 10^10 needs about 8 TB, which exceeds both device memory (1.1 TB on 8x H200) and host RAM (768 GB). The practical single-node eigenstate limit is therefore about 1 to 2 x 10^9 with the basis on device. Above that the basis streams from NVMe on every reorthogonalization, or the run goes multi-node.

On the 8x H200 nodes the host has less memory than the devices combined. Spilling to host does not work there; the basis must stay small and on device, or go to NVMe.

The first psdpf targets are much smaller than these ceilings. The 1ħω negative-parity spaces of the sd-shell nuclei benchmarked below run from 2.7 x 10^4 (20Ne) to 3.8 x 10^6 (28Si) and fit on one GPU. In psdpf, multi-GPU sizes start at 3ħω (28Si 1-3ħω⁻ is D = 1.03 x 10^9; 2ħω stays below 10^8), but FSU is fitted for 0ħω and 1ħω, so multi-ħω psdpf spaces are a solver stress test, not physics (see stage 5). The physically meaningful 10^9 case is the full pf shell: 56Ni, D = 1,087,455,228, with GXPF1A or KB3G, a single major shell with no spurious center-of-mass states.

**Measured table sizes (host, Nov 24, 2026)**

From `tools/capacity.py` (records in `tools/capacity_1-3hw.json`; the 52Fe and 54Fe rows came from a since-archived per-phase script and are reproduced by `tools/capacity.py 52Fe 54Fe`).

| Case | D | Tables | Of which task list | Build (CPU) | Peak host RSS |
| --- | --- | --- | --- | --- | --- |
| 20Ne spsdpf 1-3ħω⁻ | 7.0 x 10^6 | 1.6 GB | 0.69 GB | 40 s (incl. JIT) | 3.7 GB |
| 22Na spsdpf 1-3ħω⁻ | 4.8 x 10^7 | 5.3 GB | 2.5 GB | 77 s | 11 GB |
| 24Mg spsdpf 1-3ħω⁻ | 2.1 x 10^8 | 12.6 GB | 5.9 GB | 197 s | 26 GB |
| 26Al spsdpf 1-3ħω⁻ | 5.7 x 10^8 | 23.0 GB | 10.1 GB | 417 s | 49 GB |
| 28Si spsdpf 1-3ħω⁻ | 1.03 x 10^9 | 33.5 GB | 13.0 GB | 690 s | 90 GB |
| 52Fe pf | 1.1 x 10^8 | 0.8 GB | 0.5 GB | 6.5 s | 1.5 GB |
| 54Fe pf | 3.5 x 10^8 | 1.5 GB | 0.8 GB | 17 s | 3.1 GB |

Tables grow much more slowly than D (psdpf about D^0.6; pf tables are an order of magnitude smaller still), so vectors dominate device memory. Building only each rank's share of the task list would save little for pf (the task list is about 10% of the build time) and is not done; for psdpf 3ħω each rank's full host build (90 GB, 11 minutes for 28Si) would be the first thing to optimize.

**Distribution (implemented in stage 5)**

- One process per GPU inside an `srun` step; rank and size from `SLURM_PROCID` and `SLURM_STEP_NUM_TASKS`. NCCL through CuPy, with the NCCL id passed through a file (per job, step and restart), so no MPI library is needed; the same code runs over NVLink and InfiniBand.
- Each rank owns a contiguous range of destination blocks of equal cost (`distribution.partition_blocks`) and the matching shard of every vector. Its operator keeps the task list of its own blocks only, split by source owner; jump, coupling and same-species tables are replicated.
- Which terms leave a rank's blocks:

| Term | Proton sub-block | Neutron sub-block | Source local? |
| --- | --- | --- | --- |
| Diagonal and single-particle energies | same | same | yes |
| nn two-body | same | changes | yes |
| pp two-body | changes | same | often not |
| pn | changes | changes | often not |

- The remote fraction is the worst case, about (n − 1)/n of x for every rank (stage 2, `tools/remote_fraction.py`), so the matvec is a ring pass: each rank applies its tables to the chunk it holds, sends it to rank r + 1 and receives the next from r − 1 on a separate high-priority stream, so the transfer of the next chunk overlaps the kernel on the current one. With three receive buffers a rank can run one step ahead of a slower neighbour; a receive waits only for the kernel that last read its buffer. The ring order is fixed, so reruns are bitwise identical on the same rank layout.
- Memory per rank: the shards of the Lanczos basis plus the working blocks (output, scratch, temporaries) and three receive buffers of b vector shards. 56Ni (D = 1.09 x 10^9, 60 vectors) peaks at 98 GB per GPU on 8 H200; on 4 H200 it does not fit.
- What made the exchange disappear behind the kernel, measured on 22Na spsdpf 1-3ħω⁻ (D = 4.8 x 10^7, H200, 4-vector matvec; single GPU 650 ms):

| Change | 2 GPUs | 4 GPUs (one node) | 8 GPUs (two nodes) |
| --- | --- | --- | --- |
| Ring with every task scanned per chunk | | 229 ms | |
| Task list split by source chunk | 314 ms (2.07x) | 207 ms (3.14x) | 146 ms |
| Third receive buffer | | 192 ms (3.38x) | |
| Exchange on a high-priority stream (NCCL kernels are not starved by the matvec kernel) | | 180 ms (3.61x) | 109 ms (5.97x) |

  The two-node numbers were taken with an ordering bug in the buffer reuse (fixed later in stage 5; it only affects runs that reuse buffers: more than three steps with three buffers, or two buffers).
- Final code, one node, H200, matvec on a block of 4 vectors (`tools/stage5_bench_h200.json`; in brackets the kernels alone, without the exchange):

| Case | D | 4 GPUs | 8 GPUs | 8 against 4 GPUs | 8 GPUs, multiply-adds/s |
| --- | --- | --- | --- | --- | --- |
| 22Na spsdpf 1-3ħω⁻ | 4.8 x 10^7 | 164 ms (155) | 99.6 ms (80.8) | 1.65x | 1.97 T |
| 24Mg spsdpf 1-3ħω⁻ | 2.1 x 10^8 | 827 ms (786) | 506 ms (397) | 1.63x | 2.03 T |
| 52Fe kb3g | 1.1 x 10^8 | 383 ms (361) | 227 ms (176) | 1.69x | 2.42 T |
| 54Fe kb3g | 3.5 x 10^8 | 1.42 s (1.35) | 0.87 s (0.67) | 1.64x | 2.32 T |
| 56Ni GXPF1A | 1.09 x 10^9 | 5.48 s (5.24) | 3.17 s (2.44) | 1.73x | 2.30 T |

  The exchange alone takes 3 to 85 ms, so it is hidden. 22Na runs 3.96x faster on 4 GPUs and 6.5x faster on 8 than on one (650 ms; the 1- and 2-GPU runs on the final code are pending). The kernels alone scale by 1.9 to 2.15x from 4 to 8 GPUs, but at 8 the matvec takes 23 to 30% longer than its kernels (5 to 6% at 4). The exchange cannot account for that; our reading, not yet measured per step, is that each of the 8 ring steps waits for the slowest rank, because the layout balances each rank's total cost, not its cost per source chunk. Balancing per step is the next lever for 8 GPUs and beyond.
- **A cuBLAS limit at long rows.** With 4 ranks at D = 1.09 x 10^9 a vector shard has 2.7 x 10^8 doubles. cuBLAS DGEMM against 20 or more such basis rows fails with an illegal address or corrupts results (16 rows pass; the offset row x stride then exceeds 2^32 elements), which first showed up as Ritz values below the true ground state. The CuPy backend therefore calls DGEMM itself, over groups of rows whose largest offset stays below 2^31 (base addresses computed in 64 bits) and column chunks of 2^26; normal sizes still take one call. A GPU test forces small groups and chunks against NumPy.
- **Checkpoint cost at 10^9.** A 56Ni checkpoint on 8 ranks is 25 GB per rank and took 380 to 450 s to write to scratch (about 0.5 GB/s in total). With the default of one checkpoint an hour that is about 10% of the run; `--checkpoint-every` trades it against the work at risk.
- A block reordering that localizes the pn connectivity (a graph partition of the task list) remains the lever if multi-node exchange ever dominates; with the overlap above it has not been needed.

## Staged plan

Each stage is the regression oracle for the next, so no stage starts before the previous gate passes.

| Stage | Deliverable | Gate |
| --- | --- | --- |
| 0. Baseline | CoSMo built with `-O3 -march=x86-64-v3 -DNDEBUG` in `bin-O3/`. H construction time, stored-H matvec time and nonzero count (`bench-psdpf/csb_matvec_bench.cpp`), and Davidson time, each recorded separately for spsdpf FSU9 1ħω cases. KSHELL (OpenMP, on-the-fly) time per matvec on the same cases: it stores no H, so it is the stronger CPU baseline | Done: CoSMo numbers Nov 20, 2026; KSHELL per-matvec timings for 24Mg/28Si sd, 48Cr kb3g and 24Mg/28Si psdpf 1ħω⁻ Nov 23, 2026 (`tools/stage3_bench.*`, see the speedup section) |
| 0b. Smoke test | A trivial gather `RawKernel` under CuPy on a V100 and an H200 node, with the ICER CUDA modules | Compiles and matches NumPy on both. Done Nov 22, 2026 (results in `tools/gpu/smoke_results.jsonl`; the `gpu_smoke.py` script was removed in stage 5.1): a multi-vector FP64 CSR gather matches NumPy to 5e-16 on V100, V100S, A100, L40S and H200, and block Lanczos on `CupyBackend` matches the CPU to 1e-13. `cupy-cuda12x[ctk]` brings NVRTC and the CUDA 12.9 runtime as wheels, so no CUDA module is needed (drivers 580 and 610). Random-gather rates: V100 48, A100 186, H200 248, L40S 433 GB/s; the L40S wins because the 16 MB source vectors fit in its 96 MB L2, so cache residency of x matters for stage 4 |
| 1. CPU reference | Basis with partitions and truncations, stored CSR, block thick-restart Lanczos, J², `.snt` and CoSMo XML readers | Energies within 1e-6 MeV of CoSMo (its printed precision, with float32 inputs) and within 1e-8 MeV of KSHELL on identical `.snt` input; dimensions equal to both; J exact. Done Nov 22, 2026 on branch `gpu-rewrite` of github.com/beykyle/cosmo (`cosmo_gpu/`): Nħω and occupation truncation, partition-first basis, mixed parity, the `.snt` reader and the CoSMo system XML reader (`cosmo-gpu levels file.xml`; dimensions match every committed CoSMo XML). CoSMo: dimensions match through 28Si 1ħω (3,834,452); energies and J match for sd USDB (including odd-odd 22Na and 26Al) and psdpf FSU9 (33Al 0ħω/1ħω, 20Ne and 22Na 1ħω), once inputs are rounded to float32 as CoSMo's `std::stof` parser does. KSHELL (`tests/test_kshell.py`): dimensions, energies to 1e-8 MeV and J match for sd USDB (20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si), pf KB3G (44Ti, 46Ti) and psdpf FSU9 (33Al 0ħω⁺/1ħω⁻, 20Ne and 22Na 1ħω⁻); KSHELL's own partitions give the same truncated dimensions as ours and CoSMo's. Every coupled matrix element of this code's isospin-to-pn conversion matches KSHELL's `nushell2snt.py` for USDB, KB3G and FSU9. 48Cr moved to stage 3: a stored H at D ≈ 2 x 10^6 needs about 100 GB. Random-vector matvec references moved to the start of stage 3 |
| 2. Operator layer | Jump tables, rectangular operators, one-body densities, spectroscopic factors, strength functions; remote-fraction count from the task list | Non-energy-weighted sum rules to 1e-10; agreement with CoSMo `XSHLSF` and `XSHLEMB`; B(E2), B(M1) and orbit occupations also against KSHELL `transit.exe` and its `<p Nj>`/`<n Nj>` output, with the same effective charges, g-factors and oscillator length (record KSHELL's `hw_type` convention for b); remote fraction reported for 24Mg and 28Si 1ħω at 2, 4 and 8 ranks. Done Nov 22, 2026: operator tables (`operator_tables.py`) for H and J+ reproduce the stored matrices to 1e-13 relative (sd, pf from `.snt`, spsdpf 1ħω⁻); E2, M1, Gamow-Teller, occupations, coupled one-body densities and a† (`operators.py`) with reduced matrix elements by Wigner-Eckart, using J+ ladders when the M = 0 3j vanishes; sum rules to 1e-10 (E2 and M1 to all final states, Ikeda, Macfarlane-French); E2, occupations and spectroscopic factors match CoSMo to its 6 printed digits, M1 to 5e-5 (CoSMo's M1 is uniformly 2.5e-5 low; ours matches KSHELL to 1e-7); B(E2), B(M1) and occupations match KSHELL `transit.exe` (b from `hw_type = 1`, ħω = 41 A^(-1/3)); Lanczos strength functions (`strength.py`) reproduce total strength, moments through 2N − 1 and the dense distribution; remote fraction in the distribution section. Conventions: j = l + s, HO radial functions positive at the origin (as KSHELL, and CoSMo's default), Edmonds Wigner-Eckart, B = \|⟨f‖T‖i⟩\|²/(2J_i + 1), S = \|⟨f‖a†‖i⟩\|²/(2J_f + 1) |
| 3. On-the-fly CPU kernel | First, random-vector matvec references frozen from the stage-1 stored H (fixed seeds, saved input and output vectors for 20Ne sd, 33Al 1ħω and 44Ti) as the kernel's regression fixtures. Then the Numba kernel behind the ABI, including the source range and accumulate flag | Matches the frozen references and the stage 1 matvec to 1e-13 relative on random vectors, both as one call and split into source chunks; 48Cr kb3g (D ≈ 2 x 10^6, too big for the stored oracle) energies match KSHELL to 1e-8 MeV; a solver comparison with KSHELL's thick-restart block Lanczos at the same `n_block`, `n_restart_vec` and `max_lanc_vec` (matvec counts and convergence history on 28Si and 48Cr); table setup time and matvec time compared with the stage 0 CoSMo and KSHELL numbers Done Nov 23, 2026 (`onthefly.py`, `onthefly_kernels.py`): the kernel reproduces the frozen references (`tests/data/matvec_refs`) to 6e-15 relative as one call, in 2 or 3 source chunks and on a destination sub-range, and the stored H and J+ to 1e-13; repeated calls are bitwise equal. 48Cr kb3g (D = 1,963,461) on the fly matches KSHELL to 1e-8 MeV with identical J (138 s, 2 GB). Solver comparison at block 4, `max_lanc_vec` 60, `n_restart_vec` 15: all 10 energies within 1e-4 MeV after 280 matvecs (ours) and 260 (KSHELL) for 28Si sd, 280 and 284 for 48Cr; to full convergence we use 500 and 676 against KSHELL's 352 and 412, because our residual test (1e-8) is much stricter than KSHELL's eigenvalue-change test (its 1e-8 run leaves 2 to 4e-8 MeV errors). Timings in the speedup section |
| 4. GPU kernel | CUDA C kernel behind the same ABI; solver vector operations on device | Matches stage 3 to 1e-13; throughput measured on A100 and H200 for 24Mg and 28Si 1ħω and reported as speedup over both CoSMo and KSHELL on a CPU node of the same generation Done Nov 23, 2026 (`onthefly_cuda.py`): one CUDA C kernel (NVRTC via CuPy) in which a warp owns 32 consecutive output amplitudes of a destination block and each lane sums all its pn, pp and nn contributions in registers (gather only, no atomics, bitwise repeatable). It matches the frozen references and the CPU kernel to 1e-13 on V100, A100 and H200, with source chunks and destination ranges; `--matvec gpu` runs block Lanczos on the device, and 48Cr matches KSHELL to 1e-8 MeV on the GPU. Experiments: the interleaved (D, nvec) vector layout is within 6% (slower on H200), so the ABI layout stays; Lanczos block 4 beats 8 and 16 end to end (larger blocks cost 2 to 3x more matvecs). An optimization pass guided by Nsight Compute (lean inner loop, packed jump entries, register cap) made the matvec 1.56 to 1.63x faster on both GPUs: 440 G multiply-adds/s on H200 and 234 on A100 for 28Si 1ħω, which solves 10 states end to end in 13.9 s on one H200. Results in the speedup section |
| 5. Multi-GPU | Block ownership with a ring exchange over NCCL (single node and multi-node), distributed block Lanczos with checkpoint and resume, warm starts from smaller truncations, solver options for like-for-like comparisons (KSHELL's stopping rule, block, basis and restart sizes) | The full pf shell at D near 10^9: 56Ni GXPF1A (D = 1,087,455,228), 10 states, on one 8x H200 node, from a warm start and independently from a random start, agreeing to 1e-8 MeV with good J, through at least one checkpoint and resume, and compared with the published GXPF1A spectrum; KSHELL agreement to 1e-8 MeV on the same `.snt` at scale (24Mg spsdpf 1-3ħω⁻ D = 2.1 x 10^8, 52Fe and 54Fe pf); like-for-like speedups against KSHELL; exchange cost and scaling measured. Changed from the original gate (a psdpf 2ħω case with an MPI KSHELL run, Nov 24, 2026): psdpf reaches 10^9 only at 3ħω, outside FSU's fitted truncations, where spurious center-of-mass states also slow convergence; 28Si spsdpf 1-3ħω⁻ is kept as a solver stress test. Results so far (Nov 25, 2026): 56Ni GXPF1A converged on 8 H200 in 11 minutes end to end (732 matvecs, 610 s of solve; 0⁺ ground state at −205.7078 MeV, first 2⁺ at 2.60 MeV, all 10 states with good J), and a run killed after its first checkpoint resumed to the same energies, residuals and matvec count. A 4x H200 run with the host-resident basis exposed a cuBLAS fault on rows longer than about 2.7 x 10^8 doubles (fixed, see the distribution section); the host-resident basis is then dropped (Nov 25), and the gate's second solve is a random start on 8 H200 (the review found that a warm start can miss levels of J absent from the start vectors). KSHELL agreement to print precision with identical J on 24Mg spsdpf 1-3ħω⁻ (D = 2.1 x 10^8), 52Fe and 54Fe (D = 3.5 x 10^8); like-for-like speedups of 12.7 to 17x on 4 H200 against a 192-core node (speedup section). Pending: the random-start 56Ni run, the slow test against KSHELL's float64 energies, the published-spectrum comparison, 1- and 2-GPU scaling on the final code, and the review fixes that precede the commit (`docs/review-2026-11-25.md`, section 5, step 1: warm-start admixture, checkpoint failure handling and layout check, `--vectors` write after printing, job-script exit codes, CoSMo XML and `.snt` input checks, `sf` parity, CLI errors) |
| 5.1 Simplification | Per the Nov 25 review (`docs/review-2026-11-25.md`, section 3): remove the host-resident basis (`SplitBasis`, `--host-basis`) and add the fail-fast memory check; drop `--ring-buffers` and the environment-variable fallbacks; drop the hang timer, keeping the `SIGUSR1` stack dump; move test-only scaffolding (`ThreadComm`, full-enumeration builders, `write_snt`) to tests; one array-module backend; a fixed Ritz keep count replacing the cliff helpers; `compute_levels` taking `SolverOptions` only and one argument builder for all subcommands; one pair-ordering helper in the front end; drop the interleaved layout and the non-default kernel variants, `gpu_smoke`, `--matvec stored` (dense small cases through `expand_to_csr`); copy the stage-3/4 experiment scripts (A/B, variant and block-sweep benchmarks, profiling, probes) to a local archive outside the repository and delete them from it, keeping the JSON records the plan cites; one Slurm launcher | No behaviour change: the CPU suite, the single- and multi-GPU suites, ruff and strict mypy pass, and the matched KSHELL cases (48Cr, 24Mg 1ħω, 52Fe) reproduce their energies to 1e-10 and their matvec counts exactly. `src/` shrinks by about 20% (target: below 6,800 lines from 8,081) Done Nov 26, 2026 (commits on branch `s52-perf`, not yet pushed): the items above, plus the stored H and J+ builders moved to `tests/reference.py` as the oracle (the dense path builds from the operator tables); `src/` 8,081 -> 7,811 lines (the target needs stage 6b's transfer tables, which replace the remaining stored a+/a operators); a second review (`docs/review-2026-11-27.md`) found no result-changing bug, and its fixes are in. CPU suite 280 passed; single-GPU and 4x A100 multi-GPU suites pass. |
| 5.2 Multi-GPU performance | (a) Host table build: a Numba counting sort in `_group_by_pair` and a parallel `build_tasks`, then a per-rank task build and Numba cost loops (host memory per rank is about 150 GB for 28Si 1-3ħω today). (b) Per-step ring balance: blocks dealt to ranks by cost per source chunk, then renumbered so each rank's blocks stay contiguous; the permutation carried by eigenvector output, start vectors and checkpoints; first, per-step CUDA event timings to confirm the imbalance model. (c) Kernel: skip task visits with no work early (30 to 35% of visits), then fuse the task descriptor | (a) Identical tables; 24Mg 1-3ħω build under 60 s (from 200). (b) Matvec within 5% of its kernels on 8 GPUs (23 to 30% now); 56Ni 8-GPU matvec under 2.7 s (3.17 now); same energies and bitwise-repeatable reruns. (c) Matches the frozen references to 1e-13; speedup measured on A100 and H200 Status Nov 27, 2026: (a) done: tables byte-identical (833 arrays over 9 systems), 20Ne spsdpf 1-3ħω⁻ build 43.7 -> 10.6 s. (b) done in code, verified on CPU ranks (same operator to 1e-13, same levels, eigenvectors read back in the built order, random starts independent of the rank count); per-step model from the real tables 1.39 -> 1.01 (52Fe) and 1.34 -> 1.10 (22Na) on 8 ranks; measured on 4x A100: 52Fe matvec 844 -> 729 ms (1.16x), 22Na unchanged; the 8x H200 measurement is queued. (c) not started. |
| 5b. All-states spectroscopy (small spaces) | Needs a dense H (from the operator tables through `expand_to_csr`, not the stored-CSR path, which moves to tests in stage 5.1) and the stage-2 operators, on one GPU or a CPU node. The particle-conserving observables (E2, M1, occupations, densities) move onto the operator tables first, so they scale beyond the stored path (E2 as CSR at D = 2 x 10^6 is about 5 GB). (a) A dense all-states solver: LAPACK `eigh` on the CPU and cuSOLVER `eigh` (CuPy) on the GPU, for M-scheme dimensions up to about 5 x 10^4 (two D x D FP64 arrays: 31 GB at D = 44,133). It diagonalizes H + αJ² instead of H; the two commute, so the eigenvectors are exact and E = λ − αJ(J+1), while states of different J that happen to be degenerate come out unmixed with good J. (b) Batched spectroscopic amplitudes in place of the per-pair `sf` loop: for each orbit and species, one sparse a†_{j,m} applied to all initial eigenvectors and one dense GEMM against all final eigenvectors, then a Clebsch-Gordan factor per pair from the J labels (a second M component, or J+ ladders, when that coefficient vanishes). Output: A and S for every (initial, final, orbit). (c) Sum rules for every initial state: removal Σ_f S = ⟨n_j⟩_i, addition Σ_f (2J_f+1)/(2J_i+1) S = (2j+1) − ⟨n_j⟩_i. CoSMo (Nov 23, 2026): `DEXHVJTcsb -l 0` does a dense solve with Eigen's serial eigensolver; the J shift exists as an optional `JJ` attribute on the system's matrix node (`cosmoxml` asks for it): it adds `JJ`·J₋J₊ to H and subtracts `JJ`·[J(J+1) − M(M+1)] after J is read from ⟨J₋J₊⟩ (likewise `TT` for isospin), off by default; `XHH+JJ` does not add it despite its name; `XSHLSF` is a per-pair loop that skips a pair when its one Clebsch-Gordan coefficient is below 1e-10; no sum rules, strength functions or Lawson term | sd USDB 23Mg, 24Mg, 25Mg (D = 13,029, 28,503, 44,133), all states, all neutron spectroscopic factors 24 ↔ 23 and 24 ↔ 25: dense energies equal Lanczos for the lowest 10 to 1e-10 MeV; every state has good J; S matches CoSMo `XSHLSF` for low-lying pairs; both sum rules to 1e-10 for every initial state; times recorded on a CPU node and one H200 (estimated 1 to 2 h and 10 to 20 min, dominated by the 25Mg diagonalization)  Done Nov 26, 2026 (`spectroscopy.py`, `tools/mg_spectroscopy.py`, `tools/mg_spectroscopy_cpu.json`): every state of 23Mg, 24Mg and 25Mg (D = 13,029, 28,503, 44,133) on one 32-core CPU node in 2.1 h (diagonalization 429, 2,592 and 4,196 s; all neutron amplitudes 23 <-> 24 <-> 25 in 398 s), every state J-pure to 1e-11, both sum rules for every 24Mg state and orbit to 2e-12 (removal) and 7e-12 (addition). H + alpha J^2 alone left states J-mixed at 1e-8 (LAPACK mixes close eigenvalues of different J; the review of Nov 27 found it), so each J sector is projected with a J^2 polynomial (J^2 applied on the fly as an m-scheme operator) and H re-diagonalized in it. The H200 run is pending |
| 6. psdpf production | Lawson term, center-of-mass expectation values, psdpf runs | A published psdpf spectrum with FSU or WBP reproduced, plus CoSMo agreement on 33Al and 24Mg 1ħω and KSHELL agreement on 24Mg and 28Si 1ħω (per-A FSU9 `.snt` from `tests/data/kshell/make_snt.py`) Lawson term done Nov 26, 2026 (`center_of_mass.py`, `--lawson BETA_CM` in KSHELL's convention, beta hw / A): O = A H_cm/hw - 3A/2 has exactly the eigenvalues 0 and A in 12C 1hw- (135 spurious states, as predicted) and 0, A, 2A in complete 0-2hw windows (4He, 16O); 20Ne spsdpf 1hw- with beta_cm = 10 matches KSHELL's energies to 1e-8 MeV and its per-state <H_cm> to its printed digits. Spaces with a core are refused; incomplete shells warn. Pending: the per-state <H_cm> comparison as a test, 2hw KSHELL cases, and a published psdpf spectrum. |
| 6b. One-nucleon strength in large spaces | Where a full spectrum is out of reach (25Mg 1ħω⁻ D = 1.56 x 10^6, and every multi-GPU case): (a) Lanczos strength functions (`strength.py`) on the device and distributed, from pivots a†_j\|i⟩ and a_j\|i⟩, with operator tables for a† and a (rectangular, A to A±1) behind the distributed operator; plain three-term Lanczos without reorthogonalization by default, so memory is a few vectors at any D. (b) Many pivots at once (several orbits and initial states) as a block, so the matvec runs at block-4 throughput. (c) J-resolved strength: a pivot from an initial state with J ≠ 0 mixes final J, so it is split with a Löwdin projector in J² (at most 2j+1 terms, cheap J± applications). (d) The lowest final states as eigenvectors (block Lanczos, computed once per A±1 system) with batched overlaps against all pivots, for resolved low-lying spectroscopy; the strength function gives the rest and the remainder of the sum rule. (e) For 0ħω initial states in psdpf: p removal and fp addition into the complete 1ħω⁻ space with the Lawson term from stage 6, reporting the spurious centre-of-mass share | Against stage 5b in sd: strength-function moments 0 to 2N − 1 and the resolved low-lying S match the dense all-states results to 1e-10; J-projected strength sums to the total. Cross-shell: total p-removal and fp-addition strength from 24Mg 0ħω equals the norm sum rule, with the spurious share reported; distributed strength functions match one GPU |
| 7. jj spaces | Same-species tables generated on the fly if they do not fit; jj production runs | A published jj44 or jj55 spectrum reproduced; jun45 or jj44 energies match KSHELL on the same `.snt` (KSHELL ships both) |
| Deferred | Non-Hermitian solver, time propagation, Intel and AMD GPUs |  |

**Validation set, fixed in stage 1 and reused at every gate**

- 20Ne, 24Mg, 28Si with USDB: full spectra by dense diagonalization where the dimension allows.
- One odd-A and one odd-odd sd-shell nucleus, to exercise half-integer M and non-zero ground-state J.
- 48Cr in the pf shell (M-scheme dimension about 2 x 10^6): the first case that stresses the on-the-fly path, gated against KSHELL in stage 3.
- spsdpf with FSU9 at 1ħω, negative parity: 20Ne (D = 26,600), 22Na (218,924), 24Mg (978,948) and 28Si (3,834,452). These are the stage 0 benchmark cases and the first psdpf regression cases. 33Al at 0ħω and 1ħω (119 and 23,842 states) has known CoSMo energies.
- Random-vector matvec comparisons, which catch phase and index errors that converged energies can hide. The references are generated from the stage-1 stored H at the start of stage 3.
- KSHELL on identical `.snt` input (`tests/test_kshell.py`): sd USDB 20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si; pf KB3G 44Ti, 46Ti; psdpf FSU9 33Al 0ħω⁺ and 1ħω⁻, 20Ne and 22Na 1ħω⁻. Dimensions, energies to 1e-8 MeV and J. The `.snt` files are converted from the repo's OXBASH files by KSHELL's `nushell2snt.py`, and every coupled matrix element is also compared with this code's own isospin-to-pn conversion.
- BIGSTICK ships a 25Mg USDB reference (`examples/sd/output/mg25ref.res`, ground state −94.40128 MeV) that is used directly. See "Prior art and code-code validation".

- CoSMo quirks found while validating: it parses interaction files with `std::stof`, which is single precision. Its `CoreQuanta` (`include/sm/SingleParticleStates.cxx`) sorts an empty range, so the Nħω reference configuration is the first N m-orbits in file order. That is harmless for spaces listed in ascending quanta, such as spsdpf, but differs from the true minimum otherwise. Some of its Davidson states stop unconverged at the iteration cap (24Mg USDB 3⁺₁, eigenvector error 0.21). Its M1 strengths are uniformly 2.5e-5 (relative) lower than ours and KSHELL's, a constant in its operator. `XSHLSF` requires the parent to have one nucleon more than the daughter (removal), and its `-of` flag does not parse. System names encode only nucleus, interaction, M, T and parity, so two runs of the same nucleus with different truncations in one directory share and overwrite one `.mbs` file; keep each truncation in its own directory.

**Order of risk**

Stages 1 and 2 are routine. Stage 3 is where phase conventions and jump-table bugs surface. Stages 4 and 5 carry the performance risk.

## Speedup against CoSMo: measured baseline and estimates

**Comparison policy (from Nov 24, 2026).** A speedup against KSHELL or CoSMo is quoted only when both codes stop on the same rule with the same tolerance and, where the codes allow it, the same block, basis and restart sizes; each number states those settings. Per-matvec rates are independent of the stopping rule and are compared directly. The end-to-end KSHELL comparisons of stage 4 below did not meet this (we stopped on the residual at 1e-8, KSHELL on the change of the eigenvalues at 1e-8, which needs fewer matvecs), so they understate our speedup; they were rerun in stage 5 with KSHELL's rule and settings (`tools/matched_bench.py`, `tools/matched_kshell_scale.json`); the matched numbers are in the next subsection and supersede the KSHELL end-to-end column of the stage-4 table.

The CoSMo numbers below are measured. The numbers for the new code are measured (stages 3 and 4, Nov 23, 2026); the original estimates are kept at the end of the section for comparison.

**What CoSMo does today (public repository, checked Nov 20, 2026)**

- Neither diagonalizer uses an on-the-fly matvec. Both build H once from the operator form (`PPMatrix`) and store it. `DEXHVJT` stores row-sparse rows (`PPMatrix2SparseMatrix`, `include/xsm/DEXHV.cxx:62`). `DEXHVJTcsb` stores compressed sparse blocks: the upper triangle only, at 12 bytes per stored nonzero (`PPMatrix2CSBBlk`, `include/xsm/DEXHVcsb.cxx:66`). Below `-l` (default 1000 states), both build a fully dense matrix and diagonalize it with Eigen.
- The choice depends on dimension only, not on the model space.
- On-the-fly evaluation is used in two places: to build the stored H, and in observables that never store a matrix (`OverlapNH` in `XSHLEMB` and `XSHLSF`). The search-and-atomic multiply `PPMatrix::TimesVectorSymmetric` exists but no diagonalizer calls it.
- Building H costs a generic operator application per basis state, a search of the full basis for each resulting ket, and a sorted container. That is the expensive step, and it is paid once per run.
- The basis is not factorized into proton and neutron parts.
- Davidson (`include/kdav/fsdavidson.cxx`) runs one matvec for each unconverged vector in every iteration, up to the block size. With 10 states, 400 iterations cost about 4,150 matvecs.
- `build.sh` and the Makefile pass `-std=c++17 -fopenmp` with no optimization level. OpenMP only: no MPI, no GPU.

**Measured: default build against optimized build**

Setup: spsdpf with FSU9, 1ħω, negative parity. `DEXHVJTcsb -n 10 -l 1` with the default 400-iteration cap. 16 OpenMP threads on an AMD EPYC 9654 node (amd24, one job per node type, nodes shared). The optimized build is `-O3 -march=x86-64-v3 -DNDEBUG` with g++ 14.3, in `~/cosmo/bin-O3`. Matvec times come from `bench-psdpf/csb_matvec_bench.cpp`, which builds H exactly as `DEXHVJTcsb` does and times 20 stored multiplies.

| | 22Na | 24Mg | 28Si (optimized only) |
| --- | --- | --- | --- |
| Dimension | 218,924 | 978,948 | 3,834,452 |
| Nonzeros of H (full matrix) | 7.6 x 10^7 (349 per row) | 4.5 x 10^8 (456 per row) | 2.2 x 10^9 (576 per row) |
| Stored H, CSB | 0.46 GB | 2.7 GB | 13.3 GB (15 GB peak) |
| Build H, default / optimized | 335 s / 159 s (2.1x) | 1961 s / 501 s (3.9x) | 2984 s |
| Davidson, 400 iterations, default / optimized | 268 s / 49 s (5.5x) | 1392 s / 305 s (4.6x) | about 1,500 s, projected from 4,150 matvecs |
| One stored matvec, default / optimized | 19.9 ms / 11.8 ms (1.7x) | 103 ms / 73 ms (1.4x) | 365 ms |
| Whole run, default / optimized | 643 s / 220 s (2.9x) | 3559 s / 857 s (4.2x) | about 75 min, projected |

What the numbers say:

- **The build flags are worth 3 to 4x end to end.** Most of the gain is outside the stored multiply: the stored multiply itself gains only 1.4 to 1.7x, while the Davidson vector operations, which take about 70% of Davidson time in the default build, become negligible. Adding `-O3` to `build.sh` and the Makefile is worth doing for current CoSMo users regardless of this project.
- **In the optimized build, Davidson time is almost all matvecs.** About 4,150 matvecs at 11.8 ms gives 49 s for 22Na, and at 73 ms gives 305 s for 24Mg, which matches the measured Davidson times.
- **Building H costs more than all 400 Davidson iterations.** It takes 1.2 to 2.4 µs per nonzero on 16 threads, against 0.16 ns per nonzero for a stored multiply, so one build costs as much as about 7,000 to 15,000 multiplies.
- **Costs per nonzero are flat with D.** From 22Na to 28Si (a factor of 17.5 in D and 29 in nonzeros), building H costs 1.2 to 2.4 µs per nonzero and a stored matvec costs 0.155 to 0.165 ns per nonzero. CoSMo's early progress estimate of 12 hours for the 28Si build was wrong; it took 50 minutes. Both costs scale with the nonzeros of H, which grow faster than D (349 to 576 per row).
- **Memory, not time, is CoSMo's limit.** 28Si needs 13.3 GB of stored H at D = 3.8 x 10^6. At the same 12 bytes per stored nonzero and about 600 or more per row, D = 10^8 needs about 400 GB and D = 10^9 about 4 TB or more.
- **Convergence caveat.** At 400 iterations only the lowest one to three states reach eigenvector errors below 1e-5, and the highest requested states stay at 1e-2 to 5e-2. Both builds do the same 400 iterations, so the comparison is fair, but production runs need more iterations. That shifts the total toward matvecs.

**Measured: stage-3 CPU kernel against KSHELL and CoSMo**

Same node type (AMD EPYC 9654, amd24, exclusive), 16 threads for every code, same `.snt` input for us and KSHELL (`tools/stage3_bench.py`). Times are per matvec on a block of 4 vectors; KSHELL's is its `operate` time per call in block mode (`n_block = 4`); CoSMo's is one stored multiply (one vector) from the stage-0 benchmark.

| Case | D | Tables (build, size) | Ours, block of 4 | KSHELL, block of 4 | CoSMo stored, 1 vector (x4) |
| --- | --- | --- | --- | --- | --- |
| 24Mg sd | 28,503 | 0.35 s, 3.5 MB | 3.6 ms | 9.5 ms | |
| 28Si sd | 93,710 | 0.06 s, 6.7 MB | 13.6 ms | 25.5 ms | |
| 48Cr kb3g | 1,963,461 | 0.75 s, 102 MB | 0.58 s | 0.71 s | |
| 24Mg 1ħω⁻ | 978,948 | 1.4 s, 131 MB | 0.30 s | 0.56 s | 0.073 s (0.29 s) |
| 28Si 1ħω⁻ | 3,834,452 | 3.2 s, 291 MB | 1.40 s | 2.18 s | 0.365 s (1.46 s) |

- **CPU matvec: parity with CoSMo's stored multiply, faster than KSHELL.** Per vector, 28Si 1ħω takes 0.35 s against CoSMo's 0.365 s (1.04x) and 24Mg 1ħω 0.075 s against 0.073 s (0.97x), without storing H. Against KSHELL on the same block of 4 the kernel is 1.2 to 2.6x faster. It sustains about 10 G multiply-adds per second on 16 threads in every case, so it is compute-bound by the gather, not by table size.
- **Setup: about 1000x.** Tables for 28Si 1ħω take 3.2 s (291 MB) against CoSMo's 2984 s and 13.3 GB to build the stored H.
- **Where the time goes** (stage 4 targets): the pn gather dominates (81% of the multiply-adds for 24Mg 1ħω, 75% for 48Cr; pp and nn split the rest evenly); the kernel uses no symmetry and reads `x` with the vector index innermost, which suits a GPU warp but strides memory on the CPU. Coarser tasks (the task list is the largest table) and the gather / dense V multiply / gather reorganization are the first experiments.

**Measured: like-for-like against KSHELL (Nov 25, 2026)**

Both codes read the same `.snt` file and stop on KSHELL's rule (the wanted eigenvalues change by less than tol between iterations) with the same tolerance and the same block, basis (`max_lanc_vec`) and restart (`n_restart_vec`) sizes, unless a row says otherwise. KSHELL runs on AMD EPYC 9654 nodes (the H200 nodes' CPU). Times are end to end, interaction file to J.

One GPU, KSHELL's stage-3 settings (block 4, 60 vectors, 15 kept, tol 1e-8):

| Case | Ours, one A100 | KSHELL, 16 threads | KSHELL, 192 threads | Speedup vs 16 / 192 threads |
| --- | --- | --- | --- | --- |
| 48Cr kb3g (D = 1.96 M) | 5.6 s, 408 matvecs | 87.9 s, 412 matvecs | 28.0 s | 16x / 5.0x |
| 24Mg spsdpf 1ħω⁻ (D = 0.98 M) | 5.1 s, 872 | 163.8 s, 1060 | 41.7 s | 32x / 8.2x |
| 28Si spsdpf 1ħω⁻ (D = 3.83 M) | 21.1 s, 960 | 661.4 s, 1100 | 167.5 s | 31x / 7.9x |

Energies agree with KSHELL to 1e-8 MeV. Under the same rule our solver needs slightly fewer matvecs than KSHELL. The H200 numbers are pending.

Multi-GPU, against KSHELL on a full 192-core node, tol 1e-10, 80 vectors, 15 kept (KSHELL single-vector Lanczos; matvecs counted per vector):

| Case | D | KSHELL | Ours, 4x H200, block 1 | Ours, 4x H200, block 4 |
| --- | --- | --- | --- | --- |
| 24Mg spsdpf 1-3ħω⁻ | 2.06 x 10^8 | 8433 s (8122 s solve, 698 matvecs) | 662 s (451 s, 687): **12.7x** | 644 s (427 s, 1936): **13.1x** |
| 52Fe kb3g | 1.10 x 10^8 | 1110 s (1057 s, 257) | 78 s (71 s, 256): **14x** | 67 s (59 s, 560): **17x** |
| 54Fe kb3g | 3.45 x 10^8 | 3668 s (3559 s, 290) | not run | 221 s (202 s, 524): **17x** |

- All 10 energies agree with KSHELL to within the 6 printed decimals (under 5e-7 MeV) and all J are identical; the 1e-8 comparison against KSHELL's float64 energies is the slow multi-GPU test (pending on the queue).
- Block 1 matches KSHELL's setting exactly (same matvec count to within 1%). Block 4 needs 2 to 3x more vector products under this rule, but each costs a third as much, so it comes out 3 to 16% faster.
- Our time includes building the operator tables on the host: 209 s for 24Mg 1-3ħω⁻ (a third of the run), 7 s for 52Fe and 17 s for 54Fe.

**Measured: stage-4 GPU kernel (Nov 23, 2026, after the optimization pass below)**

One GPU against the CPU codes on AMD EPYC 9654 nodes (the H200 nodes' CPU), 16 threads and the full 192-core node. Same `.snt` input and tolerance 1e-8 for all codes (`tools/stage4_bench_*.json`, `tools/ab_bench_*.json`, `tools/stage3_bench_{t16,t16_28si,fullnode}.*`). GPU matvec times are the interleaved A/B medians at full clock (H200 1980 MHz, A100 1410 MHz).

Matvec on a block of 4 vectors:

| Case | H200 | A100 | Ours, CPU 16 / 192 threads | KSHELL 16 / 192 threads | CoSMo stored (x4, 16 threads) |
| --- | --- | --- | --- | --- | --- |
| 48Cr kb3g (D = 1.96 M) | 15.6 ms | 28.9 ms | 0.61 / 0.15 s | 0.73 / 0.097 s | |
| 24Mg 1ħω⁻ (D = 0.98 M) | 7.3 ms | 12.4 ms | 0.31 / 0.076 s | 0.56 / 0.056 s | 0.29 s |
| 28Si 1ħω⁻ (D = 3.83 M) | 32.2 ms | 60.7 ms | 1.42 / 0.38 s | 2.18 / 0.23 s | 1.46 s |

End to end, 10 states, from the interaction file to J (GPU: tables on the host, Lanczos and J on the device):

| Case | H200 | A100 | Ours, CPU 16 / 192 threads | KSHELL 16 / 192 threads | CoSMo optimized, 16 threads |
| --- | --- | --- | --- | --- | --- |
| 48Cr kb3g | 3.0 s | 5.1 s | 122 / 69 s | 88 / 28 s | |
| 24Mg 1ħω⁻ | 3.4 s | 5.2 s | 124 / 59 s | 164 / 42 s | 857 s (400 iterations, upper states unconverged) |
| 28Si 1ħω⁻ | 13.9 s | 24.3 s | 607 / 317 s | 661 / 168 s | about 75 min projected |

- The KSHELL end-to-end columns above stop on a different rule than ours (its eigenvalue change against our residual), so they understate the speedup; the matched numbers are in the previous subsection.
- **One H200 against 16 cores:** 39 to 76x per matvec and 30 to 48x end to end against our CPU kernel and KSHELL; against CoSMo's stored multiply 45x per matvec, and about 250x end to end for 24Mg 1ħω (about 1000x against the default CoSMo build; CoSMo's 857 s includes its 501 s H build and stops before all states converge).
- **One H200 against a full 192-core node:** 9.5 to 12x end to end against KSHELL (6 to 8x per matvec), 17 to 23x against our CPU kernel. Our Numba kernel scales only 3.7x from 16 to 192 threads, where KSHELL scales 9.5x; the CPU path is not a target (the memory layout is chosen for the GPU), so this stays a known gap.
- **Device memory:** the 28Si 1ħω solve peaks at 3.8 GB (299 MB of tables, the rest Lanczos vectors at 60 x 8 bytes per state), about 1 KB per basis state. At that rate an H200 holds a 10-state solve of about 1.4 x 10^8 states; a 3-vector strength-function run, at about 100 bytes per state, about 10^9.
- **Block size and layout:** per vector, larger blocks are cheaper (about 1.5x from 4 to 16 vectors with the original kernel), but Lanczos needs 2 to 3x more matvecs at block 8 or 16, so block 4 is fastest end to end. The interleaved vector layout gains at most 6% on the A100 and loses on the H200, so the (nvec, D) ABI layout stays.
- **Where the time goes in a solve:** for 28Si 1ħω on the H200 (Nsight Systems, original kernel) the GPU is busy 11.7 of 12.3 s; the matvec kernel is 91% of it, the Lanczos dense algebra (cuBLAS) about 1 s, host-device transfers under 0.1 s.

**GPU kernel optimization (Nov 23, 2026)**

Nsight Compute on 28Si 1ħω (H200) showed the original kernel limited by instruction issue and latency, not memory bandwidth: DRAM throughput 6% of peak, L1 and L2 hit rates 76% and 80%, 2.5 instructions issued per cycle, about 110 warp instructions per pn entry step (of which 4 were the useful multiply-adds), 41% occupancy capped by 70 registers per thread, and half of the stall cycles waiting on L1 loads with too few warps to hide them. Variants were compiled side by side and timed in one job; the final choice was confirmed by an interleaved A/B run (alternating kernels after a 10 s warm-up, 10 rounds, spread under 0.5%):

| Change | H200 (48Cr, 24Mg 1ħω, 28Si 1ħω) | A100 | Kept |
| --- | --- | --- | --- |
| Load each neutron jump entry once per task (loops swapped) | 1.06 to 1.09x | 1.09 to 1.12x | No (superseded) |
| Pack index and label into one 64-bit load | 1.08x | 1.07 to 1.09x | Yes |
| Heaviest work items first | 0.96 to 1.03x | 0.92 to 0.96x | No |
| Lean inner loop: 32-bit offsets in a block, per-vector base pointers, identity cases hoisted, branch-free signs, FMA | 1.17 to 1.19x | 1.28 to 1.33x | Yes |
| Lean + packed + register cap (launch bounds: 256 threads, at least 3 blocks per SM on Hopper, 4 on Ampere) | **1.56 to 1.59x** | **1.57 to 1.63x** | Yes (default) |

- After the change Nsight Compute counts 18% fewer instructions (17.9 against 21.9 billion), 80 registers per thread and 35% occupancy at 256 threads; DRAM throughput is still 6% of peak. Under the profiler's fixed base clocks and cache flushing the kernel is only 1.11x faster (40.3 against 44.8 ms); at production clocks the interleaved A/B gives 1.56 to 1.63x. The gap is not fully understood; the A/B number is the one that applies to runs.
- The register cap spills for blocks wider than 4 vectors (3 to 6x slower at 8 or 16), so it applies only up to 4 vectors; wider blocks use the uncapped 128-thread launch.
- Throughput is now 440 G multiply-adds/s on the H200 and 234 on the A100 for 28Si 1ħω. The kernel is still issue- and latency-bound at about 6% of DRAM bandwidth, so remaining gains are in instruction count and occupancy (fewer registers), not in bytes. A dense coupling-multiply path for small dense blocks was not tried; the profile did not point at it.
- Packed jump entries replace the separate index and label arrays on the device (tables 299 MB for 28Si 1ħω, against 293 MB before); the host table format and the CPU kernel are unchanged.

**Estimated before stages 3 and 4 (kept for comparison)**

| Comparison | Estimate | Basis |
| --- | --- | --- |
| Setup: jump tables against CoSMo's H build | Measured: about 1000x (3.2 s against 2984 s for 28Si 1ħω) | Jump tables scale with the single-species dimensions, not with the nonzeros of H |
| CPU matvec, same cores | Measured: 0.97 to 1.04x (24Mg, 28Si 1ħω) | 0.16 ns per CoSMo nonzero for both; the kernel recomputes H from tables instead of streaming it |
| One H200 against CoSMo on 16 to 32 cores, per matvec | Measured: 45x (28Si 1ħω, 16 cores) | CoSMo's stored multiply streams about 40 GB/s of matrix. An H200 has 4.8 TB/s, and an irregular gather typically reaches 10 to 30% of that, while reading fewer bytes per nonzero than a stored matrix |
| 24Mg 1ħω end to end, one H200 against optimized CoSMo (857 s) | Measured: about 250x (3.4 s) | Setup of 10 to 60 s, plus 4,150 matvecs at 2 to 9 ms each |
| Same, against default CoSMo (3559 s) | Measured: about 1000x | As above |
| Memory | No stored H | 24Mg stores 2.7 GB of H. The new code holds vectors and tables only, which is what reaches 10^9 states |

What would change these estimates:

- Stage 3 measured the CPU kernel at 0.16 ns per CoSMo nonzero, the same as the stored multiply, so the CPU path is a memory and setup win at no matvec cost.
- Many small blocks in heavily truncated psdpf spaces lower GPU efficiency. Stage 4 measures this on 24Mg and 28Si 1ħω.
- No speedup is claimed from the eigensolver. Davidson and block Lanczos need comparable numbers of matvecs.

**Reproducing**

`bench-psdpf/bench.sb` runs `DEXHVJTcsb` and the matvec benchmark for given cases and builds, and `bench-psdpf/matvec_only.sb` runs the matvec benchmark alone. The system XMLs and bases are in `bench-psdpf/`, and the per-run logs are in `bench-psdpf/runs/`.

## Prior art and code-code validation

Checked Nov 20, 2026 from the public repositories, read only, nothing built. Neither KSHELL nor BIGSTICK has a public GPU implementation: a search for OpenACC, OpenMP target offload, CUDA and HIP across all branches, the full history and the active forks found nothing. The GPU work that does exist in nuclear CI is MFDn (OpenACC, papers listed in the sources) and Shimizu's Monte Carlo shell model on H100 (a 2025 talk), not KSHELL.

| | KSHELL | BIGSTICK |
| --- | --- | --- |
| Public source | No official repository. Official tarballs (v4, 2023-07) on the KSHELL site; maintained fork GaffaSnobb/kshell (v4, last commit 2025-10) | cwjsdsu/BigstickPublick, version 8.0.0 (master tip 2026-07) |
| GPU | None in code | None in code; the Perlmutter build target is CPU only |
| License | Unclear: GPLv3 in the CPC paper, "academic use only" on the site, no license file | MIT (LLNS and SDSU) |
| Basis | Blocks of (proton partition, neutron partition, Mp); each block a dense proton x neutron matrix | Proton and neutron sectors by (Jz, parity, W); each proton sector lists its conjugate neutron sectors |
| pn matvec | One-body jump lists per species, then `lwf(p,n) += V(ik,jl) rwf(p',n')` (`bridge_partitions.F90`) | Double loop over proton x neutron one-body jumps, element `hmatpn(cpnpair + dpnpair)` (`bapplyhlibOMP.f90`) |
| Multi-vector | Up to 64 vectors per pass (`bp_block.F90`) | Block-Lanczos variants (`bapplyhlibOMP_block.f90`) |
| Write conflicts | Threads over partition tasks | Owner-computes: each thread owns a contiguous output range and skips writes outside it, no atomics |
| MPI distribution | 2-D rank grid; the input vector moves around a ring (`shift_mpi_*`), partial results reduced | Vector split into fragments of contiguous sectors (default 500 M states); needs nproc ≥ nfragments² |
| Precision | FP64 | FP32 Lanczos vectors and pn matrix elements by default |
| Interaction input | `.snt` (pn formalism); NuShellX converter `nushell2snt.py` | OXBASH/NuShell `.sps` + `.int` (iso or pn), MFDn TBME files; no `.snt` |
| Nħω truncation | Yes, through `gen_partition.py` into the `.ptn` file; Lawson term via `beta_cm` | Yes, W truncation with a maximum excitation |
| Observables | Lanczos strength (E1, E2, M1, GT and others), transitions, spectroscopic factors, OBTD/TBTD | Lanczos strength, one-body densities, occupations; spectroscopic factors need the companion code Rhodium |
| psdpf interactions shipped | None (closest: ysox for psd, sdpf-m, sdpf-mu) | None |
| Reference outputs | Sparse (one 20Ne USDA level list in an older fork) | `examples/sd/output/` (25Mg USDB, densities, strengths) |

**What this means for the design**

- Both codes use the factorization in this plan: proton x neutron blocks, one-body jump lists per species, and a pn term built as an outer product. That supports the core design; the new parts are the GPU kernel, the Python solver layer and the observables interface.
- BIGSTICK's owner-computes thread ranges are the CPU form of contract item 2 (gather, no atomics). Its "opbundles" (operator type, sector pair, jump range, split by measured cost) are the same idea as the task list here, and its cost-based splitting is worth copying for GPU load balance.
- KSHELL's ring shift of the input vector is the closest published precedent for the chunked exchange in the distribution section. BIGSTICK's fragment scheme is the alternative, and its nproc ≥ nfragments² requirement is a cost to avoid. Stage 5 should compare the ring order with the per-rank chunk order described above.
- KSHELL's 64-vector blocking confirms that putting the multi-vector axis inside the kernel pays off.

**Using them as oracles**

- BIGSTICK reads OXBASH-format `.int` files, the same format as CoSMo's interaction library (`interactions/spsdpf/fsu9/*.int`). It is likely, but not yet verified, that FSU and WBP run in BIGSTICK with only a new `.sps` file giving the W (ħω) value of each orbit.
- KSHELL needs `.snt` files. `tests/data/kshell/make_snt.py` converts the repo's OXBASH files with KSHELL's own `nushell2snt.py`. FSU9 sums six files with different mass scaling while a `.snt` has one mass factor, so it gets one file per mass number. `nushell2snt.py` reads exactly the declared number of TBMEs while CoSMo reads them all and warns: `fp/kb3g.int` declared 194 and listed 195, so the converter silently dropped p1/2² J=1 T=0 (−0.674 MeV); KSHELL's shipped `kb3g.snt` includes the element. The header is fixed in this repository (Nov 22, 2026), and the script still checks every file's count and passes the converter a corrected copy if one is off.
- KSHELL's log prints energies to 5–6 decimals, but the `.wav` header stores them as float64 (`neig`, `mtotal`, eigenvalues, 2J as a raw stream), which is what the 1e-8 MeV comparison uses. Built outside the repo with `tools/kshell/build_kshell.sh` (pinned commit 41ea03a, conda gfortran 14.3, OpenMP).
- The Nħω conventions must be checked before comparing truncated spaces: KSHELL counts relative to the lowest configuration, BIGSTICK uses W relative to the orbit assignments, and CoSMo uses its own `hwrejection`. A matching dimension for the same nucleus and truncation is the first check.
- BIGSTICK defaults to FP32 vectors and matrix elements, so comparisons with it are good to about 1e-5 relative unless it is built for FP64. CoSMo and KSHELL are FP64 and support the 1e-8 MeV gates.
- Both build with gfortran or Intel Fortran plus LAPACK (BIGSTICK's MPI build needs `mpi_f08` bindings). KSHELL is built on ICER (Nov 22, 2026); BIGSTICK is not, and its FP32 default makes it a weaker oracle than KSHELL.

## Risks and open questions

The largest technical risk is the cost of exchanging source blocks between GPUs; the largest non-technical one is licensing.

| Risk | Consequence | Mitigation |
| --- | --- | --- |
| Source-block exchange dominates the multi-GPU matvec | Poor scaling past one GPU | Order blocks by proton sub-block; chunked exchange with an accumulating kernel; count the remote fraction in stage 2 and measure the exchange in stage 5 before multi-node work |
| Each rank needs most of x | Per-GPU memory does not grow with the GPU count | Chunked exchange: each rank holds its own x and y plus one receive buffer |
| Same-species two-body tables grow too large in jj spaces | Tables no longer fit on device | Generate pp and nn jumps on the fly from bit operations inside the kernel, behind the same ABI |
| Table construction in Python is slow for 10^5 or more partitions | Setup time rivals solve time | Numba for all construction; cache tables in HDF5 keyed by model space and truncation |
| V100 nodes need an older CUDA than the newer cards | Two CuPy builds to maintain | Stage 0b settles it; unverified until then |
| Mixed CPU instruction sets across ICER nodes | Illegal-instruction crashes from cached native code | Numba compiles per node; key any on-disk cache by CPU model |
| J contamination over long Lanczos runs | Wrong J labels, slow convergence | J² check at every restart, re-filter on drift |
| Center-of-mass contamination in truncated psdpf | Spurious states in spectra and E1 strength | Lawson term plus reported center-of-mass expectation values |
| CoSMo is GPL v3 | Code derived from its source would carry the GPL | Implement from published algorithms; decide the project license before any porting. Not legal advice |
| KSHELL license is unclear (GPLv3 per the CPC paper, "academic use only" per its site, no license file in any repository) | Reusing its code is legally unclear | Use KSHELL only as a numerical oracle and as a published algorithm description. BIGSTICK is MIT and can be read freely, with attribution if anything is adapted |
| Interaction files carry their own terms (the FSU files state distribution terms in their headers) | Redistributing converted files may be restricted | Convert interaction files locally for validation; do not ship them without checking their terms |

**Open questions**

- [x] First production target: psdpf with Nħω truncation. jj spaces come after (stage 7).
- [ ] Which jj space and nucleus comes first after psdpf? It fixes the largest D and the table sizes for stage 7.
- [ ] Which psdpf truncation: 0+1 ħω only, or higher? 1ħω fits on one GPU for the sd-shell nuclei measured; 2ħω is what makes stage 5 necessary.
- [x] Is there a CoSMo version that runs Davidson with an on-the-fly matvec? No: neither the public repository nor any other known version does, so the stored path is the baseline.
- [x] Do KSHELL or BIGSTICK have a public GPU path? No (checked Nov 20, 2026; see "Prior art and code-code validation"). The reach argument for this code stands.
- [ ] MFDn has published OpenACC GPU work (arXiv:2109.00485, arXiv:2110.10765), but it is a no-core code. Can it run valence-space psdpf with an empirical interaction such as FSU, and is it available to us? If both, it is the one GPU comparison point.
- [ ] Is CoSMo XML output compatibility needed, or only reading its inputs?
- [ ] What license should the new code carry?
- [x] How much H200 time is realistically available? Enough for 4x and 8x H200 nodes; starts wait hours to days. Runs at D = 10^9 use one 8x H200 node (the basis must fit on the devices).

## Sources

- [CoSMo repository](https://github.com/alvolya/cosmo): source read for the matvec and build analysis.
- [ICER cluster resources](https://docs.icer.msu.edu/Cluster_Resources/): node types and memory.
- [Thick-restart block Lanczos method for large-scale shell-model calculations](https://arxiv.org/pdf/1902.02064): KSHELL on-the-fly matvec and partition structure.
- [BIGSTICK: a flexible configuration-interaction shell-model code](https://arxiv.org/pdf/1801.08432): factorized on-the-fly algorithm.
- [CuPy v14 release notes](https://www.preferred.jp/en/news/pr20260219): current CuPy status.
- [KSHELL site](https://sites.google.com/alumni.tsukuba.ac.jp/kshell-nuclear/) and [GaffaSnobb/kshell](https://github.com/GaffaSnobb/kshell): KSHELL v4 source, read for the prior-art survey.
- [BigstickPublick](https://github.com/cwjsdsu/BigstickPublick): BIGSTICK 8.0.0 source, read for the prior-art survey.
- [MFDn LOBPCG with OpenACC](https://arxiv.org/abs/2109.00485) and [OpenMP versus OpenACC offload in MFDn](https://arxiv.org/abs/2110.10765): existing GPU work in nuclear CI.
