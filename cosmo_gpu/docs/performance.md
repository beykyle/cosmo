# Performance

cosmo_gpu follows KSHELL's block thick-restart Lanczos method {cite:p}`kshell`, ported to GPUs,
with the Hamiltonian applied on the fly from small tables. CoSMo instead diagonalizes a stored
Hamiltonian with the Davidson method {cite:p}`cosmo`. All runs below used AMD EPYC 9654 CPU
nodes and NVIDIA H200 or A100 GPUs.

## Against CoSMo

Ten states of 24Mg and 28Si in the `spsdpf` space with FSU at 1ħω⁻:

| | 24Mg, CoSMo | 24Mg, cosmo-gpu | 28Si, CoSMo | 28Si, cosmo-gpu |
| --- | --- | --- | --- | --- |
| Basis dimension | 978,948 | | 3,834,452 | |
| Peak memory | 3.51 GB | 1.04 GB (3.4× less) | 15.0 GB | 3.83 GB (3.9× less) |
| End-to-end time | 856.9 s | 3.45 s (248×) | {{SI28_COSMO_TIME}} | 13.9 s ({{SI28_TIME_RATIO}}) |
| Time per matvec | 73.4 ms | 2.26 ms (32×) | 365 ms | 9.32 ms (39×) |
| Number of matvecs | ≈4,150 | 948 (4.4× fewer) | {{SI28_COSMO_MATVECS}} | 1,188 ({{SI28_MATVEC_RATIO}}) |

CoSMo: optimized build (-O3), 16 threads on an AMD EPYC 9654, peak host memory; its matvec count
is its Davidson time divided by its time per matvec. cosmo-gpu: one H200, end to end including
the table build, peak device memory; time per matvec is the solve time divided by the matvec
count.

## One GPU against KSHELL

Ten states, end to end, with the same convergence settings in both codes:

| Case | $D$ | One H200 | One A100 | KSHELL, 16 cores | KSHELL, 192 cores |
| --- | --- | --- | --- | --- | --- |
| 48Cr KB3G | $1.96\times10^6$ | 3.3 s | 5.6 s | 88 s | 28 s |
| 24Mg spsdpf 1ħω⁻ | $9.8\times10^5$ | 3.3 s | 5.1 s | 164 s | 42 s |
| 28Si spsdpf 1ħω⁻ | $3.83\times10^6$ | 11.9 s | 21.1 s | 661 s | 168 s |

One H200 is 8–14× faster than KSHELL on a full 192-core node.

## Several GPUs against a KSHELL node

Ten states, end to end, on 4 H200 against KSHELL on a full 192-core node:

| Case | $D$ | KSHELL, 192 cores | 4× H200 | Speedup |
| --- | --- | --- | --- | --- |
| 24Mg spsdpf 1–3ħω⁻ | $2.06\times10^8$ | 8,433 s | 644 s | 13× |
| 52Fe KB3G | $1.10\times10^8$ | 1,110 s | 67 s | 17× |
| 54Fe KB3G | $3.45\times10^8$ | 3,668 s | 221 s | 17× |

## Multi-GPU scaling

Time for one multiplication of a block of 4 vectors on one node of H200s:

| Case | $D$ | 4 GPUs | 8 GPUs | 8 against 4 |
| --- | --- | --- | --- | --- |
| 22Na spsdpf 1–3ħω⁻ | $4.8\times10^7$ | 164 ms | 99.6 ms | 1.65× |
| 24Mg spsdpf 1–3ħω⁻ | $2.1\times10^8$ | 827 ms | 506 ms | 1.63× |
| 52Fe KB3G | $1.1\times10^8$ | 383 ms | 227 ms | 1.69× |
| 54Fe KB3G | $3.5\times10^8$ | 1.42 s | 0.87 s | 1.64× |
| 56Ni GXPF1A | $1.09\times10^9$ | 5.48 s | 3.17 s | 1.73× |

The exchange of vectors between GPUs is hidden behind the computation.
