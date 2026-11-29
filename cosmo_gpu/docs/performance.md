# Performance

Measured on AMD EPYC 9654 CPU nodes and NVIDIA H200 (141 GB) and A100 (80 GB) GPUs, up to 8
H200 in one node; KSHELL and this code read the same interaction files. Speedups are quoted only
when both codes stop on the same rule and tolerance.

## One GPU against KSHELL

10 states, end to end from the interaction file to $J$. Both codes stop when the energies
change by less than $10^{-8}$ (KSHELL's rule), with block 4, 60 Lanczos vectors and 15 kept.

| Case | $D$ | One H200 | One A100 | KSHELL, 16 cores | KSHELL, 192 cores |
| --- | --- | --- | --- | --- | --- |
| 48Cr KB3G | $1.96\times10^6$ | 3.3 s | 5.6 s | 88 s | 28 s |
| 24Mg spsdpf 1ħω⁻ | $9.8\times10^5$ | 3.3 s | 5.1 s | 164 s | 42 s |
| 28Si spsdpf 1ħω⁻ | $3.83\times10^6$ | 11.9 s | 21.1 s | 661 s | 168 s |

One H200 is 26–56× faster than KSHELL on 16 cores and 8–14× faster than KSHELL on a full
192-core node; one A100 is 16–32× and 5–8× faster.

## Several GPUs against a KSHELL node

Both codes on KSHELL's rule at $10^{-10}$, 80 Lanczos vectors, 15 kept; 4 H200 at block 4
against KSHELL on a full 192-core node, end to end:

| Case | $D$ | KSHELL, 192 cores | 4× H200 | Speedup |
| --- | --- | --- | --- | --- |
| 24Mg spsdpf 1–3ħω⁻ | $2.06\times10^8$ | 8,433 s | 644 s | 13× |
| 52Fe KB3G | $1.10\times10^8$ | 1,110 s | 67 s | 17× |
| 54Fe KB3G | $3.45\times10^8$ | 3,668 s | 221 s | 17× |

The times include building the tables on the CPU (209 s of the 644 s for 24Mg).

## Against CoSMo

CoSMo builds $H$ once and stores it; its Davidson solver stops on its own rule, so end-to-end
times are not like for like. The rule-independent comparisons, for 28Si `spsdpf` 1ħω⁻
($3.8\times10^6$ states), CoSMo on 16 cores:

- **One multiplication** by $H$ (4 vectors): 1.46 s in CoSMo, 32 ms on one H200: **45×**.
- **Setup:** CoSMo builds and stores $H$ in 50 min (13.3 GB); this code's tables take 2.7 s:
  about **1,000×**.
- **Memory:** no stored $H$. At CoSMo's rate, $10^8$ states would need about 400 GB and $10^9$
  about 4 TB.

End to end, 24Mg 1ħω⁻ (10 states) takes 3.4 s on one H200 against 857 s for CoSMo, about 250×,
but this is not like for like: CoSMo stops on its own Davidson rule with states 2 to 10
unconverged.

## Multi-GPU scaling

One node of H200s, one multiplication of a block of 4 vectors:

| Case | $D$ | 4 GPUs | 8 GPUs | 8 against 4 |
| --- | --- | --- | --- | --- |
| 22Na spsdpf 1–3ħω⁻ | $4.8\times10^7$ | 164 ms | 99.6 ms | 1.65× |
| 24Mg spsdpf 1–3ħω⁻ | $2.1\times10^8$ | 827 ms | 506 ms | 1.63× |
| 52Fe KB3G | $1.1\times10^8$ | 383 ms | 227 ms | 1.69× |
| 54Fe KB3G | $3.5\times10^8$ | 1.42 s | 0.87 s | 1.64× |
| 56Ni GXPF1A | $1.09\times10^9$ | 5.48 s | 3.17 s | 1.73× |

The exchange between GPUs is hidden behind the computation; on 8 GPUs the matvec sustains 2.0 to
2.4 × 10¹² multiply-adds per second.

## Largest runs

56Ni in the full pf shell with GXPF1A ($D = 1.09\times10^9$, 10 states; see
{doc}`tutorials/05-multi-gpu`):

| GPUs | Start | Block, ncv | Matvecs | Time | Peak per GPU |
| --- | --- | --- | --- | --- | --- |
| 8 H200 | warm | 4, 60 | 732 | 673 s end to end | 98 GB |
| 4 H200 | cold (random) | 2, 36 | 516 | 1,096 s solve | 104.7 GB |
