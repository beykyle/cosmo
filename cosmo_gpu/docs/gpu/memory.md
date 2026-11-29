# Memory and capacity

Vectors set the ceiling. One FP64 vector costs 8 GB per $10^9$ basis states; the operator
tables are small by comparison (see {doc}`../physics/operator-tables`).

## What a solve holds on the device

An eigenvalue solve keeps on the device:

- the operator tables (uploaded once; 299 MB for 28Si spsdpf 1ħω⁻ with packed jump entries,
  under 2 GB for 56Ni in the full pf shell);
- the Lanczos basis, $n_\mathrm{cv}$ vectors (60 for 10 states at the default sizes);
- the working blocks: matvec output, scratch, the warm-start block and orthonormalization
  temporaries;
- on several GPUs, three receive buffers of $b$ vector shards for the ring exchange.

Measured: the 28Si 1ħω⁻ solve peaks at 3.8 GB (299 MB of tables, the rest Lanczos vectors),
about 1 KB per basis state. At that rate one H200 (141 GB) holds a 10-state solve of about
$1.4\times10^8$ states, and a three-vector strength-function run, at about 100 bytes per state,
about $10^9$. 56Ni ($D = 1.09\times10^9$, 60 vectors) peaks at 98 GB per GPU on 8 H200; at
those settings it does not fit on 4.

`cosmo-gpu plan` predicts the memory per GPU of a run, and the setting that fits on a given
number of GPUs, before the run and without a GPU (see {doc}`../user-guide/plan`): for 56Ni on 8
H200 it predicts 106 GB per GPU against the 98 GB measured.

A multi-GPU run checks the fit right after the tables are uploaded, counting the basis shard,
the working blocks and the ring buffers, and stops on every rank with the number of GPUs it
needs if they do not fit. There is no host-memory or NVMe fallback: on the 8× H200 nodes the
host has less memory than the devices combined.

## Capacity per device

The largest $D$ with three working vectors on the device (the strength-function case), using
75% of device memory and leaving the rest for tables. The multi-GPU rows assume the chunked
ring exchange (each GPU holds only its share of $x$ and $y$ plus receive buffers). Hardware as
on MSU ICER.

| Node type | Device memory | Largest $D$, 3 vectors on device | Host RAM |
| --- | --- | --- | --- |
| 1× V100 or V100S | 32 GB | $1.0\times10^9$ | 178 to 367 GB |
| 1× A100 PCIe | 40 GB | $1.2\times10^9$ | 256 GB |
| 1× L40S | 48 GB | $1.5\times10^9$ | 768 GB |
| 1× A100 SXM | 80 GB | $2.5\times10^9$ | 512 GB |
| 1× H200 | 141 GB | $4.4\times10^9$ | 768 GB |
| 4× H200 | 564 GB | $1.8\times10^{10}$ | 768 GB |
| 8× H200 | 1128 GB | $3.5\times10^{10}$ | 768 GB |
| CPU only, EPYC 9654 | none | 2.3 TB holds 28 vectors at $10^{10}$ | 768 GB to 2.3 TB |

Eigenstates need the retained Krylov basis as well: with about 100 retained vectors,
$D = 10^{10}$ needs about 8 TB, beyond both the device memory of an 8× H200 node (1.1 TB) and
its host RAM. The practical single-node eigenstate limit is therefore about 1 to
$2\times10^9$ states, with the basis on the devices.

## Host memory for the tables

Every rank builds the operator tables on the host before uploading them. Peak host memory
(`tools/capacity.py`):

| Case | $D$ | Tables | Build (CPU) | Peak host RSS |
| --- | --- | --- | --- | --- |
| 20Ne spsdpf 1–3ħω⁻ | $7.0\times10^6$ | 1.6 GB | 40 s (incl. JIT) | 3.7 GB |
| 22Na spsdpf 1–3ħω⁻ | $4.8\times10^7$ | 5.3 GB | 77 s | 11 GB |
| 24Mg spsdpf 1–3ħω⁻ | $2.1\times10^8$ | 12.6 GB | 197 s | 26 GB |
| 26Al spsdpf 1–3ħω⁻ | $5.7\times10^8$ | 23.0 GB | 417 s | 49 GB |
| 28Si spsdpf 1–3ħω⁻ | $1.03\times10^9$ | 33.5 GB | 690 s | 90 GB |
| 52Fe pf | $1.1\times10^8$ | 0.8 GB | 6.5 s | 1.5 GB |
| 54Fe pf | $3.5\times10^8$ | 1.5 GB | 17 s | 3.1 GB |

Single-major-shell spaces such as pf need little; for psdpf at 3ħω the host table build of each
rank is the largest host cost.

## Practical limits

- **Strength functions** (three vectors): up to a few times $10^9$ states on one multi-GPU
  node.
- **Eigenstates**: about 1 to $2\times10^9$ on one 8× H200 node (56Ni, 10 states, 98 GB per
  GPU).
- **Dense all-states solves**: $D$ up to about 60,000 (see {doc}`dense`).
- **cuBLAS long rows**: a vector shard of 4 ranks at $D = 1.09\times10^9$ has
  $2.7\times10^8$ doubles, and cuBLAS DGEMM against 20 or more such rows fails (the row offset
  times stride exceeds $2^{32}$ elements). The CuPy backend therefore splits its products into
  row groups whose largest offset stays below $2^{31}$ and column chunks of $2^{26}$; normal
  sizes still take one call.
