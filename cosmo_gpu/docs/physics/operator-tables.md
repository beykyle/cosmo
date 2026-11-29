# Solving without storing H

CoSMo builds the whole Hamiltonian matrix once and keeps it in memory for every multiply: 13 GB
of stored nonzeros for 28Si spsdpf 1ħω⁻ ($D = 3.8\times10^6$), and at the same 12 bytes per
nonzero and 600 or more nonzeros per row, about 400 GB at $D = 10^8$ and 4 TB at $10^9$.
KSHELL {cite:p}`kshell`, BIGSTICK and cosmo_gpu never build it. They keep small per-species
tables and recompute the action of $H$ on every multiply. The tables scale with the
single-species dimensions, not with $D$, which is why they fit on a GPU when $H$ itself would
need terabytes.

## Three kinds of terms

A basis state is a proton determinant times a neutron determinant, and the vector is a list of
dense $d_p\times d_n$ blocks (see {doc}`mscheme`). $H$ splits into three parts:

| Part | Acts on | Per block | Share of the multiply-adds (24Mg 1ħω⁻) |
| --- | --- | --- | --- |
| pp (and proton single-particle energies) | protons, neutrons spectators | $w_{B'} \mathrel{+}= H_{pp}\, v_B$ | 9% |
| nn (and neutron single-particle energies) | neutrons, protons spectators | $w_{B'} \mathrel{+}= v_B\, H_{nn}^T$ | 9% |
| pn | both | factorized, below | 81% (75% for 48Cr) |

The proton-neutron part is a sum of products of one-body moves, one on each species:

$$
H_{pn} = \sum_{q,r} V_{qr}\; P_q \otimes N_r, \qquad
P_q = a^\dagger_{k'} a_k \ (\text{protons}), \quad N_r = a^\dagger_{l'} a_l \ (\text{neutrons}).
$$

## The tables

Moves and classes
: A one-body move $a^\dagger_c a_a$ of one species has a class
  $(\Delta m, \Delta\pi)$. Within a class, moves are numbered by a label $q$.

Jump tables
: For each pair (destination sub-block, source sub-block) of one species that a single move
  connects: a CSR table over the destination local index, each entry holding the source local
  index (`int32`) and the move label with the fermion sign in its top bit (`int16`). A
  sub-block pair fixes $\Delta m$ and parity, so a table belongs to one class.

Coupling tables
: A dense FP64 matrix $V[q, r]$ per pair of conjugate classes (proton class, neutron class),
  already contracted with the interaction.

Same-species tables
: The pp (or nn) part of $H$ plus single-particle energies, as a CSR matrix per pair of
  sub-blocks of one species, values in FP64. It acts on one index with the other as spectator.

Task list
: CSR over destination blocks: each task names a source block, a proton jump table, a neutron
  jump table (or the identity), a coupling or same-species table, and a kind (0 = pn product,
  1 = pp with neutron spectators, 2 = nn with proton spectators).

The same format describes $J_+$, E2, M1, Gamow-Teller, occupations and one-body densities, and
the rectangular operators $a^\dagger$, $a$ and charge exchange, which map between bases of
different particle number (for $a^\dagger$ the jump table of one species holds one-body
creation entries and the other species is the identity). Every operator therefore runs through
the same kernel (see {doc}`strength`).

## One output amplitude, worked

To fill amplitude $(i', j')$ of output block $B'$, the kernel lists the proton determinants one
move away from $i'$ (the proton jump table, row $i'$) and the neutron determinants one move away
from $j'$ (the neutron jump table, row $j'$). Every pair of entries names one source amplitude
and one coupling, and their crossing is exactly the nonzeros of that row of $H$:

$$
w_{B'}[i',j'] \mathrel{+}= \sum_{(q,i,s)\,\in\,J_p(i')}\ \sum_{(r,j,t)\,\in\,J_n(j')}
s\,t\,V_{qr}\; v_B[i,j].
$$

```{raw} html
<div class="cg-figure">
```

```{raw} html
:file: ../_static/diagrams/pn-gather.svg
```

```{raw} html
<div class="cg-figure-caption">Three proton jumps (rows i = 1, 3, 4 with labels q = 3, 7, 9) times two neutron jumps (columns j = 2, 5 with labels r = 4, 8) read six source values and six couplings V[q, r]: the six nonzeros of row (2, 3) of H, recomputed on every multiply and never stored.</div></div>
```

Each output amplitude is written by exactly one thread, so there are no races and no atomics.
The cost of a row is its number of nonzeros, which is the floor for any on-the-fly scheme; the
symmetry of $H$ is not exploited (computing each row in full costs up to twice the flops of a
symmetric scatter and buys race-freedom, the right trade on a GPU). The cost of a pn task is
exactly $\mathrm{nnz}(\text{proton jumps})\times\mathrm{nnz}(\text{neutron jumps})$, which
the multi-GPU layout uses to balance ranks (see {doc}`../gpu/multigpu`).

## How small are the tables?

Measured on the host (`tools/capacity.py`):

| Case | $D$ | Tables | Of which task list | Build (CPU) |
| --- | --- | --- | --- | --- |
| 28Si spsdpf 1ħω⁻ | $3.8\times10^6$ | 291 MB | | 3.2 s |
| 20Ne spsdpf 1–3ħω⁻ | $7.0\times10^6$ | 1.6 GB | 0.69 GB | 40 s (incl. JIT) |
| 24Mg spsdpf 1–3ħω⁻ | $2.1\times10^8$ | 12.6 GB | 5.9 GB | 197 s |
| 28Si spsdpf 1–3ħω⁻ | $1.03\times10^9$ | 33.5 GB | 13.0 GB | 690 s |
| 52Fe pf | $1.1\times10^8$ | 0.8 GB | 0.5 GB | 6.5 s |
| 54Fe pf | $3.5\times10^8$ | 1.5 GB | 0.8 GB | 17 s |

Tables grow much more slowly than $D$ (about $D^{0.6}$ in psdpf; pf tables are an order of
magnitude smaller still), so vectors, not tables, dominate memory (see {doc}`../gpu/memory`).
For comparison, CoSMo's stored $H$ for 28Si spsdpf 1ħω⁻ is 13.3 GB and takes 2,984 s to build
on 16 cores.

## Prior art

KSHELL and BIGSTICK use the same factorization: proton × neutron blocks, one-body jump lists
per species, and a pn term built as an outer product {cite:p}`kshell,bigstick`. BIGSTICK's
owner-computes thread ranges are the CPU form of the gather-only rule above, and its
"opbundles", split by measured cost, are the same idea as the task list. What is new here is
the GPU kernel, the multi-GPU distribution, the Python solver layer and the observables built
on the same tables.
