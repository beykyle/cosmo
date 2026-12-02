# Method

This page explains how cosmo_gpu represents the many-body basis, how it applies the Hamiltonian
without storing it, and how it finds the lowest states.

## The M-scheme basis

Each nucleon occupies a single-particle orbit $(n, l, j)$ with projection $m$ from $-j$ to $+j$
(an m-orbit). A basis state is a Slater determinant: the list of occupied m-orbits. The
M-scheme basis keeps every determinant with one total projection $M = \sum m$ (by default 0
for even $A$, 1/2 for odd $A$), one parity, and the chosen truncation
{cite:p}`caurier2005`.

In the code, a determinant of one species is a 64-bit integer with one bit per m-orbit. For
example, two neutrons in $d_{5/2}$ with $m = \pm 3/2$:

```{raw} html
<div class="cg-bits"><span class="cg-bit"><b>0</b><i>−5/2</i></span><span class="cg-bit on"><b>1</b><i>−3/2</i></span><span class="cg-bit"><b>0</b><i>−1/2</i></span><span class="cg-bit"><b>0</b><i>+1/2</i></span><span class="cg-bit on"><b>1</b><i>+3/2</i></span><span class="cg-bit"><b>0</b><i>+5/2</i></span><span class="cg-note">m = −3/2 and +3/2 → M = 0</span></div>
```

Moving a nucleon ($a^\dagger_c a_a$) flips two bits; the sign is the parity of the number of set
bits between them.

A run at $M = 0$ contains every $J$ at once. Each eigenstate's $J$ is found afterwards from

$$
\langle J^2\rangle = \lVert J_+\psi\rVert^2 + M(M+1).
$$

The basis is grouped so that $H$ splits into proton and neutron parts:

Partition
: The number of nucleons of one species in each orbit. It fixes that species' parity and
  oscillator quanta.

Sub-block
: The determinants of one species with a given partition and $M$.

Block
: A proton sub-block paired with a neutron sub-block whose $M$ values add to the total, whose
  parities multiply to the total parity, and whose partitions the truncation allows. Its
  amplitudes form a dense $d_p \times d_n$ matrix.

The state vector is all blocks end to end. Truncations remove whole blocks, so the
proton × neutron structure inside each block is exact.

## Applying H without storing it

CoSMo builds $H$ once and stores it: 13 GB for 28Si in `spsdpf` at 1ħω⁻ ($3.8\times10^6$
states), and of order 4 TB at $10^9$ states. cosmo_gpu, like KSHELL {cite:p}`kshell`, instead
keeps small per-species tables and recomputes $H$ times a vector on every multiplication. The
tables grow with the number of determinants of one species, not with $D$.

$H$ has three parts. The proton-proton part acts on the proton index of each block with the
neutrons as spectators, the neutron-neutron part on the neutron index, and the proton-neutron
part is a sum of products of a proton move and a neutron move:

$$
H_{pn} = \sum_{q,r} V_{qr}\; P_q \otimes N_r .
$$

The tables:

- **Jump tables**: for each pair of sub-blocks of one species, which determinants one move
  connects, with the move's label and sign.
- **Coupling tables**: the coefficients $V_{qr}$ of the proton-neutron interaction.
- **Same-species tables**: the proton-proton (or neutron-neutron) part of $H$ as a sparse matrix
  per pair of sub-blocks.
- **Task list**: for each output block, which source blocks and tables contribute.

Only the sub-blocks some block uses are enumerated and tabulated, so sub-blocks of another $M$,
parity or truncation cost nothing. With no valence nucleons of one species (Sn above
$^{100}$Sn, Ni above $^{56}$Ni), $H$ has no proton-neutron part and no jump tables.

To fill one output amplitude, the code lists the proton determinants one move away and the
neutron determinants one move away; every pair names one source amplitude and one coupling.
Their crossing is exactly the nonzeros of that row of $H$:

```{raw} html
<div class="cg-figure">
```

```{raw} html
:file: ../_static/diagrams/pn-gather.svg
```

```{raw} html
<div class="cg-figure-caption">Three proton jumps times two neutron jumps read six source values and six couplings: the six nonzeros of row (2, 3) of H, recomputed on every multiply.</div></div>
```

Each output is computed by one thread, so there are no races. Transition operators, $J_+$ and
the one-nucleon operators $a^\dagger$ and $a$ use the same table format, so they run through
the same code.

## The eigensolver

Both CoSMo's Davidson and this code's block thick-restart Lanczos {cite:p}`wu2000` spend almost
all their time in $H\times v$. cosmo_gpu uses block Lanczos (4 vectors per multiply), the same
family as KSHELL. The Lanczos method builds a basis from repeated multiplications by $H$ and
diagonalizes $H$ inside it; when the basis is full it restarts, keeping the best approximate
eigenvectors.

- `--block`: vectors advanced together (default 4: larger blocks are cheaper per vector but
  need more multiplications).
- `--ncv`: basis size before a restart (default about 6 per wanted state).
- `--n-keep`: approximate eigenvectors kept at a restart.
- `--criterion`: the residual $\lVert Hy - Ey\rVert$ below `tol`·max(1, |E|) (default), or
  KSHELL's rule (energies change by less than `tol`), which stops earlier for the same
  energies. Speed comparisons always use the same rule on both sides.

Too small a basis makes restarts stall: each restart must leave room for at least two new
blocks, and the code warns before a run that would not.

## Prior art

KSHELL {cite:p}`kshell` and BIGSTICK {cite:p}`bigstick` use the same proton × neutron
factorization on CPUs. What cosmo_gpu adds is the GPU kernel, the multi-GPU distribution and
the observables built on the same tables.
