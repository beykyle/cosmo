# The M-scheme basis

## Determinants as bitstrings

Each nucleon sits in a single-particle orbit $(n, l, j)$ with projection $m$ from $-j$ to
$+j$, so a $d_{5/2}$ orbit has 6 substates (m-orbits). An **M-scheme** basis state is a Slater
determinant: the list of occupied m-orbits, with a definite total projection
$M = \sum m$. The basis keeps every determinant with one fixed $M$ (0 for even $A$, $1/2$ for
odd $A$ by default), a fixed parity, and the truncation (see
{doc}`../user-guide/truncations`) {cite:p}`caurier2005`.

A determinant of one species is one `uint64`: bit $k$ is m-orbit $k$, ordered by orbit (in
file order) and, within an orbit, by ascending $m$. A species may have up to 64 m-orbits;
`spsdpf` needs 40. Two neutrons in $d_{5/2}$:

```{raw} html
<div class="cg-bits"><span class="cg-bit"><b>0</b><i>−5/2</i></span><span class="cg-bit on"><b>1</b><i>−3/2</i></span><span class="cg-bit"><b>0</b><i>−1/2</i></span><span class="cg-bit"><b>0</b><i>+1/2</i></span><span class="cg-bit on"><b>1</b><i>+3/2</i></span><span class="cg-bit"><b>0</b><i>+5/2</i></span><span class="cg-note">m = −3/2 and +3/2 → M = 0</span></div>
<div class="cg-bits"><span class="cg-bit"><b>0</b><i>−5/2</i></span><span class="cg-bit on"><b>1</b><i>−3/2</i></span><span class="cg-bit"><b>0</b><i>−1/2</i></span><span class="cg-bit on"><b>1</b><i>+1/2</i></span><span class="cg-bit"><b>0</b><i>+3/2</i></span><span class="cg-bit"><b>0</b><i>+5/2</i></span><span class="cg-note">after a†(+1/2) a(+3/2): two bits flip → M = −1</span></div>
```

Applying $a^\dagger_c a_a$ flips two bits, and the fermion sign is the parity of the number of
set bits between them. All bit arithmetic stays in unsigned 64-bit integers (mixing signed and
unsigned integers in Numba promotes to float64, which would silently corrupt determinants).

Angular momenta are stored doubled throughout the code (`j2 = 2j`, `m2 = 2m`), so every
quantum number is an integer.

## All J at once

A run at $M = 0$ contains one $M = 0$ component of every state of the space: two $d_{5/2}$
neutrons have three $M = 0$ determinants, and the allowed states $J = 0, 2, 4$ each have one
$M = 0$ component. Diagonalizing at $M = 0$ gives all three at once. Each eigenstate is then
labelled by

$$
\langle J^2\rangle = \lVert J_+\psi\rVert^2 + M(M+1),
$$

with $J_+$ applied by the same table machinery as $H$ (one extra multiply per state). A level
whose $\langle J\rangle$ is not a half-integer to $10^{-4}$ is flagged, since reduced matrix
elements need good $J$. At larger $M$ (`--m2`), states with $J < |M|$ are absent.

## Sub-blocks and blocks

The basis is organized so that $H$ factorizes into proton and neutron parts:

Partition
: The occupation of each spherical orbit by one species. It fixes the parity and the number of
  oscillator quanta of that species.

Sub-block
: The determinants of one species with a given partition and $2M$. They are stored
  contiguously and sorted, so a determinant is addressed as (sub-block id, local index), with
  the local index an `int32`.

Block
: A proton sub-block paired with a neutron sub-block whose $2M$ values add to the target,
  whose parities multiply to the target parity, and whose partition pair the truncation
  allows. Its amplitudes form a dense row-major $d_p \times d_n$ matrix.

The many-body vector is all the blocks end to end in one flat array: amplitude $(i_p, i_n)$ of
block $B$ is at the global index `block_offset[B] + ip * dn + in` (an `int64`). Truncation
removes whole blocks only, so inside a block the product structure is exact, which is what the
factorized matvec needs (see {doc}`operator-tables`).

The basis is built partition by partition, so a truncated space is never enumerated in full:
a 1–3ħω space of $10^9$ states is built from its allowed partition pairs directly.

## Conventions

- Single-particle states couple $j = l + s$ ($l$ first), and harmonic-oscillator radial
  functions are positive at the origin, as in KSHELL and CoSMo's default.
- Coupled two-body matrix elements $V_{JT}(ab, cd)$ are normalized and antisymmetrized; the
  conversion to proton-neutron M-scheme matrix elements is done once, on reading.
- Wigner-Eckart theorem in Edmonds' convention:
  $\langle J_f M_f|T^k_q|J_i M_i\rangle = (-1)^{J_f - M_f}
  \begin{pmatrix} J_f & k & J_i\\ -M_f & q & M_i\end{pmatrix}\langle f\Vert T^k\Vert i\rangle$,
  and $B(k;\,i\to f) = |\langle f\Vert T^k\Vert i\rangle|^2/(2J_i+1)$.
