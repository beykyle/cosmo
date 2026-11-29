# Strength functions and one-nucleon transfer

## Lanczos strength functions

For an operator $O$ and an initial state $\psi_0$, take the pivot $p = O\psi_0$ and run $N$
plain Lanczos steps from it, with no restart. The eigenvalues $\theta_k$ and eigenvectors $y_k$
of the $N\times N$ tridiagonal matrix give the strength distribution

$$
S(E) = \lVert p\rVert^2 \sum_{k=1}^{N} |y_{1k}|^2\,\delta(E - \theta_k).
$$

- In exact arithmetic the weights reproduce the first $2N$ moments
  $\langle p|H^m|p\rangle$ of the true distribution exactly (checked against the dense
  distribution, `tests/test_strength.py`).
- The same tridiagonal matrix gives the resolvent $\langle p|(z - H)^{-1}|p\rangle$ as a
  continued fraction, the form a self-energy calculation wants.
- Without reorthogonalization only three vectors are needed, so strength functions reach
  larger $D$ than eigenstates on the same hardware. Loss of orthogonality then produces
  duplicate Ritz values; their summed weight stays correct, so a smoothed $S(E)$ and the low
  moments are unaffected, but individual peaks at large $N$ should not be read off. With full
  reorthogonalization every Ritz value with a small residual is a final eigenstate with its
  exact strength.
- Several pivots (orbits, initial states) run as one block of recurrences: each step applies
  the kernel once to all of them at block throughput, while each pivot keeps its own
  tridiagonal matrix.
- $S(E)$ can be broadened by a Lorentzian or Gaussian of chosen width
  (`Strength.smoothed`).

The pivot has good $J$ only if $\psi_0$ has $J = 0$ or the pivot is projected; otherwise the
strength sums over final $J$ and is labelled as such (the `strength` command prints which).

## Splitting by final J

A pivot $a^\dagger_{jm}|i\rangle$ from an initial state with $J_i \ne 0$ mixes final $J$ values,
$|J_i - j|\le J_f\le J_i + j$. It is split into its parts of good $J_f$ exactly: the Krylov
space of $J^2$ from the pivot is spanned by its $J$ components, so a fully reorthogonalized
Lanczos run on $J^2$ ends after as many steps as there are $J$ values (at most $2j+1$), and its
Ritz vectors are the normalized components. The parts are orthogonal and add back to the pivot.

By the Wigner-Eckart theorem, the part with final $J_f$ carries
$(\text{3j factor})^2\,|\langle f\Vert T\Vert i\rangle|^2$ for every final state $f$ of that
$J$. One final basis at one $M$ therefore gives the reduced strengths of every $J_f$, except
where the 3j factor vanishes or $J_f < |M_f|$; those channels are flagged (rerun at another
`--m2`) rather than silently lost.

## One-nucleon addition and removal

For initial states $|i\rangle$ of good $J$ and each orbit $j$, the pivot
$a^\dagger_{jm}|i\rangle$ (addition) or $a_{jm}|i\rangle$ (removal) is formed in the $A\pm1$
basis with rectangular operator tables, at the one $m$ that takes $M_i$ to the final basis's
$M$. After the $J$ split:

- the norm of each part is the total reduced strength into that $J_f$, so **both sum rules hold
  by construction, however many final states converge**;
- a Lanczos run from each part (all parts in one block) gives the strength function in that
  $J_f$;
- overlaps with the lowest final states (block Lanczos, computed once per final system) give
  their reduced amplitudes, and the rest of the norm is the strength not in those states.

Removal uses the tensor $\tilde a_{j\mu} = (-1)^{j+\mu}a_{j,-\mu}$ of rank $j$, with
$\langle f\Vert\tilde a_j\Vert i\rangle = -(-1)^{j+J_i-J_f}\langle i\Vert a^\dagger_j\Vert
f\rangle$.

## Conventions

Spectroscopic factor
: For adding a nucleon in orbit $j$,
  $S = |\langle f\Vert a^\dagger_j\Vert i\rangle|^2/(2J_f+1)$. The removal spectroscopic factor
  $|\langle f\Vert\tilde a_j\Vert i\rangle|^2/(2J_i+1)$ is the same number as adding the
  nucleon to $f$ (so `transfer` 20Ne → 19F prints the same $S$ as `sf` 19F → 20Ne).

Summed strength $G$
: $G = \sum_f |\langle f\Vert T\Vert i\rangle|^2/(2J_i+1)$, what `transfer` prints per orbit.

Sum rules
: Addition: $\sum_f |\langle f\Vert a^\dagger_j\Vert i\rangle|^2/(2J_i+1) = (2j+1) - n_j$.
  Removal: $\sum_f |\langle f\Vert\tilde a_j\Vert i\rangle|^2/(2J_i+1) = n_j$, with $n_j$ the
  occupation of orbit $j$ in $|i\rangle$. Written with $S$, the addition rule is the
  Macfarlane-French rule $\sum_f (2J_f+1)/(2J_i+1)\,S = (2j+1) - n_j$.

$A^2$ from a $J = 0$ state
: $A^2 = |\langle f\Vert T\Vert 0\rangle|^2/(2j+1)$. Summed over every final state it is the
  vacancy fraction (addition) or occupancy fraction (removal) of the orbit, $1 - n_j/(2j+1)$ or
  $n_j/(2j+1)$. This is the normalization of CoSMo's overlap files, used for the 24Mg plots in
  {doc}`../tutorials/04-mg-transfer`.

Transitions
: $B(k;\,i\to f) = |\langle f\Vert T^k\Vert i\rangle|^2/(2J_i+1)$, Edmonds' convention.

## Accuracy

- Against every state of 23, 24 and 25Mg (sd, from the dense solves of {doc}`../gpu/dense`):
  pivot strengths, resolved amplitudes and the moments $0$ to $2N-1$ of each $J_f$ strength
  function agree to $10^{-10}$ (`tests/test_one_nucleon.py`). A full run from the three lowest
  24Mg states closes the sum rules to $3\times10^{-13}$ and the resolved $A^2$ to
  $3\times10^{-10}$; on one CPU node the 50 lowest final states and all strength functions take
  27 s for 23Mg and 58 s for 25Mg (measured with `tools/mg_one_nucleon.py`), against 7 min (23Mg) and
  70 min (25Mg) for the dense all-states diagonalizations.
- Sum rules for E2, M1 (all final states), Ikeda ($S_- - S_+ = 3(N-Z)$) and Macfarlane-French
  hold to $10^{-10}$ (`tests/test_operators.py`).
