# Observables

Once the lowest states are known, cosmo_gpu computes transitions, spectroscopic factors and
strength functions from them, all with the same table machinery as the Hamiltonian.

## Transitions and spectroscopic factors

`transitions` computes reduced matrix elements between converged states,
$B(k;\,i\to f) = |\langle f\Vert T^k\Vert i\rangle|^2/(2J_i+1)$ for E2 and M1. `transfer`
prints the spectroscopic factor
$S = |\langle f\Vert a^\dagger_j\Vert i\rangle|^2/(2J_f+1)$ of every resolved final state
for adding a nucleon in orbit $j$ (for removal, $S$ is that of adding it to the final state).
Conventions: $j = l + s$, oscillator radial functions positive at the origin, Edmonds'
Wigner-Eckart theorem (as KSHELL).

## Strength functions

A strength function gives the distribution of an operator's strength over all final states
without finding them one by one. Start from the pivot $p = O\psi_0$ (the operator applied to
the initial state) and run $N$ Lanczos steps from it. The eigenvalues $\theta_k$ and
eigenvectors $y_k$ of the small $N\times N$ matrix give

$$
S(E) = \lVert p\rVert^2 \sum_{k=1}^{N} |y_{1k}|^2\,\delta(E - \theta_k),
$$

which has the same first $2N$ energy moments as the exact distribution. The lowest peaks are
converged final states with their exact strength; the rest is a smooth representation.
Without reorthogonalization, read smoothed $S(E)$, not individual peaks: copies of converged
states appear with no weight.

From an initial state with $J \ne 0$, the pivot mixes final $J$ values. It is split exactly into
parts of good final $J$ (at most $2j+1$ of them), and each part gets its own strength function.

## One-nucleon transfer and sum rules

For one-nucleon addition or removal the pivot is $a^\dagger_j|i\rangle$ or $a_j|i\rangle$ in
the $A\pm1$ basis. The norm of each $J$ part is the total strength into that final $J$, so the
sum rules hold however many final states converge:

$$
\sum_f \frac{|\langle f\Vert a^\dagger_j\Vert i\rangle|^2}{2J_i+1} = (2j+1) - n_j,\qquad
\sum_f \frac{|\langle f\Vert\tilde a_j\Vert i\rangle|^2}{2J_i+1} = n_j,
$$

with $n_j$ the number of nucleons in orbit $j$ in $|i\rangle$. The first is the
Macfarlane-French sum rule (addition fills the holes of the orbit). For Gamow-Teller strength
the Ikeda sum rule, $S_- - S_+ = 3(N-Z)$, holds as well.

## Center-of-mass motion

In oscillator units the operator of the Lawson term is

$$
O = \frac{A H_\mathrm{cm}}{\hbar\omega} - \frac{3A}{2}
= \sum_i (2n_i + l_i) + \sum_{i<j}\left(\boldsymbol\rho_i\cdot\boldsymbol\rho_j
+ \boldsymbol\pi_i\cdot\boldsymbol\pi_j\right),
$$

with eigenvalues $A N_\mathrm{cm}$ {cite:p}`gloeckner1974`. With an inert core, the core's
orbits are filled and the core-valence pairs are folded into the one-body part, as KSHELL and
the `com.int` file of PSDPF do; excitations out of the core are not in the space, so the
separation is then approximate. In general the separation is exact only in a complete Nħω
space; otherwise read $N_\mathrm{cm}$ per level (see {doc}`../user-guide/cross-shell`).

## Every state of a small space

For a basis of up to about 60,000 states, every eigenstate can be found by direct (dense)
diagonalization. The code diagonalizes $H + \alpha J^2$, which has the same eigenvectors as
$H$ but splits states of different $J$ that happen to be degenerate. Each $J$ sector is
projected, so every state has good $J$ to $10^{-11}$. Spectroscopic amplitudes between all
states are then computed in a few large matrix products. Above $D = 40{,}000$ the GPU path
falls back to the CPU dense solver.

For example, all 85,665 states of 23Mg, 24Mg and 25Mg (sd, USDB), with every neutron
spectroscopic amplitude between them, take 2.1 h on one CPU node; both sum rules close to
$10^{-11}$ for every 24Mg state.
