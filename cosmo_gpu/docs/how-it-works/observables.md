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

## Isospin

Every level's isospin comes from the expectation value of $T_-T_+ = T^2 - T_z(T_z+1)$, with
CoSMo's convention $t_z = +1/2$ for a neutron, so $T_+$ turns a proton into a neutron and
$2T_z = N - Z$ (valence nucleons). As a two-body operator,
$T_-T_+ = N_p - \sum_{kl} a^\dagger_{p,l} a_{p,k} a^\dagger_{n,k} a_{n,l}$ over the m-orbits,
and $2T = \sqrt{4\langle T_-T_+\rangle + 2T_z(2T_z+2) + 1} - 1$, as CoSMo computes it.
$T$ is a good quantum number only when both the Hamiltonian and the basis respect isospin: an
interaction with a Coulomb or other charge-dependent term, or a truncation that treats protons
and neutrons differently (an occupation window on one species), mixes isospins, and the printed
$T$ is then in general not a half-integer (shown with `?`).

## Every state of a small space: the test reference

The tests check strength functions and transfer amplitudes against every eigenstate of small
spaces, found by direct (dense) diagonalization. It diagonalizes $H + \alpha J^2$, which has the
same eigenvectors as $H$ but splits states of different $J$ that happen to be degenerate; each
$J$ sector is then projected, so every state has good $J$ to $10^{-11}$, and the spectroscopic
amplitudes between all states come from a few large matrix products. This solver is part of the
test suite (`tests/reference_spectroscopy.py`), not of the package or the command line.
