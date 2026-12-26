# Observables

Once the lowest states are known, cosmo_gpu computes transitions, spectroscopic factors and
strength functions from them, all with the same table machinery as the Hamiltonian; level
densities come from the Hamiltonian alone.

## Transitions and spectroscopic factors

`transitions` computes reduced matrix elements between converged states,
$B(k;\,i\to f) = |\langle f\Vert T^k\Vert i\rangle|^2/(2J_i+1)$ for the multipoles below. `transfer`
prints the spectroscopic factor
$S = |\langle f\Vert a^\dagger_j\Vert i\rangle|^2/(2J_f+1)$ of every resolved final state
for adding a nucleon in orbit $j$ (for removal, $S$ is that of adding it to the final state).
Conventions: $j = l + s$, oscillator radial functions positive at the origin, Edmonds'
Wigner-Eckart theorem (as KSHELL).

The states are solved at one $M$ (0 or 1/2), where the Wigner-Eckart factor can vanish: at
$M = 0$ the 3j symbol $\begin{pmatrix} J & 1 & J\\ 0 & 0 & 0\end{pmatrix}$ is zero, so no
$J\to J$ M1 element and no magnetic moment can be read there, nor an E2 between $J_i + J_f$
odd. `transitions` raises the states with $J_+$ to the $M$ and component $q$ where the factor
is largest. On several GPUs (`levels --transitions`) the eigenvectors are shards, and only the
initial state is moved: since $J_+^\dagger = J_-$,

$$
\langle f, M_0 + \delta_f|\,T_q\,|i, M_0 + \delta_i\rangle =
\frac{\langle f, M_0|\,J_-^{\delta_f}\,T_q\,J_+^{\delta_i}\,|i, M_0\rangle}{c_f\,c_i},
$$

with $c$ the products of the ladder coefficients $\sqrt{J(J+1) - M(M+1)}$ that normalize the
raised states. The chain on the right maps each initial state through the bases at the
other $M$ (built for the run and dealt to the GPUs by size) back to the solve's basis, and one
inner product with the final shards gives every pair that shares the steps. It is exact and
takes the component `transitions` takes, so the two agree to rounding and leave the same pairs
out (a pair no component reaches is reported, not dropped).

## Electromagnetic multipoles and units

The operators are the single-particle multipoles of Bohr and Mottelson
{cite:p}`bohrmottelson1969` (Vol. I, Eqs. 3C-33 and 3C-36), as in CoSMo:

$$
\mathcal{M}(E\lambda,\mu) = e\, r^\lambda Y_{\lambda\mu}, \qquad
\mathcal{M}(M\lambda,\mu) = \mu_N \Big(g_s \mathbf{s} + \frac{2 g_l}{\lambda+1}\mathbf{l}\Big)
\cdot \nabla\big(r^\lambda Y_{\lambda\mu}\big),
$$

with effective charges $e_p, e_n$ (`--charges`) and g factors (`--g`). With
$\nabla(r^\lambda Y_{\lambda\mu}) = \sqrt{\lambda(2\lambda+1)}\, r^{\lambda-1}
[Y_{\lambda-1}\otimes \mathbf{e}]^\lambda_\mu$ the magnetic operator is
$\sqrt{\lambda(2\lambda+1)}\, r^{\lambda-1} [Y_{\lambda-1}\otimes \mathbf{V}]^\lambda_\mu$,
$\mathbf{V} = g_s\mathbf{s} + 2g_l\mathbf{l}/(\lambda+1)$; for $\lambda = 1$ it is
$\sqrt{3/4\pi}\,(g_l\mathbf{l} + g_s\mathbf{s})$. Both are built in the m-scheme from
Clebsch-Gordan sums, and the tests check their single-particle reduced matrix elements
against the closed forms (Bohr-Mottelson 3C-33, 3C-37) as CoSMo codes them, for every
orbit pair of the `sd`, `fp` and `psd` spaces. E$\lambda$ has parity $(-1)^\lambda$,
M$\lambda$ $(-1)^{\lambda+1}$. The E1 default charges are the recoil charges
$e_p = N/A$, $e_n = -Z/A$, which remove the centre-of-mass part of the dipole.

Radial integrals are oscillator integrals with $b = 1$, so $B$ comes out in
$e^2 b^{2\lambda}$ (E) and $\mu_N^2 b^{2\lambda-2}$ (M). `--b` multiplies by
$b^{2\lambda}$ or $b^{2\lambda-2}$; `--b A` takes CoSMo's oscillator length,
$\hbar\omega = 45A^{-1/3} - 25A^{-2/3}$ MeV, $b^2 = (\hbar c)^2/(\hbar\omega\, m_N)$ with
$\hbar c = 197.327053$ MeV fm and $m_N = 938.9186945$ MeV (CoSMo's constants, so the values
equal CoSMo's `Bu`). Weisskopf units (`--wu`) are CoSMo's:
$B_W(E\lambda) = 1.2^{2\lambda} \big(\frac{3}{\lambda+3}\big)^2 A^{2\lambda/3}/4\pi$
$e^2\mathrm{fm}^{2\lambda}$ and
$B_W(M\lambda) = \frac{10}{\pi} 1.2^{2\lambda-2} \big(\frac{3}{\lambda+3}\big)^2
A^{(2\lambda-2)/3}$ $\mu_N^2\mathrm{fm}^{2\lambda-2}$.

Static moments come from the stretched state, $\langle J J|T^k_0|J J\rangle =
\begin{pmatrix} J & k & J\\ -J & 0 & J\end{pmatrix}\langle J\Vert T^k\Vert J\rangle$:
$Q = \sqrt{16\pi/5}\,\langle JJ|\mathcal{M}(E2,0)|JJ\rangle$ and
$\mu = \sqrt{4\pi/3}\,\langle JJ|\mathcal{M}(M1,0)|JJ\rangle$ (Bohr-Mottelson 3-30, 3-40).
They match CoSMo's `<moment>` values for the `sd` test nuclei.

Radial functions are positive at the origin, as CoSMo's default. Between two shells of
different $n$ the sign of a radial integral depends on that choice; it does not change a
single-shell $B$, but it does change the interference of cross-shell terms (E1, E3, M2
between major shells), which a comparison with another code must keep in mind.

(beta-decay-theory)=
## Beta decay

`transitions --op GT|F|beta --final` connects the lowest levels of a nucleus to those of its
isobar with $Z \pm 1$. The operators change one nucleon's charge with a unit isospin matrix
element: Fermi $\sum_k t_\mp(k)$ (rank 0) and Gamow-Teller $\sum_k \boldsymbol\sigma_k
t_\mp(k)$ (rank 1, $\boldsymbol\sigma = 2\mathbf{s}$), both of positive parity. With the
isospin convention below, $t_-$ turns a neutron into a proton ($\beta^-$, $Z_f = Z_i + 1$) and
$t_+$ a proton into a neutron ($\beta^+$ and electron capture, $Z_f = Z_i - 1$); in the
m-scheme they are $a^\dagger_p a_n$ and $a^\dagger_n a_p$ between the two nuclei's bases,
applied from the same kind of tables as one-nucleon transfer. As for any operator,

$$
B(\mathrm{F}) = \frac{|\langle f\Vert \textstyle\sum_k t_\mp(k)\Vert i\rangle|^2}{2J_i+1},
\qquad
B(\mathrm{GT}) = \frac{|\langle f\Vert \textstyle\sum_k \boldsymbol\sigma_k t_\mp(k)\Vert i\rangle|^2}{2J_i+1},
$$

with $i$ the parent, as CoSMo defines them: a free neutron has $B(\mathrm{F}) = 1$ and
$B(\mathrm{GT}) = 3$, the analog decay of a $T = 1$, $T_z = \mp 1$ state $B(\mathrm{F}) = 2$.
The sums over all final states are fixed: $S_-(\mathrm{F}) - S_+(\mathrm{F}) = N - Z$ and
$S_-(\mathrm{GT}) - S_+(\mathrm{GT}) = 3(N - Z)$ (Ikeda), which the tests check. The two
nuclei are solved at their own $M$; $J_+$ ladders bring the states to a pair of $M$ where the
component of the operator does not vanish (CoSMo instead leaves out the pairs whose
Clebsch-Gordan coefficient vanishes at the run's $M$).

The comparative half-life follows without the phase space:

$$
ft = \frac{K}{B(\mathrm{F}) + (g_A/g_V)^2 q^2\, B(\mathrm{GT})},\qquad
K = 2\mathcal{F}t = 6144.48\ \mathrm{s},
$$

where $\mathcal{F}t = 3072.24$ s is the corrected $ft$ of the superallowed Fermi decays
{cite:p}`hardytowner2020` (which have $B(\mathrm{F}) = 2$), $g_A/g_V = 1.27$ by default
(`--ga`) and $q$ quenches the Gamow-Teller operator (`--quench`, typically 0.7-0.8 in the sd
shell). $f$ needs the decay energy, the nuclear charge and its radius, so half-lives are left
to the user. CoSMo writes $\log_{10}(6145/(1.27^2 B))$ for every operator: for Gamow-Teller
that is the formula above with an older constant, and `--op GT --cosmo-logft` prints it for
comparisons (`cosmo_gpu.beta.cosmo_log_ft`). For Fermi CoSMo's value is wrong, $(g_A/g_V)^2$
belonging to Gamow-Teller only, and lower than the correct one by $\log_{10} 1.27^2 = 0.208$;
it is not reproduced.

## Strength functions

A strength function gives the distribution of an operator's strength over all final states
without finding them one by one. Start from the pivot $p = O\psi_0$ (the operator applied to
the initial state) and run $N$ Lanczos steps from it. The eigenvalues $\theta_k$ and
eigenvectors $y_k$ of the small $N\times N$ matrix give

$$
S(E) = \lVert p\rVert^2 \sum_{k=1}^{N} |y_{1k}|^2\,\delta(E - \theta_k),
$$

which has the same first $2N$ energy moments as the exact distribution. The lowest peaks are
converged final states with their exact strength; the others stand for strength spread around
them. Without reorthogonalization copies of converged states (ghosts) also appear, sharing one
state's strength. [Reconstructing S(E) and ρ(E)](#peaks-to-densities) gives the theory and the
estimates of the cumulative strength and $S(E)$ without folding.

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
the Ikeda sum rule, $S_- - S_+ = 3(N-Z)$, holds as well (see [Beta decay](#beta-decay-theory)).

(level-densities)=
## Level densities

The level density $\rho(E) = \sum_n \delta(E - E_n)$ counts the eigenstates of one basis. A basis
at $M$ holds each level of $J \ge |M|$ once (its other $2J$ magnetic substates sit in the bases
of other $M$), so at the lowest $M$ (0 or ½) $\rho$ counts every level once: it is a level
density, not a state density. Each parity is its own basis (`--parity`).

`density` estimates $\rho$ without finding the levels, by stochastic Lanczos quadrature
{cite:p}`ubaru2017`, as Shimizu et al. did for parity-dependent shell-model level densities
{cite:p}`shimizu2016`. For a random vector $r$ whose components have
$\mathrm{E}[r_i r_j] = \delta_{ij}$, $\mathrm{E}\langle r|f(H)|r\rangle = \operatorname{tr} f(H)$,
and in the eigenbasis $\langle r|\delta(E-H)|r\rangle = \sum_n |\langle n|r\rangle|^2
\delta(E-E_n)$ with $\mathrm{E}|\langle n|r\rangle|^2 = 1$. The pivots are Rademacher vectors
(components $\pm1$, the signs of one seeded random stream), so $\lVert r\rVert^2 = D$ exactly;
each is the same vector whatever the number of GPUs. $N$ Lanczos steps from $r$ give the Gauss
quadrature

$$
\langle r|\delta(E-H)|r\rangle \approx \sum_{k=1}^{N} w_k\,\delta(E-\theta_k),\qquad
w_k = D\,|y_{1k}|^2,
$$

exact for every polynomial of degree below $2N$, and the average over $R$ pivots estimates
$\rho(E)$. The kernel polynomial method {cite:p}`weisse2006` builds the same estimate from
Chebyshev moments; spin- and parity-dependent densities from moments go back to
{cite:t}`horoi2003`. As for strength functions, the plain three-term recurrence (the default)
repeats converged Ritz values (ghosts), but the copies share one level's weight and lie within
rounding of each other, so every pivot's weights still sum to $D$ and the count $N(E)$ is
unaffected; `--reorthogonalize` keeps every Lanczos vector instead.

**J by projection** (`--by-j`). Each pivot is split into its parts of good $J$ by a fully
reorthogonalized Lanczos run on $J^2$ started from it. The Krylov space of $J^2$ from a pivot $r$
is spanned by its components $P_J r$, so the run ends after as many steps as there are $J$
values ($n_J$, from $|M|$ to the largest $M$ the basis holds). Truncations and parity keep or
drop whole pairs of proton and neutron partitions, and $J_\pm$ keeps each orbit's occupation,
so that largest $M$ is the largest, over the partition pairs the basis uses, of the proton
partition's largest $M$ plus the neutron partition's: below the two species' maxima added when
a truncation cuts the stretched configurations (56Fe with at most 3 nucleons outside $0f_{7/2}$
holds $2J \le 30$, not 56). Its Ritz values are the $J(J+1)$
and its Ritz vectors, scaled by $\lVert r\rVert\,y_0$, are the parts. They are orthogonal and
add up to the pivot to rounding whatever $n_J$ is: to about $10^{-15}$ (relative RMS) for 56Fe
in the fp shell truncated to $D = 8738$ and $1.6\times10^{5}$ ($2J = 0$ to $30$ and $38$); the
run checks them to $10^{-6}$ and checks that every part carrying
weight has an integral $2J$ in the range. (Versions before this one applied the Lagrange
polynomial $\prod_{J' \ne J} (J^2 - J'(J'+1))/(J(J+1) - J'(J'+1))$ in Leja order instead; its
rounding grew with the $J$ range and the dimension, to $2\times10^{-9}$ for 52Fe at $D = 5.6\times10^{5}$ and
$5.5\times10^{-5}$ for 56Fe in the full fp shell, $D = 5\times10^{8}$, where the run refused.)
$\mathrm{E}\lVert P_J r\rVert^2$ is the number of levels of that $J$. Each part gets its own
quadrature, whose weights sum to $\lVert P_J r\rVert^2$ and estimate $\rho_J(E)$. A part is
$J$-pure only to rounding, $\lVert J^2p - J(J+1)p\rVert/\lVert p\rVert$ up to
$5\times10^{-10}$ and $2.4\times10^{-8}$ for those two 56Fe cases (largest for the large low-$J$
parts; a mixing of other $J$ of order $10^{-8}$, a share of $10^{-16}$). A part whose $J$ holds few levels ends its plain recurrence with a small but nonzero
$\beta$ once they are exhausted; whether it stops there depends on rounding (and on the number of
GPUs), and the Ritz values after it carry only the other-$J$ rounding with tiny weights
($10^{-34}$ to $10^{-28}$ of the part's in 20Ne; the estimates below leave out nodes under
$10^{-20}$): the moments do not change. The unconverged Ritz values of a part also move with
rounding, by up to 0.3 MeV in a short 20Ne run, and $N_J(E)$ with them, by up to 0.4%, far below
its statistical error. The split costs $n_J$ products with $J^2$
per block of pivots and keeps its $n_J$ Krylov blocks on the device while the parts run
(`plan --density --by-j` counts them); the quadratures cost $n_J N$ products with $H$, $n_J$
times the total density.

**Resolution and noise.** The number of steps $N$ sets the energy resolution, the number of
pivots $R$ the statistical error. How $N(E)$ and $\rho(E)$ are read from the quadratures,
without folding, is the next section.

(peaks-to-densities)=
## Reconstructing S(E) and ρ(E) from the printed peaks

`strength`, `transfer` and `density` print Lanczos quadratures, not vectors: Ritz energies
$\theta_k$, weights $w_k$ and residuals $r_k$. This section is the theory for all three; the
code is `cosmo_gpu.quadrature_estimates`.

**What the peaks are.** For a vector $v$ ($v = O|i\rangle$ for a strength function, a random
pivot for a density) the strength function is the spectral measure

$$
\mu(E) = \langle v|\delta(E - H)|v\rangle = \sum_n |\langle n|v\rangle|^2\,\delta(E - E_n),
\qquad L(E) = \int_{-\infty}^{E} \mu,
$$

with $L$ its cumulative. $N$ Lanczos steps from $v$ give the $N$-point Gauss quadrature of
$\mu$: nodes $\theta_k$ (the Ritz values) and weights $w_k = \lVert v\rVert^2 |y_{1k}|^2$ that
reproduce the moments $\int E^m \mu$ for $m = 0, \dots, 2N-1$. For `strength` the weights sum
to $\lVert O|i\rangle\rVert^2$ (the sum rule); for `density` a pivot's weights sum to $D$
(with `--by-j`, a part's to its share in that $J$).

**What is exact.** Finitely many moments do not determine $\mu$ (the truncated moment
problem): many measures share them, so the quadrature fixes $\mu$ only up to what they all
have in common:

- integrals of polynomials of degree below $2N$, among them the total (the sum rule);
- the Chebyshev-Markov-Stieltjes bounds: with $C_k = \sum_{j \le k} w_j$,
  $C_{k-1} \le L(\theta_k - 0)$ and $L(\theta_k) \le C_k$, so between two nodes $L$ lies between
  the step values just below and just above them;
- converged nodes. The residual $r_k = \beta_N |y_{Nk}|$ is the energy spread of the Ritz
  vector, and some eigenvalue lies within $r_k$ of $\theta_k$. A node whose residual is small
  against the distance to its neighbours is a level with its strength: a line.

**Why not fold.** Folding the nodes with a Gaussian $G_\sigma$, or the kernel polynomial
method (Chebyshev moments with a damping kernel, {cite:p}`weisse2006`), estimates $\mu$
convolved with the kernel, with a resolution of about (spectral width)$/N$. Where $\mu$ rises
like $e^{aE}$ that is too high by $e^{a^2\sigma^2/2}$. For 56Fe in the fp shell (GXPF1A, 32
pivots of 100 steps, Ritz spacing 1.2 MeV, $a$ = 0.6 to 0.7/MeV at 5 to 9 MeV of excitation) a
fold of width 1.2 MeV gives 1.1 to 1.4 times the estimate below. A finite difference
$[L(E+h) - L(E-h)]/2h$ is a box of width $2h$: too high by $\sinh(ah)/(ah)$.

**The estimator.** Per quadrature:

- *Lines.* A residual $r$ means some eigenvalue lies within $r$ of $\theta$. If the rest of
  the spectrum is at least $\delta$ away, the Ritz vector is close to that eigenvector (the
  sine of the angle between them is at most $r/\delta$) and $\theta$ is within $r^2/\delta$ of
  the eigenvalue; the node is then that level, its weight accurate to first order in
  $r/\delta$. The code takes for $\delta$ the distance to the nearest node outside the two
  residuals (ghost copies of one level from the plain recurrence lie inside), which can
  overestimate the gap where an unconverged neighbour hides levels, so the threshold, $r \le
  0.05\,\delta$, is checked by measurement: in the 56Fe run the two lowest levels pass with
  ratios below $2\times10^{-3}$, every node above 2.8 MeV of excitation fails with 0.19 or
  more, and thresholds from 0.01 to 0.1 change the counts by at most 1.4 standard errors. A
  node whose residual is zero to rounding is a line even alone (a one-step run), and nodes at
  one energy to rounding are merged first. $L$ is an exact step at a line and flat between two
  lines. A grid energy within $10^{-9}$ MeV of a node counts it as at or below.
- *Bounds.* The reported lower and upper bounds are the Chebyshev-Markov-Stieltjes bounds
  with each line taken as an exact step: a line's weight counts fully on its side of $E$, so
  the bounds meet across a line and between two lines, and only unconverged nodes widen them
  (the lower bound leaves out the weight of the unconverged node at or below $E$, the upper
  bound includes that of the unconverged node above). This assumes the lines exact, which
  they are only approximately: in the 20Ne tests a line's weight is off by up to 0.1% of it
  (at a residual of 0.04 MeV), and the bounds by as much. For a quadrature without lines they
  are the inequalities above.
- *Anchors.* Any other node stands for strength spread around it. $L$ passes through
  $C_{k-1} + f\,w_k$ inside its jump: `anchor` $f = 0$ is the lower step value, 1 the upper,
  0.5 (the default) the midpoint. $L$ is zero below the lowest node and the total from the
  highest on. (In $\ln L$ with `anchor` 0 the lowest anchor is zero; from it to the next
  anchor $L$ is linear.)
- *Interpolant.* A spline joins the anchors between lines: `interpolant` `"linear"` or
  `"pchip"` (SciPy's `make_interp_spline` with $k = 1$, `PchipInterpolator`) in `space`
  `"L"` or `"lnL"`. Linear in $L$ assumes a constant density between anchors, linear in
  $\ln L$ a locally exponential one, PCHIP a smooth curve of no assumed shape that stays
  monotone, so the density is never negative.
- *Density.* $S(E)$ or $\rho(E)$ is the analytic derivative of the spline (in $\ln L$:
  $L\,d\ln L/dE$), in units of $L$ per MeV. The lines are reported apart, not in it.
- *Interpolant spread.* Half the range of $L$ and of its derivative over the four choices
  (`interpolant_spread`), a systematic error to set beside the statistical one.

A density averages the pivots (the parts of one pivot summed), and its standard error is the
spread over pivots over $\sqrt{R}$. A strength run is one sample: it has no statistical error,
and its uncertainty is the bounds and the interpolant spread.

### Level densities

The default for level densities is PCHIP in $\ln N$ ($N$ grows about exponentially). The
largest deviation from exact counts, in standard errors (20Ne and 22Na: 32 pivots, 60
energies up to 30 MeV of excitation; 56Fe, GXPF1A: 25 energies up to 6.3 MeV against its 150
lowest levels), and $\rho$ of 56Fe in levels/MeV, for the four interpolations:

| interpolation | 20Ne | 22Na | 56Fe | $\rho$ at 6, 8, 10, 12 MeV |
| --- | --- | --- | --- | --- |
| linear in $N$ | 2.5 | 2.0 | 4.6 | 106, 318, 965, 2534 |
| linear in $\ln N$ | 2.4 | 2.0 | 2.9 | 87, 362, 1104, 2941 |
| PCHIP in $N$ | 2.3 | 1.9 | 3.1 | 89, 359, 1063, 2834 |
| PCHIP in $\ln N$ | 2.3 | 1.9 | 3.1 | 90, 360, 1082, 2883 |

The statistical errors of the default $\rho$ there are 2, 5, 4 and 11 levels/MeV. Linear in $N$
gives a stepped $\rho$; PCHIP in $\ln N$ a continuous one.

For the output directory of `density` ($R$ is read from the metadata, not inferred from the
rows):

```python
import json
from pathlib import Path

import numpy as np

from cosmo_gpu.level_density import Quadrature


def load(out, two_j=None):
    """Quadratures and R of a density run (rows of one 2J only, if given)."""
    n_piv = json.loads((Path(out) / "density_meta.json").read_text())["pivots"]  # R
    d = np.loadtxt(Path(out) / "density_quadrature.csv", delimiter=",", skiprows=1, ndmin=2)
    if two_j is not None:  # pivot, two_j, k, energy, weight, residual
        d = d[d[:, 1] == two_j]  # a pivot with no row in this J counts as zero
    keys = np.unique(d[:, :2], axis=0)
    rows = [d[(d[:, 0] == p) & (d[:, 1] == j)] for p, j in keys]
    quads = [
        Quadrature(int(p), None if j < 0 else int(j), r[:, 3], r[:, 4], r[:, 5])
        for (p, j), r in zip(keys, rows)
    ]
    return quads, n_piv
```

Then `cumulative(quads, grid, n_pivots=R)` from `cosmo_gpu.level_density` gives $N(E)$ on an
energy grid (`.mean`, `.error`, `.lower`, `.upper`), `density(quads, grid, n_pivots=R)` gives
$\rho(E)$ in levels per MeV (`.mean`, `.error`), both with the keywords `interpolant`, `space`
and `anchor`; `lines(quads, n_pivots=R)` gives the converged levels of every pivot and
`interpolant_spread(quads, grid, n_pivots=R)` the spread of $N$ and $\rho$.

### Strength functions

The default is PCHIP in $L$ through the midpoints: strength functions need not grow
exponentially. `strength` and `transfer` print the peaks as before; with `--grid MIN:MAX:STEP`
they add, per strength function, the lines and a table on that energy grid (see
{ref}`--grid of strength <cli-strength-grid>`). In Python, `cosmo_gpu.strength.estimate(st, grid, scale=..., shift=...)`
returns the same (`lines`, `cumulative` with its bounds, `density`, and the spreads) for a
`Strength`.

### Comparing with measured spectra

To compare with data of resolution $\sigma$, fold the model, not the estimate, as an explicit
forward-modelling step:
$S_\sigma(E) = \sum_\text{lines} w\,G_\sigma(E - E_\text{line}) + \int G_\sigma(E - E')\,S(E')\,dE'$,
or directly $\sum_k w_k G_\sigma(E - \theta_k)$ when $\sigma$ exceeds the Ritz spacing. A
Lorentzian of half-width $\eta$, a physical width, is the Green's function at $E + i\eta$:
$\sum_k w_k L_\eta(E - \theta_k) = -\tfrac{1}{\pi}\operatorname{Im}\,\lVert v\rVert^2
[(E + i\eta - T_N)^{-1}]_{11}$, the $N$-step continued fraction ($T_N$ the Lanczos
tridiagonal matrix). Neither is an output of the code.

**Resolution versus pivots.**
- The number of steps $N$ sets the energy resolution. The quadrature reproduces $2N$ moments;
  in the dense part of the spectrum its Ritz values are spaced about (spectral width)$/N$
  apart, and $L$ is interpolated over that spacing.
- Below that, converged peaks are individual states, exact in energy and weight.
- The number of pivots $R$ does not sharpen one quadrature: the average still matches only
  $2N$ moments. It reduces the statistical error, roughly as $1/\sqrt{R}$.
- So: $N$ for resolution, $R$ for noise.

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
Computing it costs one extra operator-table build per solve, of the pn term only (no pp or
nn terms), which is small next to the Hamiltonian's, and one application to the eigenvectors;
if those tables do not fit in memory, $T$ is skipped with a warning and the levels are printed
without it (a TT term then stays in the energies, also with a warning, and the header says
`TT not subtracted: T could not be computed`). The multi-GPU path,
whose eigenvectors stay sharded, does not compute $T$.

$T$ is a good quantum number only when both the Hamiltonian and the basis respect isospin: an
interaction with a Coulomb or other charge-dependent term, or a truncation that treats protons
and neutrons differently (an occupation window on one species), mixes isospins, and the printed
$T$ is then in general not a half-integer (shown with `?`).

CoSMo's TT term adds $TT\,T_-T_+$ to the Hamiltonian; each level's energy then has
$TT\,\langle T_-T_+\rangle$ of its eigenvector subtracted again (and the JJ term
$JJ\,\langle J^2\rangle$), which is exactly $\langle H\rangle$ of the state. CoSMo subtracts
$TT\,[T(T+1) - T_z(T_z+1)]$ with $T$ rounded instead: identical when $T$ is good, but not
$\langle H\rangle$ when isospin is broken (see {doc}`../user-guide/inputs`).

## Every state of a small space: the test reference

The tests check strength functions and transfer amplitudes against every eigenstate of small
spaces, found by direct (dense) diagonalization. It diagonalizes $H + \alpha J^2$, which has the
same eigenvectors as $H$ but splits states of different $J$ that happen to be degenerate; each
$J$ sector is then projected, so every state has good $J$ to $10^{-11}$, and the spectroscopic
amplitudes between all states come from a few large matrix products. This solver is part of the
test suite (`tests/reference_spectroscopy.py`), not of the package or the command line.
