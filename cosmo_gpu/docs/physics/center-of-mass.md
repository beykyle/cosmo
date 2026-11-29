# Center-of-mass motion

The shell model works in single-particle coordinates, so a space that spans more than one major
shell contains states in which the center of mass of the nucleus is excited: spurious states
that are copies of lower intrinsic states. In an oscillator basis with a complete Nħω
truncation, the center-of-mass motion separates exactly, and these states can be identified
and pushed away with the Lawson term {cite:p}`gloeckner1974`. Usage is on
{doc}`../user-guide/lawson`.

## The operator

In oscillator units (lengths in $b$, momenta in $\hbar/b$, energies in $\hbar\omega$),

$$
A\,H_\mathrm{cm} = \sum_i h_i + \sum_{i<j}\left(\boldsymbol\rho_i\cdot\boldsymbol\rho_j
+ \boldsymbol\pi_i\cdot\boldsymbol\pi_j\right),\qquad h_i = 2n_i + l_i + \tfrac32,
$$

so

$$
O = \frac{A H_\mathrm{cm}}{\hbar\omega} - \frac{3A}{2}
= \sum_i (2n_i + l_i) + \sum_{i<j}\left(\boldsymbol\rho_i\cdot\boldsymbol\rho_j
+ \boldsymbol\pi_i\cdot\boldsymbol\pi_j\right)
$$

has the eigenvalues $A N_\mathrm{cm}$, zero for states whose center of mass is in its ground
state. This is the operator KSHELL adds as $\beta_\mathrm{cm} O$, with
$\beta_\mathrm{cm} = \beta\hbar\omega/A$ in MeV (as in OXBASH), so the two codes take the same
parameter.

The momentum enters only through $\pi_q = i[h, \rho_q]$: in the oscillator basis
$\langle x|\pi_q|y\rangle = i(e_x - e_y)\langle x|\rho_q|y\rangle$ with $e = 2n + l$, so a
two-body term $\rho_q(a,c)\,\rho_{-q}(b,d)$ is multiplied by $1 - (e_a - e_c)(e_b - e_d)$. Only
one particle up and one down by one major shell survive, and no complex arithmetic is needed.
The radial functions are those of the interaction (positive at the origin), which must match
the convention of the Hamiltonian the term is added to.

## Inert cores

With an inert core, the core orbits are the lowest oscillator orbits outside the valence space,
filled with the core nucleons of each species. $O$ is then the operator of all $A$ nucleons
with the core frozen: the valence pair terms as above, and the core-valence pairs folded over
the filled core into the one-body part,
$\sum_c \langle c v|f|c v'\rangle - \langle c v|f|v' c\rangle$ (exchange for like nucleons
only). The direct part vanishes ($\rho$ and $\pi$ are odd), and the exchange part is a scalar
that only reaches the shell just above the core, so it is diagonal; for a 4He core it lowers
the 0p one-body term from 1 to 0. The constant left out (the core's $2n+l$ and core-core pairs)
is $O$ of the core alone, which is zero for a core that fills whole oscillator shells.

This is KSHELL's convention and that of the Strasbourg `com.int` used with PSDPF
{cite:p}`psdpf`. Excitations out of the core are not in the space, so the spurious states are
not exactly at $0, A, 2A$ with a core: the usual inert-core approximation.

## Checks

From `tests/test_center_of_mass.py` and `tests/test_kshell.py`:

- In 12C 1ħω⁻ (a complete space), $O$ has exactly the eigenvalues 0 and $A$, with the 135
  spurious states predicted; in complete 0–2ħω windows (4He, 16O) exactly $0, A, 2A$.
- With $H = \beta O$ alone the spurious states sit at $\beta A$, and adding $\beta O$ to a real
  Hamiltonian keeps them there.
- With $\beta_\mathrm{cm} = 10$ MeV added on both sides of the same `.snt` input, 17O and
  20Ne in `psdpf` 1ħω⁻ (4He core folded), 20Ne spsdpf 1ħω⁻ (FSU9, which carries its own
  $10\,O$ as well), and 12C and 16O spsdpf 0–2ħω⁺ (FSU9 without its center-of-mass file) match
  KSHELL's energies to $10^{-8}$ MeV and its per-state $\langle O\rangle$ to its printed
  digits.
- The catalogue's center-of-mass files (`com.int`, `spsdpfcm.int`, `psdcm.int`, `sdpfcm.int`,
  `sdf7p3cm.int`) each equal $O$ to their printed digits, and `psdpf` (folded 4He core) gives
  the same spectra as `spsdpf` with the 0s shell held full.
- Above a closed core, one major shell (sd with its 16O core, or psdpf at 0ħω) has $O = 0$:
  no center-of-mass excitation is possible.

## When the separation is not clean

Separation is exact only for a complete Nħω truncation. With an occupation truncation, an
incomplete set of shells or an inert core, the code reports $N_\mathrm{cm} = \langle
O\rangle/A$ per level instead of assuming separation. The cases where this matters most are
E1 strength and one-nucleon transfer into 1ħω spaces: in the 24Mg transfer runs the spurious
share is 2–10% of the fp-addition and 0p-removal strength, which the Lawson term moves about
250 MeV up (see {doc}`../tutorials/04-mg-transfer`).
