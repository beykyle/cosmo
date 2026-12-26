# Command reference

```console
$ cosmo-gpu {levels,transitions,strength,transfer,density,plan} ...
```

Every subcommand builds the M-scheme basis of one nucleus, finds its lowest states, and then
does its own work with them (`density` uses the Hamiltonian alone and finds no states). They
all share the same options for describing the system and for running the solver, listed first
below. Options must be typed in full.

A command exits with status 0 on success and 2 on bad input, such as an unknown space or
Hamiltonian, an impossible parity or truncation, a count out of range, or a missing or
malformed file; it then prints the usage line and a one-line error. If the requested states do
not converge, it exits with status 1: `levels` still prints the levels, while the other
subcommands stop with `error: not all requested states converged`.

## System options (all subcommands)

`NUCLEUS`
: The nucleus, e.g. `24Mg`. For `levels` and `plan` it may be a CoSMo system file ending in
  `.xml` (see {doc}`inputs`).

`SPACE HAMILTONIAN`
: A valence space and Hamiltonian from CoSMo's catalogue, e.g. `sd usdb`, `spsdpf fsu9`. The
  Hamiltonian `none` has no interaction file (zero single-particle energies): its terms all
  come from `--add`.

`--snt FILE`
: A KSHELL interaction file instead.

`-n, --nev N`
: Number of lowest states (default 10; `transfer` takes `--initial` and `--resolved` instead).

`--parity {-1,1}`
: Total parity. Required in spaces with orbits of both parities (`spsdpf`, `psdpf`).

`--hw MIN:MAX`
: Nħω window: oscillator quanta above the lowest configuration (see {doc}`cross-shell`).

`--rejection ORBS:TYPE:NMIN:NMAX`
: Occupation window, e.g. `0f5,1p3,1p1:pn:0:4` (repeatable; see {doc}`cross-shell`).

`--lawson BETA_CM`
: Add a Lawson term of strength `BETA_CM` MeV (KSHELL's `beta_cm`) to push spurious
  center-of-mass states up. See {doc}`cross-shell`.

`--add TERM=VALUE`
: Add a term built from a formula to H (repeatable, each term once; values in MeV):

  | `TERM` | adds | `VALUE` |
  |---|---|---|
  | `delta` | surface delta interaction | strength $A$ |
  | `coulomb` | Coulomb force between protons | $e^2/b$; bare `coulomb`: 1.44 MeV fm $/\,b(A)$ of the nucleus |
  | `pairing` | monopole pairing $-G P^\dagger P$ | $G$ |
  | `qq` | $-\chi\, Q\cdot Q$, $Q = r^2 Y_2$ with $b = 1$ | $\chi$ |
  | `tt`, `jj` | $TT\,T_-T_+$, $JJ\,J^2$, their expectation values subtracted per level (CoSMo's) | $TT$, $JJ$ |

  For example `cosmo-gpu levels 20Ne sd none --add qq=1` gives Elliott's SU(3) band, and
  `--add coulomb` adds the Coulomb force with $b$ from CoSMo's $\hbar\omega(A)$. `transfer`
  and beta decay (`--final`) take $b$ from the initial nucleus's $A$ for both nuclei, so the
  two are solved with one Hamiltonian; give `--add coulomb=VALUE` ($e^2/b$ in MeV) to choose
  it explicitly. A first line `# --add: H + ...` lists the terms. A CoSMo system file sets
  its own terms and refuses `--add`; `strength`,
  `transfer`, `density` (which report energies of H itself) and multi-GPU runs of `levels`
  (whose eigenvectors stay sharded) refuse `tt` and `jj`. The
  SDI uses the correct pair normalization, which differs from CoSMo's `Delta` in spaces with
  two orbits of equal $l$ and $j$. Definitions and conventions:
  {doc}`../how-it-works/interactions`.

## Solver options (all subcommands)

The lowest states are found by block Lanczos, an iterative eigensolver that advances a block of
vectors together and restarts when its basis is full, keeping the best approximate
eigenvectors (Ritz vectors).

`--m2 2M`
: Twice the total $M$, even for even $A$ and odd for odd $A$. Default 0 or 1, which contains
  every $J$; a basis at larger $|M|$ lacks every $J < |M|$.

`--matvec {auto,gpu}`
: Where $H$ is applied: on the CPU (`auto`) or on the GPU (`gpu`, needs the `gpu` extra).
  Spaces of at most 2,000 states are diagonalized directly.

`--block B`
: Vectors advanced together (default 4).

`--tol TOL`
: Convergence tolerance (default $10^{-8}$): every state stops when
  $\lVert Hy - Ey\rVert \le \mathrm{tol}\cdot\max(1,|E|)$.

`--ncv N`
: Lanczos basis size before a restart (default about 6 per state).

Too small a basis makes restarts stall; the code warns before it starts.

### Advanced options

Rarely needed: the first three are for like-for-like comparisons with KSHELL or CoSMo, the
last caps very long runs.

`--criterion eigenvalue`
: Stop when the eigenvalues settle (change by less than `tol`), as KSHELL does.

`--cosmo-float32`
: Read interaction files in single precision, as CoSMo does, to match CoSMo digit for digit.

`--n-keep K`
: Ritz vectors kept at a restart, to match another code's restart.

`--max-restarts N`
: Give up, unconverged, after this many restarts (default 1000; long multi-GPU runs raise it,
  see {doc}`gpu-runs`).

## `levels`

The lowest levels of a nucleus.

```console
$ cosmo-gpu levels 24Mg sd usdb -n 10
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10
$ cosmo-gpu levels 48Cr fp kb3g --matvec gpu -n 10
$ cosmo-gpu levels 24Mg --snt tests/data/kshell/snt/usdb_from_int.snt
$ cosmo-gpu levels tests/data/cosmo_fsu9/33Al_1hw-.xml
$ cosmo-gpu levels 20Ne sd usdb -n 6 --transitions E2 M1 --moments --b A
```

`--system NAME`
: The system to run in a CoSMo XML that holds several.

`--vectors DIR`
: Write the eigenvectors to `DIR`. On one GPU or the CPU: `vectors.npy` (one row per level,
  in the order of the printed levels) and `levels.npz` (`energies`, `spins`). On several GPUs:
  one shard per rank and `layout.npz`; read them back with
  `cosmo_gpu.distributed.read_vectors(DIR)` (see {doc}`gpu-runs`).

`--checkpoint [DIR]`, `--resume`, `--checkpoint-every SECONDS`
: Several GPUs only (see {doc}`gpu-runs`). Save the solver state in `DIR` (default: the current
  directory; created if needed); without `--resume`, a `DIR` that already holds this run's
  checkpoints is refused.

`--transitions E<λ>|M<λ> ...`
: After the levels, print the blocks [`transitions`](#transitions) prints for each operator
  among the same levels, with `--moments`, `--wu`, `--charges`, `--g` and `--b` as there.
  This is the way to transitions on several GPUs, where the eigenvectors stay sharded: they
  are computed from the shards in the same job (see {doc}`gpu-runs`). Only operators that
  keep the parity of the levels (E2, M1, E4, M3, ...); parity-changing operators and beta
  decay need other states solved, which `transitions` does. Needs the nucleus by name (a
  CoSMo XML has no mass number for the charges and units). If the transitions cannot be
  computed (no good $J$, or a GPU short of memory) the levels are still printed, with the
  reason, and the exit status is 1.

Each output line gives the energy, the excitation energy, $J^\pi$, the isospin $T$ of the
valence nucleons and the residual. A $J$ or $T$ that is not a half-integer is printed with `?`
(for $T$: an interaction or truncation that breaks isospin, see {doc}`../how-it-works/observables`).
With a Lawson term an `N_cm` column is added, and for a CoSMo XML system the energies and $T$
CoSMo stored (`CoSMo E`, `CoSMo T`). On several GPUs the eigenvectors stay sharded, and the
`T` column is left out.

## `transitions`

$B(E\lambda)$ or $B(M\lambda)$ among the lowest levels, and optionally the static moments;
or, with `--op GT|F|beta --final`, beta decay to the neighbouring isobar.

```console
$ cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 --b 1.708 -n 6
$ cosmo-gpu transitions 20Ne sd usdb --op E2 --b A --wu --moments -n 6
$ cosmo-gpu transitions 25Mg sd usdb --op M1 --moments -n 6
```

`--op E<λ>|M<λ>|GT|F|beta`
: The operator: an electric or magnetic multipole of any $\lambda \ge 1$, e.g. `E2` (default),
  `M1`, `E1`, `E3`, `E4`, `M2`, `M3` (Bohr-Mottelson's single-particle operators, see
  {doc}`../how-it-works/observables`); or Gamow-Teller, Fermi, or both (`beta`), which need
  `--final` (see [Beta decay](#cli-beta-decay)).

`--charges EP,EN`
: Effective charges of the electric multipoles (default `1.5,0.5`; for E1 the recoil charges
  $e_p = N/A$, $e_n = -Z/A$ of the nucleus, as CoSMo).

`--g GLP,GSP,GLN,GSN`
: g factors of the magnetic multipoles (default free nucleons, `1,5.5857,0,-3.82608`).
  `--charges` and `--g` are for the electromagnetic operators; with `--op GT|F|beta` they
  are usage errors.

`--b B|A`
: Oscillator length in fm, or `A` for CoSMo's
  $\hbar\omega = 45A^{-1/3} - 25A^{-2/3}$ MeV and $b = \hbar c/\sqrt{\hbar\omega\, m_N}$
  (1.7735 fm for $A = 20$). Without it $B$ is in oscillator units: $e^2b^{2\lambda}$ (E),
  $\mu_N^2 b^{2\lambda-2}$ (M); with it in $e^2\mathrm{fm}^{2\lambda}$ and
  $\mu_N^2\mathrm{fm}^{2\lambda-2}$.

`--wu`
: Add a column with $B$ in Weisskopf units (needs `--b`, except for M1).

`--moments`
: Add the static moments of the levels after the transitions: the quadrupole moment
  $Q = \sqrt{16\pi/5}\,\langle JJ|E2_0|JJ\rangle$ (in $e\,b^2$, or $e\,\mathrm{fm}^2$
  with `--b`) for `--op E2`, the magnetic moment
  $\mu = \sqrt{4\pi/3}\,\langle JJ|M1_0|JJ\rangle$ ($\mu_N$) for `--op M1`. These are
  CoSMo's `<moment>` values.

`--final-hw MIN:MAX`
: For a parity-changing operator: the truncation of the other parity (default `--hw`); for
  beta decay, that of the daughter. With an operator that keeps the parity it would do
  nothing and is a usage error.

$B(\lambda;\,i\to f) = |\langle f\Vert T^\lambda\Vert i\rangle|^2/(2J_i+1)$.

An operator that changes parity (E1, M2, E3, ...) connects the lowest `-n` levels of the
nucleus to the lowest `-n` levels of the other parity, which are solved as well; both
directions are printed. A space of one parity (`sd`, `fp`) has no such states: that is a usage
error. For example, the isovector E1 from the 0ħω ground state of $^{16}$O to its 1ħω states:

```console
$ cosmo-gpu transitions 16O spsdpf fsu9 --parity 1 --hw 0:0 --final-hw 1:1 --op E1 -n 8
```

(cli-beta-decay)=
### Beta decay

```console
$ cosmo-gpu transitions 20F sd usdb --op beta --final 20Ne -n 3
$ cosmo-gpu transitions 22Mg sd usdb --op GT --final 22Na -n 10 --quench 0.77
```

`--final NUCLEUS`
: The daughter: the same $A$ and $Z \pm 1$. $Z_f = Z_i + 1$ is $\beta^-$ ($n\to p$,
  $\sum_k \sigma_k t_-(k)$), $Z_f = Z_i - 1$ is $\beta^+$ or electron capture ($p\to n$).
  Without it, `--op GT|F|beta` is a usage error that names both daughters; an
  electromagnetic operator takes only the nucleus itself.

`--ga GA`, `--quench Q`
: $g_A/g_V$ (default 1.27) and the quenching factor of the Gamow-Teller operator (default 1)
  in $\log ft$. The printed $B(\mathrm{GT})$ is that of the bare $\sigma\tau$.

`--cosmo-logft`
: With `--op GT`: print CoSMo's $\log_{10}(6145/(1.27^2 B))$ instead (`XSHLEMB -ft`; for
  comparisons only). CoSMo writes the same formula for Fermi, where $(g_A/g_V)^2$ does not
  belong; `--op F --cosmo-logft` is refused, as are `--ga` and `--quench` with it (CoSMo's
  formula fixes $g_A/g_V = 1.27$, unquenched).

The lowest `-n` levels of both nuclei are solved: the daughter at the parity of the initial
levels (GT and F keep it), in the window `--final-hw` (default `--hw`) and at its own default
$M$ (`--m2` sets the initial nucleus only). Both level tables are printed as `levels` prints
them, with $T$, then every pair with $B > 10^{-10}$:
$B(\mathrm{F}) = |\langle f\Vert\tau\Vert i\rangle|^2/(2J_i+1)$ and
$B(\mathrm{GT}) = |\langle f\Vert\sigma\tau\Vert i\rangle|^2/(2J_i+1)$ (a free neutron has
$B(\mathrm{GT}) = 3$, a superallowed $0^+\to0^+$ analog decay $B(\mathrm{F}) = 2$), and

$$
\log ft = \log_{10}\frac{K}{B(\mathrm{F}) + (g_A/g_V)^2 q^2 B(\mathrm{GT})},\qquad
K = 2\mathcal{F}t = 6144.48\ \mathrm{s},
$$

with $\mathcal{F}t = 3072.24$ s of the superallowed Fermi decays {cite:p}`hardytowner2020`.
`--op GT` and `--op F` print their own $B$ and $\log ft$ (the other strength set to zero).
No phase-space factor $f$ is computed: half-lives need the decay energies (see
{ref}`beta-decay-theory`). For example:

```text
# 20F -> 20Ne (beta-minus, n -> p), B = |<f||O||i>|^2 / (2 J_i + 1)
# log ft = log10(K / (B(F) + (gA/gV)^2 q^2 B(GT))), K = 6144.48 s, gA/gV = 1.27, q = 1
#      i -> f                  B(F)          B(GT)     log ft
   2+(1) -> 2+(1)          0.000000       0.059320     4.8077
   3+(1) -> 2+(1)          0.000000       0.054635     4.8434
   3+(1) -> 4+(1)          0.000000       0.014046     5.4333
   4+(1) -> 4+(1)          0.000000       0.143242     4.4248
```

## `strength`

A strength function from the ground state (any `--op` that keeps the parity): the distribution of $B$ over all final
states, from a short Lanczos run.

```console
$ cosmo-gpu strength 20Ne sd usdb --op M1 --steps 100
```

`--steps N`
: Lanczos steps (default 100). Takes the `transitions` operator options.

From a $J = 0$ ground state the weights are $B$ values; otherwise they are summed over final
$J$ and labelled so. The peaks are a Lanczos quadrature (see
{ref}`Reconstructing S(E) and ρ(E) <peaks-to-densities>`); `--grid` adds the strength function
read from them without folding:

(cli-strength-grid)=
`--grid=MIN:MAX:STEP`
: Energies (MeV) for a table after the peaks, in the peaks' energy column: Ex, or for
  `transfer --resolved 0` the absolute E. Write it with `=` (`--grid=-120:-80:0.5`): a value
  that starts with `-` is otherwise read as an option. A grid energy within $10^{-9}$ MeV of
  a peak counts that peak as at or below it. Without `--grid` the output is the peaks alone.
  With it,
  each strength function (`transfer`: each channel) is followed by a header line naming the
  interpolation, one `line` row per converged peak (its energy and exact strength, $B$ or $G$)
  and a table: the energy, the cumulative strength at or below it, its lower and upper
  Chebyshev-Markov-Stieltjes bounds, the spread of the cumulative over the four
  interpolations, $S(E)$ per MeV without the lines, and its spread. Above the highest peak the
  cumulative is the total (the sum rule). For example:

  ```console
  $ cosmo-gpu strength 20Ne sd usdb --steps 40 --grid=0:30:0.5
  ```

`--interpolant {linear,pchip}`, `--interpolate-in {L,lnL}`, `--anchor F`
: The spline through the anchors and whether it interpolates the cumulative $L$ or $\ln L$
  (default PCHIP in $L$), and where in each unconverged peak's jump it passes (0 to 1, default
  0.5). `transfer` takes the same options.

Nothing is folded. To compare with measured spectra, fold the model with the resolution as a
separate step ({ref}`Reconstructing S(E) and ρ(E) <peaks-to-densities>`).

(cli-density)=
## `density`

The level density of one basis by stochastic Lanczos quadrature (see
{ref}`level-densities`): no levels are solved for. The command writes the raw
quadrature to a directory; $N(E)$, $\rho(E)$ and plotting are left to the reader (see
below).

```console
$ cosmo-gpu density 22Na sd usdb --out 22Na-density --pivots 32 --steps 150
$ cosmo-gpu density 20Ne sd usdb --out 20Ne-by-j --by-j
```

It takes the system options; `--m2` and `--matvec` as above; and:

`--out DIR`
: Required. Writes `density_quadrature.csv` and `density_meta.json` in `DIR` (created if
  needed). Existing files of these names are refused, never overwritten.

`--pivots R`
: Random pivots (default 32). The statistical error falls as $1/\sqrt{R}$.

`--steps N`
: Lanczos steps per pivot (default 100, capped at the dimension). Sets the energy resolution:
  about (spectral width)$/N$ in the dense part of the spectrum.

`--block B`
: Pivots advanced together, one block product with $H$ per step (default 8).

`--seed S`
: Seed of the pivots (default 0). A seed gives the same pivots for any `--block`, CPU or GPU,
  and any number of GPUs.

`--by-j`
: Split each pivot by $J$ (a Lanczos run on $J^2$) and give each $J$ its own quadrature. Costs
  about $n_J$ times the total density ($n_J$ the number of $J$ values: 29 for 56Fe in the fp
  shell, so a run of 4 pivots × 100 steps takes about 47 minutes on 8 H200s) and keeps $n_J$
  extra blocks of vectors on the device (`plan --density --by-j` counts them).

`--reorthogonalize`
: Keep every Lanczos vector ($N \times B$ vectors in memory): no repeated (ghost) Ritz values.
  The default, the plain recurrence, needs a few blocks of vectors and gives the same level
  counts (the repeated copies are steps at one energy).

The basis is the lowest $M$ by default, which holds every level once; at a larger `--m2` it
holds the levels with $J \ge |M|$. Each parity is one basis (`--parity` where the space has
both). The terms `--add tt`/`jj` are refused (they shift the energies). On several GPUs (one
task per GPU, `--matvec gpu`) the pivots are the same vectors as on one GPU, and rank 0 writes
the files.

`density_quadrature.csv` has a header and one row per Ritz value:

| column | meaning |
| --- | --- |
| `pivot` | pivot index $r$, 0 to $R-1$ |
| `two_j` | $2J$ of the part (`--by-j`), or $-1$ for the whole pivot |
| `k` | index of the Ritz value within the quadrature, from 0, in increasing energy |
| `energy` | Ritz value $\theta_{rk}$ (MeV, eigenvalue of $H$, with `--lawson` of $H + \beta_\mathrm{cm} O$) |
| `weight` | quadrature weight $w_{rk}$ |
| `residual` | Ritz residual $\beta_N \lvert y_{Nk}\rvert$ (MeV); small means a converged level |

Normalization: the weights of one pivot (`two_j` $-1$) sum to $\lVert r\rVert^2 = D$, the
dimension, and $\rho(E) \approx \frac{1}{R}\sum_r\sum_k w_{rk}\,\delta(E - \theta_{rk})$
counts levels (each $J$ once at the lowest $M$). With `--by-j` the rows of one `two_j` estimate
the levels of that $J$, and a part's weights sum to the pivot's share in that $J$; summed over
`two_j` they give the total. Do not fold the rows with a Gaussian: that biases $\rho$ upward
where it grows. `cosmo_gpu.level_density.cumulative` and `density` give $N(E)$ and $\rho(E)$
with standard errors and no kernel (converged Ritz values are exact steps; the count is
interpolated across the others): see
{ref}`Reconstructing S(E) and ρ(E) <peaks-to-densities>`, which has a short function that reads
this file. `density_meta.json` records the system (nucleus, space, Hamiltonian, terms, Lawson
$\beta_\mathrm{cm}$, $2M$, parity, truncation, $D$), the run ($R$, $N$, block, seed, `by_j`,
the $2J$ range, reorthogonalization, the number of GPUs), the code version, the columns and the
normalization. The standard output is a short header with $D$, $R$, $N$, the timings and the
path of the CSV.

## `transfer`

One-nucleon addition or removal strength from the lowest states, with the spectroscopic
factor $S = |\langle f\Vert a^\dagger_j\Vert i\rangle|^2/(2J_f+1)$ of every resolved final
state (for removal, $S$ of adding the nucleon back to the final state).

```console
$ cosmo-gpu transfer 24Mg 25Mg sd usdb --resolved 10 --steps 100
$ cosmo-gpu transfer 24Mg 23Mg sd usdb --resolved 10 --steps 100
```

`FINAL`
: $A+1$ (addition) or $A-1$ (removal), one nucleon away.

`--final-parity {-1,1}`, `--final-hw MIN:MAX`
: Restrict the final space (default: every reachable parity; the `--hw` window).

`--initial N`
: Number of lowest initial states (default 1).

`--resolved N`
: Lowest final states listed individually (default 10).

`--steps N`
: Lanczos steps per strength function (default 0: totals and resolved states only).

`--grid=MIN:MAX:STEP`, `--interpolant`, `--interpolate-in`, `--anchor`
: Per channel, the lines and a table of the cumulative $G$ with its bounds and $S(E)$, without
  folding: as for {ref}`strength <cli-strength-grid>`. Needs `--steps` above 0 (refused
  otherwise: there are no strength functions to read).

Per initial state and orbit it prints the summed strength next to its sum rule, then per final
$J$ the resolved states with their $S$ and the strength function (see
{doc}`../how-it-works/observables`). The final nucleus is solved at whichever of `--m2` ± 1 has
the smaller $|M|$. A final $J$ that cannot be measured at that $M$ is marked
`not measurable at this M`, and its orbit's sum `incomplete at this M`; rerun with another
`--m2` for it.

With `--matvec gpu` inside a Slurm step of several tasks, `transfer` runs on one GPU per task:
both nuclei are solved and the strength computed with the vectors spread over the GPUs, and
rank 0 prints the one-GPU report (see {doc}`gpu-runs`; `plan --transfer` sizes the run).

## `plan`

Checks whether a `levels` run, with `--density` a `density` run (with its `--block`,
`--steps`, `--by-j` and `--reorthogonalize`), or with `--transfer FINAL` a `transfer` run (with
its `--initial`, `--resolved`, `--final-parity` and `--final-hw`), fits on a given number of
GPUs, without a GPU.
See {doc}`gpu-runs`.
