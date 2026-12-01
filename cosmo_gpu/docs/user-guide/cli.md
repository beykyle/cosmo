# Command reference

```console
$ cosmo-gpu {levels,transitions,strength,transfer,plan} ...
```

Every subcommand builds the M-scheme basis of one nucleus, finds its lowest states, and then
does its own work with them. They all share the same options for describing the system and for
running the solver, listed first below. Options must be typed in full.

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
: A valence space and Hamiltonian from CoSMo's catalogue, e.g. `sd usdb`, `spsdpf fsu9`.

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

Each output line gives the energy, the excitation energy, $J^\pi$, the isospin $T$ of the
valence nucleons and the residual. A $J$ or $T$ that is not a half-integer is printed with `?`
(for $T$: an interaction or truncation that breaks isospin, see {doc}`../how-it-works/observables`).
With a Lawson term an `N_cm` column is added, and for a CoSMo XML system the energies and $T$
CoSMo stored (`CoSMo E`, `CoSMo T`). On several GPUs the eigenvectors stay sharded, and the
`T` column is left out.

## `transitions`

B(E2) or B(M1) among the lowest levels.

```console
$ cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 --b 1.708 -n 6
```

`--op {E2,M1}`
: The operator (default E2).

`--charges EP,EN`
: E2 effective charges (default `1.5,0.5`).

`--g GLP,GSP,GLN,GSN`
: M1 g factors (default free nucleons).

`--b B`
: Oscillator length in fm (default 1, i.e. results in $e^2b^4$).

$B(k;\,i\to f) = |\langle f\Vert T^k\Vert i\rangle|^2/(2J_i+1)$.

## `strength`

An E2 or M1 strength function from the ground state: the distribution of $B$ over all final
states, from a short Lanczos run.

```console
$ cosmo-gpu strength 20Ne sd usdb --op M1 --steps 100
```

`--steps N`
: Lanczos steps (default 100). Takes the `transitions` operator options.

From a $J = 0$ ground state the weights are $B$ values; otherwise they are summed over final
$J$ and labelled so.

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

Per initial state and orbit it prints the summed strength next to its sum rule, then per final
$J$ the resolved states with their $S$ and the strength function (see
{doc}`../how-it-works/observables`). The final nucleus is solved at whichever of `--m2` ± 1 has
the smaller $|M|$. A final $J$ that cannot be measured at that $M$ is marked
`not measurable at this M`, and its orbit's sum `incomplete at this M`; rerun with another
`--m2` for it.

## `plan`

Checks whether a `levels` run fits on a given number of GPUs, without a GPU. See
{doc}`gpu-runs`.
