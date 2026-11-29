# The `cosmo-gpu` command

```console
$ cosmo-gpu {levels,transitions,sf,strength,transfer,plan} ...
```

Every subcommand builds the M-scheme basis of one nucleus, diagonalizes $H$ for its lowest
states and then does its own work. They share two groups of options: how the **system** is
given (space, Hamiltonian, truncation) and how the **eigensolver** runs. Options are never
abbreviated (`allow_abbrev=False`): type them in full.

Exit status: 0 on success; 1 when the requested states did not all converge (the levels are
still printed, with a warning); 2 for bad input (unknown space or Hamiltonian, an empty basis,
a bad truncation string, a missing file), reported as a usage error.

## Specifying the system (all subcommands)

`NUCLEUS`
: The nucleus, e.g. `24Mg`. For `levels` it may instead be a CoSMo system file ending in
  `.xml` (see {doc}`inputs`).

`SPACE HAMILTONIAN`
: A CoSMo valence space and a Hamiltonian from the catalogue, e.g. `sd usdb`,
  `spsdpf fsu9`, `psdpf psdpf`, `fp kb3g`.

`--snt FILE`
: A KSHELL `.snt` file instead of `SPACE HAMILTONIAN`.

`-n, --nev N`
: Number of lowest states (default 10).

`--parity {-1,1}`
: Total parity. Required in mixed-parity spaces (such as `spsdpf` or `psdpf`).

`--hw MIN:MAX`
: Oscillator quanta above the lowest configuration, e.g. `1:1` (see {doc}`truncations`).

`--rejection ORBS:TYPE:NMIN:NMAX`
: An occupation window, e.g. `0f5,1p3,1p1:pn:0:4` (repeatable; see {doc}`truncations`).

`--lawson BETA_CM`
: Add the Lawson term $\beta_\mathrm{cm}(A H_\mathrm{cm}/\hbar\omega - 3A/2)$ with
  `BETA_CM` in MeV, as KSHELL's `beta_cm` ($=\beta\hbar\omega/A$; the Gloeckner-Lawson
  $\beta = 10$ with $\hbar\omega = 41A^{-1/3}$ is $410A^{-4/3}$). An inert core is folded in as
  KSHELL does. Refused for Hamiltonians that already carry a Lawson term (see {doc}`lawson`).

`--cosmo-float32`
: Round interaction-file numbers to single precision, as CoSMo's parser does. Use it to
  compare with CoSMo digit for digit.

## Eigensolver options (all subcommands)

`--m2 2M`
: Doubled total $M$. The default is 0 (even $A$) or 1 (odd $A$), which contains every $J$;
  states with $J < |M|$ are absent at larger $M$.

`--matvec {auto,otf,gpu}`
: Where $H$ is applied: on the fly from tables on the CPU (`auto`, `otf`; Numba) or on the GPU
  (`gpu`; needs the `gpu` extra). At 2,000 states or fewer, every path builds $H$ from the
  tables and diagonalizes it densely. Inside an `srun` step with several tasks, `gpu`
  distributes the solve over one GPU per task (see {doc}`gpu-runs`).

`--block B`
: Lanczos block size (default 4; fastest end to end on the GPU).

`--tol TOL`
: Convergence tolerance (default $10^{-8}$).

`--ncv N`
: Lanczos basis size before a restart (default $\max(6\,n_\mathrm{ev},\ n_\mathrm{ev} + 6B)$,
  capped by the dimension).

`--n-keep K`
: Ritz vectors kept at a restart (default $(n_\mathrm{cv} + n_\mathrm{ev})/2$, at least
  $n_\mathrm{ev} + B$).

`--criterion {residual,eigenvalue}`
: `residual` (default): $\lVert Hy - \theta y\rVert \le \mathrm{tol}\cdot\max(1, |\theta|)$
  for every wanted pair. `eigenvalue`: the wanted Ritz values change by less than `tol`
  between steps, KSHELL's test, for like-for-like comparisons (see {doc}`../physics/lanczos`).

`--start-hw MIN:MAX`
: Start Lanczos from the lowest states of this smaller ħω window (e.g. `1:1` inside `1:3`).

`--start-rejection ORBS:TYPE:NMIN:NMAX`
: Start from the lowest states of this smaller occupation truncation (repeatable; with or
  without `--start-hw`). The start truncation applies on top of the run's own.

`--max-restarts N`
: Give up, unconverged, after this many thick restarts (default 1000; counted across resumes).

A run warns before it starts when the basis is too small for the number of states (fewer than
two new blocks per restart cycle; see {ref}`the convergence cliff <convergence-cliff>`).

## `levels`

The lowest levels of a nucleus.

```console
$ cosmo-gpu levels 24Mg sd usdb -n 10
$ cosmo-gpu levels 33Al spsdpf fsu9 --parity -1 --hw 1:1 -n 10
$ cosmo-gpu levels 48Cr fp kb3g -n 10                 # H on the fly, never stored
$ cosmo-gpu levels 48Cr fp kb3g --matvec gpu -n 10    # on a GPU node, with the gpu extra
$ cosmo-gpu levels 24Mg --snt tests/data/kshell/snt/usdb_from_int.snt
$ cosmo-gpu levels tests/data/cosmo_fsu9/33Al_1hw-.xml
```

Extra options:

`--system NAME`
: The system to run in a CoSMo XML file that holds several.

`--vectors DIR`
: Write the eigenvectors (`vectors.npy`, `levels.npz`) to `DIR`. In a multi-GPU run each rank
  writes its shard, plus `layout.npz`.

`--checkpoint DIR`, `--resume`, `--checkpoint-every SECONDS`
: Multi-GPU only: save the solver state at the first restart after every `SECONDS` (default
  3600), and continue from `DIR` (see {doc}`gpu-runs`).

The output lists, per level, the energy, the excitation energy, $J^\pi$, and the residual; a
$J$ that is not a half-integer within $10^{-4}$ is printed with a `?`. With a CoSMo system file
the dimension is checked against CoSMo's and CoSMo's energies are printed alongside. With a
Lawson term the `N_cm` column gives $\langle N_\mathrm{cm}\rangle$ per level (see
{doc}`lawson`).

`levels` is the only subcommand that runs on several GPUs.

## `transitions`

B(E2) or B(M1) among the lowest levels.

```console
$ cosmo-gpu transitions 24Mg sd usdb --op E2 --charges 1.5,0.5 -n 6
```

`--op {E2,M1}`
: The operator (default E2).

`--charges EP,EN`
: E2 effective charges (default `1.5,0.5`).

`--g GLP,GSP,GLN,GSN`
: M1 g factors (default free nucleons, `1,5.5857,0,-3.82608`).

`--b B`
: Oscillator length in fm, which sets the E2 units (default 1.0, i.e. $e^2b^4$).

Conventions: $B(k;\,i\to f) = |\langle f\Vert T^k\Vert i\rangle|^2/(2J_i+1)$ with Edmonds'
Wigner-Eckart theorem, $j = l + s$ coupling and oscillator radial functions positive at the
origin (as KSHELL); magnetic moments in $\mu_N$.

## `sf`

Spectroscopic factors for adding one nucleon, between the lowest states of $A$ and $A+1$.

```console
$ cosmo-gpu sf 24Mg 25Mg sd usdb -n 3
```

`FINAL`
: The final nucleus ($A + 1$: one proton or one neutron more).

`--final-parity {-1,1}`
: Parity of the $A+1$ states (default: both in mixed-parity spaces, otherwise as `--parity`;
  a p-shell nucleon flips the parity on its own, e.g. 6Li → 7Li).

The output is $S = |\langle f\Vert a^\dagger_j\Vert i\rangle|^2/(2J_f+1)$ for every initial
state, final state and orbit with $S > 10^{-12}$.

## `strength`

A Lanczos strength function of E2 or M1 from the ground state.

```console
$ cosmo-gpu strength 20Ne sd usdb --op M1 --steps 100
```

`--steps N`
: Lanczos steps (default 100). Takes the operator options of `transitions`.

From a $J = 0$ ground state the weights are $B$ values to $J = k$; otherwise they are
$|\langle f M|T_0|i M\rangle|^2$ at the run's $M$, summed over final $J$, and labelled so.
See {doc}`../physics/strength`.

## `transfer`

One-nucleon addition or removal strength from the lowest states, as resolved spectroscopic
factors for the lowest final states and as J-resolved strength functions for the rest.

```console
$ cosmo-gpu transfer 24Mg 25Mg sd usdb --resolved 10 --steps 100
$ cosmo-gpu transfer 24Mg 23Mg sd usdb --resolved 10 --steps 100
```

`FINAL`
: The final nucleus, $A+1$ (addition) or $A-1$ (removal), one proton or one neutron away.

`--final-parity {-1,1}`
: Do only this final parity (default: every parity one nucleon can reach).

`--final-hw MIN:MAX`
: ħω window of the final space (default: `--hw`).

`--initial N`
: Number of lowest initial states (default 1).

`--resolved N`
: Number of lowest final states resolved individually (default 10).

`--steps N`
: Lanczos steps per strength function (default 0: totals and resolved states only).

For each initial state and orbit the output prints the summed reduced strength
$G = \sum_f |\langle f\Vert T\Vert i\rangle|^2/(2J_i+1)$ next to its sum rule ($n_j$ for
removal, $(2j+1) - n_j$ for addition), and then per final $J$: the total, the part not in the
resolved states, the resolved states with their spectroscopic factor $S$, and the strength
function. A final $J$ that cannot be measured at this $M$ (a vanishing 3j factor or
$J_f < |M_f|$) is flagged, with the advice to rerun at another `--m2`. With `--matvec gpu` the
pivots, $J$ split and strength functions run on the device. See {doc}`../physics/strength`.

## `plan`

Predicts the device memory per GPU of a `levels` run for several GPU counts, whether the
requested solver setting fits, a setting that fits if it does not, and the fewest GPUs the
request needs. It builds the basis and counts the tables, but builds no tables and needs no GPU.

```console
$ cosmo-gpu plan 56Ni fp gx1a -n 10 --gpus 1,4,8 --device h200
```

It takes the system options, `--m2`, `--block`, `--ncv`, `--n-keep`, and `--gpus N[,N...]`
with `--device {v100,a100-40,l40s,a100-80,h100,h200}` or `--gpu-mem GB`. See {doc}`plan`.
