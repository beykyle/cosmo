# The eigensolver

Lanczos and Davidson are both Krylov methods: they build a small subspace from repeated
multiplies by $H$ and diagonalize $H$ inside it. Almost all of the time goes into the
multiplies, so how cheap one multiply is matters more than the choice of solver, as long as
two codes being compared stop on the same rule.

## CoSMo's Davidson and this code's Lanczos

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} CoSMo: Davidson
- Adds one correction vector per unconverged state per iteration, preconditioned by the
  diagonal of $H$.
- One multiply per vector: with 10 states, 400 iterations cost about 4,150 multiplies.
- Needs $H$ stored, since every multiply reads it.
- Stops on the eigenvector error (default cap of 400 iterations).
:::

:::{grid-item-card} cosmo_gpu: block thick-restart Lanczos
- Multiplies a block of 4 vectors at once, which the GPU kernel does for little more than the
  cost of one.
- Keeps a basis of about 6 vectors per state; at each restart it keeps the best Ritz vectors
  and continues, with full reorthogonalization.
- Stops on the residual by default, or on KSHELL's rule for like-for-like comparisons.
- For every state of a small space, a dense solve instead (see {doc}`../gpu/dense`).
:::
::::

No speedup is claimed from the eigensolver itself: Davidson and block Lanczos need comparable
numbers of multiplies.

## Block thick-restart Lanczos

The solver is the thick-restart Lanczos method {cite:p}`wu2000` in block form, the same family
as KSHELL's {cite:p}`kshell`. It sees $H$ only as a function mapping a block of vectors
$(b, D)$ to $H$ applied to each row, so the dense, CPU, GPU and multi-GPU operators are
interchangeable, and it touches vectors only through a small backend interface (NumPy or CuPy:
dot products, axpy, scaling, copies, norms). Only small projected matrices (at most
$n_\mathrm{cv}\times n_\mathrm{cv}$) live on the host.

Block size $b$
: 4 by default (`--block`). Larger blocks are cheaper per vector (about 1.5× from 4 to 16
  vectors with the original GPU kernel), but Lanczos needs 2 to 3× more multiplies at block 8
  or 16, so block 4 is fastest end to end.

Basis size $n_\mathrm{cv}$
: At most $\max(6\,n_\mathrm{ev},\ n_\mathrm{ev} + 6b)$ vectors by default (`--ncv`), capped
  by the dimension.

Thick restart
: When the basis is full, keep $(n_\mathrm{cv} + n_\mathrm{ev})/2$ Ritz vectors (at least
  $n_\mathrm{ev} + b$; `--n-keep` overrides) plus the residual block, and continue. The
  projections of $HV_j$ on the whole basis fill the projected matrix directly, so no special
  arrowhead bookkeeping is needed after a restart.

Reorthogonalization
: Full, two passes, against the retained basis. A block with nearly dependent directions is
  rebuilt explicitly: small directions are projected off the basis and kept unless they are at
  rounding level, and only true rank loss (such as repeated start vectors) is replaced by
  random vectors. A threshold on Gram eigenvalues alone either normalizes noise ($10^{-24}$) or
  drops real directions and undercounts residuals ($10^{-12}$).

Precision
: FP64 throughout.

## Stopping rules

`--criterion residual` (default)
: Every wanted Ritz pair satisfies
  $\lVert Hy - \theta y\rVert \le \mathrm{tol}\cdot\max(1, |\theta|)$.

`--criterion eigenvalue`
: The wanted Ritz values change by less than `tol` (absolute) between steps: KSHELL's rule.

The second stops much earlier for the same energies, because the error of a Ritz value is
about $\text{residual}^2/\text{gap}$. On 28Si sd and 48Cr at block 4 (KSHELL's
`max_lanc_vec` 60, `n_restart_vec` 15), all ten energies are within $10^{-4}$ MeV of the
converged values after 280 multiplies here and 260 (28Si) or 284 (48Cr) in KSHELL; to full
convergence the residual test at $10^{-8}$ needs 500 and 676 multiplies, against KSHELL's 352
and 412 on its own rule (whose $10^{-8}$ run leaves errors of 2 to $4\times10^{-8}$ MeV).
Under the same rule, this solver needs slightly fewer multiplies than KSHELL.

:::{admonition} Like-for-like comparison policy
:class: important

A speedup against KSHELL or CoSMo is quoted only when both codes stop on the same rule with
the same tolerance and, where the codes allow it, the same block, basis and restart sizes, and
each number states those settings (`--criterion eigenvalue --tol ... --block ... --ncv ...
--n-keep ...`). Per-multiply rates do not depend on the stopping rule and are compared
directly. CoSMo's Davidson cannot be put on KSHELL's rule, so its end-to-end times are given
for reference only. See {doc}`../performance`.
:::

(convergence-cliff)=
## The convergence cliff

Each restart cycle adds $(n_\mathrm{cv} - n_\mathrm{keep} - b)/b$ new blocks. With fewer than
about two, a restart throws away most of the Krylov polynomial it just built and convergence can
stall:

| Case | $n_\mathrm{cv}$ | Multiplies to converge |
| --- | --- | --- |
| 33Al FSU9 1ħω⁻, 10 states, block 4 | 60 | 1,260 |
| | 40 | 1,272 |
| | 30 | 1,504 |
| | 26 | 7,256 |

28Si spsdpf 1–3ħω⁻ at $n_\mathrm{cv} = 30$ (one block per cycle) still had $E_0$ 22 MeV above
the $n_\mathrm{cv} = 60$ run (five blocks per cycle) after 7,000 multiplies. The solver
therefore warns before a run that would add fewer than two blocks per cycle ("raise `--ncv`,
with more GPUs if it does not fit, or lower `--n-keep`"), and the progress log warns when the
ground-state residual has not fallen tenfold in 3,000 multiplies.

## Start vectors

Random start vectors are seeded and identical for any number of GPUs, so a run is reproducible
across layouts. A warm start embeds the lowest states of a smaller truncation of the same
space (`--start-hw`, `--start-rejection`), which skips the early descent of a large solve; it
receives a small random admixture so that levels of $J$ absent from the start vectors are
still found (see {ref}`warm starts <warm-starts>`).

## Angular momentum

The run is at $M$ equal to the lowest $J$ wanted, and states of higher $J$ appear in the same
run. $J$ is read from $\langle J^2\rangle = \lVert J_+\psi\rVert^2 + M(M+1)$ per Ritz vector,
with $J_+$ in the same table format as $H$. $H$ conserves $J$, so the Krylov space mixes $J$
only through rounding.
