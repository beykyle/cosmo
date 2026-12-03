# Interactions from formulas

Besides interaction files, a Hamiltonian can carry two-body terms built from formulas: CoSMo's
`Coulomb` and `Delta` attributes in a system file (see {doc}`../user-guide/inputs`), or
`--add TERM=VALUE` on the command line (see {doc}`../user-guide/cli`), where `none` as the
Hamiltonian makes them the whole H. All strengths are in MeV.

| Term | H | Strength | Added to |
|---|---|---|---|
| `delta` (`Delta`) | surface delta interaction | $A$ | isospin TBMEs ($T = 0, 1$) |
| `coulomb` (`Coulomb`) | $e^2/\lvert\mathbf r_1-\mathbf r_2\rvert$ between protons | $e^2/b$ | pp only |
| `pairing` | $-G\,P^\dagger P$ | $G$ | isospin TBMEs ($J = 0$, $T = 1$) |
| `qq` | $-\chi\, Q\cdot Q$ | $\chi$ | m-scheme H |
| `tt`, `jj` | $TT\,T_-T_+$, $JJ\,J^2$ | $TT$, $JJ$ | m-scheme H, expectation value subtracted per level |

The terms are added where they are defined (`cosmo_gpu.solve.build_interaction`): the files,
SDI and pairing as isospin TBMEs; then proton-neutron form, with Coulomb added to pp; then the
m-scheme, with $Q\cdot Q$ and the Lawson, TT and JJ terms. Without terms the Hamiltonian is
built exactly as before.

## Conventions

Matrix elements are normalized and antisymmetrized, $V_{JT}(ab,cd) = \langle ab;JT|V|cd;JT\rangle$,
single-particle states couple $j = l + s$, and oscillator radial functions have $b = 1$ and are
positive at the origin, so lengths are in units of $b$. Relative and center-of-mass coordinates
are $\mathbf r = (\mathbf r_1-\mathbf r_2)/\sqrt2$ and $\mathbf R = (\mathbf r_1+\mathbf r_2)/\sqrt2$,
both with the same $b$; the Talmi-Moshinsky brackets {cite:p}`talmi1952,moshinsky1959` are
computed from Trlifaj's formula {cite:p}`trlifaj1972`, in CoSMo's phase convention.

## Surface delta interaction

$V = -4\pi A\,\delta(\mathbf r_1-\mathbf r_2)\,\delta(r_1-R_0)$ with the radial integrals
replaced by $(-1)^{n_a+n_b+n_c+n_d}$ {cite:p}`brussaardglaudemans1977,lawson1980`:

$$
V_{JT}(ab,cd) = -A\,\frac{(-1)^{j_a+j_b+j_c+j_d}}{2J+1}
\sqrt{\frac{(2j_a+1)(2j_b+1)(2j_c+1)(2j_d+1)}{(1+\delta_{ab})(1+\delta_{cd})}}
\Big[\tfrac{1+(-1)^T}{2}\, C^{J1}_{j_a\frac12 j_b\frac12} C^{J1}_{j_c\frac12 j_d\frac12}
+ (-1)^{l_b+l_d+j_b-j_d}\,\tfrac{1-(-1)^{J+T+l_c+l_d}}{2}\,
C^{J0}_{j_a\frac12 j_b-\frac12} C^{J0}_{j_c\frac12 j_d-\frac12}\Big],
$$

times $(-1)^{n_a+n_b+n_c+n_d}$, with the same $A$ for $T = 0$ and $T = 1$, as CoSMo.
$\delta_{ab}$ is 1 for a pair in one orbit only. CoSMo sets it to 1 for any two orbits of equal
$l$ and $j$ (0s1/2 and 1s1/2 in spsdpf), which halves those elements; this code does not
reproduce that, so `Delta` agrees with CoSMo only in spaces without such orbits (sd, fp, ...).

## Coulomb and $|\mathbf r_1-\mathbf r_2|^k$

$\lvert\mathbf r_1-\mathbf r_2\rvert^k = 2^{k/2} r^k$ in the relative coordinate: each pair is
recoupled from jj to LS with 9j symbols, transformed to relative and center-of-mass oscillator
states with the brackets, and the relative radial integrals $\langle n l|r^k|n' l\rangle$ are
taken in closed form; only relative states with $l + S + T$ odd survive antisymmetry
(CoSMo's `rToTheK_IT`). The Coulomb force is the $k = -1$, $T = 1$ part times $e^2/b$, added to
pp only, so isospin is no longer conserved: $T$ then prints with a `?`. A TT term still comes
off exactly, as $TT\,\langle T_-T_+\rangle$ in each eigenvector (see {doc}`../user-guide/inputs`).

To choose $e^2/b$: $e^2 = 1.44$ MeV fm and the oscillator length
$b = \hbar c/\sqrt{\hbar\omega\, m c^2}$ with CoSMo's $\hbar\omega = 45A^{-1/3} - 25A^{-2/3}$
MeV (`cosmo_gpu.units.coulomb_strength`; e.g. 0.82 MeV at $A = 18$), which bare `--add coulomb`
uses. CoSMo's `Coulomb="x"` is $e^2/b = x$ directly.

Across shells, bra and ket pairs can have different oscillator quanta; a bracket whose relative
$n$ would be negative vanishes. CoSMo's code evaluates such brackets too (with $n = -1$), and
they come out zero there as well: CoSMo's and this code's elements agree to $5\times10^{-13}$
for all 2308 $T = 0, 1$ elements of spsdpf, either way round.

## Pairing and $Q\cdot Q$

Monopole pairing $H = -G P^\dagger P$, $P^\dagger = \sum_a \sum_{m>0} (-1)^{j_a-m}
a^\dagger_{am} a^\dagger_{a,-m}$, is isospin invariant (pp, nn and pn $T = 1$):
$V_{J=0,T=1}(aa,bb) = -\tfrac{G}{2}\sqrt{(2j_a+1)(2j_b+1)}$. In one $j$ shell (or degenerate
orbits, $\Omega = \sum_a (2j_a+1)/2$) like nucleons have
$E = -\tfrac{G}{4}(n-v)(2\Omega-n-v+2)$ for seniority $v$.

$H = -\chi\, Q\cdot Q$ with $Q_\mu = r^2 Y_{2\mu}$ ($b = 1$) the one-body operator of the
model space, $Q\cdot Q$ including its one-body part. In one oscillator shell this is Elliott's
quadrupole {cite:p}`elliott1958`, $Q\cdot Q = \tfrac{5}{16\pi}(4C_2 - 3L^2)$, so with degenerate
single-particle energies 20Ne in sd has the SU(3) (8,0) band
$E(L) = -\chi\,\tfrac{5}{16\pi}\,(352 - 3L(L+1))$:

```console
$ cosmo-gpu levels 20Ne sd none --add qq=1
```

Spaces with two orbits of equal $l$ and $j$ are refused for `qq` (the one-body part would
connect them).

## Checks

Against CoSMo (6-decimal energies of its runs, `tests/test_cosmo_stage7.py`): SDI alone and with
USDB single-particle energies in 20Ne, SDI with USDB in 22Na (with the `<matrix>` precedence),
Coulomb with USDB in 18Ne and 20Ne, and Coulomb across shells with FSU9 in 20Ne 1ħω⁻, all to
$6\times10^{-7}$ MeV (e.g. the 18Ne ground state with Coulomb, $-11.406038$ MeV). Coulomb
elements equal the multipole expansion with Slater integrals by quadrature; $r^2$ elements equal
their one-body pieces; SDI, pairing and $Q\cdot Q$ reproduce their closed forms above
(`tests/test_formulas.py`, `tests/test_cli_ops.py`).
