# The Lawson term

A space that spans more than one major shell (`spsdpf`, `psdpf`) contains states in which the
center of mass of the nucleus is excited instead of its intrinsic motion. These spurious states
are pushed out of the low-lying spectrum by adding the Lawson term {cite:p}`gloeckner1974`,
$\beta_\mathrm{cm}\,O$, to the Hamiltonian, with

$$
O = \frac{A\,H_\mathrm{cm}}{\hbar\omega} - \frac{3A}{2},
$$

whose eigenvalues are $A\,N_\mathrm{cm}$: zero for states with the center of mass in its
ground state. The physics is on {doc}`../physics/center-of-mass`; this page is about using it.

## Adding a Lawson term: `--lawson BETA_CM`

```console
$ cosmo-gpu levels 20Ne --snt tests/data/kshell/snt/psdpf_A20.snt --parity -1 --hw 1:1 --lawson 10
```

`BETA_CM` is in MeV and has the meaning of KSHELL's `beta_cm` {cite:p}`kshell`:
$\beta_\mathrm{cm} = \beta\hbar\omega/A$ (as in OXBASH), so both codes take the same number.
The Gloeckner-Lawson choice $\beta = 10$ with $\hbar\omega = 41A^{-1/3}$ MeV is
$\beta_\mathrm{cm} = 410\,A^{-4/3}$ MeV.

With `--lawson`, the printed energies are $\langle H\rangle = E - \beta_\mathrm{cm}\langle
O\rangle$, and a column `N_cm` gives $\langle O\rangle/A$ per level, as KSHELL reports them.
In a multi-GPU run the eigenvectors stay sharded on the ranks, so the raw eigenvalues of
$H + \beta_\mathrm{cm} O$ are printed with a note instead.

## Hamiltonians that already carry one

Several catalogue Hamiltonians include the term as an ordinary interaction file, scaled by 10
(that is, $\beta_\mathrm{cm} = 10$ MeV), or as CoSMo's `Lawson="beta"` attribute:

| Catalogue entry | Lawson term | Built-in $\beta_\mathrm{cm}$ |
| --- | --- | --- |
| `psdpf psdpf` {cite:p}`psdpf` | `com.int` × 10: the Strasbourg operator for a 4He core | 10 MeV |
| `spsdpf fsu9`, `fsu11`, `wbp`, `wbt`, ... | `spsdpfcm.int` × 10 | 10 MeV |
| other spaces | `psdcm.int`, `sdpfcm.int`, `sdf7p3cm.int` × scale | the scale |
| `spsdpfg9 fsux` | attribute `Lawson="10"` | 10 MeV |

cosmo_gpu recognizes these files by name (`modelspace.CM_FILES`) and adds up their scales
(`HamiltonianSpec.builtin_lawson`). Every one of them equals this code's own operator $O$ to
its printed digits (`tests/test_center_of_mass.py`). For such a Hamiltonian:

- the term is applied on reading, exactly as CoSMo applies it;
- `--lawson` is refused, because it would add a second term;
- the energies are printed unshifted (they include $\beta_\mathrm{cm}\langle O\rangle$, as
  CoSMo prints them), with the `N_cm` column per level.

```console
$ cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1 -n 10     # N_cm column printed
$ cosmo-gpu levels 20Ne spsdpf fsu9 --parity -1 --hw 1:1 --lawson 10
cosmo-gpu: error: the Hamiltonian already carries a Lawson term (beta_cm = 10 MeV); --lawson would add a second one
```

A `.snt` file carries no such marker, so `--lawson` is never refused with `--snt`: add the
term only when the file does not include it. (The repository's converted `psdpf_A*.snt` files
leave `com.int` out; its `fsu9_A*.snt` files keep `spsdpfcm.int`.)

## Inert cores

$O$ is the operator of all $A$ nucleons. With an inert core (`psdpf` has a 4He core), the core
orbits are the lowest oscillator orbits outside the valence space, filled with the core
nucleons of each species, and the core-valence pairs are folded over the filled core into the
one-body part of $O$. This is KSHELL's convention, and that of the Strasbourg `com.int` that
CoSMo's psdpf Hamiltonian carries: the folded operator equals `com.int` to its printed digits,
and `psdpf` with its folded 4He core gives the same spectra as `spsdpf` with the 0s shell
held full.

CoSMo's own `Lawson=` attribute (`GenerateCMINT`) does not fold the core. The two agree in
spaces without a core, which is where the catalogue uses the attribute; in a space with a core
cosmo_gpu warns that its levels will differ from CoSMo's.

Warnings you may see:

- *a core of N nucleons does not fill whole oscillator shells*: the core's own center of mass
  is then not in its ground state, and $O$ is off by a constant;
- *the space lacks some orbits of its oscillator shells*: the center-of-mass motion is not
  separable there, and $N_\mathrm{cm}$ is only approximate.

## Reading $N_\mathrm{cm}$

The Lawson term separates spurious states cleanly only in a **complete** Nħω truncation (all
orbits of every shell involved, a full window such as 0–2ħω or 1ħω above a closed
configuration). Then $O$ has exactly the eigenvalues $0, A, 2A, \ldots$, and with
$\beta_\mathrm{cm} = 10$ MeV the spurious states sit about $10A$ MeV up. With any other
truncation, or with an inert core (excitations out of the core are not in the space), the
separation is approximate: read the per-level $N_\mathrm{cm}$ instead of assuming it. In the
20Ne 1ħω⁻ FSU9 example, $\langle O\rangle$ is about $10^{-4}$ for the ten lowest levels
($N_\mathrm{cm}\sim10^{-5}$; KSHELL prints the same $\langle O\rangle$): they are not
spurious. A level with $N_\mathrm{cm}$ near 1 is.
