# Validation

cosmo_gpu is checked against CoSMo {cite:p}`cosmo`, KSHELL {cite:p}`kshell`, the published
PSDPF results {cite:p}`psdpf` and a brute-force reference that stores $H$ element by element.
All of these checks are automated tests.

## Summary

| Reference | Agreement |
| --- | --- |
| KSHELL, same interaction file | $10^{-8}$ MeV (lowest 10 states per tested case; lowest 8 in the multi-GPU $10^8$-state check), identical $J$ |
| CoSMo energies | $6\times10^{-7}$ MeV (its printed digits), identical $J$ |
| CoSMo operators | B(E2) $2\times10^{-5}$ relative, occupations $6\times10^{-6}$, spectroscopic factors $2\times10^{-5}$, M1 within $5\times10^{-5}$ |
| PSDPF paper | all printed digits |
| Internal | tables and kernels $10^{-13}$ relative; sum rules $10^{-10}$ |

## KSHELL

Both codes read the same KSHELL interaction file, converted from the repository's files by
KSHELL's own converter; KSHELL's energies are read at full precision.

| Quantity | Cases | Agreement |
| --- | --- | --- |
| Dimensions, energies, $J$ | sd USDB: 20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si | $10^{-8}$ MeV |
| | pf KB3G: 44Ti, 46Ti, 48Cr | $10^{-8}$ MeV |
| | spsdpf FSU9: 33Al 0ħω⁺ and 1ħω⁻, 20Ne and 22Na 1ħω⁻ | $10^{-8}$ MeV |
| With a Lawson term | psdpf 1ħω⁻: 17O, 20Ne; spsdpf 1ħω⁻: 20Ne; spsdpf 0–2ħω⁺: 12C, 16O | $10^{-8}$ MeV; $\langle O\rangle$ to KSHELL's printed digits |
| Several GPUs, $10^8$ states | spsdpf 1–3ħω⁻: 24Mg ($2.06\times10^8$); pf KB3G: 52Fe and 54Fe ($1.1\times10^8$, $3.5\times10^8$) | lowest 8 states to $10^{-8}$ MeV, identical $J$ (passes) |
| B(E2), B(M1) | 20Ne, 24Mg, 44Ti, 33Al 0ħω⁺, against KSHELL's `transit.exe` | $10^{-7} + 10^{-4}\,|B|$ |
| Occupations | the same cases | KSHELL's printed digits |

## CoSMo

Against CoSMo's `DEXHVJTcsb` (energies), `XSHLEMB` (E2, M1), `XSHLAO` (occupations) and
`XSHLSF` (spectroscopic factors), with interaction files read in single precision as CoSMo
reads them. States CoSMo did not converge are not compared.

| Quantity | Cases | Agreement |
| --- | --- | --- |
| Energies and $J$ | sd USDB: 18O, 19O, 20Ne, 22Na, 24Mg, 25Mg, 26Al, 28Si | $6\times10^{-7}$ MeV |
| | spsdpf FSU9: 33Al 0ħω⁺ and 1ħω⁻, 20Ne 1ħω⁻, 22Na 1ħω⁻ (2 converged CoSMo states) | $6\times10^{-7}$ MeV |
| Basis dimensions | every committed CoSMo system file, plus the 22Na, 24Mg, 28Si 1ħω⁻ dimensions of CoSMo runs (up to 3,834,452) | exact |
| Occupation truncation | 24Mg USDB, at most 2 nucleons in 1s1/2 + 0d3/2 | 2,829 states, exact |
| Operators | sd USDB | as in the summary |
| Neutron transfer around 24Mg | PSDPF, 76 states matched by label | $\Delta A^2 \le 2.9\times10^{-4}$, $\Delta E_x \le 5.8$ keV |

In the 24Mg transfer runs of {doc}`tutorials/04-mg-transfer` (checked by
`tools/mg_transfer.py`), every sum rule closes to $6\times10^{-15}$ for the ground state and the
2⁺₁ and 4⁺₁, and proton transfer (25Al, 23Na) equals neutron transfer to $3.4\times10^{-12}$, as
isospin symmetry requires without Coulomb. CoSMo's sums over its fp states are incomplete
because its higher states are not converged.

### Comparing with CoSMo yourself

- CoSMo reads interaction files in single precision, which moves levels by about $10^{-6}$ MeV:
  use `--cosmo-float32`.
- CoSMo's Davidson solver can leave some requested states unconverged; check its eigenvector
  errors.
- CoSMo's M1 strengths are $2.5\times10^{-5}$ (relative) lower than this code's and KSHELL's.
- CoSMo's Nħω reference configuration is its first m-orbits in file order; this matters only
  for spaces whose orbits are not listed in ascending oscillator quanta.

## Published PSDPF results

From {doc}`tutorials/03-psdpf-published`:

| Quantity | This code | Published |
| --- | --- | --- |
| Binding energies of 15O, 16O, 17O | 104.297, 118.703, 121.840 MeV | 104.3, 118.7, 121.84 MeV |
| Binding energies of 39Ca, 40Ca, 41Ca | 338.849, 352.139, 358.194 MeV | 338.85, 352.14, 358.19 MeV |
| 0p1/2–0d5/2 gap at 16O | 11.270 MeV (11.26 from rounded BEs) | 11.26 MeV |
| 0d3/2–0f7/2 gap at 40Ca | 7.236 MeV (7.24 from rounded BEs) | 7.24 MeV |
| First $0^-$ of 40Ca | 5.373 MeV | 5.37 MeV |

## Running the tests

From `cosmo_gpu/`:

| Suite | Command | What |
| --- | --- | --- |
| CPU | `uv run pytest` | everything not marked slow |
| Slow | `uv run pytest -m slow` (in a job: `sbatch slurm/cpu_job.sb pytest -m slow`) | larger physics checks |
| GPU | `sbatch slurm/gpu_tests.sb` | the GPU tests, one GPU |
| Several GPUs | `sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/dist_tests.sb` | the multi-GPU tests; `-m slow -k kshell` for the $10^8$-state KSHELL check |

GPU tests skip unless a GPU is visible; multi-GPU tests skip unless run under `srun` with
several GPU tasks. The committed references and how to regenerate them are on
{doc}`development/references`.

:::{dropdown} What each test module checks

- `test_kshell.py`, `test_cosmo_usdb.py`, `test_cosmo_fsu9.py`, `test_cosmo_ops.py`,
  `test_cosmo_xml.py`, `test_published.py`: the agreements above.
- `test_reference_csr.py`: the brute-force stored $H$ (symmetric, commutes with $J_+$, exact
  $J$).
- `test_operator_tables.py`, `test_transfer_tables.py`, `test_matvec_refs.py`,
  `test_onthefly.py`: tables and the CPU kernel against the stored $H$ and frozen references.
- `test_gpu.py`, `test_multigpu.py`, `test_distributed.py`, `test_checkpoint.py`: the GPU kernel,
  distributed solves (also with threads standing in for GPUs) and checkpoints.
- `test_lanczos.py`, `test_solver_options.py`, `test_start_vectors.py`, `test_progress.py`: the
  solver, its options and warm starts.
- `test_operators.py`, `test_strength.py`, `test_one_nucleon.py`, `test_spectroscopy.py`,
  `test_center_of_mass.py`: sum rules, strength functions, dense solves, the Lawson term.
- `test_basis.py`, `test_truncation.py`, `test_interaction.py`, `test_snt.py`,
  `test_modelspace.py`, `test_edge_cases.py`: inputs, basis and truncations.
- `test_cli_ops.py`, `test_docs_examples.py`, `test_plan.py`: the commands, including every CPU
  example on this site.
:::
