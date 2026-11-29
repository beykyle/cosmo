# Tools

`cosmo_gpu/tools/` holds the scripts behind the benchmarks and validation runs. All run from
`cosmo_gpu/` and print their options with `-h` (`stage4_bench.py` and `stage5_bench.py` need the
GPU environment for that). They write their records (JSON, CSV, Markdown) to `--out DIR`, read
earlier records from `--records DIR` and put KSHELL work directories in `--runs DIR`; each
defaults to the current directory. Keep these outside the repository.

Run them with the Slurm templates in `cosmo_gpu/slurm/` (see {doc}`user-guide/gpu-runs`):
`slurm/cpu_job.sb` for CPU tools, `slurm/bench.sb` for GPU tools.

## `tools/capacity.py`

Operator-table sizes and build cost at scale: basis size, table build time and peak host
memory, bytes per table type, task count.

```console
$ sbatch slurm/cpu_job.sb python tools/capacity.py 24Mg 28Si --out runs/records
```

- Cases: spsdpf FSU9 1–3ħω⁻ 20Ne, 22Na, 24Mg, 26Al, 28Si (default), pf KB3G 52Fe, 54Fe.
- Output: `capacity_1-3hw.json`, updated after each case.
- Hardware: one large-memory CPU node (28Si 1–3ħω⁻: about 90 GB).

## `tools/remote_fraction.py`

For spsdpf FSU9 1ħω⁻ cases, how much of the vector each GPU needs from the others at 2, 4 and 8
GPUs. A Markdown report on stdout.

```console
$ sbatch slurm/cpu_job.sb python tools/remote_fraction.py 28Si
```

## `tools/stage3_bench.py`

The CPU kernel against KSHELL: multiplication timings for a block of 4 vectors and a solver
comparison at KSHELL's sizes.

```console
$ KSHELL_DIR=<path>/kshell sbatch slurm/cpu_job.sb python tools/stage3_bench.py \
    --out runs/records --runs runs/kshell
```

- Cases: `24Mg_sd`, `28Si_sd`, `48Cr_kb3g`, `24Mg_1hw-`, `28Si_1hw-` (default: all). Needs a
  KSHELL build (see {doc}`development/references`).
- Output: `stage3_bench[_<BENCH_TAG>].json` and `.md`. `BENCH_TAG` names a run (e.g. `t16` for
  16 threads, `fullnode`).
- Hardware: one CPU node.

## `tools/stage4_bench.py`

The GPU kernel on one GPU: table build and upload, the kernel alone at 1, 4, 8 and 16 vectors,
and a 10-state solve timed end to end.

```console
$ sbatch slurm/bench.sb tools/stage4_bench.py --out runs/records
```

- Cases: as `stage3_bench.py`. Output: `stage4_bench_<gpu>.json`. Hardware: one GPU.

## `tools/stage5_bench.py`

The multi-GPU multiplication, one process per GPU: the full ring, the kernels alone and the
exchange alone, and optionally a 10-state solve.

```console
$ sbatch --gpus-per-node=4 --ntasks-per-node=4 slurm/bench.sb tools/stage5_bench.py \
    22Na_1-3hw-:solve --out runs/records
```

- `CASE[:solve[:ncv]]` from `28Si_1hw-`, `22Na_1-3hw-`, `24Mg_1-3hw-`, `26Al_1-3hw-`,
  `28Si_1-3hw-`, `28Si_0-2hw+` (spsdpf FSU9), `52Fe_kb3g`, `54Fe_kb3g`, `56Ni_kb3g`,
  `56Ni_gx1a` (pf).
- Output: `stage5_bench_<gpu>.json`, updated. Hardware: several GPUs on one or more nodes.

## `tools/matched_bench.py`

Like-for-like solves against KSHELL: this code with KSHELL's stopping rule and solver sizes on
the same interaction files.

```console
$ sbatch slurm/bench.sb tools/matched_bench.py gpu --records runs/records --out runs/records
```

- `gpu` (one GPU) or `otf` (CPU); cases `48Cr_kb3g`, `24Mg_1hw-`, `28Si_1hw-`.
- Input: KSHELL's results from `stage3_bench.py` in `--records`: `stage3_bench_t16.json`,
  `stage3_bench_fullnode.json` and `stage3_bench_t16_28si.json` (runs with `BENCH_TAG=t16` and
  `fullnode`).
- Output: `matched_bench_<tag>.json`, updated.

## `tools/mg_transfer.py`

Every channel of {doc}`tutorials/04-mg-transfer` (neutron addition and removal around 24Mg,
from the ground state and the 2⁺₁ and 4⁺₁), with sum-rule and other checks; exits 1 if one
fails.

```console
$ sbatch slurm/bench.sb tools/mg_transfer.py psdpf gpu --out runs/records
$ sbatch slurm/bench.sb tools/mg_transfer.py fsu9 gpu --out runs/records
```

- `psdpf` or `fsu9`, then `cpu` or `gpu`; for `psdpf` an optional CoSMo overlap CSV adds a
  comparison with CoSMo. `compare psdpf CSV --records DIR` redoes that comparison from a saved
  record.
- Output: `mg_transfer_<name>.json` and `.csv`. `docs/_scripts/mg_spectral.py extract
  --records DIR` turns the two records into the tutorial's figure data.
- Hardware: one GPU, a few minutes.

## `tools/mg_one_nucleon.py`

One-nucleon strength in the sd shell (24Mg → 25Mg and 23Mg, USDB) against every state from
dense diagonalization: resolved strengths, sum rules and strength-function moments.

```console
$ sbatch slurm/cpu_job.sb python tools/mg_one_nucleon.py cpu --out runs/records
```

- Output: `mg_one_nucleon_<device>.json`. Hardware: a CPU node (or `gpu`).

## `tools/mg_spectroscopy.py`

Every state of 23Mg, 24Mg and 25Mg (sd, USDB), all neutron spectroscopic amplitudes between
them, and both sum rules for every 24Mg state.

```console
$ sbatch slurm/cpu_job.sb python tools/mg_spectroscopy.py cpu --out runs/records
```

- `cpu` (LAPACK) or `gpu` (cuSOLVER; 25Mg falls back to the CPU). Output:
  `mg_spectroscopy_<device>.json`. Hardware: a CPU node, 2.1 h on 32 cores.

## `tools/freeze_matvec.py`

Writes the frozen random-vector references for the kernel tests to `tests/data/matvec_refs/`
(see {doc}`development/references`). Seconds on any machine.

## `tools/kshell/build_kshell.sh`

Builds KSHELL (the GaffaSnobb/kshell fork, pinned commit) into `KSHELL_DIR` (default
`$HOME/kshell`) for the KSHELL comparisons. See {doc}`development/references`.
