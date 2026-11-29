# Regenerating the test references

The default test suites compare against small references committed in `cosmo_gpu/tests/data/`.
They were produced by KSHELL, by CoSMo and by this code's own test-side oracle, and each can be
regenerated with the commands below. Raw runs (KSHELL work directories, CoSMo logs) go to a
directory outside the repository given with `--runs`; only the extracted references are
committed.

| Reference | Produced by | Read by |
| --- | --- | --- |
| `tests/data/kshell/snt/*.snt` | KSHELL's `nushell2snt.py`, via `tests/data/kshell/make_snt.py` | `test_kshell.py`, `test_snt.py`, the KSHELL cases of the other suites |
| `tests/data/kshell/kshell_reference.json` | `kshell.exe` and `transit.exe`, via `tests/data/kshell/run_kshell.py` | `test_kshell.py` (and the slow multi-GPU KSHELL check) |
| `tests/data/cosmo_usdb_reference.json`, `tests/data/cosmo_fsu9_reference.json` | CoSMo `DEXHVJTcsb`, via `tests/data/extract_cosmo.py` | `test_cosmo_usdb.py`, `test_cosmo_fsu9.py` |
| `tests/data/cosmo_ops_reference.json` (and `tests/data/cosmo_ops/*_E2.xml`, `*_M1.xml`) | CoSMo `XSHLEMB`, `XSHLAO`, `XSHLSF`, via `tests/data/cosmo_ops/extract_ops.py` | `test_cosmo_ops.py` |
| `tests/data/matvec_refs/*.npz` | the test-side stored $H$, via `tools/freeze_matvec.py` | `test_matvec_refs.py`, `test_gpu.py`, `test_multigpu.py` |

The CoSMo system XMLs in `tests/data/cosmo_*/` are inputs, read directly by
`test_cosmo_xml.py` as well.

## When to regenerate

- **Interaction files** in `interactions/` change: the `.snt` files, then the KSHELL and CoSMo
  references of that interaction.
- **Truncations** or **cases** change (a new nucleus, window or Lawson strength): add the case to
  `run_kshell.py`'s `CASES` (or a system XML for CoSMo) and run only that case.
- **KSHELL or CoSMo versions** change: KSHELL is pinned to commit 41ea03a by
  `tools/kshell/build_kshell.sh`; a different build or CoSMo version needs a full regeneration
  and a look at every difference.
- **The test cases or block layout** of `tests/systems.py` change: the frozen matvec references
  (a layout hash in each file makes the tests fail when they are stale).

## Checking a regeneration

The generators rewrite the committed files in place, so `git diff` shows the change:

```console
$ git diff --stat cosmo_gpu/tests/data
$ git diff cosmo_gpu/tests/data/kshell/kshell_reference.json
```

A regeneration with unchanged inputs should leave the files unchanged (the two CoSMo extractors
reproduce the committed JSONs byte for byte from the archived runs). Then run the tests that read the file (table above),
for KSHELL the slow cases too (`uv run pytest -m slow tests/test_kshell.py`).

## KSHELL

**Build KSHELL** once, outside the repository:

```console
$ KSHELL_DIR=<path>/kshell tools/kshell/build_kshell.sh
```

It clones the GaffaSnobb/kshell fork at the pinned commit, builds `kshell.exe`, `transit.exe`
and `count_dim.exe`, and records the build in `$KSHELL_DIR/BUILD_INFO`.

**Convert the interactions** to `.snt` with KSHELL's own converter (independent of this code's
isospin-to-pn conversion):

```console
$ KSHELL_DIR=<path>/kshell uv run python tests/data/kshell/make_snt.py
```

It writes `tests/data/kshell/snt/`: `usdb_from_int.snt`, `kb3g_from_int.snt`, per-mass-number
FSU9 files (`fsu9_A20.snt`, ...; FSU9 sums files with different mass scaling while a `.snt` has
one), FSU9 without its center-of-mass file (`fsu9nocm_A12.snt`, `fsu9nocm_A16.snt`) and psdpf
without `com.int` (`psdpf_A17.snt`, `psdpf_A20.snt`). It checks every OXBASH file's declared
matrix-element count, which the converter otherwise trusts.

**Run KSHELL** on the validation cases and merge the results into
`tests/data/kshell/kshell_reference.json`:

```console
$ KSHELL_DIR=<path>/kshell uv run python tests/data/kshell/run_kshell.py [CASE ...] --runs runs/kshell
$ KSHELL_DIR=<path>/kshell sbatch slurm/cpu_job.sb python tests/data/kshell/run_kshell.py \
    20Ne 24Mg --runs runs/kshell
```

- Partitions come from KSHELL's own `gen_partition`, so truncated dimensions are KSHELL's.
  Energies are read at full precision from the `.wav` header (the log prints six decimals);
  B(E2), B(M1) and occupations come from `transit.exe`.
- Cases are listed in `CASES` in the script; without arguments every case runs. Cases marked
  slow (26Al, 28Si, 46Ti, 48Cr, 22Na 1ħω⁻) and the $10^8$-state cases (24Mg 1–3ħω⁻, 52Fe, 54Fe;
  18 min to 2.3 h each on a 192-core node) belong in a Slurm job: `slurm/cpu_job.sb`, which
  sets `OMP_STACKSIZE` and an unlimited stack as KSHELL needs.
- Some cases record fewer states than KSHELL computes (`n_keep`): on its eigenvalue-change rule
  KSHELL's highest requested states can stay unconverged (12C and 16O 0–2ħω⁺ compute 15 and
  keep 10).

## CoSMo

The CoSMo references come from CoSMo runs on the system XMLs committed in
`tests/data/cosmo_usdb/`, `tests/data/cosmo_fsu9/` and `tests/data/cosmo_ops/`. Copy the XMLs to
a run directory outside the repository, run CoSMo there (after `source cosmovar.sh` of a CoSMo
build, or through `COSMO_SETUP=1 slurm/cpu_job.sb`), then extract with `--runs` pointing at the
parent of the run directories. The commands, with 16 OpenMP threads:

**sd USDB** (`<runs>/cosmo_usdb/`): the first job's whole output goes to one file, which
`extract_cosmo.py` splits into per-nucleus logs and expects under the name `ref-21582054.out`
(the original job's):

```bash
{
  for f in 18O 19O 20Ne; do echo "== ${f}_usdb+.xml"; DEXHVJTcsb ${f}_usdb+.xml -n 1000 </dev/null | tail -n 40; done
  for f in 24Mg 25Mg 28Si; do echo "== ${f}_usdb+.xml"; DEXHVJTcsb ${f}_usdb+.xml -n 10 -i 800 </dev/null | tail -n 14; done
  Xlevels 20Ne_usdb+.xml </dev/null | head -30
  for f in 24Mg 25Mg 28Si; do Xlevels ${f}_usdb+.xml </dev/null; done
} > ref-21582054.out
for f in 22Na 26Al; do DEXHVJTcsb ${f}_usdb+.xml -n 10 -i 800 </dev/null > dex-$f.log 2>&1; done
XsysmbsOMP 24Mg_rej+.xml </dev/null > mbs-24Mg_rej.log 2>&1
```

The light nuclei run with `-n 1000`, every state, for the full-spectrum test; `-i 800` raises
the Davidson iteration cap. `24Mg_rej+.xml` is the occupation-truncated system (at most 2
nucleons in 1s1/2 + 0d3/2, 2,829 states): `XsysmbsOMP` builds its basis.

**spsdpf FSU9** (`<runs>/cosmo_fsu9/`):

```bash
for f in 33Al_0hw+ 33Al_1hw- 20Ne_1hw-; do
  XsysmbsOMP $f.xml </dev/null > mbs-$f.log 2>&1      # the truncated basis first
  DEXHVJTcsb $f.xml -n 10 -i 800 </dev/null > dex-$f.log 2>&1
done
Xlevels 33Al_0hw+.xml 33Al_1hw-.xml </dev/null > lev-33Al.log 2>&1   # the merged spectrum
```

`dex-22Na_1hw-.log` (the slow 22Na 1ħω⁻ reference) is the log of a stage-0 benchmark run of
`DEXHVJTcsb ... -n 10` with the default 400 Davidson iterations; its system XML is not among the
committed ones.

Then:

```console
$ uv run python tests/data/extract_cosmo.py --runs <runs>
```

It writes `cosmo_usdb_reference.json` and `cosmo_fsu9_reference.json` (energies, $J$ and the
Davidson eigenvector errors, which mark states CoSMo did not converge) next to itself.

**Operators** (`<runs>/cosmo_ops/`), for each of 20Ne, 22Na, 24Mg, 25Mg:

```bash
for x in 20Ne 22Na 24Mg 25Mg; do
  if ! grep -q "<state " ${x}_usdb+.xml; then   # states not yet stored in the XML
    DEXHVJTcsb ${x}_usdb+.xml -n 14 -i 1200 -l 1 </dev/null > dex-$x.log 2>&1
  fi
  printf 'E\n2\n0.5\n1.5\n\n' | XSHLEMB ${x}_usdb+.xml -o ${x}_E2.xml > emb-E2-$x.log 2>&1
  printf 'M\n1\n\n\n\n\n\n' | XSHLEMB ${x}_usdb+.xml -o ${x}_M1.xml > emb-M1-$x.log 2>&1
  XSHLAO ${x}_usdb+.xml -o ${x}_occ.txt > ao-$x.log 2>&1
done
XSHLSF 25Mg_usdb+.xml -f 24Mg_usdb+.xml -o sf-25Mg-24Mg.txt </dev/null > sf-25Mg-24Mg.log 2>&1
```

`XSHLEMB` reads the operator from its prompts: E2, then the neutron effective charge (0.5) and
the proton effective charge (1.5), in that order, and M1 with its default g factors (empty answers). `-l 1` makes `DEXHVJTcsb`
use its sparse solver even for small dimensions. `XSHLSF` needs the parent to have one nucleon more
than the daughter (removal), and its `-of` option does not parse. Copy the new `X_E2.xml` and
`X_M1.xml` into `tests/data/cosmo_ops/` (they are committed), then:

```console
$ uv run python tests/data/cosmo_ops/extract_ops.py --runs <runs>
```

which writes `tests/data/cosmo_ops_reference.json`.

## Frozen matvec references

```console
$ uv run python tools/freeze_matvec.py
```

For each case of `REF_SPECS` in `tests/systems.py` it stores three random vectors $X$, $Y = XH^T$
from the test-side stored $H$, the dimension, the seed and a hash of the block layout in
`tests/data/matvec_refs/<case>.npz`. $X$ is stored, not regenerated, so a change in NumPy's
random generator cannot break the fixtures. Regenerate only when the cases or the basis layout
change: the stored $H$ is the oracle, so new references from a broken $H$ would hide the bug.
