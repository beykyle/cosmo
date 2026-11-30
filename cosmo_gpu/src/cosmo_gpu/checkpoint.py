"""Checkpoints of a distributed Lanczos solve: numbered generations, agreed by every rank.

Each rank writes its shard of the kept basis and the small state (``T``, counters, metadata)
as one generation per save, named after a fingerprint of the run (basis, Hamiltonian, rank
count, Lanczos sizes), so a run only ever sees its own files. Saves and loads are confirmed
collectively: an I/O failure, a metadata mismatch or ranks disagreeing on the counters raise
on every rank together. Resume picks the newest generation that every rank holds complete.

``write_vectors`` writes a run's eigenvector shards the same way, for
``distributed.read_vectors``.

The module needs no GPU: rows are moved to the host with ``.get()`` when they have it (CuPy)
and ``numpy.asarray`` otherwise, and any ``distributed.Comm`` works (tests use threads).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import secrets
import socket
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from cosmo_gpu.backend import Array
from cosmo_gpu.basis import MBasis
from cosmo_gpu.distributed import (
    Comm,
    Layout,
    RunOptions,
    all_ok,
    failed_ranks,
    gather_rows,
    guarded,
    vector_paths,
)
from cosmo_gpu.interaction import MSchemeInteraction
from cosmo_gpu.lanczos import LanczosState

W = TypeVar("W")


def _host(row: Array) -> NDArray[np.float64]:
    """Return ``row`` on the host (CuPy arrays have ``.get()``)."""
    get = getattr(row, "get", None)
    return np.asarray(get() if callable(get) else row, dtype=np.float64)


def _tmp(path: Path) -> Path:
    """Return a temporary name beside ``path``, unique to this job, process and call.

    Two jobs writing into one directory never share a temporary file; the writers open it
    with ``"x"`` (``O_EXCL``), so a clash raises instead of mixing two files.
    """
    job = os.environ.get("SLURM_JOB_ID", "local")
    step = os.environ.get("SLURM_STEP_ID", "0")
    token = f"{job}.{step}.{os.getpid()}.{secrets.token_hex(4)}"
    return path.with_name(f"{path.name}.{token}.tmp")


def write_rows(path: Path, rows: Array) -> None:
    """Write the rows of a device array or basis view to a new ``.npy``, one row at a time.

    ``path`` must not exist (it is opened with ``O_EXCL``): write to a ``_tmp`` name and
    rename.
    """
    header = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.float64)),
        "fortran_order": False,
        "shape": tuple(int(x) for x in rows.shape),
    }
    with path.open("xb") as fh:
        np.lib.format.write_array_header_2_0(fh, header)
        for i in range(rows.shape[0]):
            fh.write(memoryview(np.ascontiguousarray(_host(rows[i]))))


def run_fingerprint(
    basis: MBasis, inter: MSchemeInteraction, ranks: int, block: int, nev: int, ncv: int
) -> str:
    """Return a short hash of what a checkpoint belongs to.

    It covers the basis (down to the order of the determinants), the Hamiltonian, the rank
    count and the Lanczos sizes; the shard layout, known only after the tables are built, is
    checked from the metadata at load. Checkpoint
    files carry it in their names, so a run only ever sees (and prunes) its own files,
    whatever else is in the directory.
    """
    h = hashlib.sha1()
    h.update(np.array([basis.dim, basis.m2, basis.parity, ranks, block, nev, ncv]).tobytes())
    arrays: list[NDArray[np.generic]] = [
        basis.protons.dets,  # determinant order: the coordinates of the saved vectors
        basis.neutrons.dets,
        basis.block_offset,
        basis.block_psub,
        basis.block_nsub,
        inter.spe_p,
        inter.spe_n,
        inter.pp,
        inter.pp_v,
        inter.nn,
        inter.nn_v,
        inter.pn,
        inter.pn_v,
    ]
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def _gen_paths(directory: Path, rank: int, fp: str, gen: int) -> tuple[Path, Path]:
    """Return the small file (T, counters, meta) and the basis file of a saved generation."""
    stem = f"rank{rank}.{fp}.g{gen}"
    return directory / f"{stem}.npz", directory / f"{stem}.basis.npy"


def _run_files(directory: Path, rank: int, fp: str) -> dict[int, list[Path]]:
    """All files of this run and rank (complete or not, temporary or not), by generation."""
    out: dict[int, list[Path]] = {}
    prefix = f"rank{rank}.{fp}.g"
    for path in directory.glob(f"{prefix}*"):
        tag = path.name[len(prefix) :].split(".", 1)[0]
        if tag.isdigit():
            out.setdefault(int(tag), []).append(path)
    return out


def _complete_generations(directory: Path, rank: int, fp: str) -> list[int]:
    """Return this run's generations whose small file (written after the basis) exists."""
    return sorted(
        g
        for g in _run_files(directory, rank, fp)
        if all(path.exists() for path in _gen_paths(directory, rank, fp, g))
    )


def _prune(directory: Path, rank: int, fp: str, below: int | None = None) -> None:
    """Delete this run's files of every generation older than ``below`` (None: of every one).

    Orphans and temporary files of those generations go too.
    """
    for g, paths in _run_files(directory, rank, fp).items():
        if below is None or g < below:
            for path in paths:
                path.unlink(missing_ok=True)


def common_generations(directory: Path, comm: Comm, fp: str) -> list[int]:
    """Return this run's generations complete on every rank, newest first (empty: start cold).

    Every complete generation of every rank takes part, so orphans of a failed save on some
    ranks, however many, never hide an older generation that all ranks hold.
    """
    mine = guarded(
        comm,
        f"listing the checkpoints in {directory}",
        lambda: _complete_generations(directory, comm.rank, fp) if directory.exists() else [],
    )
    width = max(1, int(gather_rows(comm, np.array([float(len(mine))])).max()))
    row = np.zeros(width)
    row[: len(mine)] = np.asarray(mine, dtype=np.float64) + 1  # 0 marks "none"
    table = gather_rows(comm, row)
    common = set.intersection(*({int(g) - 1 for g in r if g > 0} for r in table))
    return sorted(common, reverse=True)


def run_id(comm: Comm) -> str:
    """Return a random id chosen on rank 0, the same on every rank (one collective)."""
    mine = float(secrets.randbits(52)) if comm.rank == 0 else 0.0  # exact in a float64 sum
    return f"{int(comm.allreduce(np.array([mine]))[0]):013x}"


def write_vectors(
    directory: Path,
    vectors: Array,
    layout: Layout,
    comm: Comm,
    energies: NDArray[np.float64],
    spins: NDArray[np.float64],
    converged: bool,
    order: NDArray[np.int64],
) -> bool:
    """Write the eigenvectors of a distributed solve, for ``distributed.read_vectors``.

    Every rank writes its shard (one row at a time, under a temporary name, then renamed) and
    a small JSON file with the run id and the shard's shape; ``layout.npz`` (shard layout,
    block order, run id, and the run's ``energies``, ``spins`` and ``converged``) is written
    only once every rank has reported success. A rank first removes its old metadata, so an
    interrupted write can never pair a new shard with an old run's id: ``read_vectors``
    refuses a directory whose shards do not all carry the id in ``layout.npz``. A failure on
    any rank (quota, full disk) is reported by rank 0 as a warning on every rank's behalf and
    does not raise. Every rank returns only after rank 0 has written ``layout.npz``, so any
    rank may read the vectors at once. Returns False (on every rank) if a rank failed or
    ``layout.npz`` failed.
    """
    rid = run_id(comm)
    error: BaseException | None = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        shard, meta = vector_paths(directory, comm.rank)
        meta.unlink(missing_ok=True)  # never leave an old id next to a new shard
        tmp = _tmp(shard)
        write_rows(tmp, vectors)
        tmp.rename(shard)
        tmp = _tmp(meta)
        with tmp.open("x") as fh:
            fh.write(json.dumps({"run_id": rid, "shape": [int(x) for x in vectors.shape]}))
        tmp.rename(meta)
    except Exception as e:  # reported below, never fatal
        error = e
    bad = failed_ranks(comm, error)
    if bad:
        if comm.rank == 0:
            print(
                f"# WARNING: writing the eigenvectors to {directory} failed on rank(s) {bad}"
                + (f": {error}" if error is not None else "")
                + "; read_vectors will refuse the directory",
                flush=True,
            )
        return False
    layout_error: BaseException | None = None
    if comm.rank == 0:
        try:
            tmp = _tmp(directory / "layout.npz")
            with tmp.open("xb") as fh:  # a file object: np.savez appends no suffix
                np.savez(
                    fh,
                    bounds=layout.bounds,
                    block_offset=layout.block_offset,
                    block_order=order,  # read_vectors restores the built order
                    run_id=rid,
                    energies=energies,
                    spins=spins,
                    converged=converged,
                )
            tmp.rename(directory / "layout.npz")
        except Exception as e:  # reported, never fatal
            layout_error = e
            print(f"# WARNING: writing {directory}/layout.npz failed: {e}", flush=True)
    # one more collective: no rank returns before layout.npz exists (or is known missing)
    return not failed_ranks(comm, layout_error)


def _owner() -> dict[str, object]:
    """Return this process as the owner of a lock: Slurm job, step and attempt, host, pid."""
    return {
        "job": os.environ.get("SLURM_JOB_ID", ""),
        "step": os.environ.get("SLURM_STEP_ID", ""),
        "attempt": os.environ.get("SLURM_RESTART_COUNT", "0"),
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }


def _pid_alive(pid: int) -> bool:
    """Whether process ``pid`` exists on this host."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's process
        return True
    return True


def _slurm_job_alive(job: str) -> bool | None:
    """Whether Slurm job ``job`` is still running (None: cannot tell, e.g. no ``squeue``)."""
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%T"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return False if "invalid job id" in out.stderr.lower() else None
    states = out.stdout.split()
    return any(x in {"RUNNING", "COMPLETING", "SUSPENDED", "CONFIGURING"} for x in states)


def lock_owner_state(owner: dict[str, object], me: dict[str, object]) -> str:
    """Return ``"ours"``, ``"stale"`` or ``"live"`` for a lock held by ``owner``.

    Ours: this very process (a solve before this one). Stale: the same Slurm job and step in
    another attempt (requeued), a process gone from this host, or a Slurm job no longer
    running. Live otherwise, including when this cannot be told (another host, no Slurm).
    """
    if owner.get("host") == me["host"] and owner.get("pid") == me["pid"]:
        return "ours"
    job = str(owner.get("job") or "")
    if job and job == me["job"] and owner.get("step") == me["step"]:
        return "stale" if owner.get("attempt") != me["attempt"] else "live"
    if owner.get("host") == me["host"]:
        pid = owner.get("pid")
        return "live" if isinstance(pid, int) and _pid_alive(pid) else "stale"
    if job and job != me["job"]:
        return "stale" if _slurm_job_alive(job) is False else "live"
    return "live"


class RunLock:
    """A lock file per fingerprint in the checkpoint directory: one live job per run there.

    ``<fingerprint>.lock`` is created with ``O_EXCL`` and holds its owner (``_owner``). Two
    jobs that share a fingerprint (they differ only in the tolerance, the convergence
    criterion, ``n_keep`` or the seed) would write the same checkpoint files; the second one
    finds the lock and stops with an error instead. A lock left by a job that died without
    removing it (killed at its time limit, a node failure) is taken over with a warning when
    its owner is known to be gone (``lock_owner_state``); otherwise the error names the lock
    file, to be deleted by hand once that job is known to be over. The lock is removed when
    the solve ends, or at the latest when the process exits.
    """

    def __init__(self, path: Path, owner: dict[str, object]) -> None:
        self.path, self.owner = path, owner
        self.held = True
        atexit.register(self.release)

    @classmethod
    def acquire(cls, directory: Path, fp: str) -> RunLock:
        """Create the lock of run ``fp`` in ``directory`` (taking over a stale one)."""
        path = directory / f"{fp}.lock"
        me = _owner()
        for _ in range(2):  # a second try after removing a stale lock
            try:
                with path.open("x") as fh:
                    fh.write(json.dumps(me))
                return cls(path, me)
            except FileExistsError:
                pass
            try:
                owner = json.loads(path.read_text())
            except FileNotFoundError:  # released meanwhile
                continue
            except (OSError, ValueError):
                owner = {}
            state = lock_owner_state(owner, me)
            if state == "live":
                msg = (
                    f"the checkpoints of this run in {directory} are in use by another job "
                    f"({owner}); if that job is over, delete {path}"
                )
                raise RuntimeError(msg)
            if state == "stale":
                print(f"# WARNING: taking over the stale lock {path} of {owner}", flush=True)
            path.unlink(missing_ok=True)
        msg = f"could not create the lock {path}: another job takes it at the same time"
        raise RuntimeError(msg)

    def release(self) -> None:
        """Remove the lock file if it is still this owner's."""
        if not self.held:
            return
        self.held = False
        try:
            if json.loads(self.path.read_text()) == self.owner:
                self.path.unlink()
        except (OSError, ValueError):
            pass


class _Checkpointer:
    """Saves solver states as numbered generations, streaming each rank's basis by rows.

    All ranks decide together (rank 0's clock), so they save the same restart. A generation
    is the basis (``rank<r>.<fingerprint>.g<restart>.basis.npy``, one vector at a time: no host
    copy of the whole shard) and then the small file with ``T``, the counters and the
    metadata; a small file therefore always has its basis. The ranks then confirm the save
    together (any failure, such as a full disk, raises on all ranks). ``confirmed`` lists the
    generations this run knows complete on every rank (saved, or the one it resumed from);
    once it has two, each rank deletes its generations older than both, orphans and
    temporary files included, so a job killed mid-save still has one generation complete on
    every rank, which resume picks. Nothing newer, and nothing this run has not confirmed as
    superseded, is ever deleted.
    """

    def __init__(
        self,
        directory: Path,
        fp: str,
        meta: dict[str, object],
        comm: Comm,
        every: float,
        confirmed: list[int] | None = None,
        lock: RunLock | None = None,
    ) -> None:
        self.directory, self.fp, self.meta, self.comm, self.every = directory, fp, meta, comm, every
        self.confirmed = list(confirmed or [])
        self.lock = lock
        self.last = time.monotonic()
        self.n_saved = 0

    def close(self) -> None:
        """Release the run's lock (rank 0 holds it)."""
        if self.lock is not None:
            self.lock.release()

    def __call__(self, st: LanczosState) -> None:
        """Save ``st`` if the interval has passed."""
        due = self.comm.rank == 0 and time.monotonic() - self.last >= self.every
        if self.comm.allreduce(np.array([1.0 if due else 0.0]))[0] == 0:
            return
        t0 = time.perf_counter()
        small, raw = _gen_paths(self.directory, self.comm.rank, self.fp, st.restart)
        error: BaseException | None = None
        try:
            small.unlink(missing_ok=True)  # never pair an old small file with a new basis
            tmp_raw = _tmp(raw)
            write_rows(tmp_raw, st.basis)
            tmp_raw.rename(raw)
            counters = np.array([st.k, st.cur, st.n_matvec, st.restart], np.int64)
            tmp = _tmp(small)
            with tmp.open("xb") as fh:  # a file object: np.savez appends no suffix
                np.savez(fh, T=st.T, counters=counters, meta=json.dumps(self.meta))
            tmp.rename(small)
        except Exception as e:  # any failure (disk, memory) must reach every rank
            error = e
        all_ok(self.comm, error, f"checkpoint at restart {st.restart}")  # also the barrier
        self.confirmed.append(st.restart)
        if len(self.confirmed) >= 2:
            below = self.confirmed[-2]
            guarded(
                self.comm,
                f"removing old checkpoints in {self.directory}",
                lambda: _prune(self.directory, self.comm.rank, self.fp, below),
            )
        self.n_saved += 1
        self.last = time.monotonic()
        if self.comm.rank == 0:
            print(
                f"# checkpoint {self.n_saved}: restart {st.restart}, {st.n_matvec} matvecs, "
                f"written in {time.perf_counter() - t0:.0f} s",
                flush=True,
            )


def _load_state(
    directory: Path, fp: str, gen: int, comm: Comm, meta: dict[str, object], width: int = -1
) -> LanczosState:
    """Read generation ``gen`` on every rank and check that all ranks agree on it.

    A read error (a damaged or truncated file), metadata that does not match this run, a
    basis shard whose shape is not ``(k, width)`` (``width`` < 0: not checked), or counters
    (basis size, next block, matvecs, restart) that differ between ranks raise on every rank
    together.
    """
    small, raw = _gen_paths(directory, comm.rank, fp, gen)
    error: BaseException | None = None
    saved: object = None
    counters = np.zeros(4)
    T = np.zeros((0, 0))
    host: NDArray[np.float64] = np.zeros((0, 0))
    try:
        with np.load(small) as f:
            saved = json.loads(str(f["meta"]))
            counters = np.asarray(f["counters"], dtype=np.float64)
            T = np.asarray(f["T"])
        host = np.load(raw, mmap_mode="r")  # copied to the device by blocks
        want = (int(counters[0]), width if width >= 0 else host.shape[1])
        if host.shape != want:
            msg = f"basis shard {raw.name} has shape {host.shape}, expected {want}"
            raise ValueError(msg)
    except Exception as e:  # np.load raises EOFError, BadZipFile, ... on damaged files
        error = e
    all_ok(comm, error, f"reading checkpoint generation {gen}")
    all_ok(
        comm,
        None if saved == meta else ValueError(f"{saved} != {meta}"),
        "checkpoint metadata check",
    )
    table = gather_rows(comm, counters)
    if not np.all(table == table[0]):
        msg = f"checkpoint generation {gen} differs between ranks: {table.tolist()}"
        raise RuntimeError(msg)
    k, cur, n_matvec, restart = (int(v) for v in counters)
    return LanczosState(host, T, k, cur, n_matvec, restart)


def checkpointing(
    run: RunOptions,
    comm: Comm,
    fp: str,
    meta: dict[str, object],
    gens: list[int],
    width: int = -1,
) -> tuple[_Checkpointer | None, LanczosState | None]:
    """Return the saver (None without a checkpoint directory) and the state to resume from.

    ``gens`` are the generations common to all ranks, newest first (empty for a cold start).
    A generation that fails to load on any rank (damaged file, wrong layout, metadata of
    another block layout or code version) is skipped for the next older one; if none loads,
    the error is raised on every rank, naming the directory, and no file is deleted, so a
    resubmission does not silently start over and the user decides what to do with them.

    A resume never deletes anything. A run without ``run.resume`` deletes this fingerprint's
    earlier files, which would otherwise be resumed later in place of its own; other runs'
    files are left alone. Rank 0 first takes the run's lock (``RunLock``), so a second live
    job with the same fingerprint stops here, on every rank, before it touches any file; the
    saver's ``close`` releases it.
    """
    if run.checkpoint is None:
        return None, None
    directory = run.checkpoint
    guarded(
        comm,
        f"creating the checkpoint directory {directory}",
        lambda: directory.mkdir(parents=True, exist_ok=True),
    )
    lock = guarded(
        comm,
        f"locking the checkpoints in {directory}",
        lambda: RunLock.acquire(directory, fp) if comm.rank == 0 else None,
    )
    try:
        return _open_checkpoints(run, directory, comm, fp, meta, gens, width, lock)
    except BaseException:
        if lock is not None:
            lock.release()
        raise


def _open_checkpoints(
    run: RunOptions,
    directory: Path,
    comm: Comm,
    fp: str,
    meta: dict[str, object],
    gens: list[int],
    width: int,
    lock: RunLock | None,
) -> tuple[_Checkpointer, LanczosState | None]:
    """``checkpointing`` once the lock is held."""
    if not gens:
        if not run.resume:
            guarded(
                comm,
                f"removing old checkpoints in {directory}",
                lambda: _prune(directory, comm.rank, fp),
            )
        return _Checkpointer(directory, fp, meta, comm, run.checkpoint_every, lock=lock), None
    errors = []
    for gen in gens:
        try:
            state = _load_state(directory, fp, gen, comm, meta, width)
        except RuntimeError as e:  # raised on every rank together, so all move on together
            errors.append(str(e))
            if comm.rank == 0:
                print(f"# checkpoint generation {gen} not usable, trying older: {e}", flush=True)
            continue
        saver = _Checkpointer(directory, fp, meta, comm, run.checkpoint_every, [gen], lock)
        return saver, state
    reason = (
        "they were written with another block layout or code version"
        if all("metadata check" in e for e in errors)
        else "; ".join(errors)
    )
    msg = (
        f"no checkpoint generation could be loaded from {directory} ({reason}); nothing was "
        "deleted: remove this run's files there, or give another --checkpoint directory, to "
        "start over"
    )
    raise RuntimeError(msg)


def start_point(
    run: RunOptions,
    comm: Comm,
    fp: str,
    meta: dict[str, object],
    gens: list[int],
    width: int,
    warm_start: Callable[[], W] | None,
) -> tuple[_Checkpointer | None, LanczosState | None, W | None]:
    """Return the saver, the state to resume from and the warm-start window.

    The checkpoints are read first (``checkpointing``), and ``warm_start`` (None: a random
    start) runs on every rank (``guarded``) whenever there is no state to resume, whatever
    the directory held.
    """
    saver, state = checkpointing(run, comm, fp, meta, gens, width)
    window = (
        guarded(comm, "the warm start", warm_start)
        if warm_start is not None and state is None
        else None
    )
    return saver, state, window
