"""Checkpoint generations of distributed solves, with ranks run as threads (no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cosmo_gpu import checkpoint as ck
from cosmo_gpu.distributed import RunOptions
from cosmo_gpu.lanczos import LanczosState

from .systems import run_ranks
from .threadcomm import ThreadComm

META: dict[str, object] = {"dim": 20, "ranks": 2, "fingerprint": "A"}


def _state(rank: int, restart: int, k: int = 6) -> LanczosState:
    basis = np.arange(k * 10, dtype=np.float64).reshape(k, 10) + 1000 * rank + restart
    T = np.diag(np.arange(k, dtype=np.float64)) + restart
    return LanczosState(basis, T, k, k - 4, 100 * restart, restart)


def _save(directory: Path, comm: ThreadComm, restarts: list[int], fp: str = "A") -> None:
    saver = ck._Checkpointer(directory, fp, META, comm, every=0.0)
    for r in restarts:
        saver(_state(comm.rank, r))


def test_saves_keep_two_generations_and_resume_the_newest(tmp_path: Path):
    def rank(comm: ThreadComm):
        _save(tmp_path, comm, [1, 2, 3])
        gens = ck._complete_generations(tmp_path, comm.rank, "A")
        gen = ck.common_generations(tmp_path, comm, "A")[0]
        st = ck._load_state(tmp_path, "A", gen, comm, META)
        return gens, gen, st

    for r, (gens, gen, st) in enumerate(run_ranks(2, rank)):
        assert gens == [2, 3]
        assert gen == 3
        np.testing.assert_array_equal(np.asarray(st.basis), _state(r, 3).basis)
        assert (st.k, st.cur, st.n_matvec, st.restart) == (6, 2, 300, 3)


def test_kill_mid_save_falls_back_to_the_newest_common(tmp_path: Path):
    def setup(comm: ThreadComm):
        _save(tmp_path, comm, [2])

    run_ranks(2, setup)
    # rank 0 finished generation 3; rank 1 was killed after writing only its basis (orphan)
    run_ranks(1, lambda c: _save(tmp_path, c, [3]))
    small, raw = ck._gen_paths(tmp_path, 1, "A", 3)
    raw.write_bytes(b"partial")

    def rank(comm: ThreadComm):
        gen = ck.common_generations(tmp_path, comm, "A")[0]
        st = ck._load_state(tmp_path, "A", gen, comm, META)
        _save(tmp_path, comm, [3, 4])  # a later save rewrites 3 and prunes the orphan
        return gen, st.restart, sorted(p.name for p in tmp_path.glob(f"rank{comm.rank}.*"))

    out = run_ranks(2, rank)
    assert [o[:2] for o in out] == [(2, 2), (2, 2)]
    for r, (_, _, names) in enumerate(out):
        assert names == [f"rank{r}.A.g{g}.{x}" for g in (3, 4) for x in ("basis.npy", "npz")]


def test_cold_start_clears_own_files_only(tmp_path: Path):
    run_ranks(2, lambda c: _save(tmp_path, c, [7, 8], fp="A"))
    run_ranks(2, lambda c: _save(tmp_path, c, [50], fp="B"))

    def rank(comm: ThreadComm):
        run = RunOptions(tmp_path, checkpoint_every=0.0)
        saver, state = ck.checkpointing(run, comm, "A", META, [])
        assert state is None
        assert saver is not None
        saver(_state(comm.rank, 1))  # restart numbers start again from a cold start
        return ck._complete_generations(tmp_path, comm.rank, "A"), ck._complete_generations(
            tmp_path, comm.rank, "B"
        )

    for own, other in run_ranks(2, rank):
        assert own == [1]
        assert other == [50]


def test_save_failure_on_one_rank_raises_everywhere(tmp_path: Path, monkeypatch):
    real = ck.write_rows

    def flaky(path: Path, rows: object) -> None:
        if path.name.startswith("rank1."):
            raise OSError(28, "No space left on device")
        real(path, rows)

    monkeypatch.setattr(ck, "write_rows", flaky)
    errors: list[str] = []

    def rank(comm: ThreadComm):
        try:
            _save(tmp_path, comm, [1])
        except RuntimeError as e:
            errors.append(str(e))

    run_ranks(2, rank)
    assert len(errors) == 2
    assert all("rank(s) [1]" in e for e in errors)


def test_metadata_mismatch_raises_everywhere(tmp_path: Path):
    run_ranks(2, lambda c: _save(tmp_path, c, [1]))
    errors: list[str] = []

    def rank(comm: ThreadComm):
        try:
            ck._load_state(tmp_path, "A", 1, comm, {**META, "dim": 21})
        except RuntimeError as e:
            errors.append(str(e))

    run_ranks(2, rank)
    assert len(errors) == 2


def test_fingerprint_tracks_the_hamiltonian():
    from cosmo_gpu.basis import build_basis
    from cosmo_gpu.interaction import read_interaction, to_mscheme
    from cosmo_gpu.modelspace import load_hamiltonian_spec, load_model_space

    sd = load_model_space("sd")
    b = build_basis(sd, 2, 2)
    usdb = to_mscheme(read_interaction(load_hamiltonian_spec("usdb", "sd"), sd, 4))
    usda = to_mscheme(read_interaction(load_hamiltonian_spec("usda", "sd"), sd, 4))
    fp = ck.run_fingerprint(b, usdb, 2, 4, 10, 60)
    assert fp == ck.run_fingerprint(b, usdb, 2, 4, 10, 60)
    assert fp != ck.run_fingerprint(b, usda, 2, 4, 10, 60)
    assert fp != ck.run_fingerprint(b, usdb, 4, 4, 10, 60)


def test_damaged_newest_generation_falls_back_to_older(tmp_path: Path):
    """A truncated small file on one rank: every rank skips to the older common generation."""
    run_ranks(2, lambda c: _save(tmp_path, c, [1, 2]))
    small, _ = ck._gen_paths(tmp_path, 1, "A", 2)
    small.write_bytes(small.read_bytes()[:40])  # np.load raises BadZipFile, not OSError

    def rank(comm: ThreadComm):
        gens = ck.common_generations(tmp_path, comm, "A")
        _, st = ck.checkpointing(RunOptions(tmp_path, True, 0.0), comm, "A", META, gens, 10)
        return gens, st.restart if st is not None else None

    assert run_ranks(2, rank) == [([2, 1], 1), ([2, 1], 1)]


def test_wrong_shard_layout_is_refused_on_every_rank(tmp_path: Path):
    """A shard that does not have this rank's width (the layout moved) loads nowhere."""
    run_ranks(2, lambda c: _save(tmp_path, c, [1]))
    errors: list[str] = []

    def rank(comm: ThreadComm):
        width = 10 if comm.rank == 0 else 12  # rank 1's share changed
        try:
            ck.checkpointing(RunOptions(tmp_path, True, 0.0), comm, "A", META, [1], width)
        except RuntimeError as e:
            errors.append(str(e))

    run_ranks(2, rank)
    assert len(errors) == 2
    assert all("no checkpoint generation could be loaded" in e for e in errors)


def _names(directory: Path) -> list[str]:
    """The checkpoint files in ``directory`` (not the run's lock)."""
    return sorted(p.name for p in directory.iterdir() if p.suffix != ".lock")


def test_checkpoints_of_another_layout_are_refused_and_kept(tmp_path: Path):
    """Generations whose metadata differs (another block order or code version) cannot be
    resumed: a --resume raises on every rank, naming the directory, and deletes nothing."""
    run_ranks(2, lambda c: _save(tmp_path, c, [1, 2]))
    before = _names(tmp_path)
    errors: list[str] = []

    def rank(comm: ThreadComm):
        gens = ck.common_generations(tmp_path, comm, "A")
        new_meta = {**META, "order": "different"}
        try:
            ck.checkpointing(RunOptions(tmp_path, True, 0.0), comm, "A", new_meta, gens, 10)
        except RuntimeError as e:
            errors.append(str(e))

    run_ranks(2, rank)
    assert len(errors) == 2
    assert all(str(tmp_path) in e and "another block layout or code version" in e for e in errors)
    assert _names(tmp_path) == before


def test_resume_finds_the_common_generation_behind_many_orphans(tmp_path: Path):
    """Rank 0 holds four newer generations that rank 1 lacks (orphans of a failed run): the
    one generation both hold is still found and resumed, and nothing is deleted."""
    run_ranks(2, lambda c: _save(tmp_path, c, [2]))
    for g in (5, 6, 7, 8):  # complete on rank 0 only
        pairs = zip(
            ck._gen_paths(tmp_path, 0, "A", 2), ck._gen_paths(tmp_path, 0, "A", g), strict=True
        )
        for src, dst in pairs:
            dst.write_bytes(src.read_bytes())
    before = _names(tmp_path)

    def rank(comm: ThreadComm):
        gens = ck.common_generations(tmp_path, comm, "A")
        _, st = ck.checkpointing(RunOptions(tmp_path, True, 0.0), comm, "A", META, gens, 10)
        return gens, st.restart if st is not None else None

    assert run_ranks(2, rank) == [([2], 2), ([2], 2)]
    assert _names(tmp_path) == before


def test_resume_without_a_common_generation_starts_cold_and_keeps_the_files(tmp_path: Path):
    """--resume with no generation complete on every rank starts cold (as on a first submission)
    and deletes nothing; the run's own saves later remove only what is older than the newest
    two it has confirmed."""
    run_ranks(1, lambda c: _save(tmp_path, c, [3]))  # rank 0 only
    names = _names(tmp_path)

    def rank(comm: ThreadComm):
        gens = ck.common_generations(tmp_path, comm, "A")
        saver, st = ck.checkpointing(RunOptions(tmp_path, True, 0.0), comm, "A", META, gens)
        assert saver is not None
        assert st is None
        kept = _names(tmp_path)
        for r in (1, 2, 4):
            saver(_state(comm.rank, r))
        return gens, kept, ck._complete_generations(tmp_path, comm.rank, "A")

    out = run_ranks(2, rank)
    assert [o[0] for o in out] == [[], []]
    assert all(o[1] == names for o in out)
    assert out[0][2] == [2, 3, 4]  # rank 0's g3 was not saved by this run: left until passed
    assert out[1][2] == [2, 4]


def test_warm_start_whenever_there_is_no_state_to_resume(tmp_path: Path):
    """The warm start is decided after the checkpoints are read: it runs on a cold start, even
    under --resume with files present, and only a resumed state replaces it."""
    calls: list[int] = []

    def warm() -> str:
        calls.append(1)
        return "window"

    def start(comm: ThreadComm, resume: bool, directory: Path):
        gens = ck.common_generations(directory, comm, "A") if resume else []
        run = RunOptions(directory, resume, 0.0)
        _, st, window = ck.start_point(run, comm, "A", META, gens, 10, warm)
        return (st.restart if st is not None else None), window

    assert run_ranks(2, lambda c: start(c, True, tmp_path / "empty")) == [(None, "window")] * 2
    run_ranks(1, lambda c: _save(tmp_path, c, [3]))  # on rank 0 only: nothing to resume
    assert run_ranks(2, lambda c: start(c, True, tmp_path)) == [(None, "window")] * 2
    assert run_ranks(2, lambda c: start(c, False, tmp_path)) == [(None, "window")] * 2
    run_ranks(2, lambda c: _save(tmp_path, c, [4]))
    calls.clear()
    assert run_ranks(2, lambda c: start(c, True, tmp_path)) == [(4, None)] * 2
    assert calls == []


def test_a_second_live_job_with_the_same_fingerprint_is_refused(tmp_path: Path, capsys):
    """Two jobs that differ only in the tolerance share a fingerprint: while one holds the lock
    (a live process: here this test's parent), the other stops on every rank before touching
    any file; a lock whose process is gone is taken over with a warning."""
    import os
    import socket
    import subprocess
    import sys

    run_ranks(2, lambda c: _save(tmp_path, c, [1]))
    names = _names(tmp_path)
    lock = tmp_path / "A.lock"
    host = socket.gethostname()
    lock.write_text(json.dumps({"job": "", "host": host, "pid": os.getppid()}))
    errors: list[str] = []

    def rank(comm: ThreadComm):
        try:
            ck.checkpointing(RunOptions(tmp_path, checkpoint_every=0.0), comm, "A", META, [])
        except RuntimeError as e:
            errors.append(str(e))

    run_ranks(2, rank)
    assert len(errors) == 2
    assert all("in use by another job" in e and str(lock) in e for e in errors)
    assert _names(tmp_path) == names  # the cold start did not prune the other job's files

    gone = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        check=True,
        capture_output=True,
        text=True,
    )
    lock.write_text(json.dumps({"job": "", "host": host, "pid": int(gone.stdout)}))

    def take(comm: ThreadComm):
        saver, _ = ck.checkpointing(RunOptions(tmp_path, True, 0.0), comm, "A", META, [1], 10)
        assert saver is not None
        held = json.loads(lock.read_text())
        saver.close()
        return held["pid"]

    assert run_ranks(2, take) == [os.getpid()] * 2
    assert "taking over the stale lock" in capsys.readouterr().out
    assert not lock.exists()  # released by close


def test_lock_owner_states(monkeypatch):
    """Requeued attempt of the same job: stale; another host: live unless Slurm says the job
    is over; no way to tell: live."""
    me = {"job": "7", "step": "0", "attempt": "1", "host": "n1", "pid": 10}
    assert ck.lock_owner_state(dict(me), me) == "ours"
    assert ck.lock_owner_state({**me, "attempt": "0", "pid": 11, "host": "n2"}, me) == "stale"
    assert ck.lock_owner_state({**me, "pid": 11, "host": "n2"}, me) == "live"
    other = {"job": "8", "step": "0", "attempt": "0", "host": "n2", "pid": 11}
    monkeypatch.setattr(ck, "_slurm_job_alive", lambda job: False)
    assert ck.lock_owner_state(other, me) == "stale"
    monkeypatch.setattr(ck, "_slurm_job_alive", lambda job: True)
    assert ck.lock_owner_state(other, me) == "live"
    monkeypatch.setattr(ck, "_slurm_job_alive", lambda job: None)
    assert ck.lock_owner_state(other, me) == "live"
    assert ck.lock_owner_state({"host": "n2", "pid": 11}, me) == "live"


def test_temporary_names_are_unique_per_job_and_never_reused(tmp_path: Path, monkeypatch):
    """Two jobs saving the same generation of one fingerprint write different temporary files,
    and a temporary file is created exclusively (O_EXCL), never written over."""
    path = tmp_path / "rank0.A.g3.basis.npy"
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    a = ck._tmp(path)
    monkeypatch.setenv("SLURM_JOB_ID", "102")
    b = ck._tmp(path)
    assert a != b
    assert ".101." in a.name
    assert ".102." in b.name
    assert ck._tmp(path) != ck._tmp(path)  # unique per call within a job too
    assert ck._run_files(tmp_path, 0, "A") == {}
    ck.write_rows(a, np.ones((2, 3)))
    assert ck._run_files(tmp_path, 0, "A") == {3: [a]}  # pruned with its generation
    with pytest.raises(FileExistsError):
        ck.write_rows(a, np.ones((2, 3)))
