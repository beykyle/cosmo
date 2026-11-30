"""``host_free_bytes``: MemAvailable capped by every cgroup v2 level up to the root."""

from pathlib import Path

import pytest

from cosmo_gpu import backend


def _group(root: Path, rel: str, limit: str | None, current: int = 0) -> None:
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    if limit is not None:
        (d / "memory.max").write_text(f"{limit}\n")
        (d / "memory.current").write_text(f"{current}\n")


@pytest.fixture
def cgroups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cgroup"
    root.mkdir()
    proc = tmp_path / "proc_cgroup"
    monkeypatch.setattr(backend, "_CGROUP_ROOT", root)
    monkeypatch.setattr(backend, "_PROC_CGROUP", proc)
    return root


def test_parent_limit_caps_an_unlimited_leaf(cgroups: Path):
    """Slurm: the task's leaf cgroup says "max", the job above it is capped (the review found
    the leaf alone was read, so the cap was ignored)."""
    _group(cgroups, "system.slice/slurmstepd.scope/job_1", "4000000", 1000000)
    _group(cgroups, "system.slice/slurmstepd.scope/job_1/step_0", "max", 900000)
    _group(cgroups, "system.slice/slurmstepd.scope/job_1/step_0/user/task_0", "max", 800000)
    (cgroups.parent / "proc_cgroup").write_text(
        "0::/system.slice/slurmstepd.scope/job_1/step_0/user/task_0\n"
    )
    assert backend._cgroup_free_bytes() == 3000000
    assert backend.host_free_bytes() == 3000000


def test_tightest_level_wins(cgroups: Path):
    _group(cgroups, "a", "1000", 100)
    _group(cgroups, "a/b", "5000", 4500)
    (cgroups.parent / "proc_cgroup").write_text("0::/a/b\n")
    assert backend._cgroup_free_bytes() == 500


@pytest.mark.parametrize(
    "content",
    ["12:memory:/user.slice\n1:name=systemd:/user.slice\n", "0::/missing/group\n", None],
    ids=["cgroup_v1", "no_files", "no_proc_file"],
)
def test_no_cgroup_limit_falls_back_to_memavailable(cgroups: Path, content: str | None):
    if content is not None:
        (cgroups.parent / "proc_cgroup").write_text(content)
    assert backend._cgroup_free_bytes() is None
    assert backend.host_free_bytes() > 0
