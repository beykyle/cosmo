"""Solver progress log and stall warning."""

from __future__ import annotations

import numpy as np
import pytest

from cosmo_gpu import progress
from cosmo_gpu.progress import ProgressLog


def test_progress_line_and_stall_warning(capsys: pytest.CaptureFixture[str], monkeypatch):
    monkeypatch.setattr(progress, "STALL_MATVECS", 100)
    log = ProgressLog(1e-8, active=True, every=0.0)
    ritz = np.array([-10.0, -9.0])
    log(4, ritz, np.array([1e-9, 1e-1]))
    out = capsys.readouterr().out
    assert "residual<=tol 1/2" in out
    assert "WARNING" not in out
    for n in (40, 80, 120):  # residual stuck: warning once after 100 matvecs
        log(n, ritz - 1e-3, np.array([2e-9, 1e-1]))
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1
    assert "(-1.00e-03)" in out


def test_progress_resets_on_tenfold_drop(capsys: pytest.CaptureFixture[str], monkeypatch):
    monkeypatch.setattr(progress, "STALL_MATVECS", 100)
    log = ProgressLog(1e-8, active=True, every=1e9)  # no progress lines, only warnings
    r = 1.0
    for n in range(0, 1000, 50):
        r /= 20  # converging: never stalls
        log(n, np.array([-1.0]), np.array([r]))
    assert "WARNING" not in capsys.readouterr().out
