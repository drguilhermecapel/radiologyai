"""O filho do TotalSegmentator roda isolado: morte, tempo esgotado e órfãos não travam o pai."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from radiologyai.analysis.adapters.ct_totalseg import _run_isolated

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="grupos de processos POSIX")

# Filho que cria um neto de vida longa (como os processos de trabalho do nnU-Net) e morre.
_SPAWN_AND_DIE = """
import os, subprocess, sys, time
grand = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(grand.pid))
print("filho vivo", flush=True)
os.kill(os.getpid(), 9)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # Zumbi conta como morto.
    stat = Path(f"/proc/{pid}/stat")
    return not (stat.is_file() and stat.read_text().split()[2] == "Z")


def test_child_killed_returns_fast_and_kills_grandchild(tmp_path: Path) -> None:
    pid_file = tmp_path / "grand.pid"
    t0 = time.monotonic()
    code = _run_isolated(
        [sys.executable, "-c", _SPAWN_AND_DIE, str(pid_file)],
        dict(os.environ),
        30,
        tmp_path / "child.log",
    )
    assert code == -9
    assert time.monotonic() - t0 < 15
    assert "filho vivo" in (tmp_path / "child.log").read_text()
    grand = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while _alive(grand) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _alive(grand)


def test_timeout_returns_none(tmp_path: Path) -> None:
    code = _run_isolated(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        dict(os.environ),
        1,
        tmp_path / "child.log",
    )
    assert code is None


def test_success_returns_zero(tmp_path: Path) -> None:
    code = _run_isolated(
        [sys.executable, "-c", "print('ok')"], dict(os.environ), 30, tmp_path / "child.log"
    )
    assert code == 0
    assert (tmp_path / "child.log").read_text().strip() == "ok"
