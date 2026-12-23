"""Synthetic Git history, no network or database content."""

import subprocess
from pathlib import Path

import pytest


def test_history_detects_deleted_path_and_incomplete_refs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_g0_history import check

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-b", "main")
    git("remote", "add", "origin", str(tmp_path))
    git("commit", "--allow-empty", "-m", "clean")
    with pytest.raises(ValueError, match="namespace"):
        check(tmp_path)
    git("update-ref", "refs/pull/1/head", "HEAD")
    assert check(tmp_path)["path_absent_from_history"]
    path = tmp_path / "medai_security.db"
    path.touch()
    git("add", "-f", path.name)
    git("commit", "-m", "synthetic empty file")
    git("rm", path.name)
    git("commit", "-m", "remove synthetic file")
    git("update-ref", "refs/pull/2/head", "HEAD")
    git("tag", "synthetic")
    result = check(tmp_path)
    assert not result["path_absent_from_history"]
    assert result["affected"] == {"heads": 1, "tags": 1, "pull": 1}
    assert not result["rotation_verified"]
    assert not result["server_cache_verified"]
