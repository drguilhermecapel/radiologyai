"""Audit remote refs from a fresh, blobless clone without opening database files."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

REMOTE = "https://github.com/drguilhermecapel/radiologyai.git"
NAMESPACES = ("heads", "tags", "pull")


def git(root: Path, *args: str) -> list[str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1"}
    return subprocess.run(
        ["git", *args],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()


def check(root: Path) -> dict[str, object]:
    advertised = git(
        root, "ls-remote", "--refs", "origin", "refs/heads/*", "refs/tags/*", "refs/pull/*/head"
    )
    local = git(
        root,
        "for-each-ref",
        "--format=%(objectname)%09%(refname)",
        "refs/heads",
        "refs/tags",
        "refs/pull",
    )
    if sorted(advertised) != sorted(local):
        raise ValueError("Remote refs changed or fetch incomplete. Repeat with a fresh clone.")
    refs = {line.split("\t", 1)[1] for line in local}
    counts = {key: sum(ref.startswith(f"refs/{key}/") for ref in refs) for key in NAMESPACES}
    if not counts["pull"] or "refs/heads/main" not in refs:
        raise ValueError("Missing main or pull request namespace")
    if git(root, "rev-parse", "--is-shallow-repository") != ["false"]:
        raise ValueError("Shallow history")
    additions = git(
        root,
        "log",
        "--all",
        "--full-history",
        "--no-renames",
        "--diff-filter=A",
        "--format=%H",
        "--",
        "medai_security.db",
        ":(glob)**/medai_security.db",
    )
    affected = set()
    for commit in set(additions):
        affected.update(git(root, "for-each-ref", "--contains", commit, "--format=%(refname)"))
    return {
        "counts": counts,
        "affected": {
            key: sum(r.startswith(f"refs/{key}/") for r in affected) for key in NAMESPACES
        },
        "path_absent_from_history": not additions,
        "rotation_verified": False,
        "server_cache_verified": False,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="radiology-g0-") as temp:
        root = Path(temp) / "audit.git"
        git(Path(temp), "clone", "--bare", "--filter=blob:none", REMOTE, str(root))
        git(root, "fetch", "--filter=blob:none", "origin", "+refs/pull/*/head:refs/pull/*/head")
        result = check(root)
        print(json.dumps(result, sort_keys=True))
        return 0 if result["path_absent_from_history"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
