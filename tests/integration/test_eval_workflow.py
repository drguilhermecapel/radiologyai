"""Exercita o script chamado pelo GitHub Actions sem pesos ou dataset hospitalar."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_reproducible_eval.sh"


@pytest.mark.parametrize(
    "mode",
    ["success", "partial", "missing_root", "empty_manifest", "empty", "no_labels", "failure"],
)
def test_eval_publishes_only_successful_aggregates(tmp_path, mode):
    (tmp_path / "data with spaces").mkdir()
    (tmp_path / "bin").mkdir()
    uv = tmp_path / "bin" / "uv"
    uv.write_text(
        """#!/usr/bin/env bash
set -eu
if [[ "$3" == python ]]; then shift 2; exec "$@"; fi
echo "$4" >> "$CALLS"
if [[ "$4" == selftest ]]; then exit 0; fi
while [[ "$1" != --out ]]; do shift; done
mkdir "$2/only-this-run"
printf 'study-id\n' > "$2/only-this-run/manifest_used.csv"
if [[ "$MODE" == empty ]]; then
    touch "$2/only-this-run/metrics.json"
elif [[ "$MODE" == no_labels ]]; then
    printf '{"n_labels_evaluated": 0}\n' > "$2/only-this-run/metrics.json"
else
    printf '{"n_labels_evaluated": 1}\n' > "$2/only-this-run/metrics.json"
fi
if [[ "$MODE" == failure ]]; then exit 7; fi
""",
        encoding="utf-8",
        newline="\n",
    )
    uv.chmod(0o700)
    manifest = tmp_path / "manifest.csv"
    manifest.touch()
    output = tmp_path / "outputs"
    stale = tmp_path / "artifacts" / "eval"
    stale.mkdir(parents=True)
    (stale / "metrics.json").write_text("old data", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{uv.parent}{os.pathsep}{os.environ['PATH']}",
        "MODE": mode,
        "CALLS": str(tmp_path / "calls"),
        "EVAL_CARD": "xrv-densenet121-pc",
        "EVAL_DATASET": "nih-cxr14",
        "EVAL_DATA_ROOT": str(
            tmp_path / ("missing" if mode == "missing_root" else "data with spaces")
        ),
        "EVAL_MANIFEST": str(manifest) if mode == "empty_manifest" else "",
        "EVAL_LIMIT": "80" if mode == "partial" else "0",
        "EVAL_BOOTSTRAP": "2000",
        "EVAL_SEED": "20260101",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
    }
    for key in ("CALLS", "EVAL_DATA_ROOT", "EVAL_MANIFEST", "RUNNER_TEMP", "GITHUB_OUTPUT"):
        if env[key]:
            env[key] = Path(env[key]).as_posix()
    result = subprocess.run(["bash", SCRIPT.as_posix()], env=env, check=False, capture_output=True)
    assert (result.returncode == 0) == (mode in {"success", "partial"}), result.stderr.decode()
    if mode == "success":
        published = dict(line.split("=", 1) for line in output.read_text().splitlines())
        metrics = Path(published["metrics"])
        assert metrics.name == "metrics.json"
        assert metrics.parent.parent == Path(published["run_dir"])
        assert metrics.read_text() == '{"n_labels_evaluated": 1}\n'
    elif mode == "partial":
        outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        assert set(outputs) == {"run_dir"}
        assert Path(outputs["run_dir"]).is_dir()
    else:
        assert not output.exists()
        assert not list(tmp_path.glob("radiologyai-eval.*"))
        if mode in {"missing_root", "empty_manifest"}:
            assert not Path(env["CALLS"]).exists()
