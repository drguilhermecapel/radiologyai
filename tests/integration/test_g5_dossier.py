"""Testes de integração do auditor de índice e prontidão do dossiê G5."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_g5_dossier.py"


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_g5_dossier_audits_real_repo_index(tmp_path):
    report = tmp_path / "g5_dossier.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--repo-root", str(ROOT), "--output", str(report)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["format"] == "radiologyai.g5-dossier/v1"
    assert payload["dossier_index_complete"] is True
    assert payload["submission_ready"] is False
    assert len(payload["gate_blockers"]) == 3
    assert report.is_file()


def test_g5_dossier_requires_valid_g2_g3_g4_for_submission_ready(tmp_path):
    g2 = _write_json(tmp_path / "g2.json", {"format": "radiologyai.g2-freeze/v1"})
    g3 = _write_json(
        tmp_path / "g3.json",
        {"format": "radiologyai.g3-homologation/v1", "homologated": True},
    )
    g4 = _write_json(
        tmp_path / "g4.json",
        {"format": "radiologyai.g4-shadow-check/v1", "passed": True},
    )

    ready = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--repo-root",
            str(ROOT),
            "--g2-freeze",
            str(g2),
            "--g3-homologation",
            str(g3),
            "--g4-shadow-check",
            str(g4),
            "--require-submission-ready",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ready.returncode == 3, ready.stderr
    assert json.loads(ready.stdout)["submission_ready"] is False
    assert len(json.loads(ready.stdout)["gate_blockers"]) == 3

    g3_fail = _write_json(
        tmp_path / "g3_fail.json",
        {"format": "radiologyai.g3-homologation/v1", "homologated": False},
    )
    blocked = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--repo-root",
            str(ROOT),
            "--g2-freeze",
            str(g2),
            "--g3-homologation",
            str(g3_fail),
            "--g4-shadow-check",
            str(g4),
            "--require-submission-ready",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode == 3
    blocked_out = json.loads(blocked.stdout)
    assert blocked_out["submission_ready"] is False
    assert any("g3_homologation" in item for item in blocked_out["gate_blockers"])
