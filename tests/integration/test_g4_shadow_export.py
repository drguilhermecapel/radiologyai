"""Testes de integração do verificador pré-piloto LGPD da exportação silenciosa G4."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_g4_shadow_export.py"
COLUMNS = [
    "study_id",
    "study_uid_pseudo",
    "analysis_id",
    "exam_type",
    "requested_at",
    "finished_at",
    "result_sha256",
    "result_status",
    "code_version",
    "finding_idx",
    "model_id",
    "model_version",
    "manifest_sha256",
    "condition_id",
    "label",
    "kind",
    "evidence_level",
    "visibility",
    "raw_score",
    "score_kind",
    "probability",
    "decision",
    "category",
    "abstention_reason",
    "decision_held",
]


def _write_csv(path: Path, rows: list[dict[str, str]]) -> str:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean_row(**overrides: str) -> dict[str, str]:
    base = {
        "study_id": "st-opaque-001",
        "study_uid_pseudo": "hmac-9f8e7d6c5b4a3210",
        "analysis_id": "an-001",
        "exam_type": "cxr",
        "requested_at": "2026-12-07T12:00:00+00:00",
        "finished_at": "2026-12-07T12:00:02+00:00",
        "result_sha256": "a" * 64,
        "result_status": "completed",
        "code_version": "1746255",
        "finding_idx": "0",
        "model_id": "xrv-densenet121-res224-pc",
        "model_version": "1.0.0",
        "manifest_sha256": "b" * 64,
        "condition_id": "cardiomegaly",
        "label": "Cardiomegalia",
        "kind": "classification",
        "evidence_level": "A",
        "visibility": "shadow",
        "raw_score": "0.81",
        "score_kind": "probability",
        "probability": "0.81",
        "decision": "positive",
        "category": "cardiac",
        "abstention_reason": "",
        "decision_held": "false",
    }
    base.update(overrides)
    return base


def test_g4_shadow_export_passes_clean_pseudonymized_csv(tmp_path):
    csv_path = tmp_path / "shadow-export.csv"
    sha = _write_csv(csv_path, [_clean_row()])
    report = tmp_path / "g4_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(csv_path),
            "--expected-sha256",
            sha,
            "--output",
            str(report),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["format"] == "radiologyai.g4-shadow-check/v1"
    assert payload["passed"] is True
    assert payload["export_csv_sha256"] == sha
    assert report.is_file()


def test_g4_shadow_export_flags_raw_uid_cpf_and_pixel_payload(tmp_path):
    csv_path = tmp_path / "shadow-leaky.csv"
    _write_csv(
        csv_path,
        [
            _clean_row(
                study_uid_pseudo="1.2.840.113619.2.55.3.604688",
                label="Paciente 123.456.789-00",
                abstention_reason="data:image/png;base64,AAAA",
            )
        ],
    )

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(csv_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    payload = json.loads(proc.stdout)
    assert payload["passed"] is False
    assert any("UID bruto" in v for v in payload["violations"])
    assert any("CPF" in v for v in payload["violations"])
    assert any("data:image/" in v for v in payload["violations"])
