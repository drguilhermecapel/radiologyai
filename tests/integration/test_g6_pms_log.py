"""Testes de integração do validador de vigilância pós-mercado G6."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_g6_pms_log.py"

VALID_WEIGHTS_SHA = "a" * 64


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sample_valid_pms_log() -> dict:
    return {
        "clinician_feedback": [
            {
                "finding_id": "FND-001",
                "model_id": "xr-cardiomegaly-v1",
                "model_version": "0.4.0",
                "condition": "cardiomegaly",
                "decision": "accept",
                "center_id": "CENTER-SP-01",
            },
            {
                "finding_id": "FND-002",
                "model_id": "xr-cardiomegaly-v1",
                "model_version": "0.4.0",
                "condition": "cardiomegaly",
                "decision": "reject",
                "reason": "projeção AP com rotação",
                "center_id": "CENTER-SP-01",
            },
        ],
        "incidents": [
            {
                "incident_id": "INC-2026-001",
                "date": "2026-12-09",
                "condition": "pleural_effusion",
                "center_id": "CENTER-SP-01",
                "git_sha": "7e45571",
                "weights_sha256": VALID_WEIGHTS_SHA,
                "audit_run_id": "RUN-9001",
                "harm_potential": True,
                "severity": "critical",
                "owner": "responsavel-qualidade",
                "status": "closed",
            }
        ],
        "capa_actions": [
            {
                "capa_id": "CAPA-2026-001",
                "incident_id": "INC-2026-001",
                "containment": "suspensão preventiva dos pesos no centro piloto",
                "root_cause": "mudança de protocolo de aquisição no equipamento",
                "action": "ajuste do limiar de abstenção e filtro de metadados",
                "owner": "responsavel-qualidade",
                "due_date": "2026-12-20",
                "status": "closed",
                "effectiveness_verified": True,
                "closure_approved_by": "responsavel-tecnico",
            }
        ],
    }


def test_g6_pms_log_validates_complete_log_and_g5_gate(tmp_path):
    pms_log = _write_json(tmp_path / "pms_log.json", _sample_valid_pms_log())
    report = tmp_path / "g6_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--pms-log",
            str(pms_log),
            "--require-valid",
            "--output",
            str(report),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["format"] == "radiologyai.g6-pms-log/v1"
    assert payload["research_only"] is True
    assert payload["log_valid"] is True
    assert payload["pms_operation_ready"] is False
    assert payload["aira_decision_summary"] == {"accept": 1, "edit": 0, "reject": 1}
    assert len(payload["gate_blockers"]) == 1
    assert report.is_file()

    g5_ready = _write_json(
        tmp_path / "g5_ready.json",
        {"format": "radiologyai.g5-dossier/v1", "submission_ready": True},
    )
    ready = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--pms-log",
            str(pms_log),
            "--g5-dossier",
            str(g5_ready),
            "--require-pms-ready",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ready.returncode == 0, ready.stderr
    assert json.loads(ready.stdout)["pms_operation_ready"] is True


def test_g6_pms_log_blocks_pii_and_unlinked_harm_incident(tmp_path):
    bad_log = _sample_valid_pms_log()
    bad_log["clinician_feedback"][0]["patient_name"] = "Anonimizado Incorreto"
    bad_log["capa_actions"] = []
    pms_log = _write_json(tmp_path / "bad_pms_log.json", bad_log)

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--pms-log",
            str(pms_log),
            "--require-valid",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    payload = json.loads(proc.stdout)
    assert payload["log_valid"] is False
    assert payload["pms_operation_ready"] is False
    assert any("patient_name" in item for item in payload["pii_violations"])
    assert any("INC-2026-001" in item for item in payload["traceability_errors"])


def test_g6_pms_log_requires_capa_verification_and_reject_reason(tmp_path):
    bad_log = _sample_valid_pms_log()
    del bad_log["clinician_feedback"][1]["reason"]
    bad_log["capa_actions"][0]["effectiveness_verified"] = False
    pms_log = _write_json(tmp_path / "incomplete_pms_log.json", bad_log)

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--pms-log",
            str(pms_log),
            "--require-valid",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    payload = json.loads(proc.stdout)
    assert payload["log_valid"] is False
    assert any("reason obrigatório" in item for item in payload["schema_errors"])
    assert any(
        "effectiveness_verified=true" in item
        for item in payload["traceability_errors"]
    )
