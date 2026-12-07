"""Testes de integração do manifesto de congelamento pré-teste G2."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "freeze_g2_manifest.py"


def _write_cohort(path: Path, *, eligible: bool = True) -> None:
    commitment = {
        "format": "radiologyai.g2-cohort/v1",
        "eligible": eligible,
        "manifest_digest": hashlib.sha256(b"g2-cohort-csv").hexdigest(),
        "conditions": {"cardiomegaly": {"positive": 120, "negative": 120, "centers": 2}},
    }
    path.write_text(json.dumps(commitment), encoding="utf-8")


def test_freeze_and_verify_manifest_integrity(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"frozen-model-weights-v1")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text('{"cardiomegaly": 0.42}\n', encoding="utf-8")
    plan = tmp_path / "analysis_plan.md"
    plan.write_text("# Plano Analitico G2\n", encoding="utf-8")
    cohort = tmp_path / "cohort_commitment.json"
    _write_cohort(cohort, eligible=True)
    manifest = tmp_path / "g2_freeze.json"

    freeze_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "freeze",
            "--protocol-id",
            "2026-12-g2-v1",
            "--code-sha",
            "0ba09e0",
            "--model-id",
            "radiologyai-xr-cardiomegaly-v1",
            "--preprocessing-version",
            "xr-pa-ap-v1",
            "--custodian",
            "custodiante-centro-a",
            "--weights",
            str(weights),
            "--thresholds",
            str(thresholds),
            "--analysis-plan",
            str(plan),
            "--cohort-commitment",
            str(cohort),
            "--output",
            str(manifest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert freeze_proc.returncode == 0, freeze_proc.stderr
    payload = json.loads(freeze_proc.stdout)
    assert payload["format"] == "radiologyai.g2-freeze/v1"
    expected_weights_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert payload["artifacts"]["weights"]["sha256"] == expected_weights_sha
    assert manifest.is_file()

    verify_ok = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "verify",
            "--manifest",
            str(manifest),
            "--weights",
            str(weights),
            "--thresholds",
            str(thresholds),
            "--analysis-plan",
            str(plan),
            "--cohort-commitment",
            str(cohort),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_ok.returncode == 0, verify_ok.stderr
    assert json.loads(verify_ok.stdout)["verified"] is True

    # Alterar limiar pós-freeze deve falhar com código 3
    thresholds.write_text('{"cardiomegaly": 0.55}\n', encoding="utf-8")
    verify_drift = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "verify",
            "--manifest",
            str(manifest),
            "--thresholds",
            str(thresholds),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_drift.returncode == 3
    drift_out = json.loads(verify_drift.stdout)
    assert drift_out["verified"] is False
    assert any("thresholds" in item for item in drift_out["mismatches"])

    # Alterar o próprio manifesto deve invalidar freeze_digest
    tampered = json.loads(manifest.read_text(encoding="utf-8"))
    tampered["custodian"] = "outro-custodiante"
    manifest.write_text(json.dumps(tampered), encoding="utf-8")
    verify_tampered = subprocess.run(
        [sys.executable, str(SCRIPT), "verify", "--manifest", str(manifest)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_tampered.returncode == 3
    assert any("freeze_digest" in item for item in json.loads(verify_tampered.stdout)["mismatches"])


def test_freeze_rejects_ineligible_cohort(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text("{}\n", encoding="utf-8")
    plan = tmp_path / "plan.md"
    plan.write_text("plan\n", encoding="utf-8")
    cohort = tmp_path / "cohort_ineligible.json"
    _write_cohort(cohort, eligible=False)

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "freeze",
            "--protocol-id",
            "2026-12-g2-v1",
            "--code-sha",
            "0ba09e0",
            "--model-id",
            "radiologyai-xr-cardiomegaly-v1",
            "--preprocessing-version",
            "xr-pa-ap-v1",
            "--custodian",
            "custodiante-centro-a",
            "--weights",
            str(weights),
            "--thresholds",
            str(thresholds),
            "--analysis-plan",
            str(plan),
            "--cohort-commitment",
            str(cohort),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "não elegível" in proc.stderr
