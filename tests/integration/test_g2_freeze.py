"""Testes de integração do manifesto de congelamento pré-teste G2."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COHORT_SCRIPT = ROOT / "scripts" / "check_g2_cohort.py"
SCRIPT = ROOT / "scripts" / "freeze_g2_manifest.py"


def _produce_cohort(tmp_path: Path, *, min_positive: int, min_negative: int) -> Path:
    csv_path = tmp_path / "cohort.csv"
    csv_path.write_text(
        "\n".join(
            [
                "center,patient_pseudo,exam_pseudo,split,condition,target",
                "centro-dev,p_tr1,e_tr1,train,cardiomegaly,1",
                "centro-dev,p_cal1,e_cal1,calibration,cardiomegaly,0",
                "centro-a,p1,e1,test,cardiomegaly,1",
                "centro-a,p2,e2,test,cardiomegaly,0",
                "centro-b,p3,e3,test,cardiomegaly,1",
                "centro-b,p4,e4,test,cardiomegaly,0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(COHORT_SCRIPT),
            str(csv_path),
            "--min-positive",
            str(min_positive),
            "--min-negative",
            str(min_negative),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 3), proc.stderr
    commitment_path = tmp_path / f"cohort_{min_positive}_{min_negative}.json"
    commitment_path.write_text(proc.stdout, encoding="utf-8")
    return commitment_path


def test_freeze_and_verify_manifest_integrity(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"frozen-model-weights-v1")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text('{"cardiomegaly": 0.42}\n', encoding="utf-8")
    plan = tmp_path / "analysis_plan.md"
    plan.write_text("# Plano Analitico G2\n", encoding="utf-8")
    cohort = _produce_cohort(tmp_path, min_positive=2, min_negative=2)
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
    assert payload["artifacts"]["cohort_commitment"]["eligible_conditions"] == ["cardiomegaly"]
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
    cohort = _produce_cohort(tmp_path, min_positive=5, min_negative=5)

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


def test_freeze_refuses_cohort_checked_below_the_protocol(tmp_path: Path) -> None:
    files = {name: tmp_path / name for name in ("weights", "thresholds", "plan")}
    for path in files.values():
        path.write_text("x\n", encoding="utf-8")
    cohort = _produce_cohort(tmp_path, min_positive=2, min_negative=2)
    command = [sys.executable, str(SCRIPT), "freeze", "--protocol-id", "G2-2026-12-v1"]
    command += ["--code-sha", "0ba09e0", "--model-id", "m", "--preprocessing-version", "p"]
    command += ["--custodian", "c", "--weights", str(files["weights"])]
    command += ["--thresholds", str(files["thresholds"]), "--analysis-plan", str(files["plan"])]
    command += ["--cohort-commitment", str(cohort)]

    refused = subprocess.run(command, capture_output=True, text=True, check=False)
    assert refused.returncode == 2
    assert "mínimos abaixo" in refused.stderr

    data = json.loads(cohort.read_text(encoding="utf-8"))
    cohort.write_text(json.dumps(data | {"meets_protocol_minimums": True}), encoding="utf-8")
    accepted = subprocess.run(command, capture_output=True, text=True, check=False)
    assert accepted.returncode == 0, accepted.stderr
