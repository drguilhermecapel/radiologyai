"""Validação da separação de pacientes e centros com um manifesto sintético."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADER = "center,patient_pseudo,exam_pseudo,split,condition,target\n"
ROWS = (
    "DEVELOP,p1,e1,train,cxr.cardiomegaly,1\n"
    "DEVELOP,p2,e2,calibration,cxr.cardiomegaly,0\n"
    "SITE-A,p3,e3,test,cxr.cardiomegaly,1\n"
    "SITE-B,p4,e4,test,cxr.cardiomegaly,0\n"
)


def test_cohort_checks_centers_patients_and_eligibility(tmp_path):
    manifest = tmp_path / "cohort.csv"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "check_g2_cohort.py"),
        str(manifest),
        "--min-positive",
        "1",
        "--min-negative",
        "1",
    ]
    manifest.write_text(HEADER + ROWS, encoding="utf-8")
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    assert report["test_conditions"]["cxr.cardiomegaly"]["eligible"]
    assert report["manifest_digest"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert "SITE-A" not in result.stdout
    manifest.write_text(HEADER + ROWS.replace("p4,e4", "p1,e4"), encoding="utf-8")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 2
    assert "vazamento" in result.stderr

    manifest.write_text(HEADER + ROWS.replace("SITE-A", "DEVELOP"), encoding="utf-8")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 2
    assert "centros externos" in result.stderr

    manifest.write_text(
        HEADER + ROWS.replace("e4,test,cxr.cardiomegaly,0", "e4,test,cxr.cardiomegaly,NA"),
        encoding="utf-8",
    )
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 3
    assert not json.loads(result.stdout)["test_conditions"]["cxr.cardiomegaly"]["eligible"]
