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
    assert report["test_conditions"]["cxr.cardiomegaly"]["test_centers_with_reference"] == 2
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

    # Os mínimos globais são atingidos mesmo quando o segundo centro só tem NA.
    with manifest.open("a", encoding="utf-8") as out:
        out.write("SITE-A,p5,e5,test,cxr.cardiomegaly,0\n")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 3
    condition = json.loads(result.stdout)["test_conditions"]["cxr.cardiomegaly"]
    assert len(condition.pop("center_digests")) == 1
    assert condition == {
        "positive_patients": 1,
        "negative_patients": 1,
        "test_centers_with_reference": 1,
        "eligible": False,
    }

    manifest.write_text(HEADER + ROWS.replace("p4,e4", "p3,e4"), encoding="utf-8")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 2
    assert "paciente do teste em mais de um centro" in result.stderr


def test_protocol_minimums_are_the_default(tmp_path):
    manifest = tmp_path / "cohort.csv"
    rows = [
        "DEVELOP,t1,x1,train,cxr.cardiomegaly,1",
        "DEVELOP,c1,x2,calibration,cxr.cardiomegaly,0",
    ]
    for target in (1, 0):
        rows += [
            f"SITE-{'AB'[i % 2]},p{target}-{i},e{target}-{i},test,cxr.cardiomegaly,{target}"
            for i in range(100)
        ]
    command = [sys.executable, str(ROOT / "scripts" / "check_g2_cohort.py"), str(manifest)]

    manifest.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["minimums"] == {"positive_patients": 100, "negative_patients": 100}
    assert report["protocol_id"] == "G2-2026-12-v1"
    assert report["primary_endpoint"] == "auroc"
    assert report["meets_protocol_minimums"] is True

    manifest.write_text(HEADER + "\n".join(rows[:-1]) + "\n", encoding="utf-8")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 3  # 99 negativos

    rehearsal = [*command, "--min-negative", "99"]
    result = subprocess.run(rehearsal, check=False, capture_output=True, text=True)
    assert result.returncode == 0
    assert json.loads(result.stdout)["meets_protocol_minimums"] is False
