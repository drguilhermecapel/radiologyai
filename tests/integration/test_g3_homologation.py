"""Testes de integração da homologação local do modo de leitura MRMC (G3)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "homologate_mrmc_g3.py"


def _write_design(path: Path, *, assistance: str = "sequential") -> None:
    design = {
        "condition_id": "cardiomegaly",
        "model_id": "xrv-densenet121-res224-pc",
        "label": "Cardiomegalia (PA)",
        "manifest_sha256": "a" * 64,
        "weights_sha256": {"model.pt": "b" * 64},
        "git_sha": "c99d551",
        "seed": 15,
        "washout_hours": 24,
        "assistance": assistance,
    }
    path.write_text(json.dumps(design), encoding="utf-8")


def _write_export_csv(path: Path, *, include_pre: bool = True) -> str:
    rows = [
        "reader_code,case_code,period,position,arm,phase,positive,confidence,elapsed_ms",
        "r01,c01,1,0,assisted,pre,true,91,1250",
        "r01,c01,1,0,assisted,final,true,94,820",
        "r01,c02,1,1,control,final,false,80,1410",
        "r01,c01,2,1,control,final,1,91,1250",
        "r01,c02,2,0,assisted,pre,false,75,1100",
        "r01,c02,2,0,assisted,final,false,82,640",
    ]
    if not include_pre:
        rows = [row for row in rows if ",pre," not in row]
    content = "\n".join(rows) + "\n"
    path.write_bytes(content.encode("utf-8"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_homologate_mrmc_passes_valid_sequential_export(tmp_path):
    design = tmp_path / "design.json"
    _write_design(design, assistance="sequential")
    export_csv = tmp_path / "mrmc-export.csv"
    csv_sha = _write_export_csv(export_csv, include_pre=True)
    report = tmp_path / "homologation.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--design",
            str(design),
            "--export-csv",
            str(export_csv),
            "--evidence-level",
            "A",
            "--export-sha256",
            csv_sha,
            "--output",
            str(report),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["format"] == "radiologyai.g3-homologation/v1"
    assert payload["homologated"] is True
    assert payload["export_summary"]["export_csv_sha256"] == csv_sha
    assert report.is_file()


def test_homologate_mrmc_rejects_non_level_a_shadow_and_missing_pre(tmp_path):
    design = tmp_path / "design.json"
    _write_design(design, assistance="sequential")
    export_csv = tmp_path / "mrmc-export.csv"
    _write_export_csv(export_csv, include_pre=False)

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--design",
            str(design),
            "--export-csv",
            str(export_csv),
            "--evidence-level",
            "C",
            "--shadow-mode",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    payload = json.loads(proc.stdout)
    assert payload["homologated"] is False
    assert len(payload["failures"]) == 3
