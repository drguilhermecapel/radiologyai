"""Monitor de pesquisa usando CSVs com a estrutura da exportação G4."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_monitor_reports_only_aggregate_signals(tmp_path):
    fields = (
        "analysis_id",
        "finding_idx",
        "exam_type",
        "model_id",
        "manifest_sha256",
        "condition_id",
        "label",
        "decision",
        "raw_score",
        "score_kind",
        "abstention_reason",
    )
    reference = tmp_path / "reference.csv"
    observed = tmp_path / "observed.csv"
    for path, scores in [(reference, [0.1, 0.2, 0.3]), (observed, [0.8, 0.9, None])]:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for index, score in enumerate(scores):
                writer.writerow(
                    (
                        f"private-{path.stem}-{index}",
                        0,
                        "cxr",
                        "model",
                        "a" * 64,
                        "cxr.test",
                        "test",
                        "abstained" if score is None else "score_only",
                        score,
                        "" if score is None else "logit",
                        "out_of_distribution" if score is None else "",
                    )
                )
    command = [
        sys.executable,
        str(ROOT / "scripts" / "shadow_monitor.py"),
        str(reference),
        str(observed),
        "--minimum",
        "2",
        "--ks-limit",
        "0.5",
        "--abstention-limit",
        "0.2",
    ]
    run = subprocess.run(command, check=True, capture_output=True, text=True)
    report = json.loads(run.stdout)
    assert report["reference_digest"] == hashlib.sha256(reference.read_bytes()).hexdigest()
    assert report["groups"][0]["signals"] == ["abstention_increase", "score_shift:logit"]
    assert "private-" not in run.stdout
    invalid = subprocess.run(
        [str(reference) if arg == str(observed) else arg for arg in command],
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 2
    assert "compartilham análises" in invalid.stderr
