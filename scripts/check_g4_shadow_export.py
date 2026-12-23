#!/usr/bin/env python3
"""Verifica higienização LGPD, integridade e schema da exportação CSV do piloto silencioso G4."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMAT = "radiologyai.g4-shadow-check/v1"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
RAW_DICOM_UID_RE = re.compile(r"^\d+(?:\.\d+){3,}$")
CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
FORBIDDEN_SUBSTRINGS = (
    "data:image/",
    "base64,",
    "patient_name",
    "accession_number",
    "cpf:",
)
SHADOW_COLUMNS = (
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
)


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_shadow_export(
    csv_path: Path,
    *,
    expected_sha256: str | None = None,
    checked_at_utc: str | None = None,
) -> dict[str, Any]:
    """Valida a exportação CSV do modo silencioso G4 (REQ-195) contra vazamento de PHI."""
    if not csv_path.is_file():
        raise ValueError(f"arquivo CSV inexistente: {csv_path}")

    raw_bytes = csv_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    violations: list[str] = []

    if expected_sha256 is not None:
        clean_expected = expected_sha256.strip().lower()
        if not SHA256_RE.match(clean_expected):
            raise ValueError("expected_sha256 inválido (esperado SHA-256 hexadecimal)")
        if actual_sha256 != clean_expected:
            violations.append(
                f"export_csv_sha256 divergente (esperado {clean_expected}, obtido {actual_sha256})"
            )

    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or tuple(reader.fieldnames) != SHADOW_COLUMNS:
        raise ValueError(
            "schema CSV incompatível com src/radiologyai/api/routers/shadow.py "
            f"(esperadas {len(SHADOW_COLUMNS)} colunas exatas)"
        )

    rows = list(reader)
    if not rows:
        violations.append("CSV de exportação do piloto silencioso está vazio")

    studies: set[str] = set()
    analyses: set[str] = set()

    targets: set[str] = set()
    for idx, row in enumerate(rows, start=2):
        if None in row or None in row.values():
            violations.append(f"linha {idx}: número de colunas incorreto")
            continue

        study_id = (row["study_id"] or "").strip()
        study_uid_pseudo = (row["study_uid_pseudo"] or "").strip()
        analysis_id = (row["analysis_id"] or "").strip()
        if not study_id or not study_uid_pseudo or not analysis_id:
            violations.append(f"linha {idx}: study_id, study_uid_pseudo ou analysis_id vazio")
        else:
            studies.add(study_id)
            analyses.add(analysis_id)

        if RAW_DICOM_UID_RE.match(study_uid_pseudo):
            violations.append(
                f"linha {idx}: study_uid_pseudo parece Study Instance UID bruto não pseudonimizado"
            )

        for sha_field in ("result_sha256", "manifest_sha256"):
            val = (row[sha_field] or "").strip().lower()
            if val and not SHA256_RE.match(val):
                violations.append(f"linha {idx}: {sha_field} não é SHA-256 válido ({val!r})")

        if (
            row["result_status"] in {"completed", "partial"}
            and SHA256_RE.fullmatch(row["result_sha256"].lower())
            and all((row[k] or "").strip() for k in ("model_id", "condition_id", "manifest_sha256"))
        ):
            targets.add(
                _canonical_digest(
                    {
                        "model_id": row["model_id"],
                        "condition_id": row["condition_id"],
                        "manifest_sha256": row["manifest_sha256"],
                    }
                )
            )

        for col, cell in row.items():
            value = (cell or "").strip()
            if not value:
                continue
            lowered = value.lower()
            for token in FORBIDDEN_SUBSTRINGS:
                if token in lowered:
                    violations.append(f"linha {idx} ({col}): token proibido detectado ({token})")
            if CPF_RE.search(value):
                violations.append(f"linha {idx} ({col}): padrão de CPF detectado")
            if EMAIL_RE.search(value):
                violations.append(f"linha {idx} ({col}): endereço de e-mail detectado")

    timestamp = checked_at_utc or datetime.now(UTC).replace(microsecond=0).isoformat()
    payload: dict[str, Any] = {
        "format": FORMAT,
        "checked_at_utc": timestamp,
        "passed": not violations,
        "target_digests": sorted(targets),
        "export_csv_sha256": actual_sha256,
        "rows": len(rows),
        "studies": len(studies),
        "analyses": len(analyses),
        "violations": violations,
    }
    return {**payload, "check_digest": _canonical_digest(payload)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_csv", type=Path, help="CSV gerado por GET /api/v1/shadow/export")
    parser.add_argument("--expected-sha256", help="Hash esperado do header X-Content-SHA256")
    parser.add_argument("--output", type=Path, help="Caminho opcional para salvar o relatório JSON")
    args = parser.parse_args()

    try:
        result = check_shadow_export(args.export_csv, expected_sha256=args.expected_sha256)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")

    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
