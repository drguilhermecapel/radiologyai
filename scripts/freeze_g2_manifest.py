#!/usr/bin/env python3
"""Gera e verifica o manifesto de congelamento pré-teste (freeze) para validação externa G2."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMAT = "radiologyai.g2-freeze/v1"
COHORT_FORMAT = "radiologyai.g2-cohort/v1"
SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"arquivo inexistente ou inválido: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"campo obrigatório vazio: {field_name}")
    return cleaned


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_cohort_commitment(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"compromisso de coorte JSON inválido: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("compromisso de coorte deve ser um objeto JSON")
    if data.get("format") != COHORT_FORMAT:
        raise ValueError(f"formato de coorte inesperado: esperado {COHORT_FORMAT}")
    if data.get("eligible") is not True:
        raise ValueError("coorte G2 não elegível; congelamento pré-teste bloqueado")
    manifest_digest = data.get("manifest_digest")
    if not isinstance(manifest_digest, str) or len(manifest_digest) != 64:
        raise ValueError("compromisso de coorte sem manifest_digest SHA-256 válido")
    return data


def build_freeze_manifest(
    *,
    protocol_id: str,
    code_sha: str,
    model_id: str,
    preprocessing_version: str,
    custodian: str,
    weights_path: Path,
    thresholds_path: Path,
    analysis_plan_path: Path,
    cohort_commitment_path: Path,
    frozen_at_utc: str | None = None,
) -> dict[str, Any]:
    """Constrói um manifesto imutável de congelamento pré-teste para G2."""
    clean_protocol = _require_non_empty(protocol_id, "protocol_id")
    clean_sha = _require_non_empty(code_sha, "code_sha").lower()
    if not SHA_RE.match(clean_sha):
        raise ValueError(
            f"code_sha inválido (esperado SHA hexadecimal de 7 a 40 chars): {code_sha}"
        )
    clean_model = _require_non_empty(model_id, "model_id")
    clean_preproc = _require_non_empty(preprocessing_version, "preprocessing_version")
    clean_custodian = _require_non_empty(custodian, "custodian")

    cohort_data = _load_cohort_commitment(cohort_commitment_path)
    timestamp = frozen_at_utc or datetime.now(UTC).replace(microsecond=0).isoformat()

    artifacts = {
        "weights": {
            "filename": weights_path.name,
            "sha256": _sha256_file(weights_path),
        },
        "thresholds": {
            "filename": thresholds_path.name,
            "sha256": _sha256_file(thresholds_path),
        },
        "analysis_plan": {
            "filename": analysis_plan_path.name,
            "sha256": _sha256_file(analysis_plan_path),
        },
        "cohort_commitment": {
            "filename": cohort_commitment_path.name,
            "sha256": _sha256_file(cohort_commitment_path),
            "cohort_manifest_digest": cohort_data["manifest_digest"],
        },
    }

    payload: dict[str, Any] = {
        "format": FORMAT,
        "frozen_at_utc": timestamp,
        "protocol_id": clean_protocol,
        "code_sha": clean_sha,
        "model_id": clean_model,
        "preprocessing_version": clean_preproc,
        "custodian": clean_custodian,
        "artifacts": artifacts,
    }
    return {**payload, "freeze_digest": _canonical_digest(payload)}


def verify_freeze_manifest(
    manifest_path: Path,
    *,
    weights_path: Path | None = None,
    thresholds_path: Path | None = None,
    analysis_plan_path: Path | None = None,
    cohort_commitment_path: Path | None = None,
) -> dict[str, Any]:
    """Verifica a integridade do manifesto de congelamento e dos artefatos informados."""
    if not manifest_path.is_file():
        raise ValueError(f"manifesto inexistente: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifesto JSON inválido: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"formato de manifesto inválido (esperado {FORMAT})")

    recorded_digest = data.get("freeze_digest")
    if not isinstance(recorded_digest, str):
        raise ValueError("manifesto sem freeze_digest")

    payload = {k: v for k, v in data.items() if k != "freeze_digest"}
    expected_digest = _canonical_digest(payload)

    mismatches: list[str] = []
    if recorded_digest != expected_digest:
        mismatches.append("freeze_digest: manifesto alterado após o congelamento")

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("manifesto sem seção artifacts válida")

    checks = [
        ("weights", weights_path),
        ("thresholds", thresholds_path),
        ("analysis_plan", analysis_plan_path),
        ("cohort_commitment", cohort_commitment_path),
    ]
    checked_artifacts: list[str] = []
    for key, path in checks:
        if path is None:
            continue
        checked_artifacts.append(key)
        entry = artifacts.get(key)
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
            mismatches.append(f"{key}: entrada ausente no manifesto")
            continue
        actual_sha = _sha256_file(path)
        if actual_sha != entry["sha256"]:
            mismatches.append(
                f"{key}: sha256 divergente (esperado {entry['sha256']}, obtido {actual_sha})"
            )

    return {
        "format": FORMAT,
        "verified": not mismatches,
        "protocol_id": data.get("protocol_id"),
        "code_sha": data.get("code_sha"),
        "checked_artifacts": checked_artifacts,
        "mismatches": mismatches,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze_cmd = subparsers.add_parser("freeze", help="Gera o manifesto de congelamento pré-teste")
    freeze_cmd.add_argument("--protocol-id", required=True)
    freeze_cmd.add_argument("--code-sha", required=True)
    freeze_cmd.add_argument("--model-id", required=True)
    freeze_cmd.add_argument("--preprocessing-version", required=True)
    freeze_cmd.add_argument("--custodian", required=True)
    freeze_cmd.add_argument("--weights", required=True, type=Path)
    freeze_cmd.add_argument("--thresholds", required=True, type=Path)
    freeze_cmd.add_argument("--analysis-plan", required=True, type=Path)
    freeze_cmd.add_argument("--cohort-commitment", required=True, type=Path)
    freeze_cmd.add_argument("--output", type=Path)

    verify_cmd = subparsers.add_parser(
        "verify", help="Verifica um manifesto de congelamento e seus artefatos"
    )
    verify_cmd.add_argument("--manifest", required=True, type=Path)
    verify_cmd.add_argument("--weights", type=Path)
    verify_cmd.add_argument("--thresholds", type=Path)
    verify_cmd.add_argument("--analysis-plan", type=Path)
    verify_cmd.add_argument("--cohort-commitment", type=Path)

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            result = build_freeze_manifest(
                protocol_id=args.protocol_id,
                code_sha=args.code_sha,
                model_id=args.model_id,
                preprocessing_version=args.preprocessing_version,
                custodian=args.custodian,
                weights_path=args.weights,
                thresholds_path=args.thresholds,
                analysis_plan_path=args.analysis_plan,
                cohort_commitment_path=args.cohort_commitment,
            )
            rendered = json.dumps(result, indent=2, ensure_ascii=False)
            if args.output is not None:
                args.output.write_text(rendered + "\n", encoding="utf-8")
            print(rendered)
            return 0

        result = verify_freeze_manifest(
            args.manifest,
            weights_path=args.weights,
            thresholds_path=args.thresholds,
            analysis_plan_path=args.analysis_plan,
            cohort_commitment_path=args.cohort_commitment,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["verified"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMAT = "radiologyai.g2-freeze/v1"
COHORT_FORMAT = "radiologyai.g2-cohort/v1"
SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"arquivo inexistente ou inválido: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"campo obrigatório vazio: {field_name}")
    return cleaned


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_cohort_commitment(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"compromisso de coorte JSON inválido: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("compromisso de coorte deve ser um objeto JSON")
    if data.get("format") != COHORT_FORMAT:
        raise ValueError(f"formato de coorte inesperado: esperado {COHORT_FORMAT}")
    if data.get("eligible") is not True:
        raise ValueError("coorte G2 não elegível; congelamento pré-teste bloqueado")
    manifest_digest = data.get("manifest_digest")
    if not isinstance(manifest_digest, str) or len(manifest_digest) != 64:
        raise ValueError("compromisso de coorte sem manifest_digest SHA-256 válido")
    return data


def build_freeze_manifest(
    *,
    protocol_id: str,
    code_sha: str,
    model_id: str,
    preprocessing_version: str,
    custodian: str,
    weights_path: Path,
    thresholds_path: Path,
    analysis_plan_path: Path,
    cohort_commitment_path: Path,
    frozen_at_utc: str | None = None,
) -> dict[str, Any]:
    """Constrói um manifesto imutável de congelamento pré-teste para G2."""
    clean_protocol = _require_non_empty(protocol_id, "protocol_id")
    clean_sha = _require_non_empty(code_sha, "code_sha").lower()
    if not SHA_RE.match(clean_sha):
        raise ValueError(
            f"code_sha inválido (esperado SHA hexadecimal de 7 a 40 chars): {code_sha}"
        )
    clean_model = _require_non_empty(model_id, "model_id")
    clean_preproc = _require_non_empty(preprocessing_version, "preprocessing_version")
    clean_custodian = _require_non_empty(custodian, "custodian")

    cohort_data = _load_cohort_commitment(cohort_commitment_path)
    timestamp = frozen_at_utc or datetime.now(UTC).replace(microsecond=0).isoformat()

    artifacts = {
        "weights": {
            "filename": weights_path.name,
            "sha256": _sha256_file(weights_path),
        },
        "thresholds": {
            "filename": thresholds_path.name,
            "sha256": _sha256_file(thresholds_path),
        },
        "analysis_plan": {
            "filename": analysis_plan_path.name,
            "sha256": _sha256_file(analysis_plan_path),
        },
        "cohort_commitment": {
            "filename": cohort_commitment_path.name,
            "sha256": _sha256_file(cohort_commitment_path),
            "cohort_manifest_digest": cohort_data["manifest_digest"],
        },
    }

    payload: dict[str, Any] = {
        "format": FORMAT,
        "frozen_at_utc": timestamp,
        "protocol_id": clean_protocol,
        "code_sha": clean_sha,
        "model_id": clean_model,
        "preprocessing_version": clean_preproc,
        "custodian": clean_custodian,
        "artifacts": artifacts,
    }
    return {**payload, "freeze_digest": _canonical_digest(payload)}


def verify_freeze_manifest(
    manifest_path: Path,
    *,
    weights_path: Path | None = None,
    thresholds_path: Path | None = None,
    analysis_plan_path: Path | None = None,
    cohort_commitment_path: Path | None = None,
) -> dict[str, Any]:
    """Verifica a integridade do manifesto de congelamento e dos artefatos informados."""
    if not manifest_path.is_file():
        raise ValueError(f"manifesto inexistente: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifesto JSON inválido: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"formato de manifesto inválido (esperado {FORMAT})")

    recorded_digest = data.get("freeze_digest")
    if not isinstance(recorded_digest, str):
        raise ValueError("manifesto sem freeze_digest")

    payload = {k: v for k, v in data.items() if k != "freeze_digest"}
    expected_digest = _canonical_digest(payload)

    mismatches: list[str] = []
    if recorded_digest != expected_digest:
        mismatches.append("freeze_digest: manifesto alterado após o congelamento")

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("manifesto sem seção artifacts válida")

    checks = [
        ("weights", weights_path),
        ("thresholds", thresholds_path),
        ("analysis_plan", analysis_plan_path),
        ("cohort_commitment", cohort_commitment_path),
    ]
    checked_artifacts: list[str] = []
    for key, path in checks:
        if path is None:
            continue
        checked_artifacts.append(key)
        entry = artifacts.get(key)
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
            mismatches.append(f"{key}: entrada ausente no manifesto")
            continue
        actual_sha = _sha256_file(path)
        if actual_sha != entry["sha256"]:
            mismatches.append(
                f"{key}: sha256 divergente (esperado {entry['sha256']}, obtido {actual_sha})"
            )

    return {
        "format": FORMAT,
        "verified": not mismatches,
        "protocol_id": data.get("protocol_id"),
        "code_sha": data.get("code_sha"),
        "checked_artifacts": checked_artifacts,
        "mismatches": mismatches,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze_cmd = subparsers.add_parser("freeze", help="Gera o manifesto de congelamento pré-teste")
    freeze_cmd.add_argument("--protocol-id", required=True)
    freeze_cmd.add_argument("--code-sha", required=True)
    freeze_cmd.add_argument("--model-id", required=True)
    freeze_cmd.add_argument("--preprocessing-version", required=True)
    freeze_cmd.add_argument("--custodian", required=True)
    freeze_cmd.add_argument("--weights", required=True, type=Path)
    freeze_cmd.add_argument("--thresholds", required=True, type=Path)
    freeze_cmd.add_argument("--analysis-plan", required=True, type=Path)
    freeze_cmd.add_argument("--cohort-commitment", required=True, type=Path)
    freeze_cmd.add_argument("--output", type=Path)

    verify_cmd = subparsers.add_parser(
        "verify", help="Verifica um manifesto de congelamento e seus artefatos"
    )
    verify_cmd.add_argument("--manifest", required=True, type=Path)
    verify_cmd.add_argument("--weights", type=Path)
    verify_cmd.add_argument("--thresholds", type=Path)
    verify_cmd.add_argument("--analysis-plan", type=Path)
    verify_cmd.add_argument("--cohort-commitment", type=Path)

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            result = build_freeze_manifest(
                protocol_id=args.protocol_id,
                code_sha=args.code_sha,
                model_id=args.model_id,
                preprocessing_version=args.preprocessing_version,
                custodian=args.custodian,
                weights_path=args.weights,
                thresholds_path=args.thresholds,
                analysis_plan_path=args.analysis_plan,
                cohort_commitment_path=args.cohort_commitment,
            )
            rendered = json.dumps(result, indent=2, ensure_ascii=False)
            if args.output is not None:
                args.output.write_text(rendered + "\n", encoding="utf-8")
            print(rendered)
            return 0

        result = verify_freeze_manifest(
            args.manifest,
            weights_path=args.weights,
            thresholds_path=args.thresholds,
            analysis_plan_path=args.analysis_plan,
            cohort_commitment_path=args.cohort_commitment,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["verified"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
