#!/usr/bin/env python3
"""Audita o índice do dossiê regulatório G5 e encadeia evidências de prontidão G2–G4."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMAT = "radiologyai.g5-dossier/v1"
PLACEHOLDER_RE = re.compile(r"(?:\bTODO\b|\bTBD\b|⟨[^⟩]+⟩)")
DOSSIER_SECTIONS: dict[str, tuple[str, ...]] = {
    "indicacao_classificacao_rotulagem": (
        "docs/regulatory/01-intended-use.md",
        "docs/regulatory/02-software-safety-classification.md",
        "docs/regulatory/12-labeling-ifu.md",
    ),
    "desempenho_beneficio": (
        "docs/regulatory/10-clinical-evaluation-plan.md",
        "src/radiologyai/catalog/levels.json",
    ),
    "engenharia": (
        "docs/regulatory/07-architecture.md",
        "docs/regulatory/08-soup-list.md",
        "docs/regulatory/09-verification-plan.md",
        "docs/regulatory/13-traceability.md",
    ),
    "seguranca_privacidade": (
        "docs/regulatory/04-risk-file.md",
        "docs/regulatory/11-cybersecurity-lgpd.md",
    ),
    "manutencao_vigilancia": (
        "docs/regulatory/14-change-control.md",
        "docs/regulatory/15-post-market-surveillance.md",
    ),
    "titularidade_peticao": (
        "ROADMAP.md",
        "docs/regulatory/preparacao-submissao-G5.md",
    ),
}
GATE_SPECS: dict[str, tuple[str, str | None]] = {
    "g2_freeze": ("radiologyai.g2-freeze/v1", None),
    "g3_homologation": ("radiologyai.g3-homologation/v1", "homologated"),
    "g4_shadow_check": ("radiologyai.g4-shadow-check/v1", "passed"),
}


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _check_gate_artifact(
    gate_name: str,
    path: Path | None,
) -> tuple[dict[str, Any], str | None]:
    expected_format, bool_field = GATE_SPECS[gate_name]
    if path is None:
        return {"present": False, "valid": False}, f"{gate_name}: artefato não fornecido"
    if not path.is_file():
        raise ValueError(f"artefato de portão inexistente ({gate_name}): {path}")
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"artefato JSON inválido ({gate_name}): {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != expected_format:
        return (
            {"present": True, "valid": False, "sha256": _sha256_bytes(raw)},
            f"{gate_name}: formato inesperado (esperado {expected_format})",
        )
    if bool_field is not None and data.get(bool_field) is not True:
        return (
            {"present": True, "valid": False, "sha256": _sha256_bytes(raw)},
            f"{gate_name}: campo {bool_field} não está aprovado",
        )
    return {"present": True, "valid": True, "sha256": _sha256_bytes(raw)}, None


def audit_g5_dossier(
    repo_root: Path,
    *,
    g2_freeze_path: Path | None = None,
    g3_homologation_path: Path | None = None,
    g4_shadow_check_path: Path | None = None,
    audited_at_utc: str | None = None,
) -> dict[str, Any]:
    """Audita os arquivos indexados em preparacao-submissao-G5.md e os portões G2–G4."""
    if not repo_root.is_dir():
        raise ValueError(f"diretório raiz inválido: {repo_root}")

    sections: dict[str, list[dict[str, Any]]] = {}
    missing_files: list[str] = []
    empty_files: list[str] = []

    for section_name, rel_paths in DOSSIER_SECTIONS.items():
        entries: list[dict[str, Any]] = []
        for rel in rel_paths:
            full = repo_root / rel
            if not full.is_file():
                missing_files.append(rel)
                entries.append({"path": rel, "exists": False})
                continue
            raw = full.read_bytes()
            if not raw.strip():
                empty_files.append(rel)
            text = raw.decode("utf-8", errors="replace")
            placeholders = len(PLACEHOLDER_RE.findall(text))
            entries.append(
                {
                    "path": rel,
                    "exists": True,
                    "bytes": len(raw),
                    "sha256": _sha256_bytes(raw),
                    "placeholders": placeholders,
                }
            )
        sections[section_name] = entries

    gates: dict[str, dict[str, Any]] = {}
    gate_blockers: list[str] = []
    for gate_name, gate_path in (
        ("g2_freeze", g2_freeze_path),
        ("g3_homologation", g3_homologation_path),
        ("g4_shadow_check", g4_shadow_check_path),
    ):
        info, blocker = _check_gate_artifact(gate_name, gate_path)
        gates[gate_name] = info
        if blocker is not None:
            gate_blockers.append(blocker)

    dossier_index_complete = not missing_files and not empty_files
    submission_ready = dossier_index_complete and not gate_blockers
    timestamp = audited_at_utc or datetime.now(UTC).replace(microsecond=0).isoformat()

    payload: dict[str, Any] = {
        "format": FORMAT,
        "audited_at_utc": timestamp,
        "dossier_index_complete": dossier_index_complete,
        "submission_ready": submission_ready,
        "missing_files": missing_files,
        "empty_files": empty_files,
        "gate_blockers": gate_blockers,
        "gates": gates,
        "sections": sections,
    }
    return {**payload, "dossier_digest": _canonical_digest(payload)}


def main() -> int:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--g2-freeze", type=Path, help="Manifesto radiologyai.g2-freeze/v1")
    parser.add_argument(
        "--g3-homologation", type=Path, help="Relatório radiologyai.g3-homologation/v1"
    )
    parser.add_argument(
        "--g4-shadow-check", type=Path, help="Relatório radiologyai.g4-shadow-check/v1"
    )
    parser.add_argument(
        "--require-submission-ready",
        action="store_true",
        help="Retorna código 3 se algum portão G2–G4 ainda não estiver anexado e válido",
    )
    parser.add_argument("--output", type=Path, help="Caminho opcional para salvar o JSON")
    args = parser.parse_args()

    try:
        result = audit_g5_dossier(
            args.repo_root,
            g2_freeze_path=args.g2_freeze,
            g3_homologation_path=args.g3_homologation,
            g4_shadow_check_path=args.g4_shadow_check,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")

    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

    if not result["dossier_index_complete"]:
        return 3
    if args.require_submission_ready and not result["submission_ready"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
