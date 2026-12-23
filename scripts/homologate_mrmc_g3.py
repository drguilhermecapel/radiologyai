#!/usr/bin/env python3
"""Homologa localmente os artefatos e a exportação do modo de leitura MRMC (G3 / REQ-202)."""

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

FORMAT = "radiologyai.g3-homologation/v1"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
GIT_SHA_RE = re.compile(r"^[a-f0-9]{7,40}$")
EXPORT_COLUMNS = (
    "reader_code",
    "case_code",
    "period",
    "position",
    "arm",
    "phase",
    "positive",
    "confidence",
    "elapsed_ms",
)
FORBIDDEN_TOKENS = ("patient_name", "cpf", "reference", "ground_truth", "laudo")


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_design(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"arquivo de desenho inexistente: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"desenho JSON inválido: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("desenho deve ser um objeto JSON")

    for field in ("condition_id", "model_id", "label"):
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"campo obrigatório ausente ou vazio no desenho: {field}")

    manifest_sha = data.get("manifest_sha256")
    if not isinstance(manifest_sha, str) or not SHA256_RE.match(manifest_sha):
        raise ValueError("manifest_sha256 inválido no desenho (esperado SHA-256 hex)")

    weights_sha = data.get("weights_sha256")
    if not isinstance(weights_sha, dict) or not weights_sha:
        raise ValueError("weights_sha256 deve ser um mapeamento não vazio")
    for name, digest in weights_sha.items():
        if not isinstance(name, str) or not isinstance(digest, str) or not SHA256_RE.match(digest):
            raise ValueError(f"hash de peso inválido para {name!r}")

    git_sha = data.get("git_sha")
    if not isinstance(git_sha, str) or not GIT_SHA_RE.match(git_sha.lower()):
        raise ValueError("git_sha inválido no desenho")

    seed = data.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed deve ser um inteiro")

    washout = data.get("washout_hours")
    if isinstance(washout, bool) or not isinstance(washout, int) or not 1 <= washout <= 8760:
        raise ValueError("washout_hours deve ser um inteiro entre 1 e 8760")

    assistance = data.get("assistance")
    if assistance not in {"concurrent", "sequential"}:
        raise ValueError("assistance deve ser 'concurrent' ou 'sequential'")

    return data


def _validate_export_csv(
    csv_path: Path,
    *,
    assistance: str,
    expected_sha256: str | None,
) -> tuple[dict[str, Any], list[str]]:
    if not csv_path.is_file():
        raise ValueError(f"arquivo CSV de exportação inexistente: {csv_path}")

    raw_bytes = csv_path.read_bytes()
    actual_sha256 = _sha256_bytes(raw_bytes)
    failures: list[str] = []

    if expected_sha256 is not None:
        clean_expected = expected_sha256.strip().lower()
        if not SHA256_RE.match(clean_expected):
            raise ValueError("export_sha256 informado não é um SHA-256 válido")
        if actual_sha256 != clean_expected:
            failures.append(
                f"export_sha256 divergente (esperado {clean_expected}, obtido {actual_sha256})"
            )

    text = raw_bytes.decode("utf-8")
    lowered = text.lower()
    for token in FORBIDDEN_TOKENS:
        if token in lowered:
            failures.append(f"token proibido encontrado na exportação pseudonimizada: {token}")

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or tuple(reader.fieldnames) != EXPORT_COLUMNS:
        raise ValueError(f"colunas esperadas no CSV: {','.join(EXPORT_COLUMNS)}")

    rows = list(reader)
    if not rows:
        failures.append("CSV de exportação sem registros de leitura")

    readers: set[str] = set()
    cases: set[str] = set()
    arms: set[str] = set()
    periods: set[str] = set()
    phases: dict[tuple[str, str, str], set[str]] = {}
    assignments: dict[tuple[str, str, str], tuple[str, str]] = {}
    positions: dict[tuple[str, str, str], str] = {}

    for idx, row in enumerate(rows, start=2):
        if None in row or None in row.values():
            failures.append(f"linha {idx}: número de colunas incorreto")
            continue
        reader_code = (row["reader_code"] or "").strip()
        case_code = (row["case_code"] or "").strip()
        period = (row["period"] or "").strip()
        arm = (row["arm"] or "").strip()
        phase = (row["phase"] or "").strip()
        positive = (row["positive"] or "").strip().lower()
        if not reader_code or not case_code:
            failures.append(f"linha {idx}: reader_code ou case_code vazio")
        readers.add(reader_code)
        cases.add(case_code)
        if period not in {"1", "2"}:
            failures.append(f"linha {idx}: period inválido ({period!r})")
        periods.add(period)
        if arm not in {"assisted", "control"}:
            failures.append(f"linha {idx}: arm inválido ({arm!r})")
        arms.add(arm)
        if phase not in {"pre", "final"}:
            failures.append(f"linha {idx}: phase inválida ({phase!r})")
        key = (reader_code, case_code, period)
        position = row["position"].strip()
        if not position.isascii() or not position.isdecimal() or len(position) > 9:
            failures.append(f"linha {idx}: posição inválida")
        else:
            position = str(int(position))
        if positions.setdefault((reader_code, period, position), case_code) != case_code:
            failures.append(f"linha {idx}: posição reutilizada")
        if assignments.setdefault(key, (arm, position)) != (arm, position):
            failures.append(f"linha {idx}: braço ou posição divergente")
        observed = phases.setdefault(key, set())
        if phase in observed:
            failures.append(f"linha {idx}: fase duplicada")
        observed.add(phase)
        if positive not in {"true", "false", "0", "1"}:
            failures.append(f"linha {idx}: positive inválido ({row['positive']!r})")
        try:
            confidence = int(row["confidence"])
            if not 0 <= confidence <= 100:
                failures.append(f"linha {idx}: confidence fora de 0..100 ({confidence})")
        except ValueError:
            failures.append(f"linha {idx}: confidence não inteiro ({row['confidence']!r})")
        try:
            elapsed_ms = int(row["elapsed_ms"])
            if elapsed_ms < 0:
                failures.append(f"linha {idx}: elapsed_ms negativo ({elapsed_ms})")
        except ValueError:
            failures.append(f"linha {idx}: elapsed_ms não inteiro ({row['elapsed_ms']!r})")

    if rows and arms != {"assisted", "control"}:
        failures.append("exportação deve conter ambos os braços ('assisted' e 'control')")
    if len(cases) < 2 or len(assignments) != 2 * len(readers) * len(cases):
        failures.append("matriz leitor/caso incompleta nos dois períodos")
    for (reader_id, case_id, period_id), (arm, _) in assignments.items():
        opposite = "2" if period_id == "1" else "1"
        if assignments.get((reader_id, case_id, opposite), (None,))[0] == arm:
            failures.append("braço repetido no cruzamento de períodos")
            break
    for key, observed in phases.items():
        sequential = assistance == "sequential" and assignments[key][0] == "assisted"
        if observed != ({"pre", "final"} if sequential else {"final"}):
            failures.append("fases incompletas ou incompatíveis por leitor, caso e período")
            break

    stats = {
        "rows": len(rows),
        "readers": len(readers),
        "cases": len(cases),
        "periods": sorted(periods),
        "arms": sorted(arms),
        "export_csv_sha256": actual_sha256,
    }
    return stats, failures


def homologate(
    *,
    design_path: Path,
    export_csv_path: Path,
    evidence_level: str,
    export_sha256: str | None = None,
    shadow_mode: bool = False,
    homologated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Executa verificações de homologação local G3 (REQ-202) e gera relatório assinável."""
    design = _load_design(design_path)
    failures: list[str] = []

    clean_level = evidence_level.strip().upper()
    if clean_level != "A":
        failures.append(f"nível de evidência insuficiente ({clean_level!r}); G3 exige nível A")
    if shadow_mode:
        failures.append("modo silencioso ativo; REQ-202 exige shadow_mode desligado")

    stats, csv_failures = _validate_export_csv(
        export_csv_path,
        assistance=str(design["assistance"]),
        expected_sha256=export_sha256,
    )
    failures.extend(csv_failures)

    timestamp = homologated_at_utc or datetime.now(UTC).replace(microsecond=0).isoformat()
    payload: dict[str, Any] = {
        "format": FORMAT,
        "homologated_at_utc": timestamp,
        "homologated": not failures,
        "condition_id": design["condition_id"],
        "model_id": design["model_id"],
        "evidence_level": clean_level,
        "assistance": design["assistance"],
        "washout_hours": design["washout_hours"],
        "seed": design["seed"],
        "git_sha": design["git_sha"],
        "manifest_sha256": design["manifest_sha256"],
        "weights_sha256": design["weights_sha256"],
        "shadow_mode": shadow_mode,
        "export_summary": stats,
        "failures": failures,
    }
    return {**payload, "homologation_digest": _canonical_digest(payload)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path, help="JSON com o desenho MRMC")
    parser.add_argument("--export-csv", required=True, type=Path, help="CSV exportado do estudo")
    parser.add_argument("--evidence-level", required=True, help="Nível de evidência do par (A)")
    parser.add_argument("--export-sha256", help="Hash esperado do header X-Content-SHA256")
    parser.add_argument(
        "--shadow-mode",
        action="store_true",
        help="Indica que o modo silencioso estava ativo (deve reprovar a homologação)",
    )
    parser.add_argument("--output", type=Path, help="Caminho opcional para salvar o JSON")
    args = parser.parse_args()

    try:
        result = homologate(
            design_path=args.design,
            export_csv_path=args.export_csv,
            evidence_level=args.evidence_level,
            export_sha256=args.export_sha256,
            shadow_mode=args.shadow_mode,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")

    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["homologated"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
