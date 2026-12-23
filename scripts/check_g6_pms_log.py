#!/usr/bin/env python3
"""Validador de registros de vigilância pós-mercado (G6 / REG-15 e REG-14).

Audita um arquivo JSON de registros pós-mercado (retorno estruturado do médico
no formato IHE AIRA, incidentes vinculados a execução auditada e ações
corretivas CAPA), verificando completude de esquema, rastreabilidade entre
incidentes e CAPA, ausência de identificadores diretos de paciente (PII) e
prontidão de portão anterior (G5). Software de pesquisa; não é dispositivo
médico.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

FORMAT = "radiologyai.g6-pms-log/v1"

ALLOWED_AIRA_DECISIONS = frozenset({"accept", "edit", "reject"})
ALLOWED_SEVERITIES = frozenset({"critical", "high", "moderate", "low"})
ALLOWED_INCIDENT_STATUSES = frozenset({"open", "triaged", "investigating", "mitigated", "closed"})
ALLOWED_CAPA_STATUSES = frozenset({"open", "in_progress", "verified", "closed"})

FORBIDDEN_PII_KEYS = frozenset(
    {
        "patient_name",
        "nome_paciente",
        "cpf",
        "rg",
        "cns",
        "prontuario",
        "medical_record_number",
        "mrn",
        "birth_date",
        "dob",
        "data_nascimento",
        "email",
        "phone",
        "telefone",
        "address",
        "endereco",
    }
)

SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")

REQUIRED_FEEDBACK_FIELDS = (
    "finding_id",
    "model_id",
    "model_version",
    "condition",
    "decision",
    "center_id",
)

REQUIRED_INCIDENT_FIELDS = (
    "incident_id",
    "date",
    "condition",
    "center_id",
    "git_sha",
    "weights_sha256",
    "audit_run_id",
    "harm_potential",
    "severity",
    "owner",
    "status",
)

REQUIRED_CAPA_FIELDS = (
    "capa_id",
    "incident_id",
    "containment",
    "root_cause",
    "action",
    "owner",
    "due_date",
    "status",
)


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _scan_pii_keys(obj: Any, path: str, violations: list[str]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            child_path = f"{path}.{key_str}" if path else key_str
            if key_str.strip().lower() in FORBIDDEN_PII_KEYS:
                violations.append(f"campo PII proibido detectado: {child_path}")
            _scan_pii_keys(value, child_path, violations)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_pii_keys(item, f"{path}[{idx}]", violations)


def _check_g5_gate(g5_dossier_path: Path | None) -> list[str]:
    if g5_dossier_path is None:
        return ["g5_dossier: artefato de prontidão G5 não fornecido"]
    if not g5_dossier_path.is_file():
        return [f"g5_dossier: arquivo não encontrado ({g5_dossier_path})"]
    try:
        data = json.loads(g5_dossier_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"g5_dossier: JSON inválido ({exc})"]
    if not isinstance(data, dict):
        return ["g5_dossier: raiz do JSON deve ser um objeto"]
    if data.get("format") != "radiologyai.g5-dossier/v1":
        return [
            "g5_dossier: formato inesperado "
            f"({data.get('format')!r}, esperado 'radiologyai.g5-dossier/v1')"
        ]
    digest = data.pop("dossier_digest", None)
    gates = data.get("gates")
    if (
        digest != _canonical_digest(data)
        or data.get("gate_blockers") != []
        or data.get("dossier_index_complete") is not True
        or data.get("missing_files") != []
        or data.get("empty_files") != []
        or not isinstance(data.get("sections"), dict)
        or not data["sections"]
        or data.get("research_only") is not True
        or data.get("clinical_release") is not False
        or not isinstance(gates, dict)
        or not all(
            isinstance(gates.get(k), dict)
            and gates[k].get("present") is True
            and gates[k].get("valid") is True
            and isinstance(gates[k].get("sha256"), str)
            and SHA256_RE.fullmatch(gates[k]["sha256"])
            for k in ("g2_freeze", "g3_homologation", "g4_shadow_check")
        )
    ):
        return ["g5_dossier: evidência incompleta ou digest divergente"]
    if data.get("submission_ready") is not True:
        return ["g5_dossier: dossiê G5 ainda não está pronto para submissão"]
    return []


def audit_g6_pms_log(
    pms_log_path: Path,
    g5_dossier_path: Path | None = None,
) -> dict[str, Any]:
    """Audita um registro JSON de vigilância pós-mercado (G6)."""
    schema_errors: list[str] = []
    traceability_errors: list[str] = []
    pii_violations: list[str] = []
    aira_summary = {"accept": 0, "edit": 0, "reject": 0}

    if not pms_log_path.is_file():
        schema_errors.append(f"arquivo de log PMS não encontrado: {pms_log_path}")
        raw_data: dict[str, Any] = {}
    else:
        try:
            loaded = json.loads(pms_log_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            schema_errors.append(f"JSON inválido em {pms_log_path}: {exc}")
            raw_data = {}
        else:
            if not isinstance(loaded, dict):
                schema_errors.append("raiz do log PMS deve ser um objeto JSON")
                raw_data = {}
            else:
                raw_data = loaded

    _scan_pii_keys(raw_data, "", pii_violations)

    feedback_list = raw_data.get("clinician_feedback", [])
    incidents_list = raw_data.get("incidents", [])
    capa_list = raw_data.get("capa_actions", [])

    if not isinstance(feedback_list, list):
        schema_errors.append("clinician_feedback deve ser uma lista")
        feedback_list = []
    if not isinstance(incidents_list, list):
        schema_errors.append("incidents deve ser uma lista")
        incidents_list = []
    if not isinstance(capa_list, list):
        schema_errors.append("capa_actions deve ser uma lista")
        capa_list = []

    for idx, entry in enumerate(feedback_list):
        prefix = f"clinician_feedback[{idx}]"
        if not isinstance(entry, dict):
            schema_errors.append(f"{prefix}: entrada deve ser um objeto")
            continue
        for field in REQUIRED_FEEDBACK_FIELDS:
            if not _is_non_empty_str(entry.get(field)):
                schema_errors.append(f"{prefix}: campo obrigatório ausente ({field})")
        decision = entry.get("decision")
        if decision not in ALLOWED_AIRA_DECISIONS:
            schema_errors.append(
                f"{prefix}: decision inválido ({decision!r}); "
                f"esperado um de {sorted(ALLOWED_AIRA_DECISIONS)}"
            )
        else:
            aira_summary[decision] += 1
            if decision in {"edit", "reject"} and not _is_non_empty_str(entry.get("reason")):
                schema_errors.append(f"{prefix}: reason obrigatório quando decision='{decision}'")

    incident_by_id: dict[str, dict[str, Any]] = {}
    harm_incident_ids: set[str] = set()
    open_incidents = 0

    for idx, inc in enumerate(incidents_list):
        prefix = f"incidents[{idx}]"
        if not isinstance(inc, dict):
            schema_errors.append(f"{prefix}: entrada deve ser um objeto")
            continue
        for field in REQUIRED_INCIDENT_FIELDS:
            if field == "harm_potential":
                if not isinstance(inc.get(field), bool):
                    schema_errors.append(f"{prefix}: harm_potential deve ser booleano")
            elif not _is_non_empty_str(inc.get(field)):
                schema_errors.append(f"{prefix}: campo obrigatório ausente ({field})")

        inc_id = inc.get("incident_id")
        if _is_non_empty_str(inc_id):
            if inc_id in incident_by_id:
                traceability_errors.append(f"{prefix}: incident_id duplicado ({inc_id})")
            else:
                incident_by_id[inc_id] = inc

        git_sha = inc.get("git_sha")
        if _is_non_empty_str(git_sha) and not GIT_SHA_RE.match(git_sha):
            schema_errors.append(f"{prefix}: git_sha inválido ({git_sha!r})")

        weights_sha = inc.get("weights_sha256")
        if _is_non_empty_str(weights_sha) and not SHA256_RE.match(weights_sha):
            schema_errors.append(
                f"{prefix}: weights_sha256 deve ser SHA-256 hexadecimal de 64 caracteres"
            )

        severity = inc.get("severity")
        if severity not in ALLOWED_SEVERITIES:
            schema_errors.append(
                f"{prefix}: severity inválido ({severity!r}); "
                f"esperado um de {sorted(ALLOWED_SEVERITIES)}"
            )

        status = inc.get("status")
        if status not in ALLOWED_INCIDENT_STATUSES:
            schema_errors.append(
                f"{prefix}: status inválido ({status!r}); "
                f"esperado um de {sorted(ALLOWED_INCIDENT_STATUSES)}"
            )
        elif status != "closed":
            open_incidents += 1

        if inc.get("harm_potential") is True and _is_non_empty_str(inc_id):
            harm_incident_ids.add(inc_id)

    capa_ids: set[str] = set()
    capas_by_incident: dict[str, list[dict[str, Any]]] = {}
    open_capas = 0

    for idx, capa in enumerate(capa_list):
        prefix = f"capa_actions[{idx}]"
        if not isinstance(capa, dict):
            schema_errors.append(f"{prefix}: entrada deve ser um objeto")
            continue
        for field in REQUIRED_CAPA_FIELDS:
            if not _is_non_empty_str(capa.get(field)):
                schema_errors.append(f"{prefix}: campo obrigatório ausente ({field})")

        capa_id = capa.get("capa_id")
        if _is_non_empty_str(capa_id):
            if capa_id in capa_ids:
                traceability_errors.append(f"{prefix}: capa_id duplicado ({capa_id})")
            capa_ids.add(capa_id)

        linked_inc = capa.get("incident_id")
        if _is_non_empty_str(linked_inc):
            if linked_inc not in incident_by_id:
                traceability_errors.append(
                    f"{prefix}: incidente vinculado inexistente ({linked_inc})"
                )
            else:
                capas_by_incident.setdefault(linked_inc, []).append(capa)

        status = capa.get("status")
        if status not in ALLOWED_CAPA_STATUSES:
            schema_errors.append(
                f"{prefix}: status inválido ({status!r}); "
                f"esperado um de {sorted(ALLOWED_CAPA_STATUSES)}"
            )
        else:
            if status != "closed":
                open_capas += 1
            else:
                if capa.get("effectiveness_verified") is not True:
                    traceability_errors.append(
                        f"{prefix}: CAPA encerrada exige effectiveness_verified=true"
                    )
                if not _is_non_empty_str(capa.get("closure_approved_by")):
                    traceability_errors.append(
                        f"{prefix}: CAPA encerrada exige closure_approved_by"
                    )

    for inc_id in sorted(harm_incident_ids):
        if inc_id not in capas_by_incident:
            traceability_errors.append(
                f"incidente com potencial de dano sem CAPA vinculada: {inc_id}"
            )

    for inc_id, inc in sorted(incident_by_id.items()):
        if inc.get("status") == "closed" and inc_id in capas_by_incident:
            unclosed = [
                c.get("capa_id", "?")
                for c in capas_by_incident[inc_id]
                if c.get("status") != "closed"
            ]
            if unclosed:
                traceability_errors.append(
                    f"incidente encerrado ({inc_id}) possui CAPA aberta: "
                    f"{', '.join(str(x) for x in unclosed)}"
                )

    gate_blockers = _check_g5_gate(g5_dossier_path)
    if any(
        inc.get("severity") == "critical" and inc.get("status") != "closed"
        for inc in incident_by_id.values()
    ):
        gate_blockers.append("G6: incidente crítico sem encerramento")
    if not (feedback_list or incidents_list or capa_list):
        gate_blockers.append("G6: registro vazio")
    log_valid = not (schema_errors or traceability_errors or pii_violations)
    pms_operation_ready = log_valid and not gate_blockers

    body: dict[str, Any] = {
        "format": FORMAT,
        "research_only": True,
        "clinical_release": False,
        "pms_log_path": str(pms_log_path),
        "counts": {
            "clinician_feedback": len(feedback_list),
            "incidents": len(incidents_list),
            "harm_potential_incidents": len(harm_incident_ids),
            "open_incidents": open_incidents,
            "capa_actions": len(capa_list),
            "open_capa_actions": open_capas,
        },
        "aira_decision_summary": aira_summary,
        "pii_violations": pii_violations,
        "schema_errors": schema_errors,
        "traceability_errors": traceability_errors,
        "gate_blockers": gate_blockers,
        "log_valid": log_valid,
        "pms_operation_ready": pms_operation_ready,
    }
    body["log_digest"] = _canonical_digest(body)
    return body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audita registros de vigilância pós-mercado (G6 / REG-15): "
            "retorno IHE AIRA, incidentes e CAPA."
        )
    )
    parser.add_argument(
        "--pms-log",
        type=Path,
        required=True,
        help="Caminho do arquivo JSON de registros pós-mercado.",
    )
    parser.add_argument(
        "--g5-dossier",
        type=Path,
        default=None,
        help="Artefato JSON opcional gerado por scripts/check_g5_dossier.py.",
    )
    parser.add_argument(
        "--require-valid",
        action="store_true",
        help="Retorna código de saída 3 se o log apresentar erros ou PII.",
    )
    parser.add_argument(
        "--require-pms-ready",
        action="store_true",
        help="Retorna código de saída 3 se pms_operation_ready for falso.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Arquivo opcional para salvar o relatório JSON auditado.",
    )
    args = parser.parse_args(argv)

    result = audit_g6_pms_log(
        pms_log_path=args.pms_log,
        g5_dossier_path=args.g5_dossier,
    )
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    if args.require_pms_ready and not result["pms_operation_ready"]:
        return 3
    if args.require_valid and not result["log_valid"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
