"""IHE RAD AIR Rev 1.3 (DICOM SR TID 1500) & CFM 2.454/2026 Audit Emitter (Gate G7).

Enforces:
- IHE RAD AI Results (AIR Rev 1.3): CompletionFlag='COMPLETE', VerificationFlag='UNVERIFIED'.
- RadiologyAI research_only safety lock until formal wave-level regulatory clearance.
- Zero PHI check on emitted payloads (LGPD / DICOM PS3.15).
- Resolucao CFM n. 2.454/2026 mandatory medical-record AI-support traceability stamp.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

FORBIDDEN_PHI_KEYS = frozenset(
    {
        "patient_name",
        "PatientName",
        "cpf",
        "CPF",
        "birth_date",
        "PatientBirthDate",
        "phone",
        "email",
        "address",
    }
)


def validate_zero_phi_and_invariants(payload: dict[str, Any]) -> None:
    def _scan_keys(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                normalized = str(k).replace("_", "").casefold()
                forbidden = {key.replace("_", "").casefold() for key in FORBIDDEN_PHI_KEYS}
                if normalized in forbidden | {"patientid", "accessionnumber", "patientaddress"}:
                    raise ValueError(f"Zero PHI violation: forbidden key '{k}' detected")
                _scan_keys(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _scan_keys(item)

    _scan_keys(payload)

    lock = payload.get("safety_lock", {})
    if lock.get("research_only") is not True:
        raise ValueError("research_only lock required")
    if lock.get("regulatory_clearance_id") != "NONE_RESEARCH_ONLY":
        raise ValueError("Unexpected clearance claim")
    sr = payload.get("dicom_sr_tid1500", {})
    if sr.get("CompletionFlag") != "COMPLETE":
        raise ValueError("IHE AIR violation: CompletionFlag must be 'COMPLETE'")
    if sr.get("VerificationFlag") != "UNVERIFIED":
        raise ValueError("IHE AIR violation: VerificationFlag must be 'UNVERIFIED'")
    trace = payload.get("cfm_2454_2026_traceability", {})
    if trace.get("requires_physician_review_and_signature") is not True:
        raise ValueError("CFM 2.454/2026 violation: missing medical-record traceability block")


def build_ihe_air_tid1500_payload(
    study_instance_uid: str,
    accession_number_hash: str,
    model_name: str,
    model_version: str,
    findings: Sequence[dict[str, Any]],
    research_only: bool = True,
    regulatory_clearance_id: str = "NONE_RESEARCH_ONLY",
) -> dict[str, Any]:
    if research_only is not True or regulatory_clearance_id != "NONE_RESEARCH_ONLY":
        raise ValueError("research_only is mandatory for this prototype")

    now_iso = datetime.now(UTC).isoformat()
    payload: dict[str, Any] = {
        "schema": "radiologyai.ihe_air_tid1500.v3",
        "generated_at_utc": now_iso,
        "safety_lock": {
            "research_only": research_only,
            "regulatory_clearance_id": regulatory_clearance_id,
            "clinical_disclaimer": "RESEARCH ONLY - NOT A MEDICAL DEVICE",
        },
        "dicom_sr_tid1500": {
            "TemplateIdentifier": "TID 1500",
            "StudyInstanceUID": study_instance_uid,
            "AccessionNumberHash": accession_number_hash,
            "CompletionFlag": "COMPLETE",
            "VerificationFlag": "UNVERIFIED",
            "AlgorithmName": model_name,
            "AlgorithmVersion": model_version,
            "Findings": list(findings),
        },
        "cfm_2454_2026_traceability": {
            "resolution": "Resolucao CFM n. 2.454/2026",
            "ai_assisted_flag": True,
            "requires_physician_review_and_signature": True,
            "system_identifier": f"{model_name}@{model_version}",
            "audit_timestamp_utc": now_iso,
        },
    }
    validate_zero_phi_and_invariants(payload)
    return payload
