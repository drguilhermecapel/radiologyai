"""Gate G5 Global Regulatory Dossier Validator (ANVISA/MDSAP + FDA PCCP + EU MDR/AI Act)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class G5RegulatoryDossier:
    """Modular wave regulatory submission readiness record."""

    wave_id: str
    clean_room_weights_verified: bool
    anvisa_rdc_657_751_complete: bool
    iec_81001_5_1_cybersecurity_passed: bool
    mdsap_audit_planned_or_active: bool
    fda_pccp_included: bool
    eu_mdr_ai_act_single_qms_ready: bool
    cfm_2454_traceability_stamp_ready: bool
    formal_clearance_granted: bool = False


@dataclass(frozen=True)
class G5DossierAuditResult:
    """Gate G5 dossier readiness and release-lock verdict."""

    submission_ready: bool
    clinical_release_permitted: bool
    reasons: tuple[str, ...]


def check_g5_dossier(dossier: G5RegulatoryDossier) -> G5DossierAuditResult:
    """Validate Gate G5 dossier completeness; keep clinical release locked until clearance."""
    reasons: list[str] = []
    if not dossier.clean_room_weights_verified:
        reasons.append("Clean-room commercial weights audit must pass before Gate G5.")
    if not dossier.anvisa_rdc_657_751_complete:
        reasons.append("ANVISA RDC 657/2022 & 751/2022 technical file incomplete.")
    if not dossier.iec_81001_5_1_cybersecurity_passed:
        reasons.append("IEC 81001-5-1 / RDC 848/2024 cybersecurity verification required.")
    if not dossier.mdsap_audit_planned_or_active:
        reasons.append("MDSAP single-audit pathway (RDC 850/2024) not configured.")
    if not dossier.fda_pccp_included:
        reasons.append("FDA PCCP (21 CFR 892.2055) must be included in first submission.")
    if not dossier.eu_mdr_ai_act_single_qms_ready:
        reasons.append("Unified ISO 13485 + EU MDR + AI Act QMS (MDCG 2025-6) incomplete.")
    if not dossier.cfm_2454_traceability_stamp_ready:
        reasons.append("CFM 2.454/2026 PEP/RIS traceability stamp must be validated.")

    submission_ready = len(reasons) == 0
    clinical_release_permitted = False  # Self-attestation cannot authorize use.
    return G5DossierAuditResult(
        submission_ready=submission_ready,
        clinical_release_permitted=clinical_release_permitted,
        reasons=tuple(reasons),
    )
