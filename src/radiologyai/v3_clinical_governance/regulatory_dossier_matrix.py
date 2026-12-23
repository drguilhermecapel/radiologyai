"""Global SaMD Regulatory Readiness Matrix (Gate G5: ANVISA/CFM, FDA PCCP, EU MDR/AI Act)."""

from __future__ import annotations

from dataclasses import dataclass

EU_AI_ACT_MDR_SAMD_DEADLINE = "2028-08-02"


@dataclass(frozen=True)
class RegulatorySubmissionState:
    wave_name: str
    clean_room_sbom_passed: bool
    iso_13485_or_mdsap_active: bool
    iec_81001_5_1_cybersecurity_passed: bool
    cfm_2454_2026_traceability_enabled: bool
    fda_pccp_included: bool
    eu_integrated_qms_mdcg_2025_6: bool


@dataclass(frozen=True)
class RegulatoryReadinessReport:
    wave_name: str
    anvisa_ready: bool
    fda_ready: bool
    eu_ready: bool
    eu_ai_act_deadline: str
    gaps: list[str]


def evaluate_global_samd_readiness(
    state: RegulatorySubmissionState,
) -> RegulatoryReadinessReport:
    gaps: list[str] = []

    if not state.clean_room_sbom_passed:
        gaps.append("GLOBAL_BLOCKER: Clean-Room SBOM license audit has not passed")
    if not state.iso_13485_or_mdsap_active:
        gaps.append("QMS_BLOCKER: ISO 13485 / MDSAP (RDC 850/2024 4-yr audit) required")
    if not state.iec_81001_5_1_cybersecurity_passed:
        gaps.append("CYBER_BLOCKER: IEC 81001-5-1 cybersecurity (ANVISA RDC 848/2024) required")
    if not state.cfm_2454_2026_traceability_enabled:
        gaps.append("BRAZIL_CFM_GAP: Resolucao CFM n. 2.454/2026 medical-record stamp required")
    if not state.fda_pccp_included:
        gaps.append("FDA_PCCP_GAP: Include FDA PCCP in initial 510(k) to avoid repeated filings")
    if not state.eu_integrated_qms_mdcg_2025_6:
        gaps.append("EU_MDCG_GAP: Single integrated QMS (MDCG 2025-6) required before 2028-08-02")

    base_ok = (
        state.clean_room_sbom_passed
        and state.iso_13485_or_mdsap_active
        and state.iec_81001_5_1_cybersecurity_passed
    )
    return RegulatoryReadinessReport(
        wave_name=state.wave_name,
        anvisa_ready=base_ok and state.cfm_2454_2026_traceability_enabled,
        fda_ready=base_ok and state.fda_pccp_included,
        eu_ready=base_ok and state.eu_integrated_qms_mdcg_2025_6,
        eu_ai_act_deadline=EU_AI_ACT_MDR_SAMD_DEADLINE,
        gaps=gaps,
    )
