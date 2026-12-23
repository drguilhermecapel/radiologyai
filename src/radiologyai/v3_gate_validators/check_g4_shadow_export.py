"""Gate G4 Shadow Mode Export Validator (DECIDE-AI + FUTURE-AI Un4 + LGPD Art. 13)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class G4ShadowExportRecord:
    """Operational telemetry snapshot for prospective Shadow Mode validation."""

    shadow_mode_enabled: bool
    clinical_care_impact_events: int
    decide_ai_items_completed: int
    local_hospital_recalibrated: bool
    ece_after_recalibration: float
    p95_latency_seconds: float
    phi_leaks_detected: int
    research_only: bool = True


@dataclass(frozen=True)
class G4ShadowAuditResult:
    """Gate G4 Shadow Mode homologation result."""

    passed: bool
    reasons: tuple[str, ...]


def check_g4_shadow_export(record: G4ShadowExportRecord) -> G4ShadowAuditResult:
    """Audit Gate G4 prospective shadow mode compliance before regulatory submission."""
    reasons: list[str] = []
    if not record.research_only:
        reasons.append("Invariant violation: research_only must remain True in Gate G4.")
    if not record.shadow_mode_enabled:
        reasons.append("MEDAI_SHADOW_MODE must be strictly enabled.")
    if record.clinical_care_impact_events != 0:
        reasons.append("Shadow mode must have 0 clinical care impact events.")
    if record.decide_ai_items_completed < 27:
        reasons.append("DECIDE-AI requires 27/27 reporting items completed.")
    if not record.local_hospital_recalibrated:
        reasons.append("FUTURE-AI Un4 requires local hospital recalibration.")
    if not 0 <= record.ece_after_recalibration < 0.03:
        reasons.append(f"ECE must be < 0.03; observed {record.ece_after_recalibration:.4f}.")
    if not 0 < record.p95_latency_seconds < 15.0:
        reasons.append(f"SLA violated: p95 latency {record.p95_latency_seconds}s >= 15s.")
    if record.phi_leaks_detected != 0:
        reasons.append("Zero PHI violation in shadow export logs.")

    return G4ShadowAuditResult(passed=len(reasons) == 0, reasons=tuple(reasons))
