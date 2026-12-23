"""Gate G6 Post-Market Surveillance Validator (Mayo FAST + Label-Free BBSD/MMD + NOTIVISA)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class G6PmsLogRecord:
    """Multi-scale post-market surveillance log summary."""

    daily_technical_alerts_active: bool
    weekly_spc_ks_js_active: bool
    label_free_bbsd_mmd_p_value: float
    annual_blind_audit_completed: bool
    capa_notivisa_channel_ready: bool
    unaddressed_critical_incidents: int


@dataclass(frozen=True)
class G6PmsAuditResult:
    """Gate G6 PMS compliance and drift escalation decision."""

    compliant: bool
    drift_escalation_required: bool
    reasons: tuple[str, ...]


def check_g6_pms_log(record: G6PmsLogRecord, alpha: float = 0.01) -> G6PmsAuditResult:
    """Audit continuous PMS cadence and trigger drift escalation on BBSD/MMD shift."""
    reasons: list[str] = []
    if not 0 <= record.label_free_bbsd_mmd_p_value <= 1 or not 0 < alpha < 1:
        raise ValueError("Invalid drift significance inputs")
    if not record.daily_technical_alerts_active:
        reasons.append("Daily technical/latency/volume alerting is inactive.")
    if not record.weekly_spc_ks_js_active:
        reasons.append("Weekly SPC (KS/Chi-square/JS) monitoring is inactive.")
    if not record.annual_blind_audit_completed:
        reasons.append("Annual human-corrected blind audit is overdue.")
    if not record.capa_notivisa_channel_ready:
        reasons.append("CAPA / NOTIVISA / PMCF reporting workflow is not active.")
    if record.unaddressed_critical_incidents != 0:
        reasons.append(
            f"{record.unaddressed_critical_incidents} critical incident(s) require CAPA closure."
        )

    drift_escalation = record.label_free_bbsd_mmd_p_value < alpha
    return G6PmsAuditResult(
        compliant=len(reasons) == 0,
        drift_escalation_required=drift_escalation,
        reasons=tuple(reasons),
    )
