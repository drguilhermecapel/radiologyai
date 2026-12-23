"""Gate G3 MRMC Homologation & Confidence-Stratified Triage Anti-Bias Validator."""

from __future__ import annotations

from dataclasses import dataclass

VALID_DESIGNS = frozenset({"fully_crossed", "split_plot_2_block", "split_plot_2block"})


@dataclass(frozen=True)
class G3MrmcStudyRecord:
    """Aggregated reader study specification and observed anti-automation-bias metrics."""

    design: str
    reader_count: int
    washout_weeks: float
    delta_auroc_ci_low: float
    low_conf_anchor_blocked: bool
    mid_conf_checklist_enabled: bool
    high_conf_blind_audit_rate: float
    research_only: bool = True


@dataclass(frozen=True)
class G3MrmcAuditResult:
    """Gate G3 MRMC homologation decision."""

    homologated: bool
    reasons: tuple[str, ...]


def homologate_mrmc_g3(record: G3MrmcStudyRecord) -> G3MrmcAuditResult:
    """Verify Gate G3 MRMC design (Obuchowski/FDA iMRMC) and anti-automation-bias UI safeguards."""
    reasons: list[str] = []
    if not record.research_only:
        reasons.append("Invariant violation: research_only must remain True in Gate G3.")
    if record.design not in VALID_DESIGNS:
        reasons.append(f"Unsupported MRMC design: {record.design}.")
    if record.reader_count < 4:
        reasons.append(f"MRMC requires >= 4 readers; found {record.reader_count}.")
    if not 4 <= record.washout_weeks < float("inf"):
        reasons.append(f"Concurrent MRMC washout must be >= 4.0 weeks; got {record.washout_weeks}.")
    if not 0 < record.delta_auroc_ci_low <= 1:
        reasons.append("Lower 95% CI of reader-aided delta AUROC must be > 0.0.")
    if not record.low_conf_anchor_blocked:
        reasons.append("Low-confidence anchor blocking must be enabled (anti-automation bias).")
    if not record.mid_conf_checklist_enabled:
        reasons.append("Intermediate-confidence verification checklist must be enabled.")
    if not (0.05 <= record.high_conf_blind_audit_rate <= 0.50):
        reasons.append("High-confidence random blind audit rate must be within [0.05, 0.50].")

    return G3MrmcAuditResult(homologated=len(reasons) == 0, reasons=tuple(reasons))
