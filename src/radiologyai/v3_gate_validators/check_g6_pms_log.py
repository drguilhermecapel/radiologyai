"""Gate G6 Post-Market Surveillance Validator (Mayo FAST + Label-Free BBSD/MMD + NOTIVISA)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from radiologyai.v3_foundations.drift_spc_monitor import _rbf_kernel, compute_bbsd_mmd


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


@dataclass(frozen=True)
class WindowAudit:
    """Aggregate only. One row per independent study, same class order in both windows."""

    reference_count: int
    current_count: int
    mmd_squared: float | None
    p_value: float | None
    permutations: int
    seed: int
    escalation_required: bool
    reasons: tuple[str, ...]


def audit_window(
    reference: npt.NDArray[Any],
    current: npt.NDArray[Any],
    *,
    permutations: int = 999,
    seed: int = 0,
    alpha: float = 0.01,
) -> WindowAudit:
    """Monte Carlo permutation test of the biased RBF MMD, gamma fixed before analysis.

    Rows must be exchangeable under the null. Do not mix repeated observations
    from one patient or use overlapping windows as independent tests.
    """
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(current, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not x.shape[1]:
        raise ValueError("Expected matrices with matching class dimensions")
    n, m = len(x), len(y)
    if not 0 < alpha < 1 or not 1 <= permutations <= 9999 or 1 / (permutations + 1) >= alpha:
        raise ValueError("Invalid or insufficient permutation budget for strict threshold")
    if n + m > 2048:
        raise ValueError("Use a prespecified independent sample of at most 2048 total studies")
    if min(n, m) < 2:
        reason = "No studies routed" if not m else "Insufficient independent studies"
        return WindowAudit(n, m, None, None, 0, seed, True, (reason,))

    observed = compute_bbsd_mmd(x, y)
    pooled = np.concatenate((x, y))
    kernel = _rbf_kernel(pooled, pooled, 1.0)
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, permutations, 32):
        weights = np.full((min(32, permutations - start), n + m), -1.0 / m)
        for row in weights:
            row[rng.choice(n + m, size=n, replace=False)] = 1.0 / n
        simulated = np.sum((weights @ kernel) * weights, axis=1)
        hits += int(np.count_nonzero(simulated >= observed - 1e-12))
    p = (hits + 1) / (permutations + 1)
    alert = p < alpha
    reasons = ("Distribution shift requires review",) if alert else ()
    return WindowAudit(n, m, observed, p, permutations, seed, alert, reasons)


def audit_monitored_pms(
    record: G6PmsLogRecord,
    reference: npt.NDArray[Any],
    current: npt.NDArray[Any],
    *,
    seed: int = 0,
) -> tuple[WindowAudit, G6PmsAuditResult]:
    """Use computed evidence in place of the caller's declared p-value."""
    window = audit_window(reference, current, seed=seed)
    if window.p_value is None:
        return window, G6PmsAuditResult(False, True, window.reasons)
    measured = replace(record, label_free_bbsd_mmd_p_value=window.p_value)
    return window, check_g6_pms_log(measured)
