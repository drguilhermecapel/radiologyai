"""Group-Conditional (Mondrian) Conformal Prediction & Anti-Automation-Bias Triage.

Implements Roadmap Master v3.0 Sections 3.3 & 3.5:
- Expected Calibration Error (ECE) audit (target ECE < 0.03 after calibration).
- Group-conditional (Mondrian) conformal quantiles preventing minority/rare-class under-coverage.
- Three-regime cost-aware selective abstention (predict / prediction_set / abstain_defer).
- Confidence-stratified UI policy (Karunanayake et al., Radiology: AI Oct 2026).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class TriageDecision:
    regime: str
    predicted_label: int | None
    prediction_set: tuple[int, ...]
    confidence: float
    ui_action: str
    requires_blinded_audit: bool


def compute_ece(
    probs: npt.NDArray[Any],
    labels: npt.NDArray[Any],
    n_bins: int = 10,
) -> float:
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel()
    if not np.all((p >= 0) & (p <= 1)) or not np.all(np.isin(y, [0, 1])) or n_bins < 1:
        raise ValueError("Invalid probabilities, labels or bin count")
    if p.size == 0 or p.size != y.size:
        raise ValueError("probs and labels must be non-empty and equal length")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def confidence_stratified_ui_policy(
    regime: str,
    audit_rng_draw: float = 1.0,
    blinded_audit_rate: float = 0.05,
) -> tuple[str, bool]:
    if regime == "abstain_defer":
        return "withhold_until_initial_impression_and_defer", False
    if regime == "intermediate_set":
        return "show_calibrated_confidence_and_verification_checklist", False
    if regime == "high_confidence":
        trigger_audit = audit_rng_draw < blinded_audit_rate
        action = (
            "random_blinded_audit_withhold_overlay"
            if trigger_audit
            else "show_localized_overlay_and_calibrated_score"
        )
        return action, trigger_audit
    raise ValueError(f"Unknown triage regime: {regime}")


class MondrianConformalCalibrator:
    """Group-conditional (Mondrian) split conformal predictor for binary radiology tasks."""

    def __init__(self, alpha: float = 0.10, min_group_size: int = 20) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.min_group_size = min_group_size
        self.group_quantiles_: dict[str, float] = {}
        self.global_quantile_: float | None = None

    @staticmethod
    def _conformal_quantile(scores: npt.NDArray[np.float64], alpha: float) -> float:
        n = scores.size
        rank = int(np.ceil((n + 1) * (1 - alpha)))
        return 1.0 if rank > n else float(np.partition(scores, rank - 1)[rank - 1])

    def fit(
        self,
        probs: npt.NDArray[Any],
        labels: npt.NDArray[Any],
        groups: Iterable[str],
    ) -> MondrianConformalCalibrator:
        p = np.asarray(probs, dtype=np.float64).ravel()
        y = np.asarray(labels).ravel()
        g = np.asarray(list(groups), dtype=object).ravel()
        if not (p.size == y.size == g.size) or p.size == 0:
            raise ValueError("probs, labels, and groups must be non-empty and equal length")

        if not np.all((p >= 0) & (p <= 1)) or not np.all(np.isin(y, [0, 1])):
            raise ValueError("Invalid calibration data")
        true_class_prob = np.where(y == 1, p, 1.0 - p)
        scores = np.asarray(1.0 - true_class_prob, dtype=np.float64)
        self.global_quantile_ = self._conformal_quantile(scores, self.alpha)

        self.group_quantiles_ = {}
        for grp in np.unique(g):
            grp_scores = scores[g == grp]
            if grp_scores.size >= self.min_group_size:
                self.group_quantiles_[str(grp)] = self._conformal_quantile(grp_scores, self.alpha)
        return self

    def predict_triage(
        self,
        prob_pos: float,
        group: str,
        abstain_threshold: float = 0.90,
        audit_rng_draw: float = 1.0,
    ) -> TriageDecision:
        if self.global_quantile_ is None:
            raise RuntimeError("Calibrator must be fitted before calling predict_triage")

        if not 0 <= prob_pos <= 1:
            raise ValueError("Invalid probability")
        p1 = prob_pos
        p0 = 1.0 - p1
        q_hat = self.group_quantiles_.get(str(group), self.global_quantile_)

        pred_set: list[int] = []
        if (1.0 - p0) <= q_hat:
            pred_set.append(0)
        if (1.0 - p1) <= q_hat:
            pred_set.append(1)

        conf = max(p1, p0)
        min_nonconf = 1.0 - conf

        unseen = group not in self.group_quantiles_
        if unseen or len(pred_set) == 0 or min_nonconf >= abstain_threshold:
            regime = "abstain_defer"
            pred_label: int | None = None
        elif len(pred_set) == 1:
            regime = "high_confidence"
            pred_label = pred_set[0]
        else:
            regime = "intermediate_set"
            pred_label = 1 if p1 >= 0.5 else 0

        ui_action, blinded = confidence_stratified_ui_policy(
            regime=regime,
            audit_rng_draw=audit_rng_draw,
        )
        return TriageDecision(
            regime=regime,
            predicted_label=pred_label,
            prediction_set=tuple(pred_set),
            confidence=conf,
            ui_action=ui_action,
            requires_blinded_audit=blinded,
        )
