"""SHORTKIT-ML Spurious Shortcut Audit & Ultrasound Burned-in Masking (Section 3.4).

Implements:
- Subgroup/confounder shortcut risk audit (detecting scanner vendor bias, chest drain,
  or laterality-marker confounding via worst-group gap and confounder correlation).
- Deterministic border/sector masking for Ultrasound burned-in text & calipers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ShortcutAuditReport:
    passed: bool
    confounder_correlation: float
    worst_subgroup_gap: float
    alerts: list[str]


def audit_spurious_shortcut_risk(
    scores: np.ndarray,
    labels: np.ndarray,
    confounder_flags: np.ndarray,
    max_abs_corr: float = 0.25,
    max_subgroup_gap: float = 0.10,
) -> ShortcutAuditReport:
    """Audit whether model scores correlate spuriously with a non-clinical confounder."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    c = np.asarray(confounder_flags, dtype=np.int64).ravel()
    if not (s.size == y.size == c.size) or s.size < 4:
        raise ValueError("scores, labels, and confounder_flags must match and have size >= 4")

    # Correlation between residual error/score and confounder among negative or positive cases
    std_s = float(np.std(s))
    std_c = float(np.std(c))
    corr = 0.0 if std_s < 1e-12 or std_c < 1e-12 else float(np.corrcoef(s, c)[0, 1])

    preds = (s >= 0.5).astype(np.int64)
    accs: list[float] = []
    for flag in (0, 1):
        mask = c == flag
        if np.any(mask):
            accs.append(float(np.mean(preds[mask] == y[mask])))
    gap = (max(accs) - min(accs)) if len(accs) == 2 else 0.0

    alerts: list[str] = []
    if abs(corr) > max_abs_corr:
        alerts.append(
            f"SHORTCUT_CORRELATION: |r|={abs(corr):.3f} > {max_abs_corr:.2f} with confounder"
        )
    if gap > max_subgroup_gap:
        alerts.append(
            f"SHORTCUT_SUBGROUP_GAP: gap {gap:.3f} > {max_subgroup_gap:.2f} across confounder"
        )

    return ShortcutAuditReport(
        passed=(len(alerts) == 0),
        confounder_correlation=corr,
        worst_subgroup_gap=gap,
        alerts=alerts,
    )


def mask_ultrasound_burned_in_borders(
    image: np.ndarray,
    top_frac: float = 0.12,
    bottom_frac: float = 0.08,
    side_frac: float = 0.05,
) -> np.ndarray:
    """Zero-mask peripheral ultrasound borders containing burned-in vendor text/PHI/calipers."""
    arr = np.array(image, copy=True)
    if arr.ndim < 2:
        raise ValueError("image must be at least 2D (H, W) or (H, W, C)")
    h, w = arr.shape[0], arr.shape[1]
    top = int(round(h * top_frac))
    bottom = int(round(h * bottom_frac))
    side = int(round(w * side_frac))

    if top > 0:
        arr[:top, ...] = 0
    if bottom > 0:
        arr[h - bottom :, ...] = 0
    if side > 0:
        arr[:, :side, ...] = 0
        arr[:, w - side :, ...] = 0
    return arr
