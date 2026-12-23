"""Label-Free Post-Market Drift & Mayo FAST SPC Monitor (Gates G4 & G6).

Implements Roadmap Master v3.0 Section 4:
- BBSD + MMD (Black Box Shift Detection on softmax probability vectors) for label-free drift.
- Weekly SPC acquisition checks (unseen scanner models, SeriesDescription renames,
  photon-counting CT matrix > 512x512 or slice_thickness < 0.5 mm).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class DriftReport:
    mmd_squared: float
    entropy_delta: float
    drift_alert: bool
    acquisition_alerts: list[str]


def _rbf_kernel(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    gamma: float,
) -> npt.NDArray[np.float64]:
    x_sq = np.sum(x * x, axis=1, keepdims=True)
    y_sq = np.sum(y * y, axis=1, keepdims=True).T
    dists = np.maximum(0.0, x_sq + y_sq - 2.0 * np.dot(x, y.T))
    return np.asarray(np.exp(-gamma * dists), dtype=np.float64)


def compute_bbsd_mmd(
    baseline_probs: npt.NDArray[Any],
    current_probs: npt.NDArray[Any],
    gamma: float = 1.0,
) -> float:
    x = np.atleast_2d(np.asarray(baseline_probs, dtype=np.float64))
    y = np.atleast_2d(np.asarray(current_probs, dtype=np.float64))
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Invalid gamma")
    for batch in (x, y):
        if batch.ndim != 2 or not batch.size or not np.all((batch >= 0) & (batch <= 1)):
            raise ValueError("Expected finite probability matrix")
        if batch.shape[1] > 1 and not np.allclose(batch.sum(axis=1), 1):
            raise ValueError("Expected normalized probabilities")
    if x.shape[1] != y.shape[1]:
        raise ValueError("baseline_probs and current_probs must have matching class dimensions")

    k_xx = _rbf_kernel(x, x, gamma)
    k_yy = _rbf_kernel(y, y, gamma)
    k_xy = _rbf_kernel(x, y, gamma)
    mmd2 = float(np.mean(k_xx) + np.mean(k_yy) - 2.0 * np.mean(k_xy))
    return max(0.0, mmd2)


def _mean_entropy(probs: npt.NDArray[Any]) -> float:
    p = np.clip(np.atleast_2d(np.asarray(probs, dtype=np.float64)), 1e-9, 1.0)
    if p.shape[1] == 1:
        p = np.hstack([1.0 - p, p])
    ent = -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1)
    return float(np.mean(ent))


def evaluate_acquisition_spc(
    baseline_probs: npt.NDArray[Any],
    current_probs: npt.NDArray[Any],
    known_scanners: set[str],
    known_series_descriptions: set[str],
    observed_studies: Sequence[dict[str, Any]],
    mmd_threshold: float = 0.05,
    max_matrix_dim: int = 512,
    min_slice_thickness_mm: float = 0.5,
) -> DriftReport:
    mmd2 = compute_bbsd_mmd(baseline_probs, current_probs)
    ent_delta = _mean_entropy(current_probs) - _mean_entropy(baseline_probs)
    alerts: list[str] = []

    if len(observed_studies) == 0:
        alerts.append(
            "CRITICAL: Zero studies routed in window (check PACS SeriesDescription rules)"
        )

    for study in observed_studies:
        scanner = str(study.get("ManufacturerModelName", "")).strip()
        series_desc = str(study.get("SeriesDescription", "")).strip()
        rows = int(study.get("Rows", 512))
        cols = int(study.get("Columns", 512))
        slice_mm = float(study.get("SliceThickness", 1.0))

        if scanner and scanner not in known_scanners:
            alerts.append(f"SPC_NEW_SCANNER: Unseen scanner model '{scanner}'")
        if series_desc and series_desc not in known_series_descriptions:
            alerts.append(f"SPC_NEW_SERIES: Unseen SeriesDescription '{series_desc}'")
        if rows > max_matrix_dim or cols > max_matrix_dim:
            alerts.append(
                f"SPC_HIGH_MATRIX: Matrix {rows}x{cols} exceeds "
                f"{max_matrix_dim}x{max_matrix_dim} "
                "(e.g., photon-counting CT exclusion/retraining required)"
            )
        if slice_mm < min_slice_thickness_mm:
            alerts.append(
                f"SPC_THIN_SLICE: SliceThickness {slice_mm}mm < {min_slice_thickness_mm}mm"
            )

    drift_alert = (mmd2 >= mmd_threshold) or (len(alerts) > 0)
    return DriftReport(
        mmd_squared=mmd2,
        entropy_delta=ent_delta,
        drift_alert=drift_alert,
        acquisition_alerts=sorted(set(alerts)),
    )
