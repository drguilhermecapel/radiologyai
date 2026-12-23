"""Clean-Room Anatomy-Aware Longitudinal Prior Comparison (Section 3.4)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LesionMeasurement:
    anatomy_region: str
    volume_mm3: float
    days_since_baseline: int


@dataclass(frozen=True)
class LongitudinalChangeReport:
    anatomy_region: str
    classification: str  # "progression", "stable", "regression", "new_finding"
    percent_change: float | None
    interval_days: int


def compare_longitudinal_measurements(
    prior: LesionMeasurement | None,
    current: LesionMeasurement,
    change_threshold_pct: float = 20.0,
) -> LongitudinalChangeReport:
    """Compare prior and current volumetric measurements for progression vs chronic stability."""
    if prior is None:
        return LongitudinalChangeReport(
            anatomy_region=current.anatomy_region,
            classification="new_finding",
            percent_change=None,
            interval_days=current.days_since_baseline,
        )

    if prior.anatomy_region.strip().lower() != current.anatomy_region.strip().lower():
        raise ValueError("Anatomy region mismatch between prior and current measurements")
    if current.days_since_baseline < prior.days_since_baseline:
        raise ValueError("Current exam timestamp precedes prior exam")

    interval = current.days_since_baseline - prior.days_since_baseline
    base_vol = max(prior.volume_mm3, 1e-6)
    pct_change = ((current.volume_mm3 - prior.volume_mm3) / base_vol) * 100.0

    if pct_change >= change_threshold_pct:
        cls = "progression"
    elif pct_change <= -change_threshold_pct:
        cls = "regression"
    else:
        cls = "stable"

    return LongitudinalChangeReport(
        anatomy_region=current.anatomy_region,
        classification=cls,
        percent_change=pct_change,
        interval_days=interval,
    )
