"""FUTURE-AI (Un4) Local Site Calibration & DECIDE-AI Override Tracker (Gate G4)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

VALID_USER_ACTIONS = frozenset({"accept", "rework", "reject"})


@dataclass(frozen=True)
class UserInteractionLog:
    action: str
    reader_seniority_years: int
    latency_seconds: float


@dataclass(frozen=True)
class HospitalCalibrationReport:
    site_id: str
    passed: bool
    local_ece: float
    accept_rate: float
    override_rate: float
    p95_latency_s: float
    violations: list[str]


def evaluate_local_site_readiness(
    site_id: str,
    local_ece: float,
    logs: Sequence[UserInteractionLog],
    max_ece: float = 0.03,
    max_p95_latency_s: float = 15.0,
    max_override_rate: float = 0.35,
) -> HospitalCalibrationReport:
    if len(logs) == 0:
        raise ValueError("logs must be non-empty for DECIDE-AI / Shadow Mode evaluation")

    violations: list[str] = []
    latencies: list[float] = []
    accept_count = 0
    override_count = 0

    for entry in logs:
        if entry.action not in VALID_USER_ACTIONS:
            raise ValueError(f"Unknown user action: '{entry.action}'")
        latencies.append(entry.latency_seconds)
        if entry.action == "accept":
            accept_count += 1
        else:
            override_count += 1

    total = float(len(logs))
    accept_rate = accept_count / total
    override_rate = override_count / total
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
    p95_latency = sorted_lat[p95_idx]

    if local_ece >= max_ece:
        violations.append(f"FUTURE_AI_UN4_CALIBRATION: local ECE {local_ece:.4f} >= {max_ece:.2f}")
    if p95_latency >= max_p95_latency_s:
        violations.append(f"SHADOW_LATENCY_SLA: p95 {p95_latency:.2f}s >= {max_p95_latency_s:.1f}s")
    if override_rate > max_override_rate:
        violations.append(
            f"DECIDE_AI_OVERRIDE_HIGH: override rate {override_rate:.2%} > {max_override_rate:.0%}"
        )

    return HospitalCalibrationReport(
        site_id=site_id,
        passed=(len(violations) == 0),
        local_ece=local_ece,
        accept_rate=accept_rate,
        override_rate=override_rate,
        p95_latency_s=p95_latency,
        violations=violations,
    )
