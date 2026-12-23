"""CLAIM 2024 Update & TRIPOD+AI (2024) Automated Compliance Gate (Gate G2/G5)."""

from __future__ import annotations

from dataclasses import dataclass

REQUIRED_CLAIM_ITEM13_FIELDS = frozenset(
    {
        "manufacturer",
        "modality",
        "acquisition_protocol",
        "resolution_or_slice_spec",
    }
)

REQUIRED_TRIPOD_FAIRNESS_SUBGROUPS = frozenset({"age", "sex", "site_or_scanner"})


@dataclass(frozen=True)
class StudyDatasetManifest:
    study_name: str
    train_patient_ids: set[str]
    tune_patient_ids: set[str]
    external_test_patient_ids: set[str]
    item13_acquisition_fields: set[str]
    reported_subgroups: set[str]
    has_calibration_curve: bool
    has_decision_curve_analysis: bool
    protocol_preregistered: bool


@dataclass(frozen=True)
class ClaimTripodAuditResult:
    passed: bool
    patient_leakage_count: int
    violations: list[str]


def audit_claim2024_tripod_ai(manifest: StudyDatasetManifest) -> ClaimTripodAuditResult:
    violations: list[str] = []

    leak_train_tune = manifest.train_patient_ids.intersection(manifest.tune_patient_ids)
    leak_train_ext = manifest.train_patient_ids.intersection(manifest.external_test_patient_ids)
    leak_tune_ext = manifest.tune_patient_ids.intersection(manifest.external_test_patient_ids)
    total_leak = len(leak_train_tune) + len(leak_train_ext) + len(leak_tune_ext)
    if total_leak > 0:
        violations.append(
            f"CLAIM_ITEM19_LEAKAGE: {total_leak} patient ID overlap(s) across data partitions"
        )

    missing_item13 = sorted(REQUIRED_CLAIM_ITEM13_FIELDS - manifest.item13_acquisition_fields)
    if missing_item13:
        violations.append(f"CLAIM_ITEM13_MISSING: missing acquisition metadata {missing_item13}")

    missing_subgroups = sorted(REQUIRED_TRIPOD_FAIRNESS_SUBGROUPS - manifest.reported_subgroups)
    if missing_subgroups:
        violations.append(
            f"TRIPOD_AI_FAIRNESS_MISSING: missing subgroup reporting {missing_subgroups}"
        )

    if not manifest.has_calibration_curve:
        violations.append("TRIPOD_AI_CALIBRATION: smoothed calibration plot/slope is mandatory")
    if not manifest.has_decision_curve_analysis:
        violations.append("TRIPOD_AI_UTILITY: Decision Curve Analysis (DCA) is mandatory")
    if not manifest.protocol_preregistered:
        violations.append("TRIPOD_AI_OPEN_SCIENCE: study protocol must be preregistered")

    return ClaimTripodAuditResult(
        passed=(len(violations) == 0),
        patient_leakage_count=total_leak,
        violations=violations,
    )
