"""Gate G2 Cohort Validator & SHA-256 Manifest Freezer (CLAIM 2024 + TRIPOD+AI + Zero PHI)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

REQUIRED_EQUITY_STRATA = frozenset(
    {"age_group", "sex", "race_ethnicity", "scanner_vendor", "site_id"}
)


@dataclass(frozen=True)
class G2CohortRecord:
    """Single de-identified study record for Gate G2 external Brazilian cohort audit."""

    study_uid_hash: str
    patient_id_hash: str
    site_id: str
    modality: str
    split: str
    dicom_ps315_clean: bool
    phi_tokens_detected: int
    equity_strata: tuple[str, ...]
    research_only: bool = True


@dataclass(frozen=True)
class G2CohortAuditResult:
    """Structured audit verdict for Gate G2 cohort readiness."""

    passed: bool
    site_count: int
    patient_leakage_ids: tuple[str, ...]
    phi_violations: int
    missing_equity_strata: tuple[str, ...]
    reasons: tuple[str, ...]


def audit_g2_cohort(
    records: list[G2CohortRecord],
    min_sites: int = 2,
) -> G2CohortAuditResult:
    """Validate Gate G2 multicenter cohort anti-leakage, Zero PHI, and TRIPOD+AI equity strata."""
    reasons: list[str] = []
    if not records:
        return G2CohortAuditResult(
            passed=False,
            site_count=0,
            patient_leakage_ids=(),
            phi_violations=0,
            missing_equity_strata=tuple(sorted(REQUIRED_EQUITY_STRATA)),
            reasons=("Cohort is empty.",),
        )

    if min_sites < 2:
        raise ValueError("Two external sites required")
    sites = {
        r.site_id.strip().casefold()
        for r in records
        if r.site_id.strip() and r.split == "external_test"
    }
    if len({r.study_uid_hash.strip() for r in records}) != len(records):
        reasons.append("Duplicate study")
    if len(sites) < min_sites:
        reasons.append(f"Need >= {min_sites} distinct Brazilian sites; found {len(sites)}.")

    patient_splits: dict[str, set[str]] = {}
    phi_violations = 0
    observed_strata = set(REQUIRED_EQUITY_STRATA)
    for rec in records:
        fields = (rec.study_uid_hash, rec.patient_id_hash, rec.site_id, rec.modality, rec.split)
        if any(not field.strip() or field != field.strip() for field in fields):
            reasons.append("Invalid cohort field")
        if rec.research_only is not True:
            reasons.append("Invariant violation: research_only must remain True in Gate G2.")
        patient_splits.setdefault(rec.patient_id_hash, set()).add(rec.split)
        if not rec.dicom_ps315_clean or rec.phi_tokens_detected != 0:
            phi_violations += 1
        observed_strata.intersection_update(rec.equity_strata)

    leakage_ids = tuple(sorted(pid for pid, sp in patient_splits.items() if len(sp) > 1))
    if leakage_ids:
        reasons.append(f"Patient-level split leakage detected across {len(leakage_ids)} IDs.")
    if phi_violations > 0:
        reasons.append(f"Zero PHI violation: {phi_violations} records failed DICOM PS3.15 check.")

    missing_strata = tuple(sorted(REQUIRED_EQUITY_STRATA - observed_strata))
    if missing_strata:
        reasons.append(f"Missing TRIPOD+AI equity strata: {', '.join(missing_strata)}.")

    return G2CohortAuditResult(
        passed=len(reasons) == 0,
        site_count=len(sites),
        patient_leakage_ids=leakage_ids,
        phi_violations=phi_violations,
        missing_equity_strata=missing_strata,
        reasons=tuple(reasons),
    )


def freeze_g2_manifest(records: list[G2CohortRecord]) -> dict[str, object]:
    """Generate a deterministic SHA-256 frozen manifest for an audited Gate G2 cohort."""
    audit = audit_g2_cohort(records)
    if not audit.passed:
        raise ValueError(f"Cannot freeze unapproved G2 cohort: {'; '.join(audit.reasons)}")

    canonical_rows = sorted(
        (asdict(r) for r in records),
        key=lambda row: (row["site_id"], row["patient_id_hash"], row["study_uid_hash"]),
    )
    payload = json.dumps(canonical_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "gate": "G2",
        "research_only": True,
        "record_count": len(canonical_rows),
        "site_count": audit.site_count,
        "manifest_sha256": digest,
    }
