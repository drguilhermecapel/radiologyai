"""FDA PCCP (Predetermined Change Control Plan) Envelope Validator (Section 5.2).

Aligned with FDA Final Guidance on PCCP for AI-Enabled Software (Dec 2024 / Aug 2025):
- Enforces bounded modification scope (authorized scanner/dataset retraining; no new use).
- Enforces sequestered test-set anti-leakage hash separation from training sets.
- Enforces numerical non-inferiority pass/fail criteria and rollback plan presence.
"""

from __future__ import annotations

from dataclasses import dataclass

AUTHORIZED_PCCP_MODIFICATION_TYPES = frozenset(
    {
        "retraining_expanded_dataset",
        "new_compatible_scanner_input",
        "subgroup_recalibration",
        "threshold_tuning_within_envelope",
    }
)


@dataclass(frozen=True)
class PCCPModificationProposal:
    modification_id: str
    modification_type: str
    changes_intended_use: bool
    training_cohort_hashes: set[str]
    sequestered_test_hashes: set[str]
    baseline_auroc: float
    candidate_auroc: float
    max_allowed_drop: float = 0.005
    rollback_procedure_verified: bool = True


@dataclass(frozen=True)
class PCCPValidationResult:
    authorized_within_pccp: bool
    requires_new_510k: bool
    reasons: list[str]


def validate_pccp_modification(proposal: PCCPModificationProposal) -> PCCPValidationResult:
    """Validate whether a post-market update stays inside the authorized FDA PCCP."""
    reasons: list[str] = []
    requires_new_510k = False

    metrics = (proposal.baseline_auroc, proposal.candidate_auroc, proposal.max_allowed_drop)
    if not all(0 <= value <= 1 for value in metrics):
        raise ValueError("Invalid AUROC inputs")
    if proposal.changes_intended_use:
        requires_new_510k = True
        reasons.append("OUT_OF_PCCP_SCOPE: Modification alters intended use (requires new 510(k))")

    if proposal.modification_type not in AUTHORIZED_PCCP_MODIFICATION_TYPES:
        requires_new_510k = True
        reasons.append(
            f"UNAUTHORIZED_MOD_TYPE: '{proposal.modification_type}' outside PCCP envelope"
        )

    overlap = proposal.training_cohort_hashes.intersection(proposal.sequestered_test_hashes)
    if overlap:
        reasons.append(
            f"SEQUESTERED_LEAKAGE: {len(overlap)} hash(es) overlap train and sequestered test"
        )

    if len(proposal.sequestered_test_hashes) == 0:
        reasons.append("MISSING_SEQUESTERED_TEST: PCCP requires non-empty sequestered test set")

    if (proposal.baseline_auroc - proposal.candidate_auroc) > proposal.max_allowed_drop:
        reasons.append(
            f"PERFORMANCE_REGRESSION: candidate AUROC {proposal.candidate_auroc:.4f} drops > "
            f"{proposal.max_allowed_drop:.4f} below baseline {proposal.baseline_auroc:.4f}"
        )

    if not proposal.rollback_procedure_verified:
        reasons.append("MISSING_ROLLBACK: Verified rollback procedure is mandatory under PCCP")

    return PCCPValidationResult(
        authorized_within_pccp=(len(reasons) == 0),
        requires_new_510k=requires_new_510k,
        reasons=reasons,
    )
