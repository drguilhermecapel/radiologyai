"""MRMC Clinical Reader Study Protocol Validator (Gate G3 — Obuchowski / FDA iMRMC)."""

from __future__ import annotations

from dataclasses import dataclass

ALLOWED_MRMC_DESIGNS = frozenset({"fully_crossed", "split_plot_2block", "split_plot_2_block"})
ALLOWED_READING_MODES = frozenset({"concurrent_read", "second_reader_sequential"})


@dataclass(frozen=True)
class MRMCProtocolSpec:
    design: str
    reading_mode: str
    num_readers: int
    num_cases: int
    washout_days: int
    has_senior_adjudicator: bool
    uses_confidence_stratified_ui: bool


@dataclass(frozen=True)
class MRMCValidationResult:
    passed: bool
    cases_per_reader_per_mode: int
    workload_reduction_pct: float
    violations: list[str]


def validate_mrmc_protocol(spec: MRMCProtocolSpec) -> MRMCValidationResult:
    violations: list[str] = []

    if spec.design not in ALLOWED_MRMC_DESIGNS:
        violations.append(f"INVALID_DESIGN: '{spec.design}' not in {sorted(ALLOWED_MRMC_DESIGNS)}")
    if spec.reading_mode not in ALLOWED_READING_MODES:
        violations.append(f"INVALID_MODE: '{spec.reading_mode}' not allowed")
    if spec.num_readers < 4:
        violations.append(f"INSUFFICIENT_READERS: {spec.num_readers} < 4 minimum radiologists")
    if spec.num_cases < 50:
        violations.append(f"INSUFFICIENT_CASES: {spec.num_cases} < 50 minimum cases")

    if spec.reading_mode == "concurrent_read" and spec.washout_days < 28:
        violations.append(
            f"INSUFFICIENT_WASHOUT: {spec.washout_days}d < 28d (4 weeks) for concurrent-read MRMC"
        )
    if not spec.has_senior_adjudicator:
        violations.append("MISSING_ADJUDICATION: 3rd senior radiologist adjudicator is required")
    if not spec.uses_confidence_stratified_ui:
        violations.append("AUTOMATION_BIAS_RISK: confidence-stratified UI required in G3")

    if spec.design in {"split_plot_2block", "split_plot_2_block"}:
        cases_per_reader = (spec.num_cases + 1) // 2
        reduction = 100 * (1 - cases_per_reader / spec.num_cases) if spec.num_cases > 0 else 0.0
    else:
        cases_per_reader = spec.num_cases
        reduction = 0.0

    return MRMCValidationResult(
        passed=(len(violations) == 0),
        cases_per_reader_per_mode=cases_per_reader,
        workload_reduction_pct=reduction,
        violations=violations,
    )
