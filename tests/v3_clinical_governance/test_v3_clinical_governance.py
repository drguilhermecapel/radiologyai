"""Unit tests for RadiologyAI v3.0 Clinical Governance & Regulatory Modules (PR #3)."""

from __future__ import annotations

from radiologyai.v3_clinical_governance import (
    MRMCProtocolSpec,
    RegulatorySubmissionState,
    StudyDatasetManifest,
    UserInteractionLog,
    audit_claim2024_tripod_ai,
    evaluate_global_samd_readiness,
    evaluate_local_site_readiness,
    validate_mrmc_protocol,
)


def test_claim2024_tripod_ai_blocks_leakage_and_missing_item13() -> None:
    bad = StudyDatasetManifest(
        study_name="sus-g2-pilot",
        train_patient_ids={"P1", "P2"},
        tune_patient_ids={"P2", "P3"},
        external_test_patient_ids={"P4"},
        item13_acquisition_fields={"manufacturer", "modality"},
        reported_subgroups={"age"},
        has_calibration_curve=False,
        has_decision_curve_analysis=False,
        protocol_preregistered=False,
    )
    res = audit_claim2024_tripod_ai(bad)
    assert not res.passed
    assert res.patient_leakage_count == 1
    assert any("CLAIM_ITEM13_MISSING" in v for v in res.violations)
    assert any("TRIPOD_AI_FAIRNESS_MISSING" in v for v in res.violations)


def test_mrmc_split_plot_and_washout_rules() -> None:
    ok_spec = MRMCProtocolSpec(
        design="split_plot_2block",
        reading_mode="concurrent_read",
        num_readers=6,
        num_cases=200,
        washout_days=28,
        has_senior_adjudicator=True,
        uses_confidence_stratified_ui=True,
    )
    res_ok = validate_mrmc_protocol(ok_spec)
    assert res_ok.passed
    assert res_ok.cases_per_reader_per_mode == 100
    assert res_ok.workload_reduction_pct == 50.0

    bad_spec = MRMCProtocolSpec(
        design="fully_crossed",
        reading_mode="concurrent_read",
        num_readers=3,
        num_cases=40,
        washout_days=14,
        has_senior_adjudicator=False,
        uses_confidence_stratified_ui=False,
    )
    res_bad = validate_mrmc_protocol(bad_spec)
    assert not res_bad.passed
    assert any("INSUFFICIENT_WASHOUT" in v for v in res_bad.violations)


def test_future_ai_local_recalibration_and_decide_ai() -> None:
    logs = [
        UserInteractionLog("accept", 10, 4.2),
        UserInteractionLog("accept", 6, 5.1),
        UserInteractionLog("rework", 3, 6.0),
        UserInteractionLog("accept", 12, 4.8),
    ]
    ok = evaluate_local_site_readiness("HCPA-SUS", local_ece=0.021, logs=logs)
    assert ok.passed
    assert ok.accept_rate == 0.75
    assert ok.override_rate == 0.25

    bad = evaluate_local_site_readiness("SITE-X", local_ece=0.06, logs=logs)
    assert not bad.passed
    assert any("FUTURE_AI_UN4_CALIBRATION" in v for v in bad.violations)


def test_global_samd_regulatory_readiness_matrix() -> None:
    ready = RegulatorySubmissionState(
        wave_name="Wave-A-RX-CADt",
        clean_room_sbom_passed=True,
        iso_13485_or_mdsap_active=True,
        iec_81001_5_1_cybersecurity_passed=True,
        cfm_2454_2026_traceability_enabled=True,
        fda_pccp_included=True,
        eu_integrated_qms_mdcg_2025_6=True,
    )
    rep = evaluate_global_samd_readiness(ready)
    assert rep.anvisa_ready
    assert rep.fda_ready
    assert rep.eu_ready
    assert rep.eu_ai_act_deadline == "2028-08-02"
    assert len(rep.gaps) == 0
