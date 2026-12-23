"""Pure pytest unit tests for RadiologyAI v3.0 Gate Validators (G2-G6)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from radiologyai.v3_gate_validators import (
    G2CohortRecord,
    G3MrmcStudyRecord,
    G4ShadowExportRecord,
    G5RegulatoryDossier,
    G6PmsLogRecord,
    audit_g2_cohort,
    check_g4_shadow_export,
    check_g5_dossier,
    check_g6_pms_log,
    freeze_g2_manifest,
    homologate_mrmc_g3,
)

FULL_STRATA = ("age_group", "sex", "race_ethnicity", "scanner_vendor", "site_id")


def test_g2_cohort_passes_and_freezes_deterministic_sha256() -> None:
    records = [
        G2CohortRecord("s1", "p1", "InRad_HCFMUSP", "CXR", "external_test", True, 0, FULL_STRATA),
        G2CohortRecord("s2", "p2", "HCPA", "CT", "external_test", True, 0, FULL_STRATA),
    ]
    audit = audit_g2_cohort(records)
    assert audit.passed is True
    assert audit.site_count == 2
    assert not audit_g2_cohort([records[0], replace(records[1], split="train")]).passed
    assert not audit_g2_cohort([*records, records[1]]).passed
    manifest_a = freeze_g2_manifest(records)
    manifest_b = freeze_g2_manifest(list(reversed(records)))
    assert manifest_a["manifest_sha256"] == manifest_b["manifest_sha256"]
    assert manifest_a["research_only"] is True


def test_g2_cohort_blocks_patient_leakage_and_phi() -> None:
    records = [
        G2CohortRecord("s1", "p1", "InRad_HCFMUSP", "CXR", "train", True, 0, FULL_STRATA),
        G2CohortRecord("s2", "p1", "HCPA", "CXR", "external_test", False, 2, FULL_STRATA),
    ]
    audit = audit_g2_cohort(records)
    assert audit.passed is False
    assert audit.patient_leakage_ids == ("p1",)
    assert audit.phi_violations == 1
    with pytest.raises(ValueError, match="Cannot freeze unapproved G2 cohort"):
        freeze_g2_manifest(records)


def test_g3_mrmc_homologates_valid_split_plot_and_rejects_automation_bias() -> None:
    good = G3MrmcStudyRecord(
        design="split_plot_2_block",
        reader_count=6,
        washout_weeks=4.0,
        delta_auroc_ci_low=0.025,
        low_conf_anchor_blocked=True,
        mid_conf_checklist_enabled=True,
        high_conf_blind_audit_rate=0.10,
    )
    assert homologate_mrmc_g3(good).homologated is True

    biased = G3MrmcStudyRecord(
        design="fully_crossed",
        reader_count=6,
        washout_weeks=2.0,
        delta_auroc_ci_low=0.01,
        low_conf_anchor_blocked=False,
        mid_conf_checklist_enabled=True,
        high_conf_blind_audit_rate=0.10,
    )
    res = homologate_mrmc_g3(biased)
    assert res.homologated is False
    assert len(res.reasons) == 2


def test_g4_shadow_export_enforces_decide_ai_ece_and_latency() -> None:
    ok = G4ShadowExportRecord(
        shadow_mode_enabled=True,
        clinical_care_impact_events=0,
        decide_ai_items_completed=27,
        local_hospital_recalibrated=True,
        ece_after_recalibration=0.021,
        p95_latency_seconds=8.4,
        phi_leaks_detected=0,
    )
    assert check_g4_shadow_export(ok).passed is True
    invalid = replace(ok, ece_after_recalibration=float("nan"))
    assert not check_g4_shadow_export(invalid).passed

    bad = G4ShadowExportRecord(
        shadow_mode_enabled=True,
        clinical_care_impact_events=1,
        decide_ai_items_completed=20,
        local_hospital_recalibrated=False,
        ece_after_recalibration=0.05,
        p95_latency_seconds=18.2,
        phi_leaks_detected=0,
    )
    res = check_g4_shadow_export(bad)
    assert res.passed is False
    assert len(res.reasons) == 5


def test_g5_dossier_keeps_clinical_release_locked_until_formal_clearance() -> None:
    dossier = G5RegulatoryDossier(
        wave_id="Wave_A_CXR_CADt",
        clean_room_weights_verified=True,
        anvisa_rdc_657_751_complete=True,
        iec_81001_5_1_cybersecurity_passed=True,
        mdsap_audit_planned_or_active=True,
        fda_pccp_included=True,
        eu_mdr_ai_act_single_qms_ready=True,
        cfm_2454_traceability_stamp_ready=True,
        formal_clearance_granted=False,
    )
    res = check_g5_dossier(dossier)
    assert res.submission_ready is True
    assert res.clinical_release_permitted is False
    claimed = replace(dossier, formal_clearance_granted=True)
    assert not check_g5_dossier(claimed).clinical_release_permitted


def test_g6_pms_log_flags_label_free_bbsd_mmd_drift() -> None:
    rec = G6PmsLogRecord(
        daily_technical_alerts_active=True,
        weekly_spc_ks_js_active=True,
        label_free_bbsd_mmd_p_value=0.002,
        annual_blind_audit_completed=True,
        capa_notivisa_channel_ready=True,
        unaddressed_critical_incidents=0,
    )
    res = check_g6_pms_log(rec)
    assert res.compliant is True
    assert res.drift_escalation_required is True
