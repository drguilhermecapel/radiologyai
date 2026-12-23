"""Unit tests for RadiologyAI v3.0 Foundation Modules (pytest + ruff + mypy strict)."""

from __future__ import annotations

import numpy as np
import pytest

from radiologyai.v3_foundations import (
    ModelAsset,
    MondrianConformalCalibrator,
    audit_clean_room_manifest,
    build_ihe_air_tid1500_payload,
    compute_bbsd_mmd,
    compute_ece,
    evaluate_acquisition_spc,
    validate_zero_phi_and_invariants,
)


def test_clean_room_gate_blocks_panecho_and_transitive_maira2() -> None:
    assets = [
        ModelAsset("pillar-0-ct", "TC", "ECL-2.0", track="commercial_samd"),
        ModelAsset("panecho-v1", "Echo", "CC-BY-NC-SA-4.0", track="commercial_samd"),
        ModelAsset(
            "custom-cxr-student",
            "RX",
            "Apache-2.0",
            track="commercial_samd",
            upstream_parents=("maira-2",),
        ),
        ModelAsset(
            "rad-dino-cxr",
            "RX",
            "MIT-WITH-RESEARCH-DISCLAIMER",
            track="commercial_samd",
        ),
    ]
    res = audit_clean_room_manifest(assets)
    assert not res.passed
    blocked_names = {b["asset"] for b in res.blocked_assets}
    assert blocked_names == {"panecho-v1", "custom-cxr-student"}
    assert res.approved_assets == ["pillar-0-ct"]
    assert len(res.legal_review_assets) == 1


def test_clean_room_gate_passes_all_permissive_and_research_track() -> None:
    assets = [
        ModelAsset("pillar-0-ct", "TC", "ECL-2.0", track="commercial_samd"),
        ModelAsset("merlin-abd", "TC", "MIT", track="commercial_samd"),
        ModelAsset(
            "echo-clean-room-own",
            "Echo",
            "Proprietary-Clean-Room",
            track="commercial_samd",
        ),
        ModelAsset("panecho-research", "Echo", "CC-BY-NC-SA-4.0", track="research_only"),
    ]
    res = audit_clean_room_manifest(assets)
    assert res.passed
    assert len(res.blocked_assets) == 0


def test_mondrian_conformal_and_anti_automation_bias_ui() -> None:
    rng = np.random.default_rng(42)
    probs = np.concatenate([rng.uniform(0.85, 0.98, 40), rng.uniform(0.02, 0.15, 40)])
    labels = np.concatenate([np.ones(40, dtype=int), np.zeros(40, dtype=int)])
    groups = ["group_A"] * 40 + ["group_B"] * 40

    cal = MondrianConformalCalibrator(alpha=0.10, min_group_size=20).fit(probs, labels, groups)
    assert "group_A" in cal.group_quantiles_
    assert "group_B" in cal.group_quantiles_

    high_dec = cal.predict_triage(0.95, "group_A", audit_rng_draw=0.50)
    assert high_dec.regime == "high_confidence"
    assert high_dec.ui_action == "show_localized_overlay_and_calibrated_score"

    audit_dec = cal.predict_triage(0.95, "group_A", audit_rng_draw=0.01)
    assert audit_dec.requires_blinded_audit
    assert audit_dec.ui_action == "random_blinded_audit_withhold_overlay"

    abstain_dec = cal.predict_triage(0.50, "group_A", abstain_threshold=0.45)
    assert abstain_dec.regime == "abstain_defer"
    assert abstain_dec.ui_action == "withhold_until_initial_impression_and_defer"

    ece = compute_ece(probs, labels)
    assert 0.0 <= ece <= 1.0


def test_label_free_bbsd_mmd_and_mayo_fast_spc_alerts() -> None:
    rng = np.random.default_rng(7)
    base = rng.uniform(0.05, 0.20, size=(60, 2))
    base = base / base.sum(axis=1, keepdims=True)
    shifted = rng.uniform(0.75, 0.95, size=(60, 2))
    shifted[:, 1] = 1.0 - shifted[:, 0]

    mmd_same = compute_bbsd_mmd(base, base)
    mmd_shift = compute_bbsd_mmd(base, shifted)
    assert mmd_same < 1e-6
    assert mmd_shift > 0.05

    report = evaluate_acquisition_spc(
        baseline_probs=base,
        current_probs=shifted,
        known_scanners={"SIEMENS_SOMATOM"},
        known_series_descriptions={"CHEST_STD"},
        observed_studies=[
            {
                "ManufacturerModelName": "NAEOTOM_ALPHA_PCCT",
                "SeriesDescription": "CHEST_UHR_NEW",
                "Rows": 1024,
                "Columns": 1024,
                "SliceThickness": 0.2,
            }
        ],
    )
    assert report.drift_alert
    assert any("SPC_NEW_SCANNER" in a for a in report.acquisition_alerts)
    assert any("SPC_HIGH_MATRIX" in a for a in report.acquisition_alerts)
    assert any("SPC_THIN_SLICE" in a for a in report.acquisition_alerts)


def test_ihe_air_tid1500_and_cfm_2454_2026_invariants() -> None:
    payload = build_ihe_air_tid1500_payload(
        study_instance_uid="1.2.840.10008.5.1.4.1.1.2.12345",
        accession_number_hash="sha256:abc123",
        model_name="radiologyai-rx-triage",
        model_version="3.0.0-research",
        findings=[{"finding": "pneumothorax", "calibrated_score": 0.12}],
        research_only=True,
    )
    assert payload["dicom_sr_tid1500"]["CompletionFlag"] == "COMPLETE"
    assert payload["dicom_sr_tid1500"]["VerificationFlag"] == "UNVERIFIED"
    assert payload["cfm_2454_2026_traceability"]["requires_physician_review_and_signature"]

    with pytest.raises(ValueError, match="research_only"):
        build_ihe_air_tid1500_payload(
            study_instance_uid="1.2.3",
            accession_number_hash="sha256:xyz",
            model_name="m",
            model_version="1",
            findings=[],
            research_only=False,
        )

    bad_payload = dict(payload)
    bad_payload["PatientName"] = "RESTRICTED_TEST"
    with pytest.raises(ValueError, match="Zero PHI"):
        validate_zero_phi_and_invariants(bad_payload)


def test_research_lock_and_nested_identifiers() -> None:
    with pytest.raises(ValueError, match="research_only"):
        build_ihe_air_tid1500_payload("1.2", "hash", "m", "1", [], False, "arbitrary")
    findings = [{"nested": ({"patient_ID": "synthetic"},)}]
    with pytest.raises(ValueError, match="Zero PHI"):
        build_ihe_air_tid1500_payload("1.2", "hash", "m", "1", findings)


def test_transitive_provenance_and_pending_review() -> None:
    assert not audit_clean_room_manifest([ModelAsset("x", "CT", "HAI-DEF-TERMS")]).passed
    assets = [
        ModelAsset("a", "CT", "MIT", upstream_parents=("b",)),
        ModelAsset("b", "CT", "MIT", upstream_parents=("panecho",)),
    ]
    assert len(audit_clean_room_manifest(assets).blocked_assets) == 2


def test_invalid_probabilities_and_unknown_group() -> None:
    with pytest.raises(ValueError, match="finite"):
        compute_bbsd_mmd(np.array([[np.nan]]), np.array([[0.5]]))
    with pytest.raises(ValueError, match="Invalid"):
        compute_ece(np.array([1.1]), np.array([1]))
    cal = MondrianConformalCalibrator().fit(np.ones(25), np.ones(25), ["a"] * 25)
    assert cal.predict_triage(0.99, "b").regime == "abstain_defer"
