"""Unit tests for RadiologyAI v3.0 Optimization, Safety & Regulatory Modules (PR #2)."""

from __future__ import annotations

import numpy as np

from radiologyai.v3_optimization import (
    EmbeddingOODDetector,
    PCCPModificationProposal,
    QuantizationBenchmark,
    audit_spurious_shortcut_risk,
    evaluate_dicom_pre_inference_qc,
    mask_ultrasound_burned_in_borders,
    validate_medptq_int8_release,
    validate_pccp_modification,
)


def test_medptq_int8_gate_accepts_real_trt_and_blocks_fake_quant() -> None:
    good = QuantizationBenchmark(
        model_name="ct-seg-3d",
        backend="tensorrt_int8_qdq",
        fp32_mdsc=0.898,
        int8_mdsc=0.894,
        fp32_latency_s=28.0,
        int8_latency_s=11.2,
        fp32_size_mb=400.0,
        int8_size_mb=110.0,
    )
    res_good = validate_medptq_int8_release(good)
    assert res_good.passed
    assert res_good.delta_mdsc <= 0.006
    assert res_good.speedup_ratio > 2.0

    fake = QuantizationBenchmark(
        model_name="ct-seg-3d",
        backend="pytorch_fake_quant",
        fp32_mdsc=0.898,
        int8_mdsc=0.880,
        fp32_latency_s=28.0,
        int8_latency_s=27.5,
        fp32_size_mb=400.0,
        int8_size_mb=400.0,
    )
    res_fake = validate_medptq_int8_release(fake)
    assert not res_fake.passed
    assert any("BLOCKED_BACKEND" in v for v in res_fake.violations)
    assert any("SLA_LATENCY_EXCEEDED" in v for v in res_fake.violations)


def test_shortkit_audit_and_us_border_masking() -> None:
    scores = np.array([0.9, 0.85, 0.88, 0.92, 0.1, 0.15, 0.12, 0.08])
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    confounder = np.array([1, 1, 1, 1, 0, 0, 0, 0])  # Perfect shortcut correlation
    rep = audit_spurious_shortcut_risk(scores, labels, confounder)
    assert not rep.passed
    assert any("SHORTCUT_CORRELATION" in a for a in rep.alerts)

    img = np.ones((100, 100), dtype=np.uint8) * 255
    masked = mask_ultrasound_burned_in_borders(
        img, top_frac=0.10, bottom_frac=0.10, side_frac=0.05
    )
    assert int(masked[0, 50]) == 0
    assert int(masked[99, 50]) == 0
    assert int(masked[50, 0]) == 0
    assert int(masked[50, 50]) == 255


def test_ood_qc_and_embedding_detector() -> None:
    qc_bad = evaluate_dicom_pre_inference_qc(
        {"PhotometricInterpretation": "MONOCHROME1", "Modality": "CT", "PatientAgeYears": 8},
        adult_only=True,
        expected_modality="CR",
    )
    assert not qc_bad.accepted
    assert len(qc_bad.rejection_reasons) == 3

    rng = np.random.default_rng(123)
    id_emb = rng.normal(0.0, 1.0, size=(80, 4))
    det = EmbeddingOODDetector(quantile_threshold=0.95).fit(id_emb)
    assert det.score_and_gate(np.zeros(4)).accepted
    assert not det.score_and_gate(np.full(4, 15.0)).accepted


def test_fda_pccp_validator() -> None:
    ok_prop = PCCPModificationProposal(
        modification_id="PCCP-001",
        modification_type="new_compatible_scanner_input",
        changes_intended_use=False,
        training_cohort_hashes={"h1", "h2"},
        sequestered_test_hashes={"h99"},
        baseline_auroc=0.920,
        candidate_auroc=0.924,
    )
    res_ok = validate_pccp_modification(ok_prop)
    assert res_ok.authorized_within_pccp
    assert not res_ok.requires_new_510k

    bad_prop = PCCPModificationProposal(
        modification_id="PCCP-002",
        modification_type="new_pathology_expansion",
        changes_intended_use=True,
        training_cohort_hashes={"h1", "h99"},
        sequestered_test_hashes={"h99"},
        baseline_auroc=0.920,
        candidate_auroc=0.890,
        rollback_procedure_verified=False,
    )
    res_bad = validate_pccp_modification(bad_prop)
    assert not res_bad.authorized_within_pccp
    assert res_bad.requires_new_510k
    assert any("SEQUESTERED_LEAKAGE" in r for r in res_bad.reasons)
