"""Unit tests for RadiologyAI v3.0 Hospital Interop & Longitudinal Modules (PR #4)."""

from __future__ import annotations

from radiologyai.v3_hospital_interop import (
    AdapterSpec,
    LesionMeasurement,
    PACSEndpointConfig,
    UPSWorkitem,
    compare_longitudinal_measurements,
    route_ups_workitem_to_adapter,
    validate_dual_stack_and_hl7_fhir,
)


def test_ihe_aiwi_routes_only_clean_room_frozen_adapters() -> None:
    registry = [
        AdapterSpec("echo-panecho-legacy", "US", "2D+T", True, "linear_head", False),
        AdapterSpec("ct-pillar0-lora", "CT", "3D", True, "lora", True),
    ]
    item = UPSWorkitem("1.2.3.4", "SCHEDULED", "CT", "1.2.840.10008.1")
    chosen = route_ups_workitem_to_adapter(item, registry, require_clean_room=True)
    assert chosen.adapter_id == "ct-pillar0-lora"
    assert chosen.frozen_backbone


def test_dual_stack_pacs_and_hl7_fhir_correlation() -> None:
    pacs_ok = PACSEndpointConfig(
        supports_dicomweb=True,
        supports_dimse=True,
        ae_title="RADAI_EDGE_01",
        tls_enabled=True,
        dicomweb_base_url="https://pacs.hospital.local/dicom-web",
    )
    ok = validate_dual_stack_and_hl7_fhir(
        pacs=pacs_ok,
        hl7_orm_accession="ACC-2026-001",
        dicom_header_accession="ACC-2026-001",
        fhir_imaging_study_accession="ACC-2026-001",
        hl7_patient_hash="sha256:pt01",
        fhir_patient_hash="sha256:pt01",
    )
    assert ok.passed

    bad = validate_dual_stack_and_hl7_fhir(
        pacs=PACSEndpointConfig(True, True, "TOO_LONG_AE_TITLE_12345", False, "http://insecure"),
        hl7_orm_accession="ACC-1",
        dicom_header_accession="ACC-2",
        fhir_imaging_study_accession="ACC-1",
        hl7_patient_hash="sha256:pt01",
        fhir_patient_hash="sha256:pt02",
    )
    assert not bad.passed
    assert any("ACCESSION_MISMATCH" in v for v in bad.violations)
    assert any("IEC_81001_5_1_TLS" in v for v in bad.violations)


def test_longitudinal_prior_comparison_progression_and_stability() -> None:
    prior = LesionMeasurement("right_upper_lobe", 100.0, 0)
    curr_prog = LesionMeasurement("right_upper_lobe", 135.0, 90)
    prog = compare_longitudinal_measurements(prior, curr_prog)
    assert prog.classification == "progression"
    assert prog.interval_days == 90

    curr_stab = LesionMeasurement("right_upper_lobe", 105.0, 90)
    stab = compare_longitudinal_measurements(prior, curr_stab)
    assert stab.classification == "stable"

    new_f = compare_longitudinal_measurements(
        None,
        LesionMeasurement("left_lower_lobe", 50.0, 90),
    )
    assert new_f.classification == "new_finding"
