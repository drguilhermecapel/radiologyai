"""Cross-package checks with synthetic records only."""

from pathlib import Path

from radiologyai.v3_clinical_governance import MRMCProtocolSpec, validate_mrmc_protocol
from radiologyai.v3_gate_validators import G3MrmcStudyRecord, homologate_mrmc_g3
from radiologyai.v3_hospital_interop import PACSEndpointConfig, validate_dual_stack_and_hl7_fhir


def test_protocol_design_reaches_homologation() -> None:
    spec = MRMCProtocolSpec("split_plot_2block", "concurrent_read", 6, 101, 28, True, True)
    result = validate_mrmc_protocol(spec)
    assert result.passed
    assert result.cases_per_reader_per_mode == 51
    observed = G3MrmcStudyRecord(
        spec.design, spec.num_readers, spec.washout_days / 7, 0.01, True, True, 0.1
    )
    assert homologate_mrmc_g3(observed).homologated


def test_empty_identifiers_do_not_correlate() -> None:
    endpoint = PACSEndpointConfig(False, True, "SYNTHETIC", True)
    assert not validate_dual_stack_and_hl7_fhir(endpoint, "", "", "", "", "").passed


def test_no_direct_pillow_imagemath_usage() -> None:
    """Guard direct references pending an upstream fix for CVE-2026-137940."""
    root = Path(__file__).resolve().parents[2]
    matches = [
        path.relative_to(root)
        for folder in ("src", "scripts")
        for path in (root / folder).rglob("*.py")
        if "imagemath" in path.read_text(encoding="utf-8").lower()
    ]
    assert not matches
