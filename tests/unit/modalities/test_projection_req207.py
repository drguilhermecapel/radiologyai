"""REQ-207: radiografia que as tags dizem não ser tórax frontal convencional é recusada."""

from __future__ import annotations

from pathlib import Path

import pytest

from radiologyai.analysis.base import ModelInputs, static_applicability
from radiologyai.analysis.imaging import load_dicom
from radiologyai.analysis.manifest import load_manifest
from radiologyai.analysis.types import AbstentionReason
from radiologyai.catalog.schema import ExamType
from radiologyai.io.deident import DeidentificationProfile, deidentify
from radiologyai.io.metadata import chest_projection_issue, extract_metadata
from radiologyai.modalities.xr import XRPlugin

pytestmark = pytest.mark.requirement("REQ-207")

MANIFEST = (
    Path(__file__).resolve().parents[3]
    / "src/radiologyai/analysis/manifests/xrv-densenet121-res224-pc.yaml"
)
CASES = [
    (["L", "F"], None, None),
    (None, None, None),
    (["LP", "F"], None, None),
    (["P", "F"], None, "lateral"),
    (["A", "F"], None, "lateral"),
    (["R", "F"], None, "mirrored"),
    (["L", "H"], None, "rotated"),
    (["F", "L"], None, "rotated"),
    (["L"], None, "invalid_orientation"),
    (["X", "F"], None, "invalid_orientation"),
    (["L", "F"], ["DERIVED", "SECONDARY"], "derived"),
    (["L", "F"], ["DERIVED", "SECONDARY", "", "CSA RESAMPLED"], None),
    (["L", "F"], ["DERIVED", "PRIMARY"], None),
    (["L", "F"], ["ORIGINAL", "PRIMARY", ""], None),
]


class TestChestProjection:
    @pytest.mark.parametrize(("orientation", "image_type", "expected"), CASES)
    def test_tags_decide_and_plugin_rejects(self, cr_dataset, orientation, image_type, expected):
        if orientation is not None:
            cr_dataset.PatientOrientation = orientation
        if image_type is not None:
            cr_dataset.ImageType = image_type
        meta = extract_metadata(cr_dataset)
        assert chest_projection_issue(meta) == expected
        report = XRPlugin().validate(meta)
        assert report.accepted is (expected is None), report.reasons

    def test_lateral_without_view_position_is_rejected(self, cr_dataset):
        del cr_dataset.ViewPosition
        assert XRPlugin().validate(extract_metadata(cr_dataset)).accepted
        cr_dataset.PatientOrientation = ["P", "F"]
        report = XRPlugin().validate(extract_metadata(cr_dataset))
        assert not report.accepted
        assert "perfil" in report.reasons[0]

    def test_tags_survive_deidentification(self, cr_dataset):
        cr_dataset.PatientOrientation = ["R", "F"]
        cr_dataset.ImageType = ["DERIVED", "SECONDARY"]
        clean, _ = deidentify(cr_dataset, DeidentificationProfile(key=b"k" * 32))
        meta = extract_metadata(clean)
        assert meta.patient_orientation == ("R", "F")
        assert meta.image_type == ("DERIVED", "SECONDARY")

    @pytest.mark.parametrize(
        ("orientation", "image_type", "reason"),
        [
            (["R", "F"], ["ORIGINAL", "PRIMARY"], AbstentionReason.VIEW),
            (["L", "F"], ["DERIVED", "SECONDARY"], AbstentionReason.INPUT),
        ],
    )
    def test_chest_models_abstain_even_with_declared_view(
        self, cr_dataset, tmp_path: Path, orientation, image_type, reason
    ):
        cr_dataset.PatientOrientation = orientation
        cr_dataset.ImageType = image_type
        path = tmp_path / "rx.dcm"
        cr_dataset.save_as(path, enforce_file_format=True)
        image = load_dicom(path, view_position="PA")
        manifest, _ = load_manifest(MANIFEST)
        report = static_applicability(manifest, ModelInputs((image,), ExamType.CXR))
        assert reason in report.reasons
        assert any(c.name == "projection[0]" and not c.passed for c in report.checks)
