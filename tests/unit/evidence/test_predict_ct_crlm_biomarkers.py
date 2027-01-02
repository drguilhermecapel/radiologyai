"""Partes sem rede, sem pesos e sem dados reais de ``scripts/predict_ct_crlm_biomarkers.py``."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("pydicom")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_ct_crlm_biomarkers", ROOT / "scripts/predict_ct_crlm_biomarkers.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _segment(number: int, label: str, code: str) -> SimpleNamespace:
    return SimpleNamespace(
        SegmentNumber=number,
        SegmentLabel=label,
        SegmentedPropertyTypeCodeSequence=[SimpleNamespace(CodeValue=code)],
    )


def test_liver_segment_excludes_liver_remnant_and_tumors():
    ds = SimpleNamespace(
        SegmentSequence=[
            _segment(1, "Liver", "10200004"),
            _segment(2, "Liver Remnant", "10200004"),
            _segment(3, "Hepatic", "29092000"),
            _segment(4, "Tumor_1", mod.crlm.TUMOR_CODE),
            _segment(5, "Tumor_2", mod.crlm.TUMOR_CODE),
        ]
    )
    assert mod.liver_segments(ds) == {1}
    assert mod.tumor_segments(ds) == {4, 5}


def test_constants_match_the_product_rule():
    from radiologyai.analysis.biomarkers import ct

    assert mod.CORE_MIN_ML == ct._LIVER_CORE_MIN_ML
    assert "erodido 5 mm" in ct._LIVER_METHOD
    assert mod.EROSION_MM == 5.0
    assert mod.MEASUREMENT in {"liver_attenuation_portal_venous_hu"}


def _cube(shape: tuple[int, int, int], lo: int, hi: int) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[lo:hi, lo:hi, lo:hi] = True
    return m


def test_reference_case_excludes_tumor_and_erodes_core():
    shape = (60, 60, 60)
    liver = _cube(shape, 5, 55)  # 50 mm de lado a 1 mm
    tumor = np.zeros(shape, dtype=bool)
    tumor[28:32, 28:32, 28:32] = True  # tumor no centro
    hu = np.full(shape, 100.0, dtype=np.float32)
    hu[tumor] = 20.0  # tumor hipoatenuante
    hu[~liver] = -1000.0
    row = mod.reference_case(hu, liver, tumor, (1.0, 1.0, 1.0))
    assert row["status"] == "eligible"
    assert row["y_true"] == pytest.approx(100.0)  # nem tumor nem fundo entram
    assert row["tumor_inside_liver_fraction"] == 1.0
    assert row["liver_ml"] == pytest.approx(125.0)
    assert not row["liver_touches_craniocaudal_border"]
    # o núcleo fica a mais de 5 mm da borda do fígado e das margens do tumor
    assert 40.0**3 / 1000.0 - 14.0**3 / 1000.0 < row["core_ml"] < 40.0**3 / 1000.0


def test_reference_case_small_core_and_empty():
    shape = (30, 30, 30)
    hu = np.zeros(shape, dtype=np.float32)
    small = _cube(shape, 10, 20)  # 10 mm de lado: núcleo vazio depois de 5 mm
    row = mod.reference_case(hu, small, np.zeros(shape, dtype=bool), (1.0, 1.0, 1.0))
    assert row["status"] == "small_core"
    assert row["y_true"] is None
    empty = mod.reference_case(hu, np.zeros(shape, dtype=bool), small, (1.0, 1.0, 1.0))
    assert empty["status"] == "empty"
    assert empty["tumor_inside_liver_fraction"] == 0.0


def test_bbox_crop_gives_the_same_erosion_as_the_full_volume():
    from radiologyai.analysis.biomarkers.geometry import erode_mm

    rng = np.random.default_rng(0)
    shape = (24, 30, 28)
    mask = np.zeros(shape, dtype=bool)
    mask[0:15, 4:25, 6:20] = rng.random((15, 21, 14)) > 0.1  # encosta no limite z=0
    spacing = (2.5, 0.8, 0.8)
    full = erode_mm(mask, spacing, 5.0)
    box = mod._bbox_crop(mask)
    cropped = np.zeros(shape, dtype=bool)
    cropped[box] = erode_mm(mask[box], spacing, 5.0)
    assert np.array_equal(full, cropped)


def test_reference_case_border_flag_and_anisotropic_volume():
    shape = (20, 60, 60)
    liver = np.zeros(shape, dtype=bool)
    liver[0:12, 5:55, 5:55] = True  # encosta no primeiro corte
    hu = np.full(shape, 60.0, dtype=np.float32)
    row = mod.reference_case(hu, liver, np.zeros(shape, dtype=bool), (2.5, 0.8, 0.8))
    assert row["liver_touches_craniocaudal_border"]
    assert row["liver_ml"] == pytest.approx(12 * 50 * 50 * 2.5 * 0.8 * 0.8 / 1000.0)
    assert row["tumor_inside_liver_fraction"] is None
    assert row["y_true"] == pytest.approx(60.0)


def test_summarize_counts_only_reference_rows():
    rows = [
        {
            "status": "eligible",
            "y_true": 70.0,
            "liver_touches_craniocaudal_border": False,
            "tumor_inside_liver_fraction": 1.0,
        },
        {
            "status": "eligible",
            "y_true": 85.0,
            "liver_touches_craniocaudal_border": True,
            "tumor_inside_liver_fraction": None,
        },
        {
            "status": "eligible",
            "y_true": 90.0,
            "liver_touches_craniocaudal_border": False,
            "tumor_inside_liver_fraction": 0.2,
        },
        {"status": "small_core", "y_true": None},
        {"status": "load_error"},
    ]
    s = mod.summarize(rows)
    assert s["counts"] == {"eligible": 3, "empty": 0, "small_core": 1, "load_error": 1}
    assert (s["eligible_below_80"], s["eligible_80_to_90"], s["eligible_at_or_above_90"]) == (
        1,
        1,
        1,
    )
    assert s["eligible_liver_touching_border"] == 1
    assert s["eligible_with_tumor_mostly_inside_liver_segment"] == 1


def test_with_declared_phase_sets_portal_venous_and_keeps_pixels():
    from radiologyai.analysis.biomarkers.acquisition import contrast_phase, require_phase
    from radiologyai.analysis.types import ImageData, ImageKind, ImageMeta, Modality

    meta = ImageMeta(
        source_format="dicom_series", content_sha256="a" * 64, contrast_agent="WATER & OMNI"
    )
    image = ImageData(
        pixels=np.zeros((2, 3, 3), dtype=np.float32),
        kind=ImageKind.VOLUME,
        modality=Modality.CT,
        meta=meta,
        spacing_mm=(2.5, 0.8, 0.8),
    )
    assert contrast_phase(image.meta) == "contrast_unknown_phase"
    out = mod.with_declared_phase(image)
    assert out.meta.contrast_phase == "portal_venous"
    assert require_phase(out.meta, "portal_venous").ok
    assert out.pixels is image.pixels
    assert out.sha256 == image.sha256


def test_evidence_frame_keeps_abstentions_in_the_denominator():
    ref = [
        {"patient_id": "A", "status": "eligible", "y_true": 75.0},
        {"patient_id": "B", "status": "eligible", "y_true": 95.0},
        {"patient_id": "C", "status": "eligible", "y_true": 88.0},
        {"patient_id": "D", "status": "small_core", "y_true": None},
        {"patient_id": "E", "status": "eligible", "y_true": 100.0},
    ]
    preds = {
        "A": {mod.MEASUREMENT: 78.0, "abstention": None},
        "B": {mod.MEASUREMENT: None, "abstention": "acquisition"},
        "C": {"error": "RuntimeError: x"},
    }
    frame = mod.evidence_frame(ref, preds)
    assert list(frame["patient_id"]) == ["A", "B", "C", "E"]
    assert frame.loc[0, "y_pred"] == 78.0
    assert bool(frame.loc[0, "ref_below_80"])
    assert bool(frame.loc[0, "pred_below_80"])
    assert all(math.isnan(v) for v in frame["y_pred"][1:])
    assert list(frame["abstention"][1:]) == ["acquisition", "RuntimeError: x", "sem linha"]


def test_plan_counts_are_fixed_before_prediction():
    assert all(v >= 0 for v in mod.PLAN_COUNTS.values())
    assert sum(mod.PLAN_COUNTS.values()) == 197
    assert set(mod.PLAN_COUNTS) == {"eligible", "empty", "small_core", "load_error"}
