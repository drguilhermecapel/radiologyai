"""Partes sem rede nem pesos de ``scripts/predict_ct_amos.py``."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_ct_amos", ROOT / "scripts/predict_ct_amos.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _info(name: str, size: int = 10, crc: int = 0xABC) -> SimpleNamespace:
    return SimpleNamespace(filename=name, file_size=size, CRC=crc)


def test_parse_member_ignores_macos_artifacts_and_other_files():
    assert mod.parse_member("amos22/imagesTr/amos_0001.nii.gz") == ("imagesTr", 1)
    assert mod.parse_member("amos22/labelsVa/amos_0540.nii.gz") == ("labelsVa", 540)
    assert mod.parse_member("__MACOSX/amos22/imagesTr/._amos_0001.nii.gz") is None
    assert mod.parse_member("amos22/imagesTr/._amos_0001.nii.gz") is None
    assert mod.parse_member("amos22/dataset.json") is None


def test_select_rows_keeps_only_labeled_ct():
    infos = [
        _info("amos22/imagesTr/amos_0005.nii.gz", 100),
        _info("amos22/labelsTr/amos_0005.nii.gz", 5),
        _info("amos22/imagesVa/amos_0002.nii.gz", 200),
        _info("amos22/labelsVa/amos_0002.nii.gz", 6),
        _info("amos22/imagesTr/amos_0007.nii.gz"),  # sem rótulo
        _info("amos22/imagesTr/amos_0540.nii.gz"),  # RM
        _info("amos22/labelsTr/amos_0540.nii.gz"),
        _info("amos22/imagesTs/amos_0003.nii.gz"),  # teste sem rótulo
        _info("__MACOSX/amos22/labelsTr/._amos_0005.nii.gz"),
    ]
    rows = mod.select_rows(infos)
    assert [r["case_id"] for r in rows] == ["amos_0002", "amos_0005"]
    assert rows[0]["split"] == "Va"
    assert rows[1]["image_bytes"] == 100
    assert rows[1]["label_member"] == "amos22/labelsTr/amos_0005.nii.gz"
    assert rows[1]["image_crc32"] == "00000abc"


def test_spleen_reference_status_and_volume():
    affine = np.diag([0.5, 0.5, 2.0, 1.0])  # 0,5 mm3 por voxel
    arr = np.zeros((10, 10, 10), dtype=np.uint8)
    arr[3:5, 3:5, 3:5] = 1
    arr[6, 6, 6] = 2  # outro órgão não conta
    ref = mod.spleen_reference(arr, affine)
    assert ref["status"] == "eligible"
    assert ref["voxels"] == 8
    assert ref["volume_ml"] == pytest.approx(8 * 0.5 / 1000)
    arr[3:5, 3:5, 0] = 1
    assert mod.spleen_reference(arr, affine)["status"] == "truncated"
    assert mod.spleen_reference(np.zeros_like(arr), affine)["status"] == "empty"


def test_evidence_frame_abstentions_are_nan_and_only_eligible():
    ref_rows = [
        {"case_id": "a", "split": "Tr", "status": "eligible", "volume_ml": 400.0},
        {"case_id": "b", "split": "Tr", "status": "eligible", "volume_ml": 200.0},
        {"case_id": "c", "split": "Va", "status": "eligible", "volume_ml": 150.0},
        {"case_id": "d", "split": "Va", "status": "eligible", "volume_ml": 100.0},
        {"case_id": "e", "split": "Va", "status": "truncated", "volume_ml": 90.0},
    ]
    preds = {
        "a": {"spleen_volume_ml": 390.0, "abstention": None},
        "b": {"spleen_volume_ml": None, "abstention": "acquisition"},
        "c": {"stage": "run", "error": "RuntimeError: x"},
    }
    frame = mod.evidence_frame(ref_rows, preds)
    assert list(frame.patient_id) == ["a", "b", "c", "d"]
    assert frame.y_pred.iloc[0] == 390.0
    assert all(math.isnan(v) for v in frame.y_pred.iloc[1:])
    assert frame.abstention.isna().iloc[0]
    assert list(frame.abstention.iloc[1:]) == ["acquisition", "RuntimeError: x", "sem linha"]
    assert frame.ref_above_threshold.tolist() == [True, False, False, False]
    assert frame.pred_above_threshold.iloc[0]


def test_liver_fields_use_label_6_and_union_covers_both_populations():
    affine = np.eye(4)
    arr = np.zeros((10, 10, 10), dtype=np.uint8)
    arr[2:6, 2:6, 2:6] = 6
    arr[7, 7, 7] = 1
    lv = mod.liver_fields(arr, affine)
    assert lv == {"liver_status": "eligible", "liver_voxels": 64, "liver_volume_ml": 0.064}
    rows = [
        {"case_id": "a", "status": "eligible", "liver_status": "truncated"},
        {"case_id": "b", "status": "truncated", "liver_status": "eligible"},
        {"case_id": "c", "status": "empty", "liver_status": "truncated"},
    ]
    assert mod.union_cases(rows) == ["a", "b"]


def test_liver_evidence_frame_upstream_and_liver_abstentions_are_nan():
    ref_rows = [
        {"case_id": "a", "split": "Tr", "liver_status": "eligible", "liver_volume_ml": 1500.0},
        {"case_id": "b", "split": "Tr", "liver_status": "eligible", "liver_volume_ml": 1400.0},
        {"case_id": "c", "split": "Va", "liver_status": "eligible", "liver_volume_ml": 1300.0},
        {"case_id": "d", "split": "Va", "liver_status": "eligible", "liver_volume_ml": 1200.0},
        {"case_id": "e", "split": "Va", "liver_status": "truncated", "liver_volume_ml": 900.0},
    ]
    preds = {
        # baço abstido não afeta o fígado
        "a": {"liver_volume_ml": 1490.0, "abstention": "acquisition", "liver_abstention": None},
        "b": {"liver_volume_ml": None, "liver_abstention": "acquisition"},
        "c": {"abstention": "upstream:input"},
    }
    frame = mod.liver_evidence_frame(ref_rows, preds)
    assert list(frame.patient_id) == ["a", "b", "c", "d"]
    assert frame.y_pred.iloc[0] == 1490.0
    assert all(math.isnan(v) for v in frame.y_pred.iloc[1:])
    assert list(frame.abstention.iloc[1:]) == ["acquisition", "upstream:input", "sem linha"]
    assert "pred_above_threshold" not in frame.columns
