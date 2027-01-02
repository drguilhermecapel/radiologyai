"""Partes sem rede, sem dados e sem pesos de ``scripts/predict_mr_mslesseg.py``."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_mr_mslesseg", ROOT / "scripts/predict_mr_mslesseg.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

_ROOT = "MSLesSeg Dataset"


def _info(name: str, size: int = 10, crc: int = 0xABC) -> SimpleNamespace:
    return SimpleNamespace(filename=name, file_size=size, CRC=crc)


def test_parse_member_train_test_and_noise():
    assert mod.parse_member(f"{_ROOT}/train/P1/T2/P1_T2_FLAIR.nii.gz") == ("train", 1, 2, "FLAIR")
    assert mod.parse_member(f"{_ROOT}/test/P54/P54_MASK.nii.gz") == ("test", 54, 1, "MASK")
    assert mod.parse_member(f"{_ROOT}/train/P1/T2/P2_T2_FLAIR.nii.gz") is None  # paciente trocado
    assert mod.parse_member(f"{_ROOT}/train/P1/T2/P1_T1_FLAIR.nii.gz") is None  # tempo trocado
    assert mod.parse_member(f"{_ROOT}/info_dataset/clinical_data.csv") is None
    assert mod.parse_member(f"__MACOSX/{_ROOT}/test/P54/._P54_MASK.nii.gz") is None


def test_select_rows_first_timepoint_without_fallback():
    infos = [
        _info(f"{_ROOT}/train/P2/T1/P2_T1_FLAIR.nii.gz", 100),
        _info(f"{_ROOT}/train/P2/T1/P2_T1_T1.nii.gz"),
        _info(f"{_ROOT}/train/P2/T1/P2_T1_MASK.nii.gz", 5),
        _info(f"{_ROOT}/train/P2/T2/P2_T2_FLAIR.nii.gz"),
        _info(f"{_ROOT}/train/P2/T2/P2_T2_T1.nii.gz"),
        _info(f"{_ROOT}/train/P2/T2/P2_T2_MASK.nii.gz"),
        # P3: primeiro tempo sem máscara; o segundo completo NÃO substitui
        _info(f"{_ROOT}/train/P3/T1/P3_T1_FLAIR.nii.gz"),
        _info(f"{_ROOT}/train/P3/T1/P3_T1_T1.nii.gz"),
        _info(f"{_ROOT}/train/P3/T2/P3_T2_FLAIR.nii.gz"),
        _info(f"{_ROOT}/train/P3/T2/P3_T2_T1.nii.gz"),
        _info(f"{_ROOT}/train/P3/T2/P3_T2_MASK.nii.gz"),
        _info(f"{_ROOT}/test/P54/P54_FLAIR.nii.gz"),
        _info(f"{_ROOT}/test/P54/P54_T1.nii.gz"),
        _info(f"{_ROOT}/test/P54/P54_T2.nii.gz"),
        _info(f"{_ROOT}/test/P54/P54_MASK.nii.gz"),
    ]
    rows = mod.select_rows(infos)
    assert [r["patient_id"] for r in rows] == ["P2", "P3", "P54"]
    p2, p3, p54 = rows
    assert (p2["timepoint"], p2["n_timepoints"], p2["complete"]) == ("T1", 2, True)
    assert p2["flair_bytes"] == 100
    assert p2["mask_member"].endswith("P2_T1_MASK.nii.gz")
    assert p2["flair_crc32"] == "00000abc"
    assert (p3["timepoint"], p3["complete"], p3["mask_member"]) == ("T1", False, "")
    assert (p54["split"], p54["timepoint"], p54["complete"]) == ("test", "T1", True)


def test_lesion_reference_volume_geometry_and_binarity():
    affine = np.diag([-1.0, 1.0, 2.0, 1.0])  # 2 mm3 por voxel
    mask = np.zeros((6, 6, 6), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    same = ((6, 6, 6), affine)
    ref = mod.lesion_reference(mask, affine, same, same)
    assert ref["status"] == "eligible"
    assert ref["voxels"] == 8
    assert ref["volume_ml"] == pytest.approx(8 * 2 / 1000)
    assert not ref["empty"]
    empty = mod.lesion_reference(np.zeros_like(mask), affine, same, same)
    assert (empty["status"], empty["empty"], empty["volume_ml"]) == ("eligible", True, 0.0)
    shifted = affine.copy()
    shifted[0, 3] = 1.0
    assert mod.lesion_reference(mask, affine, same, ((6, 6, 6), shifted))["status"] == "geometry"
    assert mod.lesion_reference(mask, affine, ((6, 6, 5), affine), same)["status"] == "geometry"
    mask[4, 4, 4] = 2
    assert mod.lesion_reference(mask, affine, same, same)["status"] == "nonbinary"


def test_evidence_frame_abstentions_are_nan_and_only_eligible():
    pytest.importorskip("pandas")
    ref_rows = [
        {"patient_id": "P1", "split": "train", "timepoint": "T1", "status": "eligible",
         "volume_ml": 12.0, "empty": False},
        {"patient_id": "P2", "split": "train", "timepoint": "T1", "status": "eligible",
         "volume_ml": 3.0, "empty": False},
        {"patient_id": "P54", "split": "test", "timepoint": "T1", "status": "eligible",
         "volume_ml": 0.0, "empty": True},
        {"patient_id": "P55", "split": "test", "timepoint": "T1", "status": "eligible",
         "volume_ml": 7.0, "empty": False},
        {"patient_id": "P56", "split": "test", "timepoint": "T1", "status": "incomplete"},
    ]  # fmt: skip
    preds = {
        "P1": {"white_matter_lesion_volume_ml": 11.5, "abstention": None},
        "P2": {"abstention": "acquisition"},
        "P54": {"stage": "run", "error": "LSTAIRunError: x"},
    }
    frame = mod.evidence_frame(ref_rows, preds)
    assert list(frame.patient_id) == ["P1", "P2", "P54", "P55"]
    assert frame.y_pred.iloc[0] == 11.5
    assert all(math.isnan(v) for v in frame.y_pred.iloc[1:])
    assert frame.abstention.isna().iloc[0]
    assert list(frame.abstention.iloc[1:]) == ["acquisition", "LSTAIRunError: x", "sem linha"]
    assert frame.reference_empty.tolist() == [False, False, True, False]
    assert "threshold" not in " ".join(frame.columns)  # item só de medida (REQ-134)


def test_stripped_gate_constants_match_manifest():
    from radiologyai.analysis.manifest import load_manifest
    from radiologyai.analysis.registry import PACKAGE_MANIFEST_DIR

    cfg = load_manifest(PACKAGE_MANIFEST_DIR / "lst-ai.yaml")[0].config
    assert cfg["stripped_max_nonzero_ml"] == mod.STRIPPED_MAX_ML
    assert cfg["stripped_caudal_face_max_cm2"] == mod.STRIPPED_CAUDAL_MAX_CM2
    assert cfg["stripped_axis_min_abs_cos"] == mod.STRIPPED_AXIS_MIN_COS


def test_clinical_ages_by_patient_and_timepoint_with_decimal_comma(tmp_path):
    table = tmp_path / "clinical_data.csv"
    table.write_text(
        "\ufeffPatient;Timepoint;Age;Sex;\nP1;T1;28,09;F;\nP1;T2;28,51;F;\nP2;T1;;M;\n",
        "utf-8",
    )
    assert mod.clinical_ages(table) == {("P1", "T1"): 28.09, ("P1", "T2"): 28.51}
