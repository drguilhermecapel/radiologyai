"""Partes sem rede, sem dados e sem pesos de ``scripts/predict_mr_waw_glioma.py``."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from radiologyai.evidence.leakage import assess_leakage
from radiologyai.evidence.plan import load_plan

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "predict_mr_waw_glioma", ROOT / "scripts/predict_mr_waw_glioma.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

BRATS_AFFINE = [[-1.0, 0, 0, 0], [0, -1.0, 0, 239.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]


def _inputs(shape=mod.GRID, affine=BRATS_AFFINE, seqs=mod.SEQUENCES):
    return {s: (list(shape), affine) for s in seqs}


def _labels() -> np.ndarray:
    arr = np.zeros(mod.GRID, dtype=np.uint8)
    arr[10:20, 10:20, 10:20] = 2  # 1000 voxels de anormalidade FLAIR
    arr[12:17, 12:17, 12:17] = 3  # 125 de realce
    arr[13:15, 13:15, 13:15] = 1  # 8 de necrose
    return arr


def test_parse_members():
    assert mod.parse_mask_member("preop_masks/13/13_0_tumor_mask_pre.nii.gz") == ("13", 0)
    assert mod.parse_mask_member("preop_masks/13/14_0_tumor_mask_pre.nii.gz") is None
    assert mod.parse_mask_member("preop_masks/preop_masks_metadata.xlsx") is None
    assert mod.parse_image_name("100_0_brain_t1c.nii.gz") == ("100", 0, "t1c")
    assert mod.parse_image_name("x/100/100_1_brain_t2f.nii.gz") == ("100", 1, "t2f")
    assert mod.parse_image_name("x/101/100_1_brain_t2f.nii.gz") is None
    assert mod.parse_image_name("100_0_brain_t1ce.nii.gz") is None  # T1 precoce não é entrada
    assert mod.parse_image_name("100_0_brain_adc.nii.gz") is None


def test_select_rows_lowest_exam_without_fallback():
    masks = [
        "preop_masks/7/7_1_tumor_mask_pre.nii.gz",
        "preop_masks/7/7_0_tumor_mask_pre.nii.gz",
        "preop_masks/12/12_0_tumor_mask_pre.nii.gz",
    ]
    images = [f"7_0_brain_{s}.nii.gz" for s in mod.SEQUENCES] + [
        f"7_1_brain_{s}.nii.gz" for s in mod.SEQUENCES
    ]
    images += ["12_0_brain_t1c.nii.gz", "12_0_brain_t1n.nii.gz", "12_0_brain_t2w.nii.gz"]
    rows = mod.select_rows(masks, images)
    assert [r["patient_id"] for r in rows] == ["7", "12"]
    assert rows[0]["exam"] == 0
    assert rows[0]["n_preop_masks"] == 2
    assert rows[0]["complete"]
    assert rows[1]["complete"] is False
    assert rows[1]["sequences"] == "t1c;t1n;t2w"


def test_region_masks_follow_brats_convention_and_drop_resection_bed():
    arr = np.array([0, 1, 2, 3, 4])
    got = {k: v.tolist() for k, v in mod.region_masks(arr).items()}
    assert got == {
        "WT": [False, True, True, True, False],
        "TC": [False, True, False, True, False],
        "ET": [False, False, False, True, False],
    }


def test_classify_threshold():
    assert mod.classify(0.0, 0) == "absent"
    assert mod.classify(0.099, 99) == "indeterminate"
    assert mod.classify(0.1, 100) == "present"


def test_reference_facts_volumes_and_status():
    facts = mod.reference_facts(_labels(), BRATS_AFFINE, _inputs())
    assert facts["status"] == "eligible"
    assert facts["labels"] == [1, 2, 3]
    assert facts["wt_ml"] == pytest.approx(1.0)
    assert facts["tc_ml"] == pytest.approx(0.125)
    assert facts["et_ml"] == pytest.approx(0.125 - 0.008)
    assert (facts["wt_class"], facts["tc_class"], facts["et_class"]) == ("present",) * 3


def test_reference_facts_rejections():
    shifted = [row[:] for row in BRATS_AFFINE]
    shifted[1][3] = 238.0
    assert mod.reference_facts(_labels(), BRATS_AFFINE, _inputs(affine=shifted))["status"] == (
        "geometry"
    )
    assert mod.reference_facts(_labels(), BRATS_AFFINE, _inputs(shape=(240, 240, 160)))[
        "status"
    ] == ("geometry")
    odd = _labels()
    odd[0, 0, 0] = 7
    assert mod.reference_facts(odd, BRATS_AFFINE, _inputs())["status"] == "nonstandard"
    partial = _inputs(seqs=("t1c", "t1n", "t2w"))
    assert mod.reference_facts(_labels(), BRATS_AFFINE, partial)["status"] == "incomplete"


def test_region_counts_and_tertiles():
    rows = [
        {"status": "eligible", "wt_class": "present", "tc_class": "absent", "et_class": "absent"},
        {"status": "eligible", "wt_class": "present", "tc_class": "present", "et_class": "present"},
        {"status": "geometry", "wt_class": "present", "tc_class": "present", "et_class": "present"},
    ]
    counts = mod.region_counts(rows)
    assert counts["WT"] == {"present": 2, "absent": 0, "indeterminate": 0}
    assert counts["TC"] == {"present": 1, "absent": 1, "indeterminate": 0}
    edges = mod.tertile_edges([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert edges == [2.667, 4.333]
    assert [mod.tertile(v, edges) for v in (1.0, 2.667, 3.0, 6.0)] == [1, 1, 2, 3]


def test_dice_and_status():
    a = np.array([1, 1, 0, 0], dtype=bool)
    b = np.array([1, 0, 1, 0], dtype=bool)
    assert mod.dice(a, b) == pytest.approx(0.5)
    assert math.isnan(mod.dice(np.zeros(3, bool), np.zeros(3, bool)))
    assert mod.case_status({"error": "x", "stage": "loader"}, None) == "loader_refused"
    assert mod.case_status({"error": "x", "stage": "run"}, None) == "error"
    assert mod.case_status({"abstention": "ood"}, None) == "abstained"
    assert mod.case_status({}, None) == "no_row"
    assert mod.case_status({}, np.zeros(3, bool)) == "empty_prediction"
    assert mod.case_status({}, a) == "ok"


def _facts(cls: str = "present") -> dict:
    return {
        "patient_id": "5",
        "exam": 0,
        "voxel_ml": 0.001,
        "field_strength": "3T",
        "tc_class": cls,
        "tc_ml": 0.002,
    }


def test_region_record_counts_failures_as_zero():
    ref = np.array([1, 1, 0, 0], dtype=bool)
    ok = mod.region_record("TC", _facts(), {}, np.array([1, 0, 0, 0], bool), ref)
    assert ok["image_id"] == "5_0"
    assert ok["dice"] == pytest.approx(2 / 3)
    assert ok["pred_ml"] == pytest.approx(0.001)
    assert mod.region_record("TC", _facts(), {"abstention": "x"}, None, ref)["dice"] == 0.0
    assert mod.region_record("TC", _facts(), {"error": "x"}, None, ref)["dice"] == 0.0
    empty = mod.region_record("TC", _facts(), {}, np.zeros(4, bool), ref)
    assert empty["dice"] == 0.0
    assert empty["status"] == "empty_prediction"


def test_region_record_outside_population_has_no_dice():
    rec = mod.region_record("TC", _facts("absent"), {}, np.array([0, 1], bool), np.zeros(2, bool))
    assert "dice" not in rec
    assert rec["pred_ml"] == pytest.approx(0.001)
    with pytest.raises(SystemExit, match="vazia"):
        mod.region_record("TC", _facts(), {}, None, np.zeros(2, bool))


def test_regions_from_labelmaps():
    lm = SimpleNamespace(array=np.array([0, 1, 2, 3]), labels={1: "TC", 2: "WT", 3: "ET"})
    wt_extra = SimpleNamespace(array=np.array([1, 0, 0, 0]), labels={1: "WT"})
    got = mod.regions_from_labelmaps([lm, wt_extra])
    assert got["WT"].tolist() == [True, False, True, False]
    assert got["TC"].tolist() == [False, True, False, False]
    with pytest.raises(RuntimeError, match="ET"):
        mod.regions_from_labelmaps([SimpleNamespace(array=np.zeros(2), labels={1: "WT", 2: "TC"})])


def test_to_product_grid_transposes():
    arr = np.zeros((2, 3, 4))
    assert mod.to_product_grid(arr).shape == (4, 3, 2)


def test_plan_preregisters_three_regions_without_known_leakage():
    jobs = {j.id: j for j in load_plan().jobs if j.dataset_id == "waw-glioma"}
    assert set(jobs) == {f"monai-brats@waw-glioma#{r}" for r in mod.REGIONS}
    for region in mod.REGIONS:
        job = jobs[f"monai-brats@waw-glioma#{region}"]
        assert job.status in {"pending", "measure"}
        assert (job.endpoint, job.dice_column, job.label) == ("segmentation", "dice", region)
        assert job.condition_id == "mr.glioma_segmentation"
        assert job.predictions == f"monai-brats/waw-glioma/evidence_{region.lower()}.parquet"
        assert str(mod.PLAN_REGIONS[region]["present"]) in " ".join(job.caveats)
        assert assess_leakage(job.dataset_id, job.training_data)[0] == "none"
    assert mod.PLAN_STATUS["eligible"] == 152


def test_clinical_ages_semicolon_table_skips_missing(tmp_path):
    table = tmp_path / "clinical.csv"
    table.write_text("id;mri_preop;age;female\n873;1;63;0\n740;1;-;1\n801;1;37.5;1\n", "utf-8")
    assert mod.clinical_ages(table) == {"873": 63.0, "801": 37.5}
