"""Partes sem rede, sem dados e sem pesos de ``scripts/predict_mr_openswisshcc.py``."""

from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_mr_openswisshcc", ROOT / "scripts/predict_mr_openswisshcc.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

_D = "derivatives/manual_lesion_annotations/sub-007/dyn/"
_S = "derivatives/manual_lesion_annotations_second_reader/sub-007/dyn/"


def _member(zname: str, member: str, crc: str = "00000001") -> dict[str, str]:
    return {"zip": zname, "member": member, "bytes": "100", "crc32": crc}


def test_parse_mask_arterial_only_and_reader_from_folder():
    name = f"{_D}sub-007_acq-water_phase-arterial-TTC-3_T1w-L2_seg.nii.gz"
    assert mod.parse_mask(name) == ("sub-007", "arterial-TTC-3", 2, "first")
    single = f"{_D}sub-007_acq-water_phase-arterial_T1w-L1_seg.nii.gz"
    assert mod.parse_mask(single) == ("sub-007", "arterial", 1, "first")
    second = f"{_S}sub-007_acq-water_phase-arterial-TTC-1_T1w-L1_seg.nii.gz"
    assert mod.parse_mask(second) == ("sub-007", "arterial-TTC-1", 1, "second")
    assert mod.parse_mask(f"{_D}sub-007_acq-water_phase-venous_T1w-L1_seg.nii.gz") is None
    assert mod.parse_mask(f"{_D}sub-007_acq-inphase_phase-arterial_T1w-L1_seg.nii.gz") is None
    auto = "derivatives/automated_liver_annotations/sub-007_acq-water_phase-arterial_T1w-L1_seg"
    assert mod.parse_mask(auto + ".nii.gz") is None
    assert (
        mod.parse_mask(f"__MACOSX/{_D}._sub-007_acq-water_phase-arterial_T1w-L1_seg.nii.gz") is None
    )


def test_choose_phase_majority_then_lowest_subphase():
    assert mod.choose_phase(["arterial-TTC-3", "arterial-TTC-3", "arterial-TTC-1"]) == (
        "arterial-TTC-3"
    )
    assert mod.choose_phase(["arterial-TTC-3", "arterial-TTC-2"]) == "arterial-TTC-2"
    assert mod.choose_phase(["arterial"]) == "arterial"
    assert mod.ttc_index("arterial") == 0
    assert mod.ttc_index("arterial-TTC-2") == 2


def test_choose_phase_prefers_the_readers_subphase_when_masked():
    phases = ["arterial-TTC-2", "arterial-TTC-3"]  # a mesma lesão em duas subfases
    assert mod.choose_phase(phases) == "arterial-TTC-2"  # sem a escolha dos leitores
    assert mod.choose_phase(phases, ["arterial-TTC-3"]) == "arterial-TTC-3"
    # escolha dos leitores sem máscara naquela subfase: volta à maioria
    assert mod.choose_phase(phases, ["arterial-TTC-1"]) == "arterial-TTC-2"


def test_pick_lesion_masks_one_per_lesion_from_the_input_phase():
    masks = [
        ("arterial-TTC-1", 1, "a"),
        ("arterial-TTC-3", 1, "b"),
        ("arterial-TTC-2", 2, "c"),
        ("arterial-TTC-1", 2, "d"),
    ]
    got = mod.pick_lesion_masks(masks, "arterial-TTC-3")
    assert [(m[1], m[2]) for m in got] == [(1, "b"), (2, "d")]  # L2: menor TTC


def test_readers_ttc_reads_participants_codes():
    rows = [
        {"ID": "sub-001", "Lesion index": "1", "Arterial phase TTC selection": "3"},
        {"ID": "sub-001", "Lesion index": "2", "Arterial phase TTC selection": "0"},
        {"ID": "sub-002", "Lesion index": "1", "Arterial phase TTC selection": "4"},
        {"ID": "sub-003", "Lesion index": "", "Arterial phase TTC selection": ""},
    ]
    assert mod.readers_ttc(rows) == {"sub-001": ["arterial-TTC-3"], "sub-002": ["arterial"]}


def test_image_member_pattern_matches_water_image_of_the_phase_only():
    pat = mod.image_member_pattern("sub-007", "arterial-TTC-3")
    base = "sub-001-sub-044/sub-007/dyn/sub-007_acq-{}_phase-{}_T1w.nii.gz"
    assert pat.search(base.format("water", "arterial-TTC-3"))
    assert not pat.search(base.format("inphase", "arterial-TTC-3"))
    assert not pat.search(base.format("water", "arterial-TTC-1"))
    assert not pat.search(base.format("water", "arterial-TTC-3").replace(".nii.gz", ".json"))
    single = mod.image_member_pattern("sub-007", "arterial")
    assert single.search(base.format("water", "arterial"))
    assert not single.search(base.format("water", "arterial-TTC-1"))


def test_select_rows_one_exam_per_patient_with_arterial_masks():
    masks = [
        f"{_D}sub-007_acq-water_phase-arterial-TTC-3_T1w-L1_seg.nii.gz",
        f"{_D}sub-007_acq-water_phase-arterial-TTC-3_T1w-L2_seg.nii.gz",
        f"{_D}sub-007_acq-water_phase-arterial-TTC-1_T1w-L3_seg.nii.gz",
        f"{_D}sub-007_acq-water_phase-venous_T1w-L4_seg.nii.gz",
        f"{_S}sub-007_acq-water_phase-arterial-TTC-3_T1w-L1_seg.nii.gz",
        "derivatives/manual_lesion_annotations/sub-009/dyn/"
        "sub-009_acq-water_phase-venous_T1w-L1_seg.nii.gz",
    ]
    img = "sub-001-sub-044/sub-007/dyn/sub-007_acq-water_phase-arterial-TTC-3_T1w.nii.gz"
    members = [
        _member("a.zip", img),
        _member("a.zip", img.replace("TTC-3", "TTC-1")),
        _member("b.zip", img),  # mesmo paciente na fronteira de dois zips, mesmo CRC
    ]
    rows = mod.select_rows(masks, members)
    assert [r["patient_id"] for r in rows] == ["sub-007"]  # sub-009 sem máscara arterial
    row = rows[0]
    assert row["phase"] == "arterial-TTC-3"
    assert (row["n_masks"], row["n_masks_other_phase"]) == (3, 1)
    assert row["lesions"] == "1,2,3"
    assert row["image_member"] == img
    assert row["second_reader_members"].count(";") == 0
    assert "venous" not in row["mask_members"]


def test_select_rows_refuses_different_content_across_zips():
    masks = [f"{_D}sub-007_acq-water_phase-arterial_T1w-L1_seg.nii.gz"]
    img = "x/sub-007/dyn/sub-007_acq-water_phase-arterial_T1w.nii.gz"
    with pytest.raises(SystemExit, match="conteúdo diferente"):
        mod.select_rows(masks, [_member("a.zip", img, "1"), _member("b.zip", img, "2")])
    rows = mod.select_rows(masks, [])
    assert rows[0]["image_member"] == ""  # sem imagem: reference marca no_input


def test_union_mask_ok_geometry_and_nonbinary():
    aff = np.eye(4)
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    a[0, 0, 0] = 1
    b = np.zeros((4, 4, 3), dtype=np.uint8)
    b[1, 1, 1] = 1
    ok = mod.union_mask([(a, aff), (b, aff)], (4, 4, 3), aff)
    assert ok["status"] == "ok"
    assert int(ok["mask"].sum()) == 2
    shifted = aff.copy()
    shifted[0, 3] = 0.5
    assert mod.union_mask([(a, shifted)], (4, 4, 3), aff)["status"] == "geometry"
    assert mod.union_mask([(a[:3], aff)], (4, 4, 3), aff)["status"] == "geometry"
    c = a.copy()
    c[2, 2, 2] = 2
    assert mod.union_mask([(c, aff)], (4, 4, 3), aff)["status"] == "nonbinary"


def test_mark_duplicates_removes_every_patient_of_a_repeated_image():
    rows = [
        {"patient_id": "A", "status": "eligible", "input_data_sha256": "x"},
        {"patient_id": "B", "status": "eligible", "input_data_sha256": "x"},
        {"patient_id": "C", "status": "eligible", "input_data_sha256": "y"},
        {"patient_id": "D", "status": "no_input"},
    ]
    assert mod.mark_duplicates(rows) == 2
    assert [r["status"] for r in rows] == [
        "duplicate_image",
        "duplicate_image",
        "eligible",
        "no_input",
    ]
    assert rows[0]["duplicate_of"] == ["B"]


def test_nnunet_geometry_reorients_to_ras_and_reverses_axes():
    ras = np.diag([1.2, 1.2, 3.0, 1.0])
    assert mod.nnunet_geometry([320, 260, 72], ras) == ([72, 260, 320], [3.0, 1.2, 1.2])
    swapped = np.array(
        [[0.0, -0.9, 0.0, 0.0], [-0.8, 0.0, 0.0, 0.0], [0.0, 0.0, -7.5, 0.0], [0, 0, 0, 1.0]]
    )
    assert mod.nnunet_geometry([256, 200, 30], swapped) == ([30, 256, 200], [7.5, 0.8, 0.9])


def test_fingerprint_candidates_need_equal_spacing_and_fitting_crop():
    fp = {
        "spacings": [[3.0, 1.2, 1.2], [3.0, 1.2, 1.2], [1.0, 1.2, 1.2], [3.0, 1.2, 1.2004]],
        "shapes_after_crop": [[70, 200, 220], [73, 200, 220], [70, 200, 220], [60, 150, 150]],
    }
    assert mod.fingerprint_candidates([72, 260, 320], [3.0, 1.2, 1.2], fp) == [0, 3]


def test_score_case_rules_dice_zero_for_missing_and_secondaries():
    ref = np.zeros((6, 6, 6), dtype=bool)
    ref[1:3, 1:3, 1:3] = True
    ref[4, 4, 4] = True
    missing = mod.score_case(None, ref, ref, {"error": "boom"})
    assert missing == {"dice": 0.0, "status": "error", "dice_reader2": 0.0}
    abst = mod.score_case(None, ref, None, {"abstention": "upstream:body_part"})
    assert abst["status"] == "abstained"
    assert abst["dice_reader2"] is None
    empty = mod.score_case(np.zeros_like(ref), ref, None, {})
    assert (empty["dice"], empty["status"]) == (0.0, "empty_prediction")
    pred = ref.copy()
    pred[4, 4, 4] = False
    pred[0, 5, 5] = True
    got = mod.score_case(pred, ref, ref, {})
    assert got["dice"] == pytest.approx(2 * 8 / (9 + 9))
    assert got["dice_reader2"] == pytest.approx(got["dice"])
    assert got["ref_lesions"] == 2
    assert got["ref_lesions_detected"] == 1
    assert got["pred_components_false_positive"] == 1
    with pytest.raises(SystemExit, match="predição"):
        mod.score_case(pred[:5], ref, None, {})


def test_volume_tertile_uses_frozen_cuts():
    assert [mod.volume_tertile(v, [10.0, 50.0]) for v in (5.0, 10.0, 11.0, 80.0)] == [1, 1, 2, 3]


def test_range_file_reads_a_zip_member_through_blocks(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a/b.txt", b"x" * 5000 + b"fim")
    blob = buf.getvalue()
    remote = mod.RangeFile("https://example.invalid/z", size=len(blob), block=512)
    monkeypatch.setattr(remote, "_get", lambda start, end: blob[start : end + 1])
    with zipfile.ZipFile(remote) as z:
        assert z.read("a/b.txt").endswith(b"fim")  # CRC-32 conferido pelo zipfile


def test_mr_normalized_uses_image_percentiles():
    vol = np.linspace(0.0, 5000.0, 1000, dtype=np.float32).reshape(10, 10, 10)
    out = mod.mr_normalized(vol)
    assert out.min() == 0.0
    assert out.max() == pytest.approx(mod.MR_SCALE)
    assert np.allclose(mod.mr_normalized(vol * 3.0 + 100.0), out, atol=1e-2)  # invariante
    assert not mod.mr_normalized(np.ones((4, 4, 4))).any()


def test_positive_control_passes_on_a_structured_synthetic_mr():
    nib = pytest.importorskip("nibabel")
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(64, 64, 40)).astype(np.float32)
    vol[20:40, 10:50, 5:35] += 4.0
    img = nib.Nifti1Image(vol, np.diag([1.5, 1.5, 3.0, 1.0]))
    assert mod.positive_control(img) >= 0.6


def test_plan_counts_frozen_before_inference():
    assert mod.PLAN_COUNTS
    assert set(mod.PLAN_COUNTS) == set(mod.STATUSES)
    assert mod.PLAN_COUNTS["eligible"] >= 30  # min_positive do protocolo
