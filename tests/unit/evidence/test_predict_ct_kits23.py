"""Partes sem rede nem pesos de ``scripts/predict_ct_kits23.py``."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_ct_kits23", ROOT / "scripts/predict_ct_kits23.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

# afim no estilo do KiTS23: permutação IPL, eixo 0 do arranjo = cortes axiais
KITS_AFFINE = np.array(
    [
        [0.0, 0.0, -0.8, 0.0],
        [0.0, -0.8, 0.0, 0.0],
        [-2.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def _save(arr, affine, path, dtype=None):
    img = nib.Nifti1Image(arr if dtype is None else arr.astype(dtype), affine)
    img.set_sform(affine, code=2)
    img.set_qform(None, code=0)
    nib.save(img, str(path))
    return path


def _sel(case, arr, affine=KITS_AFFINE):
    return {
        "case_id": case,
        "image_shape": json.dumps(list(arr.shape)),
        "image_affine": json.dumps(np.asarray(affine).tolist()),
    }


def _labels():
    lab = np.zeros((6, 8, 10), dtype=np.uint8)
    lab[1:5, 1:7, 1:9] = mod.LABEL_KIDNEY
    lab[2, 2, 2] = mod.LABEL_CYST  # cisto A: dois voxels ligados só pela diagonal (26)
    lab[3, 3, 3] = mod.LABEL_CYST
    lab[2:4, 5:7, 6:8] = mod.LABEL_CYST  # cisto B: 8 voxels
    lab[4, 1:3, 7:9] = mod.LABEL_TUMOR  # 4 voxels de tumor
    return lab


def test_header_from_gz_prefix_reads_kits_like_header(tmp_path):
    vol = np.random.default_rng(0).normal(size=(30, 16, 16))  # float64, como as TC do KiTS23
    path = _save(vol, KITS_AFFINE, tmp_path / "img.nii.gz")
    head = mod.header_from_gz_prefix(path.read_bytes()[:16384])
    assert head["shape"] == [30, 16, 16]
    assert head["dtype"] == "float64"
    assert head["sform_code"] == 2
    assert np.allclose(head["affine"], KITS_AFFINE)


def test_reference_case_builds_cyst_mask_on_product_grid(tmp_path):
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.types import Modality

    lab = _labels()
    seg = _save(lab, KITS_AFFINE, tmp_path / "seg.nii.gz")
    masks, facts = mod.reference_case(seg, _sel("case_00007", lab))
    # mesma grade que o carregador do produto dá à TC (mesma forma e afim do cabeçalho)
    image = _save(lab.astype(np.int16) * 10, KITS_AFFINE, tmp_path / "img.nii.gz")
    assert load_nifti(image, modality=Modality.CT).pixels.shape == masks["ref"].shape
    assert masks["ref"].shape == (10, 8, 6)
    assert np.array_equal(masks["ref"], np.transpose(lab == 3, (2, 1, 0)))
    assert np.array_equal(masks["tumor"], np.transpose(lab == 2, (2, 1, 0)))
    voxel_ml = 0.8 * 0.8 * 2.5 / 1000
    assert facts["voxel_ml"] == pytest.approx(voxel_ml)
    assert facts["cyst_voxels"] == 10
    assert facts["cyst_ml"] == pytest.approx(10 * voxel_ml)
    assert facts["n_cyst_components"] == 2  # conectividade 26 junta o par diagonal
    assert facts["cyst_component_ml"] == [round(8 * voxel_ml, 4), round(2 * voxel_ml, 4)]
    assert facts["tumor_voxels"] == 4
    assert facts["block"] == "0-299"
    assert facts["ref_class"] == "indeterminate"  # 0,016 mL < 0,1 mL


def test_reference_case_refuses_grid_or_label_mismatch(tmp_path):
    lab = _labels()
    seg = _save(lab, KITS_AFFINE, tmp_path / "seg.nii.gz")
    other = KITS_AFFINE.copy()
    other[2, 0] = -5.0
    with pytest.raises(SystemExit):
        mod.reference_case(seg, _sel("case_00001", lab, other))
    with pytest.raises(SystemExit):
        mod.reference_case(seg, _sel("case_00001", lab[:5]))
    bad = lab.copy()
    bad[0, 0, 0] = 4
    seg_bad = _save(bad, KITS_AFFINE, tmp_path / "bad.nii.gz")
    with pytest.raises(SystemExit):
        mod.reference_case(seg_bad, _sel("case_00001", bad))


def test_classify_population_and_blocks():
    assert mod.classify(0, 0.0) == "no_cyst"
    assert mod.classify(3, 0.0999) == "indeterminate"
    assert mod.classify(3, 0.1) == "cyst"
    rows = [{"ref_class": c} for c in ("cyst", "cyst", "no_cyst", "indeterminate")]
    assert mod.population_counts(rows) == {"cyst": 2, "no_cyst": 1, "indeterminate": 1}
    assert mod.block("case_00299") == "0-299"
    assert mod.block("case_00400") == "400-588"
    assert len(mod.CASE_NUMBERS) == mod.N_EXPECTED == 489


def test_volume_tertiles():
    edges = mod.tertile_edges([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert edges == pytest.approx([2.6666667, 4.3333333])
    assert [mod.tertile(v, edges) for v in (1.0, edges[0], 3.0, edges[1], 6.0)] == [1, 1, 2, 2, 3]


def test_fp_split_and_detection_columns():
    ref = np.zeros((10, 10, 10), dtype=bool)
    tumor = np.zeros_like(ref)
    ref[1:3, 1:3, 1:3] = True
    tumor[6:9, 6:9, 6:9] = True
    pred = np.zeros_like(ref)
    pred[2, 2, 2] = True  # acerta o cisto
    pred[8, 8, 8] = True  # falso positivo dentro do tumor
    pred[0, 9, 0] = True  # falso positivo fora
    pred[0, 9, 9] = True  # outro fora
    assert mod.fp_split(pred, ref, tumor) == {
        "pred_fp_components_in_tumor": 1,
        "pred_fp_components_outside_tumor": 2,
    }
    det = mod.detection_columns(pred, tumor, voxel_ml=0.04)
    assert det["pred_mask_ml"] == pytest.approx(0.16)
    assert det["pred_mask_ml_excl_tumor"] == pytest.approx(0.12)
    assert det["pred_positive"] is True
    assert det["pred_positive_excl_tumor"] is True
    det = mod.detection_columns(pred, tumor, voxel_ml=0.03)
    assert det["pred_positive"] is True  # 0,12 mL
    assert det["pred_positive_excl_tumor"] is False  # 0,09 mL sem o voxel no tumor
    assert mod.detection_columns(None, tumor, 0.03)["pred_positive"] is None


def _write_case(out, case, ref, tumor, pred=None):
    (out / "reference").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "reference" / f"{case}.npz",
        ref=np.packbits(ref),
        tumor=np.packbits(tumor),
        kidney=np.packbits(np.zeros_like(ref)),
        shape=ref.shape,
    )
    if pred is not None:
        (out / "masks").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "masks" / f"{case}.npz", pred=np.packbits(pred), shape=ref.shape)


def test_case_record_dice_secondaries_and_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "OUT", tmp_path)
    ref = np.zeros((8, 8, 8), dtype=bool)
    ref[1:3, 1:3, 1:3] = True  # cisto 1 (8 voxels), detectado
    ref[5, 5, 5] = True  # cisto 2, perdido
    tumor = np.zeros_like(ref)
    tumor[6:8, 0:2, 0:2] = True
    pred = np.zeros_like(ref)
    pred[1:3, 1:3, 1:3] = True
    pred[7, 0, 0] = True  # FP no tumor
    facts = {"ref_class": "cyst", "block": "400-588", "cyst_ml": 0.9, "voxel_ml": 0.1}
    facts["n_cyst_components"] = 2
    edges = [0.5, 2.0]
    _write_case(tmp_path, "case_00401", ref, tumor, pred)
    rec = mod.case_record("case_00401", {"kidney_cyst_volume_ml": 0.9}, facts, edges)
    assert rec["status"] == "ok"
    assert rec["dice"] == pytest.approx(2 * 8 / (9 + 9))
    assert rec["volume_tertile"] == 2
    assert rec["ref_lesions"] == 2
    assert rec["ref_lesions_detected"] == 1
    assert rec["pred_components_false_positive"] == 1
    assert rec["pred_fp_components_in_tumor"] == 1
    assert rec["pred_fp_components_outside_tumor"] == 0
    assert rec["pred_positive_excl_tumor"] is True
    assert rec["patient_id"] == rec["image_id"] == "case_00401"
    assert rec["infra_rerun"] is False

    _write_case(tmp_path, "case_00402", ref, tumor)
    err = mod.case_record("case_00402", {"error": "boom", "stage": "run"}, facts, edges)
    assert (err["dice"], err["status"], err["ref_lesions_detected"]) == (0.0, "error", 0)
    lr = mod.case_record("case_00402", {"error": "x", "stage": "loader"}, facts, edges)
    assert (lr["dice"], lr["status"]) == (0.0, "loader_refused")
    ab = mod.case_record("case_00402", {"applicable": False}, facts, edges)
    assert (ab["dice"], ab["status"]) == (0.0, "abstained")
    _write_case(tmp_path, "case_00403", ref, tumor, np.zeros_like(ref))
    em = mod.case_record("case_00403", {"applicable": True}, facts, edges)
    assert (em["dice"], em["status"]) == (0.0, "empty_prediction")

    neg = dict(facts, ref_class="no_cyst")
    _write_case(tmp_path, "case_00010", np.zeros_like(ref), tumor, pred)
    rn = mod.case_record("case_00010", {"applicable": True}, neg, edges)
    assert "dice" not in rn
    assert rn["pred_positive"] is True
    assert rn["pred_mask_ml"] == pytest.approx(0.9)


def test_pending_and_predict_order(tmp_path):
    sel = [{"case_id": c} for c in ("case_00000", "case_00001", "case_00002", "case_00003")]
    ref = {
        "rows": [
            {"case_id": "case_00000", "ref_class": "no_cyst"},
            {"case_id": "case_00001", "ref_class": "cyst"},
            {"case_id": "case_00002", "ref_class": "indeterminate"},
            {"case_id": "case_00003", "ref_class": "cyst"},
        ]
    }
    primary = mod.predict_order(sel, ref, "primary")
    assert [s["case_id"] for s in primary] == ["case_00001", "case_00003"]
    order = mod.predict_order(sel, ref, "all")
    assert [s["case_id"] for s in order] == [
        "case_00001",
        "case_00003",
        "case_00000",
        "case_00002",
    ]
    (tmp_path / "case_00003.json").write_text("{}")
    assert [s["case_id"] for s in mod.pending(order, tmp_path)] == [
        "case_00001",
        "case_00000",
        "case_00002",
    ]


def _ct_gz(seed):
    vol = np.random.default_rng(seed).normal(0, 200, size=(24, 20, 18)).astype(np.int16)
    img = nib.Nifti1Image(vol, np.diag([1.5, 1.5, 1.5, 1.0]))
    return gzip.compress(img.to_bytes())


def _ts_zip():
    buf = io.BytesIO()
    root = "Totalsegmentator_dataset_v300/"
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(root, b"")
        zf.writestr(root + "s0001/segmentations/kidney_right.nii.gz", b"k" * 100)
        zf.writestr(root + "s0001/ct.nii.gz", _ct_gz(1))
        zf.writestr(root + "s0002/segmentations/spleen.nii.gz", b"s" * 100)
        zf.writestr(root + "s0002/ct.nii.gz", _ct_gz(2))
    return buf.getvalue()


def _ts_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "TS_PROJ_DIR", tmp_path / "tsv3_proj")
    monkeypatch.setattr(mod, "TS_STATE", tmp_path / "state.json")


def test_ts_stream_projects_each_ct_and_records_crc(tmp_path, monkeypatch):
    _ts_paths(tmp_path, monkeypatch)
    raw = _ts_zip()
    state = mod._ts_state()
    digest = hashlib.md5(usedforsecurity=False)
    mod.consume_ts_stream(io.BytesIO(raw), digest, state)
    assert sorted(p.name for p in (tmp_path / "tsv3_proj").iterdir()) == [
        "s0001.npz",
        "s0002.npz",
    ]
    assert state["n_members"] == 5
    assert set(state["ct_crc32"]) == {"s0001", "s0002"}
    assert state["ct_shape"]["s0001"] == [24, 20, 18]
    assert digest.hexdigest() == hashlib.md5(raw, usedforsecurity=False).hexdigest()
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["ct_crc32"] == state["ct_crc32"]
    assert set(mod._load_ts_dir()) == {"s0001", "s0002"}


def test_ts_stream_resumes_after_cut(tmp_path, monkeypatch):
    _ts_paths(tmp_path, monkeypatch)
    raw = _ts_zip()
    state = mod._ts_state()
    cut = raw.index(b"s0002/ct.nii.gz") + 100  # no meio do segundo ct.nii.gz
    with pytest.raises(ConnectionError):
        mod.consume_ts_stream(io.BytesIO(raw[:cut]), hashlib.md5(usedforsecurity=False), state)
    state = mod._ts_state()  # o que ficou em disco
    assert set(state["ct_crc32"]) == {"s0001"}
    offset = state["offset"]
    assert raw[offset : offset + 4] == b"PK\x03\x04"
    stream = io.BytesIO(raw[offset:])
    mod.consume_ts_stream(stream, hashlib.md5(usedforsecurity=False), state)
    assert set(state["ct_crc32"]) == {"s0001", "s0002"}


def test_canonical_iso_ignores_axis_permutation():
    rng = np.random.default_rng(3)
    ras = rng.normal(size=(12, 10, 8)).astype(np.float32)  # x, y, z em RAS a 1,5 mm
    a_ras = np.diag([1.5, 1.5, 1.5, 1.0])
    # mesmo volume guardado como IPL (eixo 0 = I->, eixo 1 = P, eixo 2 = L), como no KiTS23
    ipl = np.transpose(ras[::-1, ::-1, ::-1], (2, 1, 0))
    a_ipl = np.array([[0, 0, -1.5, 16.5], [0, -1.5, 0, 13.5], [-1.5, 0, 0, 10.5], [0, 0, 0, 1.0]])
    out_ras = mod.canonical_iso(nib.Nifti1Image(ras, a_ras))
    out_ipl = mod.canonical_iso(nib.Nifti1Image(ipl, a_ipl))
    assert out_ras.shape == out_ipl.shape == (12, 10, 8)
    assert np.allclose(out_ras, out_ipl)


def test_lineage_case_finds_same_ct_and_passes_positive_control(monkeypatch):
    from scipy.ndimage import gaussian_filter

    def vol(seed):
        v = np.random.default_rng(seed).normal(0, 300, size=(48, 40, 56))
        return gaussian_filter(v, 1.0).astype(np.float32)

    target = vol(10)
    pool = {f"s{k:04d}": mod.shared._projections(vol(k)) for k in range(3)}
    pool["s0099"] = mod.shared._projections(target[4:44, 2:38, 6:50])  # recorte da mesma TC
    monkeypatch.setattr(mod, "_POOL", pool)
    row = mod.lineage_case(mod.projection_with_control(target), {"s0099"})
    assert row["best_case"] == "s0099"
    assert row["match"] is True
    assert row["best_in_ds789_shape_hits"] is True
    assert row["positive_control_ncc"] >= mod.shared.LINEAGE_NCC_MATCH
    assert row["second_ncc"] < mod.shared.LINEAGE_NCC_MATCH
