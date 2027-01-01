"""Partes sem rede nem pesos de ``scripts/predict_ct_crlm.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_ct_crlm", ROOT / "scripts/predict_ct_crlm.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_stream_reader_yields_members_and_closes_md5():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset.json", "{}")
        zf.writestr("imagesTr/a_0000.nii.gz", b"x" * 50_000)
        zf.writestr("labelsTr/a.nii.gz", b"y" * 10)
    raw = buf.getvalue()
    digest = hashlib.md5(usedforsecurity=False)
    members = [(n, len(b)) for n, b, _ in mod._stream_members(io.BytesIO(raw), digest)]
    assert members == [
        ("dataset.json", 2),
        ("imagesTr/a_0000.nii.gz", 50_000),
        ("labelsTr/a.nii.gz", 10),
    ]
    assert digest.hexdigest() == hashlib.md5(raw, usedforsecurity=False).hexdigest()


def test_stream_reader_refuses_truncated_member():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("imagesTr/a_0000.nii.gz", b"x" * 1000)
    raw = buf.getvalue()[:200]
    with pytest.raises(ConnectionError):
        list(mod._stream_members(io.BytesIO(raw), hashlib.md5(usedforsecurity=False)))


def test_lesion_counts_detection_and_false_positives():
    ref = np.zeros((10, 20, 20), dtype=bool)
    ref[2:4, 2:5, 2:5] = True  # lesão 1, detectada
    ref[6:8, 12:15, 12:15] = True  # lesão 2, perdida
    pred = np.zeros_like(ref)
    pred[3, 3, 3] = True
    pred[0, 18, 18] = True  # falso positivo
    c = mod.lesion_counts(pred, ref)
    assert c == {
        "ref_lesions": 2,
        "ref_lesions_detected": 1,
        "pred_components": 2,
        "pred_components_false_positive": 1,
    }


def _fake_seg(
    tmp_path,
    frames,
    positions,
    segment_numbers,
    *,
    origin=(-10.0, -20.0),
    spacing=0.5,
    iop=(1, 0, 0, 0, 1, 0),
):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = "1.2.3.4"
    ds.SegmentationType = "BINARY"
    segs = []
    for number, code in ((1, "10200004"), (2, mod.TUMOR_CODE)):
        s = Dataset()
        s.SegmentNumber = number
        c = Dataset()
        c.CodeValue = code
        s.SegmentedPropertyTypeCodeSequence = Sequence([c])
        segs.append(s)
    ds.SegmentSequence = Sequence(segs)
    shared = Dataset()
    po = Dataset()
    po.ImageOrientationPatient = list(iop)
    pm = Dataset()
    pm.PixelSpacing = [spacing, spacing]
    shared.PlaneOrientationSequence = Sequence([po])
    shared.PixelMeasuresSequence = Sequence([pm])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    per = []
    for z, number in zip(positions, segment_numbers, strict=True):
        fg = Dataset()
        si = Dataset()
        si.ReferencedSegmentNumber = number
        pp = Dataset()
        pp.ImagePositionPatient = [origin[0], origin[1], z]
        fg.SegmentIdentificationSequence = Sequence([si])
        fg.PlanePositionSequence = Sequence([pp])
        per.append(fg)
    ds.PerFrameFunctionalGroupsSequence = Sequence(per)
    arr = np.asarray(frames, dtype=np.uint8)
    ds.NumberOfFrames = arr.shape[0]
    ds.Rows, ds.Columns = arr.shape[1:]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 1
    ds.BitsStored = 1
    ds.HighBit = 0
    ds.PixelRepresentation = 0
    ds.PixelData = np.packbits(arr.ravel(), bitorder="little").tobytes()
    path = tmp_path / "seg.dcm"
    ds.save_as(path, enforce_file_format=True)
    return path


def _image(nz=5, ny=8, nx=8, origin=(-10.0, -20.0, 100.0), spacing=0.5, dz=2.0):
    aff = np.diag([spacing, spacing, dz, 1.0])
    aff[:3, 3] = origin
    return SimpleNamespace(pixels=np.zeros((nz, ny, nx), dtype=np.int16), affine_lps=aff)


def test_seg_tumor_mask_places_tumor_frames_by_position_and_skips_liver(tmp_path):
    f_liver = np.ones((8, 8), dtype=np.uint8)
    f_tumor = np.zeros((8, 8), dtype=np.uint8)
    f_tumor[2:4, 5:7] = 1
    path = _fake_seg(tmp_path, [f_liver, f_tumor], [102.0, 106.0], [1, 2])
    mask, facts = mod.seg_tumor_mask(path, _image())
    assert facts["n_tumor_segments"] == 1
    assert facts["n_tumor_frames"] == 1
    assert mask.sum() == 4
    assert mask[3, 2:4, 5:7].all()  # z=106 -> corte 3


def test_seg_tumor_mask_refuses_misaligned_frames(tmp_path):
    f_tumor = np.zeros((8, 8), dtype=np.uint8)
    f_tumor[1, 1] = 1
    path = _fake_seg(tmp_path, [f_tumor], [103.0], [2])  # entre os cortes 1 e 2
    with pytest.raises(SystemExit):
        mod.seg_tumor_mask(path, _image())
    path = _fake_seg(tmp_path, [f_tumor], [104.0], [2], origin=(-9.75, -20.0))  # meio voxel
    with pytest.raises(SystemExit):
        mod.seg_tumor_mask(path, _image())


def test_stream_reader_refuses_stream_that_does_not_start_with_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("imagesTr/a_0000.nii.gz", b"x" * 10)
    raw = b"<html>429 Too Many Requests</html>" + buf.getvalue()
    with pytest.raises(SystemExit):
        list(mod._stream_members(io.BytesIO(raw), hashlib.md5(usedforsecurity=False)))


def test_seg_tumor_mask_handles_frames_rotated_180_degrees(tmp_path):
    # SEG com linhas e colunas invertidas: a origem do quadro é o canto oposto da TC
    f_tumor = np.zeros((8, 8), dtype=np.uint8)
    f_tumor[0, 0] = 1  # canto do quadro = último voxel da TC no plano
    origin = (-10.0 + 7 * 0.5, -20.0 + 7 * 0.5)
    path = _fake_seg(tmp_path, [f_tumor], [104.0], [2], origin=origin, iop=(-1, 0, 0, 0, -1, 0))
    mask, _ = mod.seg_tumor_mask(path, _image())
    assert mask.sum() == 1
    assert mask[2, 7, 7]


def test_stream_reader_resumes_from_member_offset():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("imagesTr/a_0000.nii.gz", b"a" * 3000)
        zf.writestr("imagesTr/b_0000.nii.gz", b"b" * 4000)
    raw = buf.getvalue()
    first = list(mod._stream_members(io.BytesIO(raw), hashlib.md5(usedforsecurity=False)))
    next_pos = first[0][2]
    resumed = list(
        mod._stream_members(
            io.BytesIO(raw[next_pos:]), hashlib.md5(usedforsecurity=False), next_pos
        )
    )
    assert [n for n, _, _ in resumed] == ["imagesTr/b_0000.nii.gz"]
    assert resumed[0][1] == b"b" * 4000


def test_infra_failed_reads_archive_by_model_label(tmp_path):
    archive = tmp_path / "infra-failures"
    archive.mkdir()
    (archive / "liver_lesions__CRLM-CT-1082__oom.json").write_text("{}")
    lesions = tmp_path / "totalseg-liver_lesions" / "crlm"
    vessels = tmp_path / "totalseg-liver_vessels" / "crlm"
    assert mod.infra_failed("CRLM-CT-1082", lesions, archive)
    assert not mod.infra_failed("CRLM-CT-1082", vessels, archive)
    assert not mod.infra_failed("CRLM-CT-1001", lesions, archive)


def test_sensitivity_frame_zeroes_only_infra_reruns():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "patient_id": ["a", "b", "c"],
            "dice": [0.9, 0.7, 0.0],
            "status": ["ok", "ok", "error"],
            "infra_rerun": [True, False, False],
        }
    )
    cons = mod.sensitivity_frame(frame)
    assert cons.dice.tolist() == [0.0, 0.7, 0.0]
    assert cons.status.tolist() == ["infra_failure_as_error", "ok", "error"]
    assert frame.dice.tolist() == [0.9, 0.7, 0.0]


@pytest.fixture
def synthetic_projections(monkeypatch):
    """O caso pertence só ao teste do MSD08 e está entre os exemplos do Dataset591."""
    rng = np.random.default_rng(82)
    shape = (32, 32, 32)
    image = SimpleNamespace(pixels=rng.normal(size=shape), affine_lps=np.diag([1.5, 1.5, 1.5, 1]))
    case = mod.shared._projections(mod.shared._resample_iso(image))
    other = mod.shared._projections(rng.normal(size=shape))
    third = mod.shared._projections(rng.normal(size=shape))
    monkeypatch.setattr(mod, "_ct_hu", lambda _pid: image)
    monkeypatch.setattr(mod, "train_projections", lambda: {"ds1": case, "ds2": other})
    msd08 = {"tr1": other, "tr2": third}, {"ts": case}
    monkeypatch.setattr(mod, "msd08_projections", lambda: msd08)


@pytest.mark.usefixtures("synthetic_projections")
@pytest.mark.parametrize("model", ["totalseg-liver-vessels", "totalseg-liver-lesions"])
def test_lineage_before_predict(tmp_path, monkeypatch, model):
    cohort = tmp_path / "lesions" / "crlm"
    cohort.mkdir(parents=True)
    selection = cohort / "selection.csv"
    selection.write_text("patient_id\nsynthetic\n", encoding="utf-8")
    vessels = model == "totalseg-liver-vessels"
    out = tmp_path / "vessels" / "crlm" if vessels else cohort
    monkeypatch.setattr(mod, "COHORT", cohort)
    monkeypatch.setattr(mod, "MODEL_ID", model)
    monkeypatch.setattr(mod, "OUT", out)

    path = mod.lineage()
    assert path == out / "lineage.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["n_checked"] == report["positive_controls_passed"] == 1
    assert report["n_train_images"] == 2
    if vessels:
        assert not (cohort / "lineage.json").exists()
        assert report["rows"][0]["best_test_case"] == "ts"
        assert report["n_matches"] == 0
    else:
        assert report["rows"][0]["best_case"] == "ds1"
        assert report["n_matches"] == 1
    assert mod.lineage() == path
    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert not (out / "rows").exists()
    assert not (out / "masks").exists()


@pytest.mark.usefixtures("synthetic_projections")
def test_msd08_in_ds591_before_selection(tmp_path, monkeypatch):
    cohort = tmp_path / "lesions" / "crlm"
    monkeypatch.setattr(mod, "COHORT", cohort)
    path = mod.msd08_in_ds591()
    assert path == cohort / "msd08_in_ds591.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["n_msd08"] == 3
    assert report["n_matches"] == 2
    assert {row["split"] for row in report["rows"]} == {"imagesTr", "imagesTs"}
    assert mod.msd08_in_ds591() == path
