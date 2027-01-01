"""Partes sem rede nem pesos de ``scripts/predict_ct_lndb.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_ct_lndb", ROOT / "scripts/predict_ct_lndb.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

SMALL = mod.SMALL_NODULE_MM3


# --------------------------------------------------------------------------- população
def _nod(case, rad, fid, vol, nodule=1, text=5):
    return {
        "LNDbID": str(case),
        "RadID": str(rad),
        "FindingID": str(fid),
        "x": "0",
        "y": "0",
        "z": "0",
        "Nodule": str(nodule),
        "Volume": str(vol),
        "Text": str(text if nodule else 0),
    }


def _gt(case, rads, fids, fid, vol, agr, nodule=1, text=5.0):
    return {
        "LNDbID": str(case),
        "RadID": ",".join(map(str, rads)),
        "RadFindingID": ",".join(map(str, fids)),
        "FindingID": str(fid),
        "x": "1",
        "y": "2",
        "z": "3",
        "AgrLevel": str(agr),
        "Nodule": str(nodule),
        "Volume": str(vol),
        "Text": str(text),
    }


def _synthetic():
    cts = [{"LNDbID": str(c), "RadN": str(n)} for c, n in
           [(1, 2), (2, 3), (3, 2), (4, 1), (5, 2), (6, 2), (7, 3)]]  # fmt: skip
    nodules = [
        # 1: positivo — dois leitores, consenso 150
        _nod(1, 1, 1, 200.0), _nod(1, 2, 1, 100.0),
        # 2: negativo com micronódulo (< 3 mm) e nódulo segmentado pequeno de 2 leitores
        _nod(2, 1, 1, SMALL), _nod(2, 2, 1, 40.0), _nod(2, 3, 1, 60.0),
        # 3: ambíguo — 150 por um só leitor
        _nod(3, 1, 1, 150.0),
        # 4: leitor único (mesmo com nódulo grande)
        _nod(4, 1, 1, 500.0),
        # 5: ambíguo — dois leitores, consenso 85 < 100, mas um leitor marcou 150
        _nod(5, 1, 1, 150.0), _nod(5, 2, 1, 20.0),
        # 6: negativo limpo — só micronódulo e não nódulo
        _nod(6, 1, 1, SMALL), _nod(6, 2, 1, SMALL, nodule=0),
        # 7: positivo com 2 de 3 leitores
        _nod(7, 1, 1, 120.0), _nod(7, 3, 1, 110.0, text=2),
    ]  # fmt: skip
    gt = [
        _gt(1, [1, 2], [1, 1], 1, 150.0, 2),
        _gt(2, [1], [1], 1, SMALL, 1),
        _gt(2, [2, 3], [1, 1], 2, 50.0, 2),
        _gt(3, [1], [1], 1, 150.0, 1),
        _gt(4, [1], [1], 1, 500.0, 1),
        _gt(5, [1, 2], [1, 1], 1, 85.0, 2),
        _gt(6, [1], [1], 1, SMALL, 1),
        _gt(6, [2], [1], 2, SMALL, 0, nodule=0, text=0.0),
        _gt(7, [1, 3], [1, 1], 1, 115.0, 2, text=3.5),
    ]
    return cts, nodules, gt


def test_population_classes_follow_the_plan_rule():
    cts, nodules, gt = _synthetic()
    rows = {r["case"]: r for r in mod.classify_population(cts, nodules, gt)}
    assert {c: r["class"] for c, r in rows.items()} == {
        1: "positive",
        2: "negative",
        3: "ambiguous",
        4: "single_reader",
        5: "ambiguous",
        6: "negative",
        7: "positive",
    }
    assert [c for c, r in rows.items() if r["in_population"]] == [1, 2, 6, 7]
    assert rows[1]["y_true"] == 1
    assert rows[2]["y_true"] == 0
    assert rows[3]["y_true"] is None
    # negativa limpa: nenhum nódulo >= 3 mm por nenhum leitor (micronódulo não conta)
    assert rows[6]["clean_negative"]
    assert not rows[2]["clean_negative"]
    assert rows[2]["three_reader"]
    assert rows[7]["three_reader"]
    assert not rows[1]["three_reader"]
    # prioridade: população = 1; ambígua com lesão elegível = 2; ambígua sem lesão = 0
    assert rows[1]["priority"] == 1
    assert rows[5]["priority"] == 2
    assert rows[3]["priority"] == 0
    assert rows[4]["priority"] == 0


def test_eligible_lesions_need_two_readers_and_a_segmentation():
    cts, nodules, gt = _synthetic()
    lesions = {(x["case"], x["finding_id"]): x for x in mod.eligible_lesions(nodules, gt)}
    assert set(lesions) == {(1, 1), (2, 2), (5, 1), (7, 1)}
    les = lesions[(7, 1)]
    assert les["agreement"] == 2
    assert [r["rad"] for r in les["readers"]] == [1, 3]
    assert les["n_readers_segmented"] == 2
    assert les["eq_diameter_mm"] == pytest.approx((6 * 115.0 / math.pi) ** (1 / 3))
    assert les["diameter_bin"] == "6-10"
    assert les["texture_class"] == "part_solid"
    assert lesions[(2, 2)]["diameter_bin"] == "3-6"


def test_texture_and_diameter_bins():
    assert mod.texture_class(1.0) == "ground_glass"
    assert mod.texture_class(7 / 3 - 1e-9) == "ground_glass"
    assert mod.texture_class(7 / 3) == "part_solid"
    assert mod.texture_class(11 / 3) == "solid"
    assert mod.texture_class(5.0) == "solid"
    assert mod.diameter_bin(2.5) == "3-6"
    assert mod.diameter_bin(6.0) == "6-10"
    assert mod.diameter_bin(10.0) == ">=10"


# --------------------------------------------------------------------------- MetaImage
def _rotation(ax, ay, az):
    cx, sx, cy, sy, cz, sz = (
        f(math.radians(a)) for a in (ax, ay, az) for f in (math.cos, math.sin)
    )
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _write_mhd(folder: Path, name: str, vol_zyx: np.ndarray, spacing, offset, direction):
    """Escreve .mhd/.raw como o ITK: linha i da TransformMatrix = direção do eixo i."""
    tm = " ".join(repr(float(v)) for v in np.asarray(direction).T.ravel())
    met = {np.dtype("int16"): "MET_SHORT", np.dtype("uint8"): "MET_UCHAR"}[vol_zyx.dtype]
    nz, ny, nx = vol_zyx.shape
    (folder / f"{name}.mhd").write_text(
        "ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
        f"CompressedData = False\nTransformMatrix = {tm}\n"
        f"Offset = {' '.join(map(repr, map(float, offset)))}\nCenterOfRotation = 0 0 0\n"
        "AnatomicalOrientation = RAI\n"
        f"ElementSpacing = {' '.join(map(repr, map(float, spacing)))}\n"
        f"DimSize = {nx} {ny} {nz}\nElementType = {met}\nElementDataFile = {name}.raw\n",
        encoding="latin-1",
    )
    vol_zyx.astype(vol_zyx.dtype.newbyteorder("<")).tofile(folder / f"{name}.raw")
    return folder / f"{name}.mhd"


def test_mhd_to_nifti_roundtrip_with_oblique_transform(tmp_path):
    rng = np.random.default_rng(0)
    vol = rng.integers(-2048, 3071, size=(5, 6, 7), dtype=np.int16)  # (z, y, x)
    direction = _rotation(10, -20, 30)  # não simétrica: troca linha/coluna seria detectada
    spacing = (0.61, 0.73, 1.25)
    offset = (-158.2, -309.1, -297.5)
    mhd = _write_mhd(tmp_path, "LNDb-0001", vol, spacing, offset, direction)
    out = tmp_path / "nifti" / "LNDb-0001.nii.gz"
    rec = mod.mhd_to_nifti(mhd, out)
    assert rec["roundtrip"]["voxels_equal"]
    assert rec["roundtrip"]["voxel_bytes_sha256_equals_raw"]
    assert (
        rec["raw_sha256"] == hashlib.sha256((tmp_path / "LNDb-0001.raw").read_bytes()).hexdigest()
    )

    img = nib.load(str(out))
    data = np.asarray(img.dataobj)
    assert data.dtype == np.int16
    assert data.shape == (7, 6, 5)  # (x, y, z)
    np.testing.assert_array_equal(data.transpose(2, 1, 0), vol)
    np.testing.assert_allclose(img.header.get_zooms()[:3], spacing, atol=1e-6)
    # voxel (i, j, k) -> LPS = offset + D @ (spacing * ijk); NIfTI guarda RAS
    ijk = np.array([3, 2, 4])
    lps = np.asarray(offset) + direction @ (np.asarray(spacing) * ijk)
    ras = img.affine @ np.r_[ijk, 1.0]
    np.testing.assert_allclose(ras[:3], lps * np.array([-1, -1, 1]), atol=1e-4)
    # o ingestor do produto devolve LPS e (z, y, x)
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.types import Modality

    image = load_nifti(out, modality=Modality.CT)
    np.testing.assert_array_equal(image.pixels, vol.astype(np.float32))
    np.testing.assert_allclose((image.affine_lps @ np.r_[ijk, 1.0])[:3], lps, atol=1e-4)


def test_affine_matches_simpleitk(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    vol = np.arange(4 * 3 * 5, dtype=np.int16).reshape(4, 3, 5)
    direction = _rotation(-7, 12, 25)
    spacing = (0.5, 0.7, 1.3)
    offset = (1.0, 2.0, 3.0)
    img = sitk.GetImageFromArray(vol)
    img.SetDirection(direction.ravel().tolist())
    img.SetSpacing(spacing)
    img.SetOrigin(offset)
    sitk.WriteImage(img, str(tmp_path / "s.mhd"))
    header = mod.parse_mhd((tmp_path / "s.mhd").read_text())
    aff = mod.mhd_affine_ras(header)
    for idx in [(0, 0, 0), (4, 2, 3), (1, 0, 2)]:
        lps = np.array(img.TransformIndexToPhysicalPoint(idx))
        np.testing.assert_allclose(aff @ np.r_[idx, 1.0], np.r_[lps * [-1, -1, 1], 1.0], atol=1e-9)
    rec = mod.mhd_to_nifti(tmp_path / "s.mhd", tmp_path / "s.nii.gz")
    assert rec["roundtrip"]["sitk_affine_max_abs_err_mm"] < 1e-9


def test_mhd_size_mismatch_is_refused(tmp_path):
    vol = np.zeros((2, 2, 2), dtype=np.int16)
    mhd = _write_mhd(tmp_path, "x", vol, (1, 1, 1), (0, 0, 0), np.eye(3))
    (tmp_path / "x.raw").write_bytes(b"\0" * 10)
    with pytest.raises(ValueError, match="bytes"):
        mod.mhd_to_nifti(mhd, tmp_path / "x.nii.gz")
    assert not (tmp_path / "x.nii.gz").exists()


# --------------------------------------------------------------------------- RAR em fluxo
def _rar_block(name: str, data: bytes) -> bytes:
    nb = name.encode()
    body = struct.pack("<IIBIIBBHI", len(data), len(data), 2, 0, 0, 29, 0x30, len(nb), 0x20)
    hsize = 7 + len(body) + len(nb)
    return struct.pack("<HBHH", 0, 0x74, 0x8000, hsize) + body + nb + data


def test_walk_rar_indexes_members_and_hashes_the_whole_stream():
    main = struct.pack("<HBHH", 0, 0x73, 0, 13) + b"\0" * 6
    blocks = [_rar_block("LNDb-0001.mhd", b"hdr"), _rar_block("LNDb-0001.raw", b"x" * 5000)]
    raw = mod.RAR_MARKER + main + b"".join(blocks) + mod.RAR_END
    reader = mod.StreamReader(lambda off: io.BytesIO(raw[off:]), len(raw))
    sinks: dict[str, io.BytesIO] = {}

    def choose(member):
        if member["name"].endswith(".raw"):
            sinks[member["name"]] = io.BytesIO()
            return sinks[member["name"]]
        return None

    got = []
    index = mod.walk_rar(reader, choose, lambda m, _s: got.append(m["name"]))
    assert [m["name"] for m in index["members"]] == ["LNDb-0001.mhd", "LNDb-0001.raw"]
    assert got == ["LNDb-0001.raw"]
    assert reader.sha256.hexdigest() == hashlib.sha256(raw).hexdigest()
    m = index["members"][1]
    assert raw[m["pos"] : m["pos"] + m["hsize"] + m["pack"]] == blocks[1]
    assert m["block_sha256"] == hashlib.sha256(blocks[1]).hexdigest()
    mini = sinks["LNDb-0001.raw"].getvalue()
    assert mini == mod.RAR_MARKER + main + blocks[1] + mod.RAR_END


def test_stream_reader_resumes_after_a_cut():
    raw = bytes(range(256)) * 100
    calls = []

    def open_at(off):
        calls.append(off)
        # o primeiro fluxo corta no byte 1000
        return io.BytesIO(raw[off:1000] if len(calls) == 1 else raw[off:])

    reader = mod.StreamReader(open_at, len(raw))
    assert reader.read(len(raw)) == raw
    assert calls == [0, 1000]
    assert reader.md5.hexdigest() == hashlib.md5(raw, usedforsecurity=False).hexdigest()


# --------------------------------------------------------------------------- regra de erro
@pytest.mark.parametrize(
    ("y_true", "status", "volume", "expected"),
    [
        (1, "ok", 0.25, 1),
        (1, "ok", 0.05, 0),
        (0, "ok", 0.1, 1),
        (0, "ok", 0.0, 0),
        (1, "abstained", None, 0),  # positiva: erro = falso negativo
        (0, "abstained", None, 1),  # negativa: erro = falso positivo
        (1, "error", None, 0),
        (0, "error", None, 1),
    ],
)
def test_abstention_and_error_count_as_error_in_both_arms(y_true, status, volume, expected):
    assert mod.decide(y_true, status, volume) == expected


def test_missing_prediction_is_not_silently_scored():
    with pytest.raises(ValueError, match="missing"):
        mod.decide(1, "missing", None)
    assert mod.row_status(None) == "missing"
    assert mod.row_status({"error": "x"}) == "error"
    assert mod.row_status({"applicable": False}) == "abstained"
    assert mod.row_status({"applicable": True, mod.VOLUME_KEY: None}) == "error"
    assert mod.row_status({"applicable": True, mod.VOLUME_KEY: 0.0}) == "ok"


# --------------------------------------------------------------------------- lesões
def _lesion(case, fid, readers):
    return {
        "case": case,
        "finding_id": fid,
        "agreement": len(readers),
        "readers": [
            {"rad": r, "rad_finding_id": f, "segmented": s, "nodule": 1, "volume_mm3": 0.0}
            for r, f, s in readers
        ],
        "n_readers_segmented": sum(s for _r, _f, s in readers),
        "consensus_volume_mm3": 100.0,
        "eq_diameter_mm": 5.8,
        "diameter_bin": "3-6",
        "texture_mean": 5.0,
        "texture_class": "solid",
    }


def test_lesion_matching_detection_dice_and_unmatched_components():
    shape = (10, 20, 20)
    rad1 = np.zeros(shape, np.uint8)
    rad2 = np.zeros(shape, np.uint8)
    rad1[2:4, 2:4, 2:4] = 1  # lesão A, achado 1 do leitor 1 (8 voxels)
    rad2[2:4, 2:4, 2:5] = 3  # lesão A, achado 3 do leitor 2 (12 voxels)
    rad1[6:8, 10:12, 10:12] = 2  # lesão B, achado 2 do leitor 1
    rad2[6:8, 15:17, 15:17] = 1  # achado só do leitor 2 (não elegível)
    pred = np.zeros(shape, bool)
    pred[3:5, 3:5, 3:5] = True  # toca A (1 voxel em rad1, 2 em rad2)
    pred[0, 18, 18] = True  # componente sem correspondência
    pred[6, 15, 15] = True  # toca só a marca não elegível do leitor 2: não é "sem correspondência"
    lesions = [
        _lesion(1, 1, [(1, 1, True), (2, 3, True)]),
        _lesion(1, 2, [(1, 2, True), (2, 9, False)]),  # leitor 2 marcou < 3 mm (sem máscara)
    ]
    rows, summary = mod.match_lesions(pred, {1: rad1, 2: rad2}, lesions)
    a, b = rows
    assert a["detected"]
    assert not b["detected"]
    assert a["ref_voxels_union"] == 12
    # Dice leitor 1: componente previsto (8 voxels) x 8 voxels, interseção 1
    assert a["dice_rad1"] == pytest.approx(2 * 1 / (8 + 8))
    assert a["dice_rad2"] == pytest.approx(2 * 2 / (8 + 12))
    assert math.isnan(a["dice_rad3"])
    assert a["reader_pair_dice_mean"] == pytest.approx(2 * 8 / (8 + 12))
    assert b["dice_rad1"] == 0.0
    assert math.isnan(b["dice_rad2"])
    assert summary == {
        "pred_components": 3,
        "pred_components_unmatched": 1,
        "eligible_lesions": 2,
        "eligible_lesions_detected": 1,
    }


def test_lesion_matching_without_prediction_counts_as_missed():
    shape = (4, 4, 4)
    rad1 = np.zeros(shape, np.uint8)
    rad1[1:3, 1:3, 1:3] = 1
    rows, summary = mod.match_lesions(None, {1: rad1}, [_lesion(1, 1, [(1, 1, True)])])
    assert not rows[0]["detected"]
    assert rows[0]["dice_rad1"] == 0.0
    assert summary["pred_components"] is None
    assert summary["eligible_lesions_detected"] == 0


def test_unmatched_components_ignore_non_nodule_centroids():
    shape = (4, 6, 6)
    rad1 = np.zeros(shape, np.uint8)
    rad1[1, 1, 1] = 1  # nódulo < 3 mm (marca pequena)
    rad1[2, 4, 4] = 2  # não nódulo: centroide de 1 voxel
    pred = np.zeros(shape, bool)
    pred[1, 1, 1] = True
    pred[2, 4, 4] = True
    _rows, summary = mod.match_lesions(pred, {1: rad1}, [], nodule_ids={1: {1}})
    assert summary["pred_components"] == 2
    assert summary["pred_components_unmatched"] == 1
    _rows, summary = mod.match_lesions(pred, {1: rad1}, [], nodule_ids={})
    assert summary["pred_components_unmatched"] == 2


# ------------------------------------------------------------------- evidência ponta a ponta
def _write_csv(path: Path, rows):
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_evidence_parquet_is_readable_by_the_plan_runner(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import json

    from radiologyai.evidence.predictions import read_label

    for name in ("DATA", "OUT", "TRAINSET", "MASKS", "NIFTI", "RECORDS", "META"):
        monkeypatch.setattr(mod, name, tmp_path / name.lower())
    cts, nodules, gt = _synthetic()
    _write_csv(mod.TRAINSET / "trainCTs.csv", cts)
    _write_csv(mod.TRAINSET / "trainNodules.csv", nodules)
    _write_csv(mod.TRAINSET / "trainNodules_gt.csv", gt)
    sel = {r["case"]: r for r in mod.select()}
    shape_xyz = (6, 6, 4)
    for case, r in sel.items():
        if r["priority"] == 0:
            continue
        for rad in range(1, r["n_readers"] + 1):
            m = np.zeros(shape_xyz, np.uint8)
            m[1:3, 1:3, 1:3] = 1  # achado 1 de cada leitor no mesmo lugar
            mod.MASKS.mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.Nifti1Image(m, np.eye(4)), str(mod.MASKS / f"LNDb-{case:04d}_rad{rad}.nii.gz")
            )
    rows = {
        1: {"applicable": True, mod.VOLUME_KEY: 0.2},
        2: {"applicable": False, "abstention": "x"},
        6: {"applicable": True, mod.VOLUME_KEY: 0.0},
        7: {"error": "RuntimeError: boom"},
    }
    (mod.OUT / "rows").mkdir(parents=True)
    (mod.OUT / "masks").mkdir(parents=True)
    for case, row in rows.items():
        lid = f"LNDb-{case:04d}"
        (mod.OUT / "rows" / f"{lid}.json").write_text(json.dumps({"case": case, **row}))
        if row.get("applicable"):
            pred = np.zeros(shape_xyz[::-1], bool)
            if case == 1:
                pred[2, 2, 2] = True  # dentro da lesão
                pred[0, 5, 5] = True  # sem correspondência
            np.savez_compressed(
                mod.OUT / "masks" / f"{lid}.npz", pred=np.packbits(pred), shape=pred.shape
            )
    target = mod.evidence()
    preds = read_label(target, "")
    got = dict(
        zip(
            preds.image_ids,
            zip(preds.y_true.tolist(), preds.y_score.tolist(), strict=True),
            strict=True,
        )
    )
    assert got == {
        "LNDb-0001": (1, 1.0),
        "LNDb-0002": (0, 1.0),  # abstenção na negativa = falso positivo
        "LNDb-0006": (0, 0.0),
        "LNDb-0007": (1, 0.0),  # erro na positiva = falso negativo
    }
    import pandas as pd

    ev = pd.read_parquet(target).set_index("image_id")
    assert ev.loc["LNDb-0001", "pred_components"] == 2
    assert ev.loc["LNDb-0001", "pred_components_unmatched"] == 1
    assert bool(ev.loc["LNDb-0006", "clean_negative"])
    assert ev["forced_error"].tolist() == [False, True, False, True]
    les = pd.read_parquet(mod.OUT / "lesions.parquet").set_index(["case", "finding_id"])
    assert bool(les.loc[(1, 1), "detected"])
    assert les.loc[(5, 1), "ct_status"] == "missing"  # só secundária, sem predição
    assert not bool(les.loc[(7, 1), "detected"])


def test_infra_failed_reads_archive_by_model_label(tmp_path):
    archive = tmp_path / "infra-failures"
    archive.mkdir()
    (archive / "lung_nodules__LNDb-0001__oom.json").write_text("{}")
    out = tmp_path / "totalseg-lung_nodules" / "lndb"
    assert mod.infra_failed("LNDb-0001", out, archive)
    assert not mod.infra_failed("LNDb-0005", out, archive)
    assert not mod.infra_failed("LNDb-0001", tmp_path / "totalseg-lung_vessels" / "lndb", archive)


def test_conservative_frame_forces_error_only_on_infra_reruns():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "y_true": [1, 0, 0],
            "y_score": [1.0, 0.0, 1.0],
            "status": ["ok", "ok", "error"],
            "forced_error": [False, False, True],
            "infra_rerun": [True, True, False],
        }
    )
    cons = mod.conservative_frame(frame)
    assert cons.y_score.tolist() == [0.0, 1.0, 1.0]
    assert cons.status.tolist() == ["infra_failure_as_error"] * 2 + ["error"]
    assert cons.forced_error.tolist() == [True, True, True]
    assert frame.y_score.tolist() == [1.0, 0.0, 1.0]


def test_infra_failed_default_archive_sits_beside_model_dirs(tmp_path):
    (tmp_path / "infra-failures").mkdir()
    (tmp_path / "infra-failures" / "lung_nodules__LNDb-0002__oom.json").write_text("{}")
    assert mod.infra_failed("LNDb-0002", tmp_path / "totalseg-lung_nodules" / "lndb")
