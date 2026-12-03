"""Regras pré-especificadas de ``scripts/predict_xr_chestxdet.py`` (sem rede, sem pesos)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from argparse import Namespace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load("predict_xr_chestxdet")
plan_append = _load("evidence_plan_append")


def test_labels_direct_mapping_and_ambiguous_nodules() -> None:
    empty = mod.labels_from_syms([])
    assert all(v == 0 for v in empty.values())
    assert set(empty) == {f"y_{k}" for k in mod.LABELS}
    y = mod.labels_from_syms(["Effusion", "Mass", "Calcification"])
    assert y["y_pleural_effusion"] == 1
    assert y["y_mass"] == 1
    assert y["y_lung_lesion"] == 1
    assert y["y_nodule"] == 0  # calcificação não é nódulo
    diffuse = mod.labels_from_syms(["Diffuse Nodule"])
    assert diffuse["y_nodule"] is None
    assert diffuse["y_lung_lesion"] is None
    both = mod.labels_from_syms(["Diffuse Nodule", "Nodule"])
    assert both["y_nodule"] == 1
    assert both["y_lung_lesion"] == 1
    with_mass = mod.labels_from_syms(["Diffuse Nodule", "Mass"])
    assert with_mass["y_nodule"] is None
    assert with_mass["y_lung_lesion"] == 1
    with pytest.raises(ValueError, match="desconhecida"):
        mod.labels_from_syms(["Pneumonia"])


def _row(image_id: str, md5: str, **labels: int | None) -> dict[str, object]:
    base: dict[str, object] = {f"y_{k}": 0 for k in mod.LABELS}
    base.update({f"y_{k}": v for k, v in labels.items()})
    return {"image_id": image_id, "pixel_md5": md5, **base}


def test_dedupe_keeps_smallest_or_drops_conflicting_group() -> None:
    rows = [
        _row("3", "a"),
        _row("1", "a"),
        _row("2", "b", fracture=1),
        _row("4", "b", fracture=0),
        _row("5", "c"),
    ]
    kept, removed = mod.dedupe(rows)
    assert [r["image_id"] for r in kept] == ["1", "5"]
    reasons = {r["image_id"]: r["reason"] for r in removed}
    assert reasons["3"] == "duplicata de 1"
    assert "divergentes" in reasons["2"]
    assert "divergentes" in reasons["4"]


def _png(path: Path, arr: np.ndarray, level: int) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, compress_level=level)


def test_build_selection_pixel_hash_ignores_compression(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (16, 16), dtype=np.uint8)
    b = rng.integers(0, 255, (16, 16), dtype=np.uint8)
    _png(tmp_path / "images" / "train" / "10.png", a, 1)
    _png(tmp_path / "images" / "test" / "11.png", a, 9)  # mesmos pixels, outro arquivo
    _png(tmp_path / "images" / "test" / "12.png", b, 6)
    ann = [
        {"file_name": "10.png", "split": "train", "syms": ["Nodule"]},
        {"file_name": "11.png", "split": "test", "syms": ["Nodule"]},
        {"file_name": "12.png", "split": "test", "syms": []},
    ]
    kept, removed = mod.build_selection(ann, tmp_path / "images")
    assert [r["image_id"] for r in kept] == ["10", "12"]
    assert removed == [{"image_id": "11", "reason": "duplicata de 10"}]
    assert kept[0]["syms"] == "Nodule"


def test_read_annotations_rejects_repeated_names(tmp_path: Path) -> None:
    rec = {"file_name": "1.png", "syms": [], "boxes": [], "polygons": []}
    (tmp_path / "ChestX_Det_train.json").write_text(json.dumps([rec]), encoding="utf-8")
    (tmp_path / "ChestX_Det_test.json").write_text(json.dumps([rec]), encoding="utf-8")
    with pytest.raises(ValueError, match="repetido"):
        mod.read_annotations(tmp_path)


def test_safe_extract_only_wanted_pngs(tmp_path: Path) -> None:
    zpath = tmp_path / "x.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("train/1.png", b"a")
        zf.writestr("train/2.png", b"b")  # fora da anotação
        zf.writestr("../evil/1.png", b"c")
        zf.writestr("train/readme.txt", b"d")
    target = tmp_path / "out"
    assert mod.safe_extract(zpath, {"1.png"}, target) == 1
    assert sorted(p.name for p in target.iterdir()) == ["1.png"]
    assert (target / "1.png").read_bytes() == b"a"
    assert not (tmp_path / "evil").exists()


def test_download_checks_cached_sources_before_extracting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta, zips = tmp_path / "meta", tmp_path / "zips"
    meta.mkdir()
    zips.mkdir()
    digests, sizes = {}, {}
    for i, split in enumerate(mod.SPLITS):
        annotation = meta / f"ChestX_Det_{split}.json"
        archive = zips / f"{split}_data.zip"
        annotation.write_text(json.dumps([{"file_name": f"{i}.png", "syms": []}]))
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr(f"{i}.png", b"test")
        digests.update(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [annotation, archive]
            }
        )
        sizes[archive.name] = archive.stat().st_size
    monkeypatch.setattr(mod, "SOURCE_SHA256", digests)
    monkeypatch.setattr(mod, "ZIP_SIZE", sizes)
    archive = zips / "train_data.zip"
    contents = archive.read_bytes()
    archive.write_bytes(contents.replace(b"test", b"fail"))
    with pytest.raises(SystemExit, match="SHA-256 difere"):
        mod.cmd_download(Namespace(dest=tmp_path))
    assert not (tmp_path / "images").exists()
    archive.write_bytes(contents)
    assert mod.cmd_download(Namespace(dest=tmp_path)) == 0
    assert (tmp_path / "images" / "train" / "0.png").read_bytes() == b"test"


def test_pairs_are_only_direct_labels() -> None:
    pc = dict(mod.pairs("xrv-densenet121-res224-pc"))
    assert "lung_lesion" not in pc
    assert pc["pleural_effusion"] == "cxr.pleural_effusion"
    assert {"nodule", "mass", "fracture", "pleural_thickening"} <= set(pc)
    chex = dict(mod.pairs("xrv-densenet121-res224-chex"))
    assert "lung_lesion" in chex
    assert "nodule" not in chex
    assert "lung_opacity" not in chex  # sem par direto no ChestX-Det


def test_build_evidence_keeps_missing_labels() -> None:
    import pandas as pd

    mid = "xrv-densenet121-res224-chex"
    sel = [
        {"image_id": "1", "split": "train", **{f"y_{k}": 0 for k in mod.LABELS}},
        {"image_id": "2", "split": "test", **{f"y_{k}": 1 for k in mod.LABELS}},
    ]
    sel[0]["y_lung_lesion"] = None
    keys = [k for k, _ in mod.pairs(mid)]
    pred = pd.DataFrame({"image_id": ["2", "1"], **{f"logit_{k}": [2.0, 1.0] for k in keys}})
    ev = mod.build_evidence(sel, pred, mid)
    assert list(ev["patient_id"]) == ["1", "2"]
    assert ev["y_true__lung_lesion"].isna().tolist() == [True, False]
    assert ev["y_score__lung_lesion"].tolist() == [1.0, 2.0]
    with pytest.raises(RuntimeError, match="não casam"):
        mod.build_evidence(sel, pred.iloc[:1], mid)


def test_jobs_pending_with_expected_leakage(tmp_path: Path) -> None:
    from radiologyai.evidence.plan import load_plan

    jobs = mod.all_jobs("pending", None)
    by_id = {j["id"]: j for j in jobs}
    assert len(by_id) == len(jobs)
    assert all(j["status"] == "pending" and j["reason"] for j in jobs)
    assert {j["dataset_id"] for j in jobs} == {"chestx-det"}
    pc = by_id["xrv-densenet121-res224-pc@chestx-det#pleural_effusion"]
    assert any("Vazamento esperado pela tabela de linhagem: none" in c for c in pc["caveats"])
    nih = by_id["xrv-densenet121-res224-nih@chestx-det#pleural_effusion"]
    assert any("linhagem: known" in c for c in nih["caveats"])
    assert pc["reference_standard"] == "radiologist_adjudicated"
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "format: radiologyai.evidence/plan-v1\nprotocol_id: '2026-11-v1'\n"
        "preds_root: /x\njobs:\n  - id: velho\n    status: excluded\n    reason: r\n",
        encoding="utf-8",
    )
    assert plan_append.append_jobs(jobs, plan, mod.BANNER) == 0
    assert plan.read_text(encoding="utf-8").startswith("format: radiologyai")
    loaded = load_plan(plan)
    assert loaded.jobs[0].id == "velho"
    assert len(loaded.jobs) == 1 + len(jobs)
    assert plan_append.append_jobs(jobs, plan, mod.BANNER) == 2
    # mesmo item como 'measure' valida (chave de dataset registrada na linhagem)
    measure = mod.all_jobs("measure", None)[:1]
    raw = yaml.safe_load(plan.read_text(encoding="utf-8"))
    raw["jobs"] = [{**measure[0], "id": "m"}]
    plan.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert load_plan(plan).jobs[0].status == "measure"


def test_ids_markdown_lists_pending() -> None:
    jobs = mod.all_jobs("pending", None)
    md = plan_append.ids_markdown(jobs)
    assert md.startswith(f"- `chestx-det` ({len(jobs)}): ")
    assert all(j["id"] in md for j in jobs)


def test_repo_plan_lists_items_in_honest_status() -> None:
    from radiologyai.evidence.plan import load_plan

    repo = SCRIPTS.parent
    ids = {j.id: j for j in load_plan(repo / "evidence" / "measured" / "plan.yaml").jobs}
    status = (repo / "HONEST_STATUS.md").read_text(encoding="utf-8")
    for j in mod.all_jobs("pending", None):
        assert j["id"] in ids, j["id"]
        if ids[j["id"]].status == "pending":
            assert j["id"] in status, f"HONEST_STATUS.md omite {j['id']}"
