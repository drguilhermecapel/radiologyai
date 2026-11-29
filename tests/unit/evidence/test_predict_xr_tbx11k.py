"""Regras pré-especificadas de ``scripts/predict_xr_tbx11k.py`` (sem rede, sem pesos)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load("predict_xr_tbx11k")


def test_trainval_split_rules() -> None:
    split = mod.trainval_split({"train": ["tb/tb1.png", "health/h1.png"], "val": ["sick/s1.png"]})
    assert split == {"tb/tb1.png": "train", "health/h1.png": "train", "sick/s1.png": "val"}
    with pytest.raises(ValueError, match="train e val"):
        mod.trainval_split({"train": ["tb/tb1.png"], "val": ["tb/tb1.png"]})
    with pytest.raises(ValueError, match="inesperada"):
        mod.trainval_split({"train": ["extra/mc+shenzhen/x.png"], "val": []})
    with pytest.raises(ValueError, match="inesperada"):
        mod.trainval_split({"train": ["tb/../x.png"], "val": []})


def test_tb_type() -> None:
    def xml(*names: str) -> str:
        return "".join(f"<object><name>{n}</name></object>" for n in names)

    assert mod.tb_type(xml("ActiveTuberculosis", "ActiveTuberculosis")) == "active"
    assert mod.tb_type(xml("ObsoletePulmonaryTuberculosis")) == "latent"
    assert mod.tb_type(xml("ActiveTuberculosis", "ObsoletePulmonaryTuberculosis")) == (
        "active+latent"
    )
    assert mod.tb_type(xml("PulmonaryTuberculosis")) == "other:PulmonaryTuberculosis"
    assert mod.tb_type("<annotation><size/></annotation>") == "no_box"


def _r(image_id: str, md5: str, y: int, file: str | None = None) -> dict[str, Any]:
    return {"image_id": image_id, "pixel_md5": md5, "y_true": y, "file": file or f"x/{image_id}"}


def test_select_rows_overlap_and_duplicates() -> None:
    rows = [
        _r("h2", "a", 0),
        _r("h1", "a", 0),
        _r("s1", "b", 0),
        _r("tb1", "b", 1),
        _r("tb2", "c", 1, "tb/tb2.png"),
        _r("h3", "d", 0),
    ]
    kept, removed = mod.select_rows(rows, {"tb/tb2.png"})
    assert [r["image_id"] for r in kept] == ["h1", "h3"]
    reasons = {r["image_id"]: r["reason"] for r in removed}
    assert reasons["tb2"].startswith("sobreposição")
    assert reasons["h2"] == "duplicata de h1"
    assert "divergentes" in reasons["s1"]
    assert "divergentes" in reasons["tb1"]


def _save(path: Path, arr: np.ndarray) -> Path:
    from PIL import Image

    Image.fromarray(arr).save(path)
    return path


def test_overlap_matches_resized_copy_not_other_image(tmp_path: Path) -> None:
    from PIL import Image

    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:300, 0:260]
    base = ((np.sin(xx / 17.0) + np.cos(yy / 23.0)) * 60 + 128).astype(np.uint8)
    other = rng.integers(0, 255, (300, 260), dtype=np.uint8)
    ref = np.stack(
        [
            mod.thumb(_save(tmp_path / "ref0.png", other)),
            mod.thumb(_save(tmp_path / "ref1.png", base)),
        ]
    )
    small = np.asarray(Image.fromarray(base).resize((128, 128), Image.Resampling.BICUBIC))
    rgb = np.repeat(small[:, :, None], 3, axis=2)  # TBX11K distribui RGB
    unrelated = rng.integers(0, 255, (128, 128), dtype=np.uint8)
    query = np.stack(
        [
            mod.thumb(_save(tmp_path / "q0.png", rgb)),
            mod.thumb(_save(tmp_path / "q1.png", unrelated)),
        ]
    )
    idx, r = mod.best_matches(query, ref)
    assert idx[0] == 1
    assert r[0] >= mod.R_MIN
    assert r[1] < mod.R_MIN


def _c(name: str, passed: bool, value: Any = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, passed=passed, value=value)


def test_static_waiver_only_missing_view_and_age() -> None:
    ok, failed = mod.static_waiver(
        [
            _c("exam_type", True),
            _c("view[0]", False),
            _c("adult[0]", False),
            _c("min_pixels[0]", True),
        ]
    )
    assert ok
    assert failed == ["view[0]", "adult[0]"]
    assert not mod.static_waiver([_c("adult[0]", False, 9.0)])[0]  # criança: não dispensável
    assert not mod.static_waiver([_c("view[0]", False, "LATERAL")])[0]
    assert not mod.static_waiver([_c("min_pixels[0]", False, 100.0)])[0]
    assert mod.static_waiver([_c("view[0]", True, "PA")]) == (True, [])


def test_build_evidence() -> None:
    sel = [
        {"image_id": "tb1", "split": "train", "class": "tb", "y_true": 1},
        {"image_id": "s1", "split": "val", "class": "sick", "y_true": 0},
    ]
    preds = [
        {"image_id": "tb1", "logit_tuberculosis": 1.5, "static_only_waivable": True,
         "content_gates_failed": []},
        {"image_id": "s1", "logit_tuberculosis": -2.0, "static_only_waivable": True,
         "content_gates_failed": ["gate:xrv-ae-ood:ae_reconstruction_mae"]},
    ]  # fmt: skip
    rows = mod.build_evidence(sel, preds)
    assert [r["y_true__tuberculosis"] for r in rows] == [1, 0]
    assert [r["y_score__tuberculosis"] for r in rows] == [1.5, -2.0]
    assert [r["patient_id"] for r in rows] == ["tb1", "s1"]
    assert [r["content_gates_passed"] for r in rows] == [True, False]  # registrado, não aplicado
    with pytest.raises(RuntimeError, match="sem predição"):
        mod.build_evidence(sel, preds[:1])
    preds[0]["static_only_waivable"] = False
    with pytest.raises(RuntimeError, match="não dispensável"):
        mod.build_evidence(sel, preds)


def test_plan_job_is_valid_and_leakage_none(tmp_path: Path) -> None:
    from radiologyai.evidence.leakage import assess_leakage
    from radiologyai.evidence.plan import PlanJob

    job = mod.plan_job("pending", None, "nota")
    assert job["id"] == "xr-probe-tb@tbx11k"
    assert job["reason"]
    PlanJob.model_validate(job)
    PlanJob.model_validate({**mod.plan_job("measure", None, "nota")})
    leak, _ = assess_leakage("tbx11k", job["training_data"], job["selection_data"])
    assert leak == "none"
    assert any(c == "Sobreposição com Shenzhen/Montgomery: nota" for c in job["caveats"])
    assert "overlap.json ausente" in mod.overlap_note(tmp_path)


def test_repo_plan_has_item_listed_in_honest_status() -> None:
    from radiologyai.evidence.plan import load_plan

    repo = SCRIPTS.parent
    ids = {j.id: j for j in load_plan(repo / "evidence" / "measured" / "plan.yaml").jobs}
    assert "xr-probe-tb@tbx11k" in ids
    if ids["xr-probe-tb@tbx11k"].status == "pending":
        assert "xr-probe-tb@tbx11k" in (repo / "HONEST_STATUS.md").read_text(encoding="utf-8")
