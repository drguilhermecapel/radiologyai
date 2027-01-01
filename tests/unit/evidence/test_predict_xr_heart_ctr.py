"""Partes sem rede nem pesos de ``scripts/predict_xr_heart_ctr.py``."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "predict_xr_heart_ctr", ROOT / "scripts/predict_xr_heart_ctr.py"
)
assert _spec
assert _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

SIDE = 128


def _mask(heart_cols: tuple[int, int] = (50, 80)) -> np.ndarray:
    """Pulmão direito à esquerda da imagem (1), esquerdo à direita (1), coração (2)."""
    m = np.zeros((SIDE, SIDE), dtype=np.float32)
    m[20:110, 10:55] = 1
    m[20:110, 70:118] = 1
    m[60:100, heart_cols[0] : heart_cols[1]] = 2
    return m


def _save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr[:, :, None], np.eye(4)), str(path))


def test_split_lungs_orders_right_then_left():
    m = _mask()
    right, left = mod.split_lungs(m == 1)
    assert np.flatnonzero(right.any(axis=0)).max() < np.flatnonzero(left.any(axis=0)).min()


def test_split_lungs_needs_two_large_components():
    m = _mask()
    one = m == 1
    one[:, 55:70] = True  # junta os pulmões
    assert mod.split_lungs(one) is None
    tiny = np.zeros_like(one)
    tiny[20:110, 10:55] = True
    tiny[5:7, 100:102] = True  # segundo componente minúsculo
    assert mod.split_lungs(tiny) is None


def test_reference_ctr_matches_product_geometry():
    value, detail = mod.reference_ctr([_mask()])
    assert detail == "ok"
    # coração: colunas 50..79 (30 px); tórax: 10..117 (108 px); o coração sobrepõe
    # o pulmão na grade sintética, mas só as larguras entram no ICT
    assert value == pytest.approx(30 / 108)


def test_reference_ctr_uses_pixel_majority():
    wide = _mask((40, 90))
    value, _ = mod.reference_ctr([_mask(), _mask(), wide])
    assert value == pytest.approx(30 / 108)
    value2, _ = mod.reference_ctr([wide, wide, _mask()])
    assert value2 == pytest.approx(50 / 108)


def test_model_input_uses_per_image_range():
    pytest.importorskip("skimage")
    rng = np.random.default_rng(0)
    pixels = rng.uniform(7000, 25000, size=(512, 512)).astype(np.float32)
    plane = mod.model_input(pixels, "0" * 64)
    assert plane.shape == (512, 512)
    assert plane.min() == pytest.approx(-1024, abs=1)
    assert plane.max() == pytest.approx(1024, abs=1)
    with pytest.raises(ValueError, match="constante"):
        mod.model_input(np.ones((512, 512), dtype=np.float32), "0" * 64)


def test_cases_and_qc_flag_duplicates(tmp_path):
    data = tmp_path / "HEART_DATASET"
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 1000, size=(SIDE, SIDE)).astype(np.float32)
    for split, ids in (("training", ("2", "10")), ("testing", ("1",))):
        for i in ids:
            pixels = img if i in ("2", "10") else img + 1
            _save(data / "images" / split / f"{i}.nii.gz", pixels)
            for k in (1, 2, 3):
                _save(data / "segmentations" / split / f"{i}_{k}.nii.gz", _mask())
    assert [c[0] for c in mod.cases(data)] == ["training-2", "training-10", "testing-1"]
    report = json.loads(mod.qc(data, tmp_path / "out").read_text(encoding="utf-8"))
    assert report["n_images"] == 3
    assert report["n_reference_ctr_ok"] == 3
    assert report["n_duplicates"] == 1
    dup = next(r for r in report["rows"] if r["duplicate_of"])
    assert dup["image_id"] == "training-10"
    assert dup["duplicate_of"] == "training-2"
    assert "ctr" not in json.dumps(report["rows"][0]).replace("_ctr_ok", "")
