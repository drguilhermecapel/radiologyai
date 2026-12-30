"""Regras pré-especificadas de ``scripts/predict_ct_plethora.py`` (sem rede, sem pesos)."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import itertools
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "predict_ct_plethora.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("predict_ct_plethora", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _module()


class TestMaskOrientation:
    def test_mask_zyx_transposes_and_flips(self):
        mask = np.zeros((4, 3, 2), dtype=bool)  # x, y, z
        mask[0, 1, 1] = True
        out = mod.mask_zyx(mask, (False, False, False))
        assert out.shape == (2, 3, 4)
        assert out[1, 1, 0]
        flipped = mod.mask_zyx(mask, (True, True, True))
        assert flipped[0, 1, 3]

    def test_flips_are_involutions(self):
        rng = np.random.default_rng(0)
        mask = rng.random((5, 4, 3)) > 0.5
        for flips in itertools.product((False, True), repeat=3):
            back = mod._flip(mod._flip(mask, flips), flips)
            assert np.array_equal(back, mask)


class TestDice:
    def test_dice_values(self):
        a = np.zeros((3, 3), bool)
        b = np.zeros((3, 3), bool)
        assert np.isnan(mod._dice(a, b))
        a[0, 0] = True
        assert mod._dice(a, b) == 0.0
        b[0, 0] = True
        assert mod._dice(a, b) == 1.0
        b[1, 1] = True
        assert mod._dice(a, b) == pytest.approx(2 / 3)


class TestLineageMatch:
    def test_cropped_copy_is_found_and_noise_is_not(self):
        rng = np.random.default_rng(1)
        big = rng.normal(size=(80, 60)).cumsum(axis=0).cumsum(axis=1)
        crop = big[10:60, 5:45]
        assert mod._ncc_max(crop, big) > 0.99
        other = rng.normal(size=(50, 40)).cumsum(axis=0)
        assert mod._ncc_max(other, big) < mod.LINEAGE_NCC_MATCH

    def test_order_of_arguments_does_not_matter(self):
        rng = np.random.default_rng(2)
        big = rng.normal(size=(40, 40)).cumsum(axis=1)
        crop = big[5:30, 5:30]
        assert mod._ncc_max(big, crop) == pytest.approx(mod._ncc_max(crop, big))


def _write_raw(tmp_path: Path, flagged: list[str], with_masks: list[str]) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    with (raw / mod.CSV_NAME).open("w", newline="", encoding="utf-8") as fh:
        cols = [
            "PatientID",
            "Effusion.Event",
            "Primary.Effusion.Reviewer",
            "Secondary.Effusion.Reviewer",
            "Right.Pleural.Effusion.Volume",
            "Left.Pleural.Effusion.Volume",
            "Rad3-Rad4.Effusion.DSC",
            "Dim.x",
            "Dim.y",
            "Dim.z",
        ]
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for i in range(4):
            pid = f"LUNG1-{i:03d}"
            writer.writerow(
                {
                    "PatientID": pid,
                    "Effusion.Event": "1" if pid in flagged else "0",
                    "Primary.Effusion.Reviewer": "Rad4",
                    "Secondary.Effusion.Reviewer": "Rad3",
                    "Dim.x": 512,
                    "Dim.y": 512,
                    "Dim.z": 100,
                }
            )
    with zipfile.ZipFile(raw / mod.EFFUSIONS_ZIP, "w") as zf:
        for pid in with_masks:
            for role in ("first", "second"):
                name = f"Effusions/{pid}/{pid}_effusion_{role}_reviewer.nii.gz"
                zf.writestr(name, gzip.compress(b"x"))
    return raw


class TestSelection:
    def _patch(self, monkeypatch, raw: Path, n: int) -> None:
        monkeypatch.setattr(mod, "RAW", raw)
        monkeypatch.setattr(mod, "fetch_raw", lambda: None)
        monkeypatch.setattr(mod, "N_EXPECTED", n)

    def test_selects_every_flagged_patient_with_mask(self, tmp_path, monkeypatch):
        flagged = ["LUNG1-001", "LUNG1-003"]
        self._patch(monkeypatch, _write_raw(tmp_path, flagged, flagged), 2)
        sel = mod.select()
        assert [r["patient_id"] for r in sel] == flagged
        assert sel[0]["primary_reviewer"] == "Rad4"

    def test_csv_and_zip_mismatch_stops(self, tmp_path, monkeypatch):
        self._patch(monkeypatch, _write_raw(tmp_path, ["LUNG1-001"], ["LUNG1-002"]), 1)
        with pytest.raises(SystemExit, match="divergem"):
            mod.select()

    def test_unexpected_count_stops(self, tmp_path, monkeypatch):
        flagged = ["LUNG1-001"]
        self._patch(monkeypatch, _write_raw(tmp_path, flagged, flagged), 78)
        with pytest.raises(SystemExit, match="espera 78"):
            mod.select()


def test_mask_members_parses_roles(tmp_path, monkeypatch):
    raw = _write_raw(tmp_path, ["LUNG1-001"], ["LUNG1-001"])
    monkeypatch.setattr(mod, "RAW", raw)
    members = mod._mask_members(mod.EFFUSIONS_ZIP)
    assert set(members["LUNG1-001"]) == {"effusion_first_reviewer", "effusion_second_reviewer"}


def test_fixed_conversion_flips_only_the_anteroposterior_axis():
    # TCIA: máscaras em RPI, DICOM em RAI -> só o eixo y (A-P) inverte, igual em todos os casos
    assert mod.RPI_TO_DICOM == (False, True, False)


def test_ncc_handles_crossed_shapes():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(30, 50)).cumsum(axis=0)
    b = rng.normal(size=(45, 35)).cumsum(axis=1)
    assert -1.0 <= mod._ncc_max(a, b) <= 1.0 + 1e-9


def test_highpass_projections_separate_patients_but_not_crops():
    # duas "TCs" com a mesma silhueta e estrutura fina distinta: só o recorte da mesma passa
    rng = np.random.default_rng(7)
    x, y, z = np.mgrid[:60, :50, :40]
    from scipy.ndimage import gaussian_filter

    sil = np.where(((x - 30) / 28) ** 2 + ((y - 25) / 22) ** 2 < 1, 0.0, -1000.0)
    body = gaussian_filter(sil, 10)  # silhueta suave (baixa frequência), como a do tórax
    a = body + 300 * rng.normal(size=body.shape)
    b = body + 300 * rng.normal(size=body.shape)
    ca, sa = mod._projections(a)
    cb, sb = mod._projections(b)
    cc, sc = mod._projections(a[:, :, 6:-3])  # recorte craniocaudal, como o do treino
    assert min(mod._ncc_max(cc, ca), mod._ncc_max(sc, sa)) >= mod.LINEAGE_NCC_MATCH
    assert min(mod._ncc_max(cb, ca), mod._ncc_max(sb, sa)) < mod.LINEAGE_NCC_MATCH
