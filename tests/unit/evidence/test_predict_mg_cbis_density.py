"""Regras pré-especificadas de ``scripts/predict_mg_cbis_density.py`` (sem rede, sem pesos)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "predict_mg_cbis_density.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("predict_mg_cbis_density", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _module()


def _case(
    pid: str, side: str, view: str, density: Any, kind: str = "Calc-Training"
) -> dict[str, str]:
    return {
        "patient_id": pid,
        "side": side,
        "view": view,
        "density": str(density),
        "subject": f"{kind}_{pid}_{side}_{view}",
    }


def _series(cases: list[dict[str, str]]) -> list[dict[str, Any]]:
    subjects = sorted({c["subject"] for c in cases})
    out = [
        {
            "PatientID": s,
            "SeriesDescription": "full mammogram images",
            "SeriesInstanceUID": f"uid-{s}",
            "FileSize": 10,
        }
        for s in subjects
    ]
    out.append({"PatientID": subjects[0] + "_1", "SeriesDescription": "ROI mask images"})
    return out


def test_select_rules() -> None:
    cases = [
        _case("P_1", "LEFT", "CC", 1),
        _case("P_1", "RIGHT", "CC", 4),
        _case("P_1", "LEFT", "MLO", 3),
        _case("P_2", "LEFT", "MLO", 2),  # só MLO -> fora
        _case("P_3", "LEFT", "CC", 2),
        _case("P_3", "LEFT", "CC", 3),  # densidade conflitante na mesma imagem -> fora
        _case("P_4", "RIGHT", "CC", 0),  # densidade fora de 1-4 -> fora
        _case("P_5", "RIGHT", "CC", 3),
        _case("P_5", "RIGHT", "CC", 3, kind="Mass-Training"),
    ]
    chosen = mod.select(cases, _series(cases), n=10)
    assert sorted(r["patient_id"] for r in chosen) == ["P_1", "P_5"]
    assert all(r["view"] == "CC" for r in chosen)
    p5 = next(r for r in chosen if r["patient_id"] == "P_5")
    assert p5["subject"] == "Calc-Training_P_5_RIGHT_CC"  # menor id de sujeito
    assert p5["y_true"] == 1
    p1 = next(r for r in chosen if r["patient_id"] == "P_1")
    expected_side = min(("LEFT", "RIGHT"), key=lambda s: mod._h("P_1", s))
    assert p1["side"] == expected_side
    assert p1["y_true"] == int(p1["density"] >= 3)
    assert [r["rank"] for r in chosen] == [0, 1]


def test_select_is_deterministic_and_prefix_stable() -> None:
    cases = [_case(f"P_{i:03d}", "LEFT", "CC", 1 + i % 4) for i in range(40)]
    series = _series(cases)
    full = mod.select(cases, series, n=40)
    head = mod.select(list(reversed(cases)), series, n=7)
    assert [r["patient_id"] for r in head] == [r["patient_id"] for r in full[:7]]
    assert [r["patient_id"] for r in full] == sorted(
        (c["patient_id"] for c in cases), key=lambda p: mod._h(p)
    )


def test_read_cases_normalises_both_density_headers(tmp_path: Path) -> None:
    tail = ["left or right breast", "image view", "image file path"]
    header_calc = ["patient_id", "breast density", *tail]
    header_mass = ["patient_id", "breast_density", *tail]
    for name in mod.CASE_CSVS:
        header = header_calc if name.startswith("calc") else header_mass
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerow(["P_9", "2", "LEFT", "CC", "Calc-Test_P_9_LEFT_CC/1/2/000000.dcm"])
    rows = mod.read_cases(tmp_path)
    assert len(rows) == 4
    assert {r["density"] for r in rows} == {"2"}
    assert {r["subject"] for r in rows} == {"Calc-Test_P_9_LEFT_CC"}


def test_dense_score() -> None:
    assert mod.dense_score({"A": 0.1, "B": 0.1, "C": 0.4, "D": 0.4}) == pytest.approx(0.8)
    with pytest.raises(ValueError, match="não positiva"):
        mod.dense_score({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0})


def _check(name: str, passed: bool, value: Any = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, passed=passed, value=value)


def test_age_gate_only_waives_only_missing_age() -> None:
    assert mod.age_gate_only([_check("min_pixels[0]", True), _check("adult[0]", False, None)])
    assert not mod.age_gate_only([_check("adult[0]", False, 12.0)])  # menor de idade: não
    assert not mod.age_gate_only([_check("adult[0]", False, None), _check("view[0]", False)])
    assert not mod.age_gate_only([_check("adult[0]", True, 50.0)])  # nada reprovado


def test_build_evidence() -> None:
    selection = [
        {"subject": "S1", "patient_id": "P_1", "view": "CC", "y_true": 1},
        {"subject": "S2", "patient_id": "P_2", "view": "CC", "y_true": 0},
    ]
    scores = {"s_A": 0.2, "s_B": 0.2, "s_C": 0.3, "s_D": 0.3}
    preds = [
        {"image_id": "S1", "applicable": True, **scores},
        {"image_id": "S2", "applicable": True, **scores},
    ]
    rows = mod.build_evidence(selection, preds)
    assert [r["y_true__dense"] for r in rows] == [1, 0]
    assert rows[0]["y_score__dense"] == pytest.approx(0.6)
    assert {r["sex"] for r in rows} == {"F"}
    with pytest.raises(RuntimeError, match="sem predição"):
        mod.build_evidence(selection, preds[:1])
    with pytest.raises(RuntimeError, match="recusadas"):
        mod.build_evidence(selection, [preds[0], {"image_id": "S2", "applicable": False}])
