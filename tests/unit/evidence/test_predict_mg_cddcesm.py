"""Regras pré-especificadas de ``scripts/predict_mg_cddcesm.py`` (sem rede, sem pesos)."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "predict_mg_cddcesm.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("predict_mg_cddcesm", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _module()


def _row(
    pid: int,
    side: str,
    view: str,
    cls: str,
    density: str = "C",
    kind: str = "DM",
    name: str | None = None,
    age: str = "50",
) -> dict[str, str]:
    tag = "DM" if kind == "DM" else "CM"
    return {
        "Image_name": name or f"P{pid}_{side}_{tag}_{view}",
        "Patient_ID": str(pid),
        "Side": side,
        "Type": kind,
        "Age": age,
        mod.COL_DENSITY: density if kind == "DM" else "_",
        "View": view,
        mod.COL_PATHOLOGY: cls,
    }


def _breast(pid: int, side: str, cls: str, density: str = "C") -> list[dict[str, str]]:
    return [_row(pid, side, v, cls, density) for v in ("CC", "MLO")]


def test_select_rules() -> None:
    rows = [
        *_breast(1, "L", "Malignant"),
        *_breast(1, "R", "Normal", "B"),
        # classe mais grave entre DM e CESM: Normal no DM, Benign na CESM -> benigna
        *_breast(2, "L", "Normal", "D"),
        _row(2, "L", "CC", "Benign", kind="CESM"),
        # só MLO -> fora
        _row(3, "L", "MLO", "Malignant"),
        # segunda MLO fora do padrão é ignorada; a mama continua elegível
        *_breast(4, "R", "Benign", "A"),
        _row(4, "R", "MLO", "Benign", name="P4_R_DM_MLO_2"),
        # pós-operatória -> fora
        *_breast(5, "L", "Benign"),
        # densidade diferente entre incidências -> densidade ausente
        _row(6, "R", "CC", "Benign", "B"),
        _row(6, "R", "MLO", "Benign", "C"),
        # menor de idade -> fora
        *[_row(7, "L", v, "Normal", age="17") for v in ("CC", "MLO")],
    ]
    sheets = {"all": rows, "postoperative": [{"Patient_ID": "5", "Side": "L"}]}
    chosen, reasons = mod.select(sheets)
    by_id = {r["breast_id"]: r for r in chosen}
    assert list(by_id) == ["P1-L", "P1-R", "P2-L", "P4-R", "P6-R"]
    assert reasons == {
        "sem CC e MLO canônicas": 1,
        "pós-operatória ou pós-neoadjuvante": 1,
        "idade ausente ou < 18": 1,
    }
    assert (by_id["P1-L"]["cancer"], by_id["P1-L"]["malignant_vs_benign"]) == (1, 1)
    assert (by_id["P1-R"]["cancer"], by_id["P1-R"]["malignant_vs_benign"]) == (0, -1)
    assert (by_id["P2-L"]["cls"], by_id["P2-L"]["malignant_vs_benign"]) == ("benign", 0)
    assert (by_id["P1-R"]["dense"], by_id["P2-L"]["dense"], by_id["P4-R"]["dense"]) == (0, 1, 0)
    assert (by_id["P6-R"]["density"], by_id["P6-R"]["dense"]) == ("", -1)
    assert by_id["P4-R"]["image_mlo"] == "P4_R_DM_MLO"
    assert by_id["P1-L"]["patient_id"] == "P1"


def test_select_rejects_name_mismatch_and_unknown_class() -> None:
    bad = _row(1, "L", "CC", "Benign", name="P1_R_DM_CC")
    with pytest.raises(ValueError, match="diverge"):
        mod.select({"all": [bad]})
    with pytest.raises(ValueError, match="classe desconhecida"):
        mod.select({"all": [_row(1, "L", "CC", "Suspicious")]})


def _write_xlsx(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    strings: list[str] = []

    def cell(ref: str, value: Any) -> str:
        if isinstance(value, int | float):
            return f'<c r="{ref}"><v>{value}</v></c>'
        strings.append(str(value))
        return f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>'

    xml_rows = []
    for i, values in enumerate([header, *rows], start=1):
        cells = "".join(cell(f"{chr(65 + j)}{i}", v) for j, v in enumerate(values) if v != "")
        xml_rows.append(f'<row r="{i}">{cells}</row>')
    sheet = f"<worksheet {ns}><sheetData>{''.join(xml_rows)}</sheetData></worksheet>"
    shared = f"<sst {ns}>" + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>"
    book = (
        f'<workbook {ns} xmlns:r="{rel_ns}"><sheets>'
        '<sheet name="all" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="x"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", book)
        zf.writestr("xl/_rels/workbook.xml.rels", rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)
        zf.writestr("xl/sharedStrings.xml", shared)


def test_read_xlsx_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "a.xlsx"
    _write_xlsx(
        path, ["Image_name", "Age", "Side "], [["P1_L_DM_CC", 46, "L"], ["P2_R_DM_CC", 31, ""]]
    )
    sheets = mod.read_xlsx(path)
    assert sheets == {
        "all": [
            {"Image_name": "P1_L_DM_CC", "Age": "46", "Side": "L"},
            {"Image_name": "P2_R_DM_CC", "Age": "31", "Side": ""},
        ]
    }


def test_index_images_normalizes_and_rejects_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "pkg" / "Low energy images of CDD-CESM"
    root.mkdir(parents=True)
    (root / "P1_L_DM_CC .jpg").write_bytes(b"x")
    (root / "P1_L_CM_CC.jpg").write_bytes(b"x")  # subtraída: fora
    (root / "notes.txt").write_bytes(b"x")
    index = mod.index_images(tmp_path / "pkg")
    assert list(index) == ["P1_L_DM_CC"]
    (root / "p1_l_dm_cc.jpeg").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="repetida"):
        mod.index_images(tmp_path / "pkg")


def test_dense_fraction() -> None:
    assert mod.dense_fraction({"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4}) == pytest.approx(0.7)
    assert mod.dense_fraction({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="não positiva"):
        mod.dense_fraction({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0})


def _sel(bid: str, cancer: int, mvb: int, dense: int) -> dict[str, Any]:
    return {
        "breast_id": bid,
        "patient_id": bid.split("-")[0],
        "age": 50.0,
        "cancer": cancer,
        "malignant_vs_benign": mvb,
        "dense": dense,
    }


def _pred(bid: str, **kw: Any) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "breast_id": bid,
        "applicable": True,
        "density_applicable": True,
        "malignancy": 0.3,
        **{f"p_{c}": 0.25 for c in "ABCD"},
        **{f"s_{c}": v for c, v in zip("ABCD", (0.1, 0.1, 0.4, 0.4), strict=True)},
    }
    rec.update(kw)
    return rec


def test_build_evidence() -> None:
    selection = [_sel("P1-L", 1, 1, 1), _sel("P1-R", 0, -1, 0), _sel("P2-L", 0, 0, -1)]
    preds = [_pred("P1-L"), _pred("P1-R")]
    screen, monai = mod.build_evidence(selection, preds, missing_ok={"P2-L"})
    assert [r["image_id"] for r in screen] == ["P1-L", "P1-R"]
    assert screen[1]["y_true__malignant_vs_benign"] == -1
    assert screen[0]["y_score__cancer"] == screen[0]["y_score__malignant_vs_benign"] == 0.3
    assert screen[0]["y_score__dense"] == pytest.approx(0.5)
    assert monai[0]["y_score__dense"] == pytest.approx(0.8)
    assert {r["patient_id"] for r in monai} == {"P1"}
    with pytest.raises(RuntimeError, match="sem predição"):
        mod.build_evidence(selection, preds, missing_ok=set())
    with pytest.raises(RuntimeError, match="portão"):
        mod.build_evidence(selection, [_pred("P1-L", applicable=False), _pred("P1-R")], {"P2-L"})
