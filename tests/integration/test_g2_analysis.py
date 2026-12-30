"""Análise de G2: agregados por centro, combinação e recusas."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
CONDITION = "cxr.cardiomegaly"


@pytest.fixture(scope="module")
def g2() -> ModuleType:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location(
            "analyze_g2", ROOT / "scripts" / "analyze_g2.py"
        )
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return module


def _cases(center: str, seed: int, shift: float) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(120):
        positive = i < 60
        score = 1 / (1 + np.exp(-(rng.normal(1.8 if positive else 0.0) + shift)))
        rows.append(
            {
                "patient_pseudo": f"{center}-{i}",
                "view": "PA" if i % 2 else "AP",
                "reference": int(positive),
                "score": f"{score:.6f}",
            }
        )
    rows[0]["score"] = ""  # positivo sem saída
    rows.append({**rows[1], "patient_pseudo": f"{center}-na", "reference": "NA"})
    return rows


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def study(g2: ModuleType, tmp_path: Path) -> dict[str, Any]:
    import check_g2_cohort
    import freeze_g2_manifest

    centers = {"HOSP-A": _cases("a", 1, 0.0), "HOSP-B": _cases("b", 2, 1.5)}
    manifest = [
        {
            "center": center,
            "patient_pseudo": row["patient_pseudo"],
            "exam_pseudo": "e" + row["patient_pseudo"],
            "split": "test",
            "condition": CONDITION,
            "target": row["reference"],
        }
        for center, rows in centers.items()
        for row in rows
    ]
    for split in ("train", "calibration"):
        manifest.append(
            {**manifest[0], "center": "DEV", "patient_pseudo": split, "exam_pseudo": split}
            | {"split": split}
        )
    commitment = check_g2_cohort.check(
        _write(tmp_path / "cohort.csv", manifest), min_positive=100, min_negative=100
    )
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps(commitment), encoding="utf-8")
    plan, thresholds, weights = (tmp_path / n for n in ("plan.md", "thresholds.json", "w.bin"))
    plan.write_text(f"código de análise: {g2.code_digest()}\n", encoding="utf-8")
    thresholds.write_text(json.dumps({CONDITION: 0.7}), encoding="utf-8")
    weights.write_bytes(b"w")
    freeze = tmp_path / "freeze.json"

    def refreeze() -> None:
        data = freeze_g2_manifest.build_freeze_manifest(
            protocol_id="G2-2026-12-v1",
            code_sha="0ba09e0",
            model_id="m",
            preprocessing_version="p",
            custodian="c",
            weights_path=weights,
            thresholds_path=thresholds,
            analysis_plan_path=plan,
            cohort_commitment_path=cohort,
        )
        freeze.write_text(json.dumps(data), encoding="utf-8")

    refreeze()

    def run(center: str, rows: list[dict[str, Any]] | None = None, **kwargs: Any) -> Any:
        return g2.analyze_center(
            _write(tmp_path / f"{center}.csv", rows or centers[center]),
            center=center,
            condition=CONDITION,
            freeze=freeze,
            thresholds=thresholds,
            analysis_plan=plan,
            **kwargs,
        )

    return {
        "run": run,
        "centers": centers,
        "freeze": freeze,
        "cohort": cohort,
        "plan": plan,
        "refreeze": refreeze,
    }


def test_combined_result_uses_only_within_center_pairs(g2: ModuleType, study: Any) -> None:
    from sklearn.metrics import roc_auc_score

    parts = [study["run"](center) for center in study["centers"]]
    result = g2.combine(parts, freeze=study["freeze"], cohort=study["cohort"])

    expected = []
    for rows in study["centers"].values():
        used = [r for r in rows if r["score"] and r["reference"] != "NA"]
        expected.append(
            roc_auc_score([r["reference"] for r in used], [float(r["score"]) for r in used])
        )
    combined = result["combined"]["auroc"]
    assert combined["estimate"] == pytest.approx(np.mean(expected), abs=1e-4)
    assert combined["ci95"][0] < combined["estimate"] < combined["ci95"][1]
    assert result["meets_primary_criterion"] is (
        combined["estimate"] >= 0.80 and combined["ci95"][0] >= 0.75
    )
    assert result["patients"] == {"positive": 120, "negative": 120}
    worst = result["combined"]["auroc_missing_as_worst"]["estimate"]
    assert worst < combined["estimate"]


def test_center_file_has_no_patient_level_data(study: Any) -> None:
    result = study["run"]("HOSP-A")
    text = json.dumps(result)
    rows = study["centers"]["HOSP-A"]
    assert not any(row["patient_pseudo"] in text for row in rows)
    # Dedutíveis de k/n: publicadas, não fingidas como suprimidas.
    assert result["patients"]["indeterminate"] == 1
    assert result["patients"]["without_output"] == 1


def test_small_view_cell_takes_its_metrics_with_it(
    study: Any, monkeypatch: pytest.MonkeyPatch, g2: ModuleType
) -> None:
    small = g2.load_protocol().model_copy(update={"min_positive": 20, "min_negative": 20})
    monkeypatch.setattr(g2, "load_protocol", lambda: small)
    rows = study["centers"]["HOSP-A"]
    assert {"auroc_PA", "auroc_AP"} <= set(study["run"]("HOSP-A")["metrics"])
    rare = [{**row, "view": "AP" if i in (3, 5) else "PA"} for i, row in enumerate(rows)]
    result = study["run"]("HOSP-A", rare)
    assert {n for view in result["views"].values() for n in view.values()} == {"suprimido"}
    assert not {"auroc_PA", "auroc_AP"} & set(result["metrics"])


def test_verdict_is_decided_before_rounding(g2: ModuleType, study: Any) -> None:
    parts = [study["run"](center) for center in study["centers"]]
    for part in parts:
        part["metrics"]["auroc"] |= {"estimate": 0.79996, "replicates": [0.79996] * 2000}
    result = g2.combine(parts, freeze=study["freeze"], cohort=study["cohort"])
    assert result["combined"]["auroc"]["estimate"] == 0.8
    assert result["meets_primary_criterion"] is False


def test_sampling_weights_recover_the_unsampled_auroc(g2: ModuleType, study: Any) -> None:
    rng = np.random.default_rng(3)
    # O laudo cita cardiomegalia em 1/4: mais positivos, e negativos de escore alto.
    cited = np.arange(4000) < 1000
    positive = rng.random(4000) < np.where(cited, 0.5, 0.05)
    score = rng.normal(np.where(positive, 2.0, np.where(cited, 1.8, 0.0)))
    probability = np.where(cited, 0.9, 0.1)
    drawn = rng.random(4000) < probability
    truth, naive = (
        g2.metrics.weighted_auroc(positive[m].astype(int), score[m], np.ones(m.sum()))[0]
        for m in (np.ones(4000, bool), drawn)
    )
    sample = [
        {
            "patient_pseudo": f"p{i}",
            "view": "PA",
            "reference": int(positive[i]),
            "score": f"{score[i]:.6f}",
            "stratum": "cited" if cited[i] else "not",
            "sampling_probability": probability[i],
        }
        for i in np.flatnonzero(drawn)
    ]
    weighted = study["run"]("HOSP-A", sample)["metrics"]["auroc"]["estimate"]
    assert abs(weighted - truth) < 0.03
    assert truth - naive > 0.10  # sem os pesos, a amostra enriquecida engana


def test_refusals(g2: ModuleType, study: Any) -> None:
    parts = [study["run"](center) for center in study["centers"]]
    args = {"freeze": study["freeze"], "cohort": study["cohort"]}
    with pytest.raises(ValueError, match=r"1 centro\(s\) informado"):
        g2.combine(parts[:1], **args)
    fewer = {**parts[0], "patients": {**parts[0]["patients"], "positive": 59}}
    with pytest.raises(ValueError, match="contagens divergem"):
        g2.combine([fewer, parts[1]], **args)
    with pytest.raises(ValueError, match="divergem em freeze_digest"):
        g2.combine([{**parts[0], "freeze_digest": "0" * 64}, parts[1]], **args)
    # Mesmo hospital analisado duas vezes, com as contagens do que ficou de fora.
    disguised = study["run"]("HOSP-B", study["centers"]["HOSP-A"])
    with pytest.raises(ValueError, match="diferem da coorte congelada"):
        g2.combine([parts[0], disguised], **args)
    swapped = study["run"]("HOSP-B", [{**r, "score": 0.5} for r in study["centers"]["HOSP-A"]])
    with pytest.raises(ValueError, match="diferem da coorte congelada"):
        g2.combine([swapped, study["run"]("HOSP-A", study["centers"]["HOSP-B"])], **args)
    twice = study["centers"]["HOSP-A"]
    with pytest.raises(ValueError, match="repetido"):
        study["run"]("HOSP-A", [*twice, twice[5]])

    study["plan"].write_text("plano alterado", encoding="utf-8")
    with pytest.raises(ValueError, match="congelamento não confere"):
        study["run"]("HOSP-A")
    study["refreeze"]()
    with pytest.raises(ValueError, match="não cita este código"):
        study["run"]("HOSP-A")


def test_output_is_never_overwritten(
    g2: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.json"
    output.write_text("primeira análise", encoding="utf-8")
    argv = ["x", "combine", "--results", "a", "--freeze", "f", "--cohort-commitment", "c"]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        g2.main()
    assert error.value.code == 2
    assert output.read_text(encoding="utf-8") == "primeira análise"
