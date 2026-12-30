"""Avaliação do modelo próprio: o que o plano declara e as contas da comparação."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest
import yaml

np = pytest.importorskip("numpy")
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def evaluation(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import evaluate_xr_own

    return evaluate_xr_own


def test_plan_holds_every_declared_item(evaluation: ModuleType) -> None:
    plan = yaml.safe_load((REPO / "evidence" / "measured" / "plan.yaml").read_text("utf-8"))
    in_plan = {job["id"]: job for job in plan["jobs"] if job.get("model_id") == "xr-own-v1"}
    declared = {job["id"]: job for job in evaluation.plan_jobs()}
    assert set(in_plan) == set(declared)
    # Só o status, o motivo e o manifesto mudam entre declarar e medir.
    free = {"status", "reason", "manifest"}
    for key, job in declared.items():
        fixed = {k: v for k, v in job.items() if k not in free}
        assert {k: v for k, v in in_plan[key].items() if k not in free} == fixed
    datasets = [key.split("@")[1].split("#")[0] for key in declared]
    assert {name: datasets.count(name) for name in set(datasets)} == {
        "openi-frontal": 13,
        "nih-cxr14-test": 14,
        "vindr-cxr-test": 11,
    }


def test_paired_difference_uses_the_same_replicates(evaluation: ModuleType) -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.3).astype(np.int64)
    patients = np.array([f"p{i // 2}" for i in range(600)])
    good = y + rng.normal(size=600)
    same = evaluation.paired_difference(patients, y, good, good * 3)
    assert same["difference"] == {"auroc": 0.0, "ci95": [0.0, 0.0]}
    assert 250 < same["n_images"] < 350  # só a metade de teste
    worse = evaluation.paired_difference(patients, y, good, rng.normal(size=600))
    assert worse["difference"]["ci95"][0] > 0
    assert worse["within_margin"] is True
    assert evaluation.paired_difference(patients, y, -good, good)["within_margin"] is False
    rare = np.where(np.arange(600) < 20, 1, 0)
    assert evaluation.paired_difference(patients, rare, good, good)["within_margin"] is None


def test_transported_threshold_is_not_refitted(evaluation: ModuleType) -> None:
    y = np.array([0, 0, 0, 1, 1] * 20)
    logits = np.array([-2.0, -1.0, 1.0, 0.5, 2.0] * 20)
    patients = np.arange(100).astype(str)
    out = evaluation.transported(patients, y, logits, {"rule_out_logit": 0.0, "rule_in_logit": 1.5})
    assert out["rule_out"]["sensitivity"]["value"] == 1.0
    assert out["rule_out"]["specificity"]["value"] == pytest.approx(2 / 3)
    assert out["rule_in"]["sensitivity"]["value"] == 0.5
    assert out["rule_in"]["specificity"]["value"] == 1.0


def test_nih_test_reads_the_official_table(evaluation: ModuleType, tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    (tmp_path / "Data_Entry_2017_v2020.csv").write_text(
        "Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Gender,"
        "View Position\n"
        "00000001_000.png,Cardiomegaly|Effusion,0,1,57,M,PA\n"
        "00000002_000.png,No Finding,0,2,9,F,AP\n"
        "00000003_000.png,Cardiomegaly,0,3,60,F,PA\n",
        encoding="utf-8",
    )
    (tmp_path / "test_list.txt").write_text("00000001_000.png\n00000002_000.png\n")
    table = evaluation.nih_test(tmp_path)
    assert table["image_id"].tolist() == ["00000001_000.png", "00000002_000.png"]
    assert table["sex"].tolist() == ["M", "F"]
    assert table["age"].tolist() == [57.0, 9.0]
    assert table["y_cardiomegaly"].tolist() == [1, 0]
    assert table["y_pleural_effusion"].tolist() == [1, 0]
