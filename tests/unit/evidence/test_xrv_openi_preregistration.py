"""Pré-registro TorchXRayVision no Open-i: geração dos itens e entrada por modelo.

Nada aqui carrega pesos, lê imagem real ou calcula métrica: só manifestos, o plano
versionado e adaptadores falsos.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from radiologyai.evidence.leakage import assess_leakage, lineage

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / "evidence" / "measured" / "plan.yaml"
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


xne = _load("xrv_nih_evidence")
pxx = _load("predict_xr_xrv")

NEW = ("xrv-resnet50-res512-all", "xrv-densenet121-res224-rsna")


@pytest.fixture(autouse=True)
def _canonical_weights_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """O plano versionado grava o diretório de pesos da bancada; o CI aponta MEDAI_CACHE
    para outro lugar, então a geração usa o diretório que o próprio plano registra."""
    raw = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    dirs = {
        Path(j["weights"]["model"]).parent
        for j in raw["jobs"]
        if str(j.get("model_id", "")).startswith("xrv-densenet121-")
        and "model" in (j.get("weights") or {})
    }
    assert len(dirs) == 1, dirs
    monkeypatch.setattr(xne, "WEIGHTS_DIR", dirs.pop())


def _plan_jobs() -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    return {j["id"]: j for j in raw["jobs"]}


# --------------------------------------------------------------------------- #
# Itens do plano
# --------------------------------------------------------------------------- #
def test_existing_items_regenerate_identically():
    jobs = _plan_jobs()
    generated = xne.plan_jobs(list(xne.DATASETS), "measure", None)
    assert len(generated) == 152
    for job in generated:
        assert jobs[job["id"]] == job, job["id"]


def test_preregistered_items_are_in_plan_as_pending_and_unchanged():
    jobs = _plan_jobs()
    mine = {k: v for k, v in jobs.items() if v.get("model_id") in NEW}
    assert mine, "itens pré-registrados ausentes do plano"
    reasons = {v["reason"] for v in mine.values()}
    assert len(reasons) == 1
    generated = xne.plan_jobs(["openi-frontal"], "pending", reasons.pop(), NEW)
    assert {j["id"]: j for j in generated} == mine
    assert all(v["status"] == "pending" and v["dataset_id"] == "openi" for v in mine.values())


def test_preregistered_labels_are_manifest_heads_in_openi_map():
    ids = {j["id"] for j in xne.plan_jobs(["openi-frontal"], "pending", "r", NEW)}
    rsna = {i.split("#")[1] for i in ids if i.startswith("xrv-densenet121-res224-rsna@")}
    resnet = {i.split("#")[1] for i in ids if i.startswith("xrv-resnet50-res512-all@")}
    assert rsna == {"pneumonia", "lung_opacity"}
    # lung_lesion não é cabeça treinada do resnet50 (sem limiar na biblioteca)
    assert resnet == set(xne.OPENI_MAP) - {"lung_lesion"}


@pytest.mark.parametrize("model_id", NEW)
def test_preregistered_training_keys_resolve_and_do_not_touch_openi(model_id):
    man = xne._manifest(model_id)
    training = tuple(man["training_data"])
    for key in training:
        lineage(key)  # chave desconhecida levantaria EvidenceError
    assert "openi" not in training
    assert assess_leakage("openi", training)[0] == "none"


def test_all_weights_trained_on_openi_stay_known():
    man = xne._manifest("xrv-densenet121-res224-all")
    assert assess_leakage("openi", tuple(man["training_data"]))[0] == "known"


def test_preregistered_caveats_replace_pc_choice_and_fragments():
    for job in xne.plan_jobs(["openi-frontal"], "pending", "r", NEW):
        assert xne.OPENI_PC_CAVEAT not in job["caveats"]
        assert xne.FRAGMENTS_CAVEAT not in job["caveats"]
        assert any(c.startswith("Pré-registrado em 2027-01-02") for c in job["caveats"])


def test_preregistered_models_only_on_openi():
    with pytest.raises(ValueError, match="só foi pré-registrado"):
        xne.plan_jobs(["nih-cxr14-test"], "pending", "r", NEW)
    with pytest.raises(SystemExit):
        xne.main(["plan", "--models", NEW[0], "--status", "pending", "--reason", "r"])


# --------------------------------------------------------------------------- #
# Inferência: cada modelo no lado de entrada do próprio adaptador
# --------------------------------------------------------------------------- #
class _FakeAdapter:
    def __init__(self, size: int, n_heads: int = 3) -> None:
        self._size = size
        self._heads = {f"h{k}": k for k in range(n_heads)}
        self.seen: list[tuple[int, ...]] = []

    def logits(self, batch: Any) -> Any:
        import torch

        self.seen.append(tuple(batch.shape))
        return torch.zeros((batch.shape[0], len(self._heads)))


class _FakeProv:
    def model_dump(self) -> dict[str, str]:
        return {"fake": "yes"}


def test_models_grouped_by_input_size():
    adapters = {
        "a": (_FakeAdapter(224), _FakeProv()),
        "b": (_FakeAdapter(512), _FakeProv()),
        "c": (_FakeAdapter(224), _FakeProv()),
    }
    assert pxx.models_by_input_size(adapters) == {224: ["a", "c"], 512: ["b"]}
    assert pxx.preprocessing_note(512).endswith("xrv_input(size=512)")


def test_resnet50_library_resolution_is_512():
    xrv = pytest.importorskip("torchxrayvision")
    man = xne._manifest("xrv-resnet50-res512-all")
    key = man["source"]["library_weights"]
    assert xrv.models.model_urls[key]["input_resolution"] == 512
    rsna = xne._manifest("xrv-densenet121-res224-rsna")["source"]["library_weights"]
    assert xrv.models.model_urls[rsna]["input_resolution"] == 224


def test_run_shard_feeds_each_model_its_own_size(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import radiologyai.analysis.adapters.xr_common as xr_common

    adapters = {
        "m224": (_FakeAdapter(224), _FakeProv()),
        "m512": (_FakeAdapter(512), _FakeProv()),
    }
    rows = [
        {"bytes": b"img%d" % k, "image_id": f"i{k}", "view": "PA", "age": 50, "sex": "F"}
        for k in range(5)
    ]
    monkeypatch.setitem(pxx.SOURCES, "fake", lambda _shard: iter([dict(r) for r in rows]))
    monkeypatch.setattr(pxx, "load_adapters", lambda ids: {m: adapters[m] for m in ids})
    monkeypatch.setattr(pxx, "raster_image", lambda data, **_kw: data)
    monkeypatch.setattr(
        xr_common, "xrv_input", lambda _image, size: np.zeros((size, size), np.float32)
    )
    monkeypatch.setattr(pxx, "_ROOT", [tmp_path])
    monkeypatch.setattr(pxx, "BATCH", 2)
    monkeypatch.setattr(pxx, "git_sha", lambda: "0" * 40)

    pxx.run_shard("fake", 0, ["m224", "m512"])

    assert adapters["m224"][0].seen == [(2, 1, 224, 224), (2, 1, 224, 224), (1, 1, 224, 224)]
    assert adapters["m512"][0].seen == [(2, 1, 512, 512), (2, 1, 512, 512), (1, 1, 512, 512)]
    import json

    import pandas as pd

    for mid, size in (("m224", 224), ("m512", 512)):
        out = pxx.part_path(mid, "fake", 0)
        assert len(pd.read_parquet(out)) == 5
        meta = json.loads(out.with_suffix(".json").read_text())
        assert meta["preprocessing"].endswith(f"xrv_input(size={size})")
