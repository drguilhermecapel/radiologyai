"""Treino do modelo próprio: partição, retomada idêntica e exportação do que foi escolhido."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def own(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "train_xr_own", REPO / "scripts" / "train_xr_own.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny(own: ModuleType, monkeypatch: pytest.MonkeyPatch, work: Path) -> dict[str, Any]:
    """Dois rótulos fáceis (mancha à esquerda, mancha à direita), imagens de 64 pixels."""
    pytest.importorskip("torchxrayvision")
    pytest.importorskip("safetensors")
    spec = own.load_spec()
    spec["labels"] = ["Cardiomegaly", "Effusion"]
    spec["data"] |= {"validation_fraction": 0.25, "calibration_fraction": 0.25}
    spec["train"] |= {"batch_size": 8, "epochs": 2}
    monkeypatch.setattr(own, "load_spec", lambda: spec)
    monkeypatch.setattr(own, "SIZE", 64)
    monkeypatch.setattr(own, "CHECKPOINT_STEPS", 3)
    rng = np.random.default_rng(0)
    n = 160
    y = rng.random((n, 2)) < 0.5
    x = rng.normal(-600, 100, (n, 64, 64))
    x[y[:, 0], 20:40, 8:24] += 1200
    x[y[:, 1], 20:40, 40:56] += 1200
    names = [f"{i:04d}.png" for i in range(n)]
    planes = work / "planes"
    planes.mkdir(parents=True)
    x.astype(np.float16).tofile(planes / "a.f16")
    (planes / "a.txt").write_text("\n".join(names), encoding="utf-8")
    pd.DataFrame(
        {
            "Image Index": names,
            "Finding Labels": [
                "|".join(np.array(spec["labels"])[row]) if row.any() else "No Finding" for row in y
            ],
            "Patient ID": [str(i) for i in range(n)],
            "Patient Age": ["9" if i == 0 else "50" for i in range(n)],
        }
    ).to_csv(work / "Data_Entry_2017_v2020.csv", index=False)
    (work / "test_list.txt").write_text("\n".join(names[-20:]), encoding="utf-8")
    (work / "train_val_list.txt").write_text("\n".join(names[:-20]), encoding="utf-8")
    torch.save(own.build_model(2, None).state_dict(), work / "init-source.pt")
    monkeypatch.setattr(own, "build_model", _build(own.build_model, work))
    (work / "imagenet-densenet121.pth").touch()
    return spec


def _build(original: Any, work: Path) -> Any:
    def build(n_labels: int, init: Path | None) -> Any:
        model = original(n_labels, None)
        if init is not None:
            model.load_state_dict(torch.load(work / "init-source.pt", weights_only=True))
        return model

    return build


def test_split_is_by_patient_and_excludes_minors(
    own: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _tiny(own, monkeypatch, tmp_path)
    table = own.load_table(tmp_path, spec)
    assert "0000.png" not in set(table["Image Index"])
    assert (table["split"] == "test").sum() == 20
    real = yaml_spec(own)
    shares = [own.assign_split(str(i), real) for i in range(20000)]
    assert shares.count("validation") / 20000 == pytest.approx(0.075, abs=0.006)
    assert shares.count("calibration") / 20000 == pytest.approx(0.075, abs=0.006)
    assert own.assign_split("7", real) == own.assign_split("7", real)


def yaml_spec(own: ModuleType) -> dict[str, Any]:
    import yaml

    data: dict[str, Any] = yaml.safe_load(own.SPEC.read_text(encoding="utf-8"))
    return data


def test_interrupted_training_ends_with_the_same_weights(
    own: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tiny(own, monkeypatch, tmp_path)  # pula o teste sem os extras de ML
    from safetensors.torch import load_file

    own.train(tmp_path)
    whole = torch.load(tmp_path / "state.pt", weights_only=True)
    with pytest.raises(SystemExit, match="incompleto"):
        _export_with_history(own, tmp_path, whole, whole["history"][:1])

    (tmp_path / "state.pt").unlink()
    real_save, calls = torch.save, []

    def crash(obj: Any, path: Any) -> None:
        real_save(obj, path)
        if str(path).endswith(".tmp"):
            calls.append(path)
            if len(calls) == 2:
                (tmp_path / "state.tmp").replace(tmp_path / "state.pt")
                raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", crash)
    with pytest.raises(KeyboardInterrupt):
        own.train(tmp_path)
    monkeypatch.setattr(torch, "save", real_save)
    own.train(tmp_path)
    resumed = torch.load(tmp_path / "state.pt", weights_only=True)
    assert resumed["position"] == whole["position"]
    for key, value in whole["model"].items():
        assert torch.allclose(value.float(), resumed["model"][key].float(), atol=1e-5), key

    own.export(tmp_path)
    report = json.loads((tmp_path / "xr-own-v1.json").read_text(encoding="utf-8"))
    history = report["history"]
    assert report["selected_epoch"] == 1 + int(
        np.argmax([row["validation_macro_auroc"] for row in history])
    )
    assert max(row["validation_macro_auroc"] for row in history) > 0.8
    exported = load_file(tmp_path / "xr-own-v1.safetensors")
    chosen = torch.load(tmp_path / f"epoch-{report['selected_epoch']}.pt", weights_only=True)
    assert set(exported) == set(chosen)
    key = "classifier.weight"
    assert torch.allclose(exported[key].float(), chosen[key], atol=1e-3)


def _export_with_history(own: ModuleType, work: Path, state: Any, history: Any) -> None:
    torch.save(state | {"history": history}, work / "state.pt")
    try:
        own.export(work)
    finally:
        torch.save(state, work / "state.pt")


def test_temperature_recovers_the_inflation(own: ModuleType) -> None:
    rng = np.random.default_rng(1)
    logit = rng.normal(-1, 1.5, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-logit))).astype(int)
    assert own.fit_temperature(y, logit * 2) == pytest.approx(2.0, rel=0.05)


def test_augmentation_keeps_side_and_range(own: ModuleType) -> None:
    x = torch.full((16, 1, 64, 64), -1024.0)
    x[:, :, 20:40, 44:60] = 1024  # à direita do quadro
    config = yaml_spec(own)["train"]["augmentation"]
    out = own.augment(x, config, torch.Generator().manual_seed(0))
    assert float(out.min()) >= -1024
    assert float(out.max()) <= 1024
    assert bool((out[..., 32:].mean((1, 2, 3)) > out[..., :32].mean((1, 2, 3))).all())
    assert not torch.equal(out, x)
