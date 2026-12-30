#!/usr/bin/env python3
"""Treino do modelo próprio de RX de tórax, conforme ``configs/train/xr-own-v1.yaml``.

    python scripts/train_xr_own.py cache --work DIR     # baixa o NIH e guarda só 224 x 224
    python scripts/train_xr_own.py train --work DIR     # retomável; CPU ou GPU
    python scripts/train_xr_own.py export --work DIR    # temperatura, limiar e safetensors

``cache`` lê os 12 arquivos oficiais em fluxo: nenhuma imagem original fica em disco. A entrada é
a mesma do produto (``xrv_input``). ``export`` usa só a parte de calibração. Este script nunca lê
o Open-i nem os rótulos do split de teste.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "configs" / "train" / "xr-own-v1.yaml"
SIZE = 224
CHECKPOINT_STEPS = 200


def load_spec() -> dict[str, Any]:
    spec: dict[str, Any] = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    return spec


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
def assign_split(patient: str, spec: dict[str, Any]) -> str:
    """Partição do paciente; depende só do id do modelo e do paciente."""
    digest = hashlib.sha256(f"{spec['id']}:{patient}".encode()).hexdigest()
    u = int(digest[:13], 16) / 16**13
    validation = spec["data"]["validation_fraction"]
    if u < validation:
        return "validation"
    if u < validation + spec["data"]["calibration_fraction"]:
        return "calibration"
    return "train"


def load_table(work: Path, spec: dict[str, Any]) -> Any:
    """Uma linha por imagem de adulto do NIH, com partição e rótulos."""
    import pandas as pd

    from radiologyai.data.nih_cxr14 import _parse_age

    table = pd.read_csv(work / "Data_Entry_2017_v2020.csv", dtype=str)
    test = set((work / "test_list.txt").read_text().split())
    train_val = set((work / "train_val_list.txt").read_text().split())
    if test & train_val or len(test) + len(train_val) != len(table):
        raise SystemExit("listas oficiais do NIH inconsistentes com o CSV")
    age = table["Patient Age"].map(_parse_age)
    table["split"] = [
        "test" if name in test else assign_split(patient, spec)
        for name, patient in zip(table["Image Index"], table["Patient ID"], strict=True)
    ]
    findings = table["Finding Labels"].str.split("|")
    for label in spec["labels"]:
        table[label] = [int(label in row) for row in findings]
    if spec["data"]["adults_only"]:
        table = table[age.ge(18).fillna(False)]
    in_test = set(table.loc[table["split"] == "test", "Patient ID"])
    if in_test & set(table.loc[table["split"] != "test", "Patient ID"]):
        raise SystemExit("paciente em treino e teste")
    return table.reset_index(drop=True)


def _plane(item: tuple[str, bytes]) -> tuple[str, bytes]:
    from predict_xr_common import raster_image

    from radiologyai.analysis.adapters.xr_common import xrv_input

    name, data = item
    return name, xrv_input(raster_image(data), SIZE).astype(np.float16).tobytes()


def cache_archive(name: str, url: str, out: Path) -> None:
    """Um arquivo do NIH -> ``.f16`` (planos) + ``.txt`` (nomes, na mesma ordem)."""
    names: list[str] = []
    partial = out / f"{name}.part"

    def members(archive: tarfile.TarFile) -> Any:
        for member in archive:
            if member.isfile() and member.name.endswith(".png"):
                handle = archive.extractfile(member)
                assert handle is not None
                yield Path(member.name).name, handle.read()

    started = time.monotonic()
    with (
        urllib.request.urlopen(url, timeout=120) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
        partial.open("wb") as target,
        ProcessPoolExecutor() as pool,
    ):
        batch: list[tuple[str, bytes]] = []
        source = members(archive)
        while True:
            batch = [item for _, item in zip(range(256), source, strict=False)]
            if not batch:
                break
            for key, data in pool.map(_plane, batch, chunksize=16):
                names.append(key)
                target.write(data)
    (out / f"{name}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    partial.replace(out / f"{name}.f16")
    log(f"{name}: {len(names)} imagens em {time.monotonic() - started:.0f} s")


def cache(work: Path) -> None:
    from fetch_nih_cxr14 import IMAGE_ARCHIVES, METADATA, verify_metadata

    planes = work / "planes"
    planes.mkdir(parents=True, exist_ok=True)
    for name, url in METADATA:
        if not (work / name).is_file():
            urllib.request.urlretrieve(url, work / name)
    if not verify_metadata(work):
        raise SystemExit("metadados do NIH não conferem")
    for name, url in IMAGE_ARCHIVES:
        if (planes / f"{name}.f16").is_file():
            continue
        for attempt in range(4):
            try:
                cache_archive(name, url, planes)
                break
            except (OSError, tarfile.TarError, EOFError) as error:
                log(f"{name}: tentativa {attempt + 1} falhou: {error}")
                time.sleep(5 * 2**attempt)
        else:
            raise SystemExit(f"{name}: download falhou")


class Planes:
    """Acesso por nome de imagem aos planos em disco."""

    def __init__(self, work: Path) -> None:
        self.maps: list[Any] = []
        self.where: dict[str, tuple[int, int]] = {}
        for listing in sorted((work / "planes").glob("*.txt")):
            names = listing.read_text(encoding="utf-8").split()
            data = np.memmap(listing.with_suffix(".f16"), dtype=np.float16, mode="r")
            self.maps.append(data.reshape(len(names), SIZE, SIZE))
            self.where.update({n: (len(self.maps) - 1, i) for i, n in enumerate(names)})

    def batch(self, names: Any) -> Any:
        import torch

        where = (self.where[name] for name in names)
        stack = np.stack([self.maps[m][i] for m, i in where]).astype(np.float32)
        return torch.from_numpy(stack)[:, None]


# --------------------------------------------------------------------------- #
# Modelo e treino
# --------------------------------------------------------------------------- #
def build_model(n_labels: int, init: Path | None) -> Any:
    """DenseNet121 da torchxrayvision; ``init`` traz os pesos ImageNet da torchvision."""
    import re

    import torch
    import torchxrayvision as xrv

    model = xrv.models.DenseNet(weights=None, num_classes=n_labels, op_threshs=None)
    model.op_threshs = None
    model.apply_sigmoid = False
    if init is None:
        return model
    state = torch.load(init, map_location="cpu", weights_only=True)
    # Chaves antigas da torchvision: "norm.1" -> "norm1".
    old = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\..*)$")
    state = {old.sub(r"\1\2", key): value for key, value in state.items()}
    # A entrada vai de -1024 a 1024 com 1 canal; a do ImageNet, cerca de -2 a 2 com 3 canais.
    state["features.conv0.weight"] = state["features.conv0.weight"].sum(1, keepdim=True) / 512
    state = {key: value for key, value in state.items() if not key.startswith("classifier.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if unexpected or sorted(missing) != ["classifier.bias", "classifier.weight"]:
        raise SystemExit(f"pesos iniciais incompatíveis: {missing} {unexpected}")
    return model


def augment(x: Any, config: dict[str, float], generator: Any) -> Any:
    """Rotação, escala, translação, contraste e brilho; o que sai do quadro vira preto."""
    import torch

    n = x.shape[0]
    u = torch.rand(n, 6, generator=generator) * 2 - 1
    angle = u[:, 0] * math.radians(config["rotation_deg"])
    zoom = 1 / (1 + u[:, 1] * config["scale"])
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    shift = u[:, 2:4] * 2 * config["translate"]
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1
    )
    grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
    unit = (x + 1024) / 2048
    unit = torch.nn.functional.grid_sample(unit, grid.to(x.device), align_corners=False)
    gain = (1 + u[:, 4] * config["contrast"]).view(-1, 1, 1, 1).to(x.device)
    bias = (u[:, 5] * config["brightness"]).view(-1, 1, 1, 1).to(x.device)
    return ((unit - 0.5) * gain + 0.5 + bias).clamp(0, 1) * 2048 - 1024


def predict(model: Any, planes: Planes, names: Any, device: str) -> np.ndarray:
    import torch

    model.eval()
    parts = []
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        for start in range(0, len(names), 64):
            x = planes.batch(names[start : start + 64]).to(device)
            parts.append(model(x.to(memory_format=torch.channels_last)).float().cpu().numpy())
    return np.concatenate(parts)


def label_aurocs(y: np.ndarray, logits: np.ndarray, labels: list[str]) -> dict[str, float]:
    from radiologyai.evaluation.metrics import auroc

    return {name: round(auroc(y[:, k], logits[:, k]), 4) for k, name in enumerate(labels)}


def train(work: Path) -> None:
    import torch

    spec, device = load_spec(), "cuda" if torch.cuda.is_available() else "cpu"
    config, labels = spec["train"], spec["labels"]
    table, planes = load_table(work, spec), Planes(work)
    absent = set(table["Image Index"]) - set(planes.where)
    if absent:
        raise SystemExit(f"{len(absent)} imagens fora do cache; rode cache")
    parts = dict(iter(table.groupby("split")))
    fit, validation = parts["train"], parts["validation"]
    log(f"{device} | " + ", ".join(f"{k}: {len(v)}" for k, v in parts.items()))

    init = work / "imagenet-densenet121.pth"
    if not init.is_file():
        urllib.request.urlretrieve(spec["model"]["init"], init)
    torch.manual_seed(config["seed"])
    model = build_model(len(labels), init).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=config["weight_decay"])
    size = config["batch_size"]
    steps = len(fit) // size
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, config["max_lr"], total_steps=steps * config["epochs"], pct_start=0.1
    )
    state_path = work / "state.pt"
    position, history = 0, []
    if state_path.is_file():
        state = torch.load(state_path, map_location=device, weights_only=True)
        if state["spec_sha256"] != hashlib.sha256(SPEC.read_bytes()).hexdigest():
            raise SystemExit("o ponto de retomada é de outra especificação")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        position, history = state["position"], state["history"]
        log(f"retomando no passo {position}")

    def save() -> None:
        temporary = state_path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "position": position,
                "history": history,
                "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
            },
            temporary,
        )
        temporary.replace(state_path)

    names, y = fit["Image Index"].to_numpy(), fit[labels].to_numpy(np.float32)
    started, first, running = time.monotonic(), position, 0.0
    for epoch in range(position // steps, config["epochs"]):
        order = np.random.default_rng([config["seed"], epoch]).permutation(len(fit))
        model.train()
        for step in range(position - epoch * steps, steps):
            chosen = np.sort(order[step * size : (step + 1) * size])
            # Semente por passo: a retomada repete exatamente o mesmo aumento.
            generator = torch.Generator().manual_seed(config["seed"] * 10**6 + position)
            x = augment(planes.batch(names[chosen]).to(device), config["augmentation"], generator)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(x.to(memory_format=torch.channels_last))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float(), torch.from_numpy(y[chosen]).to(device)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            position += 1
            running += loss.item()
            if not math.isfinite(running):
                raise SystemExit("perda não finita")
            if position % CHECKPOINT_STEPS == 0:
                rate = (position - first) * size / (time.monotonic() - started)
                left = (steps * config["epochs"] - position) * size / rate / 60
                mean = running / CHECKPOINT_STEPS
                log(f"passo {position} perda {mean:.4f} | {rate:.0f} img/s | faltam {left:.0f} min")
                running = 0.0
                save()
        scores = label_aurocs(
            validation[labels].to_numpy(),
            predict(model, planes, validation["Image Index"].to_numpy(), device),
            labels,
        )
        macro = round(float(np.mean(list(scores.values()))), 4)
        history.append({"epoch": epoch + 1, "validation_macro_auroc": macro, "auroc": scores})
        torch.save(model.state_dict(), work / f"epoch-{epoch + 1}.pt")
        log(f"época {epoch + 1}: validação macro {macro}, cardiomegalia {scores['Cardiomegaly']}")
        save()


# --------------------------------------------------------------------------- #
# Exportação
# --------------------------------------------------------------------------- #
def fit_temperature(y: np.ndarray, logit: np.ndarray) -> float:
    """Temperatura que minimiza a entropia cruzada; não altera a ordem dos escores."""
    from scipy.optimize import minimize_scalar

    def loss(log_t: float) -> float:
        z = logit / math.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    return math.exp(float(minimize_scalar(loss, bounds=(-2.0, 2.0), method="bounded").x))


def export(work: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from radiologyai.catalog import load_protocol
    from radiologyai.evaluation.metrics import threshold_for_sensitivity, threshold_for_specificity

    spec, protocol = load_spec(), load_protocol()
    labels = spec["labels"]
    history = torch.load(work / "state.pt", map_location="cpu", weights_only=True)["history"]
    if len(history) != spec["train"]["epochs"]:
        raise SystemExit(f"treino incompleto: {len(history)} de {spec['train']['epochs']} épocas")
    best = max(history, key=lambda row: row["validation_macro_auroc"])
    model = build_model(len(labels), None)
    state = torch.load(work / f"epoch-{best['epoch']}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    table = load_table(work, spec)
    part = table[table["split"] == "calibration"]
    logits = predict(model, Planes(work), part["Image Index"].to_numpy(), "cpu")
    heads = {}
    for k, name in enumerate(labels):
        y, z = part[name].to_numpy(), logits[:, k].astype(np.float64)
        heads[name] = {
            "positives": int(y.sum()),
            "temperature": round(fit_temperature(y, z), 6),
            "rule_out_logit": threshold_for_sensitivity(y, z, protocol.rule_out_sensitivity_target),
            "rule_in_logit": threshold_for_specificity(y, z, protocol.rule_in_specificity_target),
        }
    weights = work / f"{spec['id']}.safetensors"
    # float16 perde menos de 0,1% por peso e metade do tamanho; o que se avalia é este arquivo.
    save_file(
        {
            key: (value.half() if value.is_floating_point() else value).contiguous().clone()
            for key, value in model.state_dict().items()
            if key != "op_threshs"
        },
        weights,
        metadata={"labels": json.dumps(labels), "spec": spec["id"]},
    )
    report = {
        "id": spec["id"],
        "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "weights": {
            "filename": weights.name,
            "bytes": weights.stat().st_size,
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        },
        "selected_epoch": best["epoch"],
        "history": history,
        "images": {k: int(v) for k, v in table["split"].value_counts().items()},
        "patients": {k: int(v) for k, v in table.groupby("split")["Patient ID"].nunique().items()},
        "calibration": heads,
        "torch": torch.__version__,
    }
    (work / f"{spec['id']}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log(f"{weights} ({report['weights']['bytes']} bytes), época {best['epoch']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("cache", "train", "export"))
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    {"cache": cache, "train": train, "export": export}[args.command](args.work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
