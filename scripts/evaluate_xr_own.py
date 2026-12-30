#!/usr/bin/env python3
"""Avaliação do ``xr-own-v1``, escrita antes de existir modelo treinado.

    python scripts/evaluate_xr_own.py jobs                  # declara os itens no plano (pending)
    python scripts/evaluate_xr_own.py predict --work DIR    # Open-i e teste do NIH
    python scripts/evaluate_xr_own.py compare --work DIR --comparator-weights PC.pt

As métricas de ``jobs`` são calculadas por ``evidence_run.py``, como nos modelos de terceiros.
``compare`` mede, no Open-i, a diferença pareada contra o peso ``pc`` e o desempenho dos limiares
fixados na calibração do NIH, que é o que um hospital receberia.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from predict_xr_common import EVAL_PREDS, raster_image, write_json  # noqa: E402
from predict_xr_xrv import N_SHARDS, NIH_TO_SLUG, openi_rows  # noqa: E402
from train_xr_own import Planes, build_model, load_spec, log, predict  # noqa: E402
from xrv_nih_evidence import DATASETS  # noqa: E402

from radiologyai.evidence.provenance import git_state, sha256_file  # noqa: E402

MODEL = "xr-own-v1"
COMPARATOR = "xrv-densenet121-res224-pc"
WEIGHTS = f"/root/medai-cache/weights/registry/{MODEL}/{MODEL}.safetensors"
_CONDITION_NAMES = {
    "fibrosis": "pulmonary_fibrosis",
    "mass": "lung_mass",
    "nodule": "lung_nodule",
}
CONDITIONS = {slug: f"cxr.{_CONDITION_NAMES.get(slug, slug)}" for slug in NIH_TO_SLUG.values()}
CAVEATS = (
    "Treino, época, temperatura e limiares definidos só no train_val do NIH "
    "(configs/train/xr-own-v1.yaml), publicados no git antes do treino.",
    "O Open-i já tinha sido medido com modelos de terceiros neste projeto; nenhuma escolha de "
    "treino usou esses resultados.",
)


def slugs(dataset: str) -> list[str]:
    known = set(NIH_TO_SLUG.values())
    return [slug for slug in DATASETS[dataset]["map"] if slug in known]


def plan_jobs() -> list[dict[str, Any]]:
    jobs = []
    for dataset in ("openi-frontal", "nih-cxr14-test"):
        info = DATASETS[dataset]
        internal = dataset == "nih-cxr14-test"
        # As ressalvas herdadas valem para os dados; as que falam dos pesos pc, não.
        inherited = [c for c in info["caveats"] if "Pesos pc" not in c and "Inferência" not in c]
        for slug in slugs(dataset):
            jobs.append(
                {
                    "id": f"{MODEL}@{dataset}#{slug}",
                    "status": "pending",
                    "reason": "especificado em configs/train/xr-own-v1.yaml, ainda em treino",
                    "model_id": MODEL,
                    "dataset_id": info["dataset_id"],
                    "label": slug,
                    "condition_id": CONDITIONS[slug],
                    "predictions": f"{MODEL}/{dataset}/evidence.parquet",
                    "label_column": slug,
                    "score_scale": "logit",
                    "training_data": ["nih-cxr14"],
                    **({"internal_holdout": True} if internal else {}),
                    "reference_standard": info["reference_standard"],
                    "population": info["population"],
                    "weights": {"model": WEIGHTS},
                    "caveats": [*inherited, *CAVEATS],
                }
            )
    return jobs + vindr_jobs()


def vindr_jobs() -> list[dict[str, Any]]:
    """O primário de REG-10 §3.1a: os itens do VinDr já declarados para o peso ``nih``.

    Mesmos dados de treino, logo a mesma população, referência, ressalvas e vazamento.
    """
    import yaml
    from evidence_plan_append import PLAN

    sibling = "xrv-densenet121-res224-nih"
    jobs = []
    for job in yaml.safe_load(PLAN.read_text(encoding="utf-8"))["jobs"]:
        if job["id"].startswith(f"{sibling}@vindr-cxr-test#"):
            copy = {k: v for k, v in job.items() if k != "manifest"}
            for key in ("id", "model_id", "predictions"):
                copy[key] = job[key].replace(sibling, MODEL)
            copy["weights"] = {"model": WEIGHTS}
            copy["caveats"] = [
                c.replace("Pré-especificado em 2026-11-28", "Pré-especificado em 2026-12-30")
                for c in job["caveats"]
            ] + [CAVEATS[0]]
            jobs.append(copy)
    return jobs


def load_own(work: Path) -> Any:
    from safetensors.torch import load_file

    report = json.loads((work / f"{MODEL}.json").read_text(encoding="utf-8"))
    path = work / report["weights"]["filename"]
    if sha256_file(path) != report["weights"]["sha256"]:
        raise SystemExit("pesos diferentes dos descritos no relatório de treino")
    model = build_model(len(load_spec()["labels"]), None)
    state = {k: v.float() if v.is_floating_point() else v for k, v in load_file(path).items()}
    model.load_state_dict(state)
    return model, report


def openi_planes() -> tuple[Any, np.ndarray]:
    """Metadados e entradas do Open-i frontal, na mesma ordem e pré-processamento do produto."""
    import pandas as pd

    from radiologyai.analysis.adapters.xr_common import xrv_input

    rows, planes = [], []

    def source() -> Iterator[dict[str, Any]]:
        for shard in range(N_SHARDS):
            yield from openi_rows(shard)

    for row in source():
        image = raster_image(row.pop("bytes"), view=row["view"])
        planes.append(xrv_input(image, 224))
        rows.append(row)
    return pd.DataFrame(rows), np.stack(planes)


def infer(model: Any, planes: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    with torch.inference_mode():
        parts = [
            model(torch.from_numpy(planes[i : i + 64]).float()[:, None]).numpy()
            for i in range(0, len(planes), 64)
        ]
    return np.concatenate(parts)


def write_predictions(dataset: str, frame: Any, logits: np.ndarray) -> Path:
    out = frame[["patient_id", "image_id", "sex", "age", "view"]].copy()
    order = list(NIH_TO_SLUG.values())
    for slug in slugs(dataset):
        out[f"y_true__{slug}"] = frame[f"y_{slug}"].to_numpy()
        out[f"y_score__{slug}"] = logits[:, order.index(slug)].astype(np.float64)
    path = EVAL_PREDS / MODEL / dataset / "evidence.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    log(f"{len(out)} imagens -> {path}")
    return path


def nih_test(work: Path) -> Any:
    """Teste oficial completo, inclusive menores: a mesma população dos modelos de terceiros."""
    import pandas as pd

    from radiologyai.data.nih_cxr14 import _parse_age

    table = pd.read_csv(work / "Data_Entry_2017_v2020.csv", dtype=str)
    table = table[table["Image Index"].isin((work / "test_list.txt").read_text().split())]
    findings = table["Finding Labels"].str.split("|")
    return pd.DataFrame(
        {
            "patient_id": table["Patient ID"].to_numpy(),
            "image_id": table["Image Index"].to_numpy(),
            "sex": table["Patient Gender"].to_numpy(),
            "age": table["Patient Age"].map(_parse_age).to_numpy(dtype=float),
            "view": table["View Position"].to_numpy(),
            **{
                f"y_{slug}": [int(name in row) for row in findings]
                for name, slug in NIH_TO_SLUG.items()
            },
        }
    )


def run_predict(work: Path) -> None:
    model, _ = load_own(work)
    frame, planes = openi_planes()
    write_predictions("openi-frontal", frame, infer(model, planes))
    test = nih_test(work)
    logits = predict(model, Planes(work), test["image_id"].to_numpy(), "cpu")
    write_predictions("nih-cxr14-test", test, logits)


def paired_difference(patients: Any, y: Any, own: Any, other: Any) -> dict[str, Any]:
    """AUROC própria menos a do comparador, nas mesmas réplicas por laudo da metade de teste."""
    from radiologyai.catalog import load_protocol
    from radiologyai.evaluation import metrics
    from radiologyai.evaluation.protocol_eval import patient_split

    protocol = load_protocol()
    calibration = patient_split(
        patients,
        y,
        seed=protocol.random_seed,
        calibration_fraction=protocol.calibration_fraction,
    )
    patients, y, own, other = (np.asarray(v)[~calibration] for v in (patients, y, own, other))
    resampler = metrics.ClusterBootstrap(patients, seed=protocol.random_seed, strata=y)

    def pair(weights: Any) -> np.ndarray:
        return np.stack([metrics.weighted_auroc(y, score, weights) for score in (own, other)])

    point = pair(np.ones((1, y.size)))[:, 0]
    samples = np.concatenate([pair(b) for b in resampler.weights(protocol.bootstrap_iterations)], 1)
    intervals = {
        name: metrics.percentile_ci(values, protocol.ci_level)
        for name, values in (
            ("own", samples[0]),
            ("comparator", samples[1]),
            ("difference", samples[0] - samples[1]),
        )
    }
    estimates = {"own": point[0], "comparator": point[1], "difference": point[0] - point[1]}
    positive_patients = len(set(patients[y == 1]))
    negative_patients = len(set(patients)) - positive_patients
    margin = load_spec()["evaluation"]["margin"]["auroc"]
    enough = (
        positive_patients >= protocol.min_positive and negative_patients >= protocol.min_negative
    )
    return {
        "n_images": int(y.size),
        "n_positive": int(y.sum()),
        "positive_patients": positive_patients,
        "margin": margin,
        # None: casos insuficientes para decidir.
        "within_margin": bool(intervals["difference"][0] > -margin) if enough else None,
        **{
            name: {"auroc": float(estimates[name]), "ci95": [float(v) for v in intervals[name]]}
            for name in estimates
        },
    }


def transported(patients: Any, y: Any, logits: Any, calibration: dict[str, Any]) -> dict[str, Any]:
    """Sensibilidade e especificidade, em todo o Open-i, dos limiares fixados no NIH."""
    from radiologyai.catalog import load_protocol
    from radiologyai.evaluation import metrics

    protocol = load_protocol()
    out: dict[str, Any] = {}
    for role in ("rule_out", "rule_in"):
        threshold = calibration[f"{role}_logit"]
        resampler = metrics.ClusterBootstrap(patients, seed=protocol.random_seed, strata=y)
        point = metrics.weighted_rates_at(y, logits, threshold, np.ones((1, y.size)))
        blocks = [
            metrics.weighted_rates_at(y, logits, threshold, block)
            for block in resampler.weights(protocol.bootstrap_iterations)
        ]
        out[role] = {"logit": threshold} | {
            name: {
                "value": float(point[name][0]),
                "ci95": [
                    float(v)
                    for v in metrics.percentile_ci(
                        np.concatenate([b[name] for b in blocks]), protocol.ci_level
                    )
                ],
            }
            for name in ("sensitivity", "specificity")
        }
    return out


def run_compare(work: Path, comparator_weights: Path, output: Path) -> None:
    import torch

    from radiologyai.analysis.adapters.xr_xrv import build_xrv_classifier, trained_heads
    from radiologyai.evidence.plan import manifest_hashes

    if output.exists():
        raise SystemExit(f"{output} já existe; a comparação é feita uma vez")
    digest = sha256_file(comparator_weights)
    if digest not in manifest_hashes(COMPARATOR).values():
        raise SystemExit("pesos do comparador não conferem com o manifesto")
    sha, dirty = git_state()
    if dirty:
        raise SystemExit("árvore git modificada; faça commit antes de medir")
    model, report = load_own(work)
    # Pickle completo: só depois de conferido o sha256 do manifesto.
    checkpoint = torch.load(comparator_weights, map_location="cpu", weights_only=False)
    other = build_xrv_classifier("densenet", "densenet121-res224-pc", checkpoint)
    frame, planes = openi_planes()
    own, reference = infer(model, planes), infer(other, planes)
    heads = trained_heads("densenet121-res224-pc")
    patients = frame["patient_id"].to_numpy()
    labels = {}
    for k, (name, slug) in enumerate(NIH_TO_SLUG.items()):
        if slug in load_spec()["evaluation"]["margin"]["labels"]:
            y = frame[f"y_{slug}"].to_numpy(dtype=np.int64)
            theirs = reference[:, heads[name][0]]
            labels[slug] = {
                "paired_test_half": paired_difference(patients, y, own[:, k], theirs),
                "thresholds_locked_on_nih": transported(
                    patients, y, own[:, k], report["calibration"][name]
                ),
            }
    write_json(
        output,
        {
            "model": MODEL,
            "weights_sha256": report["weights"]["sha256"],
            "comparator": COMPARATOR,
            "comparator_sha256": digest,
            "dataset": "openi-frontal",
            "git_sha": sha,
            "labels": labels,
            "caveats": [
                "Medição retrospectiva de algoritmo isolado; NÃO é validação clínica.",
                *CAVEATS,
            ],
        },
    )
    log(f"gravado: {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("jobs", "predict", "compare"))
    parser.add_argument("--work", type=Path)
    parser.add_argument("--comparator-weights", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/eval") / MODEL / "comparison.json"
    )
    args = parser.parse_args()
    if args.command == "jobs":
        from evidence_plan_append import PLAN, append_jobs

        return append_jobs(plan_jobs(), PLAN, "\n  # Modelo próprio: declarado antes do treino.\n")
    if args.work is None or (args.command == "compare" and args.comparator_weights is None):
        parser.error("faltam --work ou --comparator-weights")
    if args.command == "predict":
        run_predict(args.work)
    else:
        run_compare(args.work, args.comparator_weights, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
