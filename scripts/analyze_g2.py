#!/usr/bin/env python3
"""Análise de G2 em duas etapas, sem que dado de paciente saia do hospital.

1. ``digest``  imprime o hash do código de análise. O plano de análise congelado tem de contê-lo.
2. ``center``  roda dentro de cada hospital e grava só agregados: estimativas, réplicas de
   bootstrap e contagens. Indeterminados e exames sem saída saem com o número exato: ele é
   dedutível das próprias estimativas (k/n), e o STARD pede que seja relatado. Contagem pequena
   por incidência é suprimida, com tudo que permitiria deduzi-la.
3. ``combine`` roda na coordenação: média das estimativas dos centros e o critério do primário.

A AUROC compara positivos e negativos do MESMO centro. O peso de cada centro é o número de pares
(positivos x negativos), fixado pelas contagens e não pelo resultado.

CSV de ``center``, uma linha por paciente: ``patient_pseudo,view,reference,score`` e, em
amostragem estratificada, ``stratum,sampling_probability``. ``reference`` é 0, 1 ou NA
(indeterminado após adjudicação); ``score`` vazio é exame sem saída do software.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from check_g2_cohort import PROTOCOL as G2_PROTOCOL
from check_g2_cohort import load_protocol as load_g2_protocol
from check_g2_cohort import reference_digest
from freeze_g2_manifest import verify_freeze_manifest

import radiologyai.evaluation.metrics as metrics
from radiologyai.catalog import load_protocol
from radiologyai.errors import RadiologyAIError

FORMAT = "radiologyai.g2-center/v1"
COMBINED = "radiologyai.g2-result/v1"
REQUIRED = {"patient_pseudo", "view", "reference", "score"}
VIEWS = ("PA", "AP")
COMMON = ("condition", "freeze_digest", "analysis_code_digest", "protocol_id")
CODE = (
    Path(__file__).resolve(),
    Path(metrics.__file__).resolve(),
    Path(metrics.__file__).resolve().parents[1] / "catalog" / "protocol.yaml",
    G2_PROTOCOL,
)


def code_digest() -> str:
    """Hash do que decide o resultado: este script, as métricas e os dois protocolos."""
    return hashlib.sha256(
        "".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in CODE).encode()
    ).hexdigest()


def _check_freeze(manifest: Path, **artifacts: Path) -> dict[str, Any]:
    result = verify_freeze_manifest(manifest, **artifacts)
    if not result["verified"]:
        raise ValueError("congelamento não confere: " + "; ".join(result["mismatches"]))
    data: dict[str, Any] = json.loads(manifest.read_text(encoding="utf-8"))
    if data["protocol_id"] != load_g2_protocol()["protocol_id"]:
        raise ValueError(f"congelamento de outro protocolo: {data['protocol_id']}")
    return data


def _read_cases(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        rows = list(reader)
    if not fields >= REQUIRED:
        raise ValueError(f"colunas obrigatórias: {', '.join(sorted(REQUIRED))}")
    weighted = "sampling_probability" in fields
    if weighted != ("stratum" in fields):
        raise ValueError("stratum e sampling_probability vêm juntos")
    patients: set[str] = set()
    out: dict[str, list[Any]] = {
        k: [] for k in ("patient", "view", "ref", "score", "stratum", "weight")
    }
    for line, row in enumerate(rows, start=2):
        patient, view, ref = (
            (row[k] or "").strip() for k in ("patient_pseudo", "view", "reference")
        )
        if not patient or patient in patients:
            raise ValueError(f"paciente vazio ou repetido na linha {line}")
        patients.add(patient)
        if view not in VIEWS or ref not in {"0", "1", "NA"}:
            raise ValueError(f"incidência ou referência inválida na linha {line}")
        raw = (row["score"] or "").strip()
        score = float(raw) if raw else math.nan
        if raw and not math.isfinite(score):
            raise ValueError(f"escore não finito na linha {line}")
        probability = float(row["sampling_probability"] or "nan") if weighted else 1.0
        if not 0 < probability <= 1:
            raise ValueError(f"probabilidade de sorteio fora de (0, 1] na linha {line}")
        out["patient"].append(patient)
        out["view"].append(view)
        out["ref"].append(-1 if ref == "NA" else int(ref))
        out["score"].append(score)
        out["stratum"].append((row.get("stratum") or "").strip())
        out["weight"].append(1.0 / probability)
    return {key: np.asarray(value) for key, value in out.items()}


class _Center:
    """Estatísticas de um centro com um único plano de reamostragem por análise."""

    def __init__(self, seed: int, iterations: int, level: float) -> None:
        self.seed, self.iterations, self.level = seed, iterations, level
        self.metrics: dict[str, dict[str, Any]] = {}

    def add(self, names: dict[str, int], y: Any, s: Any, data: dict[str, Any], stat: Any) -> None:
        """``names`` mapeia métrica -> peso do centro; ``stat(y, s, w)`` devolve cada uma."""
        weight = data["weight"]
        # Estrato do bootstrap = estrato de sorteio x classe: preserva os dois tamanhos.
        _, stratum = np.unique(data["stratum"], return_inverse=True)
        resampler = metrics.ClusterBootstrap(
            np.arange(y.size).astype(str), seed=self.seed, strata=2 * stratum + y
        )
        point = stat(y, s, weight[None, :])
        blocks = [stat(y, s, block * weight) for block in resampler.weights(self.iterations)]
        for name, center_weight in names.items():
            samples = np.concatenate([block[name] for block in blocks])
            low, high = metrics.percentile_ci(samples, self.level)
            self.metrics[name] = {
                "estimate": float(point[name][0]),
                "ci95": [low, high],
                "combination_weight": center_weight,
                "replicates": [float(x) for x in samples],
            }


def analyze_center(
    cases: Path,
    *,
    center: str,
    condition: str,
    freeze: Path,
    thresholds: Path,
    analysis_plan: Path,
    min_cell: int = 5,
) -> dict[str, Any]:
    frozen = _check_freeze(freeze, thresholds_path=thresholds, analysis_plan_path=analysis_plan)
    digest = code_digest()
    if digest.encode() not in analysis_plan.read_bytes():
        raise ValueError(
            f"o plano de análise congelado não cita este código ({digest}); "
            "o código mudou depois do congelamento ou não foi registrado"
        )
    threshold = float(json.loads(thresholds.read_text(encoding="utf-8"))[condition])
    if condition not in frozen["artifacts"]["cohort_commitment"]["eligible_conditions"]:
        raise ValueError(f"condição fora do congelamento: {condition}")

    data = _read_cases(cases)
    protocol = load_protocol()
    ref, score = data["ref"], data["score"]
    has_output = np.isfinite(score)
    analyzed = (ref >= 0) & has_output
    # Semente por centro: com a mesma semente, centros de tamanho igual sorteariam as mesmas
    # posições e as réplicas deixariam de ser independentes.
    offset = int(hashlib.sha256(center.encode()).hexdigest()[:8], 16)
    run = _Center(protocol.random_seed + offset, protocol.bootstrap_iterations, protocol.ci_level)

    def subset(mask: Any) -> dict[str, Any]:
        return {key: value[mask] for key, value in data.items()}

    def auroc_of(name: str) -> Any:
        return lambda y, s, w: {name: metrics.weighted_auroc(y, s, w)}

    def pairs(y: Any) -> int:
        return int((y == 1).sum() * (y == 0).sum())

    y, s = ref[analyzed], score[analyzed]
    if pairs(y) == 0:
        raise ValueError("o centro precisa de positivos e negativos com referência e com saída")
    run.add({"auroc": pairs(y)}, y, s, subset(analyzed), auroc_of("auroc"))
    run.add(
        {"sensitivity": int((y == 1).sum()), "specificity": int((y == 0).sum())},
        y,
        s,
        subset(analyzed),
        lambda y, s, w: metrics.weighted_rates_at(y, s, threshold, w),
    )

    # Sensibilidade: sem saída = pior escore da classe; indeterminado = todos + / todos -.
    # Publicadas sempre, mesmo sem casos, para os centros continuarem combináveis.
    known = ref >= 0
    worst = np.where(has_output, score, np.where(ref == 1, -np.inf, np.inf))
    run.add(
        {"auroc_missing_as_worst": pairs(ref[known])},
        ref[known],
        worst[known],
        subset(known),
        auroc_of("auroc_missing_as_worst"),
    )
    for label, value in (("positive", 1), ("negative", 0)):
        name = f"auroc_indeterminate_as_{label}"
        filled = np.where(ref < 0, value, ref)[has_output]
        run.add(
            {name: pairs(filled)}, filled, score[has_output], subset(has_output), auroc_of(name)
        )

    # PA e AP somam um total publicado: suprimir uma obriga a suprimir a outra, e também as
    # métricas por incidência, de onde a contagem seria deduzida. Conta quem tem referência,
    # com ou sem saída, para as métricas do subgrupo não dependerem de quem falhou.
    counts = {
        view: [int(((ref == value) & (data["view"] == view)).sum()) for value in (1, 0)]
        for view in VIEWS
    }
    hide = any(0 < n < min_cell for pair in counts.values() for n in pair)
    views = {
        view: {"positive": "suprimido", "negative": "suprimido"}
        if hide
        else {"positive": positive, "negative": negative}
        for view, (positive, negative) in counts.items()
    }
    for view, (positive, negative) in counts.items():
        mask = analyzed & (data["view"] == view)
        enough = positive >= protocol.min_positive and negative >= protocol.min_negative
        if not hide and enough and pairs(ref[mask]):
            name = f"auroc_{view}"
            run.add({name: pairs(ref[mask])}, ref[mask], score[mask], subset(mask), auroc_of(name))

    calibration = None
    if s.min() >= 0 and s.max() <= 1:
        w = data["weight"][analyzed]
        calibration = {
            "ece": round(float(metrics.weighted_ece(y, s, w)[0]), 6),
            "observed_over_expected": round(float((w * y).sum() / (w * s).sum()), 6),
        }
    return {
        "format": FORMAT,
        "center": center,
        "condition": condition,
        "protocol_id": frozen["protocol_id"],
        "freeze_digest": frozen["freeze_digest"],
        "analysis_code_digest": digest,
        "threshold": threshold,
        "reference_digest": reference_digest(
            center, {p: int(r) for p, r in zip(data["patient"], ref, strict=True) if r >= 0}
        ),
        "patients": {
            "positive": int((ref == 1).sum()),
            "negative": int((ref == 0).sum()),
            "indeterminate": int((ref < 0).sum()),
            "without_output": int((~has_output).sum()),
        },
        "views": views,
        "calibration": calibration,
        "metrics": run.metrics,
    }


def combine(results: list[dict[str, Any]], *, freeze: Path, cohort: Path) -> dict[str, Any]:
    frozen = _check_freeze(freeze, cohort_commitment_path=cohort)
    commitment = json.loads(cohort.read_text(encoding="utf-8"))
    if any(result.get("format") != FORMAT for result in results):
        raise ValueError(f"todo arquivo de centro deve ter o formato {FORMAT}")
    for key in COMMON:
        if len({result[key] for result in results}) != 1:
            raise ValueError(f"centros divergem em {key}")
    first = results[0]
    if first["freeze_digest"] != frozen["freeze_digest"]:
        raise ValueError("resultado de centro obtido sob outro congelamento")
    if first["analysis_code_digest"] != code_digest():
        raise ValueError("o código que combina difere do que analisou os centros")
    centers = sorted(result["center"] for result in results)
    if len(set(centers)) != len(centers):
        raise ValueError("centro repetido")

    # Nenhum centro nem paciente some entre o congelamento e o resultado.
    row = commitment["test_conditions"][first["condition"]]
    if sorted(result["reference_digest"] for result in results) != row["center_digests"]:
        raise ValueError(
            "centros, pacientes ou referência diferem da coorte congelada "
            f"({len(centers)} centro(s) informado(s), {len(row['center_digests'])} na coorte)"
        )
    totals = {
        side: sum(result["patients"][side] for result in results)
        for side in ("positive", "negative")
    }
    if totals != {side: row[f"{side}_patients"] for side in totals}:
        raise ValueError(f"contagens divergem da coorte congelada: {totals}")

    protocol = load_protocol()
    combined = {}
    for name in first["metrics"]:
        parts = [result["metrics"].get(name) for result in results]
        if any(part is None for part in parts):
            continue  # subgrupo sem o mínimo em algum centro: fica só o resultado do centro
        weight = np.asarray([part["combination_weight"] for part in parts], dtype=float)
        weight /= weight.sum()
        samples = weight @ np.asarray([part["replicates"] for part in parts], dtype=float)
        low, high = metrics.percentile_ci(samples, protocol.ci_level)
        combined[name] = {
            "estimate": float(weight @ [part["estimate"] for part in parts]),
            "ci95": [low, high],
        }

    def passes(name: str) -> bool:
        value = combined[name]
        return bool(
            value["estimate"] >= protocol.auroc_min
            and value["ci95"][0] >= protocol.auroc_ci_low_min
        )

    def shown(value: dict[str, Any]) -> dict[str, Any]:
        """Arredonda só para apresentar; ``passes`` decide com a precisão inteira."""
        return {
            "estimate": round(value["estimate"], 4),
            "ci95": [round(limit, 4) for limit in value["ci95"]],
        }

    checks = [name for name in combined if name.startswith(("auroc_missing", "auroc_indet"))]
    return {
        "format": COMBINED,
        **{key: first[key] for key in COMMON},
        "centers": centers,
        "patients": totals,
        "primary_endpoint": "auroc",
        "criterion": {
            "auroc_min": protocol.auroc_min,
            "auroc_ci_low_min": protocol.auroc_ci_low_min,
        },
        "meets_primary_criterion": passes("auroc"),
        # Não muda o veredito; falso obriga a explicar no relatório.
        "holds_in_sensitivity_analyses": {name: passes(name) for name in checks},
        "combined": {name: shown(value) for name, value in combined.items()},
        "by_center": {
            result["center"]: {
                "patients": result["patients"],
                "views": result["views"],
                "calibration": result["calibration"],
                "metrics": {name: shown(value) for name, value in result["metrics"].items()},
            }
            for result in results
        },
        "caveats": [
            "Acurácia de algoritmo isolado, retrospectiva; não é validação clínica.",
            "Sensibilidade e especificidade são secundárias: aprovar no primário não confirma "
            "o limiar.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("digest", help="hash do código, a registrar no plano de análise")
    one = commands.add_parser("center", help="análise dentro do hospital; grava só agregados")
    one.add_argument("--cases", type=Path, required=True)
    one.add_argument("--center", required=True)
    one.add_argument("--condition", required=True)
    one.add_argument("--freeze", type=Path, required=True)
    one.add_argument("--thresholds", type=Path, required=True)
    one.add_argument("--analysis-plan", type=Path, required=True)
    one.add_argument("--min-cell", type=int, default=5, help="suprime PA/AP abaixo disso")
    many = commands.add_parser("combine", help="combina os agregados dos centros")
    many.add_argument("--results", type=Path, nargs="+", required=True)
    many.add_argument("--freeze", type=Path, required=True)
    many.add_argument("--cohort-commitment", type=Path, required=True)
    for command in (one, many):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "digest":
        print(code_digest())
        return 0
    try:
        if args.output.exists():
            raise ValueError(f"{args.output} já existe; o teste reservado é analisado uma vez")
        if args.command == "center":
            result = analyze_center(
                args.cases,
                center=args.center,
                condition=args.condition,
                freeze=args.freeze,
                thresholds=args.thresholds,
                analysis_plan=args.analysis_plan,
                min_cell=args.min_cell,
            )
        else:
            loaded = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
            result = combine(loaded, freeze=args.freeze, cohort=args.cohort_commitment)
    except (OSError, ValueError, KeyError, RadiologyAIError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(f"gravado: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
