#!/usr/bin/env python3
"""Publica a cobertura por modalidade a partir do catálogo e do plano G1."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict

from radiologyai.analysis.manifest import load_manifest
from radiologyai.catalog import Catalog
from radiologyai.catalog.schema import LevelsFile
from radiologyai.evidence.leakage import assess_leakage, catalog_limit
from radiologyai.evidence.levels import CATALOG_DIR, MANIFESTS_DIR, load_conditions
from radiologyai.evidence.plan import load_plan
from radiologyai.evidence.provenance import REPO_ROOT

OUTPUT = REPO_ROOT / "docs" / "evaluation" / "cobertura-g1.md"
MODALITIES = {
    "cxr": "RX",
    "msk_xr": "RX",
    "ct": "TC",
    "mr": "RM",
    "mg": "Mamografia",
    "us": "Ultrassom",
    "echo": "Ecocardiografia",
}


def render() -> str:
    conditions = load_conditions()
    plan = load_plan()
    levels = LevelsFile.model_validate_json((CATALOG_DIR / "levels.json").read_text())
    catalog = Catalog(conditions, levels)
    condition_ids = {condition.id for condition in conditions}
    triples = {entry.condition_id for entry in levels.entries if entry.distributed}
    best = {
        cid: min(e.level.value for e in levels.entries if e.condition_id == cid and e.distributed)
        for cid in triples
    }
    refuted = {entry.condition_id for entry in levels.entries if entry.refuted_by_measurement}
    labels: dict[str, set[tuple[str, str]]] = defaultdict(set)
    model_links: dict[str, str] = {}
    planned_models: set[str] = set()
    unlabeled_models: set[str] = set()  # disponíveis sem rótulo de achado (só segmentação)
    for path in sorted(MANIFESTS_DIR.glob("*.yaml")):
        manifest, _ = load_manifest(path)
        license_label = manifest.license.weights.replace("|", r"\|")
        path_link = path.relative_to(REPO_ROOT).as_posix()
        model_links[manifest.id] = f"[`{manifest.id}`](../../{path_link}) · {license_label}"
        if manifest.status == "planned":
            planned_models.add(manifest.id)
        if manifest.status != "available":
            continue
        if not manifest.labels:
            unlabeled_models.add(manifest.id)
        for label in manifest.labels:
            if label.condition_id is not None:
                labels[label.condition_id].add((manifest.id, label.key))
    lines = [
        "# Cobertura de evidência por modalidade",
        "",
        "O nível da condição é o maior entre os pares com modelo distribuído. Cada linha de",
        "modelo mostra a chave de saída e aponta para o manifesto dos pesos e da licença. A",
        "refutação é contada uma vez por condição, inclusive quando outro modelo é favorável.",
        "Saídas em D têm visibilidade de pesquisa.",
        "",
        "| Modalidade | Catalogadas | Saída registrada | Modelos distribuídos¹ | "
        "A | B | C | D | Refutadas |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for modality in dict.fromkeys(MODALITIES.values()):
        ids = {c.id for c in conditions if MODALITIES[c.group] == modality}
        counts = Counter(best[cid] for cid in ids & triples)
        level_counts = " | ".join(str(counts[level]) for level in "ABCD")
        lines.append(
            f"| {modality} | {len(ids)} | {len(ids & labels.keys())} | {len(ids & triples)} "
            f"| {level_counts} "
            f"| {len(ids & refuted)} |"
        )
    counts = Counter(best.values())
    level_counts = " | ".join(str(counts[level]) for level in "ABCD")
    lines.extend(
        [
            f"| **Total** | **{len(conditions)}** | **{len(condition_ids & labels.keys())}** "
            f"| **{len(triples)}** | {level_counts} "
            f"| {len(refuted & condition_ids)} |",
            "",
            "¹ Número de condições com ao menos um modelo distribuído no catálogo.",
            "",
            "## Lotes declarados",
            "",
            "Prioridade pelo número de condições distintas abaixo de B que o lote pode medir com",
            "referência declarada, modelo distribuído e sem sobreposição de treino ou seleção",
            "na tabela de linhagem. Em empate, prioriza-se a modalidade com mais lacunas.",
            "A coluna descreve alcance potencial. O resultado depende",
            "das predições, da referência e do protocolo.",
            "",
            "| Dataset | Condições distintas abaixo de B | Pares pendentes com essa cobertura "
            "| Total pendente |",
            "|---|---:|---:|---:|",
        ]
    )
    by_condition: dict[str, set[str]] = defaultdict(set)
    batches: dict[str, list[str]] = defaultdict(list)
    pending: Counter[str] = Counter()
    distributed = {(e.condition_id, e.model_id, e.label) for e in levels.entries if e.distributed}
    for job in plan.jobs:
        if not job.dataset_id or job.status == "excluded":
            continue
        if job.status == "pending":
            pending[job.dataset_id] += 1
        cid = job.condition_id
        if (
            cid is None
            or (cid, job.model_id, job.label) not in distributed
            or not job.reference_standard
            or job.reference_derived_input
            or catalog_limit(job.dataset_id) is not None
            or assess_leakage(job.dataset_id, job.training_data, job.selection_data)[0] != "none"
        ):
            continue
        marker = " (pendente)" if job.status == "pending" else ""
        by_condition[cid].add(f"`{job.dataset_id}` · `{job.reference_standard}`{marker}")
        if job.status == "pending" and best.get(cid) not in {"A", "B"}:
            batches[job.dataset_id].append(cid)
    group = {condition.id: MODALITIES[condition.group] for condition in conditions}
    gaps = Counter(group[cid] for cid in condition_ids if best.get(cid) not in {"A", "B"})

    def priority(key: str) -> tuple[int, int, str]:
        return (
            -len(set(batches[key])),
            -max((gaps[group[cid]] for cid in batches[key]), default=0),
            key,
        )

    for batch in sorted(pending, key=priority):
        lines.append(
            f"| `{batch}` | {len(set(batches[batch]))} | {len(batches[batch])} | {pending[batch]} |"
        )

    lines.extend(
        [
            "",
            "## Condições e saídas do modelo",
            "",
            "As saídas registradas no produto aparecem mesmo quando a evidência segue como",
            "contexto. O catálogo serve esses achados em D até haver base para promoção.",
            "Saídas planejadas aparecem como candidatas para a próxima onda.",
            "",
            "| Condição | Modelo → saída (nível e licença declarada dos pesos) "
            "| Coorte e padrão de referência sem sobreposição declarada |",
            "|---|---|---|",
        ]
    )
    for condition in conditions:
        outputs = []
        for mid, label in sorted(labels[condition.id]):
            level = catalog.level(condition.id, mid, label).value
            outputs.append(f"{model_links[mid]} → `{label}` ({level})")
        for entry in levels.entries:
            if entry.condition_id != condition.id:
                continue
            if entry.model_id in planned_models:
                outputs.append(f"Planejado · {model_links[entry.model_id]} → `{entry.label}`")
            elif entry.distributed and entry.model_id in unlabeled_models:
                # modelo disponível sem rótulo de achado no manifesto (só segmentação/medida)
                outputs.append(
                    f"{model_links[entry.model_id]} → `{entry.label}` ({entry.level.value}; "
                    "só segmentação, sem achado)"
                )
        refs = "<br>".join(sorted(by_condition[condition.id])) or "A mapear"
        outputs_cell = "<br>".join(outputs) or "Saída a mapear"
        lines.append(f"| `{condition.id}` | {outputs_cell} | {refs} |")
    lines.extend(
        [
            "",
            "O [inventário de licenças](../../MODEL_LICENSES.md) registra as restrições de uso.",
            "Cada nova coorte requer compatibilidade do endpoint e referência, revisão dos termos,",
            "checagem de linhagem e pré-especificação no plano antes da inferência.",
            "As [coortes candidatas](lotes-externos-g1.md) detalham as pendências.",
            "A decisão de opacidade pulmonar segue suspensa conforme a",
            "[política de evidência](../../evidence/decision_holds.yaml).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    expected = render()
    if options.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != expected:
            print(
                f"{OUTPUT.name}: regenere com python scripts/evidence_coverage.py", file=sys.stderr
            )
            return 1
    else:
        OUTPUT.write_text(expected, encoding="utf-8")
    print(f"Cobertura atualizada: {OUTPUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
