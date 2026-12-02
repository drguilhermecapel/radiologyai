#!/usr/bin/env python3
"""Publica a cobertura por modalidade a partir do catálogo e do plano G1."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict

import yaml

from radiologyai.catalog.schema import LevelsFile
from radiologyai.evidence.leakage import assess_leakage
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
    condition_ids = {condition.id for condition in conditions}
    triples = {entry.condition_id for entry in levels.entries if entry.distributed}
    best = {
        cid: min(e.level.value for e in levels.entries if e.condition_id == cid and e.distributed)
        for cid in triples
    }
    refuted = {entry.condition_id for entry in levels.entries if entry.refuted_by_measurement}
    lines = [
        "# Cobertura de evidência por modalidade",
        "",
        "O nível da condição é o maior entre os pares com modelo distribuído. Cada linha de",
        "modelo mostra a chave de saída e aponta para o manifesto dos pesos e da licença. A",
        "refutação é contada uma vez por condição, inclusive quando outro modelo é favorável.",
        "Saídas em D têm visibilidade de pesquisa.",
        "",
        "| Modalidade | Catalogadas | Modelos distribuídos¹ | A | B | C | D | Refutadas |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for modality in dict.fromkeys(MODALITIES.values()):
        ids = {c.id for c in conditions if MODALITIES[c.group] == modality}
        counts = Counter(best[cid] for cid in ids & triples)
        level_counts = " | ".join(str(counts[level]) for level in "ABCD")
        lines.append(
            f"| {modality} | {len(ids)} | {len(ids & triples)} | {level_counts} "
            f"| {len(ids & refuted)} |"
        )
    counts = Counter(best.values())
    level_counts = " | ".join(str(counts[level]) for level in "ABCD")
    lines.extend(
        [
            f"| **Total** | **{len(conditions)}** | **{len(triples)}** | {level_counts} "
            f"| {len(refuted & condition_ids)} |",
            "",
            "¹ Número de condições com ao menos um modelo distribuído no catálogo.",
            "",
            "## Lotes declarados",
            "",
            "Prioridade pelo número de condições distintas abaixo de B que o lote pode medir com",
            "referência declarada, modelo distribuído e sem sobreposição de treino ou seleção",
            "na tabela de linhagem. A coluna descreve alcance potencial. O resultado depende",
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
            or assess_leakage(job.dataset_id, job.training_data, job.selection_data)[0] != "none"
        ):
            continue
        marker = " (pendente)" if job.status == "pending" else ""
        by_condition[cid].add(f"`{job.dataset_id}` · `{job.reference_standard}`{marker}")
        if job.status == "pending" and best.get(cid) not in {"A", "B"}:
            batches[job.dataset_id].append(cid)
    for batch in sorted(pending, key=lambda key: (-len(set(batches[key])), key)):
        lines.append(
            f"| `{batch}` | {len(set(batches[batch]))} | {len(batches[batch])} | {pending[batch]} |"
        )

    lines.extend(
        [
            "",
            "## Condições e saídas do modelo",
            "",
            "| Condição | Modelo → saída (nível e licença declarada dos pesos) "
            "| Coorte e padrão de referência sem sobreposição declarada |",
            "|---|---|---|",
        ]
    )
    model_links: dict[str, str] = {}
    for condition in conditions:
        entries = [e for e in levels.entries if e.condition_id == condition.id and e.distributed]
        outputs = []
        for entry in entries:
            mid = entry.model_id
            if mid not in model_links:
                path = MANIFESTS_DIR / f"{mid}.yaml"
                license_label = yaml.safe_load(path.read_text())["license"]["weights"].replace(
                    "|", r"\|"
                )
                path_link = path.relative_to(REPO_ROOT).as_posix()
                model_links[mid] = f"[`{mid}`](../../{path_link}) · {license_label}"
            outputs.append(f"{model_links[mid]} → `{entry.label}` ({entry.level.value})")
        refs = "<br>".join(sorted(by_condition[condition.id])) or "A mapear"
        outputs_cell = "<br>".join(outputs) or "Sem modelo distribuído"
        lines.append(f"| `{condition.id}` | {outputs_cell} | {refs} |")
    lines.extend(
        [
            "",
            "O [inventário de licenças](../../MODEL_LICENSES.md) registra as restrições de uso.",
            "Cada nova coorte requer compatibilidade do endpoint e referência, revisão dos termos,",
            "checagem de linhagem e pré-especificação no plano antes da inferência. A decisão de",
            "opacidade pulmonar segue suspensa conforme a",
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
