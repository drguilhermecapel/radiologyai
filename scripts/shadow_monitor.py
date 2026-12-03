#!/usr/bin/env python3
"""Compara janelas do CSV G4 e grava indicadores agregados de vigilância de pesquisa."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from scipy.stats import ks_2samp

GROUP_FIELDS = ("exam_type", "model_id", "manifest_sha256", "condition_id", "label")
REQUIRED = {
    "analysis_id",
    "finding_idx",
    "decision",
    "raw_score",
    "score_kind",
    "abstention_reason",
    *GROUP_FIELDS,
}


@dataclass
class Window:
    n: int = 0
    scores: dict[str, list[float]] = field(default_factory=dict)
    abstentions: Counter[str] = field(default_factory=Counter)


def load(path: Path) -> tuple[str, set[str], int, dict[tuple[str, ...], Window]]:
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    if not REQUIRED.issubset(reader.fieldnames or ()):
        raise ValueError("CSV precisa vir da exportação do piloto silencioso")
    analyses: set[str] = set()
    with_findings: set[str] = set()
    dedup: set[tuple[str, str]] = set()
    groups: dict[tuple[str, ...], Window] = {}
    for row in reader:
        if any(row[key] is None for key in REQUIRED) or not row["analysis_id"]:
            raise ValueError("linha incompleta no CSV")
        analysis_id = row["analysis_id"]
        analyses.add(analysis_id)
        if not row["finding_idx"]:
            continue
        with_findings.add(analysis_id)
        identity = (analysis_id, row["finding_idx"])
        if identity in dedup:
            raise ValueError("achado duplicado no CSV")
        dedup.add(identity)
        key = tuple(row[name] for name in GROUP_FIELDS)
        if not all(key):
            raise ValueError("achado sem identificação de modelo ou condição")
        group = groups.setdefault(key, Window())
        group.n += 1
        if row["decision"] == "abstained":
            group.abstentions[row["abstention_reason"] or "unspecified"] += 1
        if row["raw_score"]:
            score = float(row["raw_score"])
            if not math.isfinite(score) or not row["score_kind"]:
                raise ValueError("escore inválido no CSV")
            group.scores.setdefault(row["score_kind"], []).append(score)
    if not analyses:
        raise ValueError("janela sem análises")
    return hashlib.sha256(content).hexdigest(), analyses, len(analyses - with_findings), groups


def compare(
    reference: Path, observed: Path, *, minimum: int, ks_limit: float, abstention_limit: float
) -> dict:
    if minimum < 2 or not 0 <= ks_limit <= 1 or not 0 <= abstention_limit <= 1:
        raise ValueError("mínimo deve ser >= 2 e limiares devem estar entre 0 e 1")
    reference_digest, earlier_ids, earlier_empty, earlier = load(reference)
    observed_digest, later_ids, later_empty, later = load(observed)
    if earlier_ids & later_ids:
        raise ValueError("as janelas compartilham análises")
    rows = []
    for key in sorted(earlier.keys() | later.keys()):
        a, b = earlier.get(key, Window()), later.get(key, Window())
        issues = []
        ks = {}
        delta = None
        if min(a.n, b.n) >= minimum:
            delta = sum(b.abstentions.values()) / b.n - sum(a.abstentions.values()) / a.n
            if delta > abstention_limit:
                issues.append("abstention_increase")
        else:
            issues.append("insufficient_cohort")
        for scale in sorted(a.scores.keys() | b.scores.keys()):
            x, y = a.scores.get(scale, []), b.scores.get(scale, [])
            if min(len(x), len(y)) < minimum:
                issues.append(f"insufficient_scores:{scale}")
                continue
            statistic = float(ks_2samp(x, y).statistic)
            ks[scale] = statistic
            if statistic > ks_limit:
                issues.append(f"score_shift:{scale}")
        rows.append(
            {
                "group": dict(zip(GROUP_FIELDS, key, strict=True)),
                "reference_count": a.n,
                "observed_count": b.n,
                "reference_abstentions": dict(a.abstentions),
                "observed_abstentions": dict(b.abstentions),
                "abstention_rate_delta": delta,
                "ks_by_score_kind": ks,
                "signals": issues,
            }
        )
    return {
        "format": "radiologyai.shadow-monitor/v1",
        "reference_digest": reference_digest,
        "observed_digest": observed_digest,
        "reference_count": len(earlier_ids),
        "observed_count": len(later_ids),
        "reference_without_findings": earlier_empty,
        "observed_without_findings": later_empty,
        "thresholds": {"minimum": minimum, "ks": ks_limit, "abstention_delta": abstention_limit},
        "groups": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("observed", type=Path)
    parser.add_argument("--minimum", type=int, required=True)
    parser.add_argument("--ks-limit", type=float, required=True)
    parser.add_argument("--abstention-limit", type=float, required=True)
    args = parser.parse_args()
    try:
        result = compare(
            args.reference,
            args.observed,
            minimum=args.minimum,
            ks_limit=args.ks_limit,
            abstention_limit=args.abstention_limit,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
