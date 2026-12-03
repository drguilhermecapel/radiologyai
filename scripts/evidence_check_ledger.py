#!/usr/bin/env python3
"""Reconstitui o ledger a partir do plano e dos envelopes sem repetir inferência."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml
from pydantic import ValidationError

from radiologyai.catalog import load_protocol
from radiologyai.errors import EvidenceError
from radiologyai.evidence.levels import check_against_plan, load_conditions
from radiologyai.evidence.measure import MeasuredEvidence, rejudge
from radiologyai.evidence.plan import (
    LEDGER_PATH,
    PLAN_PATH,
    Ledger,
    LedgerEntry,
    ledger_entry,
    load_plan,
    write_ledger,
)
from radiologyai.evidence.provenance import REPO_ROOT
from radiologyai.evidence.store import EVIDENCE_ROOT, measured_path


def build_ledger() -> Ledger:
    plan = load_plan()
    protocol = load_protocol()
    if plan.protocol_id != protocol.protocol_id:
        raise EvidenceError("o protocolo do plano diverge do protocolo vigente")
    jobs = {job.id: job for job in plan.jobs}
    conditions = {condition.id for condition in load_conditions()}
    entries: dict[str, LedgerEntry] = {}
    evidence_ids: set[str] = set()

    for path in sorted(PLAN_PATH.parent.rglob("*.json")):
        envelope = MeasuredEvidence.model_validate_json(path.read_text(encoding="utf-8"))
        record = envelope.record
        if record.provenance is None or record.provenance.protocol_id != plan.protocol_id:
            raise EvidenceError(f"{path}: proveniência incompatível com o protocolo")
        mismatches = rejudge(envelope, protocol)
        if mismatches:
            raise EvidenceError(f"{path}: " + "; ".join(mismatches))
        check_against_plan(envelope, plan)
        job_id: str = envelope.inputs["plan_job"]
        if job_id in entries or record.id in evidence_ids:
            raise EvidenceError(f"{path}: medição duplicada ({job_id})")
        awaiting = record.condition_id not in conditions
        assert record.dataset is not None
        if path != measured_path(
            EVIDENCE_ROOT, record.dataset, record.model_id, record.label, awaiting=awaiting
        ):
            raise EvidenceError(f"{path}: caminho incompatível com a identidade do registro")
        entries[job_id] = ledger_entry(
            jobs[job_id],
            envelope,
            record_path=path.relative_to(EVIDENCE_ROOT).as_posix(),
            awaiting=awaiting,
        )
        evidence_ids.add(record.id)

    return Ledger(
        protocol_id=plan.protocol_id,
        plan=PLAN_PATH.relative_to(REPO_ROOT).as_posix(),
        entries=tuple(
            entries[job.id] if job.id in entries else ledger_entry(job) for job in plan.jobs
        ),
    )


def check_ledger(ledger: Ledger) -> None:
    saved = Ledger.model_validate(yaml.safe_load(LEDGER_PATH.read_text(encoding="utf-8")))
    if (saved.plan, saved.protocol_id) != (ledger.plan, ledger.protocol_id):
        raise EvidenceError("cabeçalho do ledger diverge do plano")
    by_id = {entry.job: entry for entry in saved.entries}
    if len(by_id) != len(saved.entries):
        raise EvidenceError("ledger contém identificadores duplicados")
    expected_ids = {entry.job for entry in ledger.entries}
    if set(by_id) != expected_ids:
        raise EvidenceError(
            f"identificadores ausentes no ledger: {sorted(expected_ids - by_id.keys())}; "
            f"extras: {sorted(by_id.keys() - expected_ids)}"
        )
    for entry in ledger.entries:
        if entry != by_id[entry.job]:
            raise EvidenceError(f"ledger diverge do plano ou do registro: {entry.job}")


def summary(ledger: Ledger) -> str:
    counts = Counter(e.outcome for e in ledger.entries)
    measured = counts["aprovado"] + counts["reprovado"] + counts["nao_elegivel"]
    return (
        f"{len(ledger.entries)} itens no plano, {measured} registros medidos, "
        f"{counts['excluido']} exclusões e {counts['pendente']} pendências"
    )


def check_summaries(expected: str, documents: tuple[Path, ...]) -> None:
    for path in documents:
        if expected not in path.read_text(encoding="utf-8"):
            raise EvidenceError(f"{path.name}: resumo deve conter «{expected}»")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regrava somente o ledger")
    options = parser.parse_args()
    try:
        ledger = build_ledger()
        if options.write:
            write_ledger(ledger)
        else:
            check_ledger(ledger)
            check_summaries(
                summary(ledger),
                tuple(REPO_ROOT / name for name in ("README.md", "ROADMAP.md", "HONEST_STATUS.md")),
            )
    except (EvidenceError, OSError, ValidationError, yaml.YAMLError) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
    print(summary(ledger))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
