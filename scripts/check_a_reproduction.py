#!/usr/bin/env python3
"""Compara a repetição G1 com os registros A históricos, sem sobrescrevê-los."""

from __future__ import annotations

import argparse
from pathlib import Path

from radiologyai.evidence.measure import MeasuredEvidence
from radiologyai.evidence.store import EVIDENCE_ROOT, dump_json, load_evidence

# Base de G1 (11bf1aa). As próximas medições podem mudar a base dos níveis atuais.
HISTORICAL_RECORDS = (
    "measured:nih-cxr14:xrv-densenet121-res224-pc:cardiomegaly:discrimination",
    "measured:openi:xrv-densenet121-res224-nih:cardiomegaly:discrimination",
    "measured:openi:xrv-densenet121-res224-pc:cardiomegaly:discrimination",
    "measured:nih-cxr14-google:xrv-densenet121-res224-chex:lung_opacity:discrimination",
    "measured:nih-cxr14-google:xrv-densenet121-res224-mimic_ch:lung_opacity:discrimination",
    "measured:nih-cxr14-google:xrv-densenet121-res224-mimic_nb:lung_opacity:discrimination",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduced", type=Path, help="raiz da saída de evidence_run.py --out")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=("nih-cxr14", "nih-cxr14-google", "openi"),
        help="chave de coorte histórica (repetível)",
    )
    args = parser.parse_args()
    by_id = {item.record.id: item for item in load_evidence(EVIDENCE_ROOT)}
    missing = set(HISTORICAL_RECORDS).difference(by_id)
    if missing:
        parser.error(f"registros históricos ausentes: {sorted(missing)}")
    expected = [
        by_id[rid]
        for rid in HISTORICAL_RECORDS
        if not args.dataset or by_id[rid].record.dataset in args.dataset
    ]
    if not expected:
        parser.error("nenhum registro A histórico nas coortes solicitadas")

    outcome = []
    ok = True
    for item in expected:
        relative = item.path.relative_to(EVIDENCE_ROOT)
        found = args.reproduced / relative
        key = {"record": item.record.id, "path": relative.as_posix()}
        if not found.is_file():
            outcome.append({**key, "status": "pendente"})
            ok = False
            continue
        prior = item.record
        repeated = MeasuredEvidence.model_validate_json(found.read_text(encoding="utf-8"))
        current = repeated.record
        assert prior.provenance is not None
        assert current.provenance is not None
        historical_predictions = (
            item.envelope.inputs.get("predictions_sha256") if item.envelope else None
        )
        reproduced_predictions = repeated.inputs.get("predictions_sha256")
        flags = {
            "record_id_match": current.id == prior.id,
            "dataset_hash_match": current.provenance.dataset_sha256
            == prior.provenance.dataset_sha256,
            "weights_hash_match": current.provenance.weights_sha256
            == prior.provenance.weights_sha256,
            "predictions_hash_match": historical_predictions is not None
            and historical_predictions == reproduced_predictions,
            "metrics_and_intervals_match": current.metrics == prior.metrics,
            "counts_match": (current.n_total, current.n_positive)
            == (prior.n_total, prior.n_positive),
            "verdict_match": current.passes_protocol == prior.passes_protocol,
        }
        status = "confere" if all(flags.values()) else "divergencia"
        outcome.append(
            {
                **key,
                "status": status,
                **flags,
                "historical_provenance": prior.provenance.model_dump(mode="json"),
                "reproduced_provenance": current.provenance.model_dump(mode="json"),
                "historical_predictions_sha256": historical_predictions,
                "reproduced_predictions_sha256": reproduced_predictions,
                "historical_metrics": prior.model_dump(mode="json")["metrics"],
                "reproduced_metrics": current.model_dump(mode="json")["metrics"],
            }
        )
        ok = ok and status == "confere"
    print(dump_json(outcome), end="")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
