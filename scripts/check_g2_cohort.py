#!/usr/bin/env python3
"""Verifica isolamento do teste externo G2 e emite um compromisso agregado da coorte."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import yaml

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "clinical" / "protocolo-g2.yaml"
REQUIRED = {"center", "patient_pseudo", "exam_pseudo", "split", "condition", "target"}
SPLITS = ("train", "calibration", "test")


def load_protocol(path: Path = PROTOCOL) -> dict:
    """Desfecho primário e mínimos de G2 em vigor (``docs/clinical/protocolo-g2.yaml``)."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def reference_digest(center: str, reference: dict[str, int]) -> str:
    """Hash do centro com ``pseudônimo -> referência (0/1)``; não expõe o nome nem as contagens."""
    rows = [f"{patient}\t{value}\n" for patient, value in sorted(reference.items())]
    return hashlib.sha256("".join([f"{center}\n", *rows]).encode()).hexdigest()


def check(path: Path, *, min_positive: int, min_negative: int) -> dict:
    if min_positive < 1 or min_negative < 1:
        raise ValueError("mínimos de positivos e negativos devem ser inteiros positivos")
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    if not REQUIRED.issubset(reader.fieldnames or ()):
        raise ValueError("colunas obrigatórias ausentes no manifesto G2")
    patient_split = {}
    exam_split = {}
    test_patient_center = {}
    centers = {split: set() for split in SPLITS}
    outcomes: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    reference_centers: dict[str, set[str]] = defaultdict(set)
    all_conditions = set()
    visited = set()
    for count, row in enumerate(reader, start=2):
        if any(not row[key] or not row[key].strip() for key in REQUIRED):
            raise ValueError(f"campo obrigatório vazio na linha {count}")
        center, patient, exam = (
            row[key].strip() for key in ("center", "patient_pseudo", "exam_pseudo")
        )
        split, condition, target = (row[key].strip() for key in ("split", "condition", "target"))
        if split not in centers or target not in {"0", "1", "NA"}:
            raise ValueError(f"split ou desfecho inválido na linha {count}")
        if patient_split.setdefault(patient, split) != split:
            raise ValueError(f"vazamento de paciente entre partições na linha {count}")
        if exam_split.setdefault(exam, (split, patient, center)) != (split, patient, center):
            raise ValueError(
                f"exame inconsistente entre partições, pacientes ou centros na linha {count}"
            )
        if (exam, condition) in visited:
            raise ValueError(f"exame e condição duplicados na linha {count}")
        visited.add((exam, condition))
        centers[split].add(center)
        all_conditions.add(condition)
        if split == "test":
            if test_patient_center.setdefault(patient, center) != center:
                raise ValueError(f"paciente do teste em mais de um centro na linha {count}")
            if target != "NA":
                outcomes[condition][patient].add(target)
                reference_centers[condition].add(center)
    if any(not group for group in centers.values()):
        raise ValueError("treino, calibração e teste são obrigatórios")
    if len(centers["test"]) < 2 or centers["test"] & (centers["train"] | centers["calibration"]):
        raise ValueError("teste exige pelo menos dois centros externos ao treino e à calibração")
    summary = {}
    for condition in sorted(all_conditions):
        by_patient = outcomes[condition]
        positive = sum("1" in targets for targets in by_patient.values())
        negative = len(by_patient) - positive
        n_reference_centers = len(reference_centers[condition])
        summary[condition] = {
            "positive_patients": positive,
            "negative_patients": negative,
            "test_centers_with_reference": n_reference_centers,
            # Contagens iguais não distinguem dois hospitais; o hash dos pacientes, sim.
            "center_digests": sorted(
                reference_digest(
                    center,
                    {
                        patient: int("1" in targets)
                        for patient, targets in by_patient.items()
                        if test_patient_center[patient] == center
                    },
                )
                for center in reference_centers[condition]
            ),
            "eligible": (
                n_reference_centers >= 2 and positive >= min_positive and negative >= min_negative
            ),
        }
    protocol = load_protocol()
    return {
        "format": "radiologyai.g2-cohort/v1",
        "minimums": {"positive_patients": min_positive, "negative_patients": min_negative},
        "protocol_id": protocol["protocol_id"],
        "primary_endpoint": protocol["primary_endpoint"],
        # Falso em ensaio com mínimos menores: o congelamento sob este protocolo recusa.
        "meets_protocol_minimums": (
            min_positive >= protocol["min_positive"] and min_negative >= protocol["min_negative"]
        ),
        "manifest_digest": hashlib.sha256(content).hexdigest(),
        "centers_by_split": {split: len(group) for split, group in centers.items()},
        "test_conditions": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    protocol = load_protocol()
    for name in ("positive", "negative"):
        parser.add_argument(
            f"--min-{name}",
            type=int,
            default=protocol[f"min_{name}"],
            help="padrão: o do protocolo G2; menor que ele só serve para ensaio",
        )
    args = parser.parse_args()
    try:
        result = check(
            args.manifest, min_positive=args.min_positive, min_negative=args.min_negative
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERRO: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if all(row["eligible"] for row in result["test_conditions"].values()) else 3


if __name__ == "__main__":
    raise SystemExit(main())
