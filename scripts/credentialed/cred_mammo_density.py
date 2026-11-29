#!/usr/bin/env python3
"""RSNA Screening Mammography: densidade mamária com ``monai-breast-density``.

Pré-especificação (antes de qualquer predição; ver o item
``monai-breast-density@rsna-screening-mammo`` em ``evidence/measured/plan.yaml``):

* seleção: ``credlib.select_rsna_mammo`` sobre o ``train.csv`` do Kaggle (só CC,
  densidade A-D, sem implante, uma mama por paciente e uma imagem CC por mama por
  ordem sha256 com sal fixo; os primeiros 600 pacientes na ordem sha256 do id);
* desfecho binário: densa (C/D, y=1) vs não densa (A/B, y=0);
* escore: ``(sC + sD) / (sA + sB + sC + sD)`` com ``s`` = sigmoide por classe do
  bundle (mesmo escore do item do CBIS-DDSM);
* idade e incidência vêm do CSV (``meta_overrides`` do carregador do produto).

O ``mammoscreen`` NÃO é medido aqui: foi treinado neste conjunto (vazamento
``known``; item ``excluded`` no plano).

Subcomandos::

    cred_mammo_density.py select     # grava selection_density.csv (sem baixar imagem)
    cred_mammo_density.py predict    # roda o bundle nas imagens selecionadas (retomável)
    cred_mammo_density.py evidence   # grava evidence.parquet (formato da fábrica)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import credlib  # noqa: E402

MODEL_ID = "monai-breast-density"
DATASET = "rsna-screening-mammo"
CLASSES = ("A", "B", "C", "D")
DEFAULT_ROOT = credlib.DATASETS_ROOT / "rsna-screening-mammo"
DEFAULT_OUT = credlib.EVAL_PREDS / MODEL_ID / DATASET
DEFAULT_WEIGHTS = credlib.MEDAI_CACHE / "weights" / "registry"


def dense_score(scores: dict[str, float]) -> float:
    """Fração normalizada das sigmoides nas classes C e D (pré-especificado)."""
    total = sum(float(scores[c]) for c in CLASSES)
    if not total > 0.0:
        raise ValueError(f"soma das sigmoides não positiva: {scores}")
    return (float(scores["C"]) + float(scores["D"])) / total


def build_evidence(selection: Any, preds: Any) -> Any:
    """Linhas da fábrica (``y_true__density``/``y_score__density``).

    Imagem selecionada sem predição aplicável é erro: nada some em silêncio.
    """
    import pandas as pd

    by_id = preds.set_index("image_id")
    rows = []
    for r in selection.to_dict("records"):
        iid = str(r["image_id"])
        if iid not in by_id.index:
            raise ValueError(f"imagem selecionada sem predição: {iid}")
        p = by_id.loc[iid]
        if not bool(p["applicable"]):
            raise ValueError(f"imagem selecionada recusada pelo portão: {iid}")
        rows.append(
            {
                "image_id": iid,
                "patient_id": str(r["patient_id"]),
                "sex": "F",
                "age": r.get("age"),
                "view": r["view"],
                "site_id": str(r["site_id"]),
                "y_true__density": float(r["y_dense"]),
                "y_score__density": dense_score({c: float(p[f"s_{c}"]) for c in CLASSES}),
            }
        )
    return pd.DataFrame(rows)


def cmd_select(args: argparse.Namespace) -> int:
    sel = credlib.select_rsna_mammo(args.root / "train.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(args.out / "selection.csv", index=False)
    print(f"{len(sel)} pacientes selecionados -> {args.out / 'selection.csv'}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    import pandas as pd

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.registry import Registry
    from radiologyai.catalog.schema import ExamType
    from radiologyai.modalities.mg.loader import load_mammogram

    sel = pd.read_csv(args.out / "selection.csv", dtype={"image_id": str, "patient_id": str})
    registry = Registry(weights_dir=args.weights_dir)
    adapter = registry.load(MODEL_ID)
    progress = args.out / "predictions.progress.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            try:
                old = json.loads(line)
            except json.JSONDecodeError:
                continue  # linha truncada por reinício
            done[old["image_id"]] = old
    t0 = time.monotonic()
    with progress.open("a", encoding="utf-8") as fh:
        for r in sel.to_dict("records"):
            iid = str(r["image_id"])
            if iid in done:
                continue
            age = None if pd.isna(r["age"]) else float(r["age"])
            image = load_mammogram(
                args.root / r["paths"], view_position=r["view"], patient_age_years=age
            )
            side = r["laterality"]
            if image.meta.laterality not in (None, side):
                raise RuntimeError(f"{iid}: lateralidade {image.meta.laterality} != {side}")
            inputs = ModelInputs(
                images=(image,), exam_type=ExamType.MG, roles={f"{side}-{r['view']}": 0}
            )
            qa = adapter.applicability(inputs)
            rec: dict[str, Any] = {"image_id": iid, "applicable": bool(qa.applicable)}
            if qa.applicable:
                scores = adapter.predict(inputs).class_scores["density"]
                rec.update({f"s_{c}": float(scores[c]) for c in CLASSES})
            else:
                rec["qa_reasons"] = [str(x) for x in qa.reasons]
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[iid] = rec
    frame = pd.DataFrame(sorted(done.values(), key=lambda x: x["image_id"]))
    frame.to_parquet(args.out / "predictions.parquet", index=False)
    print(f"{len(frame)} predições em {time.monotonic() - t0:.0f}s")
    return 0


def cmd_evidence(args: argparse.Namespace) -> int:
    import pandas as pd

    sel = pd.read_csv(args.out / "selection.csv", dtype={"image_id": str, "patient_id": str})
    preds = pd.read_parquet(args.out / "predictions.parquet")
    ev = build_evidence(sel, preds)
    ev.to_parquet(args.out / "evidence.parquet", index=False)
    print(f"{len(ev)} linhas -> {args.out / 'evidence.parquet'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("select", "predict", "evidence"))
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    args = ap.parse_args(argv)
    return {"select": cmd_select, "predict": cmd_predict, "evidence": cmd_evidence}[args.command](
        args
    )


if __name__ == "__main__":
    raise SystemExit(main())
