#!/usr/bin/env python3
"""Inferência TorchXRayVision nos conjuntos credenciados (formato da casa).

Mesmo caminho do produto que ``scripts/predict_xr_xrv.py``: ``Registry.load`` (pesos
conferidos por sha256), ``radiologyai.analysis.imaging.load_path`` (DICOM ou JPG/PNG
com a semântica do produto) e ``xrv_input(size=224)``. Grava, por unidade de
avaliação, os logits brutos de todas as cabeças, os rótulos ``y_<chave>`` do leitor
de ``credlib`` e as covariáveis. Não calcula métrica nenhuma.

Unidade com várias imagens (estudo do teste do CheXpert e do subconjunto
radiologista do MIMIC): o logit da unidade é o **máximo** dos logits das imagens
frontais, por cabeça (regra pré-especificada; ``n_images`` fica no parquet).

Retomável: ``--shard K`` (de ``--n-shards``) vira ``parts/shard-KK.parquet``;
``--merge`` junta em ``<preds>/<modelo>/<conjunto>/predictions.parquet``.

Exemplo::

    for k in $(seq 0 9); do
      .venv/bin/python scripts/credentialed/cred_predict.py vindr-cxr-test --shard $k
    done
    .venv/bin/python scripts/credentialed/cred_predict.py vindr-cxr-test --merge
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import credlib  # noqa: E402

MODELS = (
    "xrv-densenet121-res224-pc",
    "xrv-densenet121-res224-chex",
    "xrv-densenet121-res224-mimic_nb",
    "xrv-densenet121-res224-mimic_ch",
    "xrv-densenet121-res224-all",
    "xrv-densenet121-res224-nih",
)


def _chexpert_test(root: Path) -> Any:
    return credlib.read_chexpert_test(root, root / "groundtruth.csv")


READERS: dict[str, tuple[str, Callable[[Path], Any]]] = {
    # conjunto -> (diretório em $MEDAI_CACHE/datasets, leitor de rótulos)
    "vindr-cxr-test": ("vindr-cxr", credlib.read_vindr_test),
    "mimic-cxr-jpg-test": ("mimic-cxr-jpg", credlib.read_mimic_test),
    "mimic-cxr-jpg-test-radiologist": ("mimic-cxr-jpg", credlib.read_mimic_radiologist),
    "chexpert-valid": ("chexpert/CheXpert-v1.0-small", credlib.read_chexpert_valid),
    "chexpert-test": ("chexpert-test", _chexpert_test),
    "rsna-pneumonia-train": ("rsna-pneumonia", credlib.read_rsna_pneumonia),
}


def aggregate_max(per_image: Sequence[Any]) -> Any:
    """Máximo por cabeça entre as imagens de uma unidade (vetores 1-D de logits)."""
    import numpy as np

    if not per_image:
        raise ValueError("unidade sem imagem")
    return np.max(np.stack(per_image), axis=0)


def shard_rows(table: Any, shard: int, n_shards: int) -> Any:
    """Fragmento determinístico (posição na tabela ordenada por ``image_id``)."""
    ordered = table.sort_values("image_id").reset_index(drop=True)
    return ordered.iloc[shard::n_shards]


def part_path(preds_root: Path, model_id: str, dataset: str, shard: int) -> Path:
    return preds_root / model_id / dataset / "parts" / f"shard-{shard:02d}.parquet"


def run_shard(
    dataset: str, root: Path, shard: int, n_shards: int, model_ids: list[str], preds_root: Path
) -> None:
    import numpy as np
    import pandas as pd
    import torch

    from radiologyai.analysis.adapters.xr_common import xrv_input
    from radiologyai.analysis.imaging import load_path

    sys.path.insert(0, str(HERE.parent))
    from predict_xr_xrv import load_adapters  # scripts/predict_xr_xrv.py

    pending = [m for m in model_ids if not part_path(preds_root, m, dataset, shard).is_file()]
    if not pending:
        print(f"[{dataset}#{shard}] já feito")
        return
    torch.set_num_threads(4)
    table = shard_rows(READERS[dataset][1](root), shard, n_shards)
    adapters = load_adapters(pending)
    unit_logits: dict[str, list[Any]] = {m: [] for m in pending}
    meta: list[dict[str, Any]] = []
    started = time.monotonic()
    for i, row in enumerate(table.to_dict("records")):
        per_model: dict[str, list[Any]] = {m: [] for m in pending}
        shas = []
        for rel in str(row["paths"]).split(credlib.PATH_SEP):
            path = root / rel
            image = load_path(path)
            plane = torch.from_numpy(xrv_input(image, 224)[None, None])
            shas.append(hashlib.sha256(path.read_bytes()).hexdigest())
            for mid in pending:
                per_model[mid].append(adapters[mid][0].logits(plane).numpy()[0].astype(np.float32))
        for mid in pending:
            unit_logits[mid].append(aggregate_max(per_model[mid]))
        row = {k: v for k, v in row.items() if k != "paths"}
        row["n_images"] = len(shas)
        row["image_sha256"] = credlib.PATH_SEP.join(shas)
        meta.append(row)
        if (i + 1) % 256 == 0:
            rate = (i + 1) / (time.monotonic() - started)
            print(f"[{dataset}#{shard}] {i + 1} unidades, {rate:.2f}/s", flush=True)
    base = pd.DataFrame(meta)
    for mid in pending:
        adapter, prov = adapters[mid]
        arr = np.stack(unit_logits[mid]) if unit_logits[mid] else np.zeros((0, 0))
        frame = base.copy()
        for key, idx in adapter._heads.items():
            frame[f"logit_{key}"] = arr[:, idx] if len(arr) else []
        out = part_path(preds_root, mid, dataset, shard)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(out)
        out.with_suffix(".json").write_text(
            json.dumps(
                {
                    "model_id": mid,
                    "provenance": prov.model_dump(),
                    "dataset": dataset,
                    "shard": shard,
                    "n_shards": n_shards,
                    "n": len(frame),
                    "unit_aggregation": "max dos logits das imagens da unidade",
                    "preprocessing": "radiologyai.analysis.adapters.xr_common.xrv_input(224)",
                    "command": " ".join(sys.argv),
                },
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
        print(f"[{dataset}#{shard}] {mid}: {len(frame)} unidades -> {out}")


def merge(dataset: str, n_shards: int, model_ids: list[str], preds_root: Path, root: Path) -> int:
    import pandas as pd

    status = 0
    for mid in model_ids:
        parts = [part_path(preds_root, mid, dataset, k) for k in range(n_shards)]
        missing = [p.name for p in parts if not p.is_file()]
        if missing:
            print(f"{mid}/{dataset}: faltam {missing}; nada mesclado", file=sys.stderr)
            status = 1
            continue
        frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        if frame["image_id"].duplicated().any():
            raise SystemExit(f"{mid}/{dataset}: image_id duplicado")
        out = preds_root / mid / dataset / "predictions.parquet"
        frame.to_parquet(out, index=False)
        sums = root / "SHA256SUMS.txt"
        if not sums.is_file():
            sums = root / "SHA256SUMS.local"
        out.with_suffix(".json").write_text(
            json.dumps(
                {
                    "model_id": mid,
                    "dataset": dataset,
                    "n": len(frame),
                    "n_patients": int(frame["patient_id"].nunique()),
                    "dataset_sha256sums": str(sums),
                    "dataset_sha256sums_sha256": credlib.sha256_file(sums)
                    if sums.is_file()
                    else None,
                    "score_kind": "logit",
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"{mid}/{dataset}: {len(frame)} unidades -> {out}")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=sorted(READERS))
    ap.add_argument("--root", type=Path, help="padrão: $MEDAI_CACHE/datasets/<conjunto>")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--n-shards", type=int, default=10)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--preds-root", type=Path, default=credlib.EVAL_PREDS)
    args = ap.parse_args(argv)
    root = args.root or credlib.DATASETS_ROOT / READERS[args.dataset][0]
    models = [m for m in args.models.split(",") if m]
    if args.merge:
        return merge(args.dataset, args.n_shards, models, args.preds_root, root)
    if args.shard is None or not 0 <= args.shard < args.n_shards:
        ap.error("use --shard K (0 <= K < --n-shards) ou --merge")
    run_shard(args.dataset, root, args.shard, args.n_shards, models, args.preds_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
