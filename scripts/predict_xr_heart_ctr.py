#!/usr/bin/env python3
"""Índice cardiotorácico do ``xrv-pspnet-chestxdet`` no "Heart Dataset" (Mendeley Data).

Conjunto: Jalal et al., Mendeley Data, DOI 10.17632/czmn5ypdz5.2 (CC BY 4.0), artigo de
origem DOI 10.3390/app142110020. São 114 RX de tórax PA ortostáticas (Siemens Ysio Max ou
Axiom Luminos dRF), redimensionadas pelos autores a 512 x 512 e distribuídas em NIfTI.
Três radiologistas segmentaram pulmões (rótulo 1) e coração (rótulo 2) em cada imagem
(``{i}_{1,2,3}``). Download pelo zip oficial da API do Mendeley; cada arquivo confere com
o sha256 publicado pela API (``manifest.json`` no diretório do conjunto).

Subcomandos
-----------
``qc``
    Só o PADRÃO DE REFERÊNCIA (nenhum modelo é carregado): faixas de intensidade,
    componentes de pulmão, duplicatas e se o ICT de referência é calculável. Grava
    ``qc.json``.
``predict``
    PSPNet do produto (pesos conferidos pelo registro) e o MESMO
    :func:`~radiologyai.analysis.adapters.xr_anatomy.cardiothoracic_ratio` do produto,
    aplicado às máscaras do modelo e às de referência. Grava ``ctr.parquet`` e
    ``summary.json``. Nenhuma métrica de desempenho é calculada aqui; quem mede é a
    fábrica de evidência (``measure_agreement``).

Regras PRÉ-ESPECIFICADAS (01/01/2027, antes de qualquer predição neste conjunto)
-------------------------------------------------------------------------------
* População: as 114 imagens (partições ``training`` e ``testing`` dos autores); nenhuma
  foi usada no treino do PSPNet. Unidade = imagem = paciente (o conjunto não publica id
  de paciente). Imagens com pixels idênticos formam grupo e fica só a primeira na ordem
  (partição ``training`` antes de ``testing``, id numérico crescente). O ``qc`` achou três
  pares (``training-7`` = ``training-6``, ``training-10`` = ``training-5``,
  ``training-60`` = ``training-9``): a população medida tem 111 imagens. Quase-duplicatas
  (mesmo paciente em outra imagem) não são detectáveis e deixam o IC otimista.
* Orientação: ``array[:, :, 0]`` do NIfTI já está na orientação de exibição (linha =
  primeiro eixo; pulmão direito do paciente à esquerda da imagem), conferida por
  sobreposição visual das máscaras de referência antes de qualquer predição.
* Entrada do modelo: as intensidades foram reamostradas pelos autores (máximo entre
  cerca de 20 mil e 65 mil, mínimo entre 0 e cerca de 14 mil) e não têm faixa
  representável conhecida. A faixa declarada é ``(mínimo, máximo)`` de cada imagem, o
  equivalente a uma exportação de 8 bits com janela cheia. Depois, o pré-processamento do
  produto (``xrv_normalize`` e ``crop_and_resize`` para 512).
* ICT do modelo: máscaras ``Heart``, ``Left Lung`` e ``Right Lung`` do PSPNet (sigmoide >
  0,5) e ``cardiothoracic_ratio``. Abstenção do produto = ``y_pred`` NaN (conta no
  denominador; o protocolo 2026-11-v1 não tolera abstenção).
* ICT de referência (primário): máscara de consenso por maioria de pixel (>= 2 dos 3
  leitores) de cada rótulo; o rótulo 1 é dividido nos dois maiores componentes
  8-conexos, e o de centroide de coluna menor é o pulmão direito. O mesmo
  ``cardiothoracic_ratio`` calcula o ICT. O ICT de cada leitor sai em colunas à parte
  (descritivo; teto humano).
* Desfecho: concordância (ICC(2,1) >= 0,75 do protocolo) entre ``y_pred`` e ``y_true``.
  O Dice do coração contra o consenso sai como coluna descritiva, sem barra.
* Diferença de definição conhecida antes de medir: a máscara de coração dos leitores
  sobe pelo mediastino superior, e a do ChestX-Det separa ``Heart`` e ``Mediastinum``.
  O ICT usa a maior extensão horizontal do coração, que em regra fica na base cardíaca;
  a diferença pode aparecer como viés e entra como ressalva, sem ajuste.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from predict_xr_common import (  # noqa: E402
    EVAL_PREDS,
    WEIGHTS_DIR,
    command_line,
    git_sha,
    write_json,
)

MODEL_ID = "xrv-pspnet-chestxdet"
DATASET_ID = "mendeley-heart"
DATA = Path("/root/medai-cache/datasets/mendeley-heart-czmn5ypdz5-v2/HEART_DATASET")
OUT = EVAL_PREDS / MODEL_ID / DATASET_ID
READERS = (1, 2, 3)
LUNG, HEART = 1, 2
_MIN_COMPONENT_FRAC = 0.03  # igual ao mínimo de pulmão do adaptador


def _load(path: Path) -> np.ndarray:
    import nibabel as nib

    arr = np.asarray(nib.load(str(path)).dataobj)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"{path.name}: forma {arr.shape} inesperada")
    return np.asarray(arr, dtype=np.float32)


def cases(data: Path = DATA) -> list[tuple[str, Path, list[Path]]]:
    """``(image_id, imagem, [máscara do leitor 1, 2, 3])`` em ordem estável."""
    out: list[tuple[str, Path, list[Path]]] = []
    for split in ("training", "testing"):
        imgs = sorted((data / "images" / split).glob("*.nii.gz"), key=lambda p: int(p.name[:-7]))
        for img in imgs:
            i = img.name[:-7]
            masks = [data / "segmentations" / split / f"{i}_{k}.nii.gz" for k in READERS]
            out.append((f"{split}-{i}", img, masks))
    return out


def split_lungs(lung: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Pulmão (direito, esquerdo) = dois maiores componentes 8-conexos; None se faltar."""
    from scipy import ndimage

    lab, n = ndimage.label(lung, structure=np.ones((3, 3), dtype=bool))
    if n < 2:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(sizes)[::-1][:2] + 1
    if sizes[order[1] - 1] < _MIN_COMPONENT_FRAC * lung.size:
        return None
    cx = [float(np.flatnonzero((lab == k).any(axis=0)).mean()) for k in order]
    right = lab == order[int(np.argmin(cx))]
    left = lab == order[int(np.argmax(cx))]
    return right, left


def reference_ctr(masks: list[np.ndarray]) -> tuple[float | None, str]:
    """ICT das máscaras de referência (uma, ou várias com consenso por maioria)."""
    from radiologyai.analysis.adapters.xr_anatomy import cardiothoracic_ratio

    votes = len(masks) // 2 + 1
    lung = sum((m == LUNG).astype(np.int32) for m in masks) >= votes
    heart = sum((m == HEART).astype(np.int32) for m in masks) >= votes
    lungs = split_lungs(np.asarray(lung))
    if lungs is None:
        return None, "pulmões de referência sem dois componentes"
    right, left = lungs
    res = cardiothoracic_ratio(np.asarray(heart), left, right)
    return res.value, res.detail


def consensus_heart(masks: list[np.ndarray]) -> np.ndarray:
    votes = len(masks) // 2 + 1
    return np.asarray(sum((m == HEART).astype(np.int32) for m in masks) >= votes)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return float("nan") if s == 0 else 2.0 * float((a & b).sum()) / s


def model_input(pixels: np.ndarray, content_sha256: str) -> np.ndarray:
    """Plano 512 do PSPNet: faixa = (mínimo, máximo) da imagem e pré-processamento xrv."""
    from radiologyai.analysis.adapters.xr_common import crop_and_resize, xrv_normalize
    from radiologyai.analysis.types import ImageData, ImageKind, ImageMeta, Modality

    lo, hi = float(pixels.min()), float(pixels.max())
    if not hi > lo:
        raise ValueError("imagem constante")
    meta = ImageMeta.model_validate(
        {
            "source_format": "raster",
            "content_sha256": content_sha256,
            "rows": int(pixels.shape[0]),
            "columns": int(pixels.shape[1]),
            "view_position": "PA",
            "body_part": "CHEST",
        }
    )
    image = ImageData(
        pixels=np.ascontiguousarray(pixels, dtype=np.float32),
        kind=ImageKind.PROJECTION,
        modality=Modality.DX,
        meta=meta,
        value_range=(lo, hi),
    )
    return crop_and_resize(xrv_normalize(image), 512)


def qc(data: Path = DATA, out: Path = OUT) -> Path:
    from scipy import ndimage

    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for image_id, img, mpaths in cases(data):
        pixels = _load(img)
        masks = [_load(p) for p in mpaths]
        digest = hashlib.md5(pixels.tobytes(), usedforsecurity=False).hexdigest()
        lung = sum((m == LUNG).astype(np.int32) for m in masks) >= 2
        _, n = ndimage.label(lung, structure=np.ones((3, 3), dtype=bool))
        ref, detail = reference_ctr(masks)
        per_reader = [reference_ctr([m])[0] is not None for m in masks]
        rows.append(
            {
                "image_id": image_id,
                "shape": list(pixels.shape),
                "min": float(pixels.min()),
                "max": float(pixels.max()),
                "labels": sorted({float(v) for m in masks for v in np.unique(m)}),
                "lung_components": int(n),
                "reference_ctr_ok": ref is not None,
                "reference_detail": detail,
                "per_reader_ctr_ok": per_reader,
                "duplicate_of": seen.get(digest),
            }
        )
        seen.setdefault(digest, image_id)
    result = {
        "dataset": DATASET_ID,
        "n_images": len(rows),
        "n_reference_ctr_ok": sum(r["reference_ctr_ok"] for r in rows),
        "n_per_reader_all_ok": sum(all(r["per_reader_ctr_ok"]) for r in rows),
        "n_duplicates": sum(r["duplicate_of"] is not None for r in rows),
        "note": "Só referência; nenhum modelo carregado e nenhum valor de ICT gravado.",
        "rows": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "qc.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


def predict(data: Path = DATA, out: Path = OUT) -> Path:
    import pandas as pd
    import torch

    from radiologyai.analysis.adapters.xr_anatomy import (
        PSPNET_TARGETS,
        ChestXDetAnatomyAdapter,
        cardiothoracic_ratio,
    )
    from radiologyai.analysis.registry import Registry
    from radiologyai.config.settings import Settings

    torch.set_num_threads(4)
    reg = Registry(
        weights_dir=WEIGHTS_DIR, settings=Settings(weights_dir=WEIGHTS_DIR, device="cpu")
    )
    rw = reg.verify(MODEL_ID)
    adapter = ChestXDetAnatomyAdapter(reg.manifest(MODEL_ID))
    adapter.load(rw, "cpu")
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    duplicates: dict[str, str] = {}
    started = time.monotonic()
    for image_id, img, mpaths in cases(data):
        pixels = _load(img)
        digest = hashlib.md5(pixels.tobytes(), usedforsecurity=False).hexdigest()
        if digest in seen:
            duplicates[image_id] = seen[digest]
            continue
        seen[digest] = image_id
        masks_ref = [_load(p) for p in mpaths]
        y_true, ref_detail = reference_ctr(masks_ref)
        readers = [reference_ctr([m])[0] for m in masks_ref]
        row: dict[str, Any] = {
            "patient_id": image_id,
            "image_id": image_id,
            "split": image_id.split("-")[0],
            "y_true": np.nan if y_true is None else y_true,
            "reference_detail": ref_detail,
            **{
                f"ctr_reader_{k}": np.nan if v is None else v
                for k, v in zip(READERS, readers, strict=True)
            },
        }
        try:
            sha = hashlib.sha256(img.read_bytes()).hexdigest()
            masks = adapter.segment(model_input(pixels, sha))
            heart = masks[PSPNET_TARGETS.index("Heart")]
            left = masks[PSPNET_TARGETS.index("Left Lung")]
            right = masks[PSPNET_TARGETS.index("Right Lung")]
            res = cardiothoracic_ratio(heart, left, right)
            row["y_pred"] = np.nan if res.value is None else res.value
            row["abstention"] = None if res.reason is None else str(res.reason)
            row["pred_detail"] = res.detail
            row["dice_heart"] = dice(heart, consensus_heart(masks_ref))
        except Exception as exc:  # noqa: BLE001 - erro do produto vira abstenção registrada
            row.update(y_pred=np.nan, abstention="error", pred_detail=str(exc), dice_heart=np.nan)
        rows.append(row)
    frame = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ctr.parquet"
    frame.to_parquet(path, index=False)
    write_json(
        out / "summary.json",
        {
            "model_id": MODEL_ID,
            "dataset_id": DATASET_ID,
            "n_images": len(frame),
            "duplicates_dropped": duplicates,
            "n_reference": int(frame["y_true"].notna().sum()),
            "n_model_abstained": int(frame["y_pred"].isna().sum()),
            "seconds": round(time.monotonic() - started, 1),
            "git_sha": git_sha(),
            "command": command_line(),
            "note": "Sem métricas de desempenho; quem mede é a fábrica de evidência.",
        },
    )
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("qc", "predict"))
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    fn = qc if args.command == "qc" else predict
    print(fn(args.data, args.out))


if __name__ == "__main__":
    main()
