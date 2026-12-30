#!/usr/bin/env python3
"""Roda o backend ONNX do produto em radiografias DICOM reais e compara com o PyTorch.

    python scripts/verify_onnx_backend.py --work DIR --dicom-root DIR --source LIDC-IDRI \\
        --output artifacts/eval/xr-own-v1/onnx-backend.json

Caminho exercitado: leitura do DICOM, escopo do plugin, pré-processamento, ``build_backend`` e
``predict``. Confere que a entrada é a mesma da avaliação do modelo (REQ-209) e mede quanto a
probabilidade mudaria com a escala pelo mínimo e máximo da imagem, usada antes na rota ``/analyze``.
Grava só agregados.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_xr_own import MODEL, infer, load_own, load_spec  # noqa: E402
from predict_xr_common import write_json  # noqa: E402

from radiologyai.evidence.provenance import git_state, sha256_file  # noqa: E402

TOLERANCE = 1e-4


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--dicom-root", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from radiologyai.analysis.adapters.xr_common import crop_and_resize, xrv_input
    from radiologyai.analysis.imaging import load_dicom
    from radiologyai.io.metadata import extract_metadata
    from radiologyai.io.reader import read_dicom, to_pixel_array
    from radiologyai.modalities.xr import XRPlugin
    from radiologyai.models.backends import build_backend
    from radiologyai.models.card import ModelCard

    onnx = args.work / f"{MODEL}.onnx"
    model, report = load_own(args.work)
    labels: tuple[str, ...] = tuple(load_spec()["labels"])
    card = ModelCard(
        card_id=MODEL,
        display_name=MODEL,
        version="1",
        modality="XR",
        backend="onnx",
        task="multilabel-classification",
        labels=labels,
        input_shape=(1, 1, 224, 224),
        weights_uri=onnx.resolve().as_uri(),
        weights_sha256=sha256_file(onnx),
        trained_on=("nih-chestx-ray14",),
        license="ver docs/evaluation/xr-own-v1.md",
    )
    backend = build_backend(card)
    plugin = XRPlugin()
    files = sorted(args.dicom_root.rglob("*.dcm"))
    probabilities, evaluated, stretched = [], [], []
    for path in files:
        ds = read_dicom(path)
        metadata = extract_metadata(ds)
        if not plugin.validate(metadata).accepted:
            continue
        image = plugin.preprocess(to_pixel_array(ds, scale="modality"), metadata)
        probabilities.append(backend.predict(image))
        evaluated.append(xrv_input(load_dicom(path), 224))
        full = (image - image.min()) / (image.max() - image.min())
        stretched.append(crop_and_resize(full * 2048.0 - 1024.0, 224))
    product = np.stack(probabilities)
    difference = float(np.abs(product - sigmoid(infer(model, np.stack(evaluated)))).max())
    shift: Any = np.abs(product - sigmoid(infer(model, np.stack(stretched))))
    sha, dirty = git_state(scope=None)
    result = {
        "model": MODEL,
        "weights_sha256": report["weights"]["sha256"],
        "onnx_sha256": card.weights_sha256,
        "source": args.source,
        "n_images": len(files),
        "n_accepted": len(product),
        "tolerance": TOLERANCE,
        "max_abs_difference_probability": difference,
        "passed": difference < TOLERANCE,
        "per_image_stretch_shift_probability": {
            "median": round(float(np.median(shift)), 4),
            "p95": round(float(np.percentile(shift, 95)), 4),
            "max": round(float(shift.max()), 4),
        },
        "git_sha": sha,
        "git_dirty": dirty,
    }
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
