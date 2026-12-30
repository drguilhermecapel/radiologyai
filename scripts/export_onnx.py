#!/usr/bin/env python3
"""Exporta o modelo próprio para ONNX e mede a paridade com o PyTorch (REG-10 §3.1a, item 5).

    python scripts/export_onnx.py --work DIR --planes openi.npy

``--planes`` são entradas já preprocessadas (N x 224 x 224), na ordem de ``openi_planes``. A amostra
de 100 é sorteada com a semente do protocolo. Precisa dos pacotes ``onnx`` e ``onnxruntime``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_xr_own import MODEL, infer, load_own  # noqa: E402
from predict_xr_common import write_json  # noqa: E402

from radiologyai.evidence.provenance import git_state, sha256_file  # noqa: E402

TOLERANCE = 1e-4
N_EXAMS = 100


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--planes", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/eval") / MODEL / "onnx-parity.json"
    )
    args = parser.parse_args()
    import onnxruntime
    import torch

    from radiologyai.catalog import load_protocol

    model, report = load_own(args.work)
    model.eval()
    path = args.work / f"{MODEL}.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, 1, 224, 224),),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    planes = np.load(args.planes, mmap_mode="r")
    rng = np.random.default_rng(load_protocol().random_seed)
    chosen = np.sort(rng.choice(len(planes), N_EXAMS, replace=False))
    sample = np.asarray(planes[chosen], dtype=np.float32)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    # Um exame por vez, como no produto.
    exported = np.concatenate([session.run(None, {"image": x[None, None]})[0] for x in sample])
    reference = infer(model, sample)
    logit = float(np.abs(exported - reference).max())
    probability = float(np.abs(sigmoid(exported) - sigmoid(reference)).max())
    passed = max(logit, probability) < TOLERANCE
    sha, dirty = git_state(scope=None)
    write_json(
        args.output,
        {
            "model": MODEL,
            "weights_sha256": report["weights"]["sha256"],
            "onnx": {"bytes": path.stat().st_size, "sha256": sha256_file(path), "opset": 17},
            "dataset": "openi-frontal",
            "n_exams": N_EXAMS,
            "tolerance": TOLERANCE,
            "max_abs_difference": {"logit": logit, "probability": probability},
            "passed": passed,
            "versions": {"torch": torch.__version__, "onnxruntime": onnxruntime.__version__},
            "git_sha": sha,
            "git_dirty": dirty,
        },
    )
    print(f"diferença máxima: logit {logit:.2e}, probabilidade {probability:.2e}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
