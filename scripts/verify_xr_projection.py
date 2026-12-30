#!/usr/bin/env python3
"""Confere REQ-043 e REQ-207 em radiografias DICOM reais, pelo caminho do produto.

    python scripts/verify_xr_projection.py --dicom-root DIR --source LIDC-IDRI --output X.json

Para cada arquivo: as tags de lado chegam ao produto como foram gravadas; os pixels e a entrada do
modelo mantêm direita e esquerda, contra uma leitura direta dos bytes; e o motivo de recusa de cada
imagem. Grava só contagens: nenhum pixel, identificador ou nome de arquivo sai daqui.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

SIZE = 224


def stored_pixels(ds: Any) -> np.ndarray | None:
    """Pixels lidos dos bytes, sem o decodificador do produto; ``None`` se comprimidos."""
    if ds.file_meta.TransferSyntaxUID.is_compressed or int(ds.get("SamplesPerPixel", 1)) != 1:
        return None
    kind = "i" if int(ds.PixelRepresentation) else "u"
    order = "<" if ds.file_meta.TransferSyntaxUID.is_little_endian else ">"
    dtype = np.dtype(f"{order}{kind}{int(ds.BitsAllocated) // 8}")
    count = int(ds.Rows) * int(ds.Columns)
    raw = np.frombuffer(ds.PixelData, dtype=dtype, count=count)
    plane = raw.reshape(int(ds.Rows), int(ds.Columns)).astype(np.float64)
    return -plane if ds.PhotometricInterpretation == "MONOCHROME1" else plane


def nearest(plane: np.ndarray) -> np.ndarray:
    """Recorte central quadrado e amostragem simples, independentes do pré-processamento."""
    side = min(plane.shape)
    y0, x0 = plane.shape[0] // 2 - side // 2, plane.shape[1] // 2 - side // 2
    index = ((np.arange(SIZE) + 0.5) * side / SIZE).astype(int)
    return plane[y0 + index][:, x0 + index]


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def check(path: Path) -> dict[str, Any]:
    import pydicom

    from radiologyai.analysis.adapters.xr_common import xrv_input
    from radiologyai.analysis.imaging import load_dicom
    from radiologyai.io.metadata import chest_projection_issue, extract_metadata
    from radiologyai.modalities.xr import XRPlugin

    ds = pydicom.dcmread(path)
    meta = extract_metadata(ds)
    raw = {
        k: str(ds.get(k) or "").strip().upper() or None for k in ("Laterality", "ImageLaterality")
    }
    out: dict[str, Any] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tags_preserved": (meta.laterality, meta.image_laterality)
        == (raw["Laterality"], raw["ImageLaterality"]),
        "orientation": "\\".join(meta.patient_orientation) or "ausente",
        "issue": chest_projection_issue(meta) or "nenhum",
        "has_view": (meta.view_position or "") in ("PA", "AP"),
        "accepted": XRPlugin().validate(meta).accepted,
        "accepted_without_req207": XRPlugin()
        .validate(meta.model_copy(update={"patient_orientation": (), "image_type": ()}))
        .accepted,
        "side_kept": None,
    }
    plane = stored_pixels(ds)
    if plane is not None:
        image = load_dicom(path)
        same = np.array_equal(np.argmax(image.pixels, axis=1), np.argmax(plane, axis=1))
        model_input, reference = xrv_input(image, SIZE), nearest(plane)
        kept = correlation(model_input, reference)
        out["side_kept"] = bool(same and kept > correlation(model_input[:, ::-1], reference))
        out["correlation"] = kept
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dicom-root", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    from radiologyai.evidence.provenance import git_state

    files = sorted(args.dicom_root.rglob("*.dcm"))
    if not files:
        raise SystemExit("nenhum arquivo .dcm")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, files, chunksize=4))
    decoded = [r for r in rows if r["side_kept"] is not None]
    sha, dirty = git_state(scope=None)
    listing = "\n".join(sorted(r["sha256"] for r in rows)).encode()
    result = {
        "source": args.source,
        "n_images": len(rows),
        "files_sha256": hashlib.sha256(listing).hexdigest(),
        "laterality_tags_preserved": sum(r["tags_preserved"] for r in rows),
        "n_compared_with_raw_bytes": len(decoded),
        "left_right_kept": sum(r["side_kept"] for r in decoded),
        "min_correlation_with_raw": round(min((r["correlation"] for r in decoded), default=0.0), 4),
        "patient_orientation": dict(Counter(r["orientation"] for r in rows).most_common()),
        "issue": dict(Counter(r["issue"] for r in rows).most_common()),
        "with_pa_or_ap_view": sum(r["has_view"] for r in rows),
        "accepted_by_plugin": sum(r["accepted"] for r in rows),
        "accepted_without_req207": sum(r["accepted_without_req207"] for r in rows),
        "git_sha": sha,
        "git_dirty": dirty,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=1))
    passed = result["left_right_kept"] == len(decoded) and result[
        "laterality_tags_preserved"
    ] == len(rows)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
