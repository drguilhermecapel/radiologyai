#!/usr/bin/env python3
"""Confere em DICOM real as unidades Hounsfield da TC e a janela VOI da mamografia (RISK-005).

    python scripts/verify_ct_mg_values.py --ct-root DIR --mg-root DIR --output X.json

A referência não usa o decodificador nem as funções do produto: lê os bytes, aplica a reta de
calibração do cabeçalho e, na mamografia, a fórmula da sigmoide do DICOM PS3.3 C.11.2.1.3.1. Na TC
mede também o ar em volta do paciente e o pico de partes moles, que têm valor físico conhecido.
Grava só agregados.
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


def raw_pixels(ds: Any) -> np.ndarray:
    """Pixels lidos dos bytes; exige formato sem compressão."""
    if ds.file_meta.TransferSyntaxUID.is_compressed:
        raise ValueError("formato comprimido")
    kind = "i" if int(ds.PixelRepresentation) else "u"
    order = "<" if ds.file_meta.TransferSyntaxUID.is_little_endian else ">"
    dtype = np.dtype(f"{order}{kind}{int(ds.BitsAllocated) // 8}")
    count = int(ds.Rows) * int(ds.Columns)
    return np.frombuffer(ds.PixelData, dtype=dtype, count=count).reshape(ds.Rows, ds.Columns)


def peak(values: np.ndarray, low: int, high: int) -> int:
    counts, edges = np.histogram(values, bins=np.arange(low, high + 5, 5))
    return int(edges[int(counts.argmax())])


def check_ct(directory: Path) -> dict[str, Any]:
    import pydicom

    from radiologyai.errors import IngestionError
    from radiologyai.io.metadata import extract_metadata
    from radiologyai.io.series import load_series_volume
    from radiologyai.modalities.ct import CTPlugin

    files = sorted(directory.glob("*.dcm"))
    header = pydicom.dcmread(files[0], stop_before_pixels=True)
    out: dict[str, Any] = {
        "model": f"{header.Manufacturer} {header.ManufacturerModelName}",
        "files": [hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
        "scope": list(CTPlugin().validate(extract_metadata(header)).reasons),
    }
    try:
        volume = load_series_volume(directory)
    except IngestionError as exc:
        return out | {"refused": type(exc).__name__ + ": " + str(exc).split(":")[-1].strip()}
    error = 0.0
    slices = []
    for path, plane in zip(volume.files, volume.pixels, strict=True):
        ds = pydicom.dcmread(path)
        slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
        error = max(
            error,
            float(np.abs(raw_pixels(ds).astype(np.float64) * slope + intercept - plane).max()),
        )
        slices.append(float(ds.ImagePositionPatient[2]))
    try:
        CTPlugin().preprocess(volume.pixels, extract_metadata(header))
        out["preprocess"] = "aceito"
    except IngestionError as exc:
        out["preprocess"] = str(exc)
    return out | {
        "max_error_hu": error,
        "ordered": slices == sorted(slices),
        "minimum": float(volume.pixels.min()),
        "maximum": float(volume.pixels.max()),
        "air_peak": peak(volume.pixels, -1020, -940),
        "soft_tissue_peak": peak(volume.pixels, -20, 120),
    }


def check_mg(path: Path) -> dict[str, Any]:
    import pydicom

    from radiologyai.modalities.mg.loader import load_mammogram
    from radiologyai.modalities.mg.voi import VOI_EXTRA_KEY, apply_voi

    ds = pydicom.dcmread(path)
    image = load_mammogram(path)
    shown = np.asarray(apply_voi(image.pixels, image.extra[VOI_EXTRA_KEY]), dtype=np.float64)
    center, width = float(ds.WindowCenter), float(ds.WindowWidth)
    if str(ds.VOILUTFunction) != "SIGMOID":
        raise ValueError(f"função VOI {ds.VOILUTFunction!r} sem referência")
    stored = raw_pixels(ds).astype(np.float64)
    expected = 1.0 / (1.0 + np.exp(-4.0 * (stored - center) / width))
    linear = np.clip((stored - center) / width + 0.5, 0.0, 1.0)
    top = 2.0 ** int(ds.BitsStored) - 1.0
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "max_error": float(np.abs(shown / top - expected).max()),
        "linear_window_error": float(np.abs(linear - expected).max()),
        "side_and_view": image.meta.laterality is not None and image.meta.view_position is not None,
    }


def files_digest(hashes: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--ct-root", type=Path, required=True)
    parser.add_argument("--mg-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    from radiologyai.evidence.provenance import git_state

    series = sorted(p for p in args.ct_root.iterdir() if p.is_dir())
    mammograms = sorted(args.mg_root.rglob("*.dcm"))
    with ProcessPoolExecutor(args.workers) as pool:
        ct = list(pool.map(check_ct, series))
        mg = list(pool.map(check_mg, mammograms, chunksize=4))
    read = [r for r in ct if "refused" not in r]
    sha, dirty = git_state(scope=None)
    result = {
        "ct": {
            "source": "LIDC-IDRI (TCIA), menor série de cada modelo de tomógrafo",
            "n_series": len(ct),
            "n_slices": sum(len(r["files"]) for r in ct),
            "files_sha256": files_digest([h for r in ct for h in r["files"]]),
            "scanner_models": sorted(r["model"] for r in ct),
            "refused_series": dict(Counter(r["refused"] for r in ct if "refused" in r)),
            "out_of_scope": dict(Counter(x for r in ct for x in r["scope"])),
            "preprocess": dict(Counter(r["preprocess"] for r in read)),
            "max_error_hu": max(r["max_error_hu"] for r in read),
            "ordered_by_position": sum(r["ordered"] for r in read),
            "minimum_hu": [min(r["minimum"] for r in read), max(r["minimum"] for r in read)],
            "maximum_hu": [min(r["maximum"] for r in read), max(r["maximum"] for r in read)],
            "air_peak_hu": sorted(r["air_peak"] for r in read),
            "soft_tissue_peak_hu": sorted(r["soft_tissue_peak"] for r in read),
        },
        "mg": {
            "source": "CMMD (TCIA), 40 séries sorteadas",
            "n_images": len(mg),
            "files_sha256": files_digest([r["sha256"] for r in mg]),
            "voi_function": "SIGMOID",
            "max_error": max(r["max_error"] for r in mg),
            "error_if_linear_window": max(r["linear_window_error"] for r in mg),
            "side_and_view_read": sum(r["side_and_view"] for r in mg),
        },
        "git_sha": sha,
        "git_dirty": dirty,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=1))
    passed = result["ct"]["max_error_hu"] < 0.01 and result["mg"]["max_error"] < 0.005  # type: ignore[index]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
