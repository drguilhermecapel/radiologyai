#!/usr/bin/env python3
"""Reconstrói o índice Open-i frontal a partir dos arquivos oficiais NLMCXR."""

from __future__ import annotations

import argparse
import shutil
import tarfile
from pathlib import Path

from predict_xr_xrv import OPENI_TO_SLUG
from torchxrayvision.datasets import Openi_Dataset

from radiologyai.evidence.provenance import sha256_file

ARCHIVES = {
    "png": "baf3abfe19ba5d58efe69002aed1e71aa2e6d5efb3238db9adcac210ad44bdf2",
    "reports": "8fb6de7eec73d8c3665067ad4bb003ccd57f971ae316d2642e1627ac7268667a",
}


def build(images: Path, reports: Path, root: Path) -> None:
    for key, file in (("png", images), ("reports", reports)):
        if sha256_file(file) != ARCHIVES[key]:
            raise ValueError(f"arquivo de origem divergente: {file.name}")

    png = root / "png"
    png.mkdir(parents=True, exist_ok=True)
    extracted: set[str] = set()
    with tarfile.open(images, "r|gz") as archive:
        for member in archive:
            filename = Path(member.name).name
            if not member.isfile() or not filename.endswith(".png"):
                continue
            if filename in extracted:
                raise ValueError(f"PNG duplicado no arquivo: {filename}")
            extracted.add(filename)
            source = archive.extractfile(member)
            assert source is not None
            with source, (png / filename).open("wb") as target:
                shutil.copyfileobj(source, target)
    dataset = Openi_Dataset(str(png), xmlpath=str(reports), views=["*"], unique_patients=False)
    index = dataset.csv[["uid", "imageid", "View Position"]].copy()
    index["has_png"] = index["imageid"].map(lambda key: f"{key}.png" in extracted)
    if index["imageid"].duplicated().any():
        raise ValueError("metadados com imagens duplicadas")
    for name in OPENI_TO_SLUG:
        index[f"lab_{name}"] = dataset.labels[:, dataset.pathologies.index(name)].astype(int)
    index.sort_values("imageid").to_csv(root / "openi_index.csv", index=False)
    frontal = index[index["has_png"] & index["View Position"].isin(["PA", "AP"])]
    print(f"Open-i frontal: {len(frontal)} imagens, {frontal['uid'].nunique()} laudos")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    build(args.images, args.reports, args.root)


if __name__ == "__main__":
    main()
