#!/usr/bin/env python3
"""Reconstrói os insumos locais de Open-i e do NIH adjudicado usados em G1."""

from __future__ import annotations

import argparse
import shutil
import tarfile
from pathlib import Path

import pandas as pd
from torchxrayvision import datasets

from radiologyai.evidence.provenance import REPO_ROOT, sha256_file

OPENI_HASHES = {
    "NLMCXR_png.tgz": "baf3abfe19ba5d58efe69002aed1e71aa2e6d5efb3238db9adcac210ad44bdf2",
    "NLMCXR_reports.tgz": "8fb6de7eec73d8c3665067ad4bb003ccd57f971ae316d2642e1627ac7268667a",
    "nlmcxr_dicom_metadata.csv.gz": (
        "996c7d7a23b6bef51b1308dfa9671fb59b00e67c8928f7ff45cc002ca16ebf3e"
    ),
    "nlmcxr_tsne_pa.csv.gz": "98d66188265a15f00038a5c894adeeaafcd78dbf82f687308f1443793805a253",
}
GOOGLE_HASH = "1d1b846e463753ed0219f67e21b10c8aef381897dbd64865c8191aa5794e8048"


def verify(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise SystemExit(f"SHA-256 divergente: {path.name}")


def prepare_openi(root: Path, xrv_data: Path) -> None:
    for name, digest in OPENI_HASHES.items():
        verify((root if name.endswith(".tgz") else xrv_data) / name, digest)
    folder = root / "png"
    folder.mkdir(exist_ok=True)
    reference = datasets.Openi_Dataset(
        imgpath=str(folder),
        xmlpath=str(root / "NLMCXR_reports.tgz"),
        views=["AP", "PA"],
        unique_patients=False,
        use_tsne_derived_view=False,
    )
    index = reference.csv[["uid", "imageid", "View Position"]].copy()
    for n, label in enumerate(reference.pathologies):
        index[f"lab_{label}"] = reference.labels[:, n].astype(int)
    if len(index) != 4014 or index["uid"].nunique() != 2561 or index["imageid"].duplicated().any():
        raise SystemExit("Open-i: contagem de imagens/estudos diverge do desenho histórico")

    expected = {f"{image_id}.png" for image_id in index["imageid"]}
    found: set[str] = set()
    temporary = folder / "incomplete.png.part"
    with tarfile.open(root / "NLMCXR_png.tgz", "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or name not in expected:
                continue
            if name in found:
                raise SystemExit(f"Open-i: imagem duplicada no arquivo: {name}")
            source = archive.extractfile(member)
            assert source is not None
            with source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            temporary.replace(folder / name)
            found.add(name)
    if expected != found:
        raise SystemExit(f"Open-i: {len(expected - found)} imagens frontais ausentes")
    index["has_png"] = True
    (
        index.sort_values("imageid").to_csv(
            root / "openi_index.csv", index=False, lineterminator="\n"
        )
    )
    sums = "".join(f"{sha256_file(folder / name)}  {name}\n" for name in sorted(found))
    (root / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print("Open-i: 4.014 imagens frontais de 2.561 laudos; fontes verificadas")


def prepare_google(root: Path, xrv_data: Path) -> None:
    source = xrv_data / "google2019_nih-chest-xray-labels.csv.gz"
    verify(source, GOOGLE_HASH)
    labels = pd.read_csv(source).rename(columns={"Image Index": "image_id"})
    manifest = pd.read_csv(REPO_ROOT / "datasets/manifests/nih_cxr14_test.csv")
    labels["in_nih_test"] = labels["image_id"].isin(manifest["image_id"])
    selected = labels[labels["in_nih_test"]]
    if (
        len(selected) != 1962
        or selected["Patient ID"].nunique() != 860
        or not selected["Set Id"].eq("test").all()
        or labels["image_id"].duplicated().any()
    ):
        raise SystemExit("NIH adjudicado: junção diverge do split histórico")
    # Na revisão usada dos Parquets os ids de imagem vêm sem a extensão PNG.
    labels["image_id"] = labels["image_id"].str.removesuffix(".png")
    root.mkdir(parents=True, exist_ok=True)
    labels.to_csv(root / "google_labels_joined.csv", index=False, lineterminator="\n")
    print("NIH adjudicado: 1.962 imagens de 860 pacientes; fonte de rótulos verificada")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("openi", "nih-cxr14"))
    parser.add_argument("--cache-root", required=True, type=Path)
    args = parser.parse_args()
    xrv_data = Path(datasets.__file__).with_name("data")
    root = args.cache_root / "datasets" / args.dataset
    if args.dataset == "openi":
        prepare_openi(root, xrv_data)
    else:
        prepare_google(root, xrv_data)


if __name__ == "__main__":
    main()
