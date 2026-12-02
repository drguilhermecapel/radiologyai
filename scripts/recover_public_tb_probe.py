"""Reproduz a sonda de Shenzhen em isolamento e confronta os dois arquivos congelados."""

import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

import probe_fit_xr_probes as recipe
import yaml

from radiologyai.analysis.probes.artifact import save_probe

NLM = "https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip"
NLM_SHA256 = "ddfbc0bccbc89917dcba0a7055c7976902029399db65752a1415e6548cd268c6"


def download(url: str, path: Path, digest: str) -> None:
    with urlopen(url, timeout=120) as response, path.open("xb") as file:
        shutil.copyfileobj(response, file)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 divergente para {path.name}")


def main() -> None:
    cache = Path(os.environ["MEDAI_CACHE"])
    cache.mkdir(parents=True, exist_ok=False)
    recipe.DATASETS = cache / "datasets"
    recipe.EMB_DIR = cache / "embeddings"
    dataset = recipe.DATASETS / "tb-shenzhen"
    images = dataset / "raw/CXR_png"
    images.mkdir(parents=True)
    archive = cache / "shenzhen.zip"
    download(NLM, archive, NLM_SHA256)
    with ZipFile(archive) as source, (dataset / "index.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("image_id", "case_number", "label", "sex", "age_years"))
        patients = set()
        for member in sorted(source.namelist()):
            path = PurePosixPath(member)
            match = re.fullmatch(r"CHNCXR_(\d+)_(0|1)\.png", path.name)
            if path.parent.name != "CXR_png" or not match:
                continue
            patient = int(match[1])
            if patient in patients:
                raise ValueError("Paciente duplicado em Shenzhen")
            patients.add(patient)
            with source.open(member) as reader, (images / path.name).open("xb") as target:
                shutil.copyfileobj(reader, target)
            writer.writerow((path.stem, patient, int(match[2]), "", ""))
    if len(patients) != 662:
        raise ValueError("Coorte de treino incompleta")
    archive.unlink()
    manifest = yaml.safe_load((recipe.MANIFEST_DIR / "xr-probe-tb.yaml").read_text())
    encoder = recipe.WEIGHTS_DIR / recipe.ENCODER_DIR
    encoder.mkdir(parents=True)
    for weight in manifest["weights"]:
        if weight["key"] in {"encoder_weights", "encoder_config"}:
            download(weight["url"], encoder / weight["filename"], weight["sha256"])
    recipe.embed("tb-shenzhen", reuse=False)
    rows, embeddings = recipe.load_emb("tb-shenzhen")
    _, fitted = recipe.fit_one(
        "xr-probe-tb",
        "tuberculosis",
        rows,
        embeddings,
        "pontos fora-da-dobra Shenzhen",
        "NLM Shenzhen (todo)",
        "crop",
    )
    files = save_probe(fitted, cache / "probe")
    expected = {
        w["filename"]: w["sha256"] for w in manifest["weights"] if w["key"].startswith("probe_")
    }
    actual = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    if actual.keys() != expected.keys() or len(files) != 2:
        raise ValueError("Arquivos da sonda incompletos")
    report = {
        "expected": expected,
        "computed": actual,
        "exact_match": actual == expected,
        "n_training_images": len(rows),
        "archive_sha256": NLM_SHA256,
    }
    (cache / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
