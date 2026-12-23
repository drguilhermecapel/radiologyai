"""Execução isolada dos quatro itens CDD-CESM em runner com acesso FASP."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(os.environ["RUNNER_TEMP"]) / "cdd-cesm"
RAW = ROOT / "images"
WIKI = "https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=109379611"
PACKAGE = "aspera-cli-4.30.0-linux-x86_64-glibc2.28-portable"
IBM = f"https://github.com/IBM/aspera-cli/releases/download/v4.30.0/{PACKAGE}.tgz"
LOW_ENERGY = "Low energy images of CDD-CESM"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs).get("href") or "")


def get_verified(url, expected, destination):
    with urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 divergente para {destination.name}")
    destination.write_bytes(data)


def download():
    ROOT.mkdir()
    RAW.mkdir()
    links = Links()
    with urlopen(WIKI, timeout=40) as response:
        links.feed(response.read().decode("utf-8"))
    package = next(
        h
        for h in links.links
        if urlsplit(h).hostname == "faspex.cancerimagingarchive.net"
        and urlsplit(h).scheme == "https"
        and "context=" in h
    )
    sheet = next(
        h
        for h in links.links
        if urlsplit(h).hostname == "wiki.cancerimagingarchive.net"
        and urlsplit(h).scheme == "https"
        and "annotations.xlsx" in h.lower()
    )
    get_verified(
        sheet,
        "9feef3e38a2b826b3bd75fe85b991f65c21b10e4c3d043b13041c4ef69105345",
        ROOT / "reference.xlsx",
    )
    get_verified(
        IBM, "982de0eb74adde52b71d2f8a0e3f43d1105eabd64f3be6e818b994f0d6c91bc8", ROOT / "cli.tgz"
    )
    with tarfile.open(ROOT / "cli.tgz") as archive:
        archive.extractall(ROOT, filter="data")
    with tempfile.NamedTemporaryFile(mode="w") as url_file:
        url_file.write(package)
        url_file.flush()
        cmd = [
            str(ROOT / PACKAGE / "ascli"),
            f"--home={ROOT}/state",
            "faspex5",
            f"--url=@file:{url_file.name}",
            "packages",
            "receive",
        ]
        for entry in ("/CDD-CESM.sums", f"/CDD-CESM/{LOW_ENERGY}"):
            try:
                result = subprocess.run(
                    [*cmd, entry, f"--to-folder={RAW}"],
                    capture_output=True,
                    timeout=360 if entry.endswith(".sums") else 1800,
                )
            except subprocess.TimeoutExpired as exc:
                detail = (exc.stdout or b"") + (exc.stderr or b"")
                if b"Failed to open TCP connection for SSH" in detail:
                    raise RuntimeError("TCIA FASP: conexão de controle SSH indisponível") from None
                raise RuntimeError("O recebimento do pacote oficial expirou") from None
            if result.returncode:
                msg = result.stderr.decode(errors="replace") + result.stdout.decode(
                    errors="replace"
                )
                if "Failed to open TCP connection for SSH" in msg:
                    raise RuntimeError(
                        "TCIA FASP indisponível: conexão TCP de controle recusada ou expirada"
                    )
                raise RuntimeError(f"Recebimento Aspera falhou com código {result.returncode}")
    sums = next(RAW.rglob("CDD-CESM.sums")).read_text()
    entries = {}
    for line in sums.splitlines():
        match = re.match(r"^([a-fA-F0-9]{32,128})\s+\*?(.+)$", line)
        if match and LOW_ENERGY in match[2]:
            name = Path(match[2]).name
            if name in entries:
                raise ValueError("Nome duplicado na lista de integridade")
            entries[name] = match[1].lower()
    images = {p.name: p for p in RAW.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"}}
    if not images or set(images) != set(entries):
        raise ValueError(
            f"Inventário TCIA divergente: {len(images)} imagens, {len(entries)} assinaturas"
        )
    for name, digest in entries.items():
        algorithm = {32: "md5", 40: "sha1", 64: "sha256", 128: "sha512"}[len(digest)]
        if hashlib.new(algorithm, images[name].read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum TCIA divergente para imagem de baixa energia")
    print(f"{len(images)} imagens de baixa energia verificadas", flush=True)


def measure():
    import yaml

    from radiologyai.analysis.registry import Registry

    registry = Registry(weights_dir=ROOT / "weights/registry")
    for model in ("mammo-crop", "mammoscreen", "monai-breast-density"):
        registry.pull(model)
    study = [sys.executable, "scripts/predict_mg_cddcesm.py"]
    work = str(ROOT / "selection")
    preds = str(ROOT / "eval-preds")
    subprocess.run(
        [*study, "select", "--xlsx", str(ROOT / "reference.xlsx"), "--out", work], check=True
    )
    subprocess.run(
        [
            *study,
            "predict",
            "--images",
            str(RAW),
            "--out",
            work,
            "--weights-dir",
            str(registry.weights_dir),
        ],
        check=True,
    )
    subprocess.run(
        [*study, "evidence", "--images", str(RAW), "--out", work, "--preds-root", preds], check=True
    )
    plan = yaml.safe_load(Path("evidence/measured/plan.yaml").read_text())
    jobs = [j for j in plan["jobs"] if j["dataset_id"] == "cdd-cesm"]
    if len(jobs) != 4:
        raise ValueError("Esperados quatro itens pré-especificados")
    for j in jobs:
        j.update(status="measure", reason=None)
    local = ROOT / "plan.yaml"
    local.write_text(yaml.safe_dump({**plan, "jobs": jobs}, sort_keys=False))
    flags = [flag for j in jobs for flag in ("--job", j["id"])]
    aggregate = ROOT / "aggregate"
    subprocess.run(
        [
            sys.executable,
            "scripts/evidence_run.py",
            "--cache-root",
            str(ROOT),
            "--plan",
            str(local),
            "--out",
            str(aggregate),
            *flags,
        ],
        check=True,
    )
    files = list(aggregate.glob("measured/cdd-cesm/*/*.json"))
    if {json.loads(f.read_text())["inputs"]["plan_job"] for f in files} != {j["id"] for j in jobs}:
        raise ValueError("Agregados incompletos")


if __name__ == "__main__":
    {"download": download, "measure": measure}[sys.argv[1]]()
