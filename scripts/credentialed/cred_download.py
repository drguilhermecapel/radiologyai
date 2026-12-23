#!/usr/bin/env python3
"""Download dos conjuntos credenciados com a credencial PESSOAL do responsável.

Este script não obtém acesso a nada: ele só chama a ferramenta oficial de cada
fonte (``wget`` na PhysioNet, ``azcopy`` no link pessoal da Stanford AIMI, CLI
``kaggle``) depois que o responsável já foi credenciado e aceitou o termo de uso.
Nenhum espelho não oficial é usado.

Credenciais
-----------
* PhysioNet: usuário por ``--user`` ou ``PHYSIONET_USERNAME``; a senha é pedida pelo
  próprio ``wget --ask-password`` no terminal. Nunca por variável, nunca gravada.
* Stanford AIMI: o link pessoal (URL SAS do ``azcopy``) por ``CHEXPERT_SAS_URL`` /
  ``CHEXPERT_TEST_SAS_URL``. O link é um segredo: nunca é gravado nem impresso
  (a query string sai mascarada nos logs).
* Kaggle: a CLI lê a sua própria configuração (``~/.kaggle/kaggle.json`` ou
  ``KAGGLE_USERNAME``/``KAGGLE_KEY``); este script não a lê nem a copia.

Integridade
-----------
PhysioNet publica ``SHA256SUMS.txt`` na raiz de cada versão de projeto (conferido
em projeto aberto; nos projetos credenciados a lista de arquivos só aparece após o
login): o script baixa o arquivo e confere cada arquivo baixado. Fontes sem checksum
publicado (Stanford AIMI, Kaggle) recebem um ``SHA256SUMS.local`` calculado na
chegada, que fixa o conteúdo para a proveniência das medições.

Destino: ``$MEDAI_CACHE/datasets/<nome>/`` (padrão ``/root/medai-cache``). Nada vai
para o repositório. ``DOWNLOAD.json`` registra fonte, versão, data e conferência,
sem credencial.

Uso::

    python scripts/credentialed/cred_download.py vindr-cxr --user SEU_USUARIO
    python scripts/credentialed/cred_download.py mimic-cxr-jpg --user SEU_USUARIO
    CHEXPERT_SAS_URL='...' python scripts/credentialed/cred_download.py chexpert-valid
    CHEXPERT_TEST_SAS_URL='...' python scripts/credentialed/cred_download.py chexpert-test
    python scripts/credentialed/cred_download.py rsna-pneumonia
    python scripts/credentialed/cred_download.py rsna-mammo
    python scripts/credentialed/cred_download.py <nome> --dry-run   # só mostra os comandos
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import credlib  # noqa: E402

PHYSIONET = {
    "vindr-cxr": {
        "base": "https://physionet.org/files/vindr-cxr/1.0.0/",
        "prefixes": ("annotations/", "test/"),
    },
    "mimic-cxr-jpg": {
        "base": "https://physionet.org/files/mimic-cxr-jpg/2.1.0/",
        "tables": (
            credlib.MIMIC_SPLIT,
            credlib.MIMIC_META,
            credlib.MIMIC_CHEXPERT,
            "mimic-cxr-2.0.0-negbio.csv.gz",
            credlib.MIMIC_RADIOLOGIST,
            "IMAGE_FILENAMES",
        ),
    },
}
# Rótulos do teste do CheXpert publicados pelos autores (Rajpurkar lab), fixados no
# commit e no sha256 conferidos em 2026-11-28.
CHEXPERT_TEST_GT_COMMIT = "a03eb3438ca55c28eb4379dd0dd09e3b38c0c414"
CHEXPERT_TEST_GT_URL = (
    "https://raw.githubusercontent.com/rajpurkarlab/cheXpert-test-set-labels/"
    f"{CHEXPERT_TEST_GT_COMMIT}/groundtruth.csv"
)
CHEXPERT_TEST_GT_SHA256 = "307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0"
KAGGLE = {
    "rsna-pneumonia": "rsna-pneumonia-detection-challenge",
    "rsna-mammo": "rsna-breast-cancer-detection",
}
DEST_NAME = {
    "vindr-cxr": "vindr-cxr",
    "mimic-cxr-jpg": "mimic-cxr-jpg",
    "chexpert-valid": "chexpert",
    "chexpert-test": "chexpert-test",
    "rsna-pneumonia": "rsna-pneumonia",
    "rsna-mammo": "rsna-screening-mammo",
}
SECRET_ENV = ("CHEXPERT_SAS_URL", "CHEXPERT_TEST_SAS_URL")


class Runner:
    """Executa (ou só imprime, em ``--dry-run``) comandos sem eco de segredo."""

    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run
        self.log: list[str] = []

    def __call__(self, cmd: Sequence[str], *, cwd: Path | None = None) -> int:
        shown = " ".join(credlib.mask_secret_url(c) if "://" in c else c for c in cmd)
        self.log.append(shown)
        print(f"$ {shown}", flush=True)
        if self.dry_run:
            return 0
        return subprocess.run(list(cmd), cwd=cwd, check=False).returncode


def _need(tool: str) -> None:
    if shutil.which(tool) is None:
        raise SystemExit(f"ERRO: '{tool}' não encontrado no PATH (ver docs/access/README.md)")


def physionet_user(arg: str | None) -> str:
    user = arg or os.environ.get("PHYSIONET_USERNAME")
    if not user:
        raise SystemExit("ERRO: informe --user ou PHYSIONET_USERNAME (a senha é pedida pelo wget)")
    return user


def wget_cmd(user: str, dest: Path, base: str, *, list_file: Path | None = None) -> list[str]:
    """``wget`` da PhysioNet; ``--ask-password`` pede a senha no terminal."""
    cut = len([p for p in base.split("/")[3:] if p])  # files/<slug>/<versão>
    cmd = [
        "wget", "-N", "-c", "-x", "-nH", f"--cut-dirs={cut}",
        "--user", user, "--ask-password", "-P", str(dest),
    ]  # fmt: skip
    if list_file is not None:
        return [*cmd, "-i", str(list_file), f"--base={base}"]
    return cmd


def safe_extract(archive: Path, dest: Path) -> list[Path]:
    """Extrai um zip recusando caminho absoluto ou com ``..``."""
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = Path(info.filename)
            if name.is_absolute() or ".." in name.parts:
                raise SystemExit(f"ERRO: membro inseguro em {archive.name}: {info.filename}")
        zf.extractall(dest)
        return [dest / i.filename for i in zf.infolist() if not i.is_dir()]


def write_provenance(dest: Path, info: dict[str, Any]) -> None:
    body = {"downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"), **info}
    text = json.dumps(body, indent=1, ensure_ascii=False)
    for var in SECRET_ENV:  # defesa extra: nenhum segredo pode chegar ao arquivo
        secret = os.environ.get(var)
        if secret and secret in text:
            raise SystemExit("ERRO: proveniência conteria um segredo; nada gravado")
    pending = dest / "DOWNLOAD.pending.json"
    pending.write_text(text + "\n", encoding="utf-8")
    pending.replace(dest / "DOWNLOAD.json")


# --------------------------------------------------------------------------- #
def _physionet_sums(run: Runner, user: str, dest: Path, base: str) -> dict[str, str] | None:
    rc = run([*wget_cmd(user, dest, base), base + "SHA256SUMS.txt"])
    if run.dry_run:
        return None
    sums_path = dest / "SHA256SUMS.txt"
    if rc != 0 or not sums_path.is_file():
        raise SystemExit("ERRO: não foi possível obter SHA256SUMS.txt da PhysioNet")
    return credlib.parse_sha256sums(sums_path.read_text(encoding="utf-8"))


def _finish_physionet(
    dest: Path, name: str, base: str, sums: dict[str, str] | None, wanted: list[str]
) -> int:
    if not wanted or not sums:
        raise SystemExit("ERRO: lista de arquivos ou manifesto vazio")
    res = credlib.verify_sha256sums(dest, sums, wanted)
    print(
        f"SHA256: {len(res['ok'])} ok, {len(res['mismatch'])} divergentes, "
        f"{len(res['missing'])} ausentes"
    )
    if res["mismatch"] or res["missing"]:
        return 1
    verification = {
        "published_sha256sums": True,
        "ok": len(res["ok"]),
        "mismatch": [],
        "missing": [],
    }
    write_provenance(dest, {"dataset": name, "source": base, "verification": verification})
    return 0


def download_vindr(args: argparse.Namespace, run: Runner, dest: Path) -> int:
    if not run.dry_run:
        _need("wget")
    cfg = PHYSIONET["vindr-cxr"]
    base = str(cfg["base"])
    user = physionet_user(args.user)
    sums = _physionet_sums(run, user, dest, base)
    if sums is None:
        if run.dry_run:
            print("(dry-run) a lista viria do SHA256SUMS.txt: annotations/ e test/")
            return 0
        raise SystemExit("ERRO: sem SHA256SUMS.txt não há lista confiável de arquivos do teste")
    wanted = sorted(n for n in sums if n.lower().startswith(tuple(cfg["prefixes"])))
    if not all(any(n.lower().startswith(p) for n in wanted) for p in cfg["prefixes"]):
        raise SystemExit("ERRO: lista VinDr sem anotações ou imagens de teste")
    list_file = dest / "_download_list.txt"
    list_file.write_text("\n".join(wanted) + "\n", encoding="utf-8")
    if run([*wget_cmd(user, dest, base, list_file=list_file)]) != 0:
        return 1
    if run.dry_run:
        return 0
    return _finish_physionet(dest, "vindr-cxr", base, sums, wanted)


def mimic_test_image_list(dest: Path) -> list[str]:
    """Caminhos dos JPG frontais do split oficial de teste."""
    frame = credlib._mimic_frontal_test_images(dest)
    return sorted(frame["path"])


def download_mimic(args: argparse.Namespace, run: Runner, dest: Path) -> int:
    if not run.dry_run:
        _need("wget")
    cfg = PHYSIONET["mimic-cxr-jpg"]
    base = str(cfg["base"])
    user = physionet_user(args.user)
    sums = _physionet_sums(run, user, dest, base)
    tables = list(cfg["tables"])
    list_file = dest / "_download_tables.txt"
    if not run.dry_run:
        list_file.write_text("\n".join(tables) + "\n", encoding="utf-8")
    if run([*wget_cmd(user, dest, base, list_file=list_file)]) != 0:
        return 1
    if run.dry_run:
        print("(dry-run) depois: imagens frontais do split 'test' (split + metadata)")
        return 0
    images = mimic_test_image_list(dest)
    if not images:
        raise SystemExit("ERRO: teste MIMIC sem imagens frontais")
    img_list = dest / "_download_test_images.txt"
    img_list.write_text("\n".join(images) + "\n", encoding="utf-8")
    print(f"{len(images)} imagens frontais do teste a baixar")
    if run([*wget_cmd(user, dest, base, list_file=img_list)]) != 0:
        return 1
    return _finish_physionet(dest, "mimic-cxr-jpg", base, sums, tables + images)


def _sas_url(var: str) -> str:
    url = os.environ.get(var)
    if not url:
        raise SystemExit(
            f"ERRO: defina {var} com o link pessoal do azcopy dado pela Stanford AIMI "
            "(não é gravado nem impresso)"
        )
    return url


def _local_sums(dest: Path, name: str, source: str, extra: dict[str, Any] | None = None) -> int:
    files = [
        p for p in dest.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.local" and not p.name.startswith("DOWNLOAD.")
    ]  # fmt: skip
    if not any(p.suffix.lower() in {".jpg", ".jpeg", ".dcm"} and p.stat().st_size for p in files):
        raise SystemExit("ERRO: nenhuma imagem recebida")
    n = credlib.write_local_sha256sums(dest, files, dest / "SHA256SUMS.local")
    write_provenance(
        dest,
        {
            "dataset": name,
            "source": source,
            "verification": {"published_sha256sums": False, "local_sha256sums": n},
            **(extra or {}),
        },
    )
    print(f"{n} arquivos; SHA256SUMS.local gravado (fonte não publica checksum)")
    return 0


def download_chexpert(run: Runner, dest: Path, *, test: bool) -> int:
    if not run.dry_run:
        _need("azcopy")
    var = "CHEXPERT_TEST_SAS_URL" if test else "CHEXPERT_SAS_URL"
    url = _sas_url(var) if not run.dry_run else "https://<link-pessoal>?<sas>"
    rc = run(["azcopy", "copy", url, str(dest), "--recursive"])
    if rc != 0:
        return rc
    extra: dict[str, Any] = {}
    if test:
        gt = dest / "groundtruth.csv"
        if run(["curl", "-fsSL", "-o", str(gt), CHEXPERT_TEST_GT_URL]) != 0:
            return 1
        if not run.dry_run:
            got = credlib.sha256_file(gt)
            if got != CHEXPERT_TEST_GT_SHA256:
                raise SystemExit(f"ERRO: groundtruth.csv sha256 {got} != {CHEXPERT_TEST_GT_SHA256}")
        extra = {"groundtruth": {"url": CHEXPERT_TEST_GT_URL, "sha256": CHEXPERT_TEST_GT_SHA256}}
    if run.dry_run:
        return 0
    source = "Stanford AIMI (link pessoal; omitido)"
    return _local_sums(dest, "chexpert-test" if test else "chexpert", source, extra)


def _kaggle(run: Runner, comp: str, dest: Path, file: str | None = None) -> int:
    cmd = ["kaggle", "competitions", "download", "-c", comp, "-p", str(dest)]
    if file:
        cmd += ["-f", file]
    rc = run(cmd)
    if rc == 0 and not run.dry_run:
        for z in sorted(dest.glob("*.zip")):
            safe_extract(z, dest)
            z.unlink()
    return rc


def download_rsna_pneumonia(_args: argparse.Namespace, run: Runner, dest: Path) -> int:
    if not run.dry_run:
        _need("kaggle")
    comp = KAGGLE["rsna-pneumonia"]
    if _kaggle(run, comp, dest) != 0:
        raise SystemExit(
            "ERRO: kaggle falhou. Aceite as regras em "
            f"https://www.kaggle.com/competitions/{comp}/rules com a SUA conta e tente de novo"
        )
    if run.dry_run:
        return 0
    return _local_sums(dest, "rsna-pneumonia", f"kaggle competitions download -c {comp}")


def download_rsna_mammo(_args: argparse.Namespace, run: Runner, dest: Path) -> int:
    """train.csv; seleção pré-especificada; só as imagens selecionadas."""
    if not run.dry_run:
        _need("kaggle")
    comp = KAGGLE["rsna-mammo"]
    if _kaggle(run, comp, dest, "train.csv") != 0:
        raise SystemExit(
            "ERRO: kaggle falhou. Aceite as regras em "
            f"https://www.kaggle.com/competitions/{comp}/rules com a SUA conta e tente de novo"
        )
    if run.dry_run:
        print("(dry-run) depois: seleção (credlib.select_rsna_mammo) e uma imagem por paciente")
        return 0
    sel = credlib.select_rsna_mammo(dest / "train.csv")
    sel.to_csv(dest / "selection_density.csv", index=False)
    for rel in sel["paths"]:
        target = dest / rel
        if target.is_file() and target.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if _kaggle(run, comp, target.parent, rel) != 0:
            return 1
        if not target.is_file() or not target.stat().st_size:
            return 1
    return _local_sums(dest, "rsna-screening-mammo", f"kaggle competitions download -c {comp}")


HANDLERS = {
    "vindr-cxr": download_vindr,
    "mimic-cxr-jpg": download_mimic,
    "rsna-pneumonia": download_rsna_pneumonia,
    "rsna-mammo": download_rsna_mammo,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=sorted(DEST_NAME))
    ap.add_argument("--user", help="usuário PhysioNet (senão PHYSIONET_USERNAME)")
    ap.add_argument("--dest", type=Path, help="padrão: $MEDAI_CACHE/datasets/<nome>")
    ap.add_argument("--dry-run", action="store_true", help="só imprime os comandos")
    args = ap.parse_args(argv)
    dest: Path = args.dest or credlib.DATASETS_ROOT / DEST_NAME[args.dataset]
    if not args.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        # Um recibo anterior não comprova que a nova tentativa terminou.
        receipt = dest / "DOWNLOAD.json"
        if receipt.is_file():
            previous = dest / "DOWNLOAD.previous.json"
            if previous.exists():
                previous = dest / f"DOWNLOAD.previous.{datetime.now(UTC):%Y%m%d%H%M%S%f}.json"
            receipt.rename(previous)
    run = Runner(args.dry_run)
    if args.dataset == "chexpert-valid":
        return download_chexpert(run, dest, test=False)
    if args.dataset == "chexpert-test":
        return download_chexpert(run, dest, test=True)
    return HANDLERS[args.dataset](args, run, dest)


if __name__ == "__main__":
    raise SystemExit(main())
