#!/usr/bin/env python3
"""Reúne os artefatos de uma liberação a partir do CI do próprio commit (IEC 62304 §5.8).

Não compila nem testa nada: o que se libera é o que o CI daquele commit construiu e verificou.
Recusa, com o motivo, quando a etiqueta não é a versão do pacote, quando falta o relatório de
alguma versão de Python, quando um relatório é de outro commit ou reprovado, ou quando a SBOM
não descreve as dependências diretas do produto.

Uso (ver ``.github/workflows/release.yml``)::

    python scripts/release_bundle.py --tag v2.0.0 --sha <commit> --artifacts DIR --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
#: Versões de Python da matriz do CI: cada uma precisa do seu relatório aprovado.
PYTHONS = ("3.11", "3.12", "3.13")


def _name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9._-]+", requirement)
    return re.sub(r"[-_.]+", "-", match.group(0)).lower() if match else ""


def _sha256(path: Path, *, text: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if text else data).hexdigest()


def _load(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def product_dependencies(project: dict[str, Any]) -> set[str]:
    """Dependências diretas do produto: núcleo e extras, menos o de desenvolvimento."""
    requirements = list(project["dependencies"])
    for extra, items in project["optional-dependencies"].items():
        if extra != "dev":
            requirements += items
    own = _name(project["name"])
    return {name for r in requirements if (name := _name(r)) and name != own}


def collect(
    tag: str, sha: str, artifacts: Path, repo: Path = REPO
) -> tuple[dict[str, Path], list[str]]:
    """``({nome no pacote: arquivo}, motivos de recusa)``."""
    project = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = str(project["version"])
    files: dict[str, Path] = {}
    reasons: list[str] = []
    if tag != f"v{version}":
        reasons.append(f"etiqueta {tag!r} difere da versão do pacote (v{version})")

    lock = _sha256(repo / "uv.lock", text=True)
    for python in PYTHONS:
        path = artifacts / f"verification-py{python}" / sha / "verification.json"
        report = _load(path)
        if report is None:
            reasons.append(f"sem relatório de verificação do commit em Python {python}")
            continue
        if report.get("git_sha") != sha:
            reasons.append(f"relatório de Python {python} é de outro commit")
        if not str(report.get("python", "")).startswith(f"{python}."):
            reasons.append(f"relatório de Python {python} rodou em {report.get('python')}")
        if report.get("approved") is not True:
            reasons.append(f"verificação reprovada em Python {python}")
        if report.get("uv_lock_sha256") != lock:
            reasons.append(f"relatório de Python {python} usou outro uv.lock")
        files[f"verification-py{python}.json"] = path

    built = sorted((artifacts / "dist").glob("*"))
    for label, suffix in (("wheel", "-py3-none-any.whl"), ("sdist", ".tar.gz")):
        expected = f"{_name(project['name']).replace('-', '_')}-{version}{suffix}"
        found = [p for p in built if p.name == expected]
        if found:
            files[expected] = found[0]
        else:
            reasons.append(f"{label} ausente ou de outra versão: esperado {expected}")

    sbom_path = artifacts / "sbom" / "sbom.cdx.json"
    sbom = _load(sbom_path)
    if sbom is None or sbom.get("bomFormat") != "CycloneDX":
        reasons.append("SBOM CycloneDX ausente ou ilegível")
    else:
        listed = {_name(str(c.get("name", ""))) for c in sbom.get("components", [])}
        missing = sorted(product_dependencies(project) - listed)
        if missing:
            reasons.append(f"SBOM não lista dependências do produto: {', '.join(missing)}")
        files["sbom.cdx.json"] = sbom_path
    return files, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    files, reasons = collect(args.tag, args.sha, args.artifacts)
    if reasons:
        for reason in reasons:
            print(f"RECUSADO: {reason}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        shutil.copyfile(source, args.out / name)
    sums = "".join(f"{_sha256(args.out / name)}  {name}\n" for name in sorted(files))
    (args.out / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print(f"{args.tag} ({args.sha[:12]}): {len(files)} arquivos e SHA256SUMS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
