#!/usr/bin/env python3
"""Gera a lista SOUP (Software of Unknown Provenance) — IEC 62304 §5.3.3, §8.1.2.

SOUP é todo software de terceiros incorporado ao dispositivo cuja qualificação
não foi feita por nós. A norma exige, para cada item: identificação, versão,
fabricante, propósito no sistema e a lista de anomalias publicadas.

É por isso que o lockfile é artefato regulatório, e por isso um
``requirements.txt`` apenas com ``>=`` é defeito de conformidade — não desleixo.
Sem versão exata não há SOUP verificável.

Uso:
    python scripts/soup.py                 # imprime a tabela
    python scripts/soup.py --write         # grava docs/regulatory/08-soup-list.md
    python scripts/soup.py --check         # falha se o documento estiver desatualizado
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUTPUT = REPO / "docs" / "regulatory" / "08-soup-list.md"
LOCKFILE = REPO / "uv.lock"
RISK_FILE = REPO / "docs" / "regulatory" / "04-risk-file.md"
REQUIREMENTS = REPO / "docs" / "regulatory" / "06-requirements"

# Propósito de cada dependência no sistema. Exigido pela norma; não pode ser
# derivado automaticamente, então é mantido aqui e verificado por cobertura.
PURPOSE: dict[str, str] = {
    "numpy": "Aritmética de arrays em todo o pipeline de imagem e métricas",
    "pydicom": "Parsing de DICOM, acesso a tags e des-identificação",
    "pydantic": "Validação de contratos de dados (model cards, metadados, resultados)",
    "pydantic-settings": "Carga de configuração a partir do ambiente",
    "pyyaml": "Leitura de model cards em YAML",
    "typer": "Interface de linha de comando",
    "simpleitk": "Leitura de séries e reamostragem volumétrica (TC/RM)",
    "pillow": "Decodificação de imagem não-DICOM",
    "scikit-learn": "Métricas de referência e utilidades de avaliação",
    "scipy": "Estatística usada nos intervalos de confiança",
    "torch": "Runtime de inferência de rede neural",
    "torchvision": "Transformações de imagem para modelos torch",
    "timm": "Arquiteturas de backbone pré-treinadas",
    "torchxrayvision": "Modelos de radiografia de tórax pré-treinados e publicados",
    "monai": "Transformações e arquiteturas de imagem médica (2D e 3D)",
    "onnxruntime": "Runtime de inferência para implantação em CPU",
    "fastapi": "Camada de API REST",
    "uvicorn": "Servidor ASGI",
    "python-multipart": "Upload de arquivos na API",
    "nibabel": "Leitura e escrita de volumes NIfTI (TC/RM, máscaras de segmentação)",
    "pylibjpeg": "Interface de decodificação de PixelData comprimido para o pydicom",
    "pylibjpeg-openjpeg": "Decodificação JPEG 2000 de PixelData DICOM",
    "pylibjpeg-rle": "Decodificação RLE Lossless de PixelData DICOM",
    "pyjpegls": "Decodificação JPEG-LS de PixelData DICOM",
    "python-gdcm": "Decodificação JPEG Lossless (processo 14) de PixelData DICOM",
    "pandas": "Tabelas de rótulos e manifestos de datasets de avaliação",
    "pyarrow": "Leitura de splits oficiais em Parquet (avaliação)",
    "totalsegmentator": "Segmentação anatômica e de patologias em TC/RM (nnU-Net pré-treinado)",
    "safetensors": "Carga segura (sem pickle) de pesos de modelos",
    "transformers": "Codificadores de fundação e modelos visão-linguagem pré-treinados",
    "open-clip-torch": "Modelos CLIP biomédicos (BiomedCLIP) para escores exploratórios",
    "huggingface-hub": "Download de pesos publicados no Hugging Face (verificados por sha256)",
    "opencv-python-headless": "Pré-processamento bit-exato dos modelos de mamografia publicados",
    "sqlalchemy": "Persistência de estudos, análises e trilha de auditoria",
    "alembic": "Migrações versionadas do esquema do banco",
    "argon2-cffi": "Hash de senhas dos usuários da plataforma",
    "reportlab": "Geração do laudo de pesquisa em PDF",
    "highdicom": "Codificação de DICOM SR e DICOM SEG dos resultados",
    "httpx": "Cliente HTTP para download de pesos e integração DICOMweb",
    "prometheus-client": "Métricas operacionais da API",
    "dicomweb-client": "Consulta e recuperação de estudos via DICOMweb (QIDO/WADO/STOW)",
}

# Classificação de criticidade para o dossiê: uma falha do item pode contribuir
# para uma situação perigosa? (ISO 14971 + IEC 62304 §7)
SAFETY_RELEVANT = {
    "numpy",
    "pydicom",
    "torch",
    "onnxruntime",
    "monai",
    "simpleitk",
    "timm",
    "torchxrayvision",
    "pydantic",
    "nibabel",
    "pylibjpeg",
    "pylibjpeg-openjpeg",
    "pylibjpeg-rle",
    "pyjpegls",
    "python-gdcm",
    "totalsegmentator",
    "safetensors",
    "transformers",
    "open-clip-torch",
    "opencv-python-headless",
    "highdicom",
}


# Fabricante (como o próprio pacote se declara no PyPI) e repositório cujo
# rastreador recebe as anomalias. Conferidos nos metadados do PyPI em 2026-12-29.
GITHUB = "https://github.com/"
SUPPLIER: dict[str, tuple[str, str]] = {
    "alembic": ("Mike Bayer", GITHUB + "sqlalchemy/alembic"),
    "argon2-cffi": ("Hynek Schlawack", GITHUB + "hynek/argon2-cffi"),
    "dicomweb-client": ("Markus D. Herrmann", GITHUB + "ImagingDataCommons/dicomweb-client"),
    "fastapi": ("Sebastián Ramírez", GITHUB + "fastapi/fastapi"),
    "highdicom": (
        "Markus D. Herrmann, Christopher P. Bridge",
        GITHUB + "ImagingDataCommons/highdicom",
    ),
    "httpx": ("Tom Christie", GITHUB + "encode/httpx"),
    "huggingface-hub": ("Hugging Face, Inc.", GITHUB + "huggingface/huggingface_hub"),
    "monai": ("MONAI Consortium", GITHUB + "Project-MONAI/MONAI"),
    "nibabel": ("NiBabel developers", GITHUB + "nipy/nibabel"),
    "numpy": ("NumPy Developers", GITHUB + "numpy/numpy"),
    "onnxruntime": ("Microsoft Corporation", GITHUB + "microsoft/onnxruntime"),
    "open-clip-torch": ("Ross Wightman e outros", GITHUB + "mlfoundations/open_clip"),
    "opencv-python-headless": ("OpenCV Team", GITHUB + "opencv/opencv-python"),
    "pandas": ("The Pandas Development Team", GITHUB + "pandas-dev/pandas"),
    "pillow": ("Jeffrey A. Clark", GITHUB + "python-pillow/Pillow"),
    "prometheus-client": ("The Prometheus Authors", GITHUB + "prometheus/client_python"),
    "pyarrow": ("Apache Arrow Developers", GITHUB + "apache/arrow"),
    "pydantic": ("Samuel Colvin e outros", GITHUB + "pydantic/pydantic"),
    "pydantic-settings": ("Samuel Colvin e outros", GITHUB + "pydantic/pydantic-settings"),
    "pydicom": ("Darcy Mason e colaboradores", GITHUB + "pydicom/pydicom"),
    "pyjpegls": ("pydicom contributors", GITHUB + "pydicom/pyjpegls"),
    "pylibjpeg": ("pylibjpeg contributors", GITHUB + "pydicom/pylibjpeg"),
    "pylibjpeg-openjpeg": (
        "pylibjpeg-openjpeg contributors",
        GITHUB + "pydicom/pylibjpeg-openjpeg",
    ),
    "pylibjpeg-rle": ("pylibjpeg-rle contributors", GITHUB + "pydicom/pylibjpeg-rle"),
    "python-gdcm": ("Thiago Franco de Moraes", GITHUB + "tfmoraes/python-gdcm"),
    "python-multipart": ("Andrew Dunham", GITHUB + "Kludex/python-multipart"),
    "pyyaml": ("Kirill Simonov", GITHUB + "yaml/pyyaml"),
    # O reportlab não declara repositório público nos metadados do PyPI.
    "reportlab": ("ReportLab", "https://pypi.org/project/reportlab/"),
    "safetensors": ("Hugging Face (Nicolas Patry e outros)", GITHUB + "huggingface/safetensors"),
    "scikit-learn": ("scikit-learn developers", GITHUB + "scikit-learn/scikit-learn"),
    "scipy": ("SciPy Developers", GITHUB + "scipy/scipy"),
    "simpleitk": ("Insight Software Consortium", GITHUB + "SimpleITK/SimpleITK"),
    "sqlalchemy": ("Mike Bayer", GITHUB + "sqlalchemy/sqlalchemy"),
    "timm": ("Ross Wightman", GITHUB + "huggingface/pytorch-image-models"),
    "torch": ("PyTorch Team", GITHUB + "pytorch/pytorch"),
    "torchvision": ("PyTorch Core Team", GITHUB + "pytorch/vision"),
    "torchxrayvision": ("Joseph Paul Cohen", GITHUB + "mlmed/torchxrayvision"),
    "totalsegmentator": ("Jakob Wasserthal", GITHUB + "wasserth/TotalSegmentator"),
    "transformers": ("Hugging Face", GITHUB + "huggingface/transformers"),
    "typer": ("Sebastián Ramírez", GITHUB + "fastapi/typer"),
    "uvicorn": ("Tom Christie", GITHUB + "Kludex/uvicorn"),
}

_DECODER = (
    "Pixel decodificado com valor, faixa ou geometria errados chega ao modelo",
    ("RISK-005",),
    ("REQ-005", "REQ-106", "REQ-163"),
)
_RUNTIME = (
    "Peso carregado ou grafo executado de forma diferente da medida altera o escore",
    ("RISK-001", "RISK-004", "RISK-007"),
    ("REQ-020", "REQ-100", "REQ-103"),
)

# Avaliação PRELIMINAR de impacto dos itens relevantes à segurança: efeito de uma
# falha do item, riscos (REG-04) e requisitos que a contêm (REG-06). É rascunho de
# engenharia; a aprovação é do responsável pelo gerenciamento de risco.
IMPACT: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "numpy": (
        "Erro aritmético ou de conversão de tipo altera pixel, escore ou medida",
        ("RISK-005", "RISK-007"),
        ("REQ-005", "REQ-118", "REQ-120"),
    ),
    "pydantic": (
        "Metadado, manifesto ou resultado inválido é aceito e segue adiante",
        ("RISK-004", "RISK-017"),
        ("REQ-105", "REQ-164"),
    ),
    "pydicom": (
        "Cabeçalho lido errado: contraste, lateralidade, geometria ou dado pessoal remanescente",
        ("RISK-005", "RISK-006", "RISK-009"),
        ("REQ-005", "REQ-006", "REQ-043", "REQ-175"),
    ),
    "pylibjpeg": _DECODER,
    "pylibjpeg-openjpeg": _DECODER,
    "pylibjpeg-rle": _DECODER,
    "pyjpegls": _DECODER,
    "python-gdcm": _DECODER,
    "simpleitk": (
        "Série montada, reamostrada ou orientada errado desloca achado e muda volume",
        ("RISK-005", "RISK-011"),
        ("REQ-106", "REQ-131"),
    ),
    "nibabel": (
        "Afim ou espaçamento lido errado muda volume em mL e posição da máscara",
        ("RISK-005", "RISK-011"),
        ("REQ-131", "REQ-136"),
    ),
    "opencv-python-headless": (
        "Pré-processamento de mamografia difere do original e altera o escore",
        ("RISK-005", "RISK-007"),
        ("REQ-140", "REQ-142"),
    ),
    "torch": _RUNTIME,
    "onnxruntime": _RUNTIME,
    "timm": _RUNTIME,
    "monai": _RUNTIME,
    "transformers": _RUNTIME,
    "torchxrayvision": (
        "Ordem de rótulos, cabeça não treinada ou normalização trocada produz achado falso",
        ("RISK-001", "RISK-004"),
        ("REQ-021", "REQ-121"),
    ),
    "open-clip-torch": (
        "Escore exploratório alterado; não decide, mas pode ser lido como achado",
        ("RISK-012",),
        ("REQ-126", "REQ-157"),
    ),
    "safetensors": (
        "Tensor lido errado, ou arquivo adulterado aceito, muda o modelo em silêncio",
        ("RISK-004", "RISK-020"),
        ("REQ-020", "REQ-127"),
    ),
    "totalsegmentator": (
        "Máscara errada gera volume ou biomarcador errado",
        ("RISK-011", "RISK-013"),
        ("REQ-130", "REQ-132", "REQ-136"),
    ),
    "highdicom": (
        "SR ou SEG com referência, lateralidade ou estado de verificação errados",
        ("RISK-006", "RISK-012"),
        ("REQ-159", "REQ-169"),
    ),
}


@dataclass(frozen=True)
class SoupItem:
    name: str
    version_spec: str
    extra: str
    purpose: str
    safety_relevant: bool


def parse_dependencies() -> list[SoupItem]:
    """Extrai as dependências declaradas em pyproject.toml."""
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]

    groups: list[tuple[str, list[str]]] = [("core", project.get("dependencies", []))]
    for name, deps in project.get("optional-dependencies", {}).items():
        if name != "dev":
            groups.append((name, deps))

    items: list[SoupItem] = []
    seen: set[str] = set()
    for extra, deps in groups:
        for dep in deps:
            name = (
                dep.split("[")[0]
                .split(">=")[0]
                .split("==")[0]
                .split("<")[0]
                .split("~=")[0]
                .strip()
                .lower()
            )
            if name in seen:
                continue
            seen.add(name)
            items.append(
                SoupItem(
                    name=name,
                    version_spec=dep,
                    extra=extra,
                    purpose=PURPOSE.get(name, "SEM PROPÓSITO DECLARADO"),
                    safety_relevant=name in SAFETY_RELEVANT,
                )
            )
    return sorted(items, key=lambda i: (i.extra, i.name))


def locked_versions() -> dict[str, str]:
    """Versões do ``uv.lock`` — o conjunto congelado, não o ambiente de quem gera.

    Um item pode ter mais de uma versão travada (marcadores de Python ou de
    plataforma); todas aparecem, porque todas podem ser instaladas.
    """
    found: dict[str, set[str]] = {}
    for package in tomllib.loads(LOCKFILE.read_text(encoding="utf-8"))["package"]:
        if "version" in package:
            found.setdefault(package["name"].lower(), set()).add(package["version"])
    return {name: " / ".join(sorted(versions)) for name, versions in found.items()}


def lock_sha256() -> str:
    """SHA-256 do ``uv.lock`` com fim de linha LF (igual em Windows e Linux)."""
    return hashlib.sha256(LOCKFILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def problems(items: list[SoupItem], versions: dict[str, str]) -> list[str]:
    """Lacunas que tornariam a lista incompleta ou com referência inexistente."""
    out: list[str] = []
    risks = set(re.findall(r"^### (RISK-\d+)", RISK_FILE.read_text(encoding="utf-8"), re.M))
    for item in items:
        if item.purpose == "SEM PROPÓSITO DECLARADO":
            out.append(f"{item.name}: sem propósito (PURPOSE)")
        if item.name not in SUPPLIER:
            out.append(f"{item.name}: sem fabricante/repositório (SUPPLIER)")
        if item.name not in versions:
            out.append(f"{item.name}: ausente do uv.lock")
        if not item.safety_relevant:
            continue
        if item.name not in IMPACT:
            out.append(f"{item.name}: relevante à segurança sem avaliação (IMPACT)")
            continue
        _, item_risks, reqs = IMPACT[item.name]
        out += [f"{item.name}: {r} não existe no REG-04" for r in item_risks if r not in risks]
        out += [
            f"{item.name}: {r} não existe no REG-06"
            for r in reqs
            if not (REQUIREMENTS / f"{r}.md").is_file()
        ]
    return out


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=REPO,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "desconhecido"


def render(items: list[SoupItem]) -> str:
    versions = locked_versions()
    lines = [
        "---",
        "doc_id: REG-08",
        "title: Lista SOUP (Software of Unknown Provenance)",
        "status: GERADO AUTOMATICAMENTE — não editar à mão",
        "generated_by: scripts/soup.py",
        f"source_commit: {git_sha()}",
        "---",
        "",
        "# Lista SOUP",
        "",
        "IEC 62304 §5.3.3 e §8.1.2. **Documento gerado** — regenere com",
        "`python scripts/soup.py --write` e verifique no CI com `--check`.",
        "",
        "SOUP é todo software de terceiros incorporado ao produto cuja qualificação",
        "não foi feita por nós. Para cada item a norma exige identificação, versão,",
        "fabricante, propósito no sistema e lista de anomalias publicadas.",
        "",
        "**Relevante para a segurança** marca os itens cuja falha pode contribuir",
        "para uma situação perigosa (ISO 14971). Esses exigem monitoramento ativo de",
        "anomalias publicadas (CVE/OSV) e avaliação de impacto a cada atualização.",
        "",
        "## Conjunto congelado",
        "",
        "As versões abaixo são as do `uv.lock` deste commit, com SHA-256 (fim de linha LF):",
        "",
        f"`{lock_sha256()}`",
        "",
        "O `--check` do CI compara a tabela inteira e este hash. Os workflows instalam com",
        "`uv sync --locked`, que falha se o lock não corresponder ao `pyproject.toml`.",
        "",
        "## Itens",
        "",
        "| Item | Especificação | Versão travada | Extra | Segurança | Propósito no sistema |",
        "|---|---|---|---|---|---|",
    ]
    for item in items:
        flag = "**sim**" if item.safety_relevant else "não"
        lines.append(
            f"| `{item.name}` | `{item.version_spec}` | {versions.get(item.name, '—')} "
            f"| {item.extra} | {flag} | {item.purpose} |"
        )

    lines += [
        "",
        "## Fabricante e anomalias publicadas",
        "",
        "Fabricante como declarado pelo pacote no PyPI. A coluna OSV lista as vulnerabilidades",
        "publicadas; o repositório recebe as demais anomalias.",
        "",
        "| Item | Fabricante | Repositório | OSV |",
        "|---|---|---|---|",
    ]
    for item in items:
        supplier, url = SUPPLIER.get(item.name, ("—", ""))
        osv = f"https://osv.dev/list?ecosystem=PyPI&q={item.name}"
        lines.append(f"| `{item.name}` | {supplier} | <{url}> | [consultar]({osv}) |")

    lines += [
        "",
        "## Avaliação de impacto — preliminar",
        "",
        "**Rascunho de engenharia, não aprovado.** Para cada item relevante à segurança: o efeito",
        "de uma falha do item, os riscos do REG-04 a que ela pode contribuir e os requisitos que a",
        "contêm. A aprovação cabe ao responsável pelo gerenciamento de risco (ISO 14971).",
        "",
        "| Item | Efeito de uma falha | Riscos | Requisitos |",
        "|---|---|---|---|",
    ]
    for item in items:
        if item.safety_relevant and item.name in IMPACT:
            effect, risks, reqs = IMPACT[item.name]
            lines.append(f"| `{item.name}` | {effect} | {', '.join(risks)} | {', '.join(reqs)} |")

    lines += [
        "",
        "## Monitoramento de anomalias",
        "",
        "O workflow `.github/workflows/security.yml` executa `pip-audit` contra a",
        "base OSV a cada push e semanalmente, sobre o conjunto travado do `uv.lock`, e",
        "falha o build em vulnerabilidade não justificada (exceções com justificativa",
        "no próprio workflow). Uma vulnerabilidade em item marcado",
        "como relevante para a segurança abre avaliação de impacto obrigatória",
        "antes da próxima liberação (IEC 62304 §7.4).",
        "",
        "## Pendências",
        "",
        "- [ ] Revisar e aprovar a avaliação de impacto preliminar (responsável pelo risco)",
        "- [ ] Assinar o hash do conjunto congelado no registro de cada liberação",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="grava o documento")
    parser.add_argument("--check", action="store_true", help="falha se desatualizado")
    args = parser.parse_args()

    items = parse_dependencies()

    gaps = problems(items, locked_versions())
    if gaps:
        print(
            "ERRO: lista SOUP incompleta (IEC 62304 §5.3.3 e §8.1.2):\n  " + "\n  ".join(gaps),
            file=sys.stderr,
        )
        return 1

    content = render(items)

    if args.check:
        if not OUTPUT.exists():
            print(f"ERRO: {OUTPUT.relative_to(REPO)} não existe. Rode --write.", file=sys.stderr)
            return 1
        current = OUTPUT.read_text(encoding="utf-8")

        # Só o commit de origem é volátil: as versões vêm do uv.lock, então a tabela
        # inteira é comparada. (Até dez/2026 toda linha com "|" era ignorada e o
        # portão aprovava qualquer tabela.)
        def norm(text: str) -> list[str]:
            return [ln for ln in text.splitlines() if not ln.startswith("source_commit:")]

        if norm(current) != norm(content):
            print(
                f"ERRO: {OUTPUT.relative_to(REPO)} está desatualizada.\n"
                "Rode: python scripts/soup.py --write",
                file=sys.stderr,
            )
            return 1
        print("SOUP list atualizada.")
        return 0

    if args.write:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(content, encoding="utf-8")
        print(f"Gravado: {OUTPUT.relative_to(REPO)} ({len(items)} itens SOUP)")
        return 0

    print(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
