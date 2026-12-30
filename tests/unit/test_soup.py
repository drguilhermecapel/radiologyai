"""Lista SOUP (REG-08): o portão compara a tabela inteira, com versões do uv.lock.

Até dez/2026 o ``--check`` ignorava toda linha com ``|`` — a tabela inteira — e as
versões vinham do ambiente de quem gerava. O portão aprovava qualquer tabela.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def soup() -> ModuleType:
    spec = importlib.util.spec_from_file_location("soup_script", REPO / "scripts" / "soup.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _check(soup: ModuleType, monkeypatch: pytest.MonkeyPatch, text: str, tmp_path: Path) -> int:
    items = soup.parse_dependencies()
    doc = tmp_path / "08-soup-list.md"
    doc.write_text(text, encoding="utf-8")
    monkeypatch.setattr(soup, "REPO", tmp_path)
    monkeypatch.setattr(soup, "OUTPUT", doc)
    monkeypatch.setattr(sys, "argv", ["soup.py", "--check"])
    monkeypatch.setattr(soup, "parse_dependencies", lambda: items)
    return int(soup.main())


def test_every_item_is_complete(soup: ModuleType) -> None:
    assert soup.problems(soup.parse_dependencies(), soup.locked_versions()) == []


def test_missing_supplier_impact_and_unknown_risk_are_reported(
    soup: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(soup.SUPPLIER, "httpx")
    monkeypatch.delitem(soup.IMPACT, "torch")
    monkeypatch.setitem(soup.IMPACT, "numpy", ("x", ("RISK-999",), ("REQ-999",)))
    gaps = "\n".join(soup.problems(soup.parse_dependencies(), soup.locked_versions()))
    assert "httpx: sem fabricante" in gaps
    assert "torch: relevante à segurança sem avaliação" in gaps
    assert "RISK-999 não existe" in gaps
    assert "REQ-999 não existe" in gaps


def test_check_accepts_only_the_generated_table(
    soup: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    text = soup.OUTPUT.read_text(encoding="utf-8")
    assert _check(soup, monkeypatch, text, tmp_path) == 0


def test_check_rejects_a_tampered_version_in_the_table(
    soup: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    text = soup.OUTPUT.read_text(encoding="utf-8")
    version = soup.locked_versions()["pydicom"]
    tampered = text.replace(
        f"| {version} | core | **sim** | Parsing", "| 0.0.1 | core | **sim** | Parsing"
    )
    assert tampered != text
    assert _check(soup, monkeypatch, tampered, tmp_path) == 1


def test_versions_come_from_the_lockfile(soup: ModuleType) -> None:
    versions = soup.locked_versions()
    rows = re.findall(
        r"^\| `([^`]+)` \| `[^`]+` \| ([^|]+) \|", soup.OUTPUT.read_text("utf-8"), re.M
    )
    assert len(rows) == len(soup.parse_dependencies())
    assert all(versions[name] == shown for name, shown in rows)


def test_workflows_never_relock_silently() -> None:
    # Sem `--locked` o runner refaz o uv.lock e audita versões que não foram commitadas.
    offenders = [
        f"{path.name}: {line.strip()}"
        for path in sorted((REPO / ".github" / "workflows").glob("*.yml"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if re.search(r"\buv sync\b", line)
        and not line.lstrip().startswith("#")
        and "--locked" not in line
    ]
    assert offenders == []
