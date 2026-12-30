"""Liberação (REQ-206): só o que o CI aprovado do próprio commit produziu."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
SHA = "a" * 40
LOCK = b"version = 1\n"


@pytest.fixture
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "release_bundle", REPO / "scripts" / "release_bundle.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_bytes(LOCK)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "meu-pacote"\nversion = "1.2.0"\ndependencies = ["pydicom>=3"]\n'
        "[project.optional-dependencies]\n"
        'api = ["Uvicorn[standard]>=0.29"]\ntudo = ["meu-pacote[api]"]\ndev = ["pytest"]\n'
    )
    return root


@pytest.fixture
def artifacts(tmp_path: Path) -> Path:
    root = tmp_path / "artifacts"
    for python in ("3.11", "3.12", "3.13"):
        _report(root, python)
    (root / "dist").mkdir()
    for name in ("meu_pacote-1.2.0-py3-none-any.whl", "meu_pacote-1.2.0.tar.gz"):
        (root / "dist" / name).write_bytes(name.encode())
    _sbom(root, "pydicom", "uvicorn")
    return root


def _report(root: Path, python: str, changes: dict[str, object] | None = None) -> None:
    folder = root / f"verification-py{python}" / SHA
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "git_sha": SHA,
        "python": f"{python}.9",
        "approved": True,
        "uv_lock_sha256": hashlib.sha256(LOCK).hexdigest(),
    }
    (folder / "verification.json").write_text(json.dumps(report | (changes or {})))


def _sbom(root: Path, *names: str) -> None:
    (root / "sbom").mkdir(exist_ok=True)
    body = {"bomFormat": "CycloneDX", "components": [{"name": n} for n in names]}
    (root / "sbom" / "sbom.cdx.json").write_text(json.dumps(body))


@pytest.mark.requirement("REQ-206")
def test_complete_bundle_has_everything(script: ModuleType, repo: Path, artifacts: Path) -> None:
    files, reasons = script.collect("v1.2.0", SHA, artifacts, repo)
    assert reasons == []
    assert sorted(files) == [
        "meu_pacote-1.2.0-py3-none-any.whl",
        "meu_pacote-1.2.0.tar.gz",
        "sbom.cdx.json",
        "verification-py3.11.json",
        "verification-py3.12.json",
        "verification-py3.13.json",
    ]


@pytest.mark.requirement("REQ-206")
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"approved": False}, "verificação reprovada em Python 3.12"),
        ({"git_sha": "b" * 40}, "outro commit"),
        ({"uv_lock_sha256": "0"}, "outro uv.lock"),
        ({"python": "3.1.2"}, "rodou em 3.1.2"),
    ],
)
def test_bad_report_refuses(
    script: ModuleType, repo: Path, artifacts: Path, change: dict[str, object], reason: str
) -> None:
    _report(artifacts, "3.12", change)
    _, reasons = script.collect("v1.2.0", SHA, artifacts, repo)
    assert len(reasons) == 1
    assert reason in reasons[0]


@pytest.mark.requirement("REQ-206")
def test_missing_pieces_are_all_named(script: ModuleType, repo: Path, tmp_path: Path) -> None:
    empty = tmp_path / "vazio"
    empty.mkdir()
    files, reasons = script.collect("v9", SHA, empty, repo)
    assert files == {}
    text = "\n".join(reasons)
    for expected in ("'v9'", "3.11", "3.12", "3.13", "wheel", "sdist", "SBOM"):
        assert expected in text


@pytest.mark.requirement("REQ-206")
def test_sbom_of_the_test_environment_is_refused(
    script: ModuleType, repo: Path, artifacts: Path
) -> None:
    # Regressão: a SBOM saía do ambiente de testes e não listava as dependências do produto.
    _sbom(artifacts, "pydicom", "pytest")
    _, reasons = script.collect("v1.2.0", SHA, artifacts, repo)
    assert reasons == ["SBOM não lista dependências do produto: uvicorn"]


@pytest.mark.requirement("REQ-206")
def test_wheel_of_another_version_is_refused(
    script: ModuleType, repo: Path, artifacts: Path
) -> None:
    (artifacts / "dist" / "meu_pacote-1.2.0-py3-none-any.whl").rename(
        artifacts / "dist" / "meu_pacote-1.1.0-py3-none-any.whl"
    )
    _, reasons = script.collect("v1.2.0", SHA, artifacts, repo)
    assert len(reasons) == 1
    assert "wheel" in reasons[0]


@pytest.mark.requirement("REQ-206")
def test_main_writes_checksums_or_nothing(
    script: ModuleType,
    repo: Path,
    artifacts: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = script.collect
    monkeypatch.setattr(script, "collect", lambda *a: real(*a, repo))
    base = ["x", "--sha", SHA, "--artifacts", str(artifacts)]
    refused, out = tmp_path / "recusado", tmp_path / "ok"
    monkeypatch.setattr(sys, "argv", [*base, "--tag", "v3", "--out", str(refused)])
    assert script.main() == 1
    assert not refused.exists()

    monkeypatch.setattr(sys, "argv", [*base, "--tag", "v1.2.0", "--out", str(out)])
    assert script.main() == 0
    lines = (out / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 6
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
