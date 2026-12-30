"""Relatório de verificação por commit (REG-09 §5): registra a falha, nunca a esconde."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]

PASS = '<testcase classname="t" name="a"/>'
SKIP = '<testcase classname="t" name="b"><skipped message="sem pesos"/></testcase>'
FAIL = '<testcase classname="t" name="c"><failure message="x"/></testcase>'
ERROR = '<testcase classname="t" name="d"><error message="x"/></testcase>'


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = REPO / "scripts" / "verification_report.py"
    spec = importlib.util.spec_from_file_location("verification_report", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "GATES", {"ok": ("-c", "print('ok')")})
    answers = {"rev-parse": "a" * 40, "status": ""}
    monkeypatch.setattr(module, "_git", lambda *args: answers[args[0]])
    return module


def _report(script: ModuleType, tmp_path: Path, *cases: str, percent: float = 90.0) -> dict:
    junit = tmp_path / "junit.xml"
    junit.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({"totals": {"percent_covered": percent}}))
    return script.build(junit, coverage)


def test_approved_lists_skipped_tests_with_reason(script: ModuleType, tmp_path: Path) -> None:
    report = _report(script, tmp_path, PASS, SKIP)
    assert report["approved"]
    assert report["tests"]["passed"] == 1
    assert report["tests"]["skipped"] == [{"test": "t::b", "reason": "sem pesos"}]


@pytest.mark.parametrize("bad", [FAIL, ERROR])
def test_failed_test_reproves(script: ModuleType, tmp_path: Path, bad: str) -> None:
    report = _report(script, tmp_path, PASS, bad)
    assert not report["approved"]
    assert len(report["tests"]["failed"]) == 1


def test_no_tests_low_coverage_and_failed_gate_reprove(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "GATES", {"ruim": ("-c", "raise SystemExit(3)")})
    reasons = " | ".join(_report(script, tmp_path, percent=10.0)["reasons"])
    assert "nenhum teste" in reasons
    assert "cobertura 10.00%" in reasons
    assert "portão reprovado: ruim" in reasons


@pytest.mark.parametrize("content", [None, "<testsuites><cortado"])
def test_missing_or_broken_artifacts_still_write_a_reproved_report(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str | None
) -> None:
    # Lint reprovado antes do pytest: o CI roda este passo sem JUnit nem cobertura.
    junit, coverage, out = tmp_path / "j.xml", tmp_path / "c.json", tmp_path / "out"
    if content is not None:
        junit.write_text(content)
        coverage.write_text("{")
    argv = ["x", "--junit", str(junit), "--coverage", str(coverage), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    assert script.main() == 1
    report = json.loads((out / ("a" * 40) / "verification.json").read_text(encoding="utf-8"))
    assert not report["approved"]
    assert report["coverage_percent"] is None
    assert {"cobertura não medida"} < set(report["reasons"])


def test_modified_tree_is_not_the_commit(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "_git", lambda *a: " M src/x.py" if a[0] == "status" else "a" * 40)
    assert "árvore de trabalho modificada" in _report(script, tmp_path, PASS)["reasons"][0]


def test_gates_match_the_ci_workflow() -> None:
    spec = importlib.util.spec_from_file_location(
        "verification_report_real", REPO / "scripts" / "verification_report.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert [c for c in module.GATES.values() if " ".join(c) not in ci] == []
