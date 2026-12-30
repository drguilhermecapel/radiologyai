#!/usr/bin/env python3
"""Relatório de verificação de um commit (IEC 62304 §5.7; REG-09 §5).

Lê o JUnit e a cobertura que o pytest produziu, roda os portões do projeto e grava
``verification.json`` com o que foi verificado, em qual commit e com qual ``uv.lock``.
Não corrige nem completa nada: teste ausente, portão reprovado ou árvore modificada
ficam escritos no relatório e o código de saída é 1.

Uso:
    pytest --junitxml=junit.xml --cov=radiologyai --cov-report=json:coverage.json
    python scripts/verification_report.py --junit junit.xml --coverage coverage.json \\
        --out artifacts/verification
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
MIN_COVERAGE = 85.0  # mesmo limite do ``--cov-fail-under`` do CI

GATES: dict[str, tuple[str, ...]] = {
    "honestidade": ("scripts/check_honesty.py",),
    "ledger de evidência": ("scripts/evidence_check_ledger.py",),
    "níveis de evidência": ("scripts/evidence_build_levels.py", "--check"),
    "cobertura de evidência": ("scripts/evidence_coverage.py", "--check"),
    "lista SOUP": ("scripts/soup.py", "--check"),
    "rastreabilidade": ("scripts/trace.py", "--check"),
}


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def read_junit(path: Path) -> dict[str, Any]:
    """Contagens do JUnit e a lista nominal do que falhou ou não rodou.

    Arquivo ausente ou ilegível (lint reprovado antes do pytest, pytest interrompido)
    devolve zero testes: o relatório sai reprovado, em vez de não existir.
    """
    out: dict[str, Any] = {"total": 0, "passed": 0, "failed": [], "skipped": []}
    # Arquivo produzido pelo pytest no mesmo job; não é entrada externa.
    try:
        root = ET.parse(path).getroot()  # noqa: S314
    except (OSError, ET.ParseError):
        return out
    for case in root.iter("testcase"):
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        out["total"] += 1
        if case.find("failure") is not None or case.find("error") is not None:
            out["failed"].append(name)
        elif (skip := case.find("skipped")) is not None:
            out["skipped"].append({"test": name, "reason": skip.get("message", "")})
        else:
            out["passed"] += 1
    return out


def read_coverage(path: Path) -> float | None:
    """Percentual total, ou ``None`` se o arquivo não existe ou está incompleto."""
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["totals"]["percent_covered"])
    except (OSError, ValueError, KeyError):
        return None


def run_gates() -> list[dict[str, Any]]:
    results = []
    for name, command in GATES.items():
        started = time.monotonic()
        done = subprocess.run(
            [sys.executable, *command], cwd=REPO, capture_output=True, text=True, check=False
        )
        text = (done.stdout + done.stderr).strip()
        results.append(
            {
                "gate": name,
                "command": " ".join(("python", *command)),
                "exit_code": done.returncode,
                "seconds": round(time.monotonic() - started, 2),
                "last_line": text.splitlines()[-1] if text else "",
            }
        )
    return results


def build(junit: Path, coverage: Path) -> dict[str, Any]:
    tests = read_junit(junit)
    percent = read_coverage(coverage)
    gates = run_gates()
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    reasons = []
    if not tests["total"]:
        reasons.append("nenhum teste no JUnit (ausente, ilegível ou vazio)")
    if tests["failed"]:
        reasons.append(f"{len(tests['failed'])} teste(s) reprovado(s)")
    if percent is None:
        reasons.append("cobertura não medida")
    elif percent < MIN_COVERAGE:
        reasons.append(f"cobertura {percent:.2f}% abaixo de {MIN_COVERAGE:.0f}%")
    reasons += [f"portão reprovado: {g['gate']}" for g in gates if g["exit_code"]]
    if dirty:
        reasons.append("árvore de trabalho modificada: o relatório não descreve o commit")
    lock = (REPO / "uv.lock").read_bytes().replace(b"\r\n", b"\n")
    return {
        "schema": 1,
        "git_sha": _git("rev-parse", "HEAD"),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "uv_lock_sha256": hashlib.sha256(lock).hexdigest(),
        "tests": tests,
        "coverage_percent": None if percent is None else round(percent, 2),
        "gates": gates,
        "approved": not reasons,
        "reasons": reasons,
        "scope": (
            "Verificação de software do commit. Não é validação clínica, e teste pulado "
            "não conta como verificação de requisito."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="diretório-pai de <git_sha>/")
    args = parser.parse_args()

    report = build(args.junit, args.coverage)
    target = args.out / report["git_sha"]
    target.mkdir(parents=True, exist_ok=True)
    (target / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.junit.is_file():
        (target / "junit.xml").write_bytes(args.junit.read_bytes())
    tests = report["tests"]
    print(
        f"{report['git_sha'][:12]}: {tests['passed']} aprovados, {len(tests['failed'])} "
        f"reprovados, {len(tests['skipped'])} pulados; "
        f"{sum(not g['exit_code'] for g in report['gates'])}/{len(report['gates'])} portões"
    )
    for reason in report["reasons"]:
        print(f"REPROVADO: {reason}", file=sys.stderr)
    return 0 if report["approved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
