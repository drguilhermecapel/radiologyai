"""Acrescenta itens pré-especificados ao fim de ``evidence/measured/plan.yaml``.

Usado pelos scripts de conjuntos externos (``predict_xr_chestxdet.py``,
``predict_xr_tbx11k.py``). O plano é relido na hora; nenhum item existente é tocado
(o prefixo do arquivo fica byte a byte) e id repetido é erro. Outro agente pode editar
o plano ao mesmo tempo: a escrita é só um acréscimo ao texto lido imediatamente antes.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

PLAN = Path(__file__).resolve().parents[1] / "evidence" / "measured" / "plan.yaml"


class _NoAliasDumper(yaml.SafeDumper):
    """Sem âncoras/aliases: o plano é um arquivo único e âncoras repetidas colidiriam."""

    def ignore_aliases(self, data: Any) -> bool:  # noqa: ARG002 (assinatura do PyYAML)
        return True


def render_jobs(jobs: list[dict[str, Any]]) -> str:
    """YAML dos itens indentado como a lista ``jobs:`` do plano."""
    text = yaml.dump(jobs, Dumper=_NoAliasDumper, allow_unicode=True, sort_keys=False, width=100)
    return "".join(f"  {line}" if line.strip() else line for line in text.splitlines(True))


def append_jobs(jobs: list[dict[str, Any]], plan_path: Path, banner: str) -> int:
    """Acrescenta ``banner`` + itens ao fim do plano. 0 = ok, 2 = id já presente."""
    current = plan_path.read_text(encoding="utf-8")
    data = yaml.safe_load(current)
    existing = [j["id"] for j in data["jobs"]]
    clash = sorted(set(existing) & {j["id"] for j in jobs})
    if clash:
        print(f"ERRO: ids já no plano: {clash[:5]} ({len(clash)})", file=sys.stderr)
        return 2
    sep = "" if current.endswith("\n") else "\n"
    new = current + sep + banner + render_jobs(jobs)
    check = yaml.safe_load(new)
    if [j["id"] for j in check["jobs"][: len(existing)]] != existing:
        raise SystemExit("ERRO: o acréscimo alteraria itens existentes")
    if len(check["jobs"]) != len(existing) + len(jobs):
        raise SystemExit("ERRO: número de itens inesperado depois do acréscimo")
    plan_path.write_text(new, encoding="utf-8")
    print(f"{len(jobs)} itens acrescentados a {plan_path}")
    return 0


def ids_markdown(jobs: list[dict[str, Any]]) -> str:
    """Lista Markdown dos ids pendentes agrupada por conjunto (para o HONEST_STATUS)."""
    by_ds: dict[str, list[str]] = {}
    for j in jobs:
        if j["status"] == "pending":
            ds = j["id"].split("@", 1)[1].split("#", 1)[0]
            by_ds.setdefault(ds, []).append(j["id"])
    return "\n".join(
        f"- `{ds}` ({len(ids)}): " + ", ".join(f"`{i}`" for i in ids) for ds, ids in by_ds.items()
    )
