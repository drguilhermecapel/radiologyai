"""Métricas de desempenho — servidas de artefatos medidos, nunca fabricadas."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from radiologyai.api.deps import PUBLIC, perm
from radiologyai.api.schemas import MetricsOut

router = APIRouter(tags=["metrics"])

#: O número servido aqui é medição de uma execução; o nível de evidência mora no catálogo.
EVIDENCE_NOTE = (
    "Medição de uma única execução de avaliação (artifacts/eval); NÃO é nível de evidência "
    "nem validação clínica. O nível de cada (condição, modelo, rótulo) — que decide se um "
    "achado é exibido — está no catálogo, com os registros de evidence/."
)
EVIDENCE_LEVELS_URL = "/api/v1/catalog"


def _run_time(path: Path) -> tuple[int, str, str]:
    """Chave de ordenação por ``timestamp_utc`` do próprio metrics.json (não pelo nome)."""
    from datetime import UTC, datetime

    try:
        stamp = str(json.loads(path.read_text(encoding="utf-8")).get("timestamp_utc") or "")
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        parsed = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
        return 1, parsed.isoformat(), path.parent.name
    except (OSError, ValueError, AttributeError):
        return 0, "", path.parent.name  # sem horário legível: nunca vence um com horário


@router.get("/metrics", response_model=MetricsOut, openapi_extra=perm(PUBLIC))
def metrics(request: Request) -> MetricsOut:
    """Métricas medidas, lidas de ``artifacts/eval/``.

    Quando não há artefato, devolve ``measured: false`` — e não um número.
    O ``/api/v1/metrics`` do v1 fabricava ``clinical_metrics`` a partir de
    ``y_true = np.array([1])  # Mock ground truth`` a cada requisição.
    """
    root = Path(request.app.state.artifacts_dir)
    runs = sorted(root.glob("*/metrics.json")) if root.is_dir() else []
    if not runs:
        return MetricsOut(
            measured=False,
            reason=(
                f"Nenhum artefato de avaliação em {root}. "
                "Nenhum desempenho foi medido, portanto nenhum é reportado."
            ),
            how_to_produce="radiologyai evaluate --card <id> --manifest <csv> --data-root <dir>",
        )
    # A execução mais recente pelo horário gravado nela; o nome do diretório começa
    # pelo id do modelo e não ordena no tempo.
    latest = json.loads(max(runs, key=_run_time).read_text(encoding="utf-8"))
    return MetricsOut(
        measured=True,
        run_id=latest["run_id"],
        model=latest["model"]["card_id"],
        dataset=latest["dataset"]["name"],
        external_to_training_data=latest["dataset"]["external_to_training_data"],
        macro_auroc=latest["macro_auroc"],
        per_label=latest["per_label"],
        not_evaluated=latest["not_evaluated"],
        subgroups=latest["subgroups"],
        limitations=latest["limitations"],
        provenance=latest["environment"],
        timestamp_utc=latest.get("timestamp_utc"),
        evidence_note=EVIDENCE_NOTE,
        evidence_levels_url=EVIDENCE_LEVELS_URL,
    )


@router.get("/metrics/runs", response_model=list[str], openapi_extra=perm(PUBLIC))
def runs(request: Request) -> list[str]:
    """Todos os run_ids disponíveis."""
    root = Path(request.app.state.artifacts_dir)
    if not root.is_dir():
        raise HTTPException(status_code=404, detail=f"{root} não existe")
    return sorted(p.parent.name for p in root.glob("*/metrics.json"))
