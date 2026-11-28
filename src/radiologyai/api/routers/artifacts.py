"""Artefatos endereçados por conteúdo (exame, mapas de explicação PNG, máscaras NPZ).

Lista de PERMISSÃO por tipo (REQ-201), nunca de negação:

* ``input`` (o próprio exame des-identificado): quem lê análises;
* ``explanation`` / ``labelmap`` (saída de IA): regras do modo silencioso (REQ-195)
  e do nível — só é servido na visão padrão o artefato LIGADO a um achado A-C
  (:mod:`radiologyai.reporting.exposure`); o exploratório (nível D) exige papel com
  modo pesquisa (``research:view``);
* documentos de laudo (``report_*``) e qualquer outro tipo: 403 — laudo sai só
  pelas rotas de laudo, que conferem integridade, assinatura, suspensões e
  modo silencioso.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response

from radiologyai.api.deps import Principal, get_platform, perm, require
from radiologyai.api.routers.studies import _ERRORS
from radiologyai.api.shadow import AI_ARTIFACT_KINDS, block_ai
from radiologyai.persistence.models import Artifact
from radiologyai.persistence.security import Permission
from radiologyai.worker.runtime import Platform

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

router = APIRouter(tags=["artifacts"])

#: Tipos servidos por esta rota; o resto (inclusive ``report_*``) é recusado.
SERVED_KINDS = frozenset({"input"}) | AI_ARTIFACT_KINDS


def _linked_to_main_finding(session: Session, sha256: str, kind: str) -> bool:
    """O artefato de IA está ligado a um achado A-C (visão padrão) de alguma análise?"""
    from sqlalchemy import select

    from radiologyai.persistence.models import Analysis
    from radiologyai.reporting.exposure import main_exposure
    from radiologyai.reporting.service import load_result

    rows = session.execute(select(Analysis).where(Analysis.result_json.contains(sha256))).scalars()
    for row in rows:
        try:
            result = load_result(row)
        except Exception:  # noqa: BLE001 - resultado ilegível/adulterado nunca promove
            continue
        if kind == "explanation":
            referenced = {
                eid for f in result.findings if f.visibility == "main" for eid in f.explanation_ids
            }
            if any(e.map.sha256 == sha256 and e.id in referenced for e in result.explanations):
                return True
        else:
            exposed = main_exposure(result).segmentations
            if any(
                s.mask.sha256 == sha256 and i in exposed for i, s in enumerate(result.segmentations)
            ):
                return True
    return False


@router.get(
    "/artifacts/{sha256}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/png": {}, "application/x-npz": {}, "application/octet-stream": {}},
            "description": "Bytes conferidos contra o sha256 antes do envio.",
        },
        **_ERRORS,
    },
    openapi_extra=perm(Permission.ANALYSES_READ),
)
def artifact(
    principal: Annotated[Principal, Depends(require(Permission.ANALYSES_READ))],
    platform: Annotated[Platform, Depends(get_platform)],
    sha256: str = Path(pattern=r"^[0-9a-f]{64}$"),
) -> Response:
    """Artefato indexado (só os registrados no banco); hash conferido na leitura.

    Tipos permitidos: ``input``, ``explanation`` e ``labelmap`` (ver o módulo).
    Modo silencioso (REQ-195): saída de IA => 403 ``ShadowModeError`` para quem não
    tem ``shadow:view``. Artefato exploratório (sem achado A-C ligado) => 403 sem
    ``research:view``. Documento de laudo => 403 (use ``/reports/{id}/...``).
    """
    with platform.db.session() as session:
        row = session.get(Artifact, sha256)
        if row is None:
            raise HTTPException(status_code=404, detail="artefato inexistente")
        media = row.media_type
        kind = row.kind
        if kind not in SERVED_KINDS:
            raise HTTPException(
                status_code=403,
                detail=f"artefato do tipo {kind!r} não é servido aqui; documentos de laudo "
                "saem só pelas rotas /reports/{id}/pdf|sr|seg|fhir",
            )
    if kind in AI_ARTIFACT_KINDS:
        block_ai(
            platform, principal, action="artifact.read", subject_type="artifact", subject_id=sha256
        )
        if not principal.can(Permission.RESEARCH_MODE):
            with platform.db.session() as session:
                linked = _linked_to_main_finding(session, sha256, kind)
            if not linked:
                raise HTTPException(
                    status_code=403,
                    detail="artefato exploratório (sem achado A-C ligado) só no modo pesquisa",
                )
    data = platform.blobs.read(sha256)
    return Response(
        content=data,
        media_type=media,
        headers={"ETag": f'"{sha256}"', "Cache-Control": "private, max-age=31536000, immutable"},
    )
