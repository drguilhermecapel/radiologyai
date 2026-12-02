"""Sessões de pesquisa MRMC com acesso restrito ao caso em leitura."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import CursorResult, select, update
from sqlalchemy.orm import Session

from radiologyai.analysis.evidence_policy import HoldLookup, apply_hold
from radiologyai.api.deps import Principal, get_platform, perm, require
from radiologyai.api.routers.studies import _ERRORS, frame
from radiologyai.persistence.audit import append_event
from radiologyai.persistence.models import Analysis, MRMCAssignment, MRMCCase, Series, User, utcnow
from radiologyai.persistence.security import Permission, Role
from radiologyai.reporting.service import held_fn, load_result
from radiologyai.worker.runtime import Platform

router = APIRouter(prefix="/mrmc", tags=["mrmc"], responses=_ERRORS)

Reader = Annotated[Principal, Depends(require(Permission.MRMC_READ))]
Coordinator = Annotated[Principal, Depends(require(Permission.MRMC_MANAGE))]


def _study_platform(platform: Annotated[Platform, Depends(get_platform)]) -> Platform:
    if platform.settings.shadow_mode:
        raise HTTPException(409, "use uma instância separada do piloto silencioso")
    return platform


Runtime = Annotated[Platform, Depends(_study_platform)]
Arm = Literal["unaided", "aided", "sequential"]
Phase = Literal["unaided", "aided"]
OpaqueId = Annotated[str, Field(min_length=1, max_length=36)]


class CaseIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    series_id: OpaqueId
    analysis_id: OpaqueId


class AssignmentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reader_id: OpaqueId
    condition_id: Annotated[str, Field(min_length=1, max_length=120)]
    model_id: Annotated[str, Field(min_length=1, max_length=120)]
    label: Annotated[str, Field(min_length=1, max_length=120)]
    arm: Arm
    seed: Annotated[int, Field(ge=0, le=2**31 - 1)]
    confidence_max: Annotated[int, Field(ge=2, le=100)]
    cases: Annotated[list[CaseIn], Field(min_length=1, max_length=2000)]


class AssignmentOut(BaseModel):
    id: str
    condition_id: str
    confidence_max: int


class StudyAssist(BaseModel):
    raw_score: float | None = None
    score_kind: str | None = None
    decision: str
    evidence_level: str | None = None
    abstention_reason: str | None = None


class CaseOut(BaseModel):
    id: str
    case_number: int
    condition_id: str
    phase: Phase
    confidence_max: int
    frames: int
    assist: StudyAssist | None = None


class AnswerIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: Phase
    positive: bool
    confidence: Annotated[int, Field(ge=0, le=100, strict=True)]


def _record(
    session: Session,
    principal: Principal,
    event: str,
    assignment_id: str,
    payload: dict[str, Any],
) -> str:
    return append_event(
        None,
        f"mrmc.{event}",
        actor_id=principal.user_id,
        subject_type="mrmc_assignment",
        subject_id=assignment_id,
        payload=payload,
        session=session,
    )


def _snapshot(
    session: Session, body: AssignmentIn, item: CaseIn, held: HoldLookup
) -> tuple[dict[str, Any], dict[str, Any]]:
    series = session.get(Series, item.series_id)
    analysis = session.get(Analysis, item.analysis_id)
    if (
        series is None
        or analysis is None
        or analysis.study_id != series.study_id
        or analysis.state != "completed"
        or analysis.result_json is None
    ):
        raise HTTPException(422, "série e análise concluída devem pertencer ao mesmo exame")
    result = load_result(analysis)
    if result.input_sha256 != (series.content_sha256,) or [
        info.get("series_id") for info in analysis.inputs
    ] != [series.id]:
        raise HTTPException(422, "a série deve ser a única entrada da análise")
    provenances = [p for p in result.provenance if p.model_id == body.model_id]
    frozen: dict[str, Any] = {"code_version": analysis.code_version}
    assist = StudyAssist(decision="abstained", abstention_reason="no_matching_result")

    findings = [
        finding
        for finding in result.findings
        if finding.condition_id == body.condition_id
        and finding.label == body.label
        and result.provenance[finding.provenance_idx].model_id == body.model_id
    ]
    if len(provenances) > 1 or len(findings) > 1 or result.status == "failed":
        raise HTTPException(422, "análise falhou ou tem mais de uma saída correspondente")
    if provenances:
        p = provenances[0]
        if not p.weights_sha256:
            raise HTTPException(422, "pesos do modelo sem proveniência")
        frozen.update(
            model_version=p.model_version,
            model_code_version=p.code_version,
            weights=p.weights_sha256,
            manifest=p.manifest_sha256,
        )
    if findings:
        finding = findings[0]
        hold = held(finding.condition_id, body.model_id, finding.label)
        if hold is not None:
            finding = apply_hold(finding, hold)
        if finding.operating_points:
            frozen["operating_points"] = [
                point.model_dump(mode="json") for point in finding.operating_points
            ]
        assist = StudyAssist(
            raw_score=finding.raw_score,
            score_kind=finding.score_kind,
            decision=finding.decision,
            evidence_level=finding.evidence_level.value,
            abstention_reason=finding.abstention_reason,
        )
    return frozen, {
        "analysis_id": analysis.id,
        "result_digest": analysis.result_sha256,
        "assist": assist.model_dump(),
    }


@router.post("/assignments", status_code=201, openapi_extra=perm(Permission.MRMC_MANAGE))
def create_assignment(
    body: AssignmentIn, principal: Coordinator, platform: Runtime
) -> AssignmentOut:
    """Congela o lote e associa um braço do protocolo a um leitor."""
    case_ids = [item.series_id for item in body.cases]
    if len(set(case_ids)) != len(case_ids):
        raise HTTPException(422, "série repetida na sessão")
    ordered = sorted(
        body.cases,
        key=lambda item: hashlib.sha256(f"{body.seed}:{item.series_id}".encode()).digest(),
    )
    held = held_fn(platform)
    with platform.db.session() as session:
        reader = session.get(User, body.reader_id)
        if reader is None or not reader.active or reader.role != Role.MRMC_READER:
            raise HTTPException(422, "selecione um leitor MRMC ativo")
        frozen: dict[str, Any] = {}
        snapshots = []
        for item in ordered:
            values, snapshot = _snapshot(session, body, item, held)
            if any(key in frozen and frozen[key] != value for key, value in values.items()):
                raise HTTPException(422, "versão, pesos ou ponto de operação divergentes")
            frozen.update(values)
            snapshots.append(snapshot)
        if "weights" not in frozen:
            raise HTTPException(422, "inclua ao menos um caso com pesos do modelo congelados")
        row = MRMCAssignment(
            reader_id=body.reader_id,
            condition_id=body.condition_id,
            model_id=body.model_id,
            arm=body.arm,
            seed=body.seed,
            confidence_max=body.confidence_max,
            frozen={**frozen, "label": body.label},
        )
        session.add(row)
        session.flush()
        for position, (item, snapshot) in enumerate(zip(ordered, snapshots, strict=True)):
            session.add(
                MRMCCase(
                    assignment_id=row.id,
                    position=position,
                    series_id=item.series_id,
                    frozen_finding=snapshot,
                )
            )
        commitment = {
            "reader": row.reader_id,
            "arm": row.arm,
            "condition": row.condition_id,
            "model": row.model_id,
            "confidence_max": row.confidence_max,
            "seed": row.seed,
            "frozen": row.frozen,
            "cases": [
                (item.series_id, snapshot["result_digest"])
                for item, snapshot in zip(ordered, snapshots, strict=True)
            ],
        }
        digest = hashlib.sha256(json.dumps(commitment, sort_keys=True).encode()).hexdigest()
        _record(
            session,
            principal,
            "assigned",
            row.id,
            {"seed": body.seed, "cases": len(ordered), "assignment_digest": digest},
        )
        return _summary(row)


def _summary(row: MRMCAssignment) -> AssignmentOut:
    return AssignmentOut(
        id=row.id, condition_id=row.condition_id, confidence_max=row.confidence_max
    )


@router.get("/assignments", openapi_extra=perm(Permission.MRMC_READ))
def assignments(principal: Reader, platform: Runtime) -> list[AssignmentOut]:
    with platform.db.session() as session:
        rows = session.scalars(
            select(MRMCAssignment)
            .where(MRMCAssignment.reader_id == principal.user_id)
            .order_by(MRMCAssignment.id)
        )
        return [_summary(row) for row in rows]


def _assignment(session: Session, assignment_id: str) -> MRMCAssignment:
    row = session.get(MRMCAssignment, assignment_id)
    if row is None:
        raise HTTPException(404, "sessão inexistente")
    return row


def _current(
    session: Session, principal: Principal, assignment_id: str
) -> tuple[MRMCAssignment, MRMCCase | None]:
    row = _assignment(session, assignment_id)
    if row.reader_id != principal.user_id:
        raise HTTPException(404, "sessão inexistente")
    item = session.scalars(
        select(MRMCCase)
        .where(MRMCCase.assignment_id == row.id, MRMCCase.finished.is_(False))
        .order_by(MRMCCase.position)
        .limit(1)
    ).first()
    return row, item


def _phase(row: MRMCAssignment, item: MRMCCase) -> Phase:
    if row.arm == "aided" or (row.arm == "sequential" and item.unaided is not None):
        return "aided"
    return "unaided"


def _audit_details(row: MRMCAssignment, item: MRMCCase, phase: Phase) -> dict[str, Any]:
    return {
        "case": item.id,
        "order": item.position,
        "phase": phase,
        "condition": row.condition_id,
        "model": row.model_id,
        "frozen": row.frozen,
    }


@router.get("/assignments/{assignment_id}/current", openapi_extra=perm(Permission.MRMC_READ))
def current(
    assignment_id: str, principal: Reader, platform: Runtime, response: Response
) -> CaseOut | None:
    response.headers["Cache-Control"] = "no-store"
    with platform.db.session() as session:
        row, item = _current(session, principal, assignment_id)
        if item is None:
            return None
        series = session.get(Series, item.series_id)
        assert series is not None
        phase = _phase(row, item)
        assist = None
        if phase == "aided":
            assist = StudyAssist.model_validate(item.frozen_finding["assist"])
            _record(session, principal, "assist_shown", row.id, _audit_details(row, item, phase))
        return CaseOut(
            id=item.id,
            case_number=item.position + 1,
            condition_id=row.condition_id,
            phase=phase,
            confidence_max=row.confidence_max,
            frames=series.n_frames,
            assist=assist,
        )


@router.get(
    "/assignments/{assignment_id}/cases/{case_id}/frames/{index}",
    response_class=Response,
    openapi_extra=perm(Permission.MRMC_READ),
)
def case_frame(
    assignment_id: str, case_id: str, index: int, principal: Reader, platform: Runtime
) -> Response:
    with platform.db.session() as session:
        row, item = _current(session, principal, assignment_id)
        if item is None or item.id != case_id:
            raise HTTPException(404, "caso fora da posição atual")
        result = frame(principal, platform, item.series_id, index)
        phase = _phase(row, item)
        column = MRMCCase.aided_view_at if phase == "aided" else MRMCCase.first_view_at
        changed = session.execute(
            update(MRMCCase)
            .where(MRMCCase.id == item.id, column.is_(None), MRMCCase.finished.is_(False))
            .values({column.key: utcnow()})
        )
        if isinstance(changed, CursorResult) and changed.rowcount:
            _record(session, principal, "viewed", row.id, _audit_details(row, item, phase))
    result.headers["Cache-Control"] = "no-store"
    return result


@router.post(
    "/assignments/{assignment_id}/cases/{case_id}/answer",
    status_code=204,
    openapi_extra=perm(Permission.MRMC_READ),
)
def answer(
    assignment_id: str, case_id: str, body: AnswerIn, principal: Reader, platform: Runtime
) -> Response:
    with platform.db.session() as session:
        row, item = _current(session, principal, assignment_id)
        if item is None or item.id != case_id or _phase(row, item) != body.phase:
            raise HTTPException(409, "caso ou fase já encerrados")
        if body.confidence > row.confidence_max:
            raise HTTPException(422, "confiança fora da escala da sessão")
        aided = body.phase == "aided"
        viewed_at = item.aided_view_at if aided else item.first_view_at
        if viewed_at is None:
            raise HTTPException(409, "abra a imagem antes de responder")
        column = MRMCCase.aided if aided else MRMCCase.unaided
        payload = {
            "positive": body.positive,
            "confidence": body.confidence,
            "elapsed_ms": max(0, int((utcnow() - viewed_at).total_seconds() * 1000)),
        }
        finish = row.arm != "sequential" or aided
        changed = session.execute(
            update(MRMCCase)
            .where(MRMCCase.id == item.id, column.is_(None), MRMCCase.finished.is_(False))
            .values({column.key: payload, "finished": finish})
        )
        if not isinstance(changed, CursorResult) or changed.rowcount != 1:
            raise HTTPException(409, "resposta já registrada")
        _record(
            session,
            principal,
            "answered",
            row.id,
            {**_audit_details(row, item, body.phase), **payload},
        )
    return Response(status_code=204)


@router.get(
    "/assignments/{assignment_id}/export",
    response_class=Response,
    openapi_extra=perm(Permission.MRMC_MANAGE),
)
def export(assignment_id: str, principal: Coordinator, platform: Runtime) -> Response:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(
        ("reader", "case", "condition", "phase", "positive", "confidence", "elapsed_ms")
    )
    with platform.db.session() as session:
        row = _assignment(session, assignment_id)
        cases = session.scalars(
            select(MRMCCase).where(MRMCCase.assignment_id == row.id).order_by(MRMCCase.position)
        )
        for item in cases:
            for phase, recorded in (("unaided", item.unaided), ("aided", item.aided)):
                if recorded is not None:
                    writer.writerow(
                        (
                            row.reader_id,
                            item.series_id,
                            row.condition_id,
                            phase,
                            int(recorded["positive"]),
                            recorded["confidence"],
                            recorded["elapsed_ms"],
                        )
                    )
        content = buffer.getvalue().encode()
        digest = hashlib.sha256(content).hexdigest()
        _record(session, principal, "exported", row.id, {"export_digest": digest})
    return Response(
        content,
        media_type="text/csv",
        headers={"X-Content-SHA256": digest, "Cache-Control": "no-store"},
    )
