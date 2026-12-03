"""Estudo de leitores cego ao padrão de referência, em instância de pesquisa."""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from radiologyai.analysis.evidence_policy import apply_hold
from radiologyai.analysis.types import Finding
from radiologyai.api.deps import Principal, get_platform, perm, require
from radiologyai.api.routers.studies import decoded, frame_headers
from radiologyai.api.shadow import shadow_on
from radiologyai.catalog.schema import EvidenceLevel
from radiologyai.interop.images import encode_frame
from radiologyai.persistence.audit import append_event
from radiologyai.persistence.models import (
    Analysis,
    MrmcSession,
    MrmcStudy,
    Series,
    User,
    new_id,
    utcnow,
)
from radiologyai.persistence.security import Permission, Role
from radiologyai.reporting.service import current_level_fn, held_fn, load_result
from radiologyai.worker.runtime import Platform

router = APIRouter(prefix="/mrmc", tags=["mrmc"])
Reader = Annotated[Principal, Depends(require(Permission.MRMC_READ))]
Manager = Annotated[Principal, Depends(require(Permission.MRMC_MANAGE))]
Runtime = Annotated[Platform, Depends(get_platform)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Phase = Literal["pre", "final"]


class StudyData(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Design(StudyData):
    condition_id: str = Field(min_length=1, max_length=128)
    model_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=128)
    manifest_sha256: Digest
    weights_sha256: dict[str, Digest] = Field(min_length=1)
    git_sha: str = Field(pattern=r"^[a-f0-9]{40}$")
    seed: int
    washout_hours: int = Field(ge=1, le=8760)
    assistance: Literal["concurrent", "sequential"]


class CaseInput(StudyData):
    case_id: UUID
    series_id: UUID
    analysis_id: UUID


class StudySetup(StudyData):
    study_id: UUID
    design: Design
    reader_ids: list[UUID] = Field(min_length=1)
    cases: list[CaseInput] = Field(min_length=2)


class Answer(StudyData):
    positive: bool = Field(strict=True)
    confidence: int = Field(ge=0, le=100, strict=True)


class SavedAnswer(Answer):
    elapsed_ms: int
    submitted_at: datetime


class Assistance(StudyData):
    decision: str
    raw_score: float | None
    score_kind: str | None
    abstention_reason: str | None


class Reading(StudyData):
    case_id: UUID
    series_id: UUID
    image_sha256: Digest
    result_sha256: Digest
    ai: Assistance
    assisted: bool = False
    opened_at: datetime | None = None
    frame_served_at: datetime | None = None
    ai_shown_at: datetime | None = None
    pre: SavedAnswer | None = None
    final: SavedAnswer | None = None


class SessionInfo(StudyData):
    id: UUID
    study_id: UUID
    condition_id: str
    period: int
    completed_cases: int
    total_cases: int
    available_at: datetime | None
    available: bool


class CaseView(StudyData):
    case_id: UUID
    position: int
    condition_id: str
    phase: Phase
    assistance: Assistance | None = None


class ProgressConflict(HTTPException):
    def __init__(self) -> None:
        super().__init__(409, "O progresso mudou. Atualize a sessão.")


def _enabled(platform: Platform) -> None:
    if shadow_on(platform):
        raise HTTPException(409, "Sessões MRMC indisponíveis durante o piloto silencioso.")


def _check_design(design: Design, platform: Platform) -> None:
    registry = platform.engine.registry
    if not registry.has(design.model_id):
        raise HTTPException(422, "O modelo do estudo deve constar no registro.")
    manifest = registry.manifest(design.model_id)
    if (
        manifest.status != "available"
        or not any(
            label.condition_id == design.condition_id and label.key == design.label
            for label in manifest.labels
        )
        or registry.manifest_sha256(design.model_id) != design.manifest_sha256
        or {weight.key: weight.sha256 for weight in manifest.weights} != design.weights_sha256
    ):
        raise HTTPException(
            422, "A proveniência do desenho deve coincidir com o modelo registrado."
        )
    level = current_level_fn(platform)(design.condition_id, design.model_id, design.label)
    if level is not EvidenceLevel.A:
        raise HTTPException(
            422, "O par condição–modelo deve estar em nível A na criação do estudo."
        )


def _freeze(
    case: CaseInput, design: Design, db: Session, platform: Platform
) -> tuple[Reading, str]:
    series = db.get(Series, str(case.series_id))
    analysis = db.get(Analysis, str(case.analysis_id))
    if (
        series is None
        or series.kind != "projection"
        or series.modality not in {"CR", "DX"}
        or series.view_position not in {"PA", "AP"}
        or analysis is None
        or analysis.study_id != series.study_id
        or analysis.exam_type != "cxr"
        or analysis.state != "completed"
        or analysis.result_sha256 is None
    ):
        raise HTTPException(422, "O caso exige RX frontal e análise concluída do mesmo estudo.")

    result = load_result(analysis)
    patient = series.study.patient_pseudo_id
    if not patient or series.content_sha256 not in result.input_sha256:
        raise HTTPException(
            422, "O caso exige ligação ao paciente codificado e à imagem analisada."
        )
    matches: list[Finding] = []
    for finding in result.findings:
        prov = result.provenance[finding.provenance_idx]
        if (
            finding.condition_id == design.condition_id
            and finding.label == design.label
            and prov.model_id == design.model_id
            and prov.manifest_sha256 == design.manifest_sha256
            and prov.weights_sha256 == design.weights_sha256
            and finding.image_idx < len(result.input_sha256)
            and result.input_sha256[finding.image_idx] == series.content_sha256
        ):
            matches.append(finding)
    if len(matches) == 1:
        finding = matches[0]
        hold = held_fn(platform)(design.condition_id, design.model_id, design.label)
        if hold is not None:
            finding = apply_hold(finding, hold)
        assistance = Assistance(
            decision=finding.decision,
            raw_score=finding.raw_score,
            score_kind=finding.score_kind,
            abstention_reason=finding.abstention_reason,
        )
    elif not matches and any(
        run.model_id == design.model_id and run.status == "abstained" for run in result.runs
    ):
        # O gate pode recusar o caso antes de carregar os pesos. A ausência de
        # número continua sendo uma saída explícita no braço assistido.
        assistance = Assistance(
            decision="abstained",
            raw_score=None,
            score_kind=None,
            abstention_reason="model_abstained",
        )
    else:
        raise HTTPException(422, "O caso deve ter uma única saída com a proveniência congelada.")
    return Reading(
        case_id=case.case_id,
        series_id=case.series_id,
        image_sha256=series.content_sha256,
        result_sha256=analysis.result_sha256,
        ai=assistance,
    ), patient


def _rank(seed: int, *parts: object) -> bytes:
    return hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()


@router.post("/studies", status_code=201, openapi_extra=perm(Permission.MRMC_MANAGE))
def create_study(body: StudySetup, manager: Manager, platform: Runtime) -> dict[str, UUID]:
    """Congela casos, modelo, desenho e ordem dos dois períodos antes da primeira leitura."""
    _enabled(platform)
    if len(set(body.reader_ids)) != len(body.reader_ids) or any(
        len({getattr(c, key) for c in body.cases}) != len(body.cases)
        for key in ("case_id", "series_id", "analysis_id")
    ):
        raise HTTPException(422, "Leitores e casos devem ser únicos.")
    _check_design(body.design, platform)
    try:
        with platform.db.session() as db:
            db.add(MrmcStudy(id=str(body.study_id)))
            db.flush()
            frozen = [_freeze(case, body.design, db, platform) for case in body.cases]
            if len({patient for _, patient in frozen}) != len(frozen):
                raise HTTPException(422, "Inclua somente um caso por paciente.")
            case_data = [case for case, _ in frozen]
            case_data.sort(key=lambda case: _rank(body.design.seed, "arms", case.series_id))
            for index, reader_id in enumerate(sorted(body.reader_ids)):
                user = db.get(User, str(reader_id))
                if user is None or not user.active or user.role != Role.STUDY_READER:
                    raise HTTPException(422, "A lista exige usuários ativos do papel study_reader.")
                reader_code = new_id()
                for period in (1, 2):
                    cases = [
                        case.model_copy(update={"assisted": (order + index + period) % 2 == 0})
                        for order, case in enumerate(case_data)
                    ]
                    cases.sort(
                        key=lambda case: _rank(body.design.seed, reader_id, period, case.series_id)
                    )
                    db.add(
                        MrmcSession(
                            study_id=str(body.study_id),
                            reader_id=str(reader_id),
                            reader_code=reader_code,
                            period=period,
                            design=body.design.model_dump(mode="json"),
                            cases=[case.model_dump(mode="json") for case in cases],
                        )
                    )
            db.flush()
            append_event(
                None,
                "mrmc.created",
                actor_id=manager.user_id,
                subject_type="mrmc_study",
                subject_id=str(body.study_id),
                payload={
                    **body.design.model_dump(mode="json"),
                    "cases": len(case_data),
                    "readers": len(body.reader_ids),
                },
                session=db,
            )
    except IntegrityError as exc:
        raise HTTPException(409, "O estudo já está registrado.") from exc
    return {"study_id": body.study_id}


def _available(row: MrmcSession, db: Session) -> tuple[bool, datetime | None]:
    if row.period == 1:
        return True, None
    first = db.scalars(
        select(MrmcSession).where(
            MrmcSession.study_id == row.study_id,
            MrmcSession.reader_id == row.reader_id,
            MrmcSession.period == 1,
        )
    ).one()
    if first.finished_at is None:
        return False, None
    available_at = first.finished_at + timedelta(
        hours=Design.model_validate(row.design).washout_hours
    )
    return utcnow() >= available_at, available_at


@router.get("/sessions", openapi_extra=perm(Permission.MRMC_READ))
def list_sessions(reader: Reader, platform: Runtime) -> list[SessionInfo]:
    _enabled(platform)
    with platform.db.session() as db:
        rows = db.scalars(
            select(MrmcSession)
            .where(MrmcSession.reader_id == reader.user_id)
            .order_by(MrmcSession.study_id, MrmcSession.period)
        ).all()
        output = []
        for row in rows:
            available, at = _available(row, db)
            output.append(
                SessionInfo(
                    id=UUID(row.id),
                    study_id=UUID(row.study_id),
                    condition_id=Design.model_validate(row.design).condition_id,
                    period=row.period,
                    completed_cases=row.position,
                    total_cases=len(row.cases),
                    available_at=at,
                    available=available,
                )
            )
        return output


def _own(db: Session, reader: Principal, session_id: UUID) -> MrmcSession:
    row = db.get(MrmcSession, str(session_id))
    if row is None or row.reader_id != reader.user_id:
        raise HTTPException(404, "Sessão inexistente.")
    if not _available(row, db)[0]:
        raise HTTPException(409, "Sessão ainda indisponível.")
    return row


def _audit(
    db: Session, row: MrmcSession, case: Reading, position: int, event: str, **details: object
) -> None:
    design = Design.model_validate(row.design)
    append_event(
        None,
        event,
        subject_type="mrmc_session",
        subject_id=row.id,
        payload={
            "reader_code": row.reader_code,
            "case_code": str(case.case_id),
            "period": row.period,
            "position": position + 1,
            "arm": "assisted" if case.assisted else "control",
            "condition_id": design.condition_id,
            "model_id": design.model_id,
            "label": design.label,
            "weights_sha256": design.weights_sha256,
            "manifest_sha256": design.manifest_sha256,
            "git_sha": design.git_sha,
            "result_sha256": case.result_sha256,
            **details,
        },
        session=db,
    )


def _save(db: Session, row: MrmcSession, case: Reading, *, advance: bool = False) -> None:
    cases = list(row.cases)
    cases[row.position] = case.model_dump(mode="json")
    position = row.position + int(advance)
    finished_at = utcnow() if position == len(cases) else None
    changed = db.execute(
        update(MrmcSession)
        .where(MrmcSession.id == row.id, MrmcSession.revision == row.revision)
        .values(
            cases=cases,
            revision=row.revision + 1,
            position=position,
            finished_at=finished_at,
        )
        .returning(MrmcSession.id)
        .execution_options(synchronize_session=False)
    ).scalar_one_or_none()
    if changed is None:
        raise ProgressConflict()


@router.post("/sessions/{session_id}/current", openapi_extra=perm(Permission.MRMC_READ))
def current(session_id: UUID, reader: Reader, platform: Runtime) -> CaseView | None:
    _enabled(platform)
    with platform.db.session() as db:
        row = _own(db, reader, session_id)
        if row.position == len(row.cases):
            return None
        case = Reading.model_validate(row.cases[row.position])
        design = Design.model_validate(row.design)
        pre = case.assisted and design.assistance == "sequential" and case.pre is None
        show = case.assisted and not pre
        if (
            show
            and case.ai.decision not in {"abstained", "score_only"}
            and held_fn(platform)(design.condition_id, design.model_id, design.label) is not None
        ):
            raise HTTPException(409, "A decisão congelada foi suspensa. Consulte a coordenação.")
        now = utcnow()
        case = case.model_copy(
            update={
                "opened_at": case.opened_at or now,
                "ai_shown_at": case.ai_shown_at or now if show else None,
            }
        )
        _save(db, row, case)
        _audit(db, row, case, row.position, "mrmc.case_presented", ai_visible=show)
        return CaseView(
            case_id=case.case_id,
            position=row.position + 1,
            condition_id=design.condition_id,
            phase="pre" if pre else "final",
            assistance=case.ai if show else None,
        )


@router.get(
    "/sessions/{session_id}/cases/{case_id}/frame",
    response_class=Response,
    responses={200: {"content": {"application/octet-stream": {}}}},
    openapi_extra=perm(Permission.MRMC_READ),
)
def read_frame(session_id: UUID, case_id: UUID, reader: Reader, platform: Runtime) -> Response:
    _enabled(platform)
    with platform.db.session() as db:
        row = _own(db, reader, session_id)
        if row.position == len(row.cases):
            raise HTTPException(404, "Caso indisponível.")
        case = Reading.model_validate(row.cases[row.position])
        if case.case_id != case_id or case.opened_at is None:
            raise HTTPException(404, "Caso indisponível.")
        image = decoded(platform, str(case.series_id))
        if image.sha256 != case.image_sha256:
            raise HTTPException(409, "A imagem diverge da versão congelada.")
        data = encode_frame(image, 0, platform.settings.frames_hard_cap)
        case = case.model_copy(update={"frame_served_at": case.frame_served_at or utcnow()})
        _save(db, row, case)
        _audit(db, row, case, row.position, "mrmc.frame_served")
    return Response(
        content=data.data,
        media_type="application/octet-stream",
        headers=frame_headers(data, 0, 1),
    )


@router.put(
    "/sessions/{session_id}/cases/{case_id}/responses/{phase}",
    openapi_extra=perm(Permission.MRMC_READ),
)
def respond(
    session_id: UUID, case_id: UUID, phase: Phase, body: Answer, reader: Reader, platform: Runtime
) -> SavedAnswer:
    _enabled(platform)
    with platform.db.session() as db:
        row = _own(db, reader, session_id)
        match = next(
            (
                (index, entry)
                for index, entry in enumerate(row.cases)
                if entry["case_id"] == str(case_id)
            ),
            None,
        )
        if match is None:
            raise HTTPException(404, "Caso inexistente.")
        position, entry = match
        case = Reading.model_validate(entry)
        old = _saved_answer(case, phase, body)
        if old is not None:
            return old
        design = Design.model_validate(row.design)
        pre_required = case.assisted and design.assistance == "sequential"
        if position != row.position or case.frame_served_at is None:
            raise HTTPException(409, "A resposta exige a imagem do caso atual.")
        if phase == "pre" and not pre_required:
            raise HTTPException(409, "Este caso não tem etapa pré-IA.")
        if phase == "final" and case.assisted and case.ai_shown_at is None:
            raise HTTPException(409, "A assistência precisa ser exibida antes da resposta final.")

        now = utcnow()
        start = case.frame_served_at
        if phase == "final" and pre_required and case.ai_shown_at is not None:
            start = case.ai_shown_at
        answer = SavedAnswer(
            **body.model_dump(),
            submitted_at=now,
            elapsed_ms=max(0, int((now - start).total_seconds() * 1000)),
        )
        try:
            _save(db, row, case.model_copy(update={phase: answer}), advance=phase == "final")
        except ProgressConflict:
            db.rollback()
            updated = _own(db, reader, session_id)
            saved = _saved_answer(Reading.model_validate(updated.cases[position]), phase, body)
            if saved is None:
                raise
            return saved
        _audit(
            db,
            row,
            case,
            position,
            "mrmc.response_saved",
            phase=phase,
            **answer.model_dump(mode="json"),
        )
        return answer


def _saved_answer(case: Reading, phase: Phase, body: Answer) -> SavedAnswer | None:
    saved = case.pre if phase == "pre" else case.final
    if saved is not None and (
        saved.positive != body.positive or saved.confidence != body.confidence
    ):
        raise HTTPException(409, "Resposta já registrada.")
    return saved


@router.get(
    "/studies/{study_id}/export",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}}},
    openapi_extra=perm(Permission.MRMC_MANAGE),
)
def export_csv(study_id: UUID, manager: Manager, platform: Runtime) -> Response:
    _enabled(platform)
    buffer = io.StringIO()
    columns = (
        "reader_code",
        "case_code",
        "period",
        "position",
        "arm",
        "phase",
        "positive",
        "confidence",
        "elapsed_ms",
    )
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    count = 0
    with platform.db.session() as db:
        rows = db.scalars(
            select(MrmcSession)
            .where(MrmcSession.study_id == str(study_id))
            .order_by(MrmcSession.reader_code, MrmcSession.period)
        ).all()
        if not rows:
            raise HTTPException(404, "Estudo inexistente.")
        for row in rows:
            for index, case_data in enumerate(row.cases, 1):
                case = Reading.model_validate(case_data)
                for phase, answer in (("pre", case.pre), ("final", case.final)):
                    if answer is not None:
                        writer.writerow(
                            (
                                row.reader_code,
                                case.case_id,
                                row.period,
                                index,
                                "assisted" if case.assisted else "control",
                                phase,
                                int(answer.positive),
                                answer.confidence,
                                answer.elapsed_ms,
                            )
                        )
                        count += 1
        data = buffer.getvalue().encode()
        digest = hashlib.sha256(data).hexdigest()
        append_event(
            None,
            "mrmc.exported",
            actor_id=manager.user_id,
            subject_type="mrmc_study",
            subject_id=str(study_id),
            payload={"csv_sha256": digest, "rows": count},
            session=db,
        )
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="mrmc-export.csv"',
            "X-Content-SHA256": digest,
        },
    )
