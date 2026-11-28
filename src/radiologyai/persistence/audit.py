"""Trilha de auditoria no banco: append-only, encadeada por hash.

Porta para o banco a semântica de :mod:`radiologyai.audit.trail` (REQ-070,
REQ-071): cada evento carrega o hash do anterior; alterar, remover ou
reordenar um evento passado invalida a cadeia a partir dele, e
:func:`verify_chain` aponta a posição exata.

* O hash cobre ``seq``, horário, evento, ator, sujeito, carga e ``prev_hash``
  em JSON canônico (chaves ordenadas, sem espaços). Esquemas (coluna
  ``hash_scheme``, REQ-196):

  - ``hmac-sha256-v2`` (eventos novos quando há chave de servidor): HMAC-SHA256
    com subchave derivada da chave do servidor (fora do banco), cobrindo também
    o próprio ``hash_scheme``. Quem só tem acesso ao banco não consegue forjar
    nem reescrever um evento com hash válido.
  - ``sha256-v1`` (legado; e eventos gravados sem chave de servidor): sha256
    sem chave — o mesmo esquema da trilha em arquivo. Cadeias antigas continuam
    verificando. Um evento v1 DEPOIS de um v2 reprova a verificação (rebaixamento).
* ``prev_hash`` é ``UNIQUE``: dois processos que tentem estender o mesmo elo
  não produzem bifurcação; um deles falha e tenta de novo.
* A carga NUNCA contém identificador direto de paciente nem pixel; só ids
  opacos, hashes e decisões. :func:`append_event` recusa chaves suspeitas.
* A cabeça da cadeia é ancorada FORA do banco: a cada evento confirmado, uma
  linha ``{seq, record_hash}`` com HMAC da chave do servidor é acrescentada a um
  arquivo de checkpoints. :func:`verify_chain` confere TODAS as linhas contra o
  evento do banco na mesma ``seq`` (apagar, truncar e regravar, ou reescrever
  eventos deixa de passar), reprova ``seq`` repetida com hashes diferentes e
  reprova arquivo ausente/vazio com âncora configurada e banco não vazio.
* Ação e auditoria são ATÔMICAS: com ``session=``, o evento entra na MESMA
  transação da mudança de estado (assinatura, revisão, papel...), com a cabeça
  da cadeia lida sob trava de escrita do banco; ou as duas gravam, ou nenhuma.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import weakref
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from radiologyai.audit.trail import GENESIS_HASH, AuditError

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine
    from sqlalchemy.orm import Session

    from radiologyai.persistence.config import PlatformSettings
    from radiologyai.persistence.db import Database
    from radiologyai.persistence.models import AuditEvent

__all__ = [
    "HASH_SCHEME_HMAC",
    "HASH_SCHEME_LEGACY",
    "AnchorConfig",
    "ChainStatus",
    "append_event",
    "canonical_hash",
    "configure_anchor",
    "configure_from_settings",
    "read_anchor",
    "read_anchors",
    "record_hash",
    "verify_chain",
]

_LOCK = threading.Lock()

#: Esquema legado: sha256 sem chave do JSON canônico (cadeias anteriores ao REQ-196).
HASH_SCHEME_LEGACY = "sha256-v1"
#: Esquema atual: HMAC-SHA256 com subchave da chave do servidor (REQ-196).
HASH_SCHEME_HMAC = "hmac-sha256-v2"
_RECORD_KEY_DOMAIN = b"radiologyai:audit-record:v2"
_FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {"patientname", "patient_name", "patientid", "patient_id", "patientbirthdate", "pixeldata"}
)


@dataclass(frozen=True, slots=True)
class AnchorConfig:
    """Arquivo de checkpoints da cabeça da cadeia (fora do banco) e a chave do HMAC."""

    path: Path
    key: bytes


_ANCHORS: weakref.WeakKeyDictionary[Any, AnchorConfig] = weakref.WeakKeyDictionary()


def configure_anchor(db: Database, path: Path, key: bytes) -> None:
    """Liga a ancoragem externa para os eventos gravados neste banco."""
    _ANCHORS[db.engine] = AnchorConfig(Path(path), key)


def configure_from_settings(db: Database, settings: PlatformSettings) -> None:
    """Âncora + chave do HMAC a partir de ``MEDAI_*`` (API, worker e CLI usam a MESMA).

    Sem chave de servidor, nada é configurado (eventos ``sha256-v1``, sem âncora).
    """
    from radiologyai.persistence.config import server_key

    key = server_key(settings)
    if key is not None:
        configure_anchor(
            db, settings.audit_anchor_path or settings.store_dir / "audit-anchor.jsonl", key
        )


def _anchor_for(bind: Engine | Any) -> AnchorConfig | None:
    engine = getattr(bind, "engine", bind)
    return _ANCHORS.get(engine)


def _anchor_line(cfg: AnchorConfig, seq: int, record_hash: str) -> bytes:
    body = {"seq": seq, "record_hash": record_hash}
    mac = hmac.new(cfg.key, json.dumps(body, sort_keys=True).encode(), hashlib.sha256)
    return (json.dumps({**body, "mac": mac.hexdigest()}, sort_keys=True) + "\n").encode()


def _write_anchor(cfg: AnchorConfig, seq: int, record_hash: str) -> None:
    """Acrescenta um checkpoint (escrita única com O_APPEND: linhas não se misturam)."""
    cfg.path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(cfg.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, _anchor_line(cfg, seq, record_hash))
    finally:
        os.close(fd)


def read_anchors(cfg: AnchorConfig) -> dict[int, str] | None:
    """Todos os checkpoints ``{seq: record_hash}``; ``None`` sem arquivo.

    Raises:
        AuditError: linha ilegível, HMAC inválido (arquivo adulterado) ou a mesma
            ``seq`` registrada com hashes diferentes.
    """
    if not cfg.path.is_file():
        return None
    out: dict[int, str] = {}
    for n, raw in enumerate(cfg.path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
            seq, record_hash, mac = int(item["seq"]), str(item["record_hash"]), str(item["mac"])
        except (ValueError, KeyError, TypeError) as exc:
            raise AuditError(f"checkpoint externo ilegível na linha {n}") from exc
        expected = json.loads(_anchor_line(cfg, seq, record_hash))["mac"]
        if not hmac.compare_digest(expected, mac):
            raise AuditError(f"checkpoint externo com HMAC inválido na linha {n}")
        if out.get(seq, record_hash) != record_hash:
            raise AuditError(
                f"checkpoint externo registra o evento {seq} com hashes diferentes (linha {n})"
            )
        out[seq] = record_hash
    return out


def read_anchor(cfg: AnchorConfig) -> tuple[int, str] | None:
    """Último checkpoint válido ``(seq, record_hash)``; ``None`` sem arquivo ou vazio.

    Raises:
        AuditError: ver :func:`read_anchors`.
    """
    anchors = read_anchors(cfg)
    if not anchors:
        return None
    seq = max(anchors)
    return seq, anchors[seq]


def canonical_hash(fields: dict[str, Any]) -> str:
    """sha256 do JSON canônico (chaves ordenadas, separadores compactos, UTF-8)."""
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _record_key(key: bytes) -> bytes:
    return hmac.new(key, _RECORD_KEY_DOMAIN, hashlib.sha256).digest()


def record_hash(fields: dict[str, Any], scheme: str, key: bytes | None) -> str:
    """Hash do evento no esquema ``scheme`` (ver o módulo).

    Raises:
        AuditError: esquema desconhecido, ou HMAC sem chave de servidor.
    """
    if scheme == HASH_SCHEME_LEGACY:
        return canonical_hash(fields)
    if scheme == HASH_SCHEME_HMAC:
        if key is None:
            raise AuditError("evento com HMAC: verificação exige a chave do servidor")
        body = {**fields, "hash_scheme": scheme}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hmac.new(_record_key(key), canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    raise AuditError(f"esquema de hash de auditoria desconhecido: {scheme!r}")


def _fields(event: AuditEvent) -> dict[str, Any]:
    return {
        "seq": event.seq,
        "timestamp_utc": event.timestamp_utc,
        "event": event.event,
        "actor_id": event.actor_id,
        "actor_username": event.actor_username,
        "subject_type": event.subject_type,
        "subject_id": event.subject_id,
        "payload": json.loads(event.payload_json),
        "prev_hash": event.prev_hash,
    }


def _check_payload(payload: dict[str, Any]) -> None:
    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, sub in value.items():
                if str(key).replace("-", "_").lower() in _FORBIDDEN_PAYLOAD_KEYS:
                    raise AuditError(f"carga de auditoria não pode conter {key!r} (dado pessoal)")
                walk(sub)
        elif isinstance(value, (list, tuple)):
            for sub in value:
                walk(sub)

    walk(payload)


_ADVISORY_KEY = 0x52414441  # "RADA": trava consultiva da cabeça da cadeia (Postgres)


def _lock_chain(session: Session) -> None:
    """Trava de escrita da cabeça da cadeia até o fim da transação da sessão.

    Postgres: trava consultiva de transação. SQLite: um ``UPDATE`` nulo abre a
    transação de escrita (trava RESERVED), de modo que nenhum outro processo
    grava entre a leitura da cabeça e o ``COMMIT``.
    """
    from sqlalchemy import text

    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _ADVISORY_KEY})
    elif dialect == "sqlite":
        session.execute(text("UPDATE audit_events SET seq = seq WHERE 1 = 0"))


def _append_in(
    session: Session,
    event: str,
    payload_json: str,
    *,
    actor_id: str | None,
    actor_username: str | None,
    subject_type: str | None,
    subject_id: str | None,
) -> str:
    from sqlalchemy import select

    from radiologyai.persistence.models import AuditEvent

    _lock_chain(session)
    last = session.execute(
        select(AuditEvent).order_by(AuditEvent.seq.desc()).limit(1)
    ).scalar_one_or_none()
    row = AuditEvent(
        seq=1 if last is None else last.seq + 1,
        timestamp_utc=datetime.now(UTC).isoformat(),
        event=event,
        actor_id=actor_id,
        actor_username=actor_username,
        subject_type=subject_type,
        subject_id=subject_id,
        payload_json=payload_json,
        prev_hash=GENESIS_HASH if last is None else last.record_hash,
        record_hash="",
    )
    anchor = _anchor_for(session.get_bind())
    row.hash_scheme = HASH_SCHEME_LEGACY if anchor is None else HASH_SCHEME_HMAC
    row.record_hash = record_hash(
        _fields(row), row.hash_scheme, None if anchor is None else anchor.key
    )
    session.add(row)
    session.flush()
    if anchor is not None:
        from sqlalchemy import event as sa_event

        seq, digest = row.seq, row.record_hash

        def _on_commit(_session: Session) -> None:
            _write_anchor(anchor, seq, digest)

        sa_event.listen(session, "after_commit", _on_commit, once=True)
    return row.record_hash


def append_event(
    db: Database | None,
    event: str,
    *,
    actor_id: str | None = None,
    actor_username: str | None = None,
    subject_type: str | None = None,
    subject_id: str | None = None,
    payload: dict[str, Any] | None = None,
    retries: int = 5,
    session: Session | None = None,
) -> str:
    """Acrescenta um evento; devolve o ``record_hash``.

    Com ``session``, o evento entra na transação dessa sessão (atômico com a
    ação que ela grava; disputa da cadeia aborta a transação inteira). Sem
    ``session``, abre uma transação própria e tenta de novo em disputa.

    Raises:
        AuditError: carga com dado pessoal ou cadeia disputada além de ``retries``.
        sqlalchemy.exc.IntegrityError: com ``session``, elo disputado (a
            transação do chamador é desfeita).
    """
    from sqlalchemy.exc import IntegrityError

    body = payload or {}
    _check_payload(body)
    payload_json = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    fields: dict[str, Any] = {
        "actor_id": actor_id,
        "actor_username": actor_username,
        "subject_type": subject_type,
        "subject_id": subject_id,
    }
    if session is not None:
        return _append_in(session, event, payload_json, **fields)
    if db is None:
        raise AuditError("append_event exige db ou session")
    for _ in range(max(1, retries)):
        with _LOCK:
            try:
                with db.session() as own:
                    return _append_in(own, event, payload_json, **fields)
            except IntegrityError:
                continue
    raise AuditError("não foi possível encadear o evento de auditoria (disputa persistente)")


@dataclass(frozen=True, slots=True)
class ChainStatus:
    """Resultado da verificação da cadeia."""

    ok: bool
    events: int
    last_hash: str
    broken_at_seq: int | None = None
    detail: str | None = None
    anchored_seq: int | None = None


def verify_chain(session: Session, anchor: AnchorConfig | None = None) -> ChainStatus:
    """Recalcula a cadeia inteira; aponta o primeiro elo quebrado ou adulterado.

    Com âncora (``anchor`` ou a configurada para o banco; REQ-196):

    * eventos ``hmac-sha256-v2`` são recalculados com a chave do servidor;
    * TODO checkpoint externo precisa corresponder ao evento do banco na mesma
      ``seq`` (cadeia encurtada, truncada e regravada, ou reescrita reprova);
    * arquivo de checkpoints ausente ou vazio com banco não vazio reprova.

    Sem âncora, eventos v2 não podem ser verificados e reprovam. Em qualquer caso,
    um evento ``sha256-v1`` depois de um ``hmac-sha256-v2`` reprova (rebaixamento).
    """
    from sqlalchemy import select

    from radiologyai.persistence.models import AuditEvent

    cfg = anchor or _anchor_for(session.get_bind())
    anchors: dict[int, str] | None = None
    if cfg is not None:
        try:
            anchors = read_anchors(cfg)
        except AuditError as exc:
            return ChainStatus(False, 0, GENESIS_HASH, None, str(exc))
    key = None if cfg is None else cfg.key
    prev = GENESIS_HASH
    expected_seq = 1
    count = 0
    seen_hmac = False
    for row in session.execute(select(AuditEvent).order_by(AuditEvent.seq)).scalars():
        count += 1
        if row.seq != expected_seq:
            return ChainStatus(
                False, count, prev, row.seq, f"sequência pula de {expected_seq - 1} para {row.seq}"
            )
        if row.prev_hash != prev:
            return ChainStatus(
                False,
                count,
                prev,
                row.seq,
                f"elo quebrado: prev_hash não corresponde a {prev[:12]}…",
            )
        scheme = row.hash_scheme or HASH_SCHEME_LEGACY
        if scheme == HASH_SCHEME_LEGACY and seen_hmac:
            return ChainStatus(
                False,
                count,
                prev,
                row.seq,
                "evento sem HMAC depois de eventos com HMAC (rebaixamento de esquema)",
            )
        seen_hmac = seen_hmac or scheme == HASH_SCHEME_HMAC
        try:
            recomputed = record_hash(_fields(row), scheme, key)
        except json.JSONDecodeError:
            return ChainStatus(False, count, prev, row.seq, "carga corrompida (JSON inválido)")
        except AuditError as exc:
            return ChainStatus(False, count, prev, row.seq, str(exc))
        if not hmac.compare_digest(recomputed, row.record_hash):
            return ChainStatus(
                False,
                count,
                prev,
                row.seq,
                f"evento adulterado: hash gravado {row.record_hash[:12]}…, "
                f"recalculado {recomputed[:12]}…",
            )
        if anchors is not None and row.seq in anchors and anchors[row.seq] != row.record_hash:
            return ChainStatus(
                False, count, prev, row.seq, f"evento {row.seq} difere do checkpoint externo"
            )
        prev = row.record_hash
        expected_seq += 1
    last_seq = expected_seq - 1
    if cfg is None:
        return ChainStatus(True, count, prev)
    if not anchors:
        if count:
            return ChainStatus(
                False,
                count,
                prev,
                None,
                "checkpoint externo ausente ou vazio, mas o banco tem eventos",
            )
        return ChainStatus(True, count, prev)
    top = max(anchors)
    if top > last_seq:
        return ChainStatus(
            False,
            count,
            prev,
            top,
            f"cadeia encurtada: o checkpoint externo registra o evento {top}, "
            f"mas o banco termina em {last_seq}",
            top,
        )
    return ChainStatus(True, count, prev, anchored_seq=top)
