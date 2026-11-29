"""Correções da auditoria adversarial de ``main`` (2026-11-28): assinatura, nível, FHIR,
senha de uso único, artefatos, eventos de leitura e modo silencioso na lista de trabalho."""

# ruff: noqa: ARG001, ARG002 - fixtures usadas pelo efeito colateral

from __future__ import annotations

import json

import pytest
from platform_support import HAS_PLATFORM, PASSWORD
from test_platform_safety import _analysis, _report, _review_all, _sign, _study

pytestmark = pytest.mark.skipif(not HAS_PLATFORM, reason="requer os extras [api,platform]")

NEW_PASSWORD = "outra-senha-forte-123"


@pytest.fixture
def analysis(api, headers, platform, cr_dataset):
    return _analysis(api, headers, platform, _study(api, headers, cr_dataset))


def _me(api, auth):
    return api.get("/api/v1/auth/me", headers=auth).json()


def _demote_all_to_d(platform):
    """Rebaixa todo o catálogo a D (ex.: medição nova refuta o nível) depois do laudo."""
    from radiologyai.catalog.catalog import Catalog
    from radiologyai.catalog.schema import EvidenceLevel, LevelEntry, LevelsFile

    old = platform.engine.catalog
    demoted = LevelsFile(
        protocol_id="t2",
        evidence_digest="1" * 64,
        entries=tuple(
            LevelEntry(
                condition_id=e.condition_id,
                model_id=e.model_id,
                label=e.label,
                level=EvidenceLevel.D,
                visibility="research",
                basis=(),
                refuted_by_measurement=True,
            )
            for e in old.entries()
        ),
    )
    platform.engine.catalog = Catalog(old.conditions(), demoted)


def _events(platform, event):
    from sqlalchemy import select

    from radiologyai.persistence.models import AuditEvent

    with platform.db.session() as session:
        rows = session.execute(
            select(AuditEvent).where(AuditEvent.event == event).order_by(AuditEvent.seq)
        ).scalars()
        return [(r.subject_id, json.loads(r.payload_json)) for r in rows]


# --------------------------------------------------------------------------- #
# 2. Identidade do signatário congelada na assinatura
# --------------------------------------------------------------------------- #
@pytest.mark.requirement("REQ-197")
class TestSignerSnapshot:
    def test_admin_rename_after_signing_does_not_change_signed_report(self, api, headers, analysis):
        _review_all(api, headers, analysis)
        rep = _report(api, headers, analysis)
        assert _sign(api, headers, rep).status_code == 200
        before = api.get(f"/api/v1/reports/{rep['id']}", headers=headers["viewer"]).json()
        me = _me(api, headers["physician"])
        patched = api.patch(
            f"/api/v1/users/{me['id']}",
            headers=headers["admin"],
            json={"full_name": "Outro Medico", "professional_id": "CRM-000"},
        )
        assert patched.status_code == 200
        out = api.get(f"/api/v1/reports/{rep['id']}", headers=headers["viewer"]).json()
        assert out["signed_by_name"] == before["signed_by_name"] == me["full_name"]
        assert out["signed_by_professional_id"] == "CRM-SP 000000 (teste)"
        assert out["integrity"]["signature_valid"] is True
        fhir = json.loads(
            api.get(f"/api/v1/reports/{rep['id']}/fhir", headers=headers["viewer"]).content
        )
        assert fhir["resultsInterpreter"] == [{"display": me["full_name"]}]

    def test_tampered_snapshot_invalidates_signature(self, api, headers, platform, analysis):
        from radiologyai.persistence.models import Report

        _review_all(api, headers, analysis)
        rep = _report(api, headers, analysis)
        assert _sign(api, headers, rep).status_code == 200
        with platform.db.session() as session:
            row = session.get(Report, rep["id"])
            assert row.signature_version == 2
            row.signer_name = "Impostor"
        out = api.get(f"/api/v1/reports/{rep['id']}", headers=headers["viewer"]).json()
        assert out["integrity"]["signature_valid"] is False
        assert (
            api.get(f"/api/v1/reports/{rep['id']}/pdf", headers=headers["viewer"]).status_code
            == 409
        )

    def test_legacy_v1_signature_still_verifies(self, api, headers, platform, analysis):
        """Laudo assinado antes do instantâneo (mensagem v1, colunas nulas) continua válido."""
        from radiologyai.persistence.models import Report, User, utcnow
        from radiologyai.reporting.content import signature_digest
        from radiologyai.reporting.service import signing_key

        _review_all(api, headers, analysis)
        rep = _report(api, headers, analysis)
        with platform.db.session() as session:
            doctor = next(u for u in session.query(User).all() if u.role == "physician")
            row = session.get(Report, rep["id"])
            when = utcnow()
            row.signed_by, row.signed_at = doctor.id, when
            row.signature_sha256 = signature_digest(
                report_id=row.id,
                report_sha256=row.report_sha256,
                result_sha256=row.result_sha256,
                signer_id=doctor.id,
                signed_at=when,
                key=signing_key(platform),
            )
            name = doctor.full_name
        out = api.get(f"/api/v1/reports/{rep['id']}", headers=headers["viewer"]).json()
        assert out["integrity"]["signature_valid"] is True
        assert out["signed_by_name"] == name  # v1: cadastro corrente


# --------------------------------------------------------------------------- #
# 3. Nível rebaixado a D depois do laudo
# --------------------------------------------------------------------------- #
@pytest.mark.requirement("REQ-198")
class TestLevelDropAfterReport:
    def test_sign_and_documents_refused_after_demotion(self, api, headers, platform, analysis):
        _review_all(api, headers, analysis)
        rep = _report(api, headers, analysis)
        assert rep["content"]["findings"]
        _demote_all_to_d(platform)
        signed = _sign(api, headers, rep)
        assert signed.status_code == 409
        assert "crie um novo laudo" in signed.json()["detail"]
        for kind in ("pdf", "fhir", "sr"):
            r = api.get(f"/api/v1/reports/{rep['id']}/{kind}", headers=headers["viewer"])
            assert r.status_code == 409, kind
            assert "nível D" in r.json()["detail"]

    def test_signed_report_not_emitted_after_demotion(self, api, headers, platform, analysis):
        _review_all(api, headers, analysis)
        rep = _report(api, headers, analysis)
        assert _sign(api, headers, rep).status_code == 200
        assert (
            api.get(f"/api/v1/reports/{rep['id']}/pdf", headers=headers["viewer"]).status_code
            == 200
        )
        _demote_all_to_d(platform)
        assert (
            api.get(f"/api/v1/reports/{rep['id']}/pdf", headers=headers["viewer"]).status_code
            == 409
        )
        # O laudo novo omite o achado rebaixado.
        fresh = _report(api, headers, analysis)
        assert fresh["content"]["findings"] == []


# --------------------------------------------------------------------------- #
# 4. Conclusão do FHIR conta só decisão final positiva/categoria
# --------------------------------------------------------------------------- #
def test_fhir_conclusion_does_not_count_physician_negative(api, headers, analysis):
    _review_all(
        api,
        headers,
        analysis,
        action="amend",
        amended_decision="negative",
        amended_text="sem achado",
    )
    rep = _report(api, headers, analysis)
    fhir = json.loads(
        api.get(f"/api/v1/reports/{rep['id']}/fhir", headers=headers["viewer"]).content
    )
    assert "0 achado(s) sugerido(s)" in fhir["conclusion"]
    assert "1 outro(s) achado(s) A-C sem sugestão positiva" in fhir["conclusion"]
    assert "negativo segundo o médico" in fhir["conclusion"]


def test_fhir_conclusion_counts_accepted_positive(api, headers, analysis):
    _review_all(api, headers, analysis)
    rep = _report(api, headers, analysis)
    decisions = [f["physician_decision"] for f in rep["content"]["findings"]]
    fhir = json.loads(
        api.get(f"/api/v1/reports/{rep['id']}/fhir", headers=headers["viewer"]).content
    )
    n = sum(d in ("positive", "category") for d in decisions)
    assert f"{n} achado(s) sugerido(s)" in fhir["conclusion"]


# --------------------------------------------------------------------------- #
# 6. Senha definida pelo administrador é de uso único
# --------------------------------------------------------------------------- #
@pytest.mark.requirement("REQ-200")
class TestOneTimeAdminPassword:
    def _login(self, api, username, password):
        return api.post("/api/v1/auth/login", json={"username": username, "password": password})

    def test_admin_reset_cannot_be_used_to_sign(self, api, headers, analysis):
        _review_all(api, headers, analysis)
        rep = _report(api, headers, analysis)
        me = _me(api, headers["physician"])
        chosen = "senha-do-admin-123"
        r = api.patch(
            f"/api/v1/users/{me['id']}", headers=headers["admin"], json={"password": chosen}
        )
        assert r.status_code == 200
        assert r.json()["must_change_password"] is True
        login = self._login(api, me["username"], chosen)
        assert login.status_code == 200
        assert login.json()["user"]["must_change_password"] is True
        auth = {"Authorization": f"Bearer {login.json()['token']}"}
        signed = api.post(
            f"/api/v1/reports/{rep['id']}/sign",
            headers=auth,
            json={
                "report_sha256": rep["report_sha256"],
                "result_sha256": rep["result_sha256"],
                "password": chosen,
            },
        )
        assert signed.status_code == 403
        assert signed.json()["detail"].startswith("password_change_required")
        assert signed.headers["x-password-change-required"] == "true"
        # Qualquer outra ação também é recusada; me/logout/password seguem permitidos.
        assert api.get("/api/v1/studies", headers=auth).status_code == 403
        assert api.get("/api/v1/auth/me", headers=auth).status_code == 200

    def test_change_clears_flag_and_old_password_stops_working(self, api, headers):
        me = _me(api, headers["physician"])
        chosen = "senha-do-admin-123"
        api.patch(f"/api/v1/users/{me['id']}", headers=headers["admin"], json={"password": chosen})
        token = self._login(api, me["username"], chosen).json()["token"]
        auth = {"Authorization": f"Bearer {token}"}
        same = api.post(
            "/api/v1/auth/password",
            headers=auth,
            json={"current_password": chosen, "new_password": chosen},
        )
        assert same.status_code == 422
        wrong = api.post(
            "/api/v1/auth/password",
            headers=auth,
            json={"current_password": "errada-errada-1", "new_password": NEW_PASSWORD},
        )
        assert wrong.status_code == 401
        ok = api.post(
            "/api/v1/auth/password",
            headers=auth,
            json={"current_password": chosen, "new_password": NEW_PASSWORD},
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["must_change_password"] is False
        assert api.get("/api/v1/studies", headers=auth).status_code == 200
        assert self._login(api, me["username"], chosen).status_code == 401
        assert self._login(api, me["username"], NEW_PASSWORD).status_code == 200

    def test_admin_created_user_must_change_password(self, api, headers):
        created = api.post(
            "/api/v1/users",
            headers=headers["admin"],
            json={
                "username": "dra-nova",
                "full_name": "N",
                "role": "physician",
                "password": PASSWORD,
            },
        )
        assert created.status_code == 201
        assert created.json()["must_change_password"] is True
        token = self._login(api, "dra-nova", PASSWORD).json()["token"]
        assert (
            api.get("/api/v1/studies", headers={"Authorization": f"Bearer {token}"}).status_code
            == 403
        )

    def test_reset_is_audited_with_target_role(self, api, headers, platform):
        me = _me(api, headers["physician"])
        api.patch(
            f"/api/v1/users/{me['id']}",
            headers=headers["admin"],
            json={"password": "senha-do-admin-123", "role": "viewer"},
        )
        subject, payload = _events(platform, "user.updated")[-1]
        assert subject == me["id"]
        assert payload["fields"] == ["role", "password"]
        assert payload["previous_role"] == "physician"
        assert payload["role"] == "viewer"
        assert payload["must_change_password"] is True


# --------------------------------------------------------------------------- #
# 7. /artifacts: lista de permissão por tipo
# --------------------------------------------------------------------------- #
@pytest.mark.requirement("REQ-201")
class TestArtifactAllowlist:
    def test_report_documents_not_served_by_artifacts(self, api, headers, platform, analysis):
        from radiologyai.persistence.models import Artifact

        _review_all(api, headers, analysis)
        rep = _report(api, headers, analysis)
        assert _sign(api, headers, rep).status_code == 200
        assert (
            api.get(f"/api/v1/reports/{rep['id']}/pdf", headers=headers["viewer"]).status_code
            == 200
        )
        with platform.db.session() as session:
            shas = [
                a.sha256 for a in session.query(Artifact).filter(Artifact.kind.like("report_%"))
            ]
        assert shas
        for sha in shas:
            r = api.get(f"/api/v1/artifacts/{sha}", headers=headers["physician"])
            assert r.status_code == 403
            assert "rotas /reports" in r.json()["detail"]

    def test_research_mask_needs_research_permission(self, api, headers, analysis):
        main_sha = analysis["result"]["segmentations"][0]["mask"]["sha256"]
        full = api.get(
            f"/api/v1/analyses/{analysis['id']}?include_research=true",
            headers=headers["physician"],
        ).json()
        research_idx = full["research_segmentation_indices"][0]
        research_sha = full["result"]["segmentations"][research_idx]["mask"]["sha256"]
        for role in ("viewer", "technician"):
            assert (
                api.get(f"/api/v1/artifacts/{main_sha}", headers=headers[role]).status_code == 200
            )
            denied = api.get(f"/api/v1/artifacts/{research_sha}", headers=headers[role])
            assert denied.status_code == 403
            assert "modo pesquisa" in denied.json()["detail"]
        assert (
            api.get(f"/api/v1/artifacts/{research_sha}", headers=headers["physician"]).status_code
            == 200
        )

    def test_input_still_served(self, api, headers, platform, analysis):
        from radiologyai.persistence.models import Artifact

        with platform.db.session() as session:
            sha = session.query(Artifact.sha256).filter(Artifact.kind == "input").first()[0]
        assert api.get(f"/api/v1/artifacts/{sha}", headers=headers["viewer"]).status_code == 200


# --------------------------------------------------------------------------- #
# 8. Leituras de laudo e da trilha são auditadas
# --------------------------------------------------------------------------- #
@pytest.mark.requirement("REQ-155")
def test_report_reads_downloads_and_audit_reads_are_audited(api, headers, platform, analysis):
    _review_all(api, headers, analysis)
    rep = _report(api, headers, analysis)
    assert _sign(api, headers, rep).status_code == 200
    api.get(f"/api/v1/reports/{rep['id']}", headers=headers["viewer"])
    for kind in ("pdf", "fhir", "sr"):
        assert (
            api.get(f"/api/v1/reports/{rep['id']}/{kind}", headers=headers["viewer"]).status_code
            == 200
        )
    assert [s for s, _ in _events(platform, "report.read")] == [rep["id"]]
    downloads = _events(platform, "report.downloaded")
    assert [p["kind"] for _, p in downloads] == ["pdf", "fhir", "sr"]
    assert all(len(p["document_sha256"]) == 64 and p["role"] == "viewer" for _, p in downloads)
    api.get("/api/v1/audit", headers=headers["admin"], params={"event": "report.read"})
    api.get("/api/v1/audit/verify", headers=headers["admin"])
    ((_, read),) = _events(platform, "audit.read")
    assert read["filter_event"] == "report.read"
    assert read["returned"] == 1
    ((_, verified),) = _events(platform, "audit.verified")
    assert verified["ok"] is True
    assert api.get("/api/v1/audit/verify", headers=headers["admin"]).json()["ok"] is True


# --------------------------------------------------------------------------- #
# 10. Modo silencioso: estado de revisão na lista de trabalho
# --------------------------------------------------------------------------- #
@pytest.mark.requirement("REQ-195")
def test_shadow_worklist_redacts_review_status_and_refuses_filter(
    api, headers, platform, analysis, make_user
):
    _review_all(api, headers, analysis)
    rep = _report(api, headers, analysis)
    assert _sign(api, headers, rep).status_code == 200
    platform.settings.__dict__["shadow_mode"] = True
    try:
        listed = api.get("/api/v1/studies", headers=headers["viewer"]).json()["items"]
        assert [i["review_status"] for i in listed] == [None]
        refused = api.get(
            "/api/v1/studies", headers=headers["viewer"], params={"review_status": "signed"}
        )
        assert refused.status_code == 403
        assert refused.json()["error"] == "ShadowModeError"
        assert (
            api.get(
                "/api/v1/studies",
                headers=headers["viewer"],
                params={"review_status": "no_analysis"},
            ).status_code
            == 200
        )
        researcher = make_user("researcher", username="pesquisa")
        team = api.get(
            "/api/v1/studies", headers=researcher, params={"review_status": "signed"}
        ).json()["items"]
        assert [i["review_status"] for i in team] == ["signed"]
    finally:
        platform.settings.__dict__["shadow_mode"] = False
