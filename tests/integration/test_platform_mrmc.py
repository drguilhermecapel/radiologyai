"""Leitura MRMC pela API, com imagens e inferência do dublê da plataforma."""

from __future__ import annotations

import csv
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from platform_support import HAS_PLATFORM, build_catalog, dicom_bytes

pytestmark = [
    pytest.mark.skipif(not HAS_PLATFORM, reason="requer os extras [api,platform]"),
]
BASE = "/api/v1/mrmc"


@pytest.fixture
def enrollment(api, headers, platform, make_user, cr_dataset, monkeypatch):
    from pydicom.uid import generate_uid

    from radiologyai.catalog.schema import EvidenceLevel
    from radiologyai.worker.queue import run_one

    monkeypatch.setattr(platform.engine, "catalog", build_catalog(EvidenceLevel.A))
    readers = [make_user("study_reader", username=f"reader-{i}") for i in range(2)]
    reader_ids = [api.get("/api/v1/auth/me", headers=r).json()["id"] for r in readers]
    cases = []
    for idx in range(2):
        cr_dataset.StudyInstanceUID = generate_uid()
        cr_dataset.SeriesInstanceUID = generate_uid()
        cr_dataset.SOPInstanceUID = generate_uid()
        cr_dataset.PatientID = f"patient-{idx}"
        study_response = api.post(
            "/api/v1/studies",
            headers=headers["technician"],
            files={"files": ("a.dcm", dicom_bytes(cr_dataset), "application/dicom")},
        )
        assert study_response.status_code == 201, study_response.text
        study = study_response.json()
        job = api.post(
            f"/api/v1/studies/{study['id']}/analyses", headers=headers["technician"], json={}
        )
        assert job.status_code == 202, job.text
        analysis_id = job.json()["id"]
        assert run_one(platform) == analysis_id
        analysis = api.get(f"/api/v1/analyses/{analysis_id}", headers=headers["physician"]).json()
        cases.append(
            {
                "case_id": str(uuid4()),
                "series_id": study["series"][0]["id"],
                "analysis_id": analysis_id,
            }
        )

    result = analysis["result"]
    target = result["findings"][0]
    prov = result["provenance"][target["provenance_idx"]]
    setup = {
        "study_id": str(uuid4()),
        "design": {
            "condition_id": target["condition_id"],
            "label": target["label"],
            "model_id": prov["model_id"],
            "manifest_sha256": prov["manifest_sha256"],
            "weights_sha256": prov["weights_sha256"],
            "git_sha": "a" * 40,
            "seed": 15,
            "washout_hours": 24,
            "assistance": "sequential",
        },
        "reader_ids": reader_ids,
        "cases": cases,
    }
    return readers, setup


def _create(api, manager, setup):
    response = api.post(f"{BASE}/studies", headers=manager, json=setup)
    assert response.status_code == 201, response.text


def _sessions(api, reader):
    r = api.get(f"{BASE}/sessions", headers=reader)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.requirement("REQ-202")
def test_reader_workflow(api, headers, enrollment, platform, monkeypatch):
    from sqlalchemy import select

    from radiologyai.api.routers import mrmc
    from radiologyai.persistence.audit import verify_chain
    from radiologyai.persistence.models import AuditEvent

    readers, setup = enrollment
    reader, another = readers
    admin = headers["admin"]
    _create(api, admin, setup)
    session, later = _sessions(api, reader)
    current = f"{BASE}/sessions/{session['id']}/current"
    assert api.post(current, headers=another).status_code == 404
    assert api.post(f"{BASE}/sessions/{later['id']}/current", headers=reader).status_code == 409
    export = f"{BASE}/studies/{setup['study_id']}/export"
    assert api.get(export, headers=reader).status_code == 403
    assert (
        api.get(f"/api/v1/analyses/{setup['cases'][0]['analysis_id']}", headers=reader).status_code
        == 403
    )

    arms = {}
    for _ in range(2):
        shown = api.post(current, headers=reader)
        assert shown.status_code == 200, shown.text
        case = shown.json()
        assert case["assistance"] is None
        assert set(case) == {"case_id", "position", "condition_id", "phase", "assistance"}
        root = f"{BASE}/sessions/{session['id']}/cases/{case['case_id']}"
        assert api.get(f"{root}/frame", headers=another).status_code == 404
        final = f"{root}/responses/final"
        answer = {"positive": True, "confidence": 91}
        assert api.put(final, headers=reader, json=answer).status_code == 409
        frame = api.get(f"{root}/frame", headers=reader)
        assert frame.status_code == 200
        assert len(frame.content) > 0
        arms[case["case_id"]] = case["phase"] == "pre"
        if case["phase"] == "pre":
            assert api.put(final, headers=reader, json=answer).status_code == 409
            pre = f"{root}/responses/pre"
            response = api.put(pre, headers=reader, json=answer)
            assert response.status_code == 200, response.text
            assert api.put(pre, headers=reader, json=answer).json() == response.json()
            assert (
                api.put(pre, headers=reader, json={**answer, "confidence": 90}).status_code == 409
            )
            assisted = api.post(current, headers=reader).json()
            assert assisted["case_id"] == case["case_id"]
            assert assisted["phase"] == "final"
            assert set(assisted["assistance"]) == {
                "decision",
                "raw_score",
                "score_kind",
                "abstention_reason",
            }
        with ThreadPoolExecutor(max_workers=2) as pool:
            repeated = [pool.submit(api.put, final, headers=reader, json=answer) for _ in range(2)]
            response, duplicate = [pending.result() for pending in repeated]
        assert response.status_code == duplicate.status_code == 200
        assert response.json()["elapsed_ms"] >= 0
        assert duplicate.json() == response.json()
        assert api.put(final, headers=reader, json=answer).json() == response.json()
        assert api.put(final, headers=reader, json={**answer, "positive": False}).status_code == 409
        assert api.get(f"{root}/frame", headers=reader).status_code == 404
    assert set(arms.values()) == {False, True}
    assert api.post(current, headers=reader).json() is None

    monkeypatch.setattr(mrmc, "utcnow", lambda: datetime.now(UTC) + timedelta(days=2))
    next_case = api.post(f"{BASE}/sessions/{later['id']}/current", headers=reader).json()
    assert (next_case["phase"] == "pre") != arms[next_case["case_id"]]
    response = api.get(export, headers=admin)
    csv_rows = list(csv.DictReader(io.StringIO(response.text)))
    assert len(csv_rows) == 3
    assert {row["reader_code"] for row in csv_rows}.isdisjoint(setup["reader_ids"])
    assert all(fixture["analysis_id"] not in response.text for fixture in setup["cases"])
    assert "reference" not in response.text
    assert response.headers["X-Content-SHA256"] == hashlib.sha256(response.content).hexdigest()
    with platform.db.session() as db:
        assert verify_chain(db).ok
        events = db.scalars(select(AuditEvent).where(AuditEvent.event.like("mrmc.%"))).all()
        assert sum(e.event == "mrmc.response_saved" for e in events) == 3
        assert sum(e.event == "mrmc.case_presented" for e in events) == 4
        assert sum(e.event == "mrmc.frame_served" for e in events) == 2
        assert response.headers["X-Content-SHA256"] in events[-1].payload_json


@pytest.mark.requirement("REQ-202")
def test_study_setup_and_shadow_guards(api, headers, enrollment, platform, monkeypatch):
    from sqlalchemy import select

    from radiologyai.persistence.models import MrmcSession

    readers, setup = enrollment
    reader = readers[0]
    admin = headers["admin"]
    assert api.post(f"{BASE}/studies", headers=reader, json=setup).status_code == 403
    altered = {**setup, "design": {**setup["design"], "manifest_sha256": "b" * 64}}
    assert api.post(f"{BASE}/studies", headers=admin, json=altered).status_code == 422
    dark = {**setup, "design": {**setup["design"], "condition_id": "cxr.dark", "label": "dark"}}
    assert "nível A" in api.post(f"{BASE}/studies", headers=admin, json=dark).json()["detail"]
    with monkeypatch.context() as context:
        context.setattr(platform.engine, "catalog", build_catalog())
        response = api.post(f"{BASE}/studies", headers=admin, json=setup)
        assert response.status_code == 422
        assert "nível A" in response.json()["detail"]
    _create(api, admin, setup)
    assert api.post(f"{BASE}/studies", headers=admin, json=setup).status_code == 409
    repeated_id = str(uuid4())
    _create(api, admin, {**setup, "study_id": repeated_id})
    with platform.db.session() as db:

        def schedule(study_id):
            rows = db.scalars(select(MrmcSession).where(MrmcSession.study_id == study_id)).all()
            return {
                (row.reader_id, row.period): [(c["case_id"], c["assisted"]) for c in row.cases]
                for row in rows
            }

        assert schedule(setup["study_id"]) == schedule(repeated_id)
    platform.settings.__dict__["shadow_mode"] = True
    assert api.get(f"{BASE}/sessions", headers=reader).status_code == 409
    assert api.get(f"{BASE}/studies/{setup['study_id']}/export", headers=admin).status_code == 409
