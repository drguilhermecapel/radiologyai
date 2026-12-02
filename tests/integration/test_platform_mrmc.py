"""MRMC exercitado com casos sintéticos na API real."""

from __future__ import annotations

import csv
import hashlib
import io

import pytest
from platform_support import HAS_PLATFORM
from test_platform_holds_shadow_export import _put_hold, _run, _study

pytestmark = pytest.mark.skipif(not HAS_PLATFORM, reason="requer os extras [api,platform]")

ROOT = "/api/v1/mrmc/assignments"


@pytest.fixture
def reading(api, headers, platform, cr_dataset, make_user):
    reader = make_user("mrmc_reader")
    other = make_user("mrmc_reader", username="other-reader")
    coordinator = make_user("researcher")
    exam = _study(api, headers, cr_dataset)
    analysis = _run(api, headers, platform, exam)
    reader_id = api.get("/api/v1/auth/me", headers=reader).json()["id"]
    request = {
        "reader_id": reader_id,
        "condition_id": "cxr.bright",
        "label": "bright",
        "model_id": "fake-pixel-mean",
        "arm": "sequential",
        "seed": 17,
        "confidence_max": 5,
        "cases": [{"series_id": exam["series"][0]["id"], "analysis_id": analysis["id"]}],
    }
    return reader, other, coordinator, request


@pytest.mark.requirement("REQ-202")
def test_sequential_reading_is_isolated_and_audited(api, headers, reading):

    reader, other, coordinator, request = reading
    created = api.post(ROOT, headers=coordinator, json=request)
    assert created.status_code == 201, created.text
    assignment = f"{ROOT}/{created.json()['id']}"
    assert api.get(ROOT, headers=other).json() == []
    assert api.get(f"{assignment}/current", headers=other).status_code == 404
    assert api.get("/api/v1/studies", headers=reader).status_code == 403
    assert (
        api.get(
            f"/api/v1/analyses/{request['cases'][0]['analysis_id']}", headers=reader
        ).status_code
        == 403
    )
    assert api.get(f"{assignment}/export", headers=reader).status_code == 403

    case = api.get(f"{assignment}/current", headers=reader).json()
    assert case["phase"] == "unaided"
    assert case["assist"] is None
    case_path = f"{assignment}/cases/{case['id']}"
    answer = {"positive": False, "confidence": 3, "phase": "unaided"}
    assert api.post(f"{case_path}/answer", headers=reader, json=answer).status_code == 409
    assert api.get(f"{case_path}/frames/0", headers=reader).status_code == 200
    assert api.post(f"{case_path}/answer", headers=reader, json=answer).status_code == 204

    assert api.post(f"{case_path}/answer", headers=reader, json=answer).status_code == 409
    aided = api.get(f"{assignment}/current", headers=reader).json()
    assert aided["phase"] == "aided"
    assert isinstance(aided["assist"]["raw_score"], float)
    assert api.get(f"{case_path}/frames/0", headers=reader).status_code == 200
    assert (
        api.post(
            f"{case_path}/answer",
            headers=reader,
            json={**answer, "phase": "aided", "confidence": 6},
        ).status_code
        == 422
    )
    assert (
        api.post(
            f"{case_path}/answer", headers=reader, json={**answer, "phase": "aided"}
        ).status_code
        == 204
    )
    assert api.get(f"{assignment}/current", headers=reader).json() is None
    assert api.get(f"{case_path}/frames/0", headers=reader).status_code == 404

    exported = api.get(f"{assignment}/export", headers=coordinator)
    assert exported.headers["X-Content-SHA256"] == hashlib.sha256(exported.content).hexdigest()
    rows = list(csv.DictReader(io.StringIO(exported.text)))
    assert [row["phase"] for row in rows] == ["unaided", "aided"]
    assert all(int(row["elapsed_ms"]) >= 0 for row in rows)
    events = api.get("/api/v1/audit", headers=headers["admin"]).json()["items"]
    names = {event["event"] for event in events}
    assert {"mrmc.viewed", "mrmc.answered", "mrmc.assist_shown", "mrmc.exported"} <= names


@pytest.mark.requirement("REQ-202")
def test_coordinator_respects_hold_and_arm(api, platform, reading):
    reader, _, coordinator, request = reading
    _put_hold(platform)
    request["arm"] = "aided"
    created = api.post(ROOT, headers=coordinator, json=request)
    assert created.status_code == 201, created.text
    assignment = f"{ROOT}/{created.json()['id']}"
    current = api.get(f"{assignment}/current", headers=reader).json()
    assert current["assist"]["decision"] == "score_only"
    request["cases"] *= 2
    assert api.post(ROOT, headers=coordinator, json=request).status_code == 422
