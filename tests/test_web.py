import pytest
from fastapi.testclient import TestClient

from sakshi.config import get_settings
from sakshi.db import Call, Candidate
from sakshi.decision import Outcome
from sakshi.service import normalize_indian_mobile


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CONSOLE_PASSWORD", "pw")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test")
    get_settings.cache_clear()
    from sakshi.web.app import app

    with TestClient(app) as c:
        c.auth = ("recruiter", "pw")
        yield c
    get_settings.cache_clear()


@pytest.mark.parametrize("raw,ok", [("98765 43210", "+919876543210"), ("+91-9876543210", "+919876543210"),
                                    ("09876543210", "+919876543210"), ("919876543210", "+919876543210")])
def test_phone_normalization(raw, ok):
    assert normalize_indian_mobile(raw) == ok


@pytest.mark.parametrize("raw", ["12345", "5876543210", "+1 415 555 0100"])
def test_phone_rejects(raw):
    with pytest.raises(ValueError):
        normalize_indian_mobile(raw)


def test_console_requires_auth(client):
    assert client.get("/", auth=("recruiter", "wrong")).status_code == 401
    assert client.get("/").status_code == 200


def test_add_candidate_and_invalid_phone(client):
    r = client.post("/candidates", data={"name": "Asha Rao", "phone": "9876543210", "job_id": "sdet"}, follow_redirects=False)
    assert r.status_code == 303 and "msg=" in r.headers["location"]
    r = client.post("/candidates", data={"name": "X", "phone": "123", "job_id": "sdet"}, follow_redirects=False)
    assert "err=" in r.headers["location"]
    assert "Asha Rao" in client.get("/").text


def test_csv_upload(client):
    csv = "name,phone\nA One,9876500001\nB Two,bad\n"
    r = client.post("/candidates/upload", files={"file": ("c.csv", csv)}, data={"job_id": "sdet"}, follow_redirects=False)
    from urllib.parse import unquote_plus

    loc = unquote_plus(r.headers["location"])
    assert "Added 1 candidates" in loc and "row 3" in loc


def _make_scored_call(client, outcome: Outcome):
    svc = client.app.state.svc
    cand = svc.add_candidate("Asha Rao", "9876543210", "sdet")
    call = svc.create_call(cand.id, channel="sim")
    from sakshi.db import RecommendationRow

    with svc.db.session() as s:
        s.add(RecommendationRow(call_id=call.id, outcome=outcome.value, weighted_score=80, reasons=["r"], flags=[],
                                gate={"facts": {"notice_days": 30, "location": "Pune", "expected_ctc_lpa": 20, "confirmed": True}}))
        s.commit()
    return call


def test_override_requires_reason(client):
    call = _make_scored_call(client, Outcome.SHORTLIST)
    r = client.post(f"/calls/{call.id}/decision", data={"outcome": "declined"}, follow_redirects=False)
    assert "err=" in r.headers["location"]
    r = client.post(f"/calls/{call.id}/decision", data={"outcome": "declined", "override_reason": "Saw a stronger fit"},
                    follow_redirects=False)
    assert r.status_code == 303 and "err" not in r.headers["location"]
    with client.app.state.svc.db.session() as s:
        assert s.get(Call, call.id).candidate.status == "declined"


def test_agreeing_decision_needs_no_reason_and_page_renders(client):
    call = _make_scored_call(client, Outcome.SHORTLIST)
    client.post(f"/calls/{call.id}/decision", data={"outcome": "shortlisted"})
    page = client.get(f"/calls/{call.id}").text
    assert "recommend shortlist" in page and "shortlisted" in page


def test_recommendation_alone_never_changes_status(client):
    call = _make_scored_call(client, Outcome.SHORTLIST)
    with client.app.state.svc.db.session() as s:
        assert s.get(Call, call.id).candidate.status == "calling"


def test_plivo_answer_requires_token_and_returns_stream_xml(client):
    svc = client.app.state.svc
    cand = svc.add_candidate("Asha", "9876543210", "sdet")
    call = svc.create_call(cand.id)
    assert client.post(f"/plivo/answer/{call.id}?token=nope").status_code == 404
    r = client.post(f"/plivo/answer/{call.id}?token={call.token}", data={"CallUUID": "abc"})
    assert r.status_code == 200
    assert 'bidirectional="true"' in r.text and f"wss://example.test/ws/plivo/{call.id}?token={call.token}" in r.text
    with svc.db.session() as s:
        c = s.get(Call, call.id)
        assert c.status == "in_progress" and c.provider_call_id == "abc"


def test_hangup_before_answer_marks_no_answer(client):
    svc = client.app.state.svc
    cand = svc.add_candidate("Asha", "9876543210", "sdet")
    call = svc.create_call(cand.id)
    with svc.db.session() as s:
        s.get(Call, call.id).status = "ringing"
        s.commit()
    client.post(f"/plivo/hangup/{call.id}?token={call.token}", data={"HangupCause": "NO_ANSWER"})
    with svc.db.session() as s:
        c = s.get(Call, call.id)
        assert c.status == "no_answer" and s.get(Candidate, cand.id).status == "new"


def test_call_requires_plivo_config(client):
    svc = client.app.state.svc
    cand = svc.add_candidate("Asha", "9876543210", "sdet")
    r = client.post(f"/candidates/{cand.id}/call", data={"ignore_hours": "1"}, follow_redirects=False)
    assert "PLIVO_AUTH_ID" in r.headers["location"]


def test_purge_old_audio(client, tmp_path):
    from datetime import datetime, timedelta, timezone

    svc = client.app.state.svc
    cand = svc.add_candidate("Asha", "9876543210", "sdet")
    call = svc.create_call(cand.id)
    wav = tmp_path / "old.wav"
    wav.write_bytes(b"RIFF")
    with svc.db.session() as s:
        c = s.get(Call, call.id)
        c.audio_path, c.ended_at = str(wav), datetime.now(timezone.utc) - timedelta(days=400)
        s.commit()
    assert svc.purge_old_audio() == 1 and not wav.exists()
