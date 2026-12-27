"""FastAPI app: recruiter console + Plivo webhooks + the call audio WebSocket.

Run:  uvicorn sakshi.web.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from ..agent.brain import OfflineBrain
from ..agent.script import CallScript
from ..config import get_settings
from ..db import Call, Candidate, Decision, audit
from ..service import Services, within_calling_hours
from ..telephony.plivo import PlivoClient, PlivoError, answer_xml
from ..textutil import normalize_for_match

log = logging.getLogger("sakshi")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
OUTCOME_TO_STATUS = {"recommend_shortlist": "shortlisted", "hold": "hold", "recommend_decline": "declined"}
_background: set[asyncio.Task] = set()


def _spawn(coro) -> None:
    t = asyncio.create_task(coro)
    _background.add(t)
    t.add_done_callback(_background.discard)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.svc = Services(get_settings())
    purged = app.state.svc.purge_old_audio()
    if purged:
        log.info("purged %d recordings past retention", purged)
    yield


app = FastAPI(title="Sakshi", lifespan=lifespan)
security = HTTPBasic(auto_error=False)


def svc(request: Request) -> Services:
    return request.app.state.svc


def console_user(request: Request, creds: HTTPBasicCredentials | None = Depends(security)) -> str:
    st = request.app.state.svc.settings
    if not st.console_password:
        return st.console_user  # auth disabled (local development)
    if creds and secrets.compare_digest(creds.username, st.console_user) and secrets.compare_digest(
        creds.password, st.console_password
    ):
        return creds.username
    raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})


def _go(path: str = "/", msg: str = "", err: str = "") -> RedirectResponse:
    q = urlencode({k: v[:500] for k, v in (("msg", msg), ("err", err)) if v})
    return RedirectResponse(f"{path}?{q}" if q else path, status_code=303)


def _check_token(call: Call | None, token: str) -> Call:
    if call is None or not secrets.compare_digest(call.token, token or ""):
        raise HTTPException(404)
    return call


# ====================================================================== console
@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index(request: Request, user: str = Depends(console_user), msg: str = "", err: str = ""):
    s = svc(request)
    with s.db.session() as db:
        cands = db.scalars(
            select(Candidate).options(selectinload(Candidate.calls)).order_by(Candidate.created_at.desc())
        ).all()
        rows = []
        for c in cands:
            last = c.calls[-1] if c.calls else None
            if last:
                _ = last.recommendations, last.decisions
            rows.append({"c": c, "call": last})
        return TEMPLATES.TemplateResponse(request, "index.html", {
            "rows": rows, "jobs": s.jobs, "msg": msg, "err": err,
            "in_hours": within_calling_hours(s.settings), "settings": s.settings,
        })


@app.post("/candidates")
def add_candidate(request: Request, name: str = Form(...), phone: str = Form(...), job_id: str = Form(...),
                  user: str = Depends(console_user)):
    try:
        svc(request).add_candidate(name, phone, job_id)
    except ValueError as e:
        return _go(err=str(e))
    return _go(msg="Candidate added")


@app.post("/candidates/upload")
async def upload_candidates(request: Request, file: UploadFile, job_id: str = Form(...), user: str = Depends(console_user)):
    text = (await file.read()).decode("utf-8-sig")
    ok, bad = 0, []
    for i, row in enumerate(csv.DictReader(io.StringIO(text)), start=2):
        try:
            svc(request).add_candidate(row.get("name", ""), row.get("phone", ""), row.get("job_id") or job_id)
            ok += 1
        except ValueError as e:
            bad.append(f"row {i}: {e}")
    return _go(msg=f"Added {ok} candidates", err="; ".join(bad))


@app.post("/candidates/{candidate_id}/call")
async def start_call(request: Request, candidate_id: str, ignore_hours: str = Form(""), user: str = Depends(console_user)):
    s = svc(request)
    st = s.settings
    if not within_calling_hours(st) and not ignore_hours:
        return _go(err=f"Outside calling hours ({st.call_hours_start}:00-{st.call_hours_end}:00 IST)")
    if not st.public_base_url.startswith("https://"):
        return _go(err="PUBLIC_BASE_URL must be an https URL reachable by Plivo")
    try:
        plivo = PlivoClient(st.plivo_auth_id, st.plivo_auth_token, st.plivo_from_number)
    except PlivoError as e:
        return _go(err=str(e))

    call = s.create_call(candidate_id, channel="phone")
    with s.db.session() as db:
        call = db.get(Call, call.id)
        script = s.new_script(call, brain=OfflineBrain())  # only to get the exact lines to pre-synthesize
        lines = [ln.text for ln in script.start().lines] + script.static_lines()
        to = call.candidate.phone_e164
    _spawn(s.tts.prewarm(lines))  # synthesize while the phone rings

    base = st.public_base_url.rstrip("/")
    qs = f"token={call.token}"
    try:
        req_id = await plivo.place_call(
            to, f"{base}/plivo/answer/{call.id}?{qs}", f"{base}/plivo/hangup/{call.id}?{qs}", st.max_call_seconds + 60
        )
    except Exception as e:  # noqa: BLE001
        with s.db.session() as db:
            c = db.get(Call, call.id)
            c.status, c.error = "failed", str(e)
            c.candidate.status = "new"
            db.commit()
        return _go(err=str(e))
    with s.db.session() as db:
        c = db.get(Call, call.id)
        c.status, c.provider_request_id = "ringing", req_id
        audit(db, "call_placed", c.id, by=user)
        db.commit()
    return _go(msg=f"Calling {to}")


@app.get("/calls/{call_id}", response_class=HTMLResponse)
def call_page(request: Request, call_id: str, user: str = Depends(console_user), err: str = ""):
    s = svc(request)
    with s.db.session() as db:
        call = db.get(Call, call_id)
        if call is None:
            raise HTTPException(404)
        job = s.job_from_version(call.job_version)
        turns = list(call.turns)
        cand_turns = [t for t in turns if t.speaker == "candidate"]
        scores = []
        for sc in call.scores:
            seek = None
            if sc.quote:
                nq = normalize_for_match(sc.quote.split("...")[0])
                seek = next((t.t_start for t in cand_turns if nq and nq in normalize_for_match(t.text)), None)
            scores.append({"s": sc, "q": job.question(sc.question_id), "seek": seek})
        return TEMPLATES.TemplateResponse(request, "call.html", {
            "call": call, "cand": call.candidate, "job": job, "turns": turns, "scores": scores,
            "rec": call.recommendation, "decisions": list(call.decisions), "err": err,
            "questions": {q.id: q for q in job.questions},
        })


@app.get("/calls/{call_id}/audio")
def call_audio(request: Request, call_id: str, user: str = Depends(console_user)):
    s = svc(request)
    with s.db.session() as db:
        call = db.get(Call, call_id)
        if call is None or not call.audio_path or not Path(call.audio_path).exists():
            raise HTTPException(404)
        audit(db, "audio_accessed", call_id, by=user)
        db.commit()
        return FileResponse(call.audio_path, media_type="audio/wav")


@app.post("/calls/{call_id}/decision")
def decide(request: Request, call_id: str, outcome: str = Form(...), override_reason: str = Form(""),
           user: str = Depends(console_user)):
    if outcome not in ("shortlisted", "hold", "declined"):
        raise HTTPException(400)
    s = svc(request)
    with s.db.session() as db:
        call = db.get(Call, call_id)
        if call is None:
            raise HTTPException(404)
        rec = call.recommendation
        recommended = OUTCOME_TO_STATUS.get(rec.outcome) if rec else None
        is_override = recommended is not None and recommended != outcome
        if is_override and not override_reason.strip():
            return _go(f"/calls/{call_id}", err="Overriding the recommendation needs a reason")
        db.add(Decision(call_id=call_id, recruiter=user, outcome=outcome, override_reason=override_reason.strip() or None))
        call.candidate.status = outcome
        audit(db, "decision", call_id, by=user, outcome=outcome, recommended=rec.outcome if rec else None,
              override=is_override, reason=override_reason.strip())
        db.commit()
    return RedirectResponse(f"/calls/{call_id}", 303)


@app.post("/calls/{call_id}/rescore")
async def rescore(request: Request, call_id: str, user: str = Depends(console_user)):
    _spawn(svc(request).score(call_id))
    return RedirectResponse(f"/calls/{call_id}", 303)


# ====================================================================== Plivo webhooks
@app.post("/plivo/answer/{call_id}")
async def plivo_answer(request: Request, call_id: str, token: str = ""):
    s = svc(request)
    form = await request.form()
    with s.db.session() as db:
        call = _check_token(db.get(Call, call_id), token)
        call.status = "in_progress"
        call.provider_call_id = form.get("CallUUID") or call.provider_call_id
        call.started_at = datetime.now(timezone.utc)
        audit(db, "call_answered", call_id)
        db.commit()
    base = s.settings.public_base_url.rstrip("/")
    ws = base.replace("https://", "wss://", 1) + f"/ws/plivo/{call_id}?token={token}"
    xml = answer_xml(ws, f"{base}/plivo/stream-status/{call_id}?token={token}", s.settings.max_call_seconds + 30)
    return Response(xml, media_type="application/xml")


@app.post("/plivo/hangup/{call_id}")
async def plivo_hangup(request: Request, call_id: str, token: str = ""):
    s = svc(request)
    form = await request.form()
    with s.db.session() as db:
        call = _check_token(db.get(Call, call_id), token)
        if call.status in ("queued", "ringing"):  # never connected
            call.status = "no_answer"
            call.end_reason = str(form.get("HangupCause") or "no_answer")[:40]
            call.ended_at = datetime.now(timezone.utc)
            if call.candidate.status == "calling":
                call.candidate.status = "new"
        audit(db, "plivo_hangup", call_id, cause=form.get("HangupCause"), duration=form.get("Duration"))
        db.commit()
    return Response(status_code=204)


@app.post("/plivo/stream-status/{call_id}")
async def plivo_stream_status(request: Request, call_id: str, token: str = ""):
    s = svc(request)
    form = await request.form()
    with s.db.session() as db:
        _check_token(db.get(Call, call_id), token)
        audit(db, "plivo_stream_status", call_id, **{k: str(v)[:200] for k, v in form.items()})
        db.commit()
    return Response(status_code=204)


@app.websocket("/ws/plivo/{call_id}")
async def plivo_stream(ws: WebSocket, call_id: str, token: str = ""):
    from ..agent.session import PhoneSession

    s = svc(ws)  # type: ignore[arg-type]
    with s.db.session() as db:
        call = db.get(Call, call_id)
        if call is None or not secrets.compare_digest(call.token, token or "") or call.turns:
            await ws.close(code=4404)
            return
        script: CallScript = s.new_script(call)
        provider_call_id = call.provider_call_id
    await ws.accept()

    plivo = PlivoClient(s.settings.plivo_auth_id, s.settings.plivo_auth_token, s.settings.plivo_from_number)
    session = PhoneSession(ws, script, s.settings, s.stt, s.tts, s.vad_model_path, hangup=plivo.hangup)
    session.provider_call_id = provider_call_id or ""
    try:
        await session.run()
    finally:
        rec_path = s.settings.data_dir / "recordings" / f"{call_id}.wav"
        try:
            session.recorder.save(rec_path)
            audio = str(rec_path)
        except Exception:  # noqa: BLE001
            log.exception("could not save recording")
            audio = None
        s.save_call_result(call_id, script, quality=session.quality.as_dict(), audio_path=audio,
                           interrupted_turns=session.interrupted)
        _spawn(s.score(call_id))
