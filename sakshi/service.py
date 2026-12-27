"""Application services shared by the web app, the phone session and the simulator."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlalchemy import select

from .agent.brain import LLMBrain
from .agent.script import CallScript
from .config import Settings
from .db import Call, Candidate, Database, JobVersion, RecommendationRow, Score, Turn, audit
from .gates import GateFacts
from .jobs import Job, load_jobs
from .llm import LLM
from .scoring.pipeline import TurnView, score_call
from .scoring.scorer import LLMScorer, Scorer

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


def normalize_indian_mobile(raw: str) -> str:
    """Return +91XXXXXXXXXX for a valid Indian mobile number, else raise ValueError."""
    digits = re.sub(r"\D", "", raw or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) != 10 or digits[0] not in "6789":
        raise ValueError(f"not a valid Indian mobile number: {raw!r}")
    return "+91" + digits


def within_calling_hours(settings: Settings, now: datetime | None = None) -> bool:
    now = (now or datetime.now(timezone.utc)).astimezone(IST)
    return settings.call_hours_start <= now.hour < settings.call_hours_end


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.db_url)
        self.jobs: dict[str, Job] = load_jobs(settings.jobs_dir)
        (settings.data_dir / "recordings").mkdir(parents=True, exist_ok=True)

    # ---- lazily built model clients (so tests / console work without HF_TOKEN)
    @cached_property
    def dialog_llm(self) -> LLM:
        return LLM(self.settings.llm_base_url, self.settings.hf_token, self.settings.dialog_model, reasoning_effort="low")

    @cached_property
    def scorer(self) -> Scorer:
        llm = LLM(self.settings.llm_base_url, self.settings.hf_token, self.settings.scorer_model, reasoning_effort="medium")
        return LLMScorer(llm)

    @cached_property
    def stt(self):
        from .agent.speech import STT

        return STT(self.settings.hf_token, self.settings.stt_model, self.settings.stt_provider)

    @cached_property
    def tts(self):
        from .agent.speech import TTS

        return TTS(self.settings.hf_token, self.settings.tts_model, self.settings.tts_provider,
                   self.settings.tts_voice, self.settings.data_dir / "tts_cache")

    @cached_property
    def vad_model_path(self) -> str:
        from .agent.vad import load_vad_model

        return load_vad_model(self.settings.vad_repo, self.settings.vad_file)

    def brain(self):
        return LLMBrain(self.dialog_llm)

    # ---- jobs
    def job_version(self, s, job: Job) -> JobVersion:
        jv = s.scalar(select(JobVersion).where(JobVersion.job_id == job.id, JobVersion.rubric_version == job.rubric_version))
        if jv is None:
            jv = JobVersion(job_id=job.id, rubric_version=job.rubric_version, title=job.title, config=job.model_dump(mode="json"))
            s.add(jv)
            s.flush()
        return jv

    @staticmethod
    def job_from_version(jv: JobVersion) -> Job:
        return Job(**jv.config)

    def new_script(self, call: Call, brain=None) -> CallScript:
        job = self.job_from_version(call.job_version)
        return CallScript(job.interview_plan(), call.candidate.name, self.settings.company_name, brain or self.brain())

    # ---- candidates / calls
    def add_candidate(self, name: str, phone: str, job_id: str) -> Candidate:
        if job_id not in self.jobs:
            raise ValueError(f"unknown job {job_id!r}")
        if not name.strip():
            raise ValueError("name is required")
        with self.db.session() as s:
            c = Candidate(name=name.strip(), phone_e164=normalize_indian_mobile(phone), job_id=job_id)
            s.add(c)
            audit(s, "candidate_added", candidate_id=c.id, job_id=job_id)
            s.commit()
            return c

    def create_call(self, candidate_id: str, channel: str = "phone") -> Call:
        with self.db.session() as s:
            cand = s.get(Candidate, candidate_id)
            if cand is None:
                raise ValueError("unknown candidate")
            jv = self.job_version(s, self.jobs[cand.job_id])
            attempt = len(cand.calls) + 1
            call = Call(candidate_id=cand.id, job_version_id=jv.id, channel=channel, attempt_no=attempt)
            s.add(call)
            cand.status = "calling"
            s.flush()
            audit(s, "call_created", call.id, channel=channel, attempt=attempt, rubric_version=jv.rubric_version)
            s.commit()
            return call

    def load_call(self, s, call_id: str) -> Call | None:
        return s.get(Call, call_id)

    def save_call_result(self, call_id: str, script: CallScript, *, quality: dict | None, audio_path: str | None,
                         interrupted_turns: set[int] | None = None) -> None:
        with self.db.session() as s:
            call = s.get(Call, call_id)
            call.turns = [
                Turn(idx=t.idx, speaker=t.speaker, text=t.text, phase=t.phase, question_id=t.question_id, kind=t.kind,
                     t_start=t.t_start, t_end=t.t_end, interrupted=t.idx in (interrupted_turns or set()))
                for t in script.turns
            ]
            call.flags = sorted(script.flags)
            call.gate_facts = script.facts.model_dump()
            call.quality = quality
            call.audio_path = audio_path
            call.end_reason = script.end_reason or "dropped"
            call.status = "completed" if script.completed else "dropped"
            call.ended_at = datetime.now(timezone.utc)
            if call.started_at is None:
                call.started_at = call.created_at
            audit(s, "call_ended", call_id, end_reason=call.end_reason, flags=call.flags)
            s.commit()

    # ---- retention
    def purge_old_audio(self) -> int:
        """Delete recordings older than audio_retention_days (transcripts and scores are kept)."""
        from datetime import timedelta

        cutoff = datetime.now(timezone.utc) - timedelta(days=self.settings.audio_retention_days)
        n = 0
        with self.db.session() as s:
            for call in s.scalars(select(Call).where(Call.audio_path.is_not(None))):
                ended = call.ended_at or call.created_at
                if ended.tzinfo is None:
                    ended = ended.replace(tzinfo=timezone.utc)
                if ended < cutoff:
                    try:
                        Path(call.audio_path).unlink(missing_ok=True)
                    except OSError:
                        continue
                    call.audio_path = None
                    audit(s, "audio_purged", call.id)
                    n += 1
            s.commit()
        return n

    # ---- scoring
    async def score(self, call_id: str, scorer: Scorer | None = None) -> None:
        scorer = scorer or self.scorer
        with self.db.session() as s:
            call = s.get(Call, call_id)
            call.scoring_status = "running"
            s.commit()
            job = self.job_from_version(call.job_version)
            turns = [TurnView(t.speaker, t.text, t.question_id, t.kind, t.phase) for t in call.turns]
            facts = GateFacts(**call.gate_facts) if call.gate_facts else None
            flags, quality = list(call.flags or []), call.quality
        try:
            result = await score_call(job, turns, scorer, gate_facts=facts, call_flags=flags, quality=quality)
        except Exception as e:  # noqa: BLE001
            log.exception("scoring failed for %s", call_id)
            with self.db.session() as s:
                call = s.get(Call, call_id)
                call.scoring_status, call.error = "error", str(e)
                s.commit()
            return
        with self.db.session() as s:
            call = s.get(Call, call_id)
            call.scores = [
                Score(question_id=d.question_id, value=d.value, quote=d.quote, rationale=d.rationale, confidence=d.confidence,
                      runs=d.runs, rubric_version=job.rubric_version, model=scorer.model)
                for d in result.scores
            ]
            rec = result.recommendation
            s.add(RecommendationRow(call_id=call_id, outcome=rec.outcome.value, weighted_score=rec.weighted_score,
                                    reasons=rec.reasons, flags=rec.flags,
                                    gate={**result.gate.model_dump(), "facts": result.gate_facts.model_dump()}))
            call.scoring_status = "done"
            if call.candidate.status == "calling":
                call.candidate.status = "screened"
            audit(s, "scored", call_id, outcome=rec.outcome.value, weighted=rec.weighted_score,
                  rubric_version=job.rubric_version, model=scorer.model, redactions=result.redactions)
            s.commit()
