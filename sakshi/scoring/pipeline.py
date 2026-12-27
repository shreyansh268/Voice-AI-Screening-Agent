"""Post-call pipeline: segment -> redact -> score (x2) -> validate quotes -> gates -> decision."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from pydantic import BaseModel

from ..decision import QuestionScore, Recommendation, decide
from ..gates import GateFacts, GateResult, evaluate_gates, parse_gate_facts
from ..jobs import Job, Question
from .quote_validator import validate_quote
from .redactor import redact
from .scorer import Scorer, ScoreRun

RUNS = 2
INCONSISTENT_DELTA = 2


@dataclass
class TurnView:
    speaker: str
    text: str
    question_id: str | None
    kind: str = "answer"
    phase: str = "ask"


class ScoreDetail(BaseModel):
    question_id: str
    value: float | None
    quote: str | None
    rationale: str
    confidence: str
    runs: list[dict]


class ScoringResult(BaseModel):
    scores: list[ScoreDetail]
    gate_facts: GateFacts
    gate: GateResult
    recommendation: Recommendation
    redactions: int


def segment(turns: list[TurnView], qid: str) -> tuple[str, str, int]:
    """Return (redacted excerpt for the scorer, raw candidate text for quote checks, n_redacted)."""
    lines, raw, n_red = [], [], 0
    for t in turns:
        if t.question_id != qid or t.kind == "ack":
            continue
        if t.speaker == "agent":
            lines.append(f"Interviewer: {t.text}")
        else:
            red, n = redact(t.text)
            n_red += n
            raw.append(t.text)
            lines.append(f"Candidate: {red}")
    return "\n".join(lines), " ".join(raw), n_red


async def score_question(scorer: Scorer, q: Question, excerpt: str, raw: str) -> tuple[ScoreDetail, list[str]]:
    flags: list[str] = []
    if not raw.strip():
        flags.append(f"no_answer:{q.id}")
        return ScoreDetail(question_id=q.id, value=None, quote=None, rationale="No answer captured.",
                           confidence="low", runs=[]), flags

    runs: list[ScoreRun] = await asyncio.gather(*[scorer.score(q, excerpt) for _ in range(RUNS)])
    valid = []
    run_dump = []
    for r in runs:
        ok = r.score is not None and validate_quote(r.quote, raw)
        run_dump.append({**r.model_dump(), "quote_valid": ok})
        if ok:
            valid.append(r)
    if any(r.error for r in runs) and not valid:
        flags.append("scoring_error")

    if not valid:
        flags.append(f"no_quote:{q.id}")
        return ScoreDetail(question_id=q.id, value=None, quote=None, rationale="No verifiable quote; not scored.",
                           confidence="low", runs=run_dump), flags

    scores = [r.score for r in valid]
    if max(scores) - min(scores) >= INCONSISTENT_DELTA:  # type: ignore[operator]
        flags.append(f"inconsistent:{q.id}")
    if any(r.error is None and r not in valid for r in runs):
        flags.append(f"low_confidence:{q.id}")  # a run scored but its quote failed validation
    conf_rank = {"low": 0, "medium": 1, "high": 2}
    conf = min((r.confidence for r in valid), key=lambda c: conf_rank.get(c, 0))
    if conf == "low":
        flags.append(f"low_confidence:{q.id}")
    best = valid[0]
    return ScoreDetail(
        question_id=q.id,
        value=round(sum(scores) / len(scores), 2),  # type: ignore[arg-type]
        quote=best.quote,
        rationale=best.rationale,
        confidence=conf,
        runs=run_dump,
    ), flags


def quality_flags(quality: dict | None) -> list[str]:
    if not quality:
        return []
    n = quality.get("utterances", 0)
    bad = quality.get("empty_stt", 0) + quality.get("stt_errors", 0)
    if n >= 3 and bad / n > 0.3:
        return ["poor_audio"]
    return []


async def score_call(
    job: Job,
    turns: list[TurnView],
    scorer: Scorer,
    gate_facts: GateFacts | None = None,
    call_flags: list[str] | None = None,
    quality: dict | None = None,
) -> ScoringResult:
    flags = list(call_flags or []) + quality_flags(quality)

    results = await asyncio.gather(
        *[score_question(scorer, q, *segment(turns, q.id)[:2]) for q in job.open_questions]
    )
    details = []
    for d, f in results:
        details.append(d)
        flags += f
    redactions = sum(segment(turns, q.id)[2] for q in job.open_questions)

    # Gate facts: values captured and confirmed during the call win; regex over the raw text fills gaps.
    gate_q = next(q for q in job.questions if q.kind == "gate")
    gate_text = " ".join(
        t.text for t in turns if t.speaker == "candidate" and (t.question_id == gate_q.id or t.phase == "confirm")
    )
    facts = parse_gate_facts(gate_text).merged(gate_facts or GateFacts())
    if gate_facts:
        facts.confirmed = gate_facts.confirmed
    gate = evaluate_gates(facts, job.gates)

    scores = {d.question_id: QuestionScore(question_id=d.question_id, value=d.value, confidence=d.confidence) for d in details}
    rec = decide(job, scores, gate, flags)
    return ScoringResult(scores=details, gate_facts=facts, gate=gate, recommendation=rec, redactions=redactions)
