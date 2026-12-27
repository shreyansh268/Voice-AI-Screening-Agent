"""Deterministic decision rules. No model is involved here; every outcome lists its reasons.

The output is a RECOMMENDATION. Only a recruiter's Decision changes a candidate's status.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

from .gates import GateResult
from .jobs import Job
from .textutil import fmt_number

# Any of these sends the call to a human, whatever the score.
HUMAN_FLAGS_PREFIXES = (
    "poor_audio", "low_confidence", "no_quote", "inconsistent", "dropped_call", "accommodation_requested",
    "human_requested", "reschedule_requested", "max_duration", "gate_unknown", "scoring_error", "no_answer",
)


class Outcome(str, Enum):
    SHORTLIST = "recommend_shortlist"
    HOLD = "hold"
    DECLINE = "recommend_decline"
    HUMAN = "human_review"


class QuestionScore(BaseModel):
    question_id: str
    value: float | None  # None = no valid quote -> no score
    confidence: str = "medium"


class Recommendation(BaseModel):
    outcome: Outcome
    weighted_score: float
    reasons: list[str]
    flags: list[str]


def weighted_score(job: Job, scores: dict[str, QuestionScore]) -> float:
    total = 0.0
    for q in job.open_questions:
        s = scores.get(q.id)
        if s and s.value is not None:
            total += s.value / 4 * q.weight
    return round(total, 1)


def decide(job: Job, scores: dict[str, QuestionScore], gate: GateResult, flags: list[str]) -> Recommendation:
    t = job.thresholds
    flags = sorted(set(flags) | ({"gate_unknown"} if gate.unknown else set()))
    ws = weighted_score(job, scores)
    reasons = [f"weighted score {fmt_number(ws)}/100"] + gate.reasons

    core_low = [
        q.id for q in job.open_questions
        if q.core and (scores.get(q.id) is None or scores[q.id].value is None or scores[q.id].value < t.core_min_score)
    ]
    for qid in core_low:
        v = scores.get(qid).value if scores.get(qid) else None
        reasons.append(f"core {qid}={'none' if v is None else fmt_number(v)} < {fmt_number(t.core_min_score)}")

    human = [f for f in flags if f.startswith(HUMAN_FLAGS_PREFIXES)]
    if human:
        return Recommendation(
            outcome=Outcome.HUMAN, weighted_score=ws, flags=flags,
            reasons=[f"needs human review: {', '.join(human)}"] + reasons,
        )
    if gate.must_have_failed:
        return Recommendation(outcome=Outcome.DECLINE, weighted_score=ws, flags=flags,
                              reasons=["must-have gate missed"] + reasons)
    if ws < t.decline_below:
        return Recommendation(outcome=Outcome.DECLINE, weighted_score=ws, flags=flags,
                              reasons=[f"score below {fmt_number(t.decline_below)}"] + reasons)
    if gate.passed and ws >= t.shortlist_min and not core_low:
        return Recommendation(outcome=Outcome.SHORTLIST, weighted_score=ws, flags=flags,
                              reasons=[f"gates passed, score >= {fmt_number(t.shortlist_min)}, core skills >= {fmt_number(t.core_min_score)}"] + reasons)
    why = []
    if ws < t.shortlist_min:
        why.append(f"score {fmt_number(t.decline_below)}-{fmt_number(t.shortlist_min)}")
    if gate.negotiable_missed:
        why.append("negotiable gate missed")
    if core_low:
        why.append("core skill below minimum")
    return Recommendation(outcome=Outcome.HOLD, weighted_score=ws, flags=flags, reasons=["hold: " + ", ".join(why)] + reasons)
