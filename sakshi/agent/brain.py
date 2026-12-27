"""The dialog 'brain': classifies what the candidate said and proposes at most one neutral probe.

Isolation rule: the brain only ever receives an `InterviewQuestion` (text + probe hint). It never sees
weights, rubric anchors, thresholds or scores, so it cannot judge the candidate mid-call.
"""

from __future__ import annotations

import logging
import re
from typing import Literal, Protocol

from pydantic import BaseModel

from ..gates import GateFacts, canonical_city, parse_gate_facts
from ..jobs import InterviewQuestion
from ..llm import LLM

log = logging.getLogger(__name__)

Intent = Literal["answer", "repeat", "clarify", "reschedule", "human", "accommodation"]


class Assessment(BaseModel):
    intent: Intent = "answer"
    needs_probe: bool = False
    probe: str | None = None
    reply: str | None = None  # clarification text, for intent == "clarify"
    gate: GateFacts | None = None  # only for gate questions


class Brain(Protocol):
    async def assess(self, q: InterviewQuestion, answer: str, latest: str, probe_allowed: bool) -> Assessment: ...

    async def interpret_confirmation(self, readback: str, reply: str, facts: GateFacts) -> tuple[bool, GateFacts]: ...


# ------------------------------------------------------------------ LLM brain
ASSESS_SYSTEM = """You help Sakshi, an AI assistant running a short structured phone screen.
You do NOT evaluate candidates and you never comment on how good an answer is.

Given the interview question, the candidate's latest reply, and everything they have said so far for it,
return JSON only:
{"intent": "answer|repeat|clarify|reschedule|human|accommodation",
 "needs_probe": true|false,
 "probe": "<one short neutral follow-up question, or null>",
 "reply": "<for clarify only: one neutral sentence rephrasing the question, else null>"}

Intent rules (judge the LATEST reply):
- "repeat": they ask to hear the question again or did not hear it.
- "clarify": they ask what the question means.
- "reschedule": they say it is not a good time, they are busy, or ask to be called later.
- "human": they ask to speak to a person / recruiter instead.
- "accommodation": they mention a need such as hearing difficulty or ask for an adjustment.
- otherwise "answer" (including partial answers and "I don't know").

Probe rules (only when intent is "answer" and probing is allowed):
- Set needs_probe true only if the answer is vague, very short, or lacks a concrete example.
- The probe must follow the probe hint, be one sentence, under 25 words, and neutral.
- Never praise or criticise. Never ask about age, marriage, family, children, religion, caste, health,
  or any personal life topic."""

GATE_SYSTEM = """You help Sakshi, an AI phone screener, record eligibility facts. You do not evaluate.
Return JSON only:
{"intent": "answer|repeat|clarify|reschedule|human|accommodation",
 "notice_days": <integer days or null>, "location": "<current city or null>",
 "open_to_relocate": true|false|null, "expected_ctc_lpa": <number, lakhs per annum, or null>,
 "reply": "<for clarify only: one neutral sentence, else null>"}
Conversions: 1 month = 30 days, 1 week = 7 days, immediate joiner = 0. Speech-to-text may write "lakhs"
as "locks", "lacs" or "lax". 1 crore = 100 lakhs. If they give a range, use the upper value.
Use null when something was not said. Intent rules: "repeat" (asked to hear again), "clarify" (asked what
it means), "reschedule" (not a good time), "human" (wants a person), "accommodation" (needs an adjustment)."""

CONFIRM_SYSTEM = """You help Sakshi, an AI phone screener. Sakshi read back the candidate's details and the
candidate replied. Return JSON only:
{"confirmed": true|false, "notice_days": <int or null>, "location": "<city or null>",
 "open_to_relocate": true|false|null, "expected_ctc_lpa": <number or null>}
"confirmed" is true if they agreed or gave corrections. Fill a field ONLY if the candidate stated a new or
corrected value for it in this reply; otherwise null. 1 month = 30 days; lakhs may appear as "locks"/"lacs"."""


def _f(x) -> float | None:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _gate_from(obj: dict) -> GateFacts:
    notice = _f(obj.get("notice_days"))
    reloc = obj.get("open_to_relocate")
    return GateFacts(
        notice_days=None if notice is None else int(round(notice)),
        location=canonical_city(obj.get("location")) if isinstance(obj.get("location"), str) else None,
        open_to_relocate=reloc if isinstance(reloc, bool) else None,
        expected_ctc_lpa=_f(obj.get("expected_ctc_lpa")),
    )


def _intent(obj: dict) -> Intent:
    v = str(obj.get("intent", "answer")).lower()
    return v if v in ("answer", "repeat", "clarify", "reschedule", "human", "accommodation") else "answer"  # type: ignore[return-value]


class LLMBrain:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.fallback = OfflineBrain()

    async def assess(self, q: InterviewQuestion, answer: str, latest: str, probe_allowed: bool) -> Assessment:
        try:
            if q.kind == "gate":
                obj = await self.llm.json(
                    GATE_SYSTEM, f"Question: {q.text}\nLatest reply: {latest}\nEverything said for this question: {answer}"
                )
                if obj is None:
                    raise ValueError("no json")
                # model values win; regex fills anything the model missed
                gate = parse_gate_facts(answer).merged(_gate_from(obj))
                return Assessment(intent=_intent(obj), gate=gate, reply=obj.get("reply"))

            user = (
                f"Question: {q.text}\nProbe hint: {q.probe_hint or 'Ask for a specific example.'}\n"
                f"Probing allowed: {'yes' if probe_allowed else 'no'}\n"
                f"Latest reply: {latest}\nEverything said so far for this question: {answer}"
            )
            obj = await self.llm.json(ASSESS_SYSTEM, user)
            if obj is None:
                raise ValueError("no json")
            probe = obj.get("probe") if isinstance(obj.get("probe"), str) else None
            return Assessment(
                intent=_intent(obj),
                needs_probe=bool(obj.get("needs_probe")) and probe_allowed and bool(probe),
                probe=probe,
                reply=obj.get("reply") if isinstance(obj.get("reply"), str) else None,
            )
        except Exception as e:  # network / parse errors must never break the call
            log.warning("brain.assess fell back to offline: %s", e)
            return await self.fallback.assess(q, answer, latest, probe_allowed)

    async def interpret_confirmation(self, readback: str, reply: str, facts: GateFacts) -> tuple[bool, GateFacts]:
        try:
            obj = await self.llm.json(CONFIRM_SYSTEM, f"Sakshi read back: {readback}\nCandidate replied: {reply}")
            if obj is None:
                raise ValueError("no json")
            updated = facts.merged(_gate_from(obj))
            return bool(obj.get("confirmed", True)), updated
        except Exception as e:
            log.warning("brain.interpret_confirmation fell back to offline: %s", e)
            return await self.fallback.interpret_confirmation(readback, reply, facts)


# ------------------------------------------------------------------ offline brain (tests / no network)
_REPEAT_RE = re.compile(r"\b(repeat|say that again|pardon|didn'?t (catch|hear)|come again|one more time)\b", re.I)
_CLARIFY_RE = re.compile(r"\b(what do you mean|what does that mean|not sure what you mean|can you explain the question)\b", re.I)
_RESCHEDULE_RE = re.compile(r"\b(not a good time|call (me )?(back )?later|busy right now|driving|in a meeting|reschedule)\b", re.I)
_HUMAN_RE = re.compile(r"\b(talk|speak) (to|with) (a |an )?(human|person|real person|recruiter|someone)\b", re.I)
_ACCOMMODATION_RE = re.compile(r"\b(hard of hearing|hearing (aid|difficult|problem|impair)|accommodat|disabilit|speak (more )?slowly)\b", re.I)


def classify_intent(text: str) -> Intent:
    if _HUMAN_RE.search(text):
        return "human"
    if _RESCHEDULE_RE.search(text):
        return "reschedule"
    if _ACCOMMODATION_RE.search(text):
        return "accommodation"
    if _REPEAT_RE.search(text) and len(text.split()) < 15:
        return "repeat"
    if _CLARIFY_RE.search(text) and len(text.split()) < 20:
        return "clarify"
    return "answer"


class OfflineBrain:
    """Deterministic heuristics; used in tests, offline simulation, and as the LLM fallback."""

    def __init__(self, probe_below_words: int = 25):
        self.probe_below_words = probe_below_words

    async def assess(self, q: InterviewQuestion, answer: str, latest: str, probe_allowed: bool) -> Assessment:
        intent = classify_intent(latest)
        if q.kind == "gate":
            return Assessment(intent=intent, gate=parse_gate_facts(answer))
        short = len(answer.split()) < self.probe_below_words
        needs = intent == "answer" and probe_allowed and short
        return Assessment(
            intent=intent,
            needs_probe=needs,
            probe=(GENERIC_PROBE if needs else None),
        )

    async def interpret_confirmation(self, readback: str, reply: str, facts: GateFacts) -> tuple[bool, GateFacts]:
        return True, facts.merged(parse_gate_facts(reply))


GENERIC_PROBE = "Could you walk me through one specific example?"
