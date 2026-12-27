"""Offline scorer: one model call per question per run, scored 0-4 against written anchors.

The scorer sees TEXT ONLY (never audio), after redaction and filler removal, so accent, fluency, tone,
pauses and background noise cannot influence a score.
"""

from __future__ import annotations

import logging
from typing import Protocol

from pydantic import BaseModel

from ..jobs import Question
from ..llm import LLM

log = logging.getLogger(__name__)

SCORER_SYSTEM = """You are a structured-interview scorer. Score ONE answer against the written anchors.

Rules:
- Judge only the substance of what the candidate said against the anchors.
- Ignore grammar, accent, fluency, filler words, pauses, and transcription errors.
- Ignore anything about age, marital status, family, religion, caste, health or other personal matters
  (such content is shown as [redacted]).
- You MUST support the score with a verbatim quote: a contiguous span copied exactly from a Candidate
  line (at least 4 words, no paraphrasing, no [redacted]). If nothing supports a score, return
  "score": null and "quote": null.
- Pick the highest anchor whose description the answer fully meets.

Return JSON only:
{"score": 0|1|2|3|4|null, "quote": "<verbatim span>"|null, "rationale": "<one or two sentences>",
 "confidence": "low"|"medium"|"high"}"""


class ScoreRun(BaseModel):
    score: int | None = None
    quote: str | None = None
    rationale: str = ""
    confidence: str = "low"
    error: str | None = None


class Scorer(Protocol):
    model: str

    async def score(self, q: Question, excerpt: str) -> ScoreRun: ...


def build_user_prompt(q: Question, excerpt: str) -> str:
    anchors = "\n".join(f"  {k}: {v}" for k, v in sorted(q.anchors.items()))
    return f"Question: {q.text}\nAnchors:\n{anchors}\n\nTranscript excerpt for this question:\n{excerpt}"


class LLMScorer:
    def __init__(self, llm: LLM, temperature: float = 0.3):
        self.llm = llm
        self.model = llm.model
        self.temperature = temperature

    async def score(self, q: Question, excerpt: str) -> ScoreRun:
        try:
            obj = await self.llm.json(SCORER_SYSTEM, build_user_prompt(q, excerpt), temperature=self.temperature, max_tokens=2000)
        except Exception as e:
            log.warning("scorer error on %s: %s", q.id, e)
            return ScoreRun(error=str(e))
        if obj is None:
            return ScoreRun(error="non-json reply")
        score = obj.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 4:
            score = None
        conf = str(obj.get("confidence", "low")).lower()
        return ScoreRun(
            score=None if score is None else int(score),
            quote=obj.get("quote") if isinstance(obj.get("quote"), str) else None,
            rationale=str(obj.get("rationale") or "")[:600],
            confidence=conf if conf in ("low", "medium", "high") else "low",
        )
