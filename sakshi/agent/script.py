"""Deterministic call script: OPEN -> ASK Q1..Qn (max one probe each) -> CONFIRM -> CLOSE.

The script owns the flow. The brain only classifies replies and proposes probe wording; the script decides
whether a probe is allowed (one per question, within the time budget) and guardrails every generated line.
This module has no audio or network code, so the phone session and the text simulator share it.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from ..gates import GateFacts, readback
from ..jobs import InterviewPlan, InterviewQuestion
from .brain import GENERIC_PROBE, Brain, classify_intent
from .guardrails import check_agent_text

ACKS = ["Okay.", "Got it.", "Thank you."]
RESCHEDULE_LINE = "No problem. Someone from the recruiting team will reach out to find a better time. Thank you, goodbye."
HUMAN_LINE = "Sure. I'll ask a recruiter from the team to call you back. Thank you, goodbye."
ACCOMMODATION_LINE = "Thank you for letting me know. I've noted that for the recruiting team, and I'll take it slowly."
SILENCE_LINE = "Take your time. Would you like me to repeat the question?"
MOVE_ON_LINE = "That's okay, let's move on."
TIMEOUT_LINE = "I'm sorry, we've run out of time for today."


class Phase(str, Enum):
    ASK = "ask"
    CONFIRM = "confirm"
    ENDED = "ended"


@dataclass
class TurnRecord:
    idx: int
    speaker: str  # "agent" | "candidate"
    text: str
    phase: str
    question_id: str | None = None
    kind: str = "answer"  # agent: open|question|probe|ack|clarify|confirm|close|system ; candidate: answer
    t_start: float | None = None
    t_end: float | None = None


@dataclass
class Line:
    text: str
    turn: TurnRecord
    interruptible: bool = True


@dataclass
class Action:
    lines: list[Line] = field(default_factory=list)
    end: bool = False

    @property
    def text(self) -> str:
        return " ".join(line.text for line in self.lines)


@dataclass
class _QState:
    started_at: float | None = None
    probe_used: bool = False
    repeats: int = 0
    clarified: bool = False
    silences: int = 0
    answer_parts: list[str] = field(default_factory=list)


class CallScript:
    def __init__(
        self,
        plan: InterviewPlan,
        candidate_name: str,
        company: str,
        brain: Brain,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.plan = plan
        self.first_name = (candidate_name or "").split()[0] if candidate_name and candidate_name.strip() else "there"
        self.company = company
        self.brain = brain
        self.clock = clock

        self.phase = Phase.ASK
        self.qi = 0
        self.q: dict[str, _QState] = {q.id: _QState() for q in plan.questions}
        self.turns: list[TurnRecord] = []
        self.flags: set[str] = set()
        self.facts = GateFacts()
        self.end_reason: str | None = None
        self.confirm_rounds = 0
        self._acks = itertools.cycle(ACKS)

    # ------------------------------------------------------------------ helpers
    @property
    def current(self) -> InterviewQuestion | None:
        return self.plan.questions[self.qi] if self.qi < len(self.plan.questions) else None

    @property
    def ended(self) -> bool:
        return self.phase == Phase.ENDED

    @property
    def completed(self) -> bool:
        return self.end_reason == "completed"

    def _turn(self, speaker: str, text: str, kind: str, qid: str | None = None) -> TurnRecord:
        t = TurnRecord(
            idx=len(self.turns), speaker=speaker, text=text, phase=self.phase.value,
            question_id=qid if qid is not None else (self.current.id if self.current and self.phase == Phase.ASK else None),
            kind=kind,
        )
        self.turns.append(t)
        return t

    def _line(self, text: str, kind: str, interruptible: bool = True, qid: str | None = None) -> Line:
        return Line(text=text, turn=self._turn("agent", text, kind, qid), interruptible=interruptible)

    def _ask_current(self, prefix: str | None = None) -> list[Line]:
        q = self.current
        assert q is not None
        st = self.q[q.id]
        if st.started_at is None:
            st.started_at = self.clock()
        lines = [self._line(prefix, "system")] if prefix else []
        lines.append(self._line(q.text, "question"))
        return lines

    def _end(self, text: str, reason: str) -> Action:
        line = self._line(text, "close", interruptible=False)
        self.phase = Phase.ENDED
        self.end_reason = reason
        return Action([line], end=True)

    def static_lines(self) -> list[str]:
        """Fixed lines worth pre-synthesizing (TTS cache) before the call connects."""
        return [q.text for q in self.plan.questions] + ACKS + [
            SILENCE_LINE, MOVE_ON_LINE, ACCOMMODATION_LINE, RESCHEDULE_LINE, HUMAN_LINE, GENERIC_PROBE, "Sure.",
        ]

    # ------------------------------------------------------------------ public API
    def start(self) -> Action:
        opening = (
            f"Hi {self.first_name}, this is Sakshi, an AI assistant from {self.company}, calling about the "
            f"{self.plan.title} role. This call is recorded. Let's begin."
        )
        lines = [self._line(opening, "open", interruptible=False)]
        lines += self._ask_current()
        return Action(lines)

    def quick_ack(self) -> Line | None:
        """A neutral, pre-cached acknowledgement played the instant an answer ends, to mask model latency."""
        if self.phase != Phase.ASK:
            return None
        return self._line(next(self._acks), "ack")

    async def on_candidate(self, text: str, t_start: float | None = None, t_end: float | None = None) -> Action:
        text = (text or "").strip()
        if self.ended or not text:
            return Action()
        turn = self._turn("candidate", text, "answer")
        turn.t_start, turn.t_end = t_start, t_end
        if self.phase == Phase.ASK:
            return await self._handle_answer(text)
        return await self._handle_confirm(text)

    async def on_silence(self) -> Action:
        if self.ended:
            return Action()
        if self.phase == Phase.CONFIRM:
            return self._close()
        q = self.current
        assert q is not None
        st = self.q[q.id]
        st.silences += 1
        if st.silences == 1 and not st.answer_parts:
            return Action([self._line(SILENCE_LINE, "system")])
        if not st.answer_parts:
            self.flags.add(f"no_answer:{q.id}")
        return self._advance(prefix=MOVE_ON_LINE if not st.answer_parts else None)

    def force_end(self, reason: str = "max_duration") -> Action:
        if self.ended:
            return Action()
        self.flags.add(reason)
        return self._end(f"{TIMEOUT_LINE} The recruiting team will be in touch. Thank you, goodbye.", reason)

    def mark_dropped(self) -> None:
        if not self.ended:
            self.flags.add("dropped_call")
            self.phase = Phase.ENDED
            self.end_reason = "dropped"

    # ------------------------------------------------------------------ ASK phase
    async def _handle_answer(self, text: str) -> Action:
        q = self.current
        assert q is not None
        st = self.q[q.id]
        st.answer_parts.append(text)
        full = " ".join(st.answer_parts)
        elapsed = self.clock() - st.started_at if st.started_at is not None else 0.0
        probe_allowed = not st.probe_used and elapsed < q.time_budget_s

        a = await self.brain.assess(q, full, text, probe_allowed)

        if a.intent in ("repeat", "clarify"):
            st.answer_parts.pop()
            if a.intent == "clarify" and not st.clarified:
                ok, _ = check_agent_text(a.reply)
                if ok:
                    st.clarified = True
                    return Action([self._line(a.reply, "clarify")])  # type: ignore[arg-type]
            st.repeats += 1
            if st.repeats <= 2:
                return Action(self._ask_current(prefix="Sure."))
            return self._advance()
        if a.intent == "reschedule":
            self.flags.add("reschedule_requested")
            return self._end(RESCHEDULE_LINE, "reschedule_requested")
        if a.intent == "human":
            self.flags.add("human_requested")
            return self._end(HUMAN_LINE, "human_requested")
        if a.intent == "accommodation":
            self.flags.add("accommodation_requested")
            st.answer_parts.pop()
            return Action([self._line(ACCOMMODATION_LINE, "system")] + self._ask_current(prefix="Here is the question again."))

        # intent == "answer"
        if q.kind == "gate":
            if a.gate:
                self.facts = self.facts.merged(a.gate)
            missing = self.facts.missing()
            if missing and probe_allowed:
                st.probe_used = True
                return Action([self._line(f"Could you also tell me your {_join(missing)}?", "probe")])
            return self._advance()

        if a.needs_probe and probe_allowed:
            st.probe_used = True
            probe = a.probe if check_agent_text(a.probe)[0] else GENERIC_PROBE
            return Action([self._line(probe, "probe")])  # type: ignore[arg-type]
        return self._advance()

    def _advance(self, prefix: str | None = None) -> Action:
        self.qi += 1
        if self.current is not None:
            return Action(self._ask_current(prefix=prefix))
        self.phase = Phase.CONFIRM
        pre = [self._line(prefix, "system")] if prefix else []
        return Action(pre + [self._confirm_prompt()])

    # ------------------------------------------------------------------ CONFIRM phase
    def _confirm_prompt(self) -> Line:
        rb = readback(self.facts)
        missing = self.facts.missing()
        if rb and not missing:
            text = f"Before we wrap up, let me confirm a few details: {rb}. Is that correct?"
        elif rb:
            text = f"Before we wrap up, let me confirm: {rb}. I also didn't catch your {_join(missing)}. Could you tell me?"
        else:
            text = f"Before we wrap up, I didn't catch your {_join(missing)}. Could you tell me?"
        return self._line(text, "confirm")

    async def _handle_confirm(self, text: str) -> Action:
        intent = classify_intent(text)
        if intent == "human":
            self.flags.add("human_requested")
            return self._end(HUMAN_LINE, "human_requested")
        self.confirm_rounds += 1
        rb_before = readback(self.facts)
        confirmed, updated = await self.brain.interpret_confirmation(rb_before, text, self.facts)
        changed = updated.model_dump(exclude={"confirmed"}) != self.facts.model_dump(exclude={"confirmed"})
        self.facts = updated
        self.facts.confirmed = confirmed or changed

        if self.confirm_rounds < 2:
            if self.facts.missing() and (changed or not rb_before):
                return Action([self._line(f"Thanks. Could you also tell me your {_join(self.facts.missing())}?", "confirm")])
            if not confirmed and not changed:
                return Action([self._line("Sorry about that. Could you tell me the correct details?", "confirm")])
        lines = []
        if changed and readback(self.facts):
            lines.append(self._line(f"Thanks, I've noted that {readback(self.facts)}.", "confirm"))
        action = self._close()
        action.lines = lines + action.lines
        return action

    def _close(self) -> Action:
        days = self.plan.review_sla_days
        return self._end(
            f"Thank you, {self.first_name}. That's all my questions. The recruiting team will review our conversation "
            f"and get back to you within {days} working days. Have a good day!",
            "completed",
        )

    # ------------------------------------------------------------------ outputs
    def answers(self) -> dict[str, str]:
        return {qid: " ".join(st.answer_parts) for qid, st in self.q.items()}


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]
