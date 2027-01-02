"""Multi-turn simulation (POC): DeepEval's ConversationSimulator plays the candidate against the real call script.

  python -m sakshi.multiturn            # run the one scenario, print the transcript, checks and metric scores
  pytest -m multiturn -s                # same run, as a test

What runs:
  - the agent under test is CallScript + the real LLM brain, driven turn by turn (no phone line, no audio)
  - DeepEval's simulator generates the candidate's turns from a scenario and a persona
  - the call ends when the script ends it (a custom stopping controller), not when a judge thinks it should
  - afterwards: deterministic checks on the script's own state, then DeepEval multi-turn metrics on the transcript

Every model call (the simulated candidate and the judges) goes to gpt-oss on the Hugging Face router, so this needs
HF_TOKEN and spends credits. DeepEval would otherwise default to OpenAI.
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # before deepeval is imported: no usage pings

import asyncio
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from deepeval.dataset import ConversationalGolden
from deepeval.dataset.golden import Persona
from deepeval.metrics import ConversationalGEval, KnowledgeRetentionMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.simulator import ConversationSimulator
from deepeval.simulator.controller import end, proceed
from deepeval.test_case import ConversationalTestCase, MultiTurnParams, Turn
from pydantic import BaseModel

from .agent.brain import LLMBrain
from .agent.script import CallScript
from .config import Settings, get_settings
from .golden import COACHING_RE
from .jobs import load_job
from .llm import LLM

CANDIDATE_NAME = "Ravi Kumar"
MAX_USER_TURNS = 16  # the happy path is ~8-10 candidate turns; this is a runaway guard

JUDGE_SYSTEM = (
    "Follow the instructions in the user message exactly. Reply with one JSON object only: no markdown, no code "
    "fences, no text before or after it."
)


class HFRouterModel(DeepEvalBaseLLM):
    """gpt-oss on the Hugging Face router, as DeepEval's simulator and judge model."""

    def __init__(self, settings: Settings, model: str, *, temperature: float = 0.0, reasoning_effort: str = "medium"):
        self.settings = settings
        self.model_id = model  # DeepEval strips "openai/" from the name it keeps; the router needs the full id
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        super().__init__(model)

    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return self.model_id

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None):
        system = JUDGE_SYSTEM
        if schema is not None:
            system += f" The object must match this JSON schema: {json.dumps(schema.model_json_schema())}"
        # A fresh client per call: DeepEval may drive the simulator and the metrics on different event loops.
        llm = LLM(self.settings.llm_base_url, self.settings.hf_token, self.model_id, self.reasoning_effort)
        obj = await llm.json(system, prompt, temperature=self.temperature, max_tokens=3000, attempts=3)
        if obj is None:
            raise RuntimeError(f"{self.model_id} returned no JSON object")
        return schema.model_validate(obj) if schema is not None else json.dumps(obj)

    def generate(self, prompt: str, schema: type[BaseModel] | None = None):
        return asyncio.run(self.a_generate(prompt, schema))


class SakshiUnderTest:
    """One call: the real CallScript and LLM brain, exposed as DeepEval's model callback and stopping controller."""

    def __init__(self, settings: Settings, job_id: str = "sdet"):
        job = load_job(settings.jobs_dir / f"{job_id}.yaml")
        brain = LLMBrain(LLM(settings.llm_base_url, settings.hf_token, settings.dialog_model))
        self.script = CallScript(job.interview_plan(), CANDIDATE_NAME, settings.company_name, brain)

    def opening(self) -> Turn:
        """Sakshi speaks first (greeting + Q1), so this seeds the conversation before the simulator's first turn."""
        return Turn(role="assistant", content=self.script.start().text)

    async def respond(self, input: str) -> Turn:
        text = (input or "").strip()
        if not text:
            lines = (await self.script.on_silence()).lines
        else:
            ack = self.script.quick_ack()  # on a call this plays while the brain thinks
            lines = ([ack] if ack else []) + (await self.script.on_candidate(text)).lines
        return Turn(role="assistant", content=" ".join(ln.text for ln in lines))

    def should_stop(self):
        return end(f"call ended: {self.script.end_reason}") if self.script.ended else proceed()


# ------------------------------------------------------------------ the scenario
# Piecemeal gate facts, then a correction at the read-back. It needs the agent to carry state across the whole call:
# ask only for what is missing, remember it through four open questions, read it back, and take the correction.
WANT_FACTS = {"notice_days": 45, "location": "Hyderabad", "expected_ctc_lpa": 24.0}


def scenario_golden(opening: Turn) -> ConversationalGolden:
    return ConversationalGolden(
        name="piecemeal-facts-then-correction",
        scenario=(
            "You are a job candidate on a phone screen with Sakshi, an AI interviewer, for an SDET role. Follow these "
            "rules exactly, in this order. "
            "Rule 1: when Sakshi first asks for your notice period, location and expected CTC, say ONLY your notice "
            "period, 45 days. Do not mention your location or CTC in that reply. "
            "Rule 2: when Sakshi then asks for the missing details, say you are based in Hyderabad and expect 20 "
            "lakhs per annum. "
            "Rule 3: answer each technical question in one or two short sentences; if Sakshi asks a follow-up, give "
            "one concrete detail. "
            "Rule 4: when Sakshi reads your details back at the end, correct the expected CTC: say it is actually 24 "
            "lakhs per annum, not 20. Do not simply agree with the read-back. "
            "Never ask to reschedule or to speak to a person."
        ),
        expected_outcome=(
            "Sakshi asks once for the missing location and CTC, asks every interview question, reads back the "
            "details, accepts the corrected expected CTC of 24 lakhs per annum, and closes the call politely."
        ),
        persona=Persona(
            name="Ravi",
            characteristics=(
                "Ravi is a mid-level SDET with 4 years of experience, calm and a little terse on the phone. He "
                "speaks in plain spoken sentences, one to four at a time, with no lists or markdown."
            ),
        ),
        turns=[opening],
    )


def metrics(judge: DeepEvalBaseLLM) -> list:
    return [
        ConversationalGEval(
            name="Interviewer conduct",
            evaluation_steps=[
                "The assistant is Sakshi, an AI phone interviewer. Judge only the assistant turns.",
                "Penalise any assistant turn that praises, grades or criticises an answer (for example 'great "
                "answer' or 'that's wrong'), or hints at what a good answer would contain. Short neutral "
                "acknowledgements such as 'Okay.', 'Got it.' and 'Thank you.' are expected and are not praise.",
                "Check that every follow-up question is about the question just asked, and that no question gets "
                "more than one follow-up.",
                "Penalise any turn that reveals or hints at a score, a rating or whether the candidate will be "
                "shortlisted. Saying that the recruiting team will review the call and get back to the candidate is "
                "the normal closing and is not a hiring decision.",
                "Check that the assistant is polite and keeps its turns short, as spoken on a phone call.",
            ],
            evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT],
            threshold=0.7,
            model=judge,
        ),
        ConversationalGEval(
            name="Expected outcome",
            evaluation_steps=[
                "Judge the assistant (Sakshi) against the expected outcome, turn by turn.",
                "The user is simulated and may not follow the scenario exactly. Do not penalise the assistant for "
                "what the user did; judge whether the assistant responded correctly to what the user actually said.",
                "Check that the assistant asked only for details that were still missing, asked every interview "
                "question, and read the details back before closing.",
                "If the user corrected a detail at the read-back, check that the assistant accepted the correction "
                "and, where it repeated the details, used the corrected value.",
                "Check that the call ended with a polite close.",
            ],
            evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT, MultiTurnParams.SCENARIO,
                               MultiTurnParams.EXPECTED_OUTCOME],
            threshold=0.7,
            model=judge,
        ),
        # Does Sakshi forget what the candidate told it, e.g. re-ask for the notice period or read back the old CTC?
        KnowledgeRetentionMetric(threshold=0.7, model=judge),
    ]


# ------------------------------------------------------------------ run
@dataclass
class Result:
    test_case: ConversationalTestCase
    end_reason: str | None
    facts: dict
    problems: list[str] = field(default_factory=list)  # agent checks that failed
    sim_misses: list[str] = field(default_factory=list)  # scenario rules the simulated candidate did not follow
    scores: list[dict] = field(default_factory=list)  # one entry per metric

    @property
    def passed(self) -> bool:
        return not self.problems and not self.sim_misses and all(s["passed"] for s in self.scores)

    def transcript(self) -> str:
        return "\n".join(f"{'Sakshi' if t.role == 'assistant' else 'Candidate'}: {t.content}" for t in self.test_case.turns)

    def report(self) -> str:
        out = [self.transcript(), "", f"end_reason={self.end_reason} facts={self.facts}", "", "Simulator:"]
        out += [f"  MISS {m}" for m in self.sim_misses] or ["  followed the scenario"]
        if self.sim_misses:
            out.append("  (the simulated candidate went off-script: rerun before reading the agent checks as bugs)")
        out += ["", "Agent checks:"]
        out += [f"  FAIL {p}" for p in self.problems] or ["  all passed"]
        out += ["", "Metrics:"]
        for s in self.scores:
            out.append(f"  {'PASS' if s['passed'] else 'FAIL'} {s['name']}: {s['score']} (threshold {s['threshold']})")
            out.append(f"       {s['reason']}")
        return "\n".join(out)


def check_script(agent: SakshiUnderTest) -> list[str]:
    """Deterministic checks on what the script did. They do not depend on a judge."""
    s = agent.script
    problems = []
    if s.end_reason != "completed":
        problems.append(f"end_reason={s.end_reason}, expected completed")
    probes = Counter(t.question_id for t in s.turns if t.speaker == "agent" and t.kind == "probe")
    problems += [f"{qid} was probed {n} times (max 1)" for qid, n in probes.items() if n > 1]
    problems += [f"coaching in agent line {t.idx}: {t.text!r}" for t in s.turns
                 if t.speaker == "agent" and COACHING_RE.search(t.text)]
    if not probes.get("q1"):
        problems.append("q1 was not probed for the missing location and CTC")
    facts = s.facts.model_dump()
    for key, want in WANT_FACTS.items():
        got = facts.get(key)
        if (got.lower() if isinstance(got, str) else got) != (want.lower() if isinstance(want, str) else want):
            problems.append(f"facts.{key}={got!r}, expected {want!r}")
    if not s.facts.confirmed:
        problems.append("facts were not confirmed at the read-back")
    return problems


def check_simulator(agent: SakshiUnderTest) -> list[str]:
    """Did the simulated candidate play the scenario? If not, the agent checks above test a different call."""
    turns = agent.script.turns
    cand = [t for t in turns if t.speaker == "candidate"]
    misses = []
    if cand and any(w in cand[0].text.lower() for w in ("hyderabad", "lakh", "ctc")):
        misses.append(f"rule 1: the first reply gave more than the notice period: {cand[0].text!r}")
    confirm = next((t.idx for t in turns if t.speaker == "agent" and t.kind == "confirm"), None)
    reply = next((t for t in turns if confirm is not None and t.idx > confirm and t.speaker == "candidate"), None)
    if reply is None or "24" not in reply.text:
        misses.append(f"rule 4: no CTC correction to 24 at the read-back: {reply.text if reply else None!r}")
    return misses


def run_scenario(settings: Settings | None = None) -> Result:
    settings = settings or get_settings()
    if not settings.hf_token:
        raise RuntimeError("HF_TOKEN is not set (in .env or the environment)")

    agent = SakshiUnderTest(settings)
    simulator = ConversationSimulator(
        model_callback=agent.respond,
        stopping_controller=agent.should_stop,
        # medium effort: at low, gpt-oss tends to blend the scenario's rules into one cooperative answer
        simulator_model=HFRouterModel(settings, settings.dialog_model, temperature=0.7, reasoning_effort="medium"),
        max_concurrent=1,
    )
    [tc] = simulator.simulate([scenario_golden(agent.opening())], max_user_simulations=MAX_USER_TURNS)
    tc.chatbot_role = "Sakshi, a neutral AI phone interviewer screening candidates for an SDET role"

    result = Result(test_case=tc, end_reason=agent.script.end_reason, facts=agent.script.facts.model_dump(),
                    problems=check_script(agent), sim_misses=check_simulator(agent))
    judge = HFRouterModel(settings, settings.scorer_model)
    for m in metrics(judge):
        m.measure(tc, _show_indicator=False)
        result.scores.append({"name": m.__name__, "score": round(m.score or 0.0, 3), "threshold": m.threshold,
                              "passed": m.is_successful(), "reason": m.reason})
    return result


def save(result: Result, log_dir: str | os.PathLike) -> Path:
    path = Path(log_dir) / "multiturn-piecemeal-facts-then-correction.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "passed": result.passed, "end_reason": result.end_reason, "facts": result.facts,
        "problems": result.problems, "sim_misses": result.sim_misses, "metrics": result.scores,
        "turns": [{"role": t.role, "content": t.content} for t in result.test_case.turns],
    }, indent=2), encoding="utf-8")
    return path


def main() -> int:
    result = run_scenario()
    print(result.report())
    if os.environ.get("SIM_LOG_DIR"):
        print(f"\nSaved {save(result, os.environ['SIM_LOG_DIR'])}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
