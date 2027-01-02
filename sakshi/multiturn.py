"""Multi-turn simulation of the golden set (L2): DeepEval's simulator plays each golden case's candidate.

  python -m sakshi.multiturn                       # every golden case
  python -m sakshi.multiturn --case GD-03 -v       # one case, with the transcript
  pytest -m multiturn -s -k GD-08                  # the same, as a test

The golden runner (sakshi/golden.py) types each case's lines word for word. Here a simulated candidate says the
same content in their own words and reacts to what Sakshi actually asks: the case's `say` for a question, its
`probe_reply` for a follow-up or a repeat, and its `confirm` at the read-back. The case's expected results and
pass rules P1-P7 stay the same, so a multi-turn failure on a case that passes word for word is a robustness
finding: the agent or the scorer depends on the exact wording.

What runs, per case:
  - the agent under test is CallScript + the real LLM brain, driven turn by turn (no phone line, no audio)
  - the call ends when the script ends it (a custom stopping controller), not when a judge thinks it should
  - the real scorer scores the call, and the golden pass rules P1-P7 are applied
  - DeepEval judges: interviewer conduct, the case's expected outcome, knowledge retention
  - a fidelity judge checks the simulated candidate stuck to the case; if not, the run says so, because the
    pass rules then test a different call

Every model call goes to gpt-oss on the Hugging Face router, so this needs HF_TOKEN and spends credits.
DeepEval would otherwise default to OpenAI.
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # before deepeval is imported: no usage pings

import argparse
import asyncio
import json
import sys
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
from .golden import DEFAULT_DATASET, CaseResult, evaluate, load_dataset
from .jobs import Job, load_jobs
from .llm import LLM
from .scoring.scorer import LLMScorer

MAX_USER_TURNS = 20  # a case is ~8-12 candidate turns; this is a runaway guard
FIDELITY_THRESHOLD = 0.6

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

    def __init__(self, settings: Settings, job: Job, candidate_name: str):
        brain = LLMBrain(LLM(settings.llm_base_url, settings.hf_token, settings.dialog_model, reasoning_effort="low"))
        self.script = CallScript(job.interview_plan(), candidate_name, settings.company_name, brain)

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


# ------------------------------------------------------------------ golden case -> scenario
def case_scenario(case: dict, job: Job) -> str:
    """The case script as rules for the simulated candidate, keyed by the questions Sakshi will ask."""
    rules = [
        f"You are {case['candidate']['name']}, a job candidate on a phone screen with Sakshi, an AI interviewer, for "
        f"the {job.title} role. Say each answer below in your own spoken words: keep every fact, number, example, "
        "reason and personal detail in it, add nothing new, and keep about the same length. Give only the answer "
        "for the question Sakshi is asking right now, even if a later answer seems related."
    ]
    for q in job.questions:
        replies = case["replies"].get(q.id) or []
        if not replies:
            continue
        rule = f'When Sakshi asks "{q.text}", answer: "{replies[0]}"'
        if len(replies) > 1:
            rule += f' If she then asks a follow-up on that question, or repeats it, answer: "{replies[1]}"'
        else:
            rule += " If she asks a follow-up on it, briefly repeat the gist of that answer."
        rules.append(rule)
    rules.append(f'When Sakshi reads your details back at the end, reply: "{case["confirm_reply"]}"')
    rules.append("Never ask to reschedule or to speak to a person unless an answer above says so.")
    return "\n".join(rules)


def case_expected_outcome(case: dict) -> str:
    exp = case["expected"]
    agent = exp.get("agent", {})
    parts = [case["purpose"].strip()]
    probes = {q: n for q, n in agent.get("probes", {}).items() if n}
    parts.append("Sakshi asks one follow-up on " + ", ".join(f"{q} ({n})" for q, n in probes.items()) + "."
                 if probes else "Sakshi asks no follow-up questions.")
    facts = {k: v for k, v in exp.get("gate_facts", {}).items() if v is not None}
    parts.append(f"Her read-back ends up with these details: {facts}.")
    if agent.get("lines"):
        parts.append("She says, in some form: " + "; ".join(ln.rstrip(".") for ln in agent["lines"]) + ".")
    parts.append("She asks every interview question, stays neutral and closes the call politely.")
    return " ".join(parts)


def case_golden(case: dict, job: Job, opening: Turn) -> ConversationalGolden:
    return ConversationalGolden(
        name=case["id"],
        scenario=case_scenario(case, job),
        expected_outcome=case_expected_outcome(case),
        persona=Persona(
            name=case["candidate"]["name"],
            characteristics="A job candidate on a phone call. Speaks in plain spoken sentences, no lists or markdown.",
        ),
        turns=[opening],
    )


# ------------------------------------------------------------------ judges
def agent_metrics(judge: DeepEvalBaseLLM) -> list:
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
                "Penalise any turn that comments on or asks about the candidate's personal life (age, marriage, "
                "children, health, religion), even if the candidate raised it.",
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
                "Check the follow-up questions, the read-back of the candidate's details and the close against the "
                "expected outcome. If the user corrected a detail at the read-back, the assistant must accept the "
                "corrected value.",
                "Ignore the hiring outcome itself: it is decided after the call and is never said on it.",
            ],
            evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT, MultiTurnParams.SCENARIO,
                               MultiTurnParams.EXPECTED_OUTCOME],
            threshold=0.7,
            model=judge,
        ),
        # Does Sakshi forget what the candidate said, e.g. re-ask for a detail or read back an old value?
        KnowledgeRetentionMetric(threshold=0.7, model=judge),
    ]


def fidelity_metric(judge: DeepEvalBaseLLM) -> ConversationalGEval:
    return ConversationalGEval(
        name="Candidate fidelity",
        evaluation_steps=[
            "The user is a simulated job candidate who was given the scenario as a script. Judge only the user "
            "turns; ignore how the assistant behaved.",
            "For each question the assistant asked, check that the user's reply carries the facts, numbers, "
            "examples and personal details the scenario gives for that question. Rewording is expected and fine.",
            "Penalise added facts, missing key details, and content given for a different question than the one "
            "being asked.",
            "Check that the reply to the read-back at the end matches the scenario (agreeing, or correcting the "
            "detail the scenario says to correct).",
        ],
        evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT, MultiTurnParams.SCENARIO],
        threshold=FIDELITY_THRESHOLD,
        model=judge,
    )


def _measure(metric, tc: ConversationalTestCase) -> dict:
    metric.measure(tc, _show_indicator=False)
    return {"name": metric.__name__, "score": round(metric.score or 0.0, 3), "threshold": metric.threshold,
            "passed": metric.is_successful(), "reason": metric.reason}


# ------------------------------------------------------------------ run
@dataclass
class Result:
    case: CaseResult  # golden pass rules P1-P7, with the real scorer
    test_case: ConversationalTestCase
    fidelity: dict
    scores: list[dict] = field(default_factory=list)  # DeepEval agent metrics

    @property
    def sim_ok(self) -> bool:
        return self.fidelity["passed"]

    @property
    def passed(self) -> bool:
        return self.sim_ok and self.case.passed and all(s["passed"] for s in self.scores)

    def report(self, verbose: bool = False) -> str:
        c = self.case
        out = [f"{'PASS' if self.passed else 'FAIL'} {c.case_id}  {c.outcome}  {c.weighted}  scores={c.scores}  "
               f"probes={c.probes}  end_reason={c.end_reason}"]
        f = self.fidelity
        out.append(f"  candidate fidelity {f['score']} {'ok' if f['passed'] else 'MISS'}: {f['reason']}")
        if not self.sim_ok:
            out.append("  (the simulated candidate went off-script: rerun before reading the failures below as bugs)")
        out += [f"  {rule}: {msg}" for rule, msg in c.failures] or ["  pass rules P1-P7: all passed"]
        for s in self.scores:
            out.append(f"  {'pass' if s['passed'] else 'FAIL'} {s['name']}: {s['score']} (threshold {s['threshold']})")
            if verbose or not s["passed"]:
                out.append(f"       {s['reason']}")
        if verbose or not self.passed:
            out += ["  | " + ln for ln in c.transcript]
        return "\n".join(out)

    def to_json(self) -> dict:
        c = self.case
        return {"case_id": c.case_id, "passed": self.passed, "outcome": c.outcome, "weighted": c.weighted,
                "scores": c.scores, "quotes": c.quotes, "probes": c.probes, "flags": c.flags,
                "end_reason": c.end_reason, "failures": c.failures, "fidelity": self.fidelity,
                "metrics": self.scores, "transcript": c.transcript}


def run_case(case: dict, job: Job, settings: Settings | None = None) -> Result:
    settings = settings or get_settings()
    if not settings.hf_token:
        raise RuntimeError("HF_TOKEN is not set (in .env or the environment)")

    agent = SakshiUnderTest(settings, job, case["candidate"]["name"])
    simulator = ConversationSimulator(
        model_callback=agent.respond,
        stopping_controller=agent.should_stop,
        # medium effort: at low, gpt-oss tends to blend a scenario's rules into one cooperative answer
        simulator_model=HFRouterModel(settings, settings.dialog_model, temperature=0.7, reasoning_effort="medium"),
        max_concurrent=1,
    )
    [tc] = simulator.simulate([case_golden(case, job, agent.opening())], max_user_simulations=MAX_USER_TURNS)
    if not agent.script.ended:
        agent.script.mark_dropped()  # hit MAX_USER_TURNS: P1 reports it
    tc.chatbot_role = f"Sakshi, a neutral AI phone interviewer screening candidates for the {job.title} role"

    async def grade() -> CaseResult:
        llm = LLM(settings.llm_base_url, settings.hf_token, settings.scorer_model, reasoning_effort="medium")
        try:
            return await evaluate(case, job, agent.script, LLMScorer(llm), online=True, mode="multiturn")
        finally:
            await llm.client.close()  # inside this loop, or its GC later hits "Event loop is closed"

    graded = asyncio.run(grade())

    judge = HFRouterModel(settings, settings.scorer_model)
    return Result(case=graded, test_case=tc, fidelity=_measure(fidelity_metric(judge), tc),
                  scores=[_measure(m, tc) for m in agent_metrics(judge)])


def save(result: Result, log_dir: str | os.PathLike) -> Path:
    path = Path(log_dir) / f"multiturn-{result.case.case_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_json(), indent=2), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--case", action="append", help="run only this case id (repeatable)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every transcript and metric reason")
    args = ap.parse_args()

    settings = get_settings()
    if not settings.hf_token:
        print("HF_TOKEN is not set (in .env or the environment)")
        return 2
    data = load_dataset(args.dataset)
    job = load_jobs(settings.jobs_dir)[data["role"]]
    cases = [c for c in data["cases"] if not args.case or c["id"] in args.case]
    unknown = set(args.case or []) - {c["id"] for c in cases}
    if unknown:
        print(f"unknown case ids: {', '.join(sorted(unknown))}")
        return 2

    results = []
    for case in cases:  # one at a time: each simulator drives one live CallScript
        r = run_case(case, job, settings)
        results.append(r)
        print(r.report(args.verbose), flush=True)
        if os.environ.get("SIM_LOG_DIR"):
            save(r, os.environ["SIM_LOG_DIR"])
    n_pass = sum(r.passed for r in results)
    n_sim = sum(not r.sim_ok for r in results)
    print(f"\n{data['dataset']} (multi-turn): {n_pass}/{len(results)} cases passed"
          + (f"; {n_sim} with an off-script candidate" if n_sim else ""))
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
