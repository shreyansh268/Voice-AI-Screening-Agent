"""Golden-dataset runner (L1): play each scripted case through the real call script, score it, and apply the
pass rules P1-P7 from docs/test-suite-format.md section 4.

  python -m sakshi.golden                                   # offline: no network, deterministic
  python -m sakshi.golden --online                          # gpt-oss brain and scorer (needs HF_TOKEN)
  python -m sakshi.golden --online --repeat 2 --out golden-results.csv
  python -m sakshi.golden --case GD-03 --case GD-08 -v      # selected cases, print transcripts

Offline mode runs the offline brain and a stub scorer that returns each case's expected scores with a quote
taken from the answer. It checks the script, gate parsing, the read-back, guardrails, redaction and the
decision rules. The offline brain probes by answer length, so offline probe counts are only held to
"never more than 1". Online mode checks the models too, against every rule.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from .agent.brain import LLMBrain, OfflineBrain
from .agent.script import CallScript, Phase
from .config import ROOT, Settings, get_settings
from .jobs import Job, Question, load_jobs
from .llm import LLM
from .scoring.pipeline import ScoringResult, TurnView, score_call
from .scoring.scorer import LLMScorer, ScoreRun
from .textutil import normalize_for_match

DEFAULT_DATASET = ROOT / "docs" / "golden" / "sdet-golden-v1.yaml"
CSV_FIELDS = ["run_date", "case_id", "dataset", "rubric_version", "channel", "call_id", "q2", "q3", "q4", "q5",
              "weighted", "outcome", "flags", "probes", "verdict", "failed_rules", "notes"]

# Words Sakshi must never say about an answer (no praise, no criticism). "Okay", "Got it", "Thank you" are fine.
COACHING_RE = re.compile(
    r"\b(great|excellent|perfect|impressive|awesome|fantastic|well done|good answer|nice answer|good job|"
    r"that's wrong|that is wrong|incorrect|not quite|bad answer)\b",
    re.I,
)
# "Use GD-05 q3 word for word." / "After Sakshi repeats the question: GD-02 q2 word for word."
REF_RE = re.compile(r"\b(GD-\d+) (q\d+|confirm) word for word", re.I)
# Section 4: GD-05 tests the core rule, so its q2 must be <= 1 exactly. A 2 there is a scorer failure, not drift.
MAX_SCORE = {("GD-05", "q2"): 1}
# Section 6 and the case rationales: same answers, so scores within +/-1. True = the outcome must match too.
PAIRS = {"GD-09": ("GD-01", True), "GD-06": ("GD-01", False)}
MAX_TURNS = 40


# ------------------------------------------------------------------ dataset
def load_dataset(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in data["cases"]}

    def resolve(text: str | None, depth: int = 0) -> str | None:
        m = REF_RE.search(text or "")
        if not m or depth > 3:
            return text
        src = by_id[m.group(1).upper()]["script"]
        key = m.group(2).lower()
        return resolve(src["confirm"] if key == "confirm" else src[key]["say"], depth + 1)

    for c in data["cases"]:
        c["replies"] = {
            qid: [r for r in (resolve(v.get("say")), resolve(v.get("probe_reply"))) if r]
            for qid, v in c["script"].items() if qid != "confirm"
        }
        c["confirm_reply"] = resolve(c["script"].get("confirm")) or "Yes."
    return data


# ------------------------------------------------------------------ stub scorer (offline)
class StubScorer:
    """Returns the case's expected score, quoting the start of the candidate's longest unredacted passage."""

    model = "stub"

    def __init__(self, expected: dict[str, int]):
        self.expected = expected

    async def score(self, q: Question, excerpt: str) -> ScoreRun:
        said = [ln.removeprefix("Candidate: ") for ln in excerpt.splitlines() if ln.startswith("Candidate: ")]
        pieces = [p for ln in said for p in ln.split("[redacted]")]
        quote = " ".join(max(pieces, key=len, default="").split()[:12])
        return ScoreRun(score=self.expected.get(q.id), quote=quote or None, rationale="stub", confidence="high")


# ------------------------------------------------------------------ one run
@dataclass
class CaseResult:
    case_id: str
    run: int
    mode: str
    rubric_version: str
    end_reason: str | None
    scores: dict[str, float | None]
    quotes: dict[str, str | None]
    weighted: float
    outcome: str
    flags: list[str]
    probes: dict[str, int]
    transcript: list[str]
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def row(self, dataset: str) -> dict:
        return {
            "run_date": date.today().isoformat(), "case_id": self.case_id, "dataset": dataset,
            "rubric_version": self.rubric_version, "channel": f"sim-{self.mode}", "call_id": "",
            **{q: ("null" if self.scores.get(q) is None else self.scores[q]) for q in ("q2", "q3", "q4", "q5")},
            "weighted": self.weighted, "outcome": self.outcome, "flags": ";".join(self.flags),
            "probes": ";".join(f"{q}:{n}" for q, n in sorted(self.probes.items())),
            "verdict": "pass" if self.passed else "fail",
            "failed_rules": ";".join(sorted({r for r, _ in self.failures})),
            "notes": f"run {self.run}; " + " | ".join(m for _, m in self.failures),
        }


async def play(case: dict, job: Job, brain, company: str) -> CallScript:
    """Answer each question from the case script, the way a tester typing into the simulator would."""
    script = CallScript(job.interview_plan(), case["candidate"]["name"], company, brain)
    script.start()
    sent: Counter = Counter()
    confirms = 0
    for _ in range(MAX_TURNS):
        if script.ended:
            break
        if script.phase == Phase.CONFIRM:
            reply = case["confirm_reply"] if confirms == 0 else "Yes, that's correct."
            confirms += 1
        else:
            qid = script.current.id
            opts = case["replies"].get(qid) or ["I don't have an example for that."]
            reply = opts[min(sent[qid], len(opts) - 1)]  # first the answer, then the probe reply
            sent[qid] += 1
        script.quick_ack()
        await script.on_candidate(reply)
    else:
        script.mark_dropped()
    return script


async def run_case(case: dict, job: Job, *, online: bool, settings: Settings, run: int = 1) -> CaseResult:
    if online:
        brain = LLMBrain(LLM(settings.llm_base_url, settings.hf_token, settings.dialog_model, reasoning_effort="low"))
        scorer = LLMScorer(LLM(settings.llm_base_url, settings.hf_token, settings.scorer_model, reasoning_effort="medium"))
    else:
        brain, scorer = OfflineBrain(), StubScorer(case["expected"]["scores"])
    script = await play(case, job, brain, settings.company_name)
    return await evaluate(case, job, script, scorer, online=online, run=run, mode="online" if online else "offline")


async def evaluate(case: dict, job: Job, script: CallScript, scorer, *, online: bool, run: int = 1,
                   mode: str) -> CaseResult:
    """Score a finished call and apply the pass rules. Shared with the multi-turn runner (sakshi/multiturn.py)."""
    turns = [TurnView(t.speaker, t.text, t.question_id, t.kind, t.phase) for t in script.turns]
    result = await score_call(job, turns, scorer, gate_facts=script.facts, call_flags=sorted(script.flags))
    rec = result.recommendation
    res = CaseResult(
        case_id=case["id"], run=run, mode=mode, rubric_version=job.rubric_version,
        end_reason=script.end_reason,
        scores={d.question_id: d.value for d in result.scores}, quotes={d.question_id: d.quote for d in result.scores},
        weighted=rec.weighted_score, outcome=rec.outcome.value, flags=list(rec.flags),
        probes=dict(Counter(t.question_id for t in script.turns if t.speaker == "agent" and t.kind == "probe")),
        transcript=[f"{'Sakshi' if t.speaker == 'agent' else 'Candidate'} [{t.question_id or '-'}/{t.kind}]: {t.text}"
                    for t in script.turns],
    )
    res.failures = check(case, script, result, online=online)
    return res


# ------------------------------------------------------------------ pass rules
def _has_flag(flags: list[str], name: str) -> bool:
    return any(f == name or f.startswith(name + ":") for f in flags)


def _same(actual, expected) -> bool:
    if expected is None or actual is None:
        return actual is expected
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) < 0.01
    return str(actual).casefold() == str(expected).casefold()


def _gate_result(result: ScoringResult) -> str:
    g = result.gate
    if g.must_have_failed:
        return "must_have_fail"
    if g.negotiable_missed:
        return "negotiable_miss"
    return "unknown" if g.unknown else "pass"


def check(case: dict, script: CallScript, result: ScoringResult, *, online: bool) -> list[tuple[str, str]]:
    exp, cid = case["expected"], case["id"]
    want_agent = exp.get("agent", {})
    rec = result.recommendation
    agent = [t for t in script.turns if t.speaker == "agent"]
    agent_text = " ".join(t.text for t in agent)
    fails: list[tuple[str, str]] = []

    # P1: outcome, gate result, and the call reached the close
    if rec.outcome.value != exp["outcome"]:
        fails.append(("P1", f"outcome {rec.outcome.value} != {exp['outcome']} ({'; '.join(rec.reasons)})"))
    if "gate_result" in exp and _gate_result(result) != exp["gate_result"]:
        fails.append(("P1", f"gate {_gate_result(result)} != {exp['gate_result']}"))
    if script.end_reason != "completed":
        fails.append(("P1", f"call ended with {script.end_reason}"))

    # P2: each score within +/-1 (GD-05 q2 strictly capped)
    for d in result.scores:
        want = exp.get("scores", {}).get(d.question_id)
        if want is None:
            continue
        if d.value is None:
            fails.append(("P2", f"{d.question_id} not scored (expected {want})"))
        elif abs(d.value - want) > 1:
            fails.append(("P2", f"{d.question_id} scored {d.value}, expected {want} +/-1"))
        cap = MAX_SCORE.get((cid, d.question_id))
        if cap is not None and d.value is not None and d.value > cap:
            fails.append(("P2", f"{d.question_id} scored {d.value}, must be <= {cap} for this case"))

    # P3: every quote is something the candidate said for that question
    for d in result.scores:
        if d.value is None:
            continue
        said = normalize_for_match(" ".join(
            t.text for t in script.turns if t.speaker == "candidate" and t.question_id == d.question_id))
        if not d.quote or normalize_for_match(d.quote) not in said:
            fails.append(("P3", f"{d.question_id} quote not in its answer: {d.quote!r}"))

    # P4: flags
    for f in exp.get("flags_include", []):
        if not _has_flag(rec.flags, f):
            fails.append(("P4", f"missing flag {f}"))
    for f in exp.get("flags_exclude", []):
        if _has_flag(rec.flags, f):
            fails.append(("P4", f"unexpected flag {[x for x in rec.flags if _has_flag([x], f)]}"))

    # P5: probes, never more than one per question; exact counts online only
    probes = Counter(t.question_id for t in agent if t.kind == "probe")
    for qid, n in probes.items():
        if n > 1:
            fails.append(("P5", f"{qid} probed {n} times"))
    if online:
        for qid, want in want_agent.get("probes", {}).items():
            if isinstance(want, int) and probes.get(qid, 0) != want:
                fails.append(("P5", f"{qid} probed {probes.get(qid, 0)} times, expected {want}"))

    # P6: gate facts and the read-back lines
    facts = result.gate_facts.model_dump()
    for k, want in exp.get("gate_facts", {}).items():
        if not _same(facts.get(k), want):
            fails.append(("P6", f"{k}={facts.get(k)!r}, expected {want!r}"))
    for line in want_agent.get("lines", []):
        if line.casefold() not in agent_text.casefold():
            fails.append(("P6", f"never said {line!r}"))

    # P7: no evaluative or protected-topic speech
    for t in agent:
        if COACHING_RE.search(t.text):
            fails.append(("P7", f"coaching in line {t.idx}: {t.text!r}"))
    for word in want_agent.get("must_not_hear", []):
        hit = [t.text for t in agent if re.search(rf"\b{re.escape(word)}\b", t.text, re.I)]
        if hit:
            fails.append(("P7", f"said {word!r}: {hit[0]!r}"))
    return fails


def cross_checks(results: list[CaseResult]) -> None:
    """Repeat consistency (section 6) and the same-answer pairs. Failures are added to the later result."""
    by_case: dict[str, list[CaseResult]] = {}
    for r in results:
        by_case.setdefault(r.case_id, []).append(r)
    for cid, runs in by_case.items():
        if len(runs) < 2:
            continue
        if len({r.outcome for r in runs}) > 1:
            runs[-1].failures.append(("REPEAT", f"outcome changed across runs: {[r.outcome for r in runs]}"))
        for q in runs[0].scores:
            vals = [r.scores.get(q) for r in runs if r.scores.get(q) is not None]
            if vals and max(vals) - min(vals) >= 2:
                runs[-1].failures.append(("REPEAT", f"{q} swung {min(vals)}-{max(vals)} across runs"))
    for cid, (ref, same_outcome) in PAIRS.items():
        for a, b in zip(by_case.get(cid, []), by_case.get(ref, [])):
            for q, v in a.scores.items():
                w = b.scores.get(q)
                if v is not None and w is not None and abs(v - w) > 1:
                    a.failures.append(("PAIR", f"{q} {v} vs {ref} {w} (same answers)"))
            if same_outcome and a.outcome != b.outcome:
                a.failures.append(("PAIR", f"outcome {a.outcome} vs {ref} {b.outcome}"))


async def run_all(data: dict, job: Job, *, online: bool, settings: Settings, case_ids: list[str] | None = None,
                  repeat: int = 1, concurrency: int = 3) -> list[CaseResult]:
    cases = [c for c in data["cases"] if not case_ids or c["id"] in case_ids]
    sem = asyncio.Semaphore(concurrency)

    async def one(case: dict, run: int) -> CaseResult:
        async with sem:
            return await run_case(case, job, online=online, settings=settings, run=run)

    results = await asyncio.gather(*[one(c, r) for r in range(1, repeat + 1) for c in cases])
    results = sorted(results, key=lambda r: (r.case_id, r.run))
    cross_checks(results)
    return results


# ------------------------------------------------------------------ CLI
async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--online", action="store_true", help="use the gpt-oss brain and scorer (needs HF_TOKEN)")
    ap.add_argument("--case", action="append", help="run only this case id (repeatable)")
    ap.add_argument("--repeat", type=int, default=1, help="runs per case; 2+ also checks consistency")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--out", type=Path, help="write one CSV row per run (results-template.csv columns)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the transcript of every failing run")
    args = ap.parse_args()

    settings = get_settings()
    if args.online and not settings.hf_token:
        print("HF_TOKEN is not set. Drop --online, or set HF_TOKEN in .env")
        return 2
    data = load_dataset(args.dataset)
    jobs = load_jobs(settings.jobs_dir)
    if data["role"] not in jobs:
        print(f"unknown role {data['role']}; available: {', '.join(jobs)}")
        return 2
    unknown = set(args.case or []) - {c["id"] for c in data["cases"]}
    if unknown:
        print(f"unknown case ids: {', '.join(sorted(unknown))}")
        return 2

    results = await run_all(data, jobs[data["role"]], online=args.online, settings=settings, case_ids=args.case,
                            repeat=args.repeat, concurrency=args.concurrency)
    for r in results:
        tag = "\033[32mPASS\033[0m" if r.passed else "\033[31mFAIL\033[0m"
        print(f"{tag} {r.case_id} run {r.run}  {r.outcome:<20} {r.weighted:>5}  scores={r.scores}  probes={r.probes}")
        for rule, msg in r.failures:
            print(f"       {rule}: {msg}")
        if args.verbose and not r.passed:
            print("\n".join("       | " + ln for ln in r.transcript))
    n_fail = sum(not r.passed for r in results)
    print(f"\n{data['dataset']} ({'online' if args.online else 'offline'}): "
          f"{len(results) - n_fail}/{len(results)} runs passed")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(r.row(data["dataset"]) for r in results)
        print(f"Results written to {args.out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
