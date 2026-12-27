from sakshi.agent.brain import OfflineBrain
from sakshi.agent.script import CallScript
from sakshi.decision import Outcome
from sakshi.scoring.pipeline import TurnView, score_call
from sakshi.scoring.scorer import ScoreRun

ANSWERS = {
    "q2": "I built a Playwright framework with page objects because the UI changed every sprint and we needed stable locators.",
    "q3": "A pricing bug escaped because we never tested currency rounding so I added property based tests to the pipeline.",
    "q4": "I would quarantine the flaky tests, group failures by cause like timing or test data, and decide on release risk with the lead.",
    "q5": "My recent work building API and UI automation in CI matches the core of this role very closely.",
}


class FakeScorer:
    model = "fake"

    def __init__(self, score=3, quote_from_answer=True, fabricate=False):
        self.score_v, self.quote_from_answer, self.fabricate = score, quote_from_answer, fabricate
        self.excerpts = []

    async def score(self, q, excerpt):
        self.excerpts.append(excerpt)
        if self.fabricate:
            return ScoreRun(score=4, quote="I single-handedly eliminated all production bugs", confidence="high")
        words = ANSWERS[q.id].split()[:8]
        return ScoreRun(score=self.score_v, quote=" ".join(words), rationale="ok", confidence="high")


async def run_call(job, extra_q3=""):
    s = CallScript(job.interview_plan(), "Asha", "Acme", OfflineBrain(probe_below_words=0))
    s.start()
    await s.on_candidate("Sixty days, Pune, eighteen lakhs.")
    for qid in ["q2", "q3", "q4", "q5"]:
        await s.on_candidate(ANSWERS[qid] + (extra_q3 if qid == "q3" else ""))
    await s.on_candidate("Yes correct")
    turns = [TurnView(t.speaker, t.text, t.question_id, t.kind, t.phase) for t in s.turns]
    return s, turns


async def test_end_to_end_shortlist(job):
    s, turns = await run_call(job)
    r = await score_call(job, turns, FakeScorer(score=3), gate_facts=s.facts, call_flags=sorted(s.flags))
    assert all(d.value == 3 for d in r.scores)
    assert r.recommendation.weighted_score == 75
    assert r.recommendation.outcome == Outcome.SHORTLIST
    assert r.gate.passed


async def test_fabricated_quotes_mean_no_score_and_human_review(job):
    s, turns = await run_call(job)
    r = await score_call(job, turns, FakeScorer(fabricate=True), gate_facts=s.facts)
    assert all(d.value is None for d in r.scores)
    assert r.recommendation.outcome == Outcome.HUMAN
    assert any(f.startswith("no_quote") for f in r.recommendation.flags)


async def test_scorer_never_sees_protected_content(job):
    s, turns = await run_call(job, extra_q3=" I was on leave because my wife was pregnant at the time.")
    fs = FakeScorer()
    r = await score_call(job, turns, fs, gate_facts=s.facts)
    joined = "\n".join(fs.excerpts)
    assert "pregnant" not in joined and "[redacted]" in joined
    assert r.redactions == 1


async def test_poor_audio_routes_to_human(job):
    s, turns = await run_call(job)
    r = await score_call(job, turns, FakeScorer(4), gate_facts=s.facts,
                         quality={"utterances": 10, "empty_stt": 5, "stt_errors": 0})
    assert r.recommendation.outcome == Outcome.HUMAN and "poor_audio" in r.recommendation.flags
