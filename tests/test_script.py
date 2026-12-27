import json

import pytest

from sakshi.agent.brain import Assessment, LLMBrain, OfflineBrain
from sakshi.agent.script import CallScript, Phase

LONG = ("I built a Playwright framework in TypeScript with page objects, a fixtures layer for test data, "
        "and Allure reporting wired into Jenkins so every pull request ran a smoke suite in parallel.")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(job, brain=None, clock=None):
    return CallScript(job.interview_plan(), "Asha Rao", "Acme", brain or OfflineBrain(), clock=clock or Clock())


async def test_happy_path(job):
    s = make(job)
    a = s.start()
    assert "Sakshi, an AI assistant from Acme" in a.text and "This call is recorded" in a.text
    assert a.lines[0].interruptible is False
    assert job.questions[0].text in a.text

    a = await s.on_candidate("Notice is sixty days, I'm in Pune, expecting 18 lakhs.")
    assert job.question("q2").text in a.text  # all gate facts present -> no probe
    for _ in range(4):
        a = await s.on_candidate(LONG)
    assert s.phase == Phase.CONFIRM
    assert "notice period is 60 days" in a.text and "18 lakhs per annum" in a.text
    a = await s.on_candidate("Yes, that's correct.")
    assert a.end and s.completed and s.facts.confirmed
    assert "within 3 working days" in a.text


async def test_at_most_one_probe_per_question(job):
    s = make(job)
    s.start()
    await s.on_candidate("Sixty days, Pune, 18 lakhs.")
    a = await s.on_candidate("Selenium.")  # short -> probe
    assert a.lines[0].turn.kind == "probe"
    a = await s.on_candidate("Java.")  # still short, but probe already used -> advance
    assert job.question("q3").text in a.text
    probes = [t for t in s.turns if t.kind == "probe" and t.question_id == "q2"]
    assert len(probes) == 1
    assert s.answers()["q2"] == "Selenium. Java."


async def test_gate_probe_asks_only_for_missing(job):
    s = make(job)
    s.start()
    a = await s.on_candidate("My notice period is 30 days.")
    assert a.text == "Could you also tell me your current location and expected CTC?"
    a = await s.on_candidate("Hyderabad, twenty lakhs.")
    assert job.question("q2").text in a.text
    assert s.facts.location == "Hyderabad" and s.facts.expected_ctc_lpa == 20


async def test_time_budget_blocks_probe(job):
    clock = Clock()
    s = make(job, clock=clock)
    s.start()
    await s.on_candidate("Sixty days, Pune, 18 lakhs.")
    clock.t += 500  # way past q2 budget
    a = await s.on_candidate("Selenium.")
    assert job.question("q3").text in a.text


async def test_repeat_does_not_consume_probe(job):
    s = make(job)
    s.start()
    a = await s.on_candidate("Sorry, can you repeat that?")
    assert a.text.startswith("Sure.") and job.questions[0].text in a.text
    assert s.answers()["q1"] == ""


async def test_reschedule_and_human_end_call(job):
    s = make(job)
    s.start()
    a = await s.on_candidate("This is not a good time, can you call me later?")
    assert a.end and s.end_reason == "reschedule_requested" and "reschedule_requested" in s.flags

    s = make(job)
    s.start()
    a = await s.on_candidate("Can I speak to a real person please")
    assert a.end and "human_requested" in s.flags


async def test_accommodation_flagged_and_question_repeated(job):
    s = make(job)
    s.start()
    a = await s.on_candidate("I'm hard of hearing, please speak slowly.")
    assert "accommodation_requested" in s.flags
    assert job.questions[0].text in a.text and not a.end


async def test_silence_reprompt_then_move_on(job):
    s = make(job)
    s.start()
    a = await s.on_silence()
    assert "repeat the question" in a.text
    a = await s.on_silence()
    assert "move on" in a.text and job.question("q2").text in a.text
    assert "no_answer:q1" in s.flags


async def test_confirm_correction(job):
    s = make(job)
    s.start()
    await s.on_candidate("Sixty days, Pune, 18 lakhs.")
    for _ in range(4):
        await s.on_candidate(LONG)
    a = await s.on_candidate("Actually my notice period is 90 days.")
    assert s.facts.notice_days == 90
    assert "90 days" in a.text and a.end


async def test_unsafe_probe_replaced_with_generic(job):
    class BadBrain(OfflineBrain):
        async def assess(self, q, answer, latest, probe_allowed):
            if q.kind == "gate":
                return await super().assess(q, answer, latest, probe_allowed)
            return Assessment(intent="answer", needs_probe=True, probe="Great answer! Are you married?")

    s = make(job, BadBrain())
    s.start()
    await s.on_candidate("Sixty days, Pune, 18 lakhs.")
    a = await s.on_candidate("Selenium.")
    assert a.text == "Could you walk me through one specific example?"


async def test_dropped_and_timeout(job):
    s = make(job)
    s.start()
    s.mark_dropped()
    assert s.end_reason == "dropped" and "dropped_call" in s.flags
    s = make(job)
    s.start()
    a = s.force_end()
    assert a.end and "max_duration" in s.flags


class RecordingLLM:
    """Fake LLM that records every prompt the dialog brain sends."""

    model = "fake"

    def __init__(self):
        self.prompts = []

    async def json(self, system, user, **kw):
        self.prompts.append(system + "\n" + user)
        if "eligibility" in system:
            return {"intent": "answer", "notice_days": 60, "location": "Pune", "expected_ctc_lpa": 18}
        if "read back" in system:
            return {"confirmed": True}
        return {"intent": "answer", "needs_probe": False, "probe": None}


async def test_dialog_model_never_sees_rubric(job):
    llm = RecordingLLM()
    s = make(job, LLMBrain(llm))
    s.start()
    await s.on_candidate("Sixty days, Pune, eighteen lakhs.")
    for _ in range(4):
        await s.on_candidate(LONG)
    await s.on_candidate("Yes.")
    assert s.completed and llm.prompts
    everything = "\n".join(llm.prompts)
    for q in job.open_questions:
        for anchor in q.anchors.values():
            assert anchor not in everything
    assert "weight" not in everything.lower()
    assert "anchor" not in everything.lower()
    assert "shortlist" not in everything.lower()
    assert json.dumps(job.thresholds.model_dump()) not in everything
