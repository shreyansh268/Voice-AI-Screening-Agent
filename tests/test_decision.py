import pytest

from sakshi.decision import Outcome, QuestionScore, decide, weighted_score
from sakshi.gates import GateFacts, evaluate_gates

GOOD_FACTS = GateFacts(notice_days=30, location="Pune", expected_ctc_lpa=20)


def scores(q2, q3, q4, q5):
    return {qid: QuestionScore(question_id=qid, value=v) for qid, v in zip(["q2", "q3", "q4", "q5"], [q2, q3, q4, q5])}


def run(job, s, facts=GOOD_FACTS, flags=()):
    return decide(job, s, evaluate_gates(facts, job.gates), list(flags))


def test_weighted_score_math(job):
    # (3/4*30)+(3/4*30)+(2/4*25)+(4/4*15) = 22.5+22.5+12.5+15 = 72.5
    assert weighted_score(job, scores(3, 3, 2, 4)) == 72.5


@pytest.mark.parametrize(
    "s,expected",
    [
        (scores(4, 4, 4, 4), Outcome.SHORTLIST),
        (scores(3, 3, 2, 4), Outcome.SHORTLIST),   # 72.5
        (scores(3, 3, 2, 2), Outcome.HOLD),        # 65
        (scores(2, 2, 2, 2), Outcome.HOLD),        # exactly 50 -> hold
        (scores(2, 2, 2, 1), Outcome.DECLINE),     # 46.25
        (scores(0, 0, 0, 0), Outcome.DECLINE),
    ],
)
def test_score_bands(job, s, expected):
    assert run(job, s).outcome == expected


def test_boundary_70_shortlists(job):
    # q2=4,q3=2,q4=2,q5=3 -> 30+15+12.5+11.25 = 68.75 (hold) ; q2=4,q3=4,q4=1,q5=1 -> 30+30+6.25+3.75 = 70
    assert run(job, scores(4, 2, 2, 3)).outcome == Outcome.HOLD
    assert weighted_score(job, scores(4, 4, 1, 1)) == 70
    assert run(job, scores(4, 4, 1, 1)).outcome == Outcome.SHORTLIST


def test_core_below_two_blocks_shortlist(job):
    s = scores(1, 4, 4, 4)  # 7.5+30+25+15 = 77.5 but core q2 = 1
    r = run(job, s)
    assert r.outcome == Outcome.HOLD
    assert any("core q2" in x for x in r.reasons)


def test_core_exactly_two_allows_shortlist(job):
    assert run(job, scores(2, 4, 4, 4)).outcome == Outcome.SHORTLIST  # 15+30+25+15 = 85


def test_negotiable_gate_miss_holds(job):
    facts = GateFacts(notice_days=90, location="Pune", expected_ctc_lpa=20)
    r = run(job, scores(4, 4, 4, 4), facts)
    assert r.outcome == Outcome.HOLD
    assert any("notice 90d" in x for x in r.reasons)


def test_must_have_gate_miss_declines(job):
    facts = GateFacts(notice_days=30, location="Kolkata", open_to_relocate=False, expected_ctc_lpa=20)
    assert run(job, scores(4, 4, 4, 4), facts).outcome == Outcome.DECLINE


def test_relocation_satisfies_location(job):
    facts = GateFacts(notice_days=30, location="Kolkata", open_to_relocate=True, expected_ctc_lpa=20)
    assert run(job, scores(4, 4, 4, 4), facts).outcome == Outcome.SHORTLIST


@pytest.mark.parametrize("flag", ["poor_audio", "dropped_call", "accommodation_requested", "low_confidence:q3", "no_quote:q2"])
def test_flags_route_to_human_whatever_the_score(job, flag):
    assert run(job, scores(4, 4, 4, 4), flags=[flag]).outcome == Outcome.HUMAN


def test_unknown_gate_routes_to_human(job):
    r = run(job, scores(4, 4, 4, 4), GateFacts(notice_days=30, location="Pune"))
    assert r.outcome == Outcome.HUMAN
    assert "gate_unknown" in r.flags


def test_null_score_counts_zero_but_flags_human(job):
    s = scores(4, 4, 4, 4)
    s["q3"].value = None
    r = run(job, s, flags=["no_quote:q3"])
    assert r.weighted_score == 70
    assert r.outcome == Outcome.HUMAN
