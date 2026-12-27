from sakshi.agent.guardrails import check_agent_text
from sakshi.scoring.redactor import redact
from sakshi.textutil import strip_fillers


def test_redacts_protected_sentences():
    text = "I built the framework in Java. I got married last year so I took a break. Then I led the migration."
    out, n = redact(text)
    assert n == 1
    assert "married" not in out
    assert "led the migration" in out


def test_redacts_age_and_family():
    out, n = redact("I'm 42 and have two kids. We used Selenium Grid.")
    assert n == 1 and "Selenium Grid" in out


def test_fillers_and_stutter():
    assert strip_fillers("Um, I I think, uh, we used you know Cypress") == "I think, we used Cypress"


def test_guardrail_blocks_protected_and_evaluative():
    assert not check_agent_text("Are you married?")[0]
    assert not check_agent_text("How old are you?")[0]
    assert not check_agent_text("Great answer! Can you say more?")[0]
    assert not check_agent_text("That sounds impressive, what tools did you use?")[0]


def test_guardrail_allows_neutral_probe():
    assert check_agent_text("What was one design decision you made, and why?")[0]
    assert check_agent_text("Could you tell me how you managed test data?")[0]
