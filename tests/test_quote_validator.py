from sakshi.scoring.quote_validator import validate_quote

ANSWER = ("Um, so I built a, a Playwright framework with page objects and, you know, a data layer. "
          "We chose page objects because the UI changed every sprint.")


def test_exact_quote_passes():
    assert validate_quote("We chose page objects because the UI changed every sprint", ANSWER)


def test_quote_with_fillers_removed_passes():
    assert validate_quote("I built a Playwright framework with page objects", ANSWER)


def test_case_and_punctuation_ignored():
    assert validate_quote("we chose PAGE OBJECTS, because the UI changed every sprint.", ANSWER)


def test_fabricated_quote_fails():
    assert not validate_quote("I reduced flakiness by forty percent", ANSWER)


def test_paraphrase_fails():
    assert not validate_quote("We picked page objects since the UI kept changing", ANSWER)


def test_too_short_fails():
    assert not validate_quote("page objects", ANSWER)


def test_partial_word_fails():
    assert not validate_quote("uilt a Playwright framework with", ANSWER)


def test_ellipsis_fragments_in_order():
    assert validate_quote("I built a Playwright framework ... the UI changed every sprint", ANSWER)
    assert not validate_quote("the UI changed every sprint ... I built a Playwright framework", ANSWER)


def test_redacted_or_empty_fails():
    assert not validate_quote(None, ANSWER)
    assert not validate_quote("", ANSWER)
    assert not validate_quote("[redacted] I built a Playwright framework", ANSWER)
