import pytest

from sakshi.gates import GateFacts, parse_gate_facts, readback
from sakshi.textutil import words_to_numbers


@pytest.mark.parametrize(
    "text,notice,loc,ctc",
    [
        ("My notice period is sixty days, I am based in Pune, and my expected CTC is eighteen locks.", 60, "Pune", 18),
        ("Two months notice, currently in Bangalore, expecting 22.5 LPA", 60, "Bengaluru", 22.5),
        ("I'm an immediate joiner from Gurgaon and I expect 15 lakhs", 0, "Gurugram", 15),
        ("Notice is 3 weeks. Hyderabad. Around 1.2 crore", 21, "Hyderabad", 120),
        ("eighteen and a half lacs, ninety days, Chennai", 90, "Chennai", 18.5),
    ],
)
def test_parse(text, notice, loc, ctc):
    f = parse_gate_facts(text)
    assert (f.notice_days, f.location, f.expected_ctc_lpa) == (notice, loc, ctc)


def test_relocation():
    assert parse_gate_facts("I'm in Kolkata but open to relocate").open_to_relocate is True
    assert parse_gate_facts("I'm in Kolkata and I can't relocate").open_to_relocate is False


def test_words_to_numbers():
    assert words_to_numbers("forty-five days") == "45 days"
    assert words_to_numbers("a framework") == "a framework"


def test_readback():
    f = GateFacts(notice_days=60, location="Pune", expected_ctc_lpa=18)
    assert readback(f) == "your notice period is 60 days, you're currently based in Pune, and your expected CTC is 18 lakhs per annum"
    assert readback(GateFacts(notice_days=0)) == "you can join immediately"


def test_missing():
    assert GateFacts(location="Pune").missing() == ["notice period", "expected CTC"]


def test_stt_misspelled_cities_are_snapped():
    from sakshi.gates import canonical_city

    assert canonical_city("Puna") == "Pune"
    assert canonical_city("Bangalor") == "Bengaluru"
    assert canonical_city("Hydrabad") == "Hyderabad"
    assert canonical_city("Springfield") == "Springfield"  # unknown stays as said
