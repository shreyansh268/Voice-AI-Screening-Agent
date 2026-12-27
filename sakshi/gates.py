"""Eligibility gate facts (notice period, location, expected CTC): parsing, read-back and evaluation."""

from __future__ import annotations

import difflib
import re

from pydantic import BaseModel

from .jobs import Gates
from .textutil import fmt_number, words_to_numbers


class GateFacts(BaseModel):
    notice_days: int | None = None
    location: str | None = None
    open_to_relocate: bool | None = None
    expected_ctc_lpa: float | None = None
    confirmed: bool = False

    def missing(self) -> list[str]:
        out = []
        if self.notice_days is None:
            out.append("notice period")
        if self.location is None:
            out.append("current location")
        if self.expected_ctc_lpa is None:
            out.append("expected CTC")
        return out

    def merged(self, other: "GateFacts") -> "GateFacts":
        data = self.model_dump()
        for k, v in other.model_dump().items():
            if k != "confirmed" and v is not None:
                data[k] = v
        return GateFacts(**data)


# ---------------------------------------------------------------- city names
CITY_ALIASES = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "mumbai": "Mumbai", "bombay": "Mumbai",
    "navi mumbai": "Navi Mumbai", "thane": "Thane", "pune": "Pune", "hyderabad": "Hyderabad",
    "secunderabad": "Hyderabad", "chennai": "Chennai", "madras": "Chennai", "delhi": "Delhi",
    "new delhi": "Delhi", "noida": "Noida", "greater noida": "Noida", "gurgaon": "Gurugram",
    "gurugram": "Gurugram", "kolkata": "Kolkata", "calcutta": "Kolkata", "ahmedabad": "Ahmedabad",
    "kochi": "Kochi", "cochin": "Kochi", "trivandrum": "Thiruvananthapuram",
    "thiruvananthapuram": "Thiruvananthapuram", "coimbatore": "Coimbatore", "jaipur": "Jaipur",
    "indore": "Indore", "chandigarh": "Chandigarh", "mohali": "Mohali", "nagpur": "Nagpur",
    "lucknow": "Lucknow", "bhubaneswar": "Bhubaneswar", "vizag": "Visakhapatnam",
    "visakhapatnam": "Visakhapatnam", "mysore": "Mysuru", "mysuru": "Mysuru", "mangalore": "Mangaluru",
    "mangaluru": "Mangaluru", "vadodara": "Vadodara", "baroda": "Vadodara", "surat": "Surat",
    "nashik": "Nashik", "poona": "Pune", "bhopal": "Bhopal", "patna": "Patna", "goa": "Goa", "remote": "Remote",
}
_CITY_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, CITY_ALIASES), key=len, reverse=True)) + r")\b", re.I)


def canonical_city(name: str | None) -> str | None:
    """Map aliases and near-miss spellings from speech-to-text ("Puna", "Bangalor") to a canonical city."""
    if not name:
        return None
    key = re.sub(r"\s+", " ", name.strip().lower())
    if key in CITY_ALIASES:
        return CITY_ALIASES[key]
    close = difflib.get_close_matches(key, CITY_ALIASES.keys(), n=1, cutoff=0.75)
    return CITY_ALIASES[close[0]] if close else name.strip().title()


# ---------------------------------------------------------------- parsing (offline / fallback)
_NOTICE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(day|days|week|weeks|month|months)\b", re.I)
_IMMEDIATE_RE = re.compile(r"\b(immediate(ly)?( joiner)?|can join (right away|immediately)|no notice|already serv\w* notice and (free|relieved))\b", re.I)
# STT often hears "lakhs" as "locks"/"lacs"/"lax"
_LAKH = r"(?:lakh|lakhs|lac|lacs|locks|lock|lax|lakh rupees|lpa|l\.p\.a\.?)"
_CTC_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*{_LAKH}\b", re.I)
_CRORE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:crore|crores|cr)\b", re.I)
_RELOCATE_NO_RE = re.compile(r"(\bnot\b|n't\b|\bno\b|\bnever\b)[^.?!]{0,30}\brelocat", re.I)
_RELOCATE_YES_RE = re.compile(r"\b(open|willing|happy|ready|okay|ok|fine)\b[^.?!]{0,20}\brelocat|\bcan relocate\b", re.I)


def parse_gate_facts(text: str) -> GateFacts:
    """Best-effort regex extraction. The LLM extractor is primary; this is the offline fallback."""
    t = words_to_numbers(text)
    facts = GateFacts()

    if _IMMEDIATE_RE.search(t):
        facts.notice_days = 0
    m = _NOTICE_RE.search(t)
    if m:
        n, unit = float(m.group(1)), m.group(2).lower()
        facts.notice_days = int(round(n * (30 if unit.startswith("month") else 7 if unit.startswith("week") else 1)))

    m = _CTC_RE.search(t)
    if m:
        facts.expected_ctc_lpa = float(m.group(1))
    else:
        m = _CRORE_RE.search(t)
        if m:
            facts.expected_ctc_lpa = float(m.group(1)) * 100

    m = _CITY_RE.search(t)
    if m:
        facts.location = canonical_city(m.group(1))

    if _RELOCATE_NO_RE.search(t):
        facts.open_to_relocate = False
    elif _RELOCATE_YES_RE.search(t):
        facts.open_to_relocate = True
    return facts


# ---------------------------------------------------------------- read-back
def readback(facts: GateFacts) -> str:
    parts = []
    if facts.notice_days is not None:
        parts.append(
            "you can join immediately" if facts.notice_days == 0 else f"your notice period is {facts.notice_days} days"
        )
    if facts.location is not None:
        loc = f"you're currently based in {facts.location}"
        if facts.open_to_relocate is True:
            loc += " and open to relocating"
        elif facts.open_to_relocate is False:
            loc += " and not looking to relocate"
        parts.append(loc)
    if facts.expected_ctc_lpa is not None:
        parts.append(f"your expected CTC is {fmt_number(facts.expected_ctc_lpa)} lakhs per annum")
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


# ---------------------------------------------------------------- evaluation (deterministic)
class GateResult(BaseModel):
    passed: bool
    must_have_failed: list[str] = []
    negotiable_missed: list[str] = []
    unknown: list[str] = []
    reasons: list[str] = []


def evaluate_gates(facts: GateFacts, gates: Gates) -> GateResult:
    r = GateResult(passed=True)

    def miss(name: str, must: bool, reason: str) -> None:
        (r.must_have_failed if must else r.negotiable_missed).append(name)
        r.reasons.append(reason + (" (must-have)" if must else " (negotiable)"))

    if facts.notice_days is None:
        r.unknown.append("notice")
    elif facts.notice_days > gates.notice.max_days:
        miss("notice", gates.notice.must_have, f"notice {facts.notice_days}d > {gates.notice.max_days}d")

    if facts.location is None:
        r.unknown.append("location")
    else:
        allowed = {canonical_city(c) for c in gates.location.allowed}
        in_allowed = canonical_city(facts.location) in allowed
        relocates = gates.location.accept_relocation and facts.open_to_relocate is True
        if not (in_allowed or relocates):
            miss(
                "location",
                gates.location.must_have,
                f"location {facts.location} not in {sorted(allowed)} and not open to relocating",
            )

    if facts.expected_ctc_lpa is None:
        r.unknown.append("ctc")
    elif facts.expected_ctc_lpa > gates.ctc.max_lpa:
        miss("ctc", gates.ctc.must_have, f"expected CTC {fmt_number(facts.expected_ctc_lpa)} LPA > {fmt_number(gates.ctc.max_lpa)} LPA")

    for u in r.unknown:
        r.reasons.append(f"{u} not captured")
    r.passed = not (r.must_have_failed or r.negotiable_missed or r.unknown)
    return r
