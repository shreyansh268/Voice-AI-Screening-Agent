"""Output guardrail for anything the dialog model wants Sakshi to say.

Fixed script lines are authored by people; only model-generated text (probes, clarifications) passes
through here. If a line fails, the script falls back to a safe, pre-written line.
"""

from __future__ import annotations

import re

# Never ask about these (EEO / DPDP sensitive). Matches questions the agent might generate.
PROTECTED = [
    r"\bhow old\b", r"\byour age\b", r"\bage\b", r"\bborn\b", r"\bbirth", r"\bmarri", r"\bmarital\b",
    r"\bspouse\b", r"\bwife\b", r"\bhusband\b", r"\bpartner\b", r"\bboyfriend\b", r"\bgirlfriend\b",
    r"\bchild", r"\bkids?\b", r"\bpregnan", r"\bfamily\b", r"\bbaby\b", r"\bmaternity\b", r"\bpaternity\b",
    r"\breligio", r"\bcaste\b", r"\bpray", r"\bhealth\b", r"\bdisab", r"\bmedical\b", r"\bnationality\b",
    r"\bethnic", r"\bpolitic", r"\bsexual", r"\bgender\b",
]
# Never judge the candidate during the call.
EVALUATIVE = [
    r"\bgreat\b", r"\bexcellent\b", r"\bimpressive\b", r"\bawesome\b", r"\bperfect\b", r"\bwonderful\b",
    r"\bwell done\b", r"\bgood (answer|point|job|example)\b", r"\bnice\b", r"\bstrong\b", r"\bweak\b",
    r"\bpoor\b", r"\bwrong\b", r"\bincorrect\b", r"\bbad\b", r"\bnot (good|enough|sufficient)\b",
    r"\bI like\b", r"\bI love\b", r"\bfantastic\b", r"\bbrilliant\b", r"\bamazing\b", r"\bsolid\b",
    r"\bscore", r"\brating\b", r"\bshortlist", r"\breject", r"\bselected\b", r"\bpass(ed)?\b", r"\bfail",
]
_PROTECTED_RE = re.compile("|".join(PROTECTED), re.IGNORECASE)
_EVAL_RE = re.compile("|".join(EVALUATIVE), re.IGNORECASE)

MAX_CHARS = 260


def check_agent_text(text: str | None) -> tuple[bool, str]:
    if not text or not text.strip():
        return False, "empty"
    if len(text) > MAX_CHARS:
        return False, "too long"
    if m := _PROTECTED_RE.search(text):
        return False, f"protected topic: {m.group(0)!r}"
    if m := _EVAL_RE.search(text):
        return False, f"evaluative: {m.group(0)!r}"
    if text.count("?") > 2:
        return False, "too many questions"
    return True, "ok"
