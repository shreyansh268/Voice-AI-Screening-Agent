"""Remove protected-attribute content and fluency cues before the scorer sees an answer."""

from __future__ import annotations

import re

from ..textutil import split_sentences, strip_fillers

# Candidate-side mentions that must never influence a score.
_PROTECTED = [
    r"\b(i am|i'm|im)\s+\d{2}\b", r"\b\d{2}\s+years?\s+old\b", r"\bmy age\b", r"\bborn in\b",
    r"\bmarri", r"\bmy (wife|husband|spouse|partner|fianc\w*)\b", r"\bwedding\b", r"\bdivorc",
    r"\b(my|our) (kid|kids|child|children|son|daughter|baby|family)\b", r"\bpregnan", r"\bmaternity\b",
    r"\bpaternity\b", r"\bfamily (plan|planning|reasons)\b", r"\breligio", r"\bcaste\b", r"\btemple\b",
    r"\bchurch\b", r"\bmosque\b", r"\bgurdwara\b", r"\bdisab", r"\bmy health\b", r"\bmedical (condition|leave)\b",
]
_PROTECTED_RE = re.compile("|".join(_PROTECTED), re.IGNORECASE)

REDACTED = "[redacted]"


def redact(text: str) -> tuple[str, int]:
    """Drop whole sentences that mention protected attributes; strip fillers. Returns (text, n_redacted)."""
    kept, n = [], 0
    for sent in split_sentences(text):
        if _PROTECTED_RE.search(sent):
            kept.append(REDACTED)
            n += 1
        else:
            kept.append(sent)
    return strip_fillers(" ".join(kept)), n
