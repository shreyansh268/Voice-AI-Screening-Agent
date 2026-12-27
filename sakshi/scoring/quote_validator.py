"""No quote, no score: a score stands only if its quote really appears in what the candidate said."""

from __future__ import annotations

import re

from ..textutil import normalize_for_match

MIN_WORDS = 4


def validate_quote(quote: str | None, candidate_text: str, min_words: int = MIN_WORDS) -> bool:
    """True if `quote` (allowing '...' gaps between fragments, in order) occurs in `candidate_text`.

    Matching is on normalized text (case, punctuation and filler words ignored), so the scorer can
    quote a cleaned-up answer, but it cannot invent or paraphrase.
    """
    if not quote or "[redacted]" in quote.lower():
        return False
    source = normalize_for_match(candidate_text)
    fragments = [normalize_for_match(f) for f in re.split(r"\.{3}|…", quote)]
    fragments = [f for f in fragments if f]
    if not fragments or sum(len(f.split()) for f in fragments) < min_words:
        return False
    pos = 0
    for frag in fragments:
        if len(fragments) > 1 and len(frag.split()) < 3:
            return False  # tiny fragments joined by ellipses could stitch together anything
        found = source.find(frag, pos)
        if found == -1 or not _on_word_boundary(source, found, len(frag)):
            return False
        pos = found + len(frag)
    return True


def _on_word_boundary(s: str, start: int, length: int) -> bool:
    before_ok = start == 0 or s[start - 1] == " "
    end = start + length
    after_ok = end == len(s) or s[end] == " "
    return before_ok and after_ok
