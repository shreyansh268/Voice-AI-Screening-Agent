"""Text helpers shared by the agent, the scorer and the quote validator."""

from __future__ import annotations

import json
import re

FILLERS = ["um", "umm", "uh", "uhh", "uhm", "erm", "er", "hmm", "mm", "you know", "i mean", "like i said"]
_FILLER_RE = re.compile(r"\b(?:" + "|".join(re.escape(f) for f in FILLERS) + r")\b", re.IGNORECASE)
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(\s+\1\b)+", re.IGNORECASE)


def strip_fillers(text: str) -> str:
    """Remove filler words and stutter repeats ("I I think") so fluency cannot leak into scoring."""
    text = _FILLER_RE.sub(" ", text)
    text = _REPEAT_WORD_RE.sub(r"\1", text)
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    text = re.sub(r"([,.?!])(\s*[,.?!])+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip(" ,")


def normalize_for_match(text: str) -> str:
    """Canonical form used to check that a quote really appears in a transcript."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^\w\s']", " ", text).replace("'", "")
    return strip_fillers(text)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+", text.strip())
    return [p for p in parts if p]


_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "a": 1, "an": 1,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUM_WORD = r"(?:" + "|".join(sorted(list(_UNITS) + list(_TENS), key=len, reverse=True)) + r")"
_NUM_PHRASE_RE = re.compile(
    rf"\b({_NUM_WORD}(?:[\s-]+{_NUM_WORD})?)(\s+and\s+a\s+half|\s+point\s+{_NUM_WORD})?\b", re.IGNORECASE
)


def _phrase_value(words: str) -> int | None:
    total = 0
    for w in re.split(r"[\s-]+", words.lower()):
        if w in _TENS:
            total += _TENS[w]
        elif w in _UNITS:
            total += _UNITS[w]
        else:
            return None
    return total


def words_to_numbers(text: str) -> str:
    """'sixty days' -> '60 days', 'eighteen and a half lakhs' -> '18.5 lakhs'."""

    def repl(m: re.Match) -> str:
        base = _phrase_value(m.group(1))
        if base is None:
            return m.group(0)
        suffix = (m.group(2) or "").lower()
        if "half" in suffix:
            return f"{base}.5"
        if "point" in suffix:
            frac = _phrase_value(suffix.split("point")[1].strip())
            return f"{base}.{frac}" if frac is not None else str(base)
        return str(base)

    # "a"/"an" alone should not become 1 unless followed by a unit word (handled by callers' patterns)
    out = _NUM_PHRASE_RE.sub(lambda m: m.group(0) if m.group(1).lower() in ("a", "an") else repl(m), text)
    return out


def fmt_number(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def parse_json_object(text: str) -> dict | None:
    """Extract the first JSON object from a model reply (tolerates code fences / prose)."""
    if not text:
        return None
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : i + 1])
                    break
        start = text.find("{", start + 1) if not candidates else -1
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None
