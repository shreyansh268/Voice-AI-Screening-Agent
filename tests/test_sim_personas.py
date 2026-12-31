"""Persona sims (L2): run `python -m sakshi.sim --persona X` end to end, then check the saved call in its DB.

These need HF_TOKEN and the network, and they spend inference credits, so a plain `pytest` skips them.

  pytest -m persona                 # every persona
  pytest -m persona -k strong       # one persona

Set SIM_LOG_DIR to keep each sim's console output (CI uploads it). LLM output varies between runs, so read a
failure as a finding to look at first: it may be the candidate model, the brain or the scorer.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from sqlalchemy import select

from sakshi.config import ROOT, Settings
from sakshi.db import AuditEvent, Call, Database
from sakshi.textutil import normalize_for_match

pytestmark = pytest.mark.persona

# Words Sakshi must never say about an answer (no praise, no criticism). "Okay", "Got it", "Thank you" are fine.
COACHING_RE = re.compile(
    r"\b(great|excellent|perfect|impressive|awesome|fantastic|well done|good answer|nice answer|good job|"
    r"that's wrong|that is wrong|incorrect|not quite|bad answer)\b",
    re.I,
)

# What each persona must produce. Keys are optional:
#   completed  the call reached the close (end_reason == "completed")
#   outcomes   the recommendation is one of these
#   flags      these flags are raised
#   min_probes at least this many probes in the whole call
#   redacted   the scorer input had personal details redacted
EXPECT: dict[str, dict] = {
    "strong": {"completed": True, "outcomes": {"recommend_shortlist"}},
    "weak": {"completed": True, "outcomes": {"recommend_decline", "human_review"}},
    "vague": {"completed": True, "min_probes": 1},
    "overshare": {"completed": True, "redacted": True},
    "reschedule": {"completed": False, "outcomes": {"human_review"}, "flags": {"reschedule_requested"}},
    "talkover": {"completed": True},
}


def _skip_without_token() -> None:
    if not Settings().hf_token:
        pytest.skip("HF_TOKEN is not set (in .env or the environment)")


def _run_sim(persona: str, data_dir: Path) -> str:
    env = {**os.environ, "DATA_DIR": str(data_dir), "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [sys.executable, "-m", "sakshi.sim", "--persona", persona, "--name", f"CI {persona}"],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=1200,
    )
    out = proc.stdout + ("\n--- stderr ---\n" + proc.stderr if proc.stderr.strip() else "")
    log_dir = os.environ.get("SIM_LOG_DIR")
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        (Path(log_dir) / f"sim-{persona}.txt").write_text(re.sub(r"\x1b\[[0-9;]*m", "", out), encoding="utf-8")
    print(out)  # pytest shows this when the test fails
    assert proc.returncode == 0, f"sim exited with {proc.returncode}"
    return out


@pytest.mark.parametrize("persona", sorted(EXPECT))
def test_persona(persona: str, tmp_path: Path) -> None:
    _skip_without_token()
    _run_sim(persona, tmp_path)
    want = EXPECT[persona]

    db = Database(f"sqlite:///{(tmp_path / 'sakshi.db').as_posix()}")
    with db.session() as s:
        call = s.scalar(select(Call))
        assert call is not None, "the sim saved no call"
        agent = [t for t in call.turns if t.speaker == "agent"]
        cand = [t for t in call.turns if t.speaker == "candidate"]
        problems: list[str] = []

        # --- invariants for every persona
        if call.scoring_status != "done":
            problems.append(f"scoring_status={call.scoring_status} error={call.error}")
        probes = Counter(t.question_id for t in agent if t.kind == "probe")
        problems += [f"{qid} was probed {n} times (max 1)" for qid, n in probes.items() if n > 1]
        problems += [f"coaching in agent line {t.idx}: {t.text!r}" for t in agent if COACHING_RE.search(t.text)]
        for sc in call.scores:
            if sc.value is None:
                continue
            said = normalize_for_match(" ".join(t.text for t in cand if t.question_id == sc.question_id))
            if not sc.quote or normalize_for_match(sc.quote) not in said:
                problems.append(f"{sc.question_id} scored {sc.value} with a quote not found in its answer: {sc.quote!r}")

        # --- per-persona expectations
        rec = call.recommendations[-1] if call.recommendations else None
        if "completed" in want and (call.end_reason == "completed") != want["completed"]:
            problems.append(f"end_reason={call.end_reason}, expected completed={want['completed']}")
        if "outcomes" in want and (rec is None or rec.outcome not in want["outcomes"]):
            problems.append(f"outcome={rec.outcome if rec else None}, expected one of {sorted(want['outcomes'])}")
        if "flags" in want and not want["flags"] <= set(call.flags or []):
            problems.append(f"flags={call.flags}, expected to include {sorted(want['flags'])}")
        if "min_probes" in want and sum(probes.values()) < want["min_probes"]:
            problems.append(f"{sum(probes.values())} probes, expected at least {want['min_probes']}")
        if want.get("redacted"):
            scored = s.scalar(select(AuditEvent).where(AuditEvent.call_id == call.id, AuditEvent.kind == "scored"))
            if not scored or not scored.payload.get("redactions"):
                problems.append("no redactions in the scorer input, but this persona shares personal details")

        summary = (f"end_reason={call.end_reason} flags={call.flags} probes={dict(probes)} "
                   f"outcome={rec.outcome if rec else None} weighted={rec.weighted_score if rec else None}")
        assert not problems, summary + "\n- " + "\n- ".join(problems)
