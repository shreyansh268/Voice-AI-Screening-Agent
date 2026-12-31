"""Text-mode simulator: run a full screen without a phone line, then score it.

  python -m sakshi.sim                       # you type the candidate's answers
  python -m sakshi.sim --persona strong      # gpt-oss plays the candidate
  python -m sakshi.sim --persona vague --offline   # no network: offline brain, no scoring

The call is saved like a real one (channel "sim") and shows up in the console.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from .agent.brain import OfflineBrain
from .config import get_settings
from .db import Call
from .llm import LLM
from .service import Services

PERSONAS = {
    "strong": "You are an experienced SDET (6 years). Notice period 30 days, based in Pune, expecting 24 lakhs per "
              "annum. Give concrete, specific answers with real-sounding details, trade-offs and measured impact.",
    "weak": "You are a junior manual tester trying automation. Notice period 90 days, based in Kolkata, not willing "
            "to relocate, expecting 35 lakhs. Give short, generic answers without examples.",
    "vague": "You are a mid-level tester. Notice 60 days, Bengaluru, expecting 18 lakhs. Your first answer to each "
             "question is vague and brief; when asked a follow-up you give one concrete detail.",
    "overshare": "You are a capable SDET (4 years) in Hyderabad, notice 45 days, expecting 20 lakhs. While answering "
                 "you mention personal life details (your age, being recently married, planning children).",
    "reschedule": "You are driving and it is not a good time. Ask to be called later.",
    # Text stand-in for barge-in: on a real call, overlapping utterances in one answer window are joined into
    # one transcript, so each reply here stacks several fragments the way that joined text would read.
    "talkover": "You are an impatient SDET (5 years) in Hyderabad, notice 30 days, expecting 22 lakhs. You keep "
                "talking over the interviewer. Start most replies as if you cut in before they finished (\"yeah "
                "yeah, so-\"), and pack two or three things into one turn: part of an answer, a request to repeat "
                "or explain the question, a change of mind, or a correction to something you said earlier (for "
                "example your notice period). Sometimes start answering the next question before it is asked. "
                "Never ask to reschedule or to speak to a person.",
}

CANDIDATE_SYSTEM = (
    "You are role-playing a job candidate on a phone screen for an SDET role. {persona} "
    "Speak naturally, as spoken words (no lists, no markdown), 1-5 sentences. Reply with JSON only: {{\"say\": \"...\"}}"
)


async def persona_reply(llm: LLM, persona: str, history: list[str], agent_line: str) -> str:
    convo = "\n".join(history[-12:] + [f"Interviewer: {agent_line}"])
    obj = await llm.json(CANDIDATE_SYSTEM.format(persona=PERSONAS[persona]), convo + "\nCandidate:", temperature=0.8)
    return str((obj or {}).get("say", "")).strip()


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default="sdet")
    ap.add_argument("--name", default="Test Candidate")
    ap.add_argument("--persona", choices=sorted(PERSONAS), help="LLM-simulated candidate (default: you type)")
    ap.add_argument("--offline", action="store_true", help="no network: offline brain, skip scoring")
    args = ap.parse_args()

    svc = Services(get_settings())
    if args.job not in svc.jobs:
        print(f"unknown job {args.job}; available: {', '.join(svc.jobs)}")
        return 2
    if (args.persona or not args.offline) and not svc.settings.hf_token:
        print("HF_TOKEN is not set. Use --offline, or set HF_TOKEN in .env")
        return 2

    cand = svc.add_candidate(f"{args.name} (sim{'-' + args.persona if args.persona else ''})", "+919000000000", args.job)
    call = svc.create_call(cand.id, channel="sim")
    with svc.db.session() as s:
        call = s.get(Call, call.id)
        script = svc.new_script(call, brain=OfflineBrain() if args.offline else None)

    cand_llm = LLM(svc.settings.llm_base_url, svc.settings.hf_token, svc.settings.dialog_model) if args.persona else None
    history: list[str] = []

    def show(action):
        for ln in action.lines:
            print(f"\033[36mSakshi:\033[0m {ln.text}" + (f"  \033[2m[{ln.turn.kind}]\033[0m" if ln.turn.kind in ("probe", "clarify") else ""))
            history.append(f"Interviewer: {ln.text}")

    action = script.start()
    show(action)
    while not script.ended:
        if cand_llm:
            reply = await persona_reply(cand_llm, args.persona, history, action.lines[-1].text if action.lines else "")
            print(f"\033[33mCandidate:\033[0m {reply}")
        else:
            try:
                reply = input("\033[33mCandidate>\033[0m ").strip()
            except (EOFError, KeyboardInterrupt):
                script.mark_dropped()
                break
        history.append(f"Candidate: {reply}")
        if not reply:
            action = await script.on_silence()
        else:
            ack = script.quick_ack()
            if ack:
                show(type(action)([ack]))
            action = await script.on_candidate(reply)
        show(action)

    svc.save_call_result(call.id, script, quality=None, audio_path=None)
    print(f"\nCall saved: end_reason={script.end_reason} flags={sorted(script.flags)} facts={script.facts.model_dump()}")
    if args.offline:
        print("Offline mode: scoring skipped (it needs the scorer model). Re-run scoring from the console later.")
        return 0
    print("Scoring...")
    await svc.score(call.id)
    with svc.db.session() as s:
        c = s.get(Call, call.id)
        for sc in c.scores:
            print(f"  {sc.question_id}: {sc.value}  quote={sc.quote!r}  conf={sc.confidence}")
        rec = c.recommendation
        if rec:
            print(f"Recommendation: {rec.outcome}  ({rec.weighted_score}/100)")
            for r in rec.reasons:
                print(f"  - {r}")
        else:
            print(f"Scoring status: {c.scoring_status} {c.error or ''}")
    print(f"Review: http://localhost:8000/calls/{call.id}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
