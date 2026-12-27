"""Smoke-test every model in the stack and report latency.

  python scripts/check_models.py

1. TTS (Kokoro) speaks a gate answer -> 2. downsampled to 8 kHz phone audio, mu-law round-trip ->
3. Silero VAD finds the speech -> 4. Nemotron ASR transcribes it -> 5. gpt-oss extracts the gate facts.
Run this first: STT accuracy on phone-quality audio is the biggest risk in the stack.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from sakshi.agent.audio import ulaw_decode, ulaw_encode  # noqa: E402
from sakshi.agent.brain import LLMBrain  # noqa: E402
from sakshi.agent.vad import Endpointer, SileroVAD, Utterance  # noqa: E402
from sakshi.config import get_settings  # noqa: E402
from sakshi.service import Services  # noqa: E402

SENTENCE = "My notice period is sixty days, I am based in Pune, and my expected CTC is eighteen lakhs per annum."


async def main() -> int:
    st = get_settings()
    if not st.hf_token:
        print("HF_TOKEN not set")
        return 2
    svc = Services(st)
    ok = True

    t = time.perf_counter()
    pcm = await svc.tts.synth(SENTENCE + " ")  # trailing space: bypass cache for timing
    print(f"[tts]  {st.tts_model} via {st.tts_provider}: {time.perf_counter() - t:.2f}s, {pcm.size / 8000:.1f}s audio @8kHz")

    phone = ulaw_decode(ulaw_encode(pcm))  # what the candidate's line actually carries
    silence = np.zeros(8000, np.int16)
    ep = Endpointer(SileroVAD(svc.vad_model_path, 8000))
    utts = [e for e in ep.feed(np.concatenate([silence, phone, silence, silence])) if isinstance(e, Utterance)]
    print(f"[vad]  {st.vad_repo}: {len(utts)} utterance(s) " + ", ".join(f"{u.t_start:.2f}-{u.t_end:.2f}s" for u in utts))
    ok &= len(utts) >= 1

    audio = np.concatenate([u.audio for u in utts]) if utts else phone
    t = time.perf_counter()
    text = await svc.stt.transcribe(audio)
    print(f"[stt]  {st.stt_model} via {st.stt_provider}: {time.perf_counter() - t:.2f}s -> {text!r}")
    ok &= bool(text)

    plan = svc.jobs["sdet"].interview_plan()
    t = time.perf_counter()
    a = await LLMBrain(svc.dialog_llm).assess(plan.questions[0], text, text, probe_allowed=True)
    print(f"[llm]  {st.dialog_model}: {time.perf_counter() - t:.2f}s -> intent={a.intent} facts={a.gate.model_dump() if a.gate else None}")
    ok &= bool(a.gate and a.gate.notice_days == 60 and a.gate.location == "Pune" and a.gate.expected_ctc_lpa == 18)

    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
