import asyncio
import base64
import json

import numpy as np

from sakshi.agent.audio import ulaw_encode
from sakshi.agent.brain import OfflineBrain
from sakshi.agent.script import CallScript
from sakshi.agent.session import PhoneSession
from sakshi.config import Settings

from .test_audio_vad import FakeVAD, frames


class FakeWS:
    def __init__(self):
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self.closed = False

    async def iter_text(self):
        while True:
            m = await self.inbox.get()
            if m is None:
                return
            yield m

    async def send_text(self, t):
        self.sent.append(json.loads(t))

    async def close(self):
        self.closed = True
        await self.inbox.put(None)

    def push_audio(self, pcm):
        for i in range(0, pcm.size, 160):
            payload = base64.b64encode(ulaw_encode(pcm[i:i + 160])).decode()
            self.inbox.put_nowait(json.dumps({"event": "media", "media": {"payload": payload}}))


class FakeSTT:
    def __init__(self, replies):
        self.replies = list(replies)

    async def transcribe(self, pcm, rate=8000):
        return self.replies.pop(0) if self.replies else ""


class FakeTTS:
    async def synth(self, text):
        return np.zeros(int(0.05 * 8000), np.int16)  # 50 ms per line keeps the test fast


def settings():
    return Settings(answer_end_ms=600, short_answer_end_ms=400, no_response_s=30, hf_token="x")


async def wait_for(cond, timeout=5.0):
    t = 0.0
    while not cond():
        await asyncio.sleep(0.05)
        t += 0.05
        assert t < timeout, "timed out"


async def test_session_runs_opening_answer_and_next_question(job):
    ws = FakeWS()
    script = CallScript(job.interview_plan(), "Asha", "Acme", OfflineBrain())
    stt = FakeSTT(["My notice period is sixty days, I'm in Pune and I expect eighteen lakhs."])
    sess = PhoneSession(ws, script, settings(), stt, FakeTTS(), None, vad=FakeVAD())
    task = asyncio.create_task(sess.run())

    ws.inbox.put_nowait(json.dumps({"event": "start", "start": {"streamId": "s1", "callId": "c1"}}))
    await wait_for(lambda: any(t.kind == "question" and t.t_start is not None for t in script.turns))
    await asyncio.sleep(0.2)  # let the opening finish "playing"
    ws.push_audio(frames(1.5, 1.2))
    await wait_for(lambda: script.qi == 1)
    await wait_for(lambda: any(t.kind == "question" and t.question_id == "q2" and t.t_start is not None for t in script.turns))

    assert script.facts.notice_days == 60 and script.facts.location == "Pune"
    assert any(m["event"] == "playAudio" for m in ws.sent)
    assert any(m["event"] == "checkpoint" for m in ws.sent)
    kinds = [t.kind for t in script.turns if t.speaker == "agent"]
    assert kinds[:3] == ["open", "question", "ack"]
    assert sess.quality.utterances == 1

    await ws.inbox.put(json.dumps({"event": "stop"}))
    await task
    assert script.end_reason == "dropped"  # stream ended mid-call


async def test_speech_during_opening_is_ignored(job):
    ws = FakeWS()
    script = CallScript(job.interview_plan(), "Asha", "Acme", OfflineBrain())

    class SlowTTS(FakeTTS):
        async def synth(self, text):
            return np.zeros(int(3 * 8000), np.int16)  # 3 s lines: opening still playing below

    stt = FakeSTT(["Hello? Yes, speaking."])
    sess = PhoneSession(ws, script, settings(), stt, SlowTTS(), None, vad=FakeVAD())
    task = asyncio.create_task(sess.run())
    ws.inbox.put_nowait(json.dumps({"event": "start", "start": {"streamId": "s1", "callId": "c1"}}))
    await wait_for(lambda: any(t.kind == "open" and t.t_start is not None for t in script.turns))
    ws.push_audio(frames(0.8, 1.0))  # "hello?" over the opening
    await asyncio.sleep(1.0)
    assert sess.quality.utterances == 0 and stt.replies  # ignored, never transcribed
    assert not any(m["event"] == "clearAudio" for m in ws.sent)
    await ws.inbox.put(json.dumps({"event": "stop"}))
    await task


async def test_barge_in_clears_audio(job):
    ws = FakeWS()
    script = CallScript(job.interview_plan(), "Asha", "Acme", OfflineBrain())

    class SlowTTS(FakeTTS):
        async def synth(self, text):
            return np.zeros(int((0.2 if "Sakshi" in text else 4) * 8000), np.int16)

    sess = PhoneSession(ws, script, settings(), FakeSTT(["sixty days"]), SlowTTS(), None, vad=FakeVAD())
    task = asyncio.create_task(sess.run())
    ws.inbox.put_nowait(json.dumps({"event": "start", "start": {"streamId": "s1", "callId": "c1"}}))
    await wait_for(lambda: any(t.kind == "question" and t.t_start is not None for t in script.turns))
    await asyncio.sleep(0.5)  # opening (0.2 s) done; question (4 s) playing
    ws.push_audio(frames(0.6, 0.0))
    await wait_for(lambda: any(m["event"] == "clearAudio" for m in ws.sent))
    q_turn = next(t for t in script.turns if t.kind == "question")
    assert q_turn.idx in sess.interrupted
    await ws.inbox.put(json.dumps({"event": "stop"}))
    await task
