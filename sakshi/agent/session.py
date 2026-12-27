"""One live phone call: audio stream <-> VAD/endpointing <-> STT <-> CallScript <-> TTS.

Turn-taking:
- Each utterance (VAD silence >= utterance_end_ms) is sent to STT immediately, in the background.
- The *answer* ends after a longer silence (answer_end_ms; shorter for gate/confirm). Then Sakshi plays a
  cached neutral ack at once (masking model latency) and asks the script what to say next.
- Candidate speech during an interruptible line barges in (clears queued audio). Speech during the
  opening/closing lines is ignored.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import Settings
from ..telephony import plivo
from .audio import PHONE_RATE, CallRecorder, ulaw_decode, ulaw_encode
from .script import Action, CallScript, Line, Phase
from .speech import STT, TTS
from .vad import Endpointer, SileroVAD, SpeechStart, Utterance

log = logging.getLogger(__name__)
CHUNK_SAMPLES = PHONE_RATE // 2  # send 0.5 s of audio per playAudio message


@dataclass
class _Pending:
    task: asyncio.Task
    t_start: float
    t_end: float
    seconds: float


@dataclass
class Quality:
    utterances: int = 0
    empty_stt: int = 0
    stt_errors: int = 0
    speech_seconds: float = 0.0
    turn_latencies: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        lat = sorted(self.turn_latencies)
        p95 = lat[int(0.95 * (len(lat) - 1))] if lat else None
        return {
            "utterances": self.utterances, "empty_stt": self.empty_stt, "stt_errors": self.stt_errors,
            "speech_seconds": round(self.speech_seconds, 1),
            "latency_p50_s": round(lat[len(lat) // 2], 2) if lat else None,
            "latency_p95_s": round(p95, 2) if p95 is not None else None,
        }


class PhoneSession:
    def __init__(self, ws, script: CallScript, settings: Settings, stt: STT, tts: TTS, vad_model_path: str | None,
                 hangup=None, vad=None):
        self.ws = ws
        self.script = script
        self.s = settings
        self.stt = stt
        self.tts = tts
        self.hangup = hangup  # async callable(provider_call_id)
        self.endpointer = Endpointer(vad or SileroVAD(vad_model_path, PHONE_RATE), threshold=settings.vad_threshold,
                                     utterance_end_ms=settings.utterance_end_ms)
        self.recorder = CallRecorder()
        self.quality = Quality()
        self.stream_id = ""
        self.provider_call_id = ""
        self.t0 = time.monotonic()

        self.pending: list[_Pending] = []
        self.playing_until = 0.0  # session-clock time when queued agent audio finishes
        self.current_line: Line | None = None
        self.queue: list[tuple[Line, float, float]] = []  # (line, t_start, t_end) sent but maybe unplayed
        self.ignore_utterance = False
        self.busy = False  # script/brain is working on a reply
        self.last_agent_end = 0.0
        self.ending = False
        self.interrupted: set[int] = set()
        self._send_lock = asyncio.Lock()

    def now(self) -> float:
        return time.monotonic() - self.t0

    @property
    def agent_speaking(self) -> bool:
        return self.now() < self.playing_until

    # ------------------------------------------------------------------ main loop
    async def run(self) -> None:
        ticker = asyncio.create_task(self._tick())
        try:
            async for raw in self.ws.iter_text():
                msg = json.loads(raw)
                ev = msg.get("event")
                if ev == "start":
                    st = msg.get("start", {})
                    self.stream_id = st.get("streamId", "") or msg.get("streamId", "")
                    self.provider_call_id = st.get("callId", "")
                    self.t0 = time.monotonic()
                    asyncio.create_task(self._speak(self.script.start()))
                elif ev == "media":
                    await self._on_audio(ulaw_decode(base64.b64decode(msg["media"]["payload"])))
                elif ev == "playedStream":
                    pass  # checkpoints are informative; playback timing is tracked locally
                elif ev == "stop":
                    break
        except Exception as e:  # noqa: BLE001 - websocket closed by peer
            log.info("stream closed: %s", e)
        finally:
            ticker.cancel()
            if not self.script.ended:
                self.script.mark_dropped()
            for p in self.pending:
                p.task.cancel()

    async def _on_audio(self, pcm: np.ndarray) -> None:
        self.recorder.add_candidate(pcm)
        for ev in self.endpointer.feed(pcm):
            if isinstance(ev, SpeechStart):
                self._on_speech_start()
            elif isinstance(ev, Utterance):
                self._on_utterance(ev)

    def _on_speech_start(self) -> None:
        if self.script.ended:
            self.ignore_utterance = True
            return
        if self.agent_speaking:
            line = self._line_playing_at(self.now())
            if line is not None and not line.interruptible:
                self.ignore_utterance = True  # talking over the opening / closing: ignore
                return
            asyncio.create_task(self._barge_in())

    def _on_utterance(self, u: Utterance) -> None:
        if self.ignore_utterance:
            self.ignore_utterance = False
            return
        seconds = u.audio.size / PHONE_RATE
        if seconds < 0.3:
            return
        self.quality.utterances += 1
        self.quality.speech_seconds += seconds
        task = asyncio.create_task(self._transcribe(u.audio))
        self.pending.append(_Pending(task, u.t_start, u.t_end, seconds))

    async def _transcribe(self, audio: np.ndarray) -> str:
        try:
            text = await self.stt.transcribe(audio)
        except Exception:  # noqa: BLE001
            self.quality.stt_errors += 1
            return ""
        if not text:
            self.quality.empty_stt += 1
        return text

    # ------------------------------------------------------------------ timers
    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(0.1)
            try:
                await self._tick_once()
            except Exception:  # noqa: BLE001
                log.exception("tick failed")

    def _answer_end_s(self) -> float:
        q = self.script.current
        short = self.script.phase == Phase.CONFIRM or (q is not None and q.kind == "gate")
        return (self.s.short_answer_end_ms if short else self.s.answer_end_ms) / 1000

    async def _tick_once(self) -> None:
        if self.ending or self.script.ended:
            return
        if self.now() > self.s.max_call_seconds:
            await self._speak(self.script.force_end("max_duration"))
            return
        if self.busy:
            return
        silent_for = self.endpointer.now - self.endpointer.last_speech_t
        if self.pending and not self.endpointer.in_speech and silent_for >= self._answer_end_s():
            await self._finish_answer()
            return
        if (not self.pending and not self.endpointer.in_speech and not self.agent_speaking
                and self.last_agent_end and self.now() - max(self.last_agent_end, self.endpointer.last_speech_t) > self.s.no_response_s):
            self.busy = True
            try:
                await self._speak(await self.script.on_silence())
            finally:
                self.busy = False

    async def _finish_answer(self) -> None:
        self.busy = True
        t_answer_end = self.now()
        try:
            batch, self.pending = self.pending, []
            ack = None
            if self.script.phase == Phase.ASK and sum(p.seconds for p in batch) >= 1.0:
                ack = self.script.quick_ack()
                if ack:
                    await self._speak(Action([ack]))
            texts = [await p.task for p in batch]
            text = " ".join(t for t in texts if t).strip()
            if not text:
                if ack:
                    pass  # noise or unintelligible: we acked; wait for the candidate to continue
                return
            action = await self.script.on_candidate(text, batch[0].t_start, batch[-1].t_end)
            if action.lines:
                self.quality.turn_latencies.append(self.now() - t_answer_end)
            await self._speak(action)
        finally:
            self.busy = False

    # ------------------------------------------------------------------ speaking
    def _line_playing_at(self, t: float) -> Line | None:
        for line, a, b in self.queue:
            if a <= t < b:
                return line
        return None

    async def _speak(self, action: Action) -> None:
        for line in action.lines:
            try:
                pcm = await self.tts.synth(line.text)
            except Exception as e:  # noqa: BLE001
                log.error("TTS failed for %r: %s", line.text[:60], e)
                continue
            async with self._send_lock:
                start = max(self.now(), self.playing_until)
                dur = pcm.size / PHONE_RATE
                self.playing_until = start + dur
                line.turn.t_start, line.turn.t_end = round(start, 2), round(start + dur, 2)
                self.queue.append((line, start, start + dur))
                self.recorder.add_agent(pcm, start)
                ulaw = ulaw_encode(pcm)
                for i in range(0, len(ulaw), CHUNK_SAMPLES):
                    await self.ws.send_text(plivo.play_audio(ulaw[i : i + CHUNK_SAMPLES]))
                await self.ws.send_text(plivo.checkpoint(self.stream_id, f"turn-{line.turn.idx}"))
                self.last_agent_end = self.playing_until
        if action.end:
            self.ending = True
            asyncio.create_task(self._hangup_after_playback())

    async def _barge_in(self) -> None:
        async with self._send_lock:
            t = self.now()
            await self.ws.send_text(plivo.clear_audio(self.stream_id))
            for line, a, b in self.queue:
                if b > t and line.interruptible:
                    self.interrupted.add(line.turn.idx)
                    if a < t:
                        line.turn.t_end = round(t, 2)
            self.queue = [(ln, a, min(b, t)) for ln, a, b in self.queue if a < t]
            self.recorder.truncate_agent(t)
            self.playing_until = t
            self.last_agent_end = t

    async def _hangup_after_playback(self) -> None:
        await asyncio.sleep(max(0.0, self.playing_until - self.now()) + 0.8)
        try:
            if self.hangup and self.provider_call_id:
                await self.hangup(self.provider_call_id)
        finally:
            try:
                await self.ws.close()
            except Exception:  # noqa: BLE001
                pass
