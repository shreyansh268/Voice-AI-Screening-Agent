"""Speech-to-text (Nemotron 3.5 ASR) and text-to-speech (Kokoro) via Hugging Face Inference Providers."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from pathlib import Path

import numpy as np
from huggingface_hub import InferenceClient

from .audio import PHONE_RATE, decode_audio, resample, wav_bytes

log = logging.getLogger(__name__)


class STT:
    def __init__(self, token: str, model: str, provider: str):
        self.client = InferenceClient(provider=provider, api_key=token, timeout=15)
        self.model = model

    def _transcribe_sync(self, pcm: np.ndarray, rate: int) -> str:
        audio16 = resample(pcm, rate, 16000)
        out = self.client.automatic_speech_recognition(wav_bytes(audio16, 16000), model=self.model)
        return (out.text or "").strip()

    async def transcribe(self, pcm: np.ndarray, rate: int = PHONE_RATE) -> str:
        """Returns transcript text. Raises on repeated failure so the caller can count STT errors."""
        t0 = time.perf_counter()
        last: Exception | None = None
        for attempt in range(2):
            try:
                text = await asyncio.to_thread(self._transcribe_sync, pcm, rate)
                log.info("stt %.2fs (%.1fs audio): %r", time.perf_counter() - t0, pcm.size / rate, text)
                return text
            except Exception as e:  # noqa: BLE001
                last = e
                log.warning("stt attempt %d failed: %s", attempt + 1, e)
        raise RuntimeError(f"STT failed: {last}")


class TTS:
    """Synthesizes to 8 kHz int16. Every line is cached on disk by (model, voice, text)."""

    def __init__(self, token: str, model: str, provider: str, voice: str, cache_dir: Path):
        self.client = InferenceClient(provider=provider, api_key=token, timeout=20)
        self.model = model
        self.voice = voice
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, asyncio.Lock] = {}

    def _path(self, text: str) -> Path:
        key = hashlib.sha1(f"{self.model}|{self.voice}|{text}".encode()).hexdigest()
        return self.cache_dir / f"{key}.pcm"

    def _synth_sync(self, text: str) -> np.ndarray:
        audio = self.client.text_to_speech(
            text, model=self.model, extra_body={"voice": self.voice, "response_format": "wav"}
        )
        return decode_audio(audio, PHONE_RATE)

    async def synth(self, text: str) -> np.ndarray:
        path = self._path(text)
        if path.exists():
            return np.frombuffer(path.read_bytes(), dtype=np.int16)
        lock = self._locks.setdefault(str(path), asyncio.Lock())
        async with lock:
            if path.exists():
                return np.frombuffer(path.read_bytes(), dtype=np.int16)
            t0 = time.perf_counter()
            pcm = await asyncio.to_thread(self._synth_sync, text)
            log.info("tts %.2fs for %d chars", time.perf_counter() - t0, len(text))
            path.write_bytes(pcm.astype(np.int16).tobytes())
            return pcm

    async def prewarm(self, lines: list[str]) -> None:
        results = await asyncio.gather(*[self.synth(t) for t in lines], return_exceptions=True)
        for t, r in zip(lines, results):
            if isinstance(r, Exception):
                log.warning("tts prewarm failed for %r: %s", t[:40], r)
