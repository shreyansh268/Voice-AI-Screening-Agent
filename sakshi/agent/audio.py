"""Audio helpers: G.711 mu-law, resampling, decoding, WAV, and a two-channel call recorder."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import av
import numpy as np

PHONE_RATE = 8000

# ---------------------------------------------------------------- G.711 mu-law
_BIAS, _CLIP = 0x84, 32635


def _build_decode_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.int16)
    for i in range(256):
        u = ~i & 0xFF
        sign, exponent, mantissa = u & 0x80, (u >> 4) & 0x07, u & 0x0F
        sample = (((mantissa << 3) + _BIAS) << exponent) - _BIAS
        table[i] = -sample if sign else sample
    return table


_DECODE = _build_decode_table()


def ulaw_decode(data: bytes) -> np.ndarray:
    return _DECODE[np.frombuffer(data, dtype=np.uint8)]


def ulaw_encode(pcm: np.ndarray) -> bytes:
    x = pcm.astype(np.int32)
    sign = (x < 0).astype(np.int32)
    x = np.minimum(np.abs(x), _CLIP) + _BIAS
    exponent = np.clip(np.floor(np.log2(x)).astype(np.int32) - 7, 0, 7)
    mantissa = (x >> (exponent + 3)) & 0x0F
    u = ~((sign << 7) | (exponent << 4) | mantissa) & 0xFF
    return u.astype(np.uint8).tobytes()


# ---------------------------------------------------------------- resample / decode / wav
def resample(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or pcm.size == 0:
        return pcm.astype(np.int16)
    frame = av.AudioFrame.from_ndarray(pcm.astype(np.int16).reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = src_rate
    rs = av.AudioResampler(format="s16", layout="mono", rate=dst_rate)
    out = [f.to_ndarray().reshape(-1) for f in rs.resample(frame)] + [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    return np.concatenate(out).astype(np.int16) if out else np.zeros(0, np.int16)


def decode_audio(data: bytes, rate: int = PHONE_RATE) -> np.ndarray:
    """Decode any container/codec (wav, mp3, flac, ...) to mono int16 at `rate`."""
    chunks = []
    with av.open(io.BytesIO(data)) as container:
        rs = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in rs.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    return np.concatenate(chunks).astype(np.int16) if chunks else np.zeros(0, np.int16)


def wav_bytes(pcm: np.ndarray, rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------- recorder
class CallRecorder:
    """Left channel = candidate, right channel = Sakshi. Agent audio is placed at its playback offset."""

    def __init__(self, rate: int = PHONE_RATE):
        self.rate = rate
        self._cand: list[np.ndarray] = []
        self._cand_len = 0
        self._agent: list[tuple[int, np.ndarray]] = []

    def add_candidate(self, pcm: np.ndarray) -> None:
        self._cand.append(pcm)
        self._cand_len += pcm.size

    def add_agent(self, pcm: np.ndarray, t_start: float) -> None:
        self._agent.append((int(t_start * self.rate), pcm))

    def truncate_agent(self, t: float) -> None:
        """Barge-in: cut any agent audio scheduled after time t."""
        cut = int(t * self.rate)
        kept = []
        for off, pcm in self._agent:
            if off >= cut:
                continue
            kept.append((off, pcm[: max(0, cut - off)]))
        self._agent = kept

    def save(self, path: Path) -> Path:
        cand = np.concatenate(self._cand) if self._cand else np.zeros(0, np.int16)
        n = max([cand.size] + [off + p.size for off, p in self._agent])
        stereo = np.zeros((n, 2), dtype=np.int32)
        stereo[: cand.size, 0] = cand
        for off, p in self._agent:
            stereo[off : off + p.size, 1] += p
        stereo = np.clip(stereo, -32768, 32767).astype(np.int16)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wav_bytes(stereo.reshape(-1), self.rate, channels=2))
        return path
