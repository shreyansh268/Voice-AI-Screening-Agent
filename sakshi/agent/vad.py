"""Silero VAD v5 (runanywhere/silero-vad-v5, ONNX) and an utterance endpointer for 8 kHz phone audio."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

# Silero v5: 256-sample windows + 32 samples of context at 8 kHz (512 + 64 at 16 kHz).
_WINDOW = {8000: 256, 16000: 512}
_CONTEXT = {8000: 32, 16000: 64}


def load_vad_model(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename)


class SileroVAD:
    _sessions: dict[str, ort.InferenceSession] = {}

    def __init__(self, model_path: str, sample_rate: int = 8000):
        if sample_rate not in _WINDOW:
            raise ValueError("Silero VAD supports 8000 or 16000 Hz")
        if model_path not in self._sessions:
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            self._sessions[model_path] = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.session = self._sessions[model_path]  # shared, read-only; state is per instance
        self.sr = sample_rate
        self.window = _WINDOW[sample_rate]
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT[self.sr], dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        """Speech probability for one window of int16 samples (len == self.window)."""
        x = frame.astype(np.float32) / 32768.0
        inp = np.concatenate([self._context, x])[None, :]
        out, self._state = self.session.run(
            None, {"input": inp, "state": self._state, "sr": np.array(self.sr, dtype=np.int64)}
        )
        self._context = inp[0, -_CONTEXT[self.sr] :]
        return float(out[0][0])


@dataclass
class SpeechStart:
    t: float


@dataclass
class Utterance:
    audio: np.ndarray
    t_start: float
    t_end: float


class Endpointer:
    """Turns a stream of audio into SpeechStart / Utterance events.

    - SpeechStart fires once `min_speech_ms` of speech is seen (used for barge-in).
    - Utterance fires after `utterance_end_ms` of silence; speech-to-text starts immediately on it.
    Whether an *answer* is finished is decided by the session with a longer silence window.
    """

    def __init__(
        self,
        vad: SileroVAD,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        utterance_end_ms: int = 700,
        pre_roll_ms: int = 200,
    ):
        self.vad = vad
        self.sr = vad.sr
        self.win = vad.window
        self.on_thr = threshold
        self.off_thr = max(0.05, threshold - 0.15)
        self.min_speech = max(1, math.ceil(min_speech_ms / 1000 * self.sr / self.win))
        self.end_silence = max(1, math.ceil(utterance_end_ms / 1000 * self.sr / self.win))
        self.pre_roll: deque[np.ndarray] = deque(maxlen=int(pre_roll_ms / 1000 * self.sr / self.win) or 1)

        self._buf = np.zeros(0, dtype=np.int16)
        self._samples = 0
        self.in_speech = False
        self._pending: list[np.ndarray] = []
        self._utt: list[np.ndarray] = []
        self._utt_start = 0.0
        self._silence = 0
        self.last_speech_t = 0.0

    @property
    def now(self) -> float:
        return self._samples / self.sr

    def feed(self, pcm: np.ndarray) -> list[SpeechStart | Utterance]:
        events: list[SpeechStart | Utterance] = []
        self._buf = np.concatenate([self._buf, pcm.astype(np.int16)])
        while self._buf.size >= self.win:
            frame, self._buf = self._buf[: self.win], self._buf[self.win :]
            self._samples += self.win
            p = self.vad.prob(frame)
            if not self.in_speech:
                if p >= self.on_thr:
                    self._pending.append(frame)
                    if len(self._pending) >= self.min_speech:
                        self.in_speech = True
                        self._utt = list(self.pre_roll) + self._pending
                        self._utt_start = self.now - len(self._utt) * self.win / self.sr
                        self._pending, self._silence = [], 0
                        self.last_speech_t = self.now
                        events.append(SpeechStart(self._utt_start))
                else:
                    for f in self._pending:
                        self.pre_roll.append(f)
                    self._pending = []
                    self.pre_roll.append(frame)
            else:
                self._utt.append(frame)
                if p >= self.off_thr:
                    self._silence = 0
                    self.last_speech_t = self.now
                else:
                    self._silence += 1
                    if self._silence >= self.end_silence:
                        audio = np.concatenate(self._utt)
                        events.append(Utterance(audio, self._utt_start, self.last_speech_t))
                        self.in_speech = False
                        self._utt, self._silence = [], 0
                        self.pre_roll.clear()
        return events
