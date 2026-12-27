import numpy as np
import pytest

from sakshi.agent.audio import CallRecorder, decode_audio, resample, ulaw_decode, ulaw_encode, wav_bytes
from sakshi.agent.vad import Endpointer, SpeechStart, Utterance


def test_ulaw_roundtrip_error_small():
    x = (np.sin(np.linspace(0, 200, 8000)) * 20000).astype(np.int16)
    y = ulaw_decode(ulaw_encode(x))
    rel = np.abs(y.astype(int) - x.astype(int)).max() / 20000
    assert rel < 0.05
    assert len(ulaw_encode(x)) == x.size


def test_resample_and_decode_wav():
    x = (np.sin(np.linspace(0, 100, 24000)) * 8000).astype(np.int16)
    y = resample(x, 24000, 8000)
    assert abs(y.size - 8000) < 200
    z = decode_audio(wav_bytes(x, 24000), 8000)
    assert abs(z.size - 8000) < 200


def test_recorder_truncates_on_barge_in(tmp_path):
    r = CallRecorder()
    r.add_candidate(np.zeros(16000, np.int16))
    r.add_agent(np.full(8000, 1000, np.int16), t_start=0.5)
    r.truncate_agent(1.0)
    p = r.save(tmp_path / "c.wav")
    assert p.exists() and p.stat().st_size > 44


class FakeVAD:
    """Duck-typed VAD: loud frames are speech."""

    sr, window = 8000, 256

    def prob(self, frame):
        return 1.0 if np.abs(frame).mean() > 500 else 0.0


def frames(speech_s=0.0, silence_s=0.0):
    return np.concatenate([np.full(int(speech_s * 8000), 3000, np.int16), np.zeros(int(silence_s * 8000), np.int16)])


def test_endpointer_emits_start_then_utterance():
    ep = Endpointer(FakeVAD(), utterance_end_ms=700, min_speech_ms=250)
    ev = ep.feed(frames(0.2, 0.3))  # too short to count
    assert ev == []
    ev = ep.feed(frames(1.5, 1.0))
    kinds = [type(e) for e in ev]
    assert kinds == [SpeechStart, Utterance]
    u = ev[1]
    assert 1.3 < (u.t_end - u.t_start) < 1.8


def test_short_pause_inside_utterance_does_not_split():
    ep = Endpointer(FakeVAD(), utterance_end_ms=700)
    ev = ep.feed(np.concatenate([frames(1.0, 0.4), frames(1.0, 1.0)]))
    assert sum(isinstance(e, Utterance) for e in ev) == 1


@pytest.mark.skipif("not __import__('os').path.exists(__import__('os').path.expanduser('~/.cache/huggingface/hub/models--runanywhere--silero-vad-v5'))")
def test_real_silero_is_quiet_on_silence():
    from sakshi.agent.vad import SileroVAD, load_vad_model

    vad = SileroVAD(load_vad_model("runanywhere/silero-vad-v5", "silero_vad.onnx"), 8000)
    ep = Endpointer(vad)
    assert ep.feed(np.zeros(16000, np.int16)) == []
