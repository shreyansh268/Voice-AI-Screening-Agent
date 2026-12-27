from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # Hugging Face (Inference Providers)
    hf_token: str = ""
    llm_base_url: str = "https://router.huggingface.co/v1"
    dialog_model: str = "openai/gpt-oss-20b"
    scorer_model: str = "openai/gpt-oss-20b"
    stt_model: str = "nvidia/nemotron-3.5-asr-streaming-0.6b"
    stt_provider: str = "deepinfra"
    tts_model: str = "hexgrad/Kokoro-82M"
    tts_provider: str = "deepinfra"
    tts_voice: str = "af_heart"
    vad_repo: str = "runanywhere/silero-vad-v5"
    vad_file: str = "silero_vad.onnx"

    # Storage
    data_dir: Path = ROOT / "data"
    database_url: str = ""  # default: sqlite file under data_dir
    jobs_dir: Path = ROOT / "config" / "jobs"
    audio_retention_days: int = 30

    # Telephony (Plivo)
    public_base_url: str = ""  # e.g. https://abc.ngrok.app  (must be reachable by Plivo)
    plivo_auth_id: str = ""
    plivo_auth_token: str = ""
    plivo_from_number: str = ""  # Indian caller ID, e.g. 9180XXXXXXXX
    company_name: str = "our company"
    call_hours_start: int = 10  # IST, inclusive
    call_hours_end: int = 19  # IST, exclusive
    max_call_seconds: int = 720

    # Turn-taking (milliseconds)
    vad_threshold: float = 0.5
    utterance_end_ms: int = 700  # silence that closes one utterance (STT starts immediately)
    answer_end_ms: int = 1500  # silence that ends an open-ended answer
    short_answer_end_ms: int = 900  # silence that ends a gate / confirmation answer
    min_barge_in_ms: int = 300
    no_response_s: float = 8.0

    # Console
    console_user: str = "recruiter"
    console_password: str = ""  # empty -> console auth disabled (local dev only)

    @property
    def db_url(self) -> str:
        if self.database_url:
            return self.database_url
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{(self.data_dir / 'sakshi.db').as_posix()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
