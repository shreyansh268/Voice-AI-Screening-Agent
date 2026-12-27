from pathlib import Path

import pytest

from sakshi.config import get_settings
from sakshi.jobs import load_job

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_from_real_credentials(monkeypatch):
    """Tests must never place real calls: blank out telephony credentials from the developer's .env.
    (Environment variables take priority over .env in pydantic-settings.)"""
    for var in ("PLIVO_AUTH_ID", "PLIVO_AUTH_TOKEN", "PLIVO_FROM_NUMBER"):
        monkeypatch.setenv(var, "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def job():
    return load_job(ROOT / "config" / "jobs" / "sdet.yaml")
