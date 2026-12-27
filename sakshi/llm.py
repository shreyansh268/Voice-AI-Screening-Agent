"""Thin async client for gpt-oss via the Hugging Face router (OpenAI-compatible)."""

from __future__ import annotations

import logging
import time

from openai import AsyncOpenAI

from .textutil import parse_json_object

log = logging.getLogger(__name__)


class LLM:
    def __init__(self, base_url: str, api_key: str, model: str, reasoning_effort: str = "low"):
        if not api_key:
            raise RuntimeError("HF_TOKEN is not set; cannot call the LLM.")
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=20, max_retries=1)
        self.model = model
        self.reasoning_effort = reasoning_effort

    async def json(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1500,
                   attempts: int = 2) -> dict | None:
        """One JSON object from the model. gpt-oss spends part of max_tokens on reasoning, so an empty or
        truncated reply is retried with a larger budget."""
        for attempt in range(attempts):
            t0 = time.perf_counter()
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=max_tokens * (attempt + 1),
                extra_body={"reasoning_effort": self.reasoning_effort},
            )
            choice = resp.choices[0]
            content = choice.message.content or ""
            obj = parse_json_object(content)
            log.debug("llm %s %.2fs finish=%s -> %s", self.model, time.perf_counter() - t0, choice.finish_reason, content[:200])
            if obj is not None:
                return obj
            log.warning("LLM non-JSON reply (finish=%s, attempt %d): %r", choice.finish_reason, attempt + 1, content[:200])
        return None
