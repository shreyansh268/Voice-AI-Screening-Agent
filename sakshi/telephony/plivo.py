"""Plivo: outbound call REST API, answer XML, and the bidirectional audio-stream protocol.

Docs: https://www.plivo.com/docs/voice/api/call/make-a-call  and  .../xml/stream
Audio is mu-law 8 kHz in both directions.
"""

from __future__ import annotations

import base64
import json
from xml.sax.saxutils import escape, quoteattr

import httpx

API = "https://api.plivo.com/v1/Account/{auth_id}"


class PlivoError(RuntimeError):
    pass


class PlivoClient:
    def __init__(self, auth_id: str, auth_token: str, from_number: str):
        if not (auth_id and auth_token and from_number):
            raise PlivoError("PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN and PLIVO_FROM_NUMBER must be set to place calls.")
        self.base = API.format(auth_id=auth_id)
        self.auth = (auth_id, auth_token)
        self.from_number = from_number.lstrip("+")

    async def place_call(self, to_e164: str, answer_url: str, hangup_url: str, time_limit_s: int) -> str:
        payload = {
            "from": self.from_number,
            "to": to_e164.lstrip("+"),
            "answer_url": answer_url,
            "answer_method": "POST",
            "hangup_url": hangup_url,
            "hangup_method": "POST",
            "ring_timeout": 45,
            "time_limit": time_limit_s,
        }
        async with httpx.AsyncClient(auth=self.auth, timeout=15) as c:
            r = await c.post(f"{self.base}/Call/", json=payload)
        if r.status_code >= 300:
            raise PlivoError(f"Plivo call failed ({r.status_code}): {r.text[:300]}")
        data = r.json()
        return data.get("request_uuid") or ""

    async def hangup(self, call_uuid: str) -> None:
        async with httpx.AsyncClient(auth=self.auth, timeout=10) as c:
            await c.delete(f"{self.base}/Call/{call_uuid}/")


def answer_xml(ws_url: str, status_url: str, max_seconds: int) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Response>\n'
        f'  <Stream bidirectional="true" keepCallAlive="true" contentType="audio/x-mulaw;rate=8000" '
        f"streamTimeout={quoteattr(str(max_seconds))} statusCallbackUrl={quoteattr(status_url)} "
        f'statusCallbackMethod="POST">{escape(ws_url)}</Stream>\n</Response>'
    )


# ---------------------------------------------------------------- stream messages
def play_audio(ulaw: bytes) -> str:
    return json.dumps({
        "event": "playAudio",
        "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000, "payload": base64.b64encode(ulaw).decode()},
    })


def clear_audio(stream_id: str) -> str:
    return json.dumps({"event": "clearAudio", "streamId": stream_id})


def checkpoint(stream_id: str, name: str) -> str:
    return json.dumps({"event": "checkpoint", "streamId": stream_id, "name": name})
