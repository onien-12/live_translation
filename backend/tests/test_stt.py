from __future__ import annotations

import wave
from typing import Any

import httpx
import numpy as np
import pytest

from app.services.stt import STTClient, STTError


class _Recorder:
    def __init__(self, response: dict[str, Any], status: int = 200):
        self.response = response
        self.status = status
        self.calls: list[dict] = []

    def make_handler(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append({
                "url": str(request.url),
                "content": request.content,
                "headers": dict(request.headers),
            })
            return httpx.Response(self.status, json=self.response)
        return handler


@pytest.mark.asyncio
async def test_transcribe_returns_text(settings):
    rec = _Recorder({"text": "Привет, мир!"})
    transport = httpx.MockTransport(rec.make_handler())
    client_obj = httpx.AsyncClient(
        base_url=settings.whisper_url, transport=transport
    )
    stt = STTClient(settings, client=client_obj)

    samples = np.ones(16000, dtype=np.int16)
    text = await stt.transcribe(samples)
    assert text == "Привет, мир!"
    assert len(rec.calls) == 1

    await client_obj.aclose()


@pytest.mark.asyncio
async def test_transcribe_empty_returns_empty(settings):
    stt = STTClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"text": "ignored"}))))
    assert await stt.transcribe(np.array([], dtype=np.int16)) == ""


@pytest.mark.asyncio
async def test_transcribe_sends_wav(settings):
    rec = _Recorder({"text": "hi"})
    transport = httpx.MockTransport(rec.make_handler())
    client_obj = httpx.AsyncClient(base_url=settings.whisper_url, transport=transport)
    stt = STTClient(settings, client=client_obj)

    samples = np.arange(16000, dtype=np.int16)
    await stt.transcribe(samples)
    content = rec.calls[0]["content"]
    assert b"RIFF" in content
    assert b"WAVE" in content
    body_start = content.find(b"RIFF")
    wav = content[body_start:]
    with wave.open(__import__("io").BytesIO(wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000

    await client_obj.aclose()


@pytest.mark.asyncio
async def test_transcribe_http_error_raises(settings):
    transport = httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    client_obj = httpx.AsyncClient(base_url=settings.whisper_url, transport=transport)
    stt = STTClient(settings, client=client_obj)

    with pytest.raises(STTError):
        await stt.transcribe(np.ones(1000, dtype=np.int16))

    await client_obj.aclose()


def test_pcm_to_wav_static():
    wav = STTClient.pcm_to_wav([1, 2, 3], 16000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"


@pytest.mark.asyncio
async def test_transcribe_sends_auth_header(settings):
    stt = STTClient(settings)
    client = stt._get_client()
    assert client.headers.get("authorization") == f"Bearer {settings.whisper_api_key}"
    await stt.aclose()


@pytest.mark.asyncio
async def test_no_auth_header_when_key_empty(settings):
    settings.whisper_api_key = ""
    stt = STTClient(settings)
    client = stt._get_client()
    assert "authorization" not in client.headers
    await stt.aclose()
