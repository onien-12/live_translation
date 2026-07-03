from __future__ import annotations

import httpx
import pytest

from app.services.tts import TTSClient, TTSError


@pytest.mark.asyncio
async def test_synthesize_returns_bytes(settings):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"AUDIO_BYTES")
    client_obj = httpx.AsyncClient(
        base_url=settings.kokoro_url, transport=httpx.MockTransport(handler)
    )
    tts = TTSClient(settings, client=client_obj)
    out = await tts.synthesize("Bonjour")
    assert out == b"AUDIO_BYTES"
    await client_obj.aclose()


@pytest.mark.asyncio
async def test_synthesize_empty_returns_empty(settings):
    tts = TTSClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, content=b"X"))))
    assert await tts.synthesize("   ") == b""


@pytest.mark.asyncio
async def test_synthesize_sends_payload(settings):
    captured = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = __import__("json").loads(request.content)
        return httpx.Response(200, content=b"OK")
    client_obj = httpx.AsyncClient(base_url=settings.kokoro_url, transport=httpx.MockTransport(handler))
    tts = TTSClient(settings, client=client_obj)
    await tts.synthesize("Bonjour", voice="fr_FR-pierre")
    assert captured["json"] == {
        "model": "kokoro",
        "input": "Bonjour",
        "voice": "fr_FR-pierre",
        "response_format": settings.tts_format,
        "speed": settings.tts_speed,
    }
    await client_obj.aclose()


def test_auth_header_set(settings):
    tts = TTSClient(settings)
    client = tts._get_client()
    assert client.headers.get("authorization") == f"Bearer {settings.kokoro_api_key}"


@pytest.mark.asyncio
async def test_synthesize_http_error(settings):
    client_obj = httpx.AsyncClient(
        base_url=settings.kokoro_url,
        transport=httpx.MockTransport(lambda r: httpx.Response(503, text="nope")),
    )
    tts = TTSClient(settings, client=client_obj)
    with pytest.raises(TTSError):
        await tts.synthesize("Bonjour")
    await client_obj.aclose()


def test_audio_format_property(settings):
    tts = TTSClient(settings)
    assert tts.audio_format == settings.tts_format
