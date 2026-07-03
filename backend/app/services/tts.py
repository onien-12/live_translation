from __future__ import annotations
import httpx
from ..config import Settings

class TTSError(RuntimeError): 
    pass

class TTSClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._settings = settings
        self._client = client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {}
            if self._settings.kokoro_api_key:
                headers["Authorization"] = f"Bearer {self._settings.kokoro_api_key}"
            self._client = httpx.AsyncClient(
                base_url=self._settings.kokoro_url,
                timeout=httpx.Timeout(self._settings.tts_timeout),
                headers=headers,
            )
        return self._client

    @property
    def audio_format(self) -> str:
        return self._settings.tts_format

    # performs text to speech, returns audio bytes
    async def synthesize(self, text: str, voice: str | None = None) -> bytes:
        if not text.strip():
            return b""

        client = self._get_client()
        payload = {
            "model": "kokoro",
            "input": text,
            "voice": voice or self._settings.tts_voice,
            "response_format": self._settings.tts_format,
            "speed": self._settings.tts_speed,
        }
        try:
            response = await client.post("/v1/audio/speech", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise TTSError(f"kokoro req failed: {exc}") from exc

        return response.content
