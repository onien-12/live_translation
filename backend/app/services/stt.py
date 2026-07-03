from __future__ import annotations

import io
import wave
from typing import Sequence

import httpx
import numpy as np

from ..config import Settings

class STTError(RuntimeError):
    pass

class STTClient:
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
            if self._settings.whisper_api_key:
                headers["Authorization"] = f"Bearer {self._settings.whisper_api_key}"
            self._client = httpx.AsyncClient(
                base_url=self._settings.whisper_url,
                timeout=httpx.Timeout(self._settings.whisper_timeout),
                headers=headers,
            )
        return self._client

    # pcm to wav (whisper needs wav, not just pcm)
    @staticmethod
    def pcm_to_wav(samples: np.ndarray | Sequence[int], sample_rate: int) -> bytes:
        pcm = np.asarray(samples, dtype=np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2) 
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()

    # pcm to text (using whisper)
    async def transcribe(self, samples: np.ndarray | Sequence[int]) -> str:
        pcm = np.asarray(samples, dtype=np.int16)
        if pcm.size == 0:
            return ""

        wav_bytes = self.pcm_to_wav(pcm, self._settings.sample_rate)
        client = self._get_client()
        try:
            response = await client.post(
                "/v1/audio/transcriptions",
                files={
                    "file": ("chunk.wav", wav_bytes, "audio/wav"),
                    "model": (None, self._settings.whisper_model),
                    "language": (None, self._settings.whisper_language),
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise STTError(f"whisper request error: {exc}") from exc

        data = response.json()
        text = data.get("text", "")
        return text.strip()
