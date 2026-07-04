"""Интеграционный тест WebSocket + FastAPI с моками сервисов."""
from __future__ import annotations

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.pipeline import TranslationPipeline
from app.config import Settings
from app.main import create_app


class _MockSTTStream:
    def __init__(self, settings):
        self._settings = settings
        self.is_connected = False
        self.sent_audio = []

    async def connect(self, language, on_partial=None, on_translate=None):
        self.is_connected = True
        self._on_partial = on_partial
        self._on_translate = on_translate

    async def send_audio(self, pcm_bytes):
        self.sent_audio.append(pcm_bytes)

    async def close(self):
        self.is_connected = False


def _make_pipeline(src_text: str, tgt_text: str, audio: bytes) -> TranslationPipeline:
    stt = MagicMock()
    stt.transcribe = AsyncMock(return_value=src_text)
    stt.aclose = AsyncMock()

    tts = MagicMock()
    tts.synthesize = AsyncMock(return_value=audio)
    tts.audio_format = "mp3"
    tts.aclose = AsyncMock()

    translator = MagicMock()
    translator.translate = AsyncMock(return_value=tgt_text)
    translator.reset_context = MagicMock()

    settings = Settings(
        sample_rate=16000,
        max_chunk_seconds=3.0,
        min_chunk_seconds=0.5,
        silence_threshold=0.02,
        speech_threshold=0.012,
        text_min_length=2,
        text_min_diversity=0.15,
        translation_context_size=3,
    )

    return TranslationPipeline(settings, stt, tts, translator)


def test_health():
    app = create_app()
    app.state.stt_stream_class = _MockSTTStream
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


def test_index_returns_html():
    app = create_app()
    app.state.stt_stream_class = _MockSTTStream
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Live Voice Translator" in r.text
        assert "root" in r.text


def test_websocket_config_and_audio():
    app = create_app()
    app.state.pipeline = _make_pipeline("Привет", "Bonjour", b"AUDIO")
    app.state.stt_stream_class = _MockSTTStream

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            msg = json.loads(ws.receive_text())
            assert msg == {"type": "status", "state": "connected"}

            ws.send_text(json.dumps({"type": "config", "src": "ru", "tgt": "fr"}))
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "status"
            assert msg["state"] == "listening"

            pcm = b"\x00\x01" * 100
            b64 = base64.b64encode(pcm).decode("ascii")
            ws.send_text(json.dumps({"type": "audio", "data": b64, "rms": 0.1}))
            ws.send_text(json.dumps({"type": "stop"}))
            msg = json.loads(ws.receive_text())
            assert msg["state"] == "stopped"


def test_websocket_audio_without_config():
    app = create_app()
    app.state.pipeline = _make_pipeline("Привет", "Bonjour", b"AUDIO")
    app.state.stt_stream_class = _MockSTTStream

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            ws.receive_text()  

            pcm = base64.b64encode(b"\x00" * 200).decode()
            ws.send_text(json.dumps({"type": "audio", "data": pcm}))
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "status"
            assert msg["state"] == "listening"

            ws.send_text(json.dumps({"type": "stop"}))


def test_websocket_invalid_json():
    app = create_app()
    app.state.pipeline = _make_pipeline("x", "y", b"")
    app.state.stt_stream_class = _MockSTTStream
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            ws.receive_text()
            ws.send_text("not-json")
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "status"
            assert msg["state"] == "error"
