from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.pipeline import TranslationPipeline
from app.config import Settings
from app.main import create_app


def _make_pipeline(ru: str, fr: str, audio: bytes) -> TranslationPipeline:
    stt = MagicMock()
    stt.transcribe = AsyncMock(return_value=ru)
    stt.aclose = AsyncMock()

    tts = MagicMock()
    tts.synthesize = AsyncMock(return_value=audio)
    tts.audio_format = "mp3"
    tts.aclose = AsyncMock()

    translator = MagicMock()
    translator.translate = AsyncMock(return_value=fr)
    translator.reset_context = MagicMock()

    settings = Settings(
        sample_rate=16000,
        max_chunk_seconds=3.0,
        min_chunk_seconds=0.0,  
        silence_threshold=0.02,
    )

    return TranslationPipeline(settings, stt, tts, translator)


def test_health():
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


def test_index_returns_html():
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Live Voice Translator" in r.text
        assert "root" in r.text  # React mount point


def test_websocket_full_flow():
    app = create_app()

    with TestClient(app) as client:
        app.state.pipeline = _make_pipeline("Привет", "Bonjour", b"AUDIOBYTES")
        with client.websocket_connect("/ws") as ws:
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "status"
            assert msg["state"] == "connected"

            samples = (np.ones(8000, dtype=np.int16) * 10000)
            b64 = base64.b64encode(samples.tobytes()).decode("ascii")
            ws.send_text(json.dumps({"type": "audio", "data": b64, "rms": 0.0}))

            received = []
            for _ in range(4):
                received.append(json.loads(ws.receive_text()))

            types = [m["type"] for m in received]
            assert "text" in types
            text_msg = next(m for m in received if m["type"] == "text")
            assert text_msg["ru"] == "Привет"
            assert text_msg["fr"] == "Bonjour"

            audio_msg = next(m for m in received if m["type"] == "audio")
            assert audio_msg["data"] == base64.b64encode(b"AUDIOBYTES").decode("ascii")
            assert audio_msg["format"] == "mp3"

            ws.send_text(json.dumps({"type": "stop"}))


def test_websocket_invalid_json():
    app = create_app()
    with TestClient(app) as client:
        app.state.pipeline = _make_pipeline("x", "y", b"")
        with client.websocket_connect("/ws") as ws:
            ws.receive_text()  
            ws.send_text("not-json")
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "status"
            assert msg["state"] == "error"


def test_websocket_invalid_base64():
    app = create_app()
    with TestClient(app) as client:
        app.state.pipeline = _make_pipeline("x", "y", b"")
        with client.websocket_connect("/ws") as ws:
            ws.receive_text() 
            ws.send_text(json.dumps({"type": "audio", "data": "!!!not-base64!!!", "rms": 0.0}))
            msg = json.loads(ws.receive_text())
            assert msg["state"] == "error"
            assert "base64" in msg["message"]
