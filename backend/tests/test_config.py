from __future__ import annotations

import pytest

from app.config import Settings


def test_defaults():
    s = Settings()
    assert s.sample_rate == 16000
    assert s.whisper_model == "base"
    assert s.whisper_language == "ru"
    assert s.tts_format == "mp3"


def test_env_override(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "small")
    monkeypatch.setenv("TTS_FORMAT", "wav")
    monkeypatch.setenv("SAMPLE_RATE", "8000")
    s = Settings()
    assert s.whisper_model == "small"
    assert s.tts_format == "wav"
    assert s.sample_rate == 8000


def test_invalid_format():
    with pytest.raises(ValueError):
        Settings(tts_format="ogg")


def test_invalid_sample_rate():
    with pytest.raises(ValueError):
        Settings(sample_rate=0)
