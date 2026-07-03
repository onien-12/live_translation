from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

@pytest.fixture
def settings():
    from app.config import Settings

    return Settings(
        llm_base_url="http://llm.local/v1",
        llm_api_key="test-key",
        llm_model="test-model",
        whisper_url="http://whisper.local:8000",
        whisper_api_key="whisperlive-test",
        kokoro_url="http://kokoro.local:8880",
        kokoro_api_key="kokoro-test",
        sample_rate=16000,
        max_chunk_seconds=3.0,
        min_chunk_seconds=0.5,
        silence_threshold=0.02,
        speech_threshold=0.012,
        min_speech_ratio=0.15,
        text_min_length=2,
        text_min_diversity=0.15,
        translation_context_size=3,
    )
