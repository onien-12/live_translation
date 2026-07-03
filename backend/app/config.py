from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_base_url: str = "http://llm-server:80/v1"
    llm_api_key: str = "sk-change-me"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 400
    llm_timeout: float = 15.0

    whisper_url: str = "http://whisper-live:8000"
    whisper_api_key: str = ""
    whisper_model: str = "base"
    whisper_language: str = "ru"
    whisper_timeout: float = 10.0

    kokoro_url: str = "http://kokoro:8880"
    kokoro_api_key: str = ""
    tts_voice: str = "ff_siwis"
    tts_speed: float = 1.0
    tts_format: str = "mp3"
    tts_timeout: float = 10.0

    backend_host: str = "0.0.0.0"
    backend_port: int = 8080
    log_level: str = "info"

    sample_rate: int = 16000
    max_chunk_seconds: float = 3.0
    min_chunk_seconds: float = 0.5
    silence_threshold: float = 0.02
    speech_threshold: float = 0.012
    min_speech_ratio: float = 0.15
    text_min_length: int = 2
    text_min_diversity: float = 0.15
    translation_context_size: int = 5

    @field_validator("tts_format")
    @classmethod
    def _validate_format(cls, v: str) -> str:
        v = v.lower()
        if v not in {"mp3", "wav", "flac", "opus", "pcm"}:
            raise ValueError(f"unsupported tts_format: {v}")
        return v

    @field_validator("sample_rate")
    @classmethod
    def _validate_sr(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("sample_rate must be positive")
        return v

@lru_cache
def get_settings() -> Settings:
    return Settings()
