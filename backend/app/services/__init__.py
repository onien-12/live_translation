"""Сервисы интеграции с внешними моделями (STT, TTS, LLM)."""
from .stt import STTClient
from .tts import TTSClient
from .translator import Translator, TranslationContext

__all__ = ["STTClient", "TTSClient", "Translator", "TranslationContext"]
