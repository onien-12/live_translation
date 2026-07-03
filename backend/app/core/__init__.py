"""Ядро: аудио-инструменты и пайплайн перевода."""
from .audio import AudioBuffer
from .pipeline import TranslationPipeline
from .text_filter import is_meaningful

__all__ = ["AudioBuffer", "TranslationPipeline", "is_meaningful"]
