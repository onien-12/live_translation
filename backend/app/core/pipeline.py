from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..config import Settings
from ..services.stt import STTClient, STTError
from ..services.tts import TTSClient, TTSError
from ..services.translator import TranslationError, Translator
from .audio import AudioBuffer
from .text_filter import is_meaningful

log = logging.getLogger(__name__)

@dataclass(slots=True)
class PipelineResult:
    ru_text: str
    fr_text: str
    audio: bytes

class TranslationPipeline:
    def __init__(
        self,
        settings: Settings,
        stt: STTClient,
        tts: TTSClient,
        translator: Translator,
    ):
        self._settings = settings
        self._stt = stt
        self._tts = tts
        self._translator = translator

    def reset_translation_context(self) -> None:
        self._translator.reset_context()

    def new_buffer(self) -> AudioBuffer:
        return AudioBuffer(sample_rate=self._settings.sample_rate)

    def should_transcribe(self, buffer: AudioBuffer, is_silence: bool) -> bool:
        if buffer.is_empty():
            return False
        duration = buffer.duration_seconds()
        if duration >= self._settings.max_chunk_seconds:
            return True
        if is_silence and duration >= self._settings.min_chunk_seconds:
            return True
        return False

    # takes russian pcm audio and returns russian text, french text, and french audio
    async def process(self, samples: np.ndarray) -> PipelineResult | None:
        # two checks for vad: one for max rms and one for speech ratio
        rms = AudioBuffer.max_window_rms(samples)
        if rms < self._settings.speech_threshold:
            log.debug("VAD: buffer is silence (max_rms=%.4f < %.4f), skipping STT",
                      rms, self._settings.speech_threshold)
            return None
        ratio = AudioBuffer.speech_ratio(
            samples, threshold=self._settings.speech_threshold
        )
        if ratio < self._settings.min_speech_ratio:
            log.debug("VAD: transient noise, not speech (ratio=%.3f < %.3f), skipping STT",
                      ratio, self._settings.min_speech_ratio)
            return None
        log.debug("VAD: buffer has speech (max_rms=%.4f, ratio=%.3f), sending to STT",
                  rms, ratio)

        # then we send pcm to whisper and get russian text
        ru_text = await self._stt.transcribe(samples)
        if not ru_text:
            return None

        # check if its a hallucination
        if not is_meaningful(
            ru_text,
            min_length=self._settings.text_min_length,
            min_diversity=self._settings.text_min_diversity,
        ):
            log.info("STT output filtered as not meaningful: %r", ru_text)
            return None

        # then translate the meaningful russian text
        try:
            fr_text = await self._translator.translate(ru_text, src="ru", tgt="fr")
        except TranslationError:
            fr_text = ""

        # and do tts
        try:
            audio = await self._tts.synthesize(fr_text)
        except TTSError:
            audio = b""

        return PipelineResult(ru_text=ru_text, fr_text=fr_text, audio=audio)

    async def translate_and_synthesize(
        self, text: str, src: str = "ru", tgt: str = "fr"
    ) -> PipelineResult | None:
        if not is_meaningful(
            text,
            min_length=self._settings.text_min_length,
            min_diversity=self._settings.text_min_diversity,
        ):
            log.info("STT text filtered as not meaningful: %r", text)
            return None

        try:
            tgt_text = await self._translator.translate(text, src=src, tgt=tgt)
        except TranslationError:
            tgt_text = ""

        voice = self._settings.tts_voice_map.get(tgt, self._settings.tts_voice)
        try:
            audio = await self._tts.synthesize(tgt_text, voice=voice)
        except TTSError:
            audio = b""

        return PipelineResult(ru_text=text, fr_text=tgt_text, audio=audio)

    async def translate_only(
        self, text: str, src: str = "ru", tgt: str = "fr"
    ) -> PipelineResult | None:
        if not is_meaningful(
            text,
            min_length=self._settings.text_min_length,
            min_diversity=self._settings.text_min_diversity,
        ):
            return None

        try:
            tgt_text = await self._translator.translate(text, src=src, tgt=tgt)
        except TranslationError:
            tgt_text = ""

        return PipelineResult(ru_text=text, fr_text=tgt_text, audio=b"")

    async def aclose(self) -> None:
        await self._stt.aclose()
        await self._tts.aclose()
