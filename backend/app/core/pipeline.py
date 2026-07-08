from __future__ import annotations

import logging
import re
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


@dataclass(slots=True)
class PipelineChunk:
    """One clause of a streaming translation plus its synthesized audio."""
    text: str
    audio: bytes


# Strong clause boundaries: synth as soon as one arrives so audio starts early.
_BOUNDARY_RE = re.compile(r"[.!?…\n]+")
_MAX_CLAUSE_CHARS = 80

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

        # Kokoro only voices a fixed set of languages. No fallback to a
        # wrong-language voice (that produced Russian read with a French voice).
        voice = self._settings.tts_voice_map.get(tgt)
        if voice and tgt_text:
            try:
                audio = await self._tts.synthesize(tgt_text, voice=voice)
            except TTSError:
                audio = b""
        else:
            if not voice:
                log.info("no TTS voice for target %r, sending text only", tgt)
            audio = b""

        return PipelineResult(ru_text=text, fr_text=tgt_text, audio=audio)

    async def _synth(self, text: str, voice: str | None) -> bytes:
        if not (voice and text.strip()):
            return b""
        try:
            return await self._tts.synthesize(text, voice=voice)
        except TTSError:
            return b""

    def _cut_clause(self, buf: str) -> int | None:
        """Return the index to cut `buf` at a clause boundary, or None."""
        m = _BOUNDARY_RE.search(buf)
        if m:
            return m.end()
        if len(buf) >= _MAX_CLAUSE_CHARS:
            sp = buf.rfind(" ", 0, _MAX_CLAUSE_CHARS)
            if sp > 0:
                return sp + 1
        return None

    async def translate_and_synthesize_stream(
        self, text: str, src: str = "ru", tgt: str = "fr"
    ):
        """Stream translation; yield PipelineChunk per clause with audio as ready."""
        if not is_meaningful(
            text,
            min_length=self._settings.text_min_length,
            min_diversity=self._settings.text_min_diversity,
        ):
            log.info("STT text filtered as not meaningful: %r", text)
            return

        voice = self._settings.tts_voice_map.get(tgt)
        if voice is None:
            log.info("no TTS voice for target %r, streaming text only", tgt)

        buf = ""
        first = True
        try:
            async for delta in self._translator.stream_translate(text, src=src, tgt=tgt):
                buf += delta
                while (idx := self._cut_clause(buf)) is not None:
                    clause, buf = buf[:idx].strip(), buf[idx:].lstrip()
                    if first:
                        clause = self._translator._strip_label(clause)  # noqa: SLF001
                        first = False
                    if clause:
                        yield PipelineChunk(clause, await self._synth(clause, voice))
        except TranslationError:
            log.info("stream translate failed for %r", text)

        tail = buf.strip()
        if tail:
            if first:
                tail = self._translator._strip_label(tail)  # noqa: SLF001
            if tail:
                yield PipelineChunk(tail, await self._synth(tail, voice))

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
