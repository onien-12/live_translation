from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from app.core.pipeline import PipelineChunk, PipelineResult, TranslationPipeline


def _make_stream_translator(deltas):
    tr = MagicMock()
    tr.reset_context = MagicMock()

    async def _gen(text, src="ru", tgt="fr"):
        for d in deltas:
            yield d

    tr.stream_translate = _gen
    tr._strip_label = lambda t: t
    return tr


async def _collect(agen):
    return [c async for c in agen]


def _make_stt(text: str):
    stt = MagicMock()
    stt.transcribe = AsyncMock(return_value=text)
    stt.aclose = AsyncMock()
    return stt


def _make_tts(audio: bytes):
    tts = MagicMock()
    tts.synthesize = AsyncMock(return_value=audio)
    tts.audio_format = "mp3"
    tts.aclose = AsyncMock()
    return tts


def _make_translator(text: str):
    tr = MagicMock()
    tr.translate = AsyncMock(return_value=text)
    tr.reset_context = MagicMock()
    return tr


@pytest.mark.asyncio
async def test_process_full_pipeline(settings):
    stt = _make_stt("Привет")
    tts = _make_tts(b"AUDIO")
    translator = _make_translator("Bonjour")
    p = TranslationPipeline(settings, stt, tts, translator)

    samples = (np.ones(16000, dtype=np.int16) * 10000)
    result = await p.process(samples)
    assert isinstance(result, PipelineResult)
    assert result.ru_text == "Привет"
    assert result.fr_text == "Bonjour"
    assert result.audio == b"AUDIO"

    stt.transcribe.assert_awaited_once()
    translator.translate.assert_awaited_once_with("Привет", src="ru", tgt="fr")
    tts.synthesize.assert_awaited_once_with("Bonjour")


@pytest.mark.asyncio
async def test_process_empty_stt_returns_none(settings):
    stt = _make_stt("")
    tts = _make_tts(b"X")
    translator = _make_translator("X")
    p = TranslationPipeline(settings, stt, tts, translator)

    samples = (np.ones(16000, dtype=np.int16) * 10000)  
    result = await p.process(samples)
    assert result is None
    translator.translate.assert_not_awaited()
    tts.synthesize.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_silence_skipped_no_stt_call(settings):
    stt = _make_stt("галлюцинация")
    tts = _make_tts(b"X")
    translator = _make_translator("X")
    p = TranslationPipeline(settings, stt, tts, translator)

    silence = (np.ones(16000, dtype=np.int16) * 100)
    result = await p.process(silence)
    assert result is None
    stt.transcribe.assert_not_awaited()
    translator.translate.assert_not_awaited()
    tts.synthesize.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_mixed_buffer_with_speech_calls_stt(settings):
    stt = _make_stt("привет")
    p = TranslationPipeline(settings, stt, _make_tts(b""), _make_translator(""))
    sr = 16000
    silence = np.zeros(sr // 4, dtype=np.int16)
    speech = (np.sin(np.linspace(0, 440 * 2 * np.pi, sr // 2)) * 20000).astype(np.int16)
    buf = np.concatenate([silence, speech, silence])
    result = await p.process(buf)
    stt.transcribe.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_transient_keyboard_skipped(settings):
    stt = _make_stt("галлюцинация")
    p = TranslationPipeline(settings, stt, _make_tts(b""), _make_translator(""))
    sr = 16000
    samples = np.zeros(sr * 2, dtype=np.int16) 
    samples[8000:8800] = 25000  
    result = await p.process(samples)
    assert result is None
    stt.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_meaningless_text_filtered(settings):
    stt = _make_stt("Аааааааааааааааааааааааааа")
    tts = _make_tts(b"X")
    translator = _make_translator("Aaaaaaaaaa")
    p = TranslationPipeline(settings, stt, tts, translator)
    samples = (np.ones(16000, dtype=np.int16) * 10000) 
    result = await p.process(samples)
    assert result is None
    translator.translate.assert_not_awaited()
    tts.synthesize.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_hallucination_filtered(settings):
    stt = _make_stt("Спасибо за просмотр")
    p = TranslationPipeline(settings, stt, _make_tts(b""), _make_translator(""))
    samples = (np.ones(16000, dtype=np.int16) * 10000)
    result = await p.process(samples)
    assert result is None


@pytest.mark.asyncio
async def test_process_meaningful_text_passes(settings):
    stt = _make_stt("Привет, как дела?")
    tts = _make_tts(b"AUDIO")
    translator = _make_translator("Bonjour, comment ça va ?")
    p = TranslationPipeline(settings, stt, tts, translator)
    samples = (np.ones(16000, dtype=np.int16) * 10000)
    result = await p.process(samples)
    assert result is not None
    assert result.ru_text == "Привет, как дела?"
    assert result.fr_text == "Bonjour, comment ça va ?"


@pytest.mark.asyncio
async def test_process_low_rms_skipped(settings):
    stt = _make_stt("nope")
    p = TranslationPipeline(settings, stt, _make_tts(b""), _make_translator(""))
    amp = int(0.005 * 32768)
    samples = (np.ones(16000, dtype=np.int16) * amp)
    result = await p.process(samples)
    assert result is None
    stt.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_above_speech_threshold_calls_stt(settings):
    stt = _make_stt("привет")
    p = TranslationPipeline(settings, stt, _make_tts(b""), _make_translator(""))
    amp = int(0.02 * 32768)
    samples = (np.ones(16000, dtype=np.int16) * amp)
    await p.process(samples)
    stt.transcribe.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_translation_error_continues(settings):
    stt = _make_stt("Привет")
    translator = MagicMock()
    from app.services.translator import TranslationError
    translator.translate = AsyncMock(side_effect=TranslationError("boom"))
    translator.reset_context = MagicMock()
    tts = _make_tts(b"AUDIO")
    p = TranslationPipeline(settings, stt, tts, translator)

    samples = (np.ones(16000, dtype=np.int16) * 10000)
    result = await p.process(samples)
    assert result is not None
    assert result.fr_text == ""
    assert result.audio == b"AUDIO"


@pytest.mark.asyncio
async def test_process_tts_error_continues(settings):
    stt = _make_stt("Привет")
    translator = _make_translator("Bonjour")
    from app.services.tts import TTSError
    tts = MagicMock()
    tts.synthesize = AsyncMock(side_effect=TTSError("boom"))
    tts.audio_format = "mp3"
    tts.aclose = AsyncMock()
    p = TranslationPipeline(settings, stt, tts, translator)

    samples = (np.ones(16000, dtype=np.int16) * 10000)
    result = await p.process(samples)
    assert result.fr_text == "Bonjour"
    assert result.audio == b""


def test_should_transcribe_empty(settings):
    from app.core.audio import AudioBuffer
    p = TranslationPipeline(settings, _make_stt(""), _make_tts(b""), _make_translator(""))
    buf = p.new_buffer()
    assert not p.should_transcribe(buf, is_silence=True)


def test_should_transcribe_max_chunk(settings):
    from app.core.audio import AudioBuffer
    p = TranslationPipeline(settings, _make_stt(""), _make_tts(b""), _make_translator(""))
    buf = AudioBuffer(16000)
    buf.append(np.ones(48000, dtype=np.int16))
    assert p.should_transcribe(buf, is_silence=False)


def test_should_transcribe_silence_with_min(settings):
    from app.core.audio import AudioBuffer
    p = TranslationPipeline(settings, _make_stt(""), _make_tts(b""), _make_translator(""))
    buf = AudioBuffer(16000)
    buf.append(np.ones(8000, dtype=np.int16))
    assert p.should_transcribe(buf, is_silence=True)
    assert not p.should_transcribe(buf, is_silence=False)


def test_should_not_transcribe_silence_below_min(settings):
    from app.core.audio import AudioBuffer
    p = TranslationPipeline(settings, _make_stt(""), _make_tts(b""), _make_translator(""))
    buf = AudioBuffer(16000)
    buf.append(np.ones(4000, dtype=np.int16)) 
    assert not p.should_transcribe(buf, is_silence=True)


@pytest.mark.asyncio
async def test_synth_uses_target_voice(settings):
    tts = _make_tts(b"AUDIO")
    translator = _make_translator("Hola")
    p = TranslationPipeline(settings, _make_stt(""), tts, translator)
    result = await p.translate_and_synthesize("Привет", src="ru", tgt="es")
    assert result.fr_text == "Hola"
    assert result.audio == b"AUDIO"
    tts.synthesize.assert_awaited_once_with("Hola", voice=settings.tts_voice_map["es"])


@pytest.mark.asyncio
async def test_synth_skips_when_no_voice_for_target(settings):
    tts = _make_tts(b"AUDIO")
    translator = _make_translator("Привет обратно")
    p = TranslationPipeline(settings, _make_stt(""), tts, translator)
    # target "ru" has no Kokoro voice -> no wrong-language fallback, no audio
    result = await p.translate_and_synthesize("Bonjour", src="fr", tgt="ru")
    assert result.fr_text == "Привет обратно"
    assert result.audio == b""
    tts.synthesize.assert_not_awaited()


@pytest.mark.asyncio
async def test_stream_splits_clauses_and_synths_each(settings):
    tts = _make_tts(b"AUDIO")
    tr = _make_stream_translator(["Bonjour.", " Comment ", "ça va?"])
    p = TranslationPipeline(settings, _make_stt(""), tts, tr)
    chunks = await _collect(
        p.translate_and_synthesize_stream("Привет как дела", src="ru", tgt="fr")
    )
    assert [c.text for c in chunks] == ["Bonjour.", "Comment ça va?"]
    assert all(c.audio == b"AUDIO" for c in chunks)
    assert tts.synthesize.await_count == 2
    tts.synthesize.assert_awaited_with("Comment ça va?", voice=settings.tts_voice_map["fr"])


@pytest.mark.asyncio
async def test_stream_no_voice_yields_text_without_audio(settings):
    tts = _make_tts(b"AUDIO")
    tr = _make_stream_translator(["Привет обратно."])
    p = TranslationPipeline(settings, _make_stt(""), tts, tr)
    chunks = await _collect(
        p.translate_and_synthesize_stream("Bonjour", src="fr", tgt="ru")
    )
    assert [c.text for c in chunks] == ["Привет обратно."]
    assert chunks[0].audio == b""
    tts.synthesize.assert_not_awaited()


@pytest.mark.asyncio
async def test_stream_flushes_tail_without_punctuation(settings):
    tts = _make_tts(b"AUDIO")
    tr = _make_stream_translator(["Bon", "jour"])
    p = TranslationPipeline(settings, _make_stt(""), tts, tr)
    chunks = await _collect(
        p.translate_and_synthesize_stream("Привет", src="ru", tgt="fr")
    )
    assert [c.text for c in chunks] == ["Bonjour"]


@pytest.mark.asyncio
async def test_stream_filters_meaningless(settings):
    tts = _make_tts(b"AUDIO")
    tr = _make_stream_translator(["x"])
    p = TranslationPipeline(settings, _make_stt(""), tts, tr)
    chunks = await _collect(
        p.translate_and_synthesize_stream("Ааааааа", src="ru", tgt="fr")
    )
    assert chunks == []


@pytest.mark.asyncio
async def test_aclose(settings):
    stt = _make_stt("")
    tts = _make_tts(b"")
    p = TranslationPipeline(settings, stt, tts, _make_translator(""))
    await p.aclose()
    stt.aclose.assert_awaited_once()
    tts.aclose.assert_awaited_once()
