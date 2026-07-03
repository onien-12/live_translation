from __future__ import annotations

import numpy as np
import pytest

from app.core.audio import AudioBuffer


def test_empty_buffer():
    b = AudioBuffer(16000)
    assert b.is_empty()
    assert b.duration_seconds() == 0.0
    assert b.flush().size == 0


def test_append_and_flush():
    b = AudioBuffer(16000)
    samples = np.array([1, 2, 3, -1], dtype=np.int16)
    b.append(samples)
    assert len(b) == 4
    assert b.duration_seconds() == pytest.approx(4 / 16000)
    out = b.flush()
    np.testing.assert_array_equal(out, samples)
    assert b.is_empty()


def test_append_bytes():
    b = AudioBuffer(16000)
    samples = np.array([1, -2, 3], dtype=np.int16)
    b.append(samples.tobytes())
    out = b.flush()
    np.testing.assert_array_equal(out, samples)


def test_invalid_sample_rate():
    with pytest.raises(ValueError):
        AudioBuffer(0)


def test_rms_silence():
    samples = np.zeros(1000, dtype=np.int16)
    assert AudioBuffer.compute_rms(samples) == 0.0
    assert AudioBuffer.is_silence(AudioBuffer.compute_rms(samples), 0.02)


def test_rms_signal():
    samples = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 30000).astype(np.int16)
    rms = AudioBuffer.compute_rms(samples)
    assert 0.0 < rms < 1.0
    assert not AudioBuffer.is_silence(rms, 0.02)


def test_max_window_rms_detects_speech_in_mixed_buffer():
    sr = 16000
    silence = np.zeros(sr // 4, dtype=np.int16) 
    speech = (np.sin(np.linspace(0, 440 * 2 * np.pi, sr // 2)) * 20000).astype(np.int16)
    buf = np.concatenate([silence, speech, silence])
    avg_rms = AudioBuffer.compute_rms(buf)
    max_rms = AudioBuffer.max_window_rms(buf, window=1600)
    assert max_rms > avg_rms  
    assert max_rms > 0.01   


def test_max_window_rms_pure_silence():
    silence = np.zeros(16000, dtype=np.int16)
    assert AudioBuffer.max_window_rms(silence) == 0.0


def test_max_window_rms_short_buffer():
    samples = np.array([100, -100, 100], dtype=np.int16)
    rms1 = AudioBuffer.max_window_rms(samples, window=1600)
    rms2 = AudioBuffer.compute_rms(samples)
    assert rms1 == pytest.approx(rms2)


def test_speech_ratio_pure_silence():
    silence = np.zeros(16000, dtype=np.int16)
    assert AudioBuffer.speech_ratio(silence) == 0.0


def test_speech_ratio_sustained_speech():
    sr = 16000
    speech = (np.sin(np.linspace(0, 440 * 2 * np.pi, sr)) * 20000).astype(np.int16)
    ratio = AudioBuffer.speech_ratio(speech, threshold=0.012)
    assert ratio >= 0.9


def test_speech_ratio_transient_keyboard_filtered():
    sr = 16000
    samples = np.zeros(sr * 2, dtype=np.int16)
    samples[8000:8800] = 25000
    ratio = AudioBuffer.speech_ratio(samples, threshold=0.012)
    assert ratio < 0.1  


def test_speech_ratio_short_buffer_above_threshold():
    samples = (np.ones(800, dtype=np.int16) * 20000)
    assert AudioBuffer.speech_ratio(samples, threshold=0.012) == 1.0


def test_speech_ratio_short_buffer_below_threshold():
    samples = (np.ones(800, dtype=np.int16) * 100)
    assert AudioBuffer.speech_ratio(samples, threshold=0.012) == 0.0


def test_clear():
    b = AudioBuffer(16000)
    b.append(np.ones(10, dtype=np.int16))
    b.clear()
    assert b.is_empty()


def test_flush_returns_empty_array_when_empty():
    b = AudioBuffer(16000)
    out = b.flush()
    assert out.dtype == np.int16
    assert out.size == 0
