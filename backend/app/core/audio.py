from __future__ import annotations

from collections import deque
from typing import Deque, Union

import numpy as np

AudioInput = Union[np.ndarray, bytes, bytearray, memoryview]

class AudioBuffer:
    def __init__(self, sample_rate: int = 16000):
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self._sample_rate = sample_rate
        self._samples: Deque[np.int16] = deque()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def append(self, samples: AudioInput) -> None:
        arr = np.frombuffer(samples, dtype=np.int16) if isinstance(
            samples, (bytes, bytearray, memoryview)
        ) else np.asarray(samples, dtype=np.int16)
        if arr.size:
            self._samples.extend(arr.tolist())

    def duration_seconds(self) -> float:
        return len(self._samples) / self._sample_rate

    def __len__(self) -> int:
        return len(self._samples)

    def is_empty(self) -> bool:
        return len(self._samples) == 0

    def flush(self) -> np.ndarray:
        if not self._samples:
            return np.empty(0, dtype=np.int16)
        arr = np.fromiter(self._samples, dtype=np.int16, count=len(self._samples))
        self._samples.clear()
        return arr

    def clear(self) -> None:
        self._samples.clear()

    # root mean square
    # i need this because we need to exclude the silence so whisper doesnt hallucinate
    @staticmethod
    def compute_rms(samples: np.ndarray) -> float:
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)) / 32768.0)

    # finds the maximum rms value in a sliding window
    @staticmethod
    def max_window_rms(samples: np.ndarray, window: int = 1600) -> float:
        if samples.size == 0: return 0.0

        n = samples.size
        if n <= window:
            return AudioBuffer.compute_rms(samples)

        n_windows = n // window
        trimmed = samples[: n_windows * window].astype(np.float32) / 32768.0
        reshaped = trimmed.reshape(n_windows, window)
        rms_per_window = np.sqrt(np.mean(reshaped ** 2, axis=1))
        return float(np.max(rms_per_window))

    # finds the ratio of windows that are above a certain rms threshold
    @staticmethod
    def speech_ratio(samples: np.ndarray, window: int = 1600,
                     threshold: float = 0.012) -> float:
        if samples.size == 0: return 0.0

        n = samples.size
        if n <= window:
            return 1.0 if AudioBuffer.compute_rms(samples) >= threshold else 0.0

        n_windows = n // window
        trimmed = samples[: n_windows * window].astype(np.float32) / 32768.0
        reshaped = trimmed.reshape(n_windows, window)
        rms_per_window = np.sqrt(np.mean(reshaped ** 2, axis=1))
        return float(np.mean(rms_per_window >= threshold))

    # just a simple threshold check for silence
    @staticmethod
    def is_silence(rms: float, threshold: float = 0.02) -> bool:
        return rms < threshold
