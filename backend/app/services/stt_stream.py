from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Awaitable, Callable, Optional

import numpy as np
import websockets

from ..config import Settings

log = logging.getLogger(__name__)

SegmentCallback = Callable[[str], Awaitable[None]]

_NORM_RE = re.compile(r"[^a-zа-яё0-9]+", re.IGNORECASE)


def _norm(text: str) -> str:
    return _NORM_RE.sub(" ", text.lower()).strip()


class STTStream:
    WINDOW_SEC = 1.6
    DRAIN_SEC = 0.4
    MAX_BUFFER_SEC = 4.0

    def __init__(self, settings: Settings):
        self._settings = settings
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._recv_task: Optional[asyncio.Task] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._window_task: Optional[asyncio.Task] = None
        self._on_partial: Optional[SegmentCallback] = None
        self._on_translate: Optional[SegmentCallback] = None
        self._language: str = "ru"

        self._current_text: str = ""
        self._last_emitted: str = ""
        self._pending_audio: list[bytes] = []
        self._reopening = False

        self._queue: "asyncio.Queue[str]" = asyncio.Queue()
        self._closing = False
        self._ws_connected = False

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and not self._closing

    async def connect(
        self,
        language: str,
        on_partial: Optional[SegmentCallback] = None,
        on_translate: Optional[SegmentCallback] = None,
    ) -> None:
        self._on_partial = on_partial
        self._on_translate = on_translate
        self._language = language
        self._closing = False
        self._current_text = ""
        self._last_emitted = ""
        self._pending_audio = []
        self._reopening = False
        self._queue = asyncio.Queue()
        log.info("STT stream connecting (lang=%s)", language)
        await self._open(language)
        self._window_task = asyncio.create_task(self._window_loop())
        self._worker_task = asyncio.create_task(self._translate_worker())
        log.info("STT stream connected, lang=%s", language)

    async def _open(self, language: str) -> None:
        url = f"ws://whisper-live:9090?token={self._settings.whisper_api_key}"
        ws = await websockets.connect(url, max_size=None, ping_timeout=120)
        config = {
            "uid": f"backend-{id(self)}-{id(ws)}",
            "language": language,
            "task": "transcribe",
            "model": self._settings.whisper_model,
            "use_vad": True,
        }
        await ws.send(json.dumps(config))
        self._ws = ws
        self._ws_connected = True
        self._recv_task = asyncio.create_task(self._receive(ws))
        if self._pending_audio:
            buf, self._pending_audio = self._pending_audio, []
            for data in buf:
                try:
                    await ws.send(data)
                except websockets.ConnectionClosed:
                    break

    async def send_audio(self, pcm_bytes: bytes) -> None:
        try:
            int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
            data = (int16.astype(np.float32) / 32768.0).tobytes()
        except Exception:  # noqa: BLE001
            return

        if self._reopening or not self._ws_connected or self._ws is None:
            self._buffer_audio(data)
            return
        try:
            await self._ws.send(data)
        except websockets.ConnectionClosed:
            self._buffer_audio(data)

    def _buffer_audio(self, data: bytes) -> None:
        max_chunks = int(self.MAX_BUFFER_SEC * 8) 
        self._pending_audio.append(data)
        if len(self._pending_audio) > max_chunks:
            self._pending_audio = self._pending_audio[-max_chunks:]

    async def _receive(self, ws: websockets.WebSocketClientProtocol) -> None:
        try:
            async for raw in ws:
                try:
                    data = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                segments = data.get("segments")
                if not segments:
                    continue
                text = " ".join(
                    (s.get("text") or "").strip() for s in segments
                ).strip()
                text = " ".join(text.split())
                self._current_text = text
                if self._on_partial is not None:
                    try:
                        await self._on_partial(text)
                    except Exception:  # noqa: BLE001
                        log.exception("on_partial error")
        except websockets.ConnectionClosed:
            pass
        except Exception:  # noqa: BLE001
            log.exception("STT receive error")

    async def _window_loop(self) -> None:
        try:
            while not self._closing:
                await asyncio.sleep(self.WINDOW_SEC)
                if self._closing:
                    return
                await self._flush_window()
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001
            log.exception("window loop error")

    async def _flush_window(self) -> None:
        await asyncio.sleep(self.DRAIN_SEC)
        if self._closing:
            return
        text = self._current_text.strip()
        if not text:
            return
        self._current_text = ""
        norm = _norm(text)
        duplicate = bool(norm) and norm == self._last_emitted
        if duplicate:
            log.info("skip duplicate window: %r", text)
        else:
            self._last_emitted = norm
            # Queue translation FIRST so the worker starts the LLM+TTS work
            # immediately; the whisper reconnect (~0.7s) then runs in parallel
            # instead of blocking the pipeline.
            self._queue.put_nowait(text)
        self._reopening = True  # buffer incoming audio until reopen completes
        await self._reopen()

    async def _reopen(self) -> None:
        self._reopening = True
        old_ws, old_task = self._ws, self._recv_task
        self._ws = None
        self._ws_connected = False

        if old_task is not None:
            old_task.cancel()
            try:
                await old_task
            except asyncio.CancelledError:
                pass
        if old_ws is not None:
            try:
                await old_ws.close()
            except Exception:  # noqa: BLE001
                pass

        try:
            await self._open(self._language)
        except Exception:  # noqa: BLE001
            log.exception("reopen failed")
        finally:
            self._reopening = False

    async def _translate_worker(self) -> None:
        while not self._closing:
            try:
                text = await self._queue.get()
            except asyncio.CancelledError:
                return
            if self._closing:
                return
            if self._on_translate is None:
                continue
            try:
                await self._on_translate(text)
            except Exception:  # noqa: BLE001
                log.exception("on_translate error")

    async def close(self) -> None:
        self._closing = True
        for task in (self._window_task, self._recv_task, self._worker_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._window_task = None
        self._recv_task = None
        self._worker_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
            self._ws = None
        self._ws_connected = False
        self._current_text = ""
        self._pending_audio = []
        log.info("STT stream closed")
