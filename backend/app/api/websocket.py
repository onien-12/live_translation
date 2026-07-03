"""
  C → S:
    {"type": "audio", "data": "<base64 PCM Int16>", "rms": 0.123}
    {"type": "stop"}
  S→ C:
    {"type": "status", "state": "connected|listening|transcribing|error", "message": "..."}
    {"type": "text", "ru": "...", "fr": "..."}
    {"type": "audio", "data": "<base64 аудио>", "format": "mp3"}
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from ..core.audio import AudioBuffer
from ..core.pipeline import TranslationPipeline

log = logging.getLogger(__name__)


class _ProtocolError(ValueError):
    pass

def _decode_audio_data(data: Any) -> np.ndarray:
    if not isinstance(data, str):
        raise _ProtocolError("'data' must be a base64 string")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise _ProtocolError(f"invalid base64: {exc}") from exc
    return np.frombuffer(raw, dtype=np.int16)


async def websocket_endpoint(websocket: WebSocket, pipeline: TranslationPipeline) -> None:
    await websocket.accept()
    await _send(websocket, {"type": "status", "state": "connected"})

    settings = pipeline._settings  # noqa: SLF001
    buffer: AudioBuffer = pipeline.new_buffer()

    state = {"task": None, "last_silence": True}

    async def _run_and_send(samples: np.ndarray) -> None:
        await _send(websocket, {"type": "status", "state": "transcribing"})
        try:
            result = await pipeline.process(samples)
        except Exception:  # noqa: BLE001
            log.exception("pipeline error")
            return
        if result is None:
            return
        await _send(
            websocket,
            {"type": "text", "ru": result.ru_text, "fr": result.fr_text},
        )
        if result.audio:
            audio_b64 = base64.b64encode(result.audio).decode("ascii")
            await _send(
                websocket,
                {
                    "type": "audio",
                    "data": audio_b64,
                    "format": pipeline._tts.audio_format,  # noqa: SLF001
                },
            )

    async def _after_done() -> None:
        state["task"] = None
        if pipeline.should_transcribe(buffer, state["last_silence"]):
            chunk = buffer.flush()
            state["task"] = asyncio.create_task(_run_and_send(chunk))
            state["task"].add_done_callback(lambda _: asyncio.ensure_future(_after_done()))
        else:
            await _send(websocket, {"type": "status", "state": "listening"})

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                await _send(
                    websocket,
                    {"type": "status", "state": "error", "message": f"bad json: {exc}"},
                )
                continue

            mtype = msg.get("type")
            if mtype == "stop":
                await _send(websocket, {"type": "status", "state": "stopped"})
                break
            if mtype != "audio":
                await _send(
                    websocket,
                    {"type": "status", "state": "error", "message": f"unknown type: {mtype}"},
                )
                continue

            try:
                samples = _decode_audio_data(msg.get("data"))
            except _ProtocolError as exc:
                await _send(
                    websocket,
                    {"type": "status", "state": "error", "message": str(exc)},
                )
                continue

            buffer.append(samples)
            rms = float(msg.get("rms", 0.0))
            is_silence = AudioBuffer.is_silence(rms, settings.silence_threshold)
            state["last_silence"] = is_silence

            if state["task"] is not None and not state["task"].done():
                if buffer.duration_seconds() > settings.max_chunk_seconds * 3:
                    log.warning("buffer overflow (%.1fs) while processing, flushing",
                                buffer.duration_seconds())
                    overflow = buffer.flush()
                    state["task"] = asyncio.create_task(_run_and_send(overflow))
                    state["task"].add_done_callback(
                        lambda _: asyncio.ensure_future(_after_done())
                    )
                continue

            if not pipeline.should_transcribe(buffer, is_silence):
                continue

            chunk = buffer.flush()
            state["task"] = asyncio.create_task(_run_and_send(chunk))
            state["task"].add_done_callback(lambda _: asyncio.ensure_future(_after_done()))

    except WebSocketDisconnect:
        log.info("client disconnected")
    except Exception:  # noqa: BLE001
        log.exception("websocket error")
        try:
            await _send(
                websocket,
                {"type": "status", "state": "error", "message": "internal error"},
            )
        except Exception:  # noqa: BLE001
            pass
    finally:
        if state["task"] is not None and not state["task"].done():
            state["task"].cancel()
        buffer.clear()


async def _send(websocket: WebSocket, payload: dict) -> None:
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))
