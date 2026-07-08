"""
  C → S:
    {"type": "audio", "data": "<base64 PCM Int16>", "rms": 0.123}
    {"type": "config", "src": "ru", "tgt": "fr"}
    {"type": "stop"}
  S → C:
    {"type": "status", "state": "connected|listening|transcribing|error", "message": "..."}
    {"type": "text", "src": "...", "tgt": "..."}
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

from ..core.pipeline import TranslationPipeline
from ..core.text_filter import is_meaningful
from ..services.stt_stream import STTStream

log = logging.getLogger(__name__)


class _ProtocolError(ValueError):
    pass


def _decode_audio_data(data: Any) -> bytes:
    """Декодировать base64 → raw PCM bytes."""
    if not isinstance(data, str):
        raise _ProtocolError("'data' must be a base64 string")
    try:
        return base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise _ProtocolError(f"invalid base64: {exc}") from exc


async def websocket_endpoint(websocket: WebSocket, pipeline: TranslationPipeline) -> None:
    await websocket.accept()

    pipeline.reset_translation_context()

    state = {"src": "ru", "tgt": "fr"}
    stt_stream_cls = getattr(websocket.app.state, "stt_stream_class", STTStream)
    stt = stt_stream_cls(pipeline._settings)  # noqa: SLF001

    async def on_partial(text: str) -> None:
        await _send(websocket, {"type": "partial", "src": text})

    async def on_translate(text: str) -> None:
        first = True
        try:
            async for chunk in pipeline.translate_and_synthesize_stream(
                text, src=state["src"], tgt=state["tgt"]
            ):
                payload = {
                    "type": "result",
                    # send the source line once, on the first clause
                    "src": text if first else "",
                    "tgt": chunk.text,
                }
                first = False
                if chunk.audio:
                    payload["audio"] = base64.b64encode(chunk.audio).decode("ascii")
                    payload["format"] = pipeline._tts.audio_format  # noqa: SLF001
                await _send(websocket, payload)
        except Exception:  # noqa: BLE001
            log.exception("translate_and_synthesize_stream error")

    try:
        await _send(websocket, {"type": "status", "state": "connected"})

        config_received = False
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                await _send(websocket, {
                    "type": "status", "state": "error",
                    "message": f"bad json: {exc}",
                })
                continue

            mtype = msg.get("type")

            if mtype == "config":
                state["src"] = msg.get("src", "ru")
                state["tgt"] = msg.get("tgt", "fr")
                log.info("config: %s → %s", state["src"], state["tgt"])

                if stt.is_connected:
                    await stt.close()
                await stt.connect(state["src"], on_partial, on_translate)
                await _send(websocket, {"type": "status", "state": "listening"})
                config_received = True
                continue

            if mtype == "stop":
                await _send(websocket, {"type": "status", "state": "stopped"})
                break

            if mtype != "audio":
                await _send(websocket, {
                    "type": "status", "state": "error",
                    "message": f"unknown type: {mtype}",
                })
                continue

            if not config_received:
                await stt.connect(state["src"], on_partial, on_translate)
                await _send(websocket, {"type": "status", "state": "listening"})
                config_received = True

            try:
                pcm_bytes = _decode_audio_data(msg.get("data"))
            except _ProtocolError as exc:
                await _send(websocket, {
                    "type": "status", "state": "error",
                    "message": str(exc),
                })
                continue

            rms = msg.get("rms", 0)
            if isinstance(rms, (int, float)) and rms < 0.004:
                continue

            await stt.send_audio(pcm_bytes)

    except WebSocketDisconnect:
        log.info("client disconnected")
    except Exception:  # noqa: BLE001
        log.exception("websocket error")
        try:
            await _send(websocket, {
                "type": "status", "state": "error", "message": "internal error",
            })
        except Exception:  # noqa: BLE001
            pass
    finally:
        await stt.close()


async def _send(websocket: WebSocket, payload: dict) -> None:
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))
