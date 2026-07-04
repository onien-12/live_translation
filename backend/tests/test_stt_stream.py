from __future__ import annotations

import json

import pytest

from app.config import Settings
from app.services.stt_stream import STTStream


class _FakeWS:
    def __init__(self, messages=()):
        self._messages = list(messages)
        self.sent = []
        self.closed = False

    async def __aiter__(self):  # pragma: no cover
        for m in self._messages:
            yield m

    async def send(self, data):
        self.sent.append(data)

    async def close(self):
        self.closed = True


def _stream() -> tuple[STTStream, list[str]]:
    s = STTStream(Settings())
    partials: list[str] = []

    async def on_partial(text: str) -> None:
        partials.append(text)

    s._on_partial = on_partial
    return s, partials


def _drain(s: STTStream) -> list[str]:
    out = []
    while not s._queue.empty():
        out.append(s._queue.get_nowait())
    return out


@pytest.mark.asyncio
async def test_receive_joins_segments_and_emits_partial():
    s, partials = _stream()
    ws = _FakeWS([
        json.dumps({"segments": [{"text": " Алло всем"}]}),
        json.dumps({"segments": [{"text": " Алло всем"}, {"text": " привет"}]}),
    ])
    await s._receive(ws)
    assert s._current_text == "Алло всем привет"
    assert partials == ["Алло всем", "Алло всем привет"]


@pytest.mark.asyncio
async def test_flush_window_emits_whole_text_and_resets():
    s, _ = _stream()
    s.DRAIN_SEC = 0.0
    s._current_text = "Алло всем привет"

    reopened = []

    async def fake_reopen():
        reopened.append(True)

    s._reopen = fake_reopen  # type: ignore[assignment]
    await s._flush_window()

    assert _drain(s) == ["Алло всем привет"]  
    assert s._current_text == ""            
    assert reopened == [True]                

@pytest.mark.asyncio
async def test_consecutive_duplicate_window_skipped():
    s, _ = _stream()
    s.DRAIN_SEC = 0.0

    async def fake_reopen():
        pass

    s._reopen = fake_reopen  # type: ignore[assignment]

    s._current_text = "я вас слушаю"
    await s._flush_window()
    s._current_text = "Я вас слушаю." 
    await s._flush_window()
    s._current_text = "Я говорю слова"  
    await s._flush_window()

    assert _drain(s) == ["я вас слушаю", "Я говорю слова"]


@pytest.mark.asyncio
async def test_empty_window_not_enqueued():
    s, _ = _stream()
    s.DRAIN_SEC = 0.0
    s._current_text = "   "

    async def fake_reopen():
        pass

    s._reopen = fake_reopen  # type: ignore[assignment]
    await s._flush_window()
    assert _drain(s) == []


@pytest.mark.asyncio
async def test_send_audio_buffers_while_reopening():
    s, _ = _stream()
    s._reopening = True
    await s.send_audio(b"\x00\x01" * 100)
    await s.send_audio(b"\x02\x03" * 100)
    assert len(s._pending_audio) == 2 


@pytest.mark.asyncio
async def test_send_audio_sends_when_connected():
    s, _ = _stream()
    ws = _FakeWS()
    s._ws = ws
    s._ws_connected = True
    await s.send_audio(b"\x00\x01" * 100)
    assert len(ws.sent) == 1
    assert s._pending_audio == []


@pytest.mark.asyncio
async def test_open_replays_buffered_audio(monkeypatch):
    s, _ = _stream()
    s._pending_audio = [b"a", b"b", b"c"]
    ws = _FakeWS()

    async def fake_connect(url, **kwargs):
        return ws

    monkeypatch.setattr("app.services.stt_stream.websockets.connect", fake_connect)
    await s._open("ru")
    assert ws.sent[0].startswith("{")         
    assert ws.sent[1:] == [b"a", b"b", b"c"]    
    assert s._pending_audio == []
    s._recv_task.cancel()
