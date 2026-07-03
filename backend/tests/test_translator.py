from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.translator import TranslationContext, TranslationError, Translator


def _make_choice(text: str) -> Any:
    msg = MagicMock()
    msg.content = text
    choice = MagicMock()
    choice.message = msg
    return choice


def test_context_add_and_prompt():
    ctx = TranslationContext(max_size=2)
    assert ctx.as_prompt_block() == "(none)"
    ctx.add("Привет", "Bonjour")
    ctx.add("Пока", "Au revoir")
    block = ctx.as_prompt_block()
    assert "RU: Привет" in block
    assert "FR: Bonjour" in block
    assert "RU: Пока" in block
    assert "FR: Au revoir" in block


def test_context_evicts_old():
    ctx = TranslationContext(max_size=2)
    ctx.add("a", "A")
    ctx.add("b", "B")
    ctx.add("c", "C")
    assert len(ctx) == 2
    block = ctx.as_prompt_block()
    assert "RU: a" not in block
    assert "RU: c" in block


def test_context_reset():
    ctx = TranslationContext(max_size=5)
    ctx.add("a", "A")
    ctx.reset()
    assert len(ctx) == 0
    assert ctx.as_prompt_block() == "(none)"


def test_context_invalid_size():
    with pytest.raises(ValueError):
        TranslationContext(max_size=-1)


@pytest.mark.asyncio
async def test_translator_translates(settings):
    fake_client = MagicMock()
    completion = MagicMock()
    completion.choices = [_make_choice("Bonjour")]
    fake_client.chat = MagicMock()
    fake_client.chat.completions = MagicMock()
    fake_client.chat.completions.create = AsyncMock(return_value=completion)

    tr = Translator(settings, client=fake_client)
    result = await tr.translate("Привет")
    assert result == "Bonjour"
    fake_client.chat.completions.create.assert_awaited_once()
    assert tr._context.as_prompt_block() != "(none)"


@pytest.mark.asyncio
async def test_translator_empty_text(settings):
    tr = Translator(settings, client=MagicMock())
    assert await tr.translate("   ") == ""


@pytest.mark.asyncio
async def test_translator_error_raises(settings):
    fake_client = MagicMock()
    fake_client.chat = MagicMock()
    fake_client.chat.completions = MagicMock()
    fake_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("boom"))
    tr = Translator(settings, client=fake_client)
    with pytest.raises(TranslationError):
        await tr.translate("Привет")


@pytest.mark.asyncio
async def test_translator_no_choices(settings):
    fake_client = MagicMock()
    completion = MagicMock()
    completion.choices = []
    fake_client.chat = MagicMock()
    fake_client.chat.completions = MagicMock()
    fake_client.chat.completions.create = AsyncMock(return_value=completion)
    tr = Translator(settings, client=fake_client)
    with pytest.raises(TranslationError):
        await tr.translate("Привет")


@pytest.mark.asyncio
async def test_translator_uses_context_in_prompt(settings):
    fake_client = MagicMock()
    completion = MagicMock()
    completion.choices = [_make_choice("Au revoir")]
    fake_client.chat = MagicMock()
    fake_client.chat.completions = MagicMock()
    fake_client.chat.completions.create = AsyncMock(return_value=completion)
    tr = Translator(settings, client=fake_client)

    tr._context.add("Привет", "Bonjour")
    await tr.translate("Пока")

    call_kwargs = fake_client.chat.completions.create.call_args.kwargs
    user_msg = call_kwargs["messages"][1]["content"]
    assert "RU: Привет" in user_msg
    assert "FR: Bonjour" in user_msg


def test_build_prompt(settings):
    tr = Translator(settings, client=MagicMock())
    tr._context.add("да", "oui")
    prompt = tr.build_prompt("нет", "ru", "fr")
    assert "RU: да" in prompt
    assert "FR: oui" in prompt
    assert "нет" in prompt
