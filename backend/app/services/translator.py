from __future__ import annotations

import re
from collections import deque
from typing import Deque, Tuple

from openai import AsyncOpenAI

from ..config import Settings

class TranslationError(RuntimeError):
    pass

TranslationPair = Tuple[str, str]

# constructs a prompt for the llm with previous translations
class TranslationContext:
    def __init__(self, max_size: int = 5):
        self._max_size = max_size
        self._items: Deque[TranslationPair] = deque(maxlen=max_size)

    def add(self, src: str, tgt: str) -> None:
        self._items.append((src, tgt))

    def reset(self) -> None:
        self._items.clear()

    def as_prompt_block(self, src_label: str = "Source", tgt_label: str = "Target") -> str:
        if not self._items:
            return "(none)"
        lines = [f"{src_label}: {s}\n{tgt_label}: {t}" for s, t in self._items]
        return "\n\n".join(lines)

    def __len__(self) -> int:
        return len(self._items)

class Translator:
    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None):
        self._settings = settings
        self._context = TranslationContext(max_size=settings.translation_context_size)
        self._client = client

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url=self._settings.llm_base_url,
                api_key=self._settings.llm_api_key,
                timeout=self._settings.llm_timeout,
            )
        return self._client

    def reset_context(self) -> None:
        self._context.reset()

    def _strip_label(self, text: str) -> str:
        known = set()
        for code, name in self._settings.language_names.items():
            known.add(code.lower())
            known.add(name.lower())
        for _ in range(2):
            m = re.match(r"\s*([A-Za-zА-Яа-яЁё\-]{2,20})\s*[:：\-–]\s*", text)
            if not m or m.group(1).lower() not in known:
                break
            text = text[m.end():]
        text = text.strip()
        if len(text) >= 2 and text[0] in "\"'«“" and text[-1] in "\"'»”":
            text = text[1:-1].strip()
        return text

    def build_prompt(self, src: str, src_lang: str, tgt_lang: str) -> str:
        instruction = (
            f"You translate live speech from {src_lang} to {tgt_lang}. "
            f"Output ONLY the {tgt_lang} translation of the CURRENT line — no "
            f"language labels, no prefixes (e.g. no '{tgt_lang}:'), no quotes, "
            f"no notes."
        )
        ctx = self._context.as_prompt_block(src_lang, tgt_lang)
        if ctx == "(none)":
            return f"{instruction}\n\nCurrent {src_lang} line to translate:\n{src}"
        return (
            f"{instruction}\n\n"
            f"Earlier lines (reference only — do NOT repeat or re-translate them):\n"
            f"{ctx}\n\n"
            f"Current {src_lang} line to translate:\n{src}"
        )

    async def translate(
        self, text: str, src: str = "ru", tgt: str = "fr"
    ) -> str:
        text = text.strip()
        if not text: return ""

        src_name = self._settings.language_names.get(src, src)
        tgt_name = self._settings.language_names.get(tgt, tgt)
        prompt = self.build_prompt(text, src_name, tgt_name)
        client = self._get_client()
        try:
            response = await client.chat.completions.create(
                model=self._settings.llm_model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_tokens,
                extra_body={"reasoning": { "enabled": False }},
            )
        except Exception as exc:
            raise TranslationError(f"llm request failed: {exc}") from exc

        if not response.choices:
            raise TranslationError("llm returned no response")
        translated = self._strip_label((response.choices[0].message.content or "").strip())

        self._context.add(text, translated)
        return translated

    async def stream_translate(self, text: str, src: str = "ru", tgt: str = "fr"):
        """Yield translation text deltas as the LLM generates them."""
        text = text.strip()
        if not text:
            return

        src_name = self._settings.language_names.get(src, src)
        tgt_name = self._settings.language_names.get(tgt, tgt)
        prompt = self.build_prompt(text, src_name, tgt_name)
        client = self._get_client()
        try:
            stream = await client.chat.completions.create(
                model=self._settings.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_tokens,
                stream=True,
                extra_body={"reasoning": {"enabled": False}},
            )
        except Exception as exc:  # noqa: BLE001
            raise TranslationError(f"llm request failed: {exc}") from exc

        acc = ""
        try:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    acc += delta
                    yield delta
        except Exception as exc:  # noqa: BLE001
            raise TranslationError(f"llm stream failed: {exc}") from exc

        # Record the full (label-stripped) translation for context on next lines.
        self._context.add(text, self._strip_label(acc.strip()))
