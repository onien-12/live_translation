from __future__ import annotations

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

    # this apparently builds the context
    def as_prompt_block(self) -> str:
        if not self._items:
            return "(none)"
        lines = [f"RU: {ru}\nFR: {fr}" for ru, fr in self._items]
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

    def build_prompt(self, src: str, src_lang: str, tgt_lang: str) -> str:
        return (
            f"You are a live voice translator. Translate the following "
            f"{src_lang.upper()} text to {tgt_lang.upper()}.\n\n"
            f"Context (previous translations):\n---\n"
            f"{self._context.as_prompt_block()}\n---\n\n"
            f"Current text to translate:\n{src}\n\n"
            f"Output ONLY the {tgt_lang.upper()} translation "
            f"(no extra text, no quotes, no commentary)."
        )

    # sends text to the llm for translation, returns translated text
    async def translate(
        self, text: str, src: str = "ru", tgt: str = "fr"
    ) -> str:
        text = text.strip()
        if not text: return ""

        prompt = self.build_prompt(text, src, tgt)
        client = self._get_client()
        try:
            response = await client.chat.completions.create(
                model=self._settings.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Translate {src.upper()} to {tgt.upper()}. "
                            "Be concise and natural."
                        ),
                    },
                    { "role": "user", "content": prompt },
                ],
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_tokens,
                extra_body={"reasoning": { "enabled": False }},
            )
        except Exception as exc:
            raise TranslationError(f"llm request failed: {exc}") from exc

        if not response.choices:
            raise TranslationError("llm returned no response")
        translated = (response.choices[0].message.content or "").strip()

        self._context.add(text, translated)
        return translated
