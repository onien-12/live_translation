from __future__ import annotations
import re

HALLUCINATIONS = (
    "спасибо за просмотр",
    "подпишитесь на канал",
    "подписывайтесь на наш канал",
    "смотрите в следующем видео",
    "спасибо за внимание",
    "до новых встреч",
    "ставьте лайки",
    "приятного просмотра",
    "редактор субтитров н.закомолдина",
    "редактор субтитров н.новикова",
    "редактор субтитров и.бойкова",
    "редактор субтитров о.голубкина",
    "субтитры субтитры субтитры субтитры",
    "с вами был игорь негода" # i dont fucking know why whisper keeps hallucinating this, but it does
)

LETTERS_RE = re.compile(r"[^a-zа-яё]", re.IGNORECASE | re.DOTALL)

# determines if text is meaningful and not just whisper hallucinations or random characters
def is_meaningful(
    text: str,
    min_length: int = 2,
    min_diversity: float = 0.15,
) -> bool:
    text = text.strip()
    if not text: return False

    letters = LETTERS_RE.sub("", text.lower())
    if len(letters) < min_length: return False

    unique = len(set(letters))

    if unique <= 1: return False
    if unique / len(letters) < min_diversity: return False

    low = text.lower()
    for pattern in HALLUCINATIONS:
        if pattern in low:
            return False

    return True
