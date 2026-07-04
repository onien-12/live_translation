from __future__ import annotations
import re

HALLUCINATIONS = (
    # YouTube/видео-шаблоны
    "спасибо за просмотр",
    "подпишитесь на канал",
    "подписывайтесь на наш канал",
    "подписывайтесь на канал",
    "смотрите в следующем видео",
    "спасибо за внимание",
    "до новых встреч",
    "ставьте лайки",
    "приятного просмотра",
    "не забывайте подписываться",
    "ссылка в описании",
    "редактор субтитров н.закомолдина",
    "редактор субтитров н.новикова",
    "редактор субтитров и.бойкова",
    "редактор субтитров о.голубкина",
    "корректор в.сухиашвили",
    "корректор в сухиашвили",
    "субтитры субтитры субтитры субтитры",
    "субтитров",
    "субтитры",
    "субтитры выполнил",
    "субтитры перевод",
    "с вами был игорь негода",
    "вы слушаете радиостанцию",
    "на waves surfer",
    "услуги переводчика",
    "переводчик",
    "озвучка",
    "umNet",
    "music",
    "applause",
    "laughter",
    "[music]",
    "[applause]",
    "[laughter]",
    "[noise]",
    "[silence]",
    "умница",
    "спасибо",
    "до свидания",
    "пока",
    "всем пока",
    "до встречи",
    "всего доброго",
    "всего хорошего",
    "благодарю",
    "благодарю вас",
    "извините",
    "простите",
    "одну секунду",
    "секундочку",
)

_REPEAT_RE = re.compile(r"^(.{1,12}?)( \1){2,}$", re.IGNORECASE)
LETTERS_RE = re.compile(r"[^a-zа-яё]", re.IGNORECASE | re.DOTALL)
_NORMALIZE_RE = re.compile(r"[^\w\sа-яё]", re.IGNORECASE)

def _normalize(text: str) -> str:
    t = _NORMALIZE_RE.sub(" ", text.lower())
    return " ".join(t.split())


def is_hallucination(text: str) -> bool:
    low = text.lower().strip()
    if not low:
        return True
    norm = _normalize(text)

    for pattern in HALLUCINATIONS:
        if pattern in norm or pattern in low:
            return True

    if _REPEAT_RE.match(low.strip()):
        return True

    words = norm.split()
    if words and len(set(words)) == 1 and len(words) >= 2:
        return True

    return False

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

    if is_hallucination(text):
        return False

    return True
