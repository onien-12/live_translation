from __future__ import annotations

import pytest

from app.core.text_filter import is_meaningful


@pytest.mark.parametrize("text", [
    "Алло",
    "Всем привет!",
    "Я вас слушаю.",
    "Добрый день, как вы сегодня?",
    "Привет, как дела?",
])
def test_meaningful_passes(text):
    assert is_meaningful(text)


@pytest.mark.parametrize("text", [
    "",
    " ",
    "А",
    "Э",
    "Мм",
])
def test_too_short_filtered(text):
    assert not is_meaningful(text)


@pytest.mark.parametrize("text", [
    "Аааааааааааааааааааааааааа",
    "Ооооооооооооооо",
    "Ууууууу",
    "аааааааааааааааааааааа",
])
def test_repeated_single_char_filtered(text):
    assert not is_meaningful(text)


def test_low_diversity_filtered():
    assert not is_meaningful("абабабабабабабабабаб")


def test_high_diversity_passes():
    assert is_meaningful("Привет мир")


@pytest.mark.parametrize("text", [
    "Спасибо за просмотр",
    "Пожалуйста, подпишитесь на канал",
    "Смотрите в следующем видео",
    "Спасибо за внимание!",
])
def test_hallucinations_filtered(text):
    assert not is_meaningful(text)


def test_punctuation_only_filtered():
    assert not is_meaningful("... !!! ???")
    assert not is_meaningful("---")


def test_numbers_and_letters():
    assert is_meaningful("Мне 25 лет")
    assert not is_meaningful("123456789")


def test_custom_thresholds():
    assert not is_meaningful("Привет", min_length=10)
    assert is_meaningful("Привет", min_length=2)
    assert not is_meaningful("Абв абв абв", min_diversity=0.5)
