"""Простая предобработка текстов перед тематическим моделированием."""

import re
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# чуть расширяем стоп-слова под наши датасеты
EXTRA_STOP = {
    "review",
    "reviews",
    "customers",
    "users",
    "said",
    "say",
    "says",
    "also",
    "one",
    "two",
    "new",
    "may",
    "will",
    "can",
    "model",
}


def clean_text(text: str) -> str:
    """Убираем лишние символы и приводим к нижнему регистру."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-zа-яё0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Токены без стоп-слов, длина от 3 символов."""
    stop = ENGLISH_STOP_WORDS.union(EXTRA_STOP)
    tokens = []
    for w in clean_text(text).split():
        w = w.strip("-")
        if len(w) < 3:
            continue
        if w in stop:
            continue
        if w.isdigit():
            continue
        tokens.append(w)
    return tokens


def prepare_documents(texts: List[str]) -> List[str]:
    """Готовим список документов: чистый текст через пробел."""
    docs = []
    for t in texts:
        tokens = tokenize(t)
        docs.append(" ".join(tokens))
    return docs
