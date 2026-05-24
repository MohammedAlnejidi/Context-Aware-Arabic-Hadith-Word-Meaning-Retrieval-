"""Arabic preprocessing helpers for contextual hadith meaning analysis."""

from __future__ import annotations

import re

ARABIC_DIACRITICS_PATTERN = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
NON_ARABIC_TEXT_PATTERN = re.compile(r"[^\u0600-\u06FF0-9\s]")
MULTISPACE_PATTERN = re.compile(r"\s+")


def remove_diacritics(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return ARABIC_DIACRITICS_PATTERN.sub("", text)


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for matching while preserving semantics as much as possible."""
    if not isinstance(text, str):
        return ""

    text = text.strip()
    text = remove_diacritics(text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    text = text.replace("ة", "ه")
    text = NON_ARABIC_TEXT_PATTERN.sub(" ", text)
    text = MULTISPACE_PATTERN.sub(" ", text)
    return text.strip()


def clean_for_display(text: str) -> str:
    """Light cleanup without changing the visible wording too aggressively."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = MULTISPACE_PATTERN.sub(" ", text)
    return text


def tokenize_arabic(text: str) -> list[str]:
    normalized = normalize_arabic(text)
    if not normalized:
        return []
    return normalized.split()


def normalize_token(token: str) -> str:
    return normalize_arabic(token)
