"""Small text helpers: keyword matching and splitting pages into passages."""
from __future__ import annotations

import re

STOPWORDS = set(
    "a an and are as at be by can for from has have how in into is it its of on or that the "
    "their this to was were what when which who why will with you your about vs using use".split())


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in STOPWORDS}


def relevance(query: str, text: str) -> float:
    """Share of the query's words found in the text (0 to 1)."""
    wanted = words(query)
    return len(wanted & words(text)) / len(wanted) if wanted else 0.0


def split_passages(text: str, size: int) -> list[str]:
    """Split a page into pieces of about `size` characters, at sentence ends."""
    passages, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        sentence = " ".join(sentence.split())
        while len(sentence) > size:             # one very long "sentence"
            if current:
                passages.append(current)
                current = ""
            passages.append(sentence[:size])
            sentence = sentence[size:]
        if current and len(current) + len(sentence) + 1 > size:
            passages.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    if current:
        passages.append(current)
    return [p for p in passages if len(p) >= 40]


def safe_slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9 _-]+", "", title.strip().lower())
    return re.sub(r"\s+", "_", s).strip("_")[:80] or "blog"
