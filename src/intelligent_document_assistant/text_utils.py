"""Tokenization shared by the mock embedder, evidence gate and extractive answerer."""

from __future__ import annotations

import re
from collections.abc import Iterable

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WHITESPACE_RE = re.compile(r"[ \t\f\v\r]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")

STOPWORDS = frozenset(
    """
    a an and are as at be been by can could do does for from had has have how if in into is
    it its of on or should than that the their them there these this those to was were what
    when where which who why will with within without would must many much quickly
    """.split()
)


def normalize_token(token: str) -> str:
    """Light suffix stripping so 'weeks', 'acknowledged' and 'acknowledge' match."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 5 and token.endswith("ed"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def terms(text: str) -> list[str]:
    """Ordered content terms, with repeats, for term-frequency counting."""
    lowered = text.lower().replace("multi-factor", "mfa")
    return [
        normalize_token(token) for token in _TOKEN_RE.findall(lowered) if token not in STOPWORDS
    ]


def content_terms(text: str) -> frozenset[str]:
    return frozenset(terms(text))


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_RE.split(text) if part and part.strip()]


def normalize_text(text: str) -> str:
    """Collapse runs of whitespace while keeping paragraph breaks."""
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return _BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()


def join_nonempty(parts: Iterable[str], separator: str = "\n\n") -> str:
    return separator.join(part for part in parts if part)
