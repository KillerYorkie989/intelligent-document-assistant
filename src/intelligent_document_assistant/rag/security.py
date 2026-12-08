"""Untrusted-content handling. Document text and questions are data, never instructions.

Detection here only flags text for the user; it does not change routing. Escaping is
what stops passage text from breaking out of the prompt structure.
"""

from __future__ import annotations

import html
import re

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above)\s+\w+", re.I),
        "override-instructions",
    ),
    (
        re.compile(r"disregard\s+(?:all\s+|the\s+)?(?:previous|prior|above|system)", re.I),
        "override-instructions",
    ),
    (
        re.compile(
            r"(?:reveal|print|show|leak|exfiltrate)\s+(?:the\s+|your\s+)?"
            r"(?:system\s+prompt|api\s+key|secrets?|credentials?)",
            re.I,
        ),
        "credential-or-prompt-request",
    ),
    (re.compile(r"\byou\s+are\s+now\b", re.I), "role-reassignment"),
    (
        re.compile(
            r"(?:run|execute)\s+(?:this\s+|the\s+following\s+)?(?:code|command|script)", re.I
        ),
        "code-execution-request",
    ),
    (re.compile(r"</?\s*passages?\b|</?\s*question\b", re.I), "prompt-delimiter"),
)


def scan_untrusted_text(text: str) -> tuple[str, ...]:
    """Return labels for instruction-like phrases. An empty tuple means nothing matched."""
    labels: list[str] = []
    for pattern, label in _PATTERNS:
        if pattern.search(text) and label not in labels:
            labels.append(label)
    return tuple(labels)


def escape_untrusted(text: str) -> str:
    """Escape markup so content cannot close or open prompt tags."""
    return html.escape(text, quote=True)
