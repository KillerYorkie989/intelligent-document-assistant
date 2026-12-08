"""Evidence gate: decides whether retrieved passages can support any answer at all.

The gate runs before any generation call, so unrelated questions never trigger a paid
model request.
"""

from __future__ import annotations

from collections.abc import Sequence

from intelligent_document_assistant.config import RetrievalConfig
from intelligent_document_assistant.models import ScoredPassage
from intelligent_document_assistant.text_utils import content_terms


def check_evidence(
    question: str, passages: Sequence[ScoredPassage], config: RetrievalConfig
) -> str | None:
    """Return None when evidence looks sufficient, otherwise a short internal reason."""
    if not passages:
        return "No passages were retrieved."
    if passages[0].score < config.min_score:
        return "The best similarity score is below the evidence threshold."
    question_terms = content_terms(question)
    if not question_terms:
        return "The question contains no searchable terms."
    covered: set[str] = set()
    for passage in passages:
        covered |= question_terms & content_terms(passage.chunk.text)
    coverage = len(covered) / len(question_terms)
    if coverage < config.min_term_coverage:
        return f"Only {coverage:.0%} of the question terms appear in the retrieved passages."
    return None
