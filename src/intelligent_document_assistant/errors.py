"""Exception hierarchy. Every message is safe to display to end users."""

from __future__ import annotations


class IDAError(Exception):
    """Base error. ``user_message`` never contains secrets or raw provider output."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class ConfigurationError(IDAError):
    """Invalid or incomplete configuration, such as a missing provider credential."""


class IngestionError(IDAError):
    """An uploaded document was rejected or could not be parsed."""


class QuestionError(IDAError):
    """The user question failed validation."""


class GenerationError(IDAError):
    """The answer provider failed or returned an unusable result."""
