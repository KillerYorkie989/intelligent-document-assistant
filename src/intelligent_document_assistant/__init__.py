"""Synthetic-document RAG assistant with offline mock mode."""

__version__ = "0.1.0"


def main() -> None:
    from intelligent_document_assistant.cli import main as cli_main

    cli_main()
