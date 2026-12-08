"""Command-line entry point: ``intelligent-document-assistant demo``."""

from __future__ import annotations

import sys

from intelligent_document_assistant.demo import run_demo
from intelligent_document_assistant.errors import IDAError


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] != ["demo"]:
        print("Usage: intelligent-document-assistant demo")
        print("Start the web app with: uv run streamlit run streamlit_app.py")
        raise SystemExit(2)

    try:
        results = run_demo()
    except IDAError as exc:
        print(f"Demo failed: {exc.user_message}")
        raise SystemExit(1) from None

    failed = 0
    for index, result in enumerate(results, start=1):
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] Demo {index}: {result.purpose}")
        print(f"       Q: {result.question}")
        print(f"       Status: {result.answer.status}")
        print(f"       A: {result.answer.text}")
        for citation in result.answer.citations:
            print(
                f"       Cite: {citation.passage_id} ({citation.source_name}, {citation.locator})"
            )
        for problem in result.problems:
            print(f"       Problem: {problem}")
        failed += 0 if result.passed else 1
    print(f"{len(results) - failed}/{len(results)} demonstrations passed.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
