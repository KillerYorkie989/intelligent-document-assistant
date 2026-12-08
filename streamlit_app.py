"""Streamlit entry point. Works locally with ``uv run streamlit run streamlit_app.py``
and on Streamlit Community Cloud, which installs requirements.txt and runs this file."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from intelligent_document_assistant.ui.app import render_app  # noqa: E402

render_app()
