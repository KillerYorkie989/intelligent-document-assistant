# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

Intelligent Document Assistant: a Streamlit RAG app over PDF, DOCX and TXT files. It runs fully offline in mock mode. Optional OpenAI answers and optional local semantic embeddings are available. All sample documents are synthetic.

## Commands

```bash
uv sync --group dev                      # install
uv run ruff format --check .             # format check
uv run ruff check .                      # lint
uv run pytest                            # tests (no network, no model downloads)
uv run intelligent-document-assistant demo   # five offline demonstrations, verifies citations
uv run streamlit run streamlit_app.py    # web app
uv run python scripts/generate_samples.py    # regenerate synthetic samples (only if their text changes)
```

## Layout

- `src/intelligent_document_assistant/`
  - `config.py`: settings from environment variables. Never reads `.env` files.
  - `models.py`: Pydantic models. `text_utils.py`: tokenization shared by embedder and extractor.
  - `ingestion/`: validation (type, size, magic bytes, zip limits), loaders, stable chunking.
  - `embeddings/`: `mock.py` (deterministic hashed lexical), `sentence_transformer.py` (lazy, optional).
  - `retrieval/`: NumPy cosine `VectorIndex` and per-session `DocumentWorkspace`.
  - `rag/`: evidence gate, bounded context, escaping, extractive and OpenAI generators, pipeline.
  - `ui/app.py`: Streamlit workspace. `streamlit_app.py` at the root is the entry point.
  - `demo.py`, `samples.py`, `cli.py`.
- `data/samples/`: four synthetic documents. `scripts/generate_samples.py` writes them.
- `tests/`: pytest suite. Mock OpenAI clients only.

## Rules

- Mock mode must work offline with no credentials.
- Never call live APIs in tests or demos. Mock the OpenAI client.
- Never download embedding models during implementation or tests. Sentence Transformers loads lazily and only when selected.
- Never silently replace semantic embeddings with mock embeddings. Fail with a `ConfigurationError`.
- Never read `.env` files. Do not add `python-dotenv` loading.
- Do not invent OpenAI model identifiers or pricing. `IDA_OPENAI_MODEL` has no default.
- Keep document text and questions untrusted: escape them in prompts, flag instruction-like text, and never execute document content.
- Use `store=False` on OpenAI Responses calls.
- Error messages shown to users must not contain secrets, stack traces or raw provider output.
- Do not persist uploaded documents to disk.
- Do not commit, push, tag or deploy unless the user asks.
- Do not install Docker locally for verification. CI runs the Docker smoke test.

## Style

- Python 3.13, type hints throughout, `from __future__ import annotations`.
- Ruff format and lint must pass (line length 100).
- Prefer small, explicit functions over frameworks. Keep citations tied to passage IDs that exist in the retrieved set.
- Tests should check behavior and security properties, not a fixed test count.
