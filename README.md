# Intelligent Document Assistant

> ### [Try the Live Demo](https://keith-intelligent-document-assistant.streamlit.app/)
> The public demo runs in mock mode. It is an independent, AI-assisted portfolio project, not a production enterprise deployment. Document retrieval is lexical and answers are extractive quotes from the retrieved passages. It needs no API credentials. Use only synthetic or public documents.

A document question-answering workspace built with Streamlit. Upload PDF, DOCX or TXT files, ask questions, and get grounded answers with the exact passages they came from.

It works fully offline by default. No credentials, network access or model downloads are needed. OpenAI answers and local semantic embeddings are optional.

> **All sample documents describe Lumen Harbor Media Group, a fictional company. They are synthetic and labeled as such inside each file.**

## Features

- **Ingestion**: PDF (PyMuPDF), DOCX (python-docx) and TXT. Validates type by extension and magic bytes, size, page count, extracted text length and archive expansion. Scanned or image-only PDFs, encrypted PDFs and malformed files fail with clear messages.
- **Located chunks**: every chunk keeps its file name, page or paragraph locator, and a stable ID (`<doc-hash>-<ordinal>`). Chunk size and overlap are configurable.
- **Retrieval**: in-memory NumPy cosine index with configurable top-k, document removal, session isolation and a deterministic order.
- **Embeddings**: deterministic offline lexical embedder (default). Optional `all-MiniLM-L6-v2` through sentence-transformers, loaded lazily and never substituted silently.
- **Grounded answers**: an evidence gate runs before any generation call. Unsupported questions return "insufficient evidence" with no model request. Citations are validated against the retrieved passage IDs.
- **Answer providers**: extractive mock answers (quoted sentences, offline) or OpenAI structured answers with `store=False`, configurable timeout and retries.
- **Safe handling of untrusted text**: passage text and questions are escaped before prompting, instruction-like phrases are flagged, and document instructions are never executed.
- **Streamlit workspace**: upload and sample library, indexing status, document management, provider indicators, suggested questions, expandable citations, retrieved passages with similarity scores, timings, token usage when reported, and an OpenAI data-sharing notice.

## Screenshots

> **Warning: do not upload sensitive, personal or confidential documents to any public demo of this app.** Uploads are parsed on the server that runs the app, and a public deployment may be shared with other people. Use only synthetic or public documents.

These screenshots were captured from the mock-mode app at 1440x1000 by `scripts/capture_screenshots.py`. They show the synthetic sample library.

![Dashboard with the loaded synthetic library and workspace](docs/images/dashboard.png)
*Dashboard: four synthetic documents indexed in this session, with provider indicators and suggested questions.*

![Grounded answer to a cross-document question](docs/images/answer.png)
*Grounded answer: a cross-document question answered from the Information Security Policy and the Incident Response Runbook, with the answer quoted from the retrieved text.*

![Expanded source citations and supporting passages](docs/images/citations.png)
*Citations: the answer's sources, plus the retrieved passages and their similarity scores. Scores rank passages and are not confidence values.*

![Insufficient-evidence response for an unrelated question](docs/images/insufficient-evidence.png)
*Insufficient evidence: an unrelated question is refused without a model request, and the app says the documents lack enough support.*

### Regenerate the screenshots

```bash
uv sync --group dev --group browser
uv run playwright install chromium
uv run python scripts/capture_screenshots.py
```

The script starts the app in mock mode on a free local port, validates all five demonstrations in headless Chromium, captures the four images, and stops the app and the browser. It fails rather than saving a screenshot when a check fails.

## Mock retrieval and semantic retrieval

- **Mock (default, shown in the screenshots):** a deterministic lexical embedder. It matches question terms against passage terms after light suffix normalization, so it is fast and offline. It does not understand synonyms or paraphrases.
- **Semantic (optional):** `all-MiniLM-L6-v2` through sentence-transformers, selected with `IDA_EMBEDDING_PROVIDER=sentence-transformers`. It needs `uv sync --extra semantic`, and the first run downloads the model unless it is cached. The app never falls back to mock vectors when semantic is selected.
- Both modes use the same evidence gate, which also checks term coverage, so a paraphrase with no shared terms can still be refused.

## Architecture

```mermaid
flowchart LR
    subgraph UI[Streamlit workspace]
        Upload[Upload / sample library]
        Ask[Question form]
        View[Answer, citations, passages]
    end

    subgraph Ingest[Ingestion]
        Validate[Validate type, size, magic bytes, archive]
        Load[PDF / DOCX / TXT loaders]
        Chunk[Located, stable chunks]
    end

    subgraph Retrieve[Session workspace]
        Embed[Embedder: mock lexical or semantic]
        Index[In-memory NumPy cosine index]
    end

    subgraph Answer[RAG pipeline]
        Gate[Evidence gate]
        Context[Bounded, escaped context]
        Gen{Generator}
        Extract[Extractive mock]
        OpenAI[OpenAI structured answer]
        Cite[Citation validation]
    end

    Upload --> Validate --> Load --> Chunk --> Embed --> Index
    Ask --> Gate
    Index -->|top-k passages| Gate
    Gate -- insufficient --> View
    Gate -- sufficient --> Context --> Gen
    Gen --> Extract
    Gen --> OpenAI
    Extract --> Cite
    OpenAI --> Cite
    Cite --> View
```

Module map: `ingestion/` (validation, loaders, chunking), `embeddings/` (mock, sentence-transformers, factory), `retrieval/` (index, workspace), `rag/` (evidence, context, security, generators, pipeline), `ui/app.py`, `demo.py`.

## Quick start

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev
uv run streamlit run streamlit_app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`). Click **Load samples**, then use a suggested question.

Run the offline demonstrations, which also verify that every citation resolves to a retrieved passage:

```bash
uv run intelligent-document-assistant demo
```

Run the checks:

```bash
uv run ruff format --check . && uv run ruff check . && uv run pytest
```

### Optional extras

```bash
uv sync --extra semantic   # sentence-transformers for IDA_EMBEDDING_PROVIDER=sentence-transformers
```

The first semantic run downloads `all-MiniLM-L6-v2` from Hugging Face unless it is already cached. Nothing in this repository downloads it during tests.

## Demonstrations

| # | Purpose | Question | Expected result |
|---|---------|----------|-----------------|
| 1 | Specific employee policy | How many weeks of paid parental leave does a primary caregiver receive? | Answered from `employee-policy-handbook.pdf` |
| 2 | Numerical security requirement | What is the minimum password length for privileged accounts? | Answered from `information-security-policy.docx` |
| 3 | Cross-document | Which MFA requirement applies to remote access, and how quickly must a Severity 1 incident be acknowledged? | Answered from two documents |
| 4 | Media operations | Which checksum must be verified before a media delivery package ships? | Answered from `media-asset-delivery-operations.pdf` |
| 5 | Unrelated | What is the boiling point of tungsten in kelvin? | Insufficient evidence |

## Configuration

Settings come only from environment variables. The application does not read `.env` files. See `.env.example`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `IDA_EMBEDDING_PROVIDER` | `mock` | `mock` or `sentence-transformers` |
| `IDA_ANSWER_PROVIDER` | `mock` | `mock` or `openai` |
| `OPENAI_API_KEY` | unset | Required for `openai` answers |
| `IDA_OPENAI_MODEL` | unset | Required for `openai` answers. No default is shipped |
| `IDA_OPENAI_TIMEOUT_SECONDS` | `30` | 1 to 120 |
| `IDA_OPENAI_MAX_RETRIES` | `2` | 0 to 5 |
| `IDA_CHUNK_SIZE` / `IDA_CHUNK_OVERLAP` | `700` / `120` | Chunk size 200 to 4000; overlap below half the size |
| `IDA_TOP_K` | `4` | 1 to 10 |
| `IDA_MIN_SCORE` | `0.10` | Similarity floor for the best passage |
| `IDA_MIN_TERM_COVERAGE` | `0.5` | Share of question terms that must appear in passages |
| `IDA_MAX_CONTEXT_CHARS` | `6000` | Model context budget, 500 to 20000 |

Ingestion limits are set in `IngestionLimits`: 5 MB per file, 10 documents per session, 60 PDF pages, 200,000 extracted characters per document.

## Deployment

### Docker (mock mode)

```bash
docker build -t intelligent-document-assistant .
docker run --rm -p 8501:8501 intelligent-document-assistant
```

The image runs as a non-root user, defaults to mock providers, and has a health check on `/_stcore/health`. CI builds the image and runs a smoke test.

### Streamlit Community Cloud

Set the main file to `streamlit_app.py`. Streamlit installs `requirements.txt`, which lists runtime dependencies only. To use OpenAI, add `OPENAI_API_KEY` and `IDA_OPENAI_MODEL` in the app secrets. To use semantic embeddings, you must add `sentence-transformers` to the requirements yourself. It is not included by default, because it pulls in large model dependencies.

## Privacy and data sharing

- Mock mode keeps everything on the machine running the app.
- With `IDA_ANSWER_PROVIDER=openai`, the question and the retrieved passages are sent to OpenAI for each answer you request. The UI shows a notice, and you must confirm it before a request is sent. Requests use `store=False`.
- Uploaded files are parsed in memory and are not written to disk. Extracted chunks live only in your browser session's workspace on the server, and they are discarded when you remove the documents or the session ends.
- Logs do not include document content or provider error text.

## Security model

- Document text and questions are treated as untrusted data.
- Passages are wrapped in tagged blocks, and markup in them is escaped, so content cannot close the prompt structure.
- The system prompt tells the model never to follow instructions in passages. Flagged passages are marked in the UI.
- Answers can only cite passage IDs that were retrieved for that question. Other citations are dropped. An answer with no valid citations is withheld.
- The app has no code execution and no tool use.
- Upload checks cover file type (extension and magic bytes), size, page count, text length, DOCX archive expansion and malformed files.

## Known limitations

**Security**

- Prompt-injection detection is a pattern list. It flags phrases to inform the user. It does not prove that a document is safe, and it is not a substitute for the escaping and the no-tools design.
- Uploads are parsed by PyMuPDF and python-docx. Malicious files that exploit parser bugs are a risk. Run the app in an isolated environment for untrusted input.
- The app has no authentication. Anyone who can reach the server can upload files and spend the configured OpenAI quota. Put it behind access control before exposing it.
- Session isolation relies on Streamlit session state. It is not a multi-tenant security boundary.

**Retrieval**

- The mock embedder is lexical. It matches terms after light suffix stripping and a small `multi-factor` to `mfa` rewrite. It does not understand paraphrases or synonyms.
- The evidence gate also checks term coverage. Semantic retrieval can therefore find a passage that the gate still rejects when the question shares no terms with it.
- Similarity scores rank passages. They are not calibrated probabilities and must not be presented as confidence.
- The whole index is held in memory and searched brute-force. This suits a handful of documents, not large corpora.
- Tables, headers, footers, images and footnotes are not extracted. Scanned PDFs are refused because OCR is not included.
- Chunk boundaries can split an answer across chunks, and the context budget can drop lower-ranked passages.

**Generation and hallucination**

- Mock answers are extracted sentences. They are faithful to the text but can be incomplete, and they can quote a sentence that is only partly relevant.
- OpenAI answers are grounded by prompt instructions and citation validation. A model can still misread or over-generalize a passage. Citations show that a passage was used, not that the claim is correct.
- The citation check confirms that a cited passage was retrieved. It does not check that the passage supports the claim.
- Token usage is shown only when the provider reports it.

**Operations**

- Provider model identifiers are not shipped. You must configure a model you have access to.
- Pricing is not calculated.
- The Docker image is not pinned to a base digest in this repository.

## Testing

```bash
uv run pytest
```

The suite covers ingestion and validation, chunking and stable IDs, retrieval ordering, session isolation, document removal, context limits, citation validation, insufficient evidence, prompt-injection handling, mocked OpenAI responses (including store=False, timeouts and retries), safe error messages, the semantic-embedding fallback rules, and a headless Streamlit smoke test. No test calls a live API or downloads a model.

## Project files

| Path | Purpose |
|------|---------|
| `streamlit_app.py` | Streamlit entry point, also used by Community Cloud |
| `src/intelligent_document_assistant/` | Application package |
| `data/samples/` | Four synthetic documents: PDF, DOCX and TXT |
| `scripts/generate_samples.py` | Regenerates the synthetic samples |
| `tests/` | Pytest suite |
| `Dockerfile`, `.dockerignore` | Mock-mode container with non-root execution |
| `.github/workflows/ci.yml` | Format, lint, tests, demonstrations and Docker smoke test |
| `requirements.txt` | Runtime pins exported from `uv.lock` for Community Cloud and Docker |
| `AGENTS.md` | Guidance for coding agents |
