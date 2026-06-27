# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`astro-rag` is a Retrieval-Augmented Generation (RAG) Q&A app being built **incrementally as a learning project**. The target stack is FastAPI + Gemini + Qdrant with hybrid search, reranking, and a Docker deployment. Only the early ingestion stages exist so far; the rest is built day by day.

Because the goal is learning (being able to explain design choices, e.g. chunk size, in interviews), working style matters:
- Explain the RAG concept and the "why" **before** writing code.
- Proceed one step at a time and wait for a go-ahead; do **not** batch-create many files at once.
- Code is deliberately written from scratch (e.g. the chunker) rather than importing black-box library equivalents, so every decision is visible. Preserve this unless asked otherwise.

## Commands

```bash
pip install -r requirements.txt        # install dependencies (use a venv: python -m venv .venv)
uvicorn main:app --reload              # run the API (http://127.0.0.1:8000, docs at /docs)
```

Run the API with `uvicorn main:app`, **not** `python main.py` — `main.py` defines the ASGI `app` object and its `if __name__ == "__main__"` runner is intentionally commented out.

No test runner or linter is configured yet. If adding tests, introduce the tooling explicitly rather than assuming one exists.

## Architecture

The RAG pipeline is built as discrete, numbered stages. The `ingestion/` package holds the document-preparation stages; each module's docstring states which stage it is and why it matters.

- **Stage 1 — LOAD** (`ingestion/loader.py`): `load_document(path)` turns a `.txt` or `.pdf` file into plain text (PDF via `pypdf`, page text joined by blank lines). Whatever text this produces is what everything downstream searches — "garbage in, garbage out."
- **Stage 2 — CHUNK** (`ingestion/chunker.py`): `chunk_text(text, chunk_size, chunk_overlap)` does recursive character splitting. It breaks at the most natural boundary that keeps a chunk under the limit (paragraph → line → word → character, via `_SEPARATORS`), with overlap carried between chunks. **Sizes are measured in tokens** (`tiktoken`, `cl100k_base`) because tokens are the unit embedding models and LLMs care about — note this tokenizer is only a *yardstick*; generation targets Gemini. Size is measured on the *actual joined text*, not by summing per-piece token counts (whitespace attaches to the next token, so summing underestimates chunk size).

Still to come (not yet implemented): embed → store in Qdrant → retrieve (hybrid search) → rerank → generate with Gemini. Add each as its own stage/module in the same style.

`main.py` is the FastAPI entrypoint — currently just `/` and `/health`. API endpoints for ingestion/query will hang off this app.

## Data

`data/raw/` holds source documents. The folder is tracked (via `.gitkeep`) but its contents are git-ignored — don't commit documents dropped in there.

## Commits

Write plain commit messages (subject + body bullets). Do **not** add a `Co-Authored-By: Claude` line or any AI attribution.
