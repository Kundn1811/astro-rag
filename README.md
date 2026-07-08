# astro-rag

A Retrieval-Augmented Generation (RAG) Q&A app that answers questions **only** from
your own documents — with hybrid search, reranking, a hallucination guard, inline
source citations, and token-by-token streaming. The web UI is **Astra**.

Built incrementally as a learning project: every piece (the chunker, the hybrid
retrieval, the guard) is written from scratch so each design choice is visible and
explainable, not hidden behind a black-box library call.

**Stack:** FastAPI · Gemini via Vertex AI (`text-embedding-005` + `gemini-2.5-flash`)
· Qdrant · vanilla-JS frontend.

---

## How it works

The pipeline is built as discrete, numbered stages — half at ingest time, half at
query time:

```
Ingest:  load ─▶ chunk ─▶ embed ─▶ store
         (.txt/.pdf) (recursive,   (dense +    (Qdrant: vector
                       token-sized)  sparse)     + text payload)

Query:   question ─▶ embed ─▶ hybrid search ─▶ rerank ─▶ guard ─▶ generate ─▶ stream
                              (dense+sparse,            (relevance  (grounded,   (SSE,
                               fused with RRF)           threshold)  cited)       live)
```

- **Load / chunk** — `.txt`/`.pdf` → plain text → recursive character splitting at
  natural boundaries, sized in **tokens** (`tiktoken`), with overlap.
- **Embed / store** — each chunk becomes a **dense** meaning vector *and* a **sparse**
  keyword vector, stored in Qdrant alongside its source text so answers can be cited.
- **Hybrid search** — dense (semantics) + sparse (exact terms) fused server-side with
  Reciprocal Rank Fusion, so neither blind spot alone sinks a result.
- **Rerank** — a cross-encoder reorders the candidates; its calibrated top score
  feeds the guard.
- **Guard** — if the best chunk isn't relevant enough, refuse instead of
  hallucinating on out-of-domain questions.
- **Generate** — Gemini answers using only the retrieved passages and cites them
  inline (`[1]`, `[2]`), streamed to the UI as it's produced.

## Endpoints

| Method & path      | Purpose                                             |
| ------------------ | --------------------------------------------------- |
| `GET  /`           | Astra chat UI (static page)                         |
| `GET  /api`        | JSON liveness banner                                |
| `GET  /health`     | health check                                        |
| `POST /ingest`     | index a document from `data/raw/` into Qdrant       |
| `POST /query`      | answer a question (retrieve → rerank → generate)    |
| `POST /query/stream` | same, but stream the answer token-by-token (SSE)  |

Interactive API docs at `/docs`.

## Quickstart

```bash
# 1. Install
python -m venv venv && source venv/Scripts/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure — copy the template and fill in your Vertex AI credentials
cp .env.example .env

# 3. Start Qdrant (production-real server), OR skip and use embedded mode (see below)
docker compose up -d

# 4. Run the API
uvicorn main:app --reload

# 5. Ingest a document (drop a file in data/raw/ first)
curl -X POST http://127.0.0.1:8000/ingest \
     -H "Content-Type: application/json" \
     -d '{"filename": "your-doc.pdf"}'

# 6. Open Astra
#    http://127.0.0.1:8000/
```

Ask a question and watch the answer stream in with its citations. Out-of-domain
questions are refused rather than answered from thin air.

## Configuration

Set in `.env` (copied from `.env.example`):

| Variable                         | Required | Notes                                                        |
| -------------------------------- | -------- | ------------------------------------------------------------ |
| `GOOGLE_APPLICATION_CREDENTIALS` | ✅       | Path to your Vertex AI service-account JSON.                 |
| `GOOGLE_CLOUD_PROJECT` / `_LOCATION` | –    | Else read from the key file / SDK defaults (`us-central1`).  |
| `QDRANT_URL`                     | one of   | Server mode, e.g. `http://localhost:6333` (`docker compose up`). |
| `QDRANT_PATH`                    | these    | Embedded mode (no Docker) — good for local/Windows dev.      |
| `QDRANT_COLLECTION`              | –        | Collection name (default `astro_rag`).                       |
| `GEMINI_MODEL`                   | –        | Generation model (default `gemini-2.5-flash`).               |
| `RELEVANCE_THRESHOLD`            | –        | Guard cutoff, 0–1 (default `0.3`).                           |

> **Qdrant modes:** the server (Docker) is the production-real path and mirrors what
> you'd deploy; embedded mode (`QDRANT_PATH`) runs in-process with no Docker for quick
> local dev. Pick one.

## Project layout

```
main.py              FastAPI app + endpoints
ingestion/           load → chunk → embed → store (Day 1–2)
  loader.py  chunker.py  embedder.py  pipeline.py
vectorstore.py       Qdrant adapter: upsert + hybrid (RRF) search
sparse_encoder.py    BM25-style sparse keyword vectors
reranker.py          Vertex AI semantic reranking
generation.py        grounded generation + relevance guard + citations
vertex.py            shared Vertex AI (Gemini) client
static/index.html    Astra web UI (self-contained: HTML + CSS + vanilla JS)
docs/                the "why" behind each day's decisions
```

## Status

Learning project, built day by day:

- ✅ **Day 1** — ingestion (load + recursive, token-sized chunking)
- ✅ **Day 2** — embeddings + Qdrant vector store
- ✅ **Day 3** — retrieval + grounded generation with citations
- ✅ **Day 4** — hybrid search, reranking, relevance guard, streaming
- ✅ **Day 5** — Astra web UI
- ⬜ **Deploy** — Dockerize + host with a live public URL
- ⬜ **Day 6** — latency instrumentation + an eval set
- ⬜ **Day 7** — architecture write-up + demo
