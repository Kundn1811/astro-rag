# Day 3 — Retrieval + Generation (the core loop)

> Goal of the day: wire the full RAG path end to end, so a question comes back
> as a grounded, cited answer. This file documents WHAT got built and WHY — it's
> the "core loop" that turns a pile of embeddings into an actual Q&A app.

Day 3 completed the *store* side that Day 2 left open, then added the read path.
There are now two halves:

    WRITE (index):  data/raw/file  --/ingest-->  LOAD → CHUNK → EMBED → STORE  →  Qdrant
    READ  (answer): question       --/query -->  EMBED → RETRIEVE → GENERATE   →  cited answer

The read path is the moment it becomes RAG: instead of asking the LLM to answer
from memory (where it hallucinates), we *retrieve* the relevant chunks first and
make the model answer **only from them**.

---

## What got built (files)

| File | Role |
|------|------|
| `vectorstore.py`        | **Stage 4 — STORE + retrieve.** The single Qdrant adapter: create collection, upsert (with citation payload), search, delete-by-source. |
| `vertex.py`             | Shared, lazily-created Vertex AI client. Embedding and generation both use it, so auth lives in one place. |
| `ingestion/embedder.py` | Added `embed_query` (task_type `RETRIEVAL_QUERY`); refactored onto the shared client. |
| `ingestion/pipeline.py` | `index_document` — orchestrates LOAD → CHUNK → EMBED → STORE for one file. |
| `generation.py`         | **Stage 7 — GENERATE.** Builds a grounded prompt from retrieved chunks, calls Gemini, returns `{answer, sources}`. |
| `main.py`               | New endpoints: `POST /ingest` (index a file) and `POST /query` (answer a question). |
| `docker-compose.yml`    | Qdrant server for the "production-real" story (embedded mode is the no-Docker fallback). |

---

## Part 1 — Closing the Day-2 gap: STORE (Stage 4)

A vector on its own is 768 anonymous numbers. To answer *and cite*, each vector
is stored in Qdrant with a **payload**:

```
point = { id, vector[768], payload: { text, source, chunk_index } }
```

- `text` — the original chunk, so we can feed it back to the LLM at answer time.
- `source` + `chunk_index` — *where* it came from, so answers are auditable.

Design decisions baked into the adapter:

- **Collection = 768 dims, Cosine distance.** Must match `text-embedding-005`'s
  output. The model returns unit-normalized vectors and Cosine is what it was
  built for — the wrong metric here silently degrades retrieval.
- **Idempotent ingestion.** Point ids are `uuid5(namespace, "source:index")`, so
  re-ingesting the same document *overwrites* its points instead of duplicating
  them. `delete_by_source` also clears a prior version first, so a shorter
  re-chunk can't leave orphaned points behind.
- **One module owns Qdrant.** Both index-time upsert and query-time search share
  the same client and collection, so they live together rather than split across
  the ingestion and retrieval packages.
- **Two run modes, same code.** `QDRANT_URL` → the Docker server (default,
  production-real). `QDRANT_PATH` → qdrant-client's embedded mode (no Docker,
  single process) — used for Windows dev until the machine has Docker.

---

## Part 2 — The write path: `/ingest`

`index_document(path)` runs all four ingest stages, then `/ingest` exposes it.

One ordering decision matters: **embed BEFORE touching the store.** If the embed
call fails (e.g. missing credentials), we haven't already deleted the previously
indexed version of the document. Only once vectors exist do we delete-and-upsert.

The endpoint only reads from `data/raw/` and rejects path traversal
(`../secrets`) — a request names a filename, not an arbitrary server path.

---

## Part 3 — The read path: `/query` (the core loop)

Three steps, each a discrete stage:

1. **Embed the query** — `embed_query(question)` with task_type
   `RETRIEVAL_QUERY`.
2. **Retrieve** — `vectorstore.search(vector, top_k)` returns the `top_k`
   nearest chunks, each with its citation payload.
3. **Generate** — `generate_answer(question, hits)` builds a grounded prompt and
   calls Gemini, returning `{answer, sources}`.

Response shape:

```json
{
  "question": "What is RAG?",
  "answer": "RAG combines a retriever with a generator [1].",
  "sources": [ { "n": 1, "source": "sample.txt", "chunk_index": 0, "score": 0.83 } ]
}
```

---

## Key design decisions (interview-grade)

1. **Asymmetric search — the one to be able to explain.** A short question and a
   long passage are different kinds of text. Same model both sides, but different
   task_type: `RETRIEVAL_DOCUMENT` at index time, `RETRIEVAL_QUERY` at query
   time. That nudges the question into the same region of space as the passages
   that answer it. Embedding a query as a *document* quietly hurts retrieval.

2. **Citations come from the payload, not the model's imagination.** The sources
   we return are the chunks we actually retrieved — the numbering `[1] [2] …` in
   the prompt maps 1:1 to the `sources` array. Even if the model's wording drifts,
   the provenance is real.

3. **Grounding = hallucination control.** The system instruction says: answer
   using ONLY the numbered passages, cite them, and say "I don't know from these
   documents" otherwise. `temperature=0.2` keeps it extracting facts, not writing
   fiction.

4. **`top_k`.** Retrieve a handful of chunks (default 5), not one. The best chunk
   isn't always rank 1, and multiple chunks can be needed to answer — but too many
   dilutes the context and costs tokens.

5. **One Vertex client (`vertex.py`).** Embedding and generation hit the same
   Gemini/Vertex endpoint with the same credentials — centralizing avoids
   duplicated auth logic and a second place to get it wrong.

6. **Empty-store short-circuit.** If retrieval returns nothing (empty corpus), we
   skip the LLM call entirely and return a "couldn't find anything" answer. This
   is a *partial* guard; the real relevance-threshold guard is Day 4.

---

## Deferred to Day 4 (on purpose)

- **Relevance threshold guard** — refuse to answer when even the top hit's score
  is below a cutoff (out-of-domain questions), instead of only handling the
  empty-store case.
- **Reranking / hybrid search (Stage 6)** — improve *which* chunks win before
  they reach the model.
- **Streaming** — token-by-token answers.

---

## How to run

```bash
# 1. (optional) start the Qdrant server — or use QDRANT_PATH embedded mode
docker compose up -d

# 2. set credentials in .env
#    GOOGLE_APPLICATION_CREDENTIALS=./your-service-account.json

# 3. run the API
uvicorn main:app --reload            # docs at http://127.0.0.1:8000/docs

# 4. index a document, then ask
#    POST /ingest  {"filename": "sample.pdf"}
#    POST /query   {"question": "What is RAG?"}
```

---

## Gut-check questions

1. Why does the query get task_type `RETRIEVAL_QUERY` but the corpus gets
   `RETRIEVAL_DOCUMENT` — and why the SAME model?
2. Why store the chunk `text` in Qdrant at all, instead of just the vector?
3. Where can this still hallucinate, and which Day-4 piece fixes it?
