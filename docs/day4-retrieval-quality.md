# Day 4 — Make it good (retrieval quality, guard, streaming)

> Goal of the day: turn a *working* RAG loop into a *good* one. Day 3 answered
> questions; Day 4 makes the retrieval better, refuses when it shouldn't answer,
> and streams the response. This file documents WHAT got built and WHY.

The query path grew from one retrieval step into a two-stage pipeline with a
guard:

    Day 3:  question -> dense embed -> vector search -> generate

    Day 4:  question -> dense + sparse ─► HYBRID search (RRF) ─► top-20 candidates
                                                                      │
                                                        RERANK (semantic-ranker)
                                                                      │
                                                             top-k, calibrated
                                                                      │
                                              RELEVANCE GUARD ── below threshold? ─► refuse
                                                                      │ (above)
                                                        generate (grounded, cited)
                                                                      │
                                                       stream tokens (SSE) or return JSON

---

## Part 1 — Hybrid search (dense + sparse, RRF fusion)

Dense embeddings match by **meaning** but are blind to exact tokens: a rare name,
an error code, an ID, or domain jargon can get averaged away in a 768-dim vector.
Keyword (BM25) search is the opposite — great at exact terms, blind to
paraphrase. **Hybrid** runs both and fuses the results so neither blind spot
alone sinks a good chunk.

- **Sparse encoder, from scratch** (`sparse_encoder.py`): tokenize → `crc32`
  hashing trick → `{term_id: term_frequency}`. Stateless: it emits raw term
  frequencies and lets **Qdrant apply IDF** (the sparse vector is created with
  the IDF modifier). That matters because we ingest documents one at a time and
  couldn't compute a global IDF here. Honest simplification: it's TF × Qdrant-IDF
  (TF-IDF-shaped), not full BM25 (no k1/b length normalization) — enough to catch
  the exact-term matches dense misses. **Zero new dependencies.**
- **Two named vectors per point**: the Qdrant collection now stores a `dense`
  vector (Cosine) and a `sparse` vector (IDF) under each point.
- **RRF fusion**: `search` issues both sub-queries and fuses with Reciprocal Rank
  Fusion. RRF combines by **rank, not raw score**, so the incomparable cosine and
  BM25 scales never have to be normalized against each other. Token-less queries
  auto-degrade to dense-only.

---

## Part 2 — Reranking (two-stage retrieval)

Hybrid search is a **bi-encoder + BM25**: it scores the query and each chunk
*separately*, which is fast (vectors are precomputed) but approximate. A
**reranker is a cross-encoder**: it reads the query and a chunk *together* and
returns a calibrated relevance score — much better at telling a truly on-point
passage from one that merely overlaps keywords.

So we do the standard **two-stage** pattern: over-fetch a wide candidate set
cheaply (top-20 via hybrid), then rerank to the final `top_k`.

- `reranker.py` (**Stage 6**) uses Google's **Vertex AI Ranking API**
  (`semantic-ranker-512`). It runs on the SAME GCP project/credentials as
  embedding and generation — **no second vendor**. `vertex.get_project()` was
  extracted so the ranker reuses the exact credential resolution.
- Each result maps back to its original `SearchHit`, with `score` replaced by the
  ranker's **0..1 calibrated relevance**.

---

## Part 3 — Relevance guard (don't hallucinate on out-of-domain questions)

The reranker's calibrated 0..1 score is a clean threshold signal (raw fusion
scores are not). So in `generation.py`, **before any LLM call**:

    if not hits or hits[0].score < RELEVANCE_THRESHOLD:  -> refuse

If even the best reranked chunk isn't relevant enough, the question is
out-of-domain — we return "I couldn't find anything relevant enough…" instead of
letting the model answer from memory. Key properties:

- **Zero LLM cost on refusal** — the guard short-circuits the generation call.
- Threshold via `RELEVANCE_THRESHOLD` (default **0.3**) — a starting point to
  **calibrate against the Day-6 eval set**.

This stacks two layers of hallucination control: (1) refuse when nothing's
relevant, (2) for what passes, ground the answer in cited context only.

---

## Part 4 — Streaming (SSE)

`POST /query/stream` streams the answer token-by-token so the Day-5 UI shows text
as it generates. It uses **Server-Sent Events**:

    event: sources   data: {"sources": [...]}    # once, up front (known pre-generation)
    event: token     data: {"text": "..."}       # many, one per delta
    event: done      data: {}                     # end

Retrieval + rerank run *before* streaming starts, so credential/setup errors
still surface as a clean HTTP error rather than mid-stream. `generate_answer` and
`generate_answer_stream` share the guard/prompt helpers, so they can't drift.

---

## Key design decisions (interview-grade)

1. **Fusion by rank, not score (RRF).** Cosine similarity and BM25 live on
   different scales; normalizing them is fiddly and fragile. RRF sidesteps it by
   combining rank positions — simple and robust.
2. **Qdrant computes IDF, not us.** Keeps the sparse encoder stateless (no corpus
   fit), which is what makes one-document-at-a-time ingestion possible.
3. **Two-stage retrieval.** Cheap recall-oriented first stage casts a wide net;
   the expensive precise reranker only scores 20 candidates, not the whole corpus.
4. **Reranker choice = same-vendor.** Vertex Ranking API reuses existing GCP
   creds — no second API key/vendor, and its calibrated score doubles as the
   guard signal.
5. **Guard before generate.** Refusing early is both a hallucination control and
   a cost control (no wasted LLM call).
6. **Sources before tokens in the stream.** Citations are known before generation
   starts, so the client can render them immediately, then fill in the answer.

---

## What changed (files)

| File | Change |
|------|--------|
| `sparse_encoder.py` | **new** — from-scratch BM25-style sparse encoder |
| `vectorstore.py` | named dense+sparse collection; hybrid `search` via prefetch + RRF |
| `reranker.py` | **new** — Stage 6, Vertex Ranking API |
| `vertex.py` | extracted `get_project()` (shared credential resolution) |
| `generation.py` | relevance guard + `generate_answer_stream` + shared helpers |
| `ingestion/pipeline.py` | compute sparse vectors alongside dense at ingest |
| `main.py` | `/query` wires rerank+guard; new `/query/stream` (SSE); shared `_retrieve` |
| `requirements.txt` | `google-cloud-discoveryengine` |
| `.env.example` | ranking + threshold settings |

---

## Setup notes for a live run

1. `GOOGLE_APPLICATION_CREDENTIALS` → service-account JSON (as before).
2. **Enable the Discovery Engine API** on the project + grant the service account
   a role with `discoveryengine.rankingConfigs.rank` (e.g. *Discovery Engine
   Viewer*). Ranking defaults to the `global` location.
3. **Re-ingest**: the collection schema changed (single vector → dense+sparse).
   Delete the `QDRANT_PATH` dir (or bump `QDRANT_COLLECTION`) and re-run `/ingest`.

---

## Deferred to later days

- **Day 6** — calibrate `RELEVANCE_THRESHOLD` and measure retrieval hit-rate on a
  known Q&A eval set; latency logging (hybrid vs rerank vs generate).
- **Day 5** — the frontend consumes `/query/stream`.

---

## Gut-check questions

1. Why fuse with RRF (rank-based) instead of just adding the cosine and BM25
   scores?
2. Why is a cross-encoder reranker more accurate than the bi-encoder retrieval —
   and why not just use it for everything?
3. The relevance guard reads `hits[0].score`. Why is that number trustworthy
   *after* reranking but not after hybrid fusion?
