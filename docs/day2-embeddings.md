# Day 2 — Embeddings (concept)

> Goal of the day: turn chunks into vectors with Vertex AI `text-embedding-005`,
> then persist them to Qdrant. This file is the *why* behind the code.

---

## 1. What an embedding IS

An embedding is a fixed-length vector of floats that represents the *meaning*
of a piece of text. The model reads your chunk and outputs (for this model)
768 numbers. The whole trick is one property:

    Texts with similar meaning land close together in vector space;
    unrelated texts land far apart.

"The cat sat on the mat" and "A feline rested on the rug" share almost no
words, but their vectors are nearly parallel. "Quarterly revenue grew 12%"
points off in a completely different direction.

That is the entire reason RAG works: you find relevant chunks by MEANING, not
by keyword overlap. This is the upgrade over keyword search (BM25 / TF-IDF),
which would miss "feline rested on the rug" because it shares no tokens with
"cat sat on mat."

(Keyword search still has strengths — exact terms, names, IDs. That is WHY
Day 4 adds *hybrid* search instead of replacing one with the other.)

---

## 2. Where the vector comes from

A transformer encoder reads the text and produces one vector per chunk. It was
trained with **contrastive learning**: shown millions of
(query, relevant-passage) pairs, it was pushed to make matching pairs' vectors
CLOSE and mismatched pairs' vectors FAR.

So "close in space" was literally optimized to mean "relevant to each other."
The geometry isn't a happy accident — it's the training objective.

Implication you feel immediately:

    The embedding model defines your retrieval ceiling.
    No amount of clever search recovers meaning the encoder didn't capture.

---

## 3. How "close" is measured

Three common metrics:

- **Cosine similarity** — the angle between vectors, ignoring length.
  The default for text retrieval: direction carries the meaning, and you don't
  want a longer chunk to score higher just for being longer.
- **Dot product** — angle AND magnitude. Equivalent to cosine IF vectors are
  normalized to unit length.
- **Euclidean (L2) distance** — straight-line distance.

Key fact: `text-embedding-005` returns **normalized (unit-length) vectors**, so
cosine and dot product give the same ranking.

You pick a distance metric when you create the Qdrant collection (Day 3). Use
**Cosine** so it matches what the model was built for. This is a real config
decision, not a formality — the wrong metric silently degrades retrieval.

---

## 4. Dimensionality

`text-embedding-005` outputs **768 dimensions** by default.

Don't try to interpret individual dimensions — no single number is "the
cat-ness." Meaning is distributed across all 768. More dimensions = more
capacity to separate fine distinctions, but more storage and slightly slower
search. 768 is a sane middle ground.

(It also supports *Matryoshka* truncation — request fewer dimensions and still
get a usable, re-normalizable vector. Ignore for now; that's a later
optimization lever, not a Day-2 concern.)

---

## 5. The RAG gotcha most people miss: ASYMMETRIC search

This is the one to be able to explain in an interview.

A search query ("how do I reset my password?") and a document chunk ("To change
your credentials, navigate to Settings -> Security...") are DIFFERENT KINDS of
text — one is a short question, one is a declarative passage. A naive model
embeds them in slightly mismatched regions of space, hurting retrieval.

`text-embedding-005` solves this with a **`task_type` parameter**:

- Embed corpus chunks with  `RETRIEVAL_DOCUMENT`
- Embed incoming queries with `RETRIEVAL_QUERY`

The model nudges each into a shared space optimized for query -> document
matching.

Two rules fall out of this, and both bite people in production:

1. **Same model for indexing and querying.** Vectors from two different models
   live in incompatible spaces — comparing them is noise.
2. **Right `task_type` on each side** — `RETRIEVAL_DOCUMENT` at index time,
   `RETRIEVAL_QUERY` at query time. Same model, different task type.

---

## 6. Input limits tie back to your chunker

`text-embedding-005` accepts up to **2048 tokens** per input. Your chunks are
~500 tokens, comfortably under — that's not a coincidence.

Chunk size is a three-way balance:

- small enough to embed cleanly and stay topically focused (so the vector isn't
  a blurry average of five unrelated ideas),
- big enough to carry standalone context,
- under the embedding model's input limit.

That's the "why did you pick your chunk size?" interview answer — and
embeddings are half of WHY the limit exists.

---

## 7. Practical mechanics for the code

- **It's a network API call.** Each embed = a request to Google. So **batch**
  (send many chunks per call) for throughput.
- **Cost/latency is per-token.** Embedding the whole corpus once at index time
  is cheap and amortized; the query embedding is one small call on the hot path.
- **Determinism:** same text + same model + same task_type -> same vector. So
  you can cache, and re-indexing is reproducible.

---

## 8. What this sets up for the code

When we write the Day 2 embedding step, the only real decisions are:

1. Model:      `text-embedding-005`  (768-dim, normalized)
2. task_type:  `RETRIEVAL_DOCUMENT`  for chunks
3. Batch the chunks into few API calls
4. Output shape: `list[chunk] -> list[vector]`, ready to hand to Qdrant

Everything above is WHY each of those is the right call.

---

## Gut-check questions

1. Why do query and document get DIFFERENT `task_type` values but the SAME
   model?
2. Why Cosine distance in Qdrant and not Euclidean?


<!-- questions -->
# What are dimentions in embedding models ?
# What are  MRL/normalization nuances ?