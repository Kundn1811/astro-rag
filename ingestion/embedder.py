"""Stage 3 of ingestion: EMBED.

Turn text into vectors (lists of floats) with Vertex AI's text-embedding-005.
For corpus chunks the vectors are what Qdrant stores; for a search query the
vector is what similarity search compares against them. The "why" behind every
choice here lives in docs/day2-embeddings.md.

The authenticated Vertex client is shared with generation and lives in
vertex.py -- see there for the credential/env details.

Decisions that bite in production if you get them wrong:
    * task_type differs by SIDE, same model: RETRIEVAL_DOCUMENT for corpus
      chunks (embed_documents), RETRIEVAL_QUERY for search queries (embed_query).
      This asymmetry is what lets short questions match long passages well.
    * Same model everywhere: vectors from two different models live in
      incompatible spaces, so comparing them is noise.
    * Batch the chunks: text-embedding-005 accepts many inputs per request, so
      we send them in batches instead of one call per chunk.
"""

import math

from google.genai import types

from vertex import get_client

# Same model MUST be used for documents and queries.
_MODEL = "text-embedding-005"
_TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"  # corpus side
_TASK_TYPE_QUERY = "RETRIEVAL_QUERY"        # query side

# text-embedding-005 outputs 768-dim, unit-normalized vectors natively. This is
# the vector size the Qdrant collection must use.
_EMBED_DIM = 768

# Vertex caps both the number of inputs (up to 250) AND the total tokens per
# request, so we batch conservatively: ~500-token chunks * 32 stays well under
# the token ceiling.
_BATCH_SIZE = 32


def _normalize(vector: list[float]) -> list[float]:
    """L2-normalize so cosine/dot-product compare direction only.

    text-embedding-005 already returns unit-length vectors, so this is a no-op
    here -- kept as defensive insurance if the model or output dim ever changes.
    """
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


def embed_documents(chunks: list[str]) -> list[list[float]]:
    """Embed corpus `chunks` into vectors, preserving input order.

    Uses task_type RETRIEVAL_DOCUMENT -- the corpus side of asymmetric search.

    Args:
        chunks: chunk texts from the chunker (Stage 2).

    Returns:
        One `_EMBED_DIM`-float, unit-normalized vector per input chunk, in the
        same order. An empty input yields an empty list (no API call).
    """
    if not chunks:
        return []

    client = get_client()
    config = types.EmbedContentConfig(task_type=_TASK_TYPE_DOCUMENT)

    vectors: list[list[float]] = []
    for start in range(0, len(chunks), _BATCH_SIZE):
        batch = chunks[start : start + _BATCH_SIZE]
        response = client.models.embed_content(
            model=_MODEL,
            contents=batch,
            config=config,
        )
        # response.embeddings is one entry per input, in order.
        vectors.extend(_normalize(embedding.values) for embedding in response.embeddings)

    return vectors


def embed_query(query: str) -> list[float]:
    """Embed a single search query into a vector for similarity search.

    Uses task_type RETRIEVAL_QUERY -- the query side of asymmetric search. Same
    model as embed_documents, DIFFERENT task type: that asymmetry nudges the
    short question into the same region of space as the long passages that
    answer it. Embedding a query as a DOCUMENT quietly degrades retrieval.
    """
    client = get_client()
    config = types.EmbedContentConfig(task_type=_TASK_TYPE_QUERY)
    response = client.models.embed_content(
        model=_MODEL,
        contents=query,
        config=config,
    )
    return _normalize(response.embeddings[0].values)
