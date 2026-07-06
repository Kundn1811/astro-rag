"""Stage 4: STORE + hybrid retrieve (the Qdrant adapter).

Everything that touches Qdrant lives here -- both sides of the pipeline use it:

    * index time  (ingestion): `upsert_chunks` writes each chunk as TWO vectors
      (a dense embedding + a sparse keyword vector) plus its source text.
    * query time  (retrieval): `search` runs a HYBRID query -- dense and sparse
      in parallel, fused with Reciprocal Rank Fusion (RRF).

Why two vectors (Day 4): dense embeddings match by MEANING but miss exact tokens
(names, IDs, jargon); sparse BM25-style vectors match those exact tokens but miss
paraphrases. Fusing both ranked lists means neither blind spot alone sinks a
result. Qdrant stores both under one point and does the fusion server-side.

What we store alongside each vector (the "payload") is the whole reason Day 3's
citations work: a vector alone is just numbers, so we attach the original chunk
`text` (to feed the LLM) plus `source` and `chunk_index` (to cite where an answer
came from). Retrieval hands those back with every hit.

Config (env, all optional):
    QDRANT_URL         default http://localhost:6333  (the docker-compose service)
    QDRANT_PATH        if set, use qdrant-client's EMBEDDED mode at this path
                       instead of a server -- no Docker needed. Same API, but a
                       single process holds the on-disk lock, so it's a dev-only
                       convenience; the real deployment uses the server (URL).
    QDRANT_COLLECTION  default astro_rag
"""

import os
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

# 768-dim, Cosine for the DENSE vector: must match text-embedding-005's output
# (see the embedder and docs/day2-embeddings.md sec. 3-4). The model returns
# unit-normalized vectors, and Cosine is what it was built for.
_VECTOR_SIZE = 768
_DISTANCE = models.Distance.COSINE

# Named vectors on each point. A point carries both, keyed by these names.
_DENSE = "dense"
_SPARSE = "sparse"

_DEFAULT_URL = "http://localhost:6333"
_DEFAULT_COLLECTION = "astro_rag"

# Stable namespace so a given (source, chunk_index) always maps to the SAME
# point id. Re-ingesting a document then overwrites its points instead of
# creating duplicates -- ingestion is idempotent.
_ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

# One client, created lazily on first use (importing this module needs no
# running Qdrant -- handy for tooling/tests that never hit the store).
_client: QdrantClient | None = None


@dataclass
class SearchHit:
    """One retrieval result: the chunk text plus where it came from and how close."""

    text: str
    source: str
    chunk_index: int
    score: float


def _collection_name() -> str:
    return os.environ.get("QDRANT_COLLECTION", _DEFAULT_COLLECTION)


def _get_client() -> QdrantClient:
    """Return a cached Qdrant client -- embedded (QDRANT_PATH) or server (URL)."""
    global _client
    if _client is None:
        path = os.environ.get("QDRANT_PATH")
        if path:
            _client = QdrantClient(path=path)
        else:
            _client = QdrantClient(url=os.environ.get("QDRANT_URL", _DEFAULT_URL))
    return _client


def ensure_collection() -> None:
    """Create the collection if it doesn't exist yet (idempotent).

    The collection carries a named DENSE vector (Cosine) and a named SPARSE
    vector with the IDF modifier, so Qdrant applies inverse-document-frequency
    weighting to the raw term frequencies we store (BM25-style scoring).

    NOTE: this only creates on first run. If you previously ran ingest on the
    Day-3 single-vector schema, delete the store (QDRANT_PATH dir) or bump
    QDRANT_COLLECTION and re-ingest, so the collection has both vectors.
    """
    client = _get_client()
    name = _collection_name()
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={_DENSE: models.VectorParams(size=_VECTOR_SIZE, distance=_DISTANCE)},
            sparse_vectors_config={_SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )


def delete_by_source(source: str) -> None:
    """Remove every point that came from `source`.

    Called before re-ingesting a document so a shorter re-chunk can't leave
    orphaned points from a previous, longer run.
    """
    client = _get_client()
    client.delete(
        collection_name=_collection_name(),
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
            )
        ),
    )


def upsert_chunks(
    chunks: list[str],
    dense_vectors: list[list[float]],
    sparse_vectors: list[tuple[list[int], list[float]]],
    source: str,
) -> int:
    """Write `chunks` and their dense + sparse vectors to Qdrant, tagged `source`.

    Args:
        chunks: chunk texts (Stage 2 output).
        dense_vectors: one dense embedding per chunk, same order (Stage 3).
        sparse_vectors: one (indices, values) sparse vector per chunk, same order.
        source: where these chunks came from (e.g. the filename) -- used for
            citations and for `delete_by_source`.

    Returns:
        The number of points written.
    """
    n = len(chunks)
    if not (n == len(dense_vectors) == len(sparse_vectors)):
        raise ValueError(
            f"length mismatch: {n} chunks, {len(dense_vectors)} dense, "
            f"{len(sparse_vectors)} sparse"
        )
    if not chunks:
        return 0

    points = []
    for i in range(n):
        indices, values = sparse_vectors[i]
        points.append(
            models.PointStruct(
                # Deterministic id -> re-ingesting overwrites the same point.
                id=str(uuid.uuid5(_ID_NAMESPACE, f"{source}:{i}")),
                vector={
                    _DENSE: dense_vectors[i],
                    _SPARSE: models.SparseVector(indices=indices, values=values),
                },
                payload={"text": chunks[i], "source": source, "chunk_index": i},
            )
        )
    _get_client().upsert(collection_name=_collection_name(), points=points)
    return len(points)


def search(
    dense_vector: list[float],
    sparse_vector: tuple[list[int], list[float]],
    top_k: int = 5,
    prefetch_limit: int = 50,
) -> list[SearchHit]:
    """HYBRID search: dense + sparse, fused with RRF. Returns the top_k chunks.

    Each sub-query independently pulls its own `prefetch_limit` candidates; RRF
    then interleaves the two ranked lists by rank (not by raw score, so the
    incomparable cosine and BM25 scales don't need normalizing) and keeps the
    best `top_k`.

    The dense vector must come from the SAME model as the stored vectors, but
    embedded with task_type RETRIEVAL_QUERY. The sparse vector comes from
    sparse_encoder.encode(query). If the query has no tokens, the sparse branch
    is skipped and this degrades to pure dense search.
    """
    indices, values = sparse_vector
    prefetch = [models.Prefetch(query=dense_vector, using=_DENSE, limit=prefetch_limit)]
    if indices:  # only add the sparse branch when the query actually has terms
        prefetch.append(
            models.Prefetch(
                query=models.SparseVector(indices=indices, values=values),
                using=_SPARSE,
                limit=prefetch_limit,
            )
        )

    response = _get_client().query_points(
        collection_name=_collection_name(),
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )

    hits: list[SearchHit] = []
    for point in response.points:
        payload = point.payload or {}
        hits.append(
            SearchHit(
                text=payload.get("text", ""),
                source=payload.get("source", "unknown"),
                chunk_index=payload.get("chunk_index", -1),
                score=point.score,
            )
        )
    return hits
